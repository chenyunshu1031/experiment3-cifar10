"""E45. Pair frequency ablation, scale change and layer RMS on the fixed validation set."""
import csv

import numpy as np
import torch
from torch.nn import functional as F

from experiments.robustness.inference_studies import PERTURBATION_SEED, transform
from src.evaluation.metrics import accuracy_summary
from src.inference.prediction import model_bundle, prepare
from experiments.training_optimization.run_training import RESNET, RESULTS, write_json
from src.data.dataset import CifarData
from src.data.prepare_data import file_digest


OUT = RESULTS / "E45_frequency_robustness"
RUNS = {"basic": RESNET, "erase": "E07_erase_seed42"}
STAGES = ("layer1", "layer2", "layer3", "layer4")


def image_rms(values):
    return values.square().mean(dim=(1, 2, 3)).sqrt()


def perturbations(images):
    axis_y, axis_x = torch.fft.fftfreq(32), torch.fft.rfftfreq(32)
    radial = (axis_y[:, None].square() + axis_x[None, :].square()).sqrt()
    spectrum = torch.fft.rfft2(images)
    low = torch.fft.irfft2(spectrum * ((radial > 0) & (radial <= .125)), s=(32, 32))
    high = torch.fft.irfft2(spectrum * (radial > .125), s=(32, 32))
    low_rms, high_rms = image_rms(low), image_rms(high)
    yield "clean", images
    for strength in (.015, .030):
        target = torch.minimum(low_rms, high_rms).clamp(max=strength)
        for band, field, norm in (("low", low, low_rms), ("high", high, high_rms)):
            weight = (target / norm.clamp(min=1e-12)).view(-1, 1, 1, 1)
            yield f"remove_{band}_{strength:.3f}", (images - weight * field).clamp(0, 1)
    for edge in (24, 16, 8):
        small = F.interpolate(images, (edge, edge), mode="bilinear", antialias=True, align_corners=False)
        yield f"down_up_{edge}", F.interpolate(small, (32, 32), mode="bilinear", align_corners=False)
    rng = torch.Generator().manual_seed(PERTURBATION_SEED)
    noise = torch.randn(images.shape, generator=rng)
    centers = torch.randint(6, 27, (len(images), 2), generator=rng)
    for kind, severity in (("noise", .10), ("blur", 1.5), ("occlusion", 12)):
        yield f"e20_{kind}_{severity}", transform(images, kind, severity, noise, centers)


@torch.inference_mode()
def measure(bundle, images):
    model, size, mean, std, _ = bundle
    logits = []
    features = {stage: [] for stage in STAGES}

    def save(name):
        def hook(module, args, output):
            features[name].append(image_rms(output.float()).cpu())
        return hook

    handles = [getattr(model, stage).register_forward_hook(save(stage)) for stage in STAGES]
    try:
        for batch in images.split(64):
            logits.append(model(prepare(batch, size, mean, std)).cpu())
    finally:
        for handle in handles:
            handle.remove()
    return torch.cat(logits), torch.stack([torch.cat(features[k]) for k in STAGES], 1)


def main():
    torch.set_num_threads(4)
    data = CifarData("cpu")
    images = data.images[data.val].float().div_(255)
    labels = data.labels[data.val]
    bundles = {key: model_bundle(run, "cuda") for key, run in RUNS.items()}
    clean = {}
    arrays = {"labels": labels.numpy(), "indices": data.val.numpy()}
    results = []
    class_rows = []
    for key, transformed in perturbations(images):
        inputs = transformed.cuda()
        outcomes = {}
        for arm, bundle in bundles.items():
            logits, stage_rms = measure(bundle, inputs)
            arrays[f"{key}_{arm}_logits"] = logits.numpy()
            arrays[f"{key}_{arm}_rms"] = stage_rms.numpy()
            if key == "clean":
                clean[arm] = stage_rms
            assert stage_rms.shape == (len(labels), len(STAGES))
            relative = (stage_rms.clamp_min(1e-8) / clean[arm].clamp_min(1e-8)).log()
            outcome = accuracy_summary(logits, labels)
            outcome["stage_mean_log_rms_ratio"] = relative.mean(0).tolist()
            outcomes[arm] = outcome
        for i, name in enumerate(data.classes):
            base, erase = (outcomes[arm]["class_accuracy"][i] for arm in RUNS)
            class_rows.append((key, name, base, erase, (erase-base)*100))
        delta = (outcomes["erase"]["accuracy"] - outcomes["basic"]["accuracy"]) * 100
        results.append(dict(condition=key, mean_applied_pixel_rms=float(image_rms(transformed-images).mean()),
                            outcomes=outcomes, erase_minus_basic_pp=delta))
        print(key, *(f"{score['accuracy']:.3%}" for score in outcomes.values()), f"{delta:+.3f} pp", flush=True)
    OUT.mkdir(exist_ok=True)
    with (OUT / "class_comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("condition", "class", "basic_accuracy", "erase_accuracy", "erase_minus_basic_pp"))
        writer.writerows(class_rows)
    destination = OUT / "predictions.npz"
    with destination.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    destination.with_suffix(".tmp").replace(destination)
    write_json(OUT / "evidence.json", {
        "models": {arm: {"run": RUNS[arm], "checkpoint_sha256": bundle[-1]} for arm, bundle in bundles.items()},
        "split_sha256": data.split_sha256, "n": len(labels), "class_names": data.classes, "layers": STAGES,
        "scope": "GPU FP32, same 4000 model-selection validation images, seed 42 checkpoints",
        "bands": "AC only; low <= .125 cycles per pixel, high > .125; matched per-image RMS before clipping, "
                 "capped by both bands' energy; log layer RMS ratios use each model and image's clean activation",
        "predictions_sha256": file_digest(destination, "sha256"), "results": results,
    })


if __name__ == "__main__":
    main()
