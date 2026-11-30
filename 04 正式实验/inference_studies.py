import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from collect_training_milestone import status
from run_training import RESULTS, TUNED, summary_in, write_json
from train import CifarData, file_digest, load_json, model_for


CORRUPTION = {"noise": [0.03, 0.06, 0.10], "blur": [0.5, 1.0, 1.5], "occlusion": [4, 8, 12]}
PERTURBATION_SEED = 20261125
GATE_THRESHOLDS = (0.6, 0.7, 0.8, 0.9)
RANDOM_GATE_SEEDS = (0, 1, 2, 3, 4)


def model_bundle(name, device):
    path = RESULTS / name / "best.pt"
    digest = file_digest(path, "sha256")
    if digest != summary_in(name)["best_sha256"]:
        raise ValueError(f"Weight digest mismatch: {name}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = model_for(config, device=device).eval()
    model.load_state_dict(checkpoint["model"])
    mean = torch.tensor(config["normalization"]["mean"], device=device)[None, :, None, None]
    std = torch.tensor(config["normalization"]["std"], device=device)[None, :, None, None]
    return model, config.get("input_size", 32), mean, std, digest


def prepare(images, size, mean, std):
    if size != 32:
        images = F.interpolate(images, (size, size), mode="bilinear", align_corners=False)
    return ((images - mean) / std).contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def predict(bundle, images):
    model, size, mean, std, _ = bundle
    return torch.cat([model(prepare(batch, size, mean, std)) for batch in images.split(64)])


def transform(images, kind, severity, noise, centers):
    if kind == "clean":
        return images
    if kind == "noise":
        return (images + severity * noise).clamp_(0, 1)
    if kind == "blur":
        radius = int(np.ceil(3 * severity))
        axis = torch.arange(-radius, radius + 1, dtype=images.dtype)
        weights = torch.exp(-axis.square() / (2 * severity**2))
        weights /= weights.sum()
        kernel = (weights[:, None] * weights[None, :])[None, None].expand(3, 1, -1, -1).contiguous()
        return torch.cat([F.conv2d(F.pad(x, (radius,) * 4, mode="reflect"), kernel, groups=3)
                          for x in images.split(128)])
    if kind == "occlusion":
        axis = torch.arange(32)
        start = (centers - severity // 2).clamp(0, 32 - severity)
        row, column = (axis - start[:, coord, None] for coord in (0, 1))
        mask = ((row >= 0) & (row < severity))[:, :, None] & ((column >= 0) & (column < severity))[:, None, :]
        return torch.where(mask[:, None], torch.tensor(0.5), images)
    raise ValueError(f"Unknown perturbation: {kind}")


def accuracy_summary(logits, labels):
    correct = logits.argmax(1).eq(labels)
    counts = torch.bincount(labels, minlength=10)
    hits = torch.bincount(labels[correct], minlength=10)
    return {"accuracy": correct.double().mean().item(), "correct": int(correct.sum()),
            "class_accuracy": (hits / counts).tolist()}


def robustness(data, preview):
    decisions = status()["decisions"]["E10"]["screen"]
    runs = {cell: rec["run"] for cell, rec in decisions.items()}
    n = len(data.val)
    rng = torch.Generator().manual_seed(PERTURBATION_SEED)
    images = data.images[data.val].float() / 255
    noise = torch.randn(images.shape, generator=rng)
    centers = torch.randint(6, 27, (n, 2), generator=rng)
    variants = [("clean", 0), *((kind, strength) for kind, levels in CORRUPTION.items() for strength in levels)]
    folder = RESULTS / "E20_robustness"
    folder.mkdir(parents=True, exist_ok=True)
    if preview:
        sample_ids = torch.stack([torch.where(data.labels[data.val] == c)[0][0] for c in (0, 3, 5, 9)])
        panels = torch.stack([transform(images[sample_ids], kind, severity, noise[sample_ids], centers[sample_ids])
                              for kind, severity in variants])
        np.savez_compressed(folder / "perturbation_preview.npz", panels=panels.permute(0, 1, 3, 4, 2).numpy(),
                            labels=np.array([f"{k} {v}" for k, v in variants]),
                            indices=data.val[sample_ids].numpy())
        return
    models = {cell: model_bundle(name, "cpu") for cell, name in runs.items()}
    result = {"split": "val_select", "n": n, "classes": data.classes, "random_seed": PERTURBATION_SEED,
              "checkpoints": {cell: {"run": runs[cell], "sha256": model[-1]} for cell, model in models.items()},
              "precision": "CPU float32", "conditions": [],
              "shared_perturbations": "Same Gaussian field or center across strengths and models. Occlusion fill 0.5.",
              "protocol": CORRUPTION}
    for kind, severity in variants:
        modified = transform(images, kind, severity, noise, centers)
        outcomes = {cell: accuracy_summary(predict(model, modified), data.labels[data.val]) for cell, model in models.items()}
        result["conditions"].append({"kind": kind, "severity": severity, "outcomes": outcomes})
        write_json(folder / "progress.json", result)
        print(json.dumps({"condition": [kind, severity], "accuracy": {cell: s["accuracy"] for cell, s in outcomes.items()}}), flush=True)
    for row in result["conditions"]:
        for cell, outcome in row["outcomes"].items():
            outcome["drop_pp"] = (result["conditions"][0]["outcomes"][cell]["accuracy"] - outcome["accuracy"]) * 100
    assert len(result["conditions"]) == 10
    write_json(folder / "evidence.json", result)


def gated_scores(prediction, alternate, mask, labels):
    values = prediction.clone()
    values[mask] = (prediction[mask] + alternate[mask]) / 2
    before_ok = prediction.argmax(1).eq(labels)
    after_ok = values.argmax(1).eq(labels)
    return {"accuracy": after_ok.double().mean().item(),
            "nll": F.nll_loss(values.log(), labels).item(),
            "corrected": int((after_ok & ~before_ok).sum()), "new_errors": int((before_ok & ~after_ok).sum()),
            "n_extra": int(mask.sum()), "extra_rate": mask.double().mean().item()}


def gating(data):
    fitted = load_json(RESULTS / "E19_calibration" / "evidence.json")["model_results"][TUNED]
    bundle = model_bundle(TUNED, "cpu")
    if fitted["checkpoint_sha256"] != bundle[-1]:
        raise ValueError("Gate temperature and model do not refer to the same checkpoint")
    temp = fitted["temperature"]
    inputs = data.images[data.val].float() / 255
    base = (predict(bundle, inputs).double() / temp).softmax(1)
    alternate = (predict(bundle, inputs.flip((-1,))).double() / temp).softmax(1)
    confidence = base.max(1).values
    labels = data.labels[data.val]
    n = len(labels)
    result = {"split": "val_select", "n": n, "run": TUNED, "weight_sha256": bundle[-1], "temperature": temp,
              "probability_rule": "Arithmetic mean of original and flipped probabilities after temperature scaling",
              "single_view": gated_scores(base, alternate, torch.zeros(n, dtype=torch.bool), labels),
              "all_flip": gated_scores(base, alternate, torch.ones(n, dtype=torch.bool), labels),
              "lookup": {str(t): gated_scores(base, alternate, confidence < t, labels) for t in GATE_THRESHOLDS},
              "selection_rule": "Choose maximum validation accuracy with extra-view rate <= 30%; ties prefer fewer extra views then lower threshold."}
    thresholds = [t for t in GATE_THRESHOLDS if result["lookup"][str(t)]["extra_rate"] <= 0.30]
    chosen = max(thresholds, key=lambda t: (result["lookup"][str(t)]["accuracy"],
                                            -result["lookup"][str(t)]["extra_rate"], -t))
    result["chosen_threshold"] = chosen
    budget = result["lookup"][str(chosen)]["n_extra"]
    random_results = []
    for seed in RANDOM_GATE_SEEDS:
        order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:budget]
        mask = torch.zeros(n, dtype=torch.bool)
        mask[order] = True
        random_results.append({"seed": seed} | gated_scores(base, alternate, mask, labels))
    result["random_matched"] = random_results
    folder = RESULTS / "E21_gating"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "evidence.json", result)
    print(json.dumps({key: result[key] for key in ("chosen_threshold", "single_view", "all_flip", "lookup", "random_matched")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=("preview", "E20", "E21"))
    mode = p.parse_args().study
    torch.set_num_threads(4)
    data = CifarData("cpu")
    if mode == "E21":
        gating(data)
    else:
        robustness(data, mode == "preview")
