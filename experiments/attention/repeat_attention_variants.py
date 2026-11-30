"""E43 matched three-seed ECA and SE8 validation with a PSAFM candidate."""
import csv
import statistics

import numpy as np
import torch

from experiments.attention.audit_attention_validation import CONDITIONS, paired_interval
from experiments.attention.compare_attention_backbones import OUT as SE_STUDY, compare_model_group
from experiments.attention.compare_attention_variants import OUT as E35, RUNS
from experiments.data_augmentation.compare_transfer_augmentation import paired, run_after_study
from experiments.robustness.inference_studies import PERTURBATION_SEED, transform
from src.inference.prediction import model_bundle, predict, prepare
from experiments.training_optimization.run_training import Queue, RESULTS, SEEDS, write_json
from src.data.dataset import CifarData
from src.data.prepare_data import file_digest, load_json


OUT = RESULTS / "E43_attention_repeats"


@torch.inference_mode()
def timing(model, images):
    gpu, size, mean, std, _ = model
    values = {}
    for batch_size, repetitions in ((1, 100), (64, 40)):
        batch = prepare(images[:batch_size], size, mean, std)
        for _ in range(30):
            gpu(batch)
        start = [torch.cuda.Event(enable_timing=True) for _ in range(repetitions)]
        stop = [torch.cuda.Event(enable_timing=True) for _ in start]
        for first, last in zip(start, stop):
            first.record()
            gpu(batch)
            last.record()
        torch.cuda.synchronize()
        elapsed = [first.elapsed_time(last) for first, last in zip(start, stop)]
        values[str(batch_size)] = {"median_ms": statistics.median(elapsed), "p90_ms": float(np.quantile(elapsed, .9)),
                                   "samples_ms": elapsed}
    return values


def evaluate(seed, names, data, variants):
    checked = compare_model_group(names)
    labels = data.labels[data.val]
    assert checked["no_attention"][1]["split_sha256"] == data.split_sha256
    assert np.array_equal(checked["no_attention"][2], data.val.numpy())
    assert np.array_equal(checked["no_attention"][3], labels.numpy())
    arrays = {"indices": data.val.numpy(), "labels": labels.numpy()}
    rows, reference = {}, {}
    for key, name in names.items():
        bundle = model_bundle(name, "cuda")
        assert bundle[-1] == checked[key][0]["checkpoint_sha256"]
        record = dict(checked[key][0], conditions={})
        for condition, images in variants.items():
            logits = predict(bundle, images).cpu()
            assert logits.shape == (4000, 10) and torch.isfinite(logits).all()
            if key == "no_attention":
                reference[condition] = logits
            comparison = paired(logits, reference[condition], labels)
            record["conditions"][condition] = {
                "accuracy": float((logits.argmax(1) == labels).double().mean()), **comparison,
                "paired_bootstrap_95_pp": paired_interval(logits, reference[condition], labels),
            }
            arrays[f"{key}_{condition}"] = logits.numpy()
        if seed == 42:
            record["forward_only_fp32_latency"] = timing(bundle, variants["clean_0"])
        rows[key] = record
        print(seed, key, {k: v["accuracy"] for k, v in record["conditions"].items()}, flush=True)
    path = OUT / f"seed{seed}_predictions.npz"
    np.savez_compressed(path, **arrays)
    return {"models": rows, "predictions_sha256": file_digest(path, "sha256")}


def compare(queue):
    rows = load_json(SE_STUDY / "resnet_se_ratios.json")["rows"]
    for seed in SEEDS[1:]:
        queue.run(f"E43_eca_seed{seed}", "eca32", seed=seed)
    queue.run("E43_psafm_seed42", "psafm32")
    data = CifarData("cpu")
    images = data.images[data.val].float() / 255
    rng = torch.Generator().manual_seed(PERTURBATION_SEED)
    noise = torch.randn(images.shape, generator=rng)
    centers = torch.randint(6, 27, (len(images), 2), generator=rng)
    variants = {f"{kind}_{size}": transform(images, kind, size, noise, centers).cuda() for kind, size in CONDITIONS}

    def names_for(seed):
        return {"no_attention": rows[str(seed)]["runs"]["no_se"]["run"],
                "ECA": RUNS["ECA"] if seed == 42 else f"E43_eca_seed{seed}",
                "SE8": rows[str(seed)]["runs"]["se8"]["run"],
                "PSAFM": f"E43_psafm_seed{seed}"}

    results = {"42": evaluate(42, names_for(42), data, variants)}
    pilot = results["42"]["models"]["PSAFM"]["conditions"]
    # Continue when the clean score improves meaningfully or there is a clear occlusion benefit.
    advances = pilot["clean_0"]["delta_pp"] >= .25 or (
        pilot["clean_0"]["delta_pp"] >= -.25 and pilot["occlusion_12"]["delta_pp"] >= 1.0)
    screening = {"advance": advances, "clean_delta_pp": pilot["clean_0"]["delta_pp"],
                 "occlusion_12_delta_pp": pilot["occlusion_12"]["delta_pp"],
                 "rule": "Clean >= +0.25 pp, or clean >= -0.25 pp and 12x12 occlusion >= +1.0 pp."}
    write_json(OUT / "pilot_seed42.json", {"decision": screening, **results["42"]})
    queue.stage("PSAFM pilot", screening)
    for seed in SEEDS[1:]:
        names = names_for(seed)
        if advances:
            queue.run(names["PSAFM"], "psafm32", seed=seed)
        else:
            del names["PSAFM"]
        results[str(seed)] = evaluate(seed, names, data, variants)
    effects = {}
    for key in ("ECA", "SE8", "PSAFM"):
        effects[key] = {}
        for condition in variants:
            changes = [row["models"][key]["conditions"][condition]["delta_pp"] for row in results.values()
                       if key in row["models"]]
            effects[key][condition] = {"values_pp": changes, "mean_pp": statistics.mean(changes),
                                       "sample_sd_pp": statistics.stdev(changes) if len(changes) > 1 else None,
                                       "wins": sum(value > 0 for value in changes)}
    with (OUT / "validation_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "attention", "condition", "accuracy", "delta_pp", "corrected", "new_errors", "ci_low_pp", "ci_high_pp"))
        for seed, result in results.items():
            for key, row in result["models"].items():
                for condition, score in row["conditions"].items():
                    writer.writerow((seed, key, condition, *(score[name] for name in ("accuracy", "delta_pp", "corrected", "new_errors")),
                                     *score["paired_bootstrap_95_pp"]))
    write_json(OUT / "evidence.json", {"split_sha256": data.split_sha256, "validation_count": len(data.val),
               "psafm_pilot": screening, "effects_vs_no_attention": effects, "seeds": results,
               "precision": "GPU float32 validation and CUDA-event forward only latency",
               "occlusion": {"seed": PERTURBATION_SEED, "sizes": [8, 12], "fill_rgb": .5},
               "psafm": {"source": "https://doi.org/10.1371/journal.pone.0357958", "lambda": .0001,
                         "location": "after each residual stage", "pointwise_pool": 1}})


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    queue = Queue(additional_interaction=False)
    queue.path = OUT / "training_status.json"
    run_after_study(queue, E35 / "training_status.json", "waiting_for_E35", True, compare)
