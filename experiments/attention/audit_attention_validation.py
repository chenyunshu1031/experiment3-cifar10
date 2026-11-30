"""Re-evaluate the five E35 checkpoints on the same clean and occluded validation images."""
import csv

import numpy as np
import torch

from experiments.attention.compare_attention_backbones import compare_model_group
from experiments.attention.compare_attention_variants import RUNS
from experiments.data_augmentation.compare_transfer_augmentation import describe, paired
from experiments.robustness.inference_studies import PERTURBATION_SEED, transform
from src.inference.prediction import model_bundle, predict
from experiments.training_optimization.run_training import RESULTS, write_json
from src.data.dataset import CifarData
from src.data.prepare_data import file_digest


OUT = RESULTS / "E35_attention_variants"
CONDITIONS = (("clean", 0), ("occlusion", 8), ("occlusion", 12))


def paired_interval(current, reference, labels):
    delta = (current.argmax(1) == labels).numpy().astype(np.int8) - (reference.argmax(1) == labels).numpy()
    y = labels.numpy()
    rng = np.random.default_rng(42)
    draws = sum(rng.choice(delta[y == category], (15000, int((y == category).sum()))).sum(axis=1)
                for category in np.unique(y))
    return (np.quantile(draws, [.025, .975]) * 100 / len(y)).tolist()


def main():
    checked = compare_model_group(RUNS)
    data = CifarData("cpu")
    assert data.split_sha256 == checked["no_attention"][1]["split_sha256"]
    labels = data.labels[data.val]
    assert np.array_equal(checked["no_attention"][2], data.val.numpy())
    assert np.array_equal(checked["no_attention"][3], labels.numpy())
    cat, dog = [data.classes.index(name) for name in ("cat", "dog")]
    images = data.images[data.val].float() / 255
    rng = torch.Generator().manual_seed(PERTURBATION_SEED)
    noise = torch.randn(images.shape, generator=rng)
    centers = torch.randint(6, 27, (len(images), 2), generator=rng)
    matrices = {"indices": data.val.numpy(), "labels": labels.numpy(), "occlusion_centers": centers.numpy()}
    variants = [(f"{kind}_{size}", transform(images, kind, size, noise, centers).cuda()) for kind, size in CONDITIONS]
    evidence, reference = {}, {}
    for key, run in RUNS.items():
        bundle = model_bundle(run, "cuda")
        assert bundle[-1] == checked[key][0]["checkpoint_sha256"]
        conditions = {}
        for kind, variant in variants:
            values = predict(bundle, variant).cpu()
            if key == "no_attention":
                reference[kind] = values
            results = describe(values, labels, cat, dog)
            pair = paired(values, reference[kind], labels)
            conditions[kind] = {
                "accuracy": results["accuracy"], "nll": results["nll"], "ece_15": results["ece_15"],
                "cat_to_dog": results["cat_to_dog"], "dog_to_cat": results["dog_to_cat"],
                "paired_vs_no_attention": pair,
                "stratified_paired_bootstrap_95_pp": paired_interval(values, reference[kind], labels),
            }
            matrices[f"{key}_{kind}_logits"] = values.numpy()
        evidence[key] = {"run": run, "checkpoint_sha256": bundle[-1], "conditions": conditions}
        print(key, {c: row["accuracy"] for c, row in conditions.items()}, flush=True)
    arrays = OUT / "shared_occlusion_predictions.npz"
    np.savez_compressed(arrays, **matrices)
    write_json(OUT / "shared_occlusion_audit.json", {
        "split_sha256": data.split_sha256, "n": len(labels), "precision": "GPU float32", "training_seed": 42,
        "occlusion": {"seed": PERTURBATION_SEED, "sizes": [8, 12], "fill_rgb": .5},
        "prediction_sha256": file_digest(arrays, "sha256"), "models": evidence,
    })
    with (OUT / "shared_occlusion_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("attention", "condition", "accuracy", "vs_no_attention_pp", "ci_low_pp", "ci_high_pp", "cat_to_dog", "dog_to_cat"))
        for key, info in evidence.items():
            for condition, result in info["conditions"].items():
                writer.writerow((key, condition, result["accuracy"], result["paired_vs_no_attention"]["delta_pp"],
                                 *result["stratified_paired_bootstrap_95_pp"], result["cat_to_dog"], result["dog_to_cat"]))


if __name__ == "__main__":
    main()
