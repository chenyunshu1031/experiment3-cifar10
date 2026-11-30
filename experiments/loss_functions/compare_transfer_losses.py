"""Compare three training losses on the same pretrained EfficientNet-B0."""
import argparse
import csv

import numpy as np
import torch

from experiments.data_augmentation.compare_transfer_augmentation import OUT as AUGMENTATION_DIR, describe, paired, run_after_study
from experiments.training_optimization.compare_transfer_optimization import REFERENCE, accuracy_run, hit_times, launch, validate_common_protocol
from src.inference.prediction import model_bundle, predict
from experiments.training_optimization.run_training import Queue, RESULTS, summary_in, write_json
from src.data.dataset import CifarData
from src.data.prepare_data import file_digest


OUT = RESULTS / "E38_transfer_losses"
ARMS = {
    "cross_entropy": (REFERENCE, {}),
    "label_smoothing": ("E38_smoothing005_seed42", {"label_smoothing": .05}),
    "focal": ("E38_focal2_seed42", {"focal_gamma": 2.0}),
}


def compare(queue):
    reference_config = summary_in(REFERENCE)["config"]
    data = CifarData("cpu")
    assert data.split_sha256 == reference_config["split_sha256"]
    labels = data.labels[data.val]
    cat, dog = (data.classes.index(name) for name in ("cat", "dog"))
    images = (data.images[data.val].float() / 255).to("cuda")
    reference_logits = predict(model_bundle(REFERENCE, "cuda"), images).cpu()
    rows = {}
    for loss, (name, options) in ARMS.items():
        if name != REFERENCE:
            launch(queue, name, **options)
        validate_common_protocol(name, reference_config, {"loss", "label_smoothing", "focal_gamma"})
        summary = summary_in(name)
        config = summary["config"]
        for key, value in options.items():
            assert config[key] == value
        validation_logits = (
            reference_logits if name == REFERENCE else predict(model_bundle(name, "cuda"), images).cpu()
        )
        predictions_file = OUT / f"{loss}_val_predictions.npz"
        np.savez_compressed(predictions_file, indices=data.val.numpy(), labels=labels.numpy(),
                            logits=validation_logits.numpy())
        rows[loss] = dict(
            accuracy_run(name), parameters=options, clean_fp32=describe(validation_logits, labels, cat, dog),
            paired_vs_cross_entropy=paired(validation_logits, reference_logits, labels),
            time_to_threshold=hit_times(name), checkpoint_sha256=summary["best_sha256"],
            predictions_sha256=file_digest(predictions_file, "sha256"),
        )
        write_json(OUT / "completed_arms.json", rows)
    order = sorted(rows, key=lambda key: (-rows[key]["val_accuracy"], rows[key]["val_loss"]))
    with (OUT / "validation_comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("loss", "best_epoch", "select_accuracy_amp", "clean_accuracy_fp32",
                         "vs_ce_delta_pp", "clean_nll", "clean_ece", "cat_to_dog", "dog_to_cat",
                         "high_confidence_errors", "train_eval_seconds"))
        for key in order:
            row = rows[key]
            clean = row["clean_fp32"]
            writer.writerow((key, row["best_epoch"], row["val_accuracy"], clean["accuracy"],
                             row["paired_vs_cross_entropy"]["delta_pp"], clean["nll"], clean["ece_15"],
                             clean["cat_to_dog"], clean["dog_to_cat"], clean["high_confidence_errors"], row["seconds"]))
    write_json(OUT / "evidence.json", {
        "scope": "Seed 42, ImageNet EfficientNet-B0, basic augmentation, same split and 12-epoch optimizer schedule.",
        "evaluation": "Clean validation only. Original labels and ordinary cross entropy for every arm.",
        "class_names": data.classes, "runs": rows, "rank_by_clean_validation_amp": order,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-for-augmentation", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    queue = Queue(additional_interaction=False)
    queue.path = OUT / "training_status.json"
    run_after_study(queue, AUGMENTATION_DIR / "training_status.json", "waiting_for_E37",
                    args.wait_for_augmentation, compare)


if __name__ == "__main__":
    main()
