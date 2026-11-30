"""Compare five training augmentations on the same pretrained EfficientNet-B0."""
import argparse
import csv
import msvcrt
import time

import numpy as np
import torch

from src.evaluation.calibration import scores
from experiments.training_optimization.compare_transfer_optimization import REFERENCE, accuracy_run, launch, validate_common_protocol
from experiments.robustness.inference_studies import PERTURBATION_SEED, transform
from src.evaluation.metrics import accuracy_summary
from src.inference.prediction import model_bundle, predict
from experiments.training_optimization.run_training import Queue, RESULTS, summary_in, write_json
from src.data.dataset import CifarData
from src.data.prepare_data import file_digest, load_json


OUT = RESULTS / "E37_transfer_augmentation"
RUNS = {
    "basic": REFERENCE,
    "erase": "E37_erase_seed42",
    "cutmix": "E37_cutmix_seed42",
    "mixup": "E37_mixup_seed42",
    "randaugment": "E37_randaugment_seed42",
}


def predictions(name, images, masked):
    bundle = model_bundle(name, "cuda")
    return predict(bundle, images).cpu(), predict(bundle, masked).cpu()


def describe(logits, labels, cat, dog):
    assert torch.isfinite(logits).all()
    summary = accuracy_summary(logits, labels)
    predicted = logits.argmax(1)
    confidence = logits.double().softmax(1).max(1).values
    matrix = torch.bincount(10 * labels + predicted, minlength=100).reshape(10, 10)
    assert int(matrix.trace()) == summary["correct"]
    quality = scores(logits.double(), labels, 1.0)
    return dict(summary, confusion=matrix.tolist(), nll=quality["nll"], ece_15=quality["ece_15"],
                brier=quality["brier"], cat_to_dog=int(matrix[cat, dog]), dog_to_cat=int(matrix[dog, cat]),
                high_confidence_errors=int(((predicted != labels) & (confidence >= .9)).sum()))


def paired(logits, reference, labels):
    current = logits.argmax(1) == labels
    baseline = reference.argmax(1) == labels
    corrected = int((current & ~baseline).sum())
    new_errors = int((~current & baseline).sum())
    return {"corrected": corrected, "new_errors": new_errors,
            "delta_pp": 100 * (corrected - new_errors) / len(labels)}


def compare(queue):
    reference = summary_in(REFERENCE)["config"]
    data = CifarData("cpu")
    assert reference["split_sha256"] == data.split_sha256
    labels = data.labels[data.val]
    cat, dog = (data.classes.index(name) for name in ("cat", "dog"))
    images = data.images[data.val].float() / 255
    rng = torch.Generator().manual_seed(PERTURBATION_SEED)
    noise = torch.randn(images.shape, generator=rng)
    centers = torch.randint(6, 27, (len(images), 2), generator=rng)
    masked = transform(images, "occlusion", 12, noise, centers).to("cuda")
    images = images.to("cuda")
    rows = {}
    baseline_clean, baseline_masked = predictions(REFERENCE, images, masked)
    for augment, name in RUNS.items():
        if name != REFERENCE:
            launch(queue, name, augment=augment)
        validate_common_protocol(name, reference, {"augment", "augmentation_detail"})
        summary = summary_in(name)
        assert summary["config"]["augment"] == augment
        clean, covered = (baseline_clean, baseline_masked) if name == REFERENCE else predictions(name, images, masked)
        output = OUT / f"{augment}_val_predictions.npz"
        np.savez_compressed(output, indices=data.val.numpy(), labels=labels.numpy(), clean_logits=clean.numpy(),
                            occlusion_logits=covered.numpy(), occlusion_centers=centers.numpy())
        row = dict(accuracy_run(name), clean_fp32=describe(clean, labels, cat, dog),
                   occlusion_fp32=describe(covered, labels, cat, dog),
                   clean_paired=paired(clean, baseline_clean, labels),
                   occlusion_paired=paired(covered, baseline_masked, labels),
                   use=summary["config"].get("augmentation_detail"),
                   weights_sha256=summary["best_sha256"], predictions_sha256=file_digest(output, "sha256"))
        rows[augment] = row
        write_json(OUT / "completed_arms.json", rows)
    order = sorted(rows, key=lambda key: (-rows[key]["val_accuracy"], rows[key]["val_loss"]))
    with (OUT / "validation_comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("augmentation", "best_epoch", "select_accuracy_amp", "clean_accuracy_fp32",
                         "occlusion_accuracy_fp32", "clean_delta_pp", "occlusion_delta_pp", "clean_nll", "clean_ece",
                         "cat_to_dog", "dog_to_cat", "high_confidence_errors", "train_eval_seconds"))
        for key in order:
            row = rows[key]
            clean = row["clean_fp32"]
            writer.writerow((key, row["best_epoch"], row["val_accuracy"], clean["accuracy"],
                             row["occlusion_fp32"]["accuracy"], row["clean_paired"]["delta_pp"],
                             row["occlusion_paired"]["delta_pp"], clean["nll"], clean["ece_15"], clean["cat_to_dog"],
                             clean["dog_to_cat"], clean["high_confidence_errors"], row["seconds"]))
    write_json(OUT / "evidence.json", {
        "scope": "Seed 42, same pretrained EfficientNet-B0, original split and optimizer, 12 epochs. Validation only.",
        "occlusion": {"size": 12, "fill": .5, "seed": PERTURBATION_SEED},
        "class_names": data.classes, "runs": rows, "rank_by_clean_validation_amp": order,
    })


def run_after_study(queue, previous_status, waiting_state, wait, action):
    with (RESULTS / "training_queue.lock").open("a+b") as lock:
        while True:
            if (RESULTS / "pause_requested").exists():
                queue.update("paused")
                return
            if wait and (not previous_status.is_file() or
                         load_json(previous_status)["state"] not in ("complete", "failed")):
                queue.update(waiting_state)
                time.sleep(30)
                continue
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                if not wait:
                    raise
                queue.update("waiting_for_gpu")
                time.sleep(30)
            else:
                break
        try:
            action(queue)
        except Exception as error:
            queue.update("failed", error=error)
            raise
        queue.update("complete")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-for-optimization", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    queue = Queue(additional_interaction=False)
    queue.path = OUT / "training_status.json"
    prior = RESULTS / "E36_transfer_optimization" / "training_status.json"
    run_after_study(queue, prior, "waiting_for_E36", args.wait_for_optimization, compare)


if __name__ == "__main__":
    main()
