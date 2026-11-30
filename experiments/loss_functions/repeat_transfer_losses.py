"""Compare cross-entropy and label smoothing on paired training seeds."""
from src.paths import best_checkpoint
import csv
import statistics

import numpy as np
import torch

from experiments.data_augmentation.compare_transfer_augmentation import describe, paired, run_after_study
from experiments.loss_functions.compare_transfer_losses import ARMS, OUT as E38
from experiments.training_optimization.compare_transfer_optimization import REFERENCE, accuracy_run, launch, validate_common_protocol
from src.inference.prediction import model_bundle, predict
from experiments.training_optimization.run_training import Queue, RESULTS, summary_in, write_json
from src.data.dataset import CifarData
from src.data.prepare_data import file_digest, load_json


OUT = RESULTS / "E41_transfer_loss_repeats"
SEEDS = (42, 2026, 3407)
LOSSES = ("cross_entropy", "label_smoothing")


def run_name(seed, loss):
    if seed == 42:
        return ARMS[loss][0]
    tag = {"cross_entropy": "ce", "label_smoothing": "smoothing005"}[loss]
    return f"E41_{tag}_seed{seed}"


def compare(queue):
    source = load_json(E38 / "evidence.json")["runs"]
    for seed in SEEDS[1:]:
        for loss in LOSSES:
            name = run_name(seed, loss)
            launch(queue, name, seed=seed, **ARMS[loss][1])
            validate_common_protocol(name, summary_in(ARMS[loss][0])["config"], {"seed"})
            assert summary_in(name)["config"]["seed"] == seed

    data = CifarData("cpu")
    assert data.split_sha256 == summary_in(REFERENCE)["config"]["split_sha256"]
    labels = data.labels[data.val]
    cat, dog = [data.classes.index(name) for name in ("cat", "dog")]
    images = (data.images[data.val].float() / 255).to("cuda")
    results = {}
    for seed in SEEDS:
        arms, logits = {}, {}
        for loss in LOSSES:
            run = run_name(seed, loss)
            if seed == 42:
                predictions = E38 / f"{loss}_val_predictions.npz"
                digest = source[loss]["checkpoint_sha256"]
                assert file_digest(predictions, "sha256") == source[loss]["predictions_sha256"]
                assert digest == file_digest(best_checkpoint(RESULTS / run), "sha256")
                with np.load(predictions) as arrays:
                    assert np.array_equal(arrays["indices"], data.val.numpy())
                    assert np.array_equal(arrays["labels"], labels.numpy())
                    logits[loss] = torch.from_numpy(arrays["logits"])
            else:
                bundle = model_bundle(run, "cuda")
                digest = bundle[-1]
                logits[loss] = predict(bundle, images).cpu()
                predictions = OUT / f"{loss}_seed{seed}_val_predictions.npz"
                np.savez_compressed(predictions, indices=data.val.numpy(), labels=labels.numpy(),
                                    logits=logits[loss].numpy())
            arms[loss] = dict(accuracy_run(run), checkpoint_sha256=digest,
                              predictions_sha256=file_digest(predictions, "sha256"),
                              validation=describe(logits[loss], labels, cat, dog))
        result = paired(logits["label_smoothing"], logits["cross_entropy"], labels)
        left, right = [arms[key]["validation"] for key in LOSSES]
        assert right["correct"] - left["correct"] == result["corrected"] - result["new_errors"]
        results[str(seed)] = {"arms": arms, "paired": result,
                              "ece_delta_pp": 100 * (right["ece_15"] - left["ece_15"]),
                              "nll_delta": right["nll"] - left["nll"]}
    with (OUT / "validation_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "loss", "accuracy_fp32", "ece_15", "nll", "brier", "cat_to_dog", "dog_to_cat"))
        for seed, row in results.items():
            for loss, arm in row["arms"].items():
                value = arm["validation"]
                writer.writerow((seed, loss, *(value[k] for k in ("accuracy", "ece_15", "nll", "brier", "cat_to_dog", "dog_to_cat"))))
    deltas = [row["paired"]["delta_pp"] for row in results.values()]
    write_json(OUT / "evidence.json", {
        "scope": "Identical 12-epoch EfficientNet-B0 protocol, the same selection validation split, no official test.",
        "split_sha256": data.split_sha256, "results": results,
        "accuracy_delta_mean_pp": statistics.mean(deltas), "accuracy_delta_sample_sd_pp": statistics.stdev(deltas),
        "wins": sum(x > 0 for x in deltas), "ties": deltas.count(0),
        "new_seed_accuracy_delta_mean_pp": statistics.mean(deltas[1:]),
        "mean_ece_delta_pp": statistics.mean(row["ece_delta_pp"] for row in results.values()),
    })


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    queue = Queue(additional_interaction=False)
    queue.path = OUT / "training_status.json"
    run_after_study(queue, E38 / "training_status.json", "waiting_for_E38", True, compare)
