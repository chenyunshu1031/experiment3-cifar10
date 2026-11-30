"""Complete the paired ResNet SE study and a separate scratch EfficientNet comparison."""
import msvcrt
import statistics

import numpy as np

from experiments.training_optimization.run_training import FULL, RESULTS, Queue, best_at, metrics, summary_in, write_json


OUT = RESULTS / "E33_E34_attention_backbones"


def read_completed(run):
    history = metrics(run)
    assert [row["epoch"] for row in history] == list(range(1, FULL + 1)), run
    assert all((row["train_n"], row["val_n"]) == (45000, 4000) for row in history), run
    best = best_at(run)
    summary = summary_in(run)
    assert summary["best_epoch"] == best["best_epoch"] and summary["reload_verified"], run
    assert summary["best_val"]["accuracy"] == best["val_accuracy"], run
    with np.load(RESULTS / run / "val_predictions.npz") as file:
        ids, labels, logits = (file[key] for key in ("indices", "labels", "logits"))
    assert ids.shape == labels.shape == (4000,) and logits.shape == (4000, 10), run
    assert np.isfinite(logits).all(), run
    correct = logits.argmax(1) == labels
    assert correct.mean() == best["val_accuracy"], run
    result = dict(best, parameters=summary["parameter_count"], checkpoint_sha256=summary["best_sha256"],
                  validation_correct=int(correct.sum()), peak_memory_mib=summary["peak_allocated_mib"])
    return result, summary["config"], ids, labels, correct, [row["learning_rate"] for row in history]


def compare_model_group(runs):
    results = {key: read_completed(run) for key, run in runs.items()}
    reference = next(iter(results.values()))
    protocol = {k: v for k, v in reference[1].items() if k not in ("model", "attention_reduction")}
    for row, config, ids, labels, _, lr in results.values():
        assert protocol == {k: v for k, v in config.items() if k not in ("model", "attention_reduction")}, row["run"]
        assert np.array_equal(reference[2], ids) and np.array_equal(reference[3], labels), row["run"]
        assert lr == reference[5], row["run"]
    return results


def paired_change(results, candidate, reference):
    a, b = results[candidate][4], results[reference][4]
    better = int((a & ~b).sum())
    worse = int((~a & b).sum())
    return {"corrected": better, "new_errors": worse, "difference_pp": 100 * (better - worse) / len(a)}


def complete_work(queue):
    from experiments.training_optimization.run_training import RESNET, SEEDS
    from src.data.prepare_data import load_json

    prior = load_json(RESULTS / "milestone_E07_E18_E15.json")["E10_repeat"]["runs"]
    attention = {"no_se": prior["R00"], "se16": prior["R10"],
                 "se8": ["E09_SE8_seed42", *(f"E33_SE8_seed{seed}" for seed in SEEDS[1:])]}
    scratch = {"resnet18": RESNET,
               "efficientnet_native_se": "E34_efficient32_seed42",
               "efficientnet_no_se": "E34_efficient32_no_se_seed42"}
    queue.run(attention["se8"][0], "se32", attention_reduction=8)
    for model, key in (("efficient32", "efficientnet_native_se"), ("efficient32_no_se", "efficientnet_no_se")):
        queue.run(scratch[key], model)
    scratch_results = compare_model_group(scratch)
    write_json(OUT / "scratch_backbones.json", {
        "scope": "Seed 42, 32x32, random initialization, identical 60-epoch validation protocol. EfficientNet first stride 1.",
        "runs": {key: value[0] for key, value in scratch_results.items()},
        "vs_resnet18": paired_change(scratch_results, "efficientnet_native_se", "resnet18"),
        "native_se_effect": paired_change(scratch_results, "efficientnet_native_se", "efficientnet_no_se"),
    })
    for seed, run in zip(SEEDS[1:], attention["se8"][1:]):
        queue.run(run, "se32", seed=seed, attention_reduction=8)
    rows = {}
    for i, seed in enumerate(SEEDS):
        results = compare_model_group({key: runs[i] for key, runs in attention.items()})
        assert results["se8"][1]["attention_reduction"] == 8
        assert results["se16"][1].get("attention_reduction", 16) == 16
        assert results["no_se"][1]["model"] == "resnet32"
        rows[str(seed)] = {"runs": {key: value[0] for key, value in results.items()},
                           "se8_minus_no_se": paired_change(results, "se8", "no_se"),
                           "se8_minus_se16": paired_change(results, "se8", "se16"),
                           "se16_minus_no_se": paired_change(results, "se16", "no_se")}
    means = {}
    for key in ("se8_minus_no_se", "se8_minus_se16", "se16_minus_no_se"):
        values = [row[key]["difference_pp"] for row in rows.values()]
        means[key] = {"mean_pp": statistics.mean(values), "sd_pp": statistics.stdev(values),
                      "wins": sum(value > 0 for value in values)}
    write_json(OUT / "resnet_se_ratios.json", {
        "scope": "No random erasing, same CIFAR split, 60 epochs per model, selection validation only.",
        "seeds": list(SEEDS), "rows": rows, "paired_summary": means,
    })


def main():
    OUT.mkdir(exist_ok=True)
    with (RESULTS / "training_queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        queue = Queue(additional_interaction=False)
        queue.path = OUT / "training_status.json"
        try:
            complete_work(queue)
        except Exception as error:
            queue.update("failed", error=error)
            raise
        queue.active = None
        queue.update("complete")


if __name__ == "__main__":
    main()
