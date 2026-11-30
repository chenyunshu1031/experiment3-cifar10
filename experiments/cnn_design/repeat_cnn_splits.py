"""Repeat CNN architecture comparisons on independently stratified splits."""
from src.paths import best_checkpoint
import msvcrt
import statistics
import subprocess
import sys

import numpy as np

from experiments.cnn_design.compare_cnn_designs import DESIGNS, EPOCHS
from experiments.training_optimization.run_training import BASE, ROOT, RESULTS, best_at, metrics, write_json
from src.paths import ARCHIVE, DATA
from src.data.prepare_data import file_digest, load_json
from src.data.prepare_data import make_splits, read_verified_batches, training_statistics, validate_splits

OUT = RESULTS / "E27_cnn_split_repeats"
SEEDS = (20261125, 20261126)
MODELS = {"baseline": BASE, "four_stages": "E25_four_stages_seed42", "wide": "E25_wide_seed42"}


def save_frozen(path, value):
    if path.exists() and load_json(path) != value:
        raise ValueError(f"Frozen split artifact differs: {path}")
    if not path.exists():
        write_json(path, value)


def prepare_split(seed, images, labels, original, audit):
    folder = OUT / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    indices = make_splits(labels, seed)
    counts = validate_splits(indices, labels)
    split_path = folder / "cifar10_split_v1.json"
    save_frozen(split_path, dict(original, seed=seed, indices=indices))
    save_frozen(folder / "cifar10_audit_v1.json", dict(
        audit, split_sha256=file_digest(split_path, "sha256"),
        per_class=counts | {"test": [1000] * 10},
        training_rgb_statistics=training_statistics(images, indices["train"]),
    ))
    return folder


def checked_best(run, indices, source_labels, expected):
    folder = RESULTS / run
    summary = load_json(folder / "summary.json")
    rows = metrics(run)
    best = best_at(run, EPOCHS)
    assert summary["config"] == expected and summary["reload_verified"]
    assert [row["epoch"] for row in rows] == list(range(1, EPOCHS + 1))
    assert all((row["train_n"], row["val_n"]) == (45000, 4000) for row in rows)
    assert best["best_epoch"] == summary["best_epoch"] and best["val_accuracy"] == summary["best_val"]["accuracy"]
    assert file_digest(best_checkpoint(folder), "sha256") == summary["best_sha256"]
    with np.load(folder / "val_predictions.npz") as data:
        labels, logits = data["labels"], data["logits"]
        assert np.array_equal(data["indices"], indices) and np.array_equal(labels, source_labels[indices])
        assert logits.shape == (4000, 10) and np.isfinite(logits).all()
        assert (logits.argmax(1) == labels).mean() == best["val_accuracy"]
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "training_queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        compare()


def compare():
    images, labels = read_verified_batches(ARCHIVE)
    original = load_json(DATA / "cifar10_split_v1.json")
    audit = load_json(DATA / "cifar10_audit_v1.json")
    common = load_json(RESULTS / BASE / "config.json")
    folders = {original["seed"]: DATA}
    for seed in SEEDS:
        folders[seed] = prepare_split(seed, images, labels, original, audit)
    del images
    result = {"split_seeds": list(folders), "training_seed": common["seed"], "epochs_per_model": EPOCHS,
              "scope": "selection-validation only; score differences paired within each split", "splits": {}}
    for seed, folder in folders.items():
        split = load_json(folder / "cifar10_split_v1.json")
        split_audit = load_json(folder / "cifar10_audit_v1.json")
        indices = split["indices"]["val_select"]
        record = {"val_overlap_with_original": len(set(indices) & set(original["indices"]["val_select"])),
                  "models": {}}
        result["splits"][str(seed)] = record
        for key, original_run in MODELS.items():
            run = original_run
            expected = dict(common, split_sha256=split_audit["split_sha256"],
                            normalization=split_audit["training_rgb_statistics"])
            if key != "baseline":
                expected["cnn_widths"] = DESIGNS[key]
            if seed != original["seed"]:
                run = f"E27_split{seed}_{key}_seed42"
                output = RESULTS / run
                output.mkdir(exist_ok=True)
                args = [sys.executable, "-u", "-m", "src.training.train", "--run-dir", str(output),
                        "--split-dir", str(folder)]
                if key != "baseline":
                    args.extend(["--cnn-widths", *map(str, DESIGNS[key])])
                if not (output / "summary.json").is_file():
                    if any((output / name).is_file() for name in ("last.pt", "last.previous.pt")):
                        args.append("--resume")
                    with output.with_name(f"{output.name}.console.log").open("a", encoding="utf-8") as log:
                        subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            row = checked_best(run, indices, labels, expected)
            record["models"][key] = row
            write_json(OUT / "evidence.json", result)
            print(f"{seed} {key}: {row['val_accuracy']:.3%}", flush=True)
        models = record["models"]
        record["four_minus_baseline_pp"] = 100 * (models["four_stages"]["val_accuracy"] - models["baseline"]["val_accuracy"])
        record["four_minus_wide_pp"] = 100 * (models["four_stages"]["val_accuracy"] - models["wide"]["val_accuracy"])
    result["mean_paired_differences_pp"] = {
        key: statistics.mean(group[key] for group in result["splits"].values())
        for key in ("four_minus_baseline_pp", "four_minus_wide_pp")
    }
    write_json(OUT / "evidence.json", result)


if __name__ == "__main__":
    main()
