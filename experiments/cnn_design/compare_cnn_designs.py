"""Compare custom CNN stages on the frozen validation split."""
from src.paths import best_checkpoint

import msvcrt
import subprocess
import sys

import numpy as np

from experiments.training_optimization.run_training import BASE, ROOT, RESULTS, best_at, metrics, write_json
from src.paths import DATA
from src.data.prepare_data import file_digest, load_json


DESIGNS = {
    "two_stages": [32, 128],
    "baseline": [32, 64, 128],
    "four_stages": [32, 64, 128, 128],
    "narrow": [24, 48, 96],
    "wide": [48, 96, 192],
}
OUTPUT = RESULTS / "E25_cnn_design"
EPOCHS = 60


def architecture_cost(widths):
    """Count learned parameters and conv/linear MACs for one 32×32 image."""
    incoming, edge = 3, 32
    parameters = macs = 0
    for width in widths:
        kernels = 9 * (incoming * width + width * width)
        parameters += kernels + 4 * width
        macs += edge * edge * kernels
        incoming = width
        edge //= 2
    return parameters + incoming * 10 + 10, macs + incoming * 10, edge


def compare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    baseline = load_json(RESULTS / BASE / "config.json")
    split_file = DATA / "cifar10_split_v1.json"
    if file_digest(split_file, "sha256") != baseline["split_sha256"]:
        raise ValueError("Validation split differs from E01")
    split = load_json(split_file)["indices"]["val_select"]
    report = {
        "scope": "frozen selection validation split; no official test inference",
        "candidate_widths": DESIGNS,
        "common_config": baseline,
        "mac_scope": "single 32×32 image; convolution and linear multiply-accumulates only",
        "rows": {},
    }
    labels = None
    hits = {}
    for design, widths in DESIGNS.items():
        run = BASE if design == "baseline" else f"E25_{design}_seed42"
        folder = RESULTS / run
        expected = baseline if design == "baseline" else dict(baseline, cnn_widths=widths)
        if (folder / "config.json").is_file() and load_json(folder / "config.json") != expected:
            raise ValueError(f"Training protocol mismatch: {run}")
        if design != "baseline" and not (folder / "summary.json").is_file():
            folder.mkdir(parents=True, exist_ok=True)
            args = [sys.executable, "-u", "-m", "src.training.train", "--run-dir", str(folder),
                    "--cnn-widths", *map(str, widths)]
            if any((folder / file).is_file() for file in ("last.pt", "last.previous.pt")):
                args.append("--resume")
            with folder.with_name(f"{folder.name}.console.log").open("a", encoding="utf-8") as log:
                subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        summary = load_json(folder / "summary.json")
        if summary["config"] != expected or not summary["reload_verified"]:
            raise ValueError(f"Training or weight reload mismatch: {run}")
        rows = metrics(run)
        if [r["epoch"] for r in rows] != list(range(1, EPOCHS + 1)) or any(
            (r["train_n"], r["val_n"]) != (45000, 4000) for r in rows
        ):
            raise ValueError(f"Incomplete training trace: {run}")
        row = best_at(run, EPOCHS)
        if row["best_epoch"] != summary["best_epoch"] or row["val_accuracy"] != summary["best_val"]["accuracy"]:
            raise ValueError(f"Best checkpoint and trace differ: {run}")
        best = best_checkpoint(folder)
        if best.is_file() and file_digest(best, "sha256") != summary["best_sha256"]:
            raise ValueError(f"Best weight fingerprint differs: {run}")
        with np.load(folder / "val_predictions.npz") as predictions:
            truth, logits = predictions["labels"], predictions["logits"]
            if labels is None:
                labels = truth.copy()
            if (not np.array_equal(predictions["indices"], split) or not np.array_equal(truth, labels)
                    or logits.shape != (len(split), 10) or not np.isfinite(logits).all()):
                raise ValueError(f"Validation prediction data differ: {run}")
            hits[design] = logits.argmax(1) == truth
            if hits[design].mean() != row["val_accuracy"]:
                raise ValueError(f"Validation accuracy could not be reproduced: {run}")
        parameters, macs, edge = architecture_cost(widths)
        if parameters != summary["parameter_count"]:
            raise ValueError(f"Layer parameter count differs: {run}")
        report["rows"][design] = dict(row, widths=widths, parameters=summary["parameter_count"],
                                      peak_allocated_mib=summary["peak_allocated_mib"],
                                      best_sha256=summary["best_sha256"], conv_linear_macs=macs,
                                      pre_head_grid_edge=edge)
        write_json(OUTPUT / "evidence.json", report)
        print(f"{design}: {row['val_accuracy']:.3%}", flush=True)
    report["selected"] = min(report["rows"], key=lambda key: (
        -report["rows"][key]["val_accuracy"], report["rows"][key]["val_loss"],
        report["rows"][key]["parameters"], key,
    ))
    baseline_hits = hits["baseline"]
    for design, row in report["rows"].items():
        correct = hits[design]
        row["against_baseline"] = {"new_correct": int((correct & ~baseline_hits).sum()),
                                   "new_wrong": int((~correct & baseline_hits).sum())}
    report["min_macs_at_baseline_accuracy"] = min(
        (key for key, row in report["rows"].items()
         if row["val_accuracy"] >= report["rows"]["baseline"]["val_accuracy"]),
        key=lambda key: report["rows"][key]["conv_linear_macs"],
    )
    write_json(OUTPUT / "evidence.json", report)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "training_queue.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise SystemExit(f"Another training queue is active: {exc}") from exc
        compare()
