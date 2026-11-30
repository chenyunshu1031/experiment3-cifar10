import csv
import hashlib
import json
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parent / "results"
SPLIT = RESULTS.parent.parent / "02 环境与数据" / "data" / "cifar10_split_v1.json"
STAGES = {"E01/E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09", "E10", "E11",
          "E12/E13/E14", "E15", "E18"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(status):
    expected = set(STAGES)
    if status["additional_interaction"]:
        expected.add("E10_repeat")
    if set(status["completed"]) != expected:
        raise ValueError("Queue completed without evidence for all expected stages")
    split_hash = hashlib.sha256(SPLIT.read_bytes()).hexdigest()
    val = read(SPLIT)["indices"]["val_select"]
    n_full = 0
    for run, expected_run in status["runs"].items():
        folder = RESULTS / run
        config = read(folder / "config.json")
        with (folder / "metrics.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if config["split_sha256"] != split_hash or len(rows) != expected_run["epochs"]:
            raise ValueError(f"Split fingerprint or train length mismatch: {run}")
        if any(int(row["epoch"]) != i or int(row["train_n"]) != 45000 or int(row["val_n"]) != 4000
               for i, row in enumerate(rows, 1)):
            raise ValueError(f"Incomplete training or validation epoch: {run}")
        best = max(rows, key=lambda r: (float(r["val_accuracy"]), -float(r["val_loss"]), -int(r["epoch"])))
        if int(best["epoch"]) != expected_run["best_epoch"] or float(best["val_accuracy"]) != expected_run["val_accuracy"]:
            raise ValueError(f"Unexpected best validation metric: {run}")
        if len(rows) == config["epochs"]:
            summary = read(folder / "summary.json")
            if summary["config"] != config or summary["best_epoch"] != int(best["epoch"]) or not summary["reload_verified"]:
                raise ValueError(f"Wrong result summary or best checkpoint: {run}")
            if hashlib.sha256((folder / "best.pt").read_bytes()).hexdigest() != summary["best_sha256"]:
                raise ValueError(f"Best-weight SHA256 mismatch: {run}")
            with np.load(folder / "val_predictions.npz") as result:
                if not np.array_equal(result["indices"], val) or result["logits"].shape != (4000, 10):
                    raise ValueError(f"Wrong validation predictions: {run}")
                accuracy = (result["logits"].argmax(1) == result["labels"]).mean()
                if not np.isfinite(result["logits"]).all() or accuracy != float(best["val_accuracy"]):
                    raise ValueError(f"Prediction accuracy mismatch: {run}")
            n_full += 1
    return {"verified_runs": len(status["runs"]), "full_trainings_with_reloaded_predictions": n_full,
            "winner": status["decisions"]["E15"], "verified_stages": sorted(expected)}


def main():
    status = read(RESULTS / "training_queue_status.json")
    if status["state"] == "complete":
        result = verify(status)
        (RESULTS / "training_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return
    active = status.get("active") or {}
    progress = {"state": status["state"], "error": status.get("error"), "completed": status["completed"],
                "run": active.get("run"), "target": active.get("target_epoch")}
    if active:
        path = RESULTS / active["run"] / "metrics.csv"
        if path.is_file():
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            if rows:
                progress.update(epoch=int(rows[-1]["epoch"]), best_val_accuracy=max(float(x["val_accuracy"]) for x in rows),
                                last_epoch_seconds=float(rows[-1]["seconds"]))
    print(json.dumps(progress, ensure_ascii=False))


if __name__ == "__main__":
    main()
