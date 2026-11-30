import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from experiments.training_optimization.run_training import BASE, FULL, RESNET, RESULTS, SCREEN, TUNED, best_at, metrics, rank_key, replay_early_stop, summary_in, write_json


from src.paths import best_checkpoint
STAGES = ("E01/E02", "E12/E13/E14", "E03", "E04", "E05", "E06")


def compare_configs(first, second, changes):
    left, right = (summary_in(name)["config"] for name in (first, second))
    for name in changes:
        left.pop(name, None)
        right.pop(name, None)
    if left != right:
        raise ValueError(f"Training protocol differs unexpectedly: {first} and {second}")


def inspect_weight(name, record):
    folder = RESULTS / name
    path = best_checkpoint(folder) if record["file"] == "best.pt" else folder / record["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Checkpoint digest failed: {path}")
    rows = metrics(name)
    if record["val"]["accuracy"] != rows[record["epoch"] - 1]["val_accuracy"]:
        raise ValueError(f"Checkpoint validation record does not match the log: {path}")


def complete_summary(name, expected_epochs):
    value = summary_in(name)
    log = best_at(name, expected_epochs)
    if (value["epochs_completed"] != expected_epochs or value["best_epoch"] != log["best_epoch"]
            or value["best_val"]["accuracy"] != log["val_accuracy"] or not value["reload_verified"]):
        raise ValueError(f"Incomplete or unverified training: {name}")
    inspect_weight(name, {"file": "best.pt", "sha256": value["best_sha256"],
                          "epoch": value["best_epoch"], "val": value["best_val"]})
    return {"run": name, "epochs": expected_epochs, "best_epoch": value["best_epoch"],
            "val_accuracy": value["best_val"]["accuracy"], "val_loss": value["best_val"]["loss"],
            "seconds": value["elapsed_train_val_seconds"], "parameters": value["parameter_count"],
            "best_weights": str(best_checkpoint(RESULTS / name))}


def same_record(recorded, recomputed, time_key):
    left, right = dict(recorded), dict(recomputed)
    same_time = math.isclose(left.pop(time_key), right.pop(time_key), rel_tol=1e-12, abs_tol=1e-8)
    return same_time and left == right


def collect(status):
    phase = status["decisions"]
    compare_configs(BASE, RESNET, {"model"})
    architecture = [complete_summary(BASE, FULL), complete_summary(RESNET, FULL)]
    transfer = phase["E12/E13/E14"]
    random = transfer["matched_random"]["run"]
    random_all = transfer["random_all_tuned_separately"]["run"]
    compare_configs(TUNED, random, {"pretrained", "weight_sha256"})
    transfer_runs = []
    for name in (TUNED, random, random_all):
        run = complete_summary(name, 43)
        summary = summary_in(name)
        checkpoints = summary["transfer_checkpoints"]
        freeze_epochs = summary["config"]["freeze_epochs"]
        rows = metrics(name)
        for index, row in enumerate(rows, 1):
            if (row["backbone_frozen"] != int(index <= freeze_epochs)
                    or (row["backbone_learning_rate"] == 0) != (index <= freeze_epochs)):
                raise ValueError(f"Incorrect freeze or learning rate trace: {name} epoch {index}")
        for key, record in checkpoints.items():
            inspect_weight(name, record)
            stage_rows = rows[:freeze_epochs] if key == "frozen_head" else rows[freeze_epochs:]
            if record["epoch"] != max(stage_rows, key=rank_key)["epoch"]:
                raise ValueError(f"Unexpected checkpoint selected in {name}: {key}")
        if "unfrozen" not in checkpoints or ("frozen_head" in checkpoints) != bool(freeze_epochs):
            raise ValueError(f"Missing phase checkpoints: {name}")
        run.update(phase_checkpoints=checkpoints,
                   frozen_seconds=sum(r["seconds"] for r in rows[:freeze_epochs]),
                   unfrozen_seconds=sum(r["seconds"] for r in rows[freeze_epochs:]))
        transfer_runs.append(run)

    reg = phase["E03"]
    for item in reg.values():
        if not same_record(item, best_at(item["run"], 20), "seconds"):
            raise ValueError("E03 logs do not match the common 20-epoch screen")
    initial_lrs = phase["E04"]
    for item in initial_lrs["results"].values():
        if not same_record(item, best_at(item["run"], SCREEN), "seconds"):
            raise ValueError("E04 logs do not match the common 25-epoch screen")
    chosen = max(initial_lrs["results"], key=lambda key: rank_key(max(metrics(initial_lrs["results"][key]["run"], SCREEN), key=rank_key)))
    if float(chosen) != initial_lrs["chosen"]:
        raise ValueError("Chosen learning rate does not match the fixed screening rule")

    schedule = phase["E05"]
    cosine, fixed = schedule["cosine"]["run"], schedule["fixed"]["run"]
    compare_configs(cosine, fixed, {"scheduler"})
    schedules = [complete_summary(name, FULL) for name in (cosine, fixed)]
    replay = phase["E06"]["patience"]
    if len(replay) != 3 or not all(same_record(row, replay_early_stop(cosine, patience), "saved_seconds")
                                   for row, patience in zip(replay, (15, 25, 8))):
        raise ValueError("Early stopping replay does not reproduce")
    result = {"verified_stages": list(STAGES), "scope": "fixed validation set",
              "E02": architecture, "E12-E14": transfer_runs, "E03": reg, "E04": initial_lrs,
              "E05": schedules, "E06": replay}
    write_json(RESULTS / "milestone_E02_E14_E06.json", result)
    return result


def status():
    return json.loads((RESULTS / "training_queue_status.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    previous = None
    while True:
        state = status()
        if set(STAGES).issubset(state["completed"]):
            print(json.dumps(collect(state), ensure_ascii=False, indent=2))
            break
        if state["state"] == "failed":
            raise RuntimeError(state["error"])
        active = (state.get("active") or {}).get("run")
        label = active, tuple(state["completed"])
        if label != previous or not args.follow:
            print(json.dumps({"active": active, "verified_pending": [s for s in STAGES if s not in state["completed"]]}), flush=True)
            previous = label
        if not args.follow:
            break
        time.sleep(20)
