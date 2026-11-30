"""Audit EMA, learning-rate schedules, and optimizers on one pretrained backbone."""
import argparse
import csv
import msvcrt
import statistics
import time

import numpy as np

from experiments.training_optimization.run_training import Queue, RESULTS, best_at, metrics, summary_in, write_json


OUT = RESULTS / "E36_transfer_optimization"
REFERENCE = "E31_efficientnet_b0_seed42"
EPOCHS = 12
SCREEN = 6
DECAY = .995
LR_GRID = {
    "AdamW": ((.001, REFERENCE), (.0005, "E36_adamw_lr0005_seed42")),
    "SGD": ((.01, "E36_sgd_lr01_seed42"), (.02, "E36_sgd_lr02_seed42")),
}


def launch(queue, run, head_lr=.001, *, target=EPOCHS, optimizer="AdamW", **options):
    queue.run(run, "transfer96", epochs=EPOCHS, target=target, lr=head_lr, batch_size=64,
              backbone_lr=round(.3 * head_lr, 8), family_optimizer=optimizer, freeze_epochs=2,
              pretrained=True, transfer_family="efficientnet_b0", weight_decay=.01, **options)


def validate_common_protocol(name, reference, vary):
    keys = {key: value for key, value in reference.items() if key not in vary}
    config = summary_in(name)["config"]
    assert keys == {key: value for key, value in config.items() if key not in vary}, name


def accuracy_run(name):
    summary = summary_in(name)
    row = best_at(name)
    assert row["epochs"] == EPOCHS and summary["reload_verified"] and row["best_epoch"] == summary["best_epoch"]
    assert row["val_accuracy"] == summary["best_val"]["accuracy"]
    return row


def hit_times(name, key="val_accuracy"):
    rows = metrics(name)
    return {f"{threshold:.0%}": next(
        (sum(item["seconds"] for item in rows[:i + 1]) for i, row in enumerate(rows)
         if row[key] is not None and row[key] >= threshold), None,
    ) for threshold in (.94, .95, .96)}


def ema_result(name):
    folder = RESULTS / name
    summary = summary_in(name)
    checkpoint = summary["ema_checkpoint"]
    history = metrics(name)[summary["config"]["freeze_epochs"]:]
    best = max(history, key=lambda row: (row["ema_val_accuracy"], -row["ema_val_loss"], -row["epoch"]))
    assert (checkpoint["epoch"], checkpoint["val"]["accuracy"]) == (best["epoch"], best["ema_val_accuracy"])
    with np.load(folder / "val_predictions.npz") as raw, np.load(folder / "ema_val_predictions.npz") as average:
        truth = raw["labels"]
        assert np.array_equal(raw["indices"], average["indices"]) and np.array_equal(truth, average["labels"])
        raw_hits = raw["logits"].argmax(1) == truth
        ema_hits = average["logits"].argmax(1) == truth
        assert raw_hits.mean() == summary["best_val"]["accuracy"] and ema_hits.mean() == checkpoint["val"]["accuracy"]
        corrected = int((ema_hits & ~raw_hits).sum())
        new_errors = int((raw_hits & ~ema_hits).sum())
    consecutive = {}
    for key in ("val_accuracy", "ema_val_accuracy"):
        consecutive[key] = 100 * statistics.mean(abs(b[key] - a[key]) for a, b in zip(history, history[1:]))
    return {"ordinary": accuracy_run(name), "ema": checkpoint, "corrected": corrected, "new_errors": new_errors,
            "difference_pp": 100 * (corrected - new_errors) / len(truth), "mean_adjacent_change_pp": consecutive,
            "ema_eval_seconds": sum(row["ema_eval_seconds"] for row in history)}


def execute(queue):
    ref_config = summary_in(REFERENCE)["config"]
    ema_arm = "E36_ema_seed42"
    plateau = "E36_plateau_seed42"
    launch(queue, ema_arm, ema_decay=DECAY)
    validate_common_protocol(ema_arm, ref_config, {"ema_decay"})
    core = accuracy_run(REFERENCE)
    ema = ema_result(ema_arm)
    write_json(OUT / "ema.json", ema)
    launch(queue, plateau, transfer_schedule="transfer_plateau")
    validate_common_protocol(plateau, ref_config, {"scheduler", "plateau"})
    plateau_history = metrics(plateau)[ref_config["freeze_epochs"]:]
    dropped = [row["epoch"] for last, row in zip(plateau_history, plateau_history[1:])
               if row["learning_rate"] < last["learning_rate"]]
    schedules = {"cosine": dict(core, time_to_threshold=hit_times(REFERENCE)),
                 "plateau": dict(accuracy_run(plateau), time_to_threshold=hit_times(plateau)),
                 "plateau_reduced_lr_before_epochs": dropped}
    write_json(OUT / "schedules.json", schedules)

    prefixes = {}
    selected = {}
    for optimizer, grid in LR_GRID.items():
        rows = []
        for lr, run in grid:
            if run != REFERENCE:
                launch(queue, run, lr, target=SCREEN, optimizer=optimizer)
            rows.append(best_at(run, SCREEN))
        winner = max(rows, key=lambda row: (row["val_accuracy"], -row["val_loss"], -row["best_epoch"]))
        lr = next(lr for lr, run in grid if run == winner["run"])
        if winner["run"] != REFERENCE:
            launch(queue, winner["run"], lr, optimizer=optimizer)
        validate_common_protocol(winner["run"], ref_config, {"optimizer", "lr", "backbone_lr"})
        prefixes[optimizer] = rows
        selected[optimizer] = dict(accuracy_run(winner["run"]), time_to_threshold=hit_times(winner["run"]))
    optimizer_results = {"screen_epoch": SCREEN, "prefixes": prefixes, "selected": selected, "head_lr_grid": LR_GRID}
    write_json(OUT / "optimizers.json", optimizer_results)
    score = ema["ema"]
    rows = [
        ("EMA", "ordinary", ema_arm, ema["ordinary"]["best_epoch"], ema["ordinary"]["val_accuracy"]),
        ("EMA", "averaged", ema_arm, score["epoch"], score["val"]["accuracy"]),
        *((label, option, row["run"], row["best_epoch"], row["val_accuracy"])
          for label, data in (("schedule", {key: schedules[key] for key in ("cosine", "plateau")}),
                              ("optimizer", selected)) for option, row in data.items()),
    ]
    with (OUT / "validation_comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("comparison", "setting", "run", "best_epoch", "validation_accuracy"))
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-for-attention", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    queue = Queue(additional_interaction=False)
    queue.path = OUT / "training_status.json"
    prior = RESULTS / "E35_attention_variants" / "training_status.json"
    from src.data.prepare_data import load_json

    with (RESULTS / "training_queue.lock").open("a+b") as lock:
        while True:
            if (RESULTS / "pause_requested").exists():
                queue.update("paused")
                return
            if args.wait_for_attention and (not prior.is_file() or load_json(prior)["state"] not in ("complete", "failed")):
                queue.update("waiting_for_E35")
                time.sleep(30)
                continue
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                if not args.wait_for_attention:
                    raise
                queue.update("waiting_for_gpu")
                time.sleep(30)
            else:
                break
        try:
            execute(queue)
        except Exception as error:
            queue.update("failed", error=error)
            raise
        queue.update("complete")


if __name__ == "__main__":
    main()
