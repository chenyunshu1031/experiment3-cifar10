import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time


from src.paths import ROOT, RESULTS
BASE = "E01_cnn32_seed42"
RESNET = "E02_resnet32_seed42"
TUNED = "E13_transfer_pretrained_seed42"
SEEDS = (42, 2026, 3407)
SCREEN = 25
FULL = 60
WINDOWS_INTERRUPTED = 1073807364


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for attempt in range(6):
        try:
            temp.replace(path)
            return
        except PermissionError:
            # Windows readers can briefly deny replacement while their handles are open.
            if attempt == 5:
                raise
            time.sleep(0.1 * 2 ** attempt)


def summary_in(name):
    return json.loads((RESULTS / name / "summary.json").read_text(encoding="utf-8"))


def metrics(name, cutoff=None):
    with (RESULTS / name / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = [{key: None if value == "" else int(value) if key in ("epoch", "train_n", "val_n") else float(value)
                 for key, value in row.items()} for row in csv.DictReader(stream)]
    return rows[:cutoff]


def rank_key(row):
    return row["val_accuracy"], -row["val_loss"], -row["epoch"]


def best_at(name, cutoff=None):
    rows = metrics(name, cutoff)
    if cutoff is not None and len(rows) != cutoff:
        raise ValueError(f"Incomplete prefix: {name} ({len(rows)} of {cutoff})")
    best = max(rows, key=rank_key)
    return {"run": name, "best_epoch": best["epoch"], "val_accuracy": best["val_accuracy"],
            "val_loss": best["val_loss"], "epochs": len(rows), "seconds": sum(row["seconds"] for row in rows)}


def choose(runs, cutoff):
    return max(runs, key=lambda name: rank_key(max(metrics(name, cutoff), key=rank_key)))


def replay_early_stop(name, patience):
    rows = metrics(name)
    best = rows[0]
    stopped = rows[-1]
    for row in rows[1:]:
        if rank_key(row) > rank_key(best):
            best = row
        if row["epoch"] - best["epoch"] >= patience:
            stopped = row
            break
    seconds = sum(row["seconds"] for row in rows[:stopped["epoch"]])
    full_best = best_at(name)
    return {"patience": patience, "stopped_epoch": stopped["epoch"], "best_epoch": best["epoch"],
            "val_accuracy": best["val_accuracy"], "full_val_accuracy": full_best["val_accuracy"],
            "saved_seconds": full_best["seconds"] - seconds,
            "scope": "counterfactual replay of the identical validation trajectory"}


class Queue:
    def __init__(self, additional_interaction):
        self.path = RESULTS / "training_queue_status.json"
        self.run_metadata = {}
        self.decisions = {}
        self.additional_interaction = additional_interaction
        self.completed = []
        self.active = None

    def update(self, state="running", error=None):
        record = {"state": state, "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
                  "active": self.active, "completed": self.completed, "runs": self.run_metadata,
                  "decisions": self.decisions, "additional_interaction": self.additional_interaction}
        if error:
            record["error"] = str(error)
        write_json(self.path, record)

    def run(self, name, model, *, seed=42, target=FULL, epochs=FULL, lr=0.05, batch_size=128, **opts):
        folder = RESULTS / name
        folder.mkdir(parents=True, exist_ok=True)
        requested = {"model": model, "seed": seed, "epochs": epochs, "lr": lr, "batch_size": batch_size,
                     "augment": opts.get("augment", "basic"), "scheduler": opts.get("scheduler", "warmup_cosine"),
                     "weight_decay": opts.get("weight_decay", 0.0005)}
        if model == "transfer96":
            requested.update(scheduler=opts.get("transfer_schedule", "transfer_cosine"), pretrained=opts["pretrained"],
                             freeze_epochs=opts["freeze_epochs"], backbone_lr=opts["backbone_lr"])
            if "transfer_input_size" in opts:
                requested["input_size"] = opts["transfer_input_size"]
            if "transfer_family" in opts:
                requested.update(transfer_family=opts["transfer_family"], optimizer=opts.get("family_optimizer", "AdamW"))
            if "ema_decay" in opts:
                requested["ema_decay"] = opts["ema_decay"]
        for key in ("disable_bn", "dropout", "label_smoothing", "focal_gamma", "stem", "attention_reduction",
                    "cnn_widths", "two_view_training", "flip_consistency_weight"):
            if key in opts:
                requested[key] = opts[key]
        config = folder / "config.json"
        if config.is_file():
            existing = json.loads(config.read_text(encoding="utf-8"))
            for key, value in requested.items():
                if existing.get(key) != value:
                    raise ValueError(f"Existing config differs in {name}: {key}")
        reached = len(metrics(name)) if (folder / "metrics.csv").is_file() else 0
        log_path = folder.with_name(f"{folder.name}.console.log")
        self.active = {"run": name, "target_epoch": target, "log": str(log_path)}
        self.update()
        if reached < target or (target == epochs and not (folder / "summary.json").is_file()):
            command = [sys.executable, "-u", "-m", "src.training.train", "--run-dir", str(folder),
                       "--model", model, "--seed", str(seed), "--epochs", str(epochs), "--stop-after", str(target),
                       "--lr", str(lr), "--batch-size", str(batch_size)]
            for key, value in opts.items():
                option = "--" + key.replace("_", "-")
                if isinstance(value, bool):
                    if value:
                        command.append(option)
                elif isinstance(value, list):
                    command.extend((option, *map(str, value)))
                else:
                    command.extend((option, str(value)))
            print(f"{datetime.now().isoformat(timespec='seconds')} {name} {reached}/{target}", flush=True)
            with log_path.open("a", encoding="utf-8") as log:
                for attempt in range(3):
                    has_checkpoint = any((folder / file).is_file() for file in ("last.pt", "last.previous.pt"))
                    launch = command + (["--resume"] if has_checkpoint else [])
                    log.write(f"\nRun started {datetime.now().isoformat(timespec='seconds')}\n")
                    log.flush()
                    process = subprocess.run(launch, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                             cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW)
                    if (process.returncode != WINDOWS_INTERRUPTED or not any((folder / file).is_file() for file in ("last.pt", "last.previous.pt"))
                            or attempt == 2 or (RESULTS / "pause_requested").exists()):
                        break
                    log.write(f"Interrupted ({process.returncode}). Retrying from the latest checkpoint.\n")
                    log.flush()
                    time.sleep(3)
            if process.returncode:
                raise RuntimeError(f"{name} exited with {process.returncode}. See {log_path}")
        self.run_metadata[name] = best_at(name, target)
        self.active = None
        self.update()
        return name

    def stage(self, name, evidence):
        self.decisions[name] = evidence
        if name not in self.completed:
            self.completed.append(name)
        self.update()

    def execute(self, wait_for_e02):
        self.run(BASE, "cnn32")
        if wait_for_e02:
            self.active = {"run": RESNET, "target_epoch": FULL, "wait_for_existing_process": wait_for_e02}
            self.update()
            deadline = time.monotonic() + 5400
            while not (RESULTS / RESNET / "summary.json").is_file():
                if time.monotonic() > deadline:
                    raise RuntimeError("Existing E02 process did not publish a full summary within 90 minutes")
                time.sleep(15)
        self.run(RESNET, "resnet32")
        self.stage("E01/E02", {"cnn": best_at(BASE, FULL), "resnet": best_at(RESNET, FULL)})

        transfer = {"model": "transfer96", "batch_size": 64, "epochs": 43, "target": 43,
                    "lr": 0.02, "backbone_lr": 0.001, "freeze_epochs": 8}
        self.run(TUNED, pretrained=True, **transfer)
        random = self.run("E14_transfer_random_seed42", pretrained=False, **transfer)
        random_all = self.run("E14_transfer_random_all_seed42", **(transfer | {"pretrained": False,
                               "freeze_epochs": 0, "lr": 0.05, "backbone_lr": 0.025}))
        self.stage("E12/E13/E14", {"pretrained_frozen_head": best_at(TUNED, 8), "pretrained_finetune": best_at(TUNED, 43),
                                   "matched_random": best_at(random, 43), "random_all_tuned_separately": best_at(random_all, 43)})

        reg_options = {"no_bn": {"disable_bn": True}, "drop02": {"dropout": 0.2}, "drop04": {"dropout": 0.4},
                       "decay0": {"weight_decay": 0.0}, "decay1e4": {"weight_decay": 0.0001}}
        reg = {"baseline": best_at(BASE, 20)}
        for key, opts in reg_options.items():
            name = self.run(f"E03_{key}_seed42", "cnn32", target=20, **opts)
            reg[key] = best_at(name, 20)
        self.stage("E03", reg)

        lr_runs = {0.05: RESNET}
        for lr in (0.01, 0.1):
            lr_runs[lr] = self.run(f"E04_lr{lr:g}_seed42", "resnet32", target=SCREEN, lr=lr)
        chosen_lr = max(lr_runs, key=lambda lr: rank_key(max(metrics(lr_runs[lr], SCREEN), key=rank_key)))
        if chosen_lr != 0.05:
            outer = 0.005 if chosen_lr == 0.01 else 0.15
            lr_runs[outer] = self.run(f"E04_lr{outer:g}_seed42", "resnet32", target=SCREEN, lr=outer)
            chosen_lr = max(lr_runs, key=lambda lr: rank_key(max(metrics(lr_runs[lr], SCREEN), key=rank_key)))
        self.stage("E04", {"chosen": chosen_lr, "results": {lr: best_at(name, SCREEN) for lr, name in lr_runs.items()}})
        r00 = self.run(lr_runs[chosen_lr], "resnet32", lr=chosen_lr)
        fixed = self.run("E05_fixed_seed42", "resnet32", lr=chosen_lr, scheduler="warmup_fixed")
        self.stage("E05", {"cosine": best_at(r00, FULL), "fixed": best_at(fixed, FULL)})
        self.stage("E06", {"reference": r00, "patience": [replay_early_stop(r00, p) for p in (15, 25, 8)]})

        augmented = {"basic": r00}
        for method in ("none", "crop", "flip", "erase", "erase50"):
            augmented[method] = self.run(f"E07_{method}_seed42", "resnet32", target=SCREEN, lr=chosen_lr, augment=method)
        selected_augment = max(augmented, key=lambda a: rank_key(max(metrics(augmented[a], SCREEN), key=rank_key)))
        self.stage("E07", {"chosen": selected_augment, "results": {a: best_at(n, SCREEN) for a, n in augmented.items()}})
        loss = {0.0: r00}
        for eps in (0.05, 0.1):
            loss[eps] = self.run(f"E08_smooth{eps:g}_seed42", "resnet32", target=SCREEN, lr=chosen_lr, label_smoothing=eps)
        best_eps = max(loss, key=lambda eps: rank_key(max(metrics(loss[eps], SCREEN), key=rank_key)))
        best_nonzero_eps = max((0.05, 0.1), key=lambda eps: rank_key(max(metrics(loss[eps], SCREEN), key=rank_key)))
        self.stage("E08", {"chosen": best_eps, "best_nonzero": best_nonzero_eps,
                           "results": {eps: best_at(name, SCREEN) for eps, name in loss.items()}})

        blocks = {"R00": r00, "R01": augmented["erase"]}
        blocks["R10"] = self.run("E09_R10_seed42", "se32", target=SCREEN, lr=chosen_lr)
        blocks["R11"] = self.run("E10_R11_seed42", "se32", target=SCREEN, lr=chosen_lr, augment="erase")
        reduction_8 = self.run("E09_SE8_seed42", "se32", target=SCREEN, lr=chosen_lr, attention_reduction=8)
        self.stage("E09", {"no_attention": best_at(r00, SCREEN), "SE16": best_at(blocks["R10"], SCREEN),
                           "SE8": best_at(reduction_8, SCREEN)})
        shortlist = sorted(blocks, key=lambda key: rank_key(max(metrics(blocks[key], SCREEN), key=rank_key)), reverse=True)[:2]
        for key in shortlist:
            self.run(blocks[key], "se32" if key[1] == "1" else "resnet32", lr=chosen_lr,
                     augment="erase" if key[-1] == "1" else "basic")
        self.stage("E10", {"screen": {key: best_at(name, SCREEN) for key, name in blocks.items()},
                           "shortlist": shortlist, "full": {key: best_at(blocks[key], FULL) for key in shortlist}})

        architecture = "se32" if shortlist[0][1] == "1" else "resnet32"
        if len(shortlist) > 1:
            architecture = "se32" if choose([blocks[key] for key in shortlist], FULL).startswith(("E09_", "E10_")) else "resnet32"
        combo_opts = {"model": architecture, "augment": selected_augment, "lr": chosen_lr}
        combo = self.run("E11_combo_seed42", label_smoothing=best_nonzero_eps, **combo_opts)
        combo_ce = self.run("E11_combo_CE_seed42", **combo_opts)
        combo_fixed = self.run("E11_combo_fixed_seed42", scheduler="warmup_fixed", label_smoothing=best_nonzero_eps, **combo_opts)
        self.stage("E11", {"combined": best_at(combo, FULL), "without_smoothing": best_at(combo_ce, FULL),
                           "without_cosine": best_at(combo_fixed, FULL)})

        stems = {"cifar_no_pool": best_at(RESNET, FULL)}
        for variant in ("pool32", "imagenet32"):
            name = self.run(f"E18_{variant}_seed42", "resnet32", stem=variant)
            stems[variant] = best_at(name, FULL)
        self.stage("E18", stems)

        candidates = [BASE, RESNET, TUNED, random_all, combo, combo_ce, combo_fixed, r00,
                      *(blocks[key] for key in shortlist), *(row["run"] for row in stems.values())]
        winner = max(dict.fromkeys(candidates), key=lambda name: rank_key(max(metrics(name), key=rank_key)))
        reps = {BASE: [BASE], winner: [winner]}
        for candidate in reps:
            cfg = summary_in(candidate)["config"]
            for seed in SEEDS[1:]:
                opts = {key: cfg[key] for key in ("augment", "weight_decay", "label_smoothing", "stem") if key in cfg}
                if cfg["model"] == "transfer96":
                    opts.update({key: cfg[key] for key in ("pretrained", "freeze_epochs", "backbone_lr")})
                else:
                    opts["scheduler"] = cfg["scheduler"]
                replica_name = self.run(f"E15_{candidate}_seed{seed}", cfg["model"], seed=seed,
                                        epochs=cfg["epochs"], target=cfg["epochs"], lr=cfg["lr"],
                                        batch_size=cfg["batch_size"], **opts)
                reps[candidate].append(replica_name)
        series = {name: [summary_in(n)["best_val"]["accuracy"] for n in runs] for name, runs in reps.items()}
        self.stage("E15", {"frozen_winner": winner, "selection_seed": 42, "runs": reps,
                           "seeds": list(SEEDS), "mean_sd": {name: [statistics.mean(xs), statistics.stdev(xs)]
                                                              for name, xs in series.items()},
                           "paired_differences": [a - b for a, b in zip(series[winner], series[BASE])]})

        if self.additional_interaction:
            self.interaction(blocks, chosen_lr)

    def interaction(self, blocks, lr):
        runs = {}
        for key, first in blocks.items():
            model = "se32" if key[1] == "1" else "resnet32"
            aug = "erase" if key[-1] == "1" else "basic"
            runs[key] = [self.run(first, model, lr=lr, augment=aug)]
            for seed in SEEDS[1:]:
                runs[key].append(self.run(f"E10_{key}_seed{seed}", model, seed=seed, lr=lr, augment=aug))
        accuracies = {key: [best_at(n, FULL)["val_accuracy"] for n in names] for key, names in runs.items()}
        synergy = [a - b - c + d for a, b, c, d in zip(accuracies["R11"], accuracies["R01"], accuracies["R10"], accuracies["R00"])]
        self.stage("E10_repeat", {"runs": runs, "seeds": list(SEEDS), "accuracies": accuracies,
                                  "interaction_pp": [x * 100 for x in synergy],
                                  "mean_sd_pp": [statistics.mean(synergy) * 100, statistics.stdev(synergy) * 100]})


if __name__ == "__main__":
    import msvcrt
    parser = argparse.ArgumentParser(description="Run or resume the formal CIFAR-10 training queue.")
    parser.add_argument("--wait-for-e02", action="store_true")
    parser.add_argument("--interaction-repeats", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "training_queue.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            parser.error(f"Another training queue is active: {exc}")
        queue = Queue(args.interaction_repeats)
        queue.update()
        try:
            queue.execute(args.wait_for_e02)
            queue.update("verifying")
            from experiments.training_optimization.check_training import verify

            state = json.loads(queue.path.read_text(encoding="utf-8"))
            write_json(RESULTS / "training_verification.json", verify(state))
            if args.interaction_repeats:
                from experiments.training_optimization.collect_second_batch import collect, write_note

                batch = collect(state)
                write_json(RESULTS / "milestone_E07_E18_E15.json", batch)
                write_note(batch)
        except Exception as exc:
            queue.update("failed", exc)
            raise
        else:
            queue.update("complete")
