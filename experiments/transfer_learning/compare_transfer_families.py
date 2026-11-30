"""Run and audit the five ImageNet backbones on the same CIFAR-10 split."""
import argparse
import csv
from datetime import datetime
import msvcrt
import subprocess
import sys

import numpy as np
import torch

from experiments.evaluation.final_evaluation import PROTOCOL
from src.data.official import official_data
from src.evaluation.metrics import accuracy_summary
from src.inference.prediction import model_bundle, predict
from experiments.training_optimization.run_training import RESULTS, ROOT, TUNED, best_at, metrics, summary_in, write_json
from src.data.prepare_data import file_digest, load_json
from src.models.transfer_families import WEIGHT_FILES, verified_weight


OUT = RESULTS / "E31_transfer_families"
EPOCHS = 12
FREEZE = 2
SEED = 42


def run_name(family):
    return f"E31_{family}_seed{SEED}"


def train_family(family):
    run = run_name(family)
    folder = RESULTS / run
    if (folder / "summary.json").is_file():
        return
    verified_weight(family)
    cmd = [
        sys.executable, "-u", "-m", "src.training.train", "--model", "transfer96", "--pretrained",
        "--transfer-family", family, "--epochs", str(EPOCHS), "--freeze-epochs", str(FREEZE),
        "--batch-size", "64", "--seed", str(SEED), "--lr", "0.001", "--backbone-lr", "0.0003",
        "--weight-decay", "0.01", "--run-dir", str(folder),
    ]
    if any((folder / name).is_file() for name in ("last.pt", "last.previous.pt")):
        cmd.append("--resume")
    print(f"Starting {run}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def collect():
    rows = {}
    for family in WEIGHT_FILES:
        run = run_name(family)
        summary = summary_in(run)
        best = best_at(run, EPOCHS)
        assert len(metrics(run)) == EPOCHS and best["best_epoch"] == summary["best_epoch"]
        assert best["val_accuracy"] == summary["best_val"]["accuracy"]
        assert summary["reload_verified"]
        assert summary["config"]["transfer_family"] == family
        checkpoints = summary["transfer_checkpoints"]
        rows[family] = dict(best, parameters=summary["parameter_count"],
                            peak_memory_mib=summary["peak_allocated_mib"],
                            checkpoint_sha256=summary["best_sha256"], config=summary["config"],
                            frozen_val_accuracy=checkpoints["frozen_head"]["val"]["accuracy"])
    common = {}
    for arm in rows.values():
        config = {k: v for k, v in arm["config"].items() if k not in ("transfer_family", "weight_sha256")}
        if not common:
            common = config
        assert config == common
    best_family = max(rows, key=lambda key: (rows[key]["val_accuracy"], -rows[key]["val_loss"], -rows[key]["parameters"]))
    previous = summary_in(TUNED)
    result = {"matched_protocol": common, "families": rows, "selected_family": best_family,
              "selection_rule": "Best clean validation accuracy, then validation loss, then smaller parameter count.",
              "long_schedule_reference": {"run": TUNED, "epochs": previous["epochs_completed"],
                                          "validation_accuracy": previous["best_val"]["accuracy"]}}
    write_json(OUT / "evidence.json", result)
    columns = ("family", "run", "val_accuracy", "val_loss", "best_epoch", "frozen_val_accuracy",
               "parameters", "seconds", "peak_memory_mib")
    with (OUT / "validation_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for family, row in sorted(rows.items(), key=lambda item: (-item[1]["val_accuracy"], item[1]["val_loss"])):
            writer.writerow([family, *(row[key] for key in columns[1:])])
    return result


def test_selected(comparison):
    selected = comparison["families"][comparison["selected_family"]]
    prior = load_json(PROTOCOL)
    protocol = {"run": selected["run"], "checkpoint_sha256": selected["checkpoint_sha256"],
                "validation_accuracy": selected["val_accuracy"], "best_epoch": selected["best_epoch"],
                "comparison_sha256": file_digest(OUT / "evidence.json", "sha256"),
                "original_protocol_sha256": file_digest(PROTOCOL, "sha256"),
                "n": prior["n"], "archive_sha256": prior["archive_sha256"],
                "class_names": prior["class_names"], "precision": "GPU float32, one unaugmented view"}
    protocol_path = OUT / "frozen_protocol.json"
    if protocol_path.is_file():
        assert {k: v for k, v in load_json(protocol_path).items() if k != "frozen_at"} == protocol
    else:
        write_json(protocol_path, dict(protocol, frozen_at=datetime.now().astimezone().isoformat()))
    if (OUT / "official_test.json").is_file():
        existing = load_json(OUT / "official_test.json")
        assert existing["predictions_sha256"] == file_digest(OUT / "official_predictions.npz", "sha256")
        return
    bundle = model_bundle(protocol["run"], "cuda")
    assert bundle[-1] == protocol["checkpoint_sha256"]
    images, labels = official_data(protocol)
    logits = predict(bundle, images.cuda()).cpu()
    score = accuracy_summary(logits, labels)
    truth, pred = labels.numpy(), logits.argmax(1).numpy()
    matrix = np.bincount(10 * truth + pred, minlength=100).reshape(10, 10)
    assert matrix.trace() == score["correct"] and np.all(matrix.sum(1) == 1000)
    assert np.isfinite(logits.numpy()).all()
    predictions = OUT / "official_predictions.npz"
    np.savez_compressed(predictions, labels=truth, logits=logits.numpy())
    write_json(OUT / "official_test.json", dict(score, n=len(truth), confusion=matrix.tolist(),
              class_names=protocol["class_names"], run=protocol["run"], predictions_sha256=file_digest(predictions, "sha256")))
    with (OUT / "official_class_accuracy.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("category", "support", "correct", "accuracy"))
        for label, row, hit in zip(protocol["class_names"], matrix, matrix.diagonal()):
            writer.writerow((label, row.sum(), hit, hit / row.sum()))
        writer.writerow(("overall", len(truth), score["correct"], score["accuracy"]))
    with (OUT / "official_confusion.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("true/pred", *protocol["class_names"]))
        writer.writerows((label, *values) for label, values in zip(protocol["class_names"], matrix))
    print(f"{protocol['run']}: matched-suite winner, official accuracy {score['accuracy']:.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=WEIGHT_FILES)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (RESULTS / "training_queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if args.family:
            train_family(args.family)
        else:
            for family in ("resnet18", "mobilenet_v3_large", "efficientnet_b0", "deit_tiny", "vgg11_bn"):
                train_family(family)
            test_selected(collect())


if __name__ == "__main__":
    main()
