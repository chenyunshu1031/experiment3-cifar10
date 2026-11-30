"""Run the four-stage CNN weight decay × erasing comparison on validation data."""
import msvcrt
import subprocess
import sys

import torch
from torch.nn import functional as F

from experiments.robustness.inference_studies import CORRUPTION, PERTURBATION_SEED, transform
from src.evaluation.metrics import accuracy_summary
from src.inference.prediction import model_bundle, predict
from experiments.cnn_design.repeat_cnn_splits import checked_best
from experiments.training_optimization.run_training import ROOT, RESULTS, write_json
from src.data.dataset import CifarData
from src.data.prepare_data import load_json


BASELINE = "E25_four_stages_seed42"
OUT = RESULTS / "E28_cnn_regularization"
CELLS = {
    "R00": (BASELINE, .0005, "basic"),
    "R01": ("E28_erase_seed42", .0005, "erase"),
    "R10": ("E28_low_decay_seed42", .0001, "basic"),
    "R11": ("E28_low_decay_erase_seed42", .0001, "erase"),
}


def train_cell(run, config):
    folder = RESULTS / run
    if (folder / "summary.json").is_file():
        return
    folder.mkdir(exist_ok=True)
    args = [sys.executable, "-u", "-m", "src.training.train", "--run-dir", str(folder),
            "--cnn-widths", *map(str, config["cnn_widths"]),
            "--seed", str(config["seed"]),
            "--weight-decay", str(config["weight_decay"]), "--augment", config["augment"]]
    if any((folder / name).is_file() for name in ("last.pt", "last.previous.pt")):
        args.append("--resume")
    with folder.with_name(f"{folder.name}.console.log").open("a", encoding="utf-8") as log:
        subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def compare():
    cfg = load_json(RESULTS / BASELINE / "config.json")
    data = CifarData("cpu")
    indices, source_labels = data.val.numpy(), data.labels.numpy()
    report = {"scope": "val_select only; fixed original split and training seed 42",
              "split_sha256": data.split_sha256, "seed": cfg["seed"], "rows": {},
              "selection": "Highest clean AMP validation accuracy; ties lower validation loss.",
              "perturbation_seed": PERTURBATION_SEED, "conditions": []}
    evidence = OUT / "evidence.json"
    for cell, (run, decay, aug) in CELLS.items():
        expected = dict(cfg, weight_decay=decay, augment=aug)
        if run != BASELINE:
            train_cell(run, expected)
        row = checked_best(run, indices, source_labels, expected)
        report["rows"][cell] = dict(row, weight_decay=decay, augmentation=aug)
        write_json(evidence, report)
        print(f"{cell} clean validation AMP: {row['val_accuracy']:.3%}", flush=True)
    report["selected_clean"] = min(report["rows"], key=lambda key: (
        -report["rows"][key]["val_accuracy"], report["rows"][key]["val_loss"], key,
    ))
    images, labels = data.images[data.val].float() / 255, data.labels[data.val]
    rng = torch.Generator().manual_seed(PERTURBATION_SEED)
    noise = torch.randn(images.shape, generator=rng)
    centers = torch.randint(6, 27, (len(images), 2), generator=rng)
    bundles = {cell: model_bundle(run, "cuda") for cell, (run, _, _) in CELLS.items()}
    report["checkpoint_sha256"] = {cell: bundle[-1] for cell, bundle in bundles.items()}
    report["perturbation_precision"] = "GPU float32"
    for kind, size in [("clean", 0), *(("occlusion", size) for size in CORRUPTION["occlusion"])]:
        sample = transform(images, kind, size, noise, centers).to("cuda")
        logits = {cell: predict(bundle, sample).cpu() for cell, bundle in bundles.items()}
        baseline = logits["R00"].argmax(1) == labels
        outcomes = {}
        for cell, values in logits.items():
            assert values.shape == (4000, 10) and torch.isfinite(values).all()
            correct = values.argmax(1) == labels
            outcomes[cell] = dict(accuracy_summary(values, labels), loss=F.cross_entropy(values, labels).item(),
                                  corrected=int((correct & ~baseline).sum()),
                                  new_errors=int((~correct & baseline).sum()))
        a, b, c, d = (outcomes[cell]["accuracy"] for cell in CELLS)
        report["conditions"].append({
            "kind": kind, "size": size, "outcomes": outcomes,
            "erasing_effect_pp": {"decay_0.0005": 100 * (b - a), "decay_0.0001": 100 * (d - c)},
            "decay_effect_pp": {"without_erasing": 100 * (c - a), "with_erasing": 100 * (d - b)},
            "interaction_pp": 100 * (d - c - b + a),
        })
    assert len(report["conditions"]) == 4
    write_json(evidence, report)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "training_queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        compare()
