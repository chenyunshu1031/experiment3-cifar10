import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_baseline import setup_style
from run_training import BASE, RESULTS, TUNED, summary_in, write_json

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "02 环境与数据"))
from prepare_data import ARCHIVE, DATA, read_verified_batches


OUT = RESULTS / "E16_validation_errors"
CASE_RULES = ("both_correct", "corrected", "new_error", "both_wrong")


def read_predictions(name):
    with np.load(RESULTS / name / "val_predictions.npz") as arr:
        indices, labels, logits = (arr[key] for key in ("indices", "labels", "logits"))
    shifted = logits - logits.max(1, keepdims=True)
    probability = np.exp(shifted)
    probability /= probability.sum(1, keepdims=True)
    predicted = logits.argmax(1)
    correct = labels == predicted
    if not np.isfinite(logits).all() or correct.mean() != summary_in(name)["best_val"]["accuracy"]:
        raise ValueError(f"Saved validation predictions do not match training summary: {name}")
    return indices, labels, predicted, correct, probability.max(1)


def confusion(truth, prediction):
    return np.bincount(truth * 10 + prediction, minlength=100).reshape((10, 10))


def draw_matrices(matrices, classes):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
    for ax, mat, label in zip(axes, matrices, ("自建 CNN", "预训练 ResNet-18")):
        normalized = mat / mat.sum(1, keepdims=True)
        image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        ax.set(xticks=range(10), yticks=range(10), xticklabels=classes, yticklabels=classes,
               xlabel="预测类别", ylabel="真实类别", title=label)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        for row, col in np.ndindex(mat.shape):
            ax.text(col, row, str(mat[row, col]), ha="center", va="center", fontsize=6.5,
                    color="white" if normalized[row, col] > 0.57 else "#213144")
    fig.colorbar(image, ax=axes, shrink=0.77, label="真实类别内占比")
    fig.savefig(OUT / "paired_confusion.png", dpi=240)
    plt.close(fig)


def draw_samples(samples, images):
    names = {"both_correct": "两者正确", "corrected": "微调纠正", "new_error": "微调新增错分", "both_wrong": "两者错分"}
    fig, axes = plt.subplots(4, 4, figsize=(8, 8.1), layout="constrained")
    for row, kind in enumerate(CASE_RULES):
        for col, sample in enumerate(samples[kind]):
            ax = axes[row, col]
            ax.imshow(images[sample["index"]].transpose(1, 2, 0), interpolation="nearest")
            ax.set_axis_off()
            ax.set_title(f"{names[kind]} · {sample['index']}", fontsize=8)
            ax.text(0.5, -0.05, f"真实 {sample['truth']}\nCNN {sample['baseline']} {sample['confidence_cnn']:.0%}\n"
                    f"微调 {sample['candidate']} {sample['confidence_candidate']:.0%}",
                    ha="center", va="top", transform=ax.transAxes, fontsize=7.5)
    fig.savefig(OUT / "paired_error_examples.png", dpi=220)
    plt.close(fig)


def main():
    images, source_labels = read_verified_batches(ARCHIVE)
    split = json.loads((DATA / "cifar10_split_v1.json").read_text(encoding="utf-8"))
    classes = split["classes"]
    indices, labels, base, base_ok, base_conf = read_predictions(BASE)
    other, other_labels, tuned, tuned_ok, tuned_conf = read_predictions(TUNED)
    if not (np.array_equal(indices, other) and np.array_equal(indices, split["indices"]["val_select"])
            and np.array_equal(labels, other_labels) and np.array_equal(labels, source_labels[indices])):
        raise ValueError("Prediction files do not use the same verified validation images")
    matrices = (confusion(labels, base), confusion(labels, tuned))
    counts = matrices[0] + matrices[0].T
    i, j = np.unravel_index(np.triu(counts, 1).argmax(), counts.shape)
    focus = np.isin(labels, (i, j))
    masks = (base_ok & tuned_ok, ~base_ok & tuned_ok, base_ok & ~tuned_ok, ~base_ok & ~tuned_ok)
    confidence = (np.minimum(base_conf,tuned_conf), base_conf, tuned_conf, np.minimum(base_conf,tuned_conf))
    selected = {}
    for key, mask, strength in zip(CASE_RULES, masks, confidence):
        ordering = sorted(np.flatnonzero(mask), key=lambda k: (not focus[k], -strength[k], indices[k]))
        if len(ordering) < 4:
            raise ValueError(f"Insufficient cases for the published selection rule: {key}")
        selected[key] = [{"index": int(indices[k]), "truth": classes[labels[k]], "baseline": classes[base[k]],
                          "candidate": classes[tuned[k]], "confidence_cnn": float(base_conf[k]),
                          "confidence_candidate": float(tuned_conf[k])} for k in ordering[:4]]
    report = {"split": "val_select", "seed": 42, "runs": [BASE, TUNED], "samples": len(indices),
              "baseline_accuracy": float(base_ok.mean()), "candidate_accuracy": float(tuned_ok.mean()),
              "paired_correctness": {key: int(mask.sum()) for key, mask in zip(CASE_RULES, masks)},
              "focus_pair": [classes[i], classes[j]],
              "focus_pair_errors": [{"first_to_second": int(m[i, j]), "second_to_first": int(m[j, i])} for m in matrices],
              "class_accuracy": {name: [float(m[k, k] / m[k].sum()) for m in matrices] for k, name in enumerate(classes)},
              "confusion_matrices": [m.tolist() for m in matrices], "selected_examples": selected,
              "selection_rule": "Take four per outcome group, prioritizing true labels in the most confused bidirectional pair of the CNN; rank by wrong-model confidence or lower confidence of the two models for same-outcome groups; break ties by sample index."}
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    draw_matrices(matrices, classes)
    draw_samples(selected, images)
    write_json(OUT / "evidence.json", report)
    print(json.dumps({key: report[key] for key in ("baseline_accuracy", "candidate_accuracy", "paired_correctness", "focus_pair", "focus_pair_errors")}))


if __name__ == "__main__":
    main()
