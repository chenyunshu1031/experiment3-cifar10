import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "02 环境与数据" / "data"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def setup_style():
    font = Path(r"C:\Windows\Fonts\simhei.ttf")
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = ["Times New Roman", font_manager.FontProperties(fname=font).get_name()]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False, "savefig.dpi": 220, "axes.titleweight": "semibold"})


def plot_curves(folder, history, best):
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), layout="constrained")
    for ax, key, label in zip(axes, ("loss", "accuracy"), ("交叉熵损失", "分类准确率")):
        ax.plot(epochs, [r[f"train_{key}"] for r in history], color="#576878", lw=1.25,
                label="训练（随机增强）")
        ax.plot(epochs, [r[f"val_{key}"] for r in history], color="#176E8C", lw=1.5, label="选模验证")
        ax.set(xlabel="训练轮次", ylabel=label)
        ax.set_title(label, loc="left", fontsize=10)
        ax.yaxis.grid(True, alpha=0.27)
    ax = axes[1]
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.scatter(best["epoch"], best["val_accuracy"], c="#AA502B", s=20, zorder=5)
    ax.annotate(f"第{best['epoch']}轮（{best['val_accuracy']:.2%}）",
                (best["epoch"], best["val_accuracy"]), xytext=(-7, -31), textcoords="offset points",
                ha="right", color="#8B3D21", fontsize=9,
                arrowprops={"arrowstyle": "-", "linewidth": 0.6, "color": "#8B3D21"})
    axes[0].legend(loc="upper right", frameon=False, fontsize=8)
    fig.savefig(folder / "training_curves.png", bbox_inches="tight")
    fig.savefig(folder / "training_curves.svg", bbox_inches="tight")
    plt.close(fig)


def audit(folder):
    with (folder / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        history = [dict((key, int(value) if key in ("epoch", "train_n", "val_n") else float(value))
                        for key, value in row.items()) for row in csv.DictReader(stream)]
    summary = read_json(folder / "summary.json")
    cfg = read_json(folder / "config.json")
    split_path = DATA / "cifar10_split_v1.json"
    split = read_json(split_path)
    if (summary["config"] != cfg or cfg["split_sha256"] != hashlib.sha256(split_path.read_bytes()).hexdigest()
            or len(history) != cfg["epochs"] or history[-1] != summary["last_epoch"]
            or any(r["train_n"] != 45000 or r["val_n"] != 4000 or r["epoch"] != i
                   for i, r in enumerate(history, start=1))):
        raise ValueError("Run configuration or history differs from the frozen protocol")
    best = min(history, key=lambda r: (-r["val_accuracy"], r["val_loss"], r["epoch"]))
    if best["epoch"] != summary["best_epoch"] or not summary["reload_verified"]:
        raise ValueError("Checkpoint selection verification failed")
    if hashlib.sha256((folder / "best.pt").read_bytes()).hexdigest() != summary["best_sha256"]:
        raise ValueError("Best model fingerprint verification failed")
    with np.load(folder / "val_predictions.npz") as predictions:
        indices, truth, logits = (predictions[key] for key in ("indices", "labels", "logits"))
    if not np.array_equal(indices, split["indices"]["val_select"]) or logits.shape != (4000, 10):
        raise ValueError("Validation predictions do not cover the fixed split")
    if not np.isfinite(logits).all() or np.bincount(truth, minlength=10).tolist() != [400] * 10:
        raise ValueError("Validation predictions or class counts are invalid")
    predicted = logits.argmax(axis=1)
    confusion = np.bincount(truth * 10 + predicted, minlength=100).reshape(10, 10)
    if np.trace(confusion) != summary["best_val"]["n_correct"]:
        raise ValueError("Confusion matrix does not reproduce best accuracy")
    classes = split["classes"]
    pairs = sorted(((int(confusion[i, j]), classes[i], classes[j]) for i in range(10) for j in range(10) if i != j),
                   reverse=True)
    per_class = [{"name": name, "n": int(confusion[i].sum()), "n_correct": int(confusion[i, i]),
                  "accuracy": confusion[i, i] / confusion[i].sum()} for i, name in enumerate(classes)]
    audit_record = {"validation_only": True, "checkpoint_epoch": best["epoch"],
                    "overall_accuracy": float(np.trace(confusion) / confusion.sum()),
                    "per_class": per_class, "classes": classes, "confusion_rows_true_cols_predicted": confusion.tolist(),
                    "top_misclassification_directions": [{"count": n, "true": i, "predicted": j} for n, i, j in pairs[:5]],
                    "phase_checks": ["split and checkpoint fingerprint matched", "all epochs cover 45000/4000 samples",
                                     "best epoch reproduced from metrics", "confusion trace matches reloaded checkpoint"]}
    (folder / "validation_audit.json").write_text(json.dumps(audit_record, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    setup_style()
    plot_curves(folder, history, best)
    fig, ax = plt.subplots(figsize=(6.2, 4.8), layout="constrained")
    ratio = confusion / confusion.sum(axis=1, keepdims=True)
    image = ax.imshow(ratio, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(10), yticks=range(10), xticklabels=classes, yticklabels=classes,
           xlabel="预测类别", ylabel="真实类别", title="选模验证集混淆矩阵（按真实类别归一化）")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(confusion[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if ratio[i, j] > 0.58 else "#263345")
    fig.colorbar(image, ax=ax, shrink=0.82, format=PercentFormatter(1))
    fig.savefig(folder / "val_confusion.png", bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({key: audit_record[key] for key in ("checkpoint_epoch", "overall_accuracy",
                                                        "top_misclassification_directions", "phase_checks")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify the completed baseline and render its plots.")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results" / "E01_cnn32_seed42")
    audit(parser.parse_args().run_dir)
