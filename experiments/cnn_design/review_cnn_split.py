"""Check the fixed CIFAR-10 split and compare two CNN learning curves."""
import hashlib
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from visualization.analyze_baseline import DATA, read_json, setup_style
from experiments.training_optimization.run_training import BASE, RESULTS, best_at, metrics, write_json

from src.data.prepare_data import ARCHIVE, make_splits, read_verified_batches, validate_splits

OUT = RESULTS / "E25_cnn_design"
FOUR = "E25_four_stages_seed42"
WIDE = "E25_wide_seed42"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_interval(candidate, reference, labels):
    delta = candidate.astype(int) - reference.astype(int)
    rng = np.random.default_rng(20261128)
    draws = np.zeros(20000)
    for label in range(10):
        group = delta[labels == label]
        probabilities = np.bincount(group + 1, minlength=3) / len(group)
        counts = rng.multinomial(len(group), probabilities, size=len(draws))
        draws += counts[:, 2] - counts[:, 0]
    return {
        "difference_pp": 100 * delta.mean(),
        "stratified_bootstrap_95_pp": (100 * np.quantile(draws / len(delta), [.025, .975])).tolist(),
        "new_correct": int((delta == 1).sum()),
        "new_wrong": int((delta == -1).sum()),
    }


def plot_curves():
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), layout="constrained")
    colors = ("#176E8C", "#AA502B")
    for name, color in zip((BASE, FOUR), colors):
        history = metrics(name)
        best = best_at(name, 60)
        assert [row["epoch"] for row in history] == list(range(1, 61))
        for ax, key, title in zip(axes, ("loss", "accuracy"), ("交叉熵损失", "分类准确率")):
            for split, style in (("train", "--"), ("val", "-")):
                ax.plot([r["epoch"] for r in history], [r[f"{split}_{key}"] for r in history],
                        color=color, ls=style, lw=1.18, alpha=.82 if split == "train" else 1)
            ax.set(xlabel="训练轮次", ylabel=title)
            ax.set_title(title, loc="left", fontsize=10)
            ax.yaxis.grid(True, alpha=.24)
        axes[1].scatter(best["best_epoch"], best["val_accuracy"], s=18, color=color, zorder=4)
        axes[1].annotate(f"第{best['best_epoch']}轮（{best['val_accuracy']:.2%}）",
                         (best["best_epoch"], best["val_accuracy"]),
                         xytext=(-9, -25 if name == BASE else 15), textcoords="offset points",
                         ha="right", color=color, fontsize=8, arrowprops={"arrowstyle": "-", "color": color})
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].legend(handles=[
        Line2D([0], [0], color=colors[0], label="原三段"),
        Line2D([0], [0], color=colors[1], label="最终四段"),
        Line2D([0], [0], color="#666666", ls="--", label="训练"),
        Line2D([0], [0], color="#666666", label="选模验证"),
    ], loc="upper right", ncol=2, frameon=False, fontsize=8)
    fig.savefig(OUT / "cnn_training_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main():
    path = DATA / "cifar10_split_v1.json"
    split = read_json(path)
    audit = read_json(DATA / "cifar10_audit_v1.json")
    groups = split["indices"]
    assert digest(path) == audit["split_sha256"]
    assert [len(groups[k]) for k in ("train", "val_select", "val_cal")] == [45000, 4000, 1000]
    assert sorted(i for group in groups.values() for i in group) == list(range(50000))
    images, source_labels = read_verified_batches(ARCHIVE)
    del images
    assert make_splits(source_labels) == groups
    assert validate_splits(groups, source_labels) == {k: audit["per_class"][k] for k in groups}
    OUT.mkdir(parents=True, exist_ok=True)
    hits = {}
    labels = None
    for name in (BASE, FOUR, WIDE):
        folder = RESULTS / name
        assert read_json(folder / "config.json")["split_sha256"] == audit["split_sha256"]
        with np.load(folder / "val_predictions.npz") as p:
            truth = p["labels"]
            if labels is None:
                labels = truth.copy()
            assert np.array_equal(p["indices"], groups["val_select"]) and np.array_equal(truth, labels)
            assert np.array_equal(truth, source_labels[groups["val_select"]])
            assert p["logits"].shape == (4000, 10) and np.isfinite(p["logits"]).all()
            assert np.bincount(truth, minlength=10).tolist() == [400] * 10
            hits[name] = p["logits"].argmax(1) == truth
        assert hits[name].mean() == best_at(name, 60)["val_accuracy"]
    write_json(OUT / "split_and_pair_review.json", {
        "seed": split["seed"], "split_sha256": audit["split_sha256"],
        "counts": audit["counts"], "per_class": audit["per_class"],
        "training_indices_partitioned_without_overlap": True,
        "split_regenerated_from_verified_archive": True,
        "validation_resolution_pp_per_image": .025,
        "bootstrap_scope": "Same validation images, fixed selected checkpoints, stratified over true classes. No training-seed variation.",
        "bootstrap_repeats": 20000,
        "four_vs_original": paired_interval(hits[FOUR], hits[BASE], labels),
        "wide_vs_four": paired_interval(hits[WIDE], hits[FOUR], labels),
    })
    plot_curves()


if __name__ == "__main__":
    main()
