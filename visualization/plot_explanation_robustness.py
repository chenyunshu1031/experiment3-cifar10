"""Plot class-specific explanations and the fixed-sample deletion analysis."""
import hashlib

import numpy as np
from matplotlib import pyplot as plt

from visualization.analyze_baseline import read_json, setup_style
from visualization.plot_selected_explanations import LABELS
from experiments.training_optimization.run_training import RESULTS


OUT = RESULTS / "E40_explanation_robustness"
CLASSES = {"dog": "狗", "horse": "马", "frog": "蛙", "cat": "猫"}


def plot_case(case_index, results, arrays):
    figure, axes = plt.subplots(6, 5, figsize=(9.5, 9.5), layout="constrained")
    image = arrays["case_images"][case_index]
    names = ("原图与解释目标", "Grad-CAM", "Score-CAM", "IG灰图基准", "IG模糊基准")
    for row, (key, name) in enumerate(LABELS.items()):
        result = results[key]["cases"][case_index]
        maps = arrays[f"{key}_maps"][case_index]
        for target, label in enumerate(result["targets"]):
            for col, title in enumerate(names):
                axis = axes[2*row+target, col]
                axis.imshow(image, interpolation="nearest")
                if col == 0:
                    role = "真实类" if target == 0 else "竞争类"
                    axis.set_xlabel(f"{name}\n{role}为{CLASSES.get(label, label)}", fontsize=9)
                else:
                    heat = maps[col-1, target]
                    if col <= 2:
                        scale = max(float(np.ptp(heat)), 1e-9)
                        heat = (heat - heat.min()) / scale
                        axis.imshow(heat, cmap="inferno", vmin=0, vmax=1, alpha=.75*heat)
                    else:
                        scale = max(float(np.abs(maps[col-1]).max()), 1e-9)
                        heat = heat / scale
                        axis.imshow(heat, cmap="RdBu_r", vmin=-1, vmax=1, alpha=.80*np.abs(heat))
                axis.set(xticks=[], yticks=[])
                for spine in axis.spines.values():
                    spine.set_visible(False)
                if row == target == 0:
                    axis.set_title(title, fontsize=10)
    figure.supxlabel("积分梯度中，红色提高目标类分数，蓝色降低目标类分数。", fontsize=10)
    figure.savefig(OUT / f"case_{result['index']}_attributions.png", dpi=240, facecolor="white")
    plt.close(figure)


def plot_deletion(evidence):
    figure, axes = plt.subplots(1, 3, figsize=(9.2, 2.8), layout="constrained")
    fractions = 100 * np.array(evidence["covered_area_fractions"])
    for axis, (key, name) in zip(axes, LABELS.items()):
        row = evidence["models"][key]["deletion"]
        axis.plot(fractions, row["mean_hot_drop"], "o-", color="#096A82", label="按热度排序", markersize=3.5)
        axis.plot(fractions, row["mean_random_drop"], "s--", color="#666666", label="随机排序", markersize=3)
        axis.set_title(name, fontsize=11)
        axis.set(xlim=(-2, 102), xticks=[0, 25, 50, 75, 100], xlabel="遮挡面积（%）")
        axis.grid(axis="y", alpha=.23)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("真实类分差平均下降量")
    axes[-1].legend(loc="lower right", frameon=False, fontsize=9)
    figure.savefig(OUT / "deletion_curves.png", dpi=300, facecolor="white")
    plt.close(figure)


def main():
    setup_style()
    evidence = read_json(OUT / "evidence.json")
    path = OUT / "attributions_and_deletion.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == evidence["arrays_sha256"]
    with np.load(path) as arrays:
        for i in range(len(arrays["case_indices"])):
            plot_case(i, evidence["models"], arrays)
    plot_deletion(evidence)


if __name__ == "__main__":
    main()
