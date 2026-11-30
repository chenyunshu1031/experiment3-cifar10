"""Plot the main comparisons from the completed coursework supplements."""
import csv

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from visualization.analyze_baseline import ROOT, read_json, setup_style


RESULTS = ROOT / "results"
OUT = ROOT / "reproduction_runs" / "final_supplement_figures"
BLUE, GRAY, AMBER = "#156783", "#748293", "#B5572D"
INK = "#1D3446"


def csv_rows(study):
    with (RESULTS / study / "validation_comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plot():
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.get_layout_engine().set(h_pad=.18, w_pad=.16, hspace=.12, wspace=.08)
    fig.suptitle("CIFAR-10补测结果", x=.035, ha="left", fontsize=21, color=INK, weight="bold")
    for axis in axes.flat:
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#E1E6EB", linewidth=.7)
        axis.tick_params(labelsize=10)
        axis.spines[["left", "bottom"]].set_color("#B7C1C9")

    ax = axes[0, 0]
    rows = csv_rows("E31_transfer_families")
    names = ["EfficientNet-B0", "VGG11-BN", "ResNet-18", "MobileNetV3-Large", "DeiT-Tiny"]
    values = [float(row["val_accuracy"]) for row in rows]
    ax.scatter(values, names, c=[BLUE, *([GRAY] * 4)], s=48, zorder=3)
    for i, value in enumerate(values):
        ax.annotate(f"{value:.3%}", (value, i), xytext=(8, 0), textcoords="offset points", va="center", fontsize=10)
    ax.set(xlim=(.947, .965), xlabel="最佳验证准确率", ylim=(4.5, -.55))
    ax.set_xticks([.95, .955, .96, .965])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_title("12轮预训练微调  ·  E31", loc="left", fontsize=13, color=INK)

    ax = axes[0, 1]
    rows = read_json(RESULTS / "E33_E34_attention_backbones" / "scratch_backbones.json")["runs"]
    names = ["CIFAR版ResNet-18", "EfficientNet-B0无SE", "EfficientNet-B0有SE"]
    values = [rows[key]["val_accuracy"] for key in ("resnet18", "efficientnet_no_se", "efficientnet_native_se")]
    ax.scatter(values, names, c=[BLUE, GRAY, GRAY], s=48, zorder=3)
    for i, value in enumerate(values):
        ax.annotate(f"{value:.3%}", (value, i), xytext=(8, 0), textcoords="offset points", va="center", fontsize=10)
    ax.set(xlim=(.887, .969), xlabel="最佳验证准确率", ylim=(2.55, -.55))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title("32×32从零训练60轮  ·  E34", loc="left", fontsize=13, color=INK)

    ax = axes[1, 0]
    rows = {row["augmentation"]: row for row in csv_rows("E37_transfer_augmentation")}
    keys = ("basic", "randaugment", "mixup", "cutmix", "erase")
    names = ("裁剪＋翻转", "RandAugment", "Mixup", "CutMix", "随机擦除")
    pos = np.arange(len(keys))
    for field, offset, color, shape, label in (("clean_accuracy_fp32", -.12, BLUE, "o", "干净图"),
                                               ("occlusion_accuracy_fp32", .12, AMBER, "s", "12×12遮挡")):
        values = [float(rows[key][field]) for key in keys]
        ax.scatter(values, pos+offset, color=color, marker=shape, s=31, label=label, zorder=3)
        for i, value in enumerate(values):
            ax.annotate(f"{value:.3%}", (value, i+offset), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set(yticks=pos, yticklabels=names, xlim=(.85, .984), ylim=(4.65, -.65), xlabel="FP32验证准确率")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), fontsize=9, frameon=False, ncols=2)
    ax.set_title("EfficientNet-B0的增强对照  ·  E37", loc="left", pad=25, fontsize=13, color=INK)

    ax = axes[1, 1]
    repeats = read_json(RESULTS / "E41_transfer_loss_repeats" / "evidence.json")["results"]
    pos = np.arange(len(repeats))
    values = [row["paired"]["delta_pp"] for row in repeats.values()]
    calibration = [row["ece_delta_pp"] for row in repeats.values()]
    ax.barh(pos-.15, values, height=.25, color=BLUE, label="准确率变化")
    ax.barh(pos+.15, calibration, height=.25, color=AMBER, label="ECE变化（越低越好）")
    for i, (accuracy, ece) in enumerate(zip(values, calibration)):
        ax.text(accuracy+.04, i-.15, f"+{accuracy:.3f}", va="center", fontsize=10)
        ax.text(ece+.04, i+.15, f"+{ece:.2f}", va="center", fontsize=10)
    ax.set(yticks=pos, yticklabels=[f"种子{seed}" for seed in repeats], xlim=(0, 1.98),
           ylim=(2.55, -.55), xlabel="相对普通交叉熵的差值（百分点）")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), fontsize=9, frameon=False, ncols=2)
    ax.set_title("0.05标签平滑的三种子复验  ·  E41", loc="left", pad=25, fontsize=13, color=INK)
    fig.savefig(OUT / "实验三_补测结果总览.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
