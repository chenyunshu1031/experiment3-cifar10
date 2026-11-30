"""Visualize the verified E46–E49 validation comparisons."""
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter


OUT = Path(__file__).resolve().parent / "results/E46_E49_followup_training"
INK, MUTED, GRID = "#172B3A", "#506272", "#E2E9EF"
TEAL, BLUE, RUST, GRAY = "#146B70", "#285B8B", "#AF5237", "#627286"


def records(study):
    folder = OUT / study
    evidence = json.loads((folder / "evidence.json").read_text(encoding="utf-8"))
    with (folder / "val_predictions.npz").open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != evidence["predictions_sha256"]:
            raise ValueError(f"Predictions changed after verification: {study}")
    return evidence


def theme():
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.spines.bottom": False,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "axes.unicode_minus": False,
    })


def figure(title, subtitle, footer):
    fig = plt.figure(figsize=(14.4, 6.1), facecolor="white")
    fig.text(.066, .936, title, fontsize=23, weight="bold", va="center")
    fig.text(.067, .879, subtitle, fontsize=11, color=MUTED, va="center")
    fig.text(.067, .045, footer, fontsize=9.5, color=MUTED, va="center")
    return fig


def panel(ax, title, grid):
    ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=18)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, linewidth=.75)


def architecture(e46, e47):
    fig = figure("EfficientNet-B0析因实验与五骨干复验",
                 "CIFAR-10模型选择验证集　｜　固定12轮，种子42、2026、3407",
                 "E46细线连接同种子，粗线为均值。E47小点为各次结果，圆点与横线为均值±样本标准差。")
    left = fig.add_axes([.067, .18, .372, .57])
    right = fig.add_axes([.602, .18, .328, .57])
    panel(left, "E46　输入尺寸与初始化的交互", "y")
    for init, label, color, marker in (("random", "随机初始化", GRAY, "s"),
                                      ("imagenet", "ImageNet预训练", TEAL, "o")):
        values = np.array([[100 * row[f"{size}_{init}"]["accuracy"] for size in (32, 96)]
                           for row in e46["seeds"].values()])
        for seed in values:
            left.plot([0, 1], seed, color=color, alpha=.20, linewidth=1.2, zorder=1)
        avg = values.mean(0)
        left.plot([0, 1], avg, marker=marker, color=color, linewidth=2.4,
                  markersize=7.5, label=label, zorder=3)
        for index, value in enumerate(avg):
            left.annotate(f"{value:.3f}%", (index, value), (0, 9), textcoords="offset points",
                          va="bottom", ha="center", color=color, fontsize=10.5, weight="bold")
    left.set(xlim=(-.22, 1.22), ylim=(48, 103), ylabel="验证准确率",
             xticks=[0, 1], xticklabels=["32×32输入", "96×96输入"])
    left.yaxis.set_major_locator(MultipleLocator(10))
    left.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    left.legend(loc="upper left", borderaxespad=.1, fontsize=9.5)

    panel(right, "E47　五骨干的三种子表现", "x")
    names = {"vgg11_bn": "VGG11-BN", "efficientnet_b0": "EfficientNet-B0",
             "resnet18": "ResNet-18", "mobilenet_v3_large": "MobileNetV3-Large", "deit_tiny": "DeiT-Tiny"}
    groups = [(names[key], [100*row[key]["accuracy"] for row in e47["seeds"].values()]) for key in names]
    groups.sort(key=lambda x: mean(x[1]), reverse=True)
    for pos, (_, values) in enumerate(groups):
        avg, sd = mean(values), stdev(values)
        color = TEAL if pos == 0 else BLUE if pos == 1 else GRAY
        right.scatter(values, np.full(3, pos+.20), s=20, color=color, alpha=.48, zorder=3)
        right.errorbar(avg, pos-.09, xerr=sd, color=color, marker="o", markersize=6,
                       elinewidth=2, capsize=3, zorder=4)
        right.text(96.84, pos-.09, f"{avg:.3f}%", va="center", ha="right", color=color,
                   fontsize=10.5, weight="bold")
    right.set(ylim=(4.52, -.52), xlim=(94.05, 96.92), yticks=range(5),
              yticklabels=[name for name, _ in groups], xlabel="验证准确率")
    right.set_xticks([94.5, 95, 95.5, 96, 96.5])
    right.xaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    fig.savefig(OUT / "E46_E47_尺度初始化与骨干复验.png", dpi=200)
    plt.close(fig)


def paired_intervals():
    rng = np.random.default_rng(49)
    with np.load(OUT / "E49/val_predictions.npz") as data:
        labels = data["labels"]
        for arm in ("four_stage", "narrow_three_stage"):
            original = data[f"{arm}_supervised"].argmax(1) == labels
            distilled = data[f"{arm}_distilled"].argmax(1) == labels
            difference = distilled.astype(np.int8) - original
            counts = sum(rng.choice(block, size=(10_000, len(block))).sum(1)
                         for category in np.unique(labels) for block in (difference[labels == category],))
            yield 100 * difference.mean(), 100 * np.quantile(counts, [.025, .975]) / len(labels)


def training_strategies(e48, e49):
    fig = figure("翻转一致性与知识蒸馏",
                 "CIFAR-10模型选择验证集　｜　固定训练种子42",
                 "E48门控统一追加400个视图。E49横线为固定权重的逐图配对重抽样95%区间。")
    agreement = fig.add_axes([.203, .245, .126, .46])
    accuracy = fig.add_axes([.375, .245, .157, .46], sharey=agreement)
    distilled = fig.add_axes([.650, .245, .285, .46])
    fig.text(.068, .772, "E48　训练视图与一致性约束", fontsize=14, weight="bold")
    fig.text(.650, .772, "E49　蒸馏的验证准确率差值", fontsize=14, weight="bold")
    labels = ("原单视图训练", "双视图监督", "双视图监督＋KL")
    modes = ("original_single_view_training", "two_view_supervised", "two_view_kl")
    agreement.set_title("原图与翻转分歧率", pad=9, fontsize=10.5)
    accuracy.set_title("验证准确率", pad=9, fontsize=10.5)
    for ax in (agreement, accuracy, distilled):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=.75)
    for pos, name in enumerate(modes):
        stats = e48["arms"][name]
        disagreement = stats["original_flip_disagreement"] * 100
        single, gated = [stats[f"calibrated_{key}"]["accuracy"] * 100
                         for key in ("single", "gate10pct")]
        color = (GRAY, BLUE, TEAL)[pos]
        agreement.barh(pos, disagreement, height=.34, color=color, zorder=3)
        agreement.text(disagreement+.055, pos, f"{disagreement:.3f}%", va="center", fontsize=9)
        accuracy.plot([single, gated], [pos, pos], color="#A5B7C4", linewidth=2.2)
        accuracy.scatter(single, pos, s=35, facecolor="white", edgecolor=BLUE, linewidth=1.4, zorder=3)
        accuracy.scatter(gated, pos, s=37, facecolor=TEAL, edgecolor="white", linewidth=.35, zorder=4)
        accuracy.annotate(f"{single:.3f}%", (single, pos), (0, -10), textcoords="offset points",
                          ha="center", va="top", fontsize=9.3, color=BLUE)
        accuracy.annotate(f"{gated:.3f}%", (gated, pos), (0, 9), textcoords="offset points",
                          ha="center", fontsize=9.3, color=TEAL)
    agreement.set(xlim=(0, 3.08), xticks=[0, 1, 2, 3], yticks=range(3), yticklabels=labels, ylim=(2.58, -.55))
    accuracy.set(xlim=(96.24, 96.77), xticks=[96.3, 96.5, 96.7])
    accuracy.tick_params(axis="y", labelleft=False)
    agreement.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    accuracy.xaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    accuracy.scatter([], [], s=35, facecolor="white", edgecolor=BLUE, label="单视图")
    accuracy.scatter([], [], s=35, color=TEAL, label="10%门控")
    accuracy.legend(loc="upper center", bbox_to_anchor=(.49, -.115), ncols=2,
                    fontsize=9, handletextpad=.25, columnspacing=.55)
    distilled.axvline(0, color="#798794", linestyle="--", linewidth=1)
    for pos, ((arm, label), (delta, (low, high))) in enumerate(zip(
            (("four_stage", "四段CNN"), ("narrow_three_stage", "窄三段CNN")), paired_intervals())):
        row = e49["arms"][arm]
        original, after = (row[key]["accuracy"] * 100 for key in ("supervised", "distilled"))
        if not np.isclose(delta, row["validation_delta_pp"]):
            raise ValueError(f"Distillation effect did not match saved predictions: {arm}")
        color = TEAL if delta >= 0 else RUST
        distilled.errorbar(delta, pos, xerr=[[delta-low], [high-delta]], marker="o", markersize=7.5,
                           color=color, elinewidth=2.4, capsize=3, zorder=3)
        distilled.text(delta, pos-.18, f"{delta:+.3f}", color=color,
                       ha="center", va="bottom", fontsize=10.5, weight="bold")
        distilled.annotate(f"{label}\n{original:.3f}% → {after:.3f}%", (0, pos),
                           xycoords=distilled.get_yaxis_transform(), xytext=(-7, 0),
                           textcoords="offset points", ha="right", va="center", fontsize=9.6)
    distilled.set(xlim=(-1.65, 1.87), ylim=(1.56, -.58), yticks=[],
                  xticks=[-1.5, -1, -.5, 0, .5, 1, 1.5], xlabel="蒸馏后相对普通监督的差值（百分点）")
    distilled.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+g}" if x else "0"))
    fig.savefig(OUT / "E48_E49_翻转一致性与知识蒸馏.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    theme()
    architecture(records("E46"), records("E47"))
    training_strategies(records("E48"), records("E49"))
