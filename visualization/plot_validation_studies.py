import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visualization.analyze_baseline import setup_style
from experiments.training_optimization.run_training import BASE, RESULTS, TUNED


def plot_calibration():
    folder = RESULTS / "E19_calibration"
    doc = json.loads((folder / "evidence.json").read_text(encoding="utf-8"))
    names = ["自建 CNN", "预训练 ResNet-18", "组合＋标签平滑", "组合＋普通交叉熵"]
    models = list(zip(doc["model_results"].items(), names))
    for filename, grid, size, plotted in (
        ("reliability.png", (2, 2), (7, 6.4), models),
        ("reliability_report.png", (1, 2), (7, 2.6), models[1:3]),
    ):
        fig, axs = plt.subplots(*grid, figsize=size, layout="constrained")
        for ax, ((name, result), title) in zip(axs.flat, plotted):
            ax.plot([0, 1], [0, 1], linestyle="--", color="#9A9A9A", lw=1)
            for key, color, label in (("before", "#835140", "校准前"), ("after", "#1D687D", "校准后")):
                filled = [b for b in result[key]["bins"] if b["count"]]
                if sum(b["count"] for b in filled) != doc["eval_n"]:
                    raise ValueError(f"Bin counts do not cover the evaluation set: {name}")
                ax.scatter([b["mean_confidence"] for b in filled], [b["accuracy"] for b in filled],
                           s=[7 + 37 * np.sqrt(b["count"] / doc["eval_n"]) for b in filled], alpha=0.78,
                           color=color, label=f"{label} ECE={result[key]['ece_15']:.2%}")
            if result["before"]["accuracy"] != result["after"]["accuracy"]:
                raise ValueError("Expected the same accuracy before and after positive temperature scaling")
            ax.set(xlabel="平均置信度", ylabel="实际正确率", xlim=(0, 1.02), ylim=(0, 1.04),
                   title=f"{title}（T={result['temperature']:.2f}）")
            ax.legend(loc="upper left", fontsize=7, frameon=False)
        fig.savefig(folder / filename, dpi=220)
        plt.close(fig)


def plot_explanations():
    folder = RESULTS / "E17_validation_explanations"
    doc = json.loads((folder / "evidence.json").read_text(encoding="utf-8"))
    short = {"both_correct": "两者正确", "corrected": "微调纠正", "new_error": "微调新增错分", "both_wrong": "两者错分"}
    with np.load(folder / "maps.npz") as maps:
        for filename, grid, size, groups in (
            ("grad_cam.png", (4, 3), (6.6, 7.9), set(short)),
            ("grad_cam_report.png", (2, 6), (7.0, 2.75), set(short)),
        ):
            fig, axes = plt.subplots(*grid, figsize=size, layout="constrained")
            panels = iter(axes.flat)
            for index, sample in enumerate(doc["examples"]):
                if sample["group"] not in groups:
                    continue
                image = maps["images"][index]
                ax = next(panels)
                ax.imshow(image, interpolation="nearest")
                ax.set_title(f"{short[sample['group']]}·{sample['index']}\n目标 {sample['truth']}", fontsize=8)
                ax.set_axis_off()
                for name, title in ((BASE, "CNN"), (TUNED, "微调")):
                    evidence = doc["models"][name]["samples"][index]
                    ax = next(panels)
                    heat = maps[f"{name}_{index}_heat"]
                    ax.imshow(image, interpolation="nearest")
                    if not evidence["map_empty"]:
                        ax.imshow(heat, cmap="magma", vmin=0, vmax=1, alpha=0.65 * heat)
                    suffix = " 无正响应" if evidence["map_empty"] else ""
                    ax.set_title(f"{title} 预测 {evidence['prediction']}\n热图{'×'.join(map(str,evidence['cam_grid']))}{suffix}", fontsize=8)
                    ax.set_axis_off()
            fig.savefig(folder / filename, dpi=220)
            plt.close(fig)
        fig, axs = plt.subplots(2, 3, figsize=(6.2, 4), layout="constrained")
        for row, name in enumerate((BASE, TUNED)):
            for stage, ax in enumerate(axs[row]):
                feature = maps[f"{name}_1_stage{stage}"]
                ax.imshow(feature, cmap="viridis", interpolation="nearest", vmin=0)
                title = "CNN" if name == BASE else "微调"
                ax.set_title(f"{title} 阶段 {stage+1} · {'×'.join(map(str,feature.shape))}", fontsize=8)
                ax.set_axis_off()
        fig.savefig(folder / "feature_maps.png", dpi=220)
        plt.close(fig)


def plot_preview():
    folder = RESULTS / "E20_robustness"
    translations = {"clean": "原图", "noise": "噪声", "blur": "模糊", "occlusion": "遮挡"}
    with np.load(folder / "perturbation_preview.npz") as data:
        panels = data["panels"]
        fig, axes = plt.subplots(4, 10, figsize=(9.6, 4.2), layout="constrained")
        for row, sample in enumerate(data["indices"]):
            for col, label in enumerate(data["labels"]):
                ax = axes[row, col]
                ax.imshow(panels[col, row].clip(0, 1), interpolation="nearest")
                ax.set_axis_off()
                kind, strength = label.split()
                if row == 0:
                    ax.set_title(translations[kind] + (f"\n{strength}" if col else ""), fontsize=8)
                if col == 0:
                    ax.text(-0.05, 0.5, str(sample), ha="right", va="center", transform=ax.transAxes, fontsize=7)
        fig.savefig(folder / "perturbation_preview.png", dpi=200)
        plt.close(fig)


def plot_robustness():
    folder = RESULTS / "E20_robustness"
    evidence = json.loads((folder / "evidence.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(8.3, 2.9), layout="constrained", sharey=True)
    for ax, kind, title in zip(axes, ("noise", "blur", "occlusion"), ("高斯噪声 σ", "高斯模糊 σ", "遮挡边长（像素）")):
        condition = [r for r in evidence["conditions"] if r["kind"] in ("clean", kind)]
        for cell, color in zip(("R00", "R01", "R10", "R11"), ("#575757", "#A75D41", "#456C9B", "#26795D")):
            ax.plot([r["severity"] for r in condition], [100*r["outcomes"][cell]["accuracy"] for r in condition],
                    marker="o", markersize=3, linewidth=1.05, label=cell, color=color)
        ax.set_xlabel(title)
        ax.yaxis.grid(True, alpha=0.3)
    axes[0].set_ylabel("验证准确率（%）")
    axes[2].legend(frameon=False, fontsize=7)
    fig.savefig(folder / "robustness_curves.png", dpi=230)
    plt.close(fig)


def plot_gating():
    folder = RESULTS / "E21_gating"
    doc = json.loads((folder / "evidence.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(5.3, 3.2), layout="constrained")
    gates = list(doc["lookup"].items())
    ax.plot([100 * r["extra_rate"] for _, r in gates], [100 * r["accuracy"] for _, r in gates], "o-",
            markersize=4, color="#286E7B", linewidth=1, label="低置信度门控")
    for threshold, row in gates:
        ax.annotate(threshold, (100 * row["extra_rate"], 100 * row["accuracy"]), xytext=(3, 5),
                    textcoords="offset points", fontsize=8)
    for key, label in (("single_view", "单视图"), ("all_flip", "全量双视图")):
        row = doc[key]
        ax.scatter(100 * row["extra_rate"], 100 * row["accuracy"], color="#81705D", marker="s", s=22, label=label)
    random = doc["random_matched"]
    ax.scatter([100 * r["extra_rate"] for r in random], [100 * r["accuracy"] for r in random],
               color="#BB6D61", marker="x", s=20, label="随机匹配，5 个种子")
    ax.set(xlabel="使用额外视图的样本占比（%）", ylabel="验证准确率（%）")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.yaxis.grid(True, alpha=0.3)
    fig.savefig(folder / "gating_accuracy.png", dpi=230)
    plt.close(fig)


def plot_cost():
    folder = RESULTS / "E22_inference_cost"
    doc = json.loads((folder / "evidence.json").read_text(encoding="utf-8"))
    gate_path = RESULTS / "E21_gating" / "evidence.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    chosen = gate["lookup"][str(gate["chosen_threshold"])]
    labels = {BASE: "自建 CNN", "E02_resnet32_seed42": "CIFAR ResNet-18",
              "E10_R11_seed42": "SE＋擦除", TUNED: "预训练微调"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.2, 3.2), layout="constrained")
    for name, row in doc["rows"].items():
        latency = row["batch"]["1"]["single"]["median_ms"]
        accuracy = 100 * row["validation_accuracy_gpu_amp"]
        left.scatter(latency, accuracy, s=25, color="#286E7B")
        offset = {BASE: (5, 6), "E02_resnet32_seed42": (-13, -14),
                  "E10_R11_seed42": (9, 16), TUNED: (-12, 15)}[name]
        left.annotate(labels[name], (latency, accuracy), xytext=offset, textcoords="offset points",
                      ha="right" if offset[0] < 0 else "left", va="center", fontsize=7,
                      arrowprops={"arrowstyle": "-", "color": "#626262", "linewidth": 0.55})
    left.margins(x=0.28, y=0.2)
    left.set(xlabel="单图推理中位数（毫秒）", ylabel="验证准确率（%）", title="模型准确率与成本")
    data = doc["rows"][TUNED]["batch"]["64"]
    rules = [("single", "单视图", gate["single_view"]), ("gate", "门控", chosen), ("all_flip", "全量翻转", gate["all_flip"])]
    for policy, title, scores in rules:
        latency = data[policy]["median_ms"]
        accuracy = 100 * scores["accuracy"]
        right.scatter(latency, accuracy, s=25, color="#A75D41")
        right.annotate(title, (latency, accuracy), xytext=(3, 6), textcoords="offset points", fontsize=7)
    right.margins(x=0.24, y=0.2)
    right.set(xlabel="64张批量推理中位数（毫秒）", ylabel="验证准确率（%）", title="预训练模型的推理策略")
    for ax in (left, right):
        ax.yaxis.grid(True, alpha=0.28)
    fig.savefig(folder / "accuracy_cost.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    plots = {"E17": plot_explanations, "E19": plot_calibration, "preview": plot_preview,
             "E20": plot_robustness, "E21": plot_gating, "E22": plot_cost}
    parser.add_argument("study", choices=tuple(plots))
    args = parser.parse_args()
    setup_style()
    plots[args.study]()
