import json
import math
import statistics

from experiments.training_optimization.collect_training_milestone import complete_summary, same_record, status
from experiments.training_optimization.run_training import BASE, FULL, RESULTS, SCREEN, best_at, metrics, rank_key, summary_in, write_json


STAGES = ("E07", "E08", "E09", "E10", "E11", "E18", "E15", "E10_repeat")
CELLS = {"R00": ("resnet32", "basic"), "R01": ("resnet32", "erase"),
         "R10": ("se32", "basic"), "R11": ("se32", "erase")}
SEEDS = [42, 2026, 3407]


def config(name):
    return json.loads((RESULTS / name / "config.json").read_text(encoding="utf-8"))


def equal_protocols(names, changes):
    compared = [{key: val for key, val in config(name).items() if key not in changes} for name in names]
    if any(current != compared[0] for current in compared[1:]):
        raise ValueError(f"Unexpected configuration differences between {names}")


def check_screen(items, variation):
    equal_protocols([row["run"] for row in items.values()], variation)
    for item in items.values():
        if not same_record(item, best_at(item["run"], SCREEN), "seconds"):
            raise ValueError(f"Invalid 25-epoch screening record: {item['run']}")


def verify_repeat(record, base, selected):
    if record["seeds"] != SEEDS or set(record["runs"]) != {base, selected}:
        raise ValueError("Unexpected replication seeds or candidate")
    scores = {}
    verified = {}
    for model, names in record["runs"].items():
        equal_protocols(names, {"seed"})
        if [config(name)["seed"] for name in names] != SEEDS:
            raise ValueError(f"Seed mismatch in {names}")
        verified[model] = [complete_summary(name, config(name)["epochs"]) for name in names]
        scores[model] = [v["val_accuracy"] for v in verified[model]]
        expected = [statistics.mean(scores[model]), statistics.stdev(scores[model])]
        if not all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(expected, record["mean_sd"][model])):
            raise ValueError("Three-seed mean and standard deviation do not reproduce")
    expected = [a - b for a, b in zip(scores[selected], scores[base])]
    if not all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(expected, record["paired_differences"])):
        raise ValueError("Paired differences do not reproduce")
    return record | {"results": verified}


def verify_interaction(record, screen):
    if record["seeds"] != SEEDS or set(record["runs"]) != set(CELLS):
        raise ValueError("Expected the full 2x2 study with three paired seeds")
    results = {}
    all_names = []
    scores = {}
    for cell, names in record["runs"].items():
        if len(names) != 3 or names[0] != screen[cell]["run"]:
            raise ValueError(f"Incorrect original or extra runs for {cell}")
        for seed, name in zip(SEEDS, names):
            cfg = config(name)
            if (cfg["seed"], cfg["model"], cfg["augment"], cfg["epochs"]) != (seed, *CELLS[cell], FULL):
                raise ValueError(f"Unmatched factorial experiment configuration: {name}")
        results[cell] = [complete_summary(name, FULL) for name in names]
        scores[cell] = [row["val_accuracy"] for row in results[cell]]
        if scores[cell] != record["accuracies"][cell]:
            raise ValueError("Interaction run log does not reproduce the recorded accuracy")
        all_names.extend(names)
    if len(set(all_names)) != 12:
        raise ValueError("Expected twelve distinct runs")
    equal_protocols(all_names, {"model", "augment", "seed"})
    without_erase = [(a - b) * 100 for a, b in zip(scores["R10"], scores["R00"])]
    with_erase = [(a - b) * 100 for a, b in zip(scores["R11"], scores["R01"])]
    interaction = [a - b for a, b in zip(with_erase, without_erase)]
    if not all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(interaction, record["interaction_pp"])):
        raise ValueError("Paired interaction estimate does not reproduce")
    above = sum(v > 1e-9 for v in interaction)
    below = sum(v < -1e-9 for v in interaction)
    return record | {"full_runs_verified": 12, "results": results,
                     "cell_mean_sd": {cell: [statistics.mean(vals), statistics.stdev(vals)] for cell, vals in scores.items()},
                     "se_without_erase_pp": without_erase, "se_with_erase_pp": with_erase,
                     "interaction_sign_count": {"positive": above, "negative": below, "zero": 3 - above - below}}


def collect(queue):
    decisions = queue["decisions"]
    out = {name: decisions[name] for name in STAGES if name in queue["completed"]}
    if "E07" in out:
        check_screen(out["E07"]["results"], {"augment"})
    if "E08" in out:
        check_screen(out["E08"]["results"], {"loss", "label_smoothing"})
    if "E09" in out:
        check_screen(out["E09"], {"model", "attention_reduction"})
    if "E10" in out:
        check_screen(out["E10"]["screen"], {"model", "augment"})
        for cell in out["E10"]["shortlist"]:
            complete_summary(out["E10"]["full"][cell]["run"], FULL)
    if "E11" in out:
        equal_protocols([row["run"] for row in out["E11"].values()], {"loss", "label_smoothing", "scheduler"})
        for item in out["E11"].values():
            complete_summary(item["run"], FULL)
    if "E18" in out:
        equal_protocols([row["run"] for row in out["E18"].values()], {"stem"})
        grid = {"imagenet32": [8, 4, 2, 1], "pool32": [16, 8, 4, 2], "cifar_no_pool": [32, 16, 8, 4]}
        out["E18"] = {key: complete_summary(row["run"], FULL) | {"stage_grid_edges": grid[key]}
                      for key, row in out["E18"].items()}
    if "E15" in out:
        out["E15"] = verify_repeat(out["E15"], BASE, out["E15"]["frozen_winner"])
    if "E10_repeat" in out:
        out["E10_repeat"] = verify_interaction(out["E10_repeat"], out["E10"]["screen"])
    return out


def percent(value):
    return f"{value * 100:.2f}%"


def minutes(seconds):
    return f"{seconds / 60:.1f} 分钟"


def write_note(data):
    lines = ["实验三 第二批正式对照结果", "4,000 张固定验证图像。比较使用验证集最佳权重。耗时累计训练与验证轮次。", ""]
    for stage, title, rows in (
        ("E07", "增强策略，25 轮比较", data["E07"]["results"]),
        ("E08", "训练损失，25 轮比较。验证损失统一为普通交叉熵", data["E08"]["results"]),
        ("E09", "注意力压缩比，25 轮比较", data["E09"]),
        ("E11", "组合消融，各组 60 轮", data["E11"]),
        ("E18", "入口结构，各组 60 轮", data["E18"]),
    ):
        lines.append(f"{stage} {title}")
        for label, row in rows.items():
            spatial = ", 阶段边长 " + "/".join(str(x) for x in row["stage_grid_edges"]) if "stage_grid_edges" in row else ""
            lines.append(f"{label:21} {percent(row['val_accuracy']):>7}  loss {row['val_loss']:.4f}  "
                         f"最佳轮 {row['best_epoch']:>2}  {minutes(row['seconds'])}{spatial}")
        lines.append("")
    e15 = data["E15"]
    lines.append("E15 先用种子 42 选模型，再用种子 2026 和 3407 复验")
    for name, stats in e15["mean_sd"].items():
        rows = e15["results"][name]
        lines.append(f"{name}  {', '.join(percent(r['val_accuracy']) for r in rows)}  "
                     f"均值 {percent(stats[0])}  样本标准差 {stats[1] * 100:.3f} 个百分点")
    lines.append("同种子差值（候选减 CNN，百分点）  " + ", ".join(f"{x * 100:.3f}" for x in e15["paired_differences"]))
    lines.extend(("", "E10 四组 × 三种子，各跑满 60 轮。基础裁剪和翻转在四组保持一致。",
                  "R00 无 SE 无擦除，R01 仅擦除，R10 仅 SE，R11 同时启用。两组 SE 使用压缩比 16，擦除概率 0.25。",
                  "前 25 轮筛选名次靠前的两组  " + ", ".join(data["E10"]["shortlist"])))
    experiment = data["E10_repeat"]
    for cell, series in experiment["accuracies"].items():
        mean, sd = experiment["cell_mean_sd"][cell]
        lines.append(f"{cell}  {', '.join(percent(x) for x in series)}  均值 {percent(mean)}  SD {sd*100:.3f} 个百分点")
    lines.append("交互项 = (R11 − R01) − (R10 − R00)，单位为百分点。")
    lines.append("种子 42 / 2026 / 3407  " + ", ".join(f"{v:+.3f}" for v in experiment["interaction_pp"]))
    mean, sd = experiment["mean_sd_pp"]
    lines.append(f"均值 {mean:+.3f}，样本标准差 {sd:.3f}。")
    directions = experiment["interaction_sign_count"]
    if directions["positive"] == 3:
        lines.append("三个种子的交互项都为正。在本设置下观察到方向一致的正互补，三个种子的范围仍有限。")
    elif directions["negative"] == 3:
        lines.append("三个种子的交互项都为负。在本设置下，没有观察到稳定的正互补。")
    else:
        lines.append("交互项方向在三个种子间未保持一致。这批证据不足以支持稳定的正互补。")
    lines.append("官方测试集保留给最终评估。独立校准与后续解释分析见任务计划。")
    (RESULTS / "第二批正式对照结果.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_interaction(experiment):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from visualization.analyze_baseline import setup_style

    setup_style()
    fig, (left, right) = plt.subplots(1, 2, layout="constrained", figsize=(7.6, 3.0))
    keys = list(CELLS)
    colors = ["#3B7389", "#77623F", "#6D6989"]
    for index, (seed, color) in enumerate(zip(SEEDS, colors)):
        y = [experiment["accuracies"][key][index] * 100 for key in keys]
        left.plot(keys, y, color=color, lw=0.85, marker="o", markersize=3, label=str(seed))
    left.set(ylabel="验证准确率（%）", xlabel="组合配置")
    left.set_title("四组结果按种子配对", loc="left", fontsize=10)
    left.legend(frameon=False, fontsize=7.5, ncol=3, loc="lower left")
    left.margins(y=0.24)
    left.yaxis.grid(True, alpha=0.25)
    effects = experiment["interaction_pp"]
    ticks = range(len(SEEDS))
    right.axhline(0, color="#666666", linewidth=0.9)
    right.vlines(ticks, [0] * len(SEEDS), effects, color=colors, linewidth=1.4)
    right.scatter(ticks, effects, color=colors, s=25, zorder=3)
    for tick, effect, color in zip(ticks, effects, colors):
        right.annotate(f"{effect:+.3f}", (tick, effect), xytext=(0, 6 if effect >= 0 else -7),
                       textcoords="offset points", ha="center", va="bottom" if effect >= 0 else "top",
                       fontsize=8, color=color)
    limit = max(max(abs(x) for x in effects), 0.2) * 1.45
    right.set(ylim=(-limit, limit), xticks=list(ticks), xticklabels=[str(s) for s in SEEDS],
              xlabel="配对种子", ylabel="交互项（百分点）")
    right.set_title("擦除对 SE 收益的影响", loc="left", fontsize=10)
    right.yaxis.grid(True, alpha=0.25)
    fig.savefig(RESULTS / "E10_paired_interaction.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    current = status()
    if current["state"] == "failed":
        raise RuntimeError(current["error"])
    result = collect(current)
    missing = [name for name in STAGES if name not in result]
    if missing:
        print(json.dumps({"verified_so_far": list(result), "pending": missing, "active": current["active"]}, ensure_ascii=False))
    else:
        write_json(RESULTS / "milestone_E07_E18_E15.json", result)
        write_note(result)
        plot_interaction(result["E10_repeat"])
        print(json.dumps({"verified": list(result), "interaction": result["E10_repeat"]["interaction_pp"],
                          "cell_mean_sd": result["E10_repeat"]["cell_mean_sd"], "E15": result["E15"]["mean_sd"]}))
