"""Rebuild CNN learning-curve comparisons from the saved 60-epoch logs."""
import hashlib
from math import isfinite
from statistics import mean

from visualization.analyze_baseline import read_json, setup_style
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
from experiments.training_optimization.run_training import FULL, RESULTS, metrics, rank_key, summary_in, write_json


OUT = RESULTS / "cnn_learning_curves"
DESIGNS = {
    "two_stages": ("两段", "#85620B", (0, (2, 2))),
    "baseline": ("原三段", "#495564", (0, (5, 2))),
    "four_stages": ("四段", "#005F87", "-"),
    "narrow": ("窄三段", "#21734F", (0, (1, 1.8))),
    "wide": ("宽三段", "#674389", (0, (5, 1.8, 1, 1.8))),
    "erase": ("四段＋随机擦除", "#A84013", (0, (6, 1.8, 1.2, 1.8))),
}


def load_run(expected, cache):
    name = expected["run"]
    if name not in cache:
        history = metrics(name)
        summary = summary_in(name)
        if [row["epoch"] for row in history] != list(range(1, FULL + 1)):
            raise ValueError(f"Incomplete history: {name}")
        if any((row["train_n"], row["val_n"]) != (45000, 4000) or
               not all(isfinite(row[f"{part}_{key}"]) for part in ("train", "val")
                       for key in ("loss", "accuracy")) for row in history):
            raise ValueError(f"Invalid logged metrics: {name}")
        best = max(history, key=rank_key)
        assert summary["epochs_completed"] == FULL and summary["best_epoch"] == best["epoch"], name
        for key in ("loss", "accuracy"):
            assert best[f"val_{key}"] == summary["best_val"][key], name
        cache[name] = history, best, summary["config"]
    history, best, _ = cache[name]
    assert expected["epochs"] == FULL, name
    assert expected["best_epoch"] == best["epoch"], name
    for key in ("val_loss", "val_accuracy"):
        assert expected[key] == best[key], name
    return cache[name]


def check_protocol(runs, varying):
    reference, *_ = runs
    reference_history, _, reference_config = reference
    protocol = {k: v for k, v in reference_config.items() if k not in varying}
    schedule = [row["learning_rate"] for row in reference_history]
    for history, _, config in runs:
        assert {k: v for k, v in config.items() if k not in varying} == protocol, config
        assert [row["learning_rate"] for row in history] == schedule, config


def plot_selected_training(run):
    history, best, _ = run
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.50), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for ax, key, label in zip(axes, ("loss", "accuracy"), ("交叉熵损失", "分类准确率")):
        ax.plot(epochs, [row[f"train_{key}"] for row in history],
                color="#606973", lw=1.05, ls=(0, (4, 2)), label="训练")
        ax.plot(epochs, [row[f"val_{key}"] for row in history],
                color="#006582", lw=1.35, label="选模验证")
        ax.set(xlabel="训练轮次", ylabel=label, xlim=(1, 61.5), xticks=(1, 15, 30, 45, 60))
        ax.xaxis.label.set_fontsize(10)
        ax.yaxis.label.set_fontsize(10)
        ax.tick_params(labelsize=10, width=.65, length=3)
        ax.yaxis.grid(True, color="#E4E7E9", lw=.50)
        ax.set_axisbelow(True)
        ax.spines["left"].set_linewidth(.65)
        ax.spines["bottom"].set_linewidth(.65)
    axes[0].legend(loc="upper right", frameon=False, fontsize=10)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].scatter(best["epoch"], best["val_accuracy"], color="#A84013", s=25, zorder=5,
                    edgecolors="white", linewidths=.6)
    axes[1].annotate(f"第{best['epoch']}轮 · {best['val_accuracy']:.2%}",
                     (best["epoch"], best["val_accuracy"]), xytext=(-10, -27),
                     textcoords="offset points", ha="right", color="#89350F", fontsize=10,
                     arrowprops={"arrowstyle": "-", "linewidth": .75, "color": "#89350F"})
    fig.savefig(OUT / "report_curves.png", facecolor="white", dpi=450)
    plt.close(fig)


def compare_figure(filename, groups, *, title):
    height = 1.2 + 2.10 * len(groups)
    fig, axes = plt.subplots(len(groups), 2, figsize=(9.3, height), sharex=True,
                             sharey="col", squeeze=False)
    ink = "#243140"
    for (group_label, runs), (loss_ax, accuracy_ax) in zip(groups, axes):
        for ax, key, label in ((loss_ax, "loss", "交叉熵损失"), (accuracy_ax, "accuracy", "准确率")):
            for design, (history, best, _) in runs.items():
                _, color, style = DESIGNS[design]
                epochs = [row["epoch"] for row in history]
                ax.plot(epochs, [row[f"val_{key}"] for row in history],
                        color=color, lw=1.6, linestyle=style,
                        solid_capstyle="round", dash_capstyle="round")
                ax.scatter(best["epoch"], best[f"val_{key}"], c=color, s=34,
                           zorder=5, edgecolors="white", linewidths=.85)
            ax.yaxis.grid(True, color="#DFE6EB", lw=.6)
            ax.set_axisbelow(True)
            for spine in ("left", "bottom"):
                ax.spines[spine].set_color("#A5B2BC")
                ax.spines[spine].set_linewidth(.65)
            ax.set(xlim=(0, FULL + 1), xticks=range(0, FULL + 1, 15))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(labelsize=12.5, length=0, pad=3.5, labelcolor=ink)
            panel_title = f"{group_label} · {label}" if group_label else label
            ax.set_title(panel_title, loc="left", fontsize=13.5, pad=5, color=ink, fontweight="normal")
        accuracy_ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.text(.52, .17 / height, "训练轮次", ha="center", va="center", fontsize=12.5, color=ink)
    designs = dict.fromkeys(design for _, runs in groups for design in runs)
    handles = [Line2D([], [], color=color, linestyle=style, lw=1.6, label=label)
               for label, color, style in (DESIGNS[design] for design in designs)]
    handles.append(Line2D([], [], color=ink, marker="o", ls="", ms=6, label="验证最佳轮"))
    fig.suptitle(title, x=.08, y=1 - .15 / height, ha="left", fontsize=17, color=ink)
    legend_top = 1 - .46 / height
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.074, legend_top),
               ncol=len(handles), frameon=False, fontsize=12.5, handlelength=2.4, columnspacing=1.15)
    fig.subplots_adjust(left=.08, right=.988, bottom=.49 / height,
                        top=1 - 1.08 / height, wspace=.17, hspace=.47)
    fig.savefig(OUT / filename, facecolor="white", dpi=350)
    plt.close(fig)


def last_ten_comparison(runs, candidate, reference):
    a, _, _ = runs[candidate]
    b, _, _ = runs[reference]
    return {
        "mean_accuracy_difference_pp": 100 * mean(x["val_accuracy"] - y["val_accuracy"]
                                                  for x, y in zip(a[-10:], b[-10:])),
        "mean_loss_difference": mean(x["val_loss"] - y["val_loss"] for x, y in zip(a[-10:], b[-10:])),
    }


def main():
    setup_style()
    design = read_json(RESULTS / "E25_cnn_design" / "evidence.json")
    split = read_json(RESULTS / "E27_cnn_split_repeats" / "evidence.json")
    repeat = read_json(RESULTS / "E30_cnn_erasing_repeats" / "evidence.json")
    cache = {}
    structures = {key: load_run(design["rows"][key], cache) for key in DESIGNS if key != "erase"}
    check_protocol(list(structures.values()), {"cnn_widths"})
    split_groups = {}
    for seed, group in split["splits"].items():
        split_groups[seed] = {key: load_run(row, cache) for key, row in group["models"].items()}
        runs = list(split_groups[seed].values())
        check_protocol(runs, {"cnn_widths"})
        assert all(config["seed"] == split["training_seed"] for _, _, config in runs)
    check_protocol([group["baseline"] for group in split_groups.values()], {"split_sha256", "normalization"})
    assert len({group["baseline"][2]["split_sha256"] for group in split_groups.values()}) == len(split_groups)

    erase_groups = {}
    for seed, group in repeat["results"].items():
        base, erase = (load_run(group["runs"][key], cache) for key in ("basic", "erase"))
        check_protocol([base, erase], {"augment"})
        assert (base[2]["augment"], erase[2]["augment"]) == ("basic", "erase")
        assert base[2]["seed"] == int(seed) and base[2]["split_sha256"] == repeat["split_sha256"]
        erase_groups[seed] = {"four_stages": base, "erase": erase}
    check_protocol([group["four_stages"] for group in erase_groups.values()], {"seed"})
    original = str(split["split_seeds"][0])
    main_runs = {"baseline": split_groups[original]["baseline"], **erase_groups["42"]}
    check_protocol(list(main_runs.values()), {"cnn_widths", "augment"})
    assert main_runs["four_stages"] == split_groups[original]["four_stages"]

    OUT.mkdir(exist_ok=True)
    plot_selected_training(main_runs["four_stages"])
    compare_figure("architecture_curves.png", [
        (f"四段与{DESIGNS[design][0]}", {"four_stages": structures["four_stages"], design: run})
        for design, run in structures.items() if design != "four_stages"
    ], title="五种CNN结构的干净验证曲线（原划分，训练种子42）")
    compare_figure("split_curves.png", [(f"划分种子{seed}", runs) for seed, runs in split_groups.items()],
                   title="重复分层划分的干净验证曲线（训练种子42）")
    compare_figure("erasing_curves.png", [(f"训练种子{seed}", runs) for seed, runs in erase_groups.items()],
                   title="四段CNN随机擦除复验的干净验证曲线（原划分）")
    write_json(OUT / "evidence.json", {
        "epochs": FULL,
        "comparison_window": [51, 60],
        "report_best": {key: best for key, (_, best, _) in main_runs.items()},
        "last_ten_by_split": {
            seed: {key: last_ten_comparison(runs, "four_stages", ref)
                   for key, ref in (("four_minus_baseline", "baseline"), ("four_minus_wide", "wide"))}
            for seed, runs in split_groups.items()
        },
        "last_ten_by_erasing_seed": {
            seed: last_ten_comparison(runs, "erase", "four_stages") for seed, runs in erase_groups.items()
        },
        "inputs": {
            name: hashlib.sha256((RESULTS / name / "metrics.csv").read_bytes()).hexdigest()
            for name in cache
        },
    })
    print(f"Wrote four curve figures from {len(cache)} complete training logs to {OUT}")


if __name__ == "__main__":
    main()
