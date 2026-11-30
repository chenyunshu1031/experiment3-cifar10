import argparse
import json
from pathlib import Path


from src.paths import RESULTS, RUNS

ENVIRONMENT = RESULTS / "environment"

# The same run may serve several experiments when its full configuration agrees.
# Counts here reserve separate runs where reuse has not been established yet.
TRAINING = (
    ("E01", "自建CNN基线", "cnn32", 3, 60),
    ("E02", "同训练协议的残差架构对照", "resnet32", 1, 60),
    ("E03", "BN、Dropout和权重衰减筛选", "cnn32", 7, 20),
    ("E04", "残差骨干学习率筛选", "resnet32", 4, 20),
    ("E05/E06", "固定学习率与余弦调度及早停", "resnet32", 3, 60),
    ("E07/E08", "增强和标签平滑搜索", "resnet32", 8, 25),
    ("E09/E10", "基础增强固定的无SE条件", "resnet32", 6, 60),
    ("E09/E10", "SE条件与配对复验", "se32", 6, 60),
    ("E11/E15", "最终组合及移除关键项", "se32", 5, 60),
    ("E12", "冻结骨干，训练分类头", "transfer96", 1, 8),
    ("E13/E14", "同结构同输入预训练与随机初始化", "transfer96", 4, 35),
    ("E18", "低分辨率stem对照", "resnet32", 2, 60),
)


def main():
    parser = argparse.ArgumentParser(description="Estimate the experiment budget from CUDA timing results.")
    parser.add_argument("--benchmark", type=Path, default=ENVIRONMENT / "benchmark_cuda_full_epoch.json")
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    timings = {row["case"]: row["estimated_epoch_s"] for row in benchmark["cases"]}
    rows = []
    for ids, study, profile, runs, epochs in TRAINING:
        rows.append({"experiments": ids, "study": study, "timing_profile": profile, "runs": runs,
                     "epochs_per_run": epochs, "estimated_hours": round(runs * epochs * timings[profile] / 3600, 3)})
    training_hours = sum(row["estimated_hours"] for row in rows)
    analysis_hours = 3
    payload = {"timing_basis": args.benchmark.name, "device": benchmark["device"], "runs": rows,
               "total_runs_before_reuse": sum(row["runs"] for row in rows),
               "accounted_training_hours": round(training_hours, 2),
               "training_reserve_fraction": 0.35, "analysis_and_test_reserve_hours": analysis_hours,
               "budget_hours_including_reserves": round(training_hours * 1.35 + analysis_hours, 2),
               "scope": ("Measured full training and validation passes." if benchmark.get("full_epoch")
                         else "Short train/validation timing extrapolated to full epochs.")
               + " Analysis reserve covers machine time for E16/E17/E19–E24. E18 uses the CIFAR stem time as a planning estimate. E12 uses full-backbone timing as a conservative proxy.",
               "recalculation": "Update after the initial formal runs if sustained training or checkpoint timing differs. Treat shortlist results as screening evidence and compare final configurations under shared budgets. Reuse only identical runs."}
    RUNS.mkdir(exist_ok=True)
    path = RUNS / "training_budget_v1.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
