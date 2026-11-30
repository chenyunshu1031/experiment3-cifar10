import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time


from src.paths import ROOT, RESULTS

MODULES = {
    "check_training.py": "experiments.training_optimization.check_training",
    "collect_second_batch.py": "experiments.training_optimization.collect_second_batch",
    "benchmark_inference.py": "experiments.efficient_inference.benchmark_inference",
    "plot_validation_studies.py": "visualization.plot_validation_studies",
    "final_evaluation.py": "experiments.evaluation.final_evaluation",
    "verify_final_evaluation.py": "experiments.evaluation.verify_final_evaluation",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paused():
    return (RESULTS / "pause_requested").is_file()


def mark(checklist, prefix, description, evidence):
    for path in evidence:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing acceptance evidence: {path}")
    if checklist is None:
        return
    content = checklist.read_text(encoding="utf-8")
    pending = f"[ ] {prefix}"
    done = f"[x] {prefix}"
    if done in content:
        return
    if content.count(pending) != 1:
        raise ValueError(f"Expected one task in the checklist: {prefix}")
    content = content.replace(pending, done, 1)
    date = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    temp = checklist.with_suffix(".tmp")
    temp.write_text(content.rstrip() + f"\n{date} {description}\n", encoding="utf-8")
    temp.replace(checklist)


def call(executable, script, *args):
    if paused():
        raise RuntimeError("The user paused this task.")
    print(f"Running {script} {' '.join(args)}", flush=True)
    subprocess.run([str(executable), "-u", "-m", MODULES[script], *args], cwd=ROOT, check=True)


def complete(wait, gpu_python=None, checklist=None):
    status_file = RESULTS / "training_queue_status.json"
    while True:
        training = read(status_file)
        if paused() or training["state"] == "paused":
            print("Paused before evaluation.", flush=True)
            return
        if training["state"] == "complete":
            break
        if training["state"] == "failed" or not wait:
            raise RuntimeError(f"Training state: {training['state']} {training.get('error', '')}")
        time.sleep(30)

    gpu_python = gpu_python or sys.executable
    if not (RESULTS / "training_verification.json").is_file():
        call(sys.executable, "check_training.py")
    call(sys.executable, "collect_second_batch.py")
    batch = RESULTS / "milestone_E07_E18_E15.json"
    if read(batch)["E10_repeat"]["full_runs_verified"] != 12:
        raise ValueError("Expected twelve complete 60-epoch runs")
    mark(checklist, "E10 正式补测。", "E10 已验收：12 组均完成 60 轮，三种子交互、权重和验证预测均已核对。",
         [batch, RESULTS / "training_verification.json", RESULTS / "E10_paired_interaction.png"])

    cost = RESULTS / "E22_inference_cost"
    if not (cost / "evidence.json").is_file():
        call(gpu_python, "benchmark_inference.py")
    call(sys.executable, "plot_validation_studies.py", "E22")
    costs = read(cost / "evidence.json")
    if len(costs["rows"]) != 4 or costs["batch_sizes"] != [1, 64]:
        raise ValueError("E22 does not cover the four fixed models and both batch sizes")
    for row in costs["rows"].values():
        for policies in row["batch"].values():
            for value in policies.values():
                if not (len(value["times_ms"]) == value["repeats"] and 0 < value["median_ms"] <= value["p90_ms"]
                        and value["throughput_per_s"] > 0 and 0 <= value["measured_extra_fraction"] <= 1):
                    raise ValueError("Malformed inference performance measurements")
    mark(checklist, "E22 成本。", "E22 已验收：四模型 GPU 延迟与吞吐、预训练三种推理策略及成本图均已保存。",
         [cost / "evidence.json", cost / "accuracy_cost.png"])

    final = RESULTS / "E23_official_test"
    call(gpu_python, "final_evaluation.py", "freeze")
    protocol = final / "frozen_protocol.json"
    mark(checklist, "E23 冻结评估协议。", "E23 已冻结：模型指纹、固定温度和阈值、官方测试与预定扰动已登记。", [protocol])
    if not (final / "evidence.json").is_file():
        call(gpu_python, "final_evaluation.py", "evaluate")
    call(sys.executable, "verify_final_evaluation.py")
    verification = read(final / "verification.json")
    if verification["official_n"] != 10000:
        raise ValueError("Official test verification did not cover 10,000 images")
    mark(checklist, "E23 官方测试。", "E23 已验收：10,000 张官方测试预测及混淆、逐类指标和补充分析已核对。",
         [final / "evidence.json", final / "verification.json", final / "test_confusion.png"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify training, measure inference costs and run the frozen test protocol.")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--gpu-python", type=Path)
    parser.add_argument("--checklist", type=Path)
    options = parser.parse_args()
    complete(options.wait, options.gpu_python, options.checklist)
