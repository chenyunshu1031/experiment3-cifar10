import hashlib
import json
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from visualization.analyze_baseline import setup_style
from experiments.training_optimization.run_training import BASE, RESULTS, write_json


OFFICIAL = RESULTS / "E23_official_test"


def plot_pair(matrices, classes, titles=("自建 CNN", "预训练 ResNet-18"),
              output=OFFICIAL / "test_confusion.png"):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.9), layout="constrained")
    for ax, matrix, title in zip(axes, matrices, titles):
        normalized = matrix / matrix.sum(1, keepdims=True)
        heat = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        ax.set(xticks=range(10), yticks=range(10), xticklabels=classes, yticklabels=classes, title=title,
               xlabel="预测类别", ylabel="真实类别")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        for row, col in np.ndindex(matrix.shape):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", fontsize=6.2,
                    color="white" if normalized[row, col] > 0.57 else "#263444")
    fig.colorbar(heat, ax=axes, format=PercentFormatter(1), shrink=0.78, label="真实类别内占比")
    fig.savefig(output, dpi=240)
    plt.close(fig)


def audit():
    protocol_path = OFFICIAL / "frozen_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    report = json.loads((OFFICIAL / "evidence.json").read_text(encoding="utf-8"))
    if hashlib.sha256(protocol_path.read_bytes()).hexdigest() != report["protocol_sha256"]:
        raise ValueError("Final protocol fingerprint does not match the evidence")
    if set(report["models"]) != set(protocol["models"]) or report["n"] != 10000:
        raise ValueError("Model set or official test coverage differs from the frozen specification")
    if len(report["stress"]) != len(protocol["stress"]["conditions"]) or "gate" not in report:
        raise ValueError("Missing official test analysis")
    verified, matrices, labels = {}, {}, None
    for name, result in report["models"].items():
        with np.load(OFFICIAL / "predictions" / f"{name}.npz") as item:
            y, logits = item["labels"], item["logits"]
        if labels is None:
            labels = y
        if not (np.array_equal(labels, y) and logits.shape == (10000, 10)
                and np.bincount(y, minlength=10).tolist() == [1000] * 10 and np.isfinite(logits).all()):
            raise ValueError(f"Predictions have wrong test labels or dimensions: {name}")
        matrix = np.bincount(10*y + logits.argmax(1), minlength=100).reshape(10, 10)
        accuracy = matrix.trace().item() / 10000
        if not np.array_equal(matrix, result["confusion"]) or accuracy != result["accuracy"]:
            raise ValueError(f"Accuracy or confusion matrix mismatch: {name}")
        if not np.allclose(matrix.diagonal() / 1000, result["class_accuracy"], atol=4e-8):
            raise ValueError(f"Per-class accuracy mismatch: {name}")
        verified[name] = accuracy
        matrices[name] = matrix
    primary = protocol["primary_model"]
    if report["gate"]["single"]["accuracy"] != verified[primary]:
        raise ValueError("Gate baseline accuracy differs from the official single view result")
    for row, (kind, severity) in zip(report["stress"], protocol["stress"]["conditions"]):
        if (row["kind"], row["severity"]) != (kind, severity) or set(row["cells"]) != set(protocol["stress"]["runs"]):
            raise ValueError("Perturbation protocol differs from the freeze record")
    means = {}
    for key, names in protocol["replication_groups"].items():
        values = [verified[name] for name in names]
        means[key] = {"seeds": [protocol["models"][name]["seed"] for name in names], "accuracies": values,
                      "mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
    runs = protocol["factorial_groups"]
    interaction = [100 * (verified[a] - verified[b] - verified[c] + verified[d])
                   for a, b, c, d in zip(runs["R11"], runs["R01"], runs["R10"], runs["R00"])]
    result = {"official_n": len(labels), "verified_models": len(verified), "primary_model": primary,
              "primary_accuracy": verified[primary], "class_names": protocol["class_names"],
              "primary_class_accuracy": (matrices[primary].diagonal() / 1000).tolist(),
              "replication": means, "factorial_interaction_pp": interaction, "protocol_sha256": report["protocol_sha256"]}
    plot_pair([matrices[BASE], matrices[primary]], protocol["class_names"])
    write_json(OFFICIAL / "verification.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    audit()
