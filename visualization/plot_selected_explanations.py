"""Render the E39 Grad-CAM comparison from the saved CPU analysis."""
import hashlib

import numpy as np
from visualization.analyze_baseline import read_json, setup_style
from matplotlib import pyplot as plt
from experiments.training_optimization.run_training import RESULTS


OUT = RESULTS / "E39_selected_model_explanations"
LABELS = {"cnn4": "四段CNN", "resnet18": "CIFAR ResNet-18", "efficientnet_b0": "微调EfficientNet-B0"}
CLASS_NAMES = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车")


def render(maps, rows, path, size):
    figure, axes = plt.subplots(len(rows), 4, figsize=size, layout="constrained")
    palette = plt.get_cmap("inferno")
    for row, example in enumerate(rows):
        sample = maps["case_indices"][example]
        label = CLASS_NAMES[maps["labels"][example]]
        for column, key in enumerate(("", *LABELS)):
            axis = axes[row, column]
            axis.imshow(maps["images"][example], interpolation="nearest")
            if key:
                heat = maps[f"{key}_heat"][example]
                axis.imshow(heat, cmap=palette, vmin=0, vmax=1, alpha=.72 * heat,
                            interpolation="nearest")
                prediction = CLASS_NAMES[maps[f"{key}_prediction"][example]]
                subtitle = f"预测为{prediction}"
            else:
                subtitle = f"{sample}号  真实类为{label}"
            if row == 0:
                axis.set_title(LABELS.get(key, "原图"), fontsize=11)
            axis.text(.5, -.04, subtitle, transform=axis.transAxes, va="top", ha="center", fontsize=9)
            axis.axis("off")
    figure.savefig(path, facecolor="white", dpi=300)
    plt.close(figure)


def main():
    setup_style()
    evidence = read_json(OUT / "evidence.json")
    path = OUT / "maps_and_occlusion.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == evidence["arrays_sha256"]
    with np.load(path) as maps:
        cases = maps["case_indices"].tolist()
        render(maps, list(range(len(cases))), OUT / "grad_cam_selected_models.png", (7.6, 5.6))
        report_rows = [cases.index(sample) for sample in (7590, 39645)]
        render(maps, report_rows, OUT / "grad_cam_report.png", (7.6, 2.95))


if __name__ == "__main__":
    main()
