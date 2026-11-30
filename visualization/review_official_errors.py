"""Audit paired errors and sample the dominant confusion directions on CIFAR-10."""
import csv
import json
import pickle
import tarfile

import numpy as np

from visualization.analyze_baseline import setup_style
from matplotlib import pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import PercentFormatter
from experiments.training_optimization.run_training import BASE, RESULTS, TUNED, write_json
from docs.audit.validation_review import ARCHIVE, confusion
from src.data.prepare_data import file_digest


OFFICIAL = RESULTS / "E23_official_test"
CUSTOM = RESULTS / "E26_selected_cnn_test"
OUT = RESULTS / "E32_official_error_review"
VISUAL_NOTES = {
    7099: "主体边缘与背景色接近，头耳局部细节模糊。",
    2729: "浅色背景中的小型动物有尖耳，坐姿和猫的外观相近。",
    853: "前后车身相互遮挡，画面给出局部车窗与车身，货厢轮廓难辨。",
    3342: "主体呈斜向，局部轮廓和蓝灰背景交叠，整机外形难辨。",
    5700: "可见深色身体和细长尾状轮廓，头部细节不清。",
    9380: "主体被紧裁，亮色局部与深色边缘明显，全身结构缺失。",
    2111: "车前窗和驾驶室占据大部分画面，完整车体不在画面内。",
    9507: "蓝色主体横向延伸，清晰的机翼与机尾轮廓较少。",
    5426: "可见白色胸前区域和坐姿，头部轮廓小且模糊。",
    6532: "深浅相间的面部和长耳可辨，头部周围紧贴手部及衣物。",
    4938: "身体横向占据大部分画面，面部细节轻微模糊。",
    3450: "几乎只有车尾正面，车身侧面与货厢长度不可见。",
    5254: "斜侧方有车身和轮胎，可见车体但后部轮廓较模糊。",
    9227: "车辆呈斜侧视角，并与左侧和后方的多辆车重叠。",
    4930: "图像保留车辆前侧和高底盘，后半部分未完整呈现。",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_prediction(path, expected, labels):
    with np.load(path) as data:
        truth = data["labels"]
        logits = data["logits"].astype(np.float64)
    prediction = logits.argmax(axis=1)
    matrix = confusion(truth, prediction)
    assert np.array_equal(truth, labels) and np.isfinite(logits).all()
    assert np.array_equal(matrix, expected["confusion"]) and matrix.trace() == expected["correct"]
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return prediction, weights / weights.sum(axis=1, keepdims=True), matrix


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def sample_cases(directions, truth, baseline, tuned, names):
    base, bp, _ = baseline
    pred, tp, _ = tuned
    rank = (tp > tp[np.arange(len(truth)), truth, None]).sum(axis=1) + 1
    cases = []
    for true_class, wrong_class in directions:
        positions = np.flatnonzero((truth == true_class) & (pred == wrong_class))
        common = positions[base[positions] == wrong_class]
        near = positions[(base[positions] == true_class) & (rank[positions] == 2)]
        high = min(common, key=lambda i: (-min(bp[i, wrong_class], tp[i, wrong_class]), i))
        borderline = min(near, key=lambda i: (tp[i, wrong_class] - tp[i, true_class], i))
        for group, i in (("shared_confident", high), ("new_near_tie", borderline)):
            cases.append(dict(index=int(i), group=group, truth=names[true_class],
                              cnn=names[base[i]], cnn_conf=float(bp[i, base[i]]),
                              transfer=names[pred[i]], transfer_conf=float(tp[i, pred[i]]),
                              transfer_truth_conf=float(tp[i, truth[i]]), transfer_truth_rank=int(rank[i]),
                              visible_features=VISUAL_NOTES.get(int(i), "")))
    return cases, rank


def draw_cases(images, cases, filename="official_error_cases.png", reference="四段", candidate="微调"):
    setup_style()
    fig, axes = plt.subplots(2, len(cases) // 2, figsize=(9, 4.75), layout="constrained")
    titles = ("两模型高置信同向错分", f"{reference}判对 · {candidate}前两名接近")
    for ax_row, group_title, group in zip(axes, titles, ("shared_confident", "new_near_tie")):
        for ax, row in zip(ax_row, (case for case in cases if case["group"] == group)):
            ax.imshow(images[row["index"]], interpolation="nearest")
            ax.axis("off")
            ax.set_title(f"#{row['index']}  {row['truth']}→{row['transfer']}", fontsize=10)
            ax.text(.5, -.04, f"{reference} {row['cnn']} {probability_label(row['cnn_conf'])}\n"
                    f"{candidate} {row['transfer']}/{row['truth']} "
                    f"{probability_label(row['transfer_conf'])}/{probability_label(row['transfer_truth_conf'])}",
                    ha="center", va="top", transform=ax.transAxes, fontsize=9.5)
        ax_row[0].text(-.24, .50, group_title, transform=ax_row[0].transAxes, rotation=90,
                       ha="center", va="center", fontsize=10)
    fig.savefig(OUT / filename, facecolor="white", dpi=300)
    plt.close(fig)


def probability_label(value):
    if value > .999:
        return ">99.9%"
    if value < .001:
        return "<0.1%"
    return f"{value:.1%}"


def draw_matrices(models, names, comparison, filename):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), layout="constrained")
    names_cn = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车")
    assert names == ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    scale = PowerNorm(.52, vmin=0, vmax=1)
    for ax, (key, title) in zip(axes, comparison):
        matrix = models[key][2]
        rates = matrix / matrix.sum(1, keepdims=True)
        picture = ax.imshow(rates, norm=scale, cmap="Blues", aspect="auto")
        ax.set(xticks=range(10), yticks=range(10), xticklabels=names_cn, yticklabels=names_cn,
               xlabel="预测类别", title=title)
        ax.tick_params(length=0, labelsize=9)
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if rates[i, j] > .46 else "#172938")
    axes[0].set_ylabel("真实类别")
    fig.colorbar(picture, ax=axes, shrink=.85, ticks=[0, .10, .25, .50, 1],
                 format=PercentFormatter(1), label="真实类内比例")
    fig.savefig(OUT / filename, facecolor="white", dpi=350)
    plt.close(fig)


def leading_directions(matrix):
    return sorted(((i, j) for i in range(10) for j in range(10) if i != j),
                  key=lambda pair: (-matrix[pair], pair))


def review_winner(model, reference, truth, images, names, run):
    predicted, probability, matrix = model
    ref_prediction = reference[0]
    rank2 = (probability > probability[np.arange(len(truth)), truth, None]).sum(axis=1) == 1
    case_directions = []
    for i, j in leading_directions(matrix):
        focus = (truth == i) & (predicted == j)
        if (focus & (ref_prediction == j)).any() and (focus & (ref_prediction == i) & rank2).any():
            case_directions.append((i, j))
        if len(case_directions) == 4:
            break
    cases, rank = sample_cases(case_directions, truth, reference, model, names)
    draw_cases(images, cases, "winner_error_cases.png", "43轮", "12轮")
    columns = [key.replace("cnn", "long_resnet").replace("transfer", "winner") for key in cases[0]]
    write_csv(OUT / "winner_sample_ids.csv", columns, (case.values() for case in cases))
    correct = predicted == truth
    ref_correct = ref_prediction == truth
    return {
        "run": run, "errors": int((~correct).sum()), "truth_rank2_among_errors": int((~correct & (rank == 2)).sum()),
        "corrected_vs_long_resnet18": int((~ref_correct & correct).sum()),
        "new_errors_vs_long_resnet18": int((ref_correct & ~correct).sum()),
        "top_directions": [{"truth": names[i], "prediction": names[j], "count": int(matrix[i, j])}
                           for i, j in leading_directions(matrix)[:4]],
        "case_rule": "Four most frequent directions that contain both required case types, compared to 43-epoch ResNet-18.",
        "cases": cases,
    }


def main():
    protocol = read(OFFICIAL / "frozen_protocol.json")
    assert file_digest(ARCHIVE, "sha256") == protocol["archive_sha256"]
    with tarfile.open(ARCHIVE, "r:gz") as archive, archive.extractfile("cifar-10-batches-py/test_batch") as stream:
        batch = pickle.load(stream, encoding="bytes")
    truth = np.array(batch[b"labels"], dtype=np.int64)
    images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    names = protocol["class_names"]
    official = read(OFFICIAL / "evidence.json")["models"]
    sources = {
        "cnn3": (OFFICIAL / "predictions" / f"{BASE}.npz", official[BASE]),
        "cnn4": (CUSTOM / "predictions.npz", read(CUSTOM / "evidence.json")),
        "resnet18": (OFFICIAL / "predictions" / f"{TUNED}.npz", official[TUNED]),
    }
    transfer = RESULTS / "E31_transfer_families"
    winner_summary = transfer / "official_test.json"
    if winner_summary.is_file():
        winner = read(winner_summary)
        winner_predictions = transfer / "official_predictions.npz"
        assert file_digest(winner_predictions, "sha256") == winner["predictions_sha256"]
        sources["e31_winner"] = (winner_predictions, winner)
    assert file_digest(sources["cnn4"][0], "sha256") == sources["cnn4"][1]["predictions_sha256"]
    models = {key: load_prediction(path, expected, truth) for key, (path, expected) in sources.items()}
    out = models["resnet18"]
    offdiag = leading_directions(out[2])
    cases, rank = sample_cases(offdiag[:4], truth, models["cnn4"], out, names)
    ok = out[0] == truth
    base_ok = models["cnn4"][0] == truth
    high_confidence_wrong = ~ok & (out[1].max(axis=1) >= .90)
    OUT.mkdir(exist_ok=True)
    draw_cases(images, cases)
    draw_matrices(models, names, (("cnn4", "四段CNN"), ("resnet18", "微调ResNet-18")), "official_confusion.png")
    write_csv(OUT / "sample_ids.csv", list(cases[0]), (case.values() for case in cases))
    aggregate = []
    for name, (_, _, matrix) in models.items():
        support = matrix.sum(axis=1)
        diagonal = matrix.diagonal()
        assert np.all(support == 1000)
        write_csv(OUT / f"confusion_counts_{name}.csv", ["true/pred", *names],
                  ((label, *counts) for label, counts in zip(names, matrix)))
        write_csv(OUT / f"confusion_row_percent_{name}.csv", ["true/pred", *names],
                  ((label, *(f"{p:.3f}" for p in 100 * counts / n))
                   for label, counts, n in zip(names, matrix, support)))
        aggregate.extend((name, label, int(n), int(hit), float(hit / n)) for label, n, hit in zip(names, support, diagonal))
        aggregate.append((name, "overall", int(support.sum()), int(diagonal.sum()), float(diagonal.sum() / support.sum())))
    write_csv(OUT / "accuracy_by_class.csv", ["model", "category", "support", "correct", "accuracy"], aggregate)
    directed = [{"truth": names[i], "prediction": names[j],
                 **{key: int(model[2][i, j]) for key, model in models.items()},
                 "both_cnn4_and_resnet18": int(((truth == i) & (models['cnn4'][0] == j) & (out[0] == j)).sum())}
                for i, j in offdiag]
    write_csv(OUT / "directional_confusions.csv", list(directed[0]), (row.values() for row in directed))
    cases_by_class = [
        (name, int((focus & ~base_ok & ok).sum()), int((focus & base_ok & ~ok).sum()),
         int((focus & ~base_ok & ~ok).sum()), int((focus & ~ok & (rank == 2)).sum()),
         int((focus & high_confidence_wrong).sum()))
        for i, name in enumerate(names) for focus in (truth == i,)
    ]
    write_csv(OUT / "paired_errors_by_class.csv",
              ["true_class", "corrected", "new_errors", "both_wrong", "resnet18_truth_rank2",
               "resnet18_wrong_confidence_ge_90"], cases_by_class)
    result = {
        "split": "official_test", "n": len(truth),
        "input_prediction_sha256": {name: file_digest(path, "sha256") for name, (path, _) in sources.items()},
        "pair": {"corrected": int((~base_ok & ok).sum()), "new_errors": int((base_ok & ~ok).sum()),
                 "both_wrong": int((~base_ok & ~ok).sum())},
        "resnet18_errors": int((~ok).sum()), "truth_rank2_among_errors": int(((rank == 2) & ~ok).sum()),
        "resnet18_wrong_confidence_ge_90": int(high_confidence_wrong.sum()),
        "top_directions": directed[:4], "cases": cases,
        "case_rule": "Four most frequent ResNet-18 directions. Per direction, select the strongest shared "
                     "wrong prediction (maximize the smaller confidence) and the closest top-two new error "
                     "(CNN correct, ResNet-18 true label rank 2). Break ties by original zero-based test index.",
    }
    if "e31_winner" in models:
        result["transfer_winner"] = review_winner(models["e31_winner"], out, truth, images, names, winner["run"])
        draw_matrices(models, names, (("resnet18", "43轮ResNet-18"), ("e31_winner", "12轮迁移对照胜者")),
                      "winner_confusion.png")
        draw_matrices(models, names, (("cnn4", "四段CNN（原配置）"), ("e31_winner", "EfficientNet-B0")),
                      "report_confusion.png")
    smoothed = RESULTS / "E42_transfer_loss_official_test"
    if (smoothed / "official_test.json").is_file():
        adjusted = read(smoothed / "official_test.json")
        predictions = smoothed / "official_predictions.npz"
        assert file_digest(predictions, "sha256") == adjusted["predictions_sha256"]
        models["smoothed"] = load_prediction(predictions, adjusted, truth)
        draw_matrices(models, names, (("cnn4", "四段CNN（原配置）"), ("smoothed", "EfficientNet-B0（标签平滑）")),
                      "report_confusion_smoothing.png")
    write_json(OUT / "evidence.json", result)
    print(json.dumps({key: result[key] for key in ("pair", "resnet18_errors", "truth_rank2_among_errors")}))


if __name__ == "__main__":
    main()
