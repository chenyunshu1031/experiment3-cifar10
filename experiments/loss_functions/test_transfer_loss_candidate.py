"""Freeze the E41 validation candidate and compare its official test predictions with E31."""
from src.paths import best_checkpoint
import csv
from datetime import datetime

import numpy as np
import torch

from experiments.transfer_learning.compare_transfer_families import OUT as BASELINE
from experiments.data_augmentation.compare_transfer_augmentation import describe, paired
from src.data.official import official_data
from src.inference.prediction import model_bundle, predict
from experiments.loss_functions.repeat_transfer_losses import OUT as REPEATS
from experiments.training_optimization.run_training import RESULTS, summary_in, write_json
from src.data.prepare_data import file_digest, load_json


OUT = RESULTS / "E42_transfer_loss_official_test"


def freeze():
    earlier = load_json(BASELINE / "frozen_protocol.json")
    comparison = REPEATS / "evidence.json"
    evidence = load_json(comparison)
    rows = evidence["results"]
    assert load_json(REPEATS / "training_status.json")["state"] == "complete"
    assert evidence["wins"] == len(rows) == 3
    candidate = rows["42"]["arms"]["label_smoothing"]
    reference = rows["42"]["arms"]["cross_entropy"]
    assert candidate["run"] == "E38_smoothing005_seed42" and reference["run"] == earlier["run"]
    assert reference["checkpoint_sha256"] == earlier["checkpoint_sha256"]
    for arm, smoothing in ((candidate, .05), (reference, 0.0)):
        config = summary_in(arm["run"])["config"]
        assert config["seed"] == 42 and config["split_sha256"] == evidence["split_sha256"]
        assert config.get("label_smoothing", 0.0) == smoothing
        assert file_digest(best_checkpoint(RESULTS / arm["run"]), "sha256") == arm["checkpoint_sha256"]
    protocol = {key: earlier[key] for key in ("n", "archive_sha256", "class_names", "precision")}
    protocol.update(run=candidate["run"], checkpoint_sha256=candidate["checkpoint_sha256"], best_epoch=candidate["best_epoch"],
                    validation_accuracy_fp32=candidate["validation"]["accuracy"], reference_run=reference["run"],
                    reference_checkpoint_sha256=reference["checkpoint_sha256"],
                    validation_evidence_sha256=file_digest(comparison, "sha256"),
                    reference_protocol_sha256=file_digest(BASELINE / "frozen_protocol.json", "sha256"),
                    selection_rule="E41 three paired validation improvements; fix seed 42 to match the previously frozen E31 seed.")
    path = OUT / "frozen_protocol.json"
    if path.is_file():
        assert {k: v for k, v in load_json(path).items() if k != "frozen_at"} == protocol
    else:
        write_json(path, dict(protocol, frozen_at=datetime.now().astimezone().isoformat()))
    return protocol


def main():
    OUT.mkdir(exist_ok=True)
    protocol = freeze()
    base_path = BASELINE / "official_predictions.npz"
    base_metrics = load_json(BASELINE / "official_test.json")
    assert file_digest(base_path, "sha256") == base_metrics["predictions_sha256"]
    images, labels = official_data(protocol)
    with np.load(base_path) as saved:
        assert np.array_equal(saved["labels"], labels.numpy())
        baseline = torch.from_numpy(saved["logits"])
    path = OUT / "official_predictions.npz"
    if path.is_file() and (OUT / "official_test.json").is_file():
        assert file_digest(path, "sha256") == load_json(OUT / "official_test.json")["predictions_sha256"]
        with np.load(path) as saved:
            assert np.array_equal(saved["labels"], labels.numpy())
            logits = torch.from_numpy(saved["logits"])
    else:
        bundle = model_bundle(protocol["run"], "cuda")
        assert bundle[-1] == protocol["checkpoint_sha256"]
        logits = predict(bundle, images.cuda()).cpu()
        np.savez_compressed(path, labels=labels.numpy(), logits=logits.numpy())
    cat, dog = [protocol["class_names"].index(name) for name in ("cat", "dog")]
    score, base_score = (describe(output, labels, cat, dog) for output in (logits, baseline))
    assert score["correct"] - base_score["correct"] == round(paired(logits, baseline, labels)["delta_pp"] * 100)
    assert base_score["correct"] == base_metrics["correct"] and base_score["confusion"] == base_metrics["confusion"]
    preds, base_preds = (output.argmax(1) for output in (logits, baseline))
    differences = (preds == labels).numpy().astype(int) - (base_preds == labels).numpy().astype(int)
    rng = np.random.default_rng(42)
    boot = sum(rng.choice(differences[labels.numpy() == category], (15000, 1000)).sum(1) for category in range(10))
    interval = (np.quantile(boot, [.025, .975]) / 100).tolist()
    probability = logits.double().softmax(1)
    wrong = preds != labels
    cases = {}
    for name, mask in (("new_error", wrong & (base_preds == labels)), ("shared_error", wrong & (base_preds != labels))):
        dog_cat = torch.where(mask & (preds == cat) & (labels == dog))[0]
        if len(dog_cat):
            margin = probability[dog_cat, cat] - probability[dog_cat, dog]
            index = int(dog_cat[margin.argmin() if name == "new_error" else margin.argmax()])
            cases[name] = {"index": index, "truth": "dog", "prediction": "cat",
                           "prediction_probability": float(probability[index, cat]), "true_probability": float(probability[index, dog])}
    matrix = np.asarray(score["confusion"])
    assert np.all(matrix.sum(1) == 1000) and matrix.trace() == score["correct"]
    names = protocol["class_names"]
    for filename, rows in (
        ("official_confusion.csv", [("true/pred", *names), *((name, *row) for name, row in zip(names, matrix))]),
        ("official_class_accuracy.csv", [("class", "n", "correct", "accuracy"),
                                         *((name, 1000, hit, hit/1000) for name, hit in zip(names, matrix.diagonal())),
                                         ("overall", len(labels), score["correct"], score["accuracy"])]),
    ):
        with (OUT / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            csv.writer(stream).writerows(rows)
    write_json(OUT / "official_test.json", {**score, "run": protocol["run"], "class_names": names,
               "reference": base_score, "paired": paired(logits, baseline, labels), "cases": cases,
               "stratified_paired_bootstrap_95_pp": interval,
               "predictions_sha256": file_digest(path, "sha256"), "reference_predictions_sha256": base_metrics["predictions_sha256"]})
    print(f"E42: {base_score['accuracy']:.2%} -> {score['accuracy']:.2%}, {paired(logits, baseline, labels)}", flush=True)


if __name__ == "__main__":
    main()
