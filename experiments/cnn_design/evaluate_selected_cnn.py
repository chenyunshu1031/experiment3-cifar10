"""Evaluate the selected four-stage CNN under the existing official test rules."""
import argparse
from datetime import datetime

import numpy as np
import torch

from experiments.evaluation.final_evaluation import PROTOCOL
from src.data.official import official_data
from src.evaluation.metrics import accuracy_summary
from src.inference.prediction import model_bundle, predict
from experiments.training_optimization.run_training import BASE, RESULTS, write_json
from src.data.prepare_data import file_digest, load_json


DESIGN = RESULTS / "E25_cnn_design" / "evidence.json"
OUT = RESULTS / "E26_selected_cnn_test"
ERASING_OUT = RESULTS / "E29_erasing_cnn_test"


def main(erasing=False):
    original = load_json(PROTOCOL)
    design = load_json(DESIGN)
    candidate = design["rows"]["four_stages"]
    run = candidate["run"]
    output = ERASING_OUT if erasing else OUT
    reference = PROTOCOL.parent / "predictions" / f"{BASE}.npz"
    protocol = {
        "run": run,
        "seed": design["common_config"]["seed"],
        "widths": candidate["widths"],
        "selection": "Four stages selected on val_select for accuracy versus compute.",
        "validation_accuracy": candidate["val_accuracy"],
        "checkpoint_sha256": candidate["best_sha256"],
        "validation_comparison_sha256": file_digest(DESIGN, "sha256"),
        "original_protocol_sha256": file_digest(PROTOCOL, "sha256"),
        "archive_sha256": original["archive_sha256"],
        "n": original["n"],
        "class_names": original["class_names"],
        "precision": "GPU float32",
    }
    if erasing:
        comparison = RESULTS / "E28_cnn_regularization" / "evidence.json"
        study = load_json(comparison)
        if study["selected_clean"] != "R01" or len(study["conditions"]) != 4:
            raise ValueError("The completed validation comparison must select the erasing-only candidate")
        row = study["rows"]["R01"]
        run = row["run"]
        reference = OUT / "predictions.npz"
        if file_digest(reference, "sha256") != load_json(OUT / "evidence.json")["predictions_sha256"]:
            raise ValueError("The original four-stage predictions do not match their audit")
        protocol.update(run=run, selection="E28 highest clean validation accuracy; train-time erasing 0.25.",
                        validation_accuracy=row["val_accuracy"], best_epoch=row["best_epoch"],
                        checkpoint_sha256=study["checkpoint_sha256"]["R01"],
                        validation_comparison_sha256=file_digest(comparison, "sha256"),
                        reference_run=candidate["run"], reference_predictions_sha256=file_digest(reference, "sha256"))
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "frozen_protocol.json"
    if protocol_path.is_file():
        prior = load_json(protocol_path)
        if {k: v for k, v in prior.items() if k != "frozen_at"} != protocol:
            raise ValueError("Frozen CNN evaluation differs from the requested protocol")
    else:
        write_json(protocol_path, dict(protocol, frozen_at=datetime.now().astimezone().isoformat()))
    bundle = model_bundle(run, "cuda")
    if bundle[-1] != protocol["checkpoint_sha256"]:
        raise ValueError("CNN checkpoint differs from the frozen comparison")
    images, labels = official_data(protocol)
    logits = predict(bundle, images.to("cuda")).cpu()
    result = accuracy_summary(logits, labels)
    prediction_file = output / "predictions.npz"
    np.savez_compressed(prediction_file, labels=labels.numpy(), logits=logits.numpy())
    with np.load(prediction_file) as recorded, np.load(reference) as base:
        truth = recorded["labels"]
        predicted = recorded["logits"].argmax(1)
        assert np.array_equal(truth, base["labels"])
        assert np.isfinite(recorded["logits"]).all()
        matrix = np.bincount(10 * truth + predicted, minlength=100).reshape(10, 10)
        assert matrix.trace().item() == result["correct"]
        assert np.allclose(matrix.diagonal() / matrix.sum(1), result["class_accuracy"])
        correct, base_correct = predicted == truth, base["logits"].argmax(1) == truth
        result.update(confusion=matrix.tolist(), corrected=int((correct & ~base_correct).sum()),
                      new_errors=int((~correct & base_correct).sum()))
        if erasing:
            result.update(reference_run=protocol["reference_run"], reference_correct=int(base_correct.sum()),
                          net_correct=int(correct.sum() - base_correct.sum()))
    result.update(run=run, n=protocol["n"], class_names=protocol["class_names"],
                  protocol_sha256=file_digest(protocol_path, "sha256"),
                  predictions_sha256=file_digest(prediction_file, "sha256"))
    write_json(output / "evidence.json", result)
    print(f"{run}: {result['accuracy']:.2%} ({result['correct']}/{result['n']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--erasing", action="store_true", help="Evaluate the E28 validation-selected erasing variant")
    main(parser.parse_args().erasing)
