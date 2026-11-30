import argparse
from datetime import datetime
import hashlib
import json
import pickle
import tarfile

import numpy as np
import torch

from calibration import scores
from collect_training_milestone import status
from inference_studies import (PERTURBATION_SEED, RANDOM_GATE_SEEDS, accuracy_summary, gated_scores,
                               model_bundle, predict, transform)
from run_training import BASE, RESULTS, TUNED, summary_in, write_json
from train import ARCHIVE, DATA, file_digest, load_json


OUT = RESULTS / "E23_official_test"
PROTOCOL = OUT / "frozen_protocol.json"
STRESSES = (("noise", 0.10), ("blur", 1.5), ("occlusion", 12))


def freeze():
    queue = status()
    if queue["state"] != "complete" or "E10_repeat" not in queue["completed"]:
        raise ValueError("Complete and verify the training queue before freezing the final evaluation")
    verification = load_json(RESULTS / "training_verification.json")
    batch = load_json(RESULTS / "milestone_E07_E18_E15.json")
    calibration = load_json(RESULTS / "E19_calibration" / "evidence.json")
    gate = load_json(RESULTS / "E21_gating" / "evidence.json")
    corruption = load_json(RESULTS / "E20_robustness" / "evidence.json")
    load_json(RESULTS / "E22_inference_cost" / "evidence.json")
    if "E10_repeat" not in verification["verified_stages"] or batch["E10_repeat"]["full_runs_verified"] != 12:
        raise ValueError("The factorial training verification is incomplete")
    if batch["E15"]["frozen_winner"] != TUNED or gate["run"] != TUNED:
        raise ValueError("The validation-selected model differs from the calibration and gating studies")
    replication = batch["E15"]["runs"]
    interaction = batch["E10_repeat"]["runs"]
    names = dict.fromkeys(name for runs in [*replication.values(), *interaction.values()] for name in runs)
    names.update(dict.fromkeys(calibration["model_results"]))
    models = {}
    for name in names:
        entry = summary_in(name)
        cfg = entry["config"]
        expected = entry["best_sha256"]
        if expected != file_digest(RESULTS / name / "best.pt", "sha256"):
            raise ValueError(f"Weight digest mismatch: {name}")
        calibrated = calibration["model_results"].get(name)
        if calibrated and calibrated["checkpoint_sha256"] != expected:
            raise ValueError(f"Calibration weight digest mismatch: {name}")
        models[name] = {"seed": cfg["seed"], "architecture": cfg["model"], "input_size": cfg.get("input_size", 32),
                        "normalization": cfg["normalization"], "checkpoint_sha256": expected,
                        "temperature": calibrated["temperature"] if calibrated else None}
    if gate["weight_sha256"] != models[TUNED]["checkpoint_sha256"] or gate["temperature"] != models[TUNED]["temperature"]:
        raise ValueError("Inconsistent frozen confidence gate")
    for kind, severity in STRESSES:
        if severity not in corruption["protocol"][kind]:
            raise ValueError("Test perturbation was not part of the fixed validation protocol")
    split_path = DATA / "cifar10_split_v1.json"
    split = load_json(split_path)
    audit = load_json(DATA / "cifar10_audit_v1.json")
    payload = {"test_source": "CIFAR-10 official test batch", "n": 10000, "archive_sha256": audit["archive_sha256"],
               "split_sha256": file_digest(split_path, "sha256"), "class_names": split["classes"],
               "models": models, "replication_groups": replication, "factorial_groups": interaction,
               "primary_model": TUNED, "primary_seed": 42, "precision": "GPU float32, float64 probability metrics",
               "gate": {"threshold": gate["chosen_threshold"], "temperature": gate["temperature"],
                        "random_control_seeds": list(RANDOM_GATE_SEEDS), "rule": gate["probability_rule"]},
               "stress": {"conditions": [list(x) for x in STRESSES], "rng_seed": PERTURBATION_SEED,
                          "rule": corruption["shared_perturbations"],
                          "runs": {cell: names[0] for cell, names in interaction.items()}},
               "metrics": {"accuracy": "argmax correct / n", "class_accuracy": "correct for class / actual in class",
                           "confusion_axes": "true rows, predicted columns", "NLL": "mean negative log probability of true class",
                           "Brier": "mean per-sample sum of ten class squared errors", "ECE": "15 fixed equal-width confidence bins"}}
    OUT.mkdir(parents=True, exist_ok=True)
    if PROTOCOL.is_file():
        prior = load_json(PROTOCOL)
        if {k: v for k, v in prior.items() if k != "frozen_at"} != payload:
            raise ValueError("Existing final protocol is frozen and differs from current settings")
        return prior
    payload["frozen_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    write_json(PROTOCOL, payload)
    return payload


def official_data(protocol):
    if file_digest(ARCHIVE, "sha256") != protocol["archive_sha256"]:
        raise ValueError("Official archive digest differs from the frozen protocol")
    with tarfile.open(ARCHIVE, "r:gz") as archive, archive.extractfile("cifar-10-batches-py/test_batch") as batch:
        raw = pickle.load(batch, encoding="bytes")
    labels = torch.tensor(raw[b"labels"], dtype=torch.int64)
    assert labels.shape == (protocol["n"],) and torch.bincount(labels, minlength=10).tolist() == [1000] * 10
    images = torch.from_numpy(raw[b"data"].reshape(-1, 3, 32, 32)).float() / 255
    return images, labels


def gate_test(bundle, logits, images, labels, policy):
    t = policy["temperature"]
    original = (logits.double() / t).softmax(1)
    flipped = (predict(bundle, images.flip((-1,)).to("cuda")).cpu().double() / t).softmax(1)
    ids = original.max(1).values < policy["threshold"]
    result = {"single": gated_scores(original, flipped, torch.zeros_like(ids), labels),
              "all_flip": gated_scores(original, flipped, torch.ones_like(ids), labels),
              "gated": gated_scores(original, flipped, ids, labels), "random_matched": []}
    for seed in policy["random_control_seeds"]:
        chosen = torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed))[:int(ids.sum())]
        mask = torch.zeros_like(ids)
        mask[chosen] = True
        result["random_matched"].append({"seed": seed} | gated_scores(original, flipped, mask, labels))
    return result


def evaluate(protocol):
    images, labels = official_data(protocol)
    digest = file_digest(PROTOCOL, "sha256")
    report = {"protocol_sha256": digest, "n": len(labels), "models": {}, "stress": []}
    raw = images.to("cuda")
    prediction_dir = OUT / "predictions"
    prediction_dir.mkdir(exist_ok=True)
    for name, specification in protocol["models"].items():
        bundle = model_bundle(name, "cuda")
        if bundle[-1] != specification["checkpoint_sha256"]:
            raise ValueError(f"Evaluation weights changed: {name}")
        logits = predict(bundle, raw).cpu()
        predicted = logits.argmax(1)
        result = accuracy_summary(logits, labels)
        result["confusion"] = torch.bincount(labels * 10 + predicted, minlength=100).reshape(10, 10).tolist()
        np.savez_compressed(prediction_dir / f"{name}.npz", labels=labels.numpy(), logits=logits.numpy())
        if specification["temperature"]:
            result["calibration"] = {"before": scores(logits.double(), labels, 1.0),
                                     "after": scores(logits.double(), labels, specification["temperature"])}
        if name == protocol["primary_model"]:
            report["gate"] = gate_test(bundle, logits, images, labels, protocol["gate"])
        report["models"][name] = result
        write_json(OUT / "progress.json", report)
        print(f"{name}: {result['accuracy']:.2%}", flush=True)
    rng = torch.Generator().manual_seed(protocol["stress"]["rng_seed"])
    noise = torch.randn(images.shape, generator=rng)
    centers = torch.randint(6, 27, (len(images), 2), generator=rng)
    for kind, severity in protocol["stress"]["conditions"]:
        perturbed = transform(images, kind, severity, noise, centers).to("cuda")
        cells = {}
        for cell, name in protocol["stress"]["runs"].items():
            bundle = model_bundle(name, "cuda")
            result = accuracy_summary(predict(bundle, perturbed).cpu(), labels)
            result["drop_pp"] = (report["models"][name]["accuracy"] - result["accuracy"]) * 100
            cells[cell] = result
        report["stress"].append({"kind": kind, "severity": severity, "cells": cells})
    assert len(report["models"]) == len(protocol["models"])
    assert len(report["stress"]) == len(protocol["stress"]["conditions"])
    write_json(OUT / "evidence.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    arg = parser.parse_args().stage
    torch.set_num_threads(4)
    if arg == "freeze":
        freeze()
    else:
        if (OUT / "evidence.json").is_file():
            parser.error("Official evaluation has already completed; use the saved evidence")
        evaluate(load_json(PROTOCOL))
