"""Resumable validation-only training queue for E46–E49."""
from src.paths import best_checkpoint
import argparse
from datetime import datetime
import json
import msvcrt
import os
import statistics
import subprocess
import sys

import numpy as np
import torch

from experiments.efficient_inference.benchmark_inference import measure
from experiments.efficient_inference.compare_final_gating import BUDGET, evaluation, paired_views, probabilities, top_mask, uncertainty
from src.evaluation.calibration import fit_temperature
from src.evaluation.metrics import accuracy_summary
from src.inference.prediction import model_bundle, predict
from experiments.loss_functions.repeat_transfer_losses import run_name as loss_run
from experiments.training_optimization.run_training import Queue, RESULTS, ROOT, SEEDS, metrics, summary_in, write_json
from src.data.dataset import CifarData
from src.paths import DATA
from src.data.prepare_data import file_digest, load_json
from src.models.transfer_families import WEIGHT_FILES, verified_weight


OUT = RESULTS / "E46_E49_followup_training"
B0 = "efficientnet_b0"
CNN = {"four_stage": ([32, 64, 128, 128], "E25_four_stages_seed42"),
       "narrow_three_stage": ([24, 48, 96], "E25_narrow_seed42")}


def b0_baseline(seed):
    return loss_run(seed, "cross_entropy")


def factorial_name(seed, size, pretrained):
    if size == 96 and pretrained:
        return b0_baseline(seed)
    return f"E46_b0_{size}_{'imagenet' if pretrained else 'random'}_seed{seed}"


def family_name(seed, family):
    if family == B0:
        return b0_baseline(seed)
    return f"E{31 if seed == 42 else 47}_{family}_seed{seed}"


def validation(name, data, images):
    bundle = model_bundle(name, "cuda")
    summary = summary_in(name)
    n = summary["config"]["epochs"]
    if summary["epochs_completed"] != n or not summary["reload_verified"] or len(metrics(name)) != n:
        raise ValueError(f"Run has not passed checkpoint and epoch verification: {name}")
    if summary["config"]["split_sha256"] != data.split_sha256:
        raise ValueError(f"Wrong split: {name}")
    logits = predict(bundle, images).cpu()
    return {**accuracy_summary(logits, data.labels[data.val]), "epoch": summary["best_epoch"],
            "seconds": summary["elapsed_train_val_seconds"], "parameters": summary["parameter_count"],
            "run": name, "checkpoint_sha256": bundle[-1]}, logits


def check_config(run, reference, varying):
    actual = summary_in(run)["config"]
    if {key: value for key, value in actual.items() if key not in varying} != {
            key: value for key, value in reference.items() if key not in varying}:
        raise ValueError(f"Common settings differ: {run}")


def transfer(queue, name, seed, family=B0, size=96, pretrained=True, **kwargs):
    return queue.run(name, "transfer96", seed=seed, epochs=12, target=12,
                     batch_size=64, lr=.001, backbone_lr=.0003, weight_decay=.01, freeze_epochs=2,
                     pretrained=pretrained, transfer_family=family, transfer_input_size=size, **kwargs)


def distribution(values):
    return {"values_pp": values, "mean_pp": statistics.mean(values), "sample_sd_pp": statistics.stdev(values)}


def factorial(queue, data, images):
    outcomes, effects, arrays = {}, {}, {"indices": data.val.numpy(), "labels": data.labels[data.val].numpy()}
    for seed in SEEDS:
        base = summary_in(b0_baseline(seed))["config"]
        outcomes[str(seed)] = rows = {}
        for size, pretrained in ((32, False), (32, True), (96, False), (96, True)):
            name = factorial_name(seed, size, pretrained)
            if size != 96 or not pretrained:
                transfer(queue, name, seed, size=size, pretrained=pretrained)
            check_config(name, base, {"input_size", "pretrained", "weight_sha256"})
            cfg = summary_in(name)["config"]
            assert cfg["input_size"] == size and cfg["pretrained"] == pretrained
            assert cfg["weight_sha256"] == (base["weight_sha256"] if pretrained else None)
            key = f"{size}_{'imagenet' if pretrained else 'random'}"
            rows[key], logits = validation(name, data, images)
            arrays[f"{seed}_{key}"] = logits.numpy()
        effect = {f"size_at_{init}": 100 * (rows[f"96_{init}"]["accuracy"] - rows[f"32_{init}"]["accuracy"])
                  for init in ("random", "imagenet")}
        effect.update({f"init_at_{size}": 100 * (rows[f"{size}_imagenet"]["accuracy"] - rows[f"{size}_random"]["accuracy"])
                       for size in (32, 96)})
        effect["interaction"] = effect["size_at_imagenet"] - effect["size_at_random"]
        effects[str(seed)] = effect
    return {"seeds": outcomes, "effects": effects,
            "paired": {k: distribution([row[k] for row in effects.values()]) for k in next(iter(effects.values()))}}, arrays


def backbones(queue, data, images):
    outcomes, arrays = {}, {"indices": data.val.numpy(), "labels": data.labels[data.val].numpy()}
    for seed in SEEDS:
        reference = summary_in(b0_baseline(seed))["config"]
        outcomes[str(seed)] = rows = {}
        for family in WEIGHT_FILES:
            run = family_name(seed, family)
            if seed != 42 and family != B0:
                transfer(queue, run, seed, family=family)
            check_config(run, reference, {"transfer_family", "weight_sha256"})
            cfg = summary_in(run)["config"]
            assert cfg["transfer_family"] == family and cfg["weight_sha256"] == verified_weight(family)[1]
            rows[family], logits = validation(run, data, images)
            arrays[f"{seed}_{family}"] = logits.numpy()
    summary = {family: distribution(
        [100 * (row[family]["accuracy"] - row[B0]["accuracy"]) for row in outcomes.values()]) for family in WEIGHT_FILES}
    return {"seeds": outcomes, "paired_vs_b0": summary}, arrays


def consistency(queue, data, images):
    names = {"two_view_supervised": "E48_two_view_supervised_seed42",
             "two_view_kl": "E48_two_view_consistency_seed42"}
    for arm, name in names.items():
        options = {"flip_consistency_weight": .5} if arm == "two_view_kl" else {}
        transfer(queue, name, 42, two_view_training=True, label_smoothing=.05, **options)
    reference = summary_in(names["two_view_supervised"])["config"]
    check_config(names["two_view_kl"], reference, {"flip_consistency_weight"})
    cal_indices = torch.tensor(load_json(DATA / "cifar10_split_v1.json")["indices"]["val_cal"])
    assert not torch.isin(cal_indices, data.val).any()
    cal_images = (data.images[cal_indices].float() / 255).cuda()
    labels = data.labels[data.val]
    official_selection = load_json(RESULTS / "E42_transfer_loss_official_test" / "frozen_protocol.json")
    names["original_single_view_training"] = official_selection["run"]
    outcomes = {}
    arrays = {"indices": data.val.numpy(), "labels": labels.numpy()}
    for name, run in names.items():
        row, _ = validation(run, data, images)
        bundle = model_bundle(run, "cuda")
        original, flipped = paired_views(bundle, images)
        temperature = fit_temperature(predict(bundle, cal_images).cpu().double(), data.labels[cal_indices])
        base, flip = probabilities((original, flipped), temperature)
        mask = top_mask(uncertainty(base, "cal_max"), round(BUDGET * len(labels)))
        single, _ = evaluation(base, flip, torch.zeros_like(mask), labels)
        extra, _ = evaluation(base, flip, mask, labels)
        all_views, _ = evaluation(base, flip, torch.ones_like(mask), labels)
        m = (base + flip) / 2
        js = .5 * ((base * (base.log() - m.log())).sum(1) + (flip * (flip.log() - m.log())).sum(1)).mean()
        outcomes[name] = dict(row, temperature=temperature, original_flip_disagreement=float(
            (original.argmax(1) != flipped.argmax(1)).double().mean()), mean_js_divergence=float(js),
            calibrated_single=single, calibrated_gate10pct=extra, calibrated_all=all_views)
        arrays[f"{name}_original"] = original.numpy()
        arrays[f"{name}_flipped"] = flipped.numpy()
    return {"seed": 42, "arms": outcomes}, arrays


def distillation(queue, data, images):
    teacher = load_json(RESULTS / "E42_transfer_loss_official_test" / "frozen_protocol.json")
    assert file_digest(best_checkpoint(RESULTS / teacher["run"]), "sha256") == teacher["checkpoint_sha256"]
    outcomes, arrays = {}, {"indices": data.val.numpy(), "labels": data.labels[data.val].numpy()}
    for family, (widths, control) in CNN.items():
        run = f"E49_{family}_distilled_seed42"
        queue.run(run, "cnn32", cnn_widths=widths, distill_teacher=teacher["run"])
        check_config(run, summary_in(control)["config"], {"distillation"})
        method = summary_in(run)["config"]["distillation"]
        assert method["teacher_sha256"] == teacher["checkpoint_sha256"]
        assert method["temperature"] == 4.0 and method["weight"] == .5
        outcomes[family] = rows = {}
        for key, source in (("supervised", control), ("distilled", run)):
            rows[key], logits = validation(source, data, images)
            arrays[f"{family}_{key}"] = logits.numpy()
        if rows["distilled"]["parameters"] != rows["supervised"]["parameters"]:
            raise ValueError("The teacher should not change student parameter count")
        rows["validation_delta_pp"] = 100 * (rows["distilled"]["accuracy"] - rows["supervised"]["accuracy"])
    timing_data = CifarData("cuda")
    for rows in outcomes.values():
        for key in ("supervised", "distilled"):
            bundle = model_bundle(rows[key]["run"], "cuda")
            rows[key]["single_view_latency"] = {
                str(size): measure(bundle, timing_data, 1.0, None, size, ("single",))["single"] for size in (1, 64)}
    return {"teacher": teacher["run"], "teacher_sha256": teacher["checkpoint_sha256"], "arms": outcomes}, arrays


def protocol():
    return {
        "scope": "Validation-only studies with the frozen main split. No official test used to choose models.",
        "split_sha256": file_digest(DATA / "cifar10_split_v1.json", "sha256"),
        "E46": {"seeds": list(SEEDS), "arms": {str(seed): [
            factorial_name(seed, size, init) for size in (32, 96) for init in (False, True)] for seed in SEEDS},
                "comparison": "Same EfficientNet-B0 backbone and 12-epoch transfer schedule including head-only epochs "
                              "1–2 for all arms, same ImageNet normalization. Vary size and ImageNet vs random initialization."},
        "E47": {"seeds": list(SEEDS), "arms": {str(seed): [
            family_name(seed, family) for family in WEIGHT_FILES] for seed in SEEDS},
                "comparison": "Five family protocols from E31, including cross-entropy, 96x96 and the same 12 epochs."},
        "E48": {"seed": 42, "runs": ["E48_two_view_supervised_seed42", "E48_two_view_consistency_seed42"],
                "comparison": "Identical two supervised views with 0.05 label smoothing; add symmetric KL weighted 0.5."},
        "E49": {"seed": 42, "runs": [f"E49_{family}_distilled_seed42" for family in CNN],
                "comparison": "Two CNN widths against matching E25 supervised runs; frozen teacher sees the same "
                              "augmented image resized to 96; weight 0.5, T=4, 60 epochs."},
    }


def run():
    torch.set_num_threads(4)
    plan = protocol()
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists() and plan != load_json(protocol_path):
        raise ValueError("The follow-up protocol was already fixed and now differs")
    if not protocol_path.exists():
        write_json(protocol_path, plan)
    queue = Queue(additional_interaction=False)
    queue.path = OUT / "training_status.json"
    queue.update()
    try:
        data = CifarData("cpu")
        images = (data.images[data.val].float() / 255).cuda()
        for name, study in (("E46", factorial), ("E47", backbones), ("E48", consistency), ("E49", distillation)):
            folder = OUT / name
            folder.mkdir(exist_ok=True)
            result_path, prediction_path = folder / "evidence.json", folder / "val_predictions.npz"
            if not result_path.is_file():
                results, arrays = study(queue, data, images)
                with prediction_path.with_suffix(".tmp").open("wb") as stream:
                    np.savez_compressed(stream, **arrays)
                prediction_path.with_suffix(".tmp").replace(prediction_path)
                write_json(result_path, {"completed_at": datetime.now().astimezone().isoformat(),
                                         "protocol_sha256": file_digest(protocol_path, "sha256"),
                                         "predictions_sha256": file_digest(prediction_path, "sha256"), **results})
            metadata = load_json(result_path)
            assert metadata["predictions_sha256"] == file_digest(prediction_path, "sha256")
            assert metadata["protocol_sha256"] == file_digest(protocol_path, "sha256")
            queue.stage(name, {"evidence": str(result_path)})
            print(f"{name} verified", flush=True)
        queue.update("complete")
    except BaseException as error:
        queue.update("failed", error)
        raise


def detach():
    with (OUT / "queue.log").open("ab") as output:
        job = subprocess.Popen(
            [sys.executable, "-u", "-m", "experiments.transfer_learning.run_followup_training"], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output,
            stderr=subprocess.STDOUT, creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
            close_fds=True)
    print(json.dumps({"pid": job.pid, "log": str(OUT / "queue.log"), "status": str(OUT / "training_status.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.detach:
        detach()
    else:
        with (OUT / "queue.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            run()
