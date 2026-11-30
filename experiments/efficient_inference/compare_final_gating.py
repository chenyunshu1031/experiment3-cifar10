"""E44. Compare frozen-model gates with separate calibration and selection splits."""
import csv
from datetime import datetime

import numpy as np
import torch

from src.evaluation.calibration import fit_temperature, scores
from src.data.official import official_data
from experiments.robustness.inference_studies import RANDOM_GATE_SEEDS
from src.inference.prediction import model_bundle, predict
from experiments.training_optimization.run_training import RESULTS, TUNED, write_json
from src.data.dataset import CifarData
from src.paths import DATA
from src.data.prepare_data import file_digest, load_json


OUT = RESULTS / "E44_final_model_gating"
BUDGET = 0.10
RULES = ("raw_max", "cal_max", "cal_entropy", "cal_margin", "cal_max_margin")


def uncertainty(probability, rule):
    if rule == "cal_entropy":
        return -(probability * probability.clamp_min(1e-15).log()).sum(dim=1)
    top = probability.topk(2, dim=1).values
    confidence = 1 - top[:, 0]
    margin = 1 - (top[:, 0] - top[:, 1])
    if rule == "cal_margin":
        return margin
    if rule == "cal_max_margin":
        return (confidence + margin) / 2
    return confidence


def temperatures(rule, fitted):
    return 1.0 if rule == "raw_max" else fitted


def probabilities(views, temperature):
    return tuple((logits.double() / temperature).softmax(1) for logits in views)


def top_mask(values, count):
    mask = torch.zeros_like(values, dtype=torch.bool)
    mask[values.argsort(descending=True, stable=True)[:count]] = True
    return mask


def evaluation(base, flip, mask, labels):
    probs = base.clone()
    probs[mask] = (base[mask] + flip[mask]) / 2
    original, final = base.argmax(1), probs.argmax(1)
    before, after = original.eq(labels), final.eq(labels)
    corrected, new_errors = ~before & after, before & ~after
    assert torch.all((original == final) | mask)
    histogram = lambda x: torch.bincount(labels[x], minlength=10).tolist()
    summary = scores(probs.clamp_min(1e-15).log(), labels, 1.0)
    summary.update(n_extra=int(mask.sum()), corrected=int(corrected.sum()),
                   new_errors=int(new_errors.sum()), correct=int(after.sum()),
                   class_extra=histogram(mask), class_corrected=histogram(corrected),
                   class_new_errors=histogram(new_errors), class_correct=histogram(after))
    assert summary["correct"] == int(before.sum()) + summary["corrected"] - summary["new_errors"]
    return summary, final


@torch.inference_mode()
def paired_views(bundle, inputs):
    return (predict(bundle, inputs).cpu(), predict(bundle, inputs.flip((-1,))).cpu())


def choose_on_validation(bundle, data, cal, inputs):
    calibration_logits = predict(bundle, inputs["calibration"].cuda()).cpu().double()
    validation = paired_views(bundle, inputs["validation"].cuda())
    labels = data.labels[data.val]
    temperature = fit_temperature(calibration_logits, data.labels[cal])
    count = round(BUDGET * len(labels))
    selection = {}
    for rule in RULES:
        base, flip = probabilities(validation, temperatures(rule, temperature))
        values = uncertainty(base, rule)
        mask = top_mask(values, count)
        chosen_min, missed_max = values[mask].min().item(), values[~mask].max().item()
        threshold = (chosen_min + missed_max) / 2
        if chosen_min == missed_max or not torch.equal(mask, values >= threshold):
            raise ValueError(f"Validation budget boundary is tied for {rule}")
        result, _ = evaluation(base, flip, mask, labels)
        selection[rule] = {"threshold": threshold, "metrics": result}
    best = max(RULES[1:], key=lambda rule: (selection[rule]["metrics"]["accuracy"],
                                           -selection[rule]["metrics"]["nll"]))
    calibration = {key: scores(validation[0].double(), labels, temp)
                   for key, temp in (("raw", 1.0), ("calibrated", temperature))}
    assert calibration["raw"]["accuracy"] == calibration["calibrated"]["accuracy"]
    return {"temperature": temperature, "validation": selection, "chosen_calibrated_rule": best,
            "calibration_on_validation": calibration}, calibration_logits, validation


def evaluate_official(views, labels, protocol, arrays, model_key):
    temperature = protocol["temperature"]
    base, flip = probabilities(views, temperature)
    empty = torch.zeros(len(labels), dtype=torch.bool)
    result = {}
    for name, mask in (("single", empty), ("all_flip", ~empty)):
        result[name], final = evaluation(base, flip, mask, labels)
        arrays[f"{model_key}_{name}_predicted"] = final.numpy()

    def run_gate(name, mask, distributions):
        result[name], final = evaluation(*distributions, mask, labels)
        arrays[f"{model_key}_{name}_mask"] = mask.numpy()
        arrays[f"{model_key}_{name}_predicted"] = final.numpy()

    count = round(BUDGET * len(labels))
    for rule in RULES:
        distributions = probabilities(views, temperatures(rule, temperature))
        values = uncertainty(distributions[0], rule)
        threshold = protocol["validation"][rule]["threshold"]
        run_gate(rule + "_fixed", values >= threshold, distributions)
        run_gate(rule + "_rank10pct", top_mask(values, count), distributions)
    raw_order = uncertainty(views[0].double().softmax(1), "raw_max")
    run_gate("raw_score_cal_fusion_rank10pct", top_mask(raw_order, count), (base, flip))
    for seed in RANDOM_GATE_SEEDS:
        order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed))
        mask = empty.clone()
        mask[order[:count]] = True
        run_gate(f"random_{seed}_rank10pct", mask, (base, flip))
    return result


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def run():
    torch.set_num_threads(4)
    final_path = RESULTS / "E42_transfer_loss_official_test"
    official_protocol = load_json(final_path / "frozen_protocol.json")
    models = {"efficientnet_b0_smooth": official_protocol["run"], "resnet18": TUNED}
    data = CifarData("cpu")
    cal = torch.tensor(load_json(DATA / "cifar10_split_v1.json")["indices"]["val_cal"])
    assert len(cal) == 1000 and len(data.val) == 4000 and not torch.isin(cal, data.val).any()
    assert not torch.isin(cal, data.train).any() and not torch.isin(data.val, data.train).any()
    inputs = {kind: data.images[indices].float().div_(255)
              for kind, indices in (("calibration", cal), ("validation", data.val))}
    bundles = {model: model_bundle(name, "cuda") for model, name in models.items()}
    assert bundles["efficientnet_b0_smooth"][-1] == official_protocol["checkpoint_sha256"]
    frozen = {"budget": BUDGET, "fit_n": len(cal), "selection_n": len(data.val),
              "split_sha256": data.split_sha256, "archive_sha256": official_protocol["archive_sha256"],
              "class_names": data.classes, "precision": "GPU FP32 forward, CPU float64 probability calculations",
              "selection": "fit temperature on val_cal, fix 10% validation thresholds and pick calibrated gate by val accuracy then NLL",
              "rank10pct": "split-level label-free top 10%, included as a matched-budget comparison",
              "models": {}}
    arrays = {"calibration_indices": cal.numpy(), "validation_indices": data.val.numpy(),
              "calibration_labels": data.labels[cal].numpy(), "validation_labels": data.labels[data.val].numpy()}
    for key, bundle in bundles.items():
        row, cal_logits, val_views = choose_on_validation(bundle, data, cal, inputs)
        frozen["models"][key] = dict(row, run=models[key], checkpoint_sha256=bundle[-1])
        arrays[f"{key}_calibration"] = cal_logits.numpy()
        for name, logits in zip(("original", "flip"), val_views):
            arrays[f"{key}_validation_{name}"] = logits.numpy()
        print(f"{key} validation complete: T={row['temperature']:.4f}, chosen={row['chosen_calibrated_rule']}", flush=True)
    protocol_path = OUT / "frozen_protocol.json"
    if protocol_path.exists():
        prior = load_json(protocol_path)
        if {k: v for k, v in prior.items() if k != "frozen_at"} != frozen:
            raise ValueError("E44 validation policy differs from the prior frozen protocol")
    else:
        write_json(protocol_path, dict(frozen, frozen_at=datetime.now().astimezone().isoformat()))

    official_inputs, labels = official_data(official_protocol)
    arrays["official_labels"] = labels.numpy()
    rows = []
    class_rows = []
    findings = {}
    for key, bundle in bundles.items():
        views = paired_views(bundle, official_inputs.cuda())
        for name, logits in zip(("original", "flip"), views):
            arrays[f"{key}_official_{name}"] = logits.numpy()
        current = evaluate_official(views, labels, frozen["models"][key], arrays, key)
        if key == "efficientnet_b0_smooth":
            base = final_path / "official_predictions.npz"
            assert file_digest(base, "sha256") == load_json(final_path / "official_test.json")["predictions_sha256"]
            with np.load(base) as data_old:
                assert np.array_equal(data_old["labels"], labels.numpy())
                assert np.array_equal(data_old["logits"].argmax(1), views[0].argmax(1).numpy())
        findings[key] = {"single_view_calibration": {name: scores(views[0].double(), labels, temperature)
                         for name, temperature in (("raw", 1.0), ("calibrated", frozen["models"][key]["temperature"]))},
                         "policies": current}
        for policy, row in current.items():
            rows.append((key, policy, row["correct"], row["accuracy"], row["n_extra"], row["corrected"],
                         row["new_errors"], row["nll"], row["ece_15"]))
            for idx, name in enumerate(frozen["class_names"]):
                class_rows.append((key, policy, name, row["class_correct"][idx], row["class_extra"][idx],
                                   row["class_corrected"][idx], row["class_new_errors"][idx]))
        print(f"{key} official complete: {current['single']['correct']} correct", flush=True)
    with (OUT / "predictions.tmp").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    (OUT / "predictions.tmp").replace(OUT / "predictions.npz")
    write_csv(OUT / "official_summary.csv",
              ("model", "policy", "correct", "accuracy", "extra", "corrected", "new_errors", "nll", "ece_15"), rows)
    write_csv(OUT / "official_by_class.csv",
              ("model", "policy", "class", "correct", "extra", "corrected", "new_errors"), class_rows)
    write_json(OUT / "evidence.json", {"protocol_sha256": file_digest(protocol_path, "sha256"),
                                      "predictions_sha256": file_digest(OUT / "predictions.npz", "sha256"),
                                      "official_n": len(labels), "models": findings})


if __name__ == "__main__":
    import msvcrt
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run()
