import json
from pathlib import Path

import torch
from torch.nn import functional as F

from run_training import BASE, RESULTS, TUNED, summary_in, write_json
from train import CifarData, DATA, file_digest, load_json, model_for, prepare_batch


OUT = RESULTS / "E19_calibration"
MODELS = (BASE, TUNED, "E11_combo_seed42", "E11_combo_CE_seed42")


@torch.inference_mode()
def predict(model, data, indices, config):
    return torch.cat([model(prepare_batch(data, batch, config, False)) for batch in indices.split(64)]).double()


def fit_temperature(logits, labels):
    # Fixed positive search range, bounded search in log-temperature.
    left, right = -4.0, 4.0
    for _ in range(55):
        one = left + (right - left) / 3
        two = right - (right - left) / 3
        if F.cross_entropy(logits / torch.exp(torch.tensor(one, dtype=torch.float64)), labels) < F.cross_entropy(
                logits / torch.exp(torch.tensor(two, dtype=torch.float64)), labels):
            right = two
        else:
            left = one
    temperature = torch.exp(torch.tensor((left + right) / 2, dtype=torch.float64)).item()
    if not 0.019 < temperature < 53:
        raise ValueError("Temperature optimum reached the search boundary")
    return temperature


def scores(logits, labels, temperature):
    logit = logits / temperature
    probability = logit.softmax(1)
    confidence, prediction = probability.max(1)
    correct = (prediction == labels).double()
    assignment = (confidence * 15).long().clamp(max=14)
    bins = []
    ece = 0.0
    for index in range(15):
        in_bin = assignment == index
        count = int(in_bin.sum())
        conf, accuracy = (float(x[in_bin].mean()) for x in (confidence, correct)) if count else (None, None)
        if count:
            ece += count / len(labels) * abs(accuracy - conf)
        bins.append({"left": index / 15, "right": (index + 1) / 15, "count": count,
                     "mean_confidence": conf, "accuracy": accuracy})
    brier = (probability - F.one_hot(labels, num_classes=10)).square().sum(1).mean().item()
    return {"accuracy": correct.mean().item(), "nll": F.cross_entropy(logit, labels).item(),
            "brier": brier, "ece_15": ece, "bins": bins}


def main():
    torch.set_num_threads(4)
    data = CifarData("cpu")
    split = load_json(DATA / "cifar10_split_v1.json")
    cal = torch.tensor(split["indices"]["val_cal"])
    if len(cal) != 1000 or len(data.val) != 4000 or set(cal.tolist()) & set(data.val.tolist()):
        raise ValueError("Unexpected calibration and validation split")
    result = {"fit_split": "val_cal", "fit_n": len(cal), "eval_split": "val_select", "eval_n": len(data.val),
              "split_sha256": data.split_sha256, "precision": "CPU float32 inference, float64 metrics",
              "model_results": {}}
    for name in MODELS:
        path = RESULTS / name / "best.pt"
        summary = summary_in(name)
        digest = file_digest(path, "sha256")
        if digest != summary["best_sha256"]:
            raise ValueError(f"Weight digest mismatch: {name}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        data.mean = torch.tensor(config["normalization"]["mean"])[None, :, None, None]
        data.std = torch.tensor(config["normalization"]["std"])[None, :, None, None]
        model = model_for(config, device="cpu").eval()
        model.load_state_dict(checkpoint["model"])
        cal_logits = predict(model, data, cal, config)
        temperature = fit_temperature(cal_logits, data.labels[cal])
        val_logits = predict(model, data, data.val, config)
        if not torch.equal(val_logits.argmax(1), (val_logits / temperature).argmax(1)):
            raise ValueError(f"Positive temperature unexpectedly changed classes: {name}")
        before = scores(val_logits, data.labels[data.val], 1.0)
        after = scores(val_logits, data.labels[data.val], temperature)
        result["model_results"][name] = {"temperature": temperature, "before": before, "after": after,
                                          "checkpoint_sha256": digest,
                                          "label_smoothing": config.get("label_smoothing", 0.0)}
        print(json.dumps({"run": name, "temperature": temperature, "before_ece": before["ece_15"],
                          "after_ece": after["ece_15"]}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "evidence.json", result)


if __name__ == "__main__":
    main()
