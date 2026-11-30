from src.evaluation.calibration import fit_temperature, scores
from src.paths import best_checkpoint
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.training_optimization.run_training import BASE, RESULTS, TUNED, summary_in, write_json
from src.data.dataset import CifarData
from src.paths import DATA
from src.data.prepare_data import file_digest, load_json
from src.models.factory import model_for
from src.training.train import prepare_batch


OUT = RESULTS / "E19_calibration"
MODELS = (BASE, TUNED, "E11_combo_seed42", "E11_combo_CE_seed42")


@torch.inference_mode()
def predict(model, data, indices, config):
    return torch.cat([model(prepare_batch(data, batch, config, False)) for batch in indices.split(64)]).double()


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
        path = best_checkpoint(RESULTS / name)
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
