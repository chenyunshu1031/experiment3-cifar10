from src.paths import best_checkpoint
import json

import numpy as np
import torch
from torch.nn import functional as F

from experiments.training_optimization.run_training import BASE, RESULTS, TUNED, summary_in, write_json
from src.data.dataset import CifarData
from src.paths import DATA
from src.data.prepare_data import file_digest, load_json
from src.models.factory import model_for
from src.training.train import prepare_batch


OUT = RESULTS / "E17_validation_explanations"


def compute(model, image, target, feature_layers, cam_layer):
    features = []
    taps = [layer.register_forward_hook(lambda layer, args, output: features.append(output))
            for layer in feature_layers]
    try:
        logits = model(image)
        activation = features[cam_layer]
        gradients, = torch.autograd.grad(logits[0, target], activation)
        weights = gradients.mean((2, 3), keepdim=True)
        coarse = (weights * activation).sum(1, keepdim=True).relu().detach()
        resized = F.interpolate(coarse, (32, 32), mode="bilinear", align_corners=False)[0, 0]
        span = resized.max() - resized.min()
        heat = (resized - resized.min()) / span if span > 0 else torch.zeros_like(resized)
        reduced = [x.detach().abs().mean(1)[0].numpy() for idx, x in enumerate(features) if idx != cam_layer]
        return heat.numpy(), reduced, list(coarse.shape[-2:]), int(logits.argmax(1)), float(span)
    finally:
        for tap in taps:
            tap.remove()


def main():
    torch.set_num_threads(4)
    paired = load_json(RESULTS / "E16_validation_errors" / "evidence.json")
    chosen = [group[0] | {"group": rule} for rule, group in paired["selected_examples"].items()]
    data = CifarData("cpu")
    split = load_json(DATA / "cifar10_split_v1.json")
    indices = torch.tensor([sample["index"] for sample in chosen])
    if not set(indices.tolist()).issubset(split["indices"]["val_select"]):
        raise ValueError("Explanation sample is outside the fixed validation indices")
    arrays = {"images": data.images[indices].permute(0, 2, 3, 1).numpy()}
    notes = {}
    for name in (BASE, TUNED):
        path = best_checkpoint(RESULTS / name)
        digest = file_digest(path, "sha256")
        if digest != summary_in(name)["best_sha256"]:
            raise ValueError(f"Weight digest mismatch: {name}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]
        model = model_for(cfg, device="cpu").eval()
        data.mean = torch.tensor(cfg["normalization"]["mean"])[None, :, None, None]
        data.std = torch.tensor(cfg["normalization"]["std"])[None, :, None, None]
        model.load_state_dict(checkpoint["model"])
        if name == BASE:
            # Hooks are called in execution order: two stage pools, last ReLU, last pool.
            layers, cam = [model[6], model[13], model[19], model[20]], 2
        else:
            # The last residual stage also provides the Grad-CAM activation.
            layers, cam = [model.layer1, model.layer2, model.layer3, model.layer4], 3
        notes[name] = {"checkpoint": digest, "samples": []}
        for index, (original, example) in enumerate(zip(indices, chosen)):
            image = prepare_batch(data, original[None], cfg, False)
            target = int(data.labels[original])
            if split["classes"][target] != example["truth"]:
                raise ValueError("Explanation label differs from the validation record")
            heat, stages, grid, prediction, spread = compute(model, image, target, layers, cam)
            arrays[f"{name}_{index}_heat"] = heat
            for stage, feature in enumerate(stages):
                arrays[f"{name}_{index}_stage{stage}"] = feature
            notes[name]["samples"].append({"index": int(original), "target": example["truth"],
                                          "prediction": split["classes"][prediction], "cam_grid": grid,
                                          "map_span": spread, "map_empty": spread == 0,
                                          "feature_sizes": [list(f.shape) for f in stages]})
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "maps.npz", **arrays)
    write_json(OUT / "evidence.json", {"split": "val_select", "examples": chosen, "models": notes,
                                      "target_rule": "Same true-class pre-softmax score for both models.",
                                      "precision": "CPU float32",
                                      "feature_rule": "Mean absolute activation across channels, with three recorded stages per model."})
    print(json.dumps({n: [x["cam_grid"] for x in v["samples"]] for n, v in notes.items()}))


if __name__ == "__main__":
    main()
