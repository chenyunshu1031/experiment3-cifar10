"""Compare validation Grad-CAM and matched occlusion for three selected models."""
from src.explainability.grad_cam import activation_layer, grad_cam, margin
from src.explainability.occlusion import occlusion_audit
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from experiments.explainability.explain_validation import OUT as ORIGINAL_EXPLANATIONS
from src.inference.prediction import model_bundle, predict, prepare
from experiments.training_optimization.run_training import RESNET, RESULTS, write_json
from src.data.dataset import CifarData
from src.data.prepare_data import load_json


OUT = RESULTS / "E39_selected_model_explanations"
MODELS = {
    "cnn4": "E25_four_stages_seed42",
    "resnet18": RESNET,
    "efficientnet_b0": "E31_efficientnet_b0_seed42",
}
SEED = 20261129
SIZE = 12
STARTS = range(0, 21, 5)


def main():
    torch.set_num_threads(2)
    data = CifarData("cpu")
    originals = load_json(ORIGINAL_EXPLANATIONS / "evidence.json")["examples"]
    case_ids = torch.tensor([item["index"] for item in originals])
    rng = np.random.default_rng(SEED)
    pool_labels = data.labels[data.val]
    audit_ids = torch.cat([torch.from_numpy(rng.choice(data.val[pool_labels == category].numpy(), 10, replace=False))
                           for category in range(10)])
    assert set(case_ids.tolist()).issubset(set(data.val.tolist()))
    images = data.images[case_ids].float() / 255
    audit_images = data.images[audit_ids].float() / 255
    labels, audit_labels = data.labels[case_ids], data.labels[audit_ids]
    arrays = {"images": images.permute(0, 2, 3, 1).numpy(), "labels": labels.numpy(),
              "case_indices": case_ids.numpy(), "audit_indices": audit_ids.numpy()}
    rows = {}
    for key, name in MODELS.items():
        bundle = model_bundle(name, "cpu")
        layer = activation_layer(key, bundle[0])
        heat, logits, grid = grad_cam(bundle, layer, images, labels)
        batches = [grad_cam(bundle, layer, x, y) for x, y in zip(audit_images.split(16), audit_labels.split(16))]
        sampled_heat = torch.cat([x[0] for x in batches])
        sampled_logits = torch.cat([x[1] for x in batches])
        items, result = occlusion_audit(bundle, audit_images, audit_labels, sampled_heat, sampled_logits)
        arrays[f"{key}_heat"] = heat.numpy()
        arrays[f"{key}_prediction"] = logits.argmax(1).numpy()
        arrays[f"{key}_occlusion"] = items
        rows[key] = dict(result, run=name, checkpoint_sha256=bundle[-1], cam_grid=grid,
                         cases=[{"index": int(i), "truth": data.classes[y], "prediction": data.classes[p],
                                 "true_margin": float(v)}
                                for i, y, p, v in zip(case_ids, labels, logits.argmax(1), margin(logits, labels))])
        print(key, result, flush=True)
    OUT.mkdir(exist_ok=True)
    arrays_path = OUT / "maps_and_occlusion.npz"
    np.savez_compressed(arrays_path, **arrays)
    write_json(OUT / "evidence.json", {
        "evaluation": "Fixed validation split; CPU float32, original image coordinates",
        "split_sha256": data.split_sha256, "class_names": data.classes, "seed": SEED,
        "cam_target": "True-class logit", "occlusion_target": "True logit minus highest alternative logit",
        "patch_size": SIZE, "patch_fill": .5, "random_patches_per_image": 8,
        "sample": "Ten per true class without replacement, fixed seed",
        "models": rows, "arrays_sha256": hashlib.sha256(arrays_path.read_bytes()).hexdigest(),
    })


if __name__ == "__main__":
    main()
