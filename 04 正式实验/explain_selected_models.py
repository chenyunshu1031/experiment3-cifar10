"""Compare validation Grad-CAM and matched occlusion for three selected models."""
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from explain_validation import OUT as ORIGINAL_EXPLANATIONS
from inference_studies import model_bundle, predict, prepare
from run_training import RESNET, RESULTS, write_json
from train import CifarData, load_json


OUT = RESULTS / "E39_selected_model_explanations"
MODELS = {
    "cnn4": "E25_four_stages_seed42",
    "resnet18": RESNET,
    "efficientnet_b0": "E31_efficientnet_b0_seed42",
}
SEED = 20261129
SIZE = 12
STARTS = range(0, 21, 5)


def activation_layer(key, model):
    if key == "cnn4":
        return model[-5]  # Last ReLU before the fourth max pooling layer.
    if key == "resnet18":
        return model.layer4
    return model.backbone.features[-1]


def margin(logits, targets):
    one_hot = F.one_hot(targets, logits.shape[1]).bool()
    true_score = logits.gather(1, targets[:, None]).squeeze(1)
    return true_score - logits.masked_fill(one_hot, -torch.inf).amax(1)


def grad_cam(bundle, layer, images, targets):
    model, size, mean, std, _ = bundle
    captured = []
    tap = layer.register_forward_hook(lambda _, __, result: captured.append(result))
    try:
        logits = model(prepare(images, size, mean, std))
        activation, = captured
        gradients, = torch.autograd.grad(logits.gather(1, targets[:, None]).sum(), activation)
        heat = (activation * gradients.mean((2, 3), keepdim=True)).sum(1, keepdim=True).relu()
        pixel = F.interpolate(heat.detach(), (32, 32), mode="bilinear", align_corners=False)[:, 0]
        pixel -= pixel.amin((1, 2), keepdim=True)
        spread = pixel.amax((1, 2), keepdim=True)
        pixel /= spread.clamp_min(torch.finfo(pixel.dtype).tiny)
        return pixel, logits.detach(), list(heat.shape[-2:])
    finally:
        tap.remove()


def occlusion_audit(bundle, images, labels, heat, clean_logits):
    positions = [(r, c) for r in STARTS for c in STARTS]
    rng = np.random.default_rng(SEED)
    pairs = []
    for i, picture in enumerate(images):
        scores = np.array([float(heat[i, r:r+SIZE, c:c+SIZE].mean()) for r, c in positions])
        if scores.max() == scores.min():
            continue
        hot = int(scores.argmax())
        random = rng.choice([j for j in range(len(positions)) if j != hot], size=8, replace=False)
        patches = [positions[hot], *(positions[j] for j in random)]
        variant = picture.expand(len(patches), -1, -1, -1).clone()
        for j, (r, c) in enumerate(patches):
            variant[j, :, r:r+SIZE, c:c+SIZE] = .5
        masked = predict(bundle, variant)
        drops = margin(clean_logits[i:i+1], labels[i:i+1]) - margin(masked, labels[i:i+1].expand(len(patches)))
        pairs.append((i, float(drops[0]), float(drops[1:].mean())))
    items = np.array(pairs)
    diff = items[:, 1] - items[:, 2]
    boot = rng.choice(diff, size=(5000, len(diff)), replace=True).mean(axis=1)
    return items, {
        "n": len(diff), "flat_heatmaps": len(images) - len(diff),
        "mean_hot_drop": float(items[:, 1].mean()), "mean_random_drop": float(items[:, 2].mean()),
        "mean_paired_difference": float(diff.mean()), "paired_bootstrap_95": np.quantile(boot, [.025, .975]).tolist(),
        "hot_greater_count": int((diff > 0).sum()),
    }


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
