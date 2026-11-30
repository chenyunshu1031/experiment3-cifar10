"""E40 class-specific explanations and validation deletion curves."""
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from explain_selected_models import MODELS, OUT as E39, activation_layer, grad_cam, margin
from inference_studies import model_bundle, predict, prepare, transform
from run_training import RESULTS, write_json
from train import CifarData, load_json


OUT = RESULTS / "E40_explanation_robustness"
SEED = 20261130
TILE = 8
STEPS = np.array([0, 1, 2, 4, 6, 8, 12, 16])
TOP = 4
IG_STEPS = 256
RANDOM_ORDERS = 8


def resize(maps, size):
    return F.interpolate(maps[:, None], (size, size), mode="bilinear", align_corners=False)[:, 0]


@torch.inference_mode()
def score_cam(bundle, layer, image, classes):
    model, size, mean, std, _ = bundle
    features = []
    hook = layer.register_forward_hook(lambda _, __, result: features.append(result))
    original = prepare(image[None], size, mean, std)
    try:
        model(original)
    finally:
        hook.remove()
    channels = features[0][0]
    masks = resize(channels, size)
    masks = masks - masks.amin((1, 2), keepdim=True)
    ranges = masks.amax((1, 2), keepdim=True)
    nonconstant = ranges.flatten() > 0
    masks = masks[nonconstant] / ranges[nonconstant]
    if not len(masks):
        raise ValueError("Score-CAM needs at least one spatially varying activation channel.")
    # Algorithm 1 with an all-zero baseline in normalized input space.
    baseline = model(torch.zeros_like(original))[0, classes]
    scores = torch.cat([model(original * chunk[:, None])[:, classes] for chunk in masks.split(24)])
    weights = (scores - baseline).softmax(dim=0)
    heat = torch.einsum("kc,khw->chw", weights, channels[nonconstant]).relu()
    return resize(heat, 32).clone()


def integrated_gradients(bundle, image, baseline, classes):
    model, size, mean, std, _ = bundle
    delta = image - baseline
    fractions = (torch.arange(IG_STEPS, dtype=image.dtype) + .5) / IG_STEPS
    total = torch.zeros(len(classes), *image.shape)
    # The midpoint rule integrates each target logit along the same input path.
    for alphas in fractions.split(16):
        path = (baseline + alphas[:, None, None, None] * delta).requires_grad_()
        scores = model(prepare(path, size, mean, std))[:, classes]
        for i in range(len(classes)):
            grad, = torch.autograd.grad(scores[:, i].sum(), path, retain_graph=i < len(classes)-1)
            total[i] += grad.sum(dim=0)
    attr = delta * (total / IG_STEPS)
    endpoint = predict(bundle, torch.stack((image, baseline)))[:, classes]
    observed = endpoint[0] - endpoint[1]
    residual = attr.sum((1, 2, 3)) - observed
    return attr.sum(1), residual, observed


def tile_scores(heat):
    return heat.reshape(-1, 4, TILE, 4, TILE).mean((2, 4)).flatten(1)


def top_overlap(left, right):
    sets = [set(values.argsort(descending=True, stable=True)[:TOP].tolist()) for values in tile_scores(torch.stack((left, right)))]
    return len(sets[0] & sets[1]) if min(left.std(), right.std()) > 0 else None


def case_audit(key, bundle, data, indices):
    layer = activation_layer(key, bundle[0])
    images = data.images[indices].float() / 255
    logits = predict(bundle, images)
    rows = []
    maps = []
    for i, (image, truth) in enumerate(zip(images, data.labels[indices])):
        other = logits[i].clone()
        other[truth] = -torch.inf
        classes = torch.tensor((int(truth), int(other.argmax())))
        grad, _, _ = grad_cam(bundle, layer, image.expand(2, -1, -1, -1), classes)
        score = score_cam(bundle, layer, image, classes)
        gray, gray_error, gray_delta = integrated_gradients(bundle, image, torch.full_like(image, .5), classes)
        blur_image = transform(image[None], "blur", 2.0, None, None)[0]
        blur, blur_error, blur_delta = integrated_gradients(bundle, image, blur_image, classes)
        maps.append(torch.stack((grad, score, gray, blur)))
        rows.append({"index": int(indices[i]), "prediction": data.classes[int(logits[i].argmax())],
                     "targets": [data.classes[j] for j in classes], "scores": logits[i, classes].tolist(),
                     "grad_score_top4_shared": [top_overlap(x, y) for x, y in zip(grad, score)],
                     "ig_baselines_positive_top4_shared": [top_overlap(x.relu(), y.relu()) for x, y in zip(gray, blur)],
                     "ig_gray_completeness_residual": gray_error.tolist(), "ig_gray_endpoint_delta": gray_delta.tolist(),
                     "ig_blur_completeness_residual": blur_error.tolist(), "ig_blur_endpoint_delta": blur_delta.tolist()})
        print(key, "attribution", int(indices[i]), flush=True)
    return images.permute(0, 2, 3, 1).numpy(), torch.stack(maps).numpy(), rows


def deletion_audit(key, bundle, images, targets, random_orders):
    layer = activation_layer(key, bundle[0])
    batches = [grad_cam(bundle, layer, x, y) for x, y in zip(images.split(16), targets.split(16))]
    heat = torch.cat([x[0] for x in batches])
    logits = torch.cat([x[1] for x in batches])
    scores = tile_scores(heat)
    hot_orders = scores.argsort(descending=True, stable=True).numpy()
    tiles = torch.arange(16).reshape(4, 4).repeat_interleave(TILE, 0).repeat_interleave(TILE, 1)
    curves = []
    for i, (image, label) in enumerate(zip(images, targets)):
        orders = np.vstack((hot_orders[i], random_orders[i]))
        ranks = torch.from_numpy(orders.argsort(axis=1))[:, tiles]
        masked = ranks[:, None] < torch.from_numpy(STEPS)[None, :, None, None]
        variants = torch.where(masked[:, :, None], .5, image).reshape(-1, 3, 32, 32)
        y = margin(predict(bundle, variants), label.expand(len(variants))).reshape(len(orders), len(STEPS))
        original = margin(logits[i:i+1], label[None])[0]
        drops = original - y
        assert torch.allclose(drops[:, 0], torch.zeros_like(drops[:, 0]), atol=1e-4)
        assert torch.allclose(drops[:, -1], drops[0, -1].expand_as(drops[:, -1]), atol=1e-4)
        curves.append(drops.numpy())
        if (i + 1) % 25 == 0:
            print(key, "deletion", i + 1, "/", len(images), flush=True)
    curves = np.stack(curves)
    paired = curves[:, 0] - curves[:, 1:].mean(1)
    fractions = STEPS / 16
    through_half = fractions <= .5
    values = paired[:, through_half]
    widths = np.diff(fractions[through_half])
    auc = ((values[:, 1:] + values[:, :-1]) * widths / 2).sum(axis=1) / .5
    rng = np.random.default_rng(SEED)
    boot = rng.choice(auc, size=(5000, len(auc)), replace=True).mean(1)
    summary = {"mean_hot_drop": curves[:, 0].mean(0).tolist(), "mean_random_drop": curves[:, 1:].mean((0, 1)).tolist(),
               "mean_extra_drop_by_area": paired.mean(0).tolist(), "mean_area_normalized_extra_drop_through_half": float(auc.mean()),
               "paired_bootstrap_95": np.quantile(boot, [.025, .975]).tolist(),
               "positive_auc_count": int((auc > 0).sum()), "flat_heatmaps": int((scores.amax(1) == scores.amin(1)).sum())}
    return curves, summary


def main():
    torch.set_num_threads(2)
    data = CifarData("cpu")
    parent = load_json(E39 / "evidence.json")
    source = E39 / "maps_and_occlusion.npz"
    assert data.split_sha256 == parent["split_sha256"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == parent["arrays_sha256"]
    with np.load(source) as stored:
        audit_ids = torch.from_numpy(stored["audit_indices"])
        case_ids = torch.from_numpy(stored["case_indices"][-2:])
    assert set(audit_ids.tolist() + case_ids.tolist()).issubset(set(data.val.tolist()))
    assert torch.bincount(data.labels[audit_ids]).tolist() == [10] * 10
    images = data.images[audit_ids].float() / 255
    rng = np.random.default_rng(SEED)
    orders = np.stack([rng.permutation(16) for _ in range(len(images) * RANDOM_ORDERS)]).reshape(-1, RANDOM_ORDERS, 16)
    arrays = {"audit_indices": audit_ids.numpy(), "case_indices": case_ids.numpy(), "random_orders": orders}
    results = {}
    for key, run in MODELS.items():
        bundle = model_bundle(run, "cpu")
        assert bundle[-1] == parent["models"][key]["checkpoint_sha256"]
        arrays["case_images"], arrays[f"{key}_maps"], cases = case_audit(key, bundle, data, case_ids)
        arrays[f"{key}_deletion"], deletion = deletion_audit(key, bundle, images, data.labels[audit_ids], orders)
        results[key] = {"run": run, "checkpoint_sha256": bundle[-1], "cases": cases, "deletion": deletion}
    for array in arrays.values():
        assert np.isfinite(array).all()
    OUT.mkdir(exist_ok=True)
    path = OUT / "attributions_and_deletion.npz"
    np.savez_compressed(path, **arrays)
    write_json(OUT / "evidence.json", {"split_sha256": data.split_sha256, "sample_count": len(audit_ids),
               "seed": SEED, "case_targets": "True class and highest competing class",
               "score_cam": "Algorithm 1: nonconstant channels, normalized-space zero baseline, softmax across channel target logits",
               "integrated_gradients": {"midpoint_steps": IG_STEPS, "baselines": ["RGB 0.5", "Gaussian blur sigma 2"],
                                        "aggregation": "Signed sum over RGB channels"},
               "top_overlap_tile_count": TOP, "tile_side": TILE, "covered_area_fractions": (STEPS / 16).tolist(),
               "fill": .5, "random_orders_per_image": RANDOM_ORDERS,
               "deletion_target": "Drop in true logit minus highest competing logit under each condition",
               "models": results, "arrays_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})


if __name__ == "__main__":
    main()
