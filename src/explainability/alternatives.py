"""Score-CAM and integrated gradients for the supplementary comparison."""
import torch
from torch.nn import functional as F
from src.inference.prediction import predict, prepare

IG_STEPS = 256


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
