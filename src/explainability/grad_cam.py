"""Class-specific Grad-CAM and true-versus-best-alternative margins."""
import torch
from torch.nn import functional as F
from src.inference.prediction import prepare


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
    """Return normalized true-class heatmaps, clean logits and activation size."""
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
