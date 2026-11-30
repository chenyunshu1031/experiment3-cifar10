"""Selective horizontal-flip inference shared with the E52 benchmark."""

from typing import NamedTuple, Optional

import torch

from src.inference.prediction import prepare


class BatchPrediction(NamedTuple):
    logits: torch.Tensor
    flip_logits: Optional[torch.Tensor]
    mask: Optional[torch.Tensor]
    predicted: torch.Tensor


def gate_mask(probability, threshold):
    return 1 - probability.max(dim=1).values >= threshold


def fuse_flips(original, flipped, indices):
    if indices is None:
        return (original + flipped) / 2
    original[indices] = (original[indices] + flipped) / 2
    return original


@torch.inference_mode()
def infer_batch(bundle, images, policy, temperature, threshold, *, dtype=None, mark=None):
    """Run one original batch and at most one flipped subbatch."""
    model, size, mean, std, _ = bundle
    mark = mark or (lambda _: None)
    prepared = prepare(images, size, mean, std)
    mark(1)
    logits = model(prepared)
    mark(2)
    original = (logits.to(dtype=dtype) / temperature).softmax(1)
    uncertainty = 1 - original.max(dim=1).values if policy == 'cal_max' else None
    mark(3)
    mask = uncertainty >= threshold if uncertainty is not None else None
    indices = torch.where(mask)[0] if mask is not None else None
    mark(4)
    extra = None
    if policy == 'all_flip':
        extra = images.flip((-1,))
    elif indices is not None and indices.numel():
        extra = images[indices].flip((-1,))
    mark(5)
    flip_logits = None
    if extra is not None:
        flip_logits = model(prepare(extra, size, mean, std))
        flipped = (flip_logits.to(dtype=dtype) / temperature).softmax(1)
    mark(6)
    if flip_logits is not None:
        original = fuse_flips(original, flipped, indices)
    predicted = original.argmax(1)
    mark(7)
    return BatchPrediction(logits, flip_logits, mask, predicted)
