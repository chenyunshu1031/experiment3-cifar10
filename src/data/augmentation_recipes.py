"""Independent augmentation policies for the E37 EfficientNet comparison."""
import torch
from torchvision.transforms import InterpolationMode, v2


MIXING_PROBABILITY = .5
MIXED = {"mixup": (v2.MixUp, .2), "cutmix": (v2.CutMix, .5)}
RAND_COUNT, RAND_MAGNITUDE = 2, 5


def recipe_details(name):
    if name in MIXED:
        _, alpha = MIXED[name]
        return {"alpha": alpha, "batch_probability": MIXING_PROBABILITY,
                "applied_at": "after_resize", "mixed_train_accuracy": "probability assigned to predicted class"}
    if name == "randaugment":
        return {"operations": RAND_COUNT, "magnitude": RAND_MAGNITUDE, "magnitude_bins": 31,
                "interpolation": "bilinear", "applied_at": "32x32 after crop and flip", "operation_draw": "per_batch"}
    raise ValueError(f"Unknown additional augmentation: {name}")


def build_recipe(name):
    if name in MIXED:
        method, alpha = MIXED[name]
        return None, method(alpha=alpha, num_classes=10)
    if name == "randaugment":
        return v2.RandAugment(num_ops=RAND_COUNT, magnitude=RAND_MAGNITUDE,
                              interpolation=InterpolationMode.BILINEAR, fill=0), None
    raise ValueError(f"Unknown additional augmentation: {name}")


def mix_batch(images, targets, mixer):
    if mixer is not None and torch.rand(()).item() < MIXING_PROBABILITY:
        images, targets = mixer(images, targets)
        images = images.contiguous(memory_format=torch.channels_last)
    return images, targets
