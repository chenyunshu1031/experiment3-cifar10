"""Batched CIFAR-10 cropping, flipping, erasing and normalization."""
import torch
from torch.nn import functional as F


def batch_images(images, indices, size, mean, std, train, strong, pixel_transform=None):
    x = images[indices].float().div_(255)
    n = len(x)
    if train:
        axis = torch.arange(32, device=x.device)
        offset = torch.randint(0, 9, (n, 2), device=x.device)
        flip = torch.rand(n, 1, device=x.device) < 0.5
        row = offset[:, 0, None] + axis
        col = offset[:, 1, None] + torch.where(flip, 31 - axis, axis)
        x = F.pad(x, (4, 4, 4, 4)).permute(0, 2, 3, 1)
        x = x[torch.arange(n, device=x.device)[:, None, None], row[:, :, None], col[:, None, :]]
        x = x.permute(0, 3, 1, 2)
        if strong:
            corner = torch.randint(0, 25, (n, 2), device=x.device)
            dr, dc = axis - corner[:, 0, None], axis - corner[:, 1, None]
            mask = ((dr >= 0) & (dr < 8))[:, :, None] & ((dc >= 0) & (dc < 8))[:, None, :]
            mask = mask & (torch.rand(n, 1, 1, device=x.device) < 0.25)
            x = torch.where(mask[:, None], mean, x)
    if pixel_transform is not None:
        pixels = x.mul(255).round_().to(torch.uint8)
        x = pixel_transform(pixels).float().div_(255)
    if size != 32:
        x = F.interpolate(x, (size, size), mode="bilinear", align_corners=False)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)
