"""Attention alternatives for the four CIFAR ResNet stage outputs."""
import math

import torch
from torch import nn


class EfficientChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        kernel_size = int((math.log2(channels) + 1) / 2) | 1
        self.channel_filter = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, features):
        descriptor = features.mean(dim=(2, 3)).unsqueeze(1)
        weights = self.channel_filter(descriptor).sigmoid().squeeze(1)
        return features * weights[:, :, None, None]


class ChannelSpatialAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel_filter = nn.Sequential(
            nn.Conv2d(channels, channels // 16, 1), nn.ReLU(), nn.Conv2d(channels // 16, channels, 1),
        )
        self.spatial_filter = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, features):
        average = features.mean(dim=(2, 3), keepdim=True)
        maximum = features.amax(dim=(2, 3), keepdim=True)
        channel_weight = (self.channel_filter(average) + self.channel_filter(maximum)).sigmoid()
        features = features * channel_weight
        space = torch.cat((features.mean(dim=1, keepdim=True), features.amax(dim=1, keepdim=True)), dim=1)
        return features * self.spatial_filter(space).sigmoid()


class ParameterFreeSpatialAttentionFusion(nn.Module):
    """Liu et al., PLOS One 2026, Eqs. 1–8. The reported pointwise pools are 1×1."""

    def forward(self, features):
        # Both 1×1 pools preserve their input. Each second-round branch is 2× the input.
        stats = features.float() if features.dtype in (torch.float16, torch.bfloat16) else features
        fused = stats * 4
        squared = (fused - fused.mean(dim=(2, 3), keepdim=True)).square()
        positions = fused.shape[2] * fused.shape[3]
        variance = squared.sum(dim=(2, 3), keepdim=True) / max(positions - 1, 1)
        gate = (squared / (4 * (variance + 1e-4)) + .5).tanh()
        return (fused * gate).to(features.dtype)


def add_stage_attention(model, variant):
    modules = {"eca32": EfficientChannelAttention, "cbam32": ChannelSpatialAttention}
    for stage, width in zip(("layer1", "layer2", "layer3", "layer4"), (64, 128, 256, 512)):
        module = ParameterFreeSpatialAttentionFusion() if variant == "psafm32" else modules[variant](width)
        setattr(model, stage, nn.Sequential(getattr(model, stage), module))
    return model
