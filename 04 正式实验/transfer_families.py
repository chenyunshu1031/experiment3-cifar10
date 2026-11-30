"""ImageNet backbones for the controlled E31 transfer comparison."""
from pathlib import Path
import hashlib

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import efficientnet_b0, mobilenet_v3_large, resnet18, vgg11_bn
from torchvision.models.vision_transformer import VisionTransformer


WEIGHT_DIR = Path(__file__).resolve().parent.parent / "03 初期对比" / "weights"
WEIGHT_FILES = {
    "resnet18": "resnet18-f37072fd.pth",
    "vgg11_bn": "vgg11_bn-6002323d.pth",
    "mobilenet_v3_large": "mobilenet_v3_large-8738ca79.pth",
    "deit_tiny": "deit_tiny_patch16_224-a1311bcf.pth",
    "efficientnet_b0": "efficientnet_b0_rwightman-7f5810bc.pth",
}


def verified_weight(family):
    name = WEIGHT_FILES[family]
    prefix = Path(name).stem.rsplit("-", 1)[1]
    for filename in (name, f"{name}.download"):
        path = WEIGHT_DIR / filename
        if path.is_file():
            hasher = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
            if digest.startswith(prefix):
                return path, digest
    raise FileNotFoundError(f"Verified ImageNet checkpoint not available: {name}")


class TransferClassifier(nn.Module):
    def __init__(self, backbone, channels):
        super().__init__()
        self.backbone = backbone
        self.fc = nn.Linear(channels, 10)

    def forward(self, images):
        return self.fc(self.backbone(images))


def deit_weights(source, layers, grid):
    """Translate the original DeiT checkpoint to torchvision ViT keys."""
    pos = source["pos_embed"]
    patches = pos[:, 1:].reshape(1, 14, 14, 192).permute(0, 3, 1, 2)
    patches = F.interpolate(patches, size=(grid, grid), mode="bicubic", align_corners=False)
    result = {
        "class_token": source["cls_token"],
        "conv_proj.weight": source["patch_embed.proj.weight"],
        "conv_proj.bias": source["patch_embed.proj.bias"],
        "encoder.pos_embedding": torch.cat((pos[:, :1], patches.flatten(2).transpose(1, 2)), dim=1),
        "encoder.ln.weight": source["norm.weight"],
        "encoder.ln.bias": source["norm.bias"],
        "heads.head.weight": source["head.weight"],
        "heads.head.bias": source["head.bias"],
    }
    layers_map = {
        "ln_1.weight": "norm1.weight", "ln_1.bias": "norm1.bias",
        "self_attention.in_proj_weight": "attn.qkv.weight", "self_attention.in_proj_bias": "attn.qkv.bias",
        "self_attention.out_proj.weight": "attn.proj.weight", "self_attention.out_proj.bias": "attn.proj.bias",
        "ln_2.weight": "norm2.weight", "ln_2.bias": "norm2.bias",
        "mlp.0.weight": "mlp.fc1.weight", "mlp.0.bias": "mlp.fc1.bias",
        "mlp.3.weight": "mlp.fc2.weight", "mlp.3.bias": "mlp.fc2.bias",
    }
    for layer in range(layers):
        for target, key in layers_map.items():
            result[f"encoder.layers.encoder_layer_{layer}.{target}"] = source[f"blocks.{layer}.{key}"]
    return result


def build_family(family, size, weights=None):
    if family == "deit_tiny":
        model = VisionTransformer(image_size=size, patch_size=16, num_layers=12, num_heads=3,
                                  hidden_dim=192, mlp_dim=768)
        if weights is not None:
            model.load_state_dict(deit_weights(weights["model"], 12, size // 16), strict=True)
        model.heads = nn.Identity()
        return TransferClassifier(model, 192)
    constructor = {"resnet18": resnet18, "vgg11_bn": vgg11_bn, "mobilenet_v3_large": mobilenet_v3_large,
                   "efficientnet_b0": efficientnet_b0}[family]
    if family == "vgg11_bn":
        model = constructor(init_weights=False)
    else:
        model = constructor()
    if weights is not None:
        model.load_state_dict(weights, strict=True)
    if family == "resnet18":
        channels = model.fc.in_features
        model.fc = nn.Identity()
    elif family == "vgg11_bn":
        channels = 512
        model.avgpool = nn.AdaptiveAvgPool2d(1)
        model.classifier = nn.Identity()
    else:
        channels = model.classifier[-1].in_features
        model.classifier[-1] = nn.Identity()
    return TransferClassifier(model, channels)
