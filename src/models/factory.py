"""Build configured CIFAR-10 architectures without downloading pretrained weights."""
import torch
from torch import nn
from src.models.architectures import build_model, cnn


def model_for(cfg, device="cuda", transfer_weights=None):
    """Build the architecture represented by a frozen or new training config."""
    if cfg["model"] in ("efficient32", "efficient32_no_se"):
        from torchvision.models import efficientnet_b0
        from torchvision.ops.misc import SqueezeExcitation

        model = efficientnet_b0(weights=None, num_classes=10)
        # Match the CIFAR ResNet's first-convolution stride for the 32×32 comparison.
        model.features[0][0].stride = (1, 1)
        if cfg["model"] == "efficient32_no_se":
            for parent in model.modules():
                for name, child in parent.named_children():
                    if isinstance(child, SqueezeExcitation):
                        setattr(parent, name, nn.Identity())
        return model.to(device=device, memory_format=torch.channels_last)
    if cfg["model"] in ("eca32", "cbam32", "psafm32"):
        from src.models.attention_modules import add_stage_attention

        model = add_stage_attention(build_model("resnet32"), cfg["model"])
        return model.to(device=device, memory_format=torch.channels_last)
    if "transfer_family" in cfg:
        from src.models.transfer_families import build_family
        model = build_family(cfg["transfer_family"], cfg["input_size"], transfer_weights)
        return model.to(device=device, memory_format=torch.channels_last)
    model = cnn(cfg["cnn_widths"]) if "cnn_widths" in cfg else build_model(cfg["model"])
    if cfg["model"] == "cnn32":
        if cfg.get("disable_bn"):
            for index, layer in enumerate(model):
                if isinstance(layer, nn.BatchNorm2d):
                    model[index] = nn.Identity()
        if cfg.get("dropout"):
            model[-1] = nn.Sequential(nn.Dropout(cfg["dropout"]), model[-1])
    elif cfg.get("stem") == "pool32":
        model.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
    elif cfg.get("stem") == "imagenet32":
        model.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
        model.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
    if cfg.get("attention_reduction", 16) != 16:
        for stage, width in zip((model.layer1, model.layer2, model.layer3, model.layer4), (64, 128, 256, 512)):
            attention = stage[-1]
            hidden = width // cfg["attention_reduction"]
            attention.gate[1] = nn.Conv2d(width, hidden, 1)
            attention.gate[3] = nn.Conv2d(hidden, width, 1)
    return model.to(device=device, memory_format=torch.channels_last)
