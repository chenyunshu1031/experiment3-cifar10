"""Custom CNN and ResNet stems used by the fixed-input experiments."""
from torch import nn


def cnn(widths=(32, 64, 128)):
    """Build a 10-class CNN with two convolutions per pooling stage."""
    layers = []
    channels = 3
    for width in widths:
        for _ in range(2):
            layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU(inplace=True)])
            channels = width
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, 10))


class SqueezeExcitation(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width // 16, 1),
                                  nn.ReLU(), nn.Conv2d(width // 16, width, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.gate(x)


def build_model(name):
    if name == "cnn32":
        return cnn()
    from torchvision.models import resnet18

    model = resnet18(weights=None, num_classes=10)
    if name in ("resnet32", "se32"):
        model.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        model.maxpool = nn.Identity()
    if name == "se32":
        for stage, width in zip(("layer1", "layer2", "layer3", "layer4"), (64, 128, 256, 512)):
            setattr(model, stage, nn.Sequential(getattr(model, stage), SqueezeExcitation(width)))
    return model
