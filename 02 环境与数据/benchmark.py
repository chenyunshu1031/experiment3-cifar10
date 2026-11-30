import argparse
import importlib.metadata
import json
import math
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

from prepare_data import ARCHIVE, DATA, read_verified_batches


def cnn(widths=(32, 64, 128)):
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


def run_case(name, images, labels, train_indices, val_indices, stats, device, steps, repeats, full_epoch):
    size = {"transfer96": 96, "transfer224": 224}.get(name, 32)
    batch = {96: 64, 224: 32}.get(size, 128)
    if size != 32:
        stats = {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
    mean = torch.tensor(stats["mean"], device=device).reshape(1, 3, 1, 1)
    std = torch.tensor(stats["std"], device=device).reshape(1, 3, 1, 1)
    cuda = device.type == "cuda"
    torch.manual_seed(42)
    model = build_model(name).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scaler = torch.amp.GradScaler(device.type, enabled=cuda)
    parameters = sum(x.numel() for x in model.parameters())

    def synchronize():
        if cuda:
            torch.cuda.synchronize(device)

    def run_batches(train, count):
        model.train(train)
        pool = train_indices if train else val_indices
        if train:
            idx = pool[torch.randperm(len(pool), device=device)[:count * batch]]
        else:
            idx = pool[:count * batch]
        # Include augmentation, model work, and on-device loss/accuracy logging.
        totals = torch.zeros(2, device=device)
        with torch.set_grad_enabled(train):
            for indices in idx.split(batch):
                x = batch_images(images, indices, size, mean, std, train, name == "se32")
                target = labels[indices]
                if train:
                    optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cuda):
                    logits = model(x)
                    loss = F.cross_entropy(logits, target)
                if train:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                totals[0] += loss.detach() * len(indices)
                totals[1] += (logits.detach().argmax(dim=1) == target).sum()
        return bool(totals.isfinite().all())

    run_batches(True, 8 if cuda else 2)
    run_batches(False, 3 if cuda else 1)
    synchronize()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    eval_steps = min(max(4, steps // 2), len(val_indices) // batch)
    if full_epoch:
        steps = math.ceil(len(train_indices) / batch)
        eval_steps = math.ceil(len(val_indices) / batch)
    samples = {"train_s_per_batch": [], "val_s_per_batch": []}
    for _ in range(repeats):
        for train, count, key in ((True, steps, "train_s_per_batch"),
                                  (False, eval_steps, "val_s_per_batch")):
            start = time.perf_counter()
            finite = run_batches(train, count)
            synchronize()
            samples[key].append((time.perf_counter() - start) / count)
            if not finite:
                raise ValueError(f"Nonfinite loss in {name}")
    train_s = statistics.median(samples["train_s_per_batch"])
    eval_s = statistics.median(samples["val_s_per_batch"])
    return {"case": name, "size": size, "batch": batch, "parameters": parameters,
            "train_steps_per_repeat": steps, "val_steps_per_repeat": eval_steps,
            **samples, "estimated_epoch_s": train_s * math.ceil(45000 / batch)
            + eval_s * math.ceil(4000 / batch),
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20 if cuda else None}


def main():
    parser = argparse.ArgumentParser(description="Time short train/validation loops on verified CIFAR-10.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--full-epoch", action="store_true", help="Time complete training and validation passes.")
    parser.add_argument("--cases", nargs="+", choices=("cnn32", "resnet32", "se32", "transfer96", "transfer224"),
                        default=("cnn32", "resnet32", "se32", "transfer96", "transfer224"))
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    if not (1 <= args.steps <= 300 and args.repeats >= 1):
        raise ValueError("Expected 1–300 steps and at least one repeat")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    split = json.loads((DATA / "cifar10_split_v1.json").read_text(encoding="utf-8"))
    audit = json.loads((DATA / "cifar10_audit_v1.json").read_text(encoding="utf-8"))
    images, labels = read_verified_batches(ARCHIVE)
    images = torch.from_numpy(images).to(device)
    labels = torch.from_numpy(labels).to(device)
    train_indices = torch.tensor(split["indices"]["train"], device=device)
    val_indices = torch.tensor(split["indices"]["val_select"], device=device)
    try:
        vision_version = importlib.metadata.version("torchvision")
    except importlib.metadata.PackageNotFoundError:
        vision_version = None
    output = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
              "torch": torch.__version__, "torchvision": vision_version, "cuda": torch.version.cuda,
              "cudnn": torch.backends.cudnn.version(), "split_sha256": audit["split_sha256"],
              "scope": "CIFAR-10 resident uint8 data; transformed batch, train or validation, metrics, synchronization. Excludes initial loading, checkpoint I/O and report generation.",
              "amp": device.type == "cuda", "full_epoch": args.full_epoch, "cases": []}
    for name in args.cases:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        result = run_case(name, images, labels, train_indices, val_indices, audit["training_rgb_statistics"],
                          device, args.steps, args.repeats, args.full_epoch)
        output["cases"].append(result)
        print(json.dumps(result), flush=True)
    suffix = "_full_epoch" if args.full_epoch else ""
    path = DATA.parent / f"benchmark_{args.device}{suffix}.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
