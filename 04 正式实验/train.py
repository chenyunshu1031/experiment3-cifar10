import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
ENV_ROOT = ROOT.parent / "02 环境与数据"
sys.path.insert(0, str(ENV_ROOT))
from benchmark import batch_images, build_model, cnn
from prepare_data import ARCHIVE, DATA, file_digest, read_verified_batches


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_torch(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    if path.name == "last.pt" and path.is_file():
        previous_link = path.with_name("last.previous.tmp")
        previous_link.unlink(missing_ok=True)
        try:
            os.link(path, previous_link)
        except OSError:
            with path.open("rb") as source, previous_link.open("wb") as backup:
                shutil.copyfileobj(source, backup, length=4 * 1024 * 1024)
                backup.flush()
                os.fsync(backup.fileno())
        previous_link.replace(path.with_name("last.previous.pt"))
    tmp.replace(path)


def load_resume_checkpoint(folder):
    latest = folder / "last.pt"
    previous = folder / "last.previous.pt"
    failures = []
    for path in (latest, previous):
        if not path.is_file():
            continue
        try:
            with ZipFile(path) as archive:
                damaged = archive.testzip()
                if damaged is not None:
                    raise BadZipFile(f"Corrupt archive member: {damaged}")
            state = torch.load(path, map_location="cpu", weights_only=True)
        except (BadZipFile, RuntimeError, OSError, EOFError) as exc:
            failures.append(f"{path.name}: {exc}")
            continue
        if path == previous and latest.is_file():
            archived = folder / f"last.corrupt.{time.time_ns()}.pt"
            latest.replace(archived)
            print(f"Latest checkpoint damaged; recovered {previous.name}", flush=True)
        return state
    raise ValueError(f"No usable training checkpoint in {folder}: {'; '.join(failures)}")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class CifarData:
    def __init__(self, device, data_dir=DATA):
        split_path = data_dir / "cifar10_split_v1.json"
        audit = load_json(data_dir / "cifar10_audit_v1.json")
        self.split_sha256 = file_digest(split_path, "sha256")
        if self.split_sha256 != audit["split_sha256"]:
            raise ValueError("Split fingerprint differs from the frozen data audit")
        split = load_json(split_path)
        images, labels = read_verified_batches(ARCHIVE)
        self.images = torch.from_numpy(images).to(device)
        self.labels = torch.from_numpy(labels).to(device)
        self.train = torch.tensor(split["indices"]["train"], device=device)
        self.val = torch.tensor(split["indices"]["val_select"], device=device)
        self.stats = audit["training_rgb_statistics"]
        self.mean = torch.tensor(self.stats["mean"], device=device)[None, :, None, None]
        self.std = torch.tensor(self.stats["std"], device=device)[None, :, None, None]
        self.classes = split["classes"]


def classification_loss(logits, target, cfg, training):
    if training and "focal_gamma" in cfg:
        cross_entropy = F.cross_entropy(logits, target, reduction="none")
        incorrect_probability = -torch.expm1(-cross_entropy)
        return (incorrect_probability.pow(cfg["focal_gamma"]) * cross_entropy).mean()
    return F.cross_entropy(logits, target, label_smoothing=cfg.get("label_smoothing", 0.0) if training else 0.0)


def distillation_loss(student_logits, teacher_logits, temperature):
    return temperature**2 * F.kl_div(
        (student_logits.float() / temperature).log_softmax(1),
        (teacher_logits.float() / temperature).softmax(1),
        reduction="batchmean",
    )


def process(model, data, indices, cfg, optimizer=None, scaler=None, predict=False, ema=None, recipe=None, teacher=None):
    training = optimizer is not None
    pixel_transform, mixer = recipe if training and recipe is not None else (None, None)
    if mixer is not None:
        from augmentation_recipes import mix_batch
    model.train(training)
    if training and cfg.get("backbone_frozen", False):
        model.eval()
        model.fc.train()
    totals = torch.zeros(2, dtype=torch.float64, device=indices.device)
    outputs = []
    with torch.set_grad_enabled(training):
        for batch in indices.split(cfg["batch_size"]):
            x = prepare_batch(data, batch, cfg, training, pixel_transform)
            target = data.labels[batch]
            if mixer is not None:
                x, target = mix_batch(x, target, mixer)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
                loss = classification_loss(logits, target, cfg, training)
                if training and cfg.get("two_view_training"):
                    flipped_logits = model(x.flip((-1,)))
                    loss = (loss + classification_loss(flipped_logits, target, cfg, True)) / 2
                    if "flip_consistency_weight" in cfg:
                        original = logits.float().log_softmax(1)
                        flipped = flipped_logits.float().log_softmax(1)
                        consistency = (
                            F.kl_div(original, flipped.detach(), reduction="batchmean", log_target=True)
                            + F.kl_div(flipped, original.detach(), reduction="batchmean", log_target=True)
                        ) / 2
                        loss = loss + cfg["flip_consistency_weight"] * consistency
                if training and teacher is not None:
                    teacher_model, size, mean, std = teacher
                    temperature = cfg["distillation"]["temperature"]
                    with torch.no_grad():
                        pixels = x * data.std + data.mean
                        pixels = F.interpolate(pixels, (size, size), mode="bilinear", align_corners=False)
                        teacher_input = ((pixels - mean) / std).contiguous(memory_format=torch.channels_last)
                        teacher_logits = teacher_model(teacher_input).float()
                    match = distillation_loss(logits, teacher_logits, temperature)
                    weight = cfg["distillation"]["weight"]
                    loss = (1 - weight) * loss + weight * match
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if ema is not None:
                    ema.update_parameters(model)
            totals[0] += loss.detach() * len(batch)
            prediction = logits.detach().argmax(1)
            if target.ndim == 2:
                totals[1] += target.gather(1, prediction[:, None]).sum()
            else:
                totals[1] += prediction.eq(target).sum()
            if predict:
                outputs.append(logits.detach().float())
    loss_sum, correct = totals.tolist()
    if not math.isfinite(loss_sum):
        raise ValueError("Nonfinite loss")
    metrics = {"loss": loss_sum / len(indices), "accuracy": correct / len(indices),
               "n": len(indices), "n_correct": correct if mixer is not None else int(correct)}
    return metrics, torch.cat(outputs).cpu().numpy() if predict else None


def write_history(folder, history):
    fields = ["epoch", "learning_rate", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
              "train_n", "val_n", "seconds"]
    if history and "backbone_learning_rate" in history[-1]:
        fields.extend(("backbone_learning_rate", "backbone_frozen"))
    if history and "ema_val_loss" in history[-1]:
        fields.extend(("ema_val_loss", "ema_val_accuracy", "ema_eval_seconds"))
    tmp = folder / "metrics_csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(history)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(folder / "metrics.csv")


def epoch_lr(cfg, epoch):
    if epoch <= cfg["warmup_epochs"]:
        return cfg["lr"] * epoch / cfg["warmup_epochs"]
    if cfg["scheduler"] == "warmup_fixed":
        return cfg["lr"]
    progress = (epoch - cfg["warmup_epochs"]) / (cfg["epochs"] - cfg["warmup_epochs"])
    return cfg["lr"] * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def model_for(cfg, device="cuda", transfer_weights=None):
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
        from attention_modules import add_stage_attention

        model = add_stage_attention(build_model("resnet32"), cfg["model"])
        return model.to(device=device, memory_format=torch.channels_last)
    if "transfer_family" in cfg:
        from transfer_families import build_family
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


def prepare_batch(data, batch, cfg, training, pixel_transform=None):
    size = cfg.get("input_size", 32)
    aug = cfg["augment"] if training else "none"
    if aug in ("none", "basic", "erase", "cutmix", "mixup", "randaugment"):
        return batch_images(data.images, batch, size, data.mean, data.std, aug != "none", aug == "erase",
                            pixel_transform=pixel_transform)
    x = data.images[batch].float().div_(255)
    n = len(batch)
    axis = torch.arange(32, device=x.device)
    if aug in ("crop", "erase50"):
        offsets = torch.randint(0, 9, (n, 2), device=x.device)
        row = offsets[:, 0, None] + axis
        col = offsets[:, 1, None] + axis
        if aug == "erase50":
            flip = torch.rand(n, 1, device=x.device) < 0.5
            col = offsets[:, 1, None] + torch.where(flip, 31 - axis, axis)
        image = F.pad(x, (4, 4, 4, 4)).permute(0, 2, 3, 1)
        x = image[torch.arange(n, device=x.device)[:, None, None], row[:, :, None], col[:, None, :]].permute(0, 3, 1, 2)
    if aug == "flip":
        flip = torch.rand(n, 1, 1, 1, device=x.device) < 0.5
        x = torch.where(flip, x.flip((-1,)), x)
    if aug == "erase50":
        corner = torch.randint(0, 25, (n, 2), device=x.device)
        dr, dc = axis - corner[:, 0, None], axis - corner[:, 1, None]
        mask = ((dr >= 0) & (dr < 8))[:, :, None] & ((dc >= 0) & (dc < 8))[:, None, :]
        mask &= torch.rand(n, 1, 1, device=x.device) < 0.5
        x = torch.where(mask[:, None], data.mean, x)
    if size != 32:
        x = F.interpolate(x, (size, size), mode="bilinear", align_corners=False)
    return ((x - data.mean) / data.std).contiguous(memory_format=torch.channels_last)


WEIGHTS = ROOT.parent / "03 初期对比" / "weights" / "resnet18-f37072fd.pth"
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def load_backbone(model):
    if file_digest(WEIGHTS, "sha256") != WEIGHTS_SHA256:
        raise ValueError("Pretrained weights do not match their recorded SHA-256")
    weights = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    del weights["fc.weight"]
    del weights["fc.bias"]
    missing, extra = model.load_state_dict(weights, strict=False)
    if set(missing) != {"fc.weight", "fc.bias"} or extra:
        raise ValueError("Unexpected pretrained backbone keys")


def set_transfer_schedule(model, optimizer, cfg, epoch):
    frozen = epoch <= cfg["freeze_epochs"]
    for parameter in optimizer.param_groups[0]["params"]:
        parameter.requires_grad_(not frozen)
    if frozen:
        optimizer.param_groups[0]["lr"] = 0.0
        optimizer.param_groups[1]["lr"] = cfg["lr"]
    elif cfg["scheduler"] == "transfer_cosine":
        step = epoch - cfg["freeze_epochs"] - 1
        steps = max(1, cfg["epochs"] - cfg["freeze_epochs"] - 1)
        factor = 0.1 + 0.9 * (1 + math.cos(math.pi * step / steps)) / 2
        optimizer.param_groups[0]["lr"] = cfg["backbone_lr"] * factor
        optimizer.param_groups[1]["lr"] = cfg["lr"] * factor
    elif epoch == cfg["freeze_epochs"] + 1:
        optimizer.param_groups[0]["lr"] = cfg["backbone_lr"]
        optimizer.param_groups[1]["lr"] = cfg["lr"]
    return frozen


def export_ema(folder, best, data, cfg):
    path = folder / "ema_best.pt"
    atomic_torch(path, {"epoch": best["epoch"], "model": best["model"], "config": cfg})
    model = model_for(cfg)
    reloaded = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(reloaded["model"])
    with torch.inference_mode():
        val, logits = process(model, data, data.val, cfg, predict=True)
    if val["accuracy"] != best["accuracy"] or not math.isclose(val["loss"], best["loss"], abs_tol=1e-6):
        raise ValueError("Reloaded EMA weights differ from the chosen validation metrics")
    np.savez_compressed(folder / "ema_val_predictions.npz", indices=data.val.cpu().numpy(),
                        labels=data.labels[data.val].cpu().numpy(), logits=logits)
    return {"epoch": best["epoch"], "val": val, "sha256": file_digest(path, "sha256")}


def export_best(folder, state, data, cfg):
    best = state["best"]
    # Evaluate on val_select again after serializing and reloading the selected weights.
    best_path = folder / "best.pt"
    atomic_torch(best_path, {"epoch": best["epoch"], "model": best["model"], "config": cfg})
    model = model_for(cfg)
    loaded = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(loaded["model"])
    with torch.inference_mode():
        val, logits = process(model, data, data.val, cfg, predict=True)
    if val["accuracy"] != best["accuracy"] or not math.isclose(val["loss"], best["loss"], abs_tol=1e-6):
        raise ValueError("Reloaded checkpoint does not match its recorded validation metrics")
    np.savez_compressed(folder / "val_predictions.npz", indices=data.val.cpu().numpy(),
                        labels=data.labels[data.val].cpu().numpy(), logits=logits)
    summary = {"scope": "formal training and val_select evaluation", "config": cfg,
               "epochs_completed": len(state["history"]), "best_epoch": best["epoch"],
               "best_val": val, "last_epoch": state["history"][-1],
               "elapsed_train_val_seconds": sum(r["seconds"] for r in state["history"]),
               "peak_allocated_mib": state["peak_allocated_mib"],
               "parameter_count": sum(p.numel() for p in model.parameters()),
               "best_sha256": file_digest(best_path, "sha256"), "reload_verified": True}
    if cfg["model"] == "transfer96":
        checkpoints = summary["transfer_checkpoints"] = {}
        if cfg["freeze_epochs"]:
            head_path = folder / "frozen_head_best.pt"
            head = torch.load(head_path, map_location="cpu", weights_only=True)
            model.load_state_dict(head["model"])
            with torch.inference_mode():
                head_val, _ = process(model, data, data.val, cfg)
            frozen_row = state["history"][head["epoch"] - 1]
            if head_val["accuracy"] != frozen_row["val_accuracy"] or not math.isclose(head_val["loss"], frozen_row["val_loss"], abs_tol=1e-6):
                raise ValueError("Frozen-head weight reload did not reproduce validation performance")
            checkpoints["frozen_head"] = {"file": head_path.name, "sha256": file_digest(head_path, "sha256"),
                                          "epoch": head["epoch"], "val": head_val}
        if state.get("best_unfrozen") is not None:
            unfrozen = state["best_unfrozen"]
            unfrozen_path = folder / "unfrozen_best.pt"
            atomic_torch(unfrozen_path, {"epoch": unfrozen["epoch"], "model": unfrozen["model"], "config": cfg})
            stored = torch.load(unfrozen_path, map_location="cpu", weights_only=True)
            model.load_state_dict(stored["model"])
            with torch.inference_mode():
                unfrozen_val, _ = process(model, data, data.val, cfg)
            if unfrozen_val["accuracy"] != unfrozen["accuracy"] or not math.isclose(unfrozen_val["loss"], unfrozen["loss"], abs_tol=1e-6):
                raise ValueError("Unfrozen weight reload did not reproduce validation performance")
            checkpoints["unfrozen"] = {"file": unfrozen_path.name, "sha256": file_digest(unfrozen_path, "sha256"),
                                       "epoch": stored["epoch"], "val": unfrozen_val}
    if state.get("best_ema") is not None:
        del model
        summary["ema_checkpoint"] = export_ema(folder, state["best_ema"], data, cfg)
    atomic_json(folder / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in ("best_epoch", "best_val", "elapsed_train_val_seconds",
                                                    "peak_allocated_mib", "parameter_count")}), flush=True)


def claim_run_folder(folder, resume):
    if resume:
        if not any((folder / name).is_file() for name in ("last.pt", "last.previous.pt")):
            raise ValueError(f"Unable to resume without a training checkpoint: {folder}")
        return
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError(f"Output directory is occupied; choose a new --run-dir: {folder}")
    # Reserve even an existing empty directory before any training artifacts are written.
    with (folder / ".training-run").open("x", encoding="utf-8"):
        pass


def train(args):
    folder = args.run_dir or ROOT.parent / "reproduction_runs" / f"E01_{args.model}_seed{args.seed}"
    claim_run_folder(folder, args.resume)
    device = "cuda"
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data = CifarData(device, args.split_dir or DATA)
    cfg = {"seed": args.seed, "model": args.model, "epochs": args.epochs, "batch_size": args.batch_size,
           "lr": args.lr, "warmup_epochs": 5, "optimizer": "SGD", "momentum": 0.9, "weight_decay": args.weight_decay,
           "augment": args.augment, "loss": "cross_entropy", "scheduler": args.scheduler, "precision": "fp16_amp",
           "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
           "split_sha256": data.split_sha256, "normalization": data.stats}
    if args.disable_bn:
        cfg["disable_bn"] = True
    if args.cnn_widths:
        cfg["cnn_widths"] = args.cnn_widths
    if args.dropout:
        cfg["dropout"] = args.dropout
    if args.label_smoothing:
        cfg["label_smoothing"] = args.label_smoothing
        cfg["loss"] = "label_smoothed_cross_entropy"
    if args.focal_gamma is not None:
        cfg["focal_gamma"] = args.focal_gamma
        cfg["loss"] = "focal_loss"
    if args.stem != "cifar":
        cfg["stem"] = args.stem
    if args.attention_reduction != 16:
        cfg["attention_reduction"] = args.attention_reduction
    transfer = args.model == "transfer96"
    if transfer:
        data.stats = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
        data.mean = torch.tensor(data.stats["mean"], device=device)[None, :, None, None]
        data.std = torch.tensor(data.stats["std"], device=device)[None, :, None, None]
        cfg.update(input_size=args.transfer_input_size, scheduler=args.transfer_schedule,
                   normalization=data.stats, freeze_epochs=args.freeze_epochs,
                   backbone_lr=args.backbone_lr, pretrained=args.pretrained,
                   weight_sha256=WEIGHTS_SHA256 if args.pretrained else None)
    family_weight = None
    if args.transfer_family:
        from transfer_families import verified_weight
        digest = None
        if args.pretrained:
            family_weight, digest = verified_weight(args.transfer_family)
        cfg.update(transfer_family=args.transfer_family, weight_sha256=digest, optimizer=args.family_optimizer)
    if args.two_view_training:
        cfg["two_view_training"] = True
    if args.flip_consistency_weight is not None:
        cfg["flip_consistency_weight"] = args.flip_consistency_weight
    if args.ema_decay is not None:
        cfg["ema_decay"] = args.ema_decay
    if cfg["scheduler"] == "transfer_plateau":
        cfg["plateau"] = {"factor": 0.5, "patience": 1, "threshold": 0.001}
    recipe = None
    if args.augment in ("mixup", "cutmix", "randaugment"):
        from augmentation_recipes import build_recipe, recipe_details

        cfg["augmentation_detail"] = recipe_details(args.augment)
        recipe = build_recipe(args.augment)
    last_path = folder / "last.pt"
    weights = torch.load(family_weight, map_location="cpu", weights_only=True) if family_weight and not args.resume else None
    model = model_for(cfg, transfer_weights=weights)
    del weights
    if transfer and args.pretrained and not args.resume and family_weight is None:
        load_backbone(model)
    teacher = None
    if args.distill_teacher:
        teacher_folder = ROOT / "results" / args.distill_teacher
        teacher_path = teacher_folder / "best.pt"
        digest = file_digest(teacher_path, "sha256")
        teacher_summary = load_json(teacher_folder / "summary.json")
        if digest != teacher_summary["best_sha256"]:
            raise ValueError("Distillation teacher fingerprint mismatch")
        checkpoint = torch.load(teacher_path, map_location="cpu", weights_only=True)
        teacher_config = checkpoint["config"]
        if teacher_config["split_sha256"] != data.split_sha256 or teacher_config.get("input_size") != 96:
            raise ValueError("Distillation requires a 96-pixel teacher on the same training split")
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            frozen_teacher = model_for(teacher_config).eval().requires_grad_(False)
        frozen_teacher.load_state_dict(checkpoint["model"])
        normalization = teacher_config["normalization"]
        teacher = (frozen_teacher, teacher_config["input_size"],
                   torch.tensor(normalization["mean"], device=device)[None, :, None, None],
                   torch.tensor(normalization["std"], device=device)[None, :, None, None])
        cfg["distillation"] = {"teacher": args.distill_teacher, "teacher_sha256": digest,
                               "temperature": args.distill_temperature, "weight": args.distill_weight}
    parameters = model.parameters()
    if transfer:
        parameters = [{"params": [p for name, p in model.named_parameters() if not name.startswith("fc.")]},
                      {"params": model.fc.parameters()}]
    if cfg["optimizer"] == "AdamW":
        optimizer = torch.optim.AdamW(parameters, lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
    else:
        optimizer = torch.optim.SGD(parameters, lr=cfg["lr"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
    plateau = None
    if "plateau" in cfg:
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, threshold_mode="abs", min_lr=[cfg["backbone_lr"] / 10, cfg["lr"] / 10],
            **cfg["plateau"],
        )
    ema = None
    if "ema_decay" in cfg:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg["ema_decay"]), use_buffers=True)
    scaler = torch.amp.GradScaler(device)
    order_rng = torch.Generator(device=device).manual_seed(args.seed)
    history = []
    best = None
    best_unfrozen = None
    best_ema = None
    peak = 0.0
    if args.resume:
        state = load_resume_checkpoint(folder)
        if state["config"] != cfg:
            raise ValueError("Run configuration differs from the checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        order_rng.set_state(state["order_rng"])
        history, best, peak = state["history"], state["best"], state["peak_allocated_mib"]
        best_unfrozen = state.get("best_unfrozen")
        if ema is not None:
            ema.load_state_dict(state["ema"])
            best_ema = state.get("best_ema")
        if plateau is not None:
            plateau.load_state_dict(state["plateau"])
        print(f"Resuming after epoch {len(history)} with best epoch {best['epoch']}", flush=True)
    atomic_json(folder / "config.json", cfg)
    torch.cuda.reset_peak_memory_stats()
    target = args.stop_after or args.epochs
    if target < len(history):
        raise ValueError("Requested stop epoch precedes the checkpoint")
    for epoch in range(len(history) + 1, target + 1):
        start = time.perf_counter()
        lr = epoch_lr(cfg, epoch)
        train_cfg = cfg
        if transfer:
            frozen = set_transfer_schedule(model, optimizer, cfg, epoch)
            lr = optimizer.param_groups[1]["lr"]
            train_cfg = dict(cfg, backbone_frozen=frozen)
        else:
            optimizer.param_groups[0]["lr"] = lr
        indices = data.train[torch.randperm(len(data.train), device=device, generator=order_rng)]
        active_ema = ema if ema is not None and not frozen else None
        training, _ = process(model, data, indices, train_cfg, optimizer, scaler, ema=active_ema, recipe=recipe,
                              teacher=teacher)
        with torch.inference_mode():
            validation, _ = process(model, data, data.val, cfg)
        row = {"epoch": epoch, "learning_rate": lr, "train_loss": training["loss"],
               "train_accuracy": training["accuracy"], "val_loss": validation["loss"],
               "val_accuracy": validation["accuracy"], "train_n": training["n"], "val_n": validation["n"],
               "seconds": time.perf_counter() - start}
        if transfer:
            row.update(backbone_learning_rate=optimizer.param_groups[0]["lr"], backbone_frozen=int(frozen))
        if ema is not None:
            row.update(ema_val_loss="", ema_val_accuracy="", ema_eval_seconds="")
            if active_ema is not None:
                ema_start = time.perf_counter()
                with torch.inference_mode():
                    ema_val, _ = process(ema.module, data, data.val, cfg)
                row.update(ema_val_loss=ema_val["loss"], ema_val_accuracy=ema_val["accuracy"],
                           ema_eval_seconds=time.perf_counter() - ema_start)
                if best_ema is None or (ema_val["accuracy"], -ema_val["loss"]) > (best_ema["accuracy"], -best_ema["loss"]):
                    best_ema = {"epoch": epoch, "accuracy": ema_val["accuracy"], "loss": ema_val["loss"],
                                "model": {name: p.detach().to(device="cpu", copy=True)
                                          for name, p in ema.module.state_dict().items()}}
        if plateau is not None and not frozen:
            plateau.step(validation["loss"])
        history.append(row)
        score = row["val_accuracy"], -row["val_loss"]
        improves = best is None or score > (best["accuracy"], -best["loss"])
        improves_unfrozen = transfer and not frozen and (best_unfrozen is None or
                            score > (best_unfrozen["accuracy"], -best_unfrozen["loss"]))
        if improves or improves_unfrozen:
            snapshot = {"epoch": epoch, "accuracy": row["val_accuracy"], "loss": row["val_loss"],
                        "model": {name: p.detach().to(device="cpu", copy=True) for name, p in model.state_dict().items()}}
            if improves:
                best = snapshot
            if improves_unfrozen:
                best_unfrozen = snapshot
        peak = max(peak, torch.cuda.max_memory_allocated() / (1024 * 1024))
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                 "best": best, "best_unfrozen": best_unfrozen, "config": cfg, "history": history, "peak_allocated_mib": peak,
                 "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                 "order_rng": order_rng.get_state()}
        if ema is not None:
            state.update(ema=ema.state_dict(), best_ema=best_ema)
        if plateau is not None:
            state["plateau"] = plateau.state_dict()
        if transfer and epoch == cfg["freeze_epochs"]:
            atomic_torch(folder / "frozen_head_best.pt", {"epoch": best["epoch"], "model": best["model"], "config": cfg})
        atomic_torch(last_path, state)
        write_history(folder, history)
        if epoch <= 2 or epoch % 5 == 0 or epoch == target:
            print(f"epoch={epoch:02d} lr={lr:.5f} train={row['train_accuracy']:.4f} "
                  f"val={row['val_accuracy']:.4f} best={best['accuracy']:.4f} {row['seconds']:.1f}s", flush=True)
    if len(history) == cfg["epochs"]:
        write_history(folder, history)
        export_best(folder, state, data, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a formal CIFAR-10 baseline using the frozen split.")
    parser.add_argument("--model", choices=("cnn32", "resnet32", "se32", "transfer96", "efficient32",
                                           "efficient32_no_se", "eca32", "cbam32", "psafm32"), default="cnn32")
    parser.add_argument("--augment", choices=("none", "crop", "flip", "basic", "erase", "erase50", "mixup",
                                             "cutmix", "randaugment"), default="basic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--scheduler", choices=("warmup_cosine", "warmup_fixed"), default="warmup_cosine")
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--cnn-widths", type=int, nargs="+", metavar="CHANNELS",
                        help="Channels for each successive two-convolution stage of a custom CNN")
    parser.add_argument("--disable-bn", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--focal-gamma", type=float, help="Use multiclass focal loss with hard labels during training")
    parser.add_argument("--stem", choices=("cifar", "pool32", "imagenet32"), default="cifar")
    parser.add_argument("--attention-reduction", type=int, choices=(8, 16), default=16)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--transfer-input-size", type=int, choices=(32, 96), default=96)
    parser.add_argument("--transfer-family", choices=("resnet18", "vgg11_bn", "mobilenet_v3_large",
                                                    "deit_tiny", "efficientnet_b0"))
    parser.add_argument("--family-optimizer", choices=("AdamW", "SGD"), default="AdamW")
    parser.add_argument("--transfer-schedule", choices=("transfer_cosine", "transfer_plateau"), default="transfer_cosine")
    parser.add_argument("--ema-decay", type=float)
    parser.add_argument("--freeze-epochs", type=int, default=0)
    parser.add_argument("--backbone-lr", type=float, default=0.001)
    parser.add_argument("--two-view-training", action="store_true")
    parser.add_argument("--flip-consistency-weight", type=float)
    parser.add_argument("--distill-teacher", metavar="RUN")
    parser.add_argument("--distill-temperature", type=float, default=4.0)
    parser.add_argument("--distill-weight", type=float, default=0.5)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--split-dir", type=Path, help="Directory with verified split and audit JSON files")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    if options.split_dir is not None and options.run_dir is None:
        parser.error("An alternate split requires a separate --run-dir")
    if options.epochs <= 5 or options.batch_size < 1 or options.lr <= 0:
        parser.error("Use at least six epochs, a positive batch size and a positive learning rate")
    if options.stop_after is not None and not 1 <= options.stop_after <= options.epochs:
        parser.error("Stop epoch must be between one and the scheduled epoch count")
    if options.weight_decay < 0 or not (0 <= options.dropout < 1 and 0 <= options.label_smoothing < 1):
        parser.error("Invalid regularization")
    if options.focal_gamma is not None and (not math.isfinite(options.focal_gamma) or options.focal_gamma < 0
                                            or options.label_smoothing or options.augment in ("mixup", "cutmix")):
        parser.error("Focal gamma must be finite and nonnegative, and requires unsmoothed hard labels")
    if options.model != "cnn32" and (options.disable_bn or options.dropout):
        parser.error("BN and Dropout controls apply to the custom CNN")
    if options.cnn_widths and (options.model != "cnn32" or len(options.cnn_widths) > 5
                               or min(options.cnn_widths) < 1 or options.run_dir is None):
        parser.error("Custom CNN widths require 1–5 positive stage widths and a separate --run-dir")
    if options.stem != "cifar" and options.model != "resnet32":
        parser.error("Alternate stems require the 32-pixel ResNet")
    if options.attention_reduction != 16 and options.model != "se32":
        parser.error("Attention bottleneck size requires SE")
    if options.transfer_family and options.model != "transfer96":
        parser.error("Transfer families require the transfer training schedule")
    if options.transfer_input_size != 96 and not options.transfer_family:
        parser.error("Alternate transfer input sizes require a transfer family")
    if not options.transfer_family and (options.family_optimizer != "AdamW"
                                        or options.transfer_schedule != "transfer_cosine"
                                        or options.ema_decay is not None):
        parser.error("Optimizer, plateau and EMA overrides require --transfer-family")
    if options.ema_decay is not None and not 0 < options.ema_decay < 1:
        parser.error("EMA decay must be between zero and one")
    if options.model != "transfer96" and (options.pretrained or options.freeze_epochs):
        parser.error("Freeze and pretrained settings require transfer96")
    if not 0 <= options.freeze_epochs < options.epochs or options.backbone_lr <= 0:
        parser.error("Invalid transfer schedule")
    if options.two_view_training and (options.augment != "basic" or options.distill_teacher):
        parser.error("Two-view training requires basic augmentation and no distillation teacher")
    if options.flip_consistency_weight is not None and (
            not options.two_view_training or not math.isfinite(options.flip_consistency_weight)
            or options.flip_consistency_weight <= 0):
        parser.error("Flip consistency requires two-view training and a positive finite weight")
    if options.distill_teacher and (
            options.model != "cnn32" or options.augment != "basic" or not options.distill_teacher.isascii()
            or not options.distill_teacher.replace("_", "").isalnum()
            or not math.isfinite(options.distill_temperature) or options.distill_temperature <= 0
            or not 0 < options.distill_weight < 1):
        parser.error("Distillation requires a CNN, basic augmentation, a teacher run and valid loss settings")
    train(options)
