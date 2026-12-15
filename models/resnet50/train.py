"""Fine-tune ResNet-50 from ImageNet weights in two phases, first only the new 30-class layer and then every
layer, keeping the epoch with the best validation accuracy.
"""

import datetime as dt
import time

import torch
from torch import nn
from torchvision import transforms as T

from vnfood.config import CLASSES, checkpoint_path, device as pick_device
from vnfood.data import FoodDataset, list_split
from vnfood.experiments.gpu_input import gpu_validation_loader
from vnfood.experiments.training import ResNetSettings, record_epoch

from .model import IMAGE_SIZE, MEAN, STD, build_model, eval_transform

DEFAULTS = ResNetSettings(epochs=12, batch_size=256, lr=6e-4, weight_decay=1e-4, dropout=0.2,
                          head_lr_multiplier=3.0)


def log(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def train_transform():
    return T.Compose([
        T.RandomResizedCrop(IMAGE_SIZE, scale=(0.5, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def make_loaders(dev, settings):
    train_items = list_split("train")
    opts = {"num_workers": settings.workers, "pin_memory": dev.type == "cuda", "persistent_workers": settings.workers > 0}
    train_set = FoodDataset(train_items, train_transform(), IMAGE_SIZE * 2)
    if settings.gpu_cache and settings.workers > 0:
        opts["prefetch_factor"] = 1
    train_dl = torch.utils.data.DataLoader(
        train_set, batch_size=settings.batch_size, shuffle=True, drop_last=len(train_set) > settings.batch_size, **opts
    )
    if settings.gpu_cache:
        val_dl = gpu_validation_loader("resnet50", dev, settings, MEAN, STD)
    else:
        val_items = list_split("val")
        val_set = FoodDataset(val_items, eval_transform(), IMAGE_SIZE * 2)
        val_dl = torch.utils.data.DataLoader(val_set, batch_size=settings.batch_size * 2, **opts)
    return train_dl, val_dl


def evaluate(model, loader, dev, amp, amp_dtype):
    model.eval()
    loss_sum, top1, top5, total = 0.0, 0, 0, 0
    with torch.inference_mode(), torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            logits = model(x)
            loss_sum += nn.functional.cross_entropy(logits.float(), y, reduction="sum").double()
            best5 = logits.topk(5, dim=1).indices
            top1 += (best5[:, 0] == y).sum()
            top5 += (best5 == y[:, None]).any(dim=1).sum()
            total += y.numel()
    return {"loss": float(loss_sum) / total, "acc": int(top1) / total, "top5": int(top5) / total}


def save(path, model, epoch, val, history, train_images):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": "resnet50",
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "classes": CLASSES,
            "image_size": IMAGE_SIZE,
            "epoch": epoch,
            "val_acc": val["acc"],
            "val_top5": val["top5"],
            "train_images": train_images,
            "history": history,
            "created": dt.datetime.now().isoformat(timespec="seconds"),
        },
        path,
    )


def run_phase(phase, model, param_groups, epochs, train_dl, val_dl, dev, amp, amp_dtype, state, settings, run_dir):
    """Train for some epochs with a fresh optimizer and one-cycle schedule.

    param_groups is a list of {"params": [...], "lr": peak learning rate}. state carries the epoch
    count, best accuracy and history across both phases, and is updated in place.
    """
    if epochs <= 0:
        return
    optimizer = torch.optim.AdamW(param_groups, weight_decay=settings.weight_decay, fused=amp and settings.fused_adamw)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in param_groups], total_steps=epochs * len(train_dl), pct_start=settings.warmup
    )
    scaler = torch.amp.GradScaler(dev.type, enabled=amp and amp_dtype == torch.float16)
    criterion = nn.CrossEntropyLoss(label_smoothing=settings.label_smoothing)

    for epoch in range(1, epochs + 1):
        model.train()
        if phase == "head":
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        t0, seen, loss_sum, correct = time.time(), 0, 0.0, 0
        for x, y in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            seen += y.numel()
            loss_sum += loss.detach().float() * y.numel()
            correct += (logits.argmax(1) == y).sum()

        val = evaluate(model, val_dl, dev, amp, amp_dtype)
        state["epoch"] += 1
        row = {
            "epoch": state["epoch"],
            "phase": phase,
            "train_loss": float(loss_sum) / seen,
            "train_acc": int(correct) / seen,
            "val_loss": val["loss"],
            "val_acc": val["acc"],
            "val_top5": val["top5"],
            "seconds": time.time() - t0,
        }
        state["history"].append(row)
        record_epoch(run_dir, row)
        improved = val["acc"] > state["best_acc"]
        log(
            f"{phase} {epoch}/{epochs}  loss {row['train_loss']:.3f}  train {row['train_acc']:.3f}  "
            f"val {val['acc']:.3f}  top5 {val['top5']:.3f}  {row['seconds']:.0f}s" + ("  *" if improved else "")
        )
        if improved:
            state["best_acc"] = val["acc"]
            save(state["out"], model, state["epoch"], val, state["history"], len(train_dl.dataset))


def train(settings=DEFAULTS, run_dir=None):
    dev = pick_device()
    amp = dev.type == "cuda"
    amp_dtype = getattr(torch, settings.amp_dtype)
    torch.manual_seed(settings.seed)
    model = build_model(len(CLASSES), pretrained=True, dropout=settings.dropout).to(dev)
    if dev.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    train_dl, val_dl = make_loaders(dev, settings)
    log(f"resnet50: {len(train_dl.dataset)} train / {len(val_dl.dataset)} val images on {dev}" + (" (amp)" if amp else ""))
    head = list(model.fc.parameters())
    backbone = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    state = {"out": (run_dir / "resnet50.pt" if run_dir is not None else checkpoint_path("resnet50")), "epoch": 0, "best_acc": -1.0, "history": []}

    for p in backbone:
        p.requires_grad_(False)
    run_phase("head", model, [{"params": head, "lr": settings.head_lr}], settings.head_epochs, train_dl, val_dl, dev, amp, amp_dtype, state, settings, run_dir)

    for p in backbone:
        p.requires_grad_(True)
    groups = [{"params": backbone, "lr": settings.lr}, {"params": head, "lr": settings.lr * settings.head_lr_multiplier}]
    run_phase("finetune", model, groups, settings.epochs, train_dl, val_dl, dev, amp, amp_dtype, state, settings, run_dir)

    log(f"resnet50: best val acc {state['best_acc']:.4f}, saved {state['out']}")
    return {"model": "resnet50", "val_acc": state["best_acc"], "batch_size": train_dl.batch_size,
            "update_steps_per_epoch": len(train_dl)}


if __name__ == "__main__":
    train()
