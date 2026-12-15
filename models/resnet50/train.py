"""Fine-tune ResNet-50 from ImageNet weights in two phases, first only the new 30-class layer and then every
layer, keeping the epoch with the best validation accuracy.
"""

import datetime as dt
import os
import time

import torch
from torch import nn
from torchvision import transforms as T

from vnfood.config import CLASSES, checkpoint_path, device as pick_device
from vnfood.data import FoodDataset, list_split

from .model import IMAGE_SIZE, MEAN, STD, build_model, eval_transform

HEAD_EPOCHS = 3  # phase 1
HEAD_LR = 1e-3  # phase 1 peak learning rate
EPOCHS = 12  # phase 2
LR = 3e-4  # phase 2 peak learning rate for the backbone; the head gets 10x this
BATCH_SIZE = 32
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
WARMUP = 0.15  # share of each phase's steps spent ramping the learning rate up
SEED = 0
WORKERS = min(8, os.cpu_count() or 1)  # data loader processes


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


def make_loaders(dev):
    train_items = list_split("train")
    val_items = list_split("val")
    opts = {"num_workers": WORKERS, "pin_memory": dev.type == "cuda", "persistent_workers": WORKERS > 0}
    train_set = FoodDataset(train_items, train_transform(), IMAGE_SIZE * 2)
    val_set = FoodDataset(val_items, eval_transform(), IMAGE_SIZE * 2)
    train_dl = torch.utils.data.DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True, drop_last=len(train_set) > BATCH_SIZE, **opts
    )
    val_dl = torch.utils.data.DataLoader(val_set, batch_size=BATCH_SIZE * 2, **opts)
    return train_dl, val_dl


def evaluate(model, loader, dev, amp):
    model.eval()
    loss_sum, top1, top5, total = 0.0, 0, 0, 0
    with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            logits = model(x)
            loss_sum += nn.functional.cross_entropy(logits.float(), y, reduction="sum").item()
            best5 = logits.topk(5, dim=1).indices
            top1 += (best5[:, 0] == y).sum().item()
            top5 += (best5 == y[:, None]).any(dim=1).sum().item()
            total += y.numel()
    return {"loss": loss_sum / total, "acc": top1 / total, "top5": top5 / total}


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


def run_phase(phase, model, param_groups, epochs, train_dl, val_dl, dev, amp, state):
    """Train for some epochs with a fresh optimizer and one-cycle schedule.

    param_groups is a list of {"params": [...], "lr": peak learning rate}. state carries the epoch
    count, best accuracy and history across both phases, and is updated in place.
    """
    if epochs <= 0:
        return
    optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in param_groups], total_steps=epochs * len(train_dl), pct_start=WARMUP
    )
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    for epoch in range(1, epochs + 1):
        model.train()
        if phase == "head":
            # The backbone is frozen, so its BatchNorm layers also keep their ImageNet statistics
            # instead of updating them from our batches.
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        t0, seen, loss_sum, correct = time.time(), 0, 0.0, 0
        for x, y in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            seen += y.numel()
            loss_sum += loss.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item()

        val = evaluate(model, val_dl, dev, amp)
        state["epoch"] += 1
        row = {
            "epoch": state["epoch"],
            "phase": phase,
            "train_loss": loss_sum / seen,
            "train_acc": correct / seen,
            "val_loss": val["loss"],
            "val_acc": val["acc"],
            "val_top5": val["top5"],
            "seconds": time.time() - t0,
        }
        state["history"].append(row)
        improved = val["acc"] > state["best_acc"]
        log(
            f"{phase} {epoch}/{epochs}  loss {row['train_loss']:.3f}  train {row['train_acc']:.3f}  "
            f"val {val['acc']:.3f}  top5 {val['top5']:.3f}  {row['seconds']:.0f}s" + ("  *" if improved else "")
        )
        if improved:
            state["best_acc"] = val["acc"]
            save(state["out"], model, state["epoch"], val, state["history"], len(train_dl.dataset))


def train():
    dev = pick_device()
    amp = dev.type == "cuda"
    torch.manual_seed(SEED)
    train_dl, val_dl = make_loaders(dev)
    log(f"resnet50: {len(train_dl.dataset)} train / {len(val_dl.dataset)} val images on {dev}" + (" (amp)" if amp else ""))

    model = build_model(len(CLASSES), pretrained=True).to(dev)
    if dev.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    head = list(model.fc.parameters())
    backbone = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    state = {"out": checkpoint_path("resnet50"), "epoch": 0, "best_acc": -1.0, "history": []}

    # Phase 1: only the new head learns.
    for p in backbone:
        p.requires_grad_(False)
    run_phase("head", model, [{"params": head, "lr": HEAD_LR}], HEAD_EPOCHS, train_dl, val_dl, dev, amp, state)

    # Phase 2: every layer learns, the backbone at a 10x lower learning rate than the head.
    for p in backbone:
        p.requires_grad_(True)
    groups = [{"params": backbone, "lr": LR}, {"params": head, "lr": LR * 10}]
    run_phase("finetune", model, groups, EPOCHS, train_dl, val_dl, dev, amp, state)

    log(f"resnet50: best val acc {state['best_acc']:.4f}, saved {state['out']}")
    return {"model": "resnet50", "val_acc": state["best_acc"]}


if __name__ == "__main__":
    train()
