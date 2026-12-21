"""训练脚本：读取 YAML 配置，完成训练 / 验证、TensorBoard 记录与最佳权重保存。

用法：
    python src/train.py --config configs/e1_custom_cnn.yaml
    python src/train.py --config configs/e2_resnet18_frozen.yaml
    python src/train.py --config configs/e3_resnet18_finetune.yaml
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets

from class_info import CLASSES, DISPLAY
from model import (
    base_model_config,
    build_model,
    build_transforms,
    count_parameters,
    freeze_backbone,
    save_checkpoint,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset"
RUNS_DIR = ROOT / "runs"
MODELS_DIR = ROOT / "models"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model: nn.Module, name: str, lr: float, weight_decay: float):
    params = [p for p in model.parameters() if p.requires_grad]
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"不支持的优化器: {name}")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, total = 0.0, 0
    preds, labels_all = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)
        preds.extend(logits.argmax(dim=1).cpu().tolist())
        labels_all.extend(labels.cpu().tolist())
    acc = float(np.mean(np.array(preds) == np.array(labels_all)))
    macro_f1 = float(f1_score(labels_all, preds, average="macro"))
    return total_loss / total, acc, macro_f1


def main() -> None:
    parser = argparse.ArgumentParser(description="FruitVision 训练脚本")
    parser.add_argument("--config", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖配置中的 epochs")
    parser.add_argument("--device", type=str, default=None, help="cpu / cuda，默认自动选择")
    parser.add_argument("--promote", action="store_true", help="将本次最佳权重提升为 models/best_model.pth")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    exp_name = cfg["exp_name"]
    epochs = int(args.epochs or cfg["epochs"])
    seed = int(cfg.get("seed", 42))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_everything(seed)

    run_dir = RUNS_DIR / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 数据：train / val / test 三个独立目录，ImageFolder 按文件夹名字典序读取类别
    img_size = int(cfg["img_size"])
    train_tf = build_transforms(img_size, train=True, augment=bool(cfg.get("augment", True)))
    eval_tf = build_transforms(img_size, train=False)
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(DATA_DIR / "test", transform=eval_tf)
    assert train_ds.classes == CLASSES, f"类别目录不一致: {train_ds.classes}"
    assert val_ds.classes == CLASSES and test_ds.classes == CLASSES

    batch_size = int(cfg["batch_size"])
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen,
                              num_workers=int(cfg.get("num_workers", 0)))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=int(cfg.get("num_workers", 0)))

    # 模型与优化器
    arch = cfg["arch"]
    model = build_model(arch, num_classes=len(CLASSES), pretrained=bool(cfg.get("pretrained", True)))
    freeze = bool(cfg.get("freeze_backbone", False))
    if freeze:
        freeze_backbone(model)
    total_params, trainable_params = count_parameters(model)
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.0)))
    optimizer = build_optimizer(model, cfg["optimizer"], float(cfg["lr"]), float(cfg.get("weight_decay", 0.0)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    writer = SummaryWriter(log_dir=str(run_dir))
    writer.add_text(
        "Experiment/config",
        "  \n".join(f"{k}: {v}" for k, v in cfg.items()),
        0,
    )

    trainable_str = f"{trainable_params/1e6:.2f}M" if trainable_params >= 100_000 else f"{trainable_params/1e3:.1f}K"
    print(f"[{exp_name}] device={device} arch={arch} img={img_size} epochs={epochs} "
          f"params={total_params/1e6:.2f}M (trainable={trainable_str})")
    print(f"[{exp_name}] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    # 最佳模型选择规则：验证集 Macro-F1 更高者优先；F1 相同时取验证 Loss 更低者
    history = []
    best = {"f1": -1.0, "acc": -1.0, "epoch": 0, "loss": float("inf"), "state": "init"}
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1 = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step()

        # TensorBoard：每个 Epoch 记录 训练/验证 Loss、训练/验证 Accuracy、验证 Macro-F1、学习率
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)
        writer.add_scalar("F1_macro/val", val_f1, epoch)
        writer.add_scalar("LearningRate", current_lr, epoch)
        writer.flush()

        improved = (val_f1 > best["f1"] + 1e-9) or (
            abs(val_f1 - best["f1"]) <= 1e-9 and val_loss < best["loss"] - 1e-9
        )
        if improved:
            best = {"f1": val_f1, "acc": val_acc, "epoch": epoch, "loss": val_loss, "state": "saved"}
            save_checkpoint(
                ROOT / cfg["output_checkpoint"],
                model, arch=arch, img_size=img_size, epoch=epoch,
                metrics={"val_acc": val_acc, "val_f1": val_f1, "val_loss": val_loss, "train_acc": train_acc},
                exp_name=exp_name,
            )

        record = {
            "epoch": epoch, "lr": current_lr,
            "train_loss": round(train_loss, 6), "val_loss": round(val_loss, 6),
            "train_acc": round(train_acc, 6), "val_acc": round(val_acc, 6),
            "val_f1": round(val_f1, 6), "epoch_seconds": round(time.time() - t0, 2),
            "improved": improved,
        }
        history.append(record)
        mark = "*" if improved else " "
        print(f"  epoch {epoch:02d}/{epochs} {mark} lr={current_lr:.2e} "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f} "
              f"({time.time()-t0:.1f}s)")

    # 说明：超参数与实验配置已通过 add_text("Experiment/config") 写入同一日志目录，
    # 这里不再调用 add_hparams（它会在 run 目录下生成嵌套子目录，导致 TensorBoard 出现重复的 run 条目）。
    writer.flush()
    writer.close()

    summary = {
        "exp_name": exp_name,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "duration_seconds": round(time.time() - t_start, 2),
        "config": cfg,
        "epochs_run": epochs,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "best": best,
        "checkpoint": cfg["output_checkpoint"],
        "history": history,
    }
    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    promote = bool(args.promote or cfg.get("promote", False))
    if promote:
        shutil.copyfile(ROOT / cfg["output_checkpoint"], MODELS_DIR / "best_model.pth")
        model_cfg = base_model_config(
            model_name=cfg["model_name"], arch=arch, img_size=img_size,
            checkpoint_rel_path="models/best_model.pth", version="v1.0",
        )
        model_cfg.update(
            {
                "loss": f"CrossEntropyLoss(label_smoothing={cfg.get('label_smoothing', 0.0)})",
                "optimizer": f"{cfg['optimizer']}(lr={cfg['lr']}, weight_decay={cfg.get('weight_decay', 0.0)})",
                "scheduler": "CosineAnnealingLR",
                "batch_size": batch_size,
                "epochs": epochs,
                "seed": seed,
                "param_count": total_params,
                "best_epoch": best["epoch"],
                "best_val_acc": round(best["acc"], 6),
                "best_val_f1": round(best["f1"], 6),
                "best_val_loss": round(best["loss"], 6),
                "exp_name": exp_name,
                "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "device": str(device),
                "dataset": "Fruit-360 subset (6 classes)",
                "display_names": {k: DISPLAY[k] for k in CLASSES},
            }
        )
        with open(MODELS_DIR / "model_config.json", "w", encoding="utf-8") as f:
            json.dump(model_cfg, f, ensure_ascii=False, indent=2)
        print(f"[{exp_name}] 已将最佳权重提升为 models/best_model.pth 并写入 models/model_config.json")

    print(f"[{exp_name}] 完成，用时 {summary['duration_seconds']}s；最佳 Epoch {best['epoch']} "
          f"val_acc={best['acc']:.4f} val_f1={best['f1']:.4f}")


if __name__ == "__main__":
    main()
