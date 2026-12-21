"""模型定义、预处理与 checkpoint 读写。

训练（train.py）、评估（evaluate.py）、单张推理（predict.py）和 Web 服务（app.py）
全部从这里导入模型结构和预处理，确保训练 / 推理的输入尺寸与归一化参数完全一致。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models, transforms

from class_info import CLASSES, DISPLAY

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SUPPORTED_ARCHS = ("custom_cnn", "resnet18")


class CustomCNN(nn.Module):
    """从头训练的四段卷积基线网络（不含预训练权重）。"""

    def __init__(self, num_classes: int = 6, dropout: float = 0.3):
        super().__init__()

        def block(c_in: int, c_out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
            block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(arch: str, num_classes: int = len(CLASSES), pretrained: bool = True) -> nn.Module:
    """按名称构建模型。resnet18 可选择 ImageNet 预训练权重并替换最后的全连接层。"""
    if arch == "custom_cnn":
        return CustomCNN(num_classes=num_classes)
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=weights)
        in_features = net.fc.in_features
        net.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return net
    raise ValueError(f"不支持的模型结构: {arch}，可选 {SUPPORTED_ARCHS}")


def freeze_backbone(model: nn.Module) -> None:
    """冻结除分类头以外的全部参数（当前只用于 ResNet18）。"""
    if not hasattr(model, "fc"):
        raise ValueError("freeze_backbone 仅支持 resnet18")
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("fc.")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def build_transforms(img_size: int, train: bool = False, augment: bool = True):
    """训练 / 验证 / 推理共用的预处理。

    - 训练集且开启增强：随机裁剪、水平翻转、颜色扰动；
    - 其余情况：定量缩放 + 中心裁剪（验证、测试、网页推理完全相同）。
    """
    if train and augment:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.85, 1.18)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    resize_to = int(round(img_size * 1.14))
    return transforms.Compose(
        [
            transforms.Resize(resize_to),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    arch: str,
    img_size: int,
    epoch: int,
    metrics: dict[str, Any],
    exp_name: str,
) -> None:
    """保存仅含基础类型与张量的 checkpoint，便于 torch.load(weights_only=True) 安全加载。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "arch": arch,
        "img_size": int(img_size),
        "num_classes": len(CLASSES),
        "class_names": list(CLASSES),
        "epoch": int(epoch),
        "metrics": {k: float(v) for k, v in metrics.items()},
        "exp_name": exp_name,
    }
    torch.save(payload, str(path))


def load_model_from_checkpoint(
    checkpoint_path: str | Path, device: str | torch.device = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """加载 best_model.pth，返回处于 eval() 状态的模型与 checkpoint 元信息。"""
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
    model = build_model(ckpt["arch"], num_classes=int(ckpt["num_classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta


def base_model_config(
    model_name: str,
    arch: str,
    img_size: int,
    checkpoint_rel_path: str,
    version: str = "v1.0",
) -> dict[str, Any]:
    """生成 models/model_config.json 的公共部分。"""
    return {
        "model_name": model_name,
        "arch": arch,
        "version": version,
        "num_classes": len(CLASSES),
        "classes": list(CLASSES),
        "display_names": {k: DISPLAY[k] for k in CLASSES},
        "img_size": img_size,
        "input_size": f"3 x {img_size} x {img_size}",
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "normalize": "ImageNet mean/std",
        "checkpoint": checkpoint_rel_path,
    }
