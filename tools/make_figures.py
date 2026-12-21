"""生成项目设计报告所需的静态图表（数据分布、样例图、系统流程图、网络结构图、训练曲线对比）。

用法（在项目根目录执行）：
    python tools/make_figures.py

输出目录：report/figures/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from class_info import CLASSES, DISPLAY  # noqa: E402

FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

GREEN = "#2f8f5b"
GREEN_SOFT = "#e7f3ec"
BLUE = "#3f7fae"
BLUE_SOFT = "#e6f0f8"
AMBER = "#c98a2b"
INK = "#1c2b23"
MUTED = "#5b6b61"


def rounded_box(ax, x, y, w, h, title, sub="", fc=GREEN_SOFT, ec=GREEN, title_color=INK, fs_title=11, fs_sub=9.2):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.4",
        linewidth=1.4, facecolor=fc, edgecolor=ec, zorder=2,
    )
    ax.add_patch(patch)
    if sub:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs_title, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=fs_sub, color="#33443a", linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs_title, fontweight="bold", color=title_color, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color="#5c7a68", style="-|>", connectionstyle="arc3,rad=0"):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
            linewidth=1.6, color=color, connectionstyle=connectionstyle, zorder=1,
        )
    )


def make_flow():
    fig, ax = plt.subplots(figsize=(13.2, 6.6), dpi=170)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    ax.text(2, 61.0, "FruitVision 系统流程：离线训练链路与在线推理链路", fontsize=14.5, fontweight="bold", color=INK)
    ax.text(2, 57.9, "离线阶段负责“数据 → 训练 → 日志 → 权重”，在线阶段由保存的 best_model.pth 实时推理，页面不保存任何预测答案。",
            fontsize=9.8, color=MUTED)

    y1, h, w = 39, 12.5, 16.4
    xs = [2, 21.2, 40.4, 59.6, 78.8]
    boxes1 = [
        ("1. 数据获取", "Fruit-360 六类子集\n1440 张真实图片\n(官方 train / test 划分)"),
        ("2. 数据清洗与划分", "SHA-1 去重、统一 RGB\n每类 240 张：60% / 15% / 25%\ntrain 864 / val 216 / test 360"),
        ("3. 预处理与增强", "RandomResizedCrop、翻转\nColorJitter、ImageNet 归一化\n验证/测试仅缩放裁剪"),
        ("4. PyTorch 训练（3 组）", "E1 自定义 CNN（基线）\nE2 ResNet18 冻结主干\nE3 ResNet18 全量微调"),
        ("5. TensorBoard 记录", "每个 Epoch 写入 runs/\nLoss / Accuracy / F1 / LR\n验证集选优 → best_model.pth"),
    ]
    for x, (t, s) in zip(xs, boxes1):
        rounded_box(ax, x, y1, w, h, t, s, fc=GREEN_SOFT, ec=GREEN)
    for i in range(4):
        arrow(ax, xs[i] + w + 0.4, y1 + h / 2, xs[i + 1] - 0.4, y1 + h / 2)

    # 蛇形连接：5 → 6
    x5c = xs[4] + w / 2
    ax.plot([x5c, x5c], [y1 - 0.4, 31.5], color="#5c7a68", lw=1.6, zorder=1)
    ax.plot([x5c, xs[0] + w / 2], [31.5, 31.5], color="#5c7a68", lw=1.6, zorder=1)
    arrow(ax, xs[0] + w / 2, 31.5, xs[0] + w / 2, 27.2)

    y2 = 12.5
    boxes2 = [
        ("6. 保存最佳权重", "models/best_model.pth\n+ model_config.json\n（类别 / 尺寸 / 归一化）"),
        ("7. FastAPI 推理服务", "POST /predict 上传校验\n预处理 + ResNet18 前向\n返回 Top-3、置信度、耗时"),
        ("8. 前端页面展示", "上传图片 / 摄像头拍摄\n类别、置信度、Top-3\n推理耗时与异常提示"),
    ]
    for x, (t, s) in zip(xs[:3], boxes2):
        rounded_box(ax, x, y2, w, h, t, s, fc=BLUE_SOFT, ec=BLUE)
    for i in range(2):
        arrow(ax, xs[i] + w + 0.4, y2 + h / 2, xs[i + 1] - 0.4, y2 + h / 2, color="#4a6f8c")

    # 分区标签
    ax.text(2, 54.0, "离线训练链路（src/prepare_data.py、train.py、evaluate.py）", fontsize=10.2, color=GREEN, fontweight="bold")
    ax.text(2, 27.0, "在线推理链路（src/app.py + frontend/）", fontsize=10.2, color=BLUE, fontweight="bold")
    ax.text(2, 3.6, "说明：E1~E3 共用同一数据划分与随机种子；三组实验日志分别保存在 runs/ 下的独立目录，测试集 360 张仅在最终评估时使用。",
            fontsize=8.8, color=MUTED)

    fig.tight_layout(pad=0.6)
    fig.savefig(FIG_DIR / "fig_flow.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_class_distribution():
    df = pd.read_csv(ROOT / "dataset" / "dataset_manifest.csv")
    splits = ["train", "val", "test"]
    colors = {"train": GREEN, "val": "#7fbd9c", "test": "#c6dfd1"}
    labels_zh = {"train": "训练集 train", "val": "验证集 val", "test": "测试集 test"}
    counts = {sp: [int(((df["split"] == sp) & (df["class_key"] == c)).sum()) for c in CLASSES] for sp in splits}

    fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=170)
    x = range(len(CLASSES))
    bottom = [0] * len(CLASSES)
    for sp in splits:
        ax.bar(x, counts[sp], width=0.58, bottom=bottom, color=colors[sp], label=labels_zh[sp], edgecolor="white", linewidth=0.6)
        bottom = [b + c for b, c in zip(bottom, counts[sp])]
    for i, total in enumerate(bottom):
        ax.text(i, total + 4, f"{total} 张", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)
        b = 0
        for sp in splits:
            c = counts[sp][i]
            ax.text(i, b + c / 2, str(c), ha="center", va="center", fontsize=9.5, color="white" if sp == "train" else INK)
            b += c
    ax.set_xticks(list(x), [f"{DISPLAY[c]['zh']}\n{c}" for c in CLASSES], fontsize=10)
    ax.set_ylabel("图片数量（张）", fontsize=11)
    ax.set_ylim(0, 290)
    ax.set_title("六类水果样本数量分布（每类 240 张，共 1440 张）", fontsize=13.5, fontweight="bold", color=INK, pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_class_dist.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_samples():
    sample_dir = ROOT / "dataset" / "samples"
    files = sorted(sample_dir.glob("sample_*.jpg"))
    files = files[:12]
    # 每类 2 张：列优先排布成 2 行 6 列
    fig, axes = plt.subplots(2, 6, figsize=(12.6, 5.8), dpi=170)
    for idx in range(12):
        cls_idx = idx // 2
        row = idx % 2
        col = cls_idx
        ax = axes[row][col]
        img = plt.imread(str(files[idx]))
        ax.imshow(img)
        ax.axis("off")
        zh = DISPLAY[CLASSES[cls_idx]]["zh"]
        en = DISPLAY[CLASSES[cls_idx]]["en"]
        ax.set_title(f"{zh}（{en}）\n{files[idx].name}", fontsize=7.8, color=INK, pad=4)
    fig.suptitle("数据集样例图（每类 2 张，共 12 张；原始分辨率 100×100）", fontsize=13.5, fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(pad=1.0, h_pad=3.2)
    fig.savefig(FIG_DIR / "fig_samples.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_model_structure():
    fig, ax = plt.subplots(figsize=(13.2, 5.4), dpi=170)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")
    param_note = ""
    cfg_path = ROOT / "models" / "model_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        param_note = f"；模型总参数量 {cfg['param_count']:,}（约 {cfg['param_count']/1e6:.2f} M）"

    ax.text(1, 41.5, "ResNet18 迁移学习网络结构（输入 3×160×160，输出 6 类）", fontsize=13.8, fontweight="bold", color=INK)
    ax.text(1, 38.4, "主干使用 torchvision ImageNet 预训练权重 ResNet18_Weights.IMAGENET1K_V1，仅将最后的全连接层替换为 6 类输出" + param_note,
            fontsize=9.4, color=MUTED)

    w, h, y = 12.2, 15.5, 15.5
    xs = [1 + i * (w + 1.95) for i in range(7)]
    boxes = [
        ("输入", "3×160×160 RGB\nImageNet 均值/方差\n归一化", BLUE_SOFT, BLUE),
        ("Stem", "7×7 Conv, 64, s=2\nBN + ReLU\n3×3 MaxPool, s=2\n→ 64×40×40", GREEN_SOFT, GREEN),
        ("Layer1", "2×BasicBlock\n64 通道, stride 1\n→ 64×40×40", GREEN_SOFT, GREEN),
        ("Layer2", "2×BasicBlock\n128 通道, stride 2\n→ 128×20×20", GREEN_SOFT, GREEN),
        ("Layer3", "2×BasicBlock\n256 通道, stride 2\n→ 256×10×10", GREEN_SOFT, GREEN),
        ("Layer4", "2×BasicBlock\n512 通道, stride 2\n→ 512×5×5", GREEN_SOFT, GREEN),
        ("分类头（替换）", "AdaptiveAvgPool\n→ 512 维\nDropout(0.3)\nLinear 512→6", "#fcf2e1", AMBER),
    ]
    for x, (t, s, fc, ec) in zip(xs, boxes):
        rounded_box(ax, x, y, w, h, t, s, fc=fc, ec=ec, fs_title=10.2, fs_sub=8.5)
    for i in range(6):
        arrow(ax, xs[i] + w + 0.25, y + h / 2, xs[i + 1] - 0.25, y + h / 2, color="#5c7a68")

    # 底部括号标注
    x_start = xs[1]
    x_end = xs[5] + w
    ax.plot([x_start, x_end], [11.0, 11.0], color=GREEN, lw=1.6)
    ax.plot([x_start, x_start], [11.0, 12.6], color=GREEN, lw=1.6)
    ax.plot([x_end, x_end], [11.0, 12.6], color=GREEN, lw=1.6)
    ax.text((x_start + x_end) / 2, 8.2, "ImageNet 预训练主干：E2 冻结（仅训练分类头），E3 全量微调（lr=3e-4，AdamW，CosineAnnealingLR）",
            ha="center", fontsize=9.2, color=GREEN)
    hx = xs[6] + w / 2
    ax.plot([hx, hx], [11.0, 13.0], color=AMBER, lw=1.6)
    ax.text(hx, 8.2, "重新初始化\n（3,078 个参数）", ha="center", va="center", fontsize=8.6, color=AMBER)

    ax.text(1, 2.8, "E1 基线模型 CustomCNN：4 段卷积块（32→64→128→256，每段 2 个 3×3 卷积 + BN + ReLU + 2×2 池化）→ 全局平均池化 → Dropout → FC(256→128→6)，输入 112×112，约 1.21 M 参数。",
            fontsize=8.8, color=MUTED)
    fig.tight_layout(pad=0.5)
    fig.savefig(FIG_DIR / "fig_model.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_curves_compare():
    exps = [
        ("e1_custom_cnn_lr1e-3", "E1 自定义 CNN（112×112）", AMBER, "o"),
        ("e2_resnet18_frozen_lr1e-3", "E2 ResNet18 冻结主干（160×160）", BLUE, "s"),
        ("e3_resnet18_finetune_lr3e-4", "E3 ResNet18 全量微调（160×160）", GREEN, "D"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), dpi=170)
    panels = [
        (axes[0][0], "train_loss", "训练集 Loss"),
        (axes[0][1], "val_loss", "验证集 Loss"),
        (axes[1][0], "train_acc", "训练集 Accuracy"),
        (axes[1][1], "val_acc", "验证集 Accuracy"),
    ]
    for ax, key, title in panels:
        for exp, label, color, mk in exps:
            p = ROOT / "runs" / exp / "history.json"
            if not p.exists():
                continue
            hist = json.loads(p.read_text(encoding="utf-8"))["history"]
            xs = [h["epoch"] for h in hist]
            ys = [h[key] * (100 if key.endswith("acc") else 1) for h in hist]
            ax.plot(xs, ys, marker=mk, markersize=3.6, linewidth=1.8, color=color, label=label)
            if key == "val_loss":
                best = min(hist, key=lambda h: (h["val_loss"]))
                ax.scatter([best["epoch"]], [best["val_loss"]], s=46, facecolors="white", edgecolors=color, linewidths=1.8, zorder=5)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=INK)
        ax.set_xlabel("Epoch", fontsize=9.5)
        if key.endswith("acc"):
            ax.set_ylim(60, 101.5)
            ax.set_ylabel("Accuracy (%)", fontsize=9.5)
        else:
            ax.set_ylabel("Loss", fontsize=9.5)
        ax.grid(linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.005))
    fig.suptitle("三组实验训练 / 验证曲线对比（数据来源：runs/*/history.json；空心圆为验证 Loss 最低点）",
                 fontsize=12.5, fontweight="bold", color=INK, y=1.055)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(FIG_DIR / "fig_curves_compare.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_case_figures():
    """正确案例（最终模型测试集 Top-5 高置信度）与错误案例拼图。"""
    from PIL import Image

    df = pd.read_csv(ROOT / "outputs" / "predictions_final.csv")
    ok = df[df["correct"] == True]  # noqa: E712
    best_per_class = ok.sort_values("confidence", ascending=False).groupby("true_key").head(1)
    best_per_class["order"] = best_per_class["true_key"].map({c: i for i, c in enumerate(CLASSES)})
    best_per_class = best_per_class.sort_values("order").head(6)
    fig, axes = plt.subplots(1, 6, figsize=(12.4, 3.0), dpi=170)
    for ax, (_, c) in zip(axes, best_per_class.iterrows()):
        ax.imshow(Image.open(ROOT / "dataset" / c["filename"]))
        ax.axis("off")
        ax.set_title(f"{c['true_zh']} → {c['pred_zh']}  {c['confidence']*100:.1f}%\n{Path(c['filename']).name}",
                     fontsize=7.8, color=INK, pad=4)
    fig.suptitle("最终模型（E3）测试集正确预测案例（每类 1 例，共 6 例）", fontsize=12.5, fontweight="bold", color=INK, y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_correct_cases.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    err_cases = [
        ("outputs/robustness_examples/occlude_40x40__pear_0001_true-pear_pred-apple_granny_smith.jpg", "中心遮挡 | 梨 → 青苹果 (50.8%) | 最终模型"),
        ("outputs/robustness_examples/occlude_40x40__pear_0022_true-pear_pred-apple_granny_smith.jpg", "中心遮挡 | 梨 → 青苹果 (49.1%) | 最终模型"),
        ("outputs/robustness_examples/rotate_35__pear_0022_true-pear_pred-apple_granny_smith.jpg", "旋转 35° | 梨 → 青苹果 (70.7%) | 最终模型"),
        ("outputs/robustness_examples/dark_0.35__lemon_0004_true-lemon_pred-apple_granny_smith.jpg", "低照度 | 柠檬 → 青苹果 (43.2%) | 最终模型"),
        ("outputs/examples_e1/error_01_pear_to_apple_granny_smith_0.96.jpg", "测试集 | 梨 → 青苹果 (96.5%) | E1 自定义 CNN"),
        ("outputs/examples_e1/error_03_pear_to_strawberry_0.90.jpg", "测试集 | 梨 → 草莓 (90.5%) | E1 自定义 CNN"),
        ("outputs/examples_e2/error_04_lemon_to_orange_0.57.jpg", "测试集 | 柠檬 → 橙子 (57.3%) | E2 冻结主干"),
        ("outputs/examples_e2/error_05_apple_granny_smith_to_pear_0.56.jpg", "测试集 | 青苹果 → 梨 (55.9%) | E2 冻结主干"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.9), dpi=170)
    for ax, (rel, cap) in zip(axes.ravel(), err_cases):
        p = ROOT / rel
        if p.exists():
            ax.imshow(Image.open(p))
        ax.axis("off")
        ax.set_title(cap, fontsize=8.0, color=INK, pad=4)
    fig.suptitle("典型错误案例（上排：最终模型在退化测试集上的错例；下排：E1/E2 在干净测试集上的错例）",
                 fontsize=12.0, fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.0)
    fig.savefig(FIG_DIR / "fig_error_cases.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_flow()
    make_class_distribution()
    make_samples()
    make_model_structure()
    make_curves_compare()
    make_case_figures()
    print("figures written to", FIG_DIR)
    for p in sorted(FIG_DIR.glob("*.png")):
        print(" -", p.name)
