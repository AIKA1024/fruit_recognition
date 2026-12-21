"""在独立测试集上评估 checkpoint：整体指标、每类指标、混淆矩阵、Top-3、正确/错误案例清单。

用法：
    python src/evaluate.py --checkpoint models/best_model.pth --split test --tag final
    python src/evaluate.py --checkpoint models/e1_custom_cnn_best.pth --split test --tag e1
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from torchvision import datasets

from class_info import CLASSES, DISPLAY
from model import build_transforms, load_model_from_checkpoint

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_confusion_matrix(cm: np.ndarray, save_path: Path, title: str) -> None:
    labels_zh = [DISPLAY[c]["zh"] for c in CLASSES]
    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=160)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels_zh)), labels_zh, fontsize=11)
    ax.set_yticks(range(len(labels_zh)), labels_zh, fontsize=11)
    ax.set_xlabel("预测类别", fontsize=12)
    ax.set_ylabel("真实类别", fontsize=12)
    ax.set_title(title, fontsize=13, pad=12)
    cm_max = cm.max() if cm.size else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            ax.text(
                j, i, str(val), ha="center", va="center", fontsize=12,
                color="white" if val > cm_max * 0.55 else "#1f2937",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="样本数")
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="FruitVision 测试集评估")
    parser.add_argument("--checkpoint", default=str(ROOT / "models/best_model.pth"))
    parser.add_argument("--split", default="test", choices=["val", "test", "train"])
    parser.add_argument("--tag", default=None, help="输出文件名后缀，默认取 checkpoint 文件名")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-examples", action="store_true", help="不导出错例/正例图片副本")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    tag = args.tag or ckpt_path.stem
    device = torch.device(args.device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model, meta = load_model_from_checkpoint(ckpt_path, device=device)
    img_size = int(meta["img_size"])
    tf = build_transforms(img_size, train=False)
    ds = datasets.ImageFolder(ROOT / "dataset" / args.split, transform=tf)
    assert ds.classes == CLASSES, f"类别不一致: {ds.classes}"

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    criterion = torch.nn.CrossEntropyLoss()

    y_true, y_pred, y_conf, top3_correct, records = [], [], [], [], []
    total_loss, latencies = 0.0, []
    with torch.inference_mode():
        for images, labels in loader:
            t0 = time.perf_counter()
            logits = model(images.to(device))
            latencies.append((time.perf_counter() - t0) * 1000.0 / labels.size(0))
            loss = criterion(logits.cpu(), labels)
            total_loss += loss.item() * labels.size(0)
            probs = logits.softmax(dim=1).cpu()
            conf, preds = probs.max(dim=1)
            top3 = probs.topk(3, dim=1).indices
            for i in range(labels.size(0)):
                yt = int(labels[i])
                y_true.append(yt)
                y_pred.append(int(preds[i]))
                y_conf.append(float(conf[i]))
                top3_correct.append(yt in top3[i].tolist())
                records.append(
                    {
                        "filename": str(Path(ds.samples[len(records)][0]).relative_to(ROOT / "dataset")).replace("\\", "/"),
                        "abs_path": ds.samples[len(records)][0],
                        "true_key": CLASSES[yt],
                        "true_zh": DISPLAY[CLASSES[yt]]["zh"],
                        "pred_key": CLASSES[int(preds[i])],
                        "pred_zh": DISPLAY[CLASSES[int(preds[i])]]["zh"],
                        "confidence": round(float(conf[i]), 4),
                        "top3": [
                            {"key": CLASSES[int(j)], "zh": DISPLAY[CLASSES[int(j)]]["zh"], "score": round(float(probs[i, j]), 4)}
                            for j in top3[i]
                        ],
                        "correct": bool(yt == int(preds[i])),
                    }
                )

    y_true_a, y_pred_a = np.array(y_true), np.array(y_pred)
    n = len(y_true_a)
    accuracy = float((y_true_a == y_pred_a).mean())
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_a, y_pred_a, labels=list(range(len(CLASSES))), average=None, zero_division=0
    )
    m_precision, m_recall, m_f1, _ = precision_recall_fscore_support(
        y_true_a, y_pred_a, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true_a, y_pred_a, labels=list(range(len(CLASSES))))

    metrics = {
        "tag": tag,
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/") if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "split": args.split,
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_samples": n,
        "accuracy": round(accuracy, 6),
        "macro_precision": round(float(m_precision), 6),
        "macro_recall": round(float(m_recall), 6),
        "macro_f1": round(float(m_f1), 6),
        "top3_accuracy": round(float(np.mean(top3_correct)), 6),
        "test_loss": round(total_loss / n, 6),
        "avg_inference_ms_per_image": round(float(np.mean(latencies)), 3),
        "correct_count": int((y_true_a == y_pred_a).sum()),
        "error_count": int((y_true_a != y_pred_a).sum()),
        "classes": CLASSES,
        "classes_zh": [DISPLAY[c]["zh"] for c in CLASSES],
        "per_class": {
            CLASSES[i]: {
                "zh": DISPLAY[CLASSES[i]]["zh"],
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
            }
            for i in range(len(CLASSES))
        },
        "confusion_matrix": cm.tolist(),
        "best_epoch_from_ckpt": meta.get("epoch"),
        "img_size": img_size,
        "arch": meta.get("arch"),
    }

    correct_cases = [r for r in records if r["correct"]]
    error_cases = [r for r in records if not r["correct"]]
    correct_cases.sort(key=lambda r: r["confidence"], reverse=True)
    error_cases.sort(key=lambda r: r["confidence"], reverse=True)
    metrics["correct_cases"] = correct_cases[:8]
    metrics["error_cases"] = error_cases[:12]

    # 1) 指标 JSON
    with open(OUT_DIR / f"eval_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    # 2) 全部预测明细 CSV
    flat = [
        {
            "filename": r["filename"], "true_key": r["true_key"], "true_zh": r["true_zh"],
            "pred_key": r["pred_key"], "pred_zh": r["pred_zh"], "confidence": r["confidence"],
            "top3": json.dumps(r["top3"], ensure_ascii=False), "correct": r["correct"],
        }
        for r in records
    ]
    pd.DataFrame(flat).to_csv(OUT_DIR / f"predictions_{tag}.csv", index=False, encoding="utf-8-sig")
    # 3) sklearn 分类报告
    report_txt = classification_report(
        y_true_a, y_pred_a, labels=list(range(len(CLASSES))),
        target_names=[f"{DISPLAY[c]['zh']}({c})" for c in CLASSES], digits=4, zero_division=0,
    )
    (OUT_DIR / f"classification_report_{tag}.txt").write_text(report_txt, encoding="utf-8")
    # 4) 混淆矩阵图
    plot_confusion_matrix(
        cm, OUT_DIR / f"confusion_matrix_{tag}.png",
        title=f"{tag} 混淆矩阵（{args.split}，n={n}，Acc={accuracy*100:.2f}%）",
    )
    # 5) 案例图片副本
    if not args.no_examples:
        ex_dir = OUT_DIR / f"examples_{tag}"
        if ex_dir.exists():
            shutil.rmtree(ex_dir)
        ex_dir.mkdir(parents=True)
        for kind, cases, limit in (("correct", correct_cases, 5), ("error", error_cases, 8)):
            for i, r in enumerate(cases[:limit], start=1):
                dst = ex_dir / f"{kind}_{i:02d}_{r['true_key']}_to_{r['pred_key']}_{r['confidence']:.2f}.jpg"
                shutil.copyfile(r["abs_path"], dst)

    print(f"===== {tag} ({args.split}, n={n}) =====")
    print(f"Accuracy={accuracy*100:.2f}%  Top3={metrics['top3_accuracy']*100:.2f}%  "
          f"Macro-P={metrics['macro_precision']*100:.2f}%  Macro-R={metrics['macro_recall']*100:.2f}%  "
          f"Macro-F1={metrics['macro_f1']*100:.2f}%  Loss={metrics['test_loss']:.4f}")
    print(report_txt)
    print(f"正确 {len(correct_cases)} 张 / 错误 {len(error_cases)} 张；平均单图前向耗时 {metrics['avg_inference_ms_per_image']:.1f} ms")
    for r in error_cases[:8]:
        print(f"  错例: {r['filename']}  true={r['true_zh']} pred={r['pred_zh']} conf={r['confidence']:.3f}")
    print(f"结果已写入 {OUT_DIR}")


if __name__ == "__main__":
    main()
