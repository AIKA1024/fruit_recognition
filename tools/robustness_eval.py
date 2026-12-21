"""额外鲁棒性测试：对独立测试集施加真实场景常见的退化（低照度、模糊、遮挡、旋转、低分辨率、噪声），
用最终 best_model.pth 推理并统计错误，用于报告中的错误案例分析与系统测试。

用法：
    python tools/robustness_eval.py
输出：
    outputs/robustness_eval.json
    outputs/robustness_examples/*.jpg
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from class_info import CLASSES, DISPLAY  # noqa: E402
from model import build_transforms, load_model_from_checkpoint  # noqa: E402
from predict import run_inference  # noqa: E402

OUT = ROOT / "outputs"
EX_DIR = OUT / "robustness_examples"


def tf_dark(img: Image.Image) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(0.35)


def tf_blur(img: Image.Image) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=3.0))


def tf_occlude(img: Image.Image) -> Image.Image:
    im = img.copy()
    d = ImageDraw.Draw(im)
    # 在水果中心附近遮挡一块 40x40 灰色方块（模拟标签/枝叶/手部遮挡）
    d.rectangle([28, 34, 68, 74], fill=(150, 150, 150))
    return im


def tf_rotate(img: Image.Image) -> Image.Image:
    return img.rotate(35, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))


def tf_lowres(img: Image.Image) -> Image.Image:
    return img.resize((28, 28), Image.BILINEAR).resize(img.size, Image.BICUBIC)


def tf_noise(img: Image.Image) -> Image.Image:
    arr = np.asarray(img).astype(np.float32) + np.random.default_rng(2026).normal(0, 32, (img.height, img.width, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def tf_dark_blur(img: Image.Image) -> Image.Image:
    return tf_blur(tf_dark(img))


TRANSFORMS = {
    "dark_0.35": ("低照度（亮度×0.35）", tf_dark),
    "blur_r3": ("高斯模糊（r=3）", tf_blur),
    "occlude_40x40": ("中心遮挡 40×40 灰色块", tf_occlude),
    "rotate_35": ("旋转 35°", tf_rotate),
    "lowres_28": ("低分辨率（缩到 28px 再放大）", tf_lowres),
    "noise_sigma32": ("高斯噪声（σ=32）", tf_noise),
    "dark_plus_blur": ("低照度 + 模糊组合", tf_dark_blur),
}


def main() -> None:
    device = torch.device("cpu")
    model, meta = load_model_from_checkpoint(ROOT / "models" / "best_model.pth", device=device)
    transform = build_transforms(int(meta["img_size"]), train=False)
    classes = list(meta["class_names"])

    test_dir = ROOT / "dataset" / "test"
    samples = []
    for cls in CLASSES:
        for p in sorted((test_dir / cls).glob("*.jpg")):
            samples.append((cls, p))

    if EX_DIR.exists():
        for f in EX_DIR.glob("*"):
            f.unlink()
    EX_DIR.mkdir(parents=True, exist_ok=True)

    summary = {"checkpoint": "models/best_model.pth", "split": "test", "num_images": len(samples), "transforms": {},
               "note": "仅用于鲁棒性/错误案例分析，不参与训练或模型选择"}
    all_errors = []
    for key, (desc, fn) in TRANSFORMS.items():
        n_ok, n = 0, 0
        errors = []
        for cls, path in samples:
            img = Image.open(path).convert("RGB")
            deg = fn(img)
            res = run_inference(deg, model, transform, classes, device, topk=3)
            n += 1
            if res["prediction"] == cls:
                n_ok += 1
            else:
                errors.append(
                    {
                        "transform": key,
                        "transform_desc": desc,
                        "file": str(path.relative_to(ROOT / "dataset")).replace("\\", "/"),
                        "true_key": cls,
                        "true_zh": DISPLAY[cls]["zh"],
                        "pred_key": res["prediction"],
                        "pred_zh": res["label_zh"],
                        "confidence": res["confidence"],
                        "top3": res["topk"],
                    }
                )
                # 保存退化后的错例图（最多每类退化保存 12 张）
                if len(errors) <= 12:
                    dst = EX_DIR / f"{key}__{path.stem}_true-{cls}_pred-{res['prediction']}.jpg"
                    deg.save(dst, quality=95)
        summary["transforms"][key] = {
            "desc": desc,
            "accuracy": round(n_ok / n, 4),
            "correct": n_ok,
            "total": n,
            "errors": sorted(errors, key=lambda e: -e["confidence"]),
        }
        all_errors.extend(errors)
        print(f"{key:16s} {desc:26s} acc={n_ok}/{n} = {n_ok/n*100:.2f}%  errors={len(errors)}")

    summary["total_errors"] = len(all_errors)
    with open(OUT / "robustness_eval.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("saved:", OUT / "robustness_eval.json")


if __name__ == "__main__":
    main()
