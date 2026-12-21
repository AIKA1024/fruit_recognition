"""单张图片推理：独立命令行工具，也提供被 app.py 复用的推理函数。

用法：
    python src/predict.py --image path/to/fruit.jpg
    python src/predict.py --image path/to/fruit.jpg --checkpoint models/best_model.pth --topk 3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from class_info import DISPLAY
from model import build_transforms, load_model_from_checkpoint

ROOT = Path(__file__).resolve().parent.parent


def run_inference(pil_image: Image.Image, model, transform, classes, device, topk: int = 3) -> dict:
    """对一张 PIL 图片做预处理、前向计算并返回 Top-K 结果与推理耗时（毫秒）。"""
    image = pil_image.convert("RGB")
    x = transform(image).unsqueeze(0).to(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = model(x)
        probs = logits.softmax(dim=1)[0].cpu()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    k = min(topk, len(classes))
    scores, indices = probs.topk(k)
    topk_list = [
        {
            "key": classes[int(idx)],
            "en": DISPLAY[classes[int(idx)]]["en"],
            "zh": DISPLAY[classes[int(idx)]]["zh"],
            "score": round(float(score), 4),
        }
        for score, idx in zip(scores.tolist(), indices.tolist())
    ]
    best = topk_list[0]
    return {
        "prediction": best["key"],
        "label_en": best["en"],
        "label_zh": best["zh"],
        "confidence": best["score"],
        "topk": topk_list,
        "latency_ms": round(latency_ms, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FruitVision 单张图片推理")
    parser.add_argument("--image", required=True, help="待预测图片路径")
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "best_model.pth"))
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise SystemExit(f"图片不存在: {image_path}")
    device = torch.device(args.device)
    model, meta = load_model_from_checkpoint(args.checkpoint, device=device)
    transform = build_transforms(int(meta["img_size"]), train=False)
    classes = list(meta["class_names"])

    img = Image.open(image_path)
    result = run_inference(img, model, transform, classes, device, topk=args.topk)
    result["model"] = {"arch": meta["arch"], "epoch": meta["epoch"], "img_size": meta["img_size"]}

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print(f"图片: {image_path}  ({img.width}x{img.height}, {img.mode})")
    print(f"模型: {meta['arch']} @ epoch {meta['epoch']}  (输入 {meta['img_size']}x{meta['img_size']})")
    print(f"预测结果: {result['label_zh']} / {result['label_en']}  置信度 {result['confidence']*100:.2f}%")
    print("Top-3:")
    for rank, item in enumerate(result["topk"], start=1):
        print(f"  {rank}. {item['zh']:<4} {item['en']:<18} {item['score']*100:6.2f}%")
    print(f"推理耗时(CPU 预处理后前向): {result['latency_ms']:.1f} ms")


if __name__ == "__main__":
    main()
