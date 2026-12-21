"""FruitVision Web 服务（FastAPI）：加载 models/best_model.pth，提供实时推理接口并托管前端页面。

启动：
    python src/app.py            # 等价于 uvicorn app:app --host 127.0.0.1 --port 8000
    浏览器访问 http://127.0.0.1:8000
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from model import build_transforms, count_parameters, load_model_from_checkpoint
from predict import run_inference

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"
MODEL_DIR = ROOT / "models"
CONFIG_PATH = MODEL_DIR / "model_config.json"
CHECKPOINT_PATH = MODEL_DIR / "best_model.pth"
SAMPLES_DIR = ROOT / "dataset" / "samples"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PIXELS = 40_000_000  # 约 6000 x 6000，防止解压炸弹
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

# ----------------------------------------------------------------------------
# 启动时加载模型：模型或配置缺失时直接抛错，让服务拒绝启动并在日志中说明原因
# ----------------------------------------------------------------------------
if not CHECKPOINT_PATH.exists():
    raise RuntimeError(f"模型文件不存在: {CHECKPOINT_PATH}，请先运行训练脚本生成 best_model.pth")
if not CONFIG_PATH.exists():
    raise RuntimeError(f"模型配置文件不存在: {CONFIG_PATH}，请先运行 E3 训练生成 model_config.json")

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    MODEL_CONFIG: dict = json.load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL, CKPT_META = load_model_from_checkpoint(CHECKPOINT_PATH, device=DEVICE)
TRANSFORM = build_transforms(int(MODEL_CONFIG["img_size"]), train=False)
CLASSES: list[str] = list(MODEL_CONFIG["classes"])
CLASS_SET = set(CLASSES)
TOTAL_PARAMS, _ = count_parameters(MODEL)
MODEL_LOADED_AT = time.strftime("%Y-%m-%d %H:%M:%S")

app = FastAPI(title="FruitVision API", version=MODEL_CONFIG.get("version", "v1.0"))
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": MODEL_CONFIG["model_name"],
        "version": MODEL_CONFIG.get("version", "v1.0"),
        "device": str(DEVICE),
    }


@app.get("/model-info")
def model_info():
    classes_detail = [
        {"key": c, "en": MODEL_CONFIG["display_names"][c]["en"], "zh": MODEL_CONFIG["display_names"][c]["zh"]}
        for c in CLASSES
    ]
    return {
        "model_name": MODEL_CONFIG["model_name"],
        "arch": MODEL_CONFIG["arch"],
        "version": MODEL_CONFIG.get("version", "v1.0"),
        "description": "基于 PyTorch 迁移学习（ResNet18）训练的六类水果图像分类模型",
        "num_classes": len(CLASSES),
        "classes": classes_detail,
        "img_size": int(MODEL_CONFIG["img_size"]),
        "input_size": MODEL_CONFIG["input_size"],
        "normalize": MODEL_CONFIG.get("normalize", "ImageNet mean/std"),
        "param_count": int(MODEL_CONFIG.get("param_count", TOTAL_PARAMS)),
        "param_count_m": round(TOTAL_PARAMS / 1e6, 2),
        "best_epoch": MODEL_CONFIG.get("best_epoch"),
        "best_val_acc": MODEL_CONFIG.get("best_val_acc"),
        "best_val_f1": MODEL_CONFIG.get("best_val_f1"),
        "trained_at": MODEL_CONFIG.get("trained_at"),
        "loss": MODEL_CONFIG.get("loss"),
        "optimizer": MODEL_CONFIG.get("optimizer"),
        "device": str(DEVICE),
        "torch_version": torch.__version__,
        "checkpoint": "models/best_model.pth",
        "dataset": MODEL_CONFIG.get("dataset", "Fruit-360 subset (6 classes)"),
        "model_loaded_at": MODEL_LOADED_AT,
    }


def _predict_upload(file: UploadFile) -> dict:
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=415,
            detail="不支持的文件类型：仅支持 JPG / JPEG / PNG / WEBP 格式的图片",
        )
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="上传的文件为空，请重新选择图片")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="图片超过 10 MB 大小限制，请压缩或换一张图片")

    try:
        Image.MAX_IMAGE_PIXELS = MAX_PIXELS
        img = Image.open(io.BytesIO(data))
        img_format = (img.format or "").upper()
        img.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="无法解析该图片，文件可能已损坏或扩展名与实际格式不符")
    except Image.DecompressionBombWarning:
        raise HTTPException(status_code=413, detail="图片分辨率过大，请压缩后重试")

    if img_format not in ALLOWED_FORMATS:
        raise HTTPException(status_code=415, detail=f"不支持的图片真实格式: {img_format or '未知'}")
    if img.width < 16 or img.height < 16:
        raise HTTPException(status_code=400, detail="图片尺寸过小（至少 16x16 像素）")
    if img.width * img.height > MAX_PIXELS:
        raise HTTPException(status_code=413, detail="图片分辨率过大，请压缩到 4000 万像素以内")

    width, height = img.width, img.height
    t0 = time.perf_counter()
    result = run_inference(img, MODEL, TRANSFORM, CLASSES, DEVICE, topk=3)
    total_ms = (time.perf_counter() - t0) * 1000.0

    top3_zh = []
    for item in result["topk"]:
        top3_zh.append(
            {"class": item["key"], "label_en": item["en"], "label_zh": item["zh"], "score": item["score"]}
        )

    hint = None
    if result["confidence"] < 0.65:
        hint = "模型置信度偏低，结果仅供参考，建议更换清晰、光线充足的图片或人工确认"
    elif result["confidence"] < 0.85:
        hint = "置信度一般，可结合 Top-3 结果人工复核"

    return {
        "success": True,
        "prediction": result["prediction"],
        "label_en": result["label_en"],
        "label_zh": result["label_zh"],
        "confidence": result["confidence"],
        "top3": top3_zh,
        "latency_ms": round(total_ms, 2),
        "model_latency_ms": result["latency_ms"],
        "preprocess_ms": round(max(total_ms - result["latency_ms"], 0.0), 2),
        "hint": hint,
        "model_name": MODEL_CONFIG["model_name"],
        "model_version": MODEL_CONFIG.get("version", "v1.0"),
        "input_size": f"{img.width}x{img.height}",
        "input_bytes": len(data),
        "model": f"{MODEL_CONFIG['arch']} / {int(MODEL_CONFIG['img_size'])}x{int(MODEL_CONFIG['img_size'])} / ImageNet normalize",
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    return _predict_upload(file)


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"success": False, "detail": exc.detail})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc: Exception):
    print(f"[ERROR] 未处理异常 {request.method} {request.url.path}: {exc!r}", file=sys.stderr, flush=True)
    return JSONResponse(status_code=500, content={"success": False, "detail": "服务器内部错误，请查看服务端日志"})


# 静态资源：前端样式/脚本 与 数据集样例图（仅用于页面示例展示）
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
