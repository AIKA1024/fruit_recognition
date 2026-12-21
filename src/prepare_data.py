"""从 Fruit-360（HuggingFace 镜像 parquet）构建六类平衡子集，并完成 train/val/test 独立划分。

用法：
    python src/prepare_data.py \
        --train-parquet .cache/fruits360/train.parquet \
        --test-parquet  .cache/fruits360/test.parquet

说明：
- 原始数据来自 Fruit-360（113 类，官方已划分 train / test）；
- 本脚本只取 6 个类别；每类从官方 train 中取 180 张，再按 144 / 36 切分为本项目的 train / val，
  每类从官方 test 中取 60 张作为本项目的 test（官方 test 不参与任何训练或调参）；
- 所有划分按文件 SHA-1 去重，避免同一张图（或同一字节内容）跨集合泄漏；
- 结果写入 dataset/train|val|test/<class>/*.jpg、dataset/dataset_manifest.csv、
  dataset/stats.json 与 dataset/samples/（12 张带类别标记的样例图）。
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

from class_info import CLASSES, DISPLAY, SOURCE_LABEL

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
PROJECT_ROOT = ROOT.parent

PER_CLASS_TRAIN = 144
PER_CLASS_VAL = 36
PER_CLASS_TEST = 60
SEED = 42
SAMPLE_PER_CLASS = 2


def extract_image_bytes(cell) -> bytes:
    """兼容 HF parquet 的 Image 列（dict{'bytes','path'}）或裸 bytes。"""
    if isinstance(cell, dict):
        if cell.get("bytes") is not None:
            return cell["bytes"]
        if cell.get("path"):
            return Path(cell["path"]).read_bytes()
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    raise TypeError(f"无法识别的图像列类型: {type(cell)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-parquet", default=str(PROJECT_ROOT / ".cache/fruits360/train.parquet"))
    parser.add_argument("--test-parquet", default=str(PROJECT_ROOT / ".cache/fruits360/test.parquet"))
    args = parser.parse_args()

    train_df = pd.read_parquet(args.train_parquet)
    test_df = pd.read_parquet(args.test_parquet)
    print("parquet columns:", list(train_df.columns), "| train rows:", len(train_df), "test rows:", len(test_df))
    label_col = "label"
    image_col = "image"

    # 读取标签名表（HF 将 ClassLabel.names 写在 schema 元数据 huggingface 字段里）
    import pyarrow.parquet as pq

    schema = pq.read_schema(args.train_parquet)
    hf_meta = json.loads(schema.metadata[b"huggingface"].decode("utf-8"))
    label_names = hf_meta["info"]["features"][label_col]["names"]
    if not isinstance(label_names, list) or len(label_names) < 10:
        raise RuntimeError("无法从 parquet 元数据读取标签名列表")
    name_to_id = {name: i for i, name in enumerate(label_names)}
    print("num source labels:", len(label_names))

    # 清理旧输出（仅限脚本自己生成的 dataset 子目录）
    for sub in ("train", "val", "test", "samples"):
        p = DATASET_DIR / sub
        if p.exists():
            shutil.rmtree(p)
    for sub in ("train", "val", "test", "samples"):
        (DATASET_DIR / sub).mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    seen_hashes: set[str] = set()
    manifest_rows: list[dict] = []
    manifest_hash: dict[str, str] = {}
    stats = {
        "source": {
            "name": "Fruit-360 subset (6 classes) via HuggingFace dataset PedroSampaio/fruits-360",
            "url": "https://huggingface.co/datasets/PedroSampaio/fruits-360",
            "original": "Fruit-360, Horea Muresan & Mihai Oltean, https://github.com/Horea94/Fruit-Images-Dataset",
            "license_note": "HF 镜像标注 license: mit；原始 Fruit-360 为研究用途数据集，本项目仅用于课程学习，不用于商业用途。",
            "train_parquet_sha256": hashlib.sha256(Path(args.train_parquet).read_bytes()).hexdigest(),
            "test_parquet_sha256": hashlib.sha256(Path(args.test_parquet).read_bytes()).hexdigest(),
            "official_train_rows": int(len(train_df)),
            "official_test_rows": int(len(test_df)),
        },
        "selection": {
            "classes": CLASSES,
            "per_class": {"train": PER_CLASS_TRAIN, "val": PER_CLASS_VAL, "test": PER_CLASS_TEST},
            "rule": "每类从官方 train 随机取 180 张，按 144/36 切成 train/val；每类从官方 test 随机取 60 张作为 test；按 SHA-1 去重",
            "seed": SEED,
            "source_label_ids": {c: int(name_to_id[SOURCE_LABEL[c]]) for c in CLASSES},
        },
        "source_class_counts": {},
        "final_counts": {},
        "dropped": {"corrupted": 0, "duplicate": 0},
    }

    for cls in CLASSES:
        src_label = SOURCE_LABEL[cls]
        lid = name_to_id[src_label]
        tr_part = train_df[train_df[label_col] == lid].reset_index(drop=True)
        te_part = test_df[test_df[label_col] == lid].reset_index(drop=True)
        stats["source_class_counts"][cls] = {"official_train": int(len(tr_part)), "official_test": int(len(te_part))}

        def sample_rows(df: pd.DataFrame, need: int, source_split: str) -> list[tuple[int, bytes, Image.Image]]:
            idxs = list(range(len(df)))
            rng.shuffle(idxs)
            picked = []
            for idx in idxs:
                if len(picked) >= need:
                    break
                raw = extract_image_bytes(df.at[idx, image_col])
                sha = hashlib.sha1(raw).hexdigest()
                if sha in seen_hashes:
                    stats["dropped"]["duplicate"] += 1
                    continue
                try:
                    img = Image.open(io.BytesIO(raw))
                    img.load()
                    img = img.convert("RGB")
                except Exception:
                    stats["dropped"]["corrupted"] += 1
                    continue
                seen_hashes.add(sha)
                picked.append((int(df.at[idx, "index"]) if "index" in df.columns else idx, raw, img))
                picked[-1] = (*picked[-1], sha, source_split)
            if len(picked) < need:
                raise RuntimeError(f"{cls} {source_split} 可用图片不足: {len(picked)} < {need}")
            return picked

        pool = sample_rows(tr_part, PER_CLASS_TRAIN + PER_CLASS_VAL, "official_train")
        test_pool = sample_rows(te_part, PER_CLASS_TEST, "official_test")
        splits = {
            "train": pool[:PER_CLASS_TRAIN],
            "val": pool[PER_CLASS_TRAIN:PER_CLASS_TRAIN + PER_CLASS_VAL],
            "test": test_pool,
        }
        for split, items in splits.items():
            out_dir = DATASET_DIR / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for n, (src_idx, raw, img, sha, _src_split) in enumerate(items, start=1):
                fname = f"{cls}_{n:04d}.jpg"
                out_path = out_dir / fname
                img.save(out_path, format="JPEG", quality=95)
                manifest_rows.append(
                    {
                        "split": split,
                        "class_key": cls,
                        "class_en": DISPLAY[cls]["en"],
                        "class_zh": DISPLAY[cls]["zh"],
                        "filename": f"{split}/{cls}/{fname}",
                        "source_split": _src_split,
                        "source_label": src_label,
                        "source_row_index": src_idx,
                        "sha1": sha,
                        "width": img.width,
                        "height": img.height,
                        "size_bytes": out_path.stat().st_size,
                    }
                )
                manifest_hash[f"{split}/{cls}/{fname}"] = sha

        # 样例图：每类从 test 取 2 张（未参与训练/验证；网页点击样例即为对未见样本的真实推理）
        for n in range(SAMPLE_PER_CLASS):
            src = DATASET_DIR / "test" / cls / f"{cls}_{n + 1:04d}.jpg"
            dst = DATASET_DIR / "samples" / f"sample_{CLASSES.index(cls) + 1:02d}_{cls}_{n + 1}.jpg"
            shutil.copyfile(src, dst)

    # 泄漏检查：同一 SHA-1 不允许出现在不同 split
    split_of_hash: dict[str, set[str]] = defaultdict(set)
    for (rel, sha), row in zip(manifest_hash.items(), manifest_rows):
        split_of_hash[sha].add(row["split"])
    leaks = [h for h, s in split_of_hash.items() if len(s) > 1]
    assert not leaks, f"发现跨集合重复图片: {leaks[:5]}"
    assert len(set(r["sha1"] for r in manifest_rows)) == len(manifest_rows), "划分内存在重复图片"

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(DATASET_DIR / "dataset_manifest.csv", index=False, encoding="utf-8-sig")
    stats["final_counts"] = {
        split: dict(Counter(manifest[manifest["split"] == split]["class_key"])) for split in ("train", "val", "test")
    }
    stats["final_totals"] = {split: int((manifest["split"] == split).sum()) for split in ("train", "val", "test")}
    stats["total_images"] = int(len(manifest))
    stats["leakage_check"] = "passed: 0 duplicate sha1 across splits"
    with open(DATASET_DIR / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("final totals:", stats["final_totals"], "| total:", stats["total_images"])
    for split in ("train", "val", "test"):
        print(f"  {split}:", stats["final_counts"][split])


if __name__ == "__main__":
    main()
