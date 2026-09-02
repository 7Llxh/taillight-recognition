# -*- coding: utf-8 -*-
"""生成尾灯特征训练集（ImageFolder，按 make_model 车型系列）。

数据源 VMMRdb（读 vmmr_series.json）。rear 车辆尾灯裁剪（部件检测器定位），作为尾灯库（增强）。
按 make_model 存 data/taillight_dataset/{train,val,test}/{make_model}/，文件名带 year。

用法：
    python make_taillight_dataset.py                                   # 全量
    python make_taillight_dataset.py --limit 50 --max-per-series 30    # 验证
    python make_taillight_dataset.py --series-file train_series.json --max-per-series 200
    python make_taillight_dataset.py --subset                          # 仅 >=SUBSET_MIN_IMGS 图系列
"""
import argparse
import json
import os
import random
import shutil
import sys

import cv2
import numpy as np
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import RAW_DIR, SERIES_FILE, SUBSET_MIN_IMGS
from detect_vehicle import (_get_model, MODEL_PATH, _filter_vehicle_boxes,
                             detect_taillights, crop_and_normalize)
from orientation import detect_orientation

OUT = os.path.join(HERE, "data", "taillight_dataset")
SEED = 42


def imread_unicode(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(p, img):
    cv2.imencode(os.path.splitext(p)[1], img)[1].tofile(p)


def parse_year(rel_path):
    dirname = rel_path.replace("\\", "/").split("/")[0]
    _, _, year = dirname.rpartition("_")
    return year if year.isdigit() else None


def extract_taillight_crops(img):
    """rear 车辆尾灯裁剪（部件检测器定位）。返回 [crop, ...]。"""
    h, w = img.shape[:2]
    res = _get_model(MODEL_PATH)(img, classes=[2, 5, 7], conf=0.4)[0]
    crops = []
    for box in _filter_vehicle_boxes(res.boxes, h, w):
        x1, y1, x2, y2 = box.xyxy[0].int().tolist()
        vcrop = img[y1:y2, x1:x2]
        if detect_orientation(vcrop)["view"] != "rear":
            continue  # 仅 rear 车辆提尾灯
        for t in detect_taillights(vcrop):
            tx1, ty1, tx2, ty2 = t["box"]
            tc = vcrop[ty1:ty2, tx1:tx2]
            if tc.size == 0:
                continue
            crops.append(crop_and_normalize(tc, 224))
    return crops


def main():
    ap = argparse.ArgumentParser(description="生成尾灯特征训练集（VMMRdb）")
    ap.add_argument("--limit", type=int, default=None, help="只取图片最多的 N 系列（验证用）")
    ap.add_argument("--max-per-series", type=int, default=None, help="每系列最多取 N 图（验证用）")
    ap.add_argument("--subset", action="store_true", help=f"仅 >={SUBSET_MIN_IMGS} 图系列")
    ap.add_argument("--include", default=None, help="额外指定系列（逗号分隔，如 audi_a4,bmw_328i）")
    ap.add_argument("--series-file", default=None, help="从 JSON 文件读系列列表（如 train_series.json）")
    args = ap.parse_args()

    with open(SERIES_FILE, encoding="utf-8") as f:
        series = json.load(f)
    items = sorted(series.items(), key=lambda kv: kv[1]["img_count"], reverse=True)
    if args.subset:
        items = [(m, e) for m, e in items if e["img_count"] >= SUBSET_MIN_IMGS]

    # 确定训练系列（优先级：--series-file > --include > --limit > 全量）
    if args.series_file:
        wanted = json.load(open(args.series_file, encoding="utf-8"))
        items = [(m, series[m]) for m in wanted if m in series]
        if args.include:  # --series-file + --include 额外加
            inc = [s.strip() for s in args.include.split(",")]
            existing = set(m for m, _ in items)
            for m in inc:
                if m in series and m not in existing:
                    items.append((m, series[m]))
    elif args.include:
        inc = [s.strip() for s in args.include.split(",")]
        if not args.limit:
            items = [(m, series[m]) for m in inc if m in series]
        else:
            items = items[:args.limit]
            existing = set(m for m, _ in items)
            for m in inc:
                if m in series and m not in existing:
                    items.append((m, series[m]))
    elif args.limit:
        items = items[:args.limit]
    print(f"系列数: {len(items)}  (series_file={args.series_file}, limit={args.limit}, include={args.include}, max_per_series={args.max_per_series})")

    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for sp in ("train", "val", "test"):
        os.makedirs(os.path.join(OUT, sp), exist_ok=True)

    random.seed(SEED)
    total = {"train": 0, "val": 0, "test": 0}
    manifest_rels = {"train": set(), "val": set(), "test": set()}
    for make_model, e in tqdm(items, desc="系列"):
        paths = e["img_paths"]
        if args.max_per_series:
            random.shuffle(paths)
            paths = paths[:args.max_per_series]
        crops = []  # [(crop, year, rel)]  rel=原图相对路径（裁剪级切分，同图多裁剪可能进不同split）
        for rel in paths:
            p = os.path.join(RAW_DIR, rel)
            img = imread_unicode(p)
            if img is None:
                continue
            year = parse_year(rel)
            for crop in extract_taillight_crops(img):
                crops.append((crop, year, rel))
        if not crops:
            continue
        random.shuffle(crops)
        n = len(crops)
        n_tr = int(n * 0.8)
        n_va = int(n * 0.1)
        splits = ["train"] * n_tr + ["val"] * n_va + ["test"] * (n - n_tr - n_va)
        split_rels = {"train": set(), "val": set(), "test": set()}
        for i, ((crop, year, rel), sp) in enumerate(zip(crops, splits)):
            d = os.path.join(OUT, sp, make_model)
            os.makedirs(d, exist_ok=True)
            yr = year if year else "unknown"
            imwrite_unicode(os.path.join(d, f"{make_model}__{yr}__{i:04d}.jpg"), crop)
            split_rels[sp].add(rel.replace("\\", "/"))
            total[sp] += 1
        for sp, rels in split_rels.items():
            manifest_rels[sp] |= rels

    # 原图级 split 清单：eval 排除 train 图用（防止检索到自己库内裁剪，准确率虚高）
    manifest = {
        "seed": SEED,
        "series": [m for m, _ in items],
        "max_per_series": args.max_per_series,
        "splits": {sp: sorted(manifest_rels[sp]) for sp in ("train", "val", "test")},
        "total_crops": total,
    }
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n尾灯数据集: {OUT}")
    for sp in ("train", "val", "test"):
        print(f"  {sp}: {total[sp]} 裁剪, {len(manifest_rels[sp])} 原图")


if __name__ == "__main__":
    main()
