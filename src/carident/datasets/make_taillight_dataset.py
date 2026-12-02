# -*- coding: utf-8 -*-
"""生成尾灯特征训练集（ImageFolder，按车型系列）。

数据源支持多个系列清单（旧 VMMRdb + 新 sina 可合并），每个清单可指定自己的根目录：
    --series-manifest "data/vmmr_series.json=data/raw"
    --series-manifest "data/new_series.json=E:/数据集"

流程：车辆检测 → 朝向筛 rear → 部件检测器裁 3 类车尾灯 → 归一化 224。
按 make_model 存 data/taillight_dataset/{train,val,test}/{make_model}/，
文件名 {系列}__{年份}__{灯类别}__{序号}.jpg（年份解析不到时写 unknown）。

切分：**原图级** 8:1:1（同一原图的所有裁剪只进一个 split），manifest.json 记录原图级 split。

用法：
    python make_taillight_dataset.py                                   # 全量（默认清单）
    python make_taillight_dataset.py --limit 50 --max-per-series 30    # 验证
    python make_taillight_dataset.py --series-file data/pilot_series.json \
        --series-manifest "data/new_series.json=E:/数据集" --max-per-series 200
"""
import argparse
import json
import os
import random
import shutil
import sys
from collections import defaultdict

import cv2
import numpy as np
from tqdm import tqdm

from carident.config import SUBSET_MIN_IMGS
from carident.models.detect_vehicle import (_get_model, MODEL_PATH, _filter_vehicle_boxes,
                            detect_rear_lights, crop_and_normalize)
from carident.models.orientation import detect_orientation
from carident.paths import PROJECT_ROOT

OUT_DEFAULT = os.path.join(PROJECT_ROOT, "data", "taillight_dataset")
MANIFEST_DEFAULT = os.path.join(PROJECT_ROOT, "data", "vmmr_series.json")
RAW_DEFAULT = os.path.join(PROJECT_ROOT, "data", "raw")
SEED = 42
DEFAULT_LIGHTS = "taillight,bumper_light,high_mount_stop"


def imread_unicode(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(p, img):
    cv2.imencode(os.path.splitext(p)[1], img)[1].tofile(p)


def parse_year(rel_path):
    """从原图相对路径的第一级目录解析年份；解析不到返回 None。

    旧 VMMRdb: {make_model}_{year}/...；新 sina: {系列}/n.jpg（无年份）。
    """
    dirname = rel_path.replace("\\", "/").split("/")[0]
    _, _, year = dirname.rpartition("_")
    return year if year.isdigit() else None


def extract_rear_light_crops(img, light_types, min_area_ratio=0.0,
                             min_vehicle_ratio=0.03, all_vehicles=False,
                             trust_rear=False):
    """rear 车辆内裁 3 类车尾灯。返回 [(crop, light_type)]。

    min_vehicle_ratio: 车辆框占图面积下限，过滤内饰/背景车（默认 3%）。
    all_vehicles: 默认只处理最大车辆（主车），避免背景车产生噪声裁剪。
    trust_rear: v2 清单已用多证据门控确认 rear，跳过旧朝向模型复检。
    """
    h, w = img.shape[:2]
    res = _get_model(MODEL_PATH)(img, classes=[2], conf=0.4, verbose=False)[0]
    boxes = _filter_vehicle_boxes(res.boxes, h, w)
    img_area = max(h * w, 1)
    boxes = [
        b for b in boxes
        if ((b.xyxy[0][2] - b.xyxy[0][0]) * (b.xyxy[0][3] - b.xyxy[0][1])) / img_area >= min_vehicle_ratio
    ]
    if not all_vehicles and boxes:
        boxes = [max(boxes, key=lambda b: (b.xyxy[0][2] - b.xyxy[0][0]) * (b.xyxy[0][3] - b.xyxy[0][1]))]
    crops = []
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].int().tolist()
        vcrop = img[y1:y2, x1:x2]
        if vcrop.size == 0 or (not trust_rear and detect_orientation(vcrop)["view"] != "rear"):
            continue  # 仅 rear 车辆提尾灯；v2 trusted 清单跳过旧朝向复检
        vc_area = max((x2 - x1) * (y2 - y1), 1)
        for t in detect_rear_lights(vcrop):
            if t["cls"] not in light_types:
                continue
            tx1, ty1, tx2, ty2 = t["box"]
            if min_area_ratio > 0:
                area = (tx2 - tx1) * (ty2 - ty1)
                if area / vc_area < min_area_ratio:
                    continue
            tc = vcrop[ty1:ty2, tx1:tx2]
            if tc.size == 0:
                continue
            crops.append((crop_and_normalize(tc, 224), t["cls"]))
    return crops


def load_manifests(specs, default_root):
    """解析 --series-manifest 列表，返回 [(root, {series: entry})]。"""
    out = []
    for spec in specs:
        if "=" in spec:
            path, root = spec.rsplit("=", 1)
        else:
            path, root = spec, default_root
        with open(path, encoding="utf-8") as f:
            out.append((os.path.abspath(root), json.load(f)))
    return out


def main():
    ap = argparse.ArgumentParser(description="生成尾灯特征训练集")
    ap.add_argument("--raw-root", default=RAW_DEFAULT,
                    help="默认图片根目录（--series-manifest 未显式给 root 时使用）")
    ap.add_argument("--series-manifest", action="append", default=None,
                    help="清单路径，可重复；支持 'path=root' 指定该清单的根目录")
    ap.add_argument("--out-dir", default=OUT_DEFAULT)
    ap.add_argument("--limit", type=int, default=None, help="只取图片最多的 N 系列（验证用）")
    ap.add_argument("--max-per-series", type=int, default=None, help="每系列最多取 N 张原图（验证用）")
    ap.add_argument("--subset", action="store_true", help=f"仅 >={SUBSET_MIN_IMGS} 图系列")
    ap.add_argument("--include", default=None, help="额外指定系列（逗号分隔）")
    ap.add_argument("--series-file", default=None, help="从 JSON list 读系列列表")
    ap.add_argument("--light-types", default=DEFAULT_LIGHTS,
                    help="使用哪些灯类别（逗号分隔），默认 3 类全用")
    ap.add_argument("--min-area-ratio", type=float, default=0.0,
                    help="尾灯框/车辆框面积比下限（0=不过滤）")
    ap.add_argument("--min-vehicle-ratio", type=float, default=0.03,
                    help="车辆框占图面积下限（过滤内饰/背景车；默认 0.03）")
    ap.add_argument("--trust-manifest", action="store_true",
                    help="清单已由 v2 门控确认 rear，跳过旧朝向模型复检")
    ap.add_argument("--all-vehicles", action="store_true",
                    help="处理所有车辆（默认只处理最大的主车）")
    args = ap.parse_args()

    specs = args.series_manifest or [MANIFEST_DEFAULT]
    manifests = load_manifests(specs, args.raw_root)
    light_types = {s.strip() for s in args.light_types.split(",") if s.strip()}

    # 合并所有清单（同名系列以先出现的为准）
    all_items = []  # (series, entry, root)
    seen = set()
    for root, man in manifests:
        for m, e in man.items():
            if m in seen:
                continue
            seen.add(m)
            all_items.append((m, e, root))
    items = all_items
    if args.subset:
        items = [(m, e, r) for m, e, r in items if e.get("img_count", 0) >= SUBSET_MIN_IMGS]

    # 选择逻辑：--series-file > --include > --limit > 全量
    def by_count(lst):
        return sorted(lst, key=lambda t: t[1].get("img_count", 0), reverse=True)

    if args.series_file:
        wanted = set(json.load(open(args.series_file, encoding="utf-8")))
        items = [(m, e, r) for m, e, r in items if m in wanted]
        if args.include:
            inc = [s.strip() for s in args.include.split(",") if s.strip()]
            existing = {m for m, _, _ in items}
            for m, e, r in all_items:
                if m in inc and m not in existing:
                    items.append((m, e, r)); existing.add(m)
    elif args.include:
        inc = [s.strip() for s in args.include.split(",") if s.strip()]
        if not args.limit:
            items = [(m, e, r) for m, e, r in items if m in inc]
        else:
            items = by_count(items)[:args.limit]
            existing = {m for m, _, _ in items}
            for m, e, r in all_items:
                if m in inc and m not in existing:
                    items.append((m, e, r)); existing.add(m)
    elif args.limit:
        items = by_count(items)[:args.limit]

    print(f"清单 {len(manifests)} 个，系列 {len(items)} 个；灯类别 {sorted(light_types)}")
    print(f"  raw roots: {[r for r, _ in manifests]}")
    print(f"  out: {args.out_dir}")

    if os.path.exists(args.out_dir):
        shutil.rmtree(args.out_dir)
    for sp in ("train", "val", "test"):
        os.makedirs(os.path.join(args.out_dir, sp), exist_ok=True)

    random.seed(SEED)
    total = {"train": 0, "val": 0, "test": 0}
    manifest_rels = {"train": set(), "val": set(), "test": set()}
    crop_to_image = {}
    series_done = []
    series_meta = {}  # 系列 -> {source, root}，供 build_library 写 meta
    for make_model, e, root in tqdm(items, desc="系列"):
        paths = list(e.get("img_paths", []))
        if args.max_per_series:
            random.shuffle(paths)
            paths = paths[:args.max_per_series]

        # 按原图分组：{rel: [(crop, year, light_type)]}
        crops_by_image = defaultdict(list)
        for rel in paths:
            p = os.path.join(root, rel.replace("/", os.sep))
            img = imread_unicode(p)
            if img is None:
                continue
            year = parse_year(rel)
            for crop, light_type in extract_rear_light_crops(
                    img, light_types, args.min_area_ratio,
                    args.min_vehicle_ratio, args.all_vehicles,
                    trust_rear=args.trust_manifest and bool(e.get("trusted"))):
                crops_by_image[rel].append((crop, year, light_type))
        if not crops_by_image:
            continue

        # 原图级 8:1:1；每系列至少留 1 张 val、1 张 test（少样本系列也能被评估）
        img_list = list(crops_by_image.keys())
        random.shuffle(img_list)
        n = len(img_list)
        if n >= 3:
            n_va = max(1, int(round(n * 0.1)))
            n_te = max(1, int(round(n * 0.1)))
            n_tr = n - n_va - n_te
            if n_tr < 1:
                n_tr, n_va = 1, 1
                n_te = n - 2
        else:
            n_tr = max(1, n - 1)
            n_va = 0
            n_te = n - n_tr
        split_of = {}
        for i, rel in enumerate(img_list):
            split_of[rel] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")

        idx = 0
        for rel in img_list:
            sp = split_of[rel]
            d = os.path.join(args.out_dir, sp, make_model)
            os.makedirs(d, exist_ok=True)
            for crop, year, light_type in crops_by_image[rel]:
                yr = year if year else "unknown"
                name = f"{make_model}__{yr}__{light_type}__{idx:04d}.jpg"
                imwrite_unicode(os.path.join(d, name), crop)
                crop_to_image[name] = rel.replace("\\", "/")
                idx += 1
                total[sp] += 1
            # 存绝对路径：合并多个 raw root 时 eval 仍能正确排除库内图
            manifest_rels[sp].add(os.path.abspath(os.path.join(root, rel)).replace("\\", "/"))
        series_done.append(make_model)
        series_meta[make_model] = {"source": e.get("source", ""), "root": root}

    manifest = {
        "seed": SEED,
        "series": series_done,
        "series_meta": series_meta,
        "max_per_series": args.max_per_series,
        "light_types": sorted(light_types),
        "splits": {sp: sorted(manifest_rels[sp]) for sp in ("train", "val", "test")},
        "crop_to_image": crop_to_image,
        "total_crops": total,
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n尾灯数据集: {args.out_dir}")
    for sp in ("train", "val", "test"):
        print(f"  {sp}: {total[sp]} 裁剪, {len(manifest_rels[sp])} 原图")


if __name__ == "__main__":
    main()
