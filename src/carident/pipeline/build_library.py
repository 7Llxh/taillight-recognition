# -*- coding: utf-8 -*-
"""建库程序（F7/F9）。尾灯特征库构建 / 增量追加。

用训练好的嵌入网络对训练集提取特征，构建 FAISS 索引 + 元数据。
维度从权重自动推断；meta 记录 light_type / source / dim / samples_per_class。

用法:
    python build_library.py taillight                    # 全量重建
    python build_library.py taillight --append \
        --data-dir <只含新车型裁剪的目录>                  # 增量追加（不重训）
输出 data/features/{name}_index.faiss + {name}_meta.json。
"""
import argparse
import collections
import glob
import json
import os
import sys

import cv2
import faiss
import numpy as np
import torch

from carident.models.embedder import load_embedder, extract_features
from carident.models.faiss_index import build_faiss_index, save_index, save_meta, load_index, load_meta
from carident.paths import PROJECT_ROOT

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def imread_unicode(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def parse_name(fname):
    """从文件名解析 year 与 light_type。

    新格式: {series}__{year}__{light_type}__{idx}.jpg
    旧格式: {series}__{year}__{idx}.jpg
    """
    parts = fname.split("__")
    yr = parts[1] if len(parts) >= 2 else ""
    year = yr if (yr and yr != "unknown" and yr.isdigit()) else None
    light_type = parts[2] if len(parts) >= 4 else "taillight"
    return year, light_type


def collect(data_dir):
    items = []
    for model_dir in sorted(glob.glob(os.path.join(data_dir, "*"))):
        if not os.path.isdir(model_dir):
            continue
        series = os.path.basename(model_dir)
        for p in sorted(glob.glob(os.path.join(model_dir, "*.jpg"))):
            img = imread_unicode(p)
            if img is None:
                continue
            year, light_type = parse_name(os.path.splitext(os.path.basename(p))[0])
            items.append((img, series, p, year, light_type))
    return items


def main():
    ap = argparse.ArgumentParser(description="构建/追加尾灯特征库")
    ap.add_argument("name", nargs="?", default="taillight")
    ap.add_argument("--data-dir", default=None,
                    help="裁剪图目录（默认 data/{name}_dataset/train）")
    ap.add_argument("--weights", default=None,
                    help="嵌入网络权重（默认 runs/embedder/{name}/best.pt）")
    ap.add_argument("--out-dir", default=None, help="输出目录（默认 data/features）")
    ap.add_argument("--dataset-manifest", default=None,
                    help="数据集 manifest（用于读取 source；默认 data/{name}_dataset/manifest.json）")
    ap.add_argument("--append", action="store_true",
                    help="追加到已有索引（--data-dir 最好是只含新样本的目录；会按 sample_path 去重）")
    args = ap.parse_args()

    DATA = args.data_dir or os.path.join(PROJECT_ROOT, "data", f"{args.name}_dataset", "train")
    WEIGHTS = args.weights or os.path.join(PROJECT_ROOT, "runs", "embedder", args.name, "best.pt")
    OUT_DIR = args.out_dir or os.path.join(PROJECT_ROOT, "data", "features")
    DS_MANIFEST = args.dataset_manifest or os.path.join(
        PROJECT_ROOT, "data", f"{args.name}_dataset", "manifest.json")
    INDEX_PATH = os.path.join(OUT_DIR, f"{args.name}_index.faiss")
    META_PATH = os.path.join(OUT_DIR, f"{args.name}_meta.json")

    if not os.path.exists(WEIGHTS):
        print(f"权重不存在: {WEIGHTS}，先训练: python train_embedder.py {args.name}")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    model = load_embedder(WEIGHTS, device=DEVICE)
    dim = getattr(model, "embed_dim", None)

    series_meta = {}
    if os.path.exists(DS_MANIFEST):
        try:
            with open(DS_MANIFEST, encoding="utf-8") as f:
                series_meta = json.load(f).get("series_meta", {})
        except Exception:
            pass

    items = collect(DATA)
    print(f"[{args.name}] device={DEVICE}  dim={dim}  候选样本: {len(items)}")

    old_meta = []
    index = None
    if args.append and os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
        index = load_index(INDEX_PATH)
        old_meta = load_meta(META_PATH)
        existing = {m.get("sample_path") for m in old_meta}
        before = len(items)
        items = [it for it in items if it[2] not in existing]
        print(f"[append] 已有 {len(old_meta)} 条，跳过已入库 {before-len(items)} 条，新增 {len(items)} 条")
        if not items:
            print("没有新样本，结束。")
            return
    elif args.append:
        print("[append] 未找到已有索引，改为全量重建")

    if not items:
        print("没有可入库样本，结束。")
        return

    feats = extract_features(model, [it[0] for it in items], device=DEVICE)
    if feats.shape[1] != (dim or feats.shape[1]):
        print(f"[警告] 特征维度 {feats.shape[1]} 与模型维度 {dim} 不一致")

    start_id = len(old_meta)
    new_meta = []
    for i, (crop, series, p, year, light_type) in enumerate(items):
        entry = {
            "id": start_id + i,
            "model_series": series,
            "sample_path": p,
            "year": year,
            "view": "rear",
            "light_type": light_type,
            "dim": int(feats.shape[1]),
            "source": (series_meta.get(series) or {}).get("source", ""),
        }
        if args.name == "taillight":
            from carident.models.detect_vehicle import _judge_lit
            is_lit, v_mean = _judge_lit(crop)
            entry["lit_status"] = bool(is_lit)
            entry["v_mean"] = round(v_mean, 1)
        else:
            entry["lit_status"] = None
            entry["v_mean"] = None
        new_meta.append(entry)

    all_meta = old_meta + new_meta
    counts = collections.Counter(m["model_series"] for m in all_meta)
    for m in all_meta:
        m["samples_per_class"] = counts[m["model_series"]]

    if args.append and index is not None:
        if index.d != feats.shape[1]:
            raise SystemExit(f"维度不一致：现有索引 {index.d} 维，新特征 {feats.shape[1]} 维；"
                             f"换维度必须全量重建，不能 append。")
        faiss.normalize_L2(feats)
        index.add(np.ascontiguousarray(feats, dtype=np.float32))
    else:
        index = build_faiss_index(feats)

    save_index(index, INDEX_PATH)
    save_meta(all_meta, META_PATH)
    lit_n = sum(1 for m in new_meta if m.get("lit_status"))
    light_counts = collections.Counter(m["light_type"] for m in new_meta)
    print(f"[{args.name}] 特征库已写入: {INDEX_PATH}  总样本 {len(all_meta)}  "
          f"本次新增 {len(new_meta)}  维度 {feats.shape[1]}")
    print(f"  本次亮灯 {lit_n} / 灭灯 {len(new_meta)-lit_n}  灯类别 {dict(light_counts)}")


if __name__ == "__main__":
    main()
