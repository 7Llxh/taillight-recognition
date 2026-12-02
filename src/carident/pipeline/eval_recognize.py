# -*- coding: utf-8 -*-
"""批量评估端到端识别准确率。

跑尾灯库内系列的图，统计 top1 准确率、未识别尾灯率、per-series 效果。
默认排除 manifest 里 train split 的原图（防止检索到自己导致准确率虚高）。

用法:
    python eval_recognize.py                                   # 每系列测试 20 张
    python eval_recognize.py --n 50 --seed 123                 # 每系列 50 张
    python eval_recognize.py --raw-root "E:/数据集" \
        --series-manifest data/new_series.json --n 5           # 新数据集
"""
import argparse
import contextlib
import csv
import glob
import io
import json
import os
import random
import sys

from carident.pipeline.recognize import recognize
from carident.paths import PROJECT_ROOT

TL_META = os.environ.get("TL_META", os.path.join(PROJECT_ROOT, "data", "features", "taillight_meta.json"))
DATASET_MANIFEST = os.path.join(PROJECT_ROOT, "data", "taillight_dataset", "manifest.json")
SERIES_MANIFEST_DEFAULT = os.path.join(PROJECT_ROOT, "data", "vmmr_series.json")
RAW_DEFAULT = os.path.join(PROJECT_ROOT, "data", "raw")
EVAL_OUT = os.path.join(PROJECT_ROOT, "data", "eval_outputs")
EXTS = (".jpg", ".jpeg", ".png", ".webp")


def norm(p):
    return os.path.abspath(p).replace("\\", "/")


def load_excluded(spec, raw_root, manifest_path=DATASET_MANIFEST):
    """读数据集 manifest，返回排除的原图绝对路径集合。"""
    if spec.lower() == "none":
        return set()
    try:
        with open(manifest_path, encoding="utf-8") as f:
            mf = json.load(f)
    except FileNotFoundError:
        print(f"[警告] 未找到 {manifest_path}，无法排除库内图，准确率会虚高！")
        return set()
    excluded = set()
    for sp in (s.strip() for s in spec.split(",")):
        if not sp:
            continue
        for item in mf["splits"].get(sp, []):
            # 新 manifest 存绝对路径；旧 manifest 存相对 raw_root 的路径
            p = item if os.path.isabs(item) else os.path.join(raw_root, item)
            excluded.add(norm(p))
    return excluded


def find_images(series, entry, raw_root):
    """优先用系列清单的 img_paths，否则递归扫描目录。"""
    if entry and entry.get("img_paths"):
        return [os.path.join(raw_root, p) for p in entry["img_paths"]]
    d = os.path.join(raw_root, series)
    return [p for p in glob.glob(os.path.join(d, "**", "*"), recursive=True)
            if os.path.isfile(p) and p.lower().endswith(EXTS)]


def box_area(r):
    b = r.get("box", [0, 0, 0, 0])
    return (b[2] - b[0]) * (b[3] - b[1])


def main():
    ap = argparse.ArgumentParser(description="批量评估端到端识别准确率")
    ap.add_argument("--n", type=int, default=20, help="每系列测试图数（默认20）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（默认42）")
    ap.add_argument("--exclude-splits", default="train",
                    help="排除这些 split 的原图（默认train；none 不排除）")
    ap.add_argument("--raw-root", default=RAW_DEFAULT, help="图片根目录")
    ap.add_argument("--series-manifest", default=SERIES_MANIFEST_DEFAULT,
                    help="系列清单（dict）")
    ap.add_argument("--series-file", default=None,
                    help="JSON list，只评估这些系列")
    ap.add_argument("--dataset-manifest", default=DATASET_MANIFEST,
                    help="训练集 manifest（用于排除库内原图）")
    ap.add_argument("--meta", default=TL_META, help="特征库 meta（默认 data/features/...）")
    args = ap.parse_args()

    raw_root = os.path.abspath(args.raw_root)
    series_manifest = {}
    if os.path.exists(args.series_manifest):
        with open(args.series_manifest, encoding="utf-8") as f:
            series_manifest = json.load(f)

    meta = json.load(open(args.meta, encoding="utf-8"))
    lib_series = sorted(set(m["model_series"] for m in meta))
    if args.series_file:
        wanted = set(json.load(open(args.series_file, encoding="utf-8")))
        lib_series = [s for s in lib_series if s in wanted]
    excluded = load_excluded(args.exclude_splits, raw_root, args.dataset_manifest)
    print(f"尾灯库系列({len(lib_series)}): {lib_series}")
    print(f"每系列测试 {args.n} 张图, 排除 {args.exclude_splits} split 原图 {len(excluded)} 张\n")

    os.makedirs(EVAL_OUT, exist_ok=True)
    random.seed(args.seed)
    stats = {}
    total = {"imgs": 0, "correct": 0, "no_tail": 0, "wrong": 0}
    excluded_hits = 0
    details = []

    for series in lib_series:
        imgs = find_images(series, series_manifest.get(series), raw_root)
        kept = [p for p in imgs if norm(p) not in excluded]
        excluded_hits += len(imgs) - len(kept)
        imgs = kept
        if not imgs:
            continue
        random.shuffle(imgs)
        imgs = imgs[:args.n]

        s = {"total": 0, "correct": 0, "no_tail": 0, "wrong": 0}
        for img_path in imgs:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                results = recognize(img_path, out_dir=EVAL_OUT)
            if not results:
                continue
            main_car = max(results, key=box_area)
            s["total"] += 1
            total["imgs"] += 1
            fname = os.path.basename(img_path)
            if "result" in main_car:
                s["no_tail"] += 1
                total["no_tail"] += 1
                details.append({"file": fname, "true": series, "pred": "", "status": "未识别尾灯"})
            elif main_car.get("make_model") == series:
                s["correct"] += 1
                total["correct"] += 1
                details.append({"file": fname, "true": series, "pred": main_car["make_model"], "status": "正确"})
            else:
                s["wrong"] += 1
                total["wrong"] += 1
                details.append({"file": fname, "true": series, "pred": main_car.get("make_model", "?"), "status": "误识别"})
        stats[series] = s
        acc = s["correct"] / s["total"] if s["total"] else 0
        print(f"  {series}: {s['total']}图 正确{s['correct']} 未识别尾灯{s['no_tail']} 误识别{s['wrong']} 准确率{acc:.0%}", flush=True)

    print(f"\n{'='*75}")
    print(f"{'系列':<25} {'测试':<6} {'正确':<6} {'未识别尾灯':<10} {'误识别':<6} {'准确率'}")
    print("-" * 75)
    for series, s in stats.items():
        acc = s["correct"] / s["total"] if s["total"] else 0
        print(f"{series:<25} {s['total']:<6} {s['correct']:<6} {s['no_tail']:<10} {s['wrong']:<6} {acc:.1%}")
    print("-" * 75)
    acc = total["correct"] / total["imgs"] if total["imgs"] else 0
    no_tail_rate = total["no_tail"] / total["imgs"] if total["imgs"] else 0
    wrong_rate = total["wrong"] / total["imgs"] if total["imgs"] else 0
    print(f"{'总计':<25} {total['imgs']:<6} {total['correct']:<6} {total['no_tail']:<10} {total['wrong']:<6} {acc:.1%}")
    print(f"\n端到端 top1 准确率: {acc:.1%} ({total['correct']}/{total['imgs']})")
    print(f"未识别尾灯率: {no_tail_rate:.1%} ({total['no_tail']}/{total['imgs']})")
    print(f"误识别率: {wrong_rate:.1%} ({total['wrong']}/{total['imgs']})")
    print(f"已排除 {args.exclude_splits} split 原图 {excluded_hits} 张（库内图自匹配已剔除）")

    csv_path = os.path.join(PROJECT_ROOT, "eval_results.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "true", "pred", "status"])
        w.writeheader()
        w.writerows(details)
    print(f"\n明细已输出: {csv_path}")


if __name__ == "__main__":
    main()
