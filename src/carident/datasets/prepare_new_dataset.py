# -*- coding: utf-8 -*-
"""扫描新数据集（sina），生成系列清单、试点名单与标注集。

流程：
  1. 扫描 --roots 下的系列目录，统计图片数；
  2. 对候选系列跑「车辆检测 + 朝向分类」，数出每个系列的 rear 图；
  3. 选出 rear 图 >= --min-rear 的系列作为试点；
  4. 把试点系列的 rear 图平铺复制到 data/new_annotate/{系列}/，供 annotate_tool 标注；
  5. 输出 data/new_series.json（dict，同 vmmr_series schema）和 data/pilot_series.json（list）。

用法：
    # 先小规模验证
    python prepare_new_dataset.py --limit-series 20 --pilot 5
    # 正式选试点
    python prepare_new_dataset.py --pilot 400 --min-rear 5 --probe-series 800

注意：
  - 路径统一相对 --raw-root（默认 E:/数据集），清单里的 img_paths 形如 sina/{系列}/{n}.jpg；
  - 朝向推理有缓存（data/rear_probe_cache.json），重复运行会跳过已探测的图；
  - 只读取 E:/数据集，不会修改原数据。
"""
import argparse
import collections
import hashlib
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np
from carident.paths import PROJECT_ROOT

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")
CACHE_PATH = os.path.join(PROJECT_ROOT, "data", "rear_probe_cache.json")
OUT_MANIFEST = os.path.join(PROJECT_ROOT, "data", "new_series.json")
OUT_PILOT = os.path.join(PROJECT_ROOT, "data", "pilot_series.json")
ANNOTATE_DIR = os.path.join(PROJECT_ROOT, "data", "new_annotate")


def imread_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cache():
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_cache(cache):
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)


def scan_root(root, trust_manifests=False):
    """返回 {系列: (图片绝对路径列表, 是否来自已筛选 manifest)}。

    如果系列目录里有 manifest.json（sina_rear 的爬虫产物，mode=rear_only），
    直接信任它记录的 rear 图，跳过朝向模型复检。
    """
    series = {}
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if not os.path.isdir(p):
            continue
        imgs = []
        trusted = False
        mf = os.path.join(p, "manifest.json")
        if trust_manifests and os.path.exists(mf):
            try:
                with open(mf, encoding="utf-8") as f:
                    j = json.load(f)
                rear_only = j.get("mode") == "rear_only"
                for im in j.get("images", []):
                    if rear_only or im.get("view") == "rear":
                        fn = im.get("file")
                        if fn and os.path.exists(os.path.join(p, fn)):
                            imgs.append(os.path.join(p, fn))
                trusted = len(imgs) > 0
            except Exception:
                imgs = []
        if not imgs:
            imgs = [os.path.join(p, f) for f in sorted(os.listdir(p))
                    if os.path.isfile(os.path.join(p, f)) and f.lower().endswith(IMG_EXTS)]
        if imgs:
            series[d] = (imgs, trusted)
    return series


def probe_image(path, min_vehicle_ratio=0.03):
    """返回 front/rear/side/uncertain/no_vehicle/small_vehicle/unreadable。

    min_vehicle_ratio: 最大车辆框占图面积的下限。低于它视为背景车/内饰，
    不参与朝向判断（sina_rear 里存在“内饰图透过玻璃拍到背景车”的情况）。
    """
    img = imread_unicode(path)
    if img is None:
        return "unreadable"
    h, w = img.shape[:2]
    # 延迟导入，避免 --no-probe 时加载模型
    from carident.models.detect_vehicle import _get_model, MODEL_PATH, _filter_vehicle_boxes
    from carident.models.orientation import detect_orientation
    res = _get_model(MODEL_PATH)(img, classes=[2], conf=0.4, verbose=False)[0]
    boxes = _filter_vehicle_boxes(res.boxes, h, w)
    if not boxes:
        return "no_vehicle"
    b = max(boxes, key=lambda bx: (bx.xyxy[0][2] - bx.xyxy[0][0]) * (bx.xyxy[0][3] - bx.xyxy[0][1]))
    x1, y1, x2, y2 = b.xyxy[0].int().tolist()
    if min_vehicle_ratio > 0 and (x2 - x1) * (y2 - y1) / (h * w) < min_vehicle_ratio:
        return "small_vehicle"
    return detect_orientation(img[y1:y2, x1:x2])["view"]


def main():
    ap = argparse.ArgumentParser(description="扫描新数据集，生成清单/试点/标注集")
    ap.add_argument("--roots", default="E:/数据集/sina",
                    help="新数据根目录，逗号分隔（默认 E:/数据集/sina）")
    ap.add_argument("--raw-root", default="E:/数据集",
                    help="清单路径的相对根目录（默认 E:/数据集）")
    ap.add_argument("--pilot", type=int, default=400, help="试点系列数（默认 400）")
    ap.add_argument("--min-rear", type=int, default=5,
                    help="入选试点所需的最少 rear 图数（默认 5）")
    ap.add_argument("--probe-series", type=int, default=800,
                    help="按图片数从多到少探测前 N 个系列（默认 800）")
    ap.add_argument("--limit-series", type=int, default=None,
                    help="只处理前 N 个系列（调试用）")
    ap.add_argument("--no-probe", action="store_true",
                    help="不跑朝向模型，直接按图片数选试点（调试用）")
    ap.add_argument("--trust-manifests", action="store_true",
                    help="信任各系列 manifest.json 的 view 标签（不推荐：实测会把背景车/内饰误标 rear；默认逐张复检）")
    ap.add_argument("--min-vehicle-ratio", type=float, default=0.03,
                    help="最大车辆框占图面积下限（过滤内饰/背景车；默认 0.03）")
    ap.add_argument("--no-copy", action="store_true",
                    help="不复制标注图片")
    ap.add_argument("--annotate-dir", default=ANNOTATE_DIR)
    ap.add_argument("--out-manifest", default=OUT_MANIFEST)
    ap.add_argument("--out-pilot", default=OUT_PILOT)
    ap.add_argument("--out-combined", default=os.path.join(PROJECT_ROOT, "data", "train_series_combined.json"),
                    help="旧训练系列 + 新试点的合并名单（JSON list）")
    ap.add_argument("--old-series", default=os.path.join(PROJECT_ROOT, "train_series.json"),
                    help="旧训练系列名单（JSON list，默认 train_series.json）")
    ap.add_argument("--duplicate-check", type=int, default=0,
                    help="对试点中前 N 张图做 MD5 重复检查（0=关闭）")
    args = ap.parse_args()

    roots = [r.strip() for r in args.roots.split(",") if r.strip()]
    raw_root = os.path.abspath(args.raw_root)
    manifest = {}
    for root in roots:
        root = os.path.abspath(root)
        source = os.path.basename(root.rstrip("/\\"))
        series_map = scan_root(root, trust_manifests=args.trust_manifests)
        trusted_n = sum(1 for _, t in series_map.values() if t)
        print(f"[扫描] {root}: {len(series_map)} 个有图系列"
              f"（manifest 可信 {trusted_n}，需探测 {len(series_map)-trusted_n}）")
        for series, (imgs, trusted) in series_map.items():
            key = series
            if key in manifest:  # 多来源撞名
                key = f"{source}__{series}"
            rels = []
            for p in imgs:
                rel = os.path.relpath(p, raw_root).replace("\\", "/")
                if rel.startswith(".."):
                    raise SystemExit(f"图片不在 --raw-root 下: {p} (raw_root={raw_root})")
                rels.append(rel)
            manifest[key] = {
                "years": [],
                "img_count": len(imgs),
                "img_paths": rels,
                "source": source,
                "trusted": trusted,
            }
    print(f"[清单] 合计 {len(manifest)} 个有图系列，图片 {sum(e['img_count'] for e in manifest.values())} 张")

    # 按图片数降序作为候选
    candidates = sorted(manifest.items(), key=lambda kv: kv[1]["img_count"], reverse=True)
    if args.limit_series:
        candidates = candidates[:args.limit_series]
    if args.probe_series:
        candidates = candidates[:args.probe_series]

    cache = load_cache()
    pilot = []
    pilot_info = {}
    t0 = time.time()
    probed = 0
    for idx, (name, e) in enumerate(candidates, 1):
        if len(pilot) >= args.pilot:
            break
        imgs = [os.path.join(raw_root, p) for p in e["img_paths"]]
        if args.no_probe or e.get("trusted"):
            # manifest 已由爬虫筛成 rear_only，无需再跑朝向模型
            rear = imgs
            views = {"rear": len(imgs)}
        else:
            views = {}
            rear = []
            for p in imgs:
                v = cache.get(p)
                if v is None:
                    v = probe_image(p, args.min_vehicle_ratio)
                    cache[p] = v
                    probed += 1
                    if probed % 200 == 0:
                        save_cache(cache)
                        el = time.time() - t0
                        print(f"  探测 {probed} 张，{probed/el:.1f} 张/s", flush=True)
                views[p] = v
                if v == "rear":
                    rear.append(p)
        e["rear_count"] = len(rear)
        e["view_counts"] = dict(collections.Counter(views.values())) if views else {}
        if len(rear) < args.min_rear:
            continue
        pilot.append(name)
        pilot_info[name] = {"rear_count": len(rear), "img_count": e["img_count"]}
        # 复制 rear 图到标注目录
        if not args.no_copy:
            d = os.path.join(args.annotate_dir, name)
            os.makedirs(d, exist_ok=True)
            for p in rear:
                dst = os.path.join(d, os.path.basename(p))
                if not os.path.exists(dst):
                    shutil.copy2(p, dst)
        print(f"  [{len(pilot):>3}] {name:<34} 图{e['img_count']:>2} rear={len(rear)}", flush=True)

    save_cache(cache)
    os.makedirs(os.path.dirname(args.out_manifest), exist_ok=True)
    with open(args.out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with open(args.out_pilot, "w", encoding="utf-8") as f:
        json.dump(pilot, f, ensure_ascii=False, indent=2)

    # 旧 19 类 + 新试点：合并训练时传给 make_taillight_dataset --series-file
    combined = []
    if os.path.exists(args.old_series):
        old = json.load(open(args.old_series, encoding="utf-8"))
        combined.extend(old if isinstance(old, list) else list(old))
    for m in pilot:
        if m not in combined:
            combined.append(m)
    with open(args.out_combined, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)

    print()
    print(f"[完成] 探测 {probed} 张，耗时 {(time.time()-t0)/60:.1f} 分钟")
    print(f"  清单: {args.out_manifest} ({len(manifest)} 系列)")
    print(f"  试点: {args.out_pilot} ({len(pilot)} 系列, rear>= {args.min_rear})")
    print(f"  合并训练名单: {args.out_combined} ({len(combined)} 系列 = 旧 {len(combined)-len(pilot)} + 新 {len(pilot)})")
    if not args.no_copy:
        print(f"  标注集: {args.annotate_dir}/ ({sum(v['rear_count'] for v in pilot_info.values())} 张 rear 图)")
    # 试点统计
    if pilot_info:
        rc = [v["rear_count"] for v in pilot_info.values()]
        print(f"  试点 rear 数: min/中位/max = {min(rc)}/{sorted(rc)[len(rc)//2]}/{max(rc)}")
    # 重复检查
    if args.duplicate_check:
        all_ann = []
        for name in pilot:
            d = os.path.join(args.annotate_dir, name)
            all_ann += [os.path.join(d, f) for f in sorted(os.listdir(d))
                        if f.lower().endswith(IMG_EXTS)]
        all_ann = all_ann[:args.duplicate_check]
        by = collections.defaultdict(list)
        for p in all_ann:
            by[file_md5(p)].append(p)
        dups = {h: ps for h, ps in by.items() if len(ps) > 1}
        print(f"  重复检查: {len(all_ann)} 张, 重复组 {len(dups)}")
        for h, ps in list(dups.items())[:5]:
            print(f"    {h[:8]}: " + ", ".join(os.path.basename(x) for x in ps))


if __name__ == "__main__":
    main()
