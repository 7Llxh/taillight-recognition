# -*- coding: utf-8 -*-
"""检查部件检测器在各车型上的车尾灯检测情况。

统计每车型: 图数、朝向分布、rear 图尾灯数分布（0/1/2+）、3 类车尾灯各自数量。
判读:
  - 0灯/rear图 比例应低;1灯(后侧方单侧)/2+灯(正后双侧)均正常
  - 0灯比例高 -> 部件检测器漏检，需补标注 + 重训部件
  - 0灯也可能是朝向误判或主车选错，先人工复核队列图
  - rear 图少 -> 不是漏检，是 rear 图少，补车尾图即可

用法:
    python check_taillight_detection.py                          # 检查清单内所有系列
    python check_taillight_detection.py 100_兰德酷路泽            # 只检查某系列
    python check_taillight_detection.py --limit 19               # 图片最多的 top N 系列
    python check_taillight_detection.py --raw-root "E:/数据集" \
        --series-manifest data/new_series.json --limit 20
"""
import argparse
import collections
import glob
import json
import os
import sys

import cv2
import numpy as np

from carident.models.detect_vehicle import _get_model, MODEL_PATH, _pick_main_vehicle, detect_rear_lights
from carident.models.orientation import detect_orientation
from carident.paths import PROJECT_ROOT

RAW_DEFAULT = os.path.join(PROJECT_ROOT, "data", "raw")
MANIFEST_DEFAULT = os.path.join(PROJECT_ROOT, "data", "vmmr_series.json")
QUEUE_PATH = os.path.join(PROJECT_ROOT, "data", "annotate_queue.json")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def imread_unicode(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def list_images(path):
    """递归列出目录下图片。"""
    if not os.path.isdir(path):
        return []
    return [p for p in glob.glob(os.path.join(path, "**", "*"), recursive=True)
            if os.path.isfile(p) and p.lower().endswith(IMG_EXTS)]


def series_images(series, entry, raw_root):
    """优先用清单里的 img_paths（相对 raw_root），否则递归扫描目录。"""
    if entry and entry.get("img_paths"):
        return [os.path.join(raw_root, p) for p in entry["img_paths"]]
    return list_images(os.path.join(raw_root, series))


def check_model(series, imgs):
    views = {"front": 0, "rear": 0, "side": 0, "uncertain": 0}
    rear_tail = 0
    rear_0 = rear_1 = rear_2 = 0  # 尾灯数分布：0=漏检, 1=后侧方(单侧), 2+=正后(双侧)
    light_counts = collections.Counter()
    queue = []
    for p in imgs:
        img = imread_unicode(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        res = _get_model(MODEL_PATH)(img, classes=[2], conf=0.4, verbose=False)[0]
        box = _pick_main_vehicle(res.boxes, h, w)
        if box is None:
            continue
        x1, y1, x2, y2 = box.xyxy[0].int().tolist()
        vc = img[y1:y2, x1:x2]
        view = detect_orientation(vc)["view"]
        views[view] = views.get(view, 0) + 1
        if view == "rear":
            tls = detect_rear_lights(vc)
            n = len(tls)
            for t in tls:
                light_counts[t["cls"]] += 1
            if n == 0:
                rear_0 += 1
                queue.append({
                    "path": os.path.relpath(p, PROJECT_ROOT).replace("\\", "/"),
                    "model": series,
                    "view": "rear",
                    "vehicle_box": [x1, y1, x2, y2],
                    "reason": "rear无尾灯",
                })
            elif n == 1:
                rear_1 += 1  # 后侧方单尾灯（正常）
            else:
                rear_2 += 1  # 正后双尾灯（正常）
            rear_tail += n
    rear = views["rear"]
    avg = rear_tail / rear if rear else 0
    flag = ""
    if rear > 0 and rear_0 / rear > 0.3:
        flag += f"  [警告] {rear_0}/{rear} 张rear图无尾灯（漏检）"
    print(f"{series}: 图{len(imgs)} | 朝向{views} | "
          f"rear图{rear}(0灯{rear_0}/1灯{rear_1}/2+灯{rear_2}) 尾灯{rear_tail} 平均{avg:.1f}{flag}", flush=True)
    if light_counts:
        print(f"    灯类别: {dict(light_counts)}", flush=True)
    return queue


def main():
    ap = argparse.ArgumentParser(description="检查部件检测器在各车型的尾灯检测")
    ap.add_argument("series", nargs="?", default=None,
                    help="只检查某系列（清单里的系列名，或 raw-root 下的目录名）")
    ap.add_argument("--raw-root", default=RAW_DEFAULT, help="图片根目录")
    ap.add_argument("--series-manifest", default=MANIFEST_DEFAULT,
                    help="系列清单（dict；旧的 vmmr_series 或新的 new_series）")
    ap.add_argument("--series-file", default=None,
                    help="JSON list，只检查这些系列（如 pilot_series.json）")
    ap.add_argument("--limit", type=int, default=None,
                    help="只检查图片最多的 N 个系列")
    args = ap.parse_args()

    raw_root = os.path.abspath(args.raw_root)
    manifest = {}
    if os.path.exists(args.series_manifest):
        with open(args.series_manifest, encoding="utf-8") as f:
            manifest = json.load(f)

    if args.series_file:
        wanted = json.load(open(args.series_file, encoding="utf-8"))
        pairs = [(m, manifest.get(m)) for m in wanted
                 if m in manifest or os.path.isdir(os.path.join(raw_root, m))]
    elif args.limit:
        top = sorted(manifest.items(), key=lambda kv: kv[1].get("img_count", 0), reverse=True)
        pairs = top[:args.limit]
    elif args.series:
        pairs = [(args.series, manifest.get(args.series))]
    elif manifest:
        pairs = sorted(manifest.items())
    else:
        pairs = [(d, None) for d in sorted(os.listdir(raw_root))
                 if os.path.isdir(os.path.join(raw_root, d))]

    if not pairs:
        print("未找到系列:", args.series or raw_root)
        return
    print(f"检查 {len(pairs)} 个系列（raw_root={raw_root}）...\n", flush=True)

    all_queue = []
    for series, entry in pairs:
        imgs = series_images(series, entry, raw_root)
        if not imgs:
            print(f"{series}: 无图片，跳过")
            continue
        all_queue.extend(check_model(series, imgs))

    with open(QUEUE_PATH, "w", encoding="utf-8") as f:
        json.dump(all_queue, f, ensure_ascii=False, indent=2)
    print(f"\n标注队列已写入: {QUEUE_PATH}")
    print(f"需增强标注: {len(all_queue)} 张（rear 无尾灯）")
    print("用 annotate_tool.py 按 n 逐张补标尾灯框（新数据建议直接标注 data/new_annotate）。")
    print("\n判读: 0灯/rear图 比例应低;1灯(后侧方单侧)/2+灯(正后双侧)均正常。"
          "0灯比例高 = 漏检(补标注+重训部件);rear图少 = 数据少(补车尾图)。"
          "0灯也可能是朝向误判/主车选错，先复核队列图。")


if __name__ == "__main__":
    main()
