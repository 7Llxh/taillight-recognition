# -*- coding: utf-8 -*-
"""校验 sina_rear_v2 清单、标注图片路径、保护图哈希；可选抽样生成审计联系表。"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from carident.paths import PROJECT_ROOT



def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def imread(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser(description="校验 sina_rear_v2 与标注集")
    ap.add_argument("--manifest", default=str(PROJECT_ROOT / "data" / "new_series_v2.json"))
    ap.add_argument("--raw-root", default=r"E:\数据集")
    ap.add_argument("--annotations", default=str(PROJECT_ROOT / "data" / "annotations"))
    ap.add_argument("--snapshot", default=None, help="保护图快照目录（校验 53 张哈希）")
    ap.add_argument("--sample", type=int, default=0, help="抽样审计张数")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--report", default=str(PROJECT_ROOT / "runs" / "rear_v2_validate_report.md"))
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    errors = []
    all_paths = []
    for series, e in manifest.items():
        for rel in e.get("img_paths", []):
            p = Path(args.raw_root) / rel
            if not p.exists():
                errors.append(f"缺图: {p}")
            else:
                all_paths.append(p)
    print(f"manifest: {len(manifest)} 系列 / {len(all_paths)} 张")

    # 标注图片
    ann_files = sorted(Path(args.annotations).glob("*.json"))
    missing_ann = []
    for jp in ann_files:
        d = json.loads(jp.read_text(encoding="utf-8"))
        ip = Path(d["image"]) if os.path.isabs(d["image"]) else PROJECT_ROOT / d["image"]
        if not ip.exists():
            missing_ann.append(str(ip))
        elif imread(ip) is None:
            missing_ann.append(f"不可解码: {ip}")
    print(f"annotations: {len(ann_files)} 个 JSON，缺图/坏图 {len(missing_ann)}")
    errors.extend(missing_ann[:20])

    # 保护图
    if args.snapshot:
        snap = Path(args.snapshot)
        sm = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
        bad = []
        for e in sm["entries"]:
            p = PROJECT_ROOT / e["image"]
            if not p.exists() or sha256_file(p) != e["image_sha256"]:
                bad.append(str(p))
        print(f"protected: {len(sm['entries'])} 张，失败 {len(bad)}")
        errors.extend(bad[:20])

    sample_rows = []
    if args.sample and all_paths:
        rng = random.Random(args.seed)
        sample = rng.sample(all_paths, min(args.sample, len(all_paths)))
        os.makedirs(PROJECT_ROOT / "runs", exist_ok=True)
        csv_path = PROJECT_ROOT / "runs" / "rear_v2_audit_sample.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "path"])
            for i, p in enumerate(sample, 1):
                w.writerow([i, str(p)])
        # 联系表 5 列，每张 256x171
        tw, th, cols = 256, 171, 5
        rows = (len(sample) + cols - 1) // cols
        sheet = np.full((rows * th, cols * tw, 3), 255, np.uint8)
        for i, p in enumerate(sample):
            img = imread(p)
            if img is None:
                continue
            tile = cv2.resize(img, (tw, th))
            cv2.putText(tile, str(i + 1), (5, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2)
            r, c = divmod(i, cols)
            sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
        jpg = PROJECT_ROOT / "runs" / "rear_v2_audit_sample.jpg"
        cv2.imencode(".jpg", sheet)[1].tofile(str(jpg))
        print(f"审计抽样: {len(sample)} 张 -> {jpg} / {csv_path}")
        sample_rows = [[i, str(p)] for i, p in enumerate(sample, 1)]

    report = [
        "# sina_rear_v2 校验报告", "",
        f"- manifest: {len(manifest)} 系列 / {len(all_paths)} 张",
        f"- annotations: {len(ann_files)} 个 JSON，缺图/坏图 {len(missing_ann)}",
        f"- protected: {len(sm['entries']) if args.snapshot else '未检查'}",
        f"- 抽样: {len(sample_rows)}",
        "", "## 错误", "",
    ]
    report.extend([f"- {x}" for x in errors[:100]] or ["无"])
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    Path(args.report).write_text("\n".join(report), encoding="utf-8")
    print("报告 ->", args.report)
    if errors:
        print(f"校验失败: {len(errors)} 项")
        sys.exit(1)
    print("校验通过")


if __name__ == "__main__":
    main()
