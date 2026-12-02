# -*- coding: utf-8 -*-
"""保护 sina_rear 标注集引用的图片和 JSON（重爬/重建前必须执行）。

快照内容:
  runs/anno_protected_<时间>/
    manifest.json          # 路径、sha256、宽高、view/model、JSON sha256
    json/<name>.json       # 原标注 JSON
    images/data/annotate_rear/...   # 按原相对路径保存的图片
    images/data/new_annotate/...
    queue_backup.json      # data/annotate_queue.json（可选）

用法:
    python protect_annotations.py snapshot --out runs/anno_protected_20261029
    python protect_annotations.py verify --snapshot runs/anno_protected_20261029
    python protect_annotations.py restore --snapshot runs/anno_protected_20261029 --apply
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import cv2
import numpy as np
from carident.paths import PROJECT_ROOT

ANN_DEFAULT = os.path.join(PROJECT_ROOT, "data", "annotations")
PREFIXES = ("data/annotate_rear/", "data/new_annotate/")
EXPECTED_DEFAULT = 53


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_size(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    return w, h


def rel_image_path(image):
    """统一成仓库相对路径；拒绝仓库外路径。"""
    image = (image or "").replace("\\", "/")
    if os.path.isabs(image):
        rel = os.path.relpath(image, PROJECT_ROOT).replace("\\", "/")
    else:
        rel = image
    if not rel.startswith(PREFIXES):
        return None
    if rel.startswith("../") or rel.startswith("/"):
        raise ValueError(f"受保护图片在仓库外: {image}")
    return rel


def collect(annotations, expected):
    entries = []
    for name in sorted(os.listdir(annotations)):
        if not name.endswith(".json"):
            continue
        jp = os.path.join(annotations, name)
        with open(jp, encoding="utf-8") as f:
            d = json.load(f)
        rel = rel_image_path(d.get("image"))
        if rel is None:
            continue
        ip = os.path.join(PROJECT_ROOT, rel)
        if not os.path.exists(ip):
            raise FileNotFoundError(f"标注图片不存在: {name} -> {rel}")
        size = image_size(ip)
        if size is None:
            raise ValueError(f"标注图片无法解码: {name} -> {rel}")
        w, h = size
        entries.append({
            "json": name,
            "json_sha256": sha256(jp),
            "image": rel,
            "image_sha256": sha256(ip),
            "image_bytes": os.path.getsize(ip),
            "width": w,
            "height": h,
            "model": d.get("model", ""),
            "view": d.get("view", ""),
        })
    if expected and len(entries) != expected:
        raise SystemExit(f"受保护条目数 {len(entries)} != 预期 {expected}；中止，先确认 data/annotations")
    return entries


def cmd_snapshot(args):
    entries = collect(args.annotations, args.expected)
    out = os.path.abspath(args.out)
    if os.path.exists(out):
        raise SystemExit(f"输出目录已存在，拒绝覆盖: {out}")
    os.makedirs(os.path.join(out, "json"))
    os.makedirs(os.path.join(out, "images"))
    for e in entries:
        src_json = os.path.join(args.annotations, e["json"])
        dst_json = os.path.join(out, "json", e["json"])
        shutil.copy2(src_json, dst_json)
        dst_img = os.path.join(out, "images", e["image"])
        os.makedirs(os.path.dirname(dst_img), exist_ok=True)
        shutil.copy2(os.path.join(PROJECT_ROOT, e["image"]), dst_img)
    manifest = {
        "root": str(PROJECT_ROOT),
        "annotations": os.path.abspath(args.annotations),
        "expected": args.expected,
        "count": len(entries),
        "entries": entries,
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    if args.queue and os.path.exists(args.queue):
        shutil.copy2(args.queue, os.path.join(out, "queue_backup.json"))
        print(f"队列备份: {args.queue} -> queue_backup.json")
    print(f"快照完成: {out}（{len(entries)} 条，JSON+图片）")


def load_manifest(path):
    mp = os.path.join(os.path.abspath(path), "manifest.json")
    if not os.path.exists(mp):
        raise SystemExit(f"找不到 manifest: {mp}")
    with open(mp, encoding="utf-8") as f:
        return json.load(f), os.path.dirname(mp)


def cmd_verify(args):
    manifest, snap = load_manifest(args.snapshot)
    entries = manifest["entries"]
    errors = []
    if args.expected and len(entries) != args.expected:
        errors.append(f"manifest 条目 {len(entries)} != {args.expected}")
    for e in entries:
        sj = os.path.join(snap, "json", e["json"])
        si = os.path.join(snap, "images", e["image"])
        if not os.path.exists(sj):
            errors.append(f"快照缺 JSON: {sj}")
        elif sha256(sj) != e["json_sha256"]:
            errors.append(f"快照 JSON 哈希不符: {sj}")
        if not os.path.exists(si):
            errors.append(f"快照缺图片: {si}")
            continue
        if sha256(si) != e["image_sha256"]:
            errors.append(f"快照图片哈希不符: {si}")
        if not args.snapshot_only:
            lj = os.path.join(args.annotations, e["json"])
            li = os.path.join(PROJECT_ROOT, e["image"])
            if not os.path.exists(lj):
                errors.append(f"live 缺 JSON: {lj}")
            elif sha256(lj) != e["json_sha256"]:
                errors.append(f"live JSON 哈希不符: {lj}")
            if not os.path.exists(li):
                errors.append(f"live 缺图片: {li}")
            elif sha256(li) != e["image_sha256"]:
                errors.append(f"live 图片哈希不符: {li}")
    if errors:
        print(f"校验失败（{len(errors)} 项）:")
        for x in errors[:30]:
            print("  -", x)
        if len(errors) > 30:
            print(f"  ... 还有 {len(errors)-30} 项")
        sys.exit(1)
    print(f"校验通过: {len(entries)} 条" + ("（仅快照）" if args.snapshot_only else "（快照+live）"))


def cmd_restore(args):
    manifest, snap = load_manifest(args.snapshot)
    if not args.apply:
        print("dry-run：加 --apply 才会恢复文件")
        print(f"将恢复 {len(manifest['entries'])} 个 JSON 和图片到 live 路径")
        return
    n = 0
    for e in manifest["entries"]:
        src_j = os.path.join(snap, "json", e["json"])
        dst_j = os.path.join(args.annotations, e["json"])
        src_i = os.path.join(snap, "images", e["image"])
        dst_i = os.path.join(PROJECT_ROOT, e["image"])
        for src, dst in ((src_j, dst_j), (src_i, dst_i)):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = dst + ".restore.part"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
        n += 1
    print(f"已恢复 {n} 条")


def main():
    ap = argparse.ArgumentParser(description="保护/校验/恢复 sina_rear 标注图片")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("snapshot")
    s.add_argument("--annotations", default=ANN_DEFAULT)
    s.add_argument("--out", required=True)
    s.add_argument("--queue", default=os.path.join(PROJECT_ROOT, "data", "annotate_queue.json"))
    s.add_argument("--expected", type=int, default=EXPECTED_DEFAULT)
    s.set_defaults(func=cmd_snapshot)

    v = sub.add_parser("verify")
    v.add_argument("--snapshot", required=True)
    v.add_argument("--annotations", default=ANN_DEFAULT)
    v.add_argument("--expected", type=int, default=EXPECTED_DEFAULT)
    v.add_argument("--snapshot-only", action="store_true")
    v.set_defaults(func=cmd_verify)

    r = sub.add_parser("restore")
    r.add_argument("--snapshot", required=True)
    r.add_argument("--annotations", default=ANN_DEFAULT)
    r.add_argument("--apply", action="store_true")
    r.set_defaults(func=cmd_restore)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
