# -*- coding: utf-8 -*-
"""由 sina_rear_v2 最终 manifest 重建清单、annotate staging，并原子替换标注集。

保护规则:
- 快照中的 47 张 data/annotate_rear 图片按原路径覆盖 staging（protected 优先）；
- 6 张 data/new_annotate 图片不重建，只校验/恢复 live 文件；
- 替换前校验、失败自动回滚；旧 data/annotate_rear 备份到 runs/。
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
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


def load_json(path, default=None):
    if not path or not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def protected_sets(snapshot):
    manifest = load_json(os.path.join(snapshot, "manifest.json"))
    ann, new = [], []
    for e in manifest["entries"]:
        if e["image"].startswith("data/annotate_rear/"):
            ann.append(e)
        elif e["image"].startswith("data/new_annotate/"):
            new.append(e)
    return manifest, ann, new


def verify_annotations(annotations):
    missing = []
    bad = []
    files = sorted(Path(annotations).glob("*.json"))
    for jp in files:
        d = json.loads(jp.read_text(encoding="utf-8"))
        ip = Path(d["image"]) if os.path.isabs(d["image"]) else PROJECT_ROOT / d["image"]
        if not ip.exists():
            missing.append(str(ip))
        elif imread(ip) is None:
            bad.append(str(ip))
    return len(files), missing, bad


def main():
    ap = argparse.ArgumentParser(description="由 sina_rear_v2 重建清单/标注集")
    ap.add_argument("--root", default=r"E:\数据集\sina_rear_v2")
    ap.add_argument("--raw-root", default=r"E:\数据集")
    ap.add_argument("--series-file", default=None)
    ap.add_argument("--min-rear", type=int, default=2)
    ap.add_argument("--protected-snapshot", required=True)
    ap.add_argument("--staging-dir", default=str(PROJECT_ROOT / "data" / "annotate_rear_v2_staging"))
    ap.add_argument("--annotate-dir", default=str(PROJECT_ROOT / "data" / "annotate_rear"))
    ap.add_argument("--new-annotate-dir", default=str(PROJECT_ROOT / "data" / "new_annotate"))
    ap.add_argument("--out-manifest", default=str(PROJECT_ROOT / "data" / "new_series_v2.json"))
    ap.add_argument("--out-pilot", default=str(PROJECT_ROOT / "data" / "pilot_series_v2.json"))
    ap.add_argument("--out-combined", default=str(PROJECT_ROOT / "data" / "train_series_combined_v2.json"))
    ap.add_argument("--out-first-batch", default=str(PROJECT_ROOT / "data" / "first_batch_v2.json"))
    ap.add_argument("--old-train", default=str(PROJECT_ROOT / "train_series.json"))
    ap.add_argument("--old-first-batch", default=str(PROJECT_ROOT / "data" / "first_batch.json"))
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    raw_root = Path(args.raw_root)
    wanted = None
    if args.series_file:
        with open(args.series_file, encoding="utf-8") as f:
            wanted = {int(x.strip()) for x in f if x.strip()}

    snap, prot_ann, prot_new = protected_sets(args.protected_snapshot)
    print(f"保护图: annotate_rear {len(prot_ann)} / new_annotate {len(prot_new)}")

    manifest = {}
    series_stats = []
    final_series = []
    for mf in sorted(root.glob("*/manifest.json")):
        d = load_json(mf)
        sid = d.get("series_id")
        if wanted is not None and sid not in wanted:
            continue
        images = d.get("images") or []
        if not images:
            continue
        name = mf.parent.name
        img_paths = []
        for im in images:
            p = (mf.parent / im["file"]).resolve()
            img_paths.append(Path(os.path.relpath(p, raw_root)).as_posix())
        manifest[name] = {
            "years": [],
            "img_count": len(images),
            "img_paths": img_paths,
            "source": "sina_rear_v2",
            "trusted": True,
            "gate_version": d.get("gate_version", "rear_gate_v2.0"),
            "manifest_sha256": sha256_file(mf),
            "view_counts": {"rear": len(images)},
            "keep_tiers": {
                "keep_auto": sum(1 for x in images if x.get("decision") == "keep_auto"),
                "keep_manual": sum(1 for x in images if x.get("decision") == "keep_manual"),
            },
        }
        final_series.append(name)
        series_stats.append((name, len(images), manifest[name]["keep_tiers"]))

    protected_series = sorted({Path(e["image"]).parts[2] for e in prot_ann})
    pilot = sorted(set([n for n in final_series if manifest[n]["img_count"] >= args.min_rear])
                   | set(protected_series))
    old_train = load_json(args.old_train, []) or []
    combined = list(dict.fromkeys(list(old_train) + pilot))
    old_first = load_json(args.old_first_batch, []) or []
    top_new = [n for n, c, _ in sorted(series_stats, key=lambda x: -x[1])]
    first_batch = list(dict.fromkeys(list(old_first) + protected_series))
    target = max(24, len(old_first) + len(protected_series))
    for n in top_new:
        if len(first_batch) >= target:
            break
        if n not in first_batch:
            first_batch.append(n)

    for path, obj in [
        (args.out_manifest, manifest),
        (args.out_pilot, pilot),
        (args.out_combined, combined),
        (args.out_first_batch, first_batch),
    ]:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
    print(f"清单: {len(manifest)} 系列 -> {args.out_manifest}")
    print(f"试点: {len(pilot)} 系列（>= {args.min_rear} + 保护系列）-> {args.out_pilot}")
    print(f"合并训练: {len(combined)} -> {args.out_combined}")
    print(f"首批: {len(first_batch)} -> {args.out_first_batch}")
    print(f"keep 总数: {sum(x[1] for x in series_stats)}")

    staging = Path(args.staging_dir)
    if staging.exists():
        if not args.force:
            raise SystemExit(f"staging 已存在，加 --force 重建: {staging}")
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for name in final_series:
        d = load_json(root / name / "manifest.json")
        for im in d.get("images") or []:
            src = root / name / im["file"]
            dst = staging / name / im["file"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # 受保护图按原路径覆盖 staging
    overrides = 0
    for e in prot_ann:
        rel = e["image"][len("data/annotate_rear/"):]
        dst = staging / rel
        src = Path(args.protected_snapshot) / "images" / e["image"]
        if dst.exists() and sha256_file(dst) != e["image_sha256"]:
            overrides += 1
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    print(f"protected 覆盖 staging: {len(prot_ann)} 张（覆盖 v2 同名 {overrides} 张）")

    # new_annotate 不重建，只校验/恢复
    new_dir = Path(args.new_annotate_dir)
    restored = 0
    for e in prot_new:
        dst = PROJECT_ROOT / e["image"]
        src = Path(args.protected_snapshot) / "images" / e["image"]
        if not dst.exists() or sha256_file(dst) != e["image_sha256"]:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            restored += 1
    print(f"new_annotate 校验: {len(prot_new)} 张，恢复 {restored} 张")

    # staging 校验
    errors = []
    for e in prot_ann:
        rel = e["image"][len("data/annotate_rear/"):]
        p = staging / rel
        if not p.exists():
            errors.append(f"缺 protected: {p}")
        elif sha256_file(p) != e["image_sha256"]:
            errors.append(f"protected 哈希不符: {p}")
    for p in staging.rglob("*.jpg"):
        if imread(p) is None:
            errors.append(f"不可解码: {p}")
    if list(staging.rglob("*.part")):
        errors.append("staging 存在 .part 文件")
    if errors:
        print("staging 校验失败:")
        for x in errors[:20]:
            print("  -", x)
        sys.exit(1)
    print("staging 校验通过")

    if not args.apply:
        print("dry-run：加 --apply 才会替换 data/annotate_rear")
        return

    live = Path(args.annotate_dir)
    ts = time.strftime("%Y%m%d_%H%M%S")
    backup = PROJECT_ROOT / "runs" / f"annotate_rear_swap_backup_{ts}"
    backup.parent.mkdir(parents=True, exist_ok=True)
    if live.exists():
        os.replace(live, backup)
        print("旧标注集备份 ->", backup)
    try:
        os.replace(staging, live)
        n, missing, bad = verify_annotations(PROJECT_ROOT / "data" / "annotations")
        if missing or bad:
            raise RuntimeError(f"替换后校验失败: missing={len(missing)} bad={len(bad)}")
        # 53 张保护图最终校验
        for e in prot_ann:
            p = PROJECT_ROOT / e["image"]
            if not p.exists() or sha256_file(p) != e["image_sha256"]:
                raise RuntimeError(f"protected 最终校验失败: {p}")
        for e in prot_new:
            p = PROJECT_ROOT / e["image"]
            if not p.exists() or sha256_file(p) != e["image_sha256"]:
                raise RuntimeError(f"new_annotate 最终校验失败: {p}")
        print(f"替换完成: {n} 个标注 JSON 的图像路径全部可解析；53 张保护图通过")
    except Exception as exc:
        print("替换失败，回滚:", exc)
        if live.exists():
            os.replace(live, staging)
        if backup.exists():
            os.replace(backup, live)
        sys.exit(1)


if __name__ == "__main__":
    main()
