# -*- coding: utf-8 -*-
"""新浪车尾爬虫 v2：staging + 多证据门控 + 人工复核队列。

相对 crawl_sina_rear.py 的变化：
- 车辆检测 car-only，主车选择记录面积/中心/边界/runner-up；
- 朝向只做召回预筛，最终去留看尾灯/前脸证据（rear_gate.py）；
- 只把 keep/review 原图写入 _staging；reject 不落盘；
- 输出 candidates.jsonl / manifest_draft.json / review queue，最终目录由 finalize_rear_v2.py 写。

用法（试点）:
  python crawl_sina_rear_v2.py --out E:/数据集/sina_rear_v2 \
      --series-file data/pilot_series_ids.txt --run-name pilot \
      --limit 20 --candidates 150 --original-budget 40 --review-cap 150
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from carident.crawl.crawl_sina_photos import (  # noqa: E402
    HttpClient, RateLimiter, discover_series, fetch_series_name, log, safe_name,
)
from carident.crawl.crawl_sina_rear import (  # noqa: E402
    Candidate, collect_candidates, decode_image, download_original, fetch_thumb,
)
from carident.models.detect_vehicle import detect_vehicle_boxes  # noqa: E402
from carident.models.orientation import detect_orientation_probs  # noqa: E402
from carident.crawl.rear_gate import analyze_original, load_config  # noqa: E402
from carident.paths import PROJECT_ROOT

DEFAULT_OUT = r"E:\数据集\sina_rear_v2"
MODEL_LOCK = threading.Lock()
REVIEW_PRIORITY = {
    "mixed_evidence": 5,
    "tail_strong_orientation_conflict": 5,
    "tail_weak": 4,
    "main_ambiguous": 3,
    "background_suspect": 3,
    "thumb_fallback": 3,
    "interior_suspect": 2,
    "no_tail_evidence": 1,
}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def classify_thumb(image, cfg):
    """缩略图召回预筛：car-only + top-3 框朝向。"""
    boxes = detect_vehicle_boxes(
        image, conf=cfg["thumb"]["det_conf"], imgsz=cfg["thumb"]["imgsz"])
    if not boxes:
        return {"pass": False, "reason": "no_vehicle", "p_rear": 0.0,
                "p_front": 0.0, "p_side": 0.0, "boxes": []}
    scored = []
    for b in boxes:
        x1, y1, x2, y2 = b.xyxy[0].int().tolist()
        area = max(0, x2 - x1) * max(0, y2 - y1)
        scored.append((area * float(b.conf), (x1, y1, x2, y2), float(b.conf)))
    scored.sort(key=lambda x: x[0], reverse=True)
    best = {"pass": False, "reason": "orientation", "p_rear": 0.0,
            "p_front": 0.0, "p_side": 0.0, "boxes": []}
    t = cfg["thumb"]
    for _, (x1, y1, x2, y2), conf in scored[: t["top_boxes"]]:
        crop = image[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        if crop.size == 0:
            continue
        ori = detect_orientation_probs(crop)
        p = ori["probs"]
        p_rear, p_front, p_side = p.get("rear", 0.0), p.get("front", 0.0), p.get("side", 0.0)
        ok = p_rear >= t["rear_min"] and (
            p_rear - p_front >= t["front_margin"] or p_rear >= t["rear_high"])
        rec = {
            "pass": bool(ok), "reason": "thumb_pass" if ok else "thumb_reject",
            "p_rear": p_rear, "p_front": p_front, "p_side": p_side,
            "box": [int(x1), int(y1), int(x2), int(y2)], "det_conf": conf,
            "boxes": [[int(v) for v in b.xyxy[0].int().tolist()] for b in boxes],
        }
        if p_rear > best["p_rear"]:
            best = rec
        if ok:
            return rec
    return best


def process_series(sid, name, args, cfg, out_root, client):
    series = f"{sid}_{safe_name(name or str(sid))}"
    staging = out_root / "_staging" / series
    originals = staging / "originals"
    originals.mkdir(parents=True, exist_ok=True)
    cand_jsonl = staging / "candidates.jsonl"
    draft_path = staging / "manifest_draft.json"
    if args.force:
        for p in (cand_jsonl, draft_path):
            p.unlink(missing_ok=True)
    elif draft_path.exists():
        return {"series_id": sid, "series_name": name, "status": "skipped",
                "keep": 0, "review": 0, "candidates": 0}

    t0 = time.time()
    candidates = collect_candidates(client, sid, args.candidates, args.max_pages)
    rows = []
    thumb_pass = []
    for cand in candidates:
        thumb = fetch_thumb(client, cand)
        if thumb is None:
            rows.append({"pic_id": cand.pic_id, "thumb_url": cand.thumb_url,
                         "status": "thumb_fail", "thumb_pass": False})
            continue
        with MODEL_LOCK:
            tr = classify_thumb(thumb, cfg)
        row = {
            "series_id": sid, "series_name": name, "pic_id": cand.pic_id,
            "thumb_url": cand.thumb_url, "original_url": cand.original_url,
            "status": "thumb", "thumb_pass": bool(tr["pass"]),
            "thumb_reason": tr.get("reason"), "thumb_p_rear": tr.get("p_rear"),
            "thumb_p_front": tr.get("p_front"), "thumb_p_side": tr.get("p_side"),
        }
        rows.append(row)
        if tr["pass"]:
            thumb_pass.append((tr.get("p_rear", 0.0), cand, row))

    # 按缩略图 rear 概率排序，限制下载预算
    thumb_pass.sort(key=lambda x: x[0], reverse=True)
    selected = thumb_pass[: args.original_budget]
    draft_images = []
    for _, cand, row in selected:
        data = download_original(client, cand)
        if not data:
            row["status"] = "download_fail"
            continue
        img = decode_image(data)
        if img is None:
            row["status"] = "decode_fail"
            continue
        h, w = img.shape[:2]
        fallback = min(h, w) < 340
        row.update({"status": "downloaded", "width": w, "height": h,
                    "bytes": len(data), "sha256": sha256_bytes(data),
                    "thumb_fallback": fallback})
        try:
            with MODEL_LOCK:
                ev = analyze_original(img, cfg, {"thumb_fallback": fallback})
        except Exception as exc:  # 单张失败不影响系列
            row["status"] = "gate_error"
            row["error"] = str(exc)
            continue
        decision = ev["decision"]
        row.update({"decision": decision, "reasons": ev.get("reasons", []),
                    "tail_max": ev["tail_lights"]["max_conf"],
                    "front_max": ev["front_parts"]["front_max_conf"],
                    "p_rear": (ev.get("orientation") or {}).get("p_rear", 0.0),
                    "vehicle_area_ratio": (ev.get("main") or {}).get("area_ratio", 0.0)})
        if decision in ("keep", "review"):
            dest = originals / f"{cand.pic_id}.jpg"
            tmp = dest.with_suffix(".jpg.part")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            draft_images.append({
                "pic_id": cand.pic_id, "file": dest.name,
                "decision": decision, "reasons": ev.get("reasons", []),
                "thumb_url": cand.thumb_url, "original_url": cand.original_url,
                "evidence": ev,
            })

    with cand_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    keeps = sum(1 for x in draft_images if x["decision"] == "keep")
    reviews = sum(1 for x in draft_images if x["decision"] == "review")
    draft = {
        "series_id": sid, "series_name": name, "folder": series,
        "gate_version": "rear_gate_v2.0",
        "gate_config_sha256": args.config_sha256,
        "counts": {"keep": keeps, "review": reviews,
                   "reject": sum(1 for r in rows if r.get("decision") == "reject"),
                   "thumb_pass": len(thumb_pass), "candidates": len(candidates)},
        "images": draft_images,
    }
    draft_path.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")
    status = "done" if draft_images else "no_keep"
    return {"series_id": sid, "series_name": name, "status": status,
            "keep": keeps, "review": reviews, "candidates": len(candidates),
            "thumb_pass": len(thumb_pass), "elapsed_s": round(time.time() - t0, 1)}


def build_review_queue(out_root, run_name, cap):
    items = []
    for draft_path in sorted((out_root / "_staging").glob("*/manifest_draft.json")):
        d = json.loads(draft_path.read_text(encoding="utf-8"))
        series = d["folder"]
        for im in d.get("images", []):
            if im["decision"] != "review":
                continue
            ev = im["evidence"]
            reason = (im.get("reasons") or ["unknown"])[0]
            items.append({
                "path": str((out_root / "_staging" / series / "originals" / im["file"]).resolve()),
                "model": series, "series": series, "pic_id": im["pic_id"],
                "view": "rear",
                "vehicle_box": (ev.get("main") or {}).get("box"),
                "reason": ";".join(im.get("reasons") or []),
                "priority": REVIEW_PRIORITY.get(reason, 0),
                "tail_max": ev["tail_lights"]["max_conf"],
                "front_max": ev["front_parts"]["front_max_conf"],
                "p_rear": (ev.get("orientation") or {}).get("p_rear", 0.0),
                "evidence": {
                    "decision": ev["decision"], "reasons": ev.get("reasons"),
                    "main": ev.get("main"),
                    "tail_lights": ev["tail_lights"],
                    "front_parts": ev["front_parts"],
                    "orientation": ev.get("orientation"),
                },
            })
    items.sort(key=lambda x: (x["priority"], x["tail_max"]), reverse=True)
    total = len(items)
    if cap and cap > 0:
        items = items[:cap]
    review_dir = out_root / "_review" / run_name
    review_dir.mkdir(parents=True, exist_ok=True)
    queue_path = review_dir / "queue.json"
    queue_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return queue_path, total, len(items)


def main():
    ap = argparse.ArgumentParser(description="新浪车尾爬虫 v2（staging + 门控）")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--candidates", type=int, default=150)
    ap.add_argument("--original-budget", type=int, default=40)
    ap.add_argument("--review-cap", type=int, default=150)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--delay", type=float, default=0.08)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--max-pages", type=int, default=10)
    ap.add_argument("--det-imgsz", type=int, default=640)
    ap.add_argument("--thumb-det-imgsz", type=int, default=448)
    ap.add_argument("--gate-config", default=str(PROJECT_ROOT / "data" / "rear_gate_config.json"))
    ap.add_argument("--run-name", default="pilot")
    ap.add_argument("--series", type=int, nargs="+", default=[])
    ap.add_argument("--series-file", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit-series", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.gate_config)
    cfg["vehicle"]["imgsz"] = args.det_imgsz
    cfg["thumb"]["imgsz"] = args.thumb_det_imgsz
    config_sha = hashlib.sha256(
        json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()
    args.config_sha256 = config_sha

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / f"crawl_{args.run_name}.log"
    limiter = RateLimiter(args.delay)
    client = HttpClient(limiter, args.timeout, args.retries)

    log("加载车系索引…", log_path)
    index = discover_series(client)
    series_ids = list(args.series)
    if args.series_file:
        with open(args.series_file, encoding="utf-8") as f:
            series_ids += [int(x.strip()) for x in f if x.strip()]
    if series_ids:
        targets = [(sid, index.get(sid) or fetch_series_name(client, sid))
                   for sid in dict.fromkeys(series_ids)]
    elif args.all:
        targets = sorted(index.items())
    else:
        raise SystemExit("请指定 --all、--series 或 --series-file")
    if args.limit_series:
        targets = targets[: args.limit_series]
    log(f"目标 {len(targets)} 车系 | run={args.run_name} | 候选 {args.candidates} | "
        f"原图预算 {args.original_budget} | review cap {args.review_cap}", log_path)
    if args.dry_run:
        return 0

    start = time.monotonic()
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(process_series, sid, name, args, cfg, out_root, client): (sid, name)
            for sid, name in targets
        }
        for i, fut in enumerate(as_completed(futures), 1):
            sid, name = futures[fut]
            try:
                r = fut.result()
            except Exception as exc:
                r = {"series_id": sid, "series_name": name, "status": "failed",
                     "keep": 0, "review": 0, "error": str(exc)}
            rows.append(r)
            if i % 5 == 0 or i == len(targets):
                log(f"进度 {i}/{len(targets)} | keep={sum(x.get('keep',0) for x in rows)} "
                    f"review={sum(x.get('review',0) for x in rows)}", log_path)

    rows.sort(key=lambda x: x.get("series_id", 0))
    import csv
    fields = ["series_id", "series_name", "status", "keep", "review",
              "candidates", "thumb_pass", "elapsed_s", "error"]
    for summary_path in (out_root / "rear_summary.csv",
                         out_root / f"rear_summary_{args.run_name}.csv"):
        with summary_path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fields})

    queue_path, total_review, queued = build_review_queue(
        out_root, args.run_name, args.review_cap)
    meta = {
        "run_name": args.run_name, "out": str(out_root),
        "gate_config": args.gate_config, "gate_config_sha256": config_sha,
        "series": len(targets), "keep": sum(x.get("keep", 0) for x in rows),
        "review_saved": sum(x.get("review", 0) for x in rows),
        "review_total": total_review, "review_queued": queued,
        "elapsed_s": round(time.monotonic() - start, 1),
        "args": vars(args),
    }
    meta_text = json.dumps(meta, ensure_ascii=False, indent=2)
    (out_root / "run_meta.json").write_text(meta_text, encoding="utf-8")
    (out_root / f"run_meta_{args.run_name}.json").write_text(meta_text, encoding="utf-8")
    log(f"完成：keep={meta['keep']} review_saved={meta['review_saved']} "
        f"review_total={total_review} queued={queued} -> {queue_path}", log_path)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
