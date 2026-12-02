#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""新浪汽车图片爬虫（车尾专用模式）。

流程：
  1. 从车系列表页收集多个候选（默认 100 个，可跨页）
  2. 只下载 340px 缩略图，用 YOLOv8s 检测车辆 + 朝向分类器判 front/rear/side
     - 车辆框占图 <3%（背景车/内饰）直接视为无车
  3. 只对缩略图判定为 rear 的候选下载 _src 原图
  4. 用下载后的原图再判一次 rear（阈值 0.9 + margin 0.3）才落盘
  5. rear_filter.csv 的 kept 列记录最终去留；非车尾图不落盘

复用 crawl_sina_photos.py 的索引发现、HTTP/限速、目录命名等。

示例：
  python crawl_sina_rear.py --series 2654 --limit 20 --candidates 100
  python crawl_sina_rear.py --all --out E:\\数据集\\sina_rear --limit 20 --candidates 100
  python crawl_sina_rear.py --series 2654 --limit 5 --candidates 40 --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from carident.crawl.crawl_sina_photos import (
    BASE,
    Candidate,
    HttpClient,
    RateLimiter,
    THUMB_RE,
    discover_series,
    fetch_series_name,
    load_manifest,
    log,
    safe_name,
    save_manifest,
    valid_existing_images,
)
from carident.paths import PROJECT_ROOT

DET_MODEL_PATH = PROJECT_ROOT / "weights" / "yolov8s.pt"
ORI_MODEL_PATH = PROJECT_ROOT / "runs" / "cls" / "orientation" / "weights" / "best.pt"
DEFAULT_OUT = r"E:\数据集\sina_rear"


def collect_candidates(
    client: HttpClient,
    series_id: int,
    max_candidates: int,
    max_pages: int,
) -> list[Candidate]:
    seen: set[str] = set()
    out: list[Candidate] = []
    for page in range(1, max_pages + 1):
        url = f"{BASE}/photo/s{series_id}-0-0-0-0-0-{page}.html"
        response = client.get(url)
        if response is None:
            break
        added = 0
        for match in THUMB_RE.finditer(response.text):
            thumb = match.group(0)
            if thumb.startswith("//"):
                thumb = "https:" + thumb
            pic_id = thumb.rsplit("/", 1)[-1].replace("_340.jpg", "")
            if pic_id in seen:
                continue
            seen.add(pic_id)
            out.append(Candidate(pic_id=pic_id, thumb_url=thumb))
            added += 1
            if len(out) >= max_candidates:
                return out
        if added == 0:
            break
    return out


def decode_image(data: bytes):
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def fetch_thumb(client: HttpClient, candidate: Candidate):
    try:
        response = client.get(candidate.thumb_url)
    except Exception:
        return None
    if response is None or len(response.content) < 5_000:
        return None
    return decode_image(response.content)


def crop_from_detection(image, result, min_vehicle_ratio=0.03, interior_filter=False):
    h, w = image.shape[:2]
    if result.boxes is None or len(result.boxes) == 0:
        return None
    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    idx = int(np.argmax(areas * confs))
    x1, y1, x2, y2 = [int(v) for v in boxes[idx]]

    # 最大车辆框占比太小 -> 多半是内饰里透过玻璃拍到的背景车，直接当作无车
    area_ratio = float(areas[idx]) / max(h * w, 1)
    if min_vehicle_ratio > 0 and area_ratio < min_vehicle_ratio:
        return None
    # 可选：车辆很小 + 画面边缘密集 -> 内饰/特写
    if interior_filter and area_ratio < 0.10:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 160)
        if float((edges > 0).mean()) > 0.08:
            return None

    pad = int(0.06 * max(x2 - x1, y2 - y1))
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = image[y1:y2, x1:x2]
    return crop if crop.size else None


def classify_batch(images, det_model, ori_model, batch_size: int, det_imgsz: int = 448,
                   min_vehicle_ratio: float = 0.03, interior_filter: bool = False):
    """返回与 images 等长的 [(view, confidence, probs), ...]，无车/背景车为 None。"""
    results = [None] * len(images)
    valid = [(i, image) for i, image in enumerate(images) if image is not None]
    if not valid:
        return results

    det_results = det_model.predict(
        [image for _, image in valid],
        classes=[2, 5, 7],
        conf=0.35,
        imgsz=det_imgsz,
        verbose=False,
        batch=batch_size,
    )
    crops = []
    crop_indices = []
    for (i, image), det_result in zip(valid, det_results):
        crop = crop_from_detection(image, det_result, min_vehicle_ratio, interior_filter)
        if crop is not None:
            crops.append(crop)
            crop_indices.append(i)

    if not crops:
        return results

    preds = ori_model.predict(
        crops, imgsz=224, verbose=False, batch=batch_size
    )
    for i, pred in zip(crop_indices, preds):
        probs = pred.probs
        top = int(probs.top1)
        view = pred.names[top]
        conf = float(probs.top1conf)
        raw = {pred.names[k]: float(probs.data[k]) for k in range(len(pred.names))}
        results[i] = (view, conf, raw)
    return results


def download_original(client: HttpClient, candidate: Candidate) -> bytes | None:
    try:
        response = client.get(candidate.original_url)
    except Exception:
        try:
            response = client.get(candidate.thumb_url)
        except Exception:
            return None
    if response is None:
        return None
    data = response.content
    if len(data) < 10_000:
        return None
    ctype = response.headers.get("Content-Type", "").lower()
    if ctype and "image" not in ctype:
        return None
    return data


def process_series(
    series_id: int,
    name: str,
    out_root: Path,
    client: HttpClient,
    det_model,
    ori_model,
    limit: int,
    max_candidates: int,
    max_pages: int,
    threshold: float,
    margin: float,
    batch_size: int,
    det_imgsz: int,
    min_vehicle_ratio: float,
    interior_filter: bool,
    model_lock: threading.Lock,
) -> dict:
    folder = out_root / f"{series_id}_{safe_name(name)}"
    manifest = load_manifest(folder)
    if manifest.get("series_id") != series_id:
        manifest = {
            "series_id": series_id,
            "series_name": name,
            "mode": "rear_only",
            "images": [],
        }
    existing = valid_existing_images(folder, manifest)
    if len(existing) >= limit:
        return {"series_id": series_id, "status": "skipped", "kept": len(existing)}

    candidates = collect_candidates(client, series_id, max_candidates, max_pages)
    if not candidates:
        return {"series_id": series_id, "status": "empty", "kept": 0}

    used_ids = {str(item.get("id")) for item in existing.values()}
    next_index = max(existing, default=0) + 1
    selected = []
    filter_rows = []
    need = limit - len(existing)
    processed = 0

    # 按批下载缩略图并判断，凑够车尾就停止；避免把 100 张全部下完。
    for chunk_start in range(0, len(candidates), batch_size):
        chunk = candidates[chunk_start : chunk_start + batch_size]
        thumbs = []
        with ThreadPoolExecutor(max_workers=min(8, len(chunk))) as pool:
            futures = [pool.submit(fetch_thumb, client, c) for c in chunk]
            for f in futures:
                try:
                    thumbs.append(f.result())
                except Exception:
                    thumbs.append(None)

        with model_lock:
            classified = classify_batch(
                thumbs, det_model, ori_model, batch_size, det_imgsz,
                min_vehicle_ratio, interior_filter,
            )

        for j, (candidate, info) in enumerate(zip(chunk, classified)):
            view, conf, probs = info if info else ("none", 0.0, {})
            is_rear = (
                view == "rear"
                and conf >= threshold
                and conf - probs.get("front", 0.0) >= margin
            )
            filter_rows.append(
                {
                    "candidate": chunk_start + j + 1,
                    "pic_id": candidate.pic_id,
                    "view": view,
                    "confidence": f"{conf:.4f}",
                    "front": f"{probs.get('front', 0.0):.4f}",
                    "rear": f"{probs.get('rear', 0.0):.4f}",
                    "side": f"{probs.get('side', 0.0):.4f}",
                    "kept": "",
                    "original_view": "",
                    "original_confidence": "",
                }
            )
            if is_rear and candidate.pic_id not in used_ids:
                selected.append(candidate)
        processed += len(chunk)
        if len(selected) >= need:
            break

    if not selected:
        return {
            "series_id": series_id,
            "status": "no_rear",
            "kept": len(existing),
            "candidates": len(candidates),
        }

    # 只对车尾候选下载原图
    originals = []
    with ThreadPoolExecutor(max_workers=min(8, len(selected))) as pool:
        futures = [pool.submit(download_original, client, c) for c in selected]
        for f in futures:
            try:
                originals.append(f.result())
            except Exception:
                originals.append(None)

    # 用下载后的原图再判一次：缩略图可能拍到背景车，原图判定才落盘
    decoded = [decode_image(d) for d in originals]
    with model_lock:
        reclassified = classify_batch(
            decoded, det_model, ori_model, batch_size, det_imgsz,
            min_vehicle_ratio, interior_filter,
        )

    folder.mkdir(parents=True, exist_ok=True)
    images = list(existing.values())
    for candidate, data, info in zip(selected, originals, reclassified):
        if len(images) >= limit:
            break
        row = next((r for r in filter_rows if r["pic_id"] == candidate.pic_id), None)
        if not data or not info:
            if row is not None:
                row["kept"] = "0"
            continue
        view, conf, probs = info
        if row is not None:
            row["original_view"] = view
            row["original_confidence"] = f"{conf:.4f}"
        is_rear = (
            view == "rear"
            and conf >= threshold
            and conf - probs.get("front", 0.0) >= margin
        )
        if not is_rear:
            if row is not None:
                row["kept"] = "0"
            continue
        dest = folder / f"{next_index}.jpg"
        tmp = dest.with_suffix(".jpg.part")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, dest)
        except OSError:
            tmp.unlink(missing_ok=True)
            if row is not None:
                row["kept"] = "0"
            continue
        images.append(
            {
                "index": next_index,
                "file": dest.name,
                "id": candidate.pic_id,
                "url": candidate.original_url,
                "thumb": candidate.thumb_url,
                "view": "rear",
                "confidence": f"{conf:.4f}",
            }
        )
        if row is not None:
            row["kept"] = "1"
        next_index += 1

    # 未入选/被原图复检淘汰的候选也明确标 0，便于统计
    for row in filter_rows:
        if not row.get("kept"):
            row["kept"] = "0"

    if images:
        images.sort(key=lambda item: item["index"])
        manifest.update(
            {
                "series_id": series_id,
                "series_name": name,
                "mode": "rear_only",
                "images": images,
            "candidates_checked": processed,
                "rear_threshold": threshold,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        save_manifest(folder, manifest)
        with (folder / "rear_filter.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as fh:
            writer = csv.DictWriter(fh, fieldnames=list(filter_rows[0].keys()))
            writer.writeheader()
            writer.writerows(filter_rows)

    status = "done" if len(images) >= limit else "short_rear"
    return {
        "series_id": series_id,
        "status": status,
        "kept": len(images),
        "candidates": len(candidates),
    }


def parse_args(argv: Iterable[str] | None = None):
    parser = argparse.ArgumentParser(description="爬取新浪汽车图片，仅保留车尾原图")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=20, help="每车型保留车尾图数量")
    parser.add_argument("--candidates", type=int, default=100, help="每车型最多检查的候选图数")
    parser.add_argument("--workers", type=int, default=6, help="并发车系数")
    parser.add_argument("--delay", type=float, default=0.08, help="全局请求最小间隔")
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--max-pages", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16, help="推理批大小")
    parser.add_argument("--det-imgsz", type=int, default=448, help="车辆检测输入尺寸")
    parser.add_argument("--rear-threshold", type=float, default=0.75,
                        help="原图复检时 rear 的最低置信度")
    parser.add_argument("--rear-margin", type=float, default=0.3,
                        help="原图复检时 rear 需领先 front 的最小差值")
    parser.add_argument("--min-vehicle-ratio", type=float, default=0.03,
                        help="最大车辆框占图面积下限（低于视为背景车/内饰）")
    parser.add_argument("--interior-filter", action="store_true",
                        help="可选：车辆很小且画面边缘密集时视为内饰/特写")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--series", type=int, nargs="+", default=[])
    parser.add_argument("--series-file", help="车系 ID 文本文件，每行一个（与 --series 合并）")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-series", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "crawl_rear.log"
    limiter = RateLimiter(args.delay)
    client = HttpClient(limiter, args.timeout, args.retries)

    log("加载车系索引…", log_path)
    index = discover_series(client)
    with (out_root / "series_index.json").open("w", encoding="utf-8") as fh:
        json.dump({str(k): v for k, v in sorted(index.items())}, fh, ensure_ascii=False, indent=2)

    series_ids = list(args.series)
    if args.series_file:
        with open(args.series_file, encoding="utf-8") as fh:
            series_ids += [int(line.strip()) for line in fh if line.strip()]
    if series_ids:
        targets = [(sid, index.get(sid) or fetch_series_name(client, sid))
                   for sid in dict.fromkeys(series_ids)]
    elif args.all:
        targets = sorted(index.items())
    else:
        raise SystemExit("请指定 --all、--series 或 --series-file")
    if args.limit_series:
        targets = targets[: args.limit_series]

    log(f"目标 {len(targets)} 个车系，每个保留 {args.limit} 张车尾，候选 {args.candidates} 张", log_path)
    if args.dry_run:
        return 0

    from ultralytics import YOLO

    det_model = YOLO(str(DET_MODEL_PATH))
    ori_model = YOLO(str(ORI_MODEL_PATH))

    start = time.monotonic()
    stats = {}
    total_kept = 0
    rows = []
    model_lock = threading.Lock()
    finished = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                process_series,
                sid,
                name,
                out_root,
                client,
                det_model,
                ori_model,
                args.limit,
                args.candidates,
                args.max_pages,
                args.rear_threshold,
                args.rear_margin,
                args.batch,
                args.det_imgsz,
                args.min_vehicle_ratio,
                args.interior_filter,
                model_lock,
            ): (sid, name)
            for sid, name in targets
        }
        for future in as_completed(futures):
            sid, name = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "series_id": sid,
                    "status": "failed",
                    "kept": 0,
                    "error": str(exc),
                }
            rows.append(result)
            stats[result["status"]] = stats.get(result["status"], 0) + 1
            total_kept += result.get("kept", 0) if result["status"] != "skipped" else 0
            finished += 1
            if finished % 5 == 0 or finished == len(targets):
                elapsed = time.monotonic() - start
                rate = finished / elapsed if elapsed else 0
                log(
                    f"进度 {finished}/{len(targets)} | 新增车尾 {total_kept} | "
                    f"{rate:.2f} 车系/s | {', '.join(f'{k}={v}' for k, v in stats.items())}",
                    log_path,
                )

    with (out_root / "rear_summary.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["series_id", "status", "kept", "candidates", "error"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in writer.fieldnames})
    log(f"完成：{', '.join(f'{k}={v}' for k, v in stats.items())}", log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
