#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""新浪汽车图片爬虫：按车系抓取前 N 张原图。

站点结构（2026-10 实测）：
  - 图片索引页 https://db.auto.sina.com.cn/photo/ 内嵌全部品牌/车系，
    每个车系形如 /photo/s2654.html。
  - 车系图片列表 /photo/s{id}-0-0-0-0-0-{page}.html，服务端渲染。
  - 缩略图 .../autoimg/car|car1|car2/xx/xx/{pic_id}_340.jpg，
    原图同路径把 _340 换成 _src 即可。

输出结构（--out 默认为 E:\\数据集\\sina）：
  2654_Giulia朱丽叶/
    1.jpg
    2.jpg
    ...
    manifest.json      # 序号 -> 图片 ID / 原图 URL
  series_index.json    # 车系 ID -> 车系名
  failures.csv         # 失败车系
  crawl.log

示例：
  python crawl_sina_photos.py --all                 # 全站所有车系，每个前 20 张
  python crawl_sina_photos.py --series 2654 2601    # 指定车系
  python crawl_sina_photos.py --all --limit 5       # 先小规模试跑
  python crawl_sina_photos.py --all --dry-run       # 只发现车系，不下载

脚本可重复运行：已完成的目录会跳过，未完成的会续传。
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import requests


BASE = "https://db.auto.sina.com.cn"
INDEX_URL = f"{BASE}/photo/"
DEFAULT_OUT = r"E:\数据集\sina"

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)

SERIES_LINK_RE = re.compile(
    r'<a\b[^>]*href=["\'](?:https?:)?//db\.auto\.sina\.com\.cn/photo/s(\d+)\.html["\']'
    r'[^>]*>(.*?)</a>',
    re.I | re.S,
)
THUMB_RE = re.compile(
    r'(?:(?:https?:)?//[^"\'\s<>]+?/autoimg/car\d*/[^"\'\s<>]+?_340\.jpg)',
    re.I,
)
PIC_ID_RE = re.compile(r'/(\d+)_340\.jpg$', re.I)
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.I | re.S)
TOTAL_RE = re.compile(r"共<em>(\d+)</em>张")
TAG_RE = re.compile(r"<[^>]+>")
INVALID_FILE_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

MIN_IMAGE_BYTES = 10_000


def log(message: str, log_path: Path | None = None) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    if log_path is not None:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def strip_tags(value: str) -> str:
    return html.unescape(TAG_RE.sub("", value)).replace("\xa0", " ").strip()


def safe_name(value: str, limit: int = 80) -> str:
    value = INVALID_FILE_CHARS.sub("_", value)
    value = re.sub(r"\s+", " ", value).strip().rstrip(". ")
    return value[:limit] or "unknown"


class RateLimiter:
    """全局请求节流：所有线程共享一个最小请求间隔。"""

    def __init__(self, delay: float) -> None:
        self.delay = max(0.0, delay)
        self._lock = threading.Lock()
        self._next_at = 0.0

    def wait(self) -> None:
        if self.delay <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait_for = max(0.0, self._next_at - now)
            self._next_at = max(now, self._next_at) + self.delay * random.uniform(0.8, 1.25)
        if wait_for > 0:
            time.sleep(wait_for)


class HttpClient:
    """线程内复用 requests.Session，带重试与退避。"""

    def __init__(self, limiter: RateLimiter, timeout: float, retries: int) -> None:
        self.limiter = limiter
        self.timeout = timeout
        self.retries = max(1, retries)
        self._local = threading.local()

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(
                {
                    "User-Agent": UA,
                    "Accept": "text/html,application/xhtml+xml,image/avif,image/webp,image/*,*/*;q=0.8",
                    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                    "Referer": BASE + "/photo/",
                }
            )
            self._local.session = session
        return session

    def get(self, url: str) -> requests.Response | None:
        """GET；404 返回 None，其它错误重试后抛异常。"""
        last_error: Exception | None = None
        for attempt in range(self.retries):
            self.limiter.wait()
            try:
                response = self._session().get(url, timeout=self.timeout)
                if response.status_code == 200:
                    return response
                if response.status_code == 404:
                    return None
                if response.status_code in (403, 429) or response.status_code >= 500:
                    retry_after = response.headers.get("Retry-After", "")
                    backoff = float(retry_after) if retry_after.isdigit() else 1.5 * (2**attempt)
                    time.sleep(min(backoff, 30.0))
                    last_error = requests.HTTPError(
                        f"HTTP {response.status_code}", response=response
                    )
                    continue
                response.raise_for_status()
            except (requests.RequestException, OSError) as exc:
                last_error = exc
                time.sleep(min(1.0 * (2**attempt), 20.0))
        if last_error is not None:
            raise last_error
        return None


@dataclass
class Candidate:
    pic_id: str
    thumb_url: str

    @property
    def original_url(self) -> str:
        return re.sub(r"_340\.jpg$", "_src.jpg", self.thumb_url, flags=re.I)


@dataclass
class SeriesResult:
    series_id: int
    name: str
    downloaded: int = 0
    total_available: int = 0
    status: str = ""
    error: str = ""
    folder: str = ""
    extra: dict = field(default_factory=dict)


def discover_series(client: HttpClient) -> dict[int, str]:
    response = client.get(INDEX_URL)
    if response is None:
        raise RuntimeError(f"无法访问图片索引页: {INDEX_URL}")
    found: dict[int, str] = {}
    for match in SERIES_LINK_RE.finditer(response.text):
        series_id = int(match.group(1))
        name = strip_tags(match.group(2))
        if not name:
            continue
        # 索引页可能重复出现同一车系；保留第一次出现的名称。
        found.setdefault(series_id, name)
    if not found:
        raise RuntimeError("索引页未解析到任何车系，页面结构可能已变化")
    return found


def fetch_series_name(client: HttpClient, series_id: int) -> str:
    response = client.get(f"{BASE}/photo/s{series_id}.html")
    if response is None:
        return str(series_id)
    match = TITLE_RE.search(response.text)
    if not match:
        return str(series_id)
    title = strip_tags(match.group(1))
    # 【Giulia朱丽叶图片】Giulia朱丽叶图片大全 -新浪汽车
    name_match = re.match(r"【(.+?)图片】", title)
    if name_match:
        return name_match.group(1).strip()
    return title.split(" -")[0].strip() or str(series_id)


def collect_candidates(
    client: HttpClient,
    series_id: int,
    want: int,
    max_pages: int,
) -> tuple[list[Candidate], int]:
    """按列表顺序收集候选原图，多收集几张用于失败兜底。"""
    seen: set[str] = set()
    candidates: list[Candidate] = []
    total_available = 0
    buffer = max(5, want // 4)

    for page in range(1, max_pages + 1):
        url = f"{BASE}/photo/s{series_id}-0-0-0-0-0-{page}.html"
        response = client.get(url)
        if response is None:
            break
        text = response.text

        if page == 1:
            total_match = TOTAL_RE.search(text)
            if total_match:
                total_available = int(total_match.group(1))

        page_added = 0
        for match in THUMB_RE.finditer(text):
            thumb = match.group(0)
            if thumb.startswith("//"):
                thumb = "https:" + thumb
            pic_id_match = PIC_ID_RE.search(thumb)
            if not pic_id_match:
                continue
            pic_id = pic_id_match.group(1)
            if pic_id in seen:
                continue
            seen.add(pic_id)
            candidates.append(Candidate(pic_id=pic_id, thumb_url=thumb))
            page_added += 1

        if page_added == 0:
            break
        if len(candidates) >= want + buffer:
            break

    return candidates, total_available


def load_manifest(folder: Path) -> dict:
    path = folder / "manifest.json"
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_manifest(folder: Path, manifest: dict) -> None:
    path = folder / "manifest.json"
    tmp = folder / "manifest.json.part"
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def valid_existing_images(folder: Path, manifest: dict) -> dict[int, dict]:
    """返回序号 -> manifest 记录，只保留文件真实存在的项。"""
    result: dict[int, dict] = {}
    for item in manifest.get("images", []):
        try:
            index = int(item["index"])
        except (KeyError, TypeError, ValueError):
            continue
        file_path = folder / str(item.get("file") or f"{index}.jpg")
        try:
            if file_path.is_file() and file_path.stat().st_size >= MIN_IMAGE_BYTES:
                result[index] = item
        except OSError:
            continue
    return result


def download_image(
    client: HttpClient,
    candidate: Candidate,
    dest: Path,
) -> bool:
    try:
        response = client.get(candidate.original_url)
    except Exception:
        # 原图 404 时，部分老图可能没有 _src 版本，退回 340 缩略图。
        try:
            response = client.get(candidate.thumb_url)
        except Exception:
            return False
    if response is None:
        return False

    content_type = response.headers.get("Content-Type", "").lower()
    if content_type and "image" not in content_type:
        return False
    data = response.content
    if len(data) < MIN_IMAGE_BYTES:
        return False

    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, dest)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    return True


def process_series(
    series_id: int,
    name: str,
    out_root: Path,
    client: HttpClient,
    limit: int,
    max_pages: int,
    force: bool,
) -> SeriesResult:
    safe = safe_name(name)
    folder = out_root / f"{series_id}_{safe}"
    folder.mkdir(parents=True, exist_ok=True)

    manifest = {} if force else load_manifest(folder)
    if manifest.get("series_id") != series_id:
        manifest = {"series_id": series_id, "series_name": name, "images": []}

    existing = valid_existing_images(folder, manifest)
    if len(existing) >= limit:
        return SeriesResult(
            series_id=series_id,
            name=name,
            downloaded=len(existing),
            status="skipped",
            folder=str(folder),
        )

    try:
        candidates, total_available = collect_candidates(
            client, series_id, want=limit, max_pages=max_pages
        )
    except Exception as exc:
        return SeriesResult(
            series_id=series_id,
            name=name,
            status="failed",
            error=f"列表页: {exc}",
            folder=str(folder),
        )

    if not candidates:
        return SeriesResult(
            series_id=series_id,
            name=name,
            status="empty",
            error="没有解析到图片",
            folder=str(folder),
        )

    used_ids = {str(item.get("id")) for item in existing.values()}
    next_index = max(existing, default=0) + 1
    images = list(existing.values())
    downloaded_now = 0

    for candidate in candidates:
        if len(images) >= limit:
            break
        if candidate.pic_id in used_ids:
            continue
        dest = folder / f"{next_index}.jpg"
        if download_image(client, candidate, dest):
            record = {
                "index": next_index,
                "file": dest.name,
                "id": candidate.pic_id,
                "url": candidate.original_url,
                "thumb": candidate.thumb_url,
            }
            images.append(record)
            used_ids.add(candidate.pic_id)
            next_index += 1
            downloaded_now += 1

    images.sort(key=lambda item: item["index"])
    manifest.update(
        {
            "series_id": series_id,
            "series_name": name,
            "images": images,
            "total_available": total_available,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    save_manifest(folder, manifest)

    if len(images) >= limit:
        status = "done"
    elif images:
        status = "short"
    else:
        status = "failed"
    return SeriesResult(
        series_id=series_id,
        name=name,
        downloaded=downloaded_now,
        total_available=total_available,
        status=status,
        error="" if images else "所有图片下载失败",
        folder=str(folder),
    )


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="爬取新浪汽车图片：每个车系前 N 张原图，按车系目录保存。"
    )
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"输出根目录（默认 {DEFAULT_OUT}）")
    parser.add_argument("--limit", type=int, default=20, help="每个车系抓取张数（默认 20）")
    parser.add_argument("--workers", type=int, default=8, help="并发车系数（默认 8）")
    parser.add_argument("--delay", type=float, default=0.1, help="全局请求最小间隔秒（默认 0.1）")
    parser.add_argument("--timeout", type=float, default=20.0, help="单请求超时秒（默认 20）")
    parser.add_argument("--retries", type=int, default=3, help="失败重试次数（默认 3）")
    parser.add_argument("--max-pages", type=int, default=5, help="每个车系最多翻页数（默认 5）")
    parser.add_argument("--all", action="store_true", help="抓取索引页里的全部车系")
    parser.add_argument("--series", type=int, nargs="+", default=[], help="指定车系 ID，如 2654")
    parser.add_argument("--series-file", help="车系 ID 文本文件，每行一个")
    parser.add_argument("--dry-run", action="store_true", help="只发现车系并写出索引，不下载")
    parser.add_argument("--force", action="store_true", help="忽略已有进度，重新抓取")
    parser.add_argument("--limit-series", type=int, default=0, help="仅处理前 N 个车系（调试用）")
    return parser.parse_args(argv)


def resolve_series(args: argparse.Namespace, index: dict[int, str]) -> list[tuple[int, str]]:
    if args.series:
        ids = list(dict.fromkeys(args.series))
        return [(sid, index.get(sid) or str(sid)) for sid in ids]
    if args.series_file:
        ids = []
        with open(args.series_file, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    ids.append(int(line))
        ids = list(dict.fromkeys(ids))
        return [(sid, index.get(sid) or str(sid)) for sid in ids]
    if args.all:
        return sorted(index.items())
    raise SystemExit("请指定 --all、--series 或 --series-file 之一")


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    if args.limit <= 0:
        raise SystemExit("--limit 必须大于 0")
    if args.workers <= 0:
        raise SystemExit("--workers 必须大于 0")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "crawl.log"
    limiter = RateLimiter(args.delay)
    client = HttpClient(limiter, args.timeout, args.retries)

    log("发现车系索引中…", log_path)
    index = discover_series(client)
    index_path = out_root / "series_index.json"
    with index_path.open("w", encoding="utf-8") as fh:
        json.dump({str(k): v for k, v in sorted(index.items())}, fh, ensure_ascii=False, indent=2)
    log(f"发现 {len(index)} 个车系，索引已写入 {index_path}", log_path)

    targets = resolve_series(args, index)
    if args.limit_series > 0:
        targets = targets[: args.limit_series]

    # 兜底：索引里没有名称的指定车系，单独取标题补名。
    targets = [
        (sid, name if name != str(sid) else fetch_series_name(client, sid))
        for sid, name in targets
    ]

    if args.dry_run:
        log(f"dry-run：将处理 {len(targets)} 个车系，每个 {args.limit} 张", log_path)
        return 0

    log(
        f"开始抓取 {len(targets)} 个车系，每个前 {args.limit} 张，"
        f"并发 {args.workers}，间隔 {args.delay}s",
        log_path,
    )

    start = time.monotonic()
    finished = 0
    failures: list[SeriesResult] = []
    total_new = 0
    stats: dict[str, int] = {}
    lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_series,
                sid,
                name,
                out_root,
                client,
                args.limit,
                args.max_pages,
                args.force,
            ): (sid, name)
            for sid, name in targets
        }
        for future in as_completed(futures):
            sid, name = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # 单任务异常不影响整体
                result = SeriesResult(
                    series_id=sid,
                    name=name,
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
            with lock:
                finished += 1
                total_new += result.downloaded if result.status != "skipped" else 0
                stats[result.status] = stats.get(result.status, 0) + 1
                if result.status in ("failed", "empty", "short"):
                    failures.append(result)
                if finished % 10 == 0 or finished == len(targets):
                    elapsed = time.monotonic() - start
                    rate = finished / elapsed if elapsed else 0
                    eta_min = (len(targets) - finished) / rate / 60 if rate else 0
                    log(
                        f"进度 {finished}/{len(targets)} "
                        f"({finished / len(targets):.1%}) | 新增图片 {total_new} | "
                        f"{rate:.2f} 车系/s | 预计剩余 {eta_min:.0f} 分钟",
                        log_path,
                    )

    failures_path = out_root / "failures.csv"
    with failures_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["series_id", "series_name", "status", "downloaded", "error", "folder"])
        for result in failures:
            writer.writerow(
                [
                    result.series_id,
                    result.name,
                    result.status,
                    result.downloaded,
                    result.error,
                    result.folder,
                ]
            )

    summary = ", ".join(f"{k}={v}" for k, v in sorted(stats.items()))
    log(f"完成。{summary}；失败/不完整清单: {failures_path}", log_path)
    return 0 if not any(r.status == "failed" for r in failures) else 1


if __name__ == "__main__":
    sys.exit(main())
