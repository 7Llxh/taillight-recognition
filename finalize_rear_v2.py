# -*- coding: utf-8 -*-
"""把 crawl_sina_rear_v2.py 的 staging + 人工复核结果写成最终 sina_rear_v2/<series>/。

- auto keep + 人工复核 keep 进入最终集；
- 未复核的 review 不进入最终集；
- 支持全局 sha256 精确去重和每系列 --limit。
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_decisions(path):
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            key = d.get("id") or f"{d.get('series', '')}:{d.get('pic_id', '')}"
            out[key] = d
    return out


def load_candidates(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out[d.get("pic_id")] = d
    return out


def main():
    ap = argparse.ArgumentParser(description="finalize sina_rear_v2")
    ap.add_argument("--root", default=r"E:\数据集\sina_rear_v2")
    ap.add_argument("--series-file", default=None)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--review-decisions", default=None)
    ap.add_argument("--auto-review-rule", action="store_true",
                    help="未复核 review 项按试点决策反推的高精度规则自动 keep（无 false keep）")
    ap.add_argument("--reject-high-risk", action="store_true",
                    help="丢弃车辆框贴边且占比 >=65% 的近景/特写（人工 keep 不受影响）")
    ap.add_argument("--dedupe-exact", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    wanted = None
    if args.series_file:
        with open(args.series_file, encoding="utf-8") as f:
            wanted = {int(x.strip()) for x in f if x.strip()}
    decisions = load_decisions(args.review_decisions)
    seen_sha = set()
    total_keep = total_review_keep = total_auto_review = total_manual_reject = 0
    total_high_risk = 0
    rows = []

    for draft_path in sorted((root / "_staging").glob("*/manifest_draft.json")):
        draft = json.loads(draft_path.read_text(encoding="utf-8"))
        sid = draft["series_id"]
        if wanted is not None and sid not in wanted:
            continue
        series = draft["folder"]
        staging = root / "_staging" / series / "originals"
        final_dir = root / series
        final_manifest = final_dir / "manifest.json"
        if final_manifest.exists() and not args.force:
            continue
        if args.force and final_dir.exists():
            shutil.rmtree(final_dir)
        final_dir.mkdir(parents=True, exist_ok=True)

        cands = load_candidates(root / "_staging" / series / "candidates.jsonl")
        manual, auto_review, auto = [], [], []
        for im in draft.get("images", []):
            key = f"{series}:{im['pic_id']}"
            dec = decisions.get(key)
            if im["decision"] == "keep":
                auto.append(im)
            elif im["decision"] == "review":
                if dec and dec.get("decision") == "keep" and dec.get("view", "rear") == "rear":
                    manual.append(im)
                elif dec and dec.get("decision") == "reject":
                    total_manual_reject += 1
                elif args.auto_review_rule:
                    ev = im["evidence"]
                    ori = ev.get("orientation") or {}
                    tail = (ev.get("tail_lights") or {}).get("max_conf", 0.0)
                    # 在 150 张试点复核上：31 张 true rear / 0 张 false keep
                    if (ori.get("p_rear", 0.0) >= 0.10
                            and ori.get("p_side", 0.0) < 0.50
                            and ori.get("p_front", 0.0) <= 0.50
                            and tail >= 0.84):
                        auto_review.append(im)
        manual.sort(key=lambda x: x["evidence"]["tail_lights"]["max_conf"], reverse=True)
        auto_review.sort(key=lambda x: x["evidence"]["tail_lights"]["max_conf"], reverse=True)
        auto.sort(key=lambda x: x["evidence"].get("rank_score", 0.0), reverse=True)

        def high_risk(im):
            ev = im.get("evidence") or {}
            main = ev.get("main") or {}
            return ((main.get("area_ratio") or 0) >= 0.65
                    and (main.get("border_touch") or 0) >= 1)

        selected = []
        for im in manual + auto_review + auto:
            if len(selected) >= args.limit:
                break
            if args.reject_high_risk and im not in manual and high_risk(im):
                total_high_risk += 1
                continue
            src = staging / im["file"]
            if not src.exists():
                continue
            sha = sha256_file(src)
            if args.dedupe_exact and sha in seen_sha:
                continue
            seen_sha.add(sha)
            selected.append((im, src, sha))

        images = []
        for idx, (im, src, sha) in enumerate(selected, 1):
            dst = final_dir / f"{idx}.jpg"
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            ev = im["evidence"]
            images.append({
                "index": idx, "file": dst.name, "id": im["pic_id"],
                "url": im.get("original_url", ""), "thumb": im.get("thumb_url", ""),
                "view": "rear",
                "confidence": (ev.get("orientation") or {}).get("p_rear", 0.0),
                "decision": ("keep_manual" if im in manual else
                             "keep_auto_review" if im in auto_review else "keep_auto"),
                "tier": ev.get("tier"), "reasons": ev.get("reasons", []),
                "vehicle_box": (ev.get("main") or {}).get("box"),
                "vehicle_area_ratio": (ev.get("main") or {}).get("area_ratio"),
                "center_dist": (ev.get("main") or {}).get("center_dist"),
                "border_touch": (ev.get("main") or {}).get("border_touch"),
                "runner_up_ratio": ev.get("runner_up_ratio"),
                "main_ambiguous": ev.get("main_ambiguous"),
                "orientation": ev.get("orientation"),
                "tail_lights": ev.get("tail_lights"),
                "front_parts": ev.get("front_parts"),
                "sha256": sha, "source_kind": "original",
            })

        manifest = {
            "schema_version": 2,
            "gate_version": draft.get("gate_version", "rear_gate_v2.0"),
            "gate_config_sha256": draft.get("gate_config_sha256"),
            "series_id": sid, "series_name": draft.get("series_name", ""),
            "mode": "rear_only",
            "counts": {
                "keep_auto": sum(1 for im in selected if im[0]["decision"] == "keep"),
                "keep_manual": sum(1 for im in selected if im[0] in manual),
                "keep_auto_review": sum(1 for im in selected if im[0] in auto_review),
                "manual_reject": sum(
                    1 for im in draft.get("images", [])
                    if im["decision"] == "review"
                    and decisions.get(f"{series}:{im['pic_id']}", {}).get("decision") == "reject"),
                "review_pending": sum(
                    1 for im in draft.get("images", [])
                    if im["decision"] == "review"
                    and f"{series}:{im['pic_id']}" not in decisions
                    and im not in auto_review),
                "high_risk_dropped": sum(
                    1 for im in draft.get("images", [])
                    if im not in manual and high_risk(im)
                    and args.reject_high_risk
                    and im in auto_review + auto),
                "kept_final": len(images),
            },
            "images": images,
        }
        (final_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        # 候选级 CSV：保留所有候选和最终 kept 标记
        fields = ["series_id", "series_name", "pic_id", "thumb_url", "original_url",
                  "status", "thumb_pass", "thumb_reason", "thumb_p_rear",
                  "thumb_p_front", "thumb_p_side", "width", "height", "bytes",
                  "sha256", "decision", "reasons", "tail_max", "front_max",
                  "p_rear", "vehicle_area_ratio", "review_decision", "review_view",
                  "review_error", "kept", "final_index"]
        final_index = {im["pic_id"]: i for i, (im, _, _) in enumerate(selected, 1)}
        with (final_dir / "rear_filter.csv").open(
                "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for pic_id, r in cands.items():
                dec = decisions.get(f"{series}:{pic_id}", {})
                out = {k: r.get(k, "") for k in fields}
                out.update({
                    "series_id": sid, "series_name": draft.get("series_name", ""),
                    "pic_id": pic_id,
                    "review_decision": dec.get("decision", ""),
                    "review_view": dec.get("view", ""),
                    "review_error": dec.get("error_type", ""),
                    "kept": 1 if pic_id in final_index else 0,
                    "final_index": final_index.get(pic_id, ""),
                })
                w.writerow(out)

        total_keep += len(images)
        n_manual = sum(1 for im in selected if im[0] in manual)
        n_auto_review = sum(1 for im in selected if im[0] in auto_review)
        total_review_keep += n_manual
        total_auto_review += n_auto_review
        rows.append({"series_id": sid, "series_name": draft.get("series_name", ""),
                     "kept_final": len(images), "review_keep": n_manual,
                     "auto_review_keep": n_auto_review})
        print(f"{series}: {len(images)} 张（manual {n_manual}, auto_review {n_auto_review}）")

    print(f"完成: 总 keep={total_keep}（人工复核 keep={total_review_keep}, "
          f"auto-review keep={total_auto_review}），"
          f"人工 reject={total_manual_reject}，高风险丢弃={total_high_risk}，"
          f"系列 {len(rows)}")
    with (root / "finalize_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["series_id", "series_name", "kept_final",
                                          "review_keep", "auto_review_keep"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
