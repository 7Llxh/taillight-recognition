# -*- coding: utf-8 -*-
"""车尾重爬门控：车辆检测 + 主车选择 + 朝向/尾灯/前脸证据 + keep/review/reject。

核心原则：朝向模型只做召回型预筛；最终去留看尾灯证据，前脸（大灯/格栅）是否决证据。
"""
import argparse
import copy
import csv
import json
import math
import os
import random
import sys

import cv2
import numpy as np

from carident.models.detect_vehicle import (  # noqa: E402
    PARTS_CONF, PARTS_TTA, REAR_LIGHT_CLASSES, FRONT_PART_CLASSES,
    _predict_parts, detect_vehicle_boxes,
)
from carident.models.orientation import detect_orientation_probs  # noqa: E402
from carident.paths import PROJECT_ROOT

DEFAULT_CONFIG = {
    "thumb": {
        "det_conf": 0.20, "imgsz": 448, "top_boxes": 3,
        "rear_min": 0.30, "front_margin": 0.10, "rear_high": 0.60,
    },
    "vehicle": {
        "conf": 0.25, "imgsz": 640,
        "min_area_ratio": 0.03, "review_area_ratio": 0.06,
        "center_penalty": 0.25, "runner_up_ratio": 0.80,
    },
    "orientation": {"rear_min": 0.40, "front_margin": 0.05},
    "parts": {
        "conf": PARTS_CONF, "tta": PARTS_TTA,
        "tail_keep_min": 0.50, "tail_review_min": 0.20,
        "front_veto_conf": 0.50, "front_hit_conf": 0.25,
    },
    "review": {
        "border_touch": 2, "center_dist": 0.45,
        "small_area_ratio": 0.06, "small_center_dist": 0.35,
        "review_no_tail": False,
    },
    "interior": {"area_ratio": 0.10, "edge_density": 0.08},
}

KNOWN_REARS = [
    "data/annotate_rear/145_CR-V/7.jpg",
    "data/annotate_rear/1528_艾力绅/4.jpg",
    "data/annotate_rear/168_宝马5系/2.jpg",
    "data/annotate_rear/1851_大通G10/3.jpg",
    "data/annotate_rear/2086_起亚KX3傲跑/2.jpg",
    "data/annotate_rear/2086_起亚KX3傲跑/7.jpg",
    "data/annotate_rear/2176_艾瑞泽M7/3.jpg",
    "data/annotate_rear/2176_艾瑞泽M7/7.jpg",
]

# 22 张队列图的人工复核标签（来自 2026-10-29 的逐张检查）
QUEUE_LABELS = {
    "119_宝马3系/9.jpg": "front_true",
    "145_CR-V/1.jpg": "front_true",
    "145_CR-V/5.jpg": "front_true",
    "168_宝马5系/5.jpg": "background_car",
    "1709_Model S/5.jpg": "front_true",
    "1755_红杉/10.jpg": "interior_true",
    "1755_红杉/6.jpg": "interior_true",
    "1755_红杉/7.jpg": "front_true",
    "1790_QX50（进口）/1.jpg": "side_true",
    "1823_up!/3.jpg": "front_true",
    "1823_up!/8.jpg": "side_true",
    "1970_凌渡/1.jpg": "front_true",
    "1970_凌渡/10.jpg": "front_true",
    "1970_凌渡/2.jpg": "side_true",
    "1970_凌渡/6.jpg": "front_true",
    "2086_起亚KX3傲跑/4.jpg": "front_true",
    "2086_起亚KX3傲跑/8.jpg": "front_true",
    "2176_艾瑞泽M7/1.jpg": "front_true",
    "2176_艾瑞泽M7/5.jpg": "front_true",
    "2176_艾瑞泽M7/9.jpg": "front_true",
    "2189_撼路者/5.jpg": "background_car",
    "2197_维特拉/4.jpg": "front_true",
}


def imread_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def deep_merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path=None):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cfg = deep_merge(cfg, json.load(f))
    return cfg


def save_config(cfg, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def box_metrics(box, conf, w, h, center_penalty):
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
    area = bw * bh
    area_ratio = area / max(w * h, 1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    dx = (cx - w / 2) / max(w / 2, 1)
    dy = (cy - h / 2) / max(h / 2, 1)
    center_dist = min(1.0, math.hypot(dx, dy) / math.sqrt(2))
    border_touch = int(x1 <= 0.02 * w) + int(y1 <= 0.02 * h) + \
        int(x2 >= 0.98 * w) + int(y2 >= 0.98 * h)
    score = area_ratio * conf * (1 - center_penalty * center_dist)
    return {
        "box": [int(round(v)) for v in (x1, y1, x2, y2)],
        "conf": float(conf), "area_ratio": float(area_ratio),
        "center_dist": float(center_dist), "border_touch": int(border_touch),
        "score": float(score),
    }


def choose_main_vehicle(boxes, w, h, cfg):
    cands = [box_metrics(b.xyxy[0].tolist(), float(b.conf), w, h,
                         cfg["vehicle"]["center_penalty"]) for b in boxes]
    if not cands:
        return None, [], 0.0, False
    main = max(cands, key=lambda c: c["score"])
    others = [c for c in cands if c is not main]
    runner = max(others, key=lambda c: c["area_ratio"]) if others else None
    runner_up_ratio = (runner["area_ratio"] / main["area_ratio"]
                       if runner and main["area_ratio"] > 0 else 0.0)
    ambiguous = bool(
        runner and runner_up_ratio >= cfg["vehicle"]["runner_up_ratio"]
        and runner["center_dist"] < main["center_dist"] - 0.05
    )
    return main, cands, float(runner_up_ratio), ambiguous


def _edge_density(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    return float((edges > 0).mean())


def analyze_evidence(image, cfg, meta=None):
    """只算证据，不做 keep/review/reject 决策。"""
    h, w = image.shape[:2]
    boxes = detect_vehicle_boxes(image, conf=cfg["vehicle"]["conf"],
                                 imgsz=cfg["vehicle"]["imgsz"])
    main, cands, runner_up_ratio, ambiguous = choose_main_vehicle(boxes, w, h, cfg)
    ev = {
        "width": int(w), "height": int(h),
        "candidates": cands,
        "main": main,
        "runner_up_ratio": runner_up_ratio,
        "main_ambiguous": ambiguous,
        "thumb_fallback": bool((meta or {}).get("thumb_fallback", False)),
        "orientation": None,
        "tail_lights": {"count": 0, "max_conf": 0.0, "classes": [], "boxes": []},
        "front_parts": {"headlight_count": 0, "headlight_max_conf": 0.0,
                        "grille_count": 0, "grille_max_conf": 0.0,
                        "front_max_conf": 0.0},
        "interior_suspect": False,
    }
    if main is None:
        return ev

    x1, y1, x2, y2 = main["box"]
    crop = image[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    if crop.size == 0:
        ev["main"] = None
        return ev

    ori = detect_orientation_probs(crop)
    ev["orientation"] = {
        "top1": ori["top1"], "confidence": ori["confidence"],
        "p_front": ori["probs"].get("front", 0.0),
        "p_rear": ori["probs"].get("rear", 0.0),
        "p_side": ori["probs"].get("side", 0.0),
    }

    parts = _predict_parts(crop, conf=cfg["parts"]["conf"], tta=cfg["parts"]["tta"])
    lights = [p for p in parts if p["cls"] in REAR_LIGHT_CLASSES]
    fronts = [p for p in parts if p["cls"] in FRONT_PART_CLASSES]
    ev["tail_lights"] = {
        "count": len(lights),
        "max_conf": max((p["conf"] for p in lights), default=0.0),
        "classes": [p["cls"] for p in lights],
        "boxes": [[int(round(v)) for v in p["box"]] for p in lights],
        "confs": [round(p["conf"], 4) for p in lights],
    }
    hl = [p for p in fronts if p["cls"] == "headlight"]
    gr = [p for p in fronts if p["cls"] == "grille"]
    hm = max((p["conf"] for p in hl), default=0.0)
    gm = max((p["conf"] for p in gr), default=0.0)
    ev["front_parts"] = {
        "headlight_count": len(hl), "headlight_max_conf": hm,
        "grille_count": len(gr), "grille_max_conf": gm,
        "front_max_conf": max(hm, gm),
    }
    if main["area_ratio"] < cfg["interior"]["area_ratio"]:
        ev["interior_suspect"] = _edge_density(image) > cfg["interior"]["edge_density"]
    return ev


def _set(ev, decision, tier, reason):
    ev["decision"] = decision
    ev["tier"] = tier
    ev["reasons"] = [reason]
    return ev


def decide(ev, cfg):
    """按决策表设置 decision/tier/reasons/rank_score。"""
    ev = copy.deepcopy(ev)
    main = ev.get("main")
    if not main:
        return _set(ev, "reject", "D", "no_main_vehicle")
    area = main["area_ratio"]
    if area < cfg["vehicle"]["min_area_ratio"]:
        return _set(ev, "reject", "D", "main_vehicle_too_small")

    ori = ev.get("orientation") or {}
    p_front = ori.get("p_front", 0.0)
    p_rear = ori.get("p_rear", 0.0)
    p_side = ori.get("p_side", 0.0)
    tail = ev["tail_lights"]
    tail_max = tail["max_conf"]
    tail_n = tail["count"]
    front = ev["front_parts"]
    front_max = front["front_max_conf"]
    head_max = front["headlight_max_conf"]
    grille_max = front["grille_max_conf"]
    pc = cfg["parts"]
    rc = cfg["review"]

    # 强前脸 + 无强尾灯：直接否决
    if front_max >= pc["front_veto_conf"] and tail_max < pc["tail_keep_min"]:
        return _set(ev, "reject", "D", "front_parts_veto")

    if ev["thumb_fallback"]:
        return _set(ev, "review", "C", "thumb_fallback")
    if ev["main_ambiguous"]:
        if tail_max < pc["tail_review_min"]:
            return _set(ev, "reject", "D", "ambiguous_no_tail")
        return _set(ev, "review", "B", "main_ambiguous")
    if (main["border_touch"] >= rc["border_touch"]
            or main["center_dist"] > rc["center_dist"]
            or (area < rc["small_area_ratio"] and main["center_dist"] > rc["small_center_dist"])):
        if tail_max < pc["tail_review_min"]:
            return _set(ev, "reject", "D", "background_no_tail")
        return _set(ev, "review", "B", "background_suspect")
    if ev["interior_suspect"]:
        if tail_max < pc["tail_review_min"]:
            return _set(ev, "reject", "D", "interior_no_tail")
        return _set(ev, "review", "B", "interior_suspect")

    # 强尾灯：如果同时有强前脸/朝向冲突，仍进复核
    if tail_max >= pc["tail_keep_min"] and tail_n >= 1:
        if front_max >= pc["front_veto_conf"] or p_front >= 0.50:
            if p_side >= 0.50 and p_rear < 0.30:
                return _set(ev, "reject", "D", "side_view_strong_tail")
            return _set(ev, "review", "B", "mixed_evidence")
        if p_rear >= cfg["orientation"]["rear_min"] and \
                p_rear >= p_front - cfg["orientation"]["front_margin"]:
            _set(ev, "keep", "A", "strong_tail")
            ev["rank_score"] = float(
                tail_max * (0.5 + 0.5 * min(area / 0.10, 1.0))
                * (1 - 0.2 * main["center_dist"]))
            return ev
        return _set(ev, "review", "B", "tail_strong_orientation_conflict")

    if tail_max >= pc["tail_review_min"]:
        return _set(ev, "review", "B", "tail_weak")

    if p_front >= 0.40 or head_max >= pc["front_hit_conf"] or grille_max >= pc["front_hit_conf"]:
        return _set(ev, "reject", "D", "front_or_side")
    if p_side >= 0.50 and p_rear < 0.50:
        return _set(ev, "reject", "D", "side_view")
    if rc.get("review_no_tail", False):
        return _set(ev, "review", "C", "no_tail_evidence")
    return _set(ev, "reject", "D", "no_tail_evidence")


def analyze_original(image, cfg, meta=None):
    return decide(analyze_evidence(image, cfg, meta), cfg)


# ---------------------------------------------------------------- calibration
def _resolve(path):
    path = (path or "").replace("\\", "/")
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _queue_items(queue_path):
    items = []
    with open(queue_path, encoding="utf-8") as f:
        q = json.load(f)
    for i, e in enumerate(q, 1):
        p = _resolve(e["path"])
        key = f"{e.get('model', '')}/{os.path.basename(p)}"
        label = QUEUE_LABELS.get(key)
        if label is None:
            print(f"警告: 队列图没有人工标签，按 non_rear_unknown 处理: {key}")
        items.append({
            "path": p, "label": label or "non_rear_unknown",
            "source": "queue", "queue_index": i,
            "series": e.get("model", ""),
        })
    return items


def _protected_holdout(snapshot_dir, known_paths):
    mp = os.path.join(snapshot_dir, "manifest.json")
    with open(mp, encoding="utf-8") as f:
        manifest = json.load(f)
    known = {os.path.normcase(os.path.abspath(p)) for p in known_paths}
    items = []
    for e in manifest["entries"]:
        if e.get("view") != "rear":
            continue
        # new_annotate 是更早的暂存集，部分图没有可检测车辆；只用于保护，不参与门控校准
        if not e["image"].startswith("data/annotate_rear/"):
            continue
        p = _resolve(e["image"])
        if os.path.normcase(os.path.abspath(p)) in known:
            continue
        items.append({"path": p, "label": "rear_true",
                      "source": "protected_holdout", "series": e.get("model", "")})
    return items


# 只用 front/side：no_vehicle/small_vehicle 是旧车辆检测的漏检标签，
# 实测会把真实车尾图误当负样本（见 1562_小康V07S/3.jpg、1314_BRZ/5.jpg）。
_PROBE_VIEWS = ("front", "side")


def _probe_negatives(cache_path, n, seed=42):
    with open(cache_path, encoding="utf-8") as f:
        cache = json.load(f)
    pools = {v: [] for v in _PROBE_VIEWS}
    for p, v in cache.items():
        if v in pools and os.path.exists(os.path.normpath(p)):
            pools[v].append(os.path.normpath(p))
    rng = random.Random(seed)
    per = max(1, n // len(_PROBE_VIEWS))
    out = []
    for v in _PROBE_VIEWS:
        arr = pools[v][:]
        rng.shuffle(arr)
        for p in arr[:per]:
            out.append({"path": p, "label": v, "source": "probe_negative"})
    return out


def _known_items():
    return [{"path": _resolve(p), "label": "rear_true", "source": "known_rear"}
            for p in KNOWN_REARS]


def cmd_build_set(args):
    cfg = load_config()
    known = _known_items()
    holdout = _protected_holdout(args.protected_snapshot, [x["path"] for x in known])
    queue = _queue_items(args.queue)
    negs = _probe_negatives(args.probe_cache, args.negatives, args.seed)
    items = known + holdout + queue + negs
    missing = [x for x in items if not os.path.exists(x["path"])]
    if missing:
        print(f"警告: {len(missing)} 张校准图不存在")
        for x in missing[:10]:
            print("  ", x["path"])
    items = [x for x in items if os.path.exists(x["path"])]
    out = {
        "config": cfg,
        "known_rears": [x["path"] for x in known],
        "items": items,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    pos = sum(1 for x in items if x["label"] == "rear_true")
    neg = len(items) - pos
    print(f"校准集: {len(items)} 张（正 {pos} / 负 {neg}）-> {args.out}")
    print("  来源:", {k: sum(1 for x in items if x["source"] == k)
                     for k in sorted({x['source'] for x in items})})


def _load_set(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _evidence_for_items(items, cfg):
    out = []
    for i, it in enumerate(items, 1):
        img = imread_unicode(it["path"])
        if img is None:
            print(f"  跳过不可解码: {it['path']}")
            continue
        ev = analyze_evidence(img, cfg, {"thumb_fallback": False})
        ev["path"] = it["path"]
        ev["label"] = it["label"]
        ev["source"] = it["source"]
        ev["series"] = it.get("series", "")
        out.append(ev)
        if i % 20 == 0:
            print(f"  证据 {i}/{len(items)}", flush=True)
    return out


def _apply_all(evidence, cfg):
    return [decide(ev, cfg) for ev in evidence]


def _metrics(evidence, cfg, known_rears):
    known = {os.path.normcase(os.path.abspath(p)) for p in known_rears}
    pos = [e for e in evidence if e["label"] == "rear_true"]
    neg = [e for e in evidence if e["label"] != "rear_true"]
    qneg = [e for e in evidence if e["source"] == "queue"]
    known_items = [e for e in evidence
                   if os.path.normcase(os.path.abspath(e["path"])) in known]
    out = _apply_all(evidence, cfg)
    pos_keep = sum(1 for e in out if e["label"] == "rear_true" and e["decision"] == "keep")
    pos_review = sum(1 for e in out if e["label"] == "rear_true" and e["decision"] == "review")
    pos_reject = sum(1 for e in out if e["label"] == "rear_true" and e["decision"] == "reject")
    neg_keep = sum(1 for e in out if e["label"] != "rear_true" and e["decision"] == "keep")
    neg_review = sum(1 for e in out if e["label"] != "rear_true" and e["decision"] == "review")
    known_keep = sum(1 for e in out if os.path.normcase(os.path.abspath(e["path"])) in known
                     and e["decision"] == "keep")
    known_reject = sum(1 for e in out if os.path.normcase(os.path.abspath(e["path"])) in known
                       and e["decision"] == "reject")
    queue_keep = sum(1 for e in out if e["source"] == "queue" and e["decision"] == "keep")
    return {
        "pos": len(pos), "neg": len(neg),
        "pos_keep": pos_keep, "pos_review": pos_review, "pos_reject": pos_reject,
        "neg_keep": neg_keep, "neg_review": neg_review,
        "known": len(known_items), "known_keep": known_keep, "known_reject": known_reject,
        "queue_keep": queue_keep, "queue_n": len(qneg),
        "pos_keep_rate": pos_keep / len(pos) if pos else 0,
        "pos_reject_rate": pos_reject / len(pos) if pos else 0,
        "pos_keep_review_rate": (pos_keep + pos_review) / len(pos) if pos else 0,
        "neg_keep_rate": neg_keep / len(neg) if neg else 0,
        "neg_review_rate": neg_review / len(neg) if neg else 0,
        "review_rate": (pos_review + neg_review) / len(out) if out else 0,
    }


def cmd_sweep(args):
    data = _load_set(args.set)
    items = data["items"]
    known = data.get("known_rears", KNOWN_REARS)
    base = load_config(args.config) if args.config else copy.deepcopy(DEFAULT_CONFIG)
    if args.evidence and os.path.exists(args.evidence):
        with open(args.evidence, encoding="utf-8") as f:
            evidence = json.load(f)
        print(f"读取证据缓存: {args.evidence}（{len(evidence)} 张）")
    else:
        print(f"计算证据: {len(items)} 张 ...")
        evidence = _evidence_for_items(items, base)
    if args.evidence_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.evidence_out)), exist_ok=True)
        with open(args.evidence_out, "w", encoding="utf-8") as f:
            json.dump(evidence, f, ensure_ascii=False, indent=2)
        print("证据缓存 ->", args.evidence_out)
    print(f"证据完成: {len(evidence)} 张；开始扫描阈值 ...")

    grid = []
    for tail_keep in (0.45, 0.50, 0.55):
        for tail_review in (0.15, 0.20, 0.25):
            for front_veto in (0.40, 0.50, 0.60):
                for rear_min in (0.30, 0.40, 0.50):
                    cfg = copy.deepcopy(base)
                    cfg["parts"]["tail_keep_min"] = tail_keep
                    cfg["parts"]["tail_review_min"] = tail_review
                    cfg["parts"]["front_veto_conf"] = front_veto
                    cfg["orientation"]["rear_min"] = rear_min
                    m = _metrics(evidence, cfg, known)
                    grid.append((cfg, m))

    def ok_strict(m):
        return (m["known_keep"] >= 7 and m["known_reject"] == 0
                and m["queue_keep"] <= 1
                and m["neg_keep_rate"] <= 0.02
                and m["pos_reject_rate"] <= 0.03)

    def ok_relaxed(m):
        return (m["known_keep"] >= 7 and m["known_reject"] == 0
                and m["queue_keep"] <= 1
                and m["neg_keep_rate"] <= 0.05
                and m["pos_reject_rate"] <= 0.05)

    cands = [g for g in grid if ok_strict(g[1])]
    if not cands:
        cands = [g for g in grid if ok_relaxed(g[1])]
        print("警告: 没有配置满足严格约束，使用放宽约束（neg_keep≤5%, pos_reject≤5%）")
    if not cands:
        print("错误: 没有配置满足最低约束；以下是最接近的 5 组：")
        ranked = sorted(grid, key=lambda g: (
            g[1]["pos_keep"] + 0.3 * g[1]["pos_review"],
            -g[1]["neg_keep"], -g[1]["review_rate"]), reverse=True)
        for cfg, m in ranked[:5]:
            print({
                "tail_keep": cfg["parts"]["tail_keep_min"],
                "tail_review": cfg["parts"]["tail_review_min"],
                "front_veto": cfg["parts"]["front_veto_conf"],
                "rear_min": cfg["orientation"]["rear_min"],
                "pos_keep": m["pos_keep"], "pos_review": m["pos_review"],
                "pos_reject": m["pos_reject"], "neg_keep": m["neg_keep"],
                "known_keep": m["known_keep"], "known_reject": m["known_reject"],
                "queue_keep": m["queue_keep"], "neg_keep_rate": round(m["neg_keep_rate"], 3),
                "pos_reject_rate": round(m["pos_reject_rate"], 3),
            })
        sys.exit(1)

    cands.sort(key=lambda g: (g[1]["pos_keep"] + 0.3 * g[1]["pos_review"],
                              -g[1]["neg_keep"], -g[1]["review_rate"]), reverse=True)
    best_cfg, best_m = cands[0]
    save_config(best_cfg, args.config_out)
    with open(args.results, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tail_keep_min", "tail_review_min", "front_veto_conf", "rear_min",
                    "pos_keep", "pos_review", "pos_reject", "neg_keep", "neg_review",
                    "known_keep", "known_reject", "queue_keep", "review_rate"])
        for cfg, m in grid:
            w.writerow([cfg["parts"]["tail_keep_min"], cfg["parts"]["tail_review_min"],
                        cfg["parts"]["front_veto_conf"], cfg["orientation"]["rear_min"],
                        m["pos_keep"], m["pos_review"], m["pos_reject"], m["neg_keep"],
                        m["neg_review"], m["known_keep"], m["known_reject"],
                        m["queue_keep"], round(m["review_rate"], 4)])
    print("最佳配置 ->", args.config_out)
    print(json.dumps(best_m, ensure_ascii=False, indent=2))
    print("扫描结果 ->", args.results)


def cmd_diagnose(args):
    with open(args.evidence, encoding="utf-8") as f:
        evidence = json.load(f)
    cfg = load_config(args.config)
    out = _apply_all(evidence, cfg)
    m = _metrics(evidence, cfg, KNOWN_REARS)
    print("metrics:", json.dumps(m, ensure_ascii=False, indent=2))
    print("\n-- 正样本未 keep --")
    for e in out:
        if e["label"] == "rear_true" and e["decision"] != "keep":
            print(f"  {e['decision']:6} {e.get('reasons')} | tail={e['tail_lights']['max_conf']:.2f} "
                  f"front={e['front_parts']['front_max_conf']:.2f} "
                  f"p_rear={(e['orientation'] or {}).get('p_rear', 0):.2f} | {e['path']}")
    print("\n-- 负样本 auto-keep --")
    for e in out:
        if e["label"] != "rear_true" and e["decision"] == "keep":
            print(f"  {e['label']:16} tail={e['tail_lights']['max_conf']:.2f} "
                  f"front={e['front_parts']['front_max_conf']:.2f} "
                  f"p_rear={(e['orientation'] or {}).get('p_rear', 0):.2f} | {e['path']}")
    print("\n-- 队列决策 --")
    for e in out:
        if e["source"] == "queue":
            print(f"  {e['decision']:6} {e.get('reasons')} | {e['label']:16} | {os.path.basename(e['path'])}")


def cmd_eval(args):
    if args.evidence and os.path.exists(args.evidence):
        with open(args.evidence, encoding="utf-8") as f:
            evidence = json.load(f)
        known = KNOWN_REARS
    else:
        data = _load_set(args.set)
        items = data["items"]
        known = data.get("known_rears", KNOWN_REARS)
        cfg = load_config(args.config)
        evidence = _evidence_for_items(items, cfg)
    cfg = load_config(args.config)
    m = _metrics(evidence, cfg, known)
    print(json.dumps(m, ensure_ascii=False, indent=2))
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            f.write("# 车尾门控校准报告\n\n")
            f.write(f"配置: `{args.config}`\n\n")
            f.write("```json\n" + json.dumps(m, ensure_ascii=False, indent=2) + "\n```\n")
        print("报告 ->", args.report)


def cmd_analyze(args):
    cfg = load_config(args.config)
    img = imread_unicode(args.image)
    if img is None:
        print("读图失败:", args.image)
        sys.exit(1)
    ev = analyze_original(img, cfg)
    print(json.dumps(ev, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description="车尾重爬门控")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze")
    a.add_argument("image")
    a.add_argument("--config", default=None)
    a.set_defaults(func=cmd_analyze)

    c = sub.add_parser("calibrate")
    csub = c.add_subparsers(dest="csub", required=True)

    b = csub.add_parser("build-set")
    b.add_argument("--queue", default=os.path.join(PROJECT_ROOT, "data", "annotate_queue.json"))
    b.add_argument("--protected-snapshot", required=True)
    b.add_argument("--probe-cache", default=os.path.join(PROJECT_ROOT, "data", "rear_probe_cache.json"))
    b.add_argument("--negatives", type=int, default=100)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--out", required=True)
    b.set_defaults(func=cmd_build_set)

    s = csub.add_parser("sweep")
    s.add_argument("--set", required=True)
    s.add_argument("--config", default=None)
    s.add_argument("--config-out", required=True)
    s.add_argument("--results", required=True)
    s.add_argument("--evidence", default=None)
    s.add_argument("--evidence-out",
                   default=os.path.join(PROJECT_ROOT, "runs", "rear_gate_evidence.json"))
    s.set_defaults(func=cmd_sweep)

    e = csub.add_parser("eval")
    e.add_argument("--set", default=None)
    e.add_argument("--config", required=True)
    e.add_argument("--evidence", default=None)
    e.add_argument("--report", default=None)
    e.set_defaults(func=cmd_eval)

    d = csub.add_parser("diagnose")
    d.add_argument("--evidence",
                   default=os.path.join(PROJECT_ROOT, "runs", "rear_gate_evidence.json"))
    d.add_argument("--config", default=None)
    d.set_defaults(func=cmd_diagnose)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
