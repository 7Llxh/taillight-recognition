# -*- coding: utf-8 -*-
"""把 sina_rear 全量系列（去掉 pilot）均衡分成 N 批，供 crawl_sina_rear_v2 使用。"""
import argparse
import json
import os
import re
from pathlib import Path
from carident.paths import PROJECT_ROOT



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(PROJECT_ROOT / "data" / "new_series.json"))
    ap.add_argument("--pilot", default=str(PROJECT_ROOT / "data" / "pilot_series.json"))
    ap.add_argument("--batches", type=int, default=7)
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "rear_v2_batches"))
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    pilot = set(json.loads(Path(args.pilot).read_text(encoding="utf-8")))
    rest = [(name, e.get("img_count", 0)) for name, e in manifest.items() if name not in pilot]
    rest.sort(key=lambda x: -x[1])
    buckets = [[] for _ in range(args.batches)]
    loads = [0] * args.batches
    for name, count in rest:
        i = loads.index(min(loads))
        buckets[i].append(name)
        loads[i] += count

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_ids = []
    for i, bucket in enumerate(buckets, 1):
        (out / f"batch_{i}.json").write_text(
            json.dumps(bucket, ensure_ascii=False, indent=2), encoding="utf-8")
        ids = []
        for name in bucket:
            m = re.match(r"^(\d+)_", name)
            if m:
                ids.append(m.group(1))
                all_ids.append(m.group(1))
        (out / f"batch_{i}_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        print(f"batch {i}: {len(bucket)} 系列 / 旧图 {loads[i-1]} / id {len(ids)}")
    (out / "all_ids.txt").write_text("\n".join(all_ids) + "\n", encoding="utf-8")
    print(f"全量 id: {len(all_ids)}（不含 pilot）-> {out}")


if __name__ == "__main__":
    main()
