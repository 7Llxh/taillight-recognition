# -*- coding: utf-8 -*-
"""一键训练 + 建库流程（整合 make_*/train_*/build_library）。

按顺序：数据集生成 -> 训练各模型 -> 构建特征库。
所有子模块用当前 Python 解释器（carident）以 `-m` 方式调用。

用例：
    # 全流程（从零或重训全部）
    python -m carident.pipeline.build_all

    # 加新车型时（朝向/部件检测器通用，可跳过；只重训特征网络 + 重建库）
    python -m carident.pipeline.build_all --only-embedder

    # 子集验证特征网络（快速跑通：跳过朝向/部件，make_* 取图片最多的 50 系列每 30 图）
    python -m carident.pipeline.build_all --only-embedder --limit 50 --max-per-series 30

    # 指定额外系列（如 audi/bmw，图片少不在 top N，用 --include 额外加）
    python -m carident.pipeline.build_all --only-embedder --limit 5 --include audi_a4,bmw_328i --max-per-series 100

    # 从 JSON 文件读训练系列（改 train_series.json 即改训练车型，不用敲长命令）
    python -m carident.pipeline.build_all --only-embedder --series-file train_series.json --max-per-series 200

    # 自定义跳过某组
    python -m carident.pipeline.build_all --skip-orientation --skip-parts

前置：原始图已放 data/raw/{车型}/（车尾/正面/侧面多角度）。
后续：python -m carident.pipeline.recognize <图片>
"""
import argparse
import os
import subprocess
import sys
from carident.paths import PROJECT_ROOT


# (显示名, 模块, [参数], 组)
STEPS = [
    ("1. 朝向数据集",    "carident.datasets.make_orientation_dataset", [],            "orientation"),
    ("2. 训练朝向分类器", "carident.training.train_orientation",       [],            "orientation"),
    ("3. 部件数据集",    "carident.datasets.make_parts_dataset",       [],            "parts"),
    ("4. 训练部件检测器", "carident.training.train_parts",             [],            "parts"),
    ("5. 尾灯训练集",    "carident.datasets.make_taillight_dataset",   [],            "embedder"),
    ("6. 训练尾灯网络",  "carident.training.train_embedder",           ["taillight"], "embedder"),
    ("7. 构建尾灯库",    "carident.pipeline.build_library",            ["taillight"], "library"),
]


def run(name, module, args):
    cmd = [sys.executable, "-m", module, *args]
    env = os.environ.copy()
    src = str(PROJECT_ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    print(f"\n{'='*60}\n[运行] {name}\n  {' '.join(cmd)}\n{'='*60}", flush=True)
    rc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env).returncode
    if rc != 0:
        print(f"\n[失败] {name}（返回码 {rc}），流程中止。", flush=True)
        sys.exit(1)
    print(f"[完成] {name}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="一键训练+建库流程")
    ap.add_argument("--skip-orientation", action="store_true", help="跳过朝向数据集+训练")
    ap.add_argument("--skip-parts", action="store_true", help="跳过部件数据集+训练")
    ap.add_argument("--skip-embedder", action="store_true", help="跳过特征网络数据集+训练")
    ap.add_argument("--skip-library", action="store_true", help="跳过特征库构建")
    ap.add_argument("--only-embedder", action="store_true",
                    help="只重训特征网络+建库（加新车型常用，等价于 --skip-orientation --skip-parts）")
    ap.add_argument("--limit", type=int, default=None,
                    help="子集验证：make_taillight_dataset 只取图片最多的 N 系列")
    ap.add_argument("--max-per-series", type=int, default=None,
                    help="子集验证：每系列最多 N 图（配合 --limit）")
    ap.add_argument("--include", default=None,
                    help="额外指定系列（逗号分隔，如 audi_a4,bmw_328i），传给 make_taillight_dataset")
    ap.add_argument("--series-file", default=None,
                    help="从 JSON 文件读系列列表（如 train_series.json），传给 make_taillight_dataset")
    args = ap.parse_args()

    skip = set()
    if args.only_embedder:
        skip = {"orientation", "parts"}
    if args.skip_orientation:
        skip.add("orientation")
    if args.skip_parts:
        skip.add("parts")
    if args.skip_embedder:
        skip.add("embedder")
    if args.skip_library:
        skip.add("library")

    print(f"项目目录: {PROJECT_ROOT}")
    print(f"跳过组: {sorted(skip) if skip else '无（全流程）'}")
    print(f"Python: {sys.executable}")

    for name, module, sargs, group in STEPS:
        if group in skip:
            print(f"[跳过] {name}")
            continue
        # 子集参数传给 make_taillight_dataset
        extra = []
        if module == "carident.datasets.make_taillight_dataset":
            if args.limit:
                extra += ["--limit", str(args.limit)]
            if args.max_per_series:
                extra += ["--max-per-series", str(args.max_per_series)]
            if args.include:
                extra += ["--include", args.include]
            if args.series_file:
                extra += ["--series-file", args.series_file]
        run(name, module, sargs + extra)

    print("\n全部完成。现在可识别: python -m carident.pipeline.recognize <图片>")


if __name__ == "__main__":
    main()
