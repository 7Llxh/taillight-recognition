# -*- coding: utf-8 -*-
"""项目路径常量。

所有数据/权重/运行产出的根目录都锚定在仓库根（src 的上两级），
保证从任意工作目录运行脚本时路径一致。
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
FEATURES_DIR = DATA_DIR / "features"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
