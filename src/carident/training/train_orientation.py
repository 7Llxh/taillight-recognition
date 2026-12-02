# -*- coding: utf-8 -*-
"""训练 YOLOv8n-cls 朝向分类器（front/rear/side 三分类）。

用法（carident 环境）:
    python train_orientation.py

需先:
    1. 运行 make_orientation_dataset.py 生成数据集
    2. 下载 yolov8n-cls.pt 放到项目根（同 yolov8s.pt 一样手动下）
"""
import argparse
import os

from ultralytics import YOLO

from carident.paths import PROJECT_ROOT, WEIGHTS_DIR

DATA = os.path.join(PROJECT_ROOT, "data", "orientation_dataset")


def main():
    ap = argparse.ArgumentParser(description="训练 YOLOv8n-cls 朝向分类器")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--resume", action="store_true", help="从上次中断的 last.pt 继续")
    args = ap.parse_args()

    if args.resume:
        last = os.path.join(PROJECT_ROOT, "runs", "cls", "orientation", "weights", "last.pt")
        YOLO(last).train(resume=True)
        print("继续训练完成。权重: runs/cls/orientation/weights/best.pt")
        return

    model = YOLO(str(WEIGHTS_DIR / "yolov8n-cls.pt"))
    model.train(
        data=DATA,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=os.path.join(PROJECT_ROOT, "runs", "cls"),
        name="orientation",
        exist_ok=True,
    )
    print("训练完成。权重: runs/cls/orientation/weights/best.pt")


if __name__ == "__main__":
    main()
