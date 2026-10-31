# -*- coding: utf-8 -*-
"""人工复核 crawl_sina_rear_v2 的 review 队列。

键:
  r = keep（车尾）
  f = reject（正向）        s = reject（侧向）
  i = reject（内饰/特写）   b = reject（背景车/主车错）
  n / p = 下一张 / 上一张   q = 保存并退出

决策追加写入 decisions.jsonl；finalize_rear_v2.py 读取它。
"""
import argparse
import json
import os
import time
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

HERE = os.path.dirname(os.path.abspath(__file__))
CANVAS_W, CANVAS_H = 980, 680


def imread_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    cv2.imencode(os.path.splitext(path)[1], img)[1].tofile(path)


class ReviewTool:
    def __init__(self, root, queue, decisions_path, export_dir, reviewer):
        self.root = root
        self.queue = queue
        self.decisions_path = decisions_path
        self.export_dir = export_dir
        self.reviewer = reviewer
        self.idx = 0
        self.img = None
        self.scale = 1.0
        self.tk_img = None
        self._build_ui()
        if self.queue:
            self.show(0)
        else:
            self.status.config(text="队列为空")

    def _build_ui(self):
        self.canvas = tk.Canvas(self.root, width=CANVAS_W, height=CANVAS_H, bg="gray")
        self.canvas.pack(side="left", padx=6, pady=6)
        right = tk.Frame(self.root)
        right.pack(side="right", fill="y", padx=6, pady=6)
        self.status = tk.Label(right, text="", justify="left", anchor="nw",
                               width=34, wraplength=260)
        self.status.pack(fill="x", pady=4)
        self.info = tk.Label(right, text="", justify="left", anchor="nw",
                             width=34, wraplength=260, fg="#333")
        self.info.pack(fill="x", pady=4)
        for text, cmd in [
            ("keep 车尾 (R)", lambda: self.decide("keep", "rear", "none")),
            ("正向 (F)", lambda: self.decide("reject", "front", "front_misclassified")),
            ("侧向 (S)", lambda: self.decide("reject", "side", "side_misclassified")),
            ("内饰 (I)", lambda: self.decide("reject", "interior", "interior")),
            ("背景车 (B)", lambda: self.decide("reject", "background", "background_car")),
            ("下一张 (N)", lambda: self.show(self.idx + 1)),
            ("上一张 (P)", lambda: self.show(self.idx - 1)),
            ("保存并退出 (Q)", self.quit),
        ]:
            tk.Button(right, text=text, command=cmd, width=30).pack(pady=2)
        for key, fn in [
            ("r", lambda e: self.decide("keep", "rear", "none")),
            ("f", lambda e: self.decide("reject", "front", "front_misclassified")),
            ("s", lambda e: self.decide("reject", "side", "side_misclassified")),
            ("i", lambda e: self.decide("reject", "interior", "interior")),
            ("b", lambda e: self.decide("reject", "background", "background_car")),
            ("n", lambda e: self.show(self.idx + 1)),
            ("p", lambda e: self.show(self.idx - 1)),
            ("q", lambda e: self.quit()),
        ]:
            self.root.bind(key, fn)

    def _box(self, item):
        return item.get("vehicle_box") or (item.get("evidence", {}).get("main") or {}).get("box")

    def show(self, idx):
        if not self.queue:
            return
        idx = max(0, min(idx, len(self.queue) - 1))
        self.idx = idx
        item = self.queue[idx]
        path = item["path"]
        img = imread_unicode(path)
        if img is None:
            self.status.config(text=f"读图失败: {path}")
            return
        self.img = img
        h, w = img.shape[:2]
        self.scale = min(CANVAS_W / w, CANVAS_H / h, 1.0)
        disp = cv2.resize(img, (int(w * self.scale), int(h * self.scale)))
        vis = disp.copy()

        main = self._box(item)
        if main:
            x1, y1, x2, y2 = [int(v * self.scale) for v in main]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            ev = item.get("evidence", {})
            tail = ev.get("tail_lights") or {}
            ox, oy = int(main[0] * self.scale), int(main[1] * self.scale)
            for b, c in zip(tail.get("boxes") or [], tail.get("confs") or []):
                bx1, by1, bx2, by2 = [int(v * self.scale) for v in b]
                cv2.rectangle(vis, (ox + bx1, oy + by1), (ox + bx2, oy + by2),
                              (0, 0, 255), 2)
                cv2.putText(vis, f"{c:.2f}", (ox + bx1, max(12, oy + by1 - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        self.tk_img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)
        ev = item.get("evidence", {})
        ori = ev.get("orientation") or {}
        self.status.config(text=(
            f"{idx+1}/{len(self.queue)}  {item.get('series', '')}\n"
            f"pic_id={item.get('pic_id', '')}\n"
            f"reason: {item.get('reason', '')}\n"
            f"tail={item.get('tail_max', 0):.2f} "
            f"front={item.get('front_max', 0):.2f} "
            f"p_rear={item.get('p_rear', 0):.2f}"))
        self.info.config(text=(
            f"orientation: front={ori.get('p_front', 0):.2f} "
            f"rear={ori.get('p_rear', 0):.2f} side={ori.get('p_side', 0):.2f}\n"
            f"main box: {main}\n"
            f"决策: r=车尾  f=正向  s=侧向  i=内饰  b=背景车"))

    def decide(self, decision, view, error_type):
        if not self.queue:
            return
        item = self.queue[self.idx]
        rec = {
            "id": f"{item.get('series', '')}:{item.get('pic_id', '')}",
            "series": item.get("series", ""),
            "pic_id": item.get("pic_id", ""),
            "image_rel": item.get("path", ""),
            "decision": decision,
            "view": view,
            "error_type": error_type,
            "box_override": self._box(item),
            "notes": "",
            "reviewer": self.reviewer,
            "reviewed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(self.decisions_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if self.export_dir and view in ("rear", "front", "side") and self.img is not None:
            main = self._box(item)
            if main:
                x1, y1, x2, y2 = [int(v) for v in main]
                crop = self.img[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                if crop.size:
                    d = os.path.join(self.export_dir, view)
                    os.makedirs(d, exist_ok=True)
                    name = f"{item.get('series', '')}_{item.get('pic_id', '')}.jpg"
                    imwrite_unicode(os.path.join(d, name), crop)
        self.show(self.idx + 1)

    def quit(self):
        self.root.destroy()


def load_queue(path, decisions_path, resume, max_items):
    with open(path, encoding="utf-8") as f:
        q = json.load(f)
    if resume and os.path.exists(decisions_path):
        done = set()
        with open(decisions_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    done.add(d.get("id"))
        q = [x for x in q if f"{x.get('series', '')}:{x.get('pic_id', '')}" not in done]
    if max_items:
        q = q[:max_items]
    return q


def main():
    ap = argparse.ArgumentParser(description="复核车尾爬虫 review 队列")
    ap.add_argument("--queue", required=True)
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--export-orientation", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--reviewer", default="user")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.decisions)), exist_ok=True)
    q = load_queue(args.queue, args.decisions, args.resume, args.max)
    print(f"待复核: {len(q)} 张（resume={args.resume}）")
    root = tk.Tk()
    root.title("车尾数据集复核")
    ReviewTool(root, q, args.decisions, args.export_orientation, args.reviewer)
    root.mainloop()
    print("复核结束；决策文件:", args.decisions)


if __name__ == "__main__":
    main()
