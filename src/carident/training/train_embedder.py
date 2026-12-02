# -*- coding: utf-8 -*-
"""训练尾灯嵌入网络（F7）。ResNet-50 + ArcFace 度量学习。

用 data/taillight_dataset（ImageFolder，按车型）训练低维嵌入，
使同车型尾灯向量靠近、异车型远离。权重存 runs/embedder/{name}/best.pt。

支持：
  --dim 64/128/256/512     嵌入维度（默认 512）
  --init best.pt           从已有权重初始化（维度不同时只加载 backbone）
  --backbone-lr 1e-5       分组学习率（微调时常用）
  --perspective 0.2        透视增强强度（0=关闭）
  --workers 4              DataLoader worker 数（Windows 建议 4）
  --seed 42                固定随机种子

用法：
    python train_embedder.py taillight
    python train_embedder.py taillight --dim 128 --init runs/embedder/taillight/best.pt \
        --backbone-lr 1e-5 --lr 1e-4 --seed 42
"""
import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pytorch_metric_learning.losses import ArcFaceLoss

from carident.models.embedder import Embedder, EMBED_DIM, load_embedder
from carident.paths import PROJECT_ROOT

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 50
BATCH = 32
LR = 1e-4
WD = 1e-4
MARGIN = 0.5
SCALE = 64


def build_train_tfm(perspective=0.2):
    tfms = [
        transforms.RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(),
    ]
    if perspective > 0:
        tfms.append(transforms.RandomPerspective(distortion_scale=perspective, p=0.5))
    tfms += [
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.15)),
    ]
    return transforms.Compose(tfms)


EVAL_TFM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def recall_at_k(feat, labels, k=1):
    """Recall@K：查询的 Top-K 近邻中含同类的比例。feat 已归一化 (N,D)。"""
    sim = feat @ feat.T  # cosine
    np.fill_diagonal(sim, -1)
    order = np.argsort(-sim, axis=1)[:, :k]
    correct = (labels[order] == labels[:, None]).any(axis=1)
    return float(correct.mean()) if len(labels) else 0.0


def evaluate(embedder, loader):
    embedder.eval()
    feats, labs = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            emb = embedder(imgs.to(DEVICE)).cpu().numpy()
            feats.append(emb); labs.append(labels.numpy())
    if not feats:
        return 0.0, 0.0
    f = np.vstack(feats); l = np.concatenate(labs)
    return recall_at_k(f, l, 1), recall_at_k(f, l, 5)


def main():
    ap = argparse.ArgumentParser(description="训练尾灯嵌入网络")
    ap.add_argument("name", nargs="?", default="taillight", help="数据集/权重名（默认 taillight）")
    ap.add_argument("--data-dir", default=None, help="ImageFolder 根目录（默认 data/{name}_dataset）")
    ap.add_argument("--out-dir", default=None, help="权重输出目录（默认 runs/embedder/{name}）")
    ap.add_argument("--dim", type=int, default=EMBED_DIM, help="嵌入维度（默认 512）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--backbone-lr", type=float, default=None,
                    help="backbone 单独学习率（微调时用，如 1e-5）")
    ap.add_argument("--init", default=None, help="初始化权重（best.pt）")
    ap.add_argument("--perspective", type=float, default=0.2,
                    help="RandomPerspective distortion_scale；0=关闭")
    ap.add_argument("--workers", type=int, default=0,
                    help="DataLoader worker 数（0=主进程；Windows 建议 4）")
    ap.add_argument("--teacher", default=None,
                    help="教师 checkpoint（batch 内相似度关系蒸馏；低维学生常用 512 维教师）")
    ap.add_argument("--distill-weight", type=float, default=0.5,
                    help="关系蒸馏损失权重（默认 0.5）")
    args = ap.parse_args()

    DATA = args.data_dir or os.path.join(PROJECT_ROOT, "data", f"{args.name}_dataset")
    OUT = args.out_dir or os.path.join(PROJECT_ROOT, "runs", "embedder", args.name)
    set_seed(args.seed)

    train_ds = datasets.ImageFolder(os.path.join(DATA, "train"), build_train_tfm(args.perspective))
    val_ds = datasets.ImageFolder(os.path.join(DATA, "val"), EVAL_TFM)
    num_classes = len(train_ds.classes)
    print(f"[device] {DEVICE}  dim={args.dim}  seed={args.seed}  "
          f"perspective={args.perspective}  车型数: {num_classes}")
    print(f"train: {len(train_ds)}  val: {len(val_ds)}   classes: {train_ds.classes[:5]}"
          f"{' ...' if num_classes > 5 else ''}")

    # drop_last=True：避免最后一个 batch 只有 1 张时 BatchNorm1d 报错
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, persistent_workers=args.workers > 0,
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, persistent_workers=args.workers > 0)

    # init=None 时用 ImageNet 预训练；否则从给定 checkpoint 初始化（省一次下载）
    embedder = Embedder(embed_dim=args.dim, pretrained=(args.init is None)).to(DEVICE)
    if args.init:
        state = torch.load(args.init, map_location=DEVICE, weights_only=True)
        ckpt_dim = int(state["head.0.weight"].shape[0])
        if ckpt_dim == args.dim:
            embedder.load_state_dict(state)
            print(f"[init] 完整加载 {args.init} (dim={args.dim})")
        else:
            backbone = {k: v for k, v in state.items() if k.startswith("backbone.")}
            embedder.load_state_dict(backbone, strict=False)
            print(f"[init] checkpoint dim={ckpt_dim} != 目标 dim={args.dim}，"
                  f"只加载 backbone ({len(backbone)} 项)，head/ArcFace 重新初始化")

    teacher = None
    if args.teacher:
        teacher = load_embedder(args.teacher, device=DEVICE)
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.eval()
        print(f"[distill] teacher={args.teacher}  weight={args.distill_weight}")

    arcface = ArcFaceLoss(embedding_size=args.dim, num_classes=num_classes,
                          margin=MARGIN, scale=SCALE).to(DEVICE)
    if args.backbone_lr is not None:
        backbone_params = list(embedder.backbone.parameters())
        other_params = [p for n, p in embedder.named_parameters() if not n.startswith("backbone.")]
        groups = [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": other_params, "lr": args.lr},
            {"params": arcface.parameters(), "lr": args.lr},
        ]
        print(f"[optim] backbone_lr={args.backbone_lr}  head_lr={args.lr}")
    else:
        groups = [{"params": list(embedder.parameters()) + list(arcface.parameters()), "lr": args.lr}]
        print(f"[optim] lr={args.lr}")
    optimizer = torch.optim.AdamW(groups, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(OUT, exist_ok=True)
    best_r1 = 0.0
    best_epoch = 0
    for epoch in range(args.epochs):
        embedder.train()
        total_loss = 0.0
        total_distill = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            emb = embedder(imgs)
            loss = arcface(emb, labels)
            if teacher is not None:
                with torch.no_grad():
                    t_emb = teacher(imgs)
                # 关系蒸馏：对齐 batch 内样本间的余弦相似度结构，不要求维度一致
                distill = F.mse_loss(emb @ emb.T, t_emb @ t_emb.T)
                loss = loss + args.distill_weight * distill
                total_distill += distill.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        r1, r5 = evaluate(embedder, val_loader)
        extra = f"  distill={total_distill/len(train_loader):.4f}" if teacher is not None else ""
        print(f"epoch {epoch+1:2d}/{args.epochs}  loss={total_loss/len(train_loader):.4f}  "
              f"val R@1={r1:.3f} R@5={r5:.3f}{extra}", flush=True)
        if r1 > best_r1:
            best_r1, best_epoch = r1, epoch + 1
            torch.save(embedder.state_dict(), os.path.join(OUT, "best.pt"))
    torch.save(embedder.state_dict(), os.path.join(OUT, "last.pt"))
    print(f"训练完成。best val R@1={best_r1:.3f} (epoch {best_epoch})。权重: {OUT}/best.pt")


if __name__ == "__main__":
    main()
