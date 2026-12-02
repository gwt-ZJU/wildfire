"""训练入口。smoke 模式：--overfit N 只用 N 块含点 tile 过拟合，验证管线可学。"""
import argparse
import json
import math
import os

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.datasets.wildfire_dataset import WildfireDataset, collate_fn
from src.losses.multitask_loss import PenaltyReducedFocalLoss
from src.models.bitemporal_pointnet import DualBranchHeatmapNet
from src.utils.decoders import decode_peaks
from src.utils.evaluator import aggregate, match_and_score


def build_loaders(cfg, overfit=None, batch_size=None, num_workers=None):
    root = cfg["paths"]["out_dir"]
    idx = pd.read_csv(f"{root}/tile_index.csv")
    stats = json.load(open(f"{root}/stats.json", encoding="utf-8"))
    sigma_px = cfg["heatmap"]["sigma_m"] / cfg["tiling"]["target_gsd_m"]
    bs = batch_size or cfg["train"]["batch_size"]
    nw = cfg["train"]["num_workers"] if num_workers is None else num_workers

    def mk(ids, shuffle, with_points, augment=False):
        ds = WildfireDataset(root, ids, sigma_px=sigma_px,
                             derived_channels=cfg["tiling"].get("derived_channels", ()),
                             band_mean=stats["band_mean"], band_std=stats["band_std"],
                             with_points=with_points, out_stride=cfg["train"].get("out_stride", 1),
                             augment=augment)
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=nw,
                          collate_fn=collate_fn, pin_memory=True, drop_last=shuffle)

    if overfit:
        ids = idx[idx.n_points > 0].tile_id.head(overfit).tolist()
        return mk(ids, True, True), None, ids  # overfit 冒烟禁用增广，保持纯可学性语义
    return (mk(idx[idx.split == "train"].tile_id.tolist(), True, False,
               augment=bool(cfg["train"].get("augment", True))),
            mk(idx[idx.split == "val"].tile_id.tolist(), False, True), None)  # val 永不增广


def quick_val(net, loader, cfg, dev):
    net.eval()
    ms = []
    maxd = cfg["eval"]["max_match_dist_m"] / cfg["tiling"]["target_gsd_m"]
    with torch.no_grad():
        for pre, post, hm, pts in loader:
            logits = net(pre.to(dev), post.to(dev)).cpu()
            for b in range(pre.shape[0]):
                pr = decode_peaks(torch.sigmoid(logits[b]).numpy(),
                                  cfg["eval"]["score_thresh"], cfg["eval"]["topk_per_tile"],
                                  cfg["eval"]["nms_radius_px"],
                                  out_stride=cfg["train"].get("out_stride", 1))
                ms.append(match_and_score(pts[b], pr, maxd))
    net.train()
    return aggregate(ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--overfit", type=int, default=0, help=">0: 只用 N 块含点 tile 过拟合做 smoke")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--no-amp", action="store_true", help="禁用 AMP（fp32），冒烟诊断用")
    ap.add_argument("--val-every", type=int, default=1, help="每 N 个 epoch 验证一次（大场景省时，末轮必验）")
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    epochs = args.epochs or cfg["train"]["epochs"]
    lr = args.lr or cfg["train"]["lr"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    tag = "overfit" if args.overfit else "full"

    tr_loader, va_loader, _ = build_loaders(cfg, args.overfit or None,
                                            args.batch_size, args.num_workers)
    n_in = len(cfg["tiling"]["bands"]) + len(cfg["tiling"].get("derived_channels", ()))
    net = DualBranchHeatmapNet(in_ch=n_in, n_cls=2,
                               backbone=cfg["train"]["backbone"],
                               pretrained=cfg["train"]["pretrained"],
                               out_stride=cfg["train"].get("out_stride", 1),
                               gated_fusion=cfg["train"].get("gated_fusion", False),
                               context_module=cfg["train"].get("context_module", False)).to(dev)
    loss_fn = PenaltyReducedFocalLoss(cfg["loss"]["focal_alpha"], cfg["loss"]["focal_beta"])
    freeze_until = cfg["train"].get("freeze_until", "")
    frozen = []
    if freeze_until:
        order = ["stem", "layer1", "layer2", "layer3", "layer4"]
        frozen = order[:order.index(freeze_until) + 1] if freeze_until in order else []
        for name in frozen:
            mod = getattr(net, name)
            for p in mod.parameters():
                p.requires_grad = False
    dec_params = [p for n, p in net.named_parameters() if n.startswith(("lateral.", "head."))]
    enc_params = [p for n, p in net.named_parameters()
                  if not n.startswith(("lateral.", "head.")) and p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": lr},
        {"params": dec_params, "lr": lr * cfg["train"].get("decoder_lr_mult", 10.0)},
    ], weight_decay=cfg["train"]["weight_decay"])
    warm = cfg["train"]["warmup_epochs"]

    def lr_lambda(ep):
        w = min(1.0, (ep + 1) / max(warm, 1))
        return w * 0.5 * (1 + math.cos(math.pi * ep / epochs))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    amp = cfg["train"]["amp"] and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    print(f"[{tag}] train_tiles={len(tr_loader.dataset)} epochs={epochs} lr={lr} dev={dev}"
          f" freeze={'+'.join(frozen) or 'none'} aug={tr_loader.dataset.augment}")

    best_f1 = -1.0
    for epoch in range(epochs):
        net.train()
        for name in frozen:  # 冻结模块 BN 拉回 eval，小批量防 running stats 漂移
            getattr(net, name).eval()
        tot = 0.0
        for pre, post, hm, *_ in tr_loader:
            pre, post, hm = pre.to(dev), post.to(dev), hm.to(dev)
            with torch.amp.autocast("cuda", enabled=amp):
                loss = loss_fn(net(pre, post), hm)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)  # amp 关闭时为 no-op
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["train"]["grad_clip_norm"])
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        sched.step()
        avg = tot / len(tr_loader)
        line = f"epoch {epoch:03d} train_loss {avg:.4f}"
        tr_f1 = None
        if args.overfit:
            tr_f1 = quick_val(net, tr_loader, cfg, dev)["point_f1"]
            line += f" | train point_f1 {tr_f1:.3f}"
        if va_loader is not None and ((epoch + 1) % max(1, args.val_every) == 0 or epoch == epochs - 1):
            va = quick_val(net, va_loader, cfg, dev)
            line += (f" | val point_f1 {va['point_f1']:.3f} p/r {va['point_precision']:.3f}"
                     f"/{va['point_recall']:.3f} cls_f1 {va['cls_f1']:.3f}")
            if va["point_f1"] > best_f1:
                best_f1 = va["point_f1"]
                torch.save(net.state_dict(), f"{args.out}/best_{tag}.pt")
        print(line, flush=True)
        if args.overfit and (avg < 0.05 or (tr_f1 is not None and tr_f1 >= 0.9 and avg < 1.0)):
            print(f"overfit smoke 达标（epoch {epoch}）：train_loss {avg:.4f}，train point_f1 {tr_f1:.3f}，管线可学")
            break
    torch.save(net.state_dict(), f"{args.out}/last_{tag}.pt")
    print(f"done. best val point_f1 = {best_f1:.3f}")


if __name__ == "__main__":
    main()
