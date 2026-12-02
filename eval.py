"""T11：test 集正式评估 —— 总体/分类别指标 + 预测叠图可视化。

用法: python eval.py [--split test] [--ckpt checkpoints/best_full.pt]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.datasets.wildfire_dataset import WildfireDataset, collate_fn
from src.models.bitemporal_pointnet import DualBranchHeatmapNet
from src.utils.decoders import decode_peaks
from src.utils.evaluator import aggregate, match_and_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", default="checkpoints/best_full.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_vis", type=int, default=12)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = cfg["paths"]["out_dir"]
    stride = cfg["train"]["out_stride"]
    gsd = cfg["tiling"]["target_gsd_m"]
    maxd = cfg["eval"]["max_match_dist_m"] / gsd
    thr, topk, nms = cfg["eval"]["score_thresh"], cfg["eval"]["topk_per_tile"], cfg["eval"]["nms_radius_px"]

    idx = pd.read_csv(f"{root}/tile_index.csv")
    ids = idx[idx.split == args.split].tile_id.tolist()
    stats = json.load(open(f"{root}/stats.json", encoding="utf-8"))
    ds = WildfireDataset(root, ids, sigma_px=1.0, band_mean=stats["band_mean"],
                         band_std=stats["band_std"], with_points=True,
                         derived_channels=cfg["tiling"].get("derived_channels", ()))
    loader = DataLoader(ds, batch_size=4, num_workers=0, collate_fn=collate_fn)

    n_in = len(cfg["tiling"]["bands"]) + len(cfg["tiling"].get("derived_channels", ()))
    net = DualBranchHeatmapNet(in_ch=n_in, n_cls=2,
                               backbone=cfg["train"]["backbone"],
                               pretrained=False, out_stride=stride,
                               gated_fusion=cfg["train"].get("gated_fusion", False),
                               context_module=cfg["train"].get("context_module", False)).to(dev)
    net.load_state_dict(torch.load(args.ckpt, map_location=dev))
    net.eval()

    m_all, m_dmg, m_int = [], [], []
    per_tile = []
    os.makedirs("outputs/eval_vis", exist_ok=True)
    with torch.no_grad():
        for pre, post, hm, pts in loader:
            logits = net(pre.to(dev), post.to(dev)).cpu()
            for b in range(pre.shape[0]):
                pr = decode_peaks(torch.sigmoid(logits[b]).numpy(), thr, topk, nms, out_stride=stride)
                m = match_and_score(pts[b], pr, maxd)
                m_all.append(m)
                gt_d = [p for p in pts[b] if p[2] == 1]; pr_d = [p for p in pr if p[2] == 1]
                gt_i = [p for p in pts[b] if p[2] == 0]; pr_i = [p for p in pr if p[2] == 0]
                m_dmg.append(match_and_score(gt_d, pr_d, maxd))
                m_int.append(match_and_score(gt_i, pr_i, maxd))
                per_tile.append((ds.tile_ids[len(m_all) - 1], pts[b], pr))

    def fmt(a):
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items()}

    out = {"split": args.split, "n_tiles": len(ids), "ckpt": args.ckpt,
           "eval_cfg": {"score_thresh": thr, "max_match_dist_m": cfg["eval"]["max_match_dist_m"]},
           "overall": fmt(aggregate(m_all)),
           "damaged_only": fmt(aggregate(m_dmg)),
           "intact_only": fmt(aggregate(m_int))}
    for key in ("overall", "damaged_only", "intact_only"):
        out[key]["mean_match_dist_m"] = round(out[key].pop("mean_match_dist_px") * gsd, 3)
    os.makedirs("outputs", exist_ok=True)
    json.dump(out, open(f"outputs/metrics_{args.split}.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=2, ensure_ascii=False))

    # 可视化：取点最多的 max_vis 块，GT 小点 + 预测小圈
    mean8, std8 = np.array(stats["band_mean"]), np.array(stats["band_std"])
    for tid, gt, pr in sorted(per_tile, key=lambda t: -len(t[1]))[:args.max_vis]:
        d = np.load(f"{root}/tiles/{tid}.npz")
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
        for ax, key, m4, s4, show_pred in [(axes[0], "pre", mean8[:4], std8[:4], False),
                                           (axes[1], "post", mean8[4:], std8[4:], True)]:
            rgb = d[key][:3].astype(np.float32)
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            ax.imshow(np.transpose(rgb, (1, 2, 0)))
            ax.axis("off")
            for x, y, lab in gt:  # GT：小点
                ax.plot(x, y, ".", color="red" if lab else "lime", ms=5, mec="white", mew=0.3)
            if show_pred:
                for x, y, c, s in pr:  # 预测：细空心圈，按预测类别着色
                    color = "deepskyblue" if c == 1 else "orange"  # 蓝=判受损, 橙=判完好
                    ax.add_patch(plt.Circle((x, y), 5, fill=False, color=color, lw=1.0, ls="--"))
        axes[0].set_title(f"{tid} | GT: red=damaged lime=intact (n={len(gt)})")
        axes[1].set_title(f"preds dashed: blue=damaged orange=intact (n={len(pr)})")
        fig.savefig(f"outputs/eval_vis/{tid}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    print(f"vis -> outputs/eval_vis/ ({min(args.max_vis, len(per_tile))} tiles)")


if __name__ == "__main__":
    main()
