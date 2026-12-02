"""双时相热图数据集：tile npz -> 归一化 float 张量 + 2 通道高斯热图。

通道约定：0=intact(U), 1=damaged(B)，与点标注 label 字段一致。
"""
import json

import numpy as np
import torch
from torch.utils.data import Dataset


def make_gaussian_heatmap(shape_hw, points, sigma_px, out_stride=1):
    """points: [(x_local, y_local, label)] 全分辨率像素坐标 -> (2, H//s, W//s) float32。

    shape_hw 传全分辨率；out_stride>1 时点坐标除以 s 后画高斯并钉 CenterNet 锚点。
    sigma_px 需为该 stride 网格下的像素 σ（调用方负责换算，如全分辨率 σ 再除以 s）。
    """
    s = out_stride
    C, H, W = 2, shape_hw[0] // s, shape_hw[1] // s
    hm = np.zeros((C, H, W), np.float32)
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32),
                         np.arange(W, dtype=np.float32), indexing="ij")
    for x, y, lab in points:
        gx, gy = x / s, y / s
        d2 = (xx - gx) ** 2 + (yy - gy) ** 2
        g = np.exp(-d2 / (2 * sigma_px ** 2))
        np.maximum(hm[int(lab)], g, out=hm[int(lab)])
        xi = int(np.floor(gx + 0.5)); yi = int(np.floor(gy + 0.5))  # CenterNet 式整数锚点
        xi = min(max(xi, 0), W - 1); yi = min(max(yi, 0), H - 1)
        hm[int(lab), yi, xi] = 1.0
    return hm


class WildfireDataset(Dataset):
    def __init__(self, root, tile_ids, mode="heatmap", sigma_px=4.0,
                 band_mean=None, band_std=None, with_points=False, out_stride=1):
        assert mode == "heatmap", "pilot 只实现 heatmap 模式"
        self.root, self.tile_ids, self.sigma_px = root, list(tile_ids), sigma_px
        self.out_stride = out_stride
        self.with_points = with_points
        self.mean = self.std = None
        if band_mean is not None:
            # stats.json 的 band 统计为 8 维（pre 0:4 + post 4:8，见 align_and_tile.py）；4 维则 pre/post 共用
            n = len(band_mean)
            assert n in (4, 8), f"band_mean 长度需为 4 或 8，得到 {n}"
            m_pre, m_post = (band_mean[:4], band_mean[4:]) if n == 8 else (band_mean, band_mean)
            s_pre, s_post = (band_std[:4], band_std[4:]) if len(band_std) == 8 else (band_std, band_std)
            t = lambda v: torch.tensor(v, dtype=torch.float32).view(-1, 1, 1)
            self.mean, self.std = (t(m_pre), t(m_post)), (t(s_pre), t(s_post))

    def __len__(self):
        return len(self.tile_ids)

    def __getitem__(self, i):
        tid = self.tile_ids[i]
        d = np.load(f"{self.root}/tiles/{tid}.npz")
        pre = torch.from_numpy(d["pre"]).float()
        post = torch.from_numpy(d["post"]).float()
        if self.mean is not None:
            pre = (pre - self.mean[0]) / self.std[0]
            post = (post - self.mean[1]) / self.std[1]
        ann = json.load(open(f"{self.root}/annotations/{tid}.json", encoding="utf-8"))
        # sigma_px 为全分辨率像素单位，内部除以 out_stride（物理尺度不变，σ=4.17/4≈1.04 @/4）
        hm = torch.from_numpy(
            make_gaussian_heatmap((pre.shape[1], pre.shape[2]), ann["points"],
                                  self.sigma_px / self.out_stride, out_stride=self.out_stride))
        if self.with_points:
            return pre, post, hm, ann["points"]
        return pre, post, hm


def collate_fn(batch):
    if len(batch[0]) == 4:
        pre, post, hm, pts = zip(*batch)
        return torch.stack(pre), torch.stack(post), torch.stack(hm), list(pts)
    pre, post, hm = zip(*batch)
    return torch.stack(pre), torch.stack(post), torch.stack(hm)
