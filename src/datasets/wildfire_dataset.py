"""双时相热图数据集：tile npz -> 归一化 float 张量 + 2 通道高斯热图。

通道约定：0=intact(U), 1=damaged(B)，与点标注 label 字段一致。
"""
import json

import numpy as np
import torch
from torch.utils.data import Dataset


def make_gaussian_heatmap(shape_hw, points, sigma_px):
    """points: [(x_local, y_local, label)] -> (2, H, W) float32，每点在其 label 通道叠加高斯。"""
    C, H, W = 2, shape_hw[0], shape_hw[1]
    hm = np.zeros((C, H, W), np.float32)
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32),
                         np.arange(W, dtype=np.float32), indexing="ij")
    for x, y, lab in points:
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        g = np.exp(-d2 / (2 * sigma_px ** 2))
        np.maximum(hm[int(lab)], g, out=hm[int(lab)])
    return hm


class WildfireDataset(Dataset):
    def __init__(self, root, tile_ids, mode="heatmap", sigma_px=4.0,
                 band_mean=None, band_std=None, with_points=False):
        assert mode == "heatmap", "pilot 只实现 heatmap 模式"
        self.root, self.tile_ids, self.sigma_px = root, list(tile_ids), sigma_px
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
        hm = torch.from_numpy(
            make_gaussian_heatmap((pre.shape[1], pre.shape[2]), ann["points"], self.sigma_px))
        if self.with_points:
            return pre, post, hm, ann["points"]
        return pre, post, hm


def collate_fn(batch):
    if len(batch[0]) == 4:
        pre, post, hm, pts = zip(*batch)
        return torch.stack(pre), torch.stack(post), torch.stack(hm), list(pts)
    pre, post, hm = zip(*batch)
    return torch.stack(pre), torch.stack(post), torch.stack(hm)
