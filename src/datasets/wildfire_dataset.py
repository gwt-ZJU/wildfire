"""双时相热图数据集：tile npz -> 归一化 float 张量 + 2 通道高斯热图。

通道约定：0=intact(U), 1=damaged(B)，与点标注 label 字段一致。
"""
import json

import numpy as np
import torch
from torch.utils.data import Dataset


def _dihedral_img(a, k):
    """对 (C,H,W) 数组施加第 k 种 dihedral 变换（k=0..7），H=W 时形状不变。"""
    if k == 0:
        return a
    if k == 1:
        return np.ascontiguousarray(np.rot90(a, 1, axes=(1, 2)))
    if k == 2:
        return np.ascontiguousarray(np.rot90(a, 2, axes=(1, 2)))
    if k == 3:
        return np.ascontiguousarray(np.rot90(a, 3, axes=(1, 2)))
    if k == 4:
        return np.ascontiguousarray(np.flip(a, 2))                      # 左右翻
    if k == 5:
        return np.ascontiguousarray(np.rot90(np.flip(a, 2), 1, axes=(1, 2)))
    if k == 6:
        return np.ascontiguousarray(np.flip(a, 1))                      # 上下翻
    return np.ascontiguousarray(np.rot90(np.flip(a, 1), 1, axes=(1, 2)))


def _dihedral_points(points, k, size):
    """与 _dihedral_img 同一 k 的点坐标 (x, y, label) 变换；size 为边长（H=W）。

    索引空间的连续延拓（整数格点精确对应，经验测试 test_dihedral_points_follow_image 验证）。
    rot90(k=1) 将格点 [row,col]->[S-1-col,row]，即 (x,y)->(y,S-1-x)；flip(axis=2) 为左右翻：
      k=0 (x, y)          k=1 (y, S-1-x)      k=2 (S-1-x, S-1-y)  k=3 (S-1-y, x)
      k=4 (S-1-x, y)      k=5 (y, x)          k=6 (x, S-1-y)      k=7 (S-1-y, S-1-x)
    """
    S = size
    fx = {1: lambda x, y: (y, S - 1 - x), 2: lambda x, y: (S - 1 - x, S - 1 - y),
          3: lambda x, y: (S - 1 - y, x), 4: lambda x, y: (S - 1 - x, y),
          5: lambda x, y: (y, x), 6: lambda x, y: (x, S - 1 - y),
          7: lambda x, y: (S - 1 - y, S - 1 - x)}.get(k)
    if fx is None:  # k == 0 恒等
        return [[p[0], p[1], p[2]] for p in points]
    return [[*fx(p[0], p[1]), p[2]] for p in points]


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


def compute_ndvi(arr):
    """arr: (4,H,W) 原始 DN（R,G,B,NIR）。NDVI=(NIR-R)/(NIR+R) ∈ [-1,1]，必须在归一化前计算。"""
    a = arr.astype(np.float32)
    return (a[3] - a[0]) / (a[3] + a[0] + 1e-6)


class WildfireDataset(Dataset):
    def __init__(self, root, tile_ids, mode="heatmap", sigma_px=4.0,
                 band_mean=None, band_std=None, with_points=False, out_stride=1,
                 augment=False, derived_channels=()):
        assert mode == "heatmap", "pilot 只实现 heatmap 模式"
        assert set(derived_channels) <= {"ndvi", "dndvi"}, f"未知派生通道: {derived_channels}"
        self.root, self.tile_ids, self.sigma_px = root, list(tile_ids), sigma_px
        self.out_stride = out_stride
        self.derived = list(derived_channels)
        self.with_points = with_points
        self.augment = augment  # D4 几何增广：仅 train split 启用，val/test/overfit 冒烟恒关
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
        ann = json.load(open(f"{self.root}/annotations/{tid}.json", encoding="utf-8"))
        pre_np, post_np, points = d["pre"], d["post"], ann["points"]
        if self.augment:  # pre/post/点三者同一 k；热图随后由变换后的点生成，几何对齐不破坏
            k = int(np.random.randint(8))
            pre_np = _dihedral_img(pre_np, k)
            post_np = _dihedral_img(post_np, k)
            points = _dihedral_points(points, k, pre_np.shape[1])
        # 派生通道：从（可能已增广的）原始 DN 计算——比值特征不可在归一化后求
        ndvi_pre = ndvi_post = dndvi2 = None
        if self.derived:
            ndvi_pre = torch.from_numpy(compute_ndvi(pre_np))
            ndvi_post = torch.from_numpy(compute_ndvi(post_np))
            dndvi2 = (ndvi_post - ndvi_pre) / 2.0  # [-1,1] 尺度对齐，两分支共享
        pre = torch.from_numpy(pre_np).float()
        post = torch.from_numpy(post_np).float()
        if self.mean is not None:
            pre = (pre - self.mean[0]) / self.std[0]
            post = (post - self.mean[1]) / self.std[1]
        if self.derived:
            pre = torch.cat([pre, ndvi_pre[None], dndvi2[None]])
            post = torch.cat([post, ndvi_post[None], dndvi2[None]])
        # sigma_px 为全分辨率像素单位，内部除以 out_stride（物理尺度不变，σ=4.17/4≈1.04 @/4）
        hm = torch.from_numpy(
            make_gaussian_heatmap((pre.shape[1], pre.shape[2]), points,
                                  self.sigma_px / self.out_stride, out_stride=self.out_stride))
        if self.with_points:
            return pre, post, hm, points
        return pre, post, hm


def collate_fn(batch):
    if len(batch[0]) == 4:
        pre, post, hm, pts = zip(*batch)
        return torch.stack(pre), torch.stack(post), torch.stack(hm), list(pts)
    pre, post, hm = zip(*batch)
    return torch.stack(pre), torch.stack(post), torch.stack(hm)
