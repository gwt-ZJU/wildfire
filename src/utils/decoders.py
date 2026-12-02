"""热图峰值解码：3x3 max-pool NMS -> 阈值 -> 跨通道贪心 NMS -> topk。

返回值约定：[(x, y, cls, score)]，cls 0=intact 1=damaged，坐标为 tile 内像素坐标。
"""
import numpy as np
import torch
import torch.nn.functional as F


def decode_peaks(heatmap, threshold=0.25, topk=128, nms_radius_px=6, kernel=3):
    """heatmap: (2,H,W) 概率图（sigmoid 后）。"""
    h_t = torch.from_numpy(np.ascontiguousarray(heatmap))[None]  # (1,2,H,W)
    mp = F.max_pool2d(h_t, kernel, stride=1, padding=kernel // 2)[0].numpy()
    cand = []
    for c in range(heatmap.shape[0]):
        mask = (heatmap[c] == mp[c]) & (heatmap[c] > threshold)
        ys, xs = np.nonzero(mask)
        cand.extend([(float(x), float(y), c, float(heatmap[c, y, x])) for y, x in zip(ys, xs)])
    cand.sort(key=lambda p: -p[3])
    kept = []
    for x, y, c, s in cand:  # 跨通道贪心 NMS：同位置只保留高分通道
        if all((x - kx) ** 2 + (y - ky) ** 2 > nms_radius_px ** 2 for kx, ky, _, _ in kept):
            kept.append((x, y, c, s))
    return kept[:topk]
