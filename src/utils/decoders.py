"""热图峰值解码：3x3 max-pool NMS -> 阈值 -> 跨通道贪心 NMS -> topk。

返回值约定：[(x, y, cls, score)]，cls 0=intact 1=damaged，坐标为 tile 内（原分辨率）像素坐标。
out_stride>1 时热图为 /stride 网格，NMS 在网格空间进行（nms_radius_px 为原空间单位，
内部比较时除以 out_stride），返回坐标乘回 out_stride。
"""
import numpy as np
import torch
import torch.nn.functional as F


def decode_peaks(heatmap, threshold=0.25, topk=128, nms_radius_px=6, kernel=3, out_stride=1):
    """heatmap: (2,H,W) 概率图（sigmoid 后），H/W 为原分辨率 / out_stride。"""
    r = nms_radius_px / out_stride
    h_t = torch.from_numpy(np.ascontiguousarray(heatmap))[None]  # (1,2,H,W)
    mp = F.max_pool2d(h_t, kernel, stride=1, padding=kernel // 2)[0].numpy()
    cand = []
    for c in range(heatmap.shape[0]):
        mask = (heatmap[c] == mp[c]) & (heatmap[c] > threshold)
        ys, xs = np.nonzero(mask)
        cand.extend([(float(x), float(y), c, float(heatmap[c, y, x])) for y, x in zip(ys, xs)])
    cand.sort(key=lambda p: -p[3])
    kept = []
    for x, y, c, s in cand:  # 跨通道贪心 NMS：同位置只保留高分通道（网格空间比较）
        if all((x - kx) ** 2 + (y - ky) ** 2 > r ** 2 for kx, ky, _, _ in kept):
            kept.append((x, y, c, s))
    return [(x * out_stride, y * out_stride, c, s) for x, y, c, s in kept[:topk]]
