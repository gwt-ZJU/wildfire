"""W1-③：NDVI/dNDVI 派生通道的行为测试。"""
import json
import os

import numpy as np
import torch


def _veg_burn_tile(root, tile_id, points):
    """pre=植被 DN(nir200/red50)，post=烧毁 DN(nir60/red60)。"""
    os.makedirs(f"{root}/tiles", exist_ok=True)
    os.makedirs(f"{root}/annotations", exist_ok=True)
    pre = np.zeros((4, 64, 64), np.uint8)
    post = np.zeros((4, 64, 64), np.uint8)
    pre[0], pre[1], pre[2], pre[3] = 50, 80, 40, 200    # R,G,B,NIR 植被签名
    post[0], post[1], post[2], post[3] = 60, 60, 60, 60  # 烧毁(炭化吸收)
    np.savez(f"{root}/tiles/{tile_id}.npz", pre=pre, post=post)
    with open(f"{root}/annotations/{tile_id}.json", "w") as f:
        json.dump({"tile_id": tile_id, "points": points}, f)


def test_ndvi_dndvi_channels_values_and_shape(tmp_path):
    from src.datasets.wildfire_dataset import WildfireDataset
    _veg_burn_tile(str(tmp_path), "t0", [[32.0, 32.0, 1]])
    ds = WildfireDataset(str(tmp_path), ["t0"], sigma_px=2.0,
                         derived_channels=["ndvi", "dndvi"], with_points=True)
    pre, post, hm, pts = ds[0]
    assert pre.shape == post.shape == (6, 64, 64)
    # 通道4 = ndvi：pre 植被 (200-50)/(200+50)=0.60；post 烧毁 (60-60)/120+eps≈0
    assert abs(pre[4].mean().item() - 0.6) < 1e-3
    assert abs(post[4].mean().item()) < 1e-3
    # 通道5 = dndvi/2 = (0 - 0.6)/2 = -0.30，两分支共享同值
    assert abs(pre[5].mean().item() + 0.3) < 1e-3
    assert torch.allclose(pre[5], post[5])
    assert pts == [[32.0, 32.0, 1]]


def test_derived_channels_off_keeps_4ch(tmp_path):
    from src.datasets.wildfire_dataset import WildfireDataset
    _veg_burn_tile(str(tmp_path), "t0", [[32.0, 32.0, 1]])
    ds = WildfireDataset(str(tmp_path), ["t0"], sigma_px=2.0)  # 默认不开启
    pre, post, hm = ds[0]
    assert pre.shape == post.shape == (4, 64, 64)
