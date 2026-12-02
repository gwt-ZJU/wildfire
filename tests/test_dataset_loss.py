import json
import os

import numpy as np
import torch


def _fake_tile(root, tile_id, points):
    os.makedirs(f"{root}/tiles", exist_ok=True)
    os.makedirs(f"{root}/annotations", exist_ok=True)
    np.savez(f"{root}/tiles/{tile_id}.npz",
             pre=np.full((4, 512, 512), 127, np.uint8),
             post=np.full((4, 512, 512), 127, np.uint8))
    with open(f"{root}/annotations/{tile_id}.json", "w") as f:
        json.dump({"tile_id": tile_id, "points": points}, f)


def test_heatmap_peaks_at_points(tmp_path):
    from src.datasets.wildfire_dataset import make_gaussian_heatmap, WildfireDataset
    pts = [[100.0, 200.0, 1], [300.0, 60.0, 0]]
    hm = make_gaussian_heatmap((512, 512), pts, sigma_px=4.0)
    assert hm.shape == (2, 512, 512)
    assert hm[1, 200, 100] == hm[1].max() and hm[0, 60, 300] == hm[0].max()  # 峰在点上(行=py)
    assert hm.max() <= 1.0 and hm.sum() > 2  # 非退化
    assert hm[0, 200, 100] == 0.0 and hm[1, 60, 300] == 0.0  # 通道互不串扰
    _fake_tile(str(tmp_path), "t0", pts)
    ds = WildfireDataset(str(tmp_path), ["t0"], mode="heatmap", sigma_px=4.0)
    pre, post, heatmap = ds[0]
    assert pre.shape == post.shape == (4, 512, 512) and heatmap.shape == (2, 512, 512)
    assert pre.dtype == torch.float32
    assert pre.min() >= 0.0
    from src.datasets.wildfire_dataset import collate_fn
    batch = collate_fn([ds[0], ds[0]])
    assert batch[0].shape == (2, 4, 512, 512) and batch[2].shape == (2, 2, 512, 512)


def test_dataset_normalization_and_with_points(tmp_path):
    from src.datasets.wildfire_dataset import WildfireDataset
    _fake_tile(str(tmp_path), "t1", [[10.0, 20.0, 0]])
    mean, std = [127.0] * 4, [50.0] * 4
    ds = WildfireDataset(str(tmp_path), ["t1"], sigma_px=4.0,
                         band_mean=mean, band_std=std, with_points=True)
    pre, post, hm, pts = ds[0]
    assert torch.allclose(pre, torch.zeros_like(pre), atol=0.1)  # (127-127)/50
    assert pts == [[10.0, 20.0, 0]]
