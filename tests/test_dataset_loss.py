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
    # 亚像素点：最近像素必须恰为 1.0（CenterNet 锚点），防 loss 正掩码清空
    hm2 = make_gaussian_heatmap((512, 512), [[100.5, 200.5, 1]], sigma_px=4.0)
    assert hm2[1, 201, 101] == 1.0 and hm2.max() == 1.0
    # /4 网格：shape 仍传全分辨率，σ 为该网格单位；floor(100.5/4+0.5)=25, floor(200.5/4+0.5)=50
    hm4 = make_gaussian_heatmap((512, 512), [[100.5, 200.5, 1]], sigma_px=4.0, out_stride=4)
    assert hm4.shape == (2, 128, 128) and hm4[1, 50, 25] == 1.0 and hm4.max() == 1.0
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


def test_dihedral_points_follow_image():
    from src.datasets.wildfire_dataset import _dihedral_img, _dihedral_points
    S = 64
    for k in range(8):
        img = np.zeros((1, S, S), np.float32)
        img[0, 20, 35] = 1.0  # (row=20, col=35)
        pts = [[35.0, 20.0, 1]]
        img2 = _dihedral_img(img, k)
        pts2 = _dihedral_points(pts, k, S)
        y2, x2 = np.nonzero(img2[0])
        assert len(x2) == 1 and len(y2) == 1
        assert abs(pts2[0][0] - x2[0]) < 1.0 and abs(pts2[0][1] - y2[0]) < 1.0, f"k={k}"
        assert pts2[0][2] == 1


def test_dataset_augment_roundtrip_and_off(tmp_path):
    from src.datasets.wildfire_dataset import WildfireDataset
    _fake_tile(str(tmp_path), "ta", [[35.0, 20.0, 1]])
    # pre/post 同格点打上可区分标记：验证同一 k 同步施加、热图峰随变换后的点走
    z = np.load(f"{tmp_path}/tiles/ta.npz")
    pre, post = z["pre"].copy(), z["post"].copy()
    pre[0, 20, 35] = 255
    post[0, 20, 35] = 200
    np.savez(f"{tmp_path}/tiles/ta.npz", pre=pre, post=post)

    ds_off = WildfireDataset(str(tmp_path), ["ta"], sigma_px=4.0, with_points=True)
    _, _, _, pts = ds_off[0]
    assert pts == [[35.0, 20.0, 1]]  # 不增广时坐标原样

    ds_on = WildfireDataset(str(tmp_path), ["ta"], sigma_px=4.0, with_points=True, augment=True)
    np.random.seed(0)
    pre1, post1, hm1, pts1 = ds_on[0]
    np.random.seed(0)
    pre2, post2, hm2, pts2 = ds_on[0]
    assert torch.equal(pre1, pre2) and torch.equal(post1, post2) and pts1 == pts2  # 同种子可复现
    py, px = (pre1[0] == pre1[0].max()).nonzero().flatten().tolist()
    qy, qx = (post1[0] == post1[0].max()).nonzero().flatten().tolist()
    assert [px, py] == [pts1[0][0], pts1[0][1]] and [qx, qy] == [pts1[0][0], pts1[0][1]]
    for _ in range(16):  # 覆盖多种 k：形状不变、锚点峰在变换后的点上
        p, q, h, pts_k = ds_on[0]
        assert p.shape == q.shape == (4, 512, 512) and h.shape == (2, 512, 512)
        assert h[int(pts_k[0][2]), int(pts_k[0][1]), int(pts_k[0][0])] == 1.0


def test_focal_loss_perfect_and_bad():
    from src.losses.multitask_loss import PenaltyReducedFocalLoss
    loss_fn = PenaltyReducedFocalLoss(alpha=2.0, beta=4.0)
    tgt = torch.zeros(1, 2, 32, 32)
    tgt[0, 1, 10, 10] = 1.0
    tgt[0, 0, 20, 5] = 1.0
    perfect = loss_fn(torch.logit(torch.clamp(tgt, 1e-6, 1 - 1e-6)), tgt)
    bad = loss_fn(torch.zeros_like(tgt), tgt)  # 全预测 0.5
    assert perfect.item() < 0.01 and bad.item() > perfect.item()
    # 背景置信度方向性：自信背景≈0 损失，自信且全错则巨大
    bg = torch.zeros(1, 2, 32, 32)
    good_bg = loss_fn(torch.full_like(bg, -8.0), bg)
    wrong_bg = loss_fn(torch.full_like(bg, 8.0), bg)
    assert good_bg.item() < 0.01 and wrong_bg.item() > 1.0
