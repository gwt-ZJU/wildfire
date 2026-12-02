import numpy as np
import pytest
import torch


def test_model_output_shape_and_finite():
    from src.models.bitemporal_pointnet import DualBranchHeatmapNet
    net = DualBranchHeatmapNet(in_ch=4, n_cls=2, backbone="resnet50", pretrained=False)
    pre = torch.randn(2, 4, 128, 128)
    post = torch.randn(2, 4, 128, 128)
    out = net(pre, post)
    assert out.shape == (2, 2, 128, 128)
    assert torch.isfinite(out).all()


def test_model_pretrained_loads_from_cache():
    from src.models.bitemporal_pointnet import DualBranchHeatmapNet
    net = DualBranchHeatmapNet(in_ch=4, n_cls=2, backbone="resnet50", pretrained=True)
    w = net.lateral[0].weight
    assert torch.isfinite(w).all()  # 构造成功即缓存命中（若缓存未命中会抛下载异常/超时）


def test_decode_recovers_synthetic_peaks():
    from src.utils.decoders import decode_peaks
    from src.datasets.wildfire_dataset import make_gaussian_heatmap
    pts = [[100.0, 200.0, 1], [300.0, 60.0, 0]]
    hm = make_gaussian_heatmap((512, 512), pts, sigma_px=4.0)
    peaks = decode_peaks(hm, threshold=0.3, topk=32, nms_radius_px=6)
    assert len(peaks) == 2
    got = sorted((round(p[0]), round(p[1]), p[2]) for p in peaks)
    assert got == [(100, 200, 1), (300, 60, 0)]


def test_decode_cross_channel_nms_and_topk():
    from src.utils.decoders import decode_peaks
    from src.datasets.wildfire_dataset import make_gaussian_heatmap
    # 同一位置两通道都有峰 -> 跨通道 NMS 只保留高分者
    hm = np.zeros((2, 64, 64), np.float32)
    from src.datasets.wildfire_dataset import make_gaussian_heatmap as mk
    a = mk((64, 64), [[30.0, 30.0, 0]], sigma_px=2.0)
    b = mk((64, 64), [[30.0, 30.0, 1]], sigma_px=2.0) * 0.5
    hm = np.maximum(a, b * (np.arange(2).reshape(2, 1, 1) == 1))  # ch0 满 1.0, ch1 0.5
    peaks = decode_peaks(hm, threshold=0.3, topk=8, nms_radius_px=6)
    assert len(peaks) == 1 and peaks[0][2] == 0  # 保留 ch0 高分


def test_model_stride4_output_shape():
    from src.models.bitemporal_pointnet import DualBranchHeatmapNet
    net = DualBranchHeatmapNet(in_ch=4, n_cls=2, backbone="resnet50",
                               pretrained=False, out_stride=4)
    out = net(torch.randn(2, 4, 128, 128), torch.randn(2, 4, 128, 128))
    assert out.shape == (2, 2, 32, 32)  # /4：head 直接输出 stride 网格
    assert torch.isfinite(out).all()


def test_decode_stride4_roundtrip():
    from src.datasets.wildfire_dataset import make_gaussian_heatmap
    from src.utils.decoders import decode_peaks
    # 点 (400,240) -> /4 网格锚点 (100,60) -> decode 坐标乘回 512 空间
    hm4 = make_gaussian_heatmap((512, 512), [[400.0, 240.0, 0]], sigma_px=1.0, out_stride=4)
    assert hm4.shape == (2, 128, 128)
    peaks = decode_peaks(hm4, threshold=0.3, topk=8, nms_radius_px=6, out_stride=4)
    assert len(peaks) == 1
    x, y, c, s = peaks[0]
    assert abs(x - 400) <= 4 and abs(y - 240) <= 4 and c == 0 and s > 0.99


def test_evaluator_perfect_partial_and_far():
    from src.utils.evaluator import match_and_score
    gt = [(100.0, 200.0, 1), (300.0, 60.0, 0), (400.0, 400.0, 1)]
    m = match_and_score(gt, [(100.0, 200.0, 1), (300.0, 60.0, 0)], max_dist_px=10 / 0.6)
    assert m["point_f1"] == pytest.approx(2 * 2 / (2 + 3))
    assert m["n_match"] == 2 and m["cls_correct"] == 2 and m["n_fp"] == 0 and m["n_fn"] == 1
    m2 = match_and_score(gt, [(100.0, 200.0, 1), (5000.0, 5000.0, 0)], max_dist_px=10 / 0.6)
    assert m2["n_match"] == 1 and m2["n_fp"] == 1 and m2["n_fn"] == 2
    m3 = match_and_score(gt, [(100.0, 200.0, 0)], max_dist_px=10 / 0.6)  # 位置对但类别错
    assert m3["n_match"] == 1 and m3["cls_correct"] == 0 and m3["cls_f1"] == 0.0


def test_evaluator_empty_and_aggregate():
    from src.utils.evaluator import match_and_score, aggregate
    m0 = match_and_score([], [(5.0, 5.0, 1)], max_dist_px=16.7)
    assert m0["n_gt"] == 0 and m0["n_pred"] == 1 and m0["point_f1"] == 0.0
    gt = [(10.0, 10.0, 1), (20.0, 20.0, 0)]
    perfect = match_and_score(gt, [(10.0, 10.0, 1), (20.0, 20.0, 0)], max_dist_px=16.7)
    agg = aggregate([perfect, perfect])
    assert agg["point_f1"] == pytest.approx(1.0) and agg["cls_f1"] == pytest.approx(1.0)
    assert agg["n_match"] == 4 and agg["mean_match_dist_px"] == pytest.approx(0.0)
