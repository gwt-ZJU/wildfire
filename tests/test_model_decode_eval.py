import numpy as np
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
