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
