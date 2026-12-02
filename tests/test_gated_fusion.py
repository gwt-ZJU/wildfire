"""创新①：变化门控非对称融合的行为测试（spec 预注册）。"""
import torch

from src.models.bitemporal_pointnet import DualBranchHeatmapNet


def test_gated_fusion_shapes_and_gate_range():
    net = DualBranchHeatmapNet(in_ch=4, n_cls=2, backbone="resnet50",
                               pretrained=False, out_stride=4, gated_fusion=True)
    pre = torch.randn(2, 4, 128, 128)
    out = net(pre, pre.clone())
    assert out.shape == (2, 2, 32, 32)
    assert torch.isfinite(out).all()
    gates = net.last_gates  # forward 缓存：每级 (B,1,h,w)
    assert len(gates) == 4
    for g in gates:
        assert g.shape[0] == 2 and g.shape[1] == 1
        assert (g >= 0).all() and (g <= 1).all()


def test_gated_fusion_identical_inputs_well_defined():
    """pre==post：diff=0、两路 lateral 同输入 -> 门取值不影响融合结果。"""
    torch.manual_seed(0)
    net = DualBranchHeatmapNet(in_ch=4, n_cls=2, backbone="resnet50",
                               pretrained=False, out_stride=4, gated_fusion=True).eval()
    x = torch.randn(1, 4, 128, 128)
    with torch.no_grad():
        out1 = net(x, x.clone())
    assert torch.isfinite(out1).all()


def test_param_count_comparable():
    base = DualBranchHeatmapNet(pretrained=False)
    gated = DualBranchHeatmapNet(pretrained=False, gated_fusion=True)
    n1 = sum(p.numel() for p in base.parameters())
    n2 = sum(p.numel() for p in gated.parameters())
    assert abs(n2 - n1) / n1 < 0.10, f"参数量偏差 {abs(n2-n1)/n1:.2%}"


def test_default_off_keeps_champion_path():
    net = DualBranchHeatmapNet(pretrained=False)
    assert not getattr(net, "gated_fusion", False)
    out = net(torch.randn(1, 4, 128, 128), torch.randn(1, 4, 128, 128))
    assert out.shape == (1, 2, 128, 128)
