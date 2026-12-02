"""创新④：轻量遮挡上下文模块的行为测试（spec 预注册）。"""
import torch

from src.models.bitemporal_pointnet import ContextBlock, DualBranchHeatmapNet


def test_context_block_identity_at_init():
    """零初始化投影 => 初始恒等：模块无用时模型退化为冠军路径（保底性质）。"""
    torch.manual_seed(0)
    blk = ContextBlock(ch=128, d=128)
    x = torch.randn(2, 128, 32, 32)
    assert torch.allclose(blk(x), x, atol=1e-6)


def test_context_block_shape_and_nontrivial_after_perturb():
    blk = ContextBlock(ch=128, d=128)
    x = torch.randn(2, 128, 16, 16)
    y = blk(x)
    assert y.shape == x.shape
    with torch.no_grad():  # 扰动投影 -> 输出必须变（非死模块）
        blk.proj.weight.normal_(0, 0.02)
    assert not torch.allclose(blk(x), x, atol=1e-6)


def test_model_with_context_module_shapes_and_params():
    base = DualBranchHeatmapNet(pretrained=False, out_stride=4)
    ctx = DualBranchHeatmapNet(pretrained=False, out_stride=4, context_module=True)
    out = ctx(torch.randn(2, 4, 128, 128), torch.randn(2, 4, 128, 128))
    assert out.shape == (2, 2, 32, 32) and torch.isfinite(out).all()
    n1 = sum(p.numel() for p in base.parameters())
    n2 = sum(p.numel() for p in ctx.parameters())
    assert (n2 - n1) / n1 < 0.015, f"参数增幅 {((n2-n1)/n1):.2%} 超预注册 1.5%"


def test_context_module_off_default():
    net = DualBranchHeatmapNet(pretrained=False)
    assert not getattr(net, "context_module", False)
