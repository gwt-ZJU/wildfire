"""W1-消融①：正典裙边降权修复的行为测试。"""
import torch

from src.datasets.wildfire_dataset import make_gaussian_heatmap
from src.losses.multitask_loss import PenaltyReducedFocalLoss


def test_skirt_pixels_not_punished_as_negatives():
    """高斯裙边(0<Y<1)不应被当全额负样本：软预测 pred=target 时，
    正典损失（含 (1-Y)^β 因子）应远小于旧式损失。"""
    tgt = torch.from_numpy(make_gaussian_heatmap((64, 64), [[32.0, 32.0, 1]], sigma_px=2.0))
    soft_logits = torch.logit(torch.clamp(tgt, 1e-6, 1 - 1e-6))
    new_loss = PenaltyReducedFocalLoss(alpha=2.0, beta=4.0)(soft_logits, tgt)

    # 旧式参照（裙边当全额负样本）
    pred = torch.sigmoid(soft_logits).clamp(1e-9, 1 - 1e-9)
    pos = (tgt == 1).float()
    old = -((torch.log(pred) * (1 - pred).pow(2) * pos).sum()
            + (pred.pow(4) * torch.log(1 - pred) * (1 - pos)).sum()) / pos.sum().clamp(min=1.0)
    assert new_loss.item() < old.item() * 0.5, (
        f"裙边降权应显著降低软预测损失: new={new_loss:.4f} old={old:.4f}")


def test_perfect_spike_still_near_zero():
    """完美尖峰预测（锚点=1、其余=0）在新形式下仍近似零损失。"""
    fn = PenaltyReducedFocalLoss(alpha=2.0, beta=4.0)
    tgt = torch.zeros(1, 2, 32, 32)
    tgt[0, 1, 10, 10] = 1.0
    tgt[0, 0, 20, 5] = 1.0
    logits = torch.logit(torch.clamp(tgt, 1e-6, 1 - 1e-6))
    assert fn(logits, tgt).item() < 0.01
