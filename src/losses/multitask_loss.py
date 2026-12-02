"""CornerNet 式 penalty-reduced focal：对海量背景像素用 pred^beta 降权，吸收未标注建筑噪声。"""
import torch
import torch.nn as nn


class PenaltyReducedFocalLoss(nn.Module):
    def __init__(self, alpha=2.0, beta=4.0):
        super().__init__()
        self.alpha, self.beta = alpha, beta

    def forward(self, logits, target):
        # AMP fp16 下 1e-9 clamp 会下溢为 0 -> log(0)=-inf -> NaN。损失数值敏感，强制 fp32 计算。
        with torch.amp.autocast("cuda" if logits.is_cuda else "cpu", enabled=False):
            logits = logits.float()
            target = target.float()
            pred = torch.sigmoid(logits).clamp(1e-9, 1 - 1e-9)
            pos = (target == 1).float()
            pos_loss = torch.log(pred) * (1 - pred).pow(self.alpha) * pos
            skirt = (1 - target).pow(self.beta)  # CenterNet 正典：裙边(0<Y<1)降权，不当全额负样本
            neg_loss = skirt * pred.pow(self.beta) * torch.log(1 - pred) * (1 - pos)
            n_pos = pos.sum().clamp(min=1.0)
            return -(pos_loss.sum() + neg_loss.sum()) / n_pos
