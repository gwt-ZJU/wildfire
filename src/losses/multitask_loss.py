"""CornerNet 式 penalty-reduced focal：对海量背景像素用 pred^beta 降权，吸收未标注建筑噪声。"""
import torch
import torch.nn as nn


class PenaltyReducedFocalLoss(nn.Module):
    def __init__(self, alpha=2.0, beta=4.0):
        super().__init__()
        self.alpha, self.beta = alpha, beta

    def forward(self, logits, target):
        pred = torch.sigmoid(logits).clamp(1e-9, 1 - 1e-9)
        pos = (target == 1).float()
        pos_loss = torch.log(pred) * (1 - pred).pow(self.alpha) * pos
        neg_loss = pred.pow(self.beta) * torch.log(1 - pred) * (1 - pos)
        n_pos = pos.sum().clamp(min=1.0)
        return -(pos_loss.sum() + neg_loss.sum()) / n_pos
