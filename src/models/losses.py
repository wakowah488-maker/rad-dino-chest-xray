"""创新 ④ : 类频率感知的非对称 Focal Loss.

参考: Ridnik et al., "Asymmetric Loss For Multi-Label Classification", ICCV 2021.

为什么对长尾的胸部 X 光数据有效:
  - NIH ChestX-ray14 中 "正常" 占多数, 各病理类别极不平衡.
  - 普通 BCE 把正负样本同等对待, 模型偏向预测全负.
  - Asymmetric Loss 给负样本更强的聚焦因子 (gamma_neg > gamma_pos),
    同时对预测概率做 hard clipping, 抑制简单负样本的梯度.

公式:
  L+ =          (1 - p)^gamma_pos * log(p)      (正样本)
  L- = (p_shift)^gamma_neg        * log(1 - p_shift)   (负样本)
  其中 p_shift = max(p - clip, 0)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricFocalLoss(nn.Module):
    """多标签非对称 Focal Loss.

    Args:
        gamma_pos: 正样本聚焦因子 (默认 0, 不抑制正样本梯度)
        gamma_neg: 负样本聚焦因子 (默认 4, 强烈抑制简单负样本)
        clip: 负样本概率 hard clipping 阈值 (0~0.1, 论文推荐 0.05)
        eps: 数值稳定常数
        disable_torch_grad_focal_loss: 调试时禁用 focal loss 部分的梯度
    """

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 4.0,
        clip: float = 0.05,
        eps: float = 1e-8,
        disable_torch_grad_focal_loss: bool = False,
    ) -> None:
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip
        self.eps = eps
        self.disable_focal_grad = disable_torch_grad_focal_loss

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B, C] (未过 sigmoid)
            targets: [B, C] (0/1)
        """
        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos

        # 负样本概率裁剪
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        # 基础 BCE 项
        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        # 非对称 focal 调制
        if self.gamma_pos > 0 or self.gamma_neg > 0:
            if self.disable_focal_grad:
                torch.set_grad_enabled(False)
            pt0 = xs_pos * targets
            pt1 = xs_neg * (1.0 - targets)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            one_sided_w = torch.pow(1.0 - pt, one_sided_gamma)
            if self.disable_focal_grad:
                torch.set_grad_enabled(True)
            loss = loss * one_sided_w

        return -loss.mean()


def build_loss(name: str, **kwargs) -> nn.Module:
    """损失工厂.

    Args:
        name: "bce" | "focal" | "asymmetric_focal"
    """
    name = name.lower()
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "focal":
        # 退化为对称 focal (gamma_pos = gamma_neg)
        gamma = kwargs.get("gamma", 2.0)
        return AsymmetricFocalLoss(gamma_pos=gamma, gamma_neg=gamma, clip=0.0)
    if name == "asymmetric_focal":
        return AsymmetricFocalLoss(
            gamma_pos=kwargs.get("gamma_pos", 0.0),
            gamma_neg=kwargs.get("gamma_neg", 4.0),
            clip=kwargs.get("clip", 0.05),
        )
    raise ValueError(f"未知 loss: {name}")
