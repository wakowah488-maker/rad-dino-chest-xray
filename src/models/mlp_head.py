"""分类头 (MLP / Linear). 输出 14 维 logits, 由 sigmoid + BCE/Focal 监督."""
from __future__ import annotations

import torch
import torch.nn as nn


class ClassifierHead(nn.Module):
    """轻量分类头.

    Args:
        in_dim: 输入特征维度 (= num_layers * embed_dim)
        num_classes: 14 (NIH ChestX-ray14)
        hidden_dim: MLP 隐层
        dropout: dropout 比例
        head_type: "mlp" | "linear"
    """

    def __init__(
        self,
        in_dim: int,
        num_classes: int = 14,
        hidden_dim: int = 512,
        dropout: float = 0.2,
        head_type: str = "mlp",
    ) -> None:
        super().__init__()
        self.head_type = head_type

        if head_type == "linear":
            self.net = nn.Linear(in_dim, num_classes)
        elif head_type == "mlp":
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            raise ValueError(f"未知 head_type: {head_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, in_dim] -> logits: [B, num_classes]"""
        return self.net(x)
