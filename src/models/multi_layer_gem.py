"""创新 ⑤ : 多层 ViT 特征 GeM 池化融合.

设计思想:
  传统做法只取 ViT 最后一层 CLS, 丢失浅层纹理 / 中层语义信息.
  本模块取浅 (L6) / 中 (L9) / 深 (L12) 三层, 每层做 GeM 池化,
  再 concat 成 [B, 3*embed_dim] 的融合特征.

GeM (Generalized Mean) 池化 比简单 mean/max 更好:
  f = ( mean( x^p ) )^(1/p)
  p 可学习, 自动逼近 mean (p->1) 或 max (p->inf).
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeMPool(nn.Module):
    """Generalized Mean Pooling. p 是可学习参数.

    输入: [B, N, D]  (N = 1 + num_patches)
    输出: [B, D]
    跳过 CLS token (位置 0), 仅池化 patch tokens.
    """

    def __init__(self, p: float = 3.0, eps: float = 1e-6, use_cls: bool = False) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = eps
        self.use_cls = use_cls  # 若为 True, 同时考虑 CLS token

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        if not self.use_cls and x.size(1) > 1:
            x = x[:, 1:, :]  # 去掉 CLS, 只对 patch tokens 池化

        # 数值稳定: clamp 防止负数/零进入 pow
        x = x.clamp(min=self.eps).pow(self.p)         # [B, N', D]
        x = x.mean(dim=1)                              # [B, D]
        x = x.pow(1.0 / self.p)
        return x


class MultiLayerGeMFusion(nn.Module):
    """多层特征 GeM 池化 + 拼接融合.

    Args:
        num_layers: 融合的层数 (一般 = len(encoder.feature_layers))
        embed_dim: 单层特征维度 (RAD-DINO = 768)
        pooling: "gem" | "mean" | "cls"
        gem_p: GeM 初始 p (gem 模式)
    """

    def __init__(
        self,
        num_layers: int,
        embed_dim: int = 768,
        pooling: str = "gem",
        gem_p: float = 3.0,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.pooling = pooling
        self.out_dim = num_layers * embed_dim

        if pooling == "gem":
            # 每层一个独立的 GeM (p 各自可学)
            self.pools = nn.ModuleList(
                [GeMPool(p=gem_p) for _ in range(num_layers)]
            )
        elif pooling in ("mean", "cls"):
            self.pools = None
        else:
            raise ValueError(f"未知 pooling: {pooling}")

    def forward(self, layer_features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            layer_features: list of [B, N, D], 长度 = num_layers
        Returns:
            [B, num_layers * D]
        """
        assert len(layer_features) == self.num_layers

        pooled: List[torch.Tensor] = []
        for i, feat in enumerate(layer_features):
            if self.pooling == "gem":
                p = self.pools[i](feat)                          # [B, D]
            elif self.pooling == "cls":
                p = feat[:, 0, :]                                # [B, D]
            else:  # mean
                p = feat[:, 1:, :].mean(dim=1) if feat.size(1) > 1 else feat.mean(dim=1)
            pooled.append(p)

        return torch.cat(pooled, dim=-1)                          # [B, num_layers*D]
