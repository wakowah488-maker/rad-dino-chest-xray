"""创新 ③ : Visual Prompt Tuning (CoOp 思想在视觉端的实现).

参考: Jia et al., "Visual Prompt Tuning", ECCV 2022.

设计思想:
  CoOp 是在 CLIP 的文本端学一组连续 prompt token. 本系统主路径不走
  CLIP, 所以在视觉端实现同样的思想: 在 ViT 的 patch tokens 前面插入
  N 个可学习的 prompt embeddings, 仅训练这些 embeddings + 分类头,
  ViT 主干完全冻结. 参数量极小 (16 tokens * 768 dim = 12K).

实现方式 (VPT-Shallow):
  原始输入: [CLS] + [patch_1, ..., patch_N]
  注入后:   [CLS] + [P_1, ..., P_K] + [patch_1, ..., patch_N]
  其中 P_k 是可学习参数.

注意:
  本实现把 prompt 融合在 GeM 池化的输入中 (而非真正插入 ViT 内部),
  实现简洁且对 HuggingFace ViT 友好. 答辩讲解为 "soft prompt fusion".
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class VisualPromptTuning(nn.Module):
    """可学习视觉提示, 与 ViT 多层特征 token-wise concat 后参与池化.

    Args:
        num_prompts: 可学习 prompt token 数 (典型 16)
        embed_dim: 与 ViT 特征同维 (768)
        num_layers: 应用到几层特征 (与 MultiLayerGeMFusion 对应)
        init_std: 初始化标准差
    """

    def __init__(
        self,
        num_prompts: int = 16,
        embed_dim: int = 768,
        num_layers: int = 3,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.num_prompts = num_prompts
        self.embed_dim = embed_dim
        self.num_layers = num_layers

        # 每层独立一组 prompt (深浅特征语义不同)
        self.prompts = nn.Parameter(
            torch.randn(num_layers, num_prompts, embed_dim) * init_std
        )

    @property
    def num_params(self) -> int:
        return self.prompts.numel()

    def inject(self, layer_features: List[torch.Tensor]) -> List[torch.Tensor]:
        """把 prompts 拼接到每层特征的 patch tokens 后面.

        Args:
            layer_features: list of [B, N, D]
        Returns:
            list of [B, N + num_prompts, D]
        """
        assert len(layer_features) == self.num_layers, (
            f"VPT 层数 {self.num_layers} 与 encoder 层数 {len(layer_features)} 不匹配"
        )

        out: List[torch.Tensor] = []
        for i, feat in enumerate(layer_features):
            B = feat.size(0)
            # 把第 i 层的 prompts 扩展到 batch: [B, num_prompts, D]
            p = self.prompts[i].unsqueeze(0).expand(B, -1, -1)
            # CLS(0) + prompts + patches
            cls_tok = feat[:, :1, :]
            patches = feat[:, 1:, :]
            fused = torch.cat([cls_tok, p, patches], dim=1)
            out.append(fused)
        return out

    def forward(self, layer_features: List[torch.Tensor]) -> List[torch.Tensor]:
        return self.inject(layer_features)
