"""整合模型: encoder + VPT + multi-layer GeM + head.

训练参数说明:
  - 全冻结模式: 只优化 VPT + GeM 的 p + 分类头 + (可选) Temperature.
    总可训练参数 ≈ 1.3M.
  - 部分微调模式 (unfreeze_last_n=2): 额外解冻 RAD-DINO 最后 2 层
    Transformer + LayerNorm. 总可训练参数 ≈ 1500 万.

差异化学习率:
  本模块提供 get_param_groups() 方法, 把可训练参数拆成两组:
    1. backbone 解冻层 (RAD-DINO 最后 N 层): 用较小学习率 (默认 1e-5)
    2. head 模块 (VPT + GeM + MLP): 用较大学习率 (默认 1e-3)
  避免大学习率冲掉预训练特征.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .encoder import RadDinoEncoder
from .mlp_head import ClassifierHead
from .multi_layer_gem import MultiLayerGeMFusion
from .vpt_prompt import VisualPromptTuning


class ChestXrayClassifier(nn.Module):
    """端到端胸部 X 光多标签分类器.

    Args:
        encoder_name: HF 模型 ID 或本地路径
        feature_layers: 抽取的 ViT 层 (1-based)
        pooling: gem | mean | cls
        gem_p: GeM 初始 p
        use_vpt: 是否启用 VPT 创新
        num_prompts: VPT prompt token 数
        head_type: mlp | linear
        hidden_dim: MLP 隐层
        dropout: MLP dropout
        num_classes: 14
        freeze_encoder: 是否冻结 encoder backbone
        unfreeze_last_n: 解冻最后多少层 ViT block (默认 0=全冻结)
        gradient_checkpointing: 是否对 backbone 启用梯度检查点
    """

    def __init__(
        self,
        encoder_name: str = "microsoft/rad-dino",
        feature_layers: Optional[list] = None,
        pooling: str = "gem",
        gem_p: float = 3.0,
        use_vpt: bool = True,
        num_prompts: int = 16,
        head_type: str = "mlp",
        hidden_dim: int = 512,
        dropout: float = 0.2,
        num_classes: int = 14,
        freeze_encoder: bool = True,
        unfreeze_last_n: int = 0,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        feature_layers = feature_layers or [6, 9, 12]

        self.encoder = RadDinoEncoder(
            model_name=encoder_name,
            feature_layers=feature_layers,
            freeze=freeze_encoder,
            unfreeze_last_n=unfreeze_last_n,
            gradient_checkpointing=gradient_checkpointing,
        )
        embed_dim = self.encoder.embed_dim
        num_layers = len(feature_layers)

        self.use_vpt = use_vpt
        if use_vpt:
            self.vpt = VisualPromptTuning(
                num_prompts=num_prompts,
                embed_dim=embed_dim,
                num_layers=num_layers,
            )

        self.fusion = MultiLayerGeMFusion(
            num_layers=num_layers,
            embed_dim=embed_dim,
            pooling=pooling,
            gem_p=gem_p,
        )

        self.head = ClassifierHead(
            in_dim=self.fusion.out_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
            head_type=head_type,
        )

    # ------------------------------------------------------------------
    # 前向
    # ------------------------------------------------------------------
    def extract_pooled(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """返回融合后的特征向量 (用于 KNN 检索)."""
        layer_feats = self.encoder(pixel_values)
        if self.use_vpt:
            layer_feats = self.vpt(layer_feats)
        return self.fusion(layer_feats)

    def forward(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向, 返回 logits + 池化特征 (后者用于检索/对比)."""
        layer_feats = self.encoder(pixel_values)
        if self.use_vpt:
            layer_feats = self.vpt(layer_feats)
        pooled = self.fusion(layer_feats)
        logits = self.head(pooled)
        return {"logits": logits, "features": pooled}

    # ------------------------------------------------------------------
    # 参数分组 (用于差异化学习率)
    # ------------------------------------------------------------------
    def get_param_groups(
        self,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> List[Dict]:
        """把可训练参数拆成两组, 返回给 torch.optim 用.

        Returns:
            [
              {"params": [...backbone 解冻参数...], "lr": backbone_lr, "name": "backbone"},
              {"params": [...VPT+GeM+MLP 参数...],  "lr": head_lr,     "name": "head"},
            ]
        """
        backbone_params = self.encoder.trainable_parameters_iter()
        # 收集 backbone 参数 id, 用于排除
        backbone_ids = {id(p) for p in backbone_params}

        head_params = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in backbone_ids:
                continue
            head_params.append(p)

        groups = []
        if backbone_params:
            groups.append({
                "params": backbone_params,
                "lr": backbone_lr,
                "weight_decay": weight_decay,
                "name": "backbone",
            })
        if head_params:
            groups.append({
                "params": head_params,
                "lr": head_lr,
                "weight_decay": weight_decay,
                "name": "head",
            })
        return groups

    # ------------------------------------------------------------------
    # 调试工具
    # ------------------------------------------------------------------
    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_summary(self) -> Dict[str, int]:
        """按模块统计可训练参数量, 调试用."""
        summary = {
            "encoder_trainable": sum(
                p.numel() for p in self.encoder.parameters() if p.requires_grad
            ),
            "vpt": sum(p.numel() for p in self.vpt.parameters()) if self.use_vpt else 0,
            "fusion": sum(p.numel() for p in self.fusion.parameters()),
            "head": sum(p.numel() for p in self.head.parameters()),
        }
        summary["total_trainable"] = self.trainable_parameters()
        summary["total"] = self.total_parameters()
        return summary
