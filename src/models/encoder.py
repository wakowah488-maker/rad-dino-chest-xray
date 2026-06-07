"""RAD-DINO encoder wrapper.

Supports two modes:
  1. Fully frozen (unfreeze_last_n=0): only VPT/GeM/MLP are trained.
  2. Partial fine-tune (unfreeze_last_n=N): unfreeze last N transformer
     blocks plus final LayerNorm. Default N=2 for this project.
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
from transformers import AutoModel


class RadDinoEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "microsoft/rad-dino",
        feature_layers: Optional[List[int]] = None,
        freeze: bool = True,
        unfreeze_last_n: int = 0,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.feature_layers = sorted(feature_layers or [12])
        self.unfreeze_last_n = int(unfreeze_last_n)

        self.backbone = AutoModel.from_pretrained(model_name)
        self.backbone.config.output_hidden_states = True

        self.embed_dim: int = self.backbone.config.hidden_size
        self.num_layers: int = self.backbone.config.num_hidden_layers

        for l in self.feature_layers:
            assert 1 <= l <= self.num_layers, (
                f"feature_layers must be in [1, {self.num_layers}], got {l}"
            )
        assert 0 <= self.unfreeze_last_n <= self.num_layers

        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

        if self.unfreeze_last_n > 0:
            self._unfreeze_last_blocks(self.unfreeze_last_n)

        if gradient_checkpointing and self.unfreeze_last_n > 0:
            try:
                self.backbone.gradient_checkpointing_enable()
            except Exception:
                pass

    def _unfreeze_last_blocks(self, n: int) -> None:
        encoder = self.backbone.encoder
        layers = encoder.layer
        start = self.num_layers - n
        for i in range(start, self.num_layers):
            for p in layers[i].parameters():
                p.requires_grad = True
        if hasattr(self.backbone, "layernorm"):
            for p in self.backbone.layernorm.parameters():
                p.requires_grad = True

    def trainable_param_names(self):
        return [n for n, p in self.backbone.named_parameters() if p.requires_grad]

    def trainable_parameters_iter(self):
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def train(self, mode: bool = True):
        super().train(mode)
        if self.unfreeze_last_n == 0:
            self.backbone.eval()
        else:
            self.backbone.eval()
            if mode:
                layers = self.backbone.encoder.layer
                start = self.num_layers - self.unfreeze_last_n
                for i in range(start, self.num_layers):
                    layers[i].train()
                if hasattr(self.backbone, "layernorm"):
                    self.backbone.layernorm.train()
        return self

    @torch.no_grad()
    def _extract_features_nograd(
        self, pixel_values: torch.Tensor
    ) -> List[torch.Tensor]:
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        return [hidden_states[l] for l in self.feature_layers]

    def forward(self, pixel_values: torch.Tensor) -> List[torch.Tensor]:
        if self.unfreeze_last_n == 0 and not any(
            p.requires_grad for p in self.backbone.parameters()
        ):
            return self._extract_features_nograd(pixel_values)
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        return [hidden_states[l] for l in self.feature_layers]

    @torch.no_grad()
    def extract_features(self, pixel_values: torch.Tensor) -> List[torch.Tensor]:
        return self._extract_features_nograd(pixel_values)
