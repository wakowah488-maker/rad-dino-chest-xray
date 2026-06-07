"""创新 ②a : ViT 适配版 Grad-CAM.

CNN 的 Grad-CAM 在 conv feature map 上做加权; ViT 没有 spatial conv,
需要把 patch tokens reshape 回 2D 网格 (H_p x W_p), 然后做与 CNN 相同
的梯度加权.

实现选择:
  - 钩子目标 = self.encoder.backbone.encoder.layer[-1]  (最后一层)
  - 输出: [B, 1+H_p*W_p, D]
  - reshape 去掉 CLS, 重塑为 [B, H_p, W_p, D]
  - 与 CNN Grad-CAM 一致: weights = grad.mean(spatial dim);  cam = ReLU(sum(weights * feat))

依赖: 优先使用 `pytorch-grad-cam` 库内置的 ViT reshape;
若未安装则用本文件的简版实现.
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _vit_reshape_transform(tensor: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """[B, 1+H*W, D] -> [B, D, H, W] (去掉 CLS, 重塑为 CNN 风格)."""
    if tensor.dim() == 3 and tensor.size(1) == height * width + 1:
        tensor = tensor[:, 1:, :]
    elif tensor.dim() == 3 and tensor.size(1) == height * width:
        pass
    else:
        # 兜底: 跳过第 0 个 token (CLS)
        n_tokens = tensor.size(1) - 1
        h = int(math.sqrt(n_tokens))
        height, width = h, h
        tensor = tensor[:, 1:1 + h * h, :]
    B, N, D = tensor.shape
    return tensor.reshape(B, height, width, D).permute(0, 3, 1, 2).contiguous()


class ViTGradCAM:
    """对包装好的 ChestXrayClassifier 跑 Grad-CAM.

    用法:
        cam = ViTGradCAM(model)
        heatmap = cam(pixel_values, target_class=4)   # 4=Mass
        cam.remove_hooks()
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
        image_size: int = 224,
        patch_size: int = 14,   # RAD-DINO patch_size
    ) -> None:
        self.model = model
        self.image_size = image_size
        self.patch_size = patch_size
        self.h_p = image_size // patch_size
        self.w_p = image_size // patch_size

        # 自动定位目标层: ChestXrayClassifier.encoder.backbone 的最后 transformer block
        if target_layer is None:
            backbone = self.model.encoder.backbone
            # HuggingFace DINOv2 结构: backbone.encoder.layer[-1]
            try:
                target_layer = backbone.encoder.layer[-1]
            except AttributeError:
                try:
                    target_layer = backbone.layers[-1]
                except AttributeError:
                    raise RuntimeError(
                        "无法自动定位 ViT 最后一层, 请显式传 target_layer"
                    )
        self.target_layer = target_layer

        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles: List = []

        self._register_hooks()

    def _register_hooks(self) -> None:
        def fwd_hook(module, inp, out):
            # out 可能是 tuple
            t = out[0] if isinstance(out, tuple) else out
            self._activations = t

        def bwd_hook(module, grad_in, grad_out):
            t = grad_out[0] if isinstance(grad_out, tuple) else grad_out
            self._gradients = t

        self._handles.append(self.target_layer.register_forward_hook(fwd_hook))
        # full_backward_hook 在 PyTorch 1.8+ 推荐
        self._handles.append(self.target_layer.register_full_backward_hook(bwd_hook))

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __call__(
        self,
        pixel_values: torch.Tensor,
        target_class: int,
    ) -> np.ndarray:
        """计算指定类别的热力图.

        Args:
            pixel_values: [1, 3, H, W]  (本实现只支持 batch=1)
            target_class: 类别索引 [0, 13]
        Returns:
            heatmap: [H, W]  归一化到 [0, 1]
        """
        # 临时启用编码器梯度
        was_frozen = not any(p.requires_grad for p in self.model.encoder.backbone.parameters())
        if was_frozen:
            for p in self.model.encoder.backbone.parameters():
                p.requires_grad = True

        self.model.eval()
        self.model.zero_grad()

        out = self.model(pixel_values)
        logits = out["logits"]
        score = logits[0, target_class]
        score.backward(retain_graph=False)

        assert self._activations is not None and self._gradients is not None, (
            "钩子未触发, 检查 target_layer 是否正确"
        )

        # reshape 回 spatial
        acts = _vit_reshape_transform(self._activations, self.h_p, self.w_p)  # [1, D, H_p, W_p]
        grads = _vit_reshape_transform(self._gradients, self.h_p, self.w_p)

        # GAP 梯度作为通道权重
        weights = grads.mean(dim=(2, 3), keepdim=True)              # [1, D, 1, 1]
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))     # [1, 1, H_p, W_p]
        cam = F.interpolate(
            cam, size=(self.image_size, self.image_size),
            mode="bilinear", align_corners=False,
        )
        cam = cam[0, 0].detach().cpu().numpy()

        # 归一化
        cam -= cam.min()
        denom = cam.max() + 1e-8
        cam /= denom

        # 恢复冻结状态
        if was_frozen:
            for p in self.model.encoder.backbone.parameters():
                p.requires_grad = False
            self.model.encoder.backbone.eval()

        return cam


def overlay_heatmap(image_pil, heatmap: np.ndarray, alpha: float = 0.45) -> "PIL.Image.Image":
    """把 heatmap 叠加到原图上, 返回 PIL Image."""
    import matplotlib.cm as cm
    from PIL import Image as PILImage

    if heatmap.shape != (image_pil.size[1], image_pil.size[0]):
        # heatmap 大小可能与 PIL 图不一致, 用 numpy resize
        import cv2  # type: ignore
        heatmap = cv2.resize(heatmap, image_pil.size)

    cmap = cm.get_cmap("jet")
    colored = (cmap(heatmap)[:, :, :3] * 255).astype(np.uint8)
    overlay = PILImage.fromarray(colored)

    img = image_pil.convert("RGB")
    blended = PILImage.blend(img, overlay, alpha=alpha)
    return blended
