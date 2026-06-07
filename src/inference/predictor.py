"""统一预测器: 基于 Fine-tuned RAD-DINO 模型, 输出完整 4-panel 诊断结果."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from PIL import Image

from ..calibration.conformal import ConformalPredictor, TemperatureScaling
from ..data.dataset import NIH_CLASSES, NIH_CLASSES_CN
from ..data.transforms import build_transforms
from ..explain.gradcam_vit import ViTGradCAM, overlay_heatmap
from ..explain.knn_retrieval import KNNRetriever
from ..models.full_model import ChestXrayClassifier


class Predictor:
    """端到端推理接口: 输入 PIL 图 -> 返回完整 4 panel 结果.

    Args:
        ckpt_path: 微调 checkpoint 路径 (必需)
        device: cuda | cpu
        image_size: 推理图像分辨率
        knn_index_dir: KNN 检索索引目录 (可选, 用于相似病例)
    """

    def __init__(
        self,
        ckpt_path: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        image_size: int = 224,
        knn_index_dir: Optional[str] = None,
    ) -> None:
        self.device = device
        self.image_size = image_size
        self.transform = build_transforms(image_size, train=False)
        self.active_mode = "finetuned"

        self.model: Optional[ChestXrayClassifier] = None
        self.temperature: Optional[TemperatureScaling] = None
        self.conformal: Optional[ConformalPredictor] = None
        self.gradcam: Optional[ViTGradCAM] = None
        self.retriever: Optional[KNNRetriever] = None

        # ---------- 加载主模型 ----------
        if not ckpt_path or not Path(ckpt_path).exists():
            raise FileNotFoundError(
                f"未找到 checkpoint: {ckpt_path}\n"
                f"请先运行 train.py 训练模型, best.pt 默认输出到 outputs/rad_dino_unfreeze2/"
            )
        self._load_finetuned(ckpt_path)

        # ---------- 加载 KNN (可选) ----------
        if knn_index_dir and Path(knn_index_dir).exists():
            self.retriever = KNNRetriever.load(knn_index_dir)

    def _load_finetuned(self, ckpt_path: str) -> None:
        ckpt = torch.load(ckpt_path, map_location=self.device)
        cfg = ckpt.get("config", {})
        model_cfg = cfg.get("model", {})

        self.model = ChestXrayClassifier(
            encoder_name=model_cfg.get("encoder", {}).get("name", "microsoft/rad-dino"),
            feature_layers=model_cfg.get("encoder", {}).get("feature_layers", [6, 9, 12]),
            pooling=model_cfg.get("encoder", {}).get("pooling", "gem"),
            gem_p=model_cfg.get("encoder", {}).get("gem_p", 3.0),
            use_vpt=model_cfg.get("vpt", {}).get("enabled", True),
            num_prompts=model_cfg.get("vpt", {}).get("num_prompts", 16),
            head_type=model_cfg.get("head", {}).get("type", "mlp"),
            hidden_dim=model_cfg.get("head", {}).get("hidden_dim", 512),
            dropout=model_cfg.get("head", {}).get("dropout", 0.2),
            num_classes=model_cfg.get("head", {}).get("num_classes", 14),
            freeze_encoder=True,
        ).to(self.device).eval()
        self.model.load_state_dict(ckpt["model"], strict=False)

        # 温度
        if "temperature" in ckpt:
            self.temperature = TemperatureScaling().to(self.device)
            self.temperature.load_state_dict(ckpt["temperature"])

        # Conformal 阈值
        if "conformal_thresholds" in ckpt:
            self.conformal = ConformalPredictor(alpha=ckpt.get("conformal_alpha", 0.1))
            self.conformal.thresholds = np.array(ckpt["conformal_thresholds"], dtype=np.float32)

        # Grad-CAM
        self.gradcam = ViTGradCAM(self.model, image_size=self.image_size)

    # ----------------------------------------------------------
    # 主推理接口
    # ----------------------------------------------------------

    def predict(self, image_pil: Image.Image, topk: int = 5) -> Dict[str, Any]:
        """完整推理: 概率 + 报告 + 热力图 + 预测集 + 检索.

        Returns dict:
            mode: 固定 "finetuned"
            probs: [14] numpy
            report: str (中文自然语言报告)
            heatmap_pil: PIL.Image (Grad-CAM 热力图)
            heatmap_class: str (中文最可能病种)
            conformal_set: List[str] (中文候选病种集合)
            confidence: float (90% 覆盖率保证)
            similar_cases: List[Tuple[path, score, label_vec]] | None
        """
        result: Dict[str, Any] = {"mode": "finetuned"}

        # ---------- 概率 ----------
        probs = self._predict_finetuned(image_pil)
        result["probs"] = probs

        # ---------- 自然语言报告 ----------
        result["report"] = self._make_report(probs)

        # ---------- Grad-CAM 热力图 ----------
        if self.gradcam is not None:
            top_class = int(np.argmax(probs))
            pixel = self.transform(image_pil.convert("RGB")).unsqueeze(0).to(self.device)
            heatmap = self.gradcam(pixel, target_class=top_class)
            result["heatmap_pil"] = overlay_heatmap(image_pil, heatmap)
            result["heatmap_class"] = NIH_CLASSES_CN[top_class]
            result["heatmap_class_en"] = NIH_CLASSES[top_class]
        else:
            result["heatmap_pil"] = None

        # ---------- Conformal 预测集 ----------
        if self.conformal is not None:
            sets = self.conformal.predict_set(probs[None, :])[0]
            result["conformal_set"] = [
                NIH_CLASSES_CN[i] for i, v in enumerate(sets) if v > 0.5
            ]
            result["confidence"] = float(1 - self.conformal.alpha)
        else:
            # 没有 conformal, 退回阈值 0.5
            result["conformal_set"] = [
                NIH_CLASSES_CN[i] for i, p in enumerate(probs) if p > 0.5
            ]
            result["confidence"] = float(probs.max())

        # ---------- 相似病例检索 ----------
        if self.retriever is not None and self.model is not None:
            with torch.no_grad():
                pixel = self.transform(image_pil.convert("RGB")).unsqueeze(0).to(self.device)
                feat = self.model.extract_pooled(pixel)[0].cpu().numpy()
            paths, scores, labels = self.retriever.query(feat, k=topk)
            result["similar_cases"] = list(zip(paths, scores, labels.tolist()))
        else:
            result["similar_cases"] = None

        return result

    def _predict_finetuned(self, image_pil: Image.Image) -> np.ndarray:
        assert self.model is not None
        with torch.no_grad():
            pixel = self.transform(image_pil.convert("RGB")).unsqueeze(0).to(self.device)
            logits = self.model(pixel)["logits"]
            if self.temperature is not None:
                logits = self.temperature(logits)
            probs = torch.sigmoid(logits)[0].cpu().numpy()
        return probs

    def _make_report(self, probs: np.ndarray, thr: float = 0.5) -> str:
        """模板法生成自然语言报告 (中文)."""
        positives = [(NIH_CLASSES_CN[i], float(p)) for i, p in enumerate(probs) if p > thr]
        if not positives:
            top_i = int(np.argmax(probs))
            return (
                "**本次检查未见明显异常征象** (No Finding). "
                f"最高可疑征象为 **{NIH_CLASSES_CN[top_i]}** (概率 {probs[top_i]:.0%}), "
                "建议结合临床。"
            )
        positives.sort(key=lambda x: -x[1])
        parts = [f"**{name}**(置信度 {p:.0%})" for name, p in positives]
        return "影像所见: " + "、".join(parts) + "。建议结合临床进一步评估。"
