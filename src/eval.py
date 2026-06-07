"""独立评估脚本.

用法 (任一种均可, 必须在 代码/ 目录下执行):
    python src/eval.py --config configs/default.yaml --ckpt outputs/rad_dino_unfreeze2/best.pt
    python -m src.eval --config configs/default.yaml --ckpt outputs/rad_dino_unfreeze2/best.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------
# 导入路径 + 工作目录引导
# ---------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
os.chdir(_PROJECT_ROOT)

import torch

from src.calibration.conformal import (
    ConformalPredictor,
    TemperatureScaling,
    expected_calibration_error,
)
from src.data.dataset import METRIC_NAMES_CN, NIH_CLASSES, NIH_CLASSES_CN
from src.train import build_dataloaders, evaluate
from src.models.full_model import ChestXrayClassifier
from src.models.mlp_head import ClassifierHead
from src.utils.config import load_yaml
from src.utils.logger import get_logger

log = get_logger("eval")


def main():
    _project_dir = Path(__file__).resolve().parent.parent
    _default_config = _project_dir / "configs" / "default.yaml"
    _default_ckpt = _project_dir / "outputs" / "rad_dino_unfreeze2" / "best.pt"
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(_default_config),
                    help=f"配置文件 (默认 {_default_config})")
    ap.add_argument("--ckpt", default=str(_default_ckpt),
                    help=f"模型权重 (默认 {_default_ckpt})")
    ap.add_argument("--use_features", action="store_true")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    args = ap.parse_args()
    print(f"config = {args.config}")
    print(f"ckpt   = {args.ckpt}")

    cfg = load_yaml(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader, test_loader = build_dataloaders(cfg, args.use_features)
    loader = test_loader if args.split == "test" else val_loader

    ckpt = torch.load(args.ckpt, map_location=device)

    # 复原模型
    if args.use_features:
        feat_dim = loader.dataset.features.shape[1]
        model = ClassifierHead(
            in_dim=feat_dim,
            num_classes=cfg["model"]["head"]["num_classes"],
            hidden_dim=cfg["model"]["head"]["hidden_dim"],
            dropout=cfg["model"]["head"]["dropout"],
            head_type=cfg["model"]["head"]["type"],
        )
    else:
        model = ChestXrayClassifier(
            encoder_name=cfg["model"]["encoder"]["name"],
            feature_layers=cfg["model"]["encoder"]["feature_layers"],
            pooling=cfg["model"]["encoder"]["pooling"],
            gem_p=cfg["model"]["encoder"].get("gem_p", 3.0),
            use_vpt=cfg["model"]["vpt"]["enabled"],
            num_prompts=cfg["model"]["vpt"]["num_prompts"],
            head_type=cfg["model"]["head"]["type"],
            hidden_dim=cfg["model"]["head"]["hidden_dim"],
            dropout=cfg["model"]["head"]["dropout"],
            num_classes=cfg["model"]["head"]["num_classes"],
        )
    model = model.to(device)
    model.load_state_dict(ckpt["model"], strict=False)

    out = evaluate(model, loader, device, args.use_features)
    metrics = out["metrics"]

    if "temperature" in ckpt:
        temp = TemperatureScaling().to(device)
        temp.load_state_dict(ckpt["temperature"])
        probs_cal = torch.sigmoid(
            torch.from_numpy(out["logits"]) / temp.T.detach().cpu()
        ).numpy()
        metrics["ece_before"] = expected_calibration_error(out["probs"], out["labels"])
        metrics["ece_after"] = expected_calibration_error(probs_cal, out["labels"])

        if "conformal_thresholds" in ckpt:
            cp = ConformalPredictor(alpha=ckpt.get("conformal_alpha", 0.1))
            cp.thresholds = torch.tensor(ckpt["conformal_thresholds"]).numpy()
            metrics["conformal_coverage"] = cp.coverage(probs_cal, out["labels"])
            metrics["conformal_avg_set_size"] = cp.avg_set_size(probs_cal)

    split_cn = "测试集" if args.split == "test" else "验证集"
    log.info("=" * 50)
    log.info(f"              {split_cn} 评估结果")
    log.info("=" * 50)
    for k, v in metrics.items():
        if isinstance(v, (int, float)):
            name_cn = METRIC_NAMES_CN.get(k, k)
            log.info(f"  {name_cn:<14s}: {v:.4f}")
    log.info("-" * 50)
    log.info("              14 类逐类 AUROC")
    log.info("-" * 50)
    for cn, en, auc in zip(NIH_CLASSES_CN, NIH_CLASSES, metrics["per_class_auroc"]):
        log.info(f"  {cn:<8s} ({en:<18s}): {auc:.4f}")
    log.info("=" * 50)

    out_dir = Path(args.ckpt).parent
    (out_dir / f"{args.split}_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
