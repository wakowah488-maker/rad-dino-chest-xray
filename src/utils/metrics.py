"""多标签分类评估指标."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)


def per_class_auroc(probs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """每类 AUROC, 跳过没有正样本的类 (返回 NaN)."""
    n_classes = probs.shape[1]
    out = np.full(n_classes, np.nan, dtype=np.float32)
    for c in range(n_classes):
        if targets[:, c].sum() > 0 and targets[:, c].sum() < len(targets):
            out[c] = roc_auc_score(targets[:, c], probs[:, c])
    return out


def macro_auroc(probs: np.ndarray, targets: np.ndarray) -> float:
    arr = per_class_auroc(probs, targets)
    return float(np.nanmean(arr))


def compute_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
    class_names: List[str] | None = None,
) -> Dict:
    """返回完整指标字典."""
    preds = (probs >= threshold).astype(np.int32)
    per_cls_auc = per_class_auroc(probs, targets)

    metrics = {
        "macro_auroc": float(np.nanmean(per_cls_auc)),
        "macro_ap": float(np.nanmean([
            average_precision_score(targets[:, c], probs[:, c])
            if targets[:, c].sum() > 0 else np.nan
            for c in range(targets.shape[1])
        ])),
        "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(targets, preds, average="micro", zero_division=0)),
        "per_class_auroc": per_cls_auc.tolist(),
    }
    if class_names is not None:
        metrics["per_class_auroc_named"] = {
            class_names[c]: float(per_cls_auc[c]) for c in range(len(class_names))
        }
    return metrics
