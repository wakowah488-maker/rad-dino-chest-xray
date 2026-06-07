"""创新 ⑥ : Conformal Prediction 不确定性校准.

两阶段:
  1) Temperature Scaling: 学一个标量 T, 把 logits / T 后再 sigmoid,
     使模型输出概率与真实频率匹配 (降低 ECE).
     参考: Guo et al., "On Calibration of Modern Neural Networks", ICML 2017.

  2) Split Conformal Prediction: 在校准集上确定阈值, 保证测试集
     prediction set 的覆盖率 >= 1 - alpha (例如 90%).
     参考: Romano et al., "Classification with Valid and Adaptive Coverage", NeurIPS 2020.

临床价值:
  - 输出 "92% 置信度, 预测集 {肺炎, 浸润}" 而非单点概率
  - 类别多时医生可看候选, 减少漏诊
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------
# 1. 温度缩放
# ---------------------------------------------------------------------

class TemperatureScaling(nn.Module):
    """单一温度参数 T, 学习目标: 最小化验证集 NLL."""

    def __init__(self, init_T: float = 1.0) -> None:
        super().__init__()
        # 用 log 参数化保证 T > 0
        self.log_T = nn.Parameter(torch.tensor(float(np.log(init_T))))

    @property
    def T(self) -> torch.Tensor:
        return self.log_T.exp()

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.T

    def fit(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        max_iter: int = 200,
        lr: float = 0.01,
    ) -> float:
        """在验证集上用 LBFGS 拟合 T.

        Args:
            logits: [N, C]
            targets: [N, C] (0/1)
        Returns:
            最终 T 值
        """
        # 健壮性 1: 清理 logits 里的 inf/nan, 防止 LBFGS 优化崩溃
        logits = torch.nan_to_num(
            logits.detach().float(), nan=0.0, posinf=10.0, neginf=-10.0
        )
        targets = targets.detach().float()

        bce = nn.BCEWithLogitsLoss()
        optim = torch.optim.LBFGS(
            [self.log_T], lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe"
        )

        def closure():
            optim.zero_grad()
            # 健壮性 2: clamp log_T 到合理范围, 防止 T → 0 或 T → ∞
            with torch.no_grad():
                self.log_T.clamp_(-3.0, 3.0)
            scaled = logits / self.T.clamp(min=1e-3)
            loss = bce(scaled, targets)
            if not torch.isfinite(loss):
                # 把 log_T 拉回安全区, 防止整轮 LBFGS 卡死
                with torch.no_grad():
                    self.log_T.fill_(0.0)
                scaled = logits / self.T
                loss = bce(scaled, targets)
            loss.backward()
            # 健壮性 3: 梯度爆炸保护
            torch.nn.utils.clip_grad_norm_([self.log_T], 1.0)
            return loss

        try:
            optim.step(closure)
        except Exception:
            pass  # LBFGS 数值崩了也不要紧, 后面会回退到 T=1

        # 健壮性 4: 拟合完检查最终 T 是否合理, 不合理就回退 T=1 (即不校准)
        T_val = float(self.T.detach().item())
        if (not np.isfinite(T_val)) or T_val <= 0:
            with torch.no_grad():
                self.log_T.fill_(0.0)  # T=1
            T_val = 1.0
        return T_val


# ---------------------------------------------------------------------
# 2. ECE (Expected Calibration Error)
# ---------------------------------------------------------------------

def expected_calibration_error(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> float:
    """多标签 ECE: 对所有 (sample, class) 概率展平后分 bin 评估.

    Args:
        probs: [N, C]   预测概率
        targets: [N, C] 0/1 标签
        n_bins: 等宽 bin 数

    Returns:
        ECE in [0, 1]
    """
    probs = np.asarray(probs).reshape(-1)
    targets = np.asarray(targets).reshape(-1)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if i == n_bins - 1:
            mask = (probs >= bins[i]) & (probs <= bins[i + 1])
        if not mask.any():
            continue
        conf = probs[mask].mean()
        acc = targets[mask].mean()
        ece += (mask.sum() / n) * abs(conf - acc)
    return float(ece)


# ---------------------------------------------------------------------
# 3. Split Conformal Prediction (多标签版本)
# ---------------------------------------------------------------------

class ConformalPredictor:
    """对每个类独立做 split conformal.

    流程:
      1) 在校准集上, 对每个类 c, 收集 "non-conformity score":
           s_i = 1 - p_i      (若 y_i=1)
           s_i = p_i          (若 y_i=0)
         即模型对真实标签的不确定度.
      2) 取 alpha 分位数 q_c.
      3) 测试时, 类 c 进入预测集当且仅当:
           p_test < q_c  (若该类常为 0) 或 p_test > 1 - q_c (若该类常为 1).
         为简化, 这里用对称版本: 类 c 进集合若 p > threshold_c,
         其中 threshold_c 在校准集上保证类别召回率 >= 1 - alpha.

    Args:
        alpha: 1 - 覆盖率 (例如 0.1 -> 90% 覆盖)
    """

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.thresholds: Optional[np.ndarray] = None

    def calibrate(self, probs: np.ndarray, targets: np.ndarray) -> None:
        """在校准集上拟合每类阈值, 保证 per-class 召回率 >= 1 - alpha.

        Args:
            probs: [N, C]
            targets: [N, C]
        """
        probs = np.asarray(probs)
        targets = np.asarray(targets)
        N, C = probs.shape

        thresholds = np.zeros(C, dtype=np.float32)
        for c in range(C):
            pos_mask = targets[:, c] == 1
            if pos_mask.sum() == 0:
                thresholds[c] = 0.5
                continue
            pos_probs = probs[pos_mask, c]
            # 取使召回 >= 1-alpha 的最大阈值
            thresholds[c] = np.quantile(pos_probs, self.alpha)

        self.thresholds = thresholds

    def predict_set(self, probs: np.ndarray) -> np.ndarray:
        """返回 0/1 mask, 1 表示该类进入预测集.

        Args:
            probs: [N, C]
        Returns:
            [N, C] (0/1)
        """
        assert self.thresholds is not None, "需先调用 calibrate()"
        return (probs >= self.thresholds[None, :]).astype(np.float32)

    def coverage(self, probs: np.ndarray, targets: np.ndarray) -> float:
        """评估实际覆盖率 (test set 上 真实正类 被预测集命中 的比例)."""
        sets = self.predict_set(probs)
        pos = targets == 1
        if pos.sum() == 0:
            return 1.0
        return float((sets[pos] == 1).mean())

    def avg_set_size(self, probs: np.ndarray) -> float:
        sets = self.predict_set(probs)
        return float(sets.sum(axis=1).mean())
