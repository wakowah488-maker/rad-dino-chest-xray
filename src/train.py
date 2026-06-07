"""主训练脚本.

策略:
  - 默认在线模式: 每个 batch 都过 RAD-DINO 前向. 解冻最后 2 层时也走此模式.
  - 离线模式 (--use_features): 读已抽取的特征, 只训分类头. VPT 和 backbone 微调失效.

差异化学习率:
  - backbone 解冻层用 backbone_lr (默认 1e-5)
  - VPT + GeM + MLP 用 head_lr (默认 1e-3)

用法 (任一种均可, 必须在 代码/ 目录下执行):
    python src/train.py --config configs/default.yaml          # 直接跑脚本 (推荐, 含 PyCharm Run)
    python -m src.train --config configs/default.yaml          # 以模块方式跑 (等价)
    python src/train.py --config configs/default.yaml --use_features   # 快速验证
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict

# ---------------------------------------------------------------------
# 屏蔽无害的 deprecation 警告 (sklearn 的 pkg_resources, torch.cuda.amp 等)
#   - 主进程: warnings.filterwarnings
#   - DataLoader 子进程: PYTHONWARNINGS 环境变量
# ---------------------------------------------------------------------
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore")

# ---------------------------------------------------------------------
# 导入路径 + 工作目录引导
#   兼容三种运行方式:
#     1. python -m src.train --config configs/default.yaml   (从 代码/ 目录)
#     2. python src/train.py                                  (从 代码/ 目录)
#     3. PyCharm 直接 Run                                     (工作目录默认是 src/, 需修正)
#   - 把 代码/ 加入 sys.path, 让 from src.xxx import 能解析
#   - chdir 到 代码/, 让 yaml 里的相对路径 "../datas" 正确解析
# ---------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
os.chdir(_PROJECT_ROOT)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.calibration.conformal import (
    ConformalPredictor,
    TemperatureScaling,
    expected_calibration_error,
)
from src.data.dataset import (
    FeatureDataset,
    METRIC_NAMES_CN,
    NIH_CLASSES,
    NIH_CLASSES_CN,
    NIHChestXrayDataset,
)
from src.data.transforms import build_transforms
from src.models.full_model import ChestXrayClassifier
from src.models.losses import build_loss
from src.models.mlp_head import ClassifierHead
from src.utils.config import load_yaml
from src.utils.logger import get_logger
from src.utils.metrics import compute_metrics
from src.utils.seed import set_seed

log = get_logger("train")


# ---------------------------------------------------------------------
# 一轮训练 / 验证
# ---------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optim: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: str,
    scaler,  # torch.cuda.amp.GradScaler | None
    grad_clip: float,
    log_interval: int,
    epoch: int,
    use_features: bool,
    accum_steps: int = 1,
) -> float:
    model.train()
    losses = []
    optim.zero_grad(set_to_none=True)
    n_batches = len(loader)

    for step, batch in enumerate(loader):
        if use_features:
            feats, lbls = batch
            feats = feats.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
        else:
            imgs, lbls = batch
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=scaler is not None):
            if use_features:
                logits = model(feats)
            else:
                logits = model(imgs)["logits"]
            loss = loss_fn(logits, lbls)
            loss = loss / accum_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # 梯度累积: 每 accum_steps 步真正更新一次
        if (step + 1) % accum_steps == 0:
            if scaler is not None:
                if grad_clip:
                    scaler.unscale_(optim)
                    nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], grad_clip
                    )
                scaler.step(optim)
                scaler.update()
            else:
                if grad_clip:
                    nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], grad_clip
                    )
                optim.step()
            optim.zero_grad(set_to_none=True)

        losses.append(float(loss.item()) * accum_steps)

    return float(np.mean(losses))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    use_features: bool,
) -> Dict[str, Any]:
    model.eval()
    all_logits, all_lbls = [], []
    for batch in loader:
        if use_features:
            feats, lbls = batch
            feats = feats.to(device, non_blocking=True)
            logits = model(feats)
        else:
            imgs, lbls = batch
            imgs = imgs.to(device, non_blocking=True)
            logits = model(imgs)["logits"]
        all_logits.append(logits.cpu().numpy())
        all_lbls.append(lbls.numpy())
    logits = np.concatenate(all_logits, axis=0)
    lbls = np.concatenate(all_lbls, axis=0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    return {
        "logits": logits,
        "probs": probs,
        "labels": lbls,
        "metrics": compute_metrics(probs, lbls, threshold=0.5, class_names=NIH_CLASSES),
    }


# ---------------------------------------------------------------------
# 训练曲线绘图
# ---------------------------------------------------------------------

def plot_history(history, out_dir: Path):
    """画 train_loss 和 val_macro_auroc 双子图."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib 未安装, 跳过画图")
        return

    epochs = [h["epoch"] for h in history]
    losses = [h["train_loss"] for h in history]
    aucs = [h.get("macro_auroc", 0) for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, losses, "b-o")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train Loss")
    axes[0].set_title("Training Loss")
    axes[0].grid(True)

    axes[1].plot(epochs, aucs, "r-o")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Macro-AUROC")
    axes[1].set_title("Validation Macro-AUROC")
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig(out_dir / "training_curve.png", dpi=120)
    plt.close(fig)
    log.info(f"训练曲线已保存: {out_dir / 'training_curve.png'}")


# ---------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------

def build_model_from_cfg(cfg: Dict, use_features: bool, feature_dim: int | None = None) -> nn.Module:
    model_cfg = cfg["model"]
    if use_features:
        # 离线模式: 只需要 head
        assert feature_dim is not None
        head = ClassifierHead(
            in_dim=feature_dim,
            num_classes=model_cfg["head"]["num_classes"],
            hidden_dim=model_cfg["head"]["hidden_dim"],
            dropout=model_cfg["head"]["dropout"],
            head_type=model_cfg["head"]["type"],
        )
        return head
    # 在线模式: 完整模型
    enc_cfg = model_cfg["encoder"]
    return ChestXrayClassifier(
        encoder_name=enc_cfg["name"],
        feature_layers=enc_cfg["feature_layers"],
        pooling=enc_cfg["pooling"],
        gem_p=enc_cfg.get("gem_p", 3.0),
        use_vpt=model_cfg["vpt"]["enabled"],
        num_prompts=model_cfg["vpt"]["num_prompts"],
        head_type=model_cfg["head"]["type"],
        hidden_dim=model_cfg["head"]["hidden_dim"],
        dropout=model_cfg["head"]["dropout"],
        num_classes=model_cfg["head"]["num_classes"],
        freeze_encoder=enc_cfg["freeze"],
        unfreeze_last_n=enc_cfg.get("unfreeze_last_n", 0),
        gradient_checkpointing=enc_cfg.get("gradient_checkpointing", False),
    )


def build_dataloaders(cfg: Dict, use_features: bool):
    data_cfg = cfg["data"]
    if use_features:
        from src.data.dataset import FeatureDataset
        feats_dir = Path(data_cfg["features_dir"])
        train_ds = FeatureDataset(feats_dir / "train_features.npy", feats_dir / "train_labels.npy")
        val_ds = FeatureDataset(feats_dir / "val_features.npy", feats_dir / "val_labels.npy")
        test_ds = FeatureDataset(feats_dir / "test_features.npy", feats_dir / "test_labels.npy")
    else:
        tf_train = build_transforms(data_cfg["image_size"], train=True)
        tf_eval = build_transforms(data_cfg["image_size"], train=False)
        labels_csv = Path(data_cfg["data_root"]) / "Data_Entry_2017_v2020.csv"
        train_ds = NIHChestXrayDataset(
            data_cfg["image_dir"], labels_csv,
            Path(data_cfg["splits_dir"]) / "train.txt", transform=tf_train,
        )
        val_ds = NIHChestXrayDataset(
            data_cfg["image_dir"], labels_csv,
            Path(data_cfg["splits_dir"]) / "val.txt", transform=tf_eval,
        )
        test_ds = NIHChestXrayDataset(
            data_cfg["image_dir"], labels_csv,
            Path(data_cfg["splits_dir"]) / "test.txt", transform=tf_eval,
        )

    batch = cfg["training"]["batch_size"]
    nw = data_cfg["num_workers"]
    pm = data_cfg["pin_memory"]
    return (
        DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=nw, pin_memory=pm, drop_last=True),
        DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=nw, pin_memory=pm),
        DataLoader(test_ds, batch_size=batch, shuffle=False, num_workers=nw, pin_memory=pm),
    )


def build_optimizer(model: nn.Module, cfg: Dict, use_features: bool):
    """根据是否完整模型, 决定单组 lr 还是差异化 lr."""
    train_cfg = cfg["training"]
    optim_cls = torch.optim.AdamW if train_cfg["optimizer"] == "adamw" else torch.optim.Adam

    if use_features or not isinstance(model, ChestXrayClassifier):
        # 离线模式 / 单 head 模型: 单组学习率
        return optim_cls(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=train_cfg.get("head_lr", train_cfg["lr"]),
            weight_decay=train_cfg["weight_decay"],
        )

    # 完整模型: 差异化学习率
    backbone_lr = train_cfg.get("backbone_lr", 1e-5)
    head_lr = train_cfg.get("head_lr", train_cfg.get("lr", 1e-3))
    weight_decay = train_cfg.get("weight_decay", 1e-4)

    param_groups = model.get_param_groups(
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        weight_decay=weight_decay,
    )
    for g in param_groups:
        log.info(
            f"  优化器组 [{g['name']}]: lr={g['lr']:.1e}, "
            f"params={sum(p.numel() for p in g['params']):,}"
        )
    return optim_cls(param_groups)


def main():
    # 默认 config 路径 (相对项目目录, 直接 Run 也能找到)
    _default_config = (Path(__file__).resolve().parent.parent / "configs" / "default.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(_default_config),
                    help=f"配置文件 (默认 {_default_config})")
    ap.add_argument("--use_features", action="store_true", help="读离线特征, 快但 VPT/backbone 微调失效")
    ap.add_argument("--output_subdir", default=None, help="覆盖 config 中 experiment.name")
    args = ap.parse_args()
    print(f"使用配置: {args.config}")

    cfg = load_yaml(args.config)
    set_seed(cfg["experiment"]["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = args.output_subdir or cfg["experiment"]["name"]
    out_dir = Path(cfg["experiment"]["output_dir"]) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"输出目录: {out_dir} | Device: {device}")

    # ---------- 数据 ----------
    train_loader, val_loader, test_loader = build_dataloaders(cfg, args.use_features)
    log.info(
        f"训练 {len(train_loader.dataset)} | 验证 {len(val_loader.dataset)} | 测试 {len(test_loader.dataset)}"
    )

    # ---------- 模型 ----------
    feature_dim = None
    if args.use_features:
        feature_dim = train_loader.dataset.features.shape[1]
        log.info(f"使用离线特征, 维度 {feature_dim}, VPT/backbone 微调失效")
    model = build_model_from_cfg(cfg, args.use_features, feature_dim).to(device)

    # 打印参数统计
    if hasattr(model, "param_summary"):
        s = model.param_summary()
        log.info("参数统计:")
        log.info(f"  encoder 可训 (RAD-DINO 解冻层): {s['encoder_trainable']:,}")
        log.info(f"  VPT: {s['vpt']:,}")
        log.info(f"  fusion (GeM): {s['fusion']:,}")
        log.info(f"  head (MLP): {s['head']:,}")
        log.info(f"  ----- 合计可训练: {s['total_trainable']:,} / 总参数 {s['total']:,}")
    else:
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log.info(f"可训练参数 {trainable:,} / 总 {total:,}")

    # ---------- 损失 / 优化 ----------
    loss_fn = build_loss(
        cfg["loss"]["name"],
        gamma_pos=cfg["loss"].get("gamma_pos", 0.0),
        gamma_neg=cfg["loss"].get("gamma_neg", 4.0),
        clip=cfg["loss"].get("clip", 0.05),
    )

    optim = build_optimizer(model, cfg, args.use_features)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=cfg["training"]["epochs"]
    )
    scaler = torch.cuda.amp.GradScaler() if (cfg["training"]["amp"] and device == "cuda") else None

    # ---------- 训练循环 + 早停 ----------
    best_score = -1.0
    best_path = out_dir / "best.pt"
    history = []
    patience = int(cfg["training"].get("early_stop_patience", 5))
    no_improve = 0
    accum_steps = int(cfg["training"].get("accum_steps", 1))

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        train_loss = train_one_epoch(
            model, train_loader, optim, loss_fn, device, scaler,
            cfg["training"]["grad_clip"], cfg["experiment"]["log_interval"],
            epoch, args.use_features, accum_steps=accum_steps,
        )
        scheduler.step()

        val_out = evaluate(model, val_loader, device, args.use_features)
        val_auc = val_out["metrics"]["macro_auroc"]
        log.info(f"[第 {epoch} 轮] 训练损失={train_loss:.4f}  验证集AUROC={val_auc:.4f}")
        history.append({"epoch": epoch, "train_loss": train_loss, **val_out["metrics"]})

        # 每轮都保存最新 history (防止中断丢数据)
        (out_dir / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False)
        )

        if val_auc > best_score:
            best_score = val_auc
            no_improve = 0
            torch.save({
                "model": model.state_dict(),
                "config": cfg,
                "epoch": epoch,
                "val_metrics": val_out["metrics"],
            }, best_path)
            log.info(f"  -> 保存最佳模型 (验证集AUROC={val_auc:.4f})")
        else:
            no_improve += 1
            log.info(f"  -> 未提升 ({no_improve}/{patience})")
            if no_improve >= patience:
                log.info(f"早停触发, 在 epoch {epoch} 停止训练")
                break

    # 画训练曲线
    plot_history(history, out_dir)

    # ---------- 校准 (Innovation 6) ----------
    cal_cfg = cfg.get("calibration", {})
    if cal_cfg.get("enabled", False):
        log.info("开始 Temperature Scaling 校准...")
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model"])

        val_out = evaluate(model, val_loader, device, args.use_features)
        temp = TemperatureScaling().to(device)
        temp.fit(
            torch.from_numpy(val_out["logits"]).to(device),
            torch.from_numpy(val_out["labels"]).to(device),
        )
        log.info(f"  -> 学到 T = {temp.T.item():.4f}")
        ckpt["temperature"] = temp.state_dict()

        if cal_cfg.get("conformal", {}).get("enabled", False):
            alpha = cal_cfg["conformal"]["alpha"]
            cp = ConformalPredictor(alpha=alpha)
            calib_probs = torch.sigmoid(torch.from_numpy(val_out["logits"]) / temp.T.detach().cpu()).numpy()
            cp.calibrate(calib_probs, val_out["labels"])
            ckpt["conformal_alpha"] = alpha
            ckpt["conformal_thresholds"] = cp.thresholds.tolist()
            log.info(f"  -> Conformal alpha={alpha}, thresholds 已存储")

        torch.save(ckpt, best_path)

    # ---------- 测试集评估 ----------
    log.info("最终测试集评估...")
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    test_out = evaluate(model, test_loader, device, args.use_features)
    test_metrics = test_out["metrics"]

    if "temperature" in ckpt:
        temp = TemperatureScaling().to(device)
        temp.load_state_dict(ckpt["temperature"])
        test_probs_cal = torch.sigmoid(
            torch.from_numpy(test_out["logits"]) / temp.T.detach().cpu()
        ).numpy()
        test_metrics["ece_before"] = expected_calibration_error(test_out["probs"], test_out["labels"])
        test_metrics["ece_after"] = expected_calibration_error(test_probs_cal, test_out["labels"])

    # -------- 中文版测试集结果输出 --------
    log.info("=" * 50)
    log.info("              测试集最终评估结果")
    log.info("=" * 50)
    for k, v in test_metrics.items():
        if isinstance(v, (list, dict)):
            continue
        name_cn = METRIC_NAMES_CN.get(k, k)
        log.info(f"  {name_cn:<14s}: {v:.4f}")

    # 14 类逐类 AUROC (中文)
    per_class = test_metrics.get("per_class_auroc")
    if per_class:
        log.info("-" * 50)
        log.info("              14 类逐类 AUROC")
        log.info("-" * 50)
        for cn, en, auc in zip(NIH_CLASSES_CN, NIH_CLASSES, per_class):
            log.info(f"  {cn:<8s} ({en:<18s}): {auc:.4f}")
    log.info("=" * 50)

    (out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False))
    (out_dir / "history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False))
    log.info(f"完成. 结果保存在 {out_dir}")


if __name__ == "__main__":
    main()
