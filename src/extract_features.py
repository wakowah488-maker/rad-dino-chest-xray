"""离线抽取 RAD-DINO 多层特征到 .npy.

冻结编码器, 单次前向, 后续训练直接读特征向量, 速度提升 50x+.

用法 (任一种均可, 必须在 代码/ 目录下执行):
    python src/extract_features.py --config configs/default.yaml --split train
    python -m src.extract_features --config configs/default.yaml --split train
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

# 屏蔽无害的 deprecation 警告
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore")

# ---------------------------------------------------------------------
# 导入路径 + 工作目录引导
# ---------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
os.chdir(_PROJECT_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import NIHChestXrayDataset
from src.data.transforms import build_transforms
from src.models.multi_layer_gem import MultiLayerGeMFusion
from src.models.encoder import RadDinoEncoder
from src.utils.config import load_yaml
from src.utils.logger import get_logger
from src.utils.seed import set_seed

log = get_logger()


def main():
    _default_config = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(_default_config),
                    help=f"配置文件 (默认 {_default_config})")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"],
                    help="抽哪一个 split 的特征 (默认 train, KNN 检索只需要 train)")
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()
    print(f"config = {args.config}")
    print(f"split  = {args.split}")

    cfg = load_yaml(args.config)
    set_seed(cfg["experiment"]["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Device: {device}")

    # Dataset
    data_cfg = cfg["data"]
    transform = build_transforms(data_cfg["image_size"], train=False)
    ds = NIHChestXrayDataset(
        image_dir=data_cfg["image_dir"],
        labels_csv=Path(data_cfg["data_root"]) / "Data_Entry_2017_v2020.csv",
        split_file=Path(data_cfg["splits_dir"]) / f"{args.split}.txt",
        transform=transform,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=data_cfg["num_workers"], pin_memory=True,
    )
    log.info(f"{args.split} 样本数: {len(ds)}")

    # Encoder
    enc_cfg = cfg["model"]["encoder"]
    encoder = RadDinoEncoder(
        model_name=enc_cfg["name"],
        feature_layers=enc_cfg["feature_layers"],
        freeze=True,
    ).to(device).eval()

    fusion = MultiLayerGeMFusion(
        num_layers=len(enc_cfg["feature_layers"]),
        embed_dim=encoder.embed_dim,
        pooling=enc_cfg["pooling"],
        gem_p=enc_cfg.get("gem_p", 3.0),
    ).to(device).eval()

    out_dir = Path(data_cfg["features_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_feats = []
    all_labels = []
    n_batches = len(loader)
    log.info(f"开始抽取特征, 共 {n_batches} 个 batch...")
    with torch.no_grad():
        for i, (imgs, lbls) in enumerate(loader):
            imgs = imgs.to(device, non_blocking=True)
            layer_feats = encoder(imgs)
            pooled = fusion(layer_feats)              # [B, num_layers*D]
            all_feats.append(pooled.cpu().numpy())
            all_labels.append(lbls.numpy())
            # 每 20% 打印一次进度
            if (i + 1) % max(1, n_batches // 5) == 0 or (i + 1) == n_batches:
                log.info(f"  进度 {i+1}/{n_batches} ({(i+1)*100//n_batches}%)")

    feats = np.concatenate(all_feats, axis=0).astype(np.float32)
    lbls = np.concatenate(all_labels, axis=0).astype(np.float32)
    np.save(out_dir / f"{args.split}_features.npy", feats)
    np.save(out_dir / f"{args.split}_labels.npy", lbls)
    # 同时保存图像路径列表 (KNN 用)
    image_ids = [str(Path(data_cfg["image_dir"]) / s) for s in ds.image_ids]
    (out_dir / f"{args.split}_paths.txt").write_text("\n".join(image_ids))

    log.info(f"特征 shape: {feats.shape}, 保存至 {out_dir}")


if __name__ == "__main__":
    main()
