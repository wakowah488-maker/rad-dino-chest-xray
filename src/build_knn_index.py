"""为推理时的相似病例检索构建 FAISS 索引.

用 train 集的特征 + 路径 + 标签, 离线建好后供 Gradio 调用.

用法 (任一种均可, 必须在 代码/ 目录下执行):
    python src/build_knn_index.py \\
        --features ../datas/features/train_features.npy \\
        --paths    ../datas/features/train_paths.txt \\
        --labels   ../datas/features/train_labels.npy \\
        --out      outputs/knn_index
    python -m src.build_knn_index ...   # 等价
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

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

from src.explain.knn_retrieval import KNNRetriever
from src.utils.logger import get_logger

log = get_logger("knn")


def main():
    # 默认指向 extract_features.py 跑 train split 后会生成的位置
    _features_dir = _PROJECT_ROOT.parent / "datas" / "features"
    _default_features = _features_dir / "train_features.npy"
    _default_paths    = _features_dir / "train_paths.txt"
    _default_labels   = _features_dir / "train_labels.npy"
    _default_out      = _PROJECT_ROOT / "outputs" / "knn_index"

    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(_default_features),
                    help=f"特征 .npy (默认 {_default_features})")
    ap.add_argument("--paths", default=str(_default_paths),
                    help=f"图像路径列表 (默认 {_default_paths})")
    ap.add_argument("--labels", default=str(_default_labels),
                    help=f"标签 .npy (默认 {_default_labels})")
    ap.add_argument("--out", default=str(_default_out),
                    help=f"索引输出目录 (默认 {_default_out})")
    ap.add_argument("--metric", default="cosine", choices=["cosine", "l2"])
    args = ap.parse_args()
    print(f"features = {args.features}")
    print(f"out      = {args.out}")

    feats = np.load(args.features)
    labels = np.load(args.labels)
    with open(args.paths) as f:
        paths = [l.strip() for l in f if l.strip()]
    assert len(feats) == len(paths) == len(labels), "维度不匹配"
    log.info(f"加载 {len(feats)} 条样本, 特征维度 {feats.shape[1]}")

    retr = KNNRetriever(feature_dim=feats.shape[1], metric=args.metric)
    retr.build(feats, paths, labels)
    retr.save(args.out)
    log.info(f"索引已保存到 {args.out}")


if __name__ == "__main__":
    main()
