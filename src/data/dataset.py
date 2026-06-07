"""NIH ChestX-ray14 数据集加载器

数据获取:
  https://nihcc.app.box.com/v/ChestXray-NIHCC
  - images_001~012.tar.gz   (图像, 共 ~42GB)
  - Data_Entry_2017_v2020.csv (标签元数据)
  - train_val_list.txt      (官方训练+验证集划分)
  - test_list.txt           (官方测试集划分)

兼容布局:
  1) 扁平: data/nih/images/00000001_000.png
  2) 分包: data/nih/images_001/images/*.png, images_002/images/*.png
  Dataset 会自动递归索引并过滤掉未下载的图像.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


# NIH ChestX-ray14 官方 14 类病理标签 (顺序固定, 全部代码统一)
NIH_CLASSES: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]

# 14 类病理的中文名 (顺序与 NIH_CLASSES 完全对应, 仅用于结果输出)
NIH_CLASSES_CN: List[str] = [
    "肺不张",
    "心脏肥大",
    "胸腔积液",
    "肺浸润",
    "肺肿块",
    "肺结节",
    "肺炎",
    "气胸",
    "肺实变",
    "肺水肿",
    "肺气肿",
    "肺纤维化",
    "胸膜增厚",
    "膈疝",
]

# 指标名中文映射 (用于训练/测试结果打印)
METRIC_NAMES_CN = {
    "macro_auroc":   "宏平均AUROC",
    "macro_f1":      "宏平均F1",
    "micro_auroc":   "微平均AUROC",
    "micro_f1":      "微平均F1",
    "ece":           "校准误差ECE",
    "ece_before":    "校准前ECE",
    "ece_after":     "校准后ECE",
    "loss":          "损失",
    "train_loss":    "训练损失",
    "val_macroAUC":  "验证集AUROC",
}

NUM_CLASSES = len(NIH_CLASSES)
_CLASS_TO_IDX = {c: i for i, c in enumerate(NIH_CLASSES)}


def _parse_findings(findings: str) -> np.ndarray:
    """把 'Cardiomegaly|Effusion' 转成 14 维 0/1 向量"""
    label = np.zeros(NUM_CLASSES, dtype=np.float32)
    if findings == "No Finding":
        return label
    for f in findings.split("|"):
        f = f.strip()
        if f in _CLASS_TO_IDX:
            label[_CLASS_TO_IDX[f]] = 1.0
    return label


def _build_image_index(image_dir: Path) -> Dict[str, Path]:
    """递归索引 image_dir 下所有 .png 文件, 返回 {文件名: 完整路径}.

    支持以下布局:
      - data/nih/images/00000001_000.png        (扁平)
      - data/nih/images_001/images/00000001_000.png  (按 tar 分包)
      - data/nih/images_001/00000001_000.png    (按 tar 分包但未额外嵌套)
    """
    index: Dict[str, Path] = {}
    if not image_dir.exists():
        return index
    for p in image_dir.rglob("*.png"):
        # 同名重复时保留第一个 (NIH 数据集文件名全局唯一, 不应冲突)
        if p.name not in index:
            index[p.name] = p
    return index


class NIHChestXrayDataset(Dataset):
    """NIH ChestX-ray14 多标签分类数据集.

    Args:
        image_dir: 图像根目录 (会递归索引, 自动兼容扁平与分包布局)
        labels_csv: Data_Entry_2017_v2020.csv 路径
        split_file: train/val/test 文件名列表 (每行一个 .png 文件名).
                    Dataset 会自动过滤掉本地未下载的图像.
        transform: torchvision transforms
        return_path: 是否额外返回图像路径 (推理/检索时用)
        verbose: 打印过滤前后样本数
    """

    def __init__(
        self,
        image_dir: str | Path,
        labels_csv: str | Path,
        split_file: Optional[str | Path] = None,
        transform: Optional[Callable] = None,
        return_path: bool = False,
        verbose: bool = True,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.return_path = return_path

        # 构建文件名 -> 路径 索引 (兼容多目录布局)
        self._path_index = _build_image_index(self.image_dir)

        df = pd.read_csv(labels_csv)
        # 兼容不同版本列名
        col_idx = "Image Index" if "Image Index" in df.columns else "image_index"
        col_lbl = "Finding Labels" if "Finding Labels" in df.columns else "finding_labels"

        n_total = len(df)
        if split_file is not None:
            with open(split_file) as f:
                allow = set(line.strip() for line in f if line.strip())
            df = df[df[col_idx].isin(allow)].reset_index(drop=True)
        n_in_split = len(df)

        # 关键: 过滤掉本地未下载的图像 (用户可能只下了部分 tar 包)
        df = df[df[col_idx].isin(self._path_index.keys())].reset_index(drop=True)
        n_available = len(df)

        if verbose:
            print(f"[Dataset] CSV 总样本 {n_total}, split 内 {n_in_split}, "
                  f"本地可用 {n_available} ({100*n_available/max(n_in_split,1):.1f}%)")
            if n_available == 0:
                print(f"[Dataset] 警告: image_dir={self.image_dir} 下未找到任何对应图像")

        self.image_ids: List[str] = df[col_idx].tolist()
        self.labels: np.ndarray = np.stack(
            [_parse_findings(s) for s in df[col_lbl].tolist()], axis=0
        ) if n_available else np.zeros((0, NUM_CLASSES), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        img_id = self.image_ids[idx]
        img_path = self._path_index[img_id]

        # NIH 图像是单通道灰度, 转 RGB (3 通道) 以匹配预训练 ViT
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        label = torch.from_numpy(self.labels[idx])

        if self.return_path:
            return img, label, str(img_path)
        return img, label

    def class_frequencies(self) -> np.ndarray:
        """每类正样本数 (用于长尾分析 / 加权损失)"""
        return self.labels.sum(axis=0)


class FeatureDataset(Dataset):
    """离线特征数据集 (跳过昂贵的 RAD-DINO 前向, 直接训练分类头).

    extract_features.py 把训练集所有图像的多层特征预先存成 .npy,
    训练时直接读特征向量, 速度提升 50x+.
    """

    def __init__(self, features_path: str | Path, labels_path: str | Path) -> None:
        self.features = np.load(features_path, mmap_mode="r")
        self.labels = np.load(labels_path)
        assert len(self.features) == len(self.labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = torch.from_numpy(np.asarray(self.features[idx])).float()
        label = torch.from_numpy(self.labels[idx]).float()
        return feat, label
