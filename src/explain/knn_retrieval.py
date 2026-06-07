"""创新 ②b : 特征空间 KNN 相似病例检索.

流程:
  1) 训练完后, 把训练集所有图像通过 model.extract_pooled() 抽特征.
  2) 建 FAISS 索引 (L2 或 Inner Product).
  3) 推理时, 把待诊图的特征向量去检索, 返回 top-K 最近的训练图路径.

临床价值:
  医生看到 "这张片子最像训练集中的这 5 张已知病例", 比黑盒概率更可信.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np

try:
    import faiss  # type: ignore
    _HAS_FAISS = True
except ImportError:
    _HAS_FAISS = False


class KNNRetriever:
    """基于 FAISS 的 KNN 检索器. 若 FAISS 未安装则退化为 sklearn 暴力搜索.

    Args:
        feature_dim: 特征向量维度
        metric: "cosine" | "l2"
        use_gpu: 是否用 faiss-gpu (需对应安装)
    """

    def __init__(
        self,
        feature_dim: int,
        metric: str = "cosine",
        use_gpu: bool = False,
    ) -> None:
        self.feature_dim = feature_dim
        self.metric = metric
        self.use_gpu = use_gpu

        self.image_paths: List[str] = []
        self.labels: np.ndarray = np.zeros((0, 14), dtype=np.float32)

        if _HAS_FAISS:
            if metric == "cosine":
                self.index = faiss.IndexFlatIP(feature_dim)
            else:
                self.index = faiss.IndexFlatL2(feature_dim)
            if use_gpu:
                self.index = faiss.index_cpu_to_all_gpus(self.index)
        else:
            self.index = None
            self._feats: np.ndarray = np.zeros((0, feature_dim), dtype=np.float32)

    @staticmethod
    def _l2_normalize(x: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8
        return x / norm

    def build(
        self,
        features: np.ndarray,
        image_paths: List[str],
        labels: np.ndarray,
    ) -> None:
        """从特征矩阵构建索引.

        Args:
            features: [N, D]
            image_paths: 长度 N
            labels: [N, 14]
        """
        features = features.astype(np.float32)
        if self.metric == "cosine":
            features = self._l2_normalize(features)

        if _HAS_FAISS:
            self.index.add(features)
        else:
            self._feats = features

        self.image_paths = list(image_paths)
        self.labels = labels.astype(np.float32)

    def query(
        self,
        feature: np.ndarray,
        k: int = 5,
    ) -> Tuple[List[str], List[float], np.ndarray]:
        """查询 top-K 相似训练样本.

        Args:
            feature: [D] 或 [1, D]
            k: top-K
        Returns:
            paths: 长度 k
            scores: 长度 k (cosine: 越大越像; l2: 越小越像)
            labels: [k, 14]
        """
        if feature.ndim == 1:
            feature = feature[None, :]
        feature = feature.astype(np.float32)
        if self.metric == "cosine":
            feature = self._l2_normalize(feature)

        if _HAS_FAISS:
            scores, idxs = self.index.search(feature, k)
            scores, idxs = scores[0], idxs[0]
        else:
            if self.metric == "cosine":
                sim = (self._feats @ feature.T).reshape(-1)
                idxs = np.argsort(-sim)[:k]
                scores = sim[idxs]
            else:
                dists = np.linalg.norm(self._feats - feature, axis=1)
                idxs = np.argsort(dists)[:k]
                scores = dists[idxs]

        paths = [self.image_paths[int(i)] for i in idxs]
        labels = self.labels[idxs]
        return paths, scores.tolist(), labels

    def save(self, index_dir: str | Path) -> None:
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "feature_dim": self.feature_dim,
            "metric": self.metric,
            "image_paths": self.image_paths,
        }
        (index_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
        np.save(index_dir / "labels.npy", self.labels)
        if _HAS_FAISS:
            faiss.write_index(faiss.index_gpu_to_cpu(self.index) if self.use_gpu else self.index,
                              str(index_dir / "faiss.index"))
        else:
            np.save(index_dir / "features.npy", self._feats)

    @classmethod
    def load(cls, index_dir: str | Path, use_gpu: bool = False) -> "KNNRetriever":
        index_dir = Path(index_dir)
        meta = json.loads((index_dir / "meta.json").read_text())
        retr = cls(
            feature_dim=meta["feature_dim"],
            metric=meta["metric"],
            use_gpu=use_gpu,
        )
        retr.image_paths = meta["image_paths"]
        retr.labels = np.load(index_dir / "labels.npy")
        if _HAS_FAISS:
            idx = faiss.read_index(str(index_dir / "faiss.index"))
            retr.index = faiss.index_cpu_to_all_gpus(idx) if use_gpu else idx
        else:
            retr._feats = np.load(index_dir / "features.npy")
        return retr
