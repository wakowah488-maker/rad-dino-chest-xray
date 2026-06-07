"""数据准备工具.

把官方 train_val_list.txt 进一步划成 train.txt / val.txt (8:2),
test_list.txt 直接做 test.

用法 (默认参数已指向本课题数据集, 可直接 Run):
    python src/prepare_data.py
    python src/prepare_data.py --data_root ../datas --output_dir ../datas/splits   # 显式传参
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

# ---------------------------------------------------------------------
# 默认路径 (基于本项目目录结构):
#   <project_root>/代码/src/prepare_data.py   <- 本文件
#   <project_root>/datas/                     <- 数据集 (与"代码"同级)
#   <project_root>/datas/splits/              <- 划分输出
# ---------------------------------------------------------------------
_PROJECT_CODE_DIR = Path(__file__).resolve().parent.parent   # 代码/
_DEFAULT_DATA_ROOT = (_PROJECT_CODE_DIR.parent / "datas").resolve()
_DEFAULT_OUTPUT_DIR = (_DEFAULT_DATA_ROOT / "splits").resolve()


def split_train_val(
    train_val_file: Path,
    output_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(train_val_file) as f:
        lines = [l.strip() for l in f if l.strip()]
    rng = random.Random(seed)
    rng.shuffle(lines)
    n_val = int(len(lines) * val_ratio)
    val_lines = lines[:n_val]
    train_lines = lines[n_val:]
    (output_dir / "train.txt").write_text("\n".join(train_lines) + "\n")
    (output_dir / "val.txt").write_text("\n".join(val_lines) + "\n")
    print(f"训练集 {len(train_lines)} | 验证集 {len(val_lines)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=str(_DEFAULT_DATA_ROOT),
                    help=f"NIH 数据根目录 (默认 {_DEFAULT_DATA_ROOT})")
    ap.add_argument("--output_dir", default=str(_DEFAULT_OUTPUT_DIR),
                    help=f"划分文件输出目录 (默认 {_DEFAULT_OUTPUT_DIR})")
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    print(f"data_root  = {args.data_root}")
    print(f"output_dir = {args.output_dir}")

    root = Path(args.data_root)
    output = Path(args.output_dir)

    train_val_file = root / "train_val_list.txt"
    test_file = root / "test_list.txt"
    assert train_val_file.exists(), f"找不到 {train_val_file}, 去 NIH 官网下载"
    assert test_file.exists(), f"找不到 {test_file}"

    # 收集本地已下载的图像 (递归)
    have = set()
    for p in root.rglob("*.png"):
        have.add(p.name)
    print(f"本地已下载图像: {len(have)} 张")

    # 过滤划分列表, 只保留本地存在的
    def filter_split(src: Path, dst: Path):
        with open(src) as f:
            lines = [l.strip() for l in f if l.strip()]
        kept = [l for l in lines if l in have]
        dst.write_text("\n".join(kept) + "\n")
        return len(lines), len(kept)

    output.mkdir(parents=True, exist_ok=True)

    # 先把 train_val 过滤后再切 train/val
    filtered_tv = output / "_train_val_available.txt"
    n_tv_total, n_tv_kept = filter_split(train_val_file, filtered_tv)
    print(f"train_val: {n_tv_kept}/{n_tv_total} 可用")

    split_train_val(filtered_tv, output, args.val_ratio, args.seed)
    filtered_tv.unlink()  # 清理临时文件

    n_te_total, n_te_kept = filter_split(test_file, output / "test.txt")
    print(f"test:      {n_te_kept}/{n_te_total} 可用")
    print(f"划分文件已保存到 {output}")


if __name__ == "__main__":
    main()
