"""消融实验批量执行.

读 configs/ablation.yaml, 对每组实验:
  1) 基于 default.yaml 应用 overrides
  2) 调 train.main() 训练
  3) 收集 test_metrics
  4) 全部跑完, 画对比柱状图

用法 (任一种均可, 必须在 代码/ 目录下执行):
    python src/run_ablation.py --config configs/ablation.yaml
    python -m src.run_ablation --config configs/ablation.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------
# 导入路径 + 工作目录引导
# ---------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
os.chdir(_PROJECT_ROOT)

import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.utils.config import apply_overrides, load_yaml
from src.utils.logger import get_logger

log = get_logger("ablation")


def write_temp_config(base_cfg: Dict, overrides: Dict, name: str, tmp_dir: Path) -> Path:
    cfg = apply_overrides(base_cfg, overrides)
    cfg["experiment"]["name"] = name
    path = tmp_dir / f"{name}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return path


def plot_ablation(results: List[Dict], out_path: Path) -> None:
    """每个创新对 macro-AUROC 的贡献柱状图."""
    names = [r["name"] for r in results]
    aucs = [r["metrics"]["macro_auroc"] for r in results]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#c8c8c0"] + ["#6f9bc6"] * (len(names) - 2) + ["#c84a4a"]
    bars = ax.bar(names, aucs, color=colors[:len(names)])
    for bar, v in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.003,
                f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Macro-AUROC")
    ax.set_title("消融实验: 各创新点对性能的累积贡献")
    ax.set_ylim(min(aucs) * 0.95, max(aucs) * 1.03)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    log.info(f"柱状图保存到 {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="ablation.yaml")
    ap.add_argument("--use_features", action="store_true", help="传给 train.py")
    ap.add_argument("--skip_train", action="store_true",
                    help="跳过训练, 仅从已有 test_metrics.json 汇总")
    args = ap.parse_args()

    ablation_cfg = load_yaml(args.config)
    base_cfg = load_yaml(ablation_cfg["base_config"])

    out_root = Path(base_cfg["experiment"]["output_dir"]) / "ablation"
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / "configs"
    tmp_dir.mkdir(exist_ok=True)

    results = []
    for exp in ablation_cfg["experiments"]:
        name = exp["name"]
        log.info(f"\n==== {name}: {exp['desc']} ====")
        cfg_path = write_temp_config(base_cfg, exp.get("overrides", {}), name, tmp_dir)

        metrics_path = Path(base_cfg["experiment"]["output_dir"]) / name / "test_metrics.json"
        if not args.skip_train:
            cmd = [
                sys.executable, "-m", "src.train",
                "--config", str(cfg_path),
                "--output_subdir", name,
            ]
            if args.use_features:
                cmd.append("--use_features")
            log.info(f"运行: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)

        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            results.append({"name": name, "desc": exp["desc"], "metrics": metrics})
        else:
            log.warning(f"{metrics_path} 不存在, 跳过 {name}")

    # 汇总
    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    log.info(f"消融汇总: {summary_path}")

    if results:
        plot_ablation(results, out_root / "ablation_chart.png")


if __name__ == "__main__":
    main()
