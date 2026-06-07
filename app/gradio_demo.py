"""胸部 X 光智能辅助诊断系统 - Web 演示界面.

4 panel 输出:
  - 左上: 14 类病理概率条形图 + 自然语言诊断报告
  - 右上: Grad-CAM 热力图 (病灶定位)
  - 左下: Conformal 预测集 + 置信度
  - 右下: Top-K 相似训练病例

用法:
    python app/gradio_demo.py --ckpt outputs/rad_dino_full/best.pt
    # 浏览器打开 http://localhost:7860
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

# 屏蔽无害的 deprecation 警告
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore")

# 关键: chdir 到 代码/ 目录, 让 yaml 里的 "../datas/pretrained/rad-dino" 等相对路径正确解析
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
os.chdir(_PROJECT_ROOT)

# ---------------------------------------------------------------------
# Monkey-patch: 修复 gradio_client 在解析 JSON schema 时遇到 bool 崩溃的 bug
#   原始 bug: `if "const" in schema` 在 schema 是 bool 时报 TypeError
#   影响: 访问 Web 主页时 gradio 内部生成 API 信息会崩, 导致 Internal Server Error
# ---------------------------------------------------------------------
try:
    import gradio_client.utils as _gcu

    _orig_get_type = _gcu.get_type
    def _patched_get_type(schema):
        if isinstance(schema, bool):
            return "bool"
        return _orig_get_type(schema)
    _gcu.get_type = _patched_get_type

    _orig_jsp = _gcu._json_schema_to_python_type
    def _patched_jsp(schema, defs=None):
        if isinstance(schema, bool):
            return "bool"
        return _orig_jsp(schema, defs)
    _gcu._json_schema_to_python_type = _patched_jsp
except Exception as _e:
    print(f"[Warning] gradio_client 补丁未应用: {_e}")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
# 设置中文字体, 避免 matplotlib 渲染中文成方块
for _font in ("Microsoft YaHei", "SimHei", "Arial Unicode MS", "PingFang SC"):
    try:
        matplotlib.rcParams["font.sans-serif"] = [_font, "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        break
    except Exception:
        continue

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------
# 数据目录: 给找不到的相似病例路径做兜底, 递归查找
# ---------------------------------------------------------------------
_DATA_ROOT = _PROJECT_ROOT.parent / "datas"
_IMAGE_INDEX_CACHE: Dict[str, Path] = {}


def _resolve_image_path(path: str) -> Path | None:
    """处理 KNN 存的相对路径找不到文件的情况, 递归在 datas/ 下查找文件名."""
    p = Path(path)
    if p.exists():
        return p
    # 处理相对路径
    if not p.is_absolute():
        candidate = (_PROJECT_ROOT / path).resolve()
        if candidate.exists():
            return candidate
    # 用文件名兜底, 在 datas/ 下递归查
    fname = p.name
    if not _IMAGE_INDEX_CACHE:
        if _DATA_ROOT.exists():
            for f in _DATA_ROOT.rglob("*.png"):
                _IMAGE_INDEX_CACHE[f.name] = f
    return _IMAGE_INDEX_CACHE.get(fname)

from src.data.dataset import NIH_CLASSES, NIH_CLASSES_CN
from src.inference.predictor import Predictor


# ---------- 绘图工具 ----------

def plot_probability_bar(probs: np.ndarray) -> Image.Image:
    """14 类病理概率横向条形图."""
    order = np.argsort(probs)[::-1]
    sorted_probs = probs[order]
    sorted_names = [NIH_CLASSES_CN[i] for i in order]

    fig, ax = plt.subplots(figsize=(5, 5))
    colors = ["#c84a4a" if p > 0.5 else "#6f9bc6" for p in sorted_probs]
    bars = ax.barh(range(len(sorted_probs))[::-1], sorted_probs, color=colors)
    ax.set_yticks(range(len(sorted_probs))[::-1])
    ax.set_yticklabels(sorted_names, fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_xlabel("预测概率")
    ax.set_title("14 类病理概率分布")
    for bar, p in zip(bars, sorted_probs):
        ax.text(p + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{p:.2f}", va="center", fontsize=8)
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8)
    plt.tight_layout()

    fig.canvas.draw()
    img = Image.frombytes("RGB", fig.canvas.get_width_height(),
                          fig.canvas.tostring_rgb())
    plt.close(fig)
    return img


def plot_similar_cases(
    similar: List[Tuple[str, float, List[float]]]
) -> Image.Image | None:
    """Top-K 相似病例缩略图横排."""
    if not similar:
        return None
    k = len(similar)
    fig, axes = plt.subplots(1, k, figsize=(3 * k, 3.2))
    if k == 1:
        axes = [axes]
    for ax, (path, score, label_vec) in zip(axes, similar):
        resolved = _resolve_image_path(path)
        if resolved is not None and resolved.exists():
            try:
                im = Image.open(resolved).convert("RGB")
                ax.imshow(im, cmap="gray")
            except Exception as e:
                ax.text(0.5, 0.5, f"图像加载失败\n{e}", ha="center", va="center", fontsize=7)
        else:
            ax.text(0.5, 0.5, f"找不到图像\n{Path(path).name}", ha="center", va="center", fontsize=7)
        # 显示标签 (中文)
        active = [NIH_CLASSES_CN[i] for i, v in enumerate(label_vec) if v > 0.5]
        title = "、".join(active) if active else "未见异常"
        ax.set_title(f"{title}\n相似度={score:.2f}", fontsize=9)
        ax.axis("off")
    plt.tight_layout()

    fig.canvas.draw()
    img = Image.frombytes("RGB", fig.canvas.get_width_height(),
                          fig.canvas.tostring_rgb())
    plt.close(fig)
    return img


def format_conformal_md(result: Dict[str, Any]) -> str:
    """Conformal 预测集 markdown 展示 (中文)."""
    pset = result.get("conformal_set", [])
    conf = result.get("confidence", 0.0)
    if not pset:
        body = "**预测集为空** (模型认为无显著病理征象)"
    else:
        body = "**候选病种集合**: " + "、".join(f"`{c}`" for c in pset)
    return (
        f"### 不确定性估计\n"
        f"- **置信度保证**: 该集合以 **{conf:.0%}** 概率包含真实病种\n"
        f"- {body}\n"
    )


# ---------- 推理回调 ----------

def make_inference_fn(predictor: Predictor):
    def infer(image: Image.Image, topk: int):
        if image is None:
            return None, "请上传一张胸部 X 光图", None, "", None

        result = predictor.predict(image, topk=int(topk))

        prob_img = plot_probability_bar(result["probs"])
        report_md = f"### 诊断报告\n\n{result['report']}"
        heatmap = result.get("heatmap_pil")
        if heatmap is not None:
            heat_caption = (
                f"**病灶定位结果**: 红色区域为模型关注度最高的位置，"
                f"对应病种 **{result.get('heatmap_class', '')}**。"
            )
        else:
            heat_caption = "*热力图不可用*"
        # 拼标题到图 (Gradio 直接显示)
        conformal_md = format_conformal_md(result)
        similar_img = plot_similar_cases(result.get("similar_cases", []))

        return prob_img, report_md, heatmap, heat_caption, conformal_md, similar_img

    return infer


# ---------- 主入口 ----------

def main():
    # 默认 ckpt 路径 (指向本课题训好的 best.pt)
    _project_root = Path(__file__).resolve().parent.parent
    _default_ckpt = _project_root / "outputs" / "rad_dino_unfreeze2" / "best.pt"
    _default_knn  = _project_root / "outputs" / "knn_index"
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(_default_ckpt),
                    help="模型 checkpoint 路径")
    ap.add_argument("--knn_index",
                    default=str(_default_knn) if _default_knn.exists() else None,
                    help="KNN 检索索引目录 (存在则启用相似病例功能)")
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true",
                    help="生成公网链接 (默认 False, 仅本地访问)")
    ap.add_argument("--no_share_fallback", action="store_true",
                    help="禁用 'localhost 不通时自动 share' 的兜底")
    args = ap.parse_args()

    import gradio as gr

    print(f"[Gradio] 加载预测器  ckpt={args.ckpt}")
    predictor = Predictor(
        ckpt_path=args.ckpt,
        image_size=args.image_size,
        knn_index_dir=args.knn_index,
    )
    print(f"[Gradio] 模型已就绪")

    infer_fn = make_inference_fn(predictor)

    with gr.Blocks(title="胸部 X 光智能辅助诊断系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 胸部 X 光智能辅助诊断系统\n"
            "**RAD-DINO + VPT 提示学习 + Conformal 校准** · "
        )

        with gr.Row():
            with gr.Column(scale=1):
                in_img = gr.Image(type="pil", label="上传胸部 X 光", height=380)
                in_topk = gr.Slider(1, 10, value=5, step=1, label="相似病例 Top-K")
                btn = gr.Button("开始诊断", variant="primary")

            with gr.Column(scale=2):
                with gr.Row():
                    out_bar = gr.Image(label="病理概率分布", height=380)
                    out_heat = gr.Image(label="Grad-CAM 热力图", height=380)
                out_heat_cap = gr.Markdown(value="*请上传胸片后点击「开始诊断」*")

        with gr.Row():
            with gr.Column():
                out_report = gr.Markdown(label="诊断报告")
                out_conformal = gr.Markdown(label="不确定性")
            out_similar = gr.Image(label="Top-K 相似病例 (来自训练集)", height=260)

        btn.click(
            infer_fn,
            inputs=[in_img, in_topk],
            outputs=[out_bar, out_report, out_heat, out_heat_cap, out_conformal, out_similar],
        )

        gr.Markdown(
            "---\n"
            "*仅用于科研与教学演示, 不可作为临床诊断依据.*"
        )

    # 启动: 先尝试本地 127.0.0.1, 失败再退回 share=True
    try:
        demo.launch(
            server_name="127.0.0.1",
            server_port=args.port,
            share=args.share,
            inbrowser=True,
            show_api=False,         # 隐藏右下角的 "Use via API" 按钮
            quiet=True,             # 减少启动日志噪音
        )
    except ValueError as e:
        if "localhost is not accessible" in str(e) and not args.no_share_fallback:
            print("\n[Gradio] localhost 被代理/防火墙阻拦, 自动切换到 share=True 模式")
            demo.launch(
                server_port=args.port,
                share=True,
                inbrowser=True,
                show_api=False,
                quiet=True,
            )
        else:
            raise


if __name__ == "__main__":
    main()
