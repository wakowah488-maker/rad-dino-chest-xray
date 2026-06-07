"""配置工具: 读取 YAML, 支持 dot-path 覆盖."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_update(base: Dict, overrides: Dict) -> Dict:
    """递归 dict 合并."""
    out = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def set_by_dot_path(cfg: Dict, dot_key: str, value: Any) -> Dict:
    """把 "model.head.type" 这种点路径写入嵌套 dict."""
    out = copy.deepcopy(cfg)
    keys = dot_key.split(".")
    d = out
    for k in keys[:-1]:
        if k not in d or not isinstance(d[k], dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value
    return out


def apply_overrides(cfg: Dict, overrides: Dict) -> Dict:
    """对每个 dot-path 键依次覆盖."""
    out = cfg
    for dot_key, value in overrides.items():
        out = set_by_dot_path(out, dot_key, value)
    return out
