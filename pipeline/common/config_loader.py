"""统一配置加载器：支持 ${work_dir}/${cache_dir} 变量展开与环境变量覆盖，无缝兼容 Colab 与 Linux GPU。"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def _expand_str(val: str, vars_map: Dict[str, str]) -> str:
    def _repl(match: re.Match[str]) -> str:
        key = match.group(1)
        return vars_map.get(key, match.group(0))

    expanded = re.sub(r"\$\{([A-Za-z0-9_]+)\}", _repl, val)
    return os.path.expanduser(expanded)


def _walk_expand(obj: Any, vars_map: Dict[str, str]) -> Any:
    if isinstance(obj, dict):
        return {k: _walk_expand(v, vars_map) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk_expand(v, vars_map) for v in obj]
    if isinstance(obj, str):
        return _expand_str(obj, vars_map)
    return obj


def load_config(config_path: str | Path) -> Dict[str, Any]:
    cfg_file = Path(config_path).expanduser().resolve()
    if not cfg_file.exists():
        raise FileNotFoundError(
            f"配置文件不存在: {cfg_file}\n请先复制 config.example.yaml 为 config.yaml 并按需修改。"
        )
    raw: Dict[str, Any] = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    paths = raw.setdefault("paths", {})

    work_dir = os.environ.get("MVF_WORK_DIR", paths.get("work_dir", "./work"))
    cache_dir = os.environ.get("MVF_CACHE_DIR", paths.get("cache_dir", "/tmp/mvf_cache"))
    work_dir = os.path.expanduser(str(work_dir))
    cache_dir = os.path.expanduser(str(cache_dir))
    paths["work_dir"] = work_dir
    paths["cache_dir"] = cache_dir

    vars_map = {
        "work_dir": work_dir,
        "cache_dir": cache_dir,
        "repo_root": str(REPO_ROOT),
    }
    cfg = _walk_expand(raw, vars_map)
    cfg["_meta"] = {"config_path": str(cfg_file), "repo_root": str(REPO_ROOT)}
    return cfg


def resolve_device(cfg: Dict[str, Any]) -> str:
    requested = str(cfg.get("compute", {}).get("device", "auto")).lower()
    if requested in ("cpu", "cuda"):
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def voice_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """返回标准化工作目录映射（所有中间产物与最终部署包均隔离在 work_dir/<voice_id>/ 下）。"""
    work_dir = Path(cfg["paths"]["work_dir"])
    voice_id = cfg["project"]["voice_id"]
    root = work_dir / voice_id
    mapping = {
        "voice_root": root,
        "speech_dataset": root / "speech_dataset",
        "speech_models": root / "speech_models",
        "speech_eval": root / "eval_samples" / "speech",
        "speech_deploy": root / "deploy_speech",
        "singing_clean": root / "singing_clean_vocals",
        "singing_dataset": root / "singing_dataset",
        "singing_models": root / "singing_models",
        "singing_eval": root / "eval_samples" / "singing",
        "singing_deploy": root / "deploy_singing",
        "cache": Path(cfg["paths"]["cache_dir"]),
    }
    for p in mapping.values():
        p.mkdir(parents=True, exist_ok=True)
    return mapping
