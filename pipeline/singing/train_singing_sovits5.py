#!/usr/bin/env python3
"""so-vits-svc 5.0 零 HuBERT 单轨精训编排脚本：
- 自动下载官方预训练底模 sovits5.0.pretrain.pth；
- 链接净集 waves-32k / whisper / hubert(全零) / pitch / speaker 到 data_svc；
- 执行 preprocess_spec.py + preprocess_train.py + 单轨精训（每 5e 存盘，严禁跨远距 Weight Soup）；
- 同步整理所有推理版 checkpoint 至 singing_models/ 供 eval_singing_candidates.py 盲测选冠。
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.common.config_loader import load_config, voice_dirs

PRETRAIN_URL = "https://github.com/PlayVoice/so-vits-svc-5.0/releases/download/5.0/sovits5.0.pretrain.pth"


def _patch_numpy_compat(repo_dir: Path) -> None:
    for pyf in repo_dir.rglob("*.py"):
        try:
            txt = pyf.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        nt = re.sub(r"\bnp\.float\b", "np.float64", re.sub(r"\bnp\.int\b", "np.int64", txt))
        if nt != txt:
            pyf.write_text(nt, encoding="utf-8")


def _export_infer_weight(full_ckpt: Path, infer_out: Path) -> None:
    import torch

    ck = torch.load(str(full_ckpt), map_location="cpu", weights_only=False)
    model_g = ck["model_g"] if "model_g" in ck else ck
    torch.save({"model_g": model_g}, str(infer_out))


def main() -> None:
    parser = argparse.ArgumentParser(description="so-vits-svc 5.0 零 HuBERT 单轨唱歌精训脚本")
    parser.add_argument("--config", required=True, help="config.yaml 路径")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = voice_dirs(cfg)
    sg = cfg["singing"]
    voice_id = cfg["project"]["voice_id"]

    repo_dir = Path(cfg["paths"]["sovits5_repo_dir"])
    if not (repo_dir / ".git").exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/PlayVoice/so-vits-svc-5.0.git", str(repo_dir)],
            check=True,
        )
    _patch_numpy_compat(repo_dir)

    pretrain_dir = repo_dir / "vits_pretrain"
    pretrain_dir.mkdir(parents=True, exist_ok=True)
    pretrain_pth = pretrain_dir / "sovits5.0.pretrain.pth"
    if not pretrain_pth.exists() or pretrain_pth.stat().st_size < 100_000_000:
        print("=== [1/4] 下载 so-vits-svc 5.0 官方预训练底模 ===")
        urllib.request.urlretrieve(PRETRAIN_URL, str(pretrain_pth))

    print("=== [2/4] 准备 data_svc 目录与频谱索引 ===")
    ds_dir = dirs["singing_dataset"]
    data_svc = repo_dir / "data_svc"
    if data_svc.exists() or data_svc.is_symlink():
        if data_svc.is_symlink():
            data_svc.unlink()
        else:
            shutil.rmtree(data_svc)
    data_svc.mkdir(parents=True, exist_ok=True)
    for sub in ["waves-32k", "whisper", "hubert", "pitch", "speaker"]:
        src_sub = ds_dir / sub
        if src_sub.exists():
            os.symlink(str(src_sub), str(data_svc / sub))

    py = sys.executable
    env = os.environ.copy()
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["MPLBACKEND"] = "Agg"

    if (repo_dir / "prepare" / "preprocess_speaker_ave.py").exists():
        subprocess.run([py, "prepare/preprocess_speaker_ave.py", "data_svc/speaker", "data_svc/singer"], cwd=str(repo_dir), env=env, check=False)
    subprocess.run([py, "prepare/preprocess_spec.py", "-w", "data_svc/waves-32k", "-s", "data_svc/specs"], cwd=str(repo_dir), env=env, check=True)
    subprocess.run([py, "prepare/preprocess_train.py"], cwd=str(repo_dir), env=env, check=True)

    print("=== [3/4] 配置零 HuBERT 单轨精训参数并启动训练 ===")
    base_yaml = repo_dir / "configs" / "base.yaml"
    hp = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    hp["train"]["batch_size"] = int(sg.get("batch_size", 10))
    hp["train"]["learning_rate"] = float(sg.get("learning_rate", 0.0001))
    hp["train"]["epochs"] = int(sg.get("epochs", 45))
    hp["train"]["pretrain"] = str(pretrain_pth)
    hp["log"]["save_interval"] = int(sg.get("save_every_epoch", 5))
    hp["log"]["pth_dir"] = str(dirs["cache"] / f"sovits5_ckpts_{voice_id}")
    train_yaml = dirs["singing_models"] / "base.yaml"
    train_yaml.write_text(yaml.safe_dump(hp, sort_keys=False, allow_unicode=True), encoding="utf-8")

    subprocess.run(
        [py, "svc_trainer.py", "-c", str(train_yaml), "-n", voice_id],
        cwd=str(repo_dir),
        env=env,
        check=True,
    )

    print("=== [4/4] 导出各候选 epoch 轻量推理权重供盲测选冠 ===")
    raw_ckpt_dir = Path(hp["log"]["pth_dir"]) / voice_id
    out_infer_dir = dirs["singing_models"] / "infer_ckpts"
    out_infer_dir.mkdir(parents=True, exist_ok=True)
    exported = 0
    for pt in sorted(raw_ckpt_dir.glob("*.pt")):
        dst = out_infer_dir / f"{pt.stem}_infer.pth"
        _export_infer_weight(pt, dst)
        exported += 1
    print(f"=== 唱歌精训完成！已导出 {exported} 个候选推理权重至 {out_infer_dir}，下一步请运行 eval_singing_candidates.py ===")


if __name__ == "__main__":
    main()
