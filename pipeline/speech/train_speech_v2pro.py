#!/usr/bin/env python3
"""GPT-SoVITS v2Pro 参数化单轨精训编排脚本（支持 Colab 与任意 Linux NVIDIA GPU）。
自动拉取 GPT-SoVITS 代码与 v2Pro 官方底模 (s1v3.ckpt + s2Gv2Pro.pth + s2Dv2Pro.pth + ERes2NetV2)，
完成 1a/1b/1c 特征提取、SoVITS s2 精训以及 GPT s1 黄金甜点防过拟合精训（每轮存盘供盲测选冠）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.common.config_loader import load_config, voice_dirs


def _ensure_gsv_repo_and_pretrained(gsv_dir: Path) -> None:
    if not (gsv_dir / ".git").exists():
        gsv_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/RVC-Boss/GPT-SoVITS.git", str(gsv_dir)],
            check=True,
        )

    pre_dir = gsv_dir / "GPT_SoVITS" / "pretrained_models"
    (pre_dir / "fast_langdetect").mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download

    print("=== [1/4] 拉取 GPT-SoVITS v2Pro 预训练底模与中文编码器 ===")
    snapshot_download(
        repo_id="lj1995/GPT-SoVITS",
        local_dir=str(pre_dir),
        allow_patterns=[
            "s1v3.ckpt",
            "v2Pro/s2Gv2Pro.pth",
            "v2Pro/s2Dv2Pro.pth",
            "sv/pretrained_eres2netv2w24s4ep4.ckpt",
            "chinese-hubert-base/*",
            "chinese-roberta-wwm-ext-large/*",
        ],
        max_workers=4,
    )
    g2pw_dir = gsv_dir / "GPT_SoVITS" / "text" / "G2PWModel"
    if not g2pw_dir.exists():
        tmp_g2pw = gsv_dir / "_tmp_g2pw"
        try:
            snapshot_download(
                repo_id="XXXXRT/GPT-SoVITS-Pretrained",
                local_dir=str(tmp_g2pw),
                allow_patterns=["G2PWModel/*"],
                max_workers=4,
            )
            if (tmp_g2pw / "G2PWModel").exists():
                shutil.move(str(tmp_g2pw / "G2PWModel"), str(g2pw_dir))
        finally:
            shutil.rmtree(tmp_g2pw, ignore_errors=True)


def _run_step(cmd: list[str], cwd: Path, env: dict[str, str], desc: str) -> None:
    print(f"--- 执行: {desc} ---")
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="GPT-SoVITS v2Pro 参数化说话精训脚本")
    parser.add_argument("--config", required=True, help="config.yaml 路径")
    parser.add_argument("--skip-prep", action="store_true", help="跳过 1a/1b/1c 特征预处理（已生成时启用）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = voice_dirs(cfg)
    sp = cfg["speech"]
    voice_id = cfg["project"]["voice_id"]

    gsv_dir = Path(cfg["paths"]["gsv_repo_dir"])
    _ensure_gsv_repo_and_pretrained(gsv_dir)

    ds_dir = dirs["speech_dataset"]
    list_path = ds_dir / f"{voice_id}_speech.list"
    wavs_dir = ds_dir / "wavs"
    if not list_path.exists():
        raise FileNotFoundError(f"缺少说话标注列表: {list_path}，请先运行 prepare_speech_dataset.py")

    exp_dir = dirs["cache"] / f"gsv_exp_{voice_id}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    pre_dir = gsv_dir / "GPT_SoVITS" / "pretrained_models"

    env = os.environ.copy()
    env.update(
        {
            "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
            "MPLBACKEND": "Agg",
            "inp_text": str(list_path),
            "inp_wav_dir": str(wavs_dir),
            "exp_name": voice_id,
            "opt_dir": str(exp_dir),
            "bert_pretrained_dir": str(pre_dir / "chinese-roberta-wwm-ext-large"),
            "cnhubert_base_dir": str(pre_dir / "chinese-hubert-base"),
            "pretrained_s2G": str(pre_dir / "v2Pro" / "s2Gv2Pro.pth"),
            "s2config_path": str(gsv_dir / "GPT_SoVITS" / "configs" / "s2v2Pro.json"),
            "is_half": "True",
            "i_part": "0",
            "all_parts": "1",
            "_CUDA_VISIBLE_DEVICES": "0",
            "sv_path": str(pre_dir / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt"),
            "PYTHONPATH": f"{gsv_dir}:{gsv_dir / 'GPT_SoVITS'}:{env.get('PYTHONPATH', '')}",
        }
    )

    py = sys.executable
    if not args.skip_prep:
        print("=== [2/4] 提取 1a 文本 BERT + 1b HuBERT/ERes2NetV2 声纹 + 1c 语义 Token ===")
        _run_step([py, "GPT_SoVITS/prepare_datasets/1-get-text.py"], gsv_dir, env, "1-get-text")
        _run_step([py, "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"], gsv_dir, env, "2-get-hubert-wav32k")
        sv_script = gsv_dir / "GPT_SoVITS" / "prepare_datasets" / "2-get-sv.py"
        if sv_script.exists():
            _run_step([py, "GPT_SoVITS/prepare_datasets/2-get-sv.py"], gsv_dir, env, "2-get-sv (ERes2NetV2)")
        _run_step([py, "GPT_SoVITS/prepare_datasets/3-get-semantic.py"], gsv_dir, env, "3-get-semantic")

    # 3. 训练 SoVITS s2Gv2Pro
    print("=== [3/4] 精训 SoVITS v2Pro (s2) ===")
    s2_cfg_tpl = gsv_dir / "GPT_SoVITS" / "configs" / "s2v2Pro.json"
    s2_cfg = json.loads(s2_cfg_tpl.read_text(encoding="utf-8"))
    s2_weights_dir = dirs["speech_models"] / "s2_ckpts"
    s2_weights_dir.mkdir(parents=True, exist_ok=True)
    s2_cfg["train"]["epochs"] = int(sp.get("s2_epochs", 8))
    s2_cfg["train"]["batch_size"] = int(sp.get("s2_batch_size", 8))
    s2_cfg["train"]["save_every_epoch"] = int(sp.get("s2_save_every_epoch", 2))
    s2_cfg["train"]["pretrained_s2G"] = str(pre_dir / "v2Pro" / "s2Gv2Pro.pth")
    s2_cfg["train"]["pretrained_s2D"] = str(pre_dir / "v2Pro" / "s2Dv2Pro.pth")
    s2_cfg["train"]["gpu_numbers"] = "0"
    s2_cfg["data"]["exp_dir"] = str(exp_dir)
    s2_cfg["s2_ckpt_dir"] = str(exp_dir / "logs_s2_v2Pro")
    s2_cfg["save_weight_dir"] = str(s2_weights_dir)
    s2_cfg["name"] = f"{voice_id}_s2"
    s2_cfg["version"] = "v2Pro"
    s2_cfg_out = exp_dir / "s2_train.json"
    s2_cfg_out.write_text(json.dumps(s2_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    _run_step([py, "GPT_SoVITS/s2_train.py", "--config", str(s2_cfg_out)], gsv_dir, env, "s2_train (v2Pro)")

    # 4. 训练 GPT s1v3（每轮存盘，留待盲测防过拟合！）
    print("=== [4/4] 精训 GPT s1v3（黄金防过拟合窗口：每轮存盘留待客观+盲听选冠） ===")
    s1_tpl_path = gsv_dir / "GPT_SoVITS" / "configs" / "s1longer-v2.yaml"
    if not s1_tpl_path.exists():
        s1_tpl_path = gsv_dir / "GPT_SoVITS" / "configs" / "s1longer.yaml"
    s1_cfg = yaml.safe_load(s1_tpl_path.read_text(encoding="utf-8"))
    s1_weights_dir = dirs["speech_models"] / "gpt_ckpts"
    s1_weights_dir.mkdir(parents=True, exist_ok=True)
    s1_cfg["train"]["epochs"] = int(sp.get("gpt_epochs", 6))
    s1_cfg["train"]["batch_size"] = int(sp.get("gpt_batch_size", 8))
    s1_cfg["train"]["save_every_n_epoch"] = int(sp.get("gpt_save_every_epoch", 1))
    s1_cfg["train"]["exp_name"] = f"{voice_id}_gpt"
    s1_cfg["train"]["half_weights_save_dir"] = str(s1_weights_dir)
    s1_cfg["train"]["if_dpo"] = True
    s1_cfg["optimizer"]["lr"] = float(sp.get("gpt_lr", 0.01))
    s1_cfg["pretrained_s1"] = str(pre_dir / "s1v3.ckpt")
    s1_cfg["train_semantic_path"] = str(exp_dir / "6-name2semantic.tsv")
    s1_cfg["train_phoneme_path"] = str(exp_dir / "2-name2text.txt")
    s1_cfg["output_dir"] = str(exp_dir / "logs_s1")
    s1_cfg_out = exp_dir / "s1_train.yaml"
    s1_cfg_out.write_text(yaml.safe_dump(s1_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    _run_step([py, "GPT_SoVITS/s1_train.py", "--config_file", str(s1_cfg_out)], gsv_dir, env, "s1_train (DPO)")

    # 同步备份零卡顿参考到 speech_models/refs_clean 方便独立打包
    shutil.copytree(ds_dir / "refs_clean", dirs["speech_models"] / "refs_clean", dirs_exist_ok=True)
    print(f"=== 说话精训完成！候选权重已保存至 {dirs['speech_models']}，请下一步运行 eval_speech_candidates.py ===")


if __name__ == "__main__":
    main()
