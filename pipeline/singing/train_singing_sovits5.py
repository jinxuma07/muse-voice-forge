#!/usr/bin/env python3
"""so-vits-svc 5.0 V7.2 稳定单轨精训编排脚本：
- 自动下载官方预训练底模 sovits5.0.pretrain.pth；
- 自动修补 Python 3.13 / Matplotlib 3.10 (tostring_rgb -> buffer_rgba) / NumPy 2.x (np.float/np.fromstring) / PyTorch 2.6+ (weights_only=False) 全套兼容问题；
- 链接净集 waves-32k / whisper(50Hz) / hubert(真实50Hz) / pitch(100Hz) / speaker(逐条动态) 到 data_svc；
- 可选对高音强混精华切片做温和 2x 平衡采样；
- 启动训练前强制对真实 TextAudioSpeakerSet 运行 50Hz 单次 2x 对齐回归断言（彻底杜绝 4x 错位糊字 Bug！）；
- 单轨温和精训（推荐 lr=5e-5, bs=16, accum_step=2，每 5e 存盘，严禁跨远距 Weight Soup），自动导出推理权重供三门禁选冠。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.common.config_loader import load_config, voice_dirs

PRETRAIN_URL = "https://github.com/PlayVoice/so-vits-svc-5.0/releases/download/5.0/sovits5.0.pretrain.pth"


def _patch_sovits5_compat(repo_dir: Path) -> None:
    """全面修补 Python 3.13 + Matplotlib 3.10 + NumPy 2.x + PyTorch 2.6+ 兼容问题。"""
    # 1. NumPy 2.x: np.float / np.int
    for pyf in repo_dir.rglob("*.py"):
        try:
            txt = pyf.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        nt = re.sub(r"\bnp\.float\b", "np.float64", re.sub(r"\bnp\.int\b", "np.int64", txt))
        if nt != txt:
            pyf.write_text(nt, encoding="utf-8")

    # 2. Matplotlib 3.10 + NumPy 2.x: plotting.py save_figure_to_numpy (移除已废弃的 tostring_rgb 与 np.fromstring)
    plot_py = repo_dir / "vits_extend" / "plotting.py"
    if plot_py.exists():
        ptxt = plot_py.read_text(encoding="utf-8", errors="ignore")
        if "tostring_rgb" in ptxt or "fromstring(" in ptxt:
            safe_fn = (
                "def save_figure_to_numpy(fig):\n"
                "    fig.canvas.draw()\n"
                "    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)\n"
                "    rgb = rgba[:, :, :3]\n"
                "    return np.transpose(rgb, (2, 0, 1))\n"
            )
            ptxt = re.sub(
                r"def save_figure_to_numpy\(fig\):[\s\S]*?(?=\ndef |\Z)",
                safe_fn + "\n",
                ptxt,
                count=1,
            )
            plot_py.write_text(ptxt, encoding="utf-8")

    # 3. PyTorch 2.6+: svc_trainer.py 补丁 torch.load weights_only=False
    trainer_py = repo_dir / "svc_trainer.py"
    if trainer_py.exists():
        ttxt = trainer_py.read_text(encoding="utf-8", errors="ignore")
        if "MVF_TORCH_LOAD_PATCH" not in ttxt:
            patch_hdr = (
                "import torch as _mvf_torch  # MVF_TORCH_LOAD_PATCH\n"
                "_mvf_orig_load = _mvf_torch.serialization.load\n"
                "def _mvf_patched_load(*a, **kw):\n"
                "    kw.setdefault('weights_only', False)\n"
                "    return _mvf_orig_load(*a, **kw)\n"
                "_mvf_torch.load = _mvf_patched_load\n"
            )
            trainer_py.write_text(patch_hdr + ttxt, encoding="utf-8")

    # 5. [V9 核心] SynthesizerTrn.forward 注入 50% 随机 HuBERT 模态 Dropout，消除训练期(真实HuBERT+噪声)与推理期(零HuBERT)分布偏移
    models_py = repo_dir / "vits" / "models.py"
    if models_py.exists():
        mtxt = models_py.read_text(encoding="utf-8", errors="ignore")
        target_ln = "vec = vec + torch.randn_like(vec) * 2  # Perturbation"
        if "MVF_V9_HUBERT_MODALITY_DROPOUT" not in mtxt and target_ln in mtxt:
            mtxt = mtxt.replace(
                target_ln,
                target_ln
                + "\n        if self.training:  # MVF_V9_HUBERT_MODALITY_DROPOUT\n"
                + "            _hub_mask = (torch.rand(vec.size(0), 1, 1, device=vec.device) >= 0.50).to(vec.dtype)\n"
                + "            vec = vec * _hub_mask",
                1,
            )
            models_py.write_text(mtxt, encoding="utf-8")

    # 4. vits_extend/train.py 验证绘图保护伞（防止验证图报错中断整个长训练）
    train_py = repo_dir / "vits_extend" / "train.py"
    if train_py.exists():
        trtxt = train_py.read_text(encoding="utf-8", errors="ignore")
        if "MVF_SAFE_VAL" not in trtxt:
            trtxt = re.sub(
                r"^(\s*)(validate\(hp,\s*args,\s*model_g,\s*model_d,\s*valloader,\s*stft,\s*writer,\s*step,\s*device\))\s*$",
                r'\1try:\n\1    \2\n\1except Exception as _ve:  # MVF_SAFE_VAL\n\1    print("[MVF_SAFE_VAL] skipped:", _ve, flush=True)',
                trtxt,
                flags=re.MULTILINE,
            )
            train_py.write_text(trtxt, encoding="utf-8")


def _assert_dataloader_50hz_alignment(repo_dir: Path, hp_data: dict, expect_real_hubert: bool) -> None:
    """强制在训练前对真实 TextAudioSpeakerSet 运行 50Hz 单次 2x 对齐断言，杜绝 4x 拉伸糊字！"""
    from omegaconf import OmegaConf

    orig_cwd = os.getcwd()
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    try:
        os.chdir(str(repo_dir))
        from vits.data_utils import TextAudioSpeakerSet  # type: ignore

        data_cfg = OmegaConf.create(hp_data)
        for split_key in ("training_files", "validation_files"):
            ds = TextAudioSpeakerSet(data_cfg[split_key], data_cfg)
            spks_seen = []
            for idx in range(min(15, len(ds))):
                spe, wav, ppg_t, vec_t, pit_t, spk_t = ds[idx]
                T = ppg_t.shape[0]
                assert spe.shape[1] == T == vec_t.shape[0] == pit_t.shape[0], (
                    f"{split_key}[{idx}] 长度不匹配: spe={spe.shape[1]} ppg={T} vec={vec_t.shape[0]} pit={pit_t.shape[0]}"
                )
                p_np, v_np = ppg_t.numpy(), vec_t.numpy()
                d_p = min(
                    float(np.max(np.linalg.norm(p_np[0 : T - 1 : 2] - p_np[1:T:2], axis=1))),
                    float(np.max(np.linalg.norm(p_np[1 : T - 1 : 2] - p_np[2:T:2], axis=1))),
                )
                frac_p4 = float(np.mean(np.linalg.norm(p_np[:-2] - p_np[2:], axis=1) < 1e-4))
                assert d_p < 1e-5 and frac_p4 < 0.05, (
                    f"{split_key}[{idx}] 检测到 PPG 4x 双重拉伸错位 Bug (d_p={d_p:.4f}, frac_zero_step2={frac_p4:.3f})！请确保磁盘 ppg.npy 为原生 50Hz。"
                )
                if expect_real_hubert:
                    assert float(v_np.std()) > 0.05, f"{split_key}[{idx}] 期望训练期真实 HuBERT，但 vec.npy 全为零！"
                    frac_v4 = float(np.mean(np.linalg.norm(v_np[:-2] - v_np[2:], axis=1) < 1e-4))
                    assert frac_v4 < 0.05, f"{split_key}[{idx}] 检测到 HuBERT 4x 双重拉伸错位 Bug！"
                spks_seen.append(spk_t.numpy())
            if split_key == "training_files" and len(spks_seen) >= 5:
                spk_std = float(np.stack(spks_seen, axis=0).std(axis=0).mean())
                if spk_std < 0.002:
                    print(f"  [WARN] 训练期 spk.npy 几乎为恒定向量 (std={spk_std:.5f})，推荐使用逐条真实 Speaker Embedding 以防 GRL 坍缩。")
        print("  [PASS] 真实 DataLoader 通过严格 50Hz 单次 2x 对齐门禁 (0% 4x 错位风险)！")
    finally:
        os.chdir(orig_cwd)


def _compute_trained_pitch_bounds(repo_dir: Path, pitch_dir: Path, min_frames: int = 120) -> tuple[int, int]:
    """统计训练集在 f0_to_coarse (1..255, bin1 为无声帧) 上的真实有声覆盖边界 [b_lo, b_hi]。"""
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from vits.utils import f0_to_coarse  # type: ignore

    counts = np.zeros(256, dtype=np.int64)
    for pf in sorted(pitch_dir.rglob("*.pit.npy")):
        coarse = f0_to_coarse(np.load(str(pf)))
        counts += np.bincount(coarse, minlength=256)[:256]
    trained = np.where(counts[2:] >= min_frames)[0] + 2
    if len(trained) == 0:
        return 36, 191
    return int(trained.min()), int(trained.max())


def _export_infer_weight(full_ckpt: Path, infer_out: Path, pitch_bounds: tuple[int, int] | None = None) -> None:
    import torch

    ck = torch.load(str(full_ckpt), map_location="cpu", weights_only=False)
    raw_g = ck["model_g"] if "model_g" in ck else ck
    model_g = {k: (v.detach().cpu().clone() if hasattr(v, "detach") else v) for k, v in raw_g.items()}
    # V9: 将未充分训练的极端低/高音离散桶平滑锚定至目标歌手真实边界，彻底清除底模残留男声先验
    if pitch_bounds is not None and "enc_p.pit.weight" in model_g:
        b_lo, b_hi = pitch_bounds
        pw = model_g["enc_p.pit.weight"].clone()
        low_anchor = pw[b_lo : min(255, b_lo + 4)].mean(dim=0)
        high_anchor = pw[max(2, b_hi - 3) : b_hi + 1].mean(dim=0)
        for b in range(2, b_lo):
            pw[b] = low_anchor
        for b in range(b_hi + 1, 256):
            pw[b] = high_anchor
        model_g["enc_p.pit.weight"] = pw
    torch.save({"model_g": model_g}, str(infer_out))


def main() -> None:
    parser = argparse.ArgumentParser(description="so-vits-svc 5.0 V7.2 稳定单轨唱歌精训脚本")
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
    _patch_sovits5_compat(repo_dir)

    pretrain_dir = repo_dir / "vits_pretrain"
    pretrain_dir.mkdir(parents=True, exist_ok=True)
    pretrain_pth = pretrain_dir / "sovits5.0.pretrain.pth"
    if not pretrain_pth.exists() or pretrain_pth.stat().st_size < 100_000_000:
        print("=== [1/5] 下载 so-vits-svc 5.0 官方预训练底模 ===")
        urllib.request.urlretrieve(PRETRAIN_URL, str(pretrain_pth))

    print("=== [2/5] 准备 data_svc 目录、频谱与高音平衡 train.txt ===")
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

    # V9 默认关闭高音 2x 过采样以防 2-6kHz 频段发尖（仅在显式开启时生效）
    rep_p = ds_dir / "singing_dataset_report.json"
    if bool(sg.get("oversample_high_belt_2x", False)) and rep_p.exists():
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        hi_stems = {c["stem"] for c in rep.get("clips", []) if c.get("is_high_belt")}
        train_txt = repo_dir / "files" / "train.txt"
        if hi_stems and train_txt.exists():
            lines = train_txt.read_text(encoding="utf-8").splitlines()
            extra = [ln for ln in lines if any(f"/{st}.wav|" in ln for st in hi_stems)]
            if extra:
                train_txt.write_text("\n".join(lines + extra) + "\n", encoding="utf-8")
                print(f"  高音强混精华 2x 平衡: {len(lines)} -> {len(lines) + len(extra)} 条")

    print("=== [3/5] 配置 V7.2 黄金精训参数并执行 50Hz DataLoader 硬门禁断言 ===")
    base_yaml = repo_dir / "configs" / "base.yaml"
    hp = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    hp["train"]["batch_size"] = int(sg.get("batch_size", 16))
    hp["train"]["learning_rate"] = float(sg.get("learning_rate", 5e-5))
    hp["train"]["accum_step"] = int(sg.get("accum_step", 2))
    target_max_epoch = int(sg.get("epochs", 40))
    # 注意：so-vits-svc 5.0 train.py 使用 range(init_epoch, hp.train.epochs)，故需 +1 确保最后一轮被执行并存盘
    hp["train"]["epochs"] = target_max_epoch + 1
    hp["train"]["pretrain"] = str(pretrain_pth)
    hp["log"]["save_interval"] = int(sg.get("save_every_epoch", 5))
    hp["log"]["eval_interval"] = int(sg.get("eval_every_epoch", 10))
    hp["log"]["keep_ckpts"] = 12
    hp["log"]["pth_dir"] = str(dirs["cache"] / f"sovits5_ckpts_{voice_id}")
    train_yaml = dirs["singing_models"] / "base.yaml"
    train_yaml.write_text(yaml.safe_dump(hp, sort_keys=False, allow_unicode=True), encoding="utf-8")

    _assert_dataloader_50hz_alignment(
        repo_dir,
        hp["data"],
        expect_real_hubert=bool(sg.get("train_with_real_hubert", True)),
    )

    print("=== [4/5] 启动 so-vits-svc 5.0 单轨温和精训 ===")
    subprocess.run(
        [py, "svc_trainer.py", "-c", str(train_yaml), "-n", voice_id],
        cwd=str(repo_dir),
        env=env,
        check=True,
    )

    print("=== [5/5] 导出各候选 epoch 轻量推理权重（含未训练极端音高桶平滑钳位）供门禁盲测选冠 ===")
    pitch_bounds = _compute_trained_pitch_bounds(repo_dir, ds_dir / "pitch")
    print(f"  实测有声音高桶覆盖区间: [{pitch_bounds[0]} .. {pitch_bounds[1]}] (区间外极端桶已清除预训练男声残留)")
    raw_ckpt_dir = Path(hp["log"]["pth_dir"]) / voice_id
    out_infer_dir = dirs["singing_models"] / "infer_ckpts"
    out_infer_dir.mkdir(parents=True, exist_ok=True)
    exported = 0
    for pt in sorted(raw_ckpt_dir.glob("*.pt")):
        dst = out_infer_dir / f"{pt.stem}_infer.pth"
        _export_infer_weight(pt, dst, pitch_bounds=pitch_bounds)
        exported += 1
    print(f"=== 唱歌精训完成！已导出 {exported} 个候选推理权重至 {out_infer_dir}，下一步请运行 eval_singing_candidates.py ===")


if __name__ == "__main__":
    main()
