#!/usr/bin/env python3
"""唱歌净集与 V7.2 双特征训练 / 零 HuBERT 推理索引构建脚本：
1. 对 raw_singing_dir (主干温柔桶) 与 raw_singing_expressive_dir (可选高音/戏腔桶) 执行离线提纯
   （支持 BS-RoFormer -> 5_HP-Karaoke 严格主唱轨 + 响度断言 -> Reverb_HQ 三段去和声提纯）；
2. 切片为 3~9.5s，执行阿里中文 CAM++ + FCPE 跳音率 + 有声帧频谱平坦度三门控显微清洗；
3. 提取严格原生 50Hz Whisper-enc24 特征 (ppg.npy)、真实 50Hz HuBERT-Soft 特征 (vec.npy)、
   100Hz FCPE F0 (pit.npy) 与真实逐条 Speaker Embedding (spk.npy)；
   - 关键铁律 1：ppg.npy 与 vec.npy 必须保持原生 50Hz！so-vits-svc 5.0 的 vits/data_utils.py
     会在训练加载时自行执行 np.repeat(..., 2, 0) 上采样至 100Hz；若提前 repeat 存盘会导致 4x 拉伸错位、全曲糊字！
   - 关键铁律 2：训练期使用真实 50Hz HuBERT-Soft + 逐条动态 spk.npy，防止 enc_p.pre 吸收原唱音色；
     推理期再将 HuBERT 置零 (vec=0)，从而零负担切断原唱音色泄漏！
4. 构建 50Hz 原生去重纯歌唱 FAISS 索引 (whisper_full_sq8.index & whisper_warm_sq8.index)，
   消除 np.repeat 2x 冗余帧且 0% 混入说话帧，体积减半同时让 k=6 检索 6 个真正不同邻域。
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List

import librosa
import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.common.audio_utils import list_audio_files, separate_vocals_and_dereverb
from pipeline.common.campplus_verifier import CamPlusVerifier
from pipeline.common.config_loader import load_config, resolve_device, voice_dirs

WHISPER_V2_URL = (
    "https://openaipublic.azureedge.net/main/whisper/models/"
    "81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524/large-v2.pt"
)
HUBERT_SOFT_URL = "https://github.com/bshall/hubert/releases/download/v0.1/hubert-soft-0d54a1f4.pt"
SPEAKER_GDOWN_FOLDER = "https://drive.google.com/drive/folders/15oeBYf6Qn1edONkVLXe82MzdIi3O_9m3"


def _slice_song_vocal(wav_path: Path, sr: int = 32000, min_s: float = 3.0, max_s: float = 9.5) -> List[np.ndarray]:
    y, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    intervals = librosa.effects.split(y, top_db=34, frame_length=2048, hop_length=512)
    chunks: List[np.ndarray] = []
    cur: List[np.ndarray] = []
    cur_len = 0
    for st, ed in intervals:
        seg = y[st:ed]
        if len(seg) < int(0.35 * sr):
            continue
        if cur_len + len(seg) > int(max_s * sr) and cur_len >= int(min_s * sr):
            chunks.append(np.concatenate(cur).astype(np.float32))
            cur, cur_len = [], 0
        if len(seg) > int(max_s * sr):
            step = int(8.0 * sr)
            for p in range(0, len(seg), step):
                sub = seg[p : p + step]
                if len(sub) >= int(min_s * sr):
                    chunks.append(sub.astype(np.float32))
        else:
            cur.append(seg)
            cur_len += len(seg)
    if cur_len >= int(min_s * sr):
        chunks.append(np.concatenate(cur).astype(np.float32))
    return chunks


def _ensure_pruned_whisper(sovits_repo: Path, cache_dir: Path) -> Path:
    import torch

    pruned = cache_dir / "large-v2-enc24-fp16.pt"
    if pruned.exists() and pruned.stat().st_size > 800_000_000:
        return pruned
    raw_pt = cache_dir / "large-v2-raw.pt"
    if not raw_pt.exists() or raw_pt.stat().st_size < 2_500_000_000:
        print("  下载 Whisper large-v2 原始权重用于裁剪 enc24...")
        urllib.request.urlretrieve(WHISPER_V2_URL, str(raw_pt))
    sys.path.insert(0, str(sovits_repo))
    from whisper.model import ModelDimensions, Whisper  # type: ignore

    ckpt = torch.load(str(raw_pt), map_location="cpu", weights_only=False)
    dims = ModelDimensions(**ckpt["dims"])
    m = Whisper(dims)
    m.load_state_dict(ckpt["model_state_dict"])
    del m.decoder
    del m.encoder.blocks[24:]
    sd = {k: v.half() for k, v in m.state_dict().items()}
    torch.save({"dims": ckpt["dims"], "model_state_dict": sd}, str(pruned))
    del m, ckpt, sd
    gc.collect()
    raw_pt.unlink(missing_ok=True)
    return pruned


def _ensure_hubert_and_speaker(sovits_repo: Path, cache_dir: Path) -> None:
    hub_p = sovits_repo / "hubert_pretrain" / "hubert-soft-0d54a1f4.pt"
    hub_p.parent.mkdir(parents=True, exist_ok=True)
    if not hub_p.exists() or hub_p.stat().st_size < 100_000_000:
        print("  下载 HuBERT-Soft 权重 (仅用于训练阶段解耦，推理端零 HuBERT)...")
        urllib.request.urlretrieve(HUBERT_SOFT_URL, str(hub_p))

    spk_p = sovits_repo / "speaker_pretrain" / "best_model.pth.tar"
    spk_p.parent.mkdir(parents=True, exist_ok=True)
    if not spk_p.exists() or spk_p.stat().st_size < 5_000_000:
        cached_spk = cache_dir / "best_model.pth.tar"
        if cached_spk.exists() and cached_spk.stat().st_size > 5_000_000:
            shutil.copy2(cached_spk, spk_p)
        else:
            print("  通过 gdown 下载官方 Speaker-Encoder 权重...")
            tmp_g = cache_dir / "_spk_gdown"
            shutil.rmtree(tmp_g, ignore_errors=True)
            subprocess.run(["gdown", "--folder", SPEAKER_GDOWN_FOLDER, "-O", str(tmp_g)], check=True)
            for cand in tmp_g.rglob("best_model.pth.tar"):
                shutil.copy2(cand, spk_p)
                shutil.copy2(cand, cached_spk)
                break
            shutil.rmtree(tmp_g, ignore_errors=True)

    # 修补 speaker/utils/audio.py 中未使用的 pyworld 导入，免去源码编译依赖
    aud_py = sovits_repo / "speaker" / "utils" / "audio.py"
    if aud_py.exists():
        txt = aud_py.read_text(encoding="utf-8", errors="ignore")
        if "import pyworld as pw" in txt and "try:\n    import pyworld as pw" not in txt:
            aud_py.write_text(
                txt.replace("import pyworld as pw", "try:\n    import pyworld as pw\nexcept ImportError:\n    pw = None"),
                encoding="utf-8",
            )


def _build_faiss_sq8(feats_50hz: List[np.ndarray], out_index: Path, max_frames: int = 90000) -> None:
    import faiss

    X = np.ascontiguousarray(np.concatenate(feats_50hz, axis=0), dtype=np.float32)
    if len(X) > max_frames:
        sel = np.linspace(0, len(X) - 1, max_frames, dtype=np.int64)
        X = np.ascontiguousarray(X[sel], dtype=np.float32)
    dim = X.shape[1]
    nlist = min(256, max(16, len(X) // 80))
    desc = f"IVF{nlist},SQ8"
    idx = faiss.index_factory(dim, desc)
    idx.train(X)
    idx.add(X)
    faiss.write_index(idx, str(out_index))
    print(f"  已构建 50Hz 去重纯唱索引 {out_index.name}: unique_50hz_frames={len(X)}, dim={dim}, type={desc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 V7.2 唱歌净集（原生 50Hz PPG/HuBERT + 逐条 spk + 50Hz 去重纯唱 FAISS）")
    parser.add_argument("--config", required=True, help="config.yaml 路径")
    parser.add_argument("--skip-sep", action="store_true", help="跳过人声分离（singing_clean_vocals 已有提纯干声时启用）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = voice_dirs(cfg)
    sg = cfg["singing"]
    voice_id = cfg["project"]["voice_id"]
    device = resolve_device(cfg)

    sovits_repo = Path(cfg["paths"]["sovits5_repo_dir"])
    if not (sovits_repo / ".git").exists():
        sovits_repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/PlayVoice/so-vits-svc-5.0.git", str(sovits_repo)],
            check=True,
        )

    clean_warm_dir = dirs["singing_clean"] / "warm"
    clean_expr_dir = dirs["singing_clean"] / "expressive"
    clean_warm_dir.mkdir(parents=True, exist_ok=True)
    clean_expr_dir.mkdir(parents=True, exist_ok=True)

    # 1. 双离线分离提纯（可选高音/戏腔曲目经 BS-RoFormer + Reverb_HQ 提纯）
    if not args.skip_sep:
        print("=== [1/4] 离线人声分离与去混响提纯（BS-RoFormer + Reverb_HQ_By_FoxJoy） ===")
        sep_dir = dirs["cache"] / "sep_models"
        for bucket_name, raw_key, dst_dir in [
            ("warm", "raw_singing_dir", clean_warm_dir),
            ("expressive", "raw_singing_expressive_dir", clean_expr_dir),
        ]:
            raw_files = list_audio_files(cfg["paths"].get(raw_key, ""))
            for rf in raw_files:
                out_dry = dst_dir / f"{rf.stem}_dry.wav"
                if out_dry.exists():
                    continue
                print(f"  提纯 [{bucket_name}] {rf.name} ...")
                separate_vocals_and_dereverb(
                    rf,
                    out_dry,
                    sep_model_dir=sep_dir,
                    vocal_model=str(sg.get("train_vocal_sep_model", "model_bs_roformer_ep_317_sdr_12.9755.ckpt")),
                    dereverb_model=str(sg.get("train_dereverb_model", "Reverb_HQ_By_FoxJoy.onnx")),
                )

    warm_dry = list_audio_files(clean_warm_dir)
    expr_dry = list_audio_files(clean_expr_dir)
    if not warm_dry and not expr_dry:
        raise RuntimeError("未找到任何提纯干声。请先在 raw_singing_dir 放入录音室独唱素材。")

    # 2. 切片 + CAM++ / FCPE 跳音 / 有声帧平坦度三门控显微清洗
    print("=== [2/4] 切片、CAM++ 声纹 + FCPE 防和声跳音 + 频谱平坦度三门控显微清洗 ===")
    import torch
    import torchfcpe

    ds_dir = dirs["singing_dataset"]
    wav32_dir = ds_dir / "waves-32k" / voice_id
    pitch_dir = ds_dir / "pitch" / voice_id
    whisper_dir = ds_dir / "whisper" / voice_id
    hubert_dir = ds_dir / "hubert" / voice_id
    spk_dir = ds_dir / "speaker" / voice_id
    for d in [wav32_dir, pitch_dir, whisper_dir, hubert_dir, spk_dir]:
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    verifier = CamPlusVerifier(cache_dir=dirs["cache"], device=device)
    anchor_sources = warm_dry if warm_dry else expr_dry
    anchor = verifier.build_anchor(anchor_sources)
    np.save(str(ds_dir / "singing_campplus_anchor.npy"), anchor.astype(np.float32))

    fcpe_m = torchfcpe.spawn_bundled_infer_model(device=device)
    min_sim = float(sg.get("campplus_min_sim", 0.68))
    max_jump = float(sg.get("max_f0_jump_rate", 0.025))
    max_flat = float(sg.get("max_voiced_flatness", 0.055))
    max_warm_cent = float(sg.get("warm_max_centroid_hz", 2700.0))
    sr_t = int(sg.get("sample_rate", 32000))

    kept_meta: List[Dict] = []
    drop_stats = {"too_quiet": 0, "low_sim": 0, "f0_jump": 0, "high_flatness": 0}
    clip_no = 0

    for bucket, files in [("warm", warm_dry), ("expressive", expr_dry)]:
        for f in files:
            segs = _slice_song_vocal(f, sr=sr_t)
            for seg in segs:
                pk = float(np.max(np.abs(seg)) + 1e-8)
                if pk < 0.025:
                    drop_stats["too_quiet"] += 1
                    continue
                if pk > 0.96:
                    seg = seg / pk * 0.94

                y16 = librosa.resample(seg, orig_sr=sr_t, target_sr=16000).astype(np.float32)
                tmp_w = wav32_dir / "_probe_tmp.wav"
                sf.write(str(tmp_w), seg, sr_t, subtype="PCM_16")
                sim = CamPlusVerifier.cosine(verifier.extract_embedding(tmp_w), anchor)
                tmp_w.unlink(missing_ok=True)
                if sim < min_sim:
                    drop_stats["low_sim"] += 1
                    continue

                wav_t = torch.from_numpy(y16).float().unsqueeze(0).unsqueeze(-1).to(device)
                with torch.no_grad():
                    f0 = fcpe_m.infer(wav_t, sr=16000, decoder_mode="local_argmax", threshold=0.006, f0_min=55, f0_max=1100, interp_uv=False)
                pit = f0.squeeze().cpu().numpy().astype(np.float32)
                voiced = pit > 60.0
                if int(np.sum(voiced)) < 80:
                    drop_stats["too_quiet"] += 1
                    continue

                midi = np.zeros_like(pit)
                midi[voiced] = 69.0 + 12.0 * np.log2(pit[voiced] / 440.0)
                both_v = voiced[:-1] & voiced[1:]
                jump_rate = float(np.mean(np.abs(midi[1:][both_v] - midi[:-1][both_v]) > 2.5)) if int(np.sum(both_v)) > 20 else 0.0
                if jump_rate > max_jump:
                    drop_stats["f0_jump"] += 1
                    continue

                rms_f = librosa.feature.rms(y=seg, frame_length=1024, hop_length=320)[0]
                act = rms_f >= max(float(np.percentile(rms_f, 80)) * 0.15, 0.005)
                flat = librosa.feature.spectral_flatness(y=seg, n_fft=1024, hop_length=320)[0]
                med_flat = float(np.median(flat[act])) if np.any(act) else float(np.median(flat))
                cent = librosa.feature.spectral_centroid(y=seg, sr=sr_t, n_fft=1024, hop_length=320)[0]
                med_cent = float(np.median(cent[act])) if np.any(act) else float(np.median(cent))
                if med_flat > max_flat:
                    drop_stats["high_flatness"] += 1
                    continue

                med_midi = float(np.median(midi[voiced]))
                p90_midi = float(np.percentile(midi[voiced], 90))
                high_ratio = float(np.mean(midi[voiced] >= 65.0))
                is_high_belt = (
                    (med_midi >= 64.5 or high_ratio >= 0.30 or p90_midi >= 70.0)
                    and jump_rate <= 0.015
                    and sim >= min_sim + 0.04
                    and med_flat <= 0.035
                )

                clip_no += 1
                stem = f"{bucket}_{clip_no:04d}"
                out_p = wav32_dir / f"{stem}.wav"
                sf.write(str(out_p), seg, sr_t, subtype="PCM_16")
                np.save(str(pitch_dir / f"{stem}.pit.npy"), pit)

                kept_meta.append(
                    {
                        "stem": stem,
                        "wav": str(out_p),
                        "bucket": bucket,
                        "source": f.name,
                        "campplus_sim": round(sim, 4),
                        "f0_jump_rate": round(jump_rate, 4),
                        "voiced_flatness": round(med_flat, 4),
                        "duration_s": round(len(seg) / float(sr_t), 2),
                        "centroid_hz": round(med_cent, 1),
                        "med_midi": round(med_midi, 2),
                        "p90_midi": round(p90_midi, 2),
                        "is_high_belt": bool(is_high_belt),
                    }
                )

    del fcpe_m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"  清洗汇总: 保留 {len(kept_meta)} 条 (高音强混精华 {sum(1 for r in kept_meta if r['is_high_belt'])} 条) | 剔除={drop_stats}")
    if not kept_meta:
        raise RuntimeError("清洗后无保留切片，请放宽阈值或检查素材音质。")

    # 3. 提取原生 50Hz Whisper-enc24 PPG（绝不提前 np.repeat！）+ 构建 50Hz 去重纯唱 FAISS 索引
    print("=== [3/4] 提取原生 50Hz Whisper-enc24 PPG 并构建 50Hz 去重纯唱 FAISS 索引 ===")
    pruned_w = _ensure_pruned_whisper(sovits_repo, dirs["cache"])
    sys.path.insert(0, str(sovits_repo))
    from whisper.audio import log_mel_spectrogram, pad_or_trim  # type: ignore
    from whisper.model import ModelDimensions, Whisper  # type: ignore

    ckpt = torch.load(str(pruned_w), map_location="cpu", weights_only=False)
    dims = ModelDimensions(**ckpt["dims"])
    w_model = Whisper(dims)
    del w_model.decoder
    del w_model.encoder.blocks[24:]
    w_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    w_model.eval().to(device)
    if device == "cuda":
        w_model = w_model.half()

    all_50hz: List[np.ndarray] = []
    warm_50hz: List[np.ndarray] = []
    for rec in kept_meta:
        stem = rec["stem"]
        pit = np.load(str(pitch_dir / f"{stem}.pit.npy"))
        y16, _ = librosa.load(rec["wav"], sr=16000, mono=True)
        expected_50 = math.ceil(len(pit) / 2.0)
        mel = log_mel_spectrogram(pad_or_trim(y16)).unsqueeze(0).to(device)
        if device == "cuda":
            mel = mel.half()
        with torch.no_grad():
            feat50 = w_model.encoder(mel).squeeze(0).float().cpu().numpy()[:expected_50]
        if len(feat50) < expected_50:
            feat50 = np.pad(feat50, ((0, expected_50 - len(feat50)), (0, 0)), mode="edge")
        feat50 = np.ascontiguousarray(feat50, dtype=np.float32)

        # CRITICAL: 磁盘必须保存原生 50Hz！vits/data_utils.py 会自行执行 np.repeat(ppg, 2, 0)！
        np.save(str(whisper_dir / f"{stem}.ppg.npy"), feat50)

        # V9: 仅将有声歌唱帧 (pit50 > 60Hz) 纳入 FAISS 索引，0% 混入静音/换气帧！
        pit50 = pit[0::2][: len(feat50)]
        v_mask = pit50 > 60.0
        v_feat = feat50[v_mask] if int(np.sum(v_mask)) >= 10 else feat50
        all_50hz.append(v_feat)
        if rec["centroid_hz"] <= max_warm_cent and rec["med_midi"] <= 66.0:
            warm_50hz.append(v_feat)

    del w_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _build_faiss_sq8(all_50hz, dirs["singing_models"] / "whisper_full_sq8.index", max_frames=int(sg.get("faiss_max_frames_full", 90000)))
    _build_faiss_sq8(warm_50hz or all_50hz, dirs["singing_models"] / "whisper_warm_sq8.index", max_frames=int(sg.get("faiss_max_frames_warm", 70000)))

    # 4. 提取真实 50Hz HuBERT-Soft (vec.npy) + 真实逐条 Speaker Embedding (spk.npy)
    # CRITICAL: so-vits-svc 5.0 的 prepare/preprocess_*.py 内部拼接 f"./{dataset_path}/{spks}"，
    # 传入绝对路径会变成 ".//abs/path" 导致 0 条提取！必须先软链到 data_svc 并传入相对路径 data_svc/...！
    print("=== [4/4] 提取真实 50Hz HuBERT-Soft (训练解耦) 与逐条 Speaker Embedding ===")
    train_real_hubert = bool(sg.get("train_with_real_hubert", True))
    _ensure_hubert_and_speaker(sovits_repo, dirs["cache"])
    data_svc = sovits_repo / "data_svc"
    if data_svc.is_symlink():
        data_svc.unlink()
    elif data_svc.exists():
        shutil.rmtree(data_svc)
    data_svc.mkdir(parents=True, exist_ok=True)
    for sub in ["waves-32k", "whisper", "hubert", "pitch", "speaker"]:
        os.symlink(str(ds_dir / sub), str(data_svc / sub))

    env = os.environ.copy()
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["MPLBACKEND"] = "Agg"

    if train_real_hubert:
        subprocess.run(
            [sys.executable, "prepare/preprocess_hubert.py", "-w", "data_svc/waves-32k", "-v", "data_svc/hubert"],
            cwd=str(sovits_repo),
            env=env,
            check=True,
        )
        for rec in kept_meta:
            stem = rec["stem"]
            n50 = np.load(str(whisper_dir / f"{stem}.ppg.npy")).shape[0]
            vp = hubert_dir / f"{stem}.vec.npy"
            va = np.load(str(vp))
            if len(va) != n50:
                va = va[:n50] if len(va) > n50 else np.pad(va, ((0, n50 - len(va)), (0, 0)), mode="edge")
                np.save(str(vp), np.ascontiguousarray(va, dtype=np.float32))
    else:
        for rec in kept_meta:
            stem = rec["stem"]
            n50 = np.load(str(whisper_dir / f"{stem}.ppg.npy")).shape[0]
            np.save(str(hubert_dir / f"{stem}.vec.npy"), np.zeros((n50, 256), dtype=np.float32))

    subprocess.run(
        [sys.executable, "prepare/preprocess_speaker.py", "data_svc/waves-32k", "data_svc/speaker"],
        cwd=str(sovits_repo),
        env=env,
        check=True,
    )

    clip_by_stem = {r["stem"]: r for r in kept_meta}
    all_spks, warm_spks = [], []
    for sp in sorted(spk_dir.glob("*.spk.npy")):
        st = sp.name.replace(".spk.npy", "")
        v = np.load(str(sp)).astype(np.float32)
        all_spks.append(v)
        info = clip_by_stem.get(st, {})
        if info.get("centroid_hz", 9999.0) <= max_warm_cent and info.get("med_midi", 99.0) <= 65.5:
            warm_spks.append(v)

    spk_all_out = dirs["singing_models"] / f"{voice_id}_all.spk.npy"
    spk_warm_out = dirs["singing_models"] / f"{voice_id}_warm.spk.npy"
    np.save(str(spk_all_out), np.mean(np.stack(all_spks, axis=0), axis=0).astype(np.float32))
    np.save(str(spk_warm_out), np.mean(np.stack(warm_spks or all_spks, axis=0), axis=0).astype(np.float32))

    report = {
        "voice_id": voice_id,
        "kept_clips": len(kept_meta),
        "high_belt_clips": sum(1 for r in kept_meta if r["is_high_belt"]),
        "drop_stats": drop_stats,
        "total_minutes": round(sum(r["duration_s"] for r in kept_meta) / 60.0, 2),
        "train_with_real_hubert": train_real_hubert,
        "ppg_rate_hz": 50,
        "whisper_full_index": str(dirs["singing_models"] / "whisper_full_sq8.index"),
        "whisper_warm_index": str(dirs["singing_models"] / "whisper_warm_sq8.index"),
        "spk_warm_npy": str(spk_warm_out),
        "spk_all_npy": str(spk_all_out),
        "clips": kept_meta,
    }
    report_p = ds_dir / "singing_dataset_report.json"
    report_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成！保留 {report['kept_clips']} 条 ({report['total_minutes']} min)，报告已保存至: {report_p}")


if __name__ == "__main__":
    main()
