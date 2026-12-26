#!/usr/bin/env python3
"""唱歌净集与零 HuBERT Whisper-enc24 索引构建脚本：
1. 对 raw_singing_dir (主干温柔桶) 与 raw_singing_expressive_dir (可选高音/戏腔桶) 执行双离线人声分离 + 去混响提纯；
2. 切片为 3~10s，按阿里中文 CAM++ 显微清洗剔除低相似度/串音/杂音毒切片；
3. 按频谱质心执行防尖分流（区分 warm 主干桶与 expressive 张力桶），可选混入少量说话温柔锚点；
4. 提取裁剪版 Whisper-enc24 特征、FCPE F0、spk_warm.npy 并构建高保真 IVF256,SQ8 FAISS 检索索引。
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.common.audio_utils import (
    analyze_pause_and_spectrum,
    list_audio_files,
    separate_vocals_and_dereverb,
)
from pipeline.common.campplus_verifier import CamPlusVerifier
from pipeline.common.config_loader import load_config, resolve_device, voice_dirs

WHISPER_V2_URL = (
    "https://openaipublic.azureedge.net/main/whisper/models/"
    "81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524/large-v2.pt"
)


def _slice_song_vocal(wav_path: Path, sr: int = 32000, min_s: float = 3.0, max_s: float = 10.0) -> List[np.ndarray]:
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
            step = int(8.5 * sr)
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


def _build_faiss_sq8(feats_list: List[np.ndarray], out_index: Path, index_desc: str = "IVF256,SQ8") -> None:
    import faiss

    X = np.ascontiguousarray(np.concatenate(feats_list, axis=0), dtype=np.float32)
    dim = X.shape[1]
    nlist = min(256, max(16, len(X) // 40))
    desc = index_desc.replace("256", str(nlist)) if "256" in index_desc else index_desc
    idx = faiss.index_factory(dim, desc)
    idx.train(X)
    idx.add(X)
    faiss.write_index(idx, str(out_index))
    print(f"  已构建高保真索引 {out_index.name}: frames={len(X)}, dim={dim}, type={desc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="构建唱歌零 HuBERT 净集、Whisper-enc24 特征与 SQ8 索引")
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

    # 1. 双离线分离提纯
    if not args.skip_sep:
        print("=== [1/4] 双离线分离提纯（BS-RoFormer + Reverb_HQ_By_FoxJoy） ===")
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

    # 2. 切片 + CAM++ 显微清洗 + 质心防尖分流
    print("=== [2/4] 切片、CAM++ 显微清洗与频谱质心防尖分流 ===")
    ds_dir = dirs["singing_dataset"]
    wav32_dir = ds_dir / "waves-32k" / voice_id
    wav32_dir.mkdir(parents=True, exist_ok=True)

    verifier = CamPlusVerifier(cache_dir=dirs["cache"], device=device)
    anchor_sources = warm_dry if warm_dry else expr_dry
    anchor = verifier.build_anchor(anchor_sources)
    np.save(str(ds_dir / "singing_campplus_anchor.npy"), anchor.astype(np.float32))

    min_sim = float(sg.get("campplus_min_sim", 0.68))
    max_warm_cent = float(sg.get("warm_max_centroid_hz", 2650.0))
    sr_t = int(sg.get("sample_rate", 32000))

    kept_meta: List[Dict] = []
    dropped_sim = 0
    dropped_sharp = 0
    clip_no = 0

    for bucket, files in [("warm", warm_dry), ("expressive", expr_dry)]:
        for f in files:
            segs = _slice_song_vocal(f, sr=sr_t)
            for seg in segs:
                clip_no += 1
                out_p = wav32_dir / f"{bucket}_{clip_no:04d}.wav"
                sf.write(str(out_p), seg, sr_t, subtype="PCM_16")
                emb = verifier.extract_embedding(out_p)
                sim = CamPlusVerifier.cosine(emb, anchor)
                met = analyze_pause_and_spectrum(out_p)
                if sim < min_sim:
                    out_p.unlink(missing_ok=True)
                    dropped_sim += 1
                    continue
                if bucket == "warm" and met["centroid_hz"] > max_warm_cent:
                    out_p.unlink(missing_ok=True)
                    dropped_sharp += 1
                    continue
                kept_meta.append(
                    {
                        "wav": str(out_p),
                        "bucket": bucket,
                        "source": f.name,
                        "campplus_sim": round(sim, 4),
                        "duration_s": met["duration_s"],
                        "centroid_hz": met["centroid_hz"],
                    }
                )

    # 可选混入少量近麦说话净集作为低中音锚点（最多 6 分钟）
    speech_wavs = list_audio_files(dirs["speech_dataset"] / "wavs")
    talk_sec = 0.0
    for sw in speech_wavs:
        if talk_sec >= 360.0:
            break
        y, _ = librosa.load(str(sw), sr=sr_t, mono=True)
        clip_no += 1
        out_p = wav32_dir / f"talk_{clip_no:04d}.wav"
        sf.write(str(out_p), y.astype(np.float32), sr_t, subtype="PCM_16")
        dur = len(y) / sr_t
        talk_sec += dur
        kept_meta.append({"wav": str(out_p), "bucket": "talk", "source": sw.name, "campplus_sim": 1.0, "duration_s": round(dur, 2), "centroid_hz": 0.0})

    print(f"  清洗汇总: 保留 {len(kept_meta)} 条 | 剔除低CAM++ {dropped_sim} 条 | 剔除过尖 {dropped_sharp} 条")
    if not kept_meta:
        raise RuntimeError("清洗后无保留切片，请放宽阈值或检查素材音质。")

    # 3. 提取 Whisper-enc24 特征、零 HuBERT 占位、FCPE F0 与 spk_warm.npy
    print("=== [3/4] 提取裁剪版 Whisper-enc24 PPG、FCPE F0 与温润说话人向量 ===")
    import torch
    import torchfcpe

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

    fcpe_m = torchfcpe.spawn_bundled_infer_model(device=device)

    whisper_dir = ds_dir / "whisper" / voice_id
    pitch_dir = ds_dir / "pitch" / voice_id
    hubert_dir = ds_dir / "hubert" / voice_id
    for d in [whisper_dir, pitch_dir, hubert_dir]:
        d.mkdir(parents=True, exist_ok=True)

    warm_ppgs: List[np.ndarray] = []
    all_ppgs: List[np.ndarray] = []
    for rec in kept_meta:
        wp = Path(rec["wav"])
        stem = wp.stem
        y16, _ = librosa.load(str(wp), sr=16000, mono=True)
        n50 = math.ceil(len(y16) / 320.0)
        mel = log_mel_spectrogram(pad_or_trim(y16)).unsqueeze(0).to(device)
        if device == "cuda":
            mel = mel.half()
        with torch.no_grad():
            feat = w_model.encoder(mel).squeeze(0).float().cpu().numpy()[:n50]
            wav_t = torch.from_numpy(y16).float().unsqueeze(0).unsqueeze(-1).to(device)
            f0 = fcpe_m.infer(wav_t, sr=16000, decoder_mode="local_argmax", threshold=0.006, f0_min=50, f0_max=1100, interp_uv=False)
        ppg = np.repeat(feat, 2, axis=0).astype(np.float32)
        pit = f0.squeeze().cpu().numpy().astype(np.float32)
        vec_zero = np.zeros((len(ppg), 256), dtype=np.float32)

        np.save(str(whisper_dir / f"{stem}.ppg.npy"), ppg)
        np.save(str(pitch_dir / f"{stem}.pit.npy"), pit)
        np.save(str(hubert_dir / f"{stem}.vec.npy"), vec_zero)

        all_ppgs.append(ppg)
        if rec["bucket"] in ("warm", "talk"):
            warm_ppgs.append(ppg)

    del w_model, fcpe_m
    gc.collect()

    print("=== [4/4] 构建高保真 whisper_warm_sq8.index 并保存净集报告 ===")
    idx_type = str(sg.get("whisper_index_type", "IVF256,SQ8"))
    _build_faiss_sq8(warm_ppgs or all_ppgs, dirs["singing_models"] / "whisper_warm_sq8.index", idx_type)
    _build_faiss_sq8(all_ppgs, dirs["singing_models"] / "whisper_all_sq8.index", idx_type)

    # 256 维通用零均值单位说话人向量占位（正式训练时可由 so-vits-svc 5.0 的 preprocess_speaker.py 覆盖为真实 256 维 spk.npy）
    spk_out = dirs["singing_models"] / f"{voice_id}_warm.spk.npy"
    if not spk_out.exists():
        # 使用 CAM++ 锚点映射或交由 preprocess_speaker.py 生成真实 256 维 spk.npy
        spk_script = sovits_repo / "prepare" / "preprocess_speaker.py"
        if spk_script.exists():
            subprocess.run([sys.executable, str(spk_script), str(ds_dir / "waves-32k"), str(ds_dir / "speaker")], cwd=str(sovits_repo), check=False)
            spk_files = list((ds_dir / "speaker" / voice_id).glob("*.spk.npy"))
            if spk_files:
                warm_spks = [np.load(str(p)) for p in spk_files if p.name.startswith(("warm_", "talk_"))] or [np.load(str(p)) for p in spk_files]
                np.save(str(spk_out), np.mean(np.stack(warm_spks, axis=0), axis=0).astype(np.float32))

    report = {
        "voice_id": voice_id,
        "kept_clips": len(kept_meta),
        "dropped_low_campplus": dropped_sim,
        "dropped_too_sharp": dropped_sharp,
        "total_minutes": round(sum(r["duration_s"] for r in kept_meta) / 60.0, 2),
        "buckets": {b: sum(1 for r in kept_meta if r["bucket"] == b) for b in ("warm", "expressive", "talk")},
        "whisper_warm_index": str(dirs["singing_models"] / "whisper_warm_sq8.index"),
        "spk_warm_npy": str(spk_out),
    }
    report_p = ds_dir / "singing_dataset_report.json"
    report_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"完成！唱歌净集报告已保存至: {report_p}")


if __name__ == "__main__":
    main()
