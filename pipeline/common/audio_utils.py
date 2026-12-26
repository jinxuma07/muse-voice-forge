"""音频体检、句内停顿物理分析、余弦停顿压缩与双离线 ONNX 人声提纯工具。"""
from __future__ import annotations

import gc
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac"}


def list_audio_files(directory: str | Path) -> List[Path]:
    root = Path(directory)
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS)


def convert_to_wav(src: str | Path, dst: str | Path, sr: int = 44100, channels: int = 1) -> Path:
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(src),
            "-ar", str(sr),
            "-ac", str(channels),
            "-c:a", "pcm_s16le",
            str(dst_p),
        ],
        check=True,
    )
    return dst_p


def analyze_pause_and_spectrum(wav_path: str | Path, long_pause_ms: int = 250) -> Dict[str, float]:
    """对单条音频做物理静音率、长停顿次数、最长停顿(ms)、频谱质心(Hz)与粗略 SNR 体检。"""
    import librosa

    y, sr = librosa.load(str(wav_path), sr=32000, mono=True)
    yt, _ = librosa.effects.trim(y, top_db=32)
    if len(yt) < int(sr * 0.4):
        return {
            "duration_s": round(len(y) / sr, 3),
            "silence_ratio": 1.0,
            "long_pause_count": 0,
            "max_pause_ms": 0.0,
            "centroid_hz": 0.0,
            "snr_db": 0.0,
        }

    hop = int(sr * 0.01)  # 10ms 帧移
    rms = librosa.feature.rms(y=yt, frame_length=int(sr * 0.025), hop_length=hop)[0]
    thr = max(float(np.percentile(rms, 85)) * 0.075, 0.0038)
    is_sil = rms < thr

    n = len(is_sil)
    inner_sil = is_sil[4 : max(4, n - 4)]
    sil_ratio = float(np.mean(inner_sil)) if len(inner_sil) else 0.0

    long_cnt = 0
    max_ms = 0.0
    idx = 0
    while idx < n:
        if is_sil[idx]:
            j = idx
            while j < n and is_sil[j]:
                j += 1
            if idx > 4 and j < n - 4:
                dur_ms = (j - idx) * 10.0
                if dur_ms > max_ms:
                    max_ms = dur_ms
                if dur_ms > long_pause_ms:
                    long_cnt += 1
            idx = j
        else:
            idx += 1

    active_mask = rms >= thr
    centroid = librosa.feature.spectral_centroid(y=yt, sr=sr, hop_length=hop)[0]
    cent_hz = float(np.median(centroid[active_mask])) if np.any(active_mask) else float(np.median(centroid))

    sig_p = float(np.percentile(rms, 90)) + 1e-8
    noi_p = float(np.percentile(rms, 10)) + 1e-8
    snr_db = float(20.0 * np.log10(sig_p / noi_p))

    return {
        "duration_s": round(len(yt) / sr, 3),
        "silence_ratio": round(sil_ratio, 4),
        "long_pause_count": int(long_cnt),
        "max_pause_ms": round(max_ms, 1),
        "centroid_hz": round(cent_hz, 1),
        "snr_db": round(snr_db, 1),
    }


def split_and_compress_pauses(
    y: np.ndarray,
    sr: int,
    split_pause_ms: int = 360,
    compress_min_ms: int = 180,
    compress_target_ms: int = 125,
    min_clip_sec: float = 2.2,
    max_clip_sec: float = 10.5,
) -> List[np.ndarray]:
    """说话净集核心算法：>360ms 大停顿物理切分 + 180~360ms 思考顿用余弦平滑压缩至 125ms。"""
    import librosa

    yt, _ = librosa.effects.trim(y.astype(np.float32), top_db=32)
    if len(yt) < int(min_clip_sec * sr):
        return []

    hop = int(sr * 0.01)
    rms = librosa.feature.rms(y=yt, frame_length=int(sr * 0.025), hop_length=hop)[0]
    thr = max(float(np.percentile(rms, 85)) * 0.075, 0.0038)
    is_sil = rms < thr

    # 1. 在 > split_pause_ms 处切分为初始片段
    raw_segs: List[np.ndarray] = []
    start_sample = 0
    idx, n = 0, len(is_sil)
    while idx < n:
        if is_sil[idx]:
            j = idx
            while j < n and is_sil[j]:
                j += 1
            if (j - idx) * 10 >= split_pause_ms:
                cut_pt = int(((idx + j) / 2.0) * hop)
                seg = yt[start_sample:cut_pt]
                if len(seg) >= int(min_clip_sec * sr):
                    raw_segs.append(seg)
                start_sample = int(j * hop)
            idx = j
        else:
            idx += 1
    tail = yt[start_sample:]
    if len(tail) >= int(min_clip_sec * sr):
        raw_segs.append(tail)

    # 2. 对每段内部 180~360ms 的思考停顿执行 22ms 余弦淡入淡出压缩
    fade = int(0.022 * sr)
    cleaned: List[np.ndarray] = []
    for seg in raw_segs:
        seg, _ = librosa.effects.trim(seg, top_db=32)
        if len(seg) < int(min_clip_sec * sr):
            continue
        r2 = librosa.feature.rms(y=seg, frame_length=int(sr * 0.025), hop_length=hop)[0]
        t2 = max(float(np.percentile(r2, 85)) * 0.075, 0.0038)
        s2 = r2 < t2
        pieces, cursor, k, m = [], 0, 0, len(s2)
        while k < m:
            if s2[k]:
                j = k
                while j < m and s2[j]:
                    j += 1
                dur_ms = (j - k) * 10
                if dur_ms >= compress_min_ms and k > 3 and j < m - 3:
                    kh = int((compress_target_ms / 2.0) / 1000.0 * sr)
                    cl = min(len(seg), k * hop + kh)
                    cr = max(cl, j * hop - kh)
                    if cr > cl + fade * 2:
                        pieces.append(seg[cursor:cl])
                        cursor = cr
                k = j
            else:
                k += 1
        pieces.append(seg[cursor:])
        out = pieces[0]
        for nxt in pieces[1:]:
            if len(out) > fade and len(nxt) > fade:
                w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade)))
                out = np.concatenate([out[:-fade], out[-fade:] * (1.0 - w) + nxt[:fade] * w, nxt[fade:]])
            else:
                out = np.concatenate([out, nxt])

        dur = len(out) / sr
        if min_clip_sec <= dur <= max_clip_sec:
            pad = int(0.05 * sr)
            padded = np.concatenate([np.zeros(pad, dtype=np.float32), out.astype(np.float32), np.zeros(pad, dtype=np.float32)])
            cleaned.append(padded)
    return cleaned


def separate_vocals_and_dereverb(
    in_audio: str | Path,
    out_dry_wav: str | Path,
    sep_model_dir: str | Path,
    vocal_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    dereverb_model: str = "Reverb_HQ_By_FoxJoy.onnx",
    out_inst_wav: str | Path | None = None,
) -> Tuple[Path, Path | None]:
    """使用 audio-separator 执行人声分离 + 离线去混响提纯，返回 (dry_vocal, inst_or_none)。"""
    from audio_separator.separator import Separator

    sep_dir = Path(sep_model_dir)
    sep_dir.mkdir(parents=True, exist_ok=True)
    out_dry = Path(out_dry_wav)
    out_dry.parent.mkdir(parents=True, exist_ok=True)

    tmp_work = out_dry.parent / f".sep_tmp_{out_dry.stem}"
    if tmp_work.exists():
        shutil.rmtree(tmp_work)
    s1_dir = tmp_work / "s1"
    s2_dir = tmp_work / "s2"
    s1_dir.mkdir(parents=True, exist_ok=True)
    s2_dir.mkdir(parents=True, exist_ok=True)

    try:
        in_wav = convert_to_wav(in_audio, tmp_work / "in_44k.wav", sr=44100, channels=2)
        sep1 = Separator(output_dir=str(s1_dir), model_file_dir=str(sep_dir), output_format="WAV")
        sep1.load_model(vocal_model)
        out1 = sep1.separate(str(in_wav))
        voc_src = [s1_dir / f for f in out1 if "vocal" in f.lower()][0]
        inst_cands = [s1_dir / f for f in out1 if "vocal" not in f.lower()]
        if out_inst_wav and inst_cands:
            Path(out_inst_wav).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(inst_cands[0]), str(out_inst_wav))
        del sep1
        gc.collect()

        # 第二阶段去混响（优先使用高稳定 Reverb_HQ_By_FoxJoy.onnx）
        sep2 = Separator(output_dir=str(s2_dir), model_file_dir=str(sep_dir), output_format="WAV")
        try:
            sep2.load_model(dereverb_model)
        except Exception:
            sep2.load_model("Reverb_HQ_By_FoxJoy.onnx")
        out2 = sep2.separate(str(voc_src))
        dry_cands = [s2_dir / f for f in out2 if "no reverb" in f.lower() or "dry" in f.lower()]
        shutil.move(str(dry_cands[0] if dry_cands else s2_dir / out2[0]), str(out_dry))
        del sep2
        gc.collect()
    finally:
        shutil.rmtree(tmp_work, ignore_errors=True)

    return out_dry, Path(out_inst_wav) if out_inst_wav else None
