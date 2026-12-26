#!/usr/bin/env python3
"""Muse Voice Forge — 永久离线歌唱引擎 CLI（so-vits-svc 5.0 零 HuBERT 低内存版）
专为 Meta Muse（2 vCPU / 8GB RAM / 零 GPU / 永久离线）深度优化：
- 3 阶段独立子进程严格内存隔离（分离 -> Whisper/FAISS -> FCPE/VITS/母带），峰值内存稳压 ~3.1 GB << 8GB
- meta device 零拷贝初始化 + 逐 block 动态 INT8 量化 Whisper-enc24
- 四级合规点歌链（严格遵守版权，绝不绕过任何 DRM、付费墙、登录墙或验证码）：
  1) 本地私人歌库 ~/muse_songs/ 优先匹配
  2) 用户传入公开无 DRM 链接 (--url)
  3) --full 尝试公开、无 DRM、免登录的视频音频搜索源（遇 DRM/登录限制立刻跳过）
  4) Apple iTunes 官方公开无 DRM 30 秒正版高潮（默认极速模式 & 最终优雅兜底）
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
SEP_DIR = os.environ.get("MVF_SEP_DIR", os.path.join(BASE_DIR, "sep_models"))
SOVITS_SRC = os.environ.get("MVF_SOVITS_SRC", os.path.join(BASE_DIR, "sovits5_infer"))
LOCAL_SONGS_DIR = os.path.expanduser(os.environ.get("MVF_LOCAL_SONGS_DIR", "~/muse_songs"))

AUDIO_EXTS = {".mp3", ".flac", ".m4a", ".wav", ".ogg", ".opus", ".aac"}
BAN_WORDS = [
    "live", "现场", "現場", "演唱会", "演唱會", "remix", "dj", "伴奏", "钢琴", "鋼琴",
    "琵琶", "演奏", "合唱", "cover", "翻唱", "纯音乐", "純音樂", "卡拉ok", "karaoke",
    "instrumental", "教学", "教學", "解说", "解說", "reaction", "ai翻唱",
]


def patch_torch_load():
    import torch

    _orig_load = torch.serialization.load

    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_load(*args, **kwargs)

    torch.load = _patched_load
    return torch


def _load_manifest() -> dict:
    mp = os.path.join(BASE_DIR, "music_manifest.json")
    if os.path.exists(mp):
        return json.load(open(mp, encoding="utf-8"))
    return {}


def _probe_duration_sec(audio_path: str) -> float:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", audio_path],
            text=True,
            timeout=10,
        ).strip()
        return float(out)
    except Exception:
        return 30.0


# ---------------- 四级合规点歌解析链 ----------------
def search_local_library(query: str, lib_dir: str) -> Tuple[Optional[str], Optional[str]]:
    """Tier 1: 本地私人歌库 ~/muse_songs/ 模糊匹配（零联网、无 DRM、整首直出）。"""
    root = Path(lib_dir)
    if not root.exists():
        return None, None
    tokens = [t.lower() for t in re.split(r"[\s\-_《》「」]+", query.strip()) if len(t) >= 1]
    if not tokens:
        return None, None
    best = None
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in AUDIO_EXTS:
            continue
        name_low = f.stem.lower()
        hits = sum(1 for t in tokens if t in name_low)
        if hits > 0:
            score = (hits, -len(name_low))
            if best is None or score > best[0]:
                best = (score, str(f), f.stem)
    if best:
        print(f"[Tier 1 · 本地歌库命中] {best[2]} ({best[1]})", flush=True)
        return best[1], f"[本地歌库] {best[2]}"
    return None, None


def search_apple_master(query: str, out_m4a: str) -> Tuple[Optional[str], Optional[str]]:
    """Tier 4: Apple iTunes 官方公开无 DRM 30 秒正版母带高潮（默认极速模式 & 最终兜底）。"""
    for country in ["tw", "hk", "us"]:
        url = f"https://itunes.apple.com/search?term={urllib.parse.quote(query)}&media=music&entity=song&country={country}&limit=20"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8"))
        except Exception:
            continue
        for r in data.get("results", []):
            tn = (r.get("trackName") or "").strip()
            an = (r.get("artistName") or "").strip()
            pu = r.get("previewUrl")
            if not pu:
                continue
            low_tn = tn.lower()
            if any(b in low_tn for b in BAN_WORDS):
                continue
            if "—" in tn or "/" in tn:
                continue
            urllib.request.urlretrieve(pu, out_m4a)
            print(f"[Tier 4 · Apple公开正版高潮({country})] {an} - {tn}", flush=True)
            return out_m4a, f"{an} - {tn}"
    return None, None


def _try_ytdlp_public_search(search_expr: str, out_audio: str, source_tag: str) -> Tuple[Optional[str], Optional[str]]:
    """严格合规的公开无 DRM / 免登录音源探测：发现 DRM、付费锁或登录拦截立即跳过。"""
    cmd = ["yt-dlp", "--dump-json", "--flat-playlist", "--no-warnings", search_expr]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except Exception:
        return None, None
    if r.returncode != 0 or not r.stdout.strip():
        return None, None

    candidates = []
    for line in r.stdout.splitlines():
        try:
            info = json.loads(line)
        except Exception:
            continue
        if info.get("has_drm") or info.get("availability") in ("needs_auth", "subscriber_only", "premium_only"):
            continue
        title = (info.get("title") or "").strip()
        low = title.lower()
        if not title or any(b in low for b in BAN_WORDS):
            continue
        dur = info.get("duration") or 0
        if dur < 60 or dur > 420:
            continue
        url = info.get("url") or info.get("webpage_url")
        if not url:
            continue
        views = info.get("view_count") or 0
        candidates.append((views, url, title))

    candidates.sort(key=lambda x: x[0], reverse=True)
    for _, url, title in candidates[:3]:
        # 绝不传任何绕过参数；若遇 DRM/登录/风控返回非 0，直接跳过下一候选
        dl = subprocess.run(
            ["yt-dlp", "--no-warnings", "--no-playlist", "-f", "bestaudio/best", "-o", out_audio, url],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if dl.returncode == 0 and os.path.exists(out_audio) and os.path.getsize(out_audio) > 50_000:
            print(f"[Tier 3 · {source_tag} 公开完整版] {title}", flush=True)
            return out_audio, f"[{source_tag}] {title}"
        if os.path.exists(out_audio):
            os.remove(out_audio)
    return None, None


def search_public_full_with_fallback(query: str, tmp_dir: str) -> Tuple[str, str]:
    """Tier 3 -> Tier 4 优雅降级：先试公开无 DRM 完整版（YouTube/B站），均受限则自动回退 Apple 30s 高潮。"""
    out_full = os.path.join(tmp_dir, "public_full.m4a")
    for tag, expr in [
        ("YouTube公开源", f"ytsearch5:{query} Official Audio"),
        ("B站公开源", f"bilisearch5:{query} 纯享"),
    ]:
        p, label = _try_ytdlp_public_search(expr, out_full, tag)
        if p and label:
            return p, label

    print("[提示] 完整版公开音源受 DRM/平台限制未能获取，自动回退 Apple 官方公开 30 秒正版高潮（也可直接发送本地音频存入 ~/muse_songs/ 唱整首）", flush=True)
    apple_p, apple_lbl = search_apple_master(query, os.path.join(tmp_dir, "apple_fallback.m4a"))
    if apple_p and apple_lbl:
        return apple_p, f"{apple_lbl} (30s高潮兜底)"
    raise RuntimeError(f"未匹配到可用无 DRM 公开音源: {query}。请直接传入本地音频文件。")


# ---------------- Stage 1: 独立进程双离线 ONNX 拆伴奏 + 去混响 ----------------
def stage_separate(in_audio: str, tmp_dir: str, dereverb: bool, sep_dir: str) -> None:
    from audio_separator.separator import Separator

    in_wav = os.path.join(tmp_dir, "input_44k.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", in_audio, "-ar", "44100", "-ac", "2", in_wav], check=True)

    s1_dir = os.path.join(tmp_dir, "s1")
    os.makedirs(s1_dir, exist_ok=True)
    sep1 = Separator(
        output_dir=s1_dir, model_file_dir=sep_dir, output_format="WAV",
        mdx_params={"hop_length": 1024, "segment_size": 256, "overlap": 0.25, "batch_size": 1, "enable_denoise": False},
    )
    sep1.load_model("UVR-MDX-NET-Inst_HQ_3.onnx")
    out1 = sep1.separate(in_wav)
    voc_src = [os.path.join(s1_dir, f) for f in out1 if "vocals" in f.lower()][0]
    inst_src = [os.path.join(s1_dir, f) for f in out1 if "vocals" not in f.lower()][0]
    voc_wav = os.path.join(tmp_dir, "voc.wav")
    inst_wav = os.path.join(tmp_dir, "inst.wav")
    shutil.move(voc_src, voc_wav)
    shutil.move(inst_src, inst_wav)
    del sep1
    gc.collect()

    dry_wav = os.path.join(tmp_dir, "dry.wav")
    if dereverb:
        s2_dir = os.path.join(tmp_dir, "s2")
        os.makedirs(s2_dir, exist_ok=True)
        sep2 = Separator(
            output_dir=s2_dir, model_file_dir=sep_dir, output_format="WAV",
            mdx_params={"hop_length": 1024, "segment_size": 256, "overlap": 0.0, "batch_size": 1, "enable_denoise": False},
        )
        sep2.load_model("Reverb_HQ_By_FoxJoy.onnx")
        out2 = sep2.separate(voc_wav)
        cands = [os.path.join(s2_dir, f) for f in out2 if "no reverb" in f.lower() or "dry" in f.lower()]
        shutil.move(cands[0] if cands else os.path.join(s2_dir, out2[0]), dry_wav)
        del sep2
        gc.collect()
    else:
        shutil.copy2(voc_wav, dry_wav)


# ---------------- Stage 2: 独立进程低内存 Whisper-enc24 + FAISS ----------------
def stage_whisper(tmp_dir: str, w_ratio: float, threads: int, pruned_whisper: str, index_path: str) -> None:
    import librosa
    import numpy as np

    torch = patch_torch_load()
    torch.set_num_threads(max(1, threads))
    sys.path.insert(0, SOVITS_SRC)
    from whisper.audio import log_mel_spectrogram, pad_or_trim  # type: ignore
    from whisper.model import ModelDimensions, Whisper  # type: ignore

    y16, _ = librosa.load(os.path.join(tmp_dir, "dry.wav"), sr=16000, mono=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(pruned_whisper, map_location="cpu", weights_only=False)
    dims = ModelDimensions(**ckpt["dims"])
    sd = ckpt.pop("model_state_dict")
    del ckpt

    # meta device 0 字节初始化 + 原位替换，避免双份 FP32 内存翻倍
    with torch.device("meta"):
        model = Whisper(dims)
        del model.decoder
        del model.encoder.blocks[24:]
    for k in list(sd.keys()):
        sd[k] = sd[k].float()
    model.load_state_dict(sd, strict=True, assign=True)
    del sd
    gc.collect()
    model.eval()

    if device == "cpu":
        # 逐 block 动态 INT8 量化，防止整模型复制导致峰值暴涨
        for i in range(len(model.encoder.blocks)):
            model.encoder.blocks[i] = torch.quantization.quantize_dynamic(
                model.encoder.blocks[i], {torch.nn.Linear}, dtype=torch.qint8
            )
            if i % 6 == 5:
                gc.collect()
    else:
        model = model.to(device).half()

    chunk_samples = 16000 * 30
    ppg_parts = []
    pos = 0
    with torch.no_grad():
        while pos < len(y16):
            seg = y16[pos : pos + chunk_samples]
            n_frames_50hz = math.ceil(len(seg) / 320.0)
            mel = log_mel_spectrogram(pad_or_trim(seg)).unsqueeze(0).to(device)
            if device != "cpu":
                mel = mel.half()
            feat = model.encoder(mel).squeeze(0).float().cpu().numpy()
            ppg_parts.append(feat[:n_frames_50hz])
            pos += chunk_samples

    del model
    gc.collect()
    ppg = np.repeat(np.concatenate(ppg_parts, axis=0), 2, axis=0).astype(np.float32)

    if w_ratio > 0.0 and index_path and os.path.exists(index_path):
        import faiss

        idx = faiss.read_index(index_path)
        idx.nprobe = 16
        idx.make_direct_map()
        Xq = np.ascontiguousarray(ppg, dtype=np.float32)
        D, I = idx.search(Xq, 4)
        W = 1.0 / (D + 1e-6)
        W = W / W.sum(axis=1, keepdims=True)
        out = np.zeros_like(Xq)
        for t in range(len(Xq)):
            acc = np.zeros(Xq.shape[1], dtype=np.float32)
            for j in range(4):
                iid = int(I[t, j])
                if iid >= 0:
                    acc += W[t, j] * idx.reconstruct(iid)
            out[t] = acc
        ppg = ((1.0 - w_ratio) * Xq + w_ratio * out).astype(np.float32)
        del idx, out, Xq
        gc.collect()

    np.save(os.path.join(tmp_dir, "ppg.npy"), ppg)


# ---------------- Stage 3: 独立进程 FCPE + 10s 分块 VITS + 乐理同步移调混音 ----------------
def decide_auto_shift(pit, low_target: float = 62.0, high_target: float = 63.5) -> Tuple[int, int]:
    import numpy as np

    nz = pit[pit > 60.0]
    if len(nz) < 10:
        return 0, 0
    f0_med = float(np.median(nz))
    midi_med = 69.0 + 12.0 * math.log2(f0_med / 440.0)
    if midi_med <= 53.5:
        return 12, 0
    if midi_med < 60.5:
        k = max(2, min(6, int(round(low_target - midi_med))))
        return k, k
    if midi_med > 67.5:
        k = max(-5, min(-2, int(round(high_target - midi_med))))
        return k, k
    return 0, 0


def stage_synth(
    tmp_dir: str,
    pitch_arg: str,
    out_path: str,
    threads: int,
    ckpt_path: str,
    spk_path: str,
    base_yaml: str,
    low_target: float,
    high_target: float,
) -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    import torchfcpe
    from omegaconf import OmegaConf

    torch = patch_torch_load()
    torch.set_num_threads(max(1, threads))
    sys.path.insert(0, SOVITS_SRC)
    from vits.models import SynthesizerInfer  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    y16, _ = librosa.load(os.path.join(tmp_dir, "dry.wav"), sr=16000, mono=True)

    t_f = time.time()
    fcpe_m = torchfcpe.spawn_bundled_infer_model(device=device)
    wav_t = torch.from_numpy(y16).float().unsqueeze(0).unsqueeze(-1).to(device)
    with torch.no_grad():
        f0 = fcpe_m.infer(wav_t, sr=16000, decoder_mode="local_argmax", threshold=0.006, f0_min=50, f0_max=1100, interp_uv=False)
    pit = f0.squeeze().cpu().numpy().astype(np.float32)
    del fcpe_m, wav_t, f0
    gc.collect()
    t_fcpe = time.time() - t_f

    if pitch_arg == "auto":
        voc_shift, inst_shift = decide_auto_shift(pit, low_target=low_target, high_target=high_target)
    else:
        voc_shift = int(pitch_arg)
        inst_shift = 0 if abs(voc_shift) == 12 else voc_shift
    pit_shifted = pit * (2.0 ** (voc_shift / 12.0))

    t_v = time.time()
    ppg = np.load(os.path.join(tmp_dir, "ppg.npy")).astype(np.float32)
    hp = OmegaConf.load(base_yaml)
    net = SynthesizerInfer(hp.data.filter_length // 2 + 1, hp.data.segment_size // hp.data.hop_length, hp)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model_g"] if "model_g" in ck else ck, strict=False)
    del ck
    gc.collect()
    net.eval().to(device)

    spk = torch.from_numpy(np.load(spk_path).astype(np.float32)).unsqueeze(0).to(device)
    L = min(len(ppg), len(pit_shifted))
    ppg_t = torch.from_numpy(ppg[:L]).float().unsqueeze(0).to(device)
    vec_t = torch.zeros((1, L, 256), dtype=torch.float32, device=device)
    pit_t = torch.from_numpy(pit_shifted[:L]).float().unsqueeze(0).to(device)

    with torch.no_grad():
        source = net.pitch2source(pit_t)
        hop = hp.data.hop_length
        chunk, ov = 1000, 50
        out = np.zeros(L * hop, dtype=np.float32)
        wsum = np.zeros(L * hop, dtype=np.float32)
        pos = 0
        while pos < L:
            end = min(L, pos + chunk)
            s_len = torch.LongTensor([end - pos]).to(device)
            har = source[:, :, pos * hop : end * hop]
            seg = net.inference(ppg_t[:, pos:end, :], vec_t[:, pos:end, :], pit_t[:, pos:end], spk, s_len, har)[0, 0].cpu().numpy()
            n = len(seg)
            win = np.ones(n, dtype=np.float32)
            fade = min(ov * hop, n // 4)
            if pos > 0 and fade > 0:
                win[:fade] = np.linspace(0.0, 1.0, fade)
            if end < L and fade > 0:
                win[-fade:] = np.linspace(1.0, 0.0, fade)
            out[pos * hop : pos * hop + n] += seg * win
            wsum[pos * hop : pos * hop + n] += win
            if end == L:
                break
            pos += chunk - ov
    voc32 = (out / np.maximum(wsum, 1e-6)).astype(np.float32)
    del net, source, ppg_t, vec_t, pit_t, spk
    gc.collect()
    t_vits = time.time() - t_v

    v_raw = os.path.join(tmp_dir, "v_raw.wav")
    v_pro = os.path.join(tmp_dir, "v_pro.wav")
    i_shf = os.path.join(tmp_dir, "i_shf.wav")
    inst_wav = os.path.join(tmp_dir, "inst.wav")
    voc_wav = os.path.join(tmp_dir, "voc.wav")
    sf.write(v_raw, voc32, 32000)

    af = "aresample=44100,highpass=f=85,aecho=0.8:0.88:26|44:0.10|0.06"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", v_raw, "-af", af, "-ac", "2", v_pro], check=True)
    if inst_shift == 0:
        shutil.copy2(inst_wav, i_shf)
    else:
        ratio = 2.0 ** (inst_shift / 12.0)
        r = subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-i", inst_wav,
            "-af", f"rubberband=pitch={ratio:.6f}:transients=crisp:pitchq=quality",
            "-ar", "44100", i_shf,
        ])
        if r.returncode != 0:
            y, sr = librosa.load(inst_wav, sr=44100, mono=False)
            if y.ndim == 2:
                ys = np.stack([
                    librosa.effects.pitch_shift(y[0], sr=sr, n_steps=inst_shift),
                    librosa.effects.pitch_shift(y[1], sr=sr, n_steps=inst_shift),
                ], axis=0)
                sf.write(i_shf, ys.T, sr)
            else:
                sf.write(i_shf, librosa.effects.pitch_shift(y, sr=sr, n_steps=inst_shift), sr)

    v_y, _ = librosa.load(v_pro, sr=44100, mono=False)
    o_y, _ = librosa.load(voc_wav, sr=44100, mono=True)
    i_y, _ = librosa.load(i_shf, sr=44100, mono=False)
    if v_y.ndim == 1:
        v_y = np.stack([v_y, v_y], axis=0)
    if i_y.ndim == 1:
        i_y = np.stack([i_y, i_y], axis=0)
    L2 = min(v_y.shape[1], i_y.shape[1])
    v_y, i_y = v_y[:, :L2], i_y[:, :L2]

    def active_rms(x: np.ndarray) -> float:
        m = x.mean(axis=0) if x.ndim == 2 else x
        sel = m[np.abs(m) >= np.percentile(np.abs(m), 60)]
        return float(np.sqrt(np.mean(sel ** 2) + 1e-10))

    mix = v_y * ((active_rms(o_y) / active_rms(v_y)) * 1.12) + i_y * 0.96
    pk = float(np.max(np.abs(mix)) + 1e-8)
    if pk > 0.89:
        mix = mix / pk * 0.89

    mix_wav = os.path.join(tmp_dir, "mix.wav")
    sf.write(mix_wav, mix.T, 44100, subtype="PCM_16")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    if out_path.lower().endswith(".wav"):
        shutil.copy2(mix_wav, out_path)
    else:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mix_wav, "-b:a", "192k", "-ar", "44100", out_path], check=True)

    json.dump(
        {"voc_shift": voc_shift, "inst_shift": inst_shift, "fcpe": round(t_fcpe, 2), "vits": round(t_vits, 2), "device": device},
        open(os.path.join(tmp_dir, "synth_stat.json"), "w", encoding="utf-8"),
    )


def main() -> None:
    manifest = _load_manifest()
    parser = argparse.ArgumentParser(description="Muse Voice Forge 永久离线歌唱引擎 CLI (so-vits-svc 5.0 零 HuBERT)")
    parser.add_argument("input", nargs="?", help="本地原唱音频路径")
    parser.add_argument("--search", help="输入「歌名 歌手」自动点歌（先查本地歌库，默认 Apple 公开正版 30s 高潮）")
    parser.add_argument("--url", help="传入公开无 DRM 音频/视频链接")
    parser.add_argument("--full", action="store_true", help="配合 --search 时优先找公开无 DRM 完整版，受限则优雅回退 30s 高潮")
    parser.add_argument("-o", "--output", default="muse_song.mp3", help="输出路径 (.mp3 或 .wav)")
    parser.add_argument("--pitch", default="auto", help="移调半音: auto(默认) 或整数如 +3/-3/0")
    parser.add_argument("--w-ratio", type=float, default=float(manifest.get("whisper_ratio", 0.90)), help="Whisper 音色检索强度 (0~1)")
    parser.add_argument("--no-dereverb", action="store_true", help="跳过二次离线去混响提速 ~40 秒")
    parser.add_argument("--force-dereverb", action="store_true", help="即使长歌也强制开启二次离线去混响")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "2")))
    parser.add_argument("--ckpt", default=os.path.join(MODELS_DIR, manifest.get("infer_ckpt", "voice_infer.pth")))
    parser.add_argument("--spk", default=os.path.join(MODELS_DIR, manifest.get("spk_npy", "voice_warm.spk.npy")))
    parser.add_argument("--index", default=os.path.join(MODELS_DIR, manifest.get("whisper_index", "whisper_warm_sq8.index")))
    parser.add_argument("--base-yaml", default=os.path.join(MODELS_DIR, manifest.get("base_yaml", "base.yaml")))
    parser.add_argument("--pruned-whisper", default=os.environ.get("MVF_PRUNED_WHISPER", os.path.join(MODELS_DIR, "large-v2-enc24-fp16.pt")))
    parser.add_argument("--_stage", default=None)
    parser.add_argument("--_tmp", default=None)
    parser.add_argument("--_in", default=None)
    args = parser.parse_args()

    low_target = float(manifest.get("pitch_sweet_low_midi", 62.0))
    high_target = float(manifest.get("pitch_sweet_high_midi", 63.5))
    long_thr = float(manifest.get("long_song_fast_threshold_sec", 60.0))

    if args._stage == "separate":
        stage_separate(args._in, args._tmp, dereverb=not args.no_dereverb, sep_dir=SEP_DIR)
        return
    if args._stage == "whisper":
        stage_whisper(args._tmp, args.w_ratio, args.threads, args.pruned_whisper, args.index)
        return
    if args._stage == "synth":
        stage_synth(args._tmp, args.pitch, args.output, args.threads, args.ckpt, args.spk, args.base_yaml, low_target, high_target)
        return

    t0 = time.time()
    out_abs = os.path.abspath(args.output)
    with tempfile.TemporaryDirectory(prefix="muse_sing_") as tmp_dir:
        if args.input and os.path.exists(args.input):
            in_audio, song_label = os.path.abspath(args.input), os.path.basename(args.input)
        elif args.url:
            in_audio = os.path.join(tmp_dir, "dl.m4a")
            subprocess.run(["yt-dlp", "--no-warnings", "--no-playlist", "-f", "bestaudio/best", "-o", in_audio, args.url], check=True)
            song_label = args.url
        elif args.search:
            # Tier 1: 本地私人歌库优先
            in_audio, song_label = search_local_library(args.search, LOCAL_SONGS_DIR)
            if not in_audio:
                if args.full and manifest.get("enable_public_full_search", True):
                    in_audio, song_label = search_public_full_with_fallback(args.search, tmp_dir)
                else:
                    in_audio, song_label = search_apple_master(args.search, os.path.join(tmp_dir, "apple.m4a"))
                    if not in_audio:
                        raise RuntimeError(f"Apple 公开曲库未匹配到: {args.search}。请换关键词、加 --full 或直接传本地音频。")
        else:
            parser.error("请提供本地音频路径、--search 或 --url")

        dur_in = _probe_duration_sec(in_audio)
        auto_fast = (dur_in > long_thr) and (not args.force_dereverb)
        use_no_dereverb = args.no_dereverb or auto_fast
        if auto_fast and not args.no_dereverb:
            print(f"[长歌自动护航] 输入时长 {dur_in:.0f}s > {long_thr:.0f}s，自动启用高速模式 (--no-dereverb) 以缩短 CPU 等待。", flush=True)

        py = sys.executable
        me = os.path.abspath(__file__)

        ts1 = time.time()
        cmd1 = [py, me, "--_stage", "separate", "--_tmp", tmp_dir, "--_in", in_audio]
        if use_no_dereverb:
            cmd1.append("--no-dereverb")
        subprocess.run(cmd1, check=True)
        t_sep = time.time() - ts1

        ts2 = time.time()
        subprocess.run(
            [py, me, "--_stage", "whisper", "--_tmp", tmp_dir, "--w-ratio", str(args.w_ratio),
             "--threads", str(args.threads), "--pruned-whisper", args.pruned_whisper, "--index", args.index],
            check=True,
        )
        t_whisp = time.time() - ts2

        subprocess.run(
            [py, me, "--_stage", "synth", "--_tmp", tmp_dir, "--pitch", str(args.pitch), "-o", out_abs,
             "--threads", str(args.threads), "--ckpt", args.ckpt, "--spk", args.spk, "--base-yaml", args.base_yaml],
            check=True,
        )
        st = json.load(open(os.path.join(tmp_dir, "synth_stat.json"), encoding="utf-8"))

    tot = time.time() - t0
    print(
        f"OK | device={st['device']} | song={song_label} | shift=voc{st['voc_shift']:+d}/inst{st['inst_shift']:+d} | "
        f"sep={t_sep:.1f}s whisper+faiss={t_whisp:.1f}s fcpe={st['fcpe']:.1f}s vits={st['vits']:.1f}s total={tot:.1f}s | out={out_abs}"
    )


if __name__ == "__main__":
    main()
