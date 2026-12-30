#!/usr/bin/env python3
"""Muse Voice Forge — 永久离线中文语音合成 CLI（GPT-SoVITS v2Pro 丝滑连贯版）
专为 Meta Muse（2 vCPU / 8GB RAM / 零 GPU / 永久离线）及同类纯 CPU Linux AI 助手优化：
- cut0 整句一口气合成 + 自然呼吸气口微调器（消除异常句内长停顿）
- 内置 warm / happy / comfort / night 4 套零卡顿参考风格
- 自动处理 PyTorch weights_only 与 MPLBACKEND=Agg 隔离兼容
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")


def _load_torch_compat():
    import torch

    _orig_load = torch.serialization.load

    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_load(*args, **kwargs)

    torch.load = _patched_load
    return torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GSV_DIR = os.environ.get("GSV_DIR", os.path.join(BASE_DIR, "GPT-SoVITS"))

STYLE_PRESETS = {
    "warm":    {"temp": 0.86, "speed": 1.01, "top_k": 15, "top_p": 0.88, "aux": "story"},
    "happy":   {"temp": 0.92, "speed": 1.04, "top_k": 16, "top_p": 0.90, "aux": "warm"},
    "comfort": {"temp": 0.84, "speed": 0.99, "top_k": 14, "top_p": 0.87, "aux": "night"},
    "night":   {"temp": 0.82, "speed": 0.97, "top_k": 12, "top_p": 0.86, "aux": "comfort"},
    "playful": {"temp": 0.94, "speed": 1.03, "top_k": 18, "top_p": 0.91, "aux": "warm"},
    "story":   {"temp": 0.88, "speed": 1.01, "top_k": 15, "top_p": 0.89, "aux": "warm"},
}


def smooth_long_pauses(y, sr: int = 32000, max_pause_ms: int = 250, target_ms: int = 175):
    """自然呼吸气口微调器：仅将偶发 >250ms 异常句内死寂用 22ms 余弦淡入淡出收紧至自然 175ms，正常语流零修改。"""
    import librosa
    import numpy as np

    yt, _ = librosa.effects.trim(y, top_db=32)
    if len(yt) < int(sr * 0.5):
        return y
    hop = int(sr * 0.01)
    rms = librosa.feature.rms(y=yt, frame_length=int(sr * 0.025), hop_length=hop)[0]
    thr = max(float(np.percentile(rms, 85)) * 0.075, 0.0038)
    is_sil = rms < thr
    fade = int(0.022 * sr)
    pieces, cursor, idx, n = [], 0, 0, len(is_sil)
    while idx < n:
        if is_sil[idx]:
            j = idx
            while j < n and is_sil[j]:
                j += 1
            if (j - idx) * 10 > max_pause_ms and idx > 4 and j < n - 4:
                kh = int((target_ms / 2.0) / 1000.0 * sr)
                cl = min(len(yt), idx * hop + kh)
                cr = max(cl, j * hop - kh)
                if cr > cl + fade * 2:
                    pieces.append(yt[cursor:cl])
                    cursor = cr
            idx = j
        else:
            idx += 1
    pieces.append(yt[cursor:])
    out = pieces[0]
    for nxt in pieces[1:]:
        if len(out) > fade and len(nxt) > fade:
            w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade)))
            out = np.concatenate([out[:-fade], out[-fade:] * (1.0 - w) + nxt[:fade] * w, nxt[fade:]])
        else:
            out = np.concatenate([out, nxt])
    pad = int(0.06 * sr)
    return np.concatenate([np.zeros(pad, dtype=np.float32), out.astype(np.float32), np.zeros(pad, dtype=np.float32)])


def split_long_text(text: str, max_chars: int = 58) -> list[str]:
    """短于 58 字整句一口气合成（绝不按逗号切碎）；超长段落仅按句末标点合并分块。"""
    text = re.sub(r"\s+", " ", text.strip())
    if len(text) <= max_chars:
        return [text]
    sents = re.split(r"(?<=[。！？!?\n])", text)
    chunks, cur = [], ""
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if cur and len(cur) + len(s) > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = (cur + s) if cur else s
    if cur:
        chunks.append(cur)
    return chunks or [text]


def _resolve_default_weight(ext: str) -> str:
    manifest_p = os.path.join(BASE_DIR, "voice_manifest.json")
    if os.path.exists(manifest_p):
        m = json.load(open(manifest_p, encoding="utf-8"))
        key = "gpt_ckpt" if ext == ".ckpt" else "s2_ckpt"
        if m.get(key):
            cand = os.path.join(BASE_DIR, m[key])
            if os.path.exists(cand):
                return cand
    for fn in sorted(os.listdir(BASE_DIR)):
        if fn.endswith(ext):
            return os.path.join(BASE_DIR, fn)
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Muse Voice Forge 永久离线语音合成 CLI (GPT-SoVITS v2Pro)")
    parser.add_argument("text", nargs="?", help="要合成的中文文本")
    parser.add_argument("-o", "--output", default="output.mp3", help="输出路径 (.mp3 或 .wav)")
    parser.add_argument("--text-file", help="从文本文件读取")
    parser.add_argument("--style", choices=["warm", "happy", "comfort", "night", "playful", "story"], default="warm",
                        help="情绪风格: warm(暖心默认) / happy(元气开心) / comfort(温柔安慰) / night(深夜轻语) / playful(撒娇吐槽) / story(娓娓道来)")
    parser.add_argument("--lang", default="all_zh", help="文本语种 (默认 all_zh，可改 zh/en/ja/auto)")
    parser.add_argument("--speed", type=float, default=None, help="覆盖语速倍率")
    parser.add_argument("--temp", type=float, default=None, help="覆盖情感温度")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pause-smooth", action="store_true", help="关闭偶发长停顿自然收紧")
    parser.add_argument("--gpt", default="", help="GPT .ckpt 权重路径")
    parser.add_argument("--sovits", default="", help="SoVITS .pth 权重路径")
    parser.add_argument("--refs-dir", default=os.path.join(BASE_DIR, "refs"), help="4 套情绪参考目录")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "2")))
    args = parser.parse_args()

    text = args.text
    if args.text_file:
        text = open(args.text_file, encoding="utf-8").read().strip()
    if not text:
        print("Error: 请提供要合成的中文文本", file=sys.stderr)
        sys.exit(1)

    gpt_path = args.gpt or _resolve_default_weight(".ckpt")
    s2_path = args.sovits or _resolve_default_weight(".pth")
    if not os.path.exists(gpt_path) or not os.path.exists(s2_path):
        print(f"Error: 未找到权重文件 gpt={gpt_path} sovits={s2_path}", file=sys.stderr)
        sys.exit(1)

    import numpy as np
    import soundfile as sf

    torch = _load_torch_compat()
    gsv_dir = os.environ.get("GSV_DIR", GSV_DIR)
    sys.path.insert(0, gsv_dir)
    sys.path.insert(0, os.path.join(gsv_dir, "GPT_SoVITS"))

    torch.set_num_threads(max(1, args.threads))
    cwd_orig = os.getcwd()
    os.chdir(gsv_dir)
    pre_dir = os.path.join(gsv_dir, "GPT_SoVITS", "pretrained_models")
    os.makedirs(os.path.join(pre_dir, "fast_langdetect"), exist_ok=True)

    refs_meta_p = os.path.join(args.refs_dir, "refs_v7_meta.json")
    if not os.path.exists(refs_meta_p):
        refs_meta_p = os.path.join(args.refs_dir, "refs_meta.json")
    refs = json.load(open(refs_meta_p, encoding="utf-8"))
    style_key = args.style if args.style in refs else "warm"
    preset = STYLE_PRESETS[args.style]
    ref_audio = os.path.join(args.refs_dir, refs[style_key]["wav"])
    ref_text = refs[style_key]["text"]
    aux_key = preset["aux"] if preset["aux"] in refs else style_key
    aux_audio = os.path.join(args.refs_dir, refs[aux_key]["wav"])

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"

    t0 = time.time()
    from TTS_infer_pack.TTS import TTS, TTS_Config  # type: ignore

    tts = TTS(TTS_Config({
        "custom": {
            "device": device, "is_half": use_cuda, "version": "v2Pro",
            "t2s_weights_path": gpt_path, "vits_weights_path": s2_path,
            "cnhuhbert_base_path": os.path.join(pre_dir, "chinese-hubert-base"),
            "bert_base_path": os.path.join(pre_dir, "chinese-roberta-wwm-ext-large"),
        }
    }))
    if not use_cuda:
        for _attr in ("cnhuhbert_model", "bert_model", "t2s_model", "vits_model", "sv_model"):
            _m = getattr(tts, _attr, None)
            if _m is not None and hasattr(_m, "float"):
                _m.float()
    t_load = time.time() - t0

    t1 = time.time()
    chunks = split_long_text(text, max_chars=58)
    wav_parts = []
    sr_out = 32000
    for ch in chunks:
        sr_out, audio = next(tts.run({
            "text": ch, "text_lang": args.lang,
            "ref_audio_path": ref_audio,
            "aux_ref_audio_paths": [aux_audio] if os.path.exists(aux_audio) else [],
            "prompt_text": ref_text, "prompt_lang": args.lang,
            "top_k": preset["top_k"], "top_p": preset["top_p"],
            "temperature": args.temp if args.temp is not None else preset["temp"],
            "text_split_method": "cut0", "batch_size": 1,
            "speed_factor": args.speed if args.speed is not None else preset["speed"],
            "fragment_interval": 0.14,
            "seed": args.seed, "parallel_infer": False, "repetition_penalty": 1.30,
        }))
        af = audio.astype(np.float32) / 32768.0 if audio.dtype == np.int16 else audio.astype(np.float32)
        if not args.no_pause_smooth:
            af = smooth_long_pauses(af, sr_out, max_pause_ms=250, target_ms=175)
        wav_parts.append(af)

    if len(wav_parts) > 1:
        gap = np.zeros(int(0.18 * sr_out), dtype=np.float32)
        full = wav_parts[0]
        for p in wav_parts[1:]:
            full = np.concatenate([full, gap, p])
    else:
        full = wav_parts[0]

    pk = float(np.max(np.abs(full)) + 1e-9)
    if pk > 0.90:
        full = full * (0.90 / pk)
    dur = len(full) / sr_out
    t_gen = time.time() - t1

    out_path = args.output if os.path.isabs(args.output) else os.path.join(cwd_orig, args.output)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if out_path.lower().endswith(".wav"):
        sf.write(out_path, full, sr_out, subtype="PCM_16")
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        try:
            sf.write(tmp_wav, full, sr_out, subtype="PCM_16")
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp_wav, "-codec:a", "libmp3lame", "-b:a", "192k", out_path], check=True)
        finally:
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)

    print(f"OK | device={device} | style={args.style} | load={t_load:.2f}s | gen={t_gen:.2f}s | audio={dur:.2f}s | out={out_path}")


if __name__ == "__main__":
    main()
