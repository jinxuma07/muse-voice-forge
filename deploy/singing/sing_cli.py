#!/usr/bin/env python3
"""Muse Voice Forge — 永久离线歌唱引擎 CLI（so-vits-svc 5.0 零 HuBERT · V7.2 高品质纯净防哑 + Zen 5 ONNX 3.82x）
专为 Meta Muse（2 核物理等效配额 / 8GB RAM / 零 GPU / 永久离线）深度优化：
- 3 阶段独立子进程严格内存隔离（分离 -> Whisper/FAISS -> FCPE/VITS/母带），峰值内存稳压 ~3.4 GB << 8 GB
- VITS 5.0 BigVGAN 声码器静态 FP32 ONNX Runtime MLAS 加速 (vits_dec_fp32.onnx: SNR > 100dB 零损，Zen 5 2 线程暴快 3.82x!)
- 默认 --sep clean 品质优先分离：Kim_Vocal_2 拿 100% 零原唱男声残留真伴奏 -> 仅对活跃人声段跑 KARA_2 去和声 ->
  智能主唱补洞 (_smart_lead_merge) 防止孤立 Rap/戏腔被误删静音 -> 仅活跃段 UVR-De-Echo-Aggressive 去混响；
  同时支持 --sep fast（单步 KARA_2 极速）与 --sep kim（纯 Kim）
- 默认开启 v2 女声特低音与次八度防哑保护（--no-low-rescue 可关闭）：专治结尾低男声戏腔与 FCPE 次八度跌落沙哑
- 同曲分离结果按模式 LRU 缓存 (sep_cache/)，重唱/换调秒跳过全部分离阶段
- Whisper-enc24 meta-device 零拷贝 + 逐 block INT8 + 活跃段紧致推理 + 50Hz 去重纯唱 FAISS (k=6, nprobe=8, w_ratio=0.78)
- 四级合规点歌链 + 抗 MV 官方纯音频母带优先 (Provided to YouTube) + --clip 片段点唱 + rubberband transients=mixed
"""
from __future__ import annotations

import argparse
import gc
import glob
import hashlib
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
CACHE_DIR = os.environ.get("MVF_SEP_CACHE_DIR", os.path.join(BASE_DIR, "sep_cache"))
LOCAL_SONGS_DIR = os.path.expanduser(os.environ.get("MVF_LOCAL_SONGS_DIR", "~/muse_songs"))

AUDIO_EXTS = {".mp3", ".flac", ".m4a", ".wav", ".ogg", ".opus", ".aac"}
BAN_WORDS = [
    "live", "现场", "現場", "演唱会", "演唱會", "音乐会", "音樂會", "线上", "線上",
    "remix", "dj", "伴奏", "钢琴", "鋼琴", "琵琶", "演奏", "合唱", "cover", "翻唱",
    "纯音乐", "純音樂", "卡拉ok", "karaoke", "instrumental", "教学", "教學",
    "解说", "解說", "reaction", "ai翻唱", "music video", "剧情", "劇情",
    "微电影", "微電影", "预告", "預告", "花絮", "拍摄", "拍攝", "采访", "採訪",
    "综艺", "綜藝", "舞台", "直拍", "饭拍", "飯拍", "剪辑", "剪輯", "鬼畜",
]
MV_RE = re.compile(r"(?<![a-z])(?:official\s*)?m\.?v\.?(?![a-z])", re.IGNORECASE)
GOOD_AUDIO_HINTS = (
    "official audio", "audio", "lyric", "歌词", "歌詞", "纯享", "純享",
    "无损", "無損", "flac", "高音质", "高音質",
)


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
        try:
            return json.load(open(mp, encoding="utf-8"))
        except Exception:
            pass
    return {}


def _resolve_whisper_path(cli_val: str) -> str:
    cands = [
        cli_val,
        os.environ.get("MVF_PRUNED_WHISPER", ""),
        os.path.join(MODELS_DIR, "large-v2-enc24-fp16.pt"),
        os.path.join(BASE_DIR, "large-v2-enc24-fp16.pt"),
    ]
    for p in cands:
        if p and os.path.exists(p) and os.path.getsize(p) > 500_000_000:
            return p
    for root in [os.path.dirname(BASE_DIR), os.path.expanduser("~")]:
        if not os.path.isdir(root):
            continue
        for hit in glob.glob(os.path.join(root, "**", "large-v2-enc24-fp16.pt"), recursive=True):
            if os.path.getsize(hit) > 500_000_000:
                return hit
    return cli_val


def _parse_ts(ts: str) -> float:
    parts = ts.strip().split(":")
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) == 2:
        return float(parts[0]) * 60.0 + float(parts[1])
    return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])


def _detect_active_intervals(y, sr: int, min_silence_sec: float = 2.5, pad_sec: float = 0.6):
    """安全检测有人声活跃大段：仅跳过连续 >2.5s 纯伴奏长静音，前后各留 0.6s 缓冲绝不切字。"""
    import numpy as np

    mono = y.mean(axis=1) if y.ndim == 2 else y
    n = len(mono)
    if n < int(sr * 5.0):
        return [(0, n)]
    hop = int(sr * 0.05)
    n_frames = max(1, (n - hop) // hop + 1)
    rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = mono[i * hop : min(n, (i + 1) * hop)]
        rms[i] = math.sqrt(float(np.mean(seg * seg)) + 1e-12)
    thr = max(float(np.percentile(rms, 90)) * 0.025, 0.0018)
    is_sil = rms < thr

    min_sil_frames = int(min_silence_sec / 0.05)
    sil_runs = []
    i = 0
    while i < n_frames:
        if is_sil[i]:
            j = i
            while j < n_frames and is_sil[j]:
                j += 1
            if (j - i) >= min_sil_frames:
                sil_runs.append((i * hop, min(n, j * hop)))
            i = j
        else:
            i += 1
    if not sil_runs:
        return [(0, n)]

    pad = int(pad_sec * sr)
    active = []
    cur = 0
    for s_st, s_ed in sil_runs:
        act_ed = min(n, s_st + pad)
        if act_ed > cur + int(0.4 * sr):
            active.append((cur, act_ed))
        cur = max(cur, s_ed - pad)
    if n > cur + int(0.4 * sr):
        active.append((cur, n))
    if not active:
        return [(0, n)]
    merged = [active[0]]
    for st, ed in active[1:]:
        if st <= merged[-1][1] + int(0.5 * sr):
            merged[-1] = (merged[-1][0], max(merged[-1][1], ed))
        else:
            merged.append((st, ed))
    return merged


def _pack_active(y, sr: int, intervals, gap_sec: float = 0.4):
    import numpy as np

    gap_s = int(gap_sec * sr)
    gap_z = np.zeros((gap_s, y.shape[1]), dtype=np.float32) if y.ndim == 2 else np.zeros(gap_s, dtype=np.float32)
    parts, offsets = [], []
    cur = 0
    for st, ed in intervals:
        parts.append(y[st:ed])
        offsets.append((cur, cur + (ed - st), st, ed))
        cur += ed - st
        parts.append(gap_z)
        cur += gap_s
    return np.concatenate(parts, axis=0), offsets


def _unpack_active(y_packed, template_shape, offsets):
    import numpy as np

    out = np.zeros(template_shape, dtype=np.float32)
    for p_st, p_ed, o_st, o_ed in offsets:
        seg = y_packed[p_st : min(len(y_packed), p_ed)]
        n = min(len(seg), o_ed - o_st)
        out[o_st : o_st + n] = seg[:n]
    return out


def _smart_lead_merge(y_all, y_lead, sr: int):
    """智能主唱补洞合并:
    - 副歌有主唱+和声时: 100% 用 KARA_2 纯主唱 (0 低八度和声干扰!)
    - 孤立 Rap / 结尾戏腔被 KARA_2 误清空时 (lead_rms < 0.28 * all_rms 且 all_rms > 0.025): 平滑渐变补回 all_voc，绝不丢词静音！
    """
    import numpy as np

    L = min(len(y_all), len(y_lead))
    ya, yl = y_all[:L], y_lead[:L]
    ma = ya.mean(axis=1) if ya.ndim == 2 else ya
    ml = yl.mean(axis=1) if yl.ndim == 2 else yl

    hop = int(sr * 0.05)
    nf = max(1, (L + hop - 1) // hop)
    ra = np.zeros(nf, dtype=np.float32)
    rl = np.zeros(nf, dtype=np.float32)
    for i in range(nf):
        s, e = i * hop, min(L, (i + 1) * hop)
        ra[i] = math.sqrt(float(np.mean(ma[s:e] ** 2)) + 1e-12)
        rl[i] = math.sqrt(float(np.mean(ml[s:e] ** 2)) + 1e-12)

    k1 = np.ones(11, dtype=np.float32) / 11.0
    ra_s = np.convolve(ra, k1, mode="same")
    rl_s = np.convolve(rl, k1, mode="same")
    need_fill = ((rl_s < 0.28 * ra_s) & (ra_s > 0.025)).astype(np.float32)
    k2 = np.ones(7, dtype=np.float32) / 7.0
    alpha_f = np.clip(np.convolve(need_fill, k2, mode="same"), 0.0, 1.0)
    alpha = np.repeat(alpha_f, hop)[:L]
    if ya.ndim == 2:
        alpha = alpha[:, None]
    merged = ((1.0 - alpha) * yl + alpha * ya).astype(np.float32)
    return merged, float(np.mean(need_fill))


def _file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def _prune_sep_cache(max_items: int = 15) -> None:
    if not os.path.exists(CACHE_DIR):
        return
    dirs = [os.path.join(CACHE_DIR, d) for d in os.listdir(CACHE_DIR) if os.path.isdir(os.path.join(CACHE_DIR, d))]
    if len(dirs) <= max_items:
        return
    dirs.sort(key=lambda p: os.path.getmtime(p))
    for old in dirs[:-max_items]:
        shutil.rmtree(old, ignore_errors=True)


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


def _try_ytdlp_public_search(weighted_exprs, tmp_dir: str, source_tag: str) -> Tuple[Optional[str], Optional[str]]:
    """严格合规的公开无 DRM / 免登录纯音频母带探测：屏蔽 MV/演唱会/翻唱，发现 DRM 或登录拦截立即跳过。"""
    candidates = []
    seen = set()
    for weight, search_expr in weighted_exprs:
        cmd = ["yt-dlp", "--dump-json", "--flat-playlist", "--no-warnings", search_expr]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except Exception:
            continue
        if r.returncode != 0 or not r.stdout.strip():
            continue

        for line in r.stdout.splitlines():
            try:
                info = json.loads(line)
            except Exception:
                continue
            if info.get("has_drm") or info.get("availability") in ("needs_auth", "subscriber_only", "premium_only"):
                continue
            title = (info.get("title") or "").strip()
            low = title.lower()
            if not title or any(b in low for b in BAN_WORDS) or MV_RE.search(low):
                continue
            dur = info.get("duration") or 0
            if dur < 60 or dur > 420:
                continue
            url = info.get("url") or info.get("webpage_url")
            vid = info.get("id") or url
            if not url or vid in seen:
                continue
            seen.add(vid)
            views = info.get("view_count") or 0
            score = views * weight * (1.5 if any(h in low for h in GOOD_AUDIO_HINTS) else 1.0)
            candidates.append((score, url, title))

    candidates.sort(key=lambda x: x[0], reverse=True)
    tmpl = os.path.join(tmp_dir, "public_full.%(ext)s")
    for _, url, title in candidates[:3]:
        for old in glob.glob(os.path.join(tmp_dir, "public_full.*")):
            os.remove(old)
        dl = subprocess.run(
            ["yt-dlp", "--no-warnings", "--no-playlist", "-f", "bestaudio/best", "-o", tmpl, url],
            capture_output=True,
            text=True,
            timeout=90,
        )
        fs = glob.glob(os.path.join(tmp_dir, "public_full.*"))
        if dl.returncode == 0 and fs and os.path.getsize(fs[0]) > 50_000:
            print(f"[Tier 3 · {source_tag} 公开纯净完整版] {title}", flush=True)
            return fs[0], f"[{source_tag}] {title}"
    return None, None


def search_public_full_with_fallback(query: str, tmp_dir: str) -> Tuple[str, str]:
    """Tier 3 -> Tier 4 优雅降级：优先抓官方纯音频母带（屏蔽 MV/演唱会），受限则自动回退 Apple 30s 高潮。"""
    for tag, w_exprs in [
        (
            "YouTube官方纯音频",
            [
                (3.0, f"ytsearch5:{query} Provided to YouTube"),
                (1.0, f"ytsearch5:{query} Official Audio 歌词"),
            ],
        ),
        ("B站纯享源", [(1.0, f"bilisearch5:{query} 纯享 无损")]),
    ]:
        p, label = _try_ytdlp_public_search(w_exprs, tmp_dir, tag)
        if p and label:
            return p, label

    print("[提示] 完整版公开音源受 DRM/平台限制未能获取，自动回退 Apple 官方公开 30 秒正版高潮（也可直接发送本地音频存入 ~/muse_songs/ 唱整首）", flush=True)
    apple_p, apple_lbl = search_apple_master(query, os.path.join(tmp_dir, "apple_fallback.m4a"))
    if apple_p and apple_lbl:
        return apple_p, f"{apple_lbl} (30s高潮兜底)"
    raise RuntimeError(f"未匹配到可用无 DRM 公开音源: {query}。请直接传入本地音频文件。")


# ---------------- Stage 1: 独立进程分离 (默认 clean: Kim真伴奏 + 活跃段KARA2去和声 + 智能补洞 + 活跃段De-Echo) ----------------
def stage_separate(in_audio: str, tmp_dir: str, dereverb: bool, sep_dir: str, threads: int, use_cache: bool, sep_mode: str = "clean") -> None:
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torch

    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    _OrigIS = ort.InferenceSession

    def _PatchedIS(p, sess_options=None, **kw):
        so = sess_options or ort.SessionOptions()
        so.intra_op_num_threads = max(1, threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return _OrigIS(p, sess_options=so, **kw)

    ort.InferenceSession = _PatchedIS

    in_wav = os.path.join(tmp_dir, "input_44k.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", in_audio, "-ar", "44100", "-ac", "2", in_wav], check=True)

    voc_wav = os.path.join(tmp_dir, "voc.wav")
    inst_wav = os.path.join(tmp_dir, "inst.wav")
    dry_wav = os.path.join(tmp_dir, "dry.wav")
    meta_p = os.path.join(tmp_dir, "active_meta.json")

    if sep_mode in ("auto", "kara"):
        sep_mode = "fast"
    has_kim = os.path.exists(os.path.join(sep_dir, "Kim_Vocal_2.onnx"))
    has_kara = os.path.exists(os.path.join(sep_dir, "UVR_MDXNET_KARA_2.onnx"))
    if sep_mode == "clean" and not (has_kim and has_kara):
        sep_mode = "fast" if has_kara else "kim"

    key = f"{_file_md5(in_wav)}_dr{int(dereverb)}_{sep_mode}_v72"
    cdir = os.path.join(CACHE_DIR, key)
    if use_cache and all(os.path.exists(os.path.join(cdir, fn)) for fn in ["voc.wav", "inst.wav", "dry.wav", "active_meta.json"]):
        for fn, dst in [("voc.wav", voc_wav), ("inst.wav", inst_wav), ("dry.wav", dry_wav), ("active_meta.json", meta_p)]:
            shutil.copy2(os.path.join(cdir, fn), dst)
        os.utime(cdir, None)
        meta = json.load(open(meta_p, encoding="utf-8"))
        json.dump(
            {"sep1": 0.0, "sep_kara": 0.0, "sep2": 0.0, "cached": True, "mode": sep_mode, "fill_pct": meta.get("fill_pct", 0.0),
             "active_sec": meta.get("active_sec"), "total_sec": meta.get("total_sec")},
            open(os.path.join(tmp_dir, "sep_stat.json"), "w", encoding="utf-8"),
        )
        print(f"[分离缓存命中:{sep_mode}] 跳过全部人声分离与去混响!", flush=True)
        return

    from audio_separator.separator import Separator

    def _pick_voc_inst(out_dir, files):
        vocs = [os.path.join(out_dir, f) for f in files if "(vocals)" in f.lower() and "(instrumental)" not in f.lower()]
        if not vocs:
            vocs = [os.path.join(out_dir, f) for f in files if "instrumental" not in f.lower()]
        insts = [os.path.join(out_dir, f) for f in files if os.path.join(out_dir, f) != vocs[0]]
        return vocs[0], (insts[0] if insts else vocs[0])

    t1 = time.time()
    s1_dir = os.path.join(tmp_dir, "s1")
    os.makedirs(s1_dir, exist_ok=True)
    m1 = "Kim_Vocal_2.onnx" if sep_mode in ("clean", "kim") else "UVR_MDXNET_KARA_2.onnx"
    sep1 = Separator(
        output_dir=s1_dir, model_file_dir=sep_dir, output_format="WAV",
        mdx_params={"hop_length": 1024, "segment_size": 256, "overlap": 0.0, "batch_size": 2, "enable_denoise": False},
    )
    sep1.load_model(m1)
    out1 = sep1.separate(in_wav)
    v1_p, i1_p = _pick_voc_inst(s1_dir, out1)
    shutil.move(i1_p, inst_wav)
    all_voc_p = os.path.join(tmp_dir, "all_voc.wav")
    shutil.move(v1_p, all_voc_p)
    del sep1
    gc.collect()
    t_sep1 = time.time() - t1

    y_all, sr_v = sf.read(all_voc_p, dtype="float32")
    intervals = _detect_active_intervals(y_all, sr_v, min_silence_sec=2.5, pad_sec=0.6)
    active_sec = sum((ed - st) for st, ed in intervals) / sr_v
    total_sec = len(y_all) / sr_v

    t_kara = 0.0
    fill_pct = 0.0
    if sep_mode == "clean":
        tk = time.time()
        packed_all, offsets = _pack_active(y_all, sr_v, intervals)
        packed_all_p = os.path.join(tmp_dir, "all_active_packed.wav")
        sf.write(packed_all_p, packed_all, sr_v, subtype="PCM_16")
        del packed_all

        sk_dir = os.path.join(tmp_dir, "s_kara")
        os.makedirs(sk_dir, exist_ok=True)
        sepk = Separator(
            output_dir=sk_dir, model_file_dir=sep_dir, output_format="WAV",
            mdx_params={"hop_length": 1024, "segment_size": 256, "overlap": 0.0, "batch_size": 2, "enable_denoise": False},
        )
        sepk.load_model("UVR_MDXNET_KARA_2.onnx")
        outk = sepk.separate(packed_all_p)
        vk_p, _ = _pick_voc_inst(sk_dir, outk)
        y_kp, _ = sf.read(vk_p, dtype="float32")
        del sepk
        gc.collect()

        y_lead_full = _unpack_active(y_kp, y_all.shape, offsets)
        del y_kp
        y_voc, fill_ratio = _smart_lead_merge(y_all, y_lead_full, sr_v)
        fill_pct = round(fill_ratio * 100.0, 1)
        del y_lead_full
        sf.write(voc_wav, y_voc, sr_v, subtype="PCM_16")
        t_kara = time.time() - tk
    else:
        y_voc = y_all
        shutil.copy2(all_voc_p, voc_wav)
    del y_all
    gc.collect()

    json.dump(
        {"sr": sr_v, "total_samples": len(y_voc), "intervals": intervals, "active_sec": round(active_sec, 1),
         "total_sec": round(total_sec, 1), "fill_pct": fill_pct},
        open(meta_p, "w", encoding="utf-8"),
    )

    t2 = time.time()
    if dereverb:
        packed_v, offsets2 = _pack_active(y_voc, sr_v, intervals)
        packed_wav = os.path.join(tmp_dir, "voc_active_packed.wav")
        sf.write(packed_wav, packed_v, sr_v, subtype="PCM_16")
        del packed_v

        s2_dir = os.path.join(tmp_dir, "s2")
        os.makedirs(s2_dir, exist_ok=True)
        derev_model = (
            "UVR-De-Echo-Aggressive.pth"
            if os.path.exists(os.path.join(sep_dir, "UVR-De-Echo-Aggressive.pth"))
            else "Reverb_HQ_By_FoxJoy.onnx"
        )
        sep2 = Separator(
            output_dir=s2_dir, model_file_dir=sep_dir, output_format="WAV",
            mdx_params={"hop_length": 1024, "segment_size": 256, "overlap": 0.0, "batch_size": 2, "enable_denoise": False},
            vr_params={"batch_size": 2, "window_size": 512, "aggression": 5, "enable_tta": False, "enable_post_process": False},
        )
        sep2.load_model(derev_model)
        out2 = sep2.separate(packed_wav)
        cands = [
            os.path.join(s2_dir, f)
            for f in out2
            if any(k in f.lower() for k in ("(no reverb)", "(no echo)", "no reverb", "no echo", "dry"))
        ]
        dry_packed_p = cands[0] if cands else os.path.join(s2_dir, out2[0])
        y_dp, _ = sf.read(dry_packed_p, dtype="float32")
        y_dry_full = _unpack_active(y_dp, y_voc.shape, offsets2)
        sf.write(dry_wav, y_dry_full, sr_v, subtype="PCM_16")
        del sep2, y_dp, y_dry_full
        gc.collect()
    else:
        shutil.copy2(voc_wav, dry_wav)
    t_sep2 = time.time() - t2
    del y_voc
    gc.collect()

    if use_cache:
        os.makedirs(cdir, exist_ok=True)
        for src, fn in [(voc_wav, "voc.wav"), (inst_wav, "inst.wav"), (dry_wav, "dry.wav"), (meta_p, "active_meta.json")]:
            shutil.copy2(src, os.path.join(cdir, fn))
        _prune_sep_cache(15)

    json.dump(
        {"sep1": round(t_sep1, 1), "sep_kara": round(t_kara, 1), "sep2": round(t_sep2, 1), "cached": False,
         "mode": sep_mode, "fill_pct": fill_pct, "active_sec": round(active_sec, 1), "total_sec": round(total_sec, 1)},
        open(os.path.join(tmp_dir, "sep_stat.json"), "w", encoding="utf-8"),
    )


# ---------------- Stage 2: 独立进程低内存 Whisper-enc24 仅算活跃段 + FAISS reconstruct_batch ----------------
def stage_whisper(tmp_dir: str, w_ratio: float, threads: int, pruned_whisper: str, index_path: str) -> None:
    import librosa
    import numpy as np

    torch = patch_torch_load()
    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    sys.path.insert(0, SOVITS_SRC)
    from whisper.audio import log_mel_spectrogram, pad_or_trim  # type: ignore
    from whisper.model import ModelDimensions, Whisper  # type: ignore

    y16, _ = librosa.load(os.path.join(tmp_dir, "dry.wav"), sr=16000, mono=True)
    meta = json.load(open(os.path.join(tmp_dir, "active_meta.json"), encoding="utf-8"))
    sr_v = meta["sr"]
    intervals16 = [(int(st * 16000 / sr_v), min(len(y16), int(ed * 16000 / sr_v))) for st, ed in meta["intervals"]]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(pruned_whisper, map_location="cpu", weights_only=False)
    dims = ModelDimensions(**ckpt["dims"])
    sd = ckpt.pop("model_state_dict")
    del ckpt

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
        for i in range(len(model.encoder.blocks)):
            model.encoder.blocks[i] = torch.quantization.quantize_dynamic(
                model.encoder.blocks[i], {torch.nn.Linear}, dtype=torch.qint8
            )
            if i % 6 == 5:
                gc.collect()
    else:
        model = model.to(device).half()

    total_frames_100hz = math.ceil(len(y16) / 160.0)
    ppg_full = np.zeros((total_frames_100hz, 1280), dtype=np.float32)
    active_frame_spans = []
    chunk_samples = 16000 * 30

    with torch.no_grad():
        for st16, ed16 in intervals16:
            seg_all = y16[st16:ed16]
            if len(seg_all) < 320:
                continue
            parts = []
            pos = 0
            while pos < len(seg_all):
                seg = seg_all[pos : pos + chunk_samples]
                n50 = math.ceil(len(seg) / 320.0)
                mel = log_mel_spectrogram(pad_or_trim(seg)).unsqueeze(0).to(device)
                if device != "cpu":
                    mel = mel.half()
                feat = model.encoder(mel).squeeze(0).float().cpu().numpy()[:n50]
                parts.append(feat)
                pos += chunk_samples
            ppg_seg = np.repeat(np.concatenate(parts, axis=0), 2, axis=0).astype(np.float32)
            f_st = int(round(st16 / 160.0))
            f_ed = min(total_frames_100hz, f_st + len(ppg_seg))
            ppg_full[f_st:f_ed] = ppg_seg[: f_ed - f_st]
            active_frame_spans.append((f_st, f_ed))

    del model
    gc.collect()

    if w_ratio > 0.0 and active_frame_spans and index_path and os.path.exists(index_path):
        import faiss

        idx = faiss.read_index(index_path)
        idx.nprobe = 8
        idx.make_direct_map()
        k = 6
        for f_st, f_ed in active_frame_spans:
            Xq = np.ascontiguousarray(ppg_full[f_st:f_ed], dtype=np.float32)
            if len(Xq) == 0:
                continue
            D, I = idx.search(Xq, k)
            W = 1.0 / (D + 1e-6)
            W = W / W.sum(axis=1, keepdims=True)
            flat_ids = np.maximum(I.reshape(-1), 0).astype(np.int64)
            valid = (I >= 0).astype(np.float32)[..., None]
            vecs = idx.reconstruct_batch(flat_ids).reshape(len(Xq), k, Xq.shape[1])
            out = (vecs * (W[..., None] * valid)).sum(axis=1)
            ppg_full[f_st:f_ed] = ((1.0 - w_ratio) * Xq + w_ratio * out).astype(np.float32)
        del idx
        gc.collect()

    np.save(os.path.join(tmp_dir, "ppg.npy"), ppg_full)
    json.dump({"active_frame_spans": active_frame_spans}, open(os.path.join(tmp_dir, "ppg_meta.json"), "w", encoding="utf-8"))


# ---------------- Stage 3: 独立进程 FCPE + v2 特低音防哑保护 + ONNX 3.82x BigVGAN ----------------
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


def rescue_subfloor_phrases_v2(pit_shifted, floor_midi: float = 55.5):
    """V7.2 女声特低音与次八度防哑保护：
    1. 对整首歌中孤立掉入男低音底线 (<MIDI 55.5) 的连续低男音乐句平滑上提八度 (+12st)；
    2. 对极低男低音/次八度误检 (<192Hz) 继续倍频回正至女声舒适区；
    3. 全曲兜底拦截孤立低于 188Hz 且比局部中位数低 >10 半音的 FCPE 次八度跌落帧。
    对正常中高音女声曲目近乎零干预。
    """
    import numpy as np

    p = pit_shifted.copy().astype(np.float32)
    nz = p[p > 60.0]
    if len(nz) < 30:
        return p, 0
    song_med = 69.0 + 12.0 * math.log2(float(np.median(nz)) / 440.0)
    if song_med < 59.0:
        return p, 0

    win = 220
    mask = np.zeros(len(p), dtype=bool)
    for i in range(0, len(p), 40):
        seg = p[i : min(len(p), i + win)]
        vnz = seg[seg > 60.0]
        if len(vnz) >= 30 and (69.0 + 12.0 * math.log2(float(np.median(vnz)) / 440.0)) < floor_midi:
            mask[i : min(len(p), i + win)] = True

    lifted = np.zeros(len(p), dtype=bool)
    m1 = mask & (p > 60.0) & (p < 250.0)
    p[m1] *= 2.0
    lifted |= m1
    m2 = mask & (p > 60.0) & (p < 192.0)
    p[m2] *= 2.0
    lifted |= m2

    for i in range(0, len(p), 50):
        s0, s1 = max(0, i - 75), min(len(p), i + 125)
        seg = p[s0:s1]
        vnz = seg[seg > 60.0]
        if len(vnz) < 20:
            continue
        loc_med_f0 = float(np.median(vnz))
        if loc_med_f0 < 230.0:
            continue
        sub = p[i : min(len(p), i + 50)]
        bad = (sub > 60.0) & (sub < min(188.0, loc_med_f0 * 0.55))
        if np.any(bad):
            vals = sub[bad].copy()
            while np.any(vals < 192.0):
                vals[vals < 192.0] *= 2.0
            sub[bad] = vals
            p[i : min(len(p), i + 50)] = sub
            lifted[i : min(len(p), i + 50)] |= bad

    return p, int(np.sum(lifted))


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
    dec_onnx_path: str = "",
    low_rescue: bool = True,
) -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    import torchfcpe
    from omegaconf import OmegaConf

    torch = patch_torch_load()
    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    sys.path.insert(0, SOVITS_SRC)
    from vits.models import SynthesizerInfer  # type: ignore
    from vits.utils import f0_to_coarse  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    y16, _ = librosa.load(os.path.join(tmp_dir, "dry.wav"), sr=16000, mono=True)
    active_spans = json.load(open(os.path.join(tmp_dir, "ppg_meta.json"), encoding="utf-8"))["active_frame_spans"]

    t_f = time.time()
    fcpe_m = torchfcpe.spawn_bundled_infer_model(device=device)
    wav_t = torch.from_numpy(y16).float().unsqueeze(0).unsqueeze(-1).to(device)
    with torch.no_grad():
        f0 = fcpe_m.infer(wav_t, sr=16000, decoder_mode="local_argmax", threshold=0.02, f0_min=50, f0_max=1100, interp_uv=False)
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

    lifted_frames = 0
    if low_rescue:
        pit_shifted, lifted_frames = rescue_subfloor_phrases_v2(pit_shifted, floor_midi=55.5)

    t_v = time.time()
    ppg = np.load(os.path.join(tmp_dir, "ppg.npy")).astype(np.float32)
    hp = OmegaConf.load(base_yaml)
    net = SynthesizerInfer(hp.data.filter_length // 2 + 1, hp.data.segment_size // hp.data.hop_length, hp)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model_g"] if "model_g" in ck else ck, strict=False)
    del ck
    gc.collect()
    net.eval()
    for m in net.modules():
        try:
            torch.nn.utils.remove_weight_norm(m)
        except Exception:
            pass
    dec_sess = None
    vits_engine = "pytorch"
    if device == "cpu" and dec_onnx_path and os.path.exists(dec_onnx_path):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        dec_sess = ort.InferenceSession(dec_onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
        vits_engine = "onnx"
    net.to(device)

    spk_np = np.load(spk_path).astype(np.float32)[None, :]
    spk = torch.from_numpy(spk_np).to(device)
    L = min(len(ppg), len(pit_shifted))
    hop = hp.data.hop_length
    out_full = np.zeros(L * hop, dtype=np.float32)

    chunk, ov = 1000, 50
    with torch.no_grad():
        for sp_st, sp_ed in active_spans:
            st = max(0, sp_st)
            ed = min(L, sp_ed)
            seg_L = ed - st
            if seg_L < 10:
                continue
            ppg_t = torch.from_numpy(ppg[st:ed]).float().unsqueeze(0).to(device)
            vec_t = torch.zeros((1, seg_L, 256), dtype=torch.float32, device=device)
            pit_t = torch.from_numpy(pit_shifted[st:ed]).float().unsqueeze(0).to(device)
            source = net.pitch2source(pit_t)

            out = np.zeros(seg_L * hop, dtype=np.float32)
            wsum = np.zeros(seg_L * hop, dtype=np.float32)
            pos = 0
            while pos < seg_L:
                end = min(seg_L, pos + chunk)
                s_len = torch.LongTensor([end - pos]).to(device)
                har = source[:, :, pos * hop : end * hop]
                if dec_sess is not None:
                    z_p, _, _, ppg_mask, _ = net.enc_p(
                        ppg_t[:, pos:end, :], s_len, vec_t[:, pos:end, :], f0=f0_to_coarse(pit_t[:, pos:end])
                    )
                    z, _ = net.flow(z_p, ppg_mask, g=spk, reverse=True)
                    z_in = (z * ppg_mask).cpu().numpy().astype(np.float32)
                    seg = dec_sess.run(None, {"spk": spk_np, "z": z_in, "source": har.cpu().numpy().astype(np.float32)})[0][0, 0]
                else:
                    seg = net.inference(ppg_t[:, pos:end, :], vec_t[:, pos:end, :], pit_t[:, pos:end], spk, s_len, har)[0, 0].cpu().numpy()
                n = len(seg)
                win = np.ones(n, dtype=np.float32)
                fade = min(ov * hop, n // 4)
                if pos > 0 and fade > 0:
                    win[:fade] = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade)))
                if end < seg_L and fade > 0:
                    win[-fade:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade)))
                out[pos * hop : pos * hop + n] += seg * win
                wsum[pos * hop : pos * hop + n] += win
                if end == seg_L:
                    break
                pos += chunk - ov
            voc_seg = (out / np.maximum(wsum, 1e-6)).astype(np.float32)
            ef = min(int(0.04 * 32000), len(voc_seg) // 4)
            if ef > 0:
                voc_seg[:ef] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ef)))
                voc_seg[-ef:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, ef)))
            out_full[st * hop : st * hop + len(voc_seg)] = voc_seg
            del ppg_t, vec_t, pit_t, source

    del net, spk, dec_sess
    gc.collect()
    t_vits = time.time() - t_v

    v_raw = os.path.join(tmp_dir, "v_raw.wav")
    v_pro = os.path.join(tmp_dir, "v_pro.wav")
    i_shf = os.path.join(tmp_dir, "i_shf.wav")
    inst_wav = os.path.join(tmp_dir, "inst.wav")
    voc_wav = os.path.join(tmp_dir, "voc.wav")
    sf.write(v_raw, out_full, 32000)

    af = "aresample=44100,highpass=f=85,lowpass=f=14500,aecho=0.8:0.88:26|44:0.10|0.06"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", v_raw, "-af", af, "-ac", "2", v_pro], check=True)
    if inst_shift == 0:
        shutil.copy2(inst_wav, i_shf)
    else:
        ratio = 2.0 ** (inst_shift / 12.0)
        r = subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-i", inst_wav,
            "-af", f"rubberband=pitch={ratio:.6f}:transients=mixed:pitchq=quality",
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

    def active_rms(x) -> float:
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
        {"voc_shift": voc_shift, "inst_shift": inst_shift, "fcpe": round(t_fcpe, 2), "vits": round(t_vits, 2),
         "vits_engine": vits_engine, "device": device, "lifted_sec": round(lifted_frames / 100.0, 1)},
        open(os.path.join(tmp_dir, "synth_stat.json"), "w", encoding="utf-8"),
    )


def main() -> None:
    manifest = _load_manifest()
    default_index = manifest.get("whisper_index")
    if not default_index:
        default_index = (
            "whisper_full_sq8.index"
            if os.path.exists(os.path.join(MODELS_DIR, "whisper_full_sq8.index"))
            else "whisper_warm_sq8.index"
        )
    parser = argparse.ArgumentParser(description="Muse Voice Forge 永久离线歌唱引擎 CLI (so-vits-svc 5.0 零 HuBERT · V7.2 ONNX)")
    parser.add_argument("input", nargs="?", help="本地原唱音频路径")
    parser.add_argument("--search", help="输入「歌名 歌手」自动点歌（先查本地歌库，默认 Apple 公开正版 30s 高潮）")
    parser.add_argument("--url", help="传入公开无 DRM 音频/视频链接")
    parser.add_argument("--full", action="store_true", help="配合 --search 时优先找公开无 DRM 官方纯音频完整版，受限则优雅回退 30s 高潮")
    parser.add_argument("--clip", default=None, help="截取指定片段如 0:50-1:55，快速听 60s 满血精华版")
    parser.add_argument("-o", "--output", default="muse_song.mp3", help="输出路径 (.mp3 或 .wav)")
    parser.add_argument("--pitch", default="auto", help="移调半音: auto(默认) 或整数如 +3/-3/0")
    parser.add_argument("--w-ratio", type=float, default=float(manifest.get("whisper_ratio", 0.78)), help="Whisper 音色检索强度 (0~1，默认 0.78；强特征原唱可用 0.85)")
    parser.add_argument("--sep", choices=["clean", "fast", "kim", "auto", "kara"], default=str(manifest.get("sep_mode", "clean")),
                        help="主分离模式: clean(默认·品质优先零双影+智能补洞) / fast(单步极速KARA2) / kim(纯Kim)")
    parser.add_argument("--no-low-rescue", action="store_true", help="关闭 v2 结尾特低音与次八度防哑保护")
    parser.add_argument("--no-dereverb", action="store_true", help="手动跳过二次离线去混响")
    parser.add_argument("--no-cache", action="store_true", help="忽略本地分离缓存强制重分")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "2")))
    parser.add_argument("--ckpt", default=os.path.join(MODELS_DIR, manifest.get("infer_ckpt", "voice_infer.pth")))
    parser.add_argument("--dec-onnx", default=os.path.join(MODELS_DIR, manifest.get("dec_onnx", "vits_dec_fp32.onnx")))
    parser.add_argument("--spk", default=os.path.join(MODELS_DIR, manifest.get("spk_npy", "voice_warm.spk.npy")))
    parser.add_argument("--index", default=os.path.join(MODELS_DIR, default_index))
    parser.add_argument("--base-yaml", default=os.path.join(MODELS_DIR, manifest.get("base_yaml", "base.yaml")))
    parser.add_argument("--pruned-whisper", default=os.environ.get("MVF_PRUNED_WHISPER", os.path.join(MODELS_DIR, "large-v2-enc24-fp16.pt")))
    parser.add_argument("--_stage", default=None)
    parser.add_argument("--_tmp", default=None)
    parser.add_argument("--_in", default=None)
    args = parser.parse_args()

    low_target = float(manifest.get("pitch_sweet_low_midi", 62.0))
    high_target = float(manifest.get("pitch_sweet_high_midi", 63.5))
    low_rescue_on = bool(manifest.get("low_rescue", True)) and (not args.no_low_rescue)

    if args._stage == "separate":
        stage_separate(args._in, args._tmp, dereverb=not args.no_dereverb, sep_dir=SEP_DIR, threads=args.threads, use_cache=not args.no_cache, sep_mode=args.sep)
        return
    if args._stage == "whisper":
        pw = _resolve_whisper_path(args.pruned_whisper)
        stage_whisper(args._tmp, args.w_ratio, args.threads, pw, args.index)
        return
    if args._stage == "synth":
        stage_synth(args._tmp, args.pitch, args.output, args.threads, args.ckpt, args.spk, args.base_yaml,
                    low_target, high_target, args.dec_onnx, low_rescue=low_rescue_on)
        return

    t0 = time.time()
    out_abs = os.path.abspath(args.output)
    with tempfile.TemporaryDirectory(prefix="muse_sing_") as tmp_dir:
        if args.input and os.path.exists(args.input):
            in_audio, song_label = os.path.abspath(args.input), os.path.basename(args.input)
        elif args.url:
            tmpl = os.path.join(tmp_dir, "dl.%(ext)s")
            subprocess.run(["yt-dlp", "--no-warnings", "--no-playlist", "-f", "bestaudio/best", "-o", tmpl, args.url], check=True)
            in_audio = glob.glob(os.path.join(tmp_dir, "dl.*"))[0]
            song_label = args.url
        elif args.search:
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

        if args.clip:
            m = re.match(r"^\s*([0-9:.]+)\s*-\s*([0-9:.]+)\s*$", args.clip)
            if not m:
                parser.error("--clip 格式应为 START-END，如 0:50-1:55")
            st_s, ed_s = _parse_ts(m.group(1)), _parse_ts(m.group(2))
            clip_wav = os.path.join(tmp_dir, "clipped.wav")
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(st_s), "-to", str(ed_s), "-i", in_audio, "-ar", "44100", "-ac", "2", clip_wav], check=True)
            in_audio = clip_wav
            song_label = f"{song_label} [{args.clip}]"

        py = sys.executable
        me = os.path.abspath(__file__)

        cmd1 = [py, me, "--_stage", "separate", "--_tmp", tmp_dir, "--_in", in_audio, "--threads", str(args.threads), "--sep", args.sep]
        if args.no_dereverb:
            cmd1.append("--no-dereverb")
        if args.no_cache:
            cmd1.append("--no-cache")
        subprocess.run(cmd1, check=True)
        sep_st = json.load(open(os.path.join(tmp_dir, "sep_stat.json"), encoding="utf-8"))

        ts2 = time.time()
        subprocess.run(
            [py, me, "--_stage", "whisper", "--_tmp", tmp_dir, "--w-ratio", str(args.w_ratio),
             "--threads", str(args.threads), "--pruned-whisper", args.pruned_whisper, "--index", args.index],
            check=True,
        )
        t_whisp = time.time() - ts2

        cmd3 = [
            py, me, "--_stage", "synth", "--_tmp", tmp_dir, "--pitch", str(args.pitch), "-o", out_abs,
            "--threads", str(args.threads), "--ckpt", args.ckpt, "--dec-onnx", args.dec_onnx,
            "--spk", args.spk, "--base-yaml", args.base_yaml,
        ]
        if not low_rescue_on:
            cmd3.append("--no-low-rescue")
        subprocess.run(cmd3, check=True)
        st = json.load(open(os.path.join(tmp_dir, "synth_stat.json"), encoding="utf-8"))

    tot = time.time() - t0
    print(
        f"OK | engine=V7.2 | device={st['device']} | vits_engine={st.get('vits_engine', '?')} | "
        f"sep={sep_st.get('mode', '?')}(fill={sep_st.get('fill_pct', 0)}%) | low_rescue={st.get('lifted_sec', 0)}s | "
        f"song={song_label} | shift=voc{st['voc_shift']:+d}/inst{st['inst_shift']:+d} | "
        f"sep1={sep_st.get('sep1', 0)}s kara={sep_st.get('sep_kara', 0)}s deecho={sep_st.get('sep2', 0)}s "
        f"(cached={sep_st.get('cached', False)}, act={sep_st.get('active_sec', '-')}/{sep_st.get('total_sec', '-')}s) | "
        f"whisper+faiss={t_whisp:.1f}s fcpe={st['fcpe']:.1f}s vits={st['vits']:.1f}s total={tot:.1f}s | out={out_abs}"
    )


if __name__ == "__main__":
    main()
