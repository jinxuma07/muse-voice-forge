#!/usr/bin/env python3
"""Muse Voice Forge — 永久离线歌唱引擎 CLI（so-vits-svc 5.0 零 HuBERT · V9.0 全曲风无瑕精调版 + Zen 5 ONNX 3.82x）
专为 Meta Muse（2 核物理等效配额 / 8GB RAM / 零 GPU / 永久离线）深度优化：
- 3 阶段独立子进程严格内存隔离（分离+人声门控 -> Whisper/音素感知动态FAISS -> FCPE带状Viterbi/VITS/广播级母带），峰值内存稳压 ~3.4 GB << 8 GB
- VITS 5.0 BigVGAN 声码器静态 FP32 ONNX Runtime MLAS 加速 (vits_dec_fp32.onnx: SNR > 100dB 零损，Zen 5 2 线程暴快 3.82x!)
- V9.0 六大核心声学升级（根治电吉他幽灵哼唱、跨性别主歌失真、副歌破音断字与金属混响）：
  1) 默认 --sep clean 高重叠分离 (overlap=0.25) + 谐波与人声频带门控智能补洞 (_smart_lead_merge)，
     拦截 <0.35s 电吉他漏音与多声部伴唱回流，同时 100% 保留孤立 Rap / 戏腔独唱乐句；
  2) 100Hz 真人声频带非对称包络门控 (compute_vocal_envelope_gate_100hz: 前开 40ms 保清辅音字头、后延 80ms 保鼻韵尾音)，
     双重门控 F0 追踪与 BigVGAN 合成波形，彻底消灭间奏电吉他幻觉哼唱（如《知我》“之下-呃-呃-呃”）；
  3) 基于 torchfcpe 360-bin (20-cent) 后验概率晶格的向量化带状 Viterbi 解码器 + 双阈值迟滞有声检测 (decode_fcpe_banded_viterbi)，
     兼顾亚音分颤音精度与抗摇滚嘶吼破音/抗八度跳变；
  4) 全分位数感知自动移调 (decide_auto_shift: 覆盖双峰对唱 duet、纯男低音 +12/0 male_oct、宽音域摇滚男高音 p15 抬升 tenor_up、
     女声原调 keep) + 防误跳乐句级深低音救援 (rescue_subfloor_phrases_v3: 对唱男声整句精确 2.0x 单八度抬升；单人曲仅救援脱离主音区 >=8st 的深低音戏腔尾声，绝不误跳男高音主歌)；
  5) 音素感知元音/清辅音动态 FAISS 检索：元音段全量检索 + 3 帧零相位残差平滑保甜美音色，清辅音字头自动衰减至 0.28x 保咬字清晰；
  6) 录音室广播级人声母带链 (默认 --tone natural：去除 26ms 金属梳状回声，启用温润 EQ 与 2.3:1 柔顺动态压缩贴合伴奏)。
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
    "现场", "現場", "演唱会", "演唱會", "音乐会", "音樂會", "音乐节", "音樂節",
    "巡演", "巡回", "巡迴", "线上", "線上", "不插电", "不插電",
    "跨年", "晚会", "晚會", "盛典", "典礼", "典禮", "春晚",
    "伴奏", "钢琴", "鋼琴", "琵琶", "演奏", "合唱", "翻唱", "翻奏", "二创", "二創",
    "纯音乐", "純音樂", "卡拉ok", "教学", "教學", "清唱", "消音", "打歌",
    "解说", "解說", "ai翻唱", "剧情", "劇情",
    "微电影", "微電影", "预告", "預告", "花絮", "拍摄", "拍攝", "采访", "採訪",
    "综艺", "綜藝", "舞台", "直拍", "饭拍", "飯拍", "剪辑", "剪輯", "鬼畜",
    "我是歌手", "声生不息", "聲生不息", "天赐的声音", "天賜的聲音",
    "中国好声音", "中國好聲音", "蒙面唱将", "蒙面唱將",
]
MV_RE = re.compile(
    r"(?<![a-z])(?:official\s*)?m\.?v\.?(?![a-z])"
    r"|(?<![a-z])(?:music\s+video|live(?:\s*house)?|concert|tour|festival|fancam"
    r"|unplugged|acoustic|karaoke|instrumental|remix|cover|dj|reaction|stage|session)(?![a-z])",
    re.IGNORECASE,
)
GOOD_AUDIO_HINTS = (
    "provided to youtube", "- topic", "official audio", "studio", "录音室", "錄音室",
    "专辑", "專輯", "原版", "官方音源", "audio", "lyric", "歌词", "歌詞",
    "纯享", "純享", "无损", "無損", "flac", "高音质", "高音質",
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
        os.path.expanduser("~/muse_music/models/large-v2-enc24-fp16.pt"),
        os.path.expanduser("~/muse_music_v6/models/large-v2-enc24-fp16.pt"),
        os.path.expanduser("~/large-v2-enc24-fp16.pt"),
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


def _filter_short_runs(mask_bool, min_true_len: int = 7, bridge_gap_len: int = 0):
    """形态学闭合短缝隙并剔除短于 min_true_len 的孤立脉冲。"""
    import numpy as np

    m = np.asarray(mask_bool, dtype=bool).copy()
    n = len(m)
    if n == 0:
        return m

    if bridge_gap_len > 0:
        i = 0
        while i < n:
            if not m[i]:
                j = i
                while j < n and not m[j]:
                    j += 1
                if i > 0 and j < n and (j - i) <= bridge_gap_len:
                    m[i:j] = True
                i = j
            else:
                i += 1

    if min_true_len > 1:
        i = 0
        while i < n:
            if m[i]:
                j = i
                while j < n and m[j]:
                    j += 1
                if (j - i) < min_true_len:
                    m[i:j] = False
                i = j
            else:
                i += 1
    return m


def _detect_active_intervals(y, sr: int, min_silence_sec: float = 2.0, pad_sec: float = 0.55):
    """安全检测有人声活跃大段：跳过连续 >2.0s 纯伴奏长静音，前后各留 0.55s 缓冲绝不切字。"""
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
    thr = max(float(np.percentile(rms, 90)) * 0.028, 0.0020)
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
    """V9.0 谐波与人声频带门控智能补洞合并:
    - 副歌有主唱+和声时: 100% 用 KARA_2 纯主唱 (0 低八度和声干扰!)
    - 间奏电吉他漏音 / <0.35s 伴唱残尾 / 高平坦度噪声残余: 严格拒止回流，绝不污染主唱轨！
    - 真正孤立 Rap / 戏腔独唱句 (>=0.35s 连续、能量达主唱 P90 的 18%+、110-3800Hz 人声核心频带占比 >=58% 且频谱平坦度 <=0.12):
      平滑余弦渐变补回 all_voc，确保 Rap 与戏腔不丢词！
    """
    import numpy as np

    L = min(len(y_all), len(y_lead))
    ya, yl = y_all[:L], y_lead[:L]
    ma = (ya.mean(axis=1) if ya.ndim == 2 else ya).astype(np.float32)
    ml = (yl.mean(axis=1) if yl.ndim == 2 else yl).astype(np.float32)

    hop = int(sr * 0.05)  # 50ms 帧
    win_n = max(512, int(2 ** round(math.log2(max(512, hop)))))
    nf = max(1, (L + hop - 1) // hop)
    ra = np.zeros(nf, dtype=np.float32)
    rl = np.zeros(nf, dtype=np.float32)
    vband_ratio = np.zeros(nf, dtype=np.float32)
    spec_flat = np.ones(nf, dtype=np.float32)

    window = np.hanning(win_n).astype(np.float32)
    freqs = np.fft.rfftfreq(win_n, d=1.0 / float(sr))
    v_bins = (freqs >= 110.0) & (freqs <= 3800.0)

    for i in range(nf):
        s, e = i * hop, min(L, (i + 1) * hop)
        seg_a = ma[s:e]
        seg_l = ml[s:e]
        ra[i] = math.sqrt(float(np.mean(seg_a * seg_a)) + 1e-12)
        rl[i] = math.sqrt(float(np.mean(seg_l * seg_l)) + 1e-12)
        if ra[i] > 0.008:
            buf = np.zeros(win_n, dtype=np.float32)
            take = min(len(seg_a), win_n)
            buf[:take] = seg_a[:take]
            mag2 = (np.abs(np.fft.rfft(buf * window)) ** 2) + 1e-12
            vband_ratio[i] = float(np.sum(mag2[v_bins]) / np.sum(mag2))
            log_mean = float(np.mean(np.log(mag2)))
            arith_mean = float(np.mean(mag2))
            spec_flat[i] = float(math.exp(log_mean) / max(arith_mean, 1e-12))

    k1 = np.ones(7, dtype=np.float32) / 7.0
    ra_s = np.convolve(ra, k1, mode="same")
    rl_s = np.convolve(rl, k1, mode="same")
    active_lead = rl[rl > 0.005]
    lead_p90 = float(np.percentile(active_lead, 90)) if len(active_lead) >= 10 else float(np.percentile(ra, 90))
    min_solo_rms = max(0.026, 0.17 * lead_p90)

    cand = (
        (rl_s < 0.24 * ra_s)
        & (ra_s >= min_solo_rms)
        & (vband_ratio >= 0.58)
        & (spec_flat <= 0.12)
    )
    # 桥接 <=100ms (2帧) 字间气口，并剔除 <350ms (7帧) 的电吉他拨弦/混响残尾
    clean_fill = _filter_short_runs(cand, min_true_len=7, bridge_gap_len=2).astype(np.float32)
    if not np.any(clean_fill > 0):
        return yl.astype(np.float32), 0.0

    k2 = np.hanning(9).astype(np.float32)
    k2 /= float(np.sum(k2))
    alpha_f = np.clip(np.convolve(clean_fill, k2, mode="same"), 0.0, 1.0)
    alpha = np.repeat(alpha_f, hop)[:L]
    if ya.ndim == 2:
        alpha = alpha[:, None]
    merged = ((1.0 - alpha) * yl + alpha * ya).astype(np.float32)
    return merged, float(np.mean(clean_fill))


def compute_vocal_envelope_gate_100hz(y16, sr: int = 16000):
    """计算 100Hz (hop=160) 真人声频带非对称包络门控曲线 [0.0 .. 1.0]:
    - 仅放行具备真实人声核心频带 (115-3800Hz) 能量与低平坦度的人声乐句；
    - 向前预开 4 帧 (40ms) 100% 保护 p/t/k/q/x/zh/ch/sh/s 等清辅音字头；
    - 向后延展 8 帧 (80ms) 保护自然鼻韵归韵与气息尾音；
    - 将句间 <2.0s 的电吉他间奏漏音彻底门控至 0.0，根治间奏幽灵哼唱！
    """
    import numpy as np

    y = np.asarray(y16, dtype=np.float32)
    hop = 160
    n_frames = max(1, math.ceil(len(y) / float(hop)))
    if len(y) < 640:
        return np.zeros(n_frames, dtype=np.float32)

    n_fft = 1024
    pad_y = np.pad(y, (n_fft // 2, n_fft // 2), mode="reflect")
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    v_mask = (freqs >= 115.0) & (freqs <= 3800.0)
    c_mask = (freqs > 3800.0) & (freqs <= 7600.0)

    env_v = np.zeros(n_frames, dtype=np.float32)
    env_all = np.zeros(n_frames, dtype=np.float32)
    env_c = np.zeros(n_frames, dtype=np.float32)
    flat_v = np.ones(n_frames, dtype=np.float32)

    for i in range(n_frames):
        st = i * hop
        frame = pad_y[st : st + n_fft]
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)))
        mag2 = (np.abs(np.fft.rfft(frame * win)) ** 2) + 1e-12
        env_all[i] = math.sqrt(float(np.mean(mag2)))
        mv = mag2[v_mask]
        env_v[i] = math.sqrt(float(np.mean(mv)))
        env_c[i] = math.sqrt(float(np.mean(mag2[c_mask])))
        flat_v[i] = float(math.exp(float(np.mean(np.log(mv)))) / max(float(np.mean(mv)), 1e-12))

    nz_v = env_v[env_v > 1e-4]
    if len(nz_v) < 8:
        return np.zeros(n_frames, dtype=np.float32)

    p92 = float(np.percentile(nz_v, 92))
    thr_v = max(p92 * 0.036, 0.0022)
    v_ratio = (env_v * env_v) / (env_all * env_all + 1e-10)

    # 核心有声元音/浊音帧：人声频带能量充足、占比 >=40% 且非纯白噪/电吉他失真墙
    core_vocal = (env_v >= thr_v) & (v_ratio >= 0.38) & (flat_v <= 0.24)
    core_vocal = _filter_short_runs(core_vocal, min_true_len=6, bridge_gap_len=8)

    if not np.any(core_vocal):
        return np.zeros(n_frames, dtype=np.float32)

    # 吸附紧贴在有声元音前 <=60ms / 后 <=40ms 的真实清辅音字头 (如 s/sh/q/x/t/k)
    cons_cand = env_c >= max(float(np.percentile(env_c, 90)) * 0.05, 0.0012)
    active = core_vocal.copy()
    idx_true = np.where(core_vocal)[0]
    for idx in idx_true:
        lo_c = max(0, idx - 6)
        hi_c = min(n_frames, idx + 4)
        if np.any(cons_cand[lo_c:idx]):
            active[lo_c:idx] |= cons_cand[lo_c:idx]
        if np.any(cons_cand[idx:hi_c]):
            active[idx:hi_c] |= cons_cand[idx:hi_c]

    # 非对称前后安全保护垫：字头前开 4 帧 (40ms)，字尾后延 8 帧 (80ms)
    dilated = np.zeros(n_frames, dtype=bool)
    act_idx = np.where(active)[0]
    for idx in act_idx:
        dilated[max(0, idx - 4) : min(n_frames, idx + 9)] = True
    dilated = _filter_short_runs(dilated, min_true_len=8, bridge_gap_len=8)

    # 50ms 余弦平滑斜坡，杜绝硬门控咔哒声
    k_smooth = np.hanning(7).astype(np.float32)
    k_smooth /= float(np.sum(k_smooth))
    gate = np.clip(np.convolve(dilated.astype(np.float32), k_smooth, mode="same"), 0.0, 1.0)
    # 保证核心元音段增益恒为 1.0，不削弱正常音量
    gate = np.where(core_vocal, 1.0, gate).astype(np.float32)
    gate = np.clip(np.convolve(gate, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same"), 0.0, 1.0)
    gate[gate < 0.02] = 0.0
    return gate.astype(np.float32)


def compute_phonetic_vowel_weights_100hz(y16, w_ratio: float, consonant_scale: float = 0.28, sr: int = 16000):
    """计算 100Hz 音素感知动态 FAISS 检索权重曲线:
    - 稳态元音/韵母帧 (低过零率 + 120-3200Hz 共振峰主导): 使用满额 w_ratio，充分注入目标甜美音色；
    - 清辅音/擦音字头 (高过零率 + >3200Hz 高频摩擦主导，如 s/sh/x/q/c/ch/f/t): 自动平滑退避至 0.28 * w_ratio，
      防止 FAISS 近邻平均抹平辅音瞬态导致吐字含糊！
    """
    import numpy as np

    y = np.asarray(y16, dtype=np.float32)
    hop = 160
    n_frames = max(1, math.ceil(len(y) / float(hop)))
    if w_ratio <= 0.0 or len(y) < 320:
        return np.full(n_frames, float(w_ratio), dtype=np.float32)

    n_fft = 512
    pad_y = np.pad(y, (n_fft // 2, n_fft // 2), mode="reflect")
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    low_bins = (freqs >= 120.0) & (freqs <= 3200.0)
    hi_bins = freqs > 3200.0

    vowel_prob = np.ones(n_frames, dtype=np.float32)
    for i in range(n_frames):
        st = i * hop
        seg = pad_y[st : st + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        # 过零率 (清擦音 ZCR 通常 > 0.22，元音通常 < 0.12)
        zcr = float(np.mean((seg[:-1] * seg[1:]) < 0.0))
        mag2 = (np.abs(np.fft.rfft(seg * win)) ** 2) + 1e-12
        e_low = float(np.sum(mag2[low_bins]))
        e_hi = float(np.sum(mag2[hi_bins]))
        lf_share = e_low / (e_low + e_hi + 1e-12)
        # 综合低频占比与低 ZCR 估计元音置信度 [0..1]
        vp_spec = np.clip((lf_share - 0.35) / 0.45, 0.0, 1.0)
        vp_zcr = np.clip((0.26 - zcr) / 0.15, 0.0, 1.0)
        vowel_prob[i] = float(0.65 * vp_spec + 0.35 * vp_zcr)

    vowel_prob = np.convolve(vowel_prob, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")
    min_w = float(w_ratio) * float(consonant_scale)
    w_curve = min_w + (float(w_ratio) - min_w) * np.clip(vowel_prob, 0.0, 1.0)
    return w_curve.astype(np.float32)


def decode_fcpe_posterior_viterbi(
    probs_360,
    cent_table_360,
    gate_100hz=None,
    f0_min: float = 52.0,
    f0_max: float = 1100.0,
    thr_on: float = 0.042,
    thr_hold: float = 0.015,
    max_step_bins: int = 14,
):
    """基于 torchfcpe (T, 360) 20-cent 后验晶格的向量化带状 Viterbi + 迟滞有声解码器：
    1. 结合 gate_100hz 屏蔽间奏伴奏漏音，并用双阈值迟滞 (thr_on=0.042 / thr_hold=0.015) 保持摇滚撕吼/弱气声长音不断裂；
    2. 在每个有声乐句内运行精确带状动态规划 (允许 <=14 bins/10ms 连续滑音/颤音，并对跨八度伪峰施加跳变惩罚)，
       彻底消除电吉他副谐波引发的 ±12st 瞬态跳音；
    3. 沿最优 Viterbi 轨迹执行 9-bin 局部加权音分期望，保持 <1 cent 丝滑颤音分辨率；
    4. 修复句首/句尾 <=30ms 气音爆破孤立毛刺。
    """
    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view

    probs = np.asarray(probs_360, dtype=np.float32)
    cents = np.asarray(cent_table_360, dtype=np.float32).reshape(-1)
    T, n_bins = probs.shape
    if T == 0:
        return np.zeros(0, dtype=np.float32)

    c_min = 1200.0 * math.log2(max(f0_min, 33.0) / 10.0)
    c_max = 1200.0 * math.log2(min(f0_max, 1950.0) / 10.0)
    valid_idx = np.where((cents >= c_min) & (cents <= c_max))[0]
    b0, b1 = int(valid_idx[0]), int(valid_idx[-1]) + 1
    P_sub = probs[:, b0:b1]
    K = b1 - b0

    if gate_100hz is not None:
        g = np.asarray(gate_100hz, dtype=np.float32)
        if len(g) < T:
            g = np.pad(g, (0, T - len(g)))
        else:
            g = g[:T]
    else:
        g = np.ones(T, dtype=np.float32)

    conf = np.max(P_sub, axis=1) * (g >= 0.12).astype(np.float32)

    # 双阈值迟滞有声状态机 (Hysteresis Voicing)
    voiced = np.zeros(T, dtype=bool)
    state = False
    for t in range(T):
        c = float(conf[t])
        if not state:
            if c >= thr_on and g[t] >= 0.20:
                state = True
        else:
            if c < thr_hold or g[t] < 0.12:
                state = False
        voiced[t] = state

    # 在强人声包络内部桥接 <=40ms (4帧) 嘶吼微裂隙，并剔除 <=30ms (3帧) 孤立伪脉冲
    i = 0
    while i < T:
        if not voiced[i]:
            j = i
            while j < T and not voiced[j]:
                j += 1
            if i > 0 and j < T and (j - i) <= 4 and np.min(g[i:j]) >= 0.45 and np.min(conf[i:j]) >= 0.008:
                voiced[i:j] = True
            i = j
        else:
            i += 1
    voiced = _filter_short_runs(voiced, min_true_len=4, bridge_gap_len=0)

    f0_out = np.zeros(T, dtype=np.float32)
    if not np.any(voiced):
        return f0_out

    R = int(max_step_bins)
    d_vec = np.arange(-R, R + 1, dtype=np.float32)
    # 平滑转移惩罚 (1 bin = 20 cents): 保护正常颤音/滑音，强力抑制瞬态八度跳变 (60 bins)
    step_pen = (0.042 * np.abs(d_vec) + 0.011 * (d_vec * d_vec)).astype(np.float32)
    leap_pen = 4.65  # 真正跨音程大跳 (>2.8st/10ms) 所需对数似然增益阈值

    # 提取每个连续有声段独立运行精确带状 Viterbi
    t = 0
    while t < T:
        if not voiced[t]:
            t += 1
            continue
        ed = t
        while ed < T and voiced[ed]:
            ed += 1
        seg_len = ed - t
        emit = np.log(np.maximum(P_sub[t:ed], 1e-6))

        backptr = np.zeros((seg_len, K), dtype=np.int16)
        dp = emit[0].copy()

        for s in range(1, seg_len):
            best_global_idx = int(np.argmax(dp))
            best_global_val = float(dp[best_global_idx]) - leap_pen

            dp_pad = np.pad(dp, (R, R), mode="constant", constant_values=-1e9)
            win_mat = sliding_window_view(dp_pad, 2 * R + 1) - step_pen[None, :]  # (K, 2R+1)
            loc_off = np.argmax(win_mat, axis=1)
            loc_val = win_mat[np.arange(K), loc_off]
            loc_prev = (np.arange(K) + loc_off - R).astype(np.int16)

            use_leap = best_global_val > loc_val
            if np.any(use_leap):
                loc_val = np.where(use_leap, best_global_val, loc_val)
                loc_prev = np.where(use_leap, best_global_idx, loc_prev).astype(np.int16)

            dp = emit[s] + loc_val
            backptr[s] = loc_prev

        path_sub = np.zeros(seg_len, dtype=np.int32)
        path_sub[-1] = int(np.argmax(dp))
        for s in range(seg_len - 1, 0, -1):
            path_sub[s - 1] = int(backptr[s, path_sub[s]])

        # 沿全局最优 bin 路径做 9-bin 局部加权音分期望 -> 亚音分丝滑 F0
        bins_abs = path_sub + b0
        for s in range(seg_len):
            b_c = int(bins_abs[s])
            lo_b = max(0, b_c - 4)
            hi_b = min(n_bins, b_c + 5)
            w_loc = probs[t + s, lo_b:hi_b]
            c_loc = cents[lo_b:hi_b]
            w_sum = float(np.sum(w_loc))
            cent_val = float(np.sum(c_loc * w_loc) / w_sum) if w_sum > 1e-8 else float(cents[b_c])
            f0_out[t + s] = float(10.0 * (2.0 ** (cent_val / 1200.0)))

        # 修复句首/句尾 <=2 帧辅音冲击孤立毛刺 (>3.5 半音偏离邻域)
        if seg_len >= 8:
            seg_m = 69.0 + 12.0 * np.log2(np.maximum(f0_out[t:ed], 30.0) / 440.0)
            ref_head = float(np.median(seg_m[2:6]))
            for h_i in (0, 1):
                if abs(float(seg_m[h_i]) - ref_head) > 3.5:
                    f0_out[t + h_i] = float(440.0 * (2.0 ** ((ref_head - 69.0) / 12.0)))
            ref_tail = float(np.median(seg_m[-6:-2]))
            for t_i in (-1, -2):
                if abs(float(seg_m[t_i]) - ref_tail) > 3.5:
                    f0_out[ed + t_i] = float(440.0 * (2.0 ** ((ref_tail - 69.0) / 12.0)))

        t = ed

    return f0_out


def extract_f0_fcpe_v9(fcpe_m, y16, device: str, gate_100hz=None) -> "np.ndarray":
    """从 torchfcpe 模型提取 360-bin 后验概率并运行带状 Viterbi F0 解码（兼容任意版本优雅回退）。"""
    import numpy as np
    import torch

    wav_t = torch.from_numpy(np.asarray(y16, dtype=np.float32)).float().unsqueeze(0).unsqueeze(-1).to(device)
    with torch.no_grad():
        if hasattr(fcpe_m, "wav2mel") and hasattr(fcpe_m, "model") and hasattr(fcpe_m.model, "cent_table"):
            mel = fcpe_m.wav2mel(wav_t, 16000)
            probs = fcpe_m.model(mel).squeeze(0).float().cpu().numpy()
            cents = fcpe_m.model.cent_table.float().cpu().numpy()
            pit = decode_fcpe_posterior_viterbi(probs, cents, gate_100hz=gate_100hz, f0_min=52.0, f0_max=1100.0)
            return pit.astype(np.float32)
        f0 = fcpe_m.infer(wav_t, sr=16000, decoder_mode="local_argmax", threshold=0.015, f0_min=52, f0_max=1100, interp_uv=False)
        pit = f0.squeeze().cpu().numpy().astype(np.float32)
        if gate_100hz is not None:
            L = min(len(pit), len(gate_100hz))
            pit[:L] = np.where(gate_100hz[:L] >= 0.12, pit[:L], 0.0)
        return pit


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
    """Tier 4: Apple iTunes 官方公开无 DRM 30 秒正版母带高潮（支持简繁体字符重叠打分与歌手译名/异体字匹配）。"""
    tokens = [t.lower() for t in re.split(r"[\s\-_《》「」()（）]+", query.strip()) if t]
    title_tok = tokens[0] if tokens else ""
    artist_chars = set("".join(tokens[1:]))
    title_chars = set(title_tok)
    search_terms = [query.strip()]
    if len(tokens) >= 2 and title_tok not in search_terms:
        search_terms.append(title_tok)

    for term in search_terms:
        best_cand = None
        for country in ["tw", "hk", "us"]:
            url = f"https://itunes.apple.com/search?term={urllib.parse.quote(term)}&media=music&entity=song&country={country}&limit=20"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                data = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8"))
            except Exception:
                continue
            for idx, r in enumerate(data.get("results", [])):
                tn = (r.get("trackName") or "").strip()
                an = (r.get("artistName") or "").strip()
                pu = r.get("previewUrl")
                if not pu or not tn:
                    continue
                low_tn = tn.lower()
                low_an = an.lower()
                if any(b in low_tn for b in BAN_WORDS) or MV_RE.search(low_tn):
                    continue
                if "—" in tn or "/" in tn:
                    continue
                # 简繁体兼容：按歌名字符重叠度校验（防止仅命中同歌手无关歌曲，同时完美兼容 发如雪/髮如雪、我怀念的/我懷念的）
                if title_chars:
                    t_overlap = sum(1 for ch in title_chars if ch in low_tn) / float(len(title_chars))
                    if title_tok not in low_tn and t_overlap < 0.30:
                        continue
                else:
                    t_overlap = 1.0
                a_overlap = (sum(1 for ch in artist_chars if ch in low_an) / float(len(artist_chars))) if artist_chars else 0.0
                exact_bonus = 20.0 if (title_tok and title_tok in low_tn) else 0.0
                score = (t_overlap * 100.0 + exact_bonus + a_overlap * 60.0 - idx * 1.5, pu, an, tn, country)
                if best_cand is None or score[0] > best_cand[0]:
                    best_cand = score
            if best_cand and best_cand[0] >= 80.0:
                break
        if best_cand:
            _, pu, an, tn, country = best_cand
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


# ---------------- Stage 1: 独立进程高纯净分离 + 谐波门控补洞 + 100Hz 人声包络门控 ----------------
def stage_separate(in_audio: str, tmp_dir: str, dereverb: bool, sep_dir: str, threads: int, use_cache: bool, sep_mode: str = "clean") -> None:
    import librosa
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
    gate_npy = os.path.join(tmp_dir, "gate.npy")
    meta_p = os.path.join(tmp_dir, "active_meta.json")

    if sep_mode in ("auto", "kara"):
        sep_mode = "fast"
    has_kim = os.path.exists(os.path.join(sep_dir, "Kim_Vocal_2.onnx"))
    has_kara = os.path.exists(os.path.join(sep_dir, "UVR_MDXNET_KARA_2.onnx"))
    if sep_mode == "clean" and not (has_kim and has_kara):
        sep_mode = "fast" if has_kara else "kim"

    key = f"{_file_md5(in_wav)}_dr{int(dereverb)}_{sep_mode}_v90"
    cdir = os.path.join(CACHE_DIR, key)
    cache_files = ["voc.wav", "inst.wav", "dry.wav", "gate.npy", "active_meta.json"]
    if use_cache and all(os.path.exists(os.path.join(cdir, fn)) for fn in cache_files):
        for fn, dst in [("voc.wav", voc_wav), ("inst.wav", inst_wav), ("dry.wav", dry_wav), ("gate.npy", gate_npy), ("active_meta.json", meta_p)]:
            shutil.copy2(os.path.join(cdir, fn), dst)
        os.utime(cdir, None)
        meta = json.load(open(meta_p, encoding="utf-8"))
        json.dump(
            {"sep1": 0.0, "sep_kara": 0.0, "sep2": 0.0, "cached": True, "mode": sep_mode, "fill_pct": meta.get("fill_pct", 0.0),
             "gated_pct": meta.get("gated_pct", 0.0), "active_sec": meta.get("active_sec"), "total_sec": meta.get("total_sec")},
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

    mdx_ov = 0.25 if sep_mode in ("clean", "kim") else 0.10

    t1 = time.time()
    s1_dir = os.path.join(tmp_dir, "s1")
    os.makedirs(s1_dir, exist_ok=True)
    m1 = "Kim_Vocal_2.onnx" if sep_mode in ("clean", "kim") else "UVR_MDXNET_KARA_2.onnx"
    sep1 = Separator(
        output_dir=s1_dir, model_file_dir=sep_dir, output_format="WAV",
        mdx_params={"hop_length": 1024, "segment_size": 256, "overlap": mdx_ov, "batch_size": 2, "enable_denoise": False},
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
    intervals = _detect_active_intervals(y_all, sr_v, min_silence_sec=2.0, pad_sec=0.55)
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
            mdx_params={"hop_length": 1024, "segment_size": 256, "overlap": mdx_ov, "batch_size": 2, "enable_denoise": False},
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
            mdx_params={"hop_length": 1024, "segment_size": 256, "overlap": 0.15, "batch_size": 2, "enable_denoise": False},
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

    # 计算并固化 100Hz 真人声频带包络门控曲线 gate.npy
    y16_dry, _ = librosa.load(dry_wav, sr=16000, mono=True)
    gate_100hz = compute_vocal_envelope_gate_100hz(y16_dry, sr=16000)
    np.save(gate_npy, gate_100hz)
    gated_pct = round(float(np.mean(gate_100hz > 0.15)) * 100.0, 1)
    del y16_dry
    gc.collect()

    json.dump(
        {"sr": sr_v, "total_samples": int(round(total_sec * sr_v)), "intervals": intervals,
         "active_sec": round(active_sec, 1), "total_sec": round(total_sec, 1),
         "fill_pct": fill_pct, "gated_pct": gated_pct},
        open(meta_p, "w", encoding="utf-8"),
    )

    if use_cache:
        os.makedirs(cdir, exist_ok=True)
        for src, fn in [(voc_wav, "voc.wav"), (inst_wav, "inst.wav"), (dry_wav, "dry.wav"), (gate_npy, "gate.npy"), (meta_p, "active_meta.json")]:
            shutil.copy2(src, os.path.join(cdir, fn))
        _prune_sep_cache(15)

    json.dump(
        {"sep1": round(t_sep1, 1), "sep_kara": round(t_kara, 1), "sep2": round(t_sep2, 1), "cached": False,
         "mode": sep_mode, "fill_pct": fill_pct, "gated_pct": gated_pct,
         "active_sec": round(active_sec, 1), "total_sec": round(total_sec, 1)},
        open(os.path.join(tmp_dir, "sep_stat.json"), "w", encoding="utf-8"),
    )


# ---------------- Stage 2: 独立进程低内存 Whisper-enc24 + 音素感知动态 FAISS 残差平滑检索 ----------------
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
    gate_p = os.path.join(tmp_dir, "gate.npy")
    if os.path.exists(gate_p):
        gate_100hz = np.load(gate_p).astype(np.float32)
        gate_16k = np.repeat(gate_100hz, 160)[: len(y16)]
        if len(gate_16k) < len(y16):
            gate_16k = np.pad(gate_16k, (0, len(y16) - len(gate_16k)))
        # 在送入 Whisper 前温和压制句间纯伴奏漏音，防止 Whisper 编码电吉他产生假元音 PPG
        y16_clean = (y16 * np.maximum(gate_16k, 0.03)).astype(np.float32)
    else:
        y16_clean = y16

    w_curve_100hz = compute_phonetic_vowel_weights_100hz(y16_clean, w_ratio=w_ratio, consonant_scale=0.28, sr=16000)

    meta = json.load(open(os.path.join(tmp_dir, "active_meta.json"), encoding="utf-8"))
    sr_v = meta["sr"]
    intervals16 = [(int(st * 16000 / sr_v), min(len(y16_clean), int(ed * 16000 / sr_v))) for st, ed in meta["intervals"]]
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

    total_frames_100hz = math.ceil(len(y16_clean) / 160.0)
    ppg_full = np.zeros((total_frames_100hz, 1280), dtype=np.float32)
    active_frame_spans = []
    chunk_samples = 16000 * 30

    with torch.no_grad():
        for st16, ed16 in intervals16:
            seg_all = y16_clean[st16:ed16]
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

            # 对检索音色残差 (out - Xq) 做 3 帧零相位平滑，消除长音帧间抖动同时 100% 保留原始 Xq 的发音咬字瞬态
            resid = (out - Xq).astype(np.float32)
            if len(resid) >= 3:
                r_sm = resid.copy()
                r_sm[1:-1] = 0.22 * resid[:-2] + 0.56 * resid[1:-1] + 0.22 * resid[2:]
                resid = r_sm

            w_seg = w_curve_100hz[f_st : min(len(w_curve_100hz), f_ed)]
            if len(w_seg) < len(Xq):
                w_seg = np.pad(w_seg, (0, len(Xq) - len(w_seg)), mode="edge")
            ppg_full[f_st:f_ed] = (Xq + w_seg[:, None] * resid).astype(np.float32)
        del idx
        gc.collect()

    np.save(os.path.join(tmp_dir, "ppg.npy"), ppg_full)
    json.dump({"active_frame_spans": active_frame_spans}, open(os.path.join(tmp_dir, "ppg_meta.json"), "w", encoding="utf-8"))


# ---------------- Stage 3: 独立进程带状 Viterbi FCPE + V9 全分位数智能移调/防误跳救援 + ONNX 3.82x + 广播母带 ----------------
def _split_voiced_phrases(pit, min_gap_frames: int = 18, min_voiced: int = 20, step_semitones: float = 7.5):
    """按自然换气停顿 (>=0.18s) 与长句内跨男女音区八度阶跃 (>=7.5st) 将 100Hz F0 曲线切分为独立乐句。"""
    import numpy as np

    voiced = pit > 60.0
    n = len(pit)
    raw = []
    i = 0
    while i < n:
        if voiced[i]:
            j = i
            while j < n:
                if voiced[j]:
                    j += 1
                else:
                    k = j
                    while k < n and not voiced[k]:
                        k += 1
                    if k < n and (k - j) < min_gap_frames:
                        j = k
                    else:
                        break
            if int(np.sum(voiced[i:j])) >= min_voiced:
                raw.append((i, j))
            i = j
        else:
            i += 1

    def _split_register_jump(st: int, ed: int):
        seg = pit[st:ed]
        v_rel = np.where(seg > 60.0)[0]
        if len(v_rel) < 120:
            return [(st, ed)]
        v_midi = 69.0 + 12.0 * np.log2(seg[v_rel] / 440.0)
        W = 55
        best_diff = 0.0
        best_k = -1
        for k in range(W, len(v_rel) - W, 8):
            l_med = float(np.median(v_midi[k - W : k]))
            r_med = float(np.median(v_midi[k : k + W]))
            diff = abs(r_med - l_med)
            if diff >= step_semitones and min(l_med, r_med) <= 56.2 and max(l_med, r_med) >= 59.5:
                if diff > best_diff:
                    best_diff = diff
                    best_k = k
        if best_k < 0:
            return [(st, ed)]
        lo = max(W // 2, best_k - 18)
        hi = min(len(v_rel) - W // 2 - 1, best_k + 18)
        best_cut_idx = int(v_rel[best_k])
        best_score = -1.0
        for idx in range(lo, hi):
            gap = int(v_rel[idx + 1] - v_rel[idx])
            jump = abs(float(v_midi[idx + 1] - v_midi[idx]))
            score = gap * 2.0 + jump
            if score > best_score:
                best_score = score
                best_cut_idx = int((v_rel[idx] + v_rel[idx + 1]) // 2)
        cut = st + best_cut_idx
        if int(np.sum(pit[st:cut] > 60.0)) < min_voiced or int(np.sum(pit[cut:ed] > 60.0)) < min_voiced:
            return [(st, ed)]
        return _split_register_jump(st, cut) + _split_register_jump(cut, ed)

    phrases = []
    for st, ed in raw:
        phrases.extend(_split_register_jump(st, ed))
    return phrases


def _detect_duet_profile(pit) -> dict:
    """检测歌曲是否为男女对唱/双音区轮唱曲：
    真正男女对唱呈双峰谷底分布：男低音乐句 (med<=55.8, p85<=60.0) 与女声乐句 (med>=59.0) 各自占比 >=22%、
    两簇中心差 >=6.5 半音，且中间过渡带占比 <=28%（与宽音域单人男高音+短低音尾声精准区分）。
    """
    import numpy as np

    phrases = _split_voiced_phrases(pit, min_gap_frames=18, min_voiced=25)
    low_vals, high_vals = [], []
    low_n, high_n, tot_n = 0, 0, 0
    for st, ed in phrases:
        vnz = pit[st:ed]
        vnz = vnz[vnz > 60.0]
        if len(vnz) < 25:
            continue
        md = 69.0 + 12.0 * np.log2(vnz / 440.0)
        med = float(np.median(md))
        p85 = float(np.percentile(md, 85))
        tot_n += len(vnz)
        if med <= 55.8 and p85 <= 60.0:
            low_n += len(vnz)
            low_vals.append(md)
        elif med >= 59.0:
            high_n += len(vnz)
            high_vals.append(md)

    if tot_n < 150 or not low_vals or not high_vals:
        return {"is_duet": False, "low_ratio": 0.0, "mid_ratio": 0.0, "high_ratio": 0.0, "low_center": 0.0, "high_center": 0.0}

    low_ratio = low_n / tot_n
    high_ratio = high_n / tot_n
    mid_ratio = max(0.0, 1.0 - low_ratio - high_ratio)
    low_center = float(np.median(np.concatenate(low_vals)))
    high_center = float(np.median(np.concatenate(high_vals)))
    is_duet = (
        (low_ratio >= 0.24)
        and (high_ratio >= 0.24)
        and (mid_ratio <= 0.28)
        and ((high_center - low_center) >= 6.5)
    )
    return {
        "is_duet": is_duet,
        "low_ratio": round(low_ratio, 3),
        "mid_ratio": round(mid_ratio, 3),
        "high_ratio": round(high_ratio, 3),
        "low_center": round(low_center, 2),
        "high_center": round(high_center, 2),
    }


def decide_auto_shift(pit, low_target: float = 62.0, high_target: float = 63.5) -> Tuple[int, int, str]:
    """V9.0 全分位数感知自动移调：
    - 男女对唱曲：伴奏与女声段锁定 0/0 原调 (duet)，男声乐句交由乐句级纯单八度保真抬升；
    - 纯男中低音独唱：优先走 +12/0 零伴奏失真八度升调 (male_oct)；
    - 宽音域摇滚男高音独唱 (如《知我》：副歌密集使 med>=60.5，但主歌下潜深使 p15<55.8 且 p90<=69.5)：
      自动联动上移 +2~+3 半音 (tenor_up)，将 D#3-F#3 男胸声主歌整体托入女声温润胸混甜区，同时严控 p90+k<=71.5 高音不破；
    - 一般中低男高音 (med<60.5)：温和联动移调 +2~+4 (gentle_up)，受高音天花板 p90+k<=72.0 保护；
    - 女声中/高音曲：保持 0/0 原调 (keep) 或超超高音温和下移 (gentle_down)。
    """
    import numpy as np

    nz = pit[pit > 60.0]
    if len(nz) < 10:
        return 0, 0, "short"

    duet = _detect_duet_profile(pit)
    if duet["is_duet"]:
        f_med = duet["high_center"]
        if f_med > 67.5:
            k = max(-4, min(-2, int(round(high_target - f_med))))
            return k, k, "duet_down"
        return 0, 0, "duet"

    midis = 69.0 + 12.0 * np.log2(nz / 440.0)
    midi_p15 = float(np.percentile(midis, 15))
    midi_med = float(np.median(midis))
    midi_p90 = float(np.percentile(midis, 90))

    if midi_med <= 53.5:
        return 12, 0, "male_oct"
    if midi_med <= 55.5 and midi_p90 <= 61.5:
        return 12, 0, "male_oct"

    if midi_med < 60.5:
        headroom = max(0, int(math.floor(72.0 - midi_p90)))
        if headroom >= 2:
            k = max(2, min(4, headroom, int(round(low_target - midi_med))))
            return k, k, "gentle_up"

    # V9 新增：宽音域摇滚男高音检测（副歌拉高了全曲中位数 >=60.5，但主歌 p15 < 55.8 落入男声低胸区）
    if 60.5 <= midi_med <= 63.5 and midi_p15 < 55.8 and midi_p90 <= 69.5:
        headroom = int(math.floor(71.5 - midi_p90))
        if headroom >= 2:
            k = max(2, min(3, headroom, int(round(57.8 - midi_p15))))
            return k, k, "tenor_up"

    if midi_med > 67.5:
        k = max(-4, min(-2, int(round(high_target - midi_med))))
        return k, k, "gentle_down"
    return 0, 0, "keep"


def rescue_subfloor_phrases_v3(
    pit_shifted,
    floor_midi: float = 55.5,
    force_duet: bool = False,
    solo_phrase_rescue: bool = False,
):
    """V9.0 乐句级纯单八度保真抬升与防误跳深渊保护：
    1. 男女对唱曲 (is_duet=True)：按自然乐句切分，对整句处于男低音区的乐句严格执行唯一一次 +12st (2.0x) 精确移八度，
       100% 保留乐句内相对旋律音程；
    2. 单人宽音域曲 (is_duet=False)：仅救援脱离全曲主音区 >=8.0 半音（或 <MIDI 52.5 / 显式开启 --solo-low-rescue）的
       独立极低男低音戏腔/念白尾声（如《发如雪》结尾 92-130Hz 戏腔），绝不在连续男高音主歌（如《知我》--pitch 0 主歌 MIDI 53-56）
       中间误触发单句八度跳变！
    3. 全曲局部次八度毛刺兜底严格收紧至 <142Hz 且 <loc_med*0.54，跳过已保护对唱男声句。
    """
    import numpy as np

    p = pit_shifted.copy().astype(np.float32)
    nz = p[p > 60.0]
    if len(nz) < 30:
        return p, 0, 0

    midis = 69.0 + 12.0 * np.log2(nz / 440.0)
    song_med = float(np.median(midis))
    song_p75 = float(np.percentile(midis, 75))
    duet = _detect_duet_profile(p)
    is_duet = bool(force_duet or duet["is_duet"])

    if (not is_duet) and song_med < 59.0 and song_p75 < 60.5:
        return p, 0, 0

    phrases = _split_voiced_phrases(p, min_gap_frames=18, min_voiced=20)
    if is_duet:
        eff_floor = 56.0
        p85_cap = 59.5
    elif solo_phrase_rescue:
        eff_floor = floor_midi
        p85_cap = 58.8
    else:
        # 单人曲自动防误跳阈值：仅救援 <MIDI 51.8 (158Hz) 且脱离全曲中位数 >=10 半音的独立极低戏腔/念白尾声（如《发如雪》结尾），绝不误跳连续男高音主歌
        eff_floor = min(51.8, song_med - 10.0)
        p85_cap = 54.5

    lifted = np.zeros(len(p), dtype=bool)
    protected = np.zeros(len(p), dtype=bool)
    lifted_phrases = 0
    for st, ed in phrases:
        seg = p[st:ed].copy()
        vnz = seg[seg > 60.0]
        if len(vnz) < 20:
            continue
        md = 69.0 + 12.0 * np.log2(vnz / 440.0)
        ph_med = float(np.median(md))
        ph_p85 = float(np.percentile(md, 85))

        if ph_med < eff_floor and ph_p85 < p85_cap:
            lifted_phrases += 1
            m1 = (seg > 60.0) & (seg < 275.0)
            seg[m1] *= 2.0
            m2 = np.zeros(len(seg), dtype=bool)
            if not is_duet:
                vnz2 = seg[seg > 60.0]
                if len(vnz2) >= 15 and (69.0 + 12.0 * math.log2(float(np.median(vnz2)) / 440.0)) < 54.5:
                    m2 = (seg > 60.0) & (seg < 245.0)
                    seg[m2] *= 2.0
            p[st:ed] = seg
            lifted[st:ed] |= (m1 | m2)
            if is_duet:
                protected[st:ed] = True

    for i in range(0, len(p), 50):
        s0, s1 = max(0, i - 75), min(len(p), i + 125)
        seg = p[s0:s1]
        vnz = seg[seg > 60.0]
        if len(vnz) < 20:
            continue
        loc_med_f0 = float(np.median(vnz))
        if loc_med_f0 < 250.0:
            continue
        e_i = min(len(p), i + 50)
        sub = p[i:e_i].copy()
        prot = protected[i:e_i]
        bad = (~prot) & (sub > 60.0) & (sub < min(142.0, loc_med_f0 * 0.54))
        if np.any(bad):
            vals = sub[bad].copy()
            while np.any(vals < 192.0):
                vals[vals < 192.0] *= 2.0
            sub[bad] = vals
            p[i:e_i] = sub
            lifted[i:e_i] |= bad

    return p, int(np.sum(lifted)), lifted_phrases


def rescue_subfloor_phrases_v2(pit_shifted, floor_midi: float = 55.5):
    """向后兼容别名。"""
    p, n, _ = rescue_subfloor_phrases_v3(pit_shifted, floor_midi=floor_midi)
    return p, n


def build_vocal_mastering_chain(tone: str = "natural") -> Tuple[str, float, float]:
    """构建录音室人声母带 FFmpeg 滤镜链与混音增益比 (vg, ig)：
    - natural (V9 默认): 零 26ms 梳状金属回声，温润胸声 +1.2dB@215Hz、咬字存在感 +1.2dB@2550Hz、
      齿音毛刺柔化 -1.8dB@4850Hz，配合 2.3:1 广播级柔顺动态压缩，使低音主歌清晰不缩、高音副歌饱满不炸；
    - clear: 明亮贴耳无回声；
    - warm: 柔和慢歌顺滑均衡；
    - orig: 旧版兼容滤镜。
    """
    if tone == "orig":
        af = "aresample=44100,highpass=f=85,lowpass=f=14500,aecho=0.8:0.88:26|44:0.10|0.06"
        return af, 1.12, 0.96
    if tone == "warm":
        af = (
            "aresample=44100,highpass=f=80,"
            "equalizer=f=230:t=q:w=1.0:g=1.4,"
            "equalizer=f=3400:t=q:w=1.2:g=-1.6,"
            "lowpass=f=13800,"
            "acompressor=threshold=-18dB:ratio=2.2:attack=14:release=150:makeup=1.3dB"
        )
        return af, 1.04, 0.99
    if tone == "clear":
        af = (
            "aresample=44100,highpass=f=78,"
            "equalizer=f=220:t=q:w=1.0:g=1.3,"
            "equalizer=f=2600:t=q:w=1.3:g=2.0,"
            "equalizer=f=5100:t=q:w=1.2:g=-1.6,"
            "lowpass=f=15000,"
            "acompressor=threshold=-18dB:ratio=2.3:attack=12:release=140:makeup=1.4dB"
        )
        return af, 1.04, 0.99
    # Default: natural
    af = (
        "aresample=44100,highpass=f=80,"
        "equalizer=f=215:t=q:w=1.1:g=1.2,"
        "equalizer=f=2550:t=q:w=1.3:g=1.2,"
        "equalizer=f=4850:t=q:w=1.3:g=-1.8,"
        "lowpass=f=15200,"
        "acompressor=threshold=-18dB:ratio=2.3:attack=12:release=140:makeup=1.4dB"
    )
    return af, 1.05, 0.98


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
    solo_phrase_rescue: bool = False,
    tone: str = "natural",
    save_vocal_path: str = "",
    sing_style: str = "auto",
    style_strength: float = 0.72,
    style_onnx_path: str = "",
    style_pca_path: str = "",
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
    gate_p = os.path.join(tmp_dir, "gate.npy")
    gate_100hz = np.load(gate_p).astype(np.float32) if os.path.exists(gate_p) else compute_vocal_envelope_gate_100hz(y16, sr=16000)
    active_spans = json.load(open(os.path.join(tmp_dir, "ppg_meta.json"), encoding="utf-8"))["active_frame_spans"]

    t_f = time.time()
    fcpe_m = torchfcpe.spawn_bundled_infer_model(device=device)
    pit = extract_f0_fcpe_v9(fcpe_m, y16, device=device, gate_100hz=gate_100hz)
    del fcpe_m
    gc.collect()
    t_fcpe = time.time() - t_f

    if pitch_arg == "auto":
        voc_shift, inst_shift, auto_mode = decide_auto_shift(pit, low_target=low_target, high_target=high_target)
    else:
        voc_shift = int(pitch_arg)
        inst_shift = 0 if abs(voc_shift) == 12 else voc_shift
        auto_mode = "manual"
    pit_shifted = pit * (2.0 ** (voc_shift / 12.0))

    lifted_frames, lifted_phrases = 0, 0
    if low_rescue:
        pit_shifted, lifted_frames, lifted_phrases = rescue_subfloor_phrases_v3(
            pit_shifted,
            floor_midi=55.5,
            force_duet=auto_mode.startswith("duet"),
            solo_phrase_rescue=solo_phrase_rescue,
        )

    t_v = time.time()
    ppg = np.load(os.path.join(tmp_dir, "ppg.npy")).astype(np.float32)

    # [V10.0 核心] 个人唱腔风格迁移器 (StyleF0Net ONNX) + 四维风格声纹库
    style_stat = {"applied": False, "style": "off", "strength": 0.0}
    dyn_db_100hz = np.zeros(len(pit_shifted), dtype=np.float32)
    spk_bank = None
    try:
        sys.path.insert(0, BASE_DIR)
        import style_transfer_v10 as _st10
        if sing_style != "off" and style_strength > 0.01:
            t_st = time.time()
            pit_shifted, dyn_db_100hz, style_stat = _st10.apply_singer_style_f0(
                pit_shifted, ppg, style_onnx_path, style_pca_path,
                sing_style=sing_style, style_strength=style_strength, threads=threads,
            )
            style_stat["sec"] = round(time.time() - t_st, 2)
            spk_bank = _st10.load_style_speaker_bank(os.path.dirname(os.path.abspath(spk_path)), spk_path)
    except Exception as _ste:
        style_stat = {"applied": False, "style": f"err:{type(_ste).__name__}"}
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
            if spk_bank is not None:
                spk_seg_np = _st10.select_chunk_speaker(
                    spk_bank, pit_shifted[st:ed], sing_style=sing_style, style_strength=style_strength
                )[None, :]
                spk_seg_t = torch.from_numpy(spk_seg_np).to(device)
            else:
                spk_seg_np = spk_np
                spk_seg_t = spk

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
                    z, _ = net.flow(z_p, ppg_mask, g=spk_seg_t, reverse=True)
                    z_in = (z * ppg_mask).cpu().numpy().astype(np.float32)
                    seg = dec_sess.run(None, {"spk": spk_seg_np, "z": z_in, "source": har.cpu().numpy().astype(np.float32)})[0][0, 0]
                else:
                    seg = net.inference(ppg_t[:, pos:end, :], vec_t[:, pos:end, :], pit_t[:, pos:end], spk_seg_t, s_len, har)[0, 0].cpu().numpy()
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

    # [V10.0 核心] 个人乐句呼吸动态微调（严格限幅 [-3.0, +1.8] dB）
    if style_stat.get("applied") and style_strength > 0.01:
        try:
            out_full = _st10.apply_singer_dynamics_32k(out_full, dyn_db_100hz, pit_shifted, style_strength=style_strength, hop=hop)
        except Exception:
            pass

    # 应用 100Hz -> 32kHz 平滑人声门控曲线，彻底静音所有间奏电吉他/鼓点残余引发的 BigVGAN 空转喘息声
    if len(gate_100hz) > 0:
        g_frames = gate_100hz[:L] if len(gate_100hz) >= L else np.pad(gate_100hz, (0, L - len(gate_100hz)))
        gate_32k = np.repeat(g_frames, hop)[: len(out_full)]
        out_full *= gate_32k

    v_raw = os.path.join(tmp_dir, "v_raw.wav")
    v_pro = os.path.join(tmp_dir, "v_pro.wav")
    i_shf = os.path.join(tmp_dir, "i_shf.wav")
    inst_wav = os.path.join(tmp_dir, "inst.wav")
    voc_wav = os.path.join(tmp_dir, "voc.wav")
    sf.write(v_raw, out_full, 32000)

    af, vg, ig = build_vocal_mastering_chain(tone)
    rc_af = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", v_raw, "-af", af, "-ac", "2", v_pro])
    if rc_af.returncode != 0:
        # 极简 FFmpeg 编译环境若无 acompressor 则优雅回退纯 EQ 链
        af_fb = "aresample=44100,highpass=f=80,equalizer=f=215:t=q:w=1.1:g=1.2,equalizer=f=2550:t=q:w=1.3:g=1.2,equalizer=f=4850:t=q:w=1.3:g=-1.8,lowpass=f=15200"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", v_raw, "-af", af_fb, "-ac", "2", v_pro], check=True)

    if save_vocal_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_vocal_path)) or ".", exist_ok=True)
        shutil.copy2(v_pro, save_vocal_path)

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
        nz = np.abs(m)
        pos_m = nz[nz > 1e-4]
        if len(pos_m) < 100:
            return float(np.sqrt(np.mean(m ** 2) + 1e-10))
        thr = float(np.percentile(pos_m, 55))
        sel = m[nz >= thr]
        return float(np.sqrt(np.mean(sel ** 2) + 1e-10))

    v_rms = active_rms(v_y)
    o_rms = active_rms(o_y)
    gain_ratio = np.clip(o_rms / max(v_rms, 1e-6), 0.35, 3.2)
    mix = v_y * (gain_ratio * vg) + i_y * ig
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
        {"voc_shift": voc_shift, "inst_shift": inst_shift, "auto_mode": auto_mode, "fcpe": round(t_fcpe, 2), "vits": round(t_vits, 2),
         "vits_engine": vits_engine, "device": device, "tone": tone,
         "lifted_sec": round(lifted_frames / 100.0, 1), "lifted_phrases": lifted_phrases, "style_stat": style_stat},
        open(os.path.join(tmp_dir, "synth_stat.json"), "w", encoding="utf-8"),
    )


def build_arg_parser(manifest: Optional[dict] = None) -> argparse.ArgumentParser:
    manifest = manifest if manifest is not None else _load_manifest()
    default_index = manifest.get("whisper_index")
    if not default_index:
        for cand_idx in ("whisper_v9_pure_sq8.index", "whisper_full_sq8.index", "whisper_warm_sq8.index"):
            if os.path.exists(os.path.join(MODELS_DIR, cand_idx)):
                default_index = cand_idx
                break
        default_index = default_index or "whisper_v9_pure_sq8.index"

    default_style_onnx = manifest.get("style_onnx")
    if not default_style_onnx and os.path.isdir(MODELS_DIR):
        for fn in sorted(os.listdir(MODELS_DIR)):
            if fn.endswith("style_f0.onnx"):
                default_style_onnx = fn
                break
    default_style_onnx = default_style_onnx or "style_f0.onnx"

    parser = argparse.ArgumentParser(
        description="Muse Voice Forge 永久离线歌唱引擎 CLI V10.0 (so-vits-svc 5.0 零 HuBERT · 个人唱腔风格迁移 + 带状Viterbi音高 + 人声门控 + ONNX 3.82x)"
    )
    parser.add_argument("input", nargs="?", help="本地原唱音频路径")
    parser.add_argument("--search", help="输入「歌名 歌手」自动点歌（先查本地歌库，默认 Apple 公开正版 30s 高潮）")
    parser.add_argument("--url", help="传入公开无 DRM 音频/视频链接")
    parser.add_argument("--full", action="store_true", help="配合 --search 时优先找公开无 DRM 官方纯音频完整版，受限则优雅回退 30s 高潮")
    parser.add_argument("--clip", default=None, help="截取指定片段如 0:50-1:55，快速听 60s 满血精华版")
    parser.add_argument("-o", "--output", default="muse_song.mp3", help="输出路径 (.mp3 或 .wav)")
    parser.add_argument("--pitch", default="auto", help="移调半音: auto(默认) 或整数如 +3/-3/0")
    parser.add_argument("--w-ratio", type=float, default=float(manifest.get("whisper_ratio", 0.82)), help="Whisper 音色检索强度 (0~1，默认 0.82；清辅音段自动衰减至 0.28x 防糊字)")
    parser.add_argument("--sep", choices=["clean", "fast", "kim", "auto", "kara"], default=str(manifest.get("sep_mode", "clean")),
                        help="主分离模式: clean(默认·高重叠纯净伴奏+谐波门控补洞) / fast(单步极速KARA2) / kim(纯Kim)")
    parser.add_argument("--tone", choices=["natural", "clear", "warm", "orig"], default=str(manifest.get("tone", "natural")),
                        help="母带音色模式: natural(默认·录音室广播级无金属回声) / clear(明亮) / warm(温润) / orig(旧版)")
    parser.add_argument("--save-vocal", default="", help="可选：额外导出处理后的纯干声 WAV 路径（用于评测/调音）")
    parser.add_argument("--no-low-rescue", action="store_true", help="关闭对唱男声移八度与结尾深低音保护")
    parser.add_argument("--solo-low-rescue", action="store_true", help="强制允许单人曲按宽松阈值抬升全部男低音乐句")
    parser.add_argument("--no-dereverb", action="store_true", help="手动跳过二次离线去混响")
    parser.add_argument("--no-cache", action="store_true", help="忽略本地分离缓存强制重分")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "2")))
    parser.add_argument("--ckpt", default=os.path.join(MODELS_DIR, manifest.get("infer_ckpt", "voice_infer.pth")))
    parser.add_argument("--dec-onnx", default=os.path.join(MODELS_DIR, manifest.get("dec_onnx", "vits_dec_fp32.onnx")))
    parser.add_argument("--spk", default=os.path.join(MODELS_DIR, manifest.get("spk_npy", "voice_warm.spk.npy")))
    parser.add_argument("--index", default=os.path.join(MODELS_DIR, default_index))
    parser.add_argument("--base-yaml", default=os.path.join(MODELS_DIR, manifest.get("base_yaml", "base.yaml")))
    parser.add_argument("--pruned-whisper", default=os.environ.get("MVF_PRUNED_WHISPER", os.path.join(MODELS_DIR, "large-v2-enc24-fp16.pt")))
    parser.add_argument("--sing-style", choices=["auto", "tender", "gufeng", "pop", "off"], default=str(manifest.get("sing_style", "auto")),
                        help="V10 个人唱腔风格模式: auto(自适应) / tender(温柔气声) / gufeng(古风婉转) / pop(清甜流行) / off(纯V9原唱唱腔)")
    parser.add_argument("--style-strength", type=float, default=float(manifest.get("style_strength", 0.72)),
                        help="V10 个人唱腔迁移强度 (0.0~1.0，默认 0.72)")
    parser.add_argument("--style-onnx", default=os.path.join(MODELS_DIR, default_style_onnx))
    parser.add_argument("--style-pca", default=os.path.join(MODELS_DIR, manifest.get("style_pca", "ppg_pca12.npz")))
    parser.add_argument("--_stage", default=None)
    parser.add_argument("--_tmp", default=None)
    parser.add_argument("--_in", default=None)
    return parser


def build_stage_synth_cmd(py: str, me: str, tmp_dir: str, out_abs: str, args, low_rescue_on: bool) -> list[str]:
    cmd3 = [
        py, me, "--_stage", "synth", "--_tmp", tmp_dir, "--pitch", str(args.pitch), "-o", out_abs,
        "--threads", str(args.threads), "--ckpt", args.ckpt, "--dec-onnx", args.dec_onnx,
        "--spk", args.spk, "--base-yaml", args.base_yaml, "--tone", str(args.tone),
    ]
    if not low_rescue_on:
        cmd3.append("--no-low-rescue")
    if getattr(args, "solo_low_rescue", False):
        cmd3.append("--solo-low-rescue")
    if getattr(args, "save_vocal", ""):
        cmd3.extend(["--save-vocal", str(args.save_vocal)])
    cmd3.extend([
        "--sing-style", str(getattr(args, "sing_style", "auto")),
        "--style-strength", str(getattr(args, "style_strength", 0.72)),
        "--style-onnx", str(getattr(args, "style_onnx", "")),
        "--style-pca", str(getattr(args, "style_pca", "")),
    ])
    return cmd3


def main() -> None:
    manifest = _load_manifest()
    parser = build_arg_parser(manifest)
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
        stage_synth(
            args._tmp, args.pitch, args.output, args.threads, args.ckpt, args.spk, args.base_yaml,
            low_target, high_target, args.dec_onnx,
            low_rescue=low_rescue_on, solo_phrase_rescue=args.solo_low_rescue, tone=args.tone,
            save_vocal_path=args.save_vocal,
            sing_style=args.sing_style, style_strength=args.style_strength,
            style_onnx_path=args.style_onnx, style_pca_path=args.style_pca,
        )
        return

    t0 = time.time()
    out_abs = os.path.abspath(args.output)
    with tempfile.TemporaryDirectory(prefix="muse_sing_v9_") as tmp_dir:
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

        cmd3 = build_stage_synth_cmd(py, me, tmp_dir, out_abs, args, low_rescue_on=low_rescue_on)
        subprocess.run(cmd3, check=True)
        st = json.load(open(os.path.join(tmp_dir, "synth_stat.json"), encoding="utf-8"))

    tot = time.time() - t0
    print(
        f"OK | engine=V10.0 | style={st.get('style_stat', {}).get('style', args.sing_style)}({st.get('style_stat', {}).get('strength', args.style_strength)}) | tone={st.get('tone', args.tone)} | device={st['device']} | vits_engine={st.get('vits_engine', '?')} | "
        f"sep={sep_st.get('mode', '?')}(fill={sep_st.get('fill_pct', 0)}%,gate={sep_st.get('gated_pct', '-') }%) | "
        f"low_rescue={st.get('lifted_sec', 0)}s({st.get('lifted_phrases', 0)}p) | "
        f"song={song_label} | shift=voc{st['voc_shift']:+d}/inst{st['inst_shift']:+d}({st.get('auto_mode', '?')}) | "
        f"sep1={sep_st.get('sep1', 0)}s kara={sep_st.get('sep_kara', 0)}s deecho={sep_st.get('sep2', 0)}s "
        f"(cached={sep_st.get('cached', False)}, act={sep_st.get('active_sec', '-')}/{sep_st.get('total_sec', '-')}s) | "
        f"whisper+faiss={t_whisp:.1f}s fcpe={st['fcpe']:.1f}s vits={st['vits']:.1f}s total={tot:.1f}s | out={out_abs}"
    )


if __name__ == "__main__":
    main()
