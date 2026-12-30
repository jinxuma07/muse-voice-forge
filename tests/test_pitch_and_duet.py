#!/usr/bin/env python3
"""Muse Voice Forge V9.0 全曲风智能移调、带状 Viterbi F0 解码、人声门控防电吉他幻觉与音素感知检索 20 项回归测试。"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SING_CLI = REPO_ROOT / "deploy" / "singing" / "sing_cli.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location("mvf_sing_cli", str(SING_CLI))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def midi2hz(m):
    return 440.0 * (2.0 ** ((np.asarray(m, dtype=np.float32) - 69.0) / 12.0))


def sil(dur_sec: float):
    return np.zeros(int(dur_sec * 100), dtype=np.float32)


def run_all_tests() -> None:
    mod = _load_cli()
    rng = np.random.default_rng(2026)

    def mk_phrase(dur_sec: float, midis_seq, noise_std: float = 0.25):
        n = int(dur_sec * 100)
        seg_n = max(1, n // len(midis_seq))
        parts = [midi2hz(m + rng.normal(0, noise_std, seg_n)) for m in midis_seq]
        out = np.concatenate(parts)[:n].astype(np.float32)
        if len(out) > 120:
            out[50:56] = 0.0  # 60ms 词内清辅音短停顿，绝不应拆断乐句
        return out

    # 1. 标准男女交替轮唱 + 柔声低吟尾声 + 女声副歌内短时叠唱跌落
    duet_std = np.concatenate([
        sil(2.0),
        mk_phrase(2.8, [49, 51, 53, 51, 49]), sil(0.35),
        mk_phrase(2.8, [48, 50, 53, 52, 50]), sil(0.35),
        mk_phrase(2.8, [51, 53, 54, 52, 50]), sil(0.35),
        mk_phrase(2.8, [49, 51, 53, 50, 48]), sil(0.40),
        mk_phrase(2.8, [61, 63, 65, 63, 61]), sil(0.35),
        mk_phrase(2.8, [60, 62, 65, 64, 62]), sil(0.35),
        mk_phrase(2.8, [63, 65, 66, 64, 62]), sil(0.35),
        mk_phrase(2.8, [61, 63, 65, 62, 60]), sil(1.20),
        mk_phrase(2.8, [51, 53, 56, 54, 52]), sil(0.30),
        mk_phrase(2.8, [52, 54, 57, 55, 53]), sil(0.30),
        mk_phrase(2.8, [53, 55, 57, 56, 54]), sil(0.30),
        mk_phrase(2.8, [51, 53, 55, 53, 51]), sil(0.35),
        mk_phrase(3.0, [63, 65, 68, 70, 68]), sil(0.25),
        mk_phrase(3.0, [65, 68, 70, 67, 65]), sil(0.25),
        np.concatenate([mk_phrase(1.4, [63, 66, 68]), midi2hz([48.0] * 25), mk_phrase(1.3, [65, 63, 61])]), sil(1.5),
        mk_phrase(4.0, [55, 56, 58, 60, 62, 61, 58]), sil(0.5),
        mk_phrase(4.0, [54, 56, 59, 61, 63, 60, 57]), sil(1.0),
    ])
    vs, is_, mode = mod.decide_auto_shift(duet_std)
    assert (vs, is_, mode) == (0, 0, "duet"), f"Case 1 fail: {(vs, is_, mode)}"
    p1, nl1, np1 = mod.rescue_subfloor_phrases_v3(duet_std, force_duet=True)
    m1 = 69.0 + 12.0 * np.log2(p1[p1 > 60.0] / 440.0)
    assert np1 == 8 and np.mean(m1 < 54.0) < 0.01 and np.max(m1) < 72.5
    print(f"[PASS 01] 标准男女轮唱: shift={vs}/{is_}({mode}), lifted={nl1/100:.1f}s ({np1}p)")

    # 2. 零停顿 (0.05s) 无缝男女接唱 -> 跨音区阶跃精确劈句
    duet_nogap = np.concatenate([
        sil(1.0),
        mk_phrase(3.0, [49, 51, 53, 52, 50]), sil(0.05),
        mk_phrase(3.0, [61, 63, 65, 64, 62]), sil(0.05),
        mk_phrase(3.0, [51, 53, 55, 54, 52]), sil(0.05),
        mk_phrase(3.0, [63, 66, 69, 67, 65]), sil(1.0),
    ])
    assert mod.decide_auto_shift(duet_nogap) == (0, 0, "duet")
    p2, nl2, np2 = mod.rescue_subfloor_phrases_v3(duet_nogap, force_duet=True)
    m2 = 69.0 + 12.0 * np.log2(p2[p2 > 60.0] / 440.0)
    assert np2 == 2 and np.mean(m2 < 56.0) < 0.02 and np.max(m2) < 72.0
    print(f"[PASS 02] 零停顿男女无缝接唱: lifted={nl2/100:.1f}s ({np2}p)")

    # 3. 男女对唱手动 --pitch 0 依然生效
    _, nl3, np3 = mod.rescue_subfloor_phrases_v3(duet_std, force_duet=False)
    assert np3 == 8 and nl3 > 2000
    print(f"[PASS 03] 男女对唱手动 --pitch 0: lifted={nl3/100:.1f}s ({np3}p)")

    # 4. 纯男低音独唱 -> +12/0 零伴奏失真
    male_low = np.concatenate([
        sil(1.0),
        mk_phrase(4.0, [48, 50, 52, 53, 51]), sil(0.4),
        mk_phrase(4.0, [49, 51, 54, 55, 52]), sil(0.4),
        mk_phrase(4.0, [50, 52, 55, 56, 53]), sil(0.4),
        mk_phrase(4.0, [48, 50, 53, 51, 49]), sil(1.0),
    ])
    assert mod.decide_auto_shift(male_low) == (12, 0, "male_oct")
    _, nl4, np4 = mod.rescue_subfloor_phrases_v3(male_low * 2.0, force_duet=False)
    assert nl4 == 0 and np4 == 0
    print("[PASS 04] 纯男低音独唱: shift=+12/0(male_oct), rescue=0")

    # 5. 中低男独唱 (med~54.5, p90<=61.5) -> +12/0 避免硬拉伴奏
    male_mid = np.concatenate([
        sil(1.0),
        mk_phrase(4.0, [52, 54, 56, 55, 53]), sil(0.4),
        mk_phrase(4.0, [53, 55, 58, 59, 55]), sil(0.4),
        mk_phrase(4.0, [52, 54, 57, 56, 54]), sil(1.0),
    ])
    assert mod.decide_auto_shift(male_mid) == (12, 0, "male_oct")
    print("[PASS 05] 中低男独唱(med=54.5): shift=+12/0(male_oct)")

    # 6. 宽音域男高音独唱 + 结尾极低男低音戏腔 (如《发如雪》含 91Hz 次八度跌落)
    wide_tenor = np.concatenate([
        sil(1.0),
        mk_phrase(4.0, [56, 57, 59, 58, 56]), sil(0.4),
        mk_phrase(4.0, [57, 58, 60, 59, 57]), sil(0.4),
        mk_phrase(4.0, [56, 58, 60, 59, 57]), sil(0.4),
        mk_phrase(4.0, [62, 64, 66, 67, 64]), sil(0.4),
        mk_phrase(4.0, [63, 65, 67, 65, 63]), sil(0.4),
        mk_phrase(4.0, [62, 64, 67, 66, 63]), sil(0.8),
        mk_phrase(3.0, [46, 48, 49, 47, 45]), sil(0.3),
        np.concatenate([mk_phrase(1.5, [47, 49, 48]), np.full(30, 91.0, dtype=np.float32), mk_phrase(1.2, [48, 46])]),
        sil(1.0),
    ])
    vs6, is6, mode6 = mod.decide_auto_shift(wide_tenor)
    assert mode6 == "gentle_up" and 2 <= vs6 <= 4 and vs6 == is6
    wt_s = wide_tenor * (2.0 ** (vs6 / 12.0))
    p6, _, np6 = mod.rescue_subfloor_phrases_v3(wt_s, force_duet=False)
    assert np.allclose(p6[:2700], wt_s[:2700])
    end_m = 69.0 + 12.0 * np.log2(p6[2750:][p6[2750:] > 60.0] / 440.0)
    assert np6 == 2 and np.mean(end_m < 55.0) == 0.0
    print(f"[PASS 06] 宽音域男高音+结尾低音戏腔(含91Hz): shift={vs6}/{is6}({mode6}), 结尾救回={np6}p")

    # 7. 纯女中音独唱
    female_mid = np.concatenate([
        sil(1.0),
        mk_phrase(4.0, [58, 60, 62, 61, 59]), sil(0.4),
        mk_phrase(4.0, [60, 62, 65, 64, 61]), sil(0.4),
        mk_phrase(4.0, [62, 65, 68, 67, 64]), sil(1.0),
    ])
    assert mod.decide_auto_shift(female_mid) == (0, 0, "keep")
    assert mod.rescue_subfloor_phrases_v3(female_mid, force_duet=False)[1:] == (0, 0)
    print("[PASS 07] 纯女中音独唱: keep, rescue=0")

    # 8. 女声高音戏腔独唱
    female_high = np.concatenate([
        sil(1.0),
        mk_phrase(4.0, [60, 63, 65, 64, 62]), sil(0.4),
        mk_phrase(4.0, [65, 68, 72, 74, 70]), sil(0.4),
        mk_phrase(4.0, [63, 67, 71, 69, 65]), sil(1.0),
    ])
    assert mod.decide_auto_shift(female_high) == (0, 0, "keep")
    assert mod.rescue_subfloor_phrases_v3(female_high, force_duet=False)[1:] == (0, 0)
    print("[PASS 08] 女声高音戏腔独唱: keep, rescue=0")

    # 9. 低音女声独唱 (主歌57 + 副歌65) -> 绝不误判 duet
    alto = np.concatenate([
        sil(1.0),
        mk_phrase(4.0, [56.5, 57.5, 59, 58, 57]), sil(0.4),
        mk_phrase(4.0, [57, 58, 60, 59, 57]), sil(0.4),
        mk_phrase(4.0, [62, 64, 66, 65, 63]), sil(0.4),
        mk_phrase(4.0, [63, 65, 67, 65, 62]), sil(1.0),
    ])
    vs9, is9, mode9 = mod.decide_auto_shift(alto)
    assert not mode9.startswith("duet")
    assert mod.rescue_subfloor_phrases_v3(alto * (2.0 ** (vs9 / 12.0)), force_duet=False)[1:] == (0, 0)
    print(f"[PASS 09] 低音女声独唱: shift={vs9}/{is9}({mode9}), 0误伤")

    # 10. 纯男低音手动 --pitch 0 -> 尊重手动低音意图
    assert mod.rescue_subfloor_phrases_v3(male_low, force_duet=False)[1:] == (0, 0)
    print("[PASS 10] 纯男低音手动 --pitch 0: 尊重手动意图, rescue=0")

    # 11. 非对称男女合唱 (25%男 + 75%女)
    asym = np.concatenate([
        sil(1.0),
        mk_phrase(3.5, [49, 51, 53, 52, 50]), sil(0.35),
        mk_phrase(3.5, [50, 52, 54, 51, 49]), sil(0.40),
        mk_phrase(3.5, [61, 63, 65, 64, 62]), sil(0.35),
        mk_phrase(3.5, [62, 65, 67, 65, 63]), sil(0.35),
        mk_phrase(3.5, [63, 66, 68, 66, 64]), sil(0.35),
        mk_phrase(3.5, [61, 64, 66, 63, 61]), sil(0.35),
        mk_phrase(3.5, [62, 65, 68, 66, 63]), sil(0.35),
        mk_phrase(3.5, [61, 63, 65, 62, 60]), sil(1.0),
    ])
    assert mod.decide_auto_shift(asym) == (0, 0, "duet")
    assert mod.rescue_subfloor_phrases_v3(asym, force_duet=True)[2] == 2
    print("[PASS 11] 非对称男女合唱(25%男+75%女): duet, 抬升=2p")

    # 12. 对唱真实极低男音旋律 (87.3/103.8/189/174.6Hz 整句) -> 严格统一 2.00x
    real_low = np.concatenate([
        np.full(30, 87.3, dtype=np.float32),
        np.full(40, 103.8, dtype=np.float32),
        np.full(40, 103.8, dtype=np.float32),
        np.full(30, 87.3, dtype=np.float32),
        np.full(40, 189.0, dtype=np.float32),
        np.full(40, 174.6, dtype=np.float32),
    ])
    duet_low_a = np.concatenate([
        sil(1.0), mk_phrase(3.5, [49, 51, 53, 51, 49]), sil(0.35),
        real_low, sil(0.40),
        mk_phrase(4.0, [61, 63, 65, 63, 61]), sil(0.35),
        mk_phrase(4.0, [62, 65, 68, 66, 63]), sil(1.0),
    ])
    assert mod.decide_auto_shift(duet_low_a) == (0, 0, "duet")
    p12, _, _ = mod.rescue_subfloor_phrases_v3(duet_low_a, force_duet=True)
    seg12 = p12[485 : 485 + len(real_low)]
    assert np.allclose(seg12 / real_low, 2.0, atol=1e-4)
    print(f"[PASS 12] 对唱真实极低男音整句(87/104/189Hz): 严格纯 2.00x ({np.min(seg12):.1f}-{np.max(seg12):.1f}Hz)")

    # 13. 对唱独立极低男音短句 (87.3/103.8Hz) -> 严格统一 2.00x
    real_low_iso = np.concatenate([
        np.full(30, 87.3, dtype=np.float32),
        np.full(40, 103.8, dtype=np.float32),
        np.full(40, 103.8, dtype=np.float32),
        np.full(30, 87.3, dtype=np.float32),
    ])
    duet_low_b = np.concatenate([
        sil(1.0), mk_phrase(3.5, [49, 51, 53, 51, 49]), sil(0.35),
        real_low_iso, sil(0.35),
        mk_phrase(1.2, [54, 53]), sil(0.40),
        mk_phrase(4.0, [61, 63, 65, 63, 61]), sil(0.35),
        mk_phrase(4.0, [62, 65, 68, 66, 63]), sil(1.0),
    ])
    p13, _, _ = mod.rescue_subfloor_phrases_v3(duet_low_b, force_duet=True)
    seg13 = p13[485 : 485 + len(real_low_iso)]
    assert np.allclose(seg13 / real_low_iso, 2.0, atol=1e-4)
    print(f"[PASS 13] 对唱独立低音短句(87/104Hz): 严格纯 2.00x ({np.min(seg13):.1f}-{np.max(seg13):.1f}Hz)")

    # 14. 真实低男中音句 (MIDI 47-51) -> 精准只抬 1 次八度
    low_bari = mk_phrase(3.0, [47, 48, 50, 49, 47])
    duet_bari = np.concatenate([sil(1.0), low_bari, sil(0.4), mk_phrase(3.5, [61, 63, 65, 63, 61]), sil(1.0)])
    p14, _, _ = mod.rescue_subfloor_phrases_v3(duet_bari, force_duet=True)
    seg14 = p14[100 : 100 + len(low_bari)]
    seg14_nz = seg14[seg14 > 60.0]
    assert np.min(seg14_nz) > 220.0 and np.max(seg14_nz) < 340.0
    print(f"[PASS 14] 真实低男中音句(MIDI 47-51): 精准单八度抬升 ({np.min(seg14_nz):.0f}-{np.max(seg14_nz):.0f}Hz)")

    # 15. [V9 核心] 《知我》原型宽音域摇滚男高音 (副歌重使 med~61.2>=60.5，但主歌下潜 MIDI 52-55 使 p15~53.8)
    #     必须触发 tenor_up (+3/+3)，且即便手动 --pitch 0 也绝不在连续主歌中间误跳八度！
    zhiwo_tenor = np.concatenate([
        sil(1.0),
        mk_phrase(3.2, [52, 53, 55, 54, 52]), sil(0.35),
        mk_phrase(3.2, [54, 56, 58, 56, 55]), sil(0.35),
        mk_phrase(3.5, [61, 63, 65, 64, 62]), sil(0.25),
        mk_phrase(3.5, [64, 66, 68, 67, 65]), sil(0.25),
        mk_phrase(3.5, [63, 65, 68, 69, 66]), sil(1.0),
    ])
    vs15, is15, mode15 = mod.decide_auto_shift(zhiwo_tenor)
    assert mode15 == "tenor_up" and vs15 in (2, 3) and vs15 == is15, f"Case 15 auto shift fail: {(vs15, is15, mode15)}"
    # 手动 --pitch 0 时也绝不能把第一句 MIDI 53 误抬 +12st 造成主歌前后两句八度劈叉！
    _, nl15_p0, np15_p0 = mod.rescue_subfloor_phrases_v3(zhiwo_tenor, force_duet=False)
    assert nl15_p0 == 0 and np15_p0 == 0, f"Case 15 false verse octave jump at pitch 0: {(nl15_p0, np15_p0)}"
    print(f"[PASS 15] 《知我》宽音域摇滚男高音: auto={vs15:+d}/{is15:+d}({mode15}), pitch0主歌误跳=0p")

    # 16. [V9 核心] 带状 Viterbi + 迟滞有声解码：抗电吉他次八度瞬态伪峰 & 抗摇滚长音微嘶吼断裂 & 亚音分精度
    cents_360 = 1951.3179 + 20.0 * np.arange(360, dtype=np.float32)
    T_v = 220
    probs = np.full((T_v, 360), 1e-4, dtype=np.float32)
    gt_f0 = np.zeros(T_v, dtype=np.float32)
    for t in range(30, 190):
        # 330Hz (E4) 带自然 5.5Hz 正弦颤音 (±0.35 半音)
        f_true = 330.0 * (2.0 ** (0.35 * math.sin(2.0 * math.pi * 5.5 * (t / 100.0)) / 12.0))
        gt_f0[t] = f_true
        c_true = 1200.0 * math.log2(f_true / 10.0)
        # 摇滚嘶吼在 t=95..98 置信度跌至 0.017 (旧 local_argmax threshold=0.02 会断音破音!)
        amp = 0.017 if (95 <= t <= 98) else 0.72
        probs[t] += amp * np.exp(-0.5 * ((cents_360 - c_true) / 18.0) ** 2).astype(np.float32)
        # 在 t=120..123 注入更强的 -12st (165Hz) 电吉他次八度伪峰 (amp=0.88 > 0.72)
        if 120 <= t <= 123:
            c_sub = 1200.0 * math.log2((f_true * 0.5) / 10.0)
            probs[t] += 0.88 * np.exp(-0.5 * ((cents_360 - c_sub) / 18.0) ** 2).astype(np.float32)
    # 在间奏 t=5..18 注入未门控电吉他假音高，验证 gate_100hz 100% 屏蔽
    probs[5:18, 150] = 0.65
    gate_v = np.zeros(T_v, dtype=np.float32)
    gate_v[26:194] = 1.0
    dec_f0 = mod.decode_fcpe_posterior_viterbi(probs, cents_360, gate_100hz=gate_v)
    assert np.all(dec_f0[:26] == 0.0) and np.all(dec_f0[194:] == 0.0), "Viterbi gate leak!"
    assert np.all(dec_f0[30:190] > 290.0), f"Viterbi mid-note crack or sub-octave jump! min={np.min(dec_f0[30:190])}"
    cent_err = float(np.median(np.abs(1200.0 * np.log2(dec_f0[35:185] / gt_f0[35:185]))))
    assert cent_err < 3.0, f"Viterbi cent error too large: {cent_err:.2f} cents"
    print(f"[PASS 16] 带状 Viterbi F0 解码: 0 破音断裂, 0 次八度误跳, 颤音中位误差={cent_err:.2f} cents")

    # 17. [V9 核心] 100Hz 真人声频带包络门控：保护 40ms 清辅音字头，彻底斩断间奏高频电吉他失真漏音
    sr16 = 16000
    y_test = np.zeros(sr16 * 4, dtype=np.float32)
    t_cons = np.arange(int(0.05 * sr16), dtype=np.float32) / sr16
    # 0.95s-1.00s: 清擦音字头 'sh' (5200Hz 窄带摩擦)
    y_test[int(0.95 * sr16) : int(1.00 * sr16)] = 0.06 * np.sin(2.0 * np.pi * 5200.0 * t_cons)
    # 1.00s-2.00s: 真实女声谐波元音 (260Hz + 520Hz + 1040Hz + 2080Hz)
    t_vow = np.arange(sr16, dtype=np.float32) / sr16
    y_test[sr16 : 2 * sr16] = (
        0.35 * np.sin(2.0 * np.pi * 260.0 * t_vow)
        + 0.22 * np.sin(2.0 * np.pi * 520.0 * t_vow)
        + 0.12 * np.sin(2.0 * np.pi * 1040.0 * t_vow)
        + 0.06 * np.sin(2.0 * np.pi * 2080.0 * t_vow)
    ).astype(np.float32)
    # 2.60s-3.40s: 间奏微弱电吉他高失真白噪+高频泛音漏音 ("之下-呃-呃-呃" 罪魁祸首)
    y_test[int(2.60 * sr16) : int(3.40 * sr16)] = (
        0.008 * rng.normal(0.0, 1.0, int(0.80 * sr16))
        + 0.014 * np.sin(2.0 * np.pi * 4900.0 * (np.arange(int(0.80 * sr16)) / sr16))
    ).astype(np.float32)
    gate17 = mod.compute_vocal_envelope_gate_100hz(y_test, sr=sr16)
    assert float(np.mean(gate17[95:100])) > 0.75, f"Initial unvoiced consonant clipped! {gate17[93:102]}"
    assert float(np.min(gate17[105:195])) >= 0.98, "Core vowel attenuated!"
    assert float(np.max(gate17[265:335])) < 0.05, f"Interlude guitar bleed leaked! max={np.max(gate17[265:335])}"
    print("[PASS 17] 100Hz 人声包络门控: 40ms清辅音字头保留>0.75, 间奏电吉他漏音压制<0.05")

    # 18. [V9 核心] 谐波与频带门控 _smart_lead_merge：拦截 <0.35s 电吉他漏音，100% 救回 >=0.5s 独唱 Rap 句
    sr44 = 44100
    y_all_18 = np.zeros(sr44 * 4, dtype=np.float32)
    y_lead_18 = np.zeros(sr44 * 4, dtype=np.float32)
    # 0.4s-1.2s: 正常主唱 (两轨均有)
    tv1 = np.arange(int(0.8 * sr44), dtype=np.float32) / sr44
    lead_sig = 0.28 * np.sin(2.0 * np.pi * 300.0 * tv1) + 0.14 * np.sin(2.0 * np.pi * 900.0 * tv1)
    y_all_18[int(0.4 * sr44) : int(1.2 * sr44)] = lead_sig
    y_lead_18[int(0.4 * sr44) : int(1.2 * sr44)] = lead_sig
    # 1.6s-1.8s (0.20s 短促电吉他泛音漏音，KARA_2 已正确置零 -> 绝不允许补回!)
    tg = np.arange(int(0.20 * sr44), dtype=np.float32) / sr44
    y_all_18[int(1.6 * sr44) : int(1.8 * sr44)] = 0.09 * np.sin(2.0 * np.pi * 5200.0 * tg)
    # 2.3s-3.0s (0.70s 孤立 Rap 独唱句被 KARA_2 误清空 -> 必须平滑补回!)
    s_r, e_r = int(2.3 * sr44), int(3.0 * sr44)
    tr = np.arange(e_r - s_r, dtype=np.float32) / sr44
    rap_sig = 0.16 * np.sin(2.0 * np.pi * 240.0 * tr) + 0.10 * np.sin(2.0 * np.pi * 720.0 * tr)
    y_all_18[s_r:e_r] = rap_sig
    merged18, _ = mod._smart_lead_merge(y_all_18, y_lead_18, sr44)
    guitar_leak_rms = float(np.sqrt(np.mean(merged18[int(1.62 * sr44) : int(1.78 * sr44)] ** 2)))
    rap_saved_rms = float(np.sqrt(np.mean(merged18[int(2.45 * sr44) : int(2.85 * sr44)] ** 2)))
    assert guitar_leak_rms < 1e-4, f"Short guitar lick leaked back! rms={guitar_leak_rms}"
    assert rap_saved_rms > 0.11, f"Solo Rap phrase was not restored! rms={rap_saved_rms}"
    print(f"[PASS 18] 谐波门控智能补洞: 0.2s电吉他回流={guitar_leak_rms:.5f}, 0.7s独唱Rap救回RMS={rap_saved_rms:.3f}")

    # 19. [V9 核心] 音素感知动态 FAISS 检索权重：稳态元音满额检索，高频清擦音自动衰减防糊字
    w_curve = mod.compute_phonetic_vowel_weights_100hz(y_test, w_ratio=0.76, consonant_scale=0.28, sr=sr16)
    w_cons = float(np.min(w_curve[95:100]))
    w_vow = float(np.median(w_curve[115:185]))
    assert w_vow > 0.68 and w_cons < 0.36, f"Phonetic FAISS weight curve fail: vowel={w_vow:.3f}, cons={w_cons:.3f}"
    print(f"[PASS 19] 音素感知动态 FAISS 权重: 元音段={w_vow:.3f}, 清擦音字头={w_cons:.3f}")

    # 20. [V9 核心] CLI 子进程参数透传回归验证 (--tone / --solo-low-rescue / --no-low-rescue 100% 透传至 --_stage synth)
    parser = mod.build_arg_parser({})
    parsed = parser.parse_args(["song.mp3", "--tone", "warm", "--solo-low-rescue", "-o", "out.mp3"])
    cmd_s = mod.build_stage_synth_cmd("python3", "sing_cli.py", "/tmp/t", "/tmp/out.mp3", parsed, low_rescue_on=True)
    assert "--tone" in cmd_s and cmd_s[cmd_s.index("--tone") + 1] == "warm"
    assert "--solo-low-rescue" in cmd_s and "--no-low-rescue" not in cmd_s
    af_nat, _, _ = mod.build_vocal_mastering_chain("natural")
    assert "aecho" not in af_nat and "acompressor" in af_nat
    print("[PASS 20] CLI 参数透传与广播级无回声母带链校验通过")

    # 21. [V10 核心] 1D 保边双边滤波：剥离 5.2Hz 颤音同时保留 >=2st 真实音符跳变
    import sys as _sys
    if str(SING_CLI.parent) not in _sys.path:
        _sys.path.insert(0, str(SING_CLI.parent))
    import style_transfer_v10 as st10
    t_vib = np.arange(200, dtype=np.float32) / 100.0
    m_step = np.concatenate([np.full(100, 62.0), np.full(100, 66.0)]).astype(np.float32)
    m_with_vib = m_step + 0.35 * np.sin(2.0 * np.pi * 5.2 * t_vib)
    pit_vib = midi2hz(m_with_vib)
    macro_est = st10.extract_macro_midi_bilateral(pit_vib)
    assert float(np.std(macro_est[15:85])) < 0.08, f"Vibrato not flattened: std={np.std(macro_est[15:85])}"
    assert abs(float(np.median(macro_est[115:185]) - np.median(macro_est[15:85])) - 4.0) < 0.15, "4st step distorted!"
    print("[PASS 21] V10 保边双边滤波: 5.2Hz 颤音剥离干净且 4st 音符阶跃零模糊")

    # 22. [V10 核心] 四维风格声纹路由与 L2 范数守恒
    b_warm = np.ones(256, dtype=np.float32)
    b_warm /= np.linalg.norm(b_warm)
    b_tend = np.linspace(0.5, 1.5, 256, dtype=np.float32); b_tend /= np.linalg.norm(b_tend)
    bank = {"warm": b_warm, "tender": b_tend, "gufeng": b_warm, "bright": b_warm}
    spk_t = st10.select_chunk_speaker(bank, midi2hz(np.full(100, 60.0)), sing_style="tender", style_strength=0.72)
    assert abs(float(np.linalg.norm(spk_t)) - 1.0) < 1e-5 and float(np.dot(spk_t, b_tend)) > float(np.dot(b_warm, b_tend))
    print("[PASS 22] V10 四维风格声纹路由: 范数守恒且准确向目标唱法原型偏移")

    # 23. [V10 核心] 乐句呼吸动态安全限幅与 CLI V10 参数透传
    w_in = np.ones(32000, dtype=np.float32) * 0.5
    dyn_ext = np.full(100, -12.0, dtype=np.float32)
    w_out = st10.apply_singer_dynamics_32k(w_in, dyn_ext, midi2hz(np.full(100, 64.0)), style_strength=0.8)
    ratio_db = 20.0 * math.log10(float(np.mean(np.abs(w_out))) / 0.5)
    assert -3.2 <= ratio_db <= 0.1, f"Dynamics exceeded safe clamp: {ratio_db:.2f} dB"
    parsed10 = parser.parse_args(["song.mp3", "--sing-style", "gufeng", "--style-strength", "0.8", "-o", "out.mp3"])
    cmd10 = mod.build_stage_synth_cmd("python3", "sing_cli.py", "/tmp/t", "/tmp/out.mp3", parsed10, low_rescue_on=True)
    assert "--sing-style" in cmd10 and cmd10[cmd10.index("--sing-style") + 1] == "gufeng"
    print(f"[PASS 23] V10 呼吸动态安全限幅 ({ratio_db:.2f} dB) 与 CLI 风格参数透传校验通过")

    print("\nALL 23/23 V10.0 REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
