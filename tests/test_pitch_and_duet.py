#!/usr/bin/env python3
"""Muse Voice Forge V7.2.3 男女对唱双峰自动移调与乐句级纯单八度抬升 14 项全曲风回归测试。"""
from __future__ import annotations

import importlib.util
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

    # 3. 男女对唱手动 --pitch 0 依然生效 (不再因 song_med < 59.0 误短路)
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

    # 6. 宽音域男高音独唱 + 结尾极低男低音戏腔 (含 91Hz 次八度跌落)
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

    # 9. 低音女声独唱 (主歌57 + 副歌65) -> 绝不误判 duet 导致旋律倒挂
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

    # 12. 对唱真实极低男音旋律 (87.3/103.8/189/174.6Hz 整句) -> 必须严格统一 2.00x，相对音程 0 误差!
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

    # 13. 对唱独立极低男音短句 (87.3/103.8Hz) -> 也必须严格统一 2.00x，绝不误乘 4x!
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

    # 14. 真实低男中音句 (MIDI 47-51) -> 精准只抬 1 次八度，绝不过抬 4x
    low_bari = mk_phrase(3.0, [47, 48, 50, 49, 47])
    duet_bari = np.concatenate([sil(1.0), low_bari, sil(0.4), mk_phrase(3.5, [61, 63, 65, 63, 61]), sil(1.0)])
    p14, _, _ = mod.rescue_subfloor_phrases_v3(duet_bari, force_duet=True)
    seg14 = p14[100 : 100 + len(low_bari)]
    seg14_nz = seg14[seg14 > 60.0]
    assert np.min(seg14_nz) > 220.0 and np.max(seg14_nz) < 340.0
    print(f"[PASS 14] 真实低男中音句(MIDI 47-51): 精准单八度抬升 ({np.min(seg14_nz):.0f}-{np.max(seg14_nz):.0f}Hz)")

    print("\nALL 14/14 REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
