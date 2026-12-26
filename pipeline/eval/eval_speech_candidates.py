#!/usr/bin/env python3
"""说话多 Epoch 客观盲测筛冠脚本：
使用同一组 6 句覆盖日常、开心、安慰、长句连读与轻语的中文文案，对所有候选 GPT 权重进行统一合成与客观打分：
- 句内静音占比、>250ms 长顿总次数、均最长停顿(ms)
- 阿里中文 CAM++ 像本人说话锚点相似度
- faster-whisper 中文识字准确率（防吃字、吞字、错字）
- 柔和频谱质心 (Hz)
输出 JSON 排行榜并将 Top 候选样本整理到 eval_samples/speech/ 供人类盲听拍板！
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import librosa
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.common.audio_utils import analyze_pause_and_spectrum
from pipeline.common.campplus_verifier import CamPlusVerifier
from pipeline.common.config_loader import load_config, resolve_device, voice_dirs

BENCH_SENTENCES = [
    ("01_warm", "warm", "哈喽呀，今天过得怎么样？忙完手头的事情记得喝口温水，好好歇一会儿哦。"),
    ("02_happy", "happy", "哇，我刚看到窗外晚霞超级好看，整个天空都像奶油一样粉粉软软的，真想立刻分享给你！"),
    ("03_comfort", "comfort", "别太勉强自己啦，偶尔慢下来也没关系的，不管发生什么我都会安安静静陪在你身边。"),
    ("04_long_fluid", "warm", "其实我觉得最舒服的日常就是吹着晚风散散步，想到什么就随口聊几句，不需要刻意找话题也很自在。"),
    ("05_bilingual", "warm", "这份代码我刚刚在本地跑通了，整体效果非常丝滑，等会儿发你一起听听看吧。"),
    ("06_night", "night", "夜深了，把手机放下闭上眼睛吧，晚安呀，祝你今晚做个甜甜的好梦。"),
]


def _zh_char_accuracy(ref: str, hyp: str) -> float:
    r = "".join(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", ref)).lower()
    h = "".join(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", hyp)).lower()
    if not r:
        return 1.0
    return round(difflib.SequenceMatcher(None, r, h).ratio(), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="说话多 epoch 客观盲测与 Top 候选导出")
    parser.add_argument("--config", required=True, help="config.yaml 路径")
    parser.add_argument("--s2", default="", help="指定 SoVITS s2 .pth（默认取 speech_models/s2_ckpts 中最新权重）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = voice_dirs(cfg)
    sp = cfg["speech"]
    device = resolve_device(cfg)

    s2_cands = sorted((dirs["speech_models"] / "s2_ckpts").glob("*.pth"))
    gpt_cands = sorted((dirs["speech_models"] / "gpt_ckpts").glob("*.ckpt"))
    if not s2_cands or not gpt_cands:
        raise FileNotFoundError("未找到候选说话权重，请先运行 train_speech_v2pro.py。")
    s2_path = Path(args.s2) if args.s2 else s2_cands[-1]
    refs_dir = dirs["speech_models"] / "refs_clean"
    if not refs_dir.exists():
        refs_dir = dirs["speech_dataset"] / "refs_clean"

    anchor_path = dirs["speech_dataset"] / "speech_campplus_anchor.npy"
    anchor = np.load(str(anchor_path)) if anchor_path.exists() else None
    verifier = CamPlusVerifier(cache_dir=dirs["cache"], device=device)

    from faster_whisper import WhisperModel

    asr = WhisperModel(str(sp.get("whisper_asr_model", "medium")), device=device, compute_type="float16" if device == "cuda" else "int8")

    speak_cli = REPO_ROOT / "deploy" / "speech" / "speak_cli.py"
    eval_root = dirs["speech_eval"]
    long_ms = int(sp.get("eval_max_long_pause_ms", 250))

    results: List[Dict] = []
    for gpt_p in gpt_cands:
        tag = gpt_p.stem
        out_dir = eval_root / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== 评估候选权重: {tag} (s2={s2_path.name}) ===")

        sil_list, long_cnts, max_ms_list, sims, accs, cents = [], [], [], [], [], []
        env = os.environ.copy()
        env["GSV_DIR"] = str(cfg["paths"]["gsv_repo_dir"])
        env["MPLBACKEND"] = "Agg"

        for sid, style, sent in BENCH_SENTENCES:
            out_wav = out_dir / f"{sid}.wav"
            subprocess.run(
                [
                    sys.executable, str(speak_cli), sent,
                    "--style", style,
                    "--gpt", str(gpt_p),
                    "--sovits", str(s2_path),
                    "--refs-dir", str(refs_dir),
                    "-o", str(out_wav),
                ],
                env=env,
                check=True,
            )
            met = analyze_pause_and_spectrum(out_wav, long_pause_ms=long_ms)
            sil_list.append(met["silence_ratio"])
            long_cnts.append(met["long_pause_count"])
            max_ms_list.append(met["max_pause_ms"])
            cents.append(met["centroid_hz"])

            if anchor is not None:
                sims.append(CamPlusVerifier.cosine(verifier.extract_embedding(out_wav), anchor))
            y16, _ = librosa.load(str(out_wav), sr=16000, mono=True)
            segs, _ = asr.transcribe(y16.astype(np.float32), language="zh", beam_size=5)
            hyp = "".join(s.text for s in segs)
            accs.append(_zh_char_accuracy(sent, hyp))

        avg_sil = float(np.mean(sil_list))
        tot_long = int(np.sum(long_cnts))
        avg_max = float(np.mean(max_ms_list))
        avg_sim = float(np.mean(sims)) if sims else 0.0
        avg_acc = float(np.mean(accs))
        avg_cent = float(np.mean(cents))

        # 综合排名分（偏向高字准、高声纹、0长顿、低静音）
        score = avg_sim * 45.0 + avg_acc * 40.0 - avg_sil * 35.0 - tot_long * 2.5
        row = {
            "candidate": tag,
            "gpt_ckpt": str(gpt_p),
            "s2_ckpt": str(s2_path),
            "samples_dir": str(out_dir),
            "composite_score": round(score, 2),
            "avg_campplus_sim": round(avg_sim, 4),
            "avg_whisper_acc": round(avg_acc, 4),
            "avg_silence_ratio": round(avg_sil, 4),
            "total_long_pauses": tot_long,
            "avg_max_pause_ms": round(avg_max, 1),
            "avg_centroid_hz": round(avg_cent, 1),
        }
        results.append(row)
        print(f"  -> CAM++={row['avg_campplus_sim']} | 字准={row['avg_whisper_acc']} | 静音={row['avg_silence_ratio']:.1%} | 长顿={tot_long}次 | 均最长顿={row['avg_max_pause_ms']}ms")

    results.sort(key=lambda r: r["composite_score"], reverse=True)
    rep = eval_root / "speech_benchmark_report.json"
    rep.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 说话客观盲测排行榜（请人工盲听 Top 2-3 后将最终权重填入 config.yaml 的 selected_s2_ckpt / selected_gpt_ckpt）===")
    for i, r in enumerate(results[:5], 1):
        print(f"#{i} {r['candidate']} | score={r['composite_score']} | CAM++={r['avg_campplus_sim']} | acc={r['avg_whisper_acc']} | long_pauses={r['total_long_pauses']} | dir={r['samples_dir']}")
    print(f"完整报告: {rep}")


if __name__ == "__main__":
    main()
