#!/usr/bin/env python3
"""唱歌多 Epoch 零 HuBERT 客观盲测筛冠脚本：
对 singing_models/infer_ckpts/*_infer.pth 在同一组测试曲目上进行统一换声并计算：
- CAM++ 像目标歌唱锚点相似度
- CAM++ 像目标温柔说话锚点相似度（若存在）
- 去原唱净洗白度 = CAM++(换声后, 目标锚点) - CAM++(换声后, 原唱干声)
- 频谱质心 (Hz，防发尖刺耳)
输出 JSON 排行榜并导出 Top 候选音频供人类盲听拍板！
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.common.audio_utils import analyze_pause_and_spectrum, list_audio_files
from pipeline.common.campplus_verifier import CamPlusVerifier
from pipeline.common.config_loader import load_config, resolve_device, voice_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="唱歌多 epoch 零 HuBERT 客观盲测与 Top 候选导出")
    parser.add_argument("--config", required=True, help="config.yaml 路径")
    parser.add_argument("--test-dir", required=True, help="放置 2~5 首用于盲测的短高潮原唱音频目录（.mp3/.wav/.m4a）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = voice_dirs(cfg)
    sg = cfg["singing"]
    voice_id = cfg["project"]["voice_id"]
    device = resolve_device(cfg)

    test_files = list_audio_files(args.test_dir)
    if not test_files:
        raise FileNotFoundError(f"测试目录 {args.test_dir} 内未找到任何音频文件。")

    infer_ckpts = sorted((dirs["singing_models"] / "infer_ckpts").glob("*.pth"))
    if not infer_ckpts:
        raise FileNotFoundError("未找到候选唱歌推理权重，请先运行 train_singing_sovits5.py。")

    sing_anchor_p = dirs["singing_dataset"] / "singing_campplus_anchor.npy"
    talk_anchor_p = dirs["speech_dataset"] / "speech_campplus_anchor.npy"
    sing_anchor = np.load(str(sing_anchor_p))
    talk_anchor = np.load(str(talk_anchor_p)) if talk_anchor_p.exists() else None

    verifier = CamPlusVerifier(cache_dir=dirs["cache"], device=device)
    orig_embs = {f.name: verifier.extract_embedding(f) for f in test_files}

    sing_cli = REPO_ROOT / "deploy" / "singing" / "sing_cli.py"
    eval_root = dirs["singing_eval"]

    spk_npy = dirs["singing_models"] / f"{voice_id}_warm.spk.npy"
    w_index = dirs["singing_models"] / "whisper_warm_sq8.index"
    base_yaml = dirs["singing_models"] / "base.yaml"
    pruned_w = dirs["cache"] / "large-v2-enc24-fp16.pt"
    sep_dir = dirs["cache"] / "sep_models"

    results: List[Dict] = []
    for ckpt_p in infer_ckpts:
        tag = ckpt_p.stem
        out_dir = eval_root / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== 评估唱歌候选权重: {tag} ===")

        sim_sing, sim_talk, wash_gains, cents = [], [], [], []
        env = os.environ.copy()
        env["MVF_SOVITS_SRC"] = str(cfg["paths"]["sovits5_repo_dir"])
        env["MVF_SEP_DIR"] = str(sep_dir)
        env["MVF_PRUNED_WHISPER"] = str(pruned_w)

        for tf in test_files:
            out_mp3 = out_dir / f"{tf.stem}.mp3"
            subprocess.run(
                [
                    sys.executable, str(sing_cli), str(tf),
                    "--ckpt", str(ckpt_p),
                    "--spk", str(spk_npy),
                    "--index", str(w_index),
                    "--base-yaml", str(base_yaml),
                    "--w-ratio", str(sg.get("whisper_ratio", 0.90)),
                    "-o", str(out_mp3),
                ],
                env=env,
                check=True,
            )
            emb = verifier.extract_embedding(out_mp3)
            s_tgt = CamPlusVerifier.cosine(emb, sing_anchor)
            s_orig = CamPlusVerifier.cosine(emb, orig_embs[tf.name])
            sim_sing.append(s_tgt)
            wash_gains.append(s_tgt - s_orig)
            if talk_anchor is not None:
                sim_talk.append(CamPlusVerifier.cosine(emb, talk_anchor))
            cents.append(analyze_pause_and_spectrum(out_mp3)["centroid_hz"])

        avg_sing = float(np.mean(sim_sing))
        avg_talk = float(np.mean(sim_talk)) if sim_talk else 0.0
        avg_wash = float(np.mean(wash_gains))
        avg_cent = float(np.mean(cents))
        sharp_pen = max(0.0, (avg_cent - 2550.0) / 1000.0) * 10.0
        score = avg_sing * 50.0 + avg_wash * 35.0 + avg_talk * 15.0 - sharp_pen

        row = {
            "candidate": tag,
            "infer_ckpt": str(ckpt_p),
            "samples_dir": str(out_dir),
            "composite_score": round(score, 2),
            "avg_sim_target_sing": round(avg_sing, 4),
            "avg_sim_target_talk": round(avg_talk, 4),
            "avg_de_original_gain": round(avg_wash, 4),
            "avg_centroid_hz": round(avg_cent, 1),
        }
        results.append(row)
        print(f"  -> 像目标唱={row['avg_sim_target_sing']} | 像本音说={row['avg_sim_target_talk']} | 净洗白={row['avg_de_original_gain']:+.4f} | 质心={row['avg_centroid_hz']}Hz")

    results.sort(key=lambda r: r["composite_score"], reverse=True)
    rep = eval_root / "singing_benchmark_report.json"
    rep.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 唱歌客观盲测排行榜（请盲听 Top 2-3 后将最终权重路径写入 config.yaml 的 selected_infer_ckpt）===")
    for i, r in enumerate(results[:5], 1):
        print(f"#{i} {r['candidate']} | score={r['composite_score']} | target={r['avg_sim_target_sing']} | wash={r['avg_de_original_gain']:+.4f} | dir={r['samples_dir']}")
    print(f"完整报告: {rep}")


if __name__ == "__main__":
    main()
