#!/usr/bin/env python3
"""唱歌多 Epoch V7.2 三门禁客观盲测筛冠脚本（零 HuBERT 真机推理评测）：
对 singing_models/infer_ckpts/*_infer.pth 在同一组测试曲目上进行统一换声并计算三大硬指标：
1. 【门禁 1 · 咬字清晰度】Whisper ASR 逐字转写平均对数置信度 (avg_logprob，防止错位糊字模型骗过纯声纹分！)
2. 【门禁 2 · 音色与去原唱洗白】阿里中文 CAM++ 像目标歌唱锚点相似度 + 去原唱净洗白度 (sim_target - sim_orig)
3. 【门禁 3 · 高音清亮防哑】高音区 (>=F4) 有声帧频谱平坦度 hi_flat (越低越清亮不沙哑) 与整体频谱质心
输出 JSON 排行榜并导出 Top 候选音频供人类盲听拍板！
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.common.audio_utils import analyze_pause_and_spectrum, list_audio_files
from pipeline.common.campplus_verifier import CamPlusVerifier
from pipeline.common.config_loader import load_config, resolve_device, voice_dirs


def _init_whisper_asr(model_name: str, device: str):
    """加载 Whisper ASR 做逐字清晰度门禁（优先 transformers PyTorch 以规避 ctranslate2 CUDA ABI 问题）。"""
    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        model_id = model_name if "/" in model_name else f"openai/whisper-{model_name}"
        proc = AutoProcessor.from_pretrained(model_id)
        dtype = torch.float16 if device == "cuda" else torch.float32
        mod = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
        return ("transformers", proc, mod, device)
    except Exception as e:
        print(f"  [提示] 未能加载 Whisper ASR ({e})，将仅跑声纹与高音平坦度评分（建议安装 transformers 以启用咬字清晰度门禁）。")
        return None


def _score_asr(asr_handle, wav_path: Path, language: str = "zh") -> Tuple[float, str]:
    if asr_handle is None:
        return 0.0, ""
    import torch

    _, proc, mod, device = asr_handle
    y16, _ = librosa.load(str(wav_path), sr=16000, mono=True, duration=28.0)
    inp = proc(y16.astype(np.float32), sampling_rate=16000, return_tensors="pt").input_features.to(device)
    if device == "cuda":
        inp = inp.half()
    with torch.no_grad():
        out = mod.generate(
            inp,
            language=language,
            task="transcribe",
            return_dict_in_generate=True,
            output_scores=True,
            max_new_tokens=110,
        )
    txt = proc.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
    ts = mod.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
    lp = float(ts[ts > -1e9].mean().item()) if ts.numel() > 0 else -9.9
    return lp, txt[:60]


def _high_note_flatness(wav_path: Path) -> float:
    y, sr = librosa.load(str(wav_path), sr=32000, mono=True)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=320)[0]
    act = rms >= max(float(np.percentile(rms, 80)) * 0.20, 0.005)
    flat = librosa.feature.spectral_flatness(y=y, n_fft=1024, hop_length=320)[0]
    return float(np.median(flat[act])) if np.any(act) else float(np.median(flat))


def main() -> None:
    parser = argparse.ArgumentParser(description="唱歌多 epoch V7.2 三门禁客观盲测（ASR清晰度 + CAM++声纹 + 防哑平坦度）")
    parser.add_argument("--config", required=True, help="config.yaml 路径")
    parser.add_argument("--test-dir", required=True, help="放置 2~5 首用于盲测的短高潮原唱音频目录（.mp3/.wav/.m4a）")
    parser.add_argument("--no-asr", action="store_true", help="跳过 Whisper ASR 清晰度门禁（仅调试用，正式选冠强烈建议开启！）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = voice_dirs(cfg)
    sg = cfg["singing"]
    voice_id = cfg["project"]["voice_id"]
    language = str(cfg["project"].get("language", "zh"))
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
    asr_handle = None if args.no_asr else _init_whisper_asr(str(sg.get("eval_asr_model", "medium")), device)

    sing_cli = REPO_ROOT / "deploy" / "singing" / "sing_cli.py"
    eval_root = dirs["singing_eval"]

    spk_npy = dirs["singing_models"] / f"{voice_id}_warm.spk.npy"
    w_index = dirs["singing_models"] / "whisper_full_sq8.index"
    if not w_index.exists():
        w_index = dirs["singing_models"] / "whisper_warm_sq8.index"
    base_yaml = dirs["singing_models"] / "base.yaml"
    pruned_w = dirs["cache"] / "large-v2-enc24-fp16.pt"
    sep_dir = dirs["cache"] / "sep_models"
    min_asr_lp = float(sg.get("eval_min_asr_logprob", -0.55))

    results: List[Dict] = []
    for ckpt_p in infer_ckpts:
        tag = ckpt_p.stem
        out_dir = eval_root / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== 三门禁评估唱歌候选权重: {tag} ===")

        sim_sing, sim_talk, wash_gains, cents, flats, asr_lps, asr_previews = [], [], [], [], [], [], {}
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
                    "--w-ratio", str(sg.get("whisper_ratio", 0.78)),
                    "--sep", str(sg.get("sep_mode", "clean")),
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
            flats.append(_high_note_flatness(out_mp3))
            if asr_handle is not None:
                lp, txt = _score_asr(asr_handle, out_mp3, language=language)
                asr_lps.append(lp)
                asr_previews[tf.stem] = txt

        avg_sing = float(np.mean(sim_sing))
        avg_talk = float(np.mean(sim_talk)) if sim_talk else 0.0
        avg_wash = float(np.mean(wash_gains))
        avg_cent = float(np.mean(cents))
        avg_flat = float(np.mean(flats))
        avg_asr_lp = float(np.mean(asr_lps)) if asr_lps else 0.0
        asr_passed = (asr_handle is None) or (avg_asr_lp >= min_asr_lp)

        sharp_pen = max(0.0, (avg_cent - 2550.0) / 1000.0) * 8.0
        flat_pen = avg_flat * 1200.0
        asr_pen = 0.0 if asr_passed else 50.0
        score = avg_sing * 50.0 + avg_wash * 30.0 + avg_talk * 10.0 + avg_asr_lp * 6.0 - sharp_pen - flat_pen - asr_pen

        row = {
            "candidate": tag,
            "infer_ckpt": str(ckpt_p),
            "samples_dir": str(out_dir),
            "asr_gate_passed": bool(asr_passed),
            "composite_score": round(score, 2),
            "avg_sim_target_sing": round(avg_sing, 4),
            "avg_sim_target_talk": round(avg_talk, 4),
            "avg_de_original_gain": round(avg_wash, 4),
            "avg_voiced_flatness": round(avg_flat, 5),
            "avg_centroid_hz": round(avg_cent, 1),
            "avg_asr_logprob": round(avg_asr_lp, 3),
            "asr_previews": asr_previews,
        }
        results.append(row)
        gate_flag = "PASS" if asr_passed else "FAIL(疑似糊字!)"
        print(
            f"  -> [{gate_flag}] 像目标唱={row['avg_sim_target_sing']} | 净洗白={row['avg_de_original_gain']:+.4f} | "
            f"平坦度={row['avg_voiced_flatness']:.5f} | ASR_lp={row['avg_asr_logprob']:+.2f} | 质心={row['avg_centroid_hz']}Hz"
        )

    results.sort(key=lambda r: (r["asr_gate_passed"], r["composite_score"]), reverse=True)
    rep = eval_root / "singing_benchmark_report.json"
    rep.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 唱歌三门禁客观盲测排行榜（请盲听 Top 2-3 后将最终权重路径写入 config.yaml 的 selected_infer_ckpt）===")
    for i, r in enumerate(results[:5], 1):
        print(
            f"#{i} {r['candidate']} | asr_pass={r['asr_gate_passed']} | score={r['composite_score']} | "
            f"target={r['avg_sim_target_sing']} | wash={r['avg_de_original_gain']:+.4f} | flat={r['avg_voiced_flatness']:.5f} | dir={r['samples_dir']}"
        )
    print(f"完整报告: {rep}")


if __name__ == "__main__":
    main()
