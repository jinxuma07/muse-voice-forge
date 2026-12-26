#!/usr/bin/env python3
"""说话净集构建脚本（V6 丝滑连贯标准）：
1. 读取 raw_speech_dir 原始近麦音频，执行 >360ms 物理切分 + 180~360ms 思考停顿余弦压缩至 125ms；
2. 使用阿里中文 CAM++ 过滤串音/背景杂音毒切片；
3. 使用 faster-whisper 逐字时间戳物理对齐中文标点（传 16kHz numpy 绕过 PyAV 兼容坑）；
4. 自动严选 4 套零卡顿参考音频 refs_clean/ (warm/happy/comfort/night)，导出 GPT-SoVITS .list 与体检报告。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.common.audio_utils import (
    analyze_pause_and_spectrum,
    list_audio_files,
    split_and_compress_pauses,
)
from pipeline.common.campplus_verifier import CamPlusVerifier
from pipeline.common.config_loader import load_config, resolve_device, voice_dirs


def _transcribe_with_aligned_punct(asr_model, wav_path: Path) -> Tuple[str, float]:
    """用 faster-whisper 传 16kHz ndarray 提取逐字时间戳，仅在真实物理停顿处保留逗号，防止碎标点导致卡顿。"""
    y16, _ = librosa.load(str(wav_path), sr=16000, mono=True)
    segments, _ = asr_model.transcribe(
        y16.astype(np.float32),
        language="zh",
        beam_size=5,
        word_timestamps=True,
        vad_filter=False,
    )
    words = []
    for seg in segments:
        if getattr(seg, "words", None):
            for w in seg.words:
                txt = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", (w.word or "").strip())
                if txt:
                    words.append((txt, float(w.start), float(w.end)))
        else:
            txt = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9，。！？]", "", (seg.text or "").strip())
            if txt:
                words.append((txt, float(seg.start), float(seg.end)))

    if not words:
        return "", 0.0

    out_parts: List[str] = []
    for i, (tok, st, ed) in enumerate(words):
        if i > 0:
            gap_ms = (st - words[i - 1][2]) * 1000.0
            if gap_ms >= 220.0:
                out_parts.append("，")
        out_parts.append(tok)
    text = "".join(out_parts)
    if text and text[-1] not in "。！？":
        text += "。"
    dur = max(0.5, len(y16) / 16000.0)
    cps = len(re.findall(r"[\u4e00-\u9fff]", text)) / dur
    return text, round(cps, 2)


def _select_four_refs(records: List[Dict], refs_dir: Path) -> Dict[str, Dict]:
    """从最流畅零卡顿切片（静音 <12%, 最长顿 <180ms, 时长 3.8~7.8s）中按语速/质心自动分选 4 套情绪参考。"""
    refs_dir.mkdir(parents=True, exist_ok=True)
    pool = [
        r for r in records
        if 3.8 <= r["duration_s"] <= 7.8
        and r["silence_ratio"] <= 0.12
        and r["max_pause_ms"] <= 180.0
        and len(r["text"]) >= 12
    ]
    if len(pool) < 4:
        pool = sorted(records, key=lambda x: (x["max_pause_ms"], x["silence_ratio"]))[: max(4, len(records))]
    if not pool:
        raise RuntimeError("清洗后无可用切片，无法遴选 4 套参考音频。请检查原始素材质量。")

    used = set()

    def _pick(key_fn) -> Dict:
        cands = [r for r in pool if r["wav"] not in used] or pool
        best = sorted(cands, key=key_fn)[0]
        used.add(best["wav"])
        return best

    med_cent = float(np.median([r["centroid_hz"] for r in pool]))
    med_cps = float(np.median([r["chars_per_sec"] for r in pool]))

    chosen = {
        "warm": _pick(lambda r: abs(r["centroid_hz"] - med_cent) + abs(r["chars_per_sec"] - med_cps) * 80 + r["silence_ratio"] * 400),
        "happy": _pick(lambda r: -r["chars_per_sec"] * 120 - r["centroid_hz"] * 0.25 + r["silence_ratio"] * 500),
        "comfort": _pick(lambda r: r["centroid_hz"] * 0.35 + abs(r["chars_per_sec"] - (med_cps - 0.35)) * 120 + r["silence_ratio"] * 400),
        "night": _pick(lambda r: r["centroid_hz"] * 0.6 + r["chars_per_sec"] * 100 + r["silence_ratio"] * 300),
    }

    meta: Dict[str, Dict] = {}
    for style, rec in chosen.items():
        dst_name = f"ref_{style}.wav"
        dst_path = refs_dir / dst_name
        y, sr = sf.read(rec["wav"])
        sf.write(str(dst_path), y, sr, subtype="PCM_16")
        meta[style] = {
            "wav": dst_name,
            "text": rec["text"],
            "duration_s": rec["duration_s"],
            "silence_ratio": rec["silence_ratio"],
            "max_pause_ms": rec["max_pause_ms"],
            "centroid_hz": rec["centroid_hz"],
            "chars_per_sec": rec["chars_per_sec"],
        }
    (refs_dir / "refs_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="构建说话零卡顿净集与 4 套丝滑参考")
    parser.add_argument("--config", required=True, help="config.yaml 路径")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = voice_dirs(cfg)
    sp = cfg["speech"]
    voice_id = cfg["project"]["voice_id"]
    device = resolve_device(cfg)

    raw_dir = Path(cfg["paths"]["raw_speech_dir"])
    raw_files = list_audio_files(raw_dir)
    if not raw_files:
        raise RuntimeError(f"未在 {raw_dir} 找到任何说话音频素材。请先参照 docs/dataset-guide.md 放入原始素材。")

    ds_dir = dirs["speech_dataset"]
    wavs_dir = ds_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    sr_target = int(sp.get("sample_rate", 44100))

    print(f"=== [1/4] 扫描 {len(raw_files)} 个原始说话文件，执行停顿切分与余弦压缩 ===")
    cand_wavs: List[Path] = []
    clip_idx = 0
    for f in raw_files:
        y, _ = librosa.load(str(f), sr=sr_target, mono=True)
        segs = split_and_compress_pauses(
            y,
            sr=sr_target,
            split_pause_ms=int(sp.get("split_pause_ms", 360)),
            compress_min_ms=int(sp.get("compress_pause_min_ms", 180)),
            compress_target_ms=int(sp.get("compress_pause_target_ms", 125)),
            min_clip_sec=float(sp.get("min_clip_sec", 2.2)),
            max_clip_sec=float(sp.get("max_clip_sec", 10.5)),
        )
        for seg in segs:
            clip_idx += 1
            out_p = wavs_dir / f"{voice_id}_sp_{clip_idx:04d}.wav"
            sf.write(str(out_p), seg, sr_target, subtype="PCM_16")
            cand_wavs.append(out_p)
    print(f"  初筛得到 {len(cand_wavs)} 条流畅切片")
    if not cand_wavs:
        raise RuntimeError("切分后无合格切片，请检查音频音量与时长。")

    print("=== [2/4] 阿里中文 CAM++ 逐切片声纹过滤（剔除串音/杂音毒切片） ===")
    verifier = CamPlusVerifier(cache_dir=dirs["cache"], device=device)
    embs = {p: verifier.extract_embedding(p) for p in cand_wavs}
    # 取全局中位聚类高一致性子集构造目标本音锚点
    mat = np.stack([embs[p] for p in cand_wavs], axis=0)
    sim_mat = mat @ mat.T
    med_sims = np.median(sim_mat, axis=1)
    top_k = max(5, int(len(cand_wavs) * 0.4))
    anchor_idx = np.argsort(med_sims)[-top_k:]
    anchor = np.mean(mat[anchor_idx], axis=0)
    anchor = anchor / (float(np.linalg.norm(anchor)) + 1e-8)
    np.save(str(ds_dir / "speech_campplus_anchor.npy"), anchor.astype(np.float32))

    min_sim = float(sp.get("campplus_min_sim", 0.62))
    kept_wavs: List[Tuple[Path, float]] = []
    dropped = 0
    for p in cand_wavs:
        sim = CamPlusVerifier.cosine(embs[p], anchor)
        if sim >= min_sim:
            kept_wavs.append((p, round(sim, 4)))
        else:
            p.unlink(missing_ok=True)
            dropped += 1
    print(f"  CAM++ 清洗完成: 保留 {len(kept_wavs)} 条 | 剔除低相似/串音 {dropped} 条 (阈值={min_sim})")

    print("=== [3/4] faster-whisper 逐字时间戳物理标点对齐与音频体检 ===")
    from faster_whisper import WhisperModel

    asr_name = str(sp.get("whisper_asr_model", "medium"))
    compute_type = "float16" if device == "cuda" else "int8"
    asr = WhisperModel(asr_name, device=device, compute_type=compute_type)

    records: List[Dict] = []
    list_lines: List[str] = []
    for p, sim in kept_wavs:
        text, cps = _transcribe_with_aligned_punct(asr, p)
        if len(re.findall(r"[\u4e00-\u9fff]", text)) < 4:
            p.unlink(missing_ok=True)
            continue
        metrics = analyze_pause_and_spectrum(p, long_pause_ms=int(sp.get("eval_max_long_pause_ms", 250)))
        rec = {
            "wav": str(p),
            "text": text,
            "campplus_sim": sim,
            "chars_per_sec": cps,
            **metrics,
        }
        records.append(rec)
        list_lines.append(f"{p}|{voice_id}|ZH|{text}")

    list_path = ds_dir / f"{voice_id}_speech.list"
    list_path.write_text("\n".join(list_lines) + "\n", encoding="utf-8")

    print("=== [4/4] 严选 4 套零卡顿情绪参考 refs_clean/ 并写入体检报告 ===")
    refs_meta = _select_four_refs(records, ds_dir / "refs_clean")

    total_min = sum(r["duration_s"] for r in records) / 60.0
    avg_sil = float(np.mean([r["silence_ratio"] for r in records])) if records else 0.0
    avg_max_ms = float(np.mean([r["max_pause_ms"] for r in records])) if records else 0.0
    avg_cps = float(np.mean([r["chars_per_sec"] for r in records])) if records else 0.0

    report = {
        "voice_id": voice_id,
        "kept_clips": len(records),
        "dropped_clips": dropped,
        "total_minutes": round(total_min, 2),
        "avg_silence_ratio": round(avg_sil, 4),
        "avg_max_pause_ms": round(avg_max_ms, 1),
        "avg_chars_per_sec": round(avg_cps, 2),
        "list_path": str(list_path),
        "refs_dir": str(ds_dir / "refs_clean"),
        "refs_meta": refs_meta,
    }
    report_path = ds_dir / "speech_dataset_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "refs_meta"}, ensure_ascii=False, indent=2))
    print(f"完成！体检报告已保存至: {report_path}")


if __name__ == "__main__":
    main()
