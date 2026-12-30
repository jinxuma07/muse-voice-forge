# Muse Voice Forge 🎙️🎵

> **An Agent-First End-to-End Voice & Singing Cloning Pipeline**: Train high-naturalness Mandarin/bilingual **speech** (`GPT-SoVITS v2Pro`) and **singing** (`so-vits-svc 5.0` Zero-HuBERT) models using cloud GPUs (Google Colab T4/L4 + Google Drive, or any Linux NVIDIA GPU), and package them into **permanently offline, zero-GPU, low-RAM (< 5.5 GB / < 3.5 GB RSS)** skills for **Meta Muse** (2 vCPU / 8 GB RAM Linux VM) or similar CPU-only AI assistants.

[简体中文主文档 (README.md)](./README.md) | [Agent Entrypoint (AGENTS.md)](./AGENTS.md) | [Training Orchestrator Skill](./skills/voice-training-orchestrator/SKILL.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jinxuma07/muse-voice-forge/blob/main/notebooks/muse_voice_forge_colab.ipynb)

---

## 🎧 Audio Demo (2-vCPU Offline Inference)

- **[Listen / Download `muse-voice-forge-demo.mp3` (~40s, 0.92 MB)](https://github.com/jinxuma07/muse-voice-forge/releases/download/demo-v1/muse-voice-forge-demo.mp3)** (Release page: [demo-v1](https://github.com/jinxuma07/muse-voice-forge/releases/tag/demo-v1))
  - `0:00 – 0:10`: Speech engine (`GPT-SoVITS v2Pro`) intro clip
  - `0:10 – 0:40`: Singing engine (`so-vits-svc 5.0`) chorus demo
  - *Note: Hosted as a GitHub Release asset (kept out of Git history) strictly for non-commercial AI synthesis demonstration.*

---

## Why Muse Voice Forge?

Rather than offering another bare-bones training tutorial, this repository encodes 10 generations of production lessons directly into **Agent Skills + parameterized scripts + automated quality gates** so that **anyone can hand this repo to their AI coding agent (Antigravity, Claude Code, Codex, Cursor, etc.) and reproduce production-grade, personality-rich results**:

1. **V7 Personal-Style, Chop-Free Speech (`GPT-SoVITS v2Pro`)**:
   - Automatic long-pause splitting (`>360 ms`), cosine silence compression (`180–360 ms → 125 ms`), and Whisper word-timestamp real punctuation (`?`/`!`) alignment.
   - **6 zero-stutter personal emotion prompts** (`warm`, `happy`, `comfort`, `night`, `playful`, `story`), decoupled clean-timbre SoVITS + full-style GPT DPO selection, whole-sentence `cut0` synthesis, and CPU `float32` safety guards.
   - Verified on strict 2-vCPU CPU-only runtime at **`~5.0 GB` peak RSS**.
2. **V10.0 Personal-Style Singing (`so-vits-svc 5.0` Zero-HuBERT + Neural Style F0 ONNX + Banded Viterbi + ONNX 3.82×)**:
   - **V9 Foundation**: Triple-gate cleaning (**CAM++** + **FCPE** pitch-jump + voiced spectral flatness), **50% HuBERT modality dropout** (aligning training with zero-HuBERT inference), formant-preserving pitch-boundary clamping (eliminating base-model male timbre leakage), and phonetic-aware dynamic FAISS retrieval over voiced-only 50 Hz singing frames.
   - **V10.0 Lightweight Neural Singing Style Transfer (`style_transfer_v10.py` + `style_f0.onnx`, ~3 MB)**: 1D edge-preserving bilateral filtering strips source-singer micro-nuances while keeping 100% accurate macro melody steps; a phase-independent ONNX network predicts the target singer's glides/ending falloffs, vibrato depth/rate, and phrase dynamics, synthesized via continuous-phase vibrato + pitch-safe clamping alongside a **4-way dynamic speaker bank (`tender / gufeng / bright / warm`)**—taking only **`~1s`** on 2-vCPU for a full 5-minute track.
   - **Quality-first `--sep clean` + Anti-Hallucination Vocal Gate & Full-Genre Pitch Intelligence**: `overlap=0.25` `Kim_Vocal_2` spotless accompaniment + active-only `KARA_2` + harmonic-gated lead rescue + **100 Hz asymmetric vocal gate** (eliminating instrumental ghost humming) + **360-bin banded Viterbi hysteresis F0 decoding** (0 vocal breaks) + quantile-aware tenor/duet auto-shift & phrase-level pure-octave rescue (verified by **23 regression tests** in `tests/test_pitch_and_duet.py`).
   - **Static FP32 ONNX BigVGAN vocoder (`SNR > 100 dB`, 3.82× faster on AMD Zen 5 2-thread CPU) + 3-stage subprocess memory isolation**, verified at **`~3.5 GB` peak process-tree RSS** (safe inside 8 GB RAM VMs!), with both full and lightweight hot-upgrade tarballs.
   - **4-tier compliant song resolver**: local song library (`~/muse_songs/`) → user-supplied public non-DRM URL → public non-DRM login-free official audio search (anti-MV, skips DRM/paywalls) → Apple iTunes public 30s preview fallback.
3. **Automated 3-Gate Evaluation (ASR + CAM++ + Anti-Hoarseness) & 2-vCPU RSS Gate**:
   - Objective multi-epoch benchmark scripts enforce a **Whisper ASR pronunciation clarity gate** alongside CAM++ timbre and high-note spectral flatness before human blind listening.
   - Before delivery, packaging scripts enforce a **clean-extract + 2-vCPU `taskset` + true process-tree RSS gate** (`rc == 0` and peak RAM under threshold).

---

## Quick Start for Your AI Agent

1. Prepare your legally authorized speech (10–25 min) and/or singing (30–60 min) raw audio following [docs/dataset-guide.md](./docs/dataset-guide.md).
2. Send this repo URL (`https://github.com/jinxuma07/muse-voice-forge`) to your Coding Agent (Antigravity / Claude Code / Codex / Cursor) and ask it to follow `AGENTS.md` and `skills/voice-training-orchestrator/SKILL.md`.
3. Alternatively, open [notebooks/muse_voice_forge_colab.ipynb](./notebooks/muse_voice_forge_colab.ipynb) in Google Colab, mount Google Drive, edit `config.yaml`, and execute step by step.
4. Upload the verified `.tar.gz` bundle(s) to Meta Muse and install the bundled `SKILL.md` to register `~/.local/bin/muse-speak` and `~/.local/bin/muse-sing`.

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `AGENTS.md` / `CLAUDE.md` | Agent entrypoint, mandatory quality gates & engineering guardrails |
| `config.example.yaml` | Single source of truth for paths, compute backend, thresholds & hyperparameters |
| `skills/voice-training-orchestrator/SKILL.md` | Training-side skill for coding agents |
| `skills/muse-voice-speak/SKILL.md` | Runtime skill template for Meta Muse offline speech |
| `skills/muse-voice-sing/SKILL.md` | Runtime skill template for Meta Muse offline singing & 4-tier compliant search |
| `docs/` | Dataset criteria, multi-gate objective evaluation & 10-generation troubleshooting playbook |
| `pipeline/` | Modular Python scripts for cleaning, training, evaluation & CPU-gated packaging |
| `deploy/` | Self-contained CPU inference CLIs, V10 singing style transfer module & `uv`-isolated installers |
| `tests/` | 23-case regression suite for duet/tenor auto-shift, V9 vocal gating/Viterbi & V10 singing style transfer |
| `notebooks/` | Ready-to-run parameterized Google Colab notebook |

---

## Ethics, Copyright & Disclaimer

- **Voice Rights**: This repository contains **no personal audio, no pre-trained speaker weights, and no copyrighted tracks**. Only train on your own voice or voices for which you hold explicit legal permission.
- **No DRM Bypass**: All singing search/download flows strictly respect platform DRM, paywalls, login walls, and bot checks—any protected track is skipped automatically.
- **License**: [MIT License](./LICENSE). Please also respect the licenses of upstream open-source projects (`GPT-SoVITS`, `so-vits-svc-5.0`, `python-audio-separator`, `funasr/campplus`, `OpenAI Whisper`, `torchfcpe`).
