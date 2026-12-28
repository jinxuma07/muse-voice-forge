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

Rather than offering another bare-bones training tutorial, this repository encodes 7 generations of production lessons directly into **Agent Skills + parameterized scripts + automated quality gates** so that **anyone can hand this repo to their AI coding agent (Antigravity, Claude Code, Codex, Cursor, etc.) and reproduce production-grade results**:

1. **Fluid, Chop-Free Speech (`GPT-SoVITS v2Pro`)**:
   - Automatic long-pause splitting (`>360 ms`), cosine silence compression (`180–360 ms → 125 ms`), and `faster-whisper` word-timestamp punctuation alignment.
   - Auto-curated 4-emotion zero-stutter reference prompts (`warm`, `happy`, `comfort`, `night`), whole-sentence `cut0` synthesis, and natural breath smoothing.
   - Verified on strict 2-vCPU CPU-only runtime at **`~5.3 GB` peak RSS**.
2. **V7.2.3 High-Clarity Zero-HuBERT-Inference Singing (`so-vits-svc 5.0` + Bimodal Duet Pitch + ONNX 3.82×)**:
   - Triple-gate cleaning (**CAM++** speaker verification + **FCPE** pitch-jump anti-harmony filter + voiced-frame spectral flatness filter).
   - **Train with native 50 Hz Whisper-enc24 + real 50 Hz HuBERT-Soft + per-clip Speaker Embeddings** (guarded by a pre-train `TextAudioSpeakerSet` 50 Hz alignment assertion preventing 4× time-stretch mumbling), then **zero out HuBERT at inference time** to sever source-singer timbre leakage while saving 360 MB RAM; paired with a **50 Hz deduplicated pure-singing FAISS index** (`whisper_full_sq8.index`).
   - **Quality-first `--sep clean` pipeline + Bimodal Duet Auto-Shift & Phrase-Level Pure-Octave Rescue**: spotless `Kim_Vocal_2` accompaniment + active-only `KARA_2` harmony removal + smart lead-vocal merge; automatically detects alternating male/female duets (locking `0/0` original key to prevent extreme `+6` pitch-shift artifacts) and lifts male-bass phrases by a strict single `+12st` (`2.0×`) octave with 0-error relative melody preservation (covered by 14 regression tests in `tests/test_pitch_and_duet.py`), alongside solo-track low-outro & `<145 Hz` sub-octave protection.
   - **Static FP32 ONNX BigVGAN vocoder (`SNR > 100 dB`, 3.82× faster on AMD Zen 5 2-thread CPU) + 3-stage subprocess memory isolation**, verified at **`~3.4 GB` peak process-tree RSS** (safe inside 8 GB RAM VMs!), with both full and lightweight hot-upgrade tarballs.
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
| `docs/` | Dataset criteria, 3-gate objective evaluation & 7-generation troubleshooting playbook |
| `pipeline/` | Modular Python scripts for cleaning, training, evaluation & CPU-gated packaging |
| `deploy/` | Self-contained CPU inference CLIs & `uv`-isolated installers bundled into `.tar.gz` |
| `tests/` | 14-case regression suite for bimodal duet auto-shift & phrase-level pure-octave rescue |
| `notebooks/` | Ready-to-run parameterized Google Colab notebook |

---

## Ethics, Copyright & Disclaimer

- **Voice Rights**: This repository contains **no personal audio, no pre-trained speaker weights, and no copyrighted tracks**. Only train on your own voice or voices for which you hold explicit legal permission.
- **No DRM Bypass**: All singing search/download flows strictly respect platform DRM, paywalls, login walls, and bot checks—any protected track is skipped automatically.
- **License**: [MIT License](./LICENSE). Please also respect the licenses of upstream open-source projects (`GPT-SoVITS`, `so-vits-svc-5.0`, `python-audio-separator`, `funasr/campplus`, `OpenAI Whisper`, `torchfcpe`).
