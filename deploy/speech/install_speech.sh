#!/usr/bin/env bash
set -euo pipefail
export MPLBACKEND=Agg

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="${MVF_SPEECH_INSTALL_DIR:-$HOME/muse_voice}"
BIN_DIR="$HOME/.local/bin"
BIN_NAME="${MVF_SPEECH_BIN_NAME:-muse-speak}"

echo "=== [1/5] 安装专属说话引擎 (GPT-SoVITS v2Pro 纯 CPU 永久离线版) 至 $INSTALL_DIR ==="
mkdir -p "$INSTALL_DIR/refs" "$BIN_DIR"
cp -f "$SCRIPT_DIR"/*.pth             "$INSTALL_DIR/" 2>/dev/null || true
cp -f "$SCRIPT_DIR"/*.ckpt            "$INSTALL_DIR/" 2>/dev/null || true
cp -f "$SCRIPT_DIR/voice_manifest.json" "$INSTALL_DIR/" 2>/dev/null || true
cp -f "$SCRIPT_DIR/speak_cli.py"      "$INSTALL_DIR/"
cp -f "$SCRIPT_DIR/SKILL.md"          "$INSTALL_DIR/" 2>/dev/null || true
cp -rf "$SCRIPT_DIR/refs/"*           "$INSTALL_DIR/refs/"
chmod +x "$INSTALL_DIR/speak_cli.py"

echo "=== [2/5] 准备独立 Python 3.10 虚拟环境 (uv 隔离，绝不污染系统) ==="
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
if [ ! -x "$INSTALL_DIR/.venv/bin/python" ]; then
    uv venv "$INSTALL_DIR/.venv" --python 3.10 --seed
fi
PY="$INSTALL_DIR/.venv/bin/python"

echo "=== [3/5] 安装纯 CPU PyTorch 与 GPT-SoVITS v2Pro 依赖 (严格锁定 CPU ABI!) ==="
uv pip install --python "$PY" -q \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    "torch==2.5.1+cpu" "torchvision==0.20.1+cpu" "torchaudio==2.5.1+cpu" \
    "numpy<2.0" scipy librosa==0.10.2 soundfile resampy \
    "transformers==4.46.3" "pytorch-lightning>=2.2,<2.5" "torchmetrics<=1.5" \
    omegaconf pyyaml tqdm opencc-python-reimplemented \
    jieba jieba_fast pypinyin pypinyin-dict cn2an wordsegment g2p_en g2pw \
    fast-langdetect split-lang LangSegment huggingface_hub onnxruntime \
    einops x_transformers chardet numba==0.58.1 "setuptools<81" \
    "gradio<5" "peft<0.18.0" sentencepiece matplotlib nltk pyopenjtalk ffmpeg-python psutil

# CPU ABI 铁锁：防止第三方依赖覆盖 torch 导致 libtorchaudio.so 崩溃
uv pip install --python "$PY" -q --reinstall --no-deps \
    "torch==2.5.1+cpu" "torchvision==0.20.1+cpu" "torchaudio==2.5.1+cpu" \
    --index-url https://download.pytorch.org/whl/cpu

"$PY" -c "import torch, torchaudio, pytorch_lightning, opencc; print('PyTorch CPU ABI OK:', torch.__version__, torchaudio.__version__)"
"$PY" -c "import nltk; [nltk.download(x, quiet=True) for x in ['averaged_perceptron_tagger','averaged_perceptron_tagger_eng','cmudict']]" || true

echo "=== [4/5] 拉取 GPT-SoVITS 源码并一次性缓存基础离线编码器 ==="
if [ ! -d "$INSTALL_DIR/GPT-SoVITS/.git" ]; then
    git clone --depth 1 https://github.com/RVC-Boss/GPT-SoVITS.git "$INSTALL_DIR/GPT-SoVITS"
fi
mkdir -p "$INSTALL_DIR/GPT-SoVITS/GPT_SoVITS/pretrained_models/fast_langdetect"

MVF_INSTALL_DIR="$INSTALL_DIR" "$PY" - << 'PYEOF'
import os, shutil
from huggingface_hub import snapshot_download

inst = os.environ["MVF_INSTALL_DIR"]
pre = os.path.join(inst, "GPT-SoVITS", "GPT_SoVITS", "pretrained_models")
snapshot_download(
    repo_id="lj1995/GPT-SoVITS",
    local_dir=pre,
    allow_patterns=[
        "chinese-hubert-base/*",
        "chinese-roberta-wwm-ext-large/*",
        "sv/pretrained_eres2netv2w24s4ep4.ckpt",
    ],
    max_workers=4,
)
g2pw_dir = os.path.join(inst, "GPT-SoVITS", "GPT_SoVITS", "text", "G2PWModel")
if not os.path.exists(g2pw_dir):
    try:
        snapshot_download(repo_id="XXXXRT/GPT-SoVITS-Pretrained", local_dir="/tmp/mvf_g2pw_tmp", allow_patterns=["G2PWModel/*"], max_workers=4)
        if os.path.exists("/tmp/mvf_g2pw_tmp/G2PWModel"):
            shutil.move("/tmp/mvf_g2pw_tmp/G2PWModel", g2pw_dir)
            shutil.rmtree("/tmp/mvf_g2pw_tmp", ignore_errors=True)
    except Exception as e:
        print("G2PW optional note:", e)
print("离线基础编码器缓存完成!")
PYEOF

echo "=== [5/5] 注册永久命令 $BIN_DIR/$BIN_NAME ==="
cat > "$BIN_DIR/$BIN_NAME" << EOF
#!/usr/bin/env bash
export OMP_NUM_THREADS="\${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="\${MKL_NUM_THREADS:-2}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export MPLBACKEND=Agg
export GSV_DIR="$INSTALL_DIR/GPT-SoVITS"
exec "$INSTALL_DIR/.venv/bin/python" "$INSTALL_DIR/speak_cli.py" "\$@"
EOF
chmod +x "$BIN_DIR/$BIN_NAME"
echo "=== 安装完成! 测试命令: $BIN_DIR/$BIN_NAME \"你好呀，我已经永久安家啦！\" --style warm -o /tmp/test_speak.mp3 ==="
