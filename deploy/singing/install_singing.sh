#!/usr/bin/env bash
set -euo pipefail
export MPLBACKEND=Agg

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="${MVF_SINGING_INSTALL_DIR:-$HOME/muse_music}"
SONGS_DIR="${MVF_LOCAL_SONGS_DIR:-$HOME/muse_songs}"
BIN_DIR="$HOME/.local/bin"
BIN_NAME="${MVF_SINGING_BIN_NAME:-muse-sing}"

echo "=== [1/5] 安装专属唱歌引擎 (so-vits-svc 5.0 零 HuBERT 低内存永久离线版) 至 $INSTALL_DIR ==="
mkdir -p "$INSTALL_DIR/models" "$INSTALL_DIR/sep_models" "$INSTALL_DIR/sovits5_infer" "$SONGS_DIR" "$BIN_DIR"
cp -rf "$SCRIPT_DIR/models/"*          "$INSTALL_DIR/models/"
cp -rf "$SCRIPT_DIR/sep_models/"*      "$INSTALL_DIR/sep_models/"
cp -rf "$SCRIPT_DIR/sovits5_infer/"*   "$INSTALL_DIR/sovits5_infer/"
cp -f  "$SCRIPT_DIR/music_manifest.json" "$INSTALL_DIR/" 2>/dev/null || true
cp -f  "$SCRIPT_DIR/sing_cli.py"       "$INSTALL_DIR/"
cp -f  "$SCRIPT_DIR/muse_sing.py"      "$INSTALL_DIR/" 2>/dev/null || true
cp -f  "$SCRIPT_DIR/style_transfer_v10.py" "$INSTALL_DIR/" 2>/dev/null || true
cp -f  "$SCRIPT_DIR/SKILL.md"          "$INSTALL_DIR/" 2>/dev/null || true
cp -f  "$SCRIPT_DIR/SKILL_v9_music.md" "$INSTALL_DIR/" 2>/dev/null || true
chmod +x "$INSTALL_DIR/sing_cli.py"
chmod +x "$INSTALL_DIR/muse_sing.py" 2>/dev/null || true

echo "=== [2/5] 准备独立 Python 3.10 虚拟环境 (uv 极速隔离) ==="
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
if [ ! -x "$INSTALL_DIR/.venv/bin/python" ]; then
    uv venv "$INSTALL_DIR/.venv" --python 3.10 --seed
fi
PY="$INSTALL_DIR/.venv/bin/python"

echo "=== [3/5] 安装纯 CPU PyTorch 与轻量推理依赖 (严格锁定 CPU ABI!) ==="
uv pip install --python "$PY" -q \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    "torch==2.5.1+cpu" "torchaudio==2.5.1+cpu" \
    "numpy<2.0" scipy librosa==0.10.2 soundfile omegaconf faiss-cpu \
    torchfcpe onnxruntime audio-separator yt-dlp tqdm resampy \
    "transformers==4.46.3" einops

# CPU ABI 铁锁
uv pip install --python "$PY" -q --reinstall --no-deps \
    "torch==2.5.1+cpu" "torchaudio==2.5.1+cpu" \
    --index-url https://download.pytorch.org/whl/cpu

"$PY" -c "import torch, torchaudio, faiss, torchfcpe, transformers, einops; print('Music CPU ABI OK:', torch.__version__, torchaudio.__version__)"

echo "=== [4/5] 一次性拉取并现场裁剪 Whisper-enc24 (2.94GB -> 914MB，立省 2GB 硬盘!) ==="
PRUNED="$INSTALL_DIR/models/large-v2-enc24-fp16.pt"
if [ ! -f "$PRUNED" ]; then
    TMP_W="/tmp/mvf_whisper_large_v2_raw.pt"
    if [ ! -f "$TMP_W" ] || [ "$(stat -c%s "$TMP_W" 2>/dev/null || echo 0)" -lt 2500000000 ]; then
        curl -sSL --fail --retry 3 -o "$TMP_W" \
            "https://openaipublic.azureedge.net/main/whisper/models/81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524/large-v2.pt"
    fi
    MVF_INSTALL_DIR="$INSTALL_DIR" MVF_TMP_W="$TMP_W" MVF_PRUNED="$PRUNED" "$PY" - << 'PYEOF'
import os, sys, torch
inst = os.environ["MVF_INSTALL_DIR"]
sys.path.insert(0, os.path.join(inst, "sovits5_infer"))
from whisper.model import Whisper, ModelDimensions
ckpt = torch.load(os.environ["MVF_TMP_W"], map_location="cpu", weights_only=False)
dims = ModelDimensions(**ckpt["dims"])
m = Whisper(dims)
m.load_state_dict(ckpt["model_state_dict"])
del m.decoder
del m.encoder.blocks[24:]
sd = {k: v.half() for k, v in m.state_dict().items()}
torch.save({"dims": ckpt["dims"], "model_state_dict": sd}, os.environ["MVF_PRUNED"])
print("Pruned Whisper saved:", os.environ["MVF_PRUNED"])
PYEOF
    rm -f "$TMP_W"
fi

echo "=== [5/5] 注册永久命令 $BIN_DIR/$BIN_NAME ==="
cat > "$BIN_DIR/$BIN_NAME" << EOF
#!/usr/bin/env bash
export OMP_NUM_THREADS="\${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="\${MKL_NUM_THREADS:-2}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export MPLBACKEND=Agg
export MVF_LOCAL_SONGS_DIR="$SONGS_DIR"
exec "$INSTALL_DIR/.venv/bin/python" "$INSTALL_DIR/sing_cli.py" "\$@"
EOF
chmod +x "$BIN_DIR/$BIN_NAME"
echo "=== 安装完成! 本地私人歌库目录: $SONGS_DIR ==="
echo "=== 测试命令: $BIN_DIR/$BIN_NAME --search \"青花瓷 周杰伦\" -o /tmp/test_sing.mp3 ==="
