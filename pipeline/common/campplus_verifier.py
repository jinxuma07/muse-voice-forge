"""零重依赖阿里中文 CAM++ 声纹验证器（仅需 3 个单文件，无需安装 ModelScope 全家桶）。"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path
from typing import Iterable, List

import numpy as np

CAMPPLUS_ASSETS = {
    "DTDNN.py": "https://raw.githubusercontent.com/Plachtaa/seed-vc/main/modules/campplus/DTDNN.py",
    "layers.py": "https://raw.githubusercontent.com/Plachtaa/seed-vc/main/modules/campplus/layers.py",
    "campplus_cn_common.bin": "https://huggingface.co/funasr/campplus/resolve/main/campplus_cn_common.bin",
}


class CamPlusVerifier:
    def __init__(self, cache_dir: str | Path, device: str = "auto") -> None:
        import torch

        self.asset_dir = Path(cache_dir) / "campplus"
        self.asset_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_assets()

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        if str(self.asset_dir) not in sys.path:
            sys.path.insert(0, str(self.asset_dir))
        from DTDNN import CAMPPlus  # type: ignore

        self.model = CAMPPlus(feat_dim=80, embedding_size=192)
        state = torch.load(self.asset_dir / "campplus_cn_common.bin", map_location="cpu", weights_only=False)
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)

    def _ensure_assets(self) -> None:
        for fname, url in CAMPPLUS_ASSETS.items():
            dst = self.asset_dir / fname
            if not dst.exists() or dst.stat().st_size < 1000:
                urllib.request.urlretrieve(url, str(dst))
        # 修复相对导入以脱离 seed-vc 整库依赖
        dtdnn_p = self.asset_dir / "DTDNN.py"
        txt = dtdnn_p.read_text(encoding="utf-8")
        fixed = txt.replace("from modules.campplus.layers import", "from layers import")
        if fixed != txt:
            dtdnn_p.write_text(fixed, encoding="utf-8")

    def extract_embedding(self, wav_path: str | Path, max_duration: float = 30.0) -> np.ndarray:
        """提取单段音频的 L2 归一化 192 维 CAM++ 声纹向量。"""
        import librosa
        import torch
        import torchaudio.compliance.kaldi as kaldi

        y, _ = librosa.load(str(wav_path), sr=16000, mono=True, duration=max_duration)
        if len(y) < 4000:
            return np.zeros(192, dtype=np.float32)

        # 仅保留人声活跃帧以减少静音稀释
        rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
        thr = max(1e-4, float(np.percentile(rms, 60)) * 0.45)
        keep_frames = np.where(rms >= thr)[0]
        if len(keep_frames) > 4:
            chunks = [y[f * 256 : f * 256 + 256] for f in keep_frames]
            y_act = np.concatenate(chunks)
            if len(y_act) >= 4000:
                y = y_act

        wav_t = torch.from_numpy(y.astype(np.float32)).unsqueeze(0)
        feat = kaldi.fbank(wav_t, num_mel_bins=80, sample_frequency=16000, dither=0.0)
        feat = feat - feat.mean(dim=0, keepdim=True)
        with torch.no_grad():
            emb = self.model(feat.unsqueeze(0).to(self.device)).squeeze(0).cpu().numpy().astype(np.float32)
        norm = float(np.linalg.norm(emb)) + 1e-8
        return emb / norm

    def build_anchor(self, wav_paths: Iterable[str | Path]) -> np.ndarray:
        embs: List[np.ndarray] = []
        for p in wav_paths:
            e = self.extract_embedding(p)
            if float(np.linalg.norm(e)) > 0.1:
                embs.append(e)
        if not embs:
            raise RuntimeError("未能从任何参考音频提取有效 CAM++ 声纹锚点。")
        mean_emb = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
        return mean_emb / (float(np.linalg.norm(mean_emb)) + 1e-8)

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8))
