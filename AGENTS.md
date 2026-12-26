# AGENTS.md — Muse Voice Forge 总控规范

本仓库是一套**面向 AI Agent 与人类协作的双端语音克隆闭环工程**：
- **训练侧（由你——Coding Agent 执行）**：引导用户准备个人合法素材 → 在 Google Colab（免费 T4 / Pro L4 + Google Drive）或任意 Linux NVIDIA GPU 上运行自动化数据显微清洗、模型精训、多 epoch 客观盲测筛冠 → 请用户盲听拍板 → 生成永久离线 `.tar.gz` 部署包并强制通过**纯 2 核 CPU + 8GB RAM 峰值内存门禁**。
- **运行侧（交付给 Meta Muse 或同类纯 CPU Linux AI 助手）**：解压运行一键安装脚本，加载 `skills/muse-voice-speak/SKILL.md` 与 `skills/muse-voice-sing/SKILL.md`，从此**永久离线、零 GPU、零月费**说话与唱歌。

---

## 一、接手本仓库后的标准工作流（必读）

当你被用户要求“照这个仓库帮我训练我的专属说话/唱歌声音并部署到 Muse”时，**必须首先阅读**：
1. `skills/voice-training-orchestrator/SKILL.md`（完整编排步骤与决策门禁）
2. `docs/dataset-guide.md`（先向用户核对素材数量、质量与合法授权）
3. `docs/quality-gates.md`（客观评估指标与出厂门禁标准）
4. `docs/troubleshooting.md`（6 代血泪排坑清单，**严禁重踩已知坑**）

### 核心执行顺序（严禁跳步）
1. **初始化配置**：复制 `config.example.yaml` 为 `config.yaml`（已被 `.gitignore` 忽略），向用户确认 `voice_id`、`mode`（`speech` / `singing` / `both`）与算力路径（默认 Google Colab + Drive，亦兼容本地/云端 Linux NVIDIA GPU）。
2. **素材体检与准备**：按 `docs/dataset-guide.md` 引导用户放好素材并先跑体检；**拒绝将 Live 现场版、高混响版、串音片段直接喂进训练**。
3. **说话流水线（如启用）**：
   - `pipeline/speech/prepare_speech_dataset.py`（>360ms 长停顿切分 + 180–360ms 余弦压缩至 125ms + `faster-whisper` 逐字时间戳标点对齐 + CAM++ 声纹过滤 + 4 套零卡顿参考自动遴选）
   - `pipeline/speech/train_speech_v2pro.py`（`GPT-SoVITS v2Pro`：`s1v3` + `s2Gv2Pro` + `ERes2NetV2`，严防 GPT 过拟合）
   - `pipeline/eval/eval_speech_candidates.py`（多 epoch 同文案客观打分，输出 Top 2~3 盲听样本交由用户最终拍板）
4. **唱歌流水线（如启用）**：
   - `pipeline/singing/prepare_singing_dataset.py`（双离线提纯 + CAM++ 逐切片显微清洗 + 质心防尖分流 + 零 HuBERT 裁剪版 Whisper-enc24 特征与 `IVF256,SQ8` 索引）
   - `pipeline/singing/train_singing_sovits5.py`（`so-vits-svc 5.0` 零 HuBERT 单轨精训至 45e，每 5e 存盘）
   - `pipeline/eval/eval_singing_candidates.py`（多 epoch 同曲客观盲测打分，输出 Top 2~3 盲听样本交由用户最终拍板）
5. **打包与纯 2 核 CPU 出厂硬门禁（不通过绝不交付！）**：
   - 用户盲听拍板写入 `config.yaml` 后，分别运行 `pipeline/pack/pack_speech_for_muse.py` / `pipeline/pack/pack_singing_for_muse.py`；
   - 脚本会自动在干净目录解压、执行 `install_*.sh`、并以 `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 taskset -c 0-1` 运行端到端全真合成，同时使用 `psutil` 监控独立进程树真实峰值内存；
   - 仅当 `rc == 0` 且真实峰值内存低于门禁红线（说话 `< 5.8 GB`、唱歌 `< 4.2 GB`）时才视为 PASS。

---

## 二、不可违背的工程与合规铁律

1. **绝不绕过版权、DRM、登录墙或验证码**：唱歌部署端的 `--full` 点歌只允许访问**公开、无 DRM、免登录**的音源，遇到 DRM/登录/验证必须立刻跳过并自动回退至本地歌库或 Apple 官方公开 30 秒试听。
2. **绝不交付未经纯 2 核 CPU 全真验收的部署包**：严禁凭想象打包，也严禁用 `resource.getrusage` 在 Jupyter fork 子进程里误测内存（会继承父进程水位，必须用 `pipeline/common/rss_gate.py` 轮询子进程树真实 RSS）。
3. **严禁跨远距 Weight Soup**：绝不对权重漂移大的不同阶段 checkpoint 做暴力线性平均，必须单轨精训并用同台盲测选冠。
4. **严守纯 CPU PyTorch ABI 铁锁**：部署端 `uv pip install` 装完所有包后，必须追加 `--reinstall --no-deps "torch==2.5.1+cpu" "torchaudio==2.5.1+cpu"` 并做 import 自检，防止第三方依赖覆盖 `torch` 导致 `libtorchaudio.so` 崩溃。
5. **严禁提交任何私有数据**：切勿将 `.wav/.mp3/.m4a/.flac/.pth/.ckpt/.index/.npy` 或个人 `config.yaml` 提交进 Git 仓库。
6. **尊重合法授权**：本工具链仅供用户使用**本人声音或已获明确书面授权的声音素材**进行个人学习、研究与非商业体验。

---

## 三、目录速查

| 路径 | 职责 |
| :--- | :--- |
| `skills/voice-training-orchestrator/SKILL.md` | 训练侧 Agent 全流程编排技能 |
| `skills/muse-voice-speak/SKILL.md` | 运行侧（Muse）离线说话技能模板 |
| `skills/muse-voice-sing/SKILL.md` | 运行侧（Muse）离线唱歌与四级合规点歌技能模板 |
| `docs/dataset-guide.md` | 说话/唱歌素材标准、数量、情绪与音区分桶指南 |
| `docs/quality-gates.md` | 客观评估公式、盲听拍板协议与 8GB 内存门禁 |
| `docs/troubleshooting.md` | 6 代实战排坑速查表 |
| `pipeline/` | 清洗、训练、评测、打包全流程参数化 Python 脚本 |
| `deploy/` | 打入最终 `.tar.gz` 的纯 CPU 推理脚本与一键安装脚本 |
| `notebooks/muse_voice_forge_colab.ipynb` | 开箱即用的 Google Colab 参数化执行笔记本 |
