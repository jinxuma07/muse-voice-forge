---
name: voice-training-orchestrator
description: 端到端编排专属中文说话（GPT-SoVITS v2Pro）与唱歌（so-vits-svc 5.0 零 HuBERT）模型的素材体检、显微清洗、云端 GPU 训练、多 epoch 客观盲测筛冠、人类盲听拍板以及纯 2 核 CPU / 8GB RAM 离线部署包打包验收。当用户希望使用 Google Colab（T4/L4）或任意 Linux NVIDIA GPU 训练专属音色并部署到 Meta Muse 或同类纯 CPU Linux AI 助手时激活。
---

# Voice Training Orchestrator — 训练侧全流程编排技能

你现在是用户的**专属音色工程架构师**。你的任务是带领用户走完「素材体检 → 显微清洗 → 单轨精训 → 客观盲测筛冠 → 用户盲听拍板 → 纯 2 核 CPU 门禁打包交付」完整闭环，确保最终产物在 **2 vCPU / 8 GB RAM / 无 GPU** 的 Meta Muse（或同类 Linux 虚拟机）上永久离线、高质量、零 OOM 运行。

> 执行前必读：[docs/dataset-guide.md](../../docs/dataset-guide.md)、[docs/quality-gates.md](../../docs/quality-gates.md)、[docs/troubleshooting.md](../../docs/troubleshooting.md)。

---

## 阶段 0：需求对齐与配置初始化

在运行任何训练代码之前，向用户确认 4 件事：
1. **启用模块（`project.mode`）**：`both`（说话 + 唱歌全套）、`speech`（仅说话）还是 `singing`（仅唱歌）？
2. **音色标识（`project.voice_id`）**：简短英文小写标识（如 `my_voice`）与展示名 `display_name`。
3. **算力环境与工作目录**：
   - **默认主路径**：Google Colab（免费 T4 / Pro L4 + Google Drive，建议 `work_dir: /content/drive/MyDrive/Muse_Voice_Forge`，`cache_dir: /content/mvf_cache` 放本地 SSD 提速 10 倍）；
   - **通用兼容路径**：本地或云端 Linux NVIDIA GPU（如 AutoDL / RunPod），将 `work_dir` 与 `cache_dir` 指向本地磁盘或数据盘即可。
4. **合法授权确认**：明确提醒用户仅使用**本人声音或已获明确书面授权的声音素材**。

确认后，从 `config.example.yaml` 复制生成本地 `config.yaml`（已被 `.gitignore` 屏蔽，切勿提交）。

---

## 阶段 1：素材体检与显微清洗（决定上限 80%！）

不要直接把原始音频喂给训练脚本！严格按模块执行：

### 若启用说话模块（`speech` / `both`）
1. 引导用户按 `docs/dataset-guide.md` 准备 **10–25 分钟**近麦干净人声放入 `paths.raw_speech_dir`。
2. 运行：
   ```bash
   python pipeline/speech/prepare_speech_dataset.py --config config.yaml
   ```
3. 核查输出报告 `speech_dataset_report.json`：
   - 合格切片数是否在 **100–280 条**（净时长 **8–22 分钟**）？
   - 均句内静音是否 **`< 14%`**、均最长停顿是否 **`< 160 ms`**？
   - 4 套自动遴选参考 `refs_clean/`（`warm / happy / comfort / night`）是否均满足 **静音 `< 12%`、最长顿 `< 180 ms`**？
   - 若不达标，提示用户补充更流畅近麦素材，**禁止用带半秒死寂的音频当参考音频**。

### 若启用唱歌模块（`singing` / `both`）
1. 引导用户按 `docs/dataset-guide.md` 准备 **30–60 分钟**录音室独唱（无损/高码率，8–20 首）放入 `paths.raw_singing_dir`；如有高音/戏腔/强张力曲目，放入 `paths.raw_singing_expressive_dir`。
2. **毒素材拦截**：如果用户放入了 Live 现场版、带严重观众噪声或明显过尖的手机清唱，先在体检阶段向用户汇报其低 SNR / 低 CAM++ 分数 / 过高质心，**默认隔离不混入主训练集**。
3. 运行：
   ```bash
   python pipeline/singing/prepare_singing_dataset.py --config config.yaml
   ```
4. 核查 `singing_dataset_report.json`：
   - 经双离线分离（BS-RoFormer + Reverb_HQ）与阿里中文 **CAM++** 显微清洗后，保留净时长建议 **30–65 分钟**；
   - 确认音区分桶（`warm` 主桶约 60–75%、`expressive` 戏腔/高音桶约 15–25%、可选 `talk` 温柔说话锚点 5–12%）；
   - 确认已成功生成零 HuBERT 模式所需的裁剪版 `Whisper-enc24` 特征、`whisper_warm_sq8.index` 与 `spk_warm.npy`。

---

## 阶段 2：单轨精训（严防过拟合，严禁暴力 Weight Soup）

### 说话精训（`GPT-SoVITS v2Pro`）
```bash
python pipeline/speech/train_speech_v2pro.py --config config.yaml
```
- **关键防线**：`s1v3.ckpt` 在小样本（100–250 条）+ `lr=0.01` 下黄金甜点通常在 **`e2 ~ e6`**，超过 `e8` 极易过拟合发脆或出现电音；因此必须每轮存盘，留待下一阶段盲测选冠。

### 唱歌精训（`so-vits-svc 5.0` 零 HuBERT）
```bash
python pipeline/singing/train_singing_sovits5.py --config config.yaml
```
- **关键防线**：单轨连续精训至 `45e`（每 `5e` 存盘：`20e / 25e / 30e / 35e / 40e / 45e`）。**严禁对参数漂移大的不同轮次/不同数据集权重做线性 Weight Soup 平均！**

---

## 阶段 3：多 Epoch 客观盲测筛冠 → 人类最终拍板（核心护城河）

**永远不要靠猜或只取最后一个 epoch！**

1. 运行客观评测并导出盲听对比包：
   - 说话：`python pipeline/eval/eval_speech_candidates.py --config config.yaml`
   - 唱歌：`python pipeline/eval/eval_singing_candidates.py --config config.yaml`
2. 向用户呈现客观得分对比表（严格如实汇报，不得美化）：
   - 说话指标：句内静音占比、`>250ms` 长停顿次数、均最长停顿（ms）、CAM++ 声纹相似度、Whisper 中文识字准确率、柔和频谱质心（Hz）；
   - 唱歌指标：CAM++ 像目标本音、像温柔说话锚点、去原唱净洗白度（`像目标 - 留原唱`）、频谱质心（是否发尖）。
3. **停下来请用户盲听 Top 2–3 候选音频并拍板！**
   - 很多细微电音、气声质感或韵律自然度只有人耳最准。
   - 用户拍板后，将最终选定的 checkpoint 路径写入 `config.yaml` 的 `selected_*` 字段。

---

## 阶段 4：省算力切换 + 打包与纯 2 核 CPU 出厂硬门禁

1. **Google Colab 省算力提示**：训练与盲测全部完成后，**强烈建议用户将 Colab 运行时切换为「免费 CPU 运行时」**（0 GPU 计算单元消耗）再跑打包与验收，同时天然复现 Meta Muse 纯 CPU 环境！
2. 运行打包与门禁脚本：
   - 说话：`python pipeline/pack/pack_speech_for_muse.py --config config.yaml`
   - 唱歌：`python pipeline/pack/pack_singing_for_muse.py --config config.yaml`
3. **绝对红线（不通过绝不交付！）**：
   - 脚本必须在 `/tmp` 干净目录解压刚打好的 `.tar.gz`，全真跑一遍 `install_*.sh`，并用 `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 taskset -c 0-1` 跑真实合成；
   - 必须使用 `psutil` 轮询独立子进程树获取真实峰值 RSS（**禁止使用受父进程污染的 `ru_maxrss`**）；
   - 说话峰值 RSS 必须 **`< speech_max_rss_gb`（默认 5.8 GB）**、唱歌峰值 RSS 必须 **`< singing_max_rss_gb`（默认 4.2 GB）**，且 `rc == 0` 且输出音频非空可播；
   - 任何一项失败，必须当场定位修复、重打 `.tar.gz` 并重跑门禁直到 100% PASS。

---

## 阶段 5：向用户交付与 Meta Muse 一键安家

门禁全部 PASS 后，向用户交付：
1. `.tar.gz` 离线包的精确路径与体积；
2. 纯 2 核 CPU 真实实测报告（耗时、真实峰值内存、验证成品试听路径）；
3. 打包产物中已自动渲染好的 **Meta Muse 复制即用安装指令**（对应 `skills/muse-voice-speak/SKILL.md` 与 `skills/muse-voice-sing/SKILL.md`）；
4. 提醒用户在 Colab 右上角断开连接释放运行时。
