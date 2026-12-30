# Muse Voice Forge 🎙️🎵

> **一套给 AI Agent 与人类共用的端到端专属音色工程脚手架**：利用云端算力（Google Colab 免费 T4 / Pro L4 + Google Drive，亦兼容任意 Linux NVIDIA GPU）训练出高自然度**中文说话引擎 + 全能唱歌引擎**，并通过纯 2 核 CPU / 8GB RAM 严格出厂质检，打包为永久离线、零 GPU、零月费的 **Meta Muse（及同类 Linux AI 助手）专属语音 & 唱歌 Skill**。

[English README](./README_EN.md) | [Agent 总控入口 (AGENTS.md)](./AGENTS.md) | [训练编排 Skill](./skills/voice-training-orchestrator/SKILL.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jinxuma07/muse-voice-forge/blob/main/notebooks/muse_voice_forge_colab.ipynb)

---

## 🎧 效果演示（纯 2 核 CPU 离线推理）

- **[点击下载 / 试听综合演示音频 `muse-voice-forge-demo.mp3`（约 40s，0.92 MB）](https://github.com/jinxuma07/muse-voice-forge/releases/download/demo-v1/muse-voice-forge-demo.mp3)**（Release 页面：[demo-v1](https://github.com/jinxuma07/muse-voice-forge/releases/tag/demo-v1)）
  - `0:00 – 0:10`：说话引擎（`GPT-SoVITS v2Pro`）自然连贯开场介绍
  - `0:10 – 0:40`：唱歌引擎（`so-vits-svc 5.0`）副歌翻唱演示
  - *注：演示音频托管于 GitHub Release 附件，不占用仓库 Git 历史；仅供非商业技术效果展示，明确标注为 AI 合成音色。*

---

## ✨ 为什么做这个仓库？

很多人照着零散教程训出来的语音模型，经常遇到五大通病：
1. **说话一字一顿、像机器念稿**（参考音频自带死寂 + `cut5` 硬切 + 文本标点未与真实音频停顿对齐）
2. **GPT 过拟合出现金属电音**（小样本把 GPT 训太多轮）
3. **唱歌原唱味洗不掉、高音发尖刺耳**（训练集混入 Live 现场/混响/过尖切片，且没有音区感知分流）
4. **装进 Meta Muse 8GB 内存虚拟机直接 OOM 崩溃**（单进程同时扛分离模型 + Whisper + VITS，内存轻松飙破 7.2 GB）
5. **在线点歌撞上版权 DRM 直接罢工**

**Muse Voice Forge** 把 10 代真实盲测打磨出来的**数据显微清洗、50Hz 严格对齐与 50% HuBERT 模态 Dropout 解耦、ASR+声纹+防哑+风格多门禁、V7 本人韵律说话（6 情绪零卡顿参考 + DPO 精训）、V10.0 轻量 ONNX 个人唱腔风格迁移（颤音/滑音/尾音下滑/呼吸动态 + 四维风格声纹）、人声包络门控与带状 Viterbi 防破音、ONNX 3.82× 零损加速和四级合规点歌链**全部封装成了**标准 Agent Skill + 模块化参数化脚本 + Colab Notebook**。你不需要懂底层代码，只要备好素材、把这个仓库丢给你的 AI Agent（Antigravity / Claude Code / Codex / Cursor 等），它就能带你稳定复刻出同等水准、且真正带有本人个人特色的专属声线！

---

## 🏗️ 双端闭环架构

```mermaid
flowchart LR
    A["用户自备合法素材<br/>说话 10-25m / 唱歌 30-60m"] --> B["训练侧 Coding Agent<br/>读取 AGENTS.md + orchestrator SKILL"]
    B --> C["云端 GPU 流水线<br/>Colab T4/L4 或 Linux NVIDIA GPU"]
    C --> D["数据显微清洗与对齐<br/>双分离 + CAM++ + 停顿压缩 + Whisper对齐"]
    D --> E["双引擎模块化精训<br/>说话 GPT-SoVITS v2Pro / 唱歌 so-vits-svc 5.0 零HuBERT"]
    E --> F["客观盲测筛出 Top 候选<br/>人类最终盲听拍板"]
    F --> G["纯 2 核 CPU / 8GB RAM 出厂门禁<br/>干净解压安装 + 真实进程树 RSS 验收"]
    G --> H["Meta Muse / Linux AI 助手<br/>永久离线 muse-speak + muse-sing Skill"]
```

---

## 🔥 核心特性一览

- **🧩 模块化按需任选**：支持 `both`（说话 + 唱歌全套）、`speech`（仅说话）、`singing`（仅唱歌）三种模式。
- **🗣️ 说话引擎（V7 本人风格版 · GPT-SoVITS v2Pro 丝滑连贯与个性化韵律架构）**：
  - 物理长停顿切分（`>360ms`）+ 思考停顿余弦压缩（`180–360ms → 125ms`）+ `Whisper` 逐字时间戳真实标点（`？`/`！`）保留与双锚点 CAM++ 提纯；
  - 支持 **6 套零卡顿本人情绪风格参考**（`warm / happy / comfort / night / playful / story`）与 **高纯净近麦 SoVITS + 全风格 GPT DPO 解耦混搭选冠**，大幅拉高语调起伏与本人说话特色，同时内置纯 CPU `float32` 权重安全防护；
  - 纯 2 核 CPU 实测独立进程真实峰值内存 **`~5.0 GB < 8 GB`**。
- **🎵 唱歌引擎（V10.0 本人唱腔风格版 · so-vits-svc 5.0 零 HuBERT 推理 + 神经唱腔迁移 + 带状 Viterbi + ONNX 3.82× 架构）**：
  - **V9 底层去男声与抗幻觉底座**：阿里中文 **CAM++ + FCPE 跳音 + 有声帧平坦度**三门控清洗；训练期采用 **真实 50Hz HuBERT-Soft + 50% HuBERT 模态 Dropout（对齐零 HuBERT 推理分布）+ 音域边界延展与未训练音高桶钳位（彻底清除底模男声先验）** + 50Hz 纯有声帧去重 FAISS 索引 + 音素感知元音/清辅音动态检索权重；
  - **V10.0 轻量神经唱腔风格迁移（`style_transfer_v10.py` + `style_f0.onnx`，约 3 MB）**：采用 1D 保边双边滤波剥离原唱微唱腔（保留 100% 精确旋律阶跃），由相位无关神经预测器预测目标歌手本人的滑音/尾音下滑、颤音深度/频率与乐句呼吸动态，再经连续相位合成与音准安全钳位注入；配合 **四维风格声纹库（`tender / gufeng / bright / warm`）** 动态路由，2 核 CPU 跑 5 分钟整首仅耗 **`~1s`**，彻底摆脱“只是套了音色的原唱复读机”；
  - **高纯净 `--sep clean` 分离、人声门控防幻觉与全曲风智能移调**：`overlap=0.25` 的 `Kim_Vocal_2` 零原唱残留伴奏 + 活跃段 `KARA_2` 去和声 + 谐波门控智能补洞（防 Rap/戏腔丢词且阻断电吉他回流）+ **100Hz 非对称人声门控消除间奏幻觉哼唱** + **360-bin 带状 Viterbi 双阈值亚音分 F0 解码（0 破音）**；内置全曲风分位数感知移调（覆盖宽音域男高音温和上提 + 男女对唱双峰锁 `0/0` 原调与乐句级纯单八度保真抬升，附 **23 项全曲风与 V10 回归测试**）；
  - **静态 FP32 ONNX 声码器（SNR > 100 dB 比特级零损，Zen 5 2 线程提速 3.82×）+ 3 阶段子进程严格内存隔离**，纯 2 核 CPU 实测真实峰值内存 **`~3.5 GB << 8 GB`**，同时自动产出完整部署包与轻量热升级包；
  - **四级合规点歌链**：本地私人歌库 `~/muse_songs/` 优先 → 用户公开无 DRM 链接 → 公开无 DRM 免登录官方纯音频完整版搜索（抗 MV/演唱会，遇 DRM/登录墙立即跳过）→ Apple 官方公开 30 秒正版高潮极速模式与兜底。
- **🛡️ 自动化三门禁选冠 + 人类盲听拍板**：内置 **Whisper ASR 逐字清晰度 + CAM++ 声纹去原唱 + 高音防哑平坦度**多 epoch 客观打分脚本，严防糊字模型蒙混过关；打包阶段强制跑纯 2 核 CPU 干净解压实测与真实进程树内存监控，不通过绝不交付。

---

## 🚀 3 分钟快速上手（把仓库发给你的 AI Agent！）

### 第 1 步：准备你的素材（先看标准，事半功倍）
详细数量、时长、情绪和避坑清单见 👉 [docs/dataset-guide.md](./docs/dataset-guide.md)

| 模块 | 建议素材量 | 黄金标准一句话 | 严禁混入 |
| :--- | :--- | :--- | :--- |
| **说话引擎** | **10–25 分钟**近麦人声（清洗后约 120–250 条，2.2–10.5s/条） | 涵盖温柔、开心、安慰、轻语等自然口语，干净无回声、语流连贯 | 强背景音乐、直播大混响、多人串音、朗诵腔 |
| **唱歌引擎** | **30–60 分钟**录音室独唱（清洗后约 300–550 条，建议 8–20 首） | 无损/高码率录音室独唱；若想唱戏腔/高音，加入 3–5 首对应风格无损独唱 | Live 现场版（观众杂音+大混响）、手机清唱（过尖）、多人合唱 |

### 第 2 步：把仓库地址直接发给你的 Coding Agent
支持 **Antigravity、Claude Code、Codex、Cursor** 等主流 Agent，直接复制下面这段话发给它：

```text
请先阅读这个 GitHub 仓库里的 AGENTS.md、skills/voice-training-orchestrator/SKILL.md 和 docs/dataset-guide.md：
https://github.com/jinxuma07/muse-voice-forge

我想用我的云端算力（Google Colab / Linux GPU）按这套流程训练属于我的专属【说话+唱歌 / 仅说话 / 仅唱歌】模型，并最终打包成纯 2 核 CPU 离线包部署到我的 Meta Muse。
我已经准备好了素材，请你一步步引导我配置 config.yaml、体检清洗素材、执行训练与多 epoch 盲测筛冠，等我盲听拍板后再打包验收。
```

### 第 3 步：或者直接在 Google Colab 中打开 Notebook 运行
1. 将本仓库克隆或上传，打开 [notebooks/muse_voice_forge_colab.ipynb](./notebooks/muse_voice_forge_colab.ipynb)；
2. 把你的原始素材放到 Google 云盘 `MyDrive/Muse_Voice_Forge/raw_materials/`；
3. 按 Notebook 单元顺序执行（**数据清洗与训练用 GPU，最后打包和纯 2 核 CPU 门禁验收切回免费 CPU 运行时即可，省计算单元！**）。

### 第 4 步：把打包好的 `.tar.gz` 交给 Meta Muse 永久安家
通过纯 2 核 CPU 门禁后，将生成的离线部署包上传给 Meta Muse，发送打包目录附带的 `SKILL.md` 安装指令即可自动注册 `~/.local/bin/muse-speak` 与 `~/.local/bin/muse-sing`。

---

## 📂 仓库目录导航

- `AGENTS.md` / `CLAUDE.md` — 多 Agent 统一入口与不可违背的工程铁律
- `config.example.yaml` — 全流水线唯一配置模板（复制为 `config.yaml` 使用）
- `skills/` — 标准 Agent Skills（训练编排 Skill + Muse 说话 Skill 模板 + Muse 唱歌 Skill 模板）
- `docs/` — [素材准备红线](./docs/dataset-guide.md)、[质量门禁与盲测协议](./docs/quality-gates.md)、[10 代血泪排坑手册](./docs/troubleshooting.md)
- `pipeline/` — 解耦路径与设备的 Python 清洗、训练、客观评测与 CPU 门禁打包脚本
- `deploy/` — 最终打入离线包的纯 CPU 推理 CLI、V10 唱腔风格迁移模块与一键安装脚本
- `tests/` — 全曲风移调、男女对唱双峰抬升、V9 门控/Viterbi 与 V10 唱腔风格迁移 23 项回归测试
- `notebooks/` — Google Colab 参数化一键运行 Notebook

---

## ⚖️ 合规与免责声明

1. **声纹与声音授权**：本项目仅提供开源技术流程与工程脚手架，**不包含任何预训练个人声线模型或第三方音频素材**。使用者必须确保用于训练的所有声音素材均属于**本人所有或已获得声音权利人的明确合法授权**，严禁用于冒充他人、欺诈或任何侵犯肖像权/声音权/名誉权的用途。
2. **版权与 DRM 规范**：本仓库的唱歌点歌工具严格遵守平台技术限制与版权保护规定，**不包含任何绕过 DRM、破解付费墙、绕过登录墙或验证码的机制**。请仅将个人合法获取或公开无 DRM 限制的音频用于个人学习与非商业欣赏。
3. **上游开源致谢**：本项目工作流站在 [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)、[PlayVoice/so-vits-svc-5.0](https://github.com/PlayVoice/so-vits-svc-5.0)、[audio-separator](https://github.com/nomadkaraoke/python-audio-separator)、[funasr/campplus](https://huggingface.co/funasr/campplus)、[OpenAI Whisper](https://github.com/openai/whisper) 与 [torchfcpe](https://github.com/CNChTu/FCPE) 等优秀开源项目肩膀之上，使用时请同时遵守各上游项目开源协议。

## 📄 License

[MIT License](./LICENSE)
