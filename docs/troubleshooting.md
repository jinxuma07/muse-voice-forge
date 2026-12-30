# 7 代实战血泪排坑手册（Troubleshooting Playbook）

本手册汇总了我们在 Google Colab（T4/L4/CPU）与 Meta Muse 8GB 纯 2 核 CPU 虚拟机上真实踩过并彻底解决的 **18 大核心深坑**。接手本仓库的 AI Agent 请务必牢记，**不要重复交学费**！

---

## 坑 1：唱歌部署端单进程峰值内存飙破 7.2 GB，逼近 8GB OOM 崩溃
- **现象**：在同一 Python 进程中依次运行 ONNX 拆伴奏 → ONNX 去混响 → Whisper large-v2 → VITS 5.0 时，glibc 堆内存不会立即归还操作系统，且 `torch.load` + `Whisper(dims)` + `quantize_dynamic` 整模型复制会在瞬间产生 3 份拷贝，实测峰值高达 **7.23 GB**。
- **根治方案（已固化至 `deploy/singing/sing_cli.py`）**：
  1. **3 阶段独立子进程严格隔离**：主进程依次用 `subprocess.run` 启动 `--_stage separate` → `--_stage whisper` → `--_stage synth`，每阶段结束进程退出，Linux 内核 100% 立即释放全部内存；
  2. **`with torch.device("meta")` 零拷贝初始化 + 原位替换**：先在 `meta` 设备创建 `Whisper(dims)` 骨架（0 字节），裁掉 decoder 和 24 层之后的 blocks，再 `load_state_dict(..., assign=True)`；
  3. **逐 block 动态 INT8 量化**：对 `model.encoder.blocks[i]` 逐层做 `quantize_dynamic` 并定期 `gc.collect()`，杜绝整模型翻倍拷贝。
  - **实测战果**：峰值内存由 **`7.23 GB` 暴降至 `3.08 GB`**！

---

## 坑 2：第二次 `uv pip install` 悄悄覆盖 PyTorch 破坏 `libtorchaudio.so` ABI
- **现象**：先装好了 `torch==2.5.1+cpu` 和 `torchaudio==2.5.1+cpu`，后面安装其他音频库时 `uv` 自动升级了 `torch`（或拉进了 CUDA 版），导致推理时直接报 `OSError: libtorchaudio.so undefined symbol`。
- **根治方案（已固化至 `install_speech.sh` & `install_singing.sh`）**：
  1. 首次安装带 `--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match`；
  2. 装完所有依赖后，**强制追加锁死命令**：
     ```bash
     uv pip install --python "$PY" --reinstall --no-deps \
       "torch==2.5.1+cpu" "torchvision==0.20.1+cpu" "torchaudio==2.5.1+cpu" \
       --index-url https://download.pytorch.org/whl/cpu
     ```
  3. 紧接一行 `"$PY" -c "import torch, torchaudio; print(torch.__version__, torchaudio.__version__)"` 现场自检。

---

## 坑 3：说话一字一顿、像机器人读标点
- **现象**：音色很像，但每三五个字就莫名卡顿半秒。
- **三重元凶**：
  1. 参考音频本身夹带 400–500ms 停顿，GPT-SoVITS 把“频繁大停顿”当成说话风格直接学会了；
  2. 推理默认使用 `cut5` 按逗号硬切，每切一段就硬插 250–300ms 静音；
  3. 训练集文本逗号乱加，和音频真实停顿对不上。
- **根治方案**：
  - 清洗阶段执行 **`>360ms` 切分 + `180–360ms` 余弦压缩至 `125ms` + `faster-whisper` 逐字时间戳物理标点对齐**；
  - 参考音频必须严选 **静音 `<12%`、最长顿 `<180ms`**；
  - 推理强制使用 **`cut0` 整句一口气合成** + `parallel_infer=False` + 轻柔后处理 `smooth_long_pauses(max_pause_ms=250, target_ms=175)`。

---

## 坑 4：GPT-SoVITS v2Pro 小样本 GPT 过拟合出现金属电音
- **现象**：在 150–250 条小样本下把 `s1v3.ckpt` 训到 `e10 ~ e15`，声音开始变尖、发紧、尾音带明显金属电音。
- **根治方案**：`s1v3` 在小样本 + `lr=0.01` 下黄金甜点往往就在 **`e2 ~ e6`**！每 1 轮必须存盘，必须用 `eval_speech_candidates.py` 盲听 `e2 / e3 / e4 / e6`，切勿迷信最后一轮。

---

## 坑 5：跨远距权重线性平均（Weight Soup）导致唱歌模型全面崩坏
- **现象**：把不同数据集或不同轮次（例如 `30e` 和 `60e`）的权重按 `0.5/0.5` 做线性平均，期望取两者优点，结果音色、韵律全面退步。
- **根治方案**：不同阶段或不同数据集微调的权重参数漂移可达 `>150%`，线性插值直接掉入高 Loss 峡谷。**严禁跨远距 Weight Soup**，永远坚持单轨清洗净集精训 + 多 epoch 同台选冠！

---

## 坑 6：HuBERT 反而“留原唱味”且白占 360 MB 内存与硬盘
- **现象**：在 `so-vits-svc 5.0` 同时使用 Whisper + HuBERT 双特征时，部分风格独特的原唱（如强辨识度戏腔）依然残留浓重原唱味道，且纯 CPU 端多扛一个 360 MB 模型。
- **根治方案**：采用 **零 HuBERT 架构**（推理传入全零 `vec_t`，单靠裁剪版 `Whisper-enc24` + `whisper_warm_sq8.index (w=0.90, k=4)` + `spk_warm`），实测不仅去原唱味显著更强，还直接砍掉 360 MB 权重与提取耗时！

---

## 坑 7：Colab / Jupyter 环境下 `MPLBACKEND` 导致隔离脚本崩溃
- **现象**：在 Colab notebook 里通过 `subprocess` 调起隔离 `.venv` 时，子进程继承了环境变量 `MPLBACKEND=module://matplotlib_inline.backend_inline`，而隔离环境没装 `matplotlib_inline`，直接报错崩溃。
- **根治方案**：在 `install_*.sh`、`speak_cli.py` 与包装器脚本 `~/.local/bin/muse-speak` 中强制 `export MPLBACKEND=Agg` / `os.environ["MPLBACKEND"] = "Agg"`。

---

## 坑 8：用 `resource.getrusage(RUSAGE_CHILDREN)` 测内存出现虚假的 13GB+ 高水位
- **现象**：在 Colab Jupyter 内核中 fork 子进程验收时，`ru_maxrss` 会继承父进程（Jupyter 内核此前训练时）的历史峰值内存，误报成 `13.4 GB`。
- **根治方案**：统一使用 `pipeline/common/rss_gate.py`，通过 `psutil.Process(pid)` + `children(recursive=True)` 轮询独立子进程树的实时 `memory_info().rss` 取最大值。

---

## 坑 9：`GPT-SoVITS` 隔离部署的 5 个隐蔽依赖雷
部署纯净 `uv` 环境时容易漏掉以下 5 项，已全部写入 `deploy/speech/install_speech.sh`：
1. `LangSegment==0.3.5` 在 PyPI 已失效 → 使用无固定版本 `LangSegment`；
2. `tools/my_utils.py` 隐式依赖 `gradio<5`、`resampy`、`opencc-python-reimplemented`；
3. `pytorch-lightning>=2.2,<2.5` 与 `torchmetrics<=1.5` 需锁版本避免新 API 不兼容；
4. `fast_langdetect` 缓存目录 `GPT_SoVITS/pretrained_models/fast_langdetect` 启动前必须 `mkdir -p`；
5. PyTorch 2.6+ 默认 `weights_only=True` 会导致旧 checkpoint 加载报错 → 推理脚本开头设置 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` 并 patch `torch.load`。

---

## 坑 10：`so-vits-svc 5.0` 精简推理源码缺目录 & `np.float` 报错
- **现象**：只拷贝 `vits/` 和 `whisper/` 时运行报 `ModuleNotFoundError: No module named 'vits_decoder'` 或 `vits_extend`；且新版本 NumPy 移除 `np.float`/`np.int`。
- **根治方案**：打包时必须同时拷贝 `vits/`、`vits_decoder/`、`vits_extend/`、`whisper/` 四个目录，安装依赖补齐 `transformers==4.46.3` 和 `einops`，并自动将源码内 `np.float`/`np.int` 正则替换为 `np.float64`/`np.int64`。

---

## 坑 11：前奏大提琴误切电音 + VITS 127 层未融合 `weight_norm` 白白慢 2.6 倍
- **现象**：① 使用 `Inst_HQ_3` 分离带大提琴独奏前奏的抒情歌（如弱气声流行歌）时，低音弦乐容易残留在人声轨导致开头出现电音鬼畜；② `so-vits-svc 5.0` 推理加载后默认保留 127 层 `weight_norm`；③ 为省时间粗暴关闭去混响或加 PPG 时间轴平滑会导致整首歌出现机械电音。
- **实测根治方案（已全部固化至 `deploy/singing/sing_cli.py` V6.1）**：
  1. **分离与防误切**：换用 **`Kim_Vocal_2.onnx`**（大提琴抑制比 `Inst_HQ_3` 多压 `9.5 dB`，达 `-69.6 dB`），配合 `overlap=0.10, batch_size=2, intra_op_num_threads=2`（且文件名**必须精确匹配 `(Vocals)`**，切忌用 `"vocal" in f` 误匹配模型名里的 `Vocal`！）；
  2. **去混响防电音 + 加速**：换用 **`UVR-De-Echo-Aggressive.pth`**（比 64MB `Reverb_HQ` 快 43%，相关性 `0.9994`），并仅对跳过连续 `>2.5s` 纯伴奏长静音后的活跃人声段（前后留 `0.6s` 缓冲）执行去混响、Whisper 与 VITS；
  3. **VITS 比特级零损提速 `2.60x`**：推理前对 `net.modules()` 遍历执行 `torch.nn.utils.remove_weight_norm(m)`（移除 127 层，实测 `max_diff = 0.00e+00`，10s 推理从 `37.60s → 14.46s`），**且严禁把 `chunk` 缩小到 500 或把 MDX `segment_size` 放大到 512**（实测两者在 2 vCPU 上均会反降速 66%~86%！）；
  4. **FAISS 咬字平衡**：默认 `w_ratio=0.82, k=6, nprobe=8` + `idx.reconstruct_batch()` 批量向量化重构，既锁音色又避免快速气声吐字变形。

---

## 坑 12：Tier 3 搜歌误抓官方 MV 导致前奏自带剧情音效/电流炸音
- **现象**：纯按播放量搜公开完整版时，华语老歌排名第一的往往是千万播放量的「官方完整版 MV」。部分老 MV 在开头 0–20 秒自带电影剧情、胶片爆裂或开关门瞬态脉冲（甚至比主歌还响），经伴奏移调（`rubberband transients=crisp`）后极易在前奏听成“一连串电流炸开声”，即使后半段人声完全正常。
- **根治方案（已固化至 `deploy/singing/sing_cli.py`）**：
  1. **严格过滤 MV 与演唱会**：在 `BAN_WORDS` 补全 `音乐会/线上/music video/剧情/微电影/舞台/直拍` 等词，并配合词边界正则 `(?<![a-z])(?:official\s*)?m\.?v\.?(?![a-z])` 精准拦截各种 `官方MV / [MV]` 变体而不误杀正常英文词；
  2. **优先官方纯音频母带**：YouTube 端采用两阶段加权聚合（`3.0× Provided to YouTube` + `1.0× Official Audio 歌词`，纯享/无损/歌词标题再加权），优先抓取零剧情音效的官方录音室纯音频母带；
  3. **移调瞬态防毛刺**：伴奏移调采用 `rubberband=pitch=...:transients=mixed:pitchq=quality`，兼顾节奏清晰度与瞬态平滑，避免锐化毛刺。

---

## 坑 13：AMD EPYC (Zen 5) 上 PyTorch VITS 降速 + 盲目开 4 线程反慢 + 多轨和声男声歌副歌发哑
- **现象**：
  1. 在 AMD EPYC Zen 5 CPU 虚拟机上，尽管支持 `AVX-512/VNNI/BF16`，PyTorch CPU 版内置的 Intel MKL 会对 VITS 5.0 的 Conv1d/ConvTranspose1d 走慢路径（10s 推理高达 `21.37s`，反慢于老 Xeon）；
  2. 虚拟机 `nproc=4` 但底层实际为 2 核物理等效配额，盲目设 `threads=4` 会因锁竞争导致 ONNX 推理反慢 `2.13x`（`5.59s → 11.90s`），PyTorch VR 去混响反慢 29%；
  3. 遇到副歌带厚重多轨低八度男声和声的跨性别翻唱曲目时，常规人声分离会把主唱和低音和声混在同一轨，导致 FCPE 在短短 20 秒内剧烈跳音 45 次，VITS 合成出明显沙哑与卡喉感。
- **实测根治方案（已全部固化至 `export_vits_onnx.py` 与 `sing_cli.py` V6.2）**：
  1. **VITS 声码器零损导出静态 FP32 ONNX**：打包前运行 `pipeline/pack/export_vits_onnx.py`（修补 BigVGAN `UpSample1d`/`DownSample1d` 静态通道维），在 ONNX Runtime MLAS 2 线程下 AMD Zen 5 实测 10s 推理从 **`21.37s` 暴降至 `5.59s`（快 `3.82x`）**，且 `SNR = 100.6 dB`、`corr = 1.000000` 比特级零损（注：实测动态 INT8 量化会严重毁坏音质 `Kim corr=0.46` / `VITS SNR=26.5dB`，切勿启用！）；
  2. **默认单步去和声极速分离（`UVR_MDXNET_KARA_2.onnx`, `ov=0.0`）**：既比 `Kim_Vocal_2` 快 `2.01x`，又能单步把低八度背景和声自动留在伴奏轨、将副歌 FCPE 跳音从 `45` 次降至 `7` 次，同时在弱气声独唱上与 `Kim_Vocal_2` 相关性达 `0.9941`（需要极致弦乐抑制时随时可传 `--sep kim`）；
  3. **严守 `OMP_NUM_THREADS=2`**：在 2 核等效云端虚拟机上绝不盲目调高线程数；综合以上两项在 5 分钟满密度整首歌上将真机冷启动耗时从 `22 分钟` 砍至 `14 分 48 秒`（峰值内存再降至 `2.69 GB`）。

---

## 坑 14：自定义预处理提前 `np.repeat(ppg, 2)` 导致 4× 错位拉伸、全曲发音糊字（致命级！）
- **现象**：不用官方 `prepare/preprocess_ppg.py` 而自定义抽特征时，把 Whisper-enc24 50Hz 特征提前 `np.repeat(..., 2)` 存成 100Hz 写入 `*.ppg.npy`。模型训完后纯声纹 CAM++ 与平坦度居然看起来都很高，但**人耳一听每首歌咬字极其模糊、Whisper ASR 几乎完全听不懂（`avg_logprob` 跌破 `-1.1 ~ -3.0`）**！
- **底层根因**：`so-vits-svc 5.0` 的 `vits/data_utils.py`（L84–L87）会在训练加载时自行对磁盘读入的 `ppg.npy` 与 `vec.npy` 执行 `np.repeat(..., 2, 0)` 上采样到 100Hz。若磁盘已存 100Hz，加载后被二次拉伸成 **4×（25Hz）**，等于把每条音频的前半段歌词放慢 2 倍速去硬配整段音频、后半段歌词截断，逼着模型放弃辅音咬字只哼元音。
- **根治方案（已固化至 `prepare_singing_dataset.py`、`train_singing_sovits5.py` 与 `eval_singing_candidates.py`）**：
  1. 磁盘上 `*.ppg.npy` 与 `*.vec.npy` **必须严格保持原生 50Hz**；
  2. `train_singing_sovits5.py` 训练前强制实例化真实 `TextAudioSpeakerSet` 执行 **50Hz 单次 2× 对齐断言**（0% 4× 重复错位才放行）；
  3. `eval_singing_candidates.py` 强制纳入 **Whisper ASR 逐字清晰度门禁**，杜绝糊字模型骗过纯声纹分。

---

## 坑 15：训练期也喂“全零 HuBERT + 恒定 spk”反而导致原唱味残留加重
- **现象**：既然推理期使用零 HuBERT（`vec=0`），直觉上以为训练期也喂全零 `vec.npy` + 恒定平均 `spk.npy` 更好；结果实测训练 10 轮后 `enc_p.hub` 偏置剧烈漂移、`flow` 适配落后、原唱味不降反升！
- **底层根因**：`so-vits-svc 5.0` 的 `SpeakerClassifier` 内置梯度反转层（GRL），恒定 `spk` 会令 `spk_loss` 迅速坍缩至 `0.02`；同时训练期置零 `vec` 会逼着 1280 维的 `enc_p.pre`（Whisper 投影层）独扛全部声学重构、顺手吸收原唱微音色。
- **黄金铁律（已固化至 V7.2 流水线）**：**「训练期必须喂真实 50Hz HuBERT-Soft + 逐条动态 `spk.npy`」**让 `flow + dec` 彻底学会目标声线、保护 `enc_p.pre` 保持说话人无关；**「推理期再将 `vec` 置零（零 HuBERT 推理）」**，既零负担省 360 MB 内存，又能外科手术式切断原唱音色通道！

---

## 坑 16：单步 `KARA_2` 伴奏留男声双影 vs 简单双步分离删掉孤立 Rap/戏腔 + 结尾特低音破音
- **现象**：① 单步 `KARA_2` 虽然去掉了人声轨和声，却把副歌低八度男声和声、孤立 Rap 与结尾群唱留进了伴奏轨 `inst.wav`，混音出现男声双影；② 若改用 `Kim_Vocal_2` 拿纯伴奏再直接串 `KARA_2`，又会把孤立 Rap 和结尾戏腔误判为背景人声清空成静音；③ 跨性别翻唱中，结尾若出现孤立深男低音或 FCPE 次八度误跌落（如 `<185Hz` / `91Hz`），女声模型强唱会明显发哑破音。
- **根治方案（已固化至 `deploy/singing/sing_cli.py` V7.2）**：
  1. **默认 `--sep clean` 纯净伴奏 + 活跃段去和声 + 智能主唱补洞（`_smart_lead_merge`）**：`Kim_Vocal_2` 拿 100% 零原唱残留真伴奏，仅对活跃人声段跑 `KARA_2` 去和声，凡 `lead_rms < 0.28 * all_rms` 且 `all_rms > 0.025`（0.5s 平滑 + 0.3s 渐变）自动无缝补回 `all_voc`——实现副歌 0 男声双影 + Rap/戏腔 0 丢词；
  2. **默认开启 `rescue_subfloor_phrases_v2` 女声特低音与次八度保护**：对整曲中孤立掉入男低音底线（`<MIDI 55.5`）的乐句及 FCPE 次八度误跌落帧平滑倍频回正至女声舒适区，对正常曲目近乎 0% 误伤。

---

## 坑 17：Colab Python 3.13 + Matplotlib 3.10 + NumPy 2.x 导致 `so-vits-svc 5.0` 第 5 轮验证崩溃
- **现象**：训练到第 5 轮触发 TensorBoard 频谱图验证时，直接抛出 `AttributeError: 'FigureCanvasAgg' object has no attribute 'tostring_rgb'` 以及 `ValueError: The binary mode of fromstring is removed, use frombuffer instead`；此外 PyTorch 2.6+ 默认 `weights_only=True` 会导致读入底模失败。
- **根治方案（已全部自动修补至 `train_singing_sovits5.py`）**：将 `vits_extend/plotting.py` 的 `save_figure_to_numpy` 改为 `fig.canvas.buffer_rgba()` + `np.asarray(..., dtype=np.uint8)[:, :, :3]`，为 `validate` 套上异常保护伞，并在 `svc_trainer.py` 注入 `torch.load(..., weights_only=False)` 补丁。

---

## 坑 18：男女交替轮唱曲触发 `+6` 极端移调变声 + 单帧 `4×` 二次倍频撕裂真实低音旋律
- **现象**：
  1. 遇到男女交替轮唱曲（一半低八度男声 `MIDI 46–55` + 一半正常女声 `MIDI 59–70`），全曲平均中位数落在 `54–58` 陷阱区，旧版 `decide_auto_shift` 误触发上限 `voc+6 / inst+6`，把原本舒适的女声段生生拉高半个八度变成尖细塑料怪声；
  2. 强制 `--pitch 0` 后女声恢复，但旧版 `rescue_subfloor_phrases_v2` 入口写死 `if song_med < 59.0: return p, 0` 直接短路罢工，导致男声段原样按男低音合成出“男女双音色”；
  3. 若在男声乐句里按固定频率阈值（如 `<192 Hz`）对单帧做 `4×`（`+24st`）二次倍频，遇到原唱真实低至 `F2 (87 Hz) / Ab2 (104 Hz)` 的旋律音符时，会把 `87 Hz` 误乘 `4×` 飙成 `348 Hz` 而把相邻 `104 Hz` 留在 `208 Hz`，导致乐句内旋律暴跳跑调。
- **根治方案（已固化至 `deploy/singing/sing_cli.py` V7.2.3 与 `tests/test_pitch_and_duet.py` 14 项回归测试）**：
  1. **男女对唱双峰自动识别（`_detect_duet_profile`）**：按自然停顿（`>=0.18s`）与跨音区阶跃（`>=7.5st`）切分乐句，识别双峰谷底分布（男低音乐句与女声乐句各自占比 `>=22%`、中心差 `>=6.5st`、中间带 `<=28%`），直接锁定 `0/0 (duet)` 原调不移伴奏；普通单人曲联动移调上限收紧至 `±4`；
  2. **乐句级纯单八度保真抬升（`rescue_subfloor_phrases_v3`）**：男女对唱模式下对男低音乐句严格只执行唯一一次整句 `+12st (2.0×)` 抬升，100% 保持乐句内部所有音符相对音程并加保护锁，不再对真实 `F2/Ab2` 低音乱乘 `4×`；
  3. **深渊毛刺兜底收紧**：全曲局部次八度兜底收紧至 `<145 Hz` 且跳过已移八度的对唱男声乐句，兼顾单人曲结尾 `91 Hz` 戏腔防哑与女低音 `174–208 Hz` 零误杀。

---

## 坑 19：离散音高查表 `enc_p.pit` 边界残留底模男声先验 + 训练期 `vec + randn*2` 与零 HuBERT 推理分布失配
- **现象**：女声训练集 80% 音符落在 `215–460 Hz`，`TextEncoder.pit = nn.Embedding(256, 192)` 在 `<205 Hz` 或 `>540 Hz` 的离散桶几乎零梯度更新，残留多说话人底模男声先验；遇到《知我》等低胸声主歌立即出现男声混入/音色不像。同时，`SynthesizerTrn.forward` 训练时对 `vec` 注入真实 HuBERT + `randn*2` 大噪声，而推理时输入严格全零 `vec=0`，造成快词糊字与长音发虚。
- **根治方案（已固化至 V9.0 训练与导出流水线）**：
  1. **保共振峰音域边界延展 + 导出期未训练音高桶平滑钳位**：用 `rubberband --formant` 仅针对训练端生成少量 `±3st / ±5st` 边界补齐切片（保持原生说话人向量、不污染 FAISS 索引），并在导出 `*_infer.pth` 时依据训练集实测 `f0_to_coarse` 覆盖区间 `[b_lo..b_hi]`（跳过无声桶 `bin=1`）将区间外极端桶锚定至目标歌手边界均值，100% 清除底模男声残留；
  2. **50% 随机 HuBERT 模态 Dropout（`MVF_V9_HUBERT_MODALITY_DROPOUT`）**：在 `SynthesizerTrn.forward` 的 `vec = vec + torch.randn_like(vec) * 2` 之后，以 50% 概率整样本将 `vec` 精确置零，使零 HuBERT 推理 100% 处于训练分布内，同时保留另外 50% 真实 HuBERT 维持 GRL 音色解耦。

---

## 坑 20：`so-vits-svc 5.0` `prepare/preprocess_hubert.py` / `preprocess_speaker.py` 传入绝对路径静默输出 0 条
- **现象**：调用 `prepare/preprocess_speaker.py /abs/path/waves-32k /abs/path/speaker` 或 `preprocess_hubert.py -w /abs/path/...` 时进度条显示 `0it`、`vec/spk` 提取数量为 0，且不报错退出。
- **底层根因**：官方脚本 `get_spk_wavs` 内部硬编码了 `os.path.isdir(f"./{dataset_path}/{spks}")` 前缀 `./`，传入绝对路径会被拼成 `.//abs/path/...` 导致判定目录不存在。
- **根治方案（已固化至 `prepare_singing_dataset.py`）**：先将净集各子目录软链至 `so-vits-svc-5.0/data_svc/`，再在 `cwd=sovits_repo` 下统一传入相对路径 `data_svc/waves-32k`、`data_svc/hubert`、`data_svc/speaker`。

---

## 坑 21：MDX `overlap=0.0` 漏入电吉他导致间奏幽灵哼唱（如“之下-呃-呃-呃”）、摇滚嘶吼破音与宽音域男高音主歌误跳八度
- **现象**：① `overlap=0.0` 叠加纯 RMS 补洞会把 `<0.35s` 电吉他漏音和背景和声回灌入 `voc.wav`；② `min_silence_sec=2.5` 对短间奏无帧级门控，FCPE `local_argmax` 追踪吉他音高驱动 VITS 唱出幽灵哼唱，且在摇滚强嘶吼处置信度微跌至 `0.017` 触发断音破音；③ 宽音域摇滚男高音（如《知我》主歌 `MIDI 52–56`、副歌 `MIDI 66–69`）全曲中位数被副歌拉至 `61.0 >= 60.5`，旧版 `decide_auto_shift` 误判 `keep (0/0)`，紧接着低音救援在主歌中间随机抬起某一句 `+12st` 造成同段八度劈叉。
- **根治方案（已固化至 `deploy/singing/sing_cli.py` V9.0 与 20 项回归测试）**：
  1. `--sep clean` 启用 `overlap=0.25` + 谐波与人声频带门控补洞（`>=0.35s` 连续、`110–3800Hz` 核心占比 `>=58%`、平坦度 `<=0.12`），精准阻断电吉他/和声回流同时保住孤立 Rap/戏腔；
  2. 引入 100Hz 非对称真人声频带包络门控 `gate.npy`（前开 `40ms` 保清辅音字头、后延 `80ms` 保鼻韵归韵），双重门控 F0 与 BigVGAN 合成波形；
  3. 基于 `torchfcpe` 360-bin 后验概率晶格实现向量化带状 Viterbi + 双阈值迟滞解码（`thr_on=0.042 / thr_hold=0.015`），亚音分还原颤音且 0 破音/0 次八度误跳；
  4. `decide_auto_shift` 增补 `p15 < 55.8` 宽音域男高音检测（自动 `+2~+3st tenor_up`），单人曲低音救援阈值收紧至脱离全曲中位数 `>=10st` 且 `<MIDI 51.8`，100% 救援《发如雪》结尾深低音戏腔且对《知我》主歌 `0` 误跳；同步升级音素感知元音/清辅音动态 FAISS 检索与无梳状回声广播级母带链（`--tone natural`）。

---

## 坑 22：说话引擎纯 CPU 推理触发 `FloatTensor vs HalfTensor` 崩溃 & 小样本带 BGM 语料拉低音色纯净度
- **现象**：
  1. 新版 `transformers` 在纯 CPU 环境加载 `chinese-hubert-base` 等预训练权重时默认沿用 `fp16` (`HalfTensor`)，运行 `speak_cli.py` 时报 `RuntimeError: expected scalar type Half but found Float` 或 `Input type (FloatTensor) and weight type (HalfTensor) should be the same`；
  2. 为增加个人说话韵律把带 BGM 的自然碎碎念经 `BS-RoFormer` 提纯并入 `s2` 训练后，虽显著提升了语调起伏，却可能轻微拉低 `s2` 声码器的近麦纯净度与 `CAM++` 分数。
- **根治方案（已固化至 `deploy/speech/speak_cli.py` V7）**：
  1. 非 CUDA 推理环境初始化 `TTS` 后，强制遍历 `cnhuhbert_model / bert_model / t2s_model / vits_model / sv_model` 执行 `.float()`，彻底杜绝纯 CPU 混合精度崩溃；
  2. **音色与韵律解耦混搭**：用极纯近麦干声训练的 `s2` 负责声纹质感，用纳入全风格日常语料并保留真实 `？`/`！` 标点精训的 `GPT DPO` 负责本人语调与节奏，配合 6 套高 `CAM++` 真本色零卡顿参考（`warm / happy / comfort / night / playful / story`），实现声纹纯净度与个人语感兼得。

---

## 坑 23：传统 SVC 复刻原唱 F0 缺少个人唱腔，而直接 L1 回归 F0 会把颤音平均成直线
- **现象**：
  1. `so-vits-svc 5.0` 仅将原唱 F0 做全局移调后原样送入解码器，导致颤音频率、滑音走向、尾音收束与乐句动态仍是原唱歌手的习惯，听起来像“换了音色的原唱复读机”；
  2. 若用神经网络直接对目标歌手真实 F0 波形做 L1/MSE 回归，由于每次演唱颤音的初始相位随机，网络在均值意义下会把 `4.5–6 Hz` 正弦颤音平滑抵消成直线。
- **根治方案（已固化至 `deploy/singing/style_transfer_v10.py` 与 `sing_cli.py` V10.0）**：
  1. **1D 保边双边滤波剥离原唱微唱腔**：平滑掉原唱局部抖动与颤音，同时 100% 保持真实音符跳变阶跃（宏观乐谱旋律零跑调）；
  2. **相位无关神经唱腔预测器（`style_f0.onnx`，约 3 MB）**：以宏观旋律上下文 + 12 维 Whisper PPG PCA + 风格条件为输入，解耦预测滑音/尾音下滑（`glide_st`）、相位无关颤音深度与频率（`vib_depth_st` / `vib_rate_hz`）及乐句强弱动态（`dyn_db`）；
  3. **连续相位颤音合成 + 四维风格声纹动态路由**：在长音稳定段按连续相位重合成目标歌手自然颤音并严格钳位（绝不跑调、快词自动退避），结合按音区/曲风动态插值的四维风格声纹（`tender / gufeng / bright / warm`），2 核 CPU 仅耗 `~1s` 即可注入本人唱腔特色。
