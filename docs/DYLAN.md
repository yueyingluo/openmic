# OpenMic 语音交付 · JYB

[运行与下载](#下载交付文件) · [训练、假设和结果](DYLAN_RESEARCH.md) · [给 CSW 的建议](DYLAN_CSW.md)

主页面和 `python -m openmic --wav …` 共用一套流程。每次读取本轮通过质检的 PerformanceCoach 表演稿，交给 **Qwen3-TTS-12Hz-1.7B-CustomVoice 经一次 SFT 后的内置 Dylan**。模型在本机运行。五篇存档仅供试听和复核。实时生成只需要模型差分和公开依赖，与存档题目、音频及评分表无关。

## 下载交付文件

从[北京大学网盘 · openmic音频jyb部分大文件-1216](https://disk.pku.edu.cn/link/AA1DC1DD8B500C4DFEA5F34BA56490A7ED)下载所需文件到仓库根目录下的 `artifacts/dylan/downloads/`。只读链接有效至 2027-01-26 03:08（北京时间）。到期后由 JYB 续发，使用[完整 SHA-256 清单](../tools/dylan/files.json)核对镜像。

| 网盘文件 | 字节数 | 何时需要 |
|---|---:|---|
| `dylan.delta.xz` | 619,222,308 | **生成新稿必取**。用官方同版 CustomVoice 和无损差分还原全部训练参数 |
| `OpenMic09-DEBATE (2).zip` | 65,571,074 | 从头训练。脚本兼容原名 `OpenMic09-DEBATE.zip` |
| `OpenMic-Dylan-demo.zip` | 88,740,832 | `demo/` 下五场 WAV 和字幕，另含 216 条原始录音、处理后的句子及边界记录 |
| `OpenMic-Dylan-evidence.zip` | 75,387,823 | `R2/` 下原装与微调同稿对照，`R1/` 下转场对照，`FULL/` 下整场对照，`training/` 下两轮顺序和逐步损失 |

所有命令在仓库根目录执行。下载包保持原样。四个文件齐全时可执行 `python tools/dylan/prepare.py verify --share artifacts/dylan/downloads`。训练集保留原始作者和许可说明，仅限非商业使用。

## 生成新稿

推荐 Linux x86-64、Python 3.11、支持 BF16 和 CUDA 12.8 的 NVIDIA GPU。需要 curl。首次准备会下载官方模型和音频检查模型，建议预留至少 15 GB 磁盘。评测组的神经网络环境单独安装，以保留各自的 Torch 和 Transformers 版本。

```bash
python3.11 -m venv .venv-dylan
source .venv-dylan/bin/activate
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . -r tools/dylan/requirements-gpu.txt
python -m pip check
python tools/dylan/prepare.py all
```

`prepare.py` 按文件版本下载、核对哈希并输出 `artifacts/dylan/models/dylan/`。其中 `model.safetensors` 的 SHA-256 应为 `4326201a94701f974b269de704620718b3dffadb74b6ca17a27ec1f294d2a0c8`。它与原成片所加载的主权重逐字节一致。另有分词器、原装语音编解码器和配置，部署时保留完整目录及同级资源根目录下的 `checks/`。可用 `--root` 指定准备位置，并将 `OPENMIC_DYLAN_ROOT` 指向同一路径。加载或校验失败将明确报错。

按 [README](../README.md) 配置文本服务和 CFunSet。只需为文本智能体填写服务配置。下面的命令可替换为任意主题。

```bash
python -m openmic.humor_benchmark download
python -m openmic.humor_benchmark prepare --source artifacts/cfunset/CFunSet.json
python -m streamlit run src/openmic/streamlit_app.py
```

页面选择真实 AutoGen、输入主题，检查通过后点“生成 16 kHz WAV”。也可直接运行同一条生成链。

```bash
python -m openmic --backend autogen --content-mode cfunset --topic "我给打印机当助教" \
  --style roast --duration 4 --audience "大学生" --wav artifacts/live/printer.wav
```

已有新稿时，将 UTF-8 表演稿保存为 `artifacts/live/new.txt`。可用下面的片段测试，此入口接收人工核定的稿件，跳过智能体生成与质检。

```text
<SCRIPT>
[INTRO]我最近给打印机当助教。
[SETUP]它每天只问我一个问题：确认要继续吗？
[PAUSE=0.8]
[PUNCHLINE][EMOTION=self_deprecating]毕业三年了，唯一关心我前途的，是[EMPHASIS]打印机[/EMPHASIS]。
</SCRIPT>
```

```bash
python -m openmic.dylan --script artifacts/live/new.txt --plan
python -m openmic.dylan --script artifacts/live/new.txt --wav artifacts/live/new.wav
```

## 与其他模块的接口

| 边界 | 输入与输出 |
|---|---|
| AutoGen 和 CFunSet | 保持 `ProjectRequest` 和 `WorkflowResult` 不变。取最新 Writer 和 Coach，要求 approved、无 validation_issues、单份 SCRIPT，忽略标记与标点后字词顺序一致。Mock 的 Coach 只给建议，读取 Mock Writer 正文 |
| 表演控制 | `openmic.dylan.plan` 复用组内 `tts_stage_plan` 和 `tts_integrity_plan`，生成当前脚本的有序 jobs。角色、情绪、语速、重音区间和停顿来自原稿。未标情绪使用 neutral。显式 FILLER 保留，合成阶段不另添词 |
| 合成 | `openmic.dylan.synthesize(script, source_id=...)` 返回共享 `TTSResult`、逐句记录与 SRT 字符串。仅在合成时加载 GPU 依赖，缓存模型并串行执行。历史 `openmic tts` 实验入口独立保留 |
| 交付与核听 | 同名 WAV、SRT、JSON。WAV 为 16 kHz、单声道、PCM16。JSON 含模型与音频哈希、CFunSet 改编来源 ID、实际时长、候选转写、选用版本、停顿与字级时间轴。`review` 为待核听句号列表，`s00` 表示首句。词时间相对全片，重音包络时间相对裁边前的单句 |
| 页面 | 编辑会清除原音频，页面质检分只对应原稿。重新生成后显示当前版本。`--duration` 为写稿目标，实际音频秒数见 JSON |
| 评测 | 使用 [evaluation/final](../evaluation/final/README.md) 的 H、T、D 和分项定义。评测独立于合成，分数不参与线上选句 |

动态控制以中文为主。英文混排保留原文，重音按汉字对齐。每句需包含汉字。建议将重要数字写成希望演员读出的形式。时间不足以容纳首尾保护区时，优先保留语音并报告实际间隔。

## 在 CPU 上复核

可另建 Python 3.11 环境。`--plan` 和轻量接口测试只需主项目。下列完整检查需要相应下载包。

```bash
python -m pip install -e . -r tools/dylan/requirements.txt
python -m unittest discover -s tests -p test_dylan.py -v
python tools/dylan/analyze.py
python tools/dylan/analyze.py --share artifacts/dylan/downloads
python tools/dylan/replay.py --share artifacts/dylan/downloads
python tools/dylan/prepare.py checks
python tools/dylan/replay.py --share artifacts/dylan/downloads --recheck artifacts/dylan
```

`analyze.py` 用仓库小表复算误差线。加 `--share` 后还核对证据包中录音哈希、非零采样和时长。`replay.py` 用归档边界和候选句完成选句与拼装，在 `artifacts/dylan-replay/` 输出五场并与原文件比对。`--recheck` 额外从 FLAC 重新执行变速、对齐、重音、响度和双转写。重跑对齐会有帧级漂移，工具单独报告最大差值。新稿始终现场对齐。

五场文件在演示包的 `demo/`，文件名分别为《我的网购经历》《食堂选择困难》《期末赶作业》《健身那些事》《小组作业》。最后一篇 01:17.905–01:24.865 的“辛苦啦”被两路识别为“辛苦了”，建议现场使用前核听。模型生成速度可用 JSON 中 `seconds / generation_seconds` 在目标机器复测，首次调用包含加载开销。
