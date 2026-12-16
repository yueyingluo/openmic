# OpenMic

OpenMic 是一个基于 AutoGen 0.2 的多智能体中文脱口秀生成系统。用户输入生活主题、表演风格、目标时长和受众后，五个 Agent 协作生成脚本、完成质量检查，并通过 CosyVoice2 输出可播放的 16 kHz WAV 音频。

课程要求：[OpenMic 项目页](https://yzhu.io/courses/core/projects/openmic/)

## 功能

- 5 个核心 Agent：ComedyDirector、AudienceAnalyzer、JokeWriter、PerformanceCoach、QualityController；
- AutoGen 0.2 `ConversableAgent`、`GroupChat` 和 `GroupChatManager` 协作流程；
- 质量不达标时返回 JokeWriter，最多重写 2 次；
- Streamlit 页面展示实时协作过程、脚本、评分和返工次数；
- 清理模型回复中的说明性前后缀，只将可表演脚本送入 TTS；
- CosyVoice2 语音合成，支持 8 种音色、语速调节、播放和 WAV 下载；
- Mock 后端和自动化测试，无 API Key 也能验证系统流程。

## 系统流程

```text
用户输入
   ↓
ComedyDirector ── 创作策略与叙事主线
   ↓
AudienceAnalyzer ── 受众偏好与风险提示
   ↓
JokeWriter ── setup、punchline 与 callback
   ↓
PerformanceCoach ── 停顿、重音、语速与情绪标记
   ↓
QualityController
   ├── APPROVED → 脚本清理 → CosyVoice2 → WAV
   └── REVISION_REQUIRED → JokeWriter（最多 2 次）
```

`UserRequest` 是不调用模型的输入代理，不计入五个核心 Agent。

## 环境要求

- Python 3.9+
- `autogen-agentchat==0.2.40`
- 一个 OpenAI-compatible LLM endpoint
- 如需语音：支持 `/audio/speech` 的 TTS endpoint

不要混用 AutoGen 0.4 示例，也不要另外安装旧教程中的 `pyautogen`。

## 安装

```bash
git clone https://github.com/yueyingluo/openmic.git
cd openmic
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cp .env.example .env
```

在 `.env` 中填写真实配置。密钥不会显示在页面中，`.env` 也不会提交到 Git。

```dotenv
# LLM：OpenAI-compatible endpoint
OPENMIC_API_KEY=your-key
OPENMIC_BASE_URL=https://your-llm-endpoint.example/v1
OPENMIC_MODEL=your-model

# 如果 TTS 与 LLM 使用不同 endpoint，再单独填写下面两项
TTS_API_KEY=your-tts-key
TTS_BASE_URL=https://api.siliconflow.cn/v1
TTS_MODEL=FunAudioLLM/CosyVoice2-0.5B
TTS_VOICE=FunAudioLLM/CosyVoice2-0.5B:alex
TTS_FORMAT=wav
TTS_SAMPLE_RATE=16000
```

也可以使用 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`。若未设置 `TTS_API_KEY` 和 `TTS_BASE_URL`，TTS 会复用 LLM 的 Key 和 endpoint。

## 启动页面

```bash
source .venv/bin/activate
streamlit run src/openmic/streamlit_app.py
```

浏览器打开 `http://127.0.0.1:8501`。页面可以选择：

- **真实 AutoGen**：调用 `.env` 中配置的 LLM；
- **Mock**：不调用外部模型，适合开发和演示流程。

生成脚本后，可以检查 Agent 协作轨迹、编辑送入 TTS 的文本、选择音色和语速，再生成并下载 WAV。

## 命令行运行

Mock 模式：

```bash
openmic \
  --backend mock \
  --topic "我的网购经历" \
  --style roast \
  --duration 3 \
  --audience "大学生"
```

真实 AutoGen 模式：

```bash
openmic \
  --backend autogen \
  --topic "我的网购经历" \
  --style roast \
  --duration 3 \
  --audience "大学生"
```

准备好 `.env` 和 CFunSet 索引后，也可以只给主题；默认使用真实 AutoGen 和 CFunSet 检索增强。提供亲历场景时，`--context` 会作为各 Agent 必须遵守的事实：

```bash
openmic --topic "宿舍借充电器" \
  --context "手机剩2%，室友桌上的充电器其实是我昨天借给他的；关系正常，不涉及偷窃。"
```

命令行默认显示最终脚本和质检状态；加 `--verbose` 可查看五个 Agent 的完整轨迹。质量闭环与更严格的独立审稿见 [CFUNSET_CONTENT.md](docs/CFUNSET_CONTENT.md)。模型批准并不等于真人觉得好笑。语音合成目前从 Streamlit 页面触发。

`--duration` 可选 1–5 分钟，是时长上限参考；短情境可用 `--duration 1`，不要求填满。

## 测试

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

测试覆盖：

- 五 Agent Mock 工作流与返工上限；
- QualityController 分数解析；
- Streamlit 主要交互；
- TTS 请求参数、文本清理与 WAV Header 修复。

每次推送到 `main` 或创建 Pull Request 时，GitHub Actions 会在 Python 3.9 环境运行同一组测试，并检查 AutoGen 版本为 `0.2.40`。

## 项目结构

```text
src/openmic/
├── agents.py          # Agent 角色定义
├── autogen_v02.py     # AutoGen 0.2 工作流
├── engines/           # Mock 执行后端
├── models.py          # 输入、消息与结果模型
├── streamlit_app.py   # Streamlit 页面
├── tts.py             # CosyVoice2 TTS 适配与文本清理
└── workflow.py        # Mock 工作流与路由

tests/                 # 单元测试与 Streamlit AppTest
docs/                  # PRD、会议议程与 Smoke Test 记录
```

## 下一阶段

文本生成的数据管线、参考检索与质量闭环已实现；后续重点是新题材真人盲评、长稿持续笑感和自然多层回调验证。具体范围、验收指标和五人分工见 [PRD](docs/PRD.md)。

## CFunSet 中文幽默生成

文本生成模块提供主题扩展、setup-punchline 与自然回调、CFunSet 检索增强和五主题盲评对照。组数由故事决定，回调可选。完整的数据来源、方法和评测协议见 [CFUNSET_CONTENT.md](docs/CFUNSET_CONTENT.md)。

```bash
python -m openmic.humor_benchmark download
python -m openmic.humor_benchmark prepare --source artifacts/cfunset/CFunSet.json
openmic --backend autogen --content-mode cfunset --cfunset-index artifacts/cfunset/index.jsonl --topic "我的网购经历"
python -m openmic.humor_benchmark compare --index artifacts/cfunset/index.jsonl
```

`download` 支持续传并校验官方 SHA256。`baseline` 与 `cfunset` 使用同一生成协议；后者先从 CFunSet 训练划分检索候选，再调用一次模型筛选最多两条结构参考，所选 ID 保存在轨迹中。原始数据、派生索引、模型轨迹和密钥均位于 Git 忽略路径或 `.env` 中。

**期末评估**　[研究结果和复现](evaluation/final/README.md) · [八页英文报告](evaluation/final/OpenMic-Evaluation.pdf) · [双语讲稿](evaluation/final/talk.md)。本轮比较同题结尾与停顿修改，听评经一名组员复听认可，未另行采集独立盲评分数。

评估工具见 [evaluation](evaluation/README.md)。[V3 报告](evaluation/V3_REPORT.md)与[复现步骤](evaluation/V3_REPRODUCE.md)提供五档/连续文本接口、真实波形表达与可懂度评估、覆盖和失败状态。文本冻结确认准确率为 187/407 = 45.95%，50% 目标未达到；完整作品的真人幽默盲评仍待完成。公开短句表达/可懂度标签及实验性整段分数不能替代项目真人验证。

## 文档

当前任务要求、近例改编参数和未达标项见 [任务二优化与验收边界](docs/TASK2_OPTIMIZATION.md)。近例改编可保留 CFunSet 原梗并明确署源；质量闭环按成稿的绝对幽默度与语境筛选，可选择最小适配，再有次数上限地修订或改写新故事。与原例的分差仅为可选诊断，不要求改编胜过原例；真实笑感仍需人评。

新增本地研究模块：[中文笑话数据集训练与正例学习](docs/HUMOR_LEARNING.md)。已在3,365条人工标注笑话上拟合幽默等级／手法输出层，并提供可选的正例记忆实验；目前预测相关性较弱，没有据此宣称生成质量提升，也未微调 DeepSeek。常规 CFunSet 流程默认不启用这项实验。

- [文本生成版本说明与复现](docs/TASK2_RELEASE.md)
- [文本生成英文讲稿与计时（2.5分钟）](presentation/README.md#english-speaking-notes)
- [中期汇报（英文 HTML）](presentation/midterm.html) · [编辑与分工说明](presentation/README.md)
- [产品需求文档](docs/PRD.md)
- [第一次项目分工会](docs/MEETING_01.md)
- [真实模型 Smoke Test](docs/SMOKE_TEST.md)
- [基础 TTS 管线](docs/TTS_PIPELINE.md)
- [协作规范](CONTRIBUTING.md)

## TTS 表演控制（JYB，02 版）

精确停顿、情绪/重音/语速提示、四条件对照、ASR 辅助核查与人工盲评均整合在现有 `src/openmic/tts_*.py` 模块中。共享入口增加 `tts` 子命令，原生成命令和 csw 的基础 TTS 接口保留。

扩展功能使用 **Python 3.11** 与下列依赖组合。在仓库根目录运行：

```bash
python -m pip install -e . -r requirements-jyb.txt
python -m unittest discover -s tests -v
python -m openmic tts plan --script examples/jyb_demo.txt --out artifacts/jyb/plan.json
python -m openmic tts synth --script examples/jyb_demo.txt --backend tone --conditions baseline timing emotion performance --out artifacts/jyb/offline/shopping
python -m streamlit run src/openmic/tts_app.py
```

`tone` 是无需 Key 的测试音，不能作为真实语音成绩。真实调用在本机 `.env` 配置密钥，生成音频和缓存不提交。

- [Windows / Linux 完整运行说明](docs/JYB_USAGE.md)
- [相对 csw 的贡献及整合方式](docs/JYB_CONTRIBUTION.md)
- [02 版历史实测与局限](docs/JYB_RUN_02_RESULTS.md)
- [02 版最终五主题稿件](examples/jyb_run_02/README.md)

本次整理采用 `jyb_run_20261026_02` 的逻辑，尚未解决分段及情绪提示可能导致的音色漂移，不含后续音色稳定方案，也没有真人 MOS 提升结论。

## TTS 后续累计更新（JYB）

上节记录首次 02 版贡献。本次在其上增加与团队 CFunSet 文稿的交接、固定请求音色的舞台计划，以及逐句内容/端点检查后保留完整原始 PCM 的拼接层。新入口为 `openmic tts stage` 和 `openmic tts integrity`；旧四条件入口继续保留，不自动切换算法。

```bash
python -m pip install -e '.[evaluation]' -r requirements-jyb-delivery.txt
python -m unittest discover -s tests -v
python -m openmic tts stage plan --script examples/jyb_demo.txt --manual-script --out artifacts/jyb/stage/plan.json
python -m openmic tts integrity plan --script examples/jyb_demo.txt --manual-script --stage-plan artifacts/jyb/stage/plan.json --out artifacts/jyb/integrity/plan.json
```

- [两阶段贡献和实现说明](docs/JYB_DELIVERY_UPDATE.md)
- [Windows / Linux 安装与运行](docs/JYB_DELIVERY_USAGE.md)
- [结果、来源与未完成项](docs/JYB_DELIVERY_RESULTS.md)
- [同稿三版本试听](docs/jyb_audio_compare.html)（音频本机另存，不提交）
- [中期共享 slides](presentation/midterm.html)（JYB 第8页，当前仅一页）· [英文稿](docs/JYB_MIDTERM_SCRIPT_EN.md) · [中文稿](docs/JYB_MIDTERM_SCRIPT_ZH.md)

历史完整性轮接受 123/124 句，其中 119 自动、2 正字法审定、2 实际核听；三主题整稿可用，网购仍缺两个“啊”的一句未放行。未训练 TTS/latent，未完成 MOS 听评，也不声称全部课程验收已达标。
