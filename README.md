# OpenMic

OpenMic 用 AutoGen 0.2 协作生成中文脱口秀。输入主题、风格、时长和受众，五个 Agent 完成创作、表演标注和质检，再由微调版 Qwen3-TTS Dylan 将本次文稿合成为 16 kHz 单声道 WAV。

课程要求：[OpenMic 项目页](https://yzhu.io/courses/core/projects/openmic/)

## 功能

- 5 个核心 Agent：ComedyDirector、AudienceAnalyzer、JokeWriter、PerformanceCoach、QualityController；
- AutoGen 0.2 `ConversableAgent`、`GroupChat` 和 `GroupChatManager` 协作流程；
- 质量不达标时返回 JokeWriter，最多重写 2 次；
- Streamlit 页面展示实时协作过程、脚本、评分和返工次数；
- 清理模型回复中的说明性前后缀，只将可表演脚本送入 TTS；
- 微调版 Dylan 读取表演标记，逐句合成和核对，支持播放及下载 WAV、SRT 和逐句记录。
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
   ├── APPROVED → 核对台词 → 微调版 Dylan → 逐句检查与拼接 → WAV / SRT / JSON
   └── REVISION_REQUIRED → JokeWriter（最多 2 次）
```

`UserRequest` 是不调用模型的输入代理，不计入五个核心 Agent。

## 环境要求

- Python 3.9+
- `autogen-agentchat==0.2.40`
- 一个 OpenAI-compatible LLM endpoint
- 实时语音使用支持 BF16 的 CUDA GPU。先按 [Dylan 安装与模型下载](docs/DYLAN.md) 准备本地权重。仅生成文本、复核统计或回放成片可用 CPU。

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

# 可选的语音资源根目录
OPENMIC_DYLAN_ROOT=artifacts/dylan
```

文本服务也支持 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`。Dylan 由本地模型推理。

## 启动页面

```bash
source .venv/bin/activate
streamlit run src/openmic/streamlit_app.py
```

浏览器打开 `http://127.0.0.1:8501`。页面可以选择：

- **真实 AutoGen**：调用 `.env` 中配置的 LLM；
- **Mock**：不调用外部模型，适合开发和演示流程。

真实模式默认使用 CFunSet。请先按[下文](#cfunset-中文幽默生成)准备索引。质检通过后检查本轮表演稿，点击“生成 16 kHz WAV”。台词可编辑，页面中的质检分对应原稿。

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

命令行默认显示最终脚本和质检状态；加 `--verbose` 可查看五个 Agent 的完整轨迹。质量闭环与更严格的独立审稿见 [CFUNSET_CONTENT.md](docs/CFUNSET_CONTENT.md)。模型批准并不等于真人觉得好笑。

生成同一轮的语音、字幕和时间轴时，在任意主题的命令上增加 `--wav`。

```bash
python -m openmic --backend autogen --content-mode cfunset --topic "第一次学倒车" --wav artifacts/live/show.wav
```

`--duration` 可选 1–5 分钟，是时长上限参考；短情境可用 `--duration 1`，不要求填满。

## 测试

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

测试覆盖：

- 五 Agent Mock 工作流与返工上限；
- QualityController 分数解析；
- Streamlit 主要交互；
- Dylan 动态新稿接入和质检、表演标记、历史 TTS 兼容性。

每次推送到 `main` 或创建 Pull Request 时，GitHub Actions 会在 Python 3.9 环境运行同一组测试，并检查 AutoGen 版本为 `0.2.40`。

## 项目结构

```text
src/openmic/
├── agents.py          # Agent 角色定义
├── autogen_v02.py     # AutoGen 0.2 工作流
├── engines/           # Mock 执行后端
├── models.py          # 输入、消息与结果模型
├── streamlit_app.py   # Streamlit 页面
├── dylan.py           # 表演计划、工作流交接、命令行
├── dylan_audio.py     # Dylan 生成、双对齐、识别、混音
├── tts.py             # 共享音频返回结构及历史 TTS 适配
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
- [Dylan 贡献与使用](docs/DYLAN.md) · [微调与评测](docs/DYLAN_RESEARCH.md) · [给 CSW 的后续研究建议](docs/DYLAN_CSW.md)
- [多口音与可控表演假设研究（CSW）](docs/CSW_DELIVERY_STUDY.md) · [实验脚本与结果](experiments/csw_delivery_study/README.md)
- [协作规范](CONTRIBUTING.md)

## 历史音频实验

下列路径保留早期实验和中期展示。正式演示统一使用上文的主页面或 `--wav`。两者都只加载微调版 Dylan，加载失败时报告错误。旧实验的独立命令仍可复查。

- [早期 TTS 管线](docs/TTS_PIPELINE.md)
- [02 版结果](docs/JYB_RUN_02_RESULTS.md)
- [逐句完整性实验](docs/JYB_DELIVERY_RESULTS.md)
