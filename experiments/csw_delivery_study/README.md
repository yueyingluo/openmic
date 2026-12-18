# CSW Controllable Delivery & Cognitive Hypothesis Study

本实验套件聚焦 **OpenMic 表达层（TTS Delivery）与幽默认知机制的受控消融研究**，在开源 `Qwen3-TTS-12Hz-1.7B-CustomVoice`（多口音预设说话人 + 自然语言表演指令 `instruct`）与确定性分句静音拼接（16 kHz PCM16，`-21.5 LUFS`，`-1.75 dBTP`）下，跨 **多题材 × 多解码种子（3 seeds: `101`, `202`, `303`）** 对 **50 条文本、共 390 条音频** 开展定量评测。

本实验独立于主生产管线的微调版单说话人 `Dylan`（见 [`docs/DYLAN_RESEARCH.md`](../../docs/DYLAN_RESEARCH.md)），用于在受控对照条件下回答：**口音、喜剧表演指令/停顿、第一人称代入与双关前置铺垫如何分别影响声学韵律、可懂度与代理幽默评分**。

---

## 一、四大研究假设（Hypotheses）与实验矩阵（共 390 条音频）

| 实验 | 对应假设 | 题材数量 | 控制变量与对照臂（Arms） | 样本总量（×3 seeds） | 核心观测指标 |
| --- | --- | ---: | --- | ---: | --- |
| **Study 1**<br>口音 × 内容类型交互 | **H1 (Accent × Content & Intelligibility Trade-off)**：区域口音（北京话 `Dylan` / 四川话 `Eric`）在生活吐槽（`personal_roast`）中提升口音自然度，但在声韵敏感的谐音梗（`phonetic_pun`）中，若口音导致可懂度/谐音词辨识下降，收益会受限。<br>**H2 (Delivery Control Gain)**：相较中性朗读（`neutral`, 0.2s），表演指令 + 0.8s 包袱停顿（`standup`）稳定拉大实测停顿并调整语速与音高动态。 | 12 题<br>（6 吐槽 + 6 谐音） | 3 说话人（`Uncle_Fu` 普通话 / `Dylan` 北京话 / `Eric` 四川话）× 2 讲法（`neutral` / `standup`） | **216 条** | 客观双 ASR CER、谐音词字面/带调拼音召回率、$F_0$ 半音标准差、实测停顿、代理 `H / D / clarity / accent_naturalness` |
| **Study 2**<br>个人经历第一人称视角 | **H3a (Personal Story Framing)**：固定相同的核心事件与结尾包袱，第一人称亲历（`first_person`）比第三人称旁观（`third_person`）在语音演绎后呈现更高代入感与笑感倾向。 | 8 对<br>（16 篇） | 固定 `Dylan` + `standup`：`first_person` vs `third_person` | **48 条** | 分别对比纯文本 `T` 与盲听音频 `H / D`（区分写法差异 vs 讲法放大） |
| **Study 3**<br>谐音/双义前置铺垫 | **H3b (Pun Dual-Reading Priming)**：固定相同的双关包袱句与关键字，`primed`（前文显式铺垫字面第一义）相比 `unprimed`（中性引入）显著提升包袱反转与幽默度。 | 6 对<br>（12 篇） | 固定 `Dylan` + `standup`：`primed` vs `unprimed` | **36 条** | 纯文本 `T`、盲听音频 `H / D`、谐音关键词 ASR 召回率 |
| **Study 4**<br>真实 OpenMic 五主题外推 | **H4 (Real-Script Generalization)**：在主系统真实生成的 5 个主题（网购、食堂、DDL、健身、小组作业）原句中复验 Study 1 的口音—可懂度前沿。 | 10 段<br>（每主题 2 段原句） | `Uncle_Fu_standup` / `Dylan_standup` / `Eric_standup` | **90 条** | 客观 ASR CER、$F_0$ 标准差、语速、代理 `H / D / clarity / accent_naturalness` |

> **统计口径**：先在每个 `item_id` 内跨 3 个解码种子求均值，再跨题材做 **10,000 次配对 Bootstrap（`seed=121911`）** 报告 **95% 置信区间（Error Bar）** 与 **精确符号翻转 $p$ 值**。

---

## 二、目录结构

- `stimuli.json`：Studies 1–4 共 50 条完整配对文稿、表演指令与谐音关键词表。
- `build_study4_stimuli.py`：从 `examples/jyb_run_02/`（`shopping`、`canteen`、`deadline`、`fitness`、`groupwork`）逐字提取 10 段真实 OpenMic setup–punchline 片段并写入 `stimuli.json`。
- `synthesize.py`：使用 `Qwen3-TTS-12Hz-1.7B-CustomVoice` 批量多 seed 合成，完成 16 kHz 重采样、精确静音插零与 `-21.5 LUFS` 响度统一（支持 `--dry-run`、分片 `--shard-index/--num-shards` 与断点续跑）。
- `evaluate_objective.py`：计算客观声学韵律（$F_0$ 中位数/半音标准差/四分位距、RMS 动态范围、语速、实测停顿）以及 CPU 双 ASR（SenseVoice + Paraformer）CER 与 `pypinyin` TONE3 谐音关键词召回率。
- `evaluate_proxy.py`：匿名打乱播放顺序的多模态代理听评（`T / H / D / clarity / pause_fit / accent_naturalness` 1–5 分制）。`local_omni` 后端采用 `Qwen2.5-Omni-7B` 的 **Logit-Expected G-Eval**（$\mathbb{E}[s]=\sum_{k=1}^5 k\cdot P(k)$），避免 7B 模型贪心生成整数时的分布坍缩。
- `analyze_and_plot.py`：配对统计与 10,000 次 Bootstrap 置信区间计算，生成 `summary_tables.md`、`summary.json` 及带 Error Bar 的论文图表（`fig1`–`fig4`）。
- `render_demo_video.py`：将代表性消融音频的实时波形、声学读数与双行对比字幕合成为音视频对照片段（需本机 `imageio_ffmpeg` 与 CJK 字体，输出 `.mp4` 不纳入 Git）。
- `results/`：已落盘的可复现全量汇总产物（含 `manifest_all.jsonl`、`objective_metrics_all.csv`、`proxy_scores_all.jsonl`、`summary.json`、`summary_tables.md` 及 `figures/fig1–fig4.{png,pdf}`；原始 `.wav` 不入库）。

---

## 三、复现流程

### 1. 本地 Dry-Run 与统计复算（无需 GPU / 模型）

```bash
# 验证合成计划与盲评随机打乱逻辑
python3 experiments/csw_delivery_study/synthesize.py --dry-run --out /tmp/csw_dry
python3 experiments/csw_delivery_study/evaluate_proxy.py --manifest /tmp/csw_dry/dry_run_plan.jsonl --dry-run

# 从已提交的 390 条全量明细直接重算统计表与 4 张图表
python3 experiments/csw_delivery_study/analyze_and_plot.py \
  --objective experiments/csw_delivery_study/results/objective_metrics_all.csv \
  --proxy experiments/csw_delivery_study/results/proxy_scores_all.jsonl \
  --out /tmp/csw_recompute
```

### 2. GPU 环境完整重跑（Studies 1–4，390 条音频）

```bash
# 1) 激活包含 qwen-tts==0.1.1、torch>=2.8、sherpa-onnx、pyloudnorm、pypinyin 的 Python 3.11 环境
# 2) 批量多 seed 合成 390 条 -21.5 LUFS 音频（支持断点续跑）
python experiments/csw_delivery_study/synthesize.py \
  --model-dir <MODEL_DIR>/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --out <OUT_DIR>

# 3) 计算客观声学韵律 + 双 ASR CER 与谐音关键词召回
python experiments/csw_delivery_study/evaluate_objective.py \
  --manifest <OUT_DIR>/manifest.jsonl \
  --checks-dir <CHECKS_DIR>

# 4) 匿名盲评代理打分（本地 Qwen2.5-Omni-7B Logit-Expected G-Eval 或 DashScope API）
python experiments/csw_delivery_study/evaluate_proxy.py \
  --manifest <OUT_DIR>/manifest.jsonl \
  --backend local_omni \
  --model <MODEL_DIR>/Qwen2.5-Omni-7B

# 5) 统计 95% Bootstrap CI、精确符号翻转 p 值并绘制 fig1–fig4
python experiments/csw_delivery_study/analyze_and_plot.py \
  --objective <OUT_DIR>/objective_metrics.csv \
  --proxy <OUT_DIR>/proxy_scores.jsonl \
  --out <OUT_DIR>/analysis
```
