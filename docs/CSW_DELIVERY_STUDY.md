# 多口音与可控表演假设研究（CSW）

[实验套件说明](../experiments/csw_delivery_study/README.md) · [配对统计汇总表](../experiments/csw_delivery_study/results/summary_tables.md) · [微调版 Dylan 研究](DYLAN_RESEARCH.md)

**研究定位**　在 OpenMic 表达层中，[微调版 Dylan 研究](DYLAN_RESEARCH.md) 深入验证了单一北京男声的断句微调与整场生成；本研究与之互补，不改动主生产合成路径，而在官方开源 `Qwen3-TTS-12Hz-1.7B-CustomVoice` 上系统检验 **口音、通用表演指令与停顿、第一人称视角、双关前置铺垫** 对声学韵律、可懂度与多模态代理笑感的影响（共 50 条文稿 × 3 解码种子 = **390 条** 16 kHz 单声道 WAV）。

## 实验设计与评估方法

- **TTS 合成条件**：`Qwen3-TTS-12Hz-1.7B-CustomVoice`，3 个固定随机种子（`101`, `202`, `303`），16 kHz PCM16，分句确定性插零停顿（`neutral` 0.2 s vs `standup` 0.8 s），统一响度至 `-21.5 LUFS`、真峰值 `-1.75 dBTP`。
- **客观声学与可懂度指标**：$F_0$ 半音标准差与四分位距（semitones）、RMS 动态范围、语速（字/秒）、实测停顿时长；双 CPU ASR（`sherpa-onnx` SenseVoice + Paraformer）平均字符错误率（CER），以及基于 `pypinyin` TONE3 带调拼音匹配的谐音关键词召回率（见 [`evaluate_objective.py`](../experiments/csw_delivery_study/evaluate_objective.py)）。
- **盲测多模态代理评测（Logit-Expected G-Eval）**：打乱所有样本播放顺序并隐藏说话人/条件标签，先对去标记纯文本评 `T`（50 条），再对音频（390 条）评 `H`（片段笑感）、`D`（讲法贡献）、`clarity`（清晰度）、`pause_fit`（停顿自然度）与 `accent_naturalness`（口音自然度）。针对 `Qwen2.5-Omni-7B` 贪心生成整数 JSON 时易出现的打分坍缩，采用离散分档 `{1,2,3,4,5}` 首 token 概率期望 $\mathbb{E}[s]=\sum_{k=1}^5 k\cdot P(k)$ 获取连续可微的 1–5 分布读数（见 [`evaluate_proxy.py`](../experiments/csw_delivery_study/evaluate_proxy.py)）。
- **统计推断**：先在每条文稿（`item_id`）内对 3 个种子取均值，再跨题材执行 **10,000 次配对 Bootstrap（`seed=121911`）** 计算 95% 置信区间与双侧精确符号翻转 $p$ 值。

| 研究 | 题材规模 | 样本量 | 对照条件 | 核心研究问题 |
|---|---:|---:|---|---|
| **Study 1** | 12 题（6 生活吐槽 + 6 谐音梗） | 216 | 3 说话人（`Uncle_Fu` / `Dylan` / `Eric`）× 2 讲法（`neutral` / `standup`） | **H1** 口音自然度与谐音可懂度权衡；**H2** 通用表演控制增益 |
| **Study 2** | 8 对（16 篇） | 48 | 固定 `Dylan_standup`：`first_person` vs `third_person` | **H3a** 个人经历第一人称代入效应（纯文本 `T` vs 音频 `H/D`） |
| **Study 3** | 6 对（12 篇） | 36 | 固定 `Dylan_standup`：`primed` vs `unprimed` | **H3b** 谐音/双义前置铺垫效应 |
| **Study 4** | 10 段（OpenMic 五主题真实原句） | 90 | `Uncle_Fu_standup` / `Dylan_standup` / `Eric_standup` | **H4** 在 `examples/jyb_run_02` 真实生成稿上复验口音—可懂度前沿 |

---

## 核心定量结果

### 1. Study 1 & Study 4：口音自然度 vs 可懂度与韵律表现前沿

在受控短段（Study 1, $N=6$ 吐槽 / $N=6$ 谐音）与 `examples/jyb_run_02` 五主题真实生成原句（Study 4, $N=10$）上，三种预设说话人呈现出高度一致的 **Pareto 权衡**：

| 实验与分组 | 说话人（`standup`） | 代理笑感 `H` | 讲法贡献 `D` | 口音自然度 ↑ | 双 ASR CER ↓ | $F_0$ 标准差（st）↑ |
|---|---|---:|---:|---:|---:|---:|
| **Study 1 · 生活吐槽**（$N=6$） | `Uncle_Fu`（普通话） | 3.796 | 4.004 | 3.399 | 2.4% | 6.110 |
| | `Dylan`（北京话） | 3.800 | 3.993 | 3.570 | **0.7%** | **6.646** |
| | `Eric`（四川话） | 3.788 | 4.041 | **3.726** | 4.0% | 4.878 |
| **Study 1 · 谐音梗**（$N=6$） | `Uncle_Fu`（普通话） | 3.760 | 3.978 | 3.594 | 2.8% | 6.134 |
| | `Dylan`（北京话） | 3.718 | 3.976 | 3.651 | **1.5%** | **6.887** |
| | `Eric`（四川话） | 3.794 | 4.024 | **3.774** | 4.2% | 4.782 |
| **Study 4 · 真实 OpenMic 原句**（$N=10$） | `Uncle_Fu`（普通话） | 3.713 | 3.940 | 3.512 | **0.8%** | 5.846 |
| | `Dylan`（北京话） | 3.727 | 3.932 | 3.561 | 0.9% | **6.598** |
| | `Eric`（四川话） | 3.757 | **3.993** | **3.696** | 2.6% | 4.828 |

- **口音自然度与助笑表现**：四川话 `Eric` 在 Study 1 吐槽/谐音以及 Study 4 真实原句上的口音自然度均显著最高（相对 `Uncle_Fu` 分别 `+0.327 [+0.252, +0.417], p=0.0312`、`+0.181 [+0.134, +0.229], p=0.0312` 和 `+0.184 [+0.126, +0.243], p=0.0020`），且在 Study 4 的助笑分 `D` 显著高于 `Dylan`（`+0.061 [+0.031, +0.088], p=0.0059`）。
- **可懂度与音高动态代价**：`Eric` 的双 ASR CER 稳定约为 `Dylan` 的 3–5 倍（Study 1 吐槽 `4.0% vs 0.7%, p=0.0312`；Study 1 谐音 `4.2% vs 1.5%, p=0.0312`；Study 4 `2.6% vs 0.9%, p=0.0020`），谐音梗带调拼音关键词召回率由 `Uncle_Fu`/`Dylan` 的 **100.0%** 降至 **91.7%**，同时 $F_0$ 半音标准差最小（`4.78–4.88 st`）。`Dylan` 则同时保持了最低档 CER（`0.7%–1.5%`）与最宽的 $F_0$ 表现范围（`6.60–6.89 st`，Study 4 相对 `Uncle_Fu` `+0.752 st, p=0.0039`）。

![Study 1 Accent x Content](../experiments/csw_delivery_study/results/figures/fig1_accent_x_content.png)

![Study 4 Real OpenMic Generalization](../experiments/csw_delivery_study/results/figures/fig4_openmic_real_scripts.png)

---

### 2. Study 1（H2）：通用表演指令与停顿的声学有效性 vs 代理笑感上限

将表演控制从 `neutral`（平稳语速 + 0.2 s 句间停顿）切换至 `standup`（舞台指令 + 0.8 s 包袱停顿）后（跨 12 题配对）：

- **声学执行忠实度高**：三个说话人的实测停顿均显著增加（`Uncle_Fu +0.205 s, p=0.0005`；`Dylan +0.325 s, p=0.0005`；`Eric +0.173 s, p=0.0034`），整体语速均显著放慢（`-0.244` 至 `-0.280` 字/秒，$p \le 0.0054$），`Dylan` 的 $F_0$ 标准差进一步扩大（`+0.163 [+0.036, +0.278] st, p=0.0342`）。
- **通用非词位控制难以单独抬升代理笑感 `H`**：三组在多模态代理笑感上均保持平台期（$\Delta H \in [-0.022, -0.003], p > 0.21$）。这与 [微调版 Dylan 研究](DYLAN_RESEARCH.md)（仅改变句间静音或通用慢速不足以抬升幽默分 `H`，仍需围绕包袱词位做精细断句定位与文本结构配合）相互印证。

![Study 1 Delivery Ablation](../experiments/csw_delivery_study/results/figures/fig2_delivery_ablation.png)

---

### 3. Study 2 & Study 3：认知结构因素（第一人称代入与双义铺垫）

- **H3a（Study 2：第一人称亲历 vs 第三人称旁观，$N=8$ 对，固定 `Dylan_standup`）**：在去标记纯文本评测中，`first_person` 与 `third_person` 的文本笑感 `T` 几乎无差异（`3.839 vs 3.843`, $\Delta = -0.005\ [-0.083, +0.067], p=0.8906$）；但在实际语音演绎后，第一人称音频在代理笑感 `H` 上表现出 **正向提升趋势**（`3.820 → 3.897`, $\Delta = +0.076\ [+0.012, +0.136], p=0.0703$），提示亲历感主要通过口语演绎而非纯文字字面体现。
- **H3b（Study 3：双关显式前置铺垫 vs 中性引入，$N=6$ 对，固定 `Dylan_standup`）**：在所有单因素干预中效应最强且在文本与语音层面完全一致——前置铺垫使纯文本 `T` 提高 **+0.281 [+0.135, +0.438]**（$p=0.0312$），音频笑感 `H` 提高 **+0.273 [+0.056, +0.624]**（$p=0.0312$），助笑分 `D` 上升 `+0.149 [+0.002, +0.383]`（$p=0.1562$）。认知预期被提前建立是包袱成立的决定性前提，语音演绎能够保持并传达文本层建立的预期反转。

![Study 2 & Study 3 Framing and Priming](../experiments/csw_delivery_study/results/figures/fig3_framing_and_priming.png)

---

## 局限性与边界说明

1. **说话人与口音耦合**：`Uncle_Fu`、`Dylan`、`Eric` 为 `Qwen3-TTS-12Hz-1.7B-CustomVoice` 中的不同预设说话人音色与方言组合，尚不能把口音效果与音色特质完全解耦；要严格分离二者，需采集同一演员切换口音的配对授权语料（见 [给 CSW 的后续研究建议](DYLAN_CSW.md)）。
2. **多模态代理分不等同于真人 MOS**：`Qwen2.5-Omni-7B` Logit-Expected G-Eval 克服了离散输出坍缩并能灵敏反映可懂度、自然度与局部差异，但无法替代独立听众的大样本真人幽默盲评。
3. **小样本配对检验效力**：Study 1–4 每组题材数在 $N=6$ 至 $N=10$ 之间，精准符号翻转最小单次双侧可达 $p=0.0312$（$N=6$）或 $0.0078$（$N=8$），本研究用于定位表达层变量的作用边界与效应排序，而非宣称大样本定论。

---

## 复现方式

所有原始脚本、配对文稿、390 条明细表与图表已完整收录于 [`experiments/csw_delivery_study/`](../experiments/csw_delivery_study/README.md)。在本地无需 GPU 即可重算统计表与图表并校验数据一致性：

```bash
python3 experiments/csw_delivery_study/synthesize.py --dry-run --out /tmp/csw_dry
python3 experiments/csw_delivery_study/analyze_and_plot.py \
  --objective experiments/csw_delivery_study/results/objective_metrics_all.csv \
  --proxy experiments/csw_delivery_study/results/proxy_scores_all.jsonl \
  --out /tmp/csw_recompute
PYTHONPATH=src python -m unittest discover -s tests -p test_csw_delivery_study.py -v
```
