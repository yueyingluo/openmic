# OpenMic 评估部分讲稿

建议排在文本和声音两位同学之后。如果留给评估约两分半，主讲第 1–6 页，第 7、8 页供追问。若想突出研究实验，可压缩第 3、5 页，不播放长音频，直接讲第 8 页的例外。第五页可只放改动前后两段的前八秒，再按 Esc 停止。若时间允许，播放完整片段。额外的 A、B、C 留给提问环节。

## 1　请老师猜这步棋是谁下的

**English**

Our writers and voice team both face a question. Which word should carry the joke? Take this line from our system. My nephew says, “Uncle, you go first.” I make my move. He asks for a takeback. I say no.

*Pause. Reveal the reply.*

“Then I’ll take yours back.” Suddenly, “you go first” matters. He hasn’t played a move yet. We looked for endings that make us rethink an earlier detail.

**中文提示**

先别揭开最后一句。让大家在心里猜一下，孩子想悔的是谁的棋。说到“你的”时，听众才意识到“叔叔你先走”这句有什么用。这里的原稿是 27V，数据表里两轮都是 4 分。我们的工作是把这种可以回指到前文的关系找出来。

## 2　用公开的人工评价检验判断

**English**

We sampled 320 endings for 80 Chinese joke setups. A model marked whether an ending gave an earlier detail a new meaning or consequence. We then checked the published human ratings. Within comparable setups, marked endings were about 33 percentage points more likely to match or beat the human original. The pattern held in a second batch, although some jokes worked better without it.

**中文提示**

先判定能不能说清“前面的哪个细节，现在换成了什么意思”，再看原论文的人评分。左边两个百分比按结尾计，右边 32.6 个百分点按相同铺垫计。只有 65 组有两类可比较的结尾。原作者没有给 OpenMic 评分。

## 3　接回文本同学的成果

**English**

For our own drafts, changing the order often changed which scripts cleared four out of five. So we asked how many cleared four in both rounds. Ten of fifty basic drafts did. With V39, that rose to twenty-nine. Ending edits alone got us to twenty-six. That makes the ending editor a useful fallback, especially when V39 has formatting issues.

**中文提示**

两轮是同稿换序，不能说两名独立观众。V39 有 41 篇能标出前文与结尾的关联，基础组有 31 篇。我们读过部分样例，项目内这个结果只做解释。V39 达标稿里有 17 篇待核对标签，交给声音组时还要检查。

## 4　把评估写成一条修改意见

**English**

Here is a draft about a student who can’t say no. The original ends by explaining how he was recruited. Our edit gives the word “no” a consequence. The recruiter asks, “Do you want to think it over?” The student finally says, “No.” “Great, you’re in.” We rendered three endings with one voice. The model preferred this ending to both alternatives.

**中文提示**

10E 原稿收在“我这哪是锻炼表达，我这是被表达锻炼了”。保留“不懂拒绝”的人物困境，让人物唯一一次成功拒绝恰好导致入社。旧表是文本评分，原稿两次均为 3。同一模型复听后更喜欢“不”的版本。普通改写让学生学会拒绝后先退社，现场可分角色读出后两句。

## 5　改过声音之后，问题回到了文字

**English**

We also edited one of our recordings. Listen to the gaps.

*Play the original and the shorter setup.*

We kept every speech sample and shortened six pauses. The model review found the setup easier to follow, but both clips scored two out of five for humor. The excerpt stops at “a feeling.” What feeling? That sends us back to the writer. Put the deadline on screen at 11:58, and let the audience work out why inspiration finally arrived.

**中文提示**

原始完整稿后面有“焦虑到位”。课堂节选截在“是情绪”，这里只评价这个片段。另用同一个系统声音合成三个版本。补上焦虑和改成倒计时两种结尾在复听中打平。和队友的声音分开讲。现场节奏紧就省掉播放 A、B、C 的环节。

## 6　最终指标

**English**

We score the writing and the delivery separately to decide what to change. Our final judgment is how funny the whole recording sounds. Shortening pauses helped the delivery. For the alarm story, the introduction gave away the answer. We cut it and saved the answer for last. The model rated the recut higher. A team member listened through the recordings and endorsed the overall assessment.

**中文提示**

本轮听评已经过人工校验。组员复听后认可整体结论，保留模型原始打分。闹钟短剪约 27 秒，改变了内容和篇幅，不能只归因于声音。这里的三个评分分别是文字有多好笑、讲法是否帮助笑点、实际听完有多好笑。最终分只用最后一项。

## 7　有没有训练，能不能自动算

**English**

We trained a small regression model and asked it to choose between endings for the same setup. Adding an explicit judgment about the link raised accuracy from 59 to 68 percent on a second batch of published examples. Word overlap and other automatic cues did not help. A reviewer still has to work out whose move the child is taking back.

**中文提示**

两个增量分别和同一语义基线比。第一批 160 条拟合，第二批 160 条测试。一题四个结尾同分，排序实际比较 39 题。提高 8.4 个百分点的区间跨零，不能保证换一批题仍能提高。公开数据曾用于探索，不宣称独立复现。项目集上简单计数也有竞争力，所以不用自动预测分取代听评。

## 8　真的改了六个故事，会怎样

**English**

We wrote six more setups, each with two endings. We also changed the gap before each ending. Our model reviewer preferred five rewrites and tied one. Eleven of twelve pause changes made no difference to humor. Here is the exception. The student hesitates before asking to skip a social exercise. Asking a stranger for help already completes the assignment.

**中文提示**

可用长短两种停顿朗读同一句。社恐学生的停顿像在下决心，正好对上人物。反例是保温杯，两种举证都拿到 3。这个小试由同一个模型参与写作和听评，只说明我们如何选择下一版。

## 三个常见追问

**为什么两轮都取 4 分？** 组内独立审稿原来就有 4 分门槛。这次用两轮都过线考察稳定性，属于看过数据后的筛选规则。同时报告全部稿件平均分，V39 比基础高 0.44，和收尾编辑只差 0.09。没有为选最优结果临时删题。

**你们证明了因果关系吗？** 还没有。公开数据中围绕同一铺垫比较结尾，减少了选题差异，但写法仍然不同。调整生成来源和结尾长度后，差距约为 26.8 个百分点。我们把这个观察转化成改稿建议，下一步要用不同读者验证。

**听评者是谁？** 由一个多模态模型给出逐条分数和评语，一名组员复听后认可整体听评。人工校验未另行打分，不能据此计算人机一致率或真人 MOS。公开数据有原作者收集的人工标签，300 稿表没有标明评分者类型。三种来源分别列示。不要将多次播放计为多个听众。
