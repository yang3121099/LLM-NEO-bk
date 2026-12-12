# LLM-Neo 2027 方案 L 级只读审计（05 主方案 + 02 调研）

我没有修改任何文件。核实日期为 2026-12-12，依据官方页面和第三方汇总。凡标“未核实”的项，需在投稿前找院系教务确认。

## 一、期刊事实核查与投稿策略

| 期刊 | 文档写法 | 核实结果 | 判定 |
|---|---|---|---|
| TACL | CCF-B（“2026 升档”）、JCR Q1、中科院 2 区、6–8 周一审 | CCF 官网人工智能页仍为 **B**，第七版升级名单里也没有它。2025 中科院升级版为大类 2 区（第三方）。一审节奏属实：每月一轮，分配 7 天，评审 3 周 | 删掉“升档”提示。“6–8 周”只算第一轮，常见结果 (c) 是拒稿并邀请 3 个月内重投，总周期常常超过 10 个月 |
| TNNLS | CCF-B 且“第七版升 A” | **错误**。第七版升级的 6 种期刊是 TCC、DSE、TMM、CVMJ、Bioinformatics、Cybersecurity，没有 TNNLS，它仍是 **B** | 删除“升 A”。一审 2–3 个月、总周期 5–8 个月偏乐观，按 8–12 个月做毕业倒排更稳 |
| Pattern Recognition | CCF-B、1 区 Top | CCF **B** 属实。2025 版大类 1 区 Top（第三方）一致 | 总周期 4.2–7 个月偏乐观 |
| KBS | CCF-C，“第七版升 B” | **错误**。KBS 不在升级名单里，官网仍为 **C** | 如果院系卡 CCF A/B，KBS 不能算主力兜底 |
| Neural Networks（02 表） | “C 升 B” | 第六版本来就是 B，第七版没动 | 改为“B（未变）” |
| TMLR | 无 WoS、未入 CCF | 属实。ISSN 记录的索引源只有 DOAJ、EZB、OpenAlex、PubMed、Scopus。Scopus 收录日期 2025-01-14，SJR 2025 为 0.744、Q2。第七版新增的 14 种期刊里也没有它 | 文档表述正确 |

另外三处问题：

- **中科院分区已停更。** 中科院文献中心 2026-03-27 声明不再更新期刊分区表，部分高校改用 2025 版认定。所以表头“中科院分区 (2025/2026)”要改成“2025 版（最终版）”。第三方的“新锐分区”不要混进来用。
- **TH-CPL 的 A/B 定级我无法从公开渠道核实。** 文档里 TACL=A、TNNLS=B、PR=B 都属于“未核实”。这是毕业认定的关键前提，必须拿到院系正式文件。
- **双轨投稿有漏洞。** 文档建议把“基础缩放律”发 TMLR，把“新方法+Qwen3.5”投 TNNLS/PR。如果两篇的实验矩阵和基线大量重叠，会被当成一稿两投或切香肠。TMLR 发表在先，还会削弱后一篇的新颖性。建议只走一条串行路线：先投 TACL，被拒后扩写转投 TNNLS 或 PR。另外 TACL 偏 NLP，纯 LoRA 缩放加谱方法的文章有被判“超出范围”的风险，引言要立在“语言模型推理蒸馏”上。

## 二、“100% 零旧数据重跑”实验矩阵的漏洞

**P0 级：**

1. **训练数据和每次运行的 token 数没定。** 全文没写蒸馏语料，也没写每个 run 用多少 token。研究问题 1 要分 General、Math、Code 三科比较，但没有分科训练集，这个问题就无法定义。这必须写成预注册的第一项。
2. **算力预算 32 GPU-h 远远不够。** 我按 H100、MFU 约 40%、每个 run 20M token 粗估：
   - 单个 run 约 0.36 GPU-h（学生 1.7B 前向+反向约 2.0e17 FLOPs，教师 8B 前向约 3.2e17 FLOPs）。
   - Stage-1：LoRA 27 个，加 SeqKD、Dense、Full 共约 43 个 run，约 15 GPU-h，超过计划的 10。
   - Stage-2：约 34 个 run。On-Policy 要在线让学生生成，成本是离线的 2–3 倍，合计约 18 GPU-h。
   - Stage-4：大约 100 个 checkpoint，WiSE-FT 的 λ 还要再乘 3。每个 checkpoint 要跑 MATH-500、GSM8K、HumanEval+、MBPP+、MMLU、ARC-C，再加 8K/16K 宽预算的 CIF，单个约 15–25 分钟，合计 25–40 GPU-h。计划只给了 2 GPU-h，差了一个数量级。
   - 实际需要约 80–120 GPU-h。要么砍矩阵，要么把 32 GPU-h 明确定位为“Stage-1 先导”。
3. **“非思考模式”和“cutoff_len=4096 保证 100% EOS”不等价。**
   - Qwen3-8B 的思考模式和 R1-Distill 的数学推理轨迹，常见长度 8K–16K，4096 会截断一大批。
   - 截掉不完整的轨迹会造成“只留简单题”的选择偏差。正确做法是统计 EOS 命中率，并按难度分层报告。
   - 教师在主实验里用思考还是非思考模式，要定为一个固定因子，不能“或”。
4. **跨分词器的 logit KD 会出错。**
   - DeepSeek-R1-Distill-Qwen-7B 的词表维度是 152064，特殊 token 也重新定义过；Qwen3-1.7B 是 151936，并且有 `<think>` 等新 token。必须显式映射共享的常规 token，并处理特殊 token，不能直接逐位置算 KL。
   - Qwen3.5 小模型是多模态的 Gated DeltaNet 混合架构。按 NVIDIA 文档，加载需要 transformers≥5.2，而 neo_modern 声明的是 ≥4.51。它的分词器和 Qwen3 不同，不能当 Qwen3-8B 的学生。应改为 Qwen3.5 同族师生，例如 9B→0.8B/2B（2B/4B 的 Base 版本是否发布需再核实），或者整体推迟。
5. **Stage-1 的设计回答不了研究问题 1。**
   - 每个 rank 只扫 3 档学习率，最优点常落在网格边界。只有 3 个 rank 点，拟合出的缩放指数置信区间极宽。
   - SFT/CE 这一臂只有 3×3 截面，所以“KD 相对 SFT 是否改变了缩放律”根本没法比较。
   - 至少需要 5 个 rank、每个 rank 5 档 LR，并确认最优点在网格内部，KD 和 SFT 用同一网格。
   - r=64 时三种乘子退化成同一个点，有效配置只有 21 个，但这正好可用作复现性检查。

**P1 级：**

6. **On-Policy GKD 用 Base 学生冷启动，初期轨迹是垃圾。**
   - Base 模型一开始不遵循对话模板，生成的内容没有意义。需要先用 SFT 或 SeqKD 预热，并预注册学生轨迹的混合比例。
   - 在策数据会随 rank 和 LR 变化，这会混淆 Rank–LR 缩放律的结论。缩放律只能在离线目标上下结论，在策目标只作为交互因子报告。
7. **缺少关键对照臂。**
   - 02 的门禁要求 PiSSA，但 05 里不见了。
   - DFT+SFT 在 05 里写成“DFT-style 均匀概率基线”，这是误称。DFT 是按停梯度的 $p_\theta(y_t)$ 加权，必须按原式实现。
   - DoRA 和 LoRA+ 只放在附录，不够。“Learning Rate Matters”一文的必审问题是：各自充分调 LR 后，变体之间的差距是否只剩 1–2%。
   - 还缺 Qwen3-1.7B 官方后训练版这一参照行。它本身就是强到弱蒸馏的产物，审稿人一定会问。
   - 还缺 LoRA 的均匀 WiSE-FT 臂，即 α 统一乘 λ。只给 Full/Dense 做 WiSE-FT，Pareto 比较本身就偏向 Full-KD。
8. **种子数不足。** 只有核心 4 格跑 3 个种子。配对 Bootstrap 只覆盖“题目抽样”方差，覆盖不了“训练种子”方差。MATH-500 在正确率 50% 附近的标准误约 2.2 个百分点，而要比较的差异通常在 1–2 个百分点。Pareto 前沿上的每一个点都要多种子。
9. **其他模型和数据问题。**
   - Llama-3-pruned-1B 没指明具体 checkpoint 和剪枝来源，只跑单种子，无法支撑“恢复斜率”这个结论。
   - Qwen3 Base 在 GSM8K 上已接近饱和，提升空间小，需要污染检查，主指标应放在 MATH-500 和 HumanEval+。
   - 文档自相矛盾：WiSE-FT 的 λ，05 写 {0.3, 0.7, 1.0}，02 写 {0.25, 0.5, 0.75, 1.0}；Doorway 区一处写“前 8 个 token”，另一处写 `opening_3`。
   - “零旧数据”只是不复用旧数字。但“Math 偏好 r=512”这类假设本身就来自已被污染的 31×16 表，应标为探索性假设并预注册。

## 三、两个新方法的理论自洽性与证伪门禁

**方法 A：逐层 Intruder-Threshold 谱软阻尼**

10. **“无拟合参数”这个说法要改，否则审稿人一查原文就会抓住。**
    - 公式 $s^\ast = \bar\theta/(\gamma\,\sigma_1(BA))$ 引用正确。其中 $\bar\theta = D(z_0)^{-1/2}$，$z_0 = \sigma_1(1+\varepsilon)$，只需要对 $W_0$ 做一次 SVD，不用 MP 律，也不用拟合噪声水平。
    - 但原文自己说的是“no fitted parameters rather than no free parameters”：ε 和 full/bulk edge 的选择都是自由的。bulk edge 还要靠一个 gap test 先剔除离群奇异值，这个阈值也要预注册。
    - 原文用 full edge 时，在 Qwen 和 OLMo-2 上 ρ 只有 0.33–0.5。建议预注册：bulk edge、ε=1e-3，并报告敏感度比 R。
    - 文献署名也要改：arXiv PDF 只署 Peng Xie 一人。
11. **定位精度只有 2 倍以内。** 只有 82% 的层，预测阈值落在实测值的 2 倍范围内。“逼近阈值再软阻尼”的触发窗口如果窄于 2 倍，约 18% 的层会误触发或漏触发。需要报告每层的命中率，以及一个随机层阻尼对照。
12. **新颖性和失败的先验风险都很高。**
    - 原论文已经提出 spike-budgeted LoRA：用 `alpha_pattern` 按层压低 α，β 由此前一次运行标定。
    - 原文还报告了：统一缩放 α 的对照组，在准确率上与它差别落在噪声内。
    - 所以方法 A 的门禁必须加入三个对照：静态 spike-budget 规则；范数匹配的统一 λ/α 缩放；对阻尼变体单独重调 LR（γ 改变后 Adam 的有效步长也变了）。
    - 原文的验证只覆盖 α=2r、单一任务族、单次运行。用到 rsLoRA、固定 α 和 KD 属于外推。
13. **实现上应换掉 3 步幂迭代。** $\sigma_1(BA)^2 = \lambda_{\max}\big((B^\top B)(AA^\top)\big)$，这只是一个 r×r 矩阵的特征值问题，可以精确且廉价地求出。3 步幂迭代在谱间隙小时不准。
14. **对 PiSSA 和 DoRA 没有定义。**
    - PiSSA 训练的是残差 $W_{\text{res}}$，而且 BA 天然对齐主奇异方向。
    - DoRA 的幅值向量破坏了 $\gamma BA$ 的形式。
    - 要么声明方法 A 只适用于 vanilla/rsLoRA，要么重新推导。
    - 对齐偏差（理论低估 1.2–1.5 倍）在 KD 场景下可能更大，要实测。

**方法 B：7-Zone 位置加权的 Skew/On-Policy KD**

15. **token 权重会悄悄改变有效 LR。** 必须按批归一化，使 $\sum w_t = N_{\text{tokens}}$；否则就要和“均匀权重+重调 LR”对比。
16. **7 个区域权重容易对评测集过拟合。** 建议：
    - 预注册单一标量 $w_{\text{fmt}}$（例如 0.5），其余区域保持为 1。
    - 在另一领域的开发集上选定后冻结，再去测试。
    - 补两个对照：一是把同样的权重分布随机打乱到 token 上（排除“纯稀疏化”的效果）；二是按教师熵选 top-k% token 加权（这是“高熵分叉位”假设的最简竞争者）。
17. **区域标注的定义问题。**
    - 正则规则在“词”级别，需要明确如何对齐到 BPE token。
    - 在策轨迹要对每步生成的学生文本重新标注，这有额外成本，也会随训练漂移。
    - `<think>` 这一区只在思考模式下存在，与问题 3 的模式选择耦合。
18. **证伪门禁要加两条。**
    - 降低格式区权重可能伤到 EOS 和答案格式。在“$F_{\text{wrong}}$ 下降”之外，还要同时卡住解析失败率和截断率 $S_{\text{open}}$ 不升高。
    - CIF 在 T=0.7 采样下，每题要多次采样，并给出置信区间。

## 建议的最小修订顺序

1. 改正期刊表：TNNLS=B、KBS=C、NN=B 未变；中科院分区以 2025 最终版为准；TH-CPL 定级找院系书面确认。
2. 预注册数据集、每 run token 数、教师模式、ε/edge 和权重方案。
3. 用 32 GPU-h 只跑一个 Stage-1 先导：5 rank × 5 LR，KD 和 SFT 同网格，离线目标。
4. 再按结果申请 80–120 GPU-h；Qwen3.5 和 R1 两个切片顺延。

来源：[CCF 人工智能目录](https://www.ccf.org.cn/Academic_Evaluation/AI/) · [第七版变动汇总](https://journalcompass.com/conferences/ccf-2026-changes.html) · [ISSN 2835-8856](https://portal.issn.org/resource/ISSN/2835-8856) · [SCImago TMLR](https://www.scimagojr.com/journalsearch.php?q=21101278441&tip=sid&clean=0) · [TMLR Scopus/DOAJ 收录](https://x.com/puhsuuu/status/1886372602584748293) · [TACL 公告/政策](https://transacl.org/index.php/tacl/announcement) · [TACL 2区(学术之家)](https://www.xueshu.com/sci/56797/) · [KBS 2025分区](https://journalcompass.com/journals/knowledge-based-systems-09507051.html) · [中科院停更(澎湃)](https://m.thepaper.cn/detail/32862210) · [arXiv:2607.23711](https://arxiv.org/html/2607.23711v2) · [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [NVIDIA Qwen3.5 文档](https://docs.nvidia.com/nemo/megatron-bridge/0.4.1/models/vlm/qwen35-vl.html)

[自身额度/上下文记录: Opus 5.5 (claude-opus-5-5) · 思考档位=低（reasoning effort 低档）· 已用上下文约 45k tokens · 联网检索 9 次 + 抓取 3 次 · 全程只读]

<!-- opus55_telemetry: {"model": "claude-opus-5-5", "effort": "high", "in": 20, "cache": 511565, "out": 18392} -->
