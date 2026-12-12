# ASTRA｜LLM-Neo Stage-0 外审裁决

**结论：有重启价值，建议大修后冲 TMLR。目前不批准直接铺开实验。** 首要风险是已有直接撞车工作、历史成绩计算错误、训练代码存在启动阻断。  
已完成三路并行只读审查、原文检索与独立数值复核。全程未修改文件，未运行 GPU 训练。

## 一、文献查重与差异化定位

**1. 已发现直接撞车，必须撤回“首次发现 Rank×LR KD 规律”的主张。**

| 文献 | 撞车程度与审稿影响 |
|---|---|
| [LLM-Neo 原稿，2024](https://arxiv.org/pdf/2411.06839#page=3) | 自己的 Fig.2 已做 TinyLlama Rank×LR KD，明确提出高秩配低 LR。新版必须提供实质性增量。 |
| [AKDF，TST 2026，Table 5](https://www.sciopen.com/local/article_pdf/10.26599/TST.2026.9010077.pdf#page=9) | **最危险外部撞车。** Llama-3.1-8B→3.2-1B-Instruct，LoRA KD 加水印，7 秩×4 LR，所有秩最优 LR 均为 2e−4。恰好构成对角线规律的反例。 |
| [DistiLLM，ICML 2024](https://arxiv.org/pdf/2402.03898#page=17) / [DistiLLM-2，2025](https://arxiv.org/pdf/2503.07067#page=18) | 已使用 LoRA r=16 蒸馏生成式 LLM。后者涉及教师 SKL、学生 SRKL 与课程调度。 |
| [KD-LoRA，2024](https://proceedings.mlr.press/v262/azimi24a.html) / [SAD-LoRA，2026](https://arxiv.org/abs/2607.04306) | 前者覆盖编码器组合，后者已研究蒸馏子空间错配与秩残差。 |
| [μA，ICML 2026](https://proceedings.mlr.press/v306/chen26ei.html) | **理论层最强撞车。** 已建立初始化、实际乘子、秩与 LR 的缩放关系，并研究 Full-FT 迁移。 |
| [LoRA Without Regret，2025](https://thinkingmachines.ai/blog/lora/) / [Learning Rate Matters，2026](https://arxiv.org/abs/2602.04998) | 固定 α 时最优 LR 可近似与秩无关，独立调参后多种 LoRA 变体峰值接近。 |
| [LoRA Learns Less，2024](https://arxiv.org/abs/2405.09673) / [Sawada 等，2026](https://arxiv.org/abs/2611.17191) | 学习与遗忘权衡、高秩实际容量利用率均已有研究，须记录有效秩。 |

**2. 推荐主问题——蒸馏是否改变通用 LoRA 缩放规律，以及这种偏离能否预测能力保持前沿？**

- 固定宽度、A 随机初始化、B=0，在 \(r_0=64\) 对齐实际乘子 \(s_0=2\)，按 [μA 表1](https://arxiv.org/pdf/2602.06204#page=5) 预注册三个竞争假说。
- 普通 LoRA `α=2r` → LR 指数 −½；[rsLoRA](https://arxiv.org/abs/2312.03732) `α=16` → −¼；普通 LoRA `α=128` → 0。三者在 r=64 复用同一点。
- 上述指数预测稳定更新尺度，不能直接等同下游最优 LR。比较同轨迹 SFT 与 KD，留出秩、留出家族检验预测误差及相对逐秩调优的性能损失。
- 匹配实际 \(\|\Delta W\|_F\)、输出 KL 后再检验高秩优势。补引 [LoRA+](https://arxiv.org/abs/2402.12354)、[LoRA-Pro](https://arxiv.org/abs/2407.18242)，MoSLoRA 降至附录。
- [Wu 等，COLING 2025](https://aclanthology.org/2025.coling-main.383/) 已反驳简单套用 FKL 均值化、RKL 寻模的解释。Skew 与低秩天然互补必须作为待验证假说。
- 截至本次检索，未发现完整覆盖上述 KD 目标×参数化缩放×跨家族预测的论文。**这里存在可信的新颖性空间。**

## 二、代码与数学审计

**五项诊断中，三项明确成立，一项工程风险成立，一项属于条件性错误。另发现三个 P0 阻断。**

| 位置 | 裁决与修复 |
|---|---|
| `trainer.py:129–138` | ✅ 错位成立。令 `M=labels[:,1:]!=-100`，师生均取 `logits[:,:-1][M]`。现有为 FKL，T=1 时缺 T² 无影响。 |
| `trainer.py:85–91` | ⚠️ 硬转 FP16、每进程驻留教师成立，溢出尚无实证。直接按配置加载 BF16，冻结、eval、no_grad，删除教师输入 labels。 |
| `hidden_divergence.py:62–64` | ⚠️ dtype 冲突取决于 autocast，并非必然。探针统一 FP32、关闭 autocast，禁止宽泛捕获后继续训练。 |
| `hidden_divergence.py:93–99` | ✅ 独立随机投影 NMSE 不可解释。删除 NMSE 与复合 D，同维也不保证共享坐标基。 |
| `hidden_divergence.py:15–21` | ✅ B=1 池化后中心化为零，CKA 数学上未定义，FP32 加 eps 显示 0。 |

**遗漏的三个 P0 问题**

- `hidden_divergence.py:9–11` 的 `sum(1)` 已得 `[B,1]`，随后 `squeeze(2)` 必抛 IndexError。默认路径在投影之前就失败，`trainer.py:160` 捕获后仅记 info。
- `trainer.py:111` 未接受 `num_items_in_batch`，[Transformers 4.48.3](https://raw.githubusercontent.com/huggingface/transformers/v4.48.3/src/transformers/trainer.py) 已传此参数。须验证梯度累积、跨卡 CE/KD 按有效 token 总数归一及空掩码处理。
- `requirements.txt:1–2`、`extras/misc.py:97` 锁定 Transformers ≤4.48.3，[Qwen3 官方要求 ≥4.51.0](https://huggingface.co/Qwen/Qwen3-1.7B-Base)。当前环境无法直接运行主实验。

**Token-level Debiased Linear CKA 的推荐实现**

- 固定多条留出序列，以 `hidden[:,:-1][M]` 配对，按相对层深映射师生，排除 embedding。无需同维或随机投影。
- 列中心化 \(X,Y\)，\(n\ge4\)，设 \(a_i=\|x_i\|^2,b_i=\|y_i\|^2\)。依照 [Google Research 原实现](https://github.com/google-research/google-research/blob/master/representation_similarity/Demo.ipynb)：
\[
U_{XY}=\|X^\top Y\|_F^2-\frac{n\,a^\top b}{n-2}+\frac{(\sum a)(\sum b)}{(n-1)(n-2)},\qquad CKA=\frac{U_{XY}}{\sqrt{U_{XX}U_{YY}}}.
\]
- 复杂度 \(O(n(d_S^2+d_T^2+d_Sd_T))\)，当 \(n\ll d\) 改用零对角 U-centered Gram。独立数值复核两式误差 <5×10⁻¹⁴。
- 自项近零记 NA，允许负值。只有独立样本假设下的 HSIC 去偏，CKA 比值仍有偏，token 自相关须按序列 bootstrap。
- 每隔固定训练进度在留出集采样，关闭其余步骤的全层 hidden 输出。用跨配置 Spearman、选参损失及早期验证 KL 对照检验预测价值。

**KL 实现原则**

- 师 \(p\)、生 \(q\)，FP32 `log_softmax(z/T)`。FKL=\(KL(p\|q)\)，RKL=\(\sum q(\log q-\log p)\)，[SKL](https://arxiv.org/pdf/2402.03898#page=4)=\(KL(p\|\beta p+(1-\beta)q)\)。
- 混合项用 `logaddexp(logβ+logp,log1p(-β)+logq)`，仅教师 detach，软损失乘 \(T^2\)。分块全词表计算优先，Top-K 加尾桶仍是粗化下界。
- 核对完整 token-ID 映射、特殊符和分词。Qwen3 [8B](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json) 与 [1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/raw/main/config.json) 默认 EOS 分别为 151645、151643。异构词表优先序列 KD。
- 教师生成轨迹属于 off-policy。固定轨迹 RKL 不等于 [MiniLLM](https://arxiv.org/abs/2306.08543)，学生自行采样才涉及 [GKD](https://arxiv.org/abs/2306.13649) 的 on-policy 设定。禁止把公式消融写成完整算法复现。

## 三、实验矩阵、历史资产与投稿裁决

**首先纠正历史证据。** 已独立读取 Overleaf 源码并逐项重算。

- [原稿 Table 3](https://arxiv.org/pdf/2411.06839#page=7) 五项等权结果为 Orig **36.75**、SFT **37.70**、LoRA **38.34**、KD **39.13**、Neo **39.05**。Neo 实为 **−0.08**，旧表写成 +0.08。必须回查日志。
- [Table 4](https://arxiv.org/pdf/2411.06839#page=8) Minitron 仅证明 KD OOM、ZeRO1/2 为 224/212G，不能推出 >231G 或显存减半。231→177G 来自另一组实验。
- 31×16 列映射高度可信，但解析器会动态过滤缺失列，且缺乏对应教师、损失及温度记录。仅作探索性动机，不能充当 KD 缩放证据。

**实验矩阵必须修补的六处漏洞**

1. **主学生换 Qwen3-1.7B-Base。** [Meta 官方](https://huggingface.co/meta-llama/Llama-3.2-1B) 明确 Llama-3.2 Base 也使用 3.1-8B/70B logits，仅作再蒸馏。 [Qwen3 技术报告](https://arxiv.org/pdf/2505.09388#page=12) 将强弱蒸馏列于后训练，Base 相对干净。另选来源可追溯的剪枝 Base 复验。
2. **Orig 公平协议。** Orig、Teacher、各训练臂统一纯文本 few-shot 主表，固定 demonstrations、生成预算、停止规则和提取器。原生 chat 另表，分别报选择题似然、生成正确率、解析失败率和截断率。
3. **公平调参。** Full-SFT、Full-KD、同模块 Dense-KD、各 LoRA 独立搜 LR，等化总搜索预算。 [WiSE-FT](https://arxiv.org/abs/2109.01903) 对双方均做 \(W_0+\lambda\Delta W\)，dev 选 λ，保留 λ=1 原值。
4. **隔离因素。** 同一教师答案做 CE/FKL/RKL/SKL，固定 CE 混合比例与 T。另设学生采样小对照。`supervised.py:56–60` 会裁切答案，2048 不保证 EOS。
5. **高秩成本。** Qwen3-1.7B 全七投影 r=512 已有约 5.58 亿可训练参数。列为压力点，并报告真实参数量、峰值显存、吞吐及合并后表现。
6. 旧稿 +0.31 是 Neo−Full-KD。解释其来源至少需 Base/Instruct×512/2048×Neo/Full-KD 共 **8 格**，另测 Orig。核心点三种子、逐题配对区间、独立 dev 选参。

**最小高性价比预算（规划假设，非实测）**

- 第一轮 Qwen：4 目标×4 参数化（Full、r8/64/256）×3 LR，加两种乘子规则各6点，共60个单种子1M-token 短跑。
- 第二轮冻结4个核心配置，各3新种子×8M，合计156M训练 tokens。假设含教师每卡吞吐2–5k非填充 tokens/s，约 **8.7–21.7训练卡时**。
- 第二家族再做4配置×3种子×8M，累计约 **14–35训练卡时**，教师生成、合并、评测另计。原42点仅按均长1k已需23–58训练卡时。
- 上卡前先过确定性单测及5步训练→FP32合并→20题评测冒烟，分别实测 Full/LoRA 吞吐后再报价。

**投稿排序：TMLR ＞ EMNLP Findings ＞ TASLP ＞ ICASSP。**

- **首选 [TMLR](https://www.jmlr.org/tmlr/acceptance-criteria.html)**。最匹配可证伪的系统实证研究。[官方 FAQ](https://www.jmlr.org/tmlr/faq.html) 目标约9周终判，无时限保证。
- 次选 [ARR→EMNLP](https://2026.emnlp.org/calls/main_conference_papers/)，Findings 属录用结果。[TASLP](https://signalprocessingsociety.org/publications-resources/ieee-transactions-audio-speech-and-language-processing) 宜加强语言处理方法贡献。[ICASSP 2027](https://2027.ieeeicassp.org/call-for-papers/) 已截稿，四页正文只适合单点结论。

**最终建议：保留独立专线，砍掉预设胜利的四幕叙事。即使 KD 与 SFT 的缩放规律最终一致，严格证明其适用边界与调参成本，仍有 TMLR 投稿价值。**

[自身额度/上下文记录: GPT-6（Codex），实际思考档位不可见，方案卡标注 xhigh + 订阅制CLI无5h/周配额字段]