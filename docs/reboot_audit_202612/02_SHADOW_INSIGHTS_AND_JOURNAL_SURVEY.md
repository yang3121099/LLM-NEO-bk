# `LLM-Neo` 重启专线：主线遗产只读挖掘、清华毕业友好型高水平期刊调研与 2025–2026 前沿文献淘金

> **编写说明与核查范围（2026-12-12）**：
> - 本文档为 `LLM-Neo` 重启专线的只读考古与前沿调研综合报告，严格遵守只读边界，未修改任何历史目录、未运行 GPU 训练、未调用 `Fable` CLI。
> - 引用本地事实来源：[Rank_LR_Capability_Frontier_Handoff.md](file:///Users/yangrunming/Downloads/Rank_LR_Capability_Frontier_Handoff.md)、[HISTORICAL_TREASURES_LLMNEO_SHADOWFT_20261212.md](file:///Users/yangrunming/Documents/work_space/Gemini/tri_review/literature/HISTORICAL_TREASURES_LLMNEO_SHADOWFT_20261212.md)、[layer_anatomy_superweights_lora_fft_20261210.md](file:///Users/yangrunming/Documents/work_space/Gemini/tri_review/literature/layer_anatomy_superweights_lora_fft_20261210.md)、[MAKE_SFT_GREAT_AGAIN_AND_OPENR1_NOTE_20261212.md](file:///Users/yangrunming/Documents/work_space/Gemini/tri_review/literature/MAKE_SFT_GREAT_AGAIN_AND_OPENR1_NOTE_20261212.md)、[EXTERNAL_AUDIT_SYNTHESIS_20261211.md](file:///Users/yangrunming/Documents/work_space/Gemini/tri_review/EXTERNAL_AUDIT_SYNTHESIS_20261211.md)、[00_外审总裁决.md](file:///Users/yangrunming/Documents/work_space/Gemini/tri_review/exp/1212_independent_astra_ultra/00_%E5%A4%96%E5%AE%A1%E6%80%BB%E8%A3%81%E5%86%B3.md)、[IDEA_AND_OPEN_PROBLEMS_LEDGER.md](file:///Users/yangrunming/Documents/work_space/Gemini/tri_review/IDEA_AND_OPEN_PROBLEMS_LEDGER.md)、三轮顶会 Rebuttal 原稿（[NIPS25](file:///Users/yangrunming/Downloads/NIPS25%20Shadow-FT%20Rebuttal.md) / [ICLR26](file:///Users/yangrunming/Downloads/ICLR26%20Shadow-FT%20Rebuttal.md) / [ICML26](file:///Users/yangrunming/Downloads/ICML26%20Shaodw%20Rebuttal.md)）、早期探测脚本 [analyze_weight_0414.py](file:///Users/yangrunming/Documents/work_space/rummyyang_0618/Llamafactory/temp/ana_0414/analyze_weight_0414.py) / [post_result.py](file:///Users/yangrunming/Documents/work_space/rummyyang_0618/Llamafactory/temp/ana_0414/post_result.py)、核心诊断与评测脚本 [shadow_ft_true_pair_mech.py](file:///Users/yangrunming/Documents/work_space/Gemini/experiments/wave1_opd_discovery/shadow_ft_true_pair_mech.py) / [w5_overnight_engines.py](file:///Users/yangrunming/Documents/work_space/Gemini/experiments/wave1_opd_discovery/w5_overnight_engines.py) / [gen_eval.py](file:///Users/yangrunming/Documents/work_space/Gemini/experiments/wave1_opd_discovery/vendor/gen_eval.py)，以及 `llm_neo_workspace` 前置审计档案（[01_reboot_proposal_card.md](file:///Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/cli_reviews/01_reboot_proposal_card.md)、[01_astra_review.md](file:///Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/cli_reviews/01_astra_review.md)、[01_opus55_review.md](file:///Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/cli_reviews/01_opus55_review.md)）。

---

## 第一部分：`Shadow-FT` 与 ICML 2027 主线沉淀挖掘（可独立在现代知识蒸馏框架下自洽验证）

### 1.1 先把三代脉络串清楚：旧 `LLM-Neo` 为什么没跑出锐利结果？
把旧 `LLM-Neo`（`arXiv:2411.06839`）、`Shadow-FT`（`arXiv:2505.12716`）以及近期 ICML 2027 机理主线放在一起看，旧版涨分微弱（如 `Llama-3.1-8B -> Llama-3.2-1B-Instruct` 仅 `KD 63.57 -> LLM-Neo 63.88 (+0.31)`，`TinyLlama-1.1B` 甚至 `52.63 -> 52.60`）并非因为“LoRA 做蒸馏不行”，而是当时同时踩中了四个物理与工程耦合陷阱：
1. **在已对齐的 `Instruct` 学生上直接微调，遭遇剧烈的起步梯度排斥与视野坍缩**：
   - 我们在 [NIPS25 Rebuttal](file:///Users/yangrunming/Downloads/NIPS25%20Shadow-FT%20Rebuttal.md)（第 424–428、948–952 行）和 [ICLR26 Rebuttal](file:///Users/yangrunming/Downloads/ICLR26%20Shadow-FT%20Rebuttal.md)（第 76–87、225–236 行）留下过铁证：直接在 `Instruct` 上微调，第 1 步 `Loss(I)=1.2905 > Loss(S)=1.0529` 且 **`Grad(I)=1.2814` 高达 `Base` 端 `0.3941` 的 `3.25×`**；在 `100K` 训练中仅 **第 10 步** `MATH-500` 就从 `83.60%` 崩到 `53.20%`；在 `AlpacaEval` 上 `Direct-FT` 平均回复长度直接腰斩 `-64%`（`5,468 -> 1,972` 字符，胜率 `44.65% -> 18.91%`）。
2. **`max_len=512` 强截断 + 离线 `Forward KL` 把小学生的生成视野压扁**：
   - 旧 `LLM-Neo` 默认 `max_len=512`，强迫小模型在截断短答分布上做模态覆盖（Forward KL）；相似教训也出现在当年 `train_commands-0317-Limo.sh` 的 `--cutoff_len 4096` 腰斩长链解答结尾 `\boxed{}` 与 `EOS` 的历史悬案中。
3. **`trainer.py` 与 `hidden_divergence.py` 的实现失真**：
   - [trainer.py](file:///Users/yangrunming/Documents/work_space/LLM-Neo/src/llamafactory/train/sft/trainer.py#L129-L136) 未做 `logits[:, :-1]` 与 `labels[:, 1:]` 的因果语言模型错位对齐，且硬编码 `.half()`（易在现代大词表溢出）与忽略温度系数 $T^2$；`hidden_divergence.py` 则存在 `B=1` 中心化后 CKA 恒为零、独立随机投影测 NMSE 失去物理意义、`sum(1)+squeeze(2)` 报错被静默吞掉等硬伤（详见 [01_astra_review.md](file:///Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/cli_reviews/01_astra_review.md)）。

**对重启主线的核心启示（无需 `Shadow-FT` 权重嫁接即可完全自洽）**：
新论文把重心放在 **`Teacher -> Base / Pruned-Base Student`（如 `Qwen3-8B -> Qwen3-1.7B-Base`、结构化剪枝 `Llama-3-pruned-1B` 等真实压缩场景）**，就天然绕开了“对齐学生梯度撞墙”；只需保留一个轻量的 **`Base vs. Instruct` 学生对照小节**，就能用现代机理解释清楚旧论文为什么会撞墙，把历史短板变成新论文最扎实的方法适用边界章节！

---

### 1.2 从 `Rank × LR` 与三轮 Rebuttal 中提炼的四大机理洞察

#### 洞察 1：`alpha = 2r` 下的 `Rank × LR` 耦合脊线与“领域分化前沿”，不能直接误写成普适 `η·r` 定律
- **历史数据审计结论**（出自 [Rank_LR_Capability_Frontier_Handoff.md](file:///Users/yangrunming/Downloads/Rank_LR_Capability_Frontier_Handoff.md) 第 1–4 节）：
  - 早期 `Llama-3.2-1B` 的 `31×16` 表（原表因 `Ratio`/`Ckpt` 空列导致表头右移 1 列，已由 `parse_eval_logs_0322_all.py` 破案）在 `lora_alpha = 2 * lora_rank`（即普通 LoRA `use_rslora=False` 下固定乘子 $s = \alpha/r = 2$）下，确实呈现明显的“高秩配低学习率”高分对角脊线，网格均值最优为 `(r=128, lr=2e-4)`（`0.3865`）。
  - **但绝非“所有能力都在 `r=128` 饱和”**：按领域拆开看，**代码最优在 `(128, 2e-4)`（`36.78%`），数学最优在 `(512, 5e-5)`（`33.75%`），广义知识/推理最优在 `(16, 5e-4)`（`42.04%`）**；`(512, 5e-5)` 与 `(128, 2e-4)` 相比呈现 `7 升 7 降 2 平`，删掉单一列 `C16` 后总体第一名甚至易主给 `(512, 5e-5)`。
  - **严格区分缩放坐标与能力本质**：固定 $s=2$ 时，随机高斯初始化 $A_0$、$B_0=0$ 下单步 SGD 期望矩阵更新 $\mathbb{E}[\Delta W_1] = -\eta s^2 r \sigma^2 G$ 中虽带 $\eta \cdot r$ 因子，但同为 $\eta r = 0.0256$ 的三个配置均值仍相差近 `0.80` 个百分点，且最新的 **$\mu\mathrm{A}$ (`arXiv:2602.06204`)** 在特定 SignSGD 假设下给出的是 $\eta \propto r^{-1/2}$ 而非 $r^{-1}$。
- **在现代知识蒸馏中的独立验证设计**：
  - **必须做“固定公共锚点”的三向缩放对照**（以 `r=64, s=2` 为公共交叉点）：① 普通 LoRA `alpha=2r`（$s=2$）；② **`rsLoRA` 固定 `alpha=16`**（$s=16/\sqrt{r}$）；③ 普通 LoRA 固定 `alpha=128`（$s=128/r$）。切忌在 `alpha=2r` 下直接开 `rsLoRA`，否则实际乘子会变成 $2\sqrt{r}$ 污染实验！
  - **核心科学问题升级**：比较 **SFT vs. 现代 KD（FKL / RKL / Skew-KL）** 在这套三向缩放下的最优学习率指数是否发生偏移？如果匹配实际更新幅度 $\|\Delta W\|_F$ 或输出 KL 散度后，**数学推理蒸馏依然需要比通用知识更高的真实秩**，那就证明了不同知识类型的“梯度本征维度”不同，而不仅仅是 `alpha=2r` 的尺度假象！

#### 洞察 2：崩溃区的“结构性非零地板”——自由生成/代码先归零，选择题仍非零
- 在 `Rank × LR` 表的崩溃区 `(256, 5e-4)` 与 `(512, 5e-4)` 中，按候选映射 5 个代码指标全部归零、自由生成数学与 MMLU-Pro 也近乎归零，但基础四列选择题均值仍停留在 `37.12%`（随机猜测 + 选项先验地板）；同时在 ICML 2027 主线的 `HumanEval-164` 测评中也发现，静态微扰让严格末块得分假崩至 `16.46%`（多块率高达 `85.37%`），但首入口函数 AST 正确率其实高达 `86.59%`！
- **对现代蒸馏的硬性评测启示**：
  - 绝不能只用选择题 `log-prob` 平均分（如老版 `LLM-Neo` 偏重的 ARC/PIQA/Wino）评判蒸馏成败；必须把 **自由生成推理/代码（`MATH-500`, `GSM8K`, `HumanEval+`, `MBPP+`）** 与 **选择题（`MMLU`, `ARC-C`）** 分组汇报，并强制单列 **格式/解析失败率、截断率（`trunc_rate`）、多代码块外溢率**，防止“格式/截断灾难”掩盖或伪造能力变化。

#### 洞察 3：与全参数微调（FFT / Full-KD）的公平比较不能用“未调参的单点 FFT”
- 早期观察到 `FFT` 落在 `LoRA r=64~128` 之间，以及 [ICML26 Rebuttal](file:///Users/yangrunming/Downloads/ICML26%20Shaodw%20Rebuttal.md) 提到的跨尺度特性，若放在现代蒸馏中对比 `Full-KD` 与 `LoRA-KD`：
  - **在 `1B–1.7B` 小学生上，单卡即可跑通 `Full-KD`**（>230 GB OOM 仅发生在 `Minitron-4B` 等更大模型配 8B 教师时，不可把 4B 的 OOM 话术套用到 1B 上，详见 [01_opus55_review.md](file:///Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/cli_reviews/01_opus55_review.md)）。
  - 必须给 `Full-KD` 和 **同目标矩阵的 `Dense-KD`** 分配独立且充足的 LR 搜索预算，并加上零训练成本的 **`WiSE-FT` 权重插值**（$W_0 + \lambda \Delta W_{\text{Full-KD}}$，$\lambda \in \{0.25, 0.5, 0.75, 1.0\}$）。
  - 只有当在 **“目标任务增益 vs. 原通用能力保留代价（$F_{\text{mean}}, F_{\text{max}}$）”** 的二维 Pareto 前沿上，某种低秩蒸馏策略仍然帕累托支配或追平调优后的 `Full-KD + WiSE-FT`（或者在 `4B+` 显存壁垒下显著降低硬件门槛），才算站得住脚。

#### 洞察 4：浅/中/深三区功能分化与动态门控（从 `ana_0414` 到 `7-Zone`）
- [layer_anatomy_superweights_lora_fft_20261210.md](file:///Users/yangrunming/Documents/work_space/Gemini/tri_review/literature/layer_anatomy_superweights_lora_fft_20261210.md) 与 [IDEA_AND_OPEN_PROBLEMS_LEDGER.md](file:///Users/yangrunming/Documents/work_space/Gemini/tri_review/IDEA_AND_OPEN_PROBLEMS_LEDGER.md)（`G-12`）揭示：模型的**前 8 个输出 token（Doorway 开门区）**与**深层 `o_proj / down_proj`（约后 1/3 层）**高度主宰表面格式、模式切换与终止边界，而**中段层（约 25%–70% 深度）**承载特征组合与推演展开。
- 这直接解释了为什么均匀地对所有层、所有 token 位置套用同一个低秩约束或同一个蒸馏 KL 散度往往效率低下。

---

### 1.3 可直接复用的五大即插即用诊断指标与工程规范（零 `Shadow-FT` 依赖）

| 序号 | 诊断指标 / 工程规范 | 核心源码来源 | 在现代 `Teacher -> Student` 蒸馏中的直接用法与物理意义 |
| :--- | :--- | :--- | :--- |
| **1** | **逐层奇异值有效秩 `erank`、Top-k 能量比与 `Intruder Score`** | [analyze_weight_0414.py](file:///Users/yangrunming/Documents/work_space/rummyyang_0618/Llamafactory/temp/ana_0414/analyze_weight_0414.py) + [layer_anatomy...md](file:///Users/yangrunming/Documents/work_space/Gemini/tri_review/literature/layer_anatomy_superweights_lora_fft_20261210.md) | 升级 `top10_sum`：在 FP32 下对每层 $\Delta W$ 做 SVD，计算奇异值香农熵有效秩 $\text{erank}(\Delta W) = \exp(-\sum_i p_i \log p_i)$（$p_i = \sigma_i/\sum_j \sigma_j$，Roy & Vetterli 2007）、Top-10 能量占比，以及相对学生初始权重主奇异向量的入侵度 $c_j = \max_i |u_j^\top u_i^{W_0}|$。直接检验 `FKL / RKL / Skew-KL / OPD` 谁在真正利用高秩空间、谁在制造低秩噪声或“入侵维度”。 |
| **2** | **Token 级去偏线性 `CKA` 探针**（替代已证伪的随机投影 `NMSE`） | [trainer.py](file:///Users/yangrunming/Documents/work_space/LLM-Neo/src/llamafactory/train/sft/trainer.py) + [01_astra_review.md](file:///Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/cli_reviews/01_astra_review.md) | 按相对层深映射师生隐藏层，提取有效回答 token（`hidden[:, :-1][M]`，单步即有 $n=512\sim2048$ 点，彻底根治 `B=1` 归零），在列中心化后用无偏 HSIC 计算线性 CKA（误差 $<5\times 10^{-14}$）。**注意**：必须对比同步**验证集 KL**，检验 CKA 是否具有超越验证 KL 的早停选参预测力！ |
| **3** | **`7-Zone` 鉴别式位置切片与 `FCR / CDS / RSR` 指标** | [shadow_ft_true_pair_mech.py](file:///Users/yangrunming/Documents/work_space/Gemini/experiments/wave1_opd_discovery/shadow_ft_true_pair_mech.py#L7-L63) | 将回答切分为 **格式区 `FORMAT_ZONES={1:opening_3, 5:layout_delim, 6:answer_box_trigger, 7:eos_stop}`** 与 **推理内容区 `CONTENT_ZONES={2:reasoning_pivot, 3:symbolic_math, 4:semantic_content}`**。在蒸馏中计算格式-内容梯度捕获比 `FCR`、高置信冲突休克 `CDS`（$p_{\max}>0.90$）与推理支架保留率 `RSR`，精准揭示小模型究竟是在“背教师的排版词”，还是在学“逻辑分叉步”。 |
| **4** | **「竞争风险生存曲线 (`Competing-Risks CIF`)」** | [00_外审总裁决.md](file:///Users/yangrunming/Documents/work_space/Gemini/tri_review/exp/1212_independent_astra_ultra/00_%E5%A4%96%E5%AE%A1%E6%80%BB%E8%A3%81%E5%86%B3.md) + [EXTERNAL_AUDIT_SYNTHESIS_20261211.md](file:///Users/yangrunming/Documents/work_space/Gemini/tri_review/EXTERNAL_AUDIT_SYNTHESIS_20261211.md) | 仅需跑一次宽预算（如 `8K/16K`）生成并记录每题 `(L_i, fin_i, ok_i)`，零额外算力绘制任意虚拟预算 $b$ 下的三曲线（恒和 100%）：$F_{\text{correct}}(b)$（按时答对）、$F_{\text{wrong}}(b)$（早停错判/草率收尾）、$S_{\text{open}}(b)$（超时截断）。彻底告别单看截断后正确率的幸存者偏差。 |
| **5** | **单次精确 `FP32` 合并与统一 `gen_eval.py` 评测规范** | [w5_overnight_engines.py](file:///Users/yangrunming/Documents/work_space/Gemini/experiments/wave1_opd_discovery/w5_overnight_engines.py#L568-L650) + [counter_shadow_form_b_v2_exact_kl.py](file:///Users/yangrunming/Documents/work_space/Gemini/experiments/wave1_opd_discovery/counter_shadow_form_b_v2_exact_kl.py#L39-L95) + [gen_eval.py](file:///Users/yangrunming/Documents/work_space/Gemini/experiments/wave1_opd_discovery/vendor/gen_eval.py) | ① **防 BF16 ULP 冻结陷阱**：禁用低精度训练下直接多次舍入合并，训练使用 `FP32LoRALinear` 或保存 FP32/BF16 因子，合并时统一在 `torch.float32` 计算 $W_0 + s \cdot BA$ 后**单次舍入回 `bfloat16`**，并记录 `frac_elements_changed_bf16`；② **统一评测底座**：`vLLM` 固定 `T=0.7, top_p=0.8, top_k=20`（`IFEval` 强制 `T=0`）、固定问题分片与随机种子、统一 `Math-Verify` 与 `HumanEval` 代码块提取审计。 |

---

### 1.4 四个值得在现代蒸馏中破解的历史未解之谜
1. **分科最优秩分化之谜**：为什么 `Math` 偏好极高秩低学习率（`r=512, 5e-5`）、`Code` 偏好中高秩（`r=128, 2e-4`）、`General` 偏好低秩（`r=16, 5e-4`）？——假说：在蒸馏场景下，这三类任务教师-学生 KL 梯度矩阵本身的**奇异值有效秩 $\text{erank}(\nabla_W \mathcal{L}_{\text{KD}})$** 存在本质差异。
2. **重度蒸馏导致的切空间偏移边界（`7.20%` 距离）**：`ICML26 Rebuttal` 显示在 `Llama-3.1-8B` 谱系上微调遵循“单向时间箭头”，但在与 `Base` 相对权重距离达 `7.20%` 的重度蒸馏模型 `DeepSeek-R1-Distill-Llama-8B` 上线性切空间假设失效。在长 CoT 蒸馏过程中，学生权重的奇异谱究竟在哪个训练节点脱离了线性区？
3. **混合线性注意力架构（`Qwen3.5` `Gated DeltaNet`）的适应几何**：`Qwen3.5` 采用 `3:1` 交错 `Gated DeltaNet` 线性注意力与标准注意力，目前几乎没有文献系统研究低秩知识蒸馏在这两类异构层上的最佳秩分配与学习率缩放是否不同。
4. **`On-Policy` 学生采样蒸馏能否绕开前 10 步“对齐排斥壁垒”？**：当不得不从已对齐或已轻微蒸馏的 `Instruct` 学生出发再蒸馏时，改用 `GKD / DistiLLM-2` 的学生自生成轨迹（On-Policy Rollout）配合 `7-Zone` 位置加权，是否能像当年在 `Base` 上训练一样避免前 10 步瞬时塌方？

---

## 第二部分：清华大学研究生“毕业友好型”高水平期刊深度调研与决策表

### 2.1 清华研究生（计算机/AI 学科群）毕业认定机制实话实说
1. **双重评价逻辑（校级“破五唯” vs. 院系学位分委员会量化门槛）**：
   - 虽然清华大学校层面推行多元创新成果评价，但**计算机系、软件学院、网络研究院、交叉信息/AI 相关分委员会**仍普遍执行 **《清华大学计算机学科群推荐学术会议和期刊列表》（TH-CPL，仅分为 A 类和 B 类）** 结合 **《CCF 推荐国际学术会议和期刊目录》** 的创新成果认定体系（部分工科院系如自动化系、电子系、深研院交叉学科亦高度看重 **SCI / 中科院分区 1 区 Top**）。
   - **常见量化惯例**（不同入学年份培养方案会有微调，务必以所在院系当年教务办红头文件为准）：在计算机学科群中，通常 TH-CPL A 类计 4 分、B 类计 2 分（博士申请学位常见安全线为累计 6 分或相应 A/B 组合；硕士常见为至少 2 分或一篇正式录用高水平论文/会议长文）。若成果不在默认目录内，通常需导师提出书面特例认定申请并经学位分委员会评审，周期和不确定性极高。
2. **【重要排雷】关于 `TMLR` (Transactions on Machine Learning Research) 的真实收录现状（截至 2026 年）**：
   - **客观核查结论**（e-ISSN `2835-8856`）：
     - ✅ **Scopus & DOAJ**：`TMLR` 已于 **2025 年 1 月** 正式被 Elsevier **Scopus 收录**（SJR/CiteScore 跟踪中，在 AI/CV 类约处于 Scopus Q2）并列入 **DOAJ**。
     - ❌ **Web of Science (SCIE / ESCI) 与 CCF / TH-CPL**：截至 2026 年，`TMLR` **尚未被 Web of Science 核心合集（SCIE 或 ESCI）正式收录**（即**没有官方 Clarivate SCI 影响因子与中科院 SCI 分区**），且**未进入官方 CCF 推荐目录**及传统的 `TH-CPL` 主目录！
   - **毕业避坑建议**：`TMLR` 的评审机制（滚动投稿、2–4 个月周转、不看“假新颖性炒作”、鼓励严谨缩放律与诚实负边界）在学术品味上**最契合本项目**；但如果你的核心硬需求是**凭这篇期刊直接满足清华硕士/博士毕业的 SCI 或 CCF/TH-CPL 认定条件**，**切勿单押 `TMLR`**！必须选择 **TH-CPL / CCF / SCI 中科院一区双保险期刊**，或采取“双轨制”（见 §2.3）。

> **重要声明（关于 CCF 第六版与第七版变化）**：中国计算机学会（CCF）已于 **2026 年 3 月 31 日** 正式发布**第七版《CCF 推荐国际学术会议和期刊目录》**。不同网络汇总对部分刊物在第七版中的微调（如 `TNNLS`、`Neural Networks`、`KBS`、`TACL` 是否升档）存在交叉记录差异；下表同时标明**稳定共识基线**与 **2026 第七版变动核查提示**，**正式投稿前请务必登录 [ccf.org.cn](https://www.ccf.org.cn) 官方 PDF 与清华计算机系教务处核对最新《TH-CPL》红头文件！**

---

### 2.2 13 本重点候选期刊横向对比总表

| 期刊名称 | CCF 分区（共识基线 & 2026 第七版提示） | 清华 `TH-CPL` 定位参考 | 中科院分区 (2025/2026) | 一审 / 总录用周期 | 版面费 / OA 政策 | 对【LLM 蒸馏 + 低秩缩放 + 谱几何】匹配度与雷区 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`TACL`**<br>*Trans. of the Assoc. for Computational Linguistics* | **CCF-B**<br>*(注：2026部分整理标为升A，请以官网为准；NLP圈内实权等同A)* | **TH-CPL A 类**<br>*(清华 NLP/AI 认可度极高)* | 计算机大类 **2 区**（JCR Q1） | **极快**：一审 **6–8 周**；总周期约 **6–10 个月**（每月 1 日滚动截稿） | **无版面费**（MIT Press，支持可选 OA） | **⭐⭐⭐⭐⭐ 隐藏王牌！** 录用后可在 ACL/EMNLP 顶会宣读！极度契合 LLM 蒸馏与表征几何论文，但注意第一作者每 3 个月限投 1 篇新稿，实验严谨性要求等同顶会。 |
| **`IEEE TNNLS`**<br>*IEEE Trans. on Neural Networks & Learning Systems* | **CCF-B → 第七版升 A 提示**<br>*(官方检索页仍常见标 B，2026-03 第七版据多方报道升 A，务必核对官网)* | **TH-CPL B 类**<br>*(神经网络/ML 核心主力刊)* | 计算机大类 **1 区 Top** | **中等偏快**：一审 **2–3 个月**；总周期 **5–8 个月** | 常规页数 **免费**（超页/可选 OA 收费） | **⭐⭐⭐⭐⭐ 工科/双保险首选！** 中科院 1 区 Top + CCF 高档，极其欢迎“缩放律理论推导 + 谱对齐/有效秩正则方法 + 多基准验证”的扎实长文。 |
| **`Pattern Recognition`** *(Elsevier)* | **CCF-B** | **TH-CPL B 类** | 计算机大类 **1 区 Top** | **快**：一审 **2.5–3.5 个月**；总周期约 **4.2–7 个月** | 常规订阅 **免费**（Hybrid 可选 OA） | **⭐⭐⭐⭐☆ 黄金快车道！** 中科院 1 区 Top 且审稿明显快于传统 IEEE Trans。但**切忌写成纯 NLP 工程调包**，必须把“低秩子空间几何、奇异谱入侵与表征对齐”立为主轴。 |
| **`Knowledge-Based Systems (KBS)`** *(Elsevier)* | **CCF-C → 第七版升 B 提示** | 未列入传统 TH-CPL 主表或按 C/交叉参考 | 计算机大类 **1 区 Top**（小类 AI 2 区） | **极快**：初筛 1–2 周，一审 7–8 周；总周期 **3–6 个月** | 常规订阅 **免费**（Hybrid 可选 OA） | **⭐⭐⭐⭐☆ 极速落袋利器！** 审稿最友好、周期最短的 1 区 Top，对 LLM 知识蒸馏、高效微调非常友好；唯一短板是若所在院系**严格卡 CCF A/B 或 TH-CPL**，需先确认是否认账。 |
| **`Information Processing & Management (IP&M)`** *(Elsevier)* | **CCF-B** | 信息检索方向重点参考 | 计算机大类 **1 区 Top** | 一审 **7–12 周**；总周期 **3–6+ 个月** | 常规订阅 **免费**（Hybrid 可选 OA） | **⭐⭐⭐☆☆** 兼具 CCF-B 与 1 区 Top，但偏重信息检索、推荐、文本挖掘与知识管理；若投此刊需强化 QA/检索/指令理解等下游任务叙事。 |
| **`Neural Networks`** *(Elsevier)* | **CCF-C → 第七版升 B** *(2026-03 升 B)* | **TH-CPL B 类** | **2 区**（注：2025 年由 1 区调整为 2 区，非 Top） | **偏慢**：中位总周期 **6.5–12 个月** | 常规订阅 **免费**（Hybrid 可选 OA） | **⭐⭐⭐☆☆** 偏爱理论动力学、神经计算或基础优化几何；但因 2025 年降为中科院 2 区且审稿并不快，性价比目前略逊于 `TNNLS` 和 `Pattern Recognition`。 |
| **`IEEE TKDE`**<br>*IEEE Trans. on Knowledge & Data Eng.* | **CCF-A** | **TH-CPL A 类** | 计算机大类 **1 区 / 2 区动态波动** | **较慢**：一审 ~3 个月；总周期 **8–12 个月** | 常规页数 **免费**（超 8–10 页收超页费） | **⭐⭐⭐☆☆** 适合作为“大规模模型知识迁移与数据/推理工程系统”冲 A 备选，但周期长且更偏数据挖掘/知识图谱/数据库系统味。 |
| **`JMLR`**<br>*Journal of Machine Learning Research* | **CCF-A** | **TH-CPL A 类** | 计算机大类 **4 区** *(严重受引文周期拖累的“皇冠遗珠”)* | **慢**：一审 **3–6+ 个月**；总周期 **6–12+ 个月** | **完全免费**（钻石 OA） | **⭐⭐⭐☆☆** 机器学习最高学术圣殿之一，极爱深入的 `μA`/谱缩放数学理论与开源实证；但周期长、极难中，且若学院按“中科院分区”算分则 4 区极吃亏（清华 CS 认 TH-CPL A 则无碍）。 |
| **`IEEE TPAMI`**<br>*IEEE Trans. on Pattern Analysis & Machine Intelligence* | **CCF-A** | **TH-CPL A 类** | 计算机大类 **1 区 Top** | **极慢**：总周期 **8–12+ 个月** | 常规页数 **免费**（超页/OA 收费） | **⭐⭐☆☆☆** CV/模式分析皇冠顶刊，除非加入多模态（VLM）蒸馏实验，否则纯文本 LLM 蒸馏极易被以“不在视觉/模式分析核心范围”Desk Reject。 |
| **`IEEE/ACM TASLP`**<br>*Trans. on Audio, Speech, and Language Processing* | **CCF-B** | 语音/NLP 方向参考（B 类） | 计算机大类 **2 区** | 一审 1–2 个月；总周期 **4–8 个月** | 常规页数 **免费** | **⭐⭐⭐☆☆** 审稿较友好，接收语言处理文章，但传统强项在语音与传统 NLP，纯粹研究 LoRA 缩放律和推理蒸馏在 ML 社区曝光度较低。 |
| **`ACM TOIS`**<br>*ACM Trans. on Information Systems* | **CCF-A** | 信息检索方向 A 类 | 大类 **2 区**（小类信息系统 1 区 Top） | 总周期 **6–12 个月** | 传统免费 / ACM Open | **⭐⭐☆☆☆** 聚焦信息检索/搜索/推荐，对通用 LLM 推理蒸馏匹配度较低。 |
| **`ACM TIST`**<br>*ACM Trans. on Intelligent Systems and Technology* | **CCF-C** | 一般不作为博士硬核达标主力 | 大类 **3 区** | 一审 2–4 个月；总周期 **6–10+ 个月** | 传统免费 / ACM Open | **⭐⭐☆☆☆** 分区与 CCF 均偏低且审稿未必快，性价比不高。 |
| **`TMLR`** *(JMLR 姊妹刊)* | **未入 CCF 目录** | **未入传统 TH-CPL 主表** | **无 SCI/中科院分区** *(2025-01 已入 Scopus Q2 & DOAJ；截至 2026 尚未被 WoS SCIE/ESCI 收录)* | **较快**：公开 OpenReview，总周期约 **2–4 个月** | **完全免费** | **学术最契合，但毕业认证需慎用！** 只审技术严谨性与有用性、支持负结果，适合快速确立学术优先权或做补充成果，**不能单独指望它过清华传统 SCI/CCF 毕业门槛**。 |

---

### 2.3 三档实战投稿决策表（针对清华毕业需求量身定制）

| 战略档位 | 适用人群与时间预算 | 首选推荐期刊 | 次选 / 兜底方案 | 写法与过审关键 |
| :--- | :--- | :--- | :--- | :--- |
| **一、冲顶旗舰档**<br>*(CCF-A / TH-CPL A / 顶刊声誉)* | 距毕业还有 **10–14 个月以上**，或博士冲击最高认可度 A 类成果 | **`TACL`** *(首选！6–8 周出初审，TH-CPL A 级别，录用还可上 ACL/EMNLP 做报告)* | **`IEEE TKDE`** *(偏系统+知识迁移)* 或 **`JMLR`** *(若能补出严格谱收敛/缩放指数理论证明)* | 必须有**轻量但有物理洞察的新算法改进**（见第三部分），不能只交一份调参横评；跨家族、多种子、`Full-KD + WiSE-FT` 强基线缺一不可。 |
| **二、高认可快速毕业黄金档**<br>*(3–6 个月落袋 · SCI 1 区 Top / CCF-B)* | 距毕业 **6–9 个月**，需要既稳妥、审稿又快、同时满足 SCI 1 区与 CCF/TH-CPL 认定 | **`Pattern Recognition`** *(4.2–7 个月，1区 Top + CCF-B)* 或 **`IEEE TNNLS`** *(5–8 个月，1区 Top + CCF-B/新A)* | **`Knowledge-Based Systems (KBS)`** *(3–6 个月极快，1区 Top，需先向教务确认 CCF 档位够用)* 或 **`IP&M`** | 投 `Pattern Recognition` 必须突出**“表征几何、奇异值谱结构、7-Zone 与 CKA 判别分析”**；投 `TNNLS` 突出**“低秩缩放动力学与谱正则自适应阻尼算法”**。 |
| **三、极速双轨保底档**<br>*(快速度过风险期 / 学术定权 + 毕业保底)* | 既想尽早把 2024 年旧作彻底现代化占位，又怕单一长周期期刊耽误毕业 | **轨 1（先快枪定权）**：先投 **`TACL`**（6–8 周极速返修）或挂 **`arXiv` + 投 `TMLR`**（2–4 个月拿高水平同行背书） | **轨 2（并线保毕业）**：若 `TACL` 被拒或 `TMLR` 院系不认毕业积分，立刻吸收意见扩展算法与跨架构模块，转投 **`IEEE TNNLS` / `Pattern Recognition` / `KBS`** | 严禁“一稿两投”！正确双轨是：**先投滚动极快的 `TACL`（不中立即转 `PR/TNNLS`）**；或者把**基础缩放律实证**发 `TMLR`，把**全新光谱感知自适应蒸馏方法 + 新混合架构（`Qwen3.5`）**作为独立新工作投 `TNNLS / PR`。 |

---

## 第三部分：2025–2026 最前沿“现代蒸馏 + 低秩动态/谱方法”文献淘金与方法拔高提案

### 3.1 现代 LLM 蒸馏前沿脉络（2024–2026）：从“静态背答案”到“在策滚动、容量瓶颈与混合架构”
1. **On-Policy 与对比式蒸馏取代纯离线 Forward KL**：
   - **`GKD`** (*On-Policy Distillation of Language Models*, Agarwal et al., ICLR 2024, [arXiv:2306.13649](https://arxiv.org/abs/2306.13649))：指出离线 SeqKD/FKL 存在严重的暴露偏差（exposure bias），改用学生自生成轨迹配合教师打分与 Reverse KL / JSD。
   - **`DistiLLM`** (ICML 2024, [arXiv:2402.03898](https://arxiv.org/abs/2402.03898)) 与 **`DistiLLM-2`** (*A Contrastive Approach Boosts the Distillation of LLMs*, Ko et al., ICML 2025 Oral, [arXiv:2503.07067](https://arxiv.org/abs/2503.07067))：发现教师文本与学生 rollout 携带完全不同性质的信号，提出**非对称对比蒸馏**——教师轨迹用 Skewed Forward KL 保覆全模态，学生 rollout 用 Skewed Reverse KL 并对比压低学生错步似然。
   - **`Speculative KD (SKD)`** ([arXiv:2410.11325](https://arxiv.org/abs/2410.11325))、**`SpecKD`** ([arXiv:2510.24021](https://arxiv.org/abs/2510.24021)) 与 **`AdaSPEC`** ([arXiv:2510.19779](https://arxiv.org/abs/2510.19779))：利用投机采样式的“学生提议—教师在低置信词处实时纠偏（interleaved sampling）”，消除纯学生采样跑飞的废话噪声。
2. **长链推理（`DeepSeek-R1` 风格）蒸馏到 `1.5B/1.7B` 的容量瓶颈与 Token 权重新认知**：
   - **`DeepSeek-R1`** ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)) 将长 CoT 蒸馏到 `Qwen-1.5B` 等小模型，但后续大量研究暴露出 **`1.5B` 参数容量瓶颈**：小模型无法同时装下大教师庞杂的多路径逻辑分布，直接 FKL 会导致表达平摊或**只模仿表面长思考口吻（“Wait, let me check…” 死循环重复）却无法维持逻辑链**。
   - **“Make SFT Great Again” 逐 Token 重加权前沿**（详见 [MAKE_SFT_GREAT_AGAIN_AND_OPENR1_NOTE_20261212.md](file:///Users/yangrunming/Documents/work_space/Gemini/tri_review/literature/MAKE_SFT_GREAT_AGAIN_AND_OPENR1_NOTE_20261212.md)）：**`DFT`** ([arXiv:2508.05629](https://arxiv.org/abs/2508.05629)) 揭示标准 CE/SFT 隐含病态逆概率权重 $1/p_\theta(y_t)$，让不熟悉的表面模板词抢占梯度；**`CFT`** ([arXiv:2510.10974](https://arxiv.org/abs/2510.10974)) 与 **`LIFT` / 步熵剪枝** 则证明长 CoT 中仅有少数关键逻辑分叉 token 决定成败。
3. **2025–2026 现代结构化蒸馏与新基座**：
   - **`Low-Rank Clone (LRC)`** (Hao et al., NeurIPS 2025 Spotlight, [arXiv:2505.12781](https://arxiv.org/abs/2505.12781))：用低秩投影矩阵同时完成软剪枝与激活克隆，仅用 ~20B tokens 逼近万亿 token 基线。
   - **纯洁基座与混合线性架构**：**`OLMo-2 / OLMo-3`**（全开源数据流水线、无重度闭源 logits 污染的绝佳参照）与 **`Qwen3.5`**（采用 **`Gated DeltaNet` 线性注意力与全注意力 `3:1` 交错混合架构**，用固定尺寸循环状态取代部分二次方 KV cache），为检验低秩适应律的跨架构普适性提供了 2026 年最前沿的试验场！

---

### 3.2 低秩缩放与谱几何前沿脉络（2025–2026）：严苛的审稿红线与理论武器
1. **对“假性 LoRA 变体增益”的三大重磅审稿警示（必须正面迎战）**：
   - **`LoRA Without Regret`** (John Schulman & Thinking Machines Lab, 2025-09, [thinkingmachines.ai/blog/lora](https://thinkingmachines.ai/blog/lora/))：证明只要将 LoRA 覆盖到全部注意力与 MLP/MoE 层并用约 $10\times$ 学习率，在 `1/r` 标准缩放下 `r=4..512` 的最优 LR 变化其实很小，且能逼近 Full-FT。
   - **`Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning`** (Lee et al., 2026, [arXiv:2602.04998](https://arxiv.org/abs/2602.04998))：审计多种高级 LoRA 变体后发现，**一旦各自充分搜索学习率，复杂变体的所谓优势多数缩水到 1–2% 以内**，不同方法偏好的最优 LR 差异直接由各自最大 Hessian 特征值决定。
   - **`AKDF`** (TST 2026, Table 5)：在加水印的 `Llama-3.1-8B -> 3.2-1B-Instruct` LoRA 蒸馏上，7 个秩的最优 LR 全落在 `2e-4`——恰好构成“所有情况都有对角斜线”的直接反例！
2. **2026 年最核心的理论与谱几何武器**：
   - **`μA` (*Learning Rate Scaling across LoRA Ranks and Transfer to Full Finetuning*)** (Chen, Villar, Hayou, ICML 2026, [arXiv:2602.06204](https://arxiv.org/abs/2602.06204))：把 $\mu\mathrm{P}$ 推广到 LoRA，严格给出不同初始化与乘子 $\alpha$ 下的 LR 缩放指数理论表（直接为我们提供预注册竞争假说基线）。
   - **`LoRA-Pro`** (Wang et al., ICLR 2025, [arXiv:2407.18242](https://arxiv.org/abs/2407.18242))、`rsLoRA` ([arXiv:2312.03732](https://arxiv.org/abs/2312.03732))、`LoRA+` ([arXiv:2402.12354](https://arxiv.org/abs/2402.12354))、`DoRA` ([arXiv:2402.09353](https://arxiv.org/abs/2402.09353))、`PiSSA` ([arXiv:2404.02948](https://arxiv.org/abs/2404.02948))。
   - **`Intruder Dimensions`** (Shuttleworth et al., NeurIPS 2025, [arXiv:2410.21228](https://arxiv.org/abs/2410.21228)) 与 **`The Intruder Threshold: A Spectral Law for LoRA Fine-Tuning`** (Xie & Alanwar, 2026-09, [arXiv:2607.23711](https://arxiv.org/abs/2607.23711))：前者发现低秩微调（尤其大 $\alpha\cdot\eta$）会生成几乎正交于预训练奇异向量的“入侵奇异向量”，直接诱发灾难性遗忘；后者用矩形尖峰变形理论推导出**无拟合参数的逐层临界更新强度公式**：
     $$s^\ast = \frac{\bar{\theta}}{\gamma\,\sigma_1(BA)}$$
     直接预测哪一层、何时越过阈值并生出入侵维度！
   - **`SAD-LoRA` (*Spectral Alignment for Low-Rank Knowledge Distillation*)** (Raza et al., ICML 2026 CoLoRAI Workshop, [arXiv:2607.04306](https://arxiv.org/abs/2607.04306))：指出仅靠输出端 KL 蒸馏无法约束低秩适配器占领哪一个权重子空间，提出用可微主角度损失将 $\operatorname{span}(B)$ 对齐到数据加权教师参考更新 $\Delta W_T \Sigma_x^{1/2}$。

---

### 3.3 两大“机理定律 + 零推理开销轻量新算法”拔高提案（拒斥噱头，诚实可证伪）

> **核心升级逻辑**：为了彻底摆脱“仅靠一张 `Rank × LR` 经验热图硬发文章”的弱点（`Learning Rate Matters` 审稿必杀题），同时又具备冲击 **`TACL` / `IEEE TNNLS` / `Pattern Recognition` 甚至顶会正会** 的创新深度，建议从以下两个 **零额外推理开销（合并后均为标准稠密矩阵）** 的轻量突破点中择一主攻（或协同组合）：

#### 突破点一：**`Spectral-Stabilized KD`（谱阈值感知的低秩自适应蒸馏：有效秩 + 入侵阈值双稳态调控）**
- **解决什么真痛点？**
  1. 在 `rsLoRA`（$\gamma = \alpha/\sqrt{r}$）与 `μA` 框架下，不同学科蒸馏任务（数学高维推理 vs 通用事实保真）的教师 KL 梯度有效秩 $\text{erank}$ 不同；同时，在 `1.5B/1.7B` 小容量学生上用高秩+大学习率蒸馏时，部分敏感层极易率先跨越 `The Intruder Threshold`（$s^\ast$）产生入侵维度，把原本的通用能力与推理格式洗掉（正如 §1.2 所见的“代码先归零、选择题退至猜测地板”）。
  2. `SAD-LoRA` 需要已知教师参考权重差 $\Delta W_T$，在跨尺寸异构师生蒸馏（`8B -> 1.7B`）中根本不存在同维 $\Delta W_T$！
- **轻量、优雅、可落地的新算法设计（3 步极简改动，零推理开销）**：
  1. **跨尺寸无 $\Delta W_T$ 的数据加权初始子空间对齐（0.5 分钟预校准）**：在开训前用 1 个校准小批量的教师-学生 KL 梯度与学生输入激活协方差，或借鉴 `PiSSA` 直接基于学生自身各层权重奇异谱初始化低秩投影方向，避免 `B=0` 起步时高秩噪声随机乱闯；
  2. **逐层无参数 `Intruder-Threshold` 软阻尼 / 有效步长门控**：基于 `arXiv:2607.23711` 仅依赖预训练权重谱边界 $\bar{\theta}$ 的性质，在训练每 N 步极低开销估算当前适配器头奇异值 $\sigma_1(BA)$（幂迭代 3 步即得，耗时 $<0.5\%$），一旦某层逼近临界强度阈值 $s^\ast$，自动对**该层**施加平滑谱阻尼或微调有效学习率权重（而非一刀切降低全局 LR，保护尚未学饱的中段推理层继续吸收高秩数学知识）；
  3. **轻量化 `erank` 防塌缩正则（可选消融）**：若高秩适配器在蒸馏中期发生奇异值能量过度集中于 Rank-1~2（有效秩塌缩），加入极轻量的可微 Rényi-2 有效秩护栏惩罚，逼迫参数均匀分布在多个有用逻辑子方向上。
- **诚实可证伪门槛（严防自欺欺人）**：
  - 必须与 **充分独立调过 LR 的 `Vanilla LoRA`、`rsLoRA`、`PiSSA`、`Full-KD + WiSE-FT`** 同台对比；如果在相同训练预算与各自最优 LR 下，这套逐层谱门控未能稳定提升 **“目标任务得分 vs. 原通用能力遗忘代价”** 的 Pareto 前沿，则诚实收缩为诊断定律。

#### 突破点二：**`Zone-Weighted Skew / On-Policy LoRA Distillation`（位置切片感知偏斜蒸馏 + 竞争风险早停解耦）**
- **解决什么真痛点？**
  - 这是将我们主线最宝贵的 **`7-Zone` 发现** 与 2025–2026 **`DistiLLM-2 / DFT / CFT / DeepSeek-R1 1.5B`** 痛点无缝对接的绝佳抓手！
  - 在将强教师（尤其长 CoT / 复杂数学与代码轨迹）蒸馏给 `1.5B/1.7B` 低秩学生时，受限于低秩矩阵的有限表达通道，标准均匀权重的 KL 损失会被大量**表面格式与高置信过渡词（`FORMAT_ZONES`：前 3 词习惯、Markdown 换行分隔符、套话收尾）**抢走绝大多数梯度与有效秩容量（`FCR` 虚高），导致学生在关键逻辑分叉处（`Zone 2/3`）无力展开或发生过早收尾错判（`F_wrong(b)` 飙升）。
- **轻量、高收益的新算法设计（同样零推理开销）**：
  1. **轻量 `Zone-Aware` 梯度重标定（兼容离线 Skew-KL 与学生 On-Policy Rollout）**：结合 `DFT` 的概率防冲击思想与我们的 `7-Zone` 切片，对教师与学生高度一致的表面连接词/格式边界降低逆概率暴击与 KL 权重（防止低秩矩阵被表面习惯绑架），将有限的 LoRA 秩预算集中释放给 **逻辑枢轴词、符号推演与高熵决策点（`CONTENT_ZONES` + 高教师不确定性分叉位）**；
  2. **非对称目标协同（衔接 `DistiLLM-2`）**：在教师轨迹上用有界 `Skew-FKL` 温和灌入逻辑支架，在轻量学生自采样轨迹上用 `Zone-Aware Skew-RKL` 专门惩罚过早错误交卷（降低竞争风险曲线中的 $F_{\text{wrong}}(b)$）；
  3. **跨架构验证直接打到 2026 最新 `Qwen3.5` 混合架构**：同时在纯注意力（`Qwen3-1.7B-Base` / `OLMo-3` / `Llama-3-pruned-1B`）与 **`Qwen3.5` 混合线性注意力（`Gated DeltaNet + Full-Attn`）** 上检验这套 `Zone-Aware` 低秩蒸馏是否能显著拉开与均匀 KL 的帕累托前沿。
- **诚实可证伪门槛**：
  - 必须击败**等预算下的纯 `DFT + SFT`（一行代码强基线）**、**均匀 `Skew-KL`** 与 **独立调参 `Full-KD`**；且用 `Competing-Risks CIF` 与 `7-Zone` 的 `RSR`（推理支架保留率）证明涨分来自“减少早停错判与真正学进推演”，而不是把输出长度无脑拉长！

---

## 附录：给主舵手与 `LLM-Neo` 工程执行层的立即可用检查清单
1. **代码防雷**：在动卡前，先按 [01_astra_review.md](file:///Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/cli_reviews/01_astra_review.md) 修复 `trainer.py` 的 `logits[:, :-1]` 错位、`Transformers >= 4.51`（支持 `Qwen3/3.5`）、`BF16` 教师加载与 `FP32` 单次合并写回（防 85% 元素 BF16 ULP 冻结）。
2. **首要科学判定实验（决定论文定调）**：优先跑通 **“固定 `r=64, s=2` 锚点的 3 组乘子规则（`α=2r` / `rsLoRA` / 固定 `α`）× SFT vs. KD”** 最小切片，实测蒸馏目标是否真正改变了 LoRA 的 `Rank × LR` 缩放定律与有效秩 `erank` 分布。
3. **投稿落点前置确认**：如计划用本文满足清华研究生毕业要求，**本周内向所在院系教务老师确认最新版《TH-CPL 推荐列表》与《CCF 第七版（2026-03）》在本系的具体计分细则**（核实 `TACL`、`IEEE TNNLS`、`Pattern Recognition`、`KBS` 的当前认账等级，以及确认 `TMLR` 当前无 WoS/SCI 索引的定位），据此拍板首发 **`TACL` / `IEEE TNNLS` / `Pattern Recognition` / `KBS`** 还是双轨推进！
