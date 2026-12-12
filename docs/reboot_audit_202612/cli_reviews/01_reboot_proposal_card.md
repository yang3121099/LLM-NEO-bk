# `LLM-Neo` 重启专线 · Stage-0 资产审计、新主线架构与最小补齐实验方案草案（供 `Astra-6.3 @ xhigh` 多子代理红队审阅与文献检索）

## 1. 本地代码与数据资产独立核查发现（已锁定 4 个必修代码硬伤 + 1 个历史数据悬案）

1. **`trainer.py` 蒸馏损失的 2 个实现隐患**：
   - **隐患 A（CausalLM 错位 1 token）**：`src/llamafactory/train/sft/trainer.py:129-136` 直接用 `mask = labels.ne(-100)` 索引未移位的 `logits`（`[B, T, V]`），漏掉了回答的第 1 个 token（由 `logits[:, L_prompt-1, :]` 预测），却多算入了序列末尾 `EOS` 之后的越界位置 `logits[:, T-1, :]`；且缺少温度系数 $T^2$ 梯度缩放。修复仅需改为对齐 `logits[:, :-1, :]` 与 `labels[:, 1:]`。
   - **隐患 B（教师硬编码 `.half()` 与单卡 `.to(device)`）**：第 `85-88` 行强转 `fp16` 在 `Qwen3 / Llama-3` 大词表 logit 下易溢出，应统一为 `bf16` 并支持与学生同卡驻留或离线预缓存 top-$K$ / 在线 `torch.inference_mode()`。
2. **`hidden_divergence.py` 表征监控器的 3 个致命统计/工程 Bug（直接用必翻车，修好就是王牌）**：
   - **Bug 1（`bf16` vs `fp32` 静默异常跳过）**：`proj_S / proj_T` 默认 `float32` Linear，输入 `hidden_states` 为 `bf16/fp16`，前向必抛 dtype 错误并被 `trainer.py:160` 的 `try...except` 静默吞掉！
   - **Bug 2（独立随机投影下算 `NMSE` 无物理意义）**：`proj_S` 与 `proj_T` 是两个独立未固定种子的随机矩阵，即使 $d_S = d_T$ 也在完全不同的随机坐标系下做逐元素 `MSE`，测出的是随机正交基旋转噪声而非师生表征差异！修复：当 $d_S \neq d_T$ 时，**只用 CKA（对正交旋转不变，若降维则固定种子正交随机投影 JL-lemma 保内积）**；若测层间方向对齐，改用无投影的奇异空间主角度或 Procrustes / Centered Cosine Kernel Alignment。
   - **Bug 3（`per_device_batch_size=1` 时序列池化 CKA 恒为 `0`）**：`llama3_neo.yaml` 中单卡 `batch_size=1`，对 `[B=1, D]` 做 `X - X.mean(0)` 恒得零矩阵，`linear_cka` 恒返回 `0.0`！修复：必须在**有效回答 token 维度 `[N_valid_tokens, D]`**（单步即有 `512~2048` 个配对 token 表征点！）上计算去偏（Unbiased HSIC / debiased CKA, Song et al. / Kornblith et al.）表征相似度！
3. **`31×16` `Rank × LR` 历史表的列名错位已 100% 破案**：
   - 核对只读目录 `rummyyang_0618/Llamafactory/Shadow/src/parse_eval_logs_0322_all.py:788-796` 的 `column_order` 与各列数值分母（`C07=44/164=0.2683` HumanEval、`C08=162/500=0.3240` MBPP、`C11=183/378=0.4841` EvalPlus Sanitized MBPP+、`C12=51/198=0.2576` GPQA-Diamond、`C14=301/1187=0.2536` Minerva-Algebra），确证是因为导出时 `Ratio` 空列未写表头、`Ckpt` 空列留在 `arc_challenge` 下导致 `C01..C16` 整体右移一格，且完美解释了为什么 `MBPP+`（378 题清洗集）数值高于原始 `MBPP`（500 题含噪集）。

---

## 2. 拟推荐的目标投稿去处与自洽主线架构（零外部 `Shadow-FT` 嫁接依赖）

### A. 投稿去处分级建议
- **首选推荐：`TMLR` (Transactions on Machine Learning Research)**（滚动投稿、双盲公开审稿 4–6 周返修、明确鼓励严谨实证缩放规律 / 负结果与适用边界分析 / 现成方法深度机理重审，彻底避开 NLP 短文审稿人“LoRA+KD 不新颖”的条件反射偏见；录用后含金量稳健且可冲 J2C）。
- **备选 1（主流 NLP 会议 8 页长文）：`EMNLP Findings` / `ARR -> Findings`**（补齐 `MiniLLM / DistiLLM / GKD` 三类现代 KL 目标后，正面回应原 ARR 3 位审稿人的全部诉求）。
- **备选 2（最快短文落袋 4+1 页）：`ICASSP`（已有现成 `spconf` 模板）或期刊长文 `IEEE TASLP`**（若想用最小 ~15 卡时快速结项可选 `ICASSP`，但 `31×16` 能力前沿 + `HiddenDivergence` 放 4 页太挤，`TMLR` 最舒展）。

### B. 全新论文自洽叙事主线（完全从 `Base / Pruned-Base` 学生出发！）
- **暂定新题方向**：*Low-Rank Knowledge Distillation Revisited: Objective Choice, Rank–Learning Rate Scaling, and Capability Frontiers in LLM Compression*
- **四幕自洽逻辑（不借用任何 `Shadow-FT` 嫁接）**：
  1. **第一幕（破除误区 & 真实刚需）**：在真实的工业压缩主战场——**`Teacher -> Base Student` 与 `Teacher -> Structurally Pruned Base Student`**（如 `Llama-3.1-8B -> Llama-3.2-1B-Base / Llama-3-pruned-1B` 及跨家族 `Qwen3-8B -> Qwen3-1.7B-Base`，辅以 `Minitron-4B-Base` 显存防 OOM 实测）中，全参数 KD 显存翻倍（`>230 GB` OOM），而常规默认低秩（`r=8/16`）与旧离线 `Forward KL` 严重限制知识迁移。
  2. **第二幕（现代蒸馏目标 × 低秩参数化正交增益）**：在同一学生框架下系统横评 **`Forward KL` vs `Reverse KL` vs `Skew KL (DistiLLM)`**（配合完整长上下文 `cutoff_len=2048/4096` 与教师生成轨迹 vs 离线轨迹），揭示低秩学生与**有界偏斜散度（Skew KL）**天然互补：既避免 `Forward KL` 在低容量子空间内的均值摊平（mode-averaging），又抑制纯 `Reverse KL` 在大步长下的模式坍缩。
  3. **第三幕（核心科学贡献：`Rank × LR` 耦合脊线与跨学科能力前沿）**：在平坦的 `Base / Pruned-Base` 学生上展示清晰的 **`Rank × LR` 高分脊线与能力分化**（常识保留只需低秩 `r=16~32`，代码与数学推理需要高秩 `r=128~512` 配低学习率），并与 **`rsLoRA`（对齐参考秩乘子）、`LoRA+`、`MoSLoRA`** 以及**独立搜索 LR + `WiSE-FT` 权重插值的 `Full-KD` / 同模块 Dense-KD** 做严格公平的能力前沿对比，拆解高 `Rank × 高 LR` 下“自由生成格式/代码先归零、选择题 log-prob 仍非零”的结构性退化机理。
  4. **第四幕（两颗点睛机理诊断：Token 级去偏 `CKA` 表征探针 & `Base vs. Aligned Student` 边界解释）**：
     - 用修复后的 Token 级去偏 `HiddenDivergence (Debiased Token-CKA)` 证明沿最优 `(Rank, LR)` 脊线学生的中间层表征最快对齐教师，可作为早期零评测选参信号；
     - 用 1 组轻量对照正面解释**“为什么旧版在已被官方蒸馏且对齐过的 `Instruct` 学生 + 短截断离线数据上涨分微弱且规律破碎”**（表征排斥与长度/EOS 视野压缩），自己划清方法适用边界！

---

## 3. 最小高性价比补齐实验清单草案（供 Astra 严格挑刺与核算卡时）

1. **可直接复用/零训练成本重整的既有资产（0 卡时）**：
   - `Minitron-4B-Width-Base` 全参 KD OOM (`>231G`) vs `LLM-Neo ZeRO-1/2 (212G)` 显存/吞吐硬表（补写精确硬件配置说明）；
   - `31×16` 既有探索网格的严谨列映射复算与探索性分析（仅作附录/前期动机线索，正式主表必须在统一新协议下重跑确认！）。
2. **核心必跑新实验（全部 `cutoff_len=2048` 保完整 EOS，FP32 精确合并后原生 vLLM + `lm-eval` 统一评测）**：
   - **Block 1（现代 KD 目标 × 参数化主表，2 对跨家族 Base + 1 个剪枝恢复）**：
     - 师生对：`① Llama-3.1-8B-Instruct -> Llama-3.2-1B-Base`、`② Llama-3.1-8B-Instruct -> Llama-3-pruned-1B`、`③ Qwen3-8B -> Qwen3-1.7B-Base`（补齐原稿只有 Llama 家族的短板！）。
     - 对比臂：`Orig Student`（永远第 1 行）、`Teacher`、`Full-SFT`（独立扫 4 档 LR）、`LoRA-SFT`、`Full-KD (Forward / Skew KL + WiSE-FT 插值，独立扫 4 档 LR)`、`LLM-Neo (Forward KL / Reverse KL / Skew KL)` + 变体 `rsLoRA / LoRA+ / MoSLoRA`。核心配置跑 **3 seeds**。
   - **Block 2（Base 学生上的干净 `Rank × LR × Scaling` 能力前沿网格）**：
     - 在 `Llama-3.2-1B-Base`（`Skew-KL` 教师生成 10k 无截断高质量样本）上跑 `Rank ∈ {8, 32, 64, 128, 256, 512} × LR ∈ {2e-5, 5e-5, 1e-4, 2e-4, 5e-4}`（30 点：`alpha=2r` 普通 LoRA vs 在 `r=64` 对齐乘子的 `rsLoRA` 关键截面 12 点），记录每步 **Token-level Debiased CKA**，评测 **General (MMLU-Pro, ARC-C, PIQA, BBH) + Math (GSM8K, MATH-500) + Code (HumanEval+, MBPP+) + Format/Parse 失败率**。
   - **Block 3（点睛边界对照：`Base` vs `Instruct` 学生 & `512` 截断 vs `2048` 完整轨迹，6 组轻量实验）**：
     - 直接用 6 个小实验把旧版 ACL 短文涨分微弱（`+0.31`）的原因变成论文 §5.3 的漂亮机理诊断结论！

---

## 请 `Astra-6.3 @ xhigh`（允许派生多个只读次级 subagent 并行工作）协助完成的 3 项任务：
1. **文献检索（Subagent 1）**：检索 2024–2026 年关于 **Parameter-Efficient / Low-Rank Knowledge Distillation for LLMs**（有没有撞车论文？各自的切入点是什么，我们如何做出鲜明差异化？）以及 **LoRA Rank–LR Scaling / Capability Frontier**（如 `rsLoRA`, `LoRA+`, `LoRA-Pro`, `LoRA Learns Less`, `LoRA Without Regret`, `DistiLLM-2` 等）必须对标的关键文献。
2. **代码与数学公式红队（Subagent 2）**：核查 `LLM-Neo/src/llamafactory/train/sft/trainer.py` 与 `hidden_divergence.py`，确认上述 5 个代码/统计 Bug 诊断是否准确、还有无遗漏（例如 `Reverse KL` / `Skew KL` / `On-Policy or Teacher-Generated` 在词表大小一致 vs 不一致、温度 $T$、top-$K$ 截断或全词表 log-sum-exp 下的精确无偏写法，以及跨维度师生 $d_S \neq d_T$ 时 Token-level Debiased Linear CKA 的精确 $O(N D^2)$ 或特征空间公式）。
3. **投稿去处与最小实验方案挑刺（本体统合）**：客观评估 `TMLR` vs `EMNLP Findings` vs `ICASSP` vs `TASLP` 的利弊，指出我们上述实验清单里**最容易被审稿人攻击的薄弱点**（例如 `Llama-3.2-1B-Base` 本身预训练时也用过 Llama-3.1 logits 剪枝蒸馏，是否必须强调 `Qwen3-8B -> Qwen3-1.7B-Base` / `SmolLM2` / `Llama-3-pruned-1B` 来避嫌？`Base` 学生没学过 chat template 时如何公平测 `Orig Base` vs 蒸馏后模型？），并给出最精炼的卡时优化建议。
