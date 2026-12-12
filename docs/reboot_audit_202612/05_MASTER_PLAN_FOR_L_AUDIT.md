# `LLM-Neo` 2027 彻底重构总方案书（L 级双外审修订定稿版）

> **基本原则（100% 零旧数据复用，一切从零在现代引擎重跑）**：
> - **零旧表复用**：旧稿 `Table 3 / Table 4`、`31×16` 网格及旧 `Minitron-4B` 表格均不复用，所有主表与显存/吞吐曲线均由唯一 `run_id` 清单从零实测生成。
> - **代码基线**：`/Users/yangrunming/Documents/work_space/LLM-Neo` 分支 `reboot/modern-neo-2027` 下的 `neo_modern/`（支持 `torch>=2.5.0`, `transformers>=4.51.0` [注：`Qwen3.5` 混合架构需 `transformers>=5.2`], `peft>=0.14.0`, `bf16`, `FlashAttention-2 / SDPA`, DDP/FSDP）。
> - **可证伪核心科学问题**：
>   1. *在统一数据集、每 run 固定 token 预算、固定锚点 $(r_0=64, s_0=2)$ 对齐三类缩放规则（`alpha_2r` / `rsLoRA` / `fixed_alpha`）且各自充分搜索学习率后，离线知识蒸馏（`FKL / RKL / SKL / SRKL`）相对同轨迹 `SeqKD (CE)` 是否真正改变 LoRA 的 Rank–LR 缩放指数与分科有效秩需求？*
>   2. *在零额外推理开销下，逐层 `Intruder-Threshold` 谱软阻尼（方法 A）与 `7-Zone` 位置感知 KL 重加权（方法 B）能否在与等预算强基线同台公平较量中稳定推进“目标任务增益 vs. 通用能力保留”的 Pareto 前沿？*

---

## 一、清华毕业友好型高水平期刊定位（L 级核实修订版）

> **核实声明（2026-12-12）**：已结合 CCF 官网人工智能目录、CCF 第七版变动清单（2026-03-31 发布）及中科院分区停更公告（2026-03-27 声明 2025 版为最终版）完成外部核验。公开 2019 版《TH-CPL》将 `TACL / TNNLS / Pattern Recognition` 均列 B 类；具体毕业积分门槛须以所在院系及入学年份《学位授予实施细则》和最新教务处红头文件为准，不在此作积分保票。

| 候选期刊 | CCF 目录定位（已核实） | SCI / 中科院 2025 最终版 | 审稿周期与关键投稿规则 | 推荐战略定位（严格串行，拒斥双投/切香肠） |
| :--- | :--- | :--- | :--- | :--- |
| **`TACL`** | **CCF-B**（第七版未升 A） | JCR Q1 / 中科院 2 区 | 每月滚动；一审 6–8 周（常含结果 `(c)` 拒稿重投），总周期常达 **6–10+ 个月**；初稿正文上限 **10 页**；近 9 个月 ARR/ACL 系投稿冷却规则需自查 | **第一顺位串行首发（叙事立在“语言模型推理蒸馏机理”）**。如被拒且获 `(c)` 或大修意见，优先返修或扩写转投下一顺位。 |
| **`IEEE TNNLS`** | **CCF-B**（第七版未升 A） | **中科院 1 区 Top** | 一审约 2–3+ 个月，实操总周期按 **8–12 个月** 倒排；常规页数无版面费 | **工科/SCI 1 区 Top 主力双保险**（若 `TACL` 未中或更偏重谱阻尼优化/缩放动力学，直接扩写升级投 `TNNLS`）。 |
| **`Pattern Recognition`** | **CCF-B** | **中科院 1 区 Top** | 一审约 2.5–3.5 个月，总周期 **5–8 个月**；订阅免费 | **表征几何主攻备选**（以去偏 Token-CKA、奇异谱与入侵维度几何为主轴，避开纯工程调包味）。 |
| **`KBS`** | **CCF-C**（第七版未升 B） | **中科院 1 区 Top** | 周期相对较快（3–6 个月） | **仅作不卡 CCF A/B 院系的 1 区保底**；若院系强卡 CCF B 及以上则不作为主力。 |
| **`TMLR`** | **未入 CCF 目录** | **无 WoS SCIE/ESCI**（2025-01 入 Scopus Q2 & DOAJ） | OpenReview 约 2–4 个月（9 周为目标非保证）；免费 | 仅适合独立纯学术定权或负结果归档，**不可单押满足清华 SCI/CCF 毕业条件**；不得与 `TNNLS/PR` 重叠一稿多投。 |

---

## 二、预注册实验协议与两阶段预算规划（防漏洞定稿）

### 0. 严格预注册清单（开跑前冻结，杜绝事后挑数）
1. **分科训练语料与每 Run 固定 Token 预算**：
   - 分科数据集切分为明确比例的三大独立子池：**General（通用指令/常识）**、**Math（长链数学推演）**、**Code（Python/算法生成）**，每个子池固定 **20M 非填充训练 tokens/run**（并先通过 `pilot` 实测吞吐与截断率）。
   - 记录并固化每批数据的 `dataset_sha256`、`run_id`、`git_rev`、教师模型 `revision` 与推理模式（主实验固定为 **非思考模式** 以控制 4096 窗口内的自然 EOS 率；长思考模式单列扩展对照）。
2. **数据截断透明披露**：采用 `cutoff_len=4096`，同时输出 `dataset_integrity.json` 报告 **原生完答率 (`native_eos_examples`)、截断丢弃率 (`dropped_examples`)**，并按题目难度分层审计，防止“drop 选择偏差”。
3. **词表对齐红线**：仅同词表师生（如 `Qwen3-8B -> Qwen3-1.7B-Base`，词表 `151,936` 且校验 token-ID 映射与停止符集合）允许计算逐 token `FKL / RKL / SKL / SRKL`；异构词表（如 `DeepSeek-R1-Distill-Qwen-7B` 152,064 -> `Qwen3-1.7B-Base` 151,936，或 `Minitron-4B` 256,000）**强制使用文本 `SeqKD (CE)`**（或另做严格验证的共享词表映射）。`Qwen3.5` 混合注意力切片（`Gated DeltaNet` 需覆盖 `in_proj_qkv/z/b/a, out_proj`，`transformers>=5.2`）采用 **同族 `Qwen3.5` 师生对**，不跨分词器混蒸。

### 1. 两阶段算力预算：先跑 `32 GPU-h` Stage-1 Pilot，再按信号批准 `80–110 GPU-h` 全矩阵

| 阶段 | 预算上限 | 实验内容与严格控制设计 | 关键决策输出 |
| :--- | :--- | :--- | :--- |
| **Stage-1 Pilot** *(先导可证伪门禁)* | **~32 GPU-h** *(1–2×H200)* | ① 10 分钟吞吐/显存定标（含 `Qwen3-8B -> Qwen3-4B-Base` 50 步 CUDA 峰值显存/吞吐曲线）；<br>② **完整交叉缩放网格（`Qwen3-8B -> Qwen3-1.7B-Base`）**：**5 秩** $r \in \{8, 32, 64, 128, 512\}$ × **5 档 LR**（确认最优点落在网格内部，边界触顶则外扩）× **3 规则**（`alpha_2r` / `rsLoRA α=16` / `fixed_alpha α=128`，以 `r=64` 共有交点作复现校验）× **双目标**（`SeqKD CE` 与离线 `Skew-KL` 在**完全相同网格**对比！），加 `Full-KD + WiSE-FT` 与 `Same-Module Dense-KD + WiSE-FT` 独立 5 档 LR（**FP32 主权重 + BF16 混合精度前向**）；<br>③ 同步按等训练点记录 `probe/ce`、`probe/kd` 与 `probe/cka_mean`（jackknife 置信区间）。 | 判定 KD 相对 SFT 是否真正改变 Rank–LR 缩放指数、高秩与低秩的能力分化是否超过缩放假象，以及实测全矩阵所需准确卡时。 |
| **Stage-2 主表与方法消融** *(视 Stage-1 放行)* | **~45–55 GPU-h** | ① 目标 × 参数化交互表（`CE / FKL / RKL / SKL / On-Policy GKD` × `{rsLoRA, PiSSA, DoRA, LoRA+, Dense-KD, Full-KD}`，**LoRA 亦配均匀 `WiSE-FT` 缩放 $\alpha$**，加 `Qwen3-1.7B` 官方后训练基线行）；核心单元跑 **3 seeds**（覆盖训练种子方差 + 题目配对 Bootstrap）；<br>② **方法 A（精确 $r \times r$ $\sigma_1(BA)$ 逐层谱软阻尼）**对照：`arXiv:2607.23711` `spike-budgeted LoRA`、`PiSSA`、等范数全局阻尼、随机层阻尼与独立重调 LR 的阻尼组（预注册 `bulk_edge_theta` 与 $\varepsilon=10^{-3}$）；<br>③ **方法 B（`7-Zone` 单标量 $w_{\text{fmt}}=0.5$，在独立 dev 选定后冻结）**对照：原式 `DFT`（$\text{stopgrad}(p_\theta(y)) \cdot \text{CE}$）、均匀 `SKL`、随机 token 权重置乱、教师高熵 top-k% 加权，且在在策轨迹上按来源分派（教师用 `SKL`、学生 rollout 用 `SRKL` 并重新标注）。 | 严格检验方法 A/B 是否通过各自非劣容限与 Pareto 支配门禁；未通过则诚实降级为诊断分析。 |
| **Stage-3 跨家族 & Stage-4 全协议评测** | **~25–30 GPU-h** | ① `Llama-3.1-8B-Instruct -> Llama-3-pruned-1B`（3 seeds 验证剪枝恢复）+ `OLMo-2/3` 同族复验 + `Qwen3.5`（`Gated DeltaNet`）架构切片（`transformers>=5.2`）；<br>② 全部重要模型及 `WiSE-FT` ($\lambda \in \{0.25, 0.5, 0.75, 1.0\}$) 经 FP32 精确合并后用原生 `vLLM` 统一评测：`MMLU / ARC-C`（条件对数似然 `score_mcq_loglikelihood` + 解析率）、`GSM8K / MATH-500`、`HumanEval+ / MBPP+` 沙箱执行，及宽预算 `Competing-Risks CIF`（要求 `F_correct↑` 且 `F_wrong↓` 且格式解析率与截断率 $S_{\text{open}}$ 不劣）。 | 产出可直投 `TACL / TNNLS / PR` 的全套零污染主表与机理图谱。 |
