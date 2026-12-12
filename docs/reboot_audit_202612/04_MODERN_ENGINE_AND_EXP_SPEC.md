# 新一代 `neo_modern/` 蒸馏引擎架构规格与重跑实验矩阵初稿

> **代码分支**：`/Users/yangrunming/Documents/work_space/LLM-Neo` 分支 `reboot/modern-neo-2027`（完全隔离于 `main` 分支与原有 `tests/draw_*.py` 图表文件）  
> **目标运行栈**：`torch>=2.5.0` + `transformers>=4.51.0` + `peft>=0.14.0` + `accelerate>=1.2.0` + `safetensors>=0.4.5` + `FlashAttention-2 / SDPA` + `bf16` + DDP/FSDP  
> **本地离线确定性单测**：`22/22 PASSED`（纯 CPU 合成张量与迷你模型实跑，耗时 `1.26s`，零大模型下载流量）

---

## 一、`neo_modern/` 模块化架构设计

目录结构：
```text
neo_modern/
├── __init__.py
├── requirements.txt        # 现代依赖 (transformers>=4.51.0, peft>=0.14.0, torch>=2.5.0)
├── losses.py               # 分块全词表零显存爆炸蒸馏损失 + GKD 在线采样 + 离线 Top-K
├── scaling.py              # 3 种锚定缩放律 + Same-Module Dense-KD + LoRA+ + FP32/WiSE-FT 导出
├── probes.py               # Token 级去偏 Linear CKA + 谱有效秩/入侵维度 + 生成视野与格式健康度
├── train_kd.py             # EOS 完整性校验数据流 + 全局 token 归一训练主循环 + 周期留出探针
├── eval_harness.py         # 纯文本 few-shot / chat 严格分轨评测 + vLLM 包装 + 配对 Bootstrap
└── tests/
    └── test_invariants.py  # 7 大数学与工程不变量确定性单测套件 (22 cases)
```

### 1. `neo_modern/losses.py` — 分块全词表蒸馏损失引擎
- **严格 CausalLM 1-Token 移位对齐**：默认 `shift_inputs=True`，对齐 `student_logits[:, :-1, :]`、`teacher_logits[:, :-1, :]` 与 `labels[:, 1:]`，过滤 `valid_mask = shift_labels.ne(-100)`，确保首个回答 token 计入、越界末尾位置绝不计入。
- **Chunked Vocabulary Divergence（分块词表计算）**：沿有效 token 维按 `chunk_size`（默认 `512`）分块转为 `fp32` 计算精确全词表损失，彻底消除 `V=151,936` 时 `[B, T, V]` fp32 张量导致的 `8–12 GB` 显存尖峰：
  - `ce`：标准交叉熵
  - `fkl`（Forward KL）：$D_{\text{KL}}(p_T \| p_S)$
  - `rkl`（Reverse KL）：$D_{\text{KL}}(p_S \| p_T)$，**完整保留学生概率 $q$ 与 $\log q$ 的双路径梯度**（绝不误 detach $q$）
  - `skl`（DistiLLM Skew KL）：$D_{\text{KL}}(p_T \| \beta p_T + (1-\beta) p_S)$，使用数值稳定的 `torch.logaddexp`
  - `srkl`（DistiLLM-2 Reverse Skew KL）：$D_{\text{KL}}(p_S \| (1-\beta) p_T + \beta p_S)$，同样使用 `torch.logaddexp` 且完整保留 $q$ 梯度
  - `jsd`（广义 Jensen-Shannon 散度，用于 GKD）：$\beta D_{\text{KL}}(p_T \| m) + (1-\beta) D_{\text{KL}}(p_S \| m)$
  - 软目标散度严格乘 $T^2$，使 $T \to \infty$ 时梯度自然收敛到无量纲 logit matching 极限。
- **全局有效 Token 归一化（消除梯度累积长度偏差）**：支持传入步级总有效 token 数 `total_valid_tokens_in_step`（配合 `train_kd.py` 的跨微批次 + DDP `all_reduce` 计数），使短微批次与长微批次梯度贡献严格等比例；遇到全 `-100` 空微批次优雅返回 `0.0 * student_logits.sum()`，保持 DDP autograd 图不断裂且零 `NaN`。
- **教师零冗余与多模式支持**：
  - `prepare_teacher_inputs` 剔除 `labels` 等训练键，省去教师内部白算一次全词表 CrossEntropyLoss；
  - `compute_offline_topk_kd_loss` 支持离线预缓存教师 Top-$K$ 分布 + 尾桶概率；
  - `build_on_policy_rollout_batch` 支持 GKD 混合学生自采样前缀 + 教师在线打分。

### 2. `neo_modern/scaling.py` — 统一低秩缩放律与公平基线控制器
- **参考点锚定公式（默认 $r_0 = 64, s_0 = 2.0$）**：
  - `alpha_2r`：$s(r) = s_0$（`lora_alpha = s_0 * r`, `use_rslora=False`）
  - `rslora`：$s(r) = s_0 \sqrt{r_0 / r}$（`lora_alpha = s_0 * sqrt(r_0) = 16`, `use_rslora=True`）
  - `fixed_alpha`：$s(r) = s_0 (r_0 / r)$（`lora_alpha = s_0 * r_0 = 128`, `use_rslora=False`）
  - 三者在 $r = r_0 = 64$ 处精确重合于同一点 $s(64) = 2.0$；`verify_lora_scaling()` 在包裹模型后逐层断言实际 `module.scaling[adapter] == expected_scaling`（误差 `< 1e-7`）。
- **公平对比基线**：提供 `configure_same_module_dense_kd()`（仅解冻与 LoRA 完全同名的线性投影权重，隔离“模块范围不同”混淆变量）与 `configure_full_kd()`。
- **精准 `LoRA+` 分组**：`build_optimizer_param_groups()` 将 `lora_B` 分配给 `base_lr * loraplus_lr_ratio`，`lora_A` 分配给 `base_lr`，并把 1D 参数（如 DoRA `lora_magnitude_vector`、bias、norm）隔离回 `base_lr`（`weight_decay=0`），修复旧版错把 1D 参数乘以 `loraplus_lr_ratio` 的漏洞。
- **FP32 精确合并 + `WiSE-FT` 插值导出**：`wise_ft_merge_state_dict` 与 `export_wise_ft_model` 在 `fp32` 下完成 $W_0 + \lambda \cdot \Delta W$（支持 LoRA/DoRA `B @ A` 与 Full/Dense `W_1 - W_0`），最后一次性转回 `bf16` 保存 `.safetensors`，供原生 `vLLM` 零偏差评测。

### 3. `neo_modern/probes.py` — 无偏几何、谱与生成健康探针
- **Token-level Debiased Linear CKA**：
  - 在 `float64`（关闭 `autocast`）下实现 Song et al. / Kornblith et al. 无偏 HSIC 估计器，同时内置特征空间 $O(n(d_S^2+d_T^2+d_Sd_T))$ 与零对角 U-centered Gram 空间 $O(n^2(d_S+d_T))$ 两条等价路径并按 $n$ 与 $\max(d_S, d_T)$ 自动择优；
  - 彻底删除旧版毫无物理意义的随机投影 `NMSE` 与复合指标 `D`；
  - 通过 `map_relative_layers()` 排除层 0 embedding，按相对深度匹配不同层数师生；
  - 提供 `block_bootstrap_cka()` 按**序列**重采样构造置信区间，消除序列内 token 自相关偏差。
- **权重增量谱探针 (`compute_weight_delta_spectrum`)**：计算 $\Delta W$ 的 Frobenius 范数、谱范数、稳定秩、Roy & Vetterli 香农谱熵有效秩 $\text{erank}(\Delta W) = \exp(-\sum_i \tilde{\sigma}_i \ln \tilde{\sigma}_i)$，以及与基座主奇异子空间的能量重合度和 Intruder Dimension 最大余弦相似度。
- **生成视野与格式健康探针 (`compute_horizon_and_format_health`)**：独立统计回答长度均值/中位数/P90、`EOS` 自然停止率、`max_tokens` 截断率、空输出率、尾部循环复读率与解析失败率。

### 4. `neo_modern/train_kd.py` & `neo_modern/eval_harness.py`
- **EOS 完整性校验 (`tokenize_and_validate_sft_examples`)**：针对 `cutoff_len` 显式提供 `drop`（长推理链默认丢弃超长样本防无 EOS 污染）、`preserve_eos`（保留末尾 `eos_token_id`）与 `warn_only`，并输出 `dataset_integrity.json` 报告。
- **低显存定期探针机制**：日常训练步关闭 `output_hidden_states`（省 ~20% 激活显存）；每 `eval_probe_every` 步在固定小留出集上同步记录 `probe/ce`、`probe/kd` 与 `probe/cka_mean`。
- **分轨评测与统计检验**：`eval_harness.py` 强制区分 `plain_fewshot`（公平测 `Orig Base` 与各蒸馏臂）与 `chat_template`，内置 `paired_bootstrap_diff`、`spearman_rank_correlation` 与 `topk_hit_rate`（用于客观检验 Token-CKA 相比 Validation KL 是否真正具备早期选参超额价值）。

---

## 二、确定性单元测试实跑报告

执行命令：
```bash
PYTHONPATH=/Users/yangrunming/Documents/work_space/LLM-Neo \
  uv run --offline --python 3.12 --with torch --with transformers --with safetensors --with pytest \
  pytest -v /Users/yangrunming/Documents/work_space/LLM-Neo/neo_modern/tests/test_invariants.py
```
实跑结果：**`22 passed in 1.26s`**（`torch 2.15.0`, `transformers 5.25.0`, `safetensors 0.8.0`）：
1. `test_causallm_1_token_shift_alignment` — 验证首个回答 token 含梯度、末尾越界位置零梯度、与逐 token 手算基准一致 (`< 1e-6`)。
2. `test_chunked_divergence_forward_and_student_grad[{1,3,7} × {fkl,rkl,skl,srkl,jsd}]`（15 组）— 验证分块前向值及**反向学生梯度**与未分块基准误差 `< 1e-6`，并用有限差分证实 `rkl/skl/srkl` 未误 detach 学生概率 $q$。
3. `test_chunked_divergence_bf16_stability_and_teacher_input_strip` — 验证大激活 `bf16` 数值稳定无 `NaN/Inf` 且教师输入已剥离 `labels`。
4. `test_gradient_accumulation_global_token_normalization_with_empty_microbatch` — 验证微批次有效 token 数不等（`2, 0, 11, 5`，含全 `-100` 空微批次）时，累积梯度与大 batch 一次性反传误差 `< 1e-6`。
5. `test_temperature_squared_logit_matching_limit` — 验证 $T=1000$ 时 $T^2$ 软损失梯度收敛至理论中心化 logit 差极限。
6. `test_scaling_rules_consistency_and_loraplus_groups` — 验证 3 种缩放规则在 $r=64$ 精确交汇于 $s=2.0$，覆盖 $r \in \{8,64,256,512\}$ 与乘子断言失败检查、`LoRA+` 不误伤 1D 参数及 `Same-Module Dense-KD` 参数隔离。
7. `test_debiased_linear_cka_invariants_and_unbiasedness` & `test_fp32_wise_ft_merge_spectral_and_eos_integrity` — 验证特征/Gram 两种去偏 CKA 差 `< 1e-11`、正交旋转不变、$d \gg n$（$16 \times 512$）独立噪声均值接近 `0`（有偏 CKA 虚高 `> 0.5`）、`WiSE-FT` $\lambda \in \{0, 0.5, 1\}$、有效秩 $\text{erank}=4.0$ 及 EOS 截断校验。

---

## 三、全重跑实验矩阵初稿（面向 `TMLR` 投稿，~30 GPU-Hours 精打细算版）

综合 `Astra-6.3` 与 `Opus-5.5` 外审意见，彻底放弃“旧表修补”与预设胜利叙事，围绕**核心可证伪问题**：
> *“在对齐参考乘子与独立调参的条件下，知识蒸馏（以及从 Forward KL 到 Skew/Reverse KL 的目标切换）是否改变 LoRA 的 Rank–LR 缩放规律？Token 级去偏 CKA 相比同步 Validation KL 能否更早预测最终能力前沿？”*

### 阶段一：验证性 3×3 缩放律截面（先跑！决定主叙事，~10–12 卡时）
- **师生对**：`Qwen3-8B -> Qwen3-1.7B-Base`（非思考模式或 `cutoff_len=4096` 保 100% EOS；规避 Llama-3.2-1B 预训练已混入 3.1 logits 的质疑）
- **核心截面**：$r \in \{8, 64, 512\} \times \text{Scaling} \in \{\text{alpha\_2r}, \text{rslora}, \text{fixed\_alpha}\} \times 3 \text{ LRs}$ + 同轨迹 `SeqKD (CE-only)` 对照 + `Same-Module Dense-KD` / `Full-KD` 独立 3 档 LR + `WiSE-FT` ($\lambda \in \{0.3, 0.7, 1.0\}$)。
- **判定准绳**：若三套缩放规则画在等效步长轴上坍缩为同一条曲线，即如实报告缩放规律在 KD 中不变；若因分布支撑差异出现系统偏离，则以实证偏离作为核心发现。

### 阶段二：目标 × 参数化主表与跨家族复验（~12–15 卡时）
- **2×3 交互主表（`Qwen3-8B -> Qwen3-1.7B-Base`）**：`Objective ∈ {CE, FKL, RKL, SKL}` × `Param ∈ {LoRA r=64, LoRA r=256, Same-Module Dense-KD, Full-KD}`，核心 3 格跑 **3 seeds** + **配对 Bootstrap 95% CI**。
- **次家族与剪枝恢复复验**：`Llama-3.1-8B-Instruct -> Llama-3.2-1B-Base`（显式标注为再蒸馏设定）及剪枝恢复 `Llama-3-pruned-1B`（单种子 + 主表对齐），另加 1 个附录格验证 `LoRA+` / `DoRA`。
- **统一评测协议**：全部以 FP32 精确合并为 `bf16` 后用原生 `vLLM` 在 **纯文本 few-shot** 协议下统一评测（`Orig Base` 永远第 1 行），同时报告：
  - General（`MMLU` / `ARC-C` 对数似然 + 生成解析率）
  - Math（`GSM8K`、`MATH-500`）
  - Code（`HumanEval+`、`MBPP+`）
  - Horizon & Format Health（`EOS` 停止率、`max_tokens` 截断率、解析失败率）

### 阶段三：机理与边界诊断（~3–5 卡时）
1. **探针预测力头对头检验**：在阶段一/二所有训练点上同步记录早期 `probe/cka_mean` 与同一步 `probe/kd` / `probe/ce`，统计两者与最终下游均分的 **Spearman 相关系数与 Top-3 命中率**。
2. **谱有效秩与 Intruder Dimension 剖析**：对代表性 `(r, LR)` 与 `Full-KD / Dense-KD` 检查 $\Delta W$ 的 $\text{erank}$、稳定秩与基座奇异子空间对齐度，在匹配 $\|\Delta W\|_F$ 与验证 KL 后检验高秩是否仍有独特表征优势。
3. **旧版边界 `2×2` 小对照（附录）**：`Base vs. Instruct` × `512 截断 vs. 2048 完整 EOS`，以可控对照解释旧版分歧。
