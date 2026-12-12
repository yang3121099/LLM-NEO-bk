# Stage-3 & Stage-4 双 CLI (`Astra-6.3` + `Opus-5.5`) `L` 级全量外审与逐条修复台账

> **审计记录日期**：2026-12-12（严守只读边界，全程未调用 `Fable` CLI）  
> **外审输入原件**：
> - [02_astra_L_review.md](file:///Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/cli_reviews/02_astra_L_review.md)（`gpt-6.3-astra @ ultra`, `multi_agent_v2`, 510.8s, 4 并行子代理）
> - [02_opus55_L_code_audit.md](file:///Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/cli_reviews/02_opus55_L_code_audit.md)（`claude-opus-5-5`, 236.6s, 逐行代码与边界漏洞审计）
> - [02_opus55_L_plan_and_journal_audit.md](file:///Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/cli_reviews/02_opus55_L_plan_and_journal_audit.md)（`claude-opus-5-5`, 236.7s, 联网核查 2026 期刊与方案证伪门禁）
> **修复验证结果**：`neo_modern/tests/test_invariants.py` **27/27 确定性单测与端到端回归测试全部通过（6.66s）**。

---

## 一、代码层 P0 / P1 / P2 逐条修复台账（`neo_modern/*.py`）

| 编号 | 级别 | 外审发现来源与代码位置 | 真实缺陷描述 | 实装修复方案 & 回归单测验证 |
|---|---|---|---|---|
| **C-01** | **P0** | Astra #1 / Opus #1<br>`train_kd.py:452-460` | Epoch 末尾不满 `grad_accum_steps` 的残余 micro-batch 被直接丢弃；`ceil` 计划步数与实际 `floor` 步数不一致，导致最后一次 probe 永不执行、短数据集 0 步更新。 | 改用 `enumerate(loader)` 在 `len(micro_buffer)==G or batch_idx==len(loader)-1` 时刷新尾窗，先判 `global_step >= total_steps` 设 `stop_training` 退出双层循环。新增 `test_train_kd_tail_batch_and_method_a_integration`（5 样本 `G=3` 实测跑满 2 步）。 |
| **C-02** | **P0** | Astra #2 / Opus #10<br>`train_kd.py:398-405` | `--parameterization rslora` 或 `fixed_alpha` 仍沿用 `cfg.scaling_rule` 默认 `"alpha_2r"`，导致三条缩放律在 `r=512` 实际跑成同一条（乘子均为 2）。 | 在 `scaling.py` 新增 `resolve_scaling_spec()`，自动从 `parameterization` 推导匹配 `rule` 并在冲突时直接抛 `ValueError`；`_validate_config` 开训前强制校验。由 `test_scaling_conflict_dora_merge_and_spectral_probes` 覆盖。 |
| **C-03** | **P0** | Astra #3, #4 / Opus #12<br>`train_kd.py:350, 394-396` | Full/Same-Module Dense 在 CUDA 下默认以 `bf16` 权重直接喂 AdamW，存在舍入吞噬风险；且 `gradient_checkpointing_enable()` 未传 `use_reentrant=False` 与 `enable_input_require_grads()`，冻结 embedding 时可能断梯度。 | `train_kd.py` 为 `full`/`same_module_dense` 默认开启 `fp32_master_weights=True` + `torch.amp.autocast("cuda", dtype=torch.bfloat16)`；显式启用 `gradient_checkpointing_kwargs={"use_reentrant": False}` 与 `enable_input_require_grads()`。 |
| **C-04** | **P0** | Astra #5 / Opus #14<br>`train_kd.py` & `probes.py` | 方法 A（`Intruder-Threshold` 谱阻尼）与方法 B（`7-Zone` 权重）尚未接入训练循环及 CLI 参数。 | 在 `train_kd.py` 完整接入 `--use_intruder_damping`（`compute_base_bulk_edges` + `apply_intruder_threshold_grad_damping`）、`--use_seven_zone_weights` 及 `--on_policy_objective` 分流，并写入 `train_metrics.jsonl`。 |
| **C-05** | **P0** | Astra #6 / Opus #8<br>`train_kd.py:236` & `losses.py` | 留出集探针有教师时设 `kd_ratio=1.0`，`ce_weight=0` 导致跳过 CE 计算，日志 `probe/ce` 恒为假零 `0.0`。 | `compute_chunked_kd_loss` 新增 `always_compute_ce_for_log=True`（当 `ce_weight==0` 时在 `no_grad` 下计算真实 `ce_log_sum`）；无教师时 `probe/kd = NaN`。已由 `test_fp32_wise_ft_merge...` 与集成测试验证 `probe/ce > 0`。 |
| **C-06** | **P0** | Astra #7 / Opus #9<br>`losses.py:159` | 师生词表维数不等时（如 `R1-Distill-Qwen 152064` vs `Qwen3 151936`）无显式控制策略，要么崩要么不能明确拦截。 | 新增 `vocab_policy: {"strict", "truncate_shared"}`：默认 `"strict"` 开训/前向立刻报错提示改用 `SeqKD`，仅显式指定 `"truncate_shared"` 时才按公共前缀对齐。单测已覆盖。 |
| **C-07** | **P0** | Astra #16 / Opus #15<br>`losses.py:303-319` | 离线 Top-K 中 `1.0 - 1e-12` 在 `fp32` 舍入成 `1.0`，`log1p(-1) = -inf` 导致 `0 * (-inf) = NaN`。 | 学生尾桶改用 `logsumexp(log_q_full.scatter(-1, idx_c, -inf))` 精确补集计算；教师尾桶改在 `float64` 求和补余；`_safe_p_log_ratio` 用 `torch.where(p > 0, ...)` 防 `0 * inf`；补齐输入与参数校验及 `K >= V` 无尾桶分支。单测构造 `p_1 = 1 - 1e-9` 实测零 `NaN/Inf`。 |
| **C-08** | **P0** | Astra #19 / Opus #19, #20<br>`scaling.py:142, 427, 450` | `StandaloneLoRALinear` 把 `A/B` 建在 CPU 导致 CUDA 报错；`wise_ft_merge_state_dict` 静默忽略不匹配的 delta key；`extract_lora_deltas_fp32` 漏处理 `_orig_mod.`、`fan_in_fan_out`、LoRA bias 与 `modules_to_save`。 | 按 `base_layer.weight.device` 创建 `A/B`；`wise_ft_merge_state_dict(..., strict_keys=True)` 校验未消费 key 与 shape 并抛错；`extract_lora_deltas_fp32` 补齐 `_orig_mod.`、`fan_in_fan_out`、bias、PEFT `modules_to_save` 与 `base_state_dict` 校验。 |
| **C-09** | **P0** | Astra #27 / Opus #22<br>`probes.py:384` | `estimate_top_singular_value_power_iter` 全 1 初值在行和为 0 矩阵（如 `[[1,-1],[2,-2]]`）返回 `0`；3 步迭代精度偏低。 | 改用固定种子高斯初值 + 8 步迭代，并新增基于 $r \times r$ QR 分解的**精确算子** `compute_lora_top_singular_value_exact(B, A)`（方法 A 主路径改用精确版）。单测实证零行和矩阵得 $\sqrt{10}$。 |
| **C-10** | **P0** | Opus #26 / Astra #31<br>`eval_harness.py:84-85` | `extract_mcq_choice` 误将 `"I think..."` 提取为 `"I"`、`"A good..."` 提取为 `"A"`，且只取首个匹配而非最后答案。 | 改为大小写敏感、取**最后一个**显式 `Answer is / Choice:` 匹配，仅整行独立选项才作兜底。单测覆盖全部反例。 |
| **C-11** | **P1** | Astra #10, #11<br>`losses.py:54-87` | 广义 `JSD` 在端点 $\beta \in \{0, 1\}$ 未归零而退回 RKL/FKL；`SKL` 在 $\beta=1, \text{kd\_ratio}=1$ 时脱离计算图导致 `.backward()` 崩溃。 | `JSD` 端点返回 `(log_q * 0.0).sum(-1)` 精确零且保图；`SKL/SRKL` 在 $\beta=1$ 同样保留 `log_q * 0.0` 图连接。已新增端点单测。 |
| **C-12** | **P1** | Astra #12, #13, #14 / Opus #3–7<br>`train_kd.py:323-347, 479-539` | DDP 传 `N/W` 进 `.clamp_min(1.0)` 导致稀疏步 `W=4, N=1` 时梯度缩水为 1/4；空窗口仍推进 AdamW/LR；缺 `no_sync()`、`all_reduce(step_ce, step_kd)`、`RANK` 判断及 probe barrier。 | `losses.py` 新增独立 `loss_scale=float(world_size)` 与 `N_global` 剥离不再把 `N/W` 截到 1.0；空步直接 `continue` 不调 `optimizer.step()`；补齐 `no_sync()`、全局 `RANK`、日志 `all_reduce`、`eval_probe_every > 0` 校验及 `dist.barrier()`。 |
| **C-13** | **P1** | Astra #22–24 / Opus #25<br>`probes.py:439-463` | `build_seven_zone_token_weights` 静默吞掉 `token_texts` 长度不等且归一化包含了会被 shift 丢掉的位置 0；未识别 byte-level `ĊĊ`。 | 强制校验 `len(texts) == seq_len`；排除位置 0 严格按 `labels[:, 1:] != ignore_index` 归一化；支持 `ĊĊ`/`Ġ`/`▁`；用 `.tolist()` 避免逐 token `.item()` 同步。 |
| **C-14** | **P1** | Astra #28, #29, #30 / Opus #24<br>`probes.py:154-273, 414-420` | 阻尼在 `ratio=0.5` 跳变且高比例 `OverflowError`；Intruder 仅比 top-k 易误报；`block_bootstrap_cka` 有放回抽样制造重复序列抬高 U-statistic；CKA 绝对 `eps` 误伤小尺度激活。 | 阻尼改为全域 $C^\infty$ 平滑归一化 Sigmoid 并夹紧指数 `[-60, 60]`；Intruder 默认对比全部 `U_0`；`block_bootstrap_cka` 默认改为无偏 delete-1 序列 **Jackknife**（及无放回 subsample）；CKA 改用相对尺度下限 `_relative_hsic_floor`。 |
| **C-15** | **P1** | Astra #15, #17, #26 / Opus #16–18<br>`losses.py:173, 412-457` & `train_kd.py` | 非连续 `[:, :-1]` reshape 复制完整 `[B, T-1, V]`；rollout 关闭了 `use_cache` 且全 `-100` 行把右填充当 prompt；on-policy 与离线共用同目标及默认 CE 混合；`tokenize` 丢掉离线 top-K 缓存。 | 在完整 `[B, T]` 构造掩码避免复制；rollout 临时恢复 `use_cache=True`、`attention_mask` 截净右填充、`synced_gpus=True`；`train_kd` 分流 `on_policy_objective` / `on_policy_ce_ratio` 并保留缓存字段。 |
| **C-16** | **P1/P2** | Astra #31–36 / Opus #27–28<br>`eval_harness.py` & `probes.py` | GSM8K `"18."`/`"42.00"` 判等失败；Spearman/Top-K 未拒 `NaN`；`paired_bootstrap` p=0 且无 ID 校验；`_has_repetition_loop` 漏 `abc*40` 又误判 `...`；`stop_reason` 混同自然 EOS；chat 双重 BOS。 | 补齐数值正则化、非有限值检查、ID 对齐与平滑 `(hits+1)/(B+1)` p 值；多周期循环检测（`min_loop_chars=12`）；严格互斥 EOS/truncation/CIF 预算检查；`vLLM` 传 `prompt_token_ids` 防双 BOS，并新增 `score_mcq_loglikelihood`。 |

---

## 二、方案与毕业期刊核心订正摘要（已同步至 `05_MASTER_PLAN_FOR_L_AUDIT.md`）

1. **毕业期刊定位事实纠偏**：删除 `02/05` 初稿中“`TNNLS` 第七版升 A、`KBS` 升 B、`TACL` 升档”的误传——核实 **2026 第七版下 `TACL`、`TNNLS`、`Pattern Recognition` 仍为 CCF-B、`KBS` 仍为 CCF-C**；中科院分区以 **2025 最终版（2026-03-27 声明停更）** 为准；改推**严格串行路线**（先投 `TACL` 或主攻 `TNNLS / Pattern Recognition`），避免 `TMLR` 与后投刊物重叠引发切香肠风险。
2. **两阶段务实预算拆分**：先用 **~32 GPU-h** 跑完 **Stage-1 Pilot**（先吞吐定标，再跑 `Qwen3-8B -> Qwen3-1.7B-Base` 上 `5 秩 × 5 LR × 3 规则 × (CE vs 离线 Skew-KL)` 完整对称网格 + `FP32 主权重 Full/Dense-KD + WiSE-FT`），根据 Stage-1 的实证信号决定是否追加 **~80–110 GPU-h** 展开全矩阵。
3. **跨词表与方法 A/B 证伪门禁补齐**：明确异构词表（`R1-Distill-Qwen-7B -> Qwen3-1.7B-Base`）改用 `SeqKD`，`Qwen3.5` 混合架构用同族 `Qwen3.5` 对配 `transformers>=5.2`；方法 A 补入 `spike-budgeted LoRA`、等范数全局/随机阻尼与重调 LR 对照；方法 B 改为单标量 $w_{\text{fmt}}=0.5$ 冻结开发集选参，补入原式 `DFT`（`stopgrad(p_theta) * CE`）、随机置乱与教师熵 top-k% 对照。
