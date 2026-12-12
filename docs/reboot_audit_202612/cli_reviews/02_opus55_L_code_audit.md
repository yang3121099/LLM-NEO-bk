我对 6 个文件做了逐行静态审计，没有修改任何文件。我想在内存里跑几个边界用例来验证，但 Bash 权限被拒绝了，所以下面的结论都来自读代码推导，没有实测。按严重程度排序（P0 > P1 > P2）。

**一、train_kd.py**
1. **P0 每个 epoch 末尾的残余 batch 被丢掉**（`train_kd.py:452-456`）：`micro_buffer` 不满 `grad_accum_steps` 就 `continue`，循环结束后也没有处理剩余部分，下一个 epoch 开头又把它清空。而 `:436` 的步数是按 `ceil` 算的，实际只能跑 `floor` 步。后果有三个：cosine 调度跑不到终点；`:541` 的 `global_step == total_steps` 永远不成立，最后一次 probe 不会执行；当 `len(loader) < grad_accum_steps` 时一步都不训练，但仍会导出模型。修复：改成 `for i, batch in enumerate(loader)`，条件写成 `len(buf)==G or i==len(loader)-1`。DDP 下 `DistributedSampler` 会补齐样本，各 rank 的 `len(loader)` 相同，所以这样改不会卡住。
2. **P1 `:458-460` 先自增再 break，而且只跳出内层循环**：之后每个 epoch 还会再加一次，最后返回的 `steps` 比实际多。修复：先判断 `global_step >= total_steps`，再用标志位同时跳出两层循环。
3. **P1 DDP 梯度累积没有用 `no_sync`**（`:487-523`）：每个 micro-batch 都做一次 all-reduce，通信量放大 G 倍。前 G-1 个 micro-batch 应包在 `student.no_sync()` 里。
4. **P1 DDP 下的日志分子分母不在同一个范围**（`:533-538`）：`step_ce`/`step_kd` 只是本 rank 的和，`tok_f` 却是全局 token 数，所以 `train/ce` 大约被低估 W 倍。修复：先对 `[step_ce, step_kd]` 做 all_reduce 再除。`:481` 的 `denom = 全局 token 数 / W` 配合 DDP 的梯度平均，在数学上是对的。
5. **P1 多机时 `is_main = LOCAL_RANK==0`**（`:347`）：每台机器都会写同一组文件、各自导出一次。应改用全局 `RANK`。
6. **P1 只有主 rank 做 probe**（`:532-553`）：其他 rank 会卡在下一次 all-reduce 上等待，probe 太长会触发 NCCL 超时。修复：调大 `init_process_group(timeout=…)`，或者让所有 rank 分片执行 probe 后再 `barrier`。
7. **P1 `eval_probe_every=0` 会触发 `ZeroDivisionError`**（`:541`）。应在启动时校验参数。
8. **P0 probe 中的 CE 恒为 0**（`:236`）：有 teacher 时传了 `kd_ratio=1.0`，于是 `ce_weight=0`，`losses.py:192` 直接跳过 CE 计算。修复：额外用 `kd_ratio=0` 调用一次专门算 CE，或者让 loss 函数始终计算 `ce_sum`（只用于日志，不参与反传）。
9. **P0 teacher 与 student 词表大小不一致时直接报错**（`:510` → `losses.py:159`）：例如 Qwen2.5-7B 的词表是 152064，0.5B 是 151936，会触发 ValueError。修复：两边都截到 `min(V_s, V_t)`（或 `len(tokenizer)`）后再比较。
10. **P1 `--parameterization rslora` 实际不生效**（`:398-404`）：spec 的 rule 取的是 `cfg.scaling_rule`（默认 `alpha_2r`），没有看 mode。应根据 mode 推导 rule，或者在两者冲突时报错。
11. **P1 配置组合没有提前校验**：
    - 没传 `teacher_model`，但 `objective≠ce` 且 `kd_ratio>0` 时，要到第一步 `:511` 才抛 ValueError。
    - `:499` 把 offline 的 `jsd` 静默改成了 `fkl`。
    - offline top-K 路径实际走不到：`:112-118` 的输出没有 `teacher_topk_*` 字段，on-policy 的 `:476` 也会把这些字段丢掉。
12. **P1 梯度检查点**（`:394-396`）：没有设置 `use_reentrant=False`，也没有调用 `enable_input_require_grads()`。在 Standalone LoRA 路径（没装 PEFT）下，embedding 是冻结的，reentrant 检查点会让 LoRA 静默拿不到梯度；DDP 加 reentrant 也可能报 "mark ready twice"。修复：`gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`。
13. **P2 `tokenize_and_validate_sft_examples` 的边界**：
    - `:90`：`len(p)==cutoff-1` 时其实还能保留一个只有 EOS 的回复，现在却被丢弃。
    - `:95-97` 的 `warn_only` 不会截断 prompt；当 `p ≥ cutoff` 时，这条样本既算进 `truncated` 又算进 `zero_valid`。
    - `ignore_index` 没有传给 `collate_distill_batch`（`:147`），`_count_step_valid_tokens` 里又写死了 `-100`（`:329`）。一旦改用非默认值，分母就会错。
    - 对带 `add_eos_token=True` 的 tokenizer，`:78` 的 `add_special_tokens=True` 会在 prompt 末尾插入 EOS。另外 prompt 和 response 分开编码，可能与整句编码时的 BPE 切分不一致。
14. **P1 `token_weights` 和 7-Zone 都没有接进来**：`train_kd.py` 没有导入也没有传 `token_weights`，offline 的 loss 函数也没有这个参数。分母一致性只在一个前提下成立：每条序列在移位后的 `labels[:,1:]` 上权重均值等于 1。而 `probes.py:461-463` 的归一化包含了会被移位丢掉的 `labels[:,0]`，`normalize_mean=False` 时等效学习率也会变。修复：分母改为 Σw 并做 all_reduce，或者在移位后的 mask 上归一化。另外 on-policy rollout 之后必须重新计算权重。

**二、losses.py**
15. **P0 offline top-K 在教师分布尖锐时输出 NaN 或 Inf**（`:306-307`、`:315-316`）：
    - 原因：float32 下 `1.0-1e-12` 会舍入成 `1.0`，所以这里的 clamp 不起作用。缓存的 top-1 logprob 一旦接近 0（例如 −1e-9，或以 bf16 保存），`p_sum` 就会 ≥1，算出 `log1p(-1)=-inf`。随后在 `_compute_token_divergence` 里出现 `0*(-inf)=NaN`；学生分布尖锐时则是 `p*inf`。
    - 修复：学生侧尾部用补集计算 `logsumexp(log_q_full.scatter(-1,idx,-inf))`；教师侧用 `clamp(max=1-1e-6)`，或者直接把尾部 logprob 存进缓存；散度改用 `torch.where(p>0, p*(log_p-log_q), 0)`（或者 `xlogy`）。
    - 同一函数缺少 `kd_ratio`/`skew_beta`/`chunk_size` 校验和形状校验。另外 `:259` 的“长度等于 T 就移位”规则有歧义：缓存已经移过位、又被 collate pad 到 T 时，会再移一次，造成静默的 off-by-one。
16. **P2 显存翻倍**（`:173`、`:175`）：在非连续切片 `[:, :-1]` 上调用 `reshape` 会复制整份 B·T·V 的 logits，部分抵消了分块计算的意义。修复：在完整 T 上构造末列为 False 的 mask，直接对 `student_logits.view(-1,V)` 做索引。
17. **P1 rollout 时 `use_cache` 实际被关闭**（`:426-435`）：`train_kd.py:395` 设置了 `config.use_cache=False`，生成时就没有 KV cache，复杂度变成 O(n²)，512 个新 token 会非常慢。修复：显式传 `use_cache=True`（`eval()` 模式下梯度检查点不会生效，不冲突）。
18. **P1 rollout 中全为 ignore 的行**（`:412`）：`p_len=T` 会把右侧 pad 也当成 prompt，生成垃圾内容并参与训练。修复：用 `attention_mask.sum()` 得到真实长度，并跳过没有回复的行。
    - 另外，`temperature=0` 时仍然传了 `temperature=1e-5`，HF 会给警告。
    - DDP 本身不会因此卡住，但改用 FSDP 或 ZeRO-3 时需要 `synced_gpus=True`，否则会挂起。
    - 当 pad 等于 EOS 时，按第一个 EOS 截断是正确的。

**三、scaling.py**
19. **P0 `StandaloneLoRALinear` 的 A/B 建在 CPU 上**（`:142-147`）：`train_kd` 先执行了 `.to(device)` 再套 LoRA，没装 PEFT 时会报 device mismatch。修复：创建时传 `device=base_layer.weight.device`。
    - 与 PEFT 的接口也不完全一致：缺少 `fan_in_fan_out`、`use_dora`、`active_adapters`、`merge`/`unmerge`。
20. **P0 导出时静默丢弃 delta**（`:450-461`）：delta 里没能匹配上的 key 被直接忽略，前缀不对时导出的就是原始 base 模型。修复：检查 `set(delta)-set(base)` 必须为空，并逐个校验 shape。
21. **P1 `extract_lora_deltas_fp32` 覆盖不完整**（`:409-434`）：
    - 前缀剥离对 `PeftModelForCausalLM` 是正确的（`base_model.model.` 剥离后得到 `model.layers…q_proj.weight`），但没有处理 `_orig_mod.`（torch.compile）。
    - 没有处理 `fan_in_fan_out`（GPT-2 的 Conv1D 权重是转置的，方阵层会被静默加错）。修复：`if getattr(mod,"fan_in_fan_out",False): delta=delta.T`。
    - `modules_to_save` 不会导出：`…lm_head.modules_to_save.default.weight` 需要映射回 `lm_head.weight` 并作为 tuned 权重导出。
    - `bias≠"none"` 时训练过的 bias 不会导出。
    - DoRA 的公式（`:393-396`，按 `dim=1` 逐行取范数）与 PEFT 一致。但训练时的 w0 是 bf16，而 clean_base 以 fp32 重新加载；原始权重是 fp32 时会有微小偏差。

**四、probes.py 和 eval_harness.py**
22. **P0 `estimate_top_singular_value_power_iter` 初值固定为全 1**（`probes.py:384`）：行和为 0 的矩阵（例如 `[[1,-1],[2,-2]]`）会使 `m@v=0`，函数直接返回 0。另外只迭代 3 次，得到的是偏低的下界，会让 damping 偏弱。修复：用固定 seed 的高斯初值、更多迭代次数，或者改用 `torch.linalg.matrix_norm(ord=2)` / `svd_lowrank`。
23. **P2 damping 在 ratio=0.5 处不连续**（`:417-419`）：在这一点从 1.0 直接跳到约 0.89，和“smooth”的描述不符。修复：去掉分段，或者对 gate 做归一化。
24. **P1 block bootstrap 的有放回抽样会让去偏 CKA 偏高**（`:181-184`）：重复的序列会制造 i≠j 但内容完全相同的 token 对，U 统计量因此被抬高，CI 的覆盖率失真。修复：改用不放回的 m-out-of-n 子抽样或序列级 jackknife。另外 `:100/:140` 的 `eps` 是绝对阈值，激活值尺度很小时会误判为 NaN，应改为相对阈值。CKA 的 feature 公式和 Gram 公式本身我手推过，都是正确的。
25. **P1 `build_seven_zone_token_weights`**（`:447-457`）：
    - `texts[pos_t]` 按绝对位置取值，要求传入整条序列（包含 prompt）并与 labels 对齐。如果只传回复部分，会静默错位；`pos_t < len` 的判断又把越界情况静默吞掉。应校验 `len(texts)==seq_len`。
    - byte-level token 的形式是 `ĊĊ`，匹配不到 `"\n\n"`，需要先 decode。
    - 每个 token 都调用 `.item()`，会触发 GPU 同步。
26. **P0 `extract_mcq_choice` 误判**（`eval_harness.py:84-85`）：
    - `^\s*` 分支加上 `IGNORECASE`/`MULTILINE`，会让 "I think…" 返回 "I"、"A good…" 返回 "A"。
    - 用的是 `search` 取第一个匹配，后面的 "answer is (D)" 被忽略。
    - "answer is: C" 匹配不到。
    - 修复：优先匹配显式的 answer 句式并取最后一个；字母本身区分大小写；`^` 分支只允许整行就是一个选项字母。
27. **P1 `extract_gsm8k_answer`**（`:57-61`）："The answer is 18." 会提取出 "18."，"#### 42.00" 与 "42" 比较失败。修复：去掉末尾的 `.`，按数值比较（`float` 加容差）。另外 `:220` 要求 gold 是已经抽取好的数字，如果传的是原始 GSM8K 解答就全错。
28. **P1 `paired_bootstrap_diff`**（`:115-123`）：
    - n=1 或差值为常数时 p=0，结论过于乐观；应使用 `(count+1)/(B+1)`。
    - `num_resamples=0` 时 `quantile` 会在空张量上报错。
    - 另外 `:50` 的 chat_template 文本已带 BOS，`:190` 交给 vLLM 后可能再加一个 BOS。

**五、单测盲区**（`tests/test_invariants.py`）
29. 以下场景目前都没有测试覆盖：
    - 残余 batch 和总步数（第 1 条）、DDP 分母、`no_sync`；
    - 教师分布尖锐、top-K 质量接近 1 时的 offline loss（第 15 条；`:561-567` 用 V=16、k=4 的随机 logits，永远触发不了）；
    - `token_weights` 和 7-Zone；PEFT 路径（`:335`、`:542` 都设了 `use_peft_if_available=False`）；DoRA、`modules_to_save`、`fan_in_fan_out`；
    - power iteration；probe 中 CE 恒为 0；全 ignore 行的 rollout；
    - `extract_mcq_choice` 的误判样例（目前只测了 "Answer: (C)"）；gsm8k 带末尾句号；teacher/student 词表不一致。
    - 另外 `:440` 断言 `ci_low ≤ point ≤ ci_high`，受第 24 条的偏差影响可能变成 flaky 测试。

最优先修第 15、8、1、20、9 条：它们会直接导致 NaN、指标恒为 0、白跑训练或导出原模型。

[自身额度/上下文记录: 模型 Opus 5.5 (claude-opus-5-5)；思考档位为低到中等的精简推理；额度不可见；共读取 6 个文件约 2958 行，Bash 实测被拒]

<!-- opus55_telemetry: {"model": "claude-opus-5-5", "effort": "high", "in": 12, "cache": 253891, "out": 24208} -->
