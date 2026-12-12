# 旧版 `LLM-Neo` 代码库全量缺陷验尸报告（Full Bug Audit）

> **审计对象**：`/Users/yangrunming/Documents/work_space/LLM-Neo`（`main` 分支，基线 commit `d45adc0`）  
> **审计范围**：`train/sft/trainer.py`、`train/sft/workflow.py`、`train/hidden_divergence.py`、`data/processor/supervised.py`、`data/processor/processor_utils.py`、`data/template.py`、`hparams/finetuning_args.py`、`model/adapter.py`、`model/loader.py`、`model/patcher.py`、`train/tuner.py`、`train/trainer_utils.py`、`script_Neo.py`、`examples/train_neo/*.yaml`、`examples/merge_lora/*.yaml`、`requirements.txt`、`extras/misc.py`。  
> **结论摘要**：旧版 `LLM-Neo` 建立在被锁死在 `transformers<=4.48.3` 的 LLaMA-Factory 历史分叉之上，存在 **10 项 P0 级硬阻断/数学错误** 与 **8 项 P1/P2 级工程、复现及精度隐患**，严禁直接用于 2027 重启实验。

---

## 一、P0 级数学错误与训练阻断（直接导致算错梯度、崩溃或无法运行）

### 1. CausalLM 蒸馏损失 1-Token 错位（Off-by-One Misalignment）
- **精确位置**：`src/llamafactory/train/sft/trainer.py:129-138`
- **代码现场**：
  ```python
  mask = labels.ne(IGNORE_INDEX).unsqueeze(-1)
  student_logits = logits.float()
  teacher_logits = teacher_logits.float()
  masked_student_logits = torch.masked_select(student_logits, mask).view(-1, student_logits.size(-1))
  masked_teacher_logits = torch.masked_select(teacher_logits, mask).view(-1, teacher_logits.size(-1))
  ```
- **数学/工程后果**：
  - CausalLM 中 `logits[:, t, :]` 预测的是 `input_ids[:, t+1]`（对应 `labels[:, t+1]`）。代码未对 `logits[:, :-1, :]` 与 `labels[:, 1:]` 做 1-token 移位，直接用 `labels` 掩码索引未移位的 `logits`。
  - **漏掉首个回答 token**：位于 `t = L_prompt` 的首个回答 token 由 `logits[:, L_prompt - 1, :]` 预测，但该位置 `labels[:, L_prompt - 1] == -100`，被完全剔除出 KL 损失。
  - **引入越界位置**：序列最后一个有效 token（通常是 `EOS`）对应的 `logits[:, t_eos, :]` 预测的是 `EOS` 之后的未知/填充位置，被错误纳入蒸馏。
  - **CE 与 KD 目标空间错位**：`student_loss = outputs.get("loss")`（第 `119` 行）在 HuggingFace 内部对 `logits[..., :-1, :]` 与 `labels[..., 1:]` 移位计算，导致同一个总损失 `(1 - alpha) * student_loss + alpha * kd_loss` 的两项优化着**彼此错位 1 个位置**的分布。

### 2. 梯度累积下微批次长度加权偏差（Micro-batch Length Skew）与空掩码 `NaN` 崩溃
- **精确位置**：`src/llamafactory/train/sft/trainer.py:111, 132-136`
- **代码现场**：
  - 第 `111` 行：`def compute_loss(self, model, inputs, return_outputs=False):` 未接收 `transformers>=4.46` 传入的 `num_items_in_batch`。
  - 第 `136` 行：`kd_loss = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')`
- **数学/工程后果**：
  - `masked_student_logits` 的第 0 维长度是**当前微批次的有效 token 数 $N_m$**，因此 `reduction='batchmean'` 实际上除以的是局部 $N_m$，而非整个优化步的全局有效 token 数 $N_{\text{total}} = \sum_{m=1}^M N_m$。
  - 在 `llama3_neo.yaml:30-31`（`per_device_train_batch_size=1, gradient_accumulation_steps=8`）下，含 5 个有效 token 的短样本与含 1500 个有效 token 的长样本对梯度的贡献权重**完全相等**，长样本每个 token 被隐式降权 300 倍，严重扭曲梯度方向。
  - 若某一微批次因 prompt 过长或全填充导致 `N_m == 0`（`labels` 全为 `-100`），`masked_student_logits` 形状为 `[0, V]`，`F.kl_div(..., reduction='batchmean')` 触发 `0 / 0 -> NaN`，直接污染参数并炸毁训练。

### 3. 全词表 FP32 物化显存爆炸 + 缺温度缩放 $T^2$ + 仅支持 Forward KL
- **精确位置**：`src/llamafactory/train/sft/trainer.py:130-136`
- **数学/工程后果**：
  - 第 `130-135` 行同时在 GPU 上物化完整 `[B, T, V]` 学生 `fp32` logits、教师 `fp32` logits、`masked_select` 拷贝、`log_softmax` 和 `softmax`。在 Qwen3（$V=151,936$）和 $T=2048$ 下，单个 `[1, 2048, 151936]` `fp32` 张量即占约 `1.24 GB`，损失函数瞬时峰值显存暴涨 `8–12 GB+`，极易 OOM。
  - 缺乏温度系数 $T$ 与软目标梯度缩放 $T^2$，且完全缺少 `Reverse KL`、`Skew KL (DistiLLM)`、`SRKL (DistiLLM-2)`、`JSD` 及在线学生采样（GKD）能力。

### 4. 教师模型强制 `.half()`（FP16）、每卡重复加载及白算一次教师 CE Loss
- **精确位置**：`src/llamafactory/train/sft/trainer.py:82-92, 124`
- **代码现场**：
  - 第 `85` 行：`torch_dtype=torch.float16 if self.args.fp16 else torch.float32`
  - 第 `87-88` 行：`self.teacher_model.half(); self.teacher_model.to(self.args.device)`
  - 第 `124` 行：`teacher_outputs = self.teacher_model(**inputs, output_hidden_states=True, return_dict=True)`
- **数学/工程后果**：
  - 在 `bf16: true`（`llama3_neo.yaml:36`）配置下，`self.args.fp16` 为 `False`，第 `85` 行先以 `float32` 暴涨 CPU 内存加载教师，第 `87` 行又无条件强转 `float16`（`.half()`），在大词表/大激活模型上存在 FP16 上溢（`>65504`）风险，且与 `bf16` 学生精度不一致。
  - 第 `88` 行在 DDP / ZeRO-2 下每个 rank 各自加载完整教师到本卡，未接入 ZeRO-3 分片管理，也无离线教师缓存模式。
  - **算力与显存白白浪费**：第 `124` 行直接把包含 `"labels"` 的 `**inputs` 传给教师模型，触发 `AutoModelForCausalLM.forward` 在内部强行计算一次完整大词表 `CrossEntropyLoss`（并抛弃结果），额外消耗大量显存与算力。

### 5. `hidden_divergence.py` 默认路径必抛 `IndexError` 崩溃
- **精确位置**：`src/llamafactory/train/hidden_divergence.py:9-11`
- **代码现场**：
  ```python
  m = attn_mask.to(h.dtype).unsqueeze(-1)        # [B,T,1]
  denom = m.sum(dim=1).clamp_min(1.0)            # [B,1]
  return (h * m).sum(dim=1) / denom.squeeze(2)   # IndexError!
  ```
- **数学/工程后果**：`m.sum(dim=1)` 已消去第 1 维，结果 `denom` 仅为二维 `[B, 1]`，紧接着 `.squeeze(2)` 必然抛出 `IndexError: Dimension out of range`。而在 `trainer.py:151` 中 `use_last_token=False` 为默认路径，导致 `HiddenDivergenceMeter` 在每一次调用都必然崩溃，再被 `trainer.py:160-161` 的宽泛 `try...except` 静默吞掉！

### 6. 单卡 `batch_size=1` 下 `linear_cka` 数学未定义且恒返回 `0.0`
- **精确位置**：`src/llamafactory/train/hidden_divergence.py:14-21` 与 `examples/train_neo/llama3_neo.yaml:30`
- **数学/工程后果**：`linear_cka` 对池化后的 `[B, D]` 矩阵执行 `X - X.mean(0, keepdim=True)`。在 `per_device_train_batch_size=1` 时，`B=1`，中心化后恒为零矩阵，`den=0`，返回 `0.0`。即便 `B>1`，该实现也是**有偏 HSIC 估计器**，在 $D \gg B$ 时严重虚高。

### 7. 独立随机投影下计算 `NMSE` 无任何物理意义，且存在 `bf16/fp32` 冲突与层深错位
- **精确位置**：`src/llamafactory/train/hidden_divergence.py:23-26, 49, 61-64, 83-99`
- **数学/工程后果**：
  - `proj_S` 与 `proj_T` 是两个独立初始化、未固定种子的随机 `nn.Linear(D, 256)`。在不同随机正交/非正交基坐标系下对 `proj_S(s)` 和 `proj_T(t)` 算逐元素 `MSE`（第 `98` 行），即使 $S \equiv T$ 测出的也只是随机投影矩阵旋转误差。
  - `proj_S` / `proj_T` 默认为 `float32`，若不在 `autocast` 下与 `bf16`/`fp16` hidden states 相乘将触发 dtype 错误；且跨进程 DDP 下各自随机初始化导致各卡度量不一致。
  - 第 `49, 84-85` 行直接用相同整数层号 `lid` 索引 `hS[lid]` 与 `hT[lid]`，默认师生层数相同。对于 `16` 层学生与 `32` 层教师，第 `12` 层分别对应 `75%` 与 `37.5%` 相对深度，完全错位；若手动传入 `lid >= len(hS)` 直接越界崩溃。
  - 第 `87` 行 `use_last_token=True` 时取 `s[:, -1, :]`，但 `loader.py:83` 使用右填充（`padding_side="right"`），末尾 `-1` 位置往往是 `pad_token`。

### 8. 全训练步强制开启 `output_hidden_states=True` 浪费 ~20% 激活显存
- **精确位置**：`src/llamafactory/train/sft/trainer.py:103-108, 115, 124`
- **工程后果**：在探针每步都在静默报错的背景下，代码仍强制学生和教师在每个微批次保存全部 `L+1` 层 `[B, T, D]` hidden states，大幅增加显存压力并拖慢训练。

### 9. `cutoff_len` 截断直接砍掉 `EOS`，或 `efficient_eos=True` 导致错位
- **精确位置**：`src/llamafactory/data/processor/supervised.py:56-68, 82-84`、`processor_utils.py:86-100`、`data/template.py:942, 1310`
- **代码现场**：
  - `llama3` 与 `qwen` 模板的 `efficient_eos` 均为 `False`（结束符 `<|eot_id|>` / `<|im_end|>` 附在 `target_ids` 末尾）。
  - `supervised.py:60` 执行 `target_ids = target_ids[:target_len]` 直接切片截断尾部。
  - **后果**：长推理链一旦超过 `cutoff_len`，末尾的 `<|eot_id|>` / `<|im_end|>` 被静默切除，截断后的半截回答仍保留在训练集中，直接教会学生“不要输出结束符”，诱发推理阶段撞 `max_tokens` 复读崩溃。
  - 另第 `66` 行在 `efficient_eos=True` 时写 `[self.tokenizer.eos_token_id] + [IGNORE_INDEX] * (source_len - 1)`，若截断后 `source_len == 0`，会向 `labels` 塞入长度为 `1` 的元素而 `source_ids` 长度为 `0`，导致 `len(input_ids) != len(labels)` 错位。

### 10. 依赖版本硬锁死阻断 `Qwen3` / 现代模型与现代加速栈
- **精确位置**：`requirements.txt:1-6`、`src/llamafactory/extras/misc.py:97-101`
- **代码现场**：硬性限制 `transformers>=4.41.2,<=4.48.3`、`peft>=0.11.1,<=0.12.0`、`accelerate>=0.34.0,<=1.2.1`、`numpy<2.0.0`。
- **工程后果**：`Qwen3`、`Qwen3.5`、`OLMo-3` 等现代架构要求 `transformers>=4.51.0`，启动即被 `check_dependencies()` 拦截报错，无法承担跨家族基准测试。

---

## 二、P1/P2 级配置、精度、优化器与复现性隐患

11. **`lora_alpha` 隐式耦合 `2 * lora_rank` 且破坏 `rsLoRA` 对比基准**
    - **位置**：`src/llamafactory/hparams/finetuning_args.py:73-76, 467`
    - **后果**：`self.lora_alpha: int = self.lora_alpha or self.lora_rank * 2`。一方面若显式传 `0` 会被 `or` 覆盖；另一方面若开启 `use_rslora=True`（第 `103` 行）而不重设 `lora_alpha`，PEFT 乘子变为 $2r / \sqrt{r} = 2\sqrt{r}$（在 $r=64$ 时骤增至 `16.0`，比基准 $2.0$ 大 **8 倍**），使普通 LoRA 与 rsLoRA 无法在同一点锚定对齐。同时本仓库中**完全不存在 `use_moslora`** 实现。

12. **LoRA 合并导出发生低精度（BF16/FP16）累加截断误差，且无 `WiSE-FT` 插值**
    - **位置**：`src/llamafactory/train/tuner.py:120-128`、`model/adapter.py:181-182`、`model/loader.py:185-190`、`model/patcher.py:97-101, 143`
    - **后果**：导出合并阶段 `load_model` 将基础权重按 `compute_dtype`（通常为 `bf16` 或 `fp16`）加载后直接执行 `merge_and_unload()`，在低精度（如仅 7 位尾数的 `bf16`）下累加 $\Delta W = s B A$，导致微小更新被量化舍入吞噬；若在不支持 `bf16` 的 CPU 导出环境走 `infer_dtype="auto"`（`tuner.py:123`），`infer_optim_dtype(torch.bfloat16)` 还会回落到 `float16`。

13. **`LoRA+` 将所有 1D 参数误分入 `loraplus_lr` 组**
    - **位置**：`src/llamafactory/train/trainer_utils.py:391`
    - **后果**：`elif "lora_B" in name or param.ndim == 1:` 把 DoRA 的 `lora_magnitude_vector` 及任何 1D 可训练偏置/归一化参数全部赋予 `lr * loraplus_lr_ratio`。

14. **`trainer.py` 每微批次强行 `.item()` 日志同步拖慢 GPU 流水线**
    - **位置**：`src/llamafactory/train/sft/trainer.py:139, 166`
    - **后果**：在每个 rank 的每个微批次调用 `student_loss.detach().item()` 与 `kd_loss.detach().item()`，强制 CPU-GPU CUDA 同步阻塞。

15. **`workflow.py` 将全部 `additional_special_tokens_ids` 设为推理停止符**
    - **位置**：`src/llamafactory/train/sft/workflow.py:83`
    - **后果**：`gen_kwargs["eos_token_id"] = [tokenizer.eos_token_id] + tokenizer.additional_special_tokens_ids` 在 Qwen3 / 工具调用模型中若把 `<think>`、`<tool_call>` 注册为额外特殊 token，会导致生成刚起步即被截停。

16. **`script_Neo.py` 学习率有效数字截断、遗漏关键超参、死代码与输出目录覆写**
    - **位置**：`script_Neo.py:21-24, 48, 60, 104, 126`
    - **具体问题**：
      - 第 `48` 行 `"{:.1e}".format(args.base_lr * (10 if is_lora else 1))` 仅保留 2 位有效数字（如 `1.25e-4 -> 1.2e-04`），截断网格精度；
      - 第 `21-24` 行未显式写入 `lora_alpha`、`use_rslora`、`seed`、`temperature`、`kd_objective`；
      - 第 `60` 行 `export_dir: output/{args.model_family}_{config_type}` 缺少 `model_size`、`lora_rank`、`lr`、`seed`，跑网格会互相覆盖；
      - 第 `104` 行 `if args.run in ('kd','neo'):` 因 `args.run` 是 `list`（第 `93` 行 `nargs='*'`）恒为 `False`，属于死代码；
      - 第 `126` 行生成 `llamafactory-cli train ...` 但模板 `llama3_template.yaml:10` 硬编码了 `deepspeed`，在单卡非分布式启动下会触发 `parser.py:228-229` 报错。

17. **`examples/train_neo/*.yaml` 与 `examples/merge_lora/*.yaml` 硬编码集群内网路径与不完整导出设置**
    - **位置**：`examples/train_neo/llama3_*.yaml:2-3`、`examples/merge_lora/llama3_neo.yaml:4-11`
    - **后果**：写死 `/apdcephfs_qy3/share_301069248/users/rummyyang/...` 路径，且合并模板未声明高精度合并策略。
