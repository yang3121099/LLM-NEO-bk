# L 级终审裁决：🔴 暂不放行正式实验

已完成 **4 个并行只读 subagent 审查及主审独立复核**。全程未修改文件。CPU 内存验证通过 21 个现有测试用例及额外 20 组加权损失前向、梯度对照。未执行写盘测试、真实 PEFT 导出、多卡训练或 GPU 显存实测。

下文 `05`、`02` 分别指指定的总方案书及文献期刊调研文档。P0 阻断实验，P1 威胁结论有效性，P2 属于工程与统计稳健性问题。

## 一、P0 — 正式上卡前必须修复

1. **训练尾批被直接丢弃。** `train_kd.py:436–460,527–530`
   - `ceil(len(loader)/G)` 计划步数与实际执行不符。`G=8` 时，7 个 micro-batch 零更新，9 个仅更新一次。分数 epoch 还可能多报一步。
   - 修复：最后一个 batch 强制消费残余窗口，按实际 token 数归一化，成功执行 optimizer 后才递增 `global_step`。

2. **三条缩放律可能实际跑成同一条。** `train_kd.py:398–405,599–600`、`scaling.py:279–293`
   - 单设 `--parameterization rslora` 或 `fixed_alpha` 仍传入默认 `spec.rule=alpha_2r`。`r=512` 实际乘子均为 2，正确值分别为 0.7071、0.25。现有自检沿用错误 spec，照样通过。
   - 修复：统一配置来源，冲突直接报错，在非锚点校验并记录真实模块乘子。

3. **Full/Dense 强基线存在精度偏置。** `train_kd.py:350,389–405,435`、`scaling.py:266–292`
   - CUDA 默认 BF16 权重直接交给 AdamW，PEFT 可训练参数却升为 FP32。低 LR 的 Dense 更新可能被 BF16 舍入吞掉，事后 FP32 合并无法恢复。
   - 修复：统一 FP32 主权重及优化器状态、BF16 混合精度前向，记录真实更新比例、更新范数及显存。

4. **Same-Module Dense 在允许的依赖版本下可能完全断梯度。** `train_kd.py:394–405,523`、`scaling.py:226–234`
   - 冻结 embedding 后，[Transformers 4.51.3 默认重入 checkpoint](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/modeling_utils.py#L2867-L2869) 可能违反 [PyTorch 的输入求导条件](https://github.com/pytorch/pytorch/blob/v2.5.0/torch/utils/checkpoint.py#L365-L368)。
   - 显式使用 `use_reentrant=False`，逐实验臂检查首步有效梯度及实际权重变化。

5. **方法 A/B 尚未接入训练。** `train_kd.py:26,278–313,462–529`、`05:41–47`
   - 无谱阈值计算、逐层阻尼、分区权重构造及 `token_weights` 传递，CLI 也没有对应开关。当前无法产出所宣称的消融结果。
   - 接入训练路径，记录每层实际 LR、触发比例、分区权重及对梯度的实际影响。

6. **验证指标存在确定性假零。** `train_kd.py:231–243,409–417`、`losses.py:178–198`
   - 有教师时强制 `kd_ratio=1`，导致 CE 根本没有计算。CPU 复现真实 CE 为 **2.15416**，记录值却为 **0**。CE 实验臂又缺失教师、CKA 和有效 KD。
   - 全臂使用独立冻结验证教师，固定温度及 FKL，显式同时计算 CE/KD；缺失指标标为 NA。

7. **R1-Distill 主拓展模型对无法直接执行逐 token KL。** `05:28–33,54`、`train_kd.py:358,508–516`、`losses.py:159–160`
   - [R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/raw/main/config.json) 输出维度 152064，[Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/raw/main/config.json) 为 151936。[Minitron-4B](https://huggingface.co/nvidia/Minitron-4B-Base/raw/main/config.json) 更是 256000。
   - 异词表改为文本 SeqKD，或设计并验证概率映射。即使同维也须检查完整 token-ID 对应关系、特殊符号及终止集合。

8. **评测实现不足以生成计划主表。** `eval_harness.py:174–248`、`05:55`
   - 目前只有生成、提取及字符串判等。缺 MMLU/ARC-C 条件似然、数学等价判定、HumanEval+/MBPP+ 隔离执行及 CIF 汇总。
   - 按任务实现独立评分器，冻结数据版本、题目 ID、提示模板和解码协议。

9. **4B 显存实验缺少执行基础设施。** `05:5,29,52–55`、`train_kd.py:435–443,532–540`
   - 入口只有 DDP，无 FSDP/ZeRO-2、峰值重置、同步计时、吞吐及 OOM 记录。50 步目前仅是计划。
   - 固定卡型、精度、长度、有效 token 和分片策略，独立进程预热后测量 50 个 optimizer step，报告各卡峰值 allocated/reserved、最慢卡耗时及失败阶段。

## 二、P1 — 损失、DDP 与精确合并

10. **JSD 端点违反自身定义。** `losses.py:82–87`。广义 JSD 在 β=0/1 应为零，实际退回 RKL/FKL。CPU 两端均复现 0.462117。拒绝退化端点或返回连图零。
11. **SKL 断图。** `losses.py:54–66`。β=1、纯 KD 时 `loss.requires_grad=False`，反传失败。返回学生关联零或限制 β。
12. **DDP 稀疏窗口归一化错误。** `train_kd.py:323–333,479–481`、`losses.py:208–214,322–328`。全局有效数 N、进程数 W，`N/W` 被截到至少 1。`W=4,N=1` 时梯度只剩正确值的 1/4。统一使用 `W×local_sum/N`。
13. **全空窗口仍更新参数。** `train_kd.py:483–529`。N=0 时 AdamW 动量、衰减及 scheduler 仍推进。全局同步跳步，局部空仍保留零图参与通信。普通 SFT 已过滤空样本，此项属于边界风险。
14. **DDP 日志与多机写盘错误。** `train_kd.py:341–347,523–539`。本地损失分子除全局分母，多机又有多个 `local_rank==0`。全局规约 CE/KD 分子，使用进程组全局 rank 和 world size。
15. **分块未消除反向显存的 O(NV) 增长。** `losses.py:172–206`。先物化全部有效 logits，所有 chunk 的反向张量保留至统一 backward。改为分块索引、重计算或融合反传，实际记录峰值。
16. **离线 Top-K 尾桶产生 NaN。** `losses.py:303–319`。FP32 的 `1-1e-12` 舍入为 1，尖峰分布已复现 NaN。学生尾桶用补集 `logsumexp`，教师缓存保存可靠尾质量，K=V 时移除尾桶。
17. **离线缓存链路失效。** `train_kd.py:112–118,172–189,489–499`、`losses.py:28–31`。分词丢弃缓存，恢复字段后又可能透传给模型，CE/JSD 还会静默替换为 FKL。保留缓存、验证温度与位置、使用模型输入白名单及严格目标检查。
18. **DoRA 导出底座可能不一致。** `scaling.py:388–396,416–426`、`train_kd.py:561–570`。从训练 BF16 底座求 Δ，却重新加载源 FP32 权重相加。源权重精度高于 BF16 时 λ=1 仍有偏差。锁定同一数值底座，比较导出重载 logits。
19. **模块名还原可能静默丢增量。** `scaling.py:427–433,450–461`。硬剥 `base_model.` 可能误删真实模块路径，根层生成 `.weight`，未匹配键直接忽略。按真实底座键唯一映射，拒绝空集、重名、异形及未消费增量。
20. **导出 dtype 元数据可能错误。** `scaling.py:491–494`。部分 [Transformers 版本](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/modeling_utils.py#L3043-L3047) 按 FP32 容器重写配置 dtype。重载核验配置、实际张量类型和 λ=0/0.5/1 输出一致性。
21. **无 PEFT 回退路径设备冲突。** `scaling.py:142–147,315–322`。A/B 默认建在 CPU，底座可能已在 CUDA。按 `base_layer.weight.device` 创建。

## 三、P1 — 7-Zone、谱阻尼与 CKA

22. **`labels` 与 `token_texts` 存在静默错位。** `probes.py:439–459`、`losses.py:147–162`
   - `texts[pos_t]` 使用原序列绝对位置。传仅回答文本或已 shift 文本时，标记会偏移或漏掉。CPU 已复现 `####` 权重由 0.25 错变 1。
   - 强制 `[B,T]` 同位文本并逐行校验，或显式建立回答索引映射。跨 BPE 标记使用字符跨度，rollout 后重建。
23. **分区归一化与有效监督集合不完全一致。** `probes.py:444–463`。位置 0 可能参与 opening-3 和均值，却不会进入 causal loss。先构造实际 shifted 有效集合，再归一化。
24. **“7-Zone”实际上只有二分类。** `probes.py:441–459`、`02:59,170–171`。缺逻辑枢轴、符号、语义区分别识别及教师熵、一致度。实现七区标签与分区诊断，或收缩方法命名。
25. **加权目标混淆。** `losses.py:192–206`。权重同时修改 CE 和 KD，分母仍为 N。对 KL-only 假说明确分离两项，比较全局均值归一与逐序列归一，验证全一权重等价。
26. **在线蒸馏实际混入学生自模仿。** `train_kd.py:466–477,511–521`、`losses.py:446–457`。默认 0.5 的 CE 监督学生自己的采样，所有轨迹共享同一散度。按来源分别派发教师 SKL、学生 SRKL，独立控制监督 CE。
27. **幂迭代有确定性盲点。** `probes.py:383–397`。全 1 初值对矩阵 `[1,-1]` 返回 0，真值 √2。使用随机多起点、隐式 BA 乘法、抽样精确 SVD 校准。
28. **软阻尼并不连续。** `probes.py:414–420`。比例从 0.5 增至 0.500001，阻尼由 1 跳到 0.892717，比例 200 直接 `OverflowError`。使用稳定连续门控，固定 θ、更新频率和阻尼下限。
29. **Intruder 统计误报。** `probes.py:260–273`。仅与原 top-k 比较，`diag(2,1)→diag(2,3)`、k=1 即把旧次主轴误判为入侵。按[理论原文](https://arxiv.org/html/2607.23711v2)比较所有预训练方向，并明确谱边界估计。
30. **CKA 统计推断缺失。** `train_kd.py:245–273`、`probes.py:154–199`。丢弃序列块，仅对有限层取均值。保留序列级配对 bootstrap、固定层覆盖率，避免把相关 token 当独立样本。

## 四、P1/P2 — 评测与单测盲区

31. **P1 正则误判已复现。** `eval_harness.py:55–88,219–221`。`#### 3\n#### 4` 取 3，`#### 1/2` 取 1，`#### 42.` 保留句号，`I think the answer is D` 取 I。优先最后显式答案、限制候选集合、双侧规范化，宽松提取单列。
32. **P1 EOS/CIF 事件混淆。** `eval_harness.py:206–231`、`probes.py:340–345,485–496`。外部 stop 被当 EOS，某些记录同时计终止与截断。保存 [vLLM stop_reason](https://docs.vllm.ai/en/stable/api/vllm/outputs/) 和末 token，互斥定义终止事件，限制虚拟预算不超过真实观测上限。
33. **P1 统计函数可产生虚假证据。** `eval_harness.py:102–171`。仅按长度配对，空集返回零，NaN 输入可得 Spearman=1。按题 ID 对齐，拒绝非有限值，预测排名使用 `−KD`，按题和训练种子分层估计区间。
34. **P2 LoRA+ 分组边界。** `scaling.py:344–368`。普通 DoRA magnitude 正确采用基础 LR、零衰减，但 `lora_B.default.bias` 仍可能吃倍率。限定 B 矩阵。
35. **P2 可复现性。** `train_kd.py:340,389–426,557–587`。非 DDP shuffle 与模型初始化共享 RNG，改变 rank 可能改变数据顺序。分离采样与 rollout 随机源，强制保存最终模型及运行清单。
36. **P2 复读检测过窄。** `probes.py:304–311` 只检测固定 32 字周期，漏掉 `tests/test_invariants.py:472` 的 `abc×40`，测试未断言复读率。
37. **P1 单测缺口。** `tests/test_invariants.py:146–303,335–376,444–567`。补齐加权 T/T−1、端点、双卡稀疏及全空、真实尾窗、CLI 缩放、PEFT DoRA 重载、极端尾桶、七区错位、门控生效及 CIF 守恒测试。

**明确核验通过：** `losses.py:39–96,143–218` 标准单 token shift、五类散度内点、学生概率求导、加权与未加权 KD 单次 T² 缩放正确。`probes.py:49–150` 的两种 CKA 公式及对齐正确。`scaling.py:388–396` 普通 Linear DoRA 的 `m·normalize_rows(W₀+sBA)−W₀` 及整体 Δ 的 WiSE-FT 插值正确。

## 五、方案红队与可证伪性裁决

| 等级 | 位置 | 红队裁决与修复 |
|---|---|---|
| P0 | `05:3–5`、`train_kd.py:352–376,445,554` | 零旧数据缺乏可审计保障。独立空目录、全新 run ID、样本及教师轨迹哈希、代码与模型 revision、跨集合近重复排查，主表仅由本轮清单生成。 |
| P0 | `05:50–51`、`02:33–34` | 三缩放在 r=64 重合，27 格只有 21 种独立配置。Stage-2 仅两个秩，无法识别目标与缩放指数交互。CE 和至少一种 KD 必须完整交叉，边界最优扩扫 LR，独立 dev 选参、test 验证。 |
| P1 | `02:34,66` | ΔW 有效秩、任务得分不能证明梯度本征维度。须同 checkpoint、同 token 预算实测各领域稠密梯度谱，并匹配更新范数与输出 KL。 |
| P1 | `05:28,32`、`train_kd.py:80–126` | 4096 不保证自然完答。drop 形成长度选择偏差，preserve_eos 人造结束。分别报告原生完答、补 EOS、截断和丢弃率。 |
| P1 | `05:33,54`、`scaling.py:78–80` | 默认遗漏 [Qwen3.5 DeltaNet 的 in_proj_qkv/z/b/a、out_proj](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L531-L537)。逐架构匹配模块及可训练参数预算。OLMo 宜做独立同族复验，不能替代混合层实验。 |
| P1 | `05:39,49–55`、`02:44,61` | λ 网格和解码协议不一致。32 GPU-h 没有吞吐依据，Stage-1 光 27 格平均仅 22.2 GPU 分钟。先 pilot 定标，冻结主实验，再分配扩展预算。 |

**方法 A：当前不通过。** `05:42–44` 对比 `02:159–163` 删减了重要基线。[Intruder Threshold 原文](https://arxiv.org/html/2607.23711v2) 已有 spike-budget 干预。必须加入该方法、PiSSA、等范数全局阻尼、随机层阻尼及独调 Full-KD。预注册通用能力非劣容限和目标增益下限，要求配对区间通过。方法失败不能自动算作理论验证，阈值预测能力需另测。

**方法 B：当前不通过。** `05:45–47`、`02:170–174`。[DFT 原文](https://arxiv.org/html/2508.05629v1) 使用 `stopgrad(p_student(y))×CE`，并非均匀概率。加入 DFT、均匀 SKL、随机分区、仅 EOS 调权和独调 Full-KD。预算 100 下，将错误交卷从第 90 移至第 110 token 即可让 `F_wrong` 从 1 降至 0。必须联合要求 `F_correct↑、F_wrong↓、S_open及长度不劣`，另验 RSR。

## 六、清华毕业期刊定位

- **P0 认定风险。** `05:14–21`、`02:75–85,93–95,105,113–115`。[清华公开 TH-CPL 2019 版第12–13页](https://numbda.cs.tsinghua.edu.cn/~yuwj/TH-CPL.pdf#page=12) 将 **TACL、TNNLS、PR 均列 B 类**，直接与方案 TACL=A 冲突。[CCF 官方人工智能目录](https://www.ccf.org.cn/Academic_Evaluation/AI/) 也均列 B。
- **P0 毕业积分依据不足。** A=4、B=2、博士6分没有得到适用文件支持。[清华学位授予办法第十四条](https://www.tsinghua.edu.cn/info/1236/124249.htm) 明确具体标准由分委员会制定。当前院系、入学年份对应版本未核实，不能承诺毕业保险。
- **P1 TACL** 适合语言蒸馏机制实证。遗漏[官方投稿限制](https://transacl.org/index.php/tacl/about/submissions)，包括近9个月 ARR/指定 ACL 系会议投稿限制，以及初稿正文10页上限。
- **P1 TNNLS / PR** 分别适合有独立创新的优化方法、表征与谱几何研究。删除无可靠依据的确定录用周期及“快车道”承诺。
- **P1 TMLR** 适合严谨缩放研究与负结果。[官方 FAQ](https://jmlr.org/tmlr/faq.html) 仅给约9周决策目标，不作保证。WoS 及适用毕业认定尚未完成一手核验，避免单押。

**最终裁决：Rank–LR 科学问题值得继续，现有实验矩阵不足以证伪缩放指数变化，方法 A/B 尚未形成可执行、可归因的实验闭环。优先修复 P0，再进行小规模定标，暂缓 32 GPU-h 全矩阵。**

[自身额度/上下文记录: Codex（GPT-6）｜思考档位未公开｜剩余额度及上下文用量不可见]

<!-- astra_telemetry: {"model": "gpt-6.3-astra", "effort": "ultra", "in": 5265712, "cache": 5160576, "out": 14422} -->
