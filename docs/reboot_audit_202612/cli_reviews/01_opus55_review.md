I've read the card, both handoff documents and `trainer.py`, and checked the ICASSP deadline and the LoRA learning-rate literature. Here is the review.

---

## 1. Venue comparison (deadline checked online; acceptance odds are my own estimates)

| Venue | Acceptance odds | Timeline | Fit for this kind of paper |
|---|---|---|---|
| **TMLR** | **Fairly high (~60%)**, if the claims match the evidence | Rolling submission; reviews plus revision take about 2–4 months, not the card's "4–6 weeks" | **Best fit.** It does not judge novelty. It only asks whether each claim is supported and whether someone will find it useful. That suits a scaling-rule study, a head-to-head of KD losses, and a section on where the method stops working. |
| EMNLP Findings (via ARR) | Medium (~40%) | ARR reviews on a roughly 2-month cycle, then waiting for the next commitment deadline | The "LoRA+KD isn't new" reaction will come back. A resubmission must link the previous reviews and answer them all, including that only one run per setting was reported. |
| ICASSP | Medium to high, but **not usable now** | The **ICASSP 2027 full-paper deadline was 2026-09-23 and has passed.** The next one is about September 2027, so this is now the **slowest** route. | A 4-page paper can hold neither the 31×16 grid nor the CKA section. |
| IEEE TASLP | Medium | Often 4–8 months or more, with several rounds | NLP fits the journal's scope, but ML readers rarely see it, and the scaling-law angle earns little credit there. |

**First choice: TMLR.** **Fallback:** if TMLR rejects it, use those reviews to revise and go to ARR Findings. TASLP is the last resort. Don't plan around getting the J2C certification; treat it as a bonus.

## 2. Gaps in the story and three likely tough reviewer questions

**Gaps:**
- **(a) Act 2 states a hypothesis as a result.** "Low rank and Skew KL complement each other naturally" is an interaction claim. Supporting it needs an objective × parameterization (FKL/RKL/SKL × LoRA/Full) 2×3 comparison. Until that's run, write it as a hypothesis.
- **(b) Act 1's memory argument doesn't hold for 1–1.7B students.** An 8B teacher plus a 1B student with full KD fits on a single 96 GB card. The >230 GB OOM figure only applies at the Minitron-4B scale.
- **(c) Neither base student is really "clean".** Llama-3.2-1B was pretrained using Llama-3.1 logits as targets. Qwen3-Base was also mid-trained on a lot of synthetic reasoning data. Drop the "flat, unaligned plain" wording. Also, Qwen3-8B → 1.7B is a second model family, not cross-family distillation: the tokenizer is shared, and the current code requires the teacher and student vocabularies to match.
- **(d) Qwen3-8B in thinking mode often produces more than 2,048 tokens on math.** That would reintroduce the truncation and missing-EOS problem. Generate teacher data in non-thinking mode, or raise `cutoff_len` to 4096 for the math subset.
- **(e) Code check:** `trainer.py:129-133` does compute the KL over unshifted logits, so the off-by-one diagnosis is correct. There is also no temperature at all yet, so the T² factor only matters once you add a temperature.

**Q1: "Is the Rank×LR ridge just an artifact of α=2r?"** This is the most dangerous question. With α=2r the scaling factor stays at 2, so the effective update size grows with rank. *LoRA Without Regret* (Thinking Machines, 2025) found that with 1/r scaling the optimal LR changes by less than 2× between r=4 and r=512. arXiv 2602.06204 (2026) found that whether the optimum stays fixed across ranks depends on the init and α settings.
→ **Minimal fix:** run r∈{8,64,512} under three scaling rules (α=2r / rsLoRA / fixed α), with 3 LRs each. Plot score against effective step size, roughly η·α/r·√r. If the curves collapse onto one line, report that collapse as the finding. If they don't, that is the KD-specific evidence.

**Q2: "What here is specific to distillation, and isn't the base student mostly learning the chat format?"**
→ **Fix:**
- Add CE-only SFT on the same teacher-generated data (the SeqKD baseline) to the Q1 cross-section. That separates logit-level knowledge from the data and format effect.
- Score every model, original base included, with the same few-shot plain prompts (no chat template).
- Report format and parse failure rates separately from accuracy.

**Q3: "If Full-KD fits at 1B and wins after LR tuning plus WiSE-FT, why use LoRA?"**
→ **Fix:**
- Plot a two-axis frontier of target-task gain vs. retained general ability, and show where LoRA is Pareto-optimal.
- Measure memory and throughput under identical settings.
- Reuse the existing Minitron-4B OOM data as the large-scale evidence; it needs no new training.

**Bonus (Act 4):** Token-CKA as an early tuning signal must beat a trivial baseline: validation KL at the same step. Report Spearman correlation with final scores over the grid, plus top-k hit rate. If it doesn't beat validation KL, move it to diagnostics only.

## 3. Cutting the experiments to fit about 30 GPU-hours

**Rough cost:** one 1B run (10k samples × 2,048 tokens, with the teacher running online) plus a vLLM eval is about 1 GPU-hour. The card's Blocks 1–3 add up to more than 100 GPU-hours, so they must be cut.

**Biggest saving: cache the teacher once offline.** Generate the teacher trajectories and top-K logits (K≈64, plus one bucket for the remaining probability mass) in a single pass of about 0.5 GPU-hours. Every later run then skips the teacher forward pass. Caveat: Reverse and Skew KL computed on top-K are biased, so say so in the paper or compute them on the full vocabulary for the main-table cells.

**Keep:**
1. **rsLoRA / scaling-rule cross-section** (about 9 points). It's the only defence against Q1.
2. **Full-KD with its own LR sweep (3 LRs) + WiSE-FT.** WiSE-FT is just weight interpolation, so it costs only evals; use 3 mixing coefficients.
3. **SFT on teacher outputs** (needed for Q2).
4. **Qwen3-8B → 1.7B-Base:** main-table arms only, 1 seed, plus a 3×3 ridge cross-section. It covers the Llama-3.2-1B logit-pretraining issue and generality.
5. **Skew-KL:** keep it, but only in the 2×3 objective × parameterization comparison. Don't cross it with every LoRA variant.

**Trim:**
- LoRA+ and MoSLoRA: one point each, in the appendix.
- Llama pruned-1B: one recovery row, 1 seed.
- Block 2: shrink to 3 ranks × 5 LRs (15 points) plus the cross-section above.
- 3 seeds only for the 3 key cells on the main pair; elsewhere, 3 grid points with 3 seeds to bound the noise.
- Block 3 (Base vs. Instruct): cut from 6 runs to a 2×2 in the appendix. TMLR reviewers won't care about the old ACL version.
- Eval: replace MMLU-Pro and BBH with log-prob MMLU / ARC-C plus GSM8K, MATH-500 and HumanEval+/MBPP+.

**The order matters:** the Q1 cross-section decides whether Act 3 can be the core contribution, so run it first (about 12 GPU-hours) before spending on anything else.

---

I didn't run the Python script you pasted, because the review brief says not to modify any files and the script writes two: `01_opus55_review.md` and `quota_log.md`. If you want those records, run the script yourself.

Sources: [ICASSP 2027 Important Dates](https://2027.ieeeicassp.org/eventtype/important-dates/) · [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) · [arXiv 2602.06204](https://arxiv.org/abs/2602.06204)

[自身额度/上下文记录: claude-opus-5-5 @ high]
