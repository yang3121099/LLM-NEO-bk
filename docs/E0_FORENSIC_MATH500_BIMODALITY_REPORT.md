# E0 Zero-GPU Forensic Audit Report (v2 — Exact Literal Recount & Live Clean-A100 Verdict!)

**Timestamp**: 2026-12-15 23:32 CST
**Updated After**:
1. `gpt-6.3-astra @ ultra` Pre-Flight Audit (`17_astra_ultra_wave3_preflight_gate.md`, Section 3 exact literal recount separating the 4 exact boxed demonstration answers `{"[2,5)", "24", "16", "\\frac{5}{6}"}` from demonstration operands `{"2", "12"}`);
2. **LIVE Decisive Verdict from UK `vast-65993250` (`A100-80GB`, `mb=4, ga=4`, canonical `61bf48ff` corpus, commit `db153d4`)**: **`s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42` scored `MATH-500 = 56.8%` (`strict_boxed_acc = 56.6%`) and `GSM8K = 75.97%`!**

---

## 1. Live Smoking-Gun Confirmation of Fable Round-2's Prediction!
In `16_fable_xhigh_round2_cross_review_synthesis.md` (Line 41), Fable staked its entire Round-2 root-cause diagnosis on a pre-registered live prediction for `s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42` running on UK `A100-80GB` (`GPU 1`):
- **Same canonical dataset (`dataset_sha256 = 61bf48ffb9...`)** and **same `SeqKD r=8 @ 2e-5` objective** that collapsed to **`17.2%` `MATH-500` / `64.44%` `GSM8K`** on `vast_65875732` (`RTX 5090`, `mb=1, ga=16`);
- **Actual live `A100-80GB` (`mb=4, ga=4`) result (`2026-12-15T15:27Z`)**:
  * **`MATH-500 = 56.80%`** (`strict_boxed_acc = 56.60%`, `natural_eos_rate = 44.8%`, `stop_string_rate = 41.0%`)!
  * **`GSM8K = 75.97%`** (`natural_eos_rate = 99.39%`)!
  * **`MMLU = 58.72%`**, **`ARC-Challenge = 78.41%`**!

This **+39.60 pp** jump on `MATH-500` (`17.2% -> 56.8%`) on the **exact same canonical `61bf48ff` corpus and `SeqKD r=8 @ 2e-5` hyperparameters** establishes that:
1. The `10%–24%` `MATH-500` collapse is **NOT** caused by `SeqKD` or by the canonical `61bf48ff` dataset; it is tied to the `vast_65875732` (`RTX 5090`, `(mb=1, ga=16)`) execution regime rather than an inherent failure of sequence-level distillation. *(Nuanced pre-`G2` attribution note: because UK `A100` `s42` [`(mb=4, ga=4)`] and `vast_65875732` `s43/s44` [`(mb=1, ga=16)`] co-varied across seed, hardware, micro-batch schedule, and host runtime state, orthogonal causal separation between `(mb=1, ga=16)` vs. `in_process_export` vs. `saved_bundle_remerge` vs. `vast_65875732` consumer-host runtime is deferred to the controlled `Wave-3 G2` `2×2` dual-export design on clean datacenter GPUs.)*
2. **Live `Wave-3 G1` Forensic Re-Merge Confirmation (`vast-66043164`, `H200 NVL 143.8GB`)**: Re-merging the vaulted `s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42` adapter (`source_weights_sha256 = e1e83d458a0dd31c...`) from scratch via `saved_bundle_remerge` on `H200 NVL` achieved **`inproc_final_probe_ce = 0.423400` vs `exported_probe_ce = 0.424854` (`abs_probe_ce_diff = 0.001454 <= 0.01`, `34360.0` valid tokens -> `PASSED`)**, **`MATH-500 = 58.0%`** (`strict_first_box = 57.4%`, `strict_last_box = 57.4%`, `demo_literal_wrong_rate = 0.8%` [`4/500`]), and **`GSM8K = 76.80%`** (while untrained `Qwen3-1.7B-Base` scored `41.2%` `MATH-500` / `67.93%` `GSM8K` in `G1` and `40.60%` in full Core-6 `H200` eval, matching `40.60%` on `vast_65875732`).
3. Quarantining `vast_65875732` consumer-GPU `(1,16)` outputs and running `Wave-3` (`G1 -> G2 -> G3 -> G4`) strictly on clean datacenter GPUs (`A100-80GB / PRO 6000 96GB / H200`) is 100% essential and scientifically decisive.

---

## 2. Corrected Exact 4-Literal vs. Legacy Operand-Inclusive Match Counts (`N = 500` MATH-500 Items)
Per Astra `@ ultra` Section 3, `eval_harness.py:348–359` has **four** exact boxed demonstration answers:
- **`MATH_4SHOT_LITERAL_ANSWERS = {"[2,5)", "24", "16", "\\frac{5}{6}"}`** (whereas `"2"` and `"12"` are operands inside Demonstration #2 `det(A)=2, det(B)=12`).

Separating strict 4-literal wrong-answer matches (`/ 500`) from the earlier operand-inclusive count (`/ 500`) — and explicitly distinguishing the `SKL r=8` anchor (`8/500 = 1.6%`) from UK clean-`A100` `SeqKD r=8 s42` (`10/500 = 2.0%`) and `H200` `G1` re-merged `SeqKD r=8 s42` (`4/500 = 0.8%`):

| Representative Arm | Hardware / `(mb, ga)` | `MATH-500` Acc | **Exact 4-Literal Demo Wrong Matches (`[2,5)`, `24`, `16`, `\frac{5}{6}`)** | Operand-Inclusive (`+ 2, 12`) |
|---|---|---:|---:|---:|
| `s2a_qwen3_1p7b_skl_r8_lr2e-05_s42` (`vast_65852707` canonical) | Datacenter `A100` `(2,8)` | `53.2%` | **`8 / 500` (`1.6%`)** | `29 / 500` (`5.8%`) |
| `s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42` (`vast_65993250` live export) | Datacenter `A100` `(4,4)` | `56.8%` | **`10 / 500` (`2.0%`)** | `25 / 500` (`5.0%`) |
| `g1_hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100` (`vast_66043164` `G1` re-merge) | Datacenter `H200` `(4,4)` | `58.0%` | **`4 / 500` (`0.8%`)** | — |
| `s2b_qwen3_1p7b_skl_lowlr_r8_lr2p5e-06_s42` | `vast_65875732` `(1,16)` | `24.0%` | **`51 / 500` (`10.2%`)** | `108 / 500` (`21.6%`) |
| `s2b_qwen3_1p7b_skl_lowlr_r8_lr1e-05_s42` | `vast_65875732` `(1,16)` | `18.6%` | **`101 / 500` (`20.2%`)** | `175 / 500` (`35.0%`) |
| `s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s43` | `vast_65875732` `(1,16)` | `17.2%` | **`98 / 500` (`19.6%`)** | `173 / 500` (`34.6%`) |
| `s2a_qwen3_1p7b_pakd_align0_ce_only_r8_lr2e-05_s42` | `vast_65875732` `(1,16)` | `16.2%` | **`137 / 500` (`27.4%`)** | `197 / 500` (`39.4%`) |
| `s2a_qwen3_1p7b_pakd_align1_ce_only_r64_lr0p0002_s42` | `vast_65875732` `(1,16)` | `10.0%` | **`235 / 500` (`47.0%`)** | `292 / 500` (`58.4%`) |

*(Note: Mixed mirror copies of `s2a_qwen3_1p7b_skl_r8_lr2e-05_s42..44` inside `results_stage2/vast_65875732/` where `VERIFIED.json` and `metrics_*.json` had mismatched `source_weights_sha256` have been identified; `compile_master_results.py` and `Wave-3` bind strictly by matching `(source_weights_sha256, weights_sha256, training_hash, paired_sha256)`).*

---

## 3. Clean Datacenter `Wave-3 G2` Dual-Export Verdict & Smooth Low-LR `SKL r=8` Dose–Response Curve (2026-12-16)
1. **`Wave-3 G2` (`SKL r=8, lr=1e-5`, forced `mb=1` vs `mb=4` × `in_process_export` vs `saved_bundle_remerge` on ECC `RTX PRO 6000 96GB`)**:
   - Forced `mb=1, ga=16` (`w3_g2_qwen3_1p7b_skl_r8_lr1e-05_mb1_s42`): **`MATH-500 = 52.20%`**, **`Core-6 Macro = 59.02%`** (`+33.60 pp` vs `vast_65875732`'s `18.60%`).
   - Forced `mb=4, ga=4` (`w3_g2_qwen3_1p7b_skl_r8_lr1e-05_mb4_s42`): **`MATH-500 = 50.80%`**, **`Core-6 Macro = 58.99%`** (paired McNemar `p = 0.360` vs `mb=1`), refuting `mb=1`-induced optimization collapse.
   - Across all `311` exported tensors, `max_abs_diff` between `in_process_export` and `saved_bundle_remerge` is $2^{-11}$ (`mb=1`) and $2^{-10}$ (`mb=4`, ~2 BF16 ULPs), with held-out `probe/ce` discrepancies of `0.000112` and `0.000344` nats (`<= 0.01` gate). Under greedy long-chain `vLLM` decoding, those 2-ULP perturbations induce `43/500`–`46/500` item-level trajectory flips (~`1–2 pp` generative noise floor, never a `-30 pp` collapse). Accordingly, `vast_65875732` is framed strictly as a **quarantined execution-regime anomaly** without claiming unproven physical silicon damage.
2. **Smooth Monotone Low-LR `SKL r=8` Datacenter Trajectory (Zero Bimodality)**:
   - `Orig` (`lr = 0`): `MATH-500 = 40.60%` | `Macro = 56.95%`
   - `lr = 2.5e-6`: **`41.00%`** (`Macro = 56.45%`; vs `24.00%` on `vast_65875732`, `+17.00 pp`)
   - `lr = 5.0e-6`: **`43.60%`** (`Macro = 57.65%`; vs `22.60%` on `vast_65875732`, `+21.00 pp`)
   - `lr = 1.0e-5`: **`50.80%` (`mb=4`) / `52.20%` (`mb=1`)** (`Macro = 58.99% / 59.02%`; vs `18.60%` on `vast_65875732`)
   - `lr = 2.0e-5` (3-seed): **`52.87 ± 0.42%`** (`Macro = 58.67 ± 0.24%`)

---

## 4. Auxiliary Forensic Prompt–Parser Sensitivity Note (`chat_template` GSM8K `#### <answer>` Literal)
- In the auxiliary diagnostic harness `neo_modern/tools/diag_math_forensics.py` (`chat_template` interface only — **not** used in frozen `Core-6` `eval_harness.py`, which uses `4shot_plain` `Question: ... Answer:`), the GSM8K diagnostic prompt states `"end your response with #### <answer>"`.
- Base and distilled `Qwen3-1.7B` checkpoints literally echo the `<answer>` token before the number (`#### <answer> $18` on `1,250–1,258 / 1,319` items). Because frozen `extract_gsm8k_answer` extracts text following `####` and strips `$`/commas without stripping a literal `<answer>` prefix, raw `chat_template` GSM8K diagnostic scores read `1.06%–1.74%`, whereas stripping literal `<answer>` in memory restores **`59.74%–60.58%`**.
- Per frozen-evaluator discipline, `neo_modern/eval_harness.py` (`ef9aefaf...`) remains 100% untouched; both raw and placeholder-stripped `chat_template` GSM8K diagnostic rates are reported side-by-side in our evaluation-interface sensitivity analysis.
