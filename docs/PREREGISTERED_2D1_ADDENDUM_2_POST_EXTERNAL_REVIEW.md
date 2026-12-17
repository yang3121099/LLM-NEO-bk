# Addendum 2 to Pre-Registered Batch 2D.1 Hypothesis — Post-External-Review Governance, Complete-Pool Preservation & Interface-Contract Predictions

- **Addendum 2 Timestamp (UTC)**: `2026-12-16T18:05:00Z` (`2026-12-17 02:05:00 CST`)
- **Prior Pre-Registration Documents (Preserved Untouched)**:
  1. `docs/PREREGISTERED_2D1_HYPOTHESIS_BEFORE_UNBLINDING.md` (commit `40ac350`, `2026-12-15T14:37:00Z`)
  2. `docs/PREREGISTERED_2D1_ADDENDUM_EXECUTION_GATE.md` (`2026-12-15T15:33:00Z`)
- **Blind Barrier Status at Time of Addendum 2**: **0 / 22** `s2d1_*` (`Qwen3-4B-Base <- Qwen3-8B`) candidates have been scored on downstream benchmarks (`frozen_blind_2d1.json` has not yet been generated; remaining `s2d1_*` runs are executing `--train_only_no_eval`).

---

## Eight Mandatory Pre-Unblinding Commitments (Per Converged 2-Round `L`-Level Audit & Pre-Run `L` Gate)

1. **Full Timeline & Prior Evidence Disclosure**:
   - This addendum records that two independent external peer reviews (`2026-12-16`) and a two-round `L`-level dual-CLI review (`Opus-5.5 @ high` + `Astra-6.3 @ ultra`) were completed after `1.7B` Stage-2A/2B and Wave-3 `G3` datacenter evidence was observed, and **before** any `Batch 2D.1` (`Qwen3-4B`) downstream evaluation or `frozen_blind_2d1.json` creation.
   - All `1.7B` observations (including the clean `A100` `SeqKD` vs `Bare-SKL` natural-EOS gap, `Wave-3 G3 gamma05` `MATH-500 = 54.20%`, and `A100X` vs `RTX PRO 6000` cross-hardware evaluation variance) are disclosed transparently as prior `1.7B` evidence motivating supplementary `4B` directional checks.

2. **Preservation of `P1` Exact Operational Definition & Retirement of Hardware-Confounded Mechanism Claims**:
   - `Prediction P1` retains its frozen operational metric from Addendum 1: exact 4-literal wrong-answer demonstration match rate `count(correct == 0 and parsed_answer.strip() in {"[2,5)", "24", "16", "\\frac{5}{6}"}) / 500`, where strictly `> 15%` requires `>= 76 / 500` items.
   - The earlier consumer-`RTX 5090` (`vast_65875732`) bimodal `10–24%` collapse interpretation is permanently withdrawn as an execution-chain artifact; `P1` is tested purely on clean datacenter executions without post-hoc threshold editing.

3. **Exact Preservation of Original `P2` Objective Ordering**:
   - `Prediction P2` is evaluated on the frozen `P0` Core-6 Macro protocol at matched `r=16, lr=2e-5` using the exact four comparisons from `40ac350`: `SKL` and `FKL` must each match or outperform `RKL` (`SKL >= RKL`, `FKL >= RKL`) and must each strictly outperform `SeqKD` (`SKL > SeqKD`, `FKL > SeqKD`), where multi-seed recipes (`SKL`, `FKL`, `SeqKD`) are aggregated by arithmetic mean across their registered seeds (`s42, s43, s44`) and `RKL` has single registered seed `s42`. Any direct `RKL` vs `SeqKD` comparison is supplementary and not part of `P2` pass/fail.

4. **Exact Preservation of Both Original `P3` Conditional Branches & Partial-`P1` Rule**:
   - Both original conditional branches of `Prediction P3` from `40ac350` are preserved verbatim on the 22-candidate Core-6 Macro selector evaluation:
     * **Positive `P1` Branch** (when `P1` holds across all three designated low-LR/SeqKD recipe units: `s2d1_qwen3_4b_skl_lowlr_r16_lr5e-06_s42` [`>= 76 / 500` echoes], `s2d1_qwen3_4b_skl_u1_r64_lr5e-06_s42` [`>= 76 / 500` echoes], and the 3-seed mean of `s2d1_qwen3_4b_seqkd_r16_lr2e-05_{s42,s43,s44}` [`> 15%` pooled across `1,500` items, i.e., `>= 226 / 1,500` wrong 4-literal echoes] AND each of the three units scores strictly lower on `MATH-500` than the 3-seed mean of `s2d1_qwen3_4b_skl_r16_lr2e-05_{s42,s43,s44}`): `min_func_drift_kl` suffers absolute `Regret@1 > 2.0 pp` (`0.020`) on Core-6 Macro.
     * **Immunity Branch** (when `0 / 3` of those units exceed the `>15%` echo threshold): `min_func_drift_kl` achieves strictly lower Core-6 Macro `Regret@1` than `min_cka_d100`.
     * **Partial `P1` or Echo-Without-Accuracy-Ordering Outcome** (`1 / 3` or `2 / 3` units exceeding `>15%` echo rate, OR `3 / 3` units exceeding `>15%` echo rate while one or more fails the `MATH-500 < SKL r=16` ordering condition): Recorded explicitly as `"P1_partial"` or `"P1_echo_without_accuracy_ordering"` respectively; both absolute `Regret@1(min_func_drift_kl)` and `Regret@1(min_func_drift_kl) - Regret@1(min_cka_d100)` are reported descriptively without claiming confirmatory validation of either conditional branch.
   - Exact ties in selector metric values are broken deterministically by lexicographically smallest `run_id`. Failed predictions are reported directly as failures with zero post-hoc substitution.

5. **Exact `22`-Candidate Pool Preservation (Zero Mid-Flight Truncation)**:
   - All **22** registered `s2d1_*` candidates (`20` LoRA runs + `2` Full-KD runs: `s2d1_qwen3_4b_fullkd_lr5e-06_s42` and `s2d1_qwen3_4b_fullkd_lr2e-05_s42`) are completed and retained so `validate_blind_freeze_json()` enforces exact `1:1` registry membership across all six pre-registered selector rankings.
   - Supplementary analyses (`20` LoRA-only pool, `14` unique-recipe seed-averaged pool, plus random-choice and fixed-recipe baselines) are reported alongside — never in place of — the primary `22`-candidate pool.

6. **Cryptographic Bundle Identity & Deterministic Duplicate Resolution**:
   - A complete training bundle is defined strictly as `{train_manifest.json, TRAIN_DONE.json, adapter_meta.json, co-located probe_trace.jsonl, and physical weights file (adapter_weights.safetensors for LoRA or tuned_weights.safetensors for Full-KD as declared in adapter_meta.json["weights_file"])}`.
   - Duplicate training directories are resolved strictly without filesystem `mtime` by preferring complete bundles and breaking ties by lexicographically smallest `(training_hash, weights_sha256, probe_trace_sha256, rel_path)`.
   - `frozen_blind_2d1.json` binds `candidate_weights_sha256`, `candidate_training_hashes`, `candidate_probe_trace_sha256`, and all six selector rankings with an independent Git/HF UTC commit timestamp prior to running any `2D.1` downstream benchmark evaluation (enforced both in `orchestrator.py` and in `neo_modern/contract_audit_eval.py`).

7. **Operationalized Supplementary Post-Review `4B` Interface-Contract Hypotheses (Separate from Original 14-Test Holm Family)**:
   - Without altering the original 14-test Holm-Bonferroni family, we separately pre-register two operationalized `4B` interface-contract predictions for the *Competence vs. Interface Contracts* manuscript:
     * **`H_4B_stop` (Self-Termination Dissociation at 4B Scale)**: Evaluated on unstopped (`stop=None`) GSM8K (`1,319` items, Gate 1B `natural_eos_before_next_question_rate`, with frozen-`P0` `natural_eos_rate` co-reported) comparing the 3-seed mean of `s2d1_qwen3_4b_seqkd_r16_lr2e-05_{s42,s43,s44}` minus the 3-seed mean of `s2d1_qwen3_4b_skl_r16_lr2e-05_{s42,s43,s44}`. Confirmation requires a seed-mean difference **`>= +25.0 pp` (`0.250`)** AND positive direction on all `3 / 3` matched seeds (`s42, s43, s44`).
     * **`H_4B_contract` (Interface Recovery at 4B Scale)**: Evaluated across the **fixed 3-recipe × 2-domain matrix** comparing `{seed-mean SeqKD r=16 (s42..44), SeqKD r=64 (s42), seed-mean SKL r=64 (s42..44)}` against `Orig Qwen3-4B-Base` on:
       1. **`MMLU-Strat2000`** (exact same `2,000` stratified item IDs for raw `raw_r0_accuracy` and fair `semantic_agg_accuracy`, Gate 1D), and
       2. **`HumanEval+`** (`164` items: `plain_fewshot__offline_default_stops__literal_strict` as raw vs `plain_fewshot__no_early_stops__fence_ast_fair` as fair, Gate 1E).
       A recipe-domain cell is eligible iff raw loss `A^raw_Orig - A^raw_KD >= 0.020` (`2.0 pp`). If `0 / 6` cells meet `>= 2.0 pp` raw loss, `H_4B_contract` is recorded as `"not_applicable_no_2pp_raw_loss"` (not confirmed). Otherwise, confirmation requires at least one eligible cell to achieve recovery ratio **`R >= 0.25`** with Holm-Bonferroni-adjusted (across all eligible cells) paired-bootstrap numerator 95% lower bound `> 0.0`, while reporting all `6 / 6` cells verbatim.

8. **Transparent Disposition of `Batch 2D.2` (`OLMo-2`) Historical Blind Claim & Clean Execution Gate**:
   - Because `Batch 2D.2` (`OLMo-2-1B <- 7B`) had pre-quarantine downstream scores observed on `2026-12-15`, the original `2D.2` *blind selector validation* claim is permanently retired. Clean datacenter `OLMo-2` runs at `r=8, lr=2e-5` (`Orig, R, T, K_bare, K_chat`) serve strictly as an explicit cross-family supervision & shared-EOS-ID (`100257`) replication experiment, gated on datacenter execution verification (`>= 75 GiB` datacenter GPU allowlist and `export_probe_consistency_gate <= 0.01`).

9. **Single-Card & Single-Stack Unblinding Hardware Parity Rule (`Fable P1-14`)**:
   - Because `Regret@1` and `H_4B_contract` thresholds near `2.0 pp` are comparable in scale to cross-card evaluation shifts observed on `1.7B`, once all `22 / 22` `s2d1_*` candidates finish training and `frozen_blind_2d1.json` is cryptographically frozen on GitHub/Private HF, **all `22` candidates plus `Orig Qwen3-4B-Base` MUST be evaluated on one single physical datacenter GPU (`>= 80 GiB` A100 / `96 GiB` RTX PRO 6000 / `144 GiB` H200) and identical software stack (`torch`, `transformers`, `vllm`)** in a single evaluation pass (recorded via GPU UUID parity). If a host is reclaimed mid-unblinding, all `22` candidates + `Orig` are re-evaluated cleanly on the replacement card so zero cross-card variance enters `Regret@1`, `P1–P3`, `H_4B_stop`, or `H_4B_contract`.
