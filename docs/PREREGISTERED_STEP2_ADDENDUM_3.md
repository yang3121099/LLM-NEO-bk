# Pre-Registered Step-2 Protocol (`Addendum 3`): Paired Supervision-Source, Teacher-Conditioning & Cross-Family Matrix (`625` Steps)

> **Status**: Frozen **PRIOR** to launching any `Step-2` (`p2_*`) training run on cloud GPUs. Committed to `reboot/modern-neo-2027` with independent GitHub UTC commit provenance and fail-closed verification in `neo_modern/tools/run_post_review_campaign.py`.
> **Scope**: Confirmatory pre-registration of the **26-run (`625`-step, `10,000`-example, `mb=4, ga=4, world_size=1`)** Step-2 paired matrix (`Qwen3-1.7B-Base <- Qwen3-8B` + `OLMo-2-0425-1B <- OLMo-2-1124-7B-Instruct`), co-primary endpoints, hierarchical `(seed × item)` bootstrap + TOST equivalence tests, four-regime `2×2` mechanism decomposition, `$W_\lambda$` displacement/dose-response protocol, and honest compute budget.
> **Frozen Upstream Benchmark Harness (`UNTOUCHED`)**:
> - `neo_modern/eval_harness.py` SHA-256: `ef9aefaf268204ef668fae38af7130482634c26fcec6d114278c25985ceff8ce`
> - `neo_modern/data_pipeline.py` SHA-256: `95ac9fbd53661127d544b8bbe4bf61d32fe23240ba06398477c49d1f7ccc6b91`

---

## 1. Exact Paired Experimental Matrix (`26` Runs, `max_steps = 625`, `N_common = 10,000`)

All paired arms share:
- **Exact Common Prompt & Tokenization Set (`N_common = 10,000`, `dropped = 0`)**: Verified via `enforce_exact_joint_valid_pair_count` across `R`, `T (align=False)`, and `T (align=True)` before training so every arm trains on the exact same `10,000` prompt orderings for `max_steps = 625` optimizer steps (`per_device_batch_size = 4, grad_accum_steps = 4, world_size = 1`, `LoRA r = 8, alpha = 16, lr = 2e-5`).
- **Same-Seed Physical GPU Co-Location & Host-Reclamation Rule (`Fable P1-8` & `Astra R8 §5.3`)**: Every within-family seed block (`Qwen3-1.7B: 31001 -> Card 0, 31002 -> Card 1, 31003 -> Card 2`; `OLMo-2-1B: 31001 -> Card 0, 31002 -> Card 2` to balance 3-card wall-clock because `Qwen 31003` lacks `P/E/W_lambda`) executes **all** paired arms of that `(family, seed)` block (both training and evaluation) on the **same physical datacenter GPU** (verified via non-empty `assigned_physical_gpu` `(name, uuid)` parity across `hardware_and_stack` and `training_hardware_and_stack` in `phase_step2_analyze`), eliminating cross-card hardware confounding on every primary and secondary within-family contrast. If a cloud instance is preempted or reclaimed mid-seed before a seed shard completes, the **entire incomplete seed block** is re-executed on a single replacement physical GPU rather than mixing cross-card evaluations within a seed.
- **Staged Canary Launch Discipline (`Fable §7.6` & `Astra R14 §5.4`)**: Step-1 fixed-weight audits + zero-GPU/real-data asset preparation verification run first on `1×` datacenter GPU (`96GB RTX PRO 6000` / `80GB A100`), followed by the exact single-seed (`s31001`) end-to-end canary shard (`--phase step2_shard --num_cards 3 --shard_idx 0`, `11` runs when `OLMo-2` is enabled or `7` runs when skipped; NEVER `--num_cards 1`, which spans all 3 seeds!) AND independent remote Private HF vault readback verification (`train -> eval -> vault -> remote readback validate`) before leasing the remaining multi-seed cards (`--num_cards 3 --shard_idx 1` and `--shard_idx 2`).

### 1.1 `Qwen3-1.7B-Base <- Qwen3-8B` Core Arms (`3` Seeds: `31001, 31002, 31003` = `15` Runs)
1. **`Arm R` (`p2_qwen3_1p7b_armR_source_sft_r8_lr2e-05_s*`)**: Standard CE SFT on authentic seed-dataset ground-truth responses (`generator_model = "source_ground_truth:8_seed_datasets"`, strict within-source recovery, `>=99%` prompt hash agreement, zero fabricated `teacher_finish_reason`; transparent disclosure: dataset ground-truth responses terminate naturally and GSM8K train answers carry native `####` formatting).
2. **`Arm N` (`p2_qwen3_1p7b_armN_nonmath_seqkd_r8_lr2e-05_s*`)**: Standard CE SFT where all math-domain and hidden-math rows in `T` (including Magpie `task_category in {Math, Reasoning, Data analysis, ...}`) are replaced by stratified multi-source non-math `Qwen3-8B` trajectories matched in post-tokenization supervised label count (`|L_N - L_T| / L_T <= 2%`), greedy-first matching of all available `2048`-token truncated non-math trajectories with full-`10,000`-corpus natural-EOS parity `|EOS_full(N) - EOS_full(T)| <= 3.5 pp` (`0.035`) and replaced-subset `|EOS_sel(N) - EOS_rep(T)| <= 8.0 pp` (`0.08` — reflecting the natural domain truncation difference under `Qwen3-8B` `max_new_tokens=2048` between long competition math proofs [`~9.56%`] and general/code responses [`~0.69%–1.07%`] without artificially oversampling pathological runaway non-math truncations), and exact teacher decoding parameters (`temperature=0.2, top_p=0.95, max_new_tokens=2048, max_prompt_tokens=1900, enable_thinking=False`).
3. **`Arm T` (`p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s*`)**: Standard CE SFT (`SeqKD`) on `Qwen3-8B` trajectories over the exact `10,000` prompts of `R`.
4. **`Arm K_bare` (`p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s*`)**: Token-level Skew-KL (`kd_ratio=0.5, skew_alpha=0.1`) on `T` with `teacher_chat_prefix_align=False, eos_kd_mode="standard"`.
5. **`Arm K_chat` (`p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s*`)**: Token-level Skew-KL (`kd_ratio=0.5, skew_alpha=0.1`) on `T` with `teacher_chat_prefix_align=True, eos_kd_mode="ce_only"`.

### 1.2 `Qwen3-1.7B-Base` `2×2` Prefix-vs-EOS Mechanism Factorial (`2` Seeds: `31001, 31002` = `4` Additional Runs)
Completes the `2×2` grid `{align=0, align=1} × {eos=standard, eos=ce_only}` on seeds `31001, 31002`:
6. **`Arm P` (`prefix_only`)**: `teacher_chat_prefix_align=True, eos_kd_mode="standard"`.
7. **`Arm E` (`eos_only`)**: `teacher_chat_prefix_align=False, eos_kd_mode="ce_only"`.

### 1.3 `OLMo-2-0425-1B <- OLMo-2-1124-7B-Instruct` Shared-EOS (`100257`) Cross-Family Replication (`7` Runs)
- **Pre-Flight Gate (Evaluated Once in `Step 1` Before Leasing Step-2 GPUs)**:
  1. Full-corpus subword parity (`0` content subword mismatches) + `student_eos_token_id == teacher_eos_token_id == 100257` + verification that `teacher_tokenizer.apply_chat_template` terminates assistant turns with `100257`;
  2. `Orig` (`OLMo-2-0425-1B`) unstopped `GSM8K` `gsm8k_natural_eos_before_delim >= 0.80` (authenticated in `olmo2_orig_precondition.json` and cross-checked against independent `audit_metrics_orig_olmo2_0425_1b.json` + 1,319-row `audit_gsm8k_paired_orig_olmo2_0425_1b.json`). If `< 0.80`, the 7 `OLMo-2` runs are automatically skipped prior to Step-2 launch without post-hoc selection (and any orphan `p2_olmo2_1b_*` artifacts fail closed).
- **Arms (when enabled)**: `Arm R` (`s31001`) + paired `Arm T`, `Arm K_bare`, `Arm K_chat` (`s31001 -> Card 0, s31002 -> Card 2`, preserving 100% within-seed single-GPU co-location while balancing 3-card wall-clock), all evaluated on both unstopped `GSM8K` and `MATH-Heldout-1600`.

---

## 2. Exact Co-Primary Endpoints, Statistical Estimator & Outcome Decision Tree

### 2.1 Exact JSON Endpoint Definitions
1. **Co-Primary Endpoint 1 — Teacher-Trajectory vs. Source-Ground-Truth Mathematical Transfer (`T - R`, Total Trajectory-Replacement Effect, `Fable P1-15`)**:
   - **Benchmark**: Zero-overlap stratified `MATH-Heldout-1600` (`1,600` single-`\boxed{}` items disjoint from `MATH-500`, `GSM8K`, 4-shot prefixes, probes, and all `R/T/N/OLMo` prompts & responses; phrasing disclosed transparently as *disjoint from fine-tuning and evaluation corpora*, noting that Step-1 seed-42 diagnostics observe Heldout-1600 prior to fresh Step-2 seeds `31001..31003`, `Fable P2`).
   - **Exact Field**: `fair_first_answer_correct` in `audit_heldout1600_paired_<run_id>.json` (concise `\boxed{}` contract-fair prompt, `stop=None`, scored on the first problem solution before any `\nProblem:` delimiter).
   - **Interpretive Scope (`Fable P1-15`)**: Because `T` and `R` share the exact `10,000` prompts while differing naturally in teacher response length, `\boxed{}` density, and `397 / 10,000` teacher length-truncated rows vs natural ground-truth endings, `T - R` is interpreted transparently as the **total effect of replacing seed-dataset ground-truth responses with chat-teacher trajectories** (co-reporting supervised token counts, response length, natural-EOS rate, and strict-boxed vs fallback accuracy per arm).
2. **Co-Primary Endpoint 2 — Distillation-Specific Self-Termination Preservation (`K_chat - K_bare`)**:
   - **Benchmark**: Full `GSM8K` test (`1,319` items) under true external stop-string disabling (`stop=None`, recognizing all native EOS IDs in `eos_id_set`).
   - **Exact Field**: `self_terminated_correct` in `audit_gsm8k_paired_<run_id>.json` (`first_answer_correct == 1` AND native EOS emitted prior to any hallucinated `\nQuestion:` delimiter).
   - *(Threshold rationale)*: Step 2 uses `>= +30.0 pp` on `1.7B` (where clean Stage-2A anchored a `~68 pp` self-terminated gap), whereas `Addendum 2` uses `>= +25.0 pp` on `4B` (`H_4B_stop`) to allow modest scale attenuation at larger base capacity.

### 2.2 Primary Statistical Estimator & Multiple-Testing Rule
- **Primary Estimator**: Two-level **`(seed × item)` hierarchical paired bootstrap** (`hierarchical_seed_item_bootstrap_diff`, `4,000` resamples over canonically ID-sorted item vectors so finite resampling is strictly permutation-invariant, `Astra R7 #1`), co-reported side-by-side with **exact seed-level Student-$t$ 95% confidence intervals (`df = S - 1`, `Fable P1-13`)** and item-level pooled bootstrap (`paired_bootstrap_diff` on seed-averaged item scores), plus 3-seed pooled domain interface recovery (`interface_recovery_seed_pooled`, `Fable P1-11`).
- **Co-Primary Family (`m = 2`)**: Holm-Bonferroni adjustment across the 2 co-primary endpoints (`Outcome I` additionally acts as an intersection-union test requiring **both** endpoints to pass simultaneously).
- **Equivalence Test for `Outcome II` (`TOST`)**: Two One-Sided Tests (`90%` hierarchical bootstrap confidence interval `[tost_90ci_low, tost_90ci_high]`) strictly inside `[-2.0 pp, +2.0 pp]` (`[-0.02, +0.02]`), transparently noting finite-sample power constraints at `1,600` items (`SE ~ 0.9–1.1 pp`, `Fable P1-12`).

### 2.3 Locked Outcome Tree (`evaluate_step2_outcome_tree`)
- **`Outcome I` (*Both Mathematical Competence and Interface Contracts Transfer*)**:
  1. `mean(K_chat - K_bare)` on GSM8K `self_terminated_correct >= +30.0 pp` (`+0.30`), positive on all seeds, Holm `p < 0.05`; **AND**
  2. `mean(T - R)` on `MATH-Heldout-1600` `fair_first_answer_correct >= +3.0 pp` (`+0.03`), positive on all seeds, hierarchical `95%` `ci_low > 0`, Holm `p < 0.05`.
- **`Outcome II` (*Chat-to-Base Gains Are Primarily Interface Contracts + Source Prompt/Answer Exposure*)**:
  1. `mean(K_chat - K_bare)` on GSM8K `self_terminated_correct >= +30.0 pp` (`+0.30`), positive on all seeds; **AND**
  2. `|mean(T - R)| <= 2.0 pp` (`0.02`) **AND** TOST `90%` hierarchical CI strictly within `[-2.0 pp, +2.0 pp]`; **AND**
  3. Maximum measured MCQ (`MMLU-Strat2000`) or Code (`HumanEval+`) interface recovery ratio `R >= 0.50` across `K_chat` vs `Orig`.
- **`Outcome III` (*Falsification of Both Stopping and Interface-Recovery Claims*)**:
  - `mean(K_chat - K_bare) < +10.0 pp` (`0.10`) on fresh seeds **AND** `max_interface_recovery_ratio < 0.25`.
- **`Outcome Undecided` & Exact One-Time Pre-Registered `Seed 31004` Sensitivity Rule (`Fable P1-13`)**:
  - The **3-seed (`31001, 31002, 31003`) outcome table is declared the primary confirmatory adjudication** (without alpha inflation).
  - Iff `is_eligible_for_one_time_31004_extension(outcome_tree_3seed)` holds — specifically: (1) 3-seed outcome is `Outcome_Undecided...`, (2) co-primary stopping `mean(K_chat - K_bare) >= +30.0 pp`, all 3 seeds `> 0`, Holm `p < 0.05` ALREADY holds, (3) `-2.0 pp <= mean(T - R) < +4.0 pp` (`-0.02 <= diff < 0.04`), AND (4) neither `Outcome I` nor `±2.0 pp` TOST `90%` CI equivalence (`|diff| <= 0.02` & `tost_equivalent_90ci == True`) is already established — we execute **at most one** CAS-locked (`parent_commit`) full-block sensitivity extension adding seed `31004` across all 5 Qwen core arms (`R, N, T, K_bare, K_chat`) on a single card, re-evaluate once, and co-report **both** the primary confirmatory 3-seed table and the 4-seed sensitivity table verbatim. No further seed additions are permitted.

---

## 3. Secondary / Descriptive Mechanistic Analyses (Outside Primary Holm Family)

1. **Secondary Contrasts** (Holm-adjusted within the secondary family):
   - `T - N` on `MATH-Heldout-1600` (domain-specific math trajectories vs matched non-math teacher text);
   - `K_chat - T` on `MATH-Heldout-1600` (token-level teacher probabilities vs teacher text alone);
   - `T - K_bare` on unstopped `GSM8K` `self_terminated_correct` (demonstrating that bare-prefix probability matching actively destroys stopping relative to teacher-text SFT).
2. **Four-Regime `2×2` Prefix-vs-EOS Decomposition (`compute_two_by_two_prefix_eos_factorial`, Seeds `31001, 31002`)**:
   - Evaluated on paired seeds `31001, 31002` (`K_bare, P, E, K_chat`) over unstopped `GSM8K` `self_terminated_correct` (and co-reported on `natural_eos_before_next_question_rate`). To avoid dividing by near-zero noise (`Astra R8 §5.2`), regime ratios are evaluated iff `|Total| = |mean(K_chat - K_bare)| >= 1.0 pp` (`0.01`, using exact rational arithmetic; if `|Total| < 1.0 pp` or outside the five named regimes below, attribution defaults conservatively to `"mixed_or_interaction"`):
     * `redundant_or_gate_either_fix_suffices`: `(P - K_bare)/Total >= 0.70`, `(E - K_bare)/Total >= 0.70`, and `I / Total <= -0.40` (fixing *either* teacher chat-prefix conditioning *or* terminal EOS KD masking suffices to prevent EOS suppression);
     * `synergistic_and_gate_both_fixes_required`: `(P - K_bare)/Total <= 0.35`, `(E - K_bare)/Total <= 0.35`, and `I / Total >= +0.40`;
     * `predominantly_teacher_prefix_conditioning`: `Delta_prefix / Total >= 0.70`, `|I| <= 0.35 |Total|`, and consistent per-seed effect direction (`Delta_prefix^{(s)} * Total > 0` across all paired seeds, `Astra R9 §5.2`);
     * `predominantly_terminal_eos_masking`: `Delta_eos / Total >= 0.70`, `|I| <= 0.35 |Total|`, and consistent per-seed effect direction (`Delta_eos^{(s)} * Total > 0` across all paired seeds, `Astra R9 §5.2`);
     * `additive_dual_contribution`: both `Delta_prefix / Total >= 0.25` and `Delta_eos / Total >= 0.25` with `|I| <= 0.35 |Total|`.
3. **`$W_\lambda$` `KL`-Matched Displacement Control & Zero-Training Pharmacological Dose-Response Curve (`Fable P0-2` & `Astra R7 #4`)**:
   - On seeds `31001, 31002`, split `qwen3_probe.jsonl` deterministically into disjoint calibration (even indices, `32` items) and verification (odd indices, `32` items) halves; solve `KL(Orig || W_0 + lambda^* Delta W_{K_chat}) == KL(Orig || K_bare)` on calibration using tightened solver tolerance `rel_tol = 0.005` (`0.5%`, `upper_bound = 1.25`), check disjoint `32`-item verification `KL` match (`<= 5%`), and audit `W_{lambda^*}(K_chat)` solo (`GSM8K`, `MATH-Heldout-1600`, `MCQ`, `Code`). **Adjudication & Graceful Secondary Fallback (`Fable P0-2`)**: If both calibration and disjoint verification relative `KL` errors are `<= 5%` (`kl_match_status == "matched"`), `W_{lambda^*}` is adjudicated against the pass criterion (`>= 80%` natural EOS rate and `>= +25.0 pp` self-terminated GSM8K advantage over `K_bare`). If finite-sample `32`-item verification `KL` drift exceeds `5%`, the secondary report records `kl_match_status = "not_adjudicable_kl_mismatch"` (`adjudicable = False`, `preregistered_w_lambda_hypothesis_passed = False`) with all raw `KL`s and `lambda^*` preserved, allowing co-primary Outcome I/II/III synthesis to complete without post-hoc code edits. (`W_lambda` and `doselam*` interpolations are excluded from leave-recipe-out predictor folds to prevent `K_chat` fold leakage, `Fable P1-16`.)
   - On seed `31001`, additionally sweep `lambda in {0.0, 0.25, 0.50, 0.75, lambda^*, 1.0, 1.25}` (zero training cost, uploading all `doselam*` raw audits, `Fable P1-7`) to trace the continuous `(KL, natural_EOS, Heldout-1600)` dose-response curve.

---

## 4. Honest Compute Budget & Runtime Optimizations

- **Step 1 + Asset Prep**: `~7.0–9.0 GPUh` on `1× A100 80GB` (`$0.91/h` -> **`~$6.5–$8.5`**), including `Orig` + `6` LoRA Gate-1A anchors, `11` single-vLLM-subprocess Three-Score audits, `OLMo-2` Orig precondition check, and `10k` `R/T/N` + `MATH-Heldout-1600` construction.
- **Step 2 (`26` Full `625`-Step Runs + `P0` + Sidecar Audits + `$W_\lambda$` Curve)**:
  - Training (`14` KD runs @ `1.0–1.8 GPUh` + `12` CE runs @ `0.4–0.6 GPUh`, overlapped via dual-stream `1 KD + 1 CE` on `80–96GB` cards or `2 KD + 1 CE` on `144GB H200`): `~16–24 GPUh` wall-clock across 3 seed-blocked shards (`~12–16 GPUh` if `OLMo-2` Orig precondition `< 80%` auto-skips the 7 `OLMo` runs).
  - Evaluation (Frozen `P0` + single-vLLM-session subprocess sidecar, skipping redundant MCQ/Code grids on `R/N/P/E` and parallelizing/deduplicating CPU code sandboxes): `~11–17 GPUh`.
  - **Honest Total Step-2 Envelope**: **`~27–41 GPUh`** (`~$24–$47` at Valley/Vast `$0.88–$1.15/GPUh`, or `~$45–$68` at `$1.65/GPUh` — well within the `$200` workspace sprint balance while transparently superseding the earlier `+$5` underestimate).

---

## 5. Cryptographic Implementation Binding (`Fail-Closed` Across All Campaign Phases, `12` Files)

Prior to executing any campaign phase (`prepare_step2_assets`, `step1_audit`, `step2_shard`, `step2_extension_31004`, or `step2_analyze`), `verify_addendum3_preregistration_binding` parses the JSON block below, verifies a clean tracked git working tree, and checks that all **12** frozen, treatment-defining, and runner files on disk match their registered SHA-256 digests byte-for-byte:

```json
{
  "addendum_version": "addendum_3_v2.11_locked",
  "implementation_sha256": {
    "neo_modern/eval_harness.py": "ef9aefaf268204ef668fae38af7130482634c26fcec6d114278c25985ceff8ce",
    "neo_modern/data_pipeline.py": "95ac9fbd53661127d544b8bbe4bf61d32fe23240ba06398477c49d1f7ccc6b91",
    "neo_modern/contract_audit_eval.py": "93ab11f08120c78da907c5404520a6b0652d0651088987d5f728c2e9f9c42d44",
    "neo_modern/step2_supervision_matrix.py": "8df96829af7279cb934b7ba30cdf9e5a625cfa3fcc8bb57c341ace3d92ab4f48",
    "neo_modern/tools/run_post_review_campaign.py": "33728a254756d793985cd7d02da115ae3a4daf38122b404b9d430d427a090c0f",
    "neo_modern/train_kd.py": "a04fdef31b78e3aaf7eca8ffa63e8aba7cca36dafb1438749b118b32290c32fe",
    "neo_modern/orchestrator.py": "b3f7cc9843ac5a321fc8d2a8fb766cfcd70fd6b89beaa5f8fc9acfc706c026c7",
    "neo_modern/losses.py": "fdb34787ef617de3b0418cdc384dc22cf369ac196afc90d8b08e5acd938052bd",
    "neo_modern/scaling.py": "bcceba48c5d1b892e46c5d46aee6a6bb1549d283ee35c415bbde0e5d42227883",
    "neo_modern/probes.py": "221dd522c0b609c1c141fac9eae8d109ddb5b506bbe061667cfb885ec08ee3ea",
    "neo_modern/stage2_specs.py": "6033987c89bf14e0ddef25455ea9886e40f0bcf2ce8d5eb46ce4a76ddc4d5676",
    "neo_modern/tools/wave3_decisive_verification.py": "3953820020caf523f37c2afe8a22e062030bae2adb175d8e98c5a00ef46818cb"
  }
}
```
