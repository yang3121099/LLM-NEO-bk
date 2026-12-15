# Addendum to Pre-Registered Batch 2D.1 Hypothesis (`G0` Export Equivalence, Live Clean-A100 Confirmation, & Identity-Binding Gate)

- **Addendum Timestamp (UTC)**: `2026-12-15T15:33:00Z` (`2026-12-15 23:33:00 CST`)
- **Original Pre-Registration File**: `docs/PREREGISTERED_2D1_HYPOTHESIS_BEFORE_UNBLINDING.md` (commit `40ac350`, untouched).

## Mandatory Pre-Unblinding Execution & Identity Commitments (Per Fable R2 & Astra `@ ultra` Section 7)
1. **Execution-Chain Confounding Active Hypothesis & `G1/G2` Gate**:
   - Live clean-`A100` (`vast-65993250`, `mb=4, ga=4`, `db153d4`) evaluation of `s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42` on canonical `61bf48ff` corpus scored **`MATH-500 = 56.8%` / `GSM8K = 75.97%`**, confirming that the `17.2%` collapse on `vast_65875732` (`RTX 5090`, `mb=1`) was an execution-chain artifact rather than an intrinsic `SeqKD` failure.
   - Execution-chain confounding therefore remains an active hypothesis: **`G1` must complete before `2D.1` downstream unblinding interpretation, and `G1/G2` must establish execution cleanliness (`>=75 GiB` datacenter GPU allowlist, `export_probe_consistency_gate <= 0.01`, actual `export_path_mode` logged) before any causal interpretation of low-LR (`5e-6`) arms.**
2. **Outcome-Independent Identity Resolution Rule for Duplicate Training Runs**:
   - Where a `2D.1` run ID was trained on more than one node prior to blind freeze (e.g., `s2d1_qwen3_4b_seqkd_r64_lr2e-05_s42` across `vast_65854832` [`64b5c3d`, `ba022de21b...`] and `vast_66020743` [`7ad7bf4`, `e8fd215e4d...`]), `compile_master_results.py` selects duplicate manifests deterministically **without using filesystem `mtime`**, preferring a complete `(TRAIN_DONE.json, adapter_meta.json, co-located probe_trace.jsonl)` bundle (with no cross-directory `probe_trace.jsonl` fallback on completed bundles) and breaking ties by lexicographically smallest `(training_hash, weights_sha256, probe_trace_sha256, rel_path)` — matching the unique `train_done_adapter.tar.zst` vaulted in Private HF (`yang31210999/gemini-icml2027-ops/llm_neo_stage2_2027/runs/<run_id>/`) and binding all three hashes (`candidate_weights_sha256`, `candidate_training_hashes`, `candidate_probe_trace_sha256`) in `frozen_blind_2d1.json` before any benchmark evaluation runs.
3. **Frozen Exact Literal Echo Metric Definition**:
   - Exact 4-literal `MATH-500` wrong-answer demonstration match rate is frozen as:
     `count(correct == 0 and parsed_answer.strip() in {"[2,5)", "24", "16", "\\frac{5}{6}"}) / 500`, reported separately from operand-inclusive legacy counts.
