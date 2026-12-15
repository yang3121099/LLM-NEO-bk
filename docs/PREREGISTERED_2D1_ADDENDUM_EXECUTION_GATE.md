# Addendum to Pre-Registered Batch 2D.1 Hypothesis (`G0` Export Equivalence & Execution-Chain Control)

- **Addendum Timestamp (UTC)**: `2026-12-15T15:15:00Z` (`2026-12-15 23:15:00 CST`)
- **Status of `Batch 2D.1` Unblinding**: Still **0 / 22** downstream evaluations executed (`frozen_blind_2d1.json` not yet generated).
- **Original Pre-Registration File**: `docs/PREREGISTERED_2D1_HYPOTHESIS_BEFORE_UNBLINDING.md` (commit `40ac350`, untouched).

## Appended Confirmatory Audit Notes (Per Fable Round-2 Section 4)
1. **`G0` CPU Export-Path Equivalence Result (`2026-12-15T15:10Z`)**:
   - Tested `Qwen/Qwen3-1.7B-Base` across all `196` LoRA-injected linear modules (`r=8, alpha_2r`): in-process BF16 delta extraction (`train_kd.py:1857`) vs. saved-bundle FP32 re-merge (`train_kd.py:888`) produced **`0 / 196` mismatched layers (`max_abs_diff = 0.000000e+00`)**.
2. **Execution-Chain Isolation for `Batch 2D.1` (`Qwen3-4B <- 8B`)**:
   - All `2D.1` downstream evaluations (`--eval_pending_only --require_blind_freeze_json`) inherently run through `merge_saved_bundle_to_export_dir` (`saved_bundle_remerge`) on datacenter GPUs (`A100-80GB` / `H200` / `PRO 6000`, zero `RTX 5090` consumer nodes), and each run's `train_manifest.json` records its exact `per_device_batch_size` (`mb`) and `git_rev`.
   - As mandated by Fable Round-2, we will verify `G1` / `G2` execution-chain cleanliness before interpreting any `5e-6` low-LR valley on `1.7B` or `4B`.
