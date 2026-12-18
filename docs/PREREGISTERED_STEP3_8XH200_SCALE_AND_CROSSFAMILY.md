# Pre-Registered Step 3 (`8×H200` `Fleet-v4.2`): Multi-Scale (`8B/14B <- 32B`) & Cross-Family (`Llama-3.1-8B`, `OLMo-2-7B`) Confirmatory Extension

- **Pre-Registration Version**: `step3_8xh200_fleet_v42_v1.3_locked`
- **Parent Base Commit**: `9921db1980d7502562453718342106db0db0095d` (`addendum_3_v2.11_locked` — all 12 core & frozen files preserved byte-for-byte)
- **Target Manuscript**: *What Does a Chat Teacher Transfer to a Base Student? Separating Trajectory Transfer from Interface Contracts in Language Model Distillation* (`#1 TACL -> #2 IEEE TASLP`)

---

## 1. Scientific Motivation & 4-Pillar Experimental Matrix (`21` Runs + `4` `Orig` Baselines + `3` Teachers)

Following `Step 1` (`Qwen3-1.7B` Three-Score Audit), `Batch 2D.1` (`Qwen3-4B` blind cohort), and `Step 2` (`Qwen3-1.7B` 3-seed supervision-source × teacher-conditioning matrix, where `OLMo-2-0425-1B` auto-skipped under pre-registered §1.3 due to `24.64% < 80%` `Orig` natural EOS), `Step 3` expands our empirical proof along **two orthogonal axes** on `8×H200` (`141 GiB` HBM3e):

1. **Large-Scale Frontier (`8B & 14B Students <- 32B Teacher`)**:
   - **`P1_QWEN3_8B_FROM_32B` (`Qwen/Qwen3-8B-Base <- Qwen/Qwen3-32B`, `6` runs, `mb=4, ga=4`)**:
     Tests `Arm R`, `Arm T`, `Arm K_bare`, `Arm K_chat (r=8, lr=2e-5)`, `Arm K_chat (r=64 naive lr=2e-5)`, and `Arm K_chat (r=64, gamma=0.5, lr=7.0710678e-6)` on `10,000` common prompts (`625` steps, `eff_bsz=16`).
   - **`P2_QWEN3_14B_FROM_32B` (`Qwen/Qwen3-14B-Base <- Qwen/Qwen3-32B`, `5` runs, `mb=2, ga=8`)**:
     Tests `Arm R`, `Arm T`, `Arm K_bare`, `Arm K_chat (r=8)`, and `Arm K_chat (r=64, gamma=0.5)` at `14B <- 32B` scale (`~106 GiB` single-GPU H200 footprint, zero tensor parallelism, zero CPU offload).

2. **Cross-Family Split-EOS vs. Shared-EOS Mechanistic Control (`Llama-3.1-8B` & `OLMo-2-1124-7B`)**:
   - **`P3_LLAMA31_8B` (`meta-llama/Llama-3.1-8B <- meta-llama/Llama-3.1-8B-Instruct`, `5` runs, `mb=4, ga=4`)**:
     Tests `Arm R`, `Arm T`, `Arm K_bare`, `Arm K_chat (r=8)`, and `Arm K_chat (r=64, gamma=0.5)` in a distinct **Split-EOS** family where the Chat teacher terminates turns with `<|eot_id|>` (`128009`) while the Base student terminates documents with `<|end_of_text|>` (`128001`).
   - **`P4_OLMO2_7B` (`allenai/OLMo-2-1124-7B <- allenai/OLMo-2-1124-7B-Instruct`, `5` runs, `mb=4, ga=4`)**:
     Tests `Arm R`, `Arm T`, `Arm K_bare`, `Arm K_chat (r=8)`, and `Arm K_chat (r=64, gamma=0.5)` in a **Shared-EOS** family where both teacher and student share `eos_token_id = 100257` (`<|endoftext|>`), reusing the pre-frozen `10,000`-row `olmo_r.jsonl` / `olmo_t.jsonl` corpora to isolate pure chat-prefix conditioning mismatch without EOS-symbol split. Unlike `Step 2` §1.3 (`1B`), `P3` and `P4` execute unconditionally regardless of `Orig` natural EOS rate to measure both EOS preservation and EOS installation regimes.

---

## 2. Pre-Registered Primary & Secondary Contrasts (`B = 10,000` Paired Bootstrap + Holm-Bonferroni)

All paired evaluations within each Pillar (`Orig` Row 1 + all trained Pillar students + Pillar teacher) execute on **one single physical H200 GPU** (`verified_single_eval_gpu_uuid` enforced fail-closed):

- **Primary Family (`8` tests across 4 Pillars, Holm-Bonferroni adjusted at $\alpha = 0.05$)**:
  1. **`C1` (Trajectory Transfer, `T - R`)**: Paired accuracy difference on `MATH-Heldout-1600` (`contract_fair_concise_boxed_eos_only`).
  2. **`C2` (Interface-Contract Alignment, `K_chat_r8 - K_bare_r8`)**: Paired difference on unstopped `GSM8K` `self_terminated_correct` (`1,319` items), testing whether Split-EOS Pillars (`P1, P2, P3`) exhibit severe `K_bare` EOS suppression recovered by `K_chat` while Shared-EOS `P4` (`OLMo-2-7B`) isolates pure prefix-conditioning effects.
- **Secondary Contrasts (Reported with `B = 10,000` 95% CIs & raw + adjusted p-values)**:
  3. **`C3` (Soft-Logit Gain Beyond Hard Trajectory, `K_chat_r8 - T`)** on `MATH-Heldout-1600` and `P0` Core-6 Macro.
  4. **`C4` (Rank–LR `1/sqrt(r)` Capability Frontier, `K_chat_r64_gamma05 - K_chat_r8`, plus `K_chat_r64_gamma05 - K_chat_r64_naive` on `P1`)** on `MATH-Heldout-1600` and `P0` Core-6 Macro.

---

## 3. `Fleet-v4.2` Operational & Security Invariants (`Astra-L` & Round-3 `size=M` Remediations)

1. **Outer `CUDA_VISIBLE_DEVICES`, Logical `LOCAL_RANK` & Zero `/dev/shm`**: Zero hardcoded physical GPU indices; rejects `/dev/shm` and `/run/shm` across `work_dir`, `HF_HOME`, `TMPDIR`, and `NEO_MERGED_ROOT` (preventing `orchestrator.detect_hardware_profile()` from selecting `/dev/shm/neo_merged`); preserves `CUDA_VISIBLE_DEVICES` byte-for-byte when 1 GPU is visible per worker (`per_rank` or 1-GPU slice), or maps logical slots strictly within the outer `CUDA_VISIBLE_DEVICES` token list.
2. **Zero-Trust `HF_TOKEN` & Multi-Secret Isolation**: `PrivateHfCredentialBroker` scrubs all `SECRET_ENV_KEYS` / secret suffixes (tracking all non-empty raw values regardless of length) from `os.environ` and verifies every child worker `(env, argv)` — including decompression helpers — contains zero secret keys or raw credential substrings (`HF_HUB_OFFLINE=1` during training & evaluation).
3. **Canonical Remote Step-2 Asset Paths, Two-Phase Cohort Nonce Barriers & Cryptographic Cache Authentication**:
   - `STEP3_PINNED_STEP2_ASSET_MAP` binds the exact remote Private HF paths published by locked `run_post_review_campaign.py` (`step2_corpora/{qwen3,olmo2}_step2_*.jsonl`, `data_cache/{qwen3,olmo2}_probe.jsonl`, and `heldout_math_1600/math_heldout_1600_*.json*`).
   - `per_rank` executes a two-phase all-rank `RANK_INIT_{0..W-1}.json` (`O_CREAT | O_EXCL`) -> `COHORT_RENDEZVOUS.json` (`cohort_nonce` + per-rank `rank_nonce`) rendezvous BEFORE `STAGE_READY.json`, polling `*FAILED*.json` & `ABORT_*.json` on every barrier wait so partial-crash restarts can never slip past stale readiness markers.
   - Cached evaluations require embedded `run_id` agreement (`audit_heldout1600_paired_<rid>.json`, `audit_metrics_<rid>.json`, `metrics_<rid>.json`, `p0_eval_gpu_provenance_<rid>.json`), unique paired item IDs (`1,600` / `1,319` / Core-6), paired-vector-to-summary accuracy agreement, non-empty `spec_hash`, current `weights_sha256` / `source_weights_sha256`, `metrics_sha256` & `paired_sha256` binding, and current slot `GPU UUID` parity; invalid P0 caches purge `<rid>_partial_metrics.json*`, `partial_metrics_<rid>*.json*`, and `runs_dir/<rid>/*partial_metrics*` before re-running.
4. **13-File Machine-Readable SHA-256 Implementation Lock**:

```json
{
  "step3_version": "step3_8xh200_fleet_v42_v1.3_locked",
  "step3_implementation_sha256": {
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
    "neo_modern/tools/wave3_decisive_verification.py": "3953820020caf523f37c2afe8a22e062030bae2adb175d8e98c5a00ef46818cb",
    "neo_modern/step3_scale_crossfamily_fleet.py": "b12c82561369706de0e40431b8e4aa10da7b539b33f9138a424cbbb358c67e91"
  }
}
```
