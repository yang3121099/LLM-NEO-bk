"""Spot-Preemption-Resumable, Low-Disk `Step-3` Paired Corpora Builder (`Addendum 4C v1.3.7`).

Preserves 100% byte-for-byte immutability of all 13 locked files (`Addendum 3 v2.11` + `step3_scale_crossfamily_fleet.py`)
and `olmo2_step2_source_r.jsonl` (`math_heldout_1600_manifest.json` SHA-256 lock) while adding three operational upgrades
for elastic interruptible Spot `H100 / H200` execution:

1. **Exact `Arm R` (`prefix_align=False`) Contract Validation on Frozen `olmo2_step2_source_r.jsonl`**:
   - Locked `olmo2_step2_source_r.jsonl` (authenticated against `math_heldout_1600_manifest.json`) survives `10,000 / 10,000`
     under `OLMo-2-1124-7B` at `teacher_chat_prefix_align=False` (its sole training contract in `Arm R` `objective='ce'`),
     whereas adding `OLMo-2-1124-7B-Instruct` chat-template prefix tokens (`align=True`, never used on `Arm R`) pushes
     exactly 1 row (`id='kodcode_4916'`, index `6618`) past `cutoff_len=4096` (`9,999 / 10,000`).
   - Enforces `10,000 / 10,000` on `olmo2_step2_source_r` (`align=False`), pinpoints `kodcode_4916` as the sole `align=True`
     overflow row, and enforces `10,000 / 10,000` on `olmo2_step2_teacher_t` plus `64 / 64` on `olmo2_probe` across
     **BOTH `align=False` AND `align=True`**.

2. **Sequential Teacher Weight Staging (`~75 GB` Peak Disk Instead of `206 GB`)**:
   - Stages lightweight tokenizer & config files (`< 80 MB` total, excluding `.safetensors`/`.bin` weight blobs) for the
     5 non-executed aliases (`Qwen3-8B-Base`, `Qwen3-14B-Base`, `Llama-3.1-8B-Base`, `OLMo-2-7B-Base`, `OLMo-2-7B-Instruct`),
     authenticating all 7 EOS contracts via locked `verify_staged_local_model_eos_contracts(..., load_tokenizers=True)`.
   - Downloads full weights ONLY for the active teacher (`Qwen3-32B` `~65 GB`, then `Llama-3.1-8B-Instruct` `~16 GB`),
     reclaiming `Qwen3-32B` disk cache immediately once its chunks are vaulted.

3. **Cryptographically Bound Per-Chunk Private HF Checkpointing (`max Spot preemption loss <= ~3 min`)**:
   - Keeps one persistent `vLLM` engine per GPU slot and streams `chunk_size` (`1,500`) prompts per step, writing and
     immediately vaulting each verified chunk (`teacher_weights_sha256`, `decoding_config`, `input_prompts_sha256`,
     `records_sha256`) to `llm_neo_stage2_2027/addendum4c_v137/stage0_ckpt/` on Private HF `yang31210999/gemini-icml2027-ops`.
   - Atomically commits all 14 verified files (`12` `MANDATORY_STEP3_CORPORA_FILES` + `step3_corpora_manifest.json` +
     `bfcl_simple.jsonl`) to **BOTH** `llm_neo_stage2_2027/step3_h200_scale_crossfamily_v1/corpora` and
     `llm_neo_stage2_2027/step3_corpora`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from typing import Any, Callable, Dict, FrozenSet, List, Literal, Mapping, Optional, Sequence, Set, Tuple

from .batch04_8xh200_lane_runner import prepare_short_vllm_rpc_base_path
from .bfcl_agentic_audit import OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256, load_bfcl_slice
from .contract_audit_eval import load_benchmark_suites_from_hf, resolve_model_eos_id_set
from .data_pipeline import DEFAULT_SEED_SOURCES, _extract_prompt_from_hf_row
from .eval_harness import compute_model_dir_weights_sha256
from .hcd import _strict_json_equal
from .step2_supervision_matrix import (
    FROZEN_TEACHER_DECODING_CONFIG,
    STEP2_REQUIRED_EXAMPLES,
    _prompt_norm_sha256,
    enforce_exact_joint_valid_pair_count,
    extract_ground_truth_response_from_hf_row,
    filter_benchmark_contaminated_pairs,
    filter_benchmark_contaminated_rows,
    stratify_reserve_prompts_by_domain,
)
from .step3_scale_crossfamily_fleet import (
    EXPECTED_STEP3_VERSION,
    LogicalGpuSlot,
    MANDATORY_STEP3_CORPORA_FILES,
    PRIVATE_HF_SUBDIR,
    STEP3_CORPORA_HF_DIR,
    STEP3_PILLARS,
    STEP3_PINNED_STEP2_ASSET_MAP,
    PrivateHfCredentialBroker,
    _is_secret_env_key,
    _run_sanitized_subprocess,
    assert_not_dev_shm_path,
    build_sanitized_worker_env,
    resolve_fleet_v42_gpu_slots,
    verify_qwen3_8b_14b_joint_token_parity,
    verify_staged_local_model_eos_contracts,
    verify_step2_pinned_assets_against_heldout_manifest,
    verify_step3_corpora_against_manifest,
    verify_step3_preregistration_binding,
)
from .train_kd import tokenize_and_validate_sft_examples

STAGE0_CKPT_HF_DIR: str = f"{PRIVATE_HF_SUBDIR}/addendum4c_v137/stage0_ckpt"
H20D_STEP3_CORPORA_HF_DIR: str = f"{PRIVATE_HF_SUBDIR}/step3_corpora"
KNOWN_OLMO2_SOURCE_R_ALIGN_TRUE_OVERFLOW_IDS: FrozenSet[str] = frozenset({"kodcode_4916"})

WEIGHT_BLOB_IGNORE_PATTERNS: Tuple[str, ...] = (
    "*.safetensors",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.gguf",
    "*.h5",
    "*.ot",
    "*.msgpack",
    "consolidated*",
    "original/*",
)


def _canonical_json_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _prompt_chunk_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    minimal = [{"id": str(r["id"]), "prompt": str(r["prompt"])} for r in rows]
    return _canonical_json_sha256(minimal)


def verify_olmo2_7b_paired_corpora_arm_contract(
    olmo_r_rows: Sequence[Mapping[str, Any]],
    olmo_t_rows: Sequence[Mapping[str, Any]],
    olmo_probe_rows: Sequence[Mapping[str, Any]],
    *,
    student_tokenizer: Any,
    teacher_tokenizer: Any,
    required_count: int = STEP2_REQUIRED_EXAMPLES,
    expected_probe_count: int = 64,
    allowed_source_r_align_true_overflow_ids: FrozenSet[str] = KNOWN_OLMO2_SOURCE_R_ALIGN_TRUE_OVERFLOW_IDS,
) -> Dict[str, Any]:
    """
    Validate frozen `OLMo-2-1124-7B` paired `R/T` corpora and `64`-row probe without altering
    `math_heldout_1600_manifest.json`-locked `olmo2_step2_source_r.jsonl`:
      - Exact `required_count` (`10,000`), unique ordered `id` parity, and normalized prompt SHA-256 parity.
      - `olmo2_step2_source_r`: `100%` (`required_count`) joint tokenization survival at `align=False` (`Arm R` contract),
        and zero unexpected drops at `align=True` outside `allowed_source_r_align_true_overflow_ids` (`{'kodcode_4916'}`).
      - `olmo2_step2_teacher_t` (`required_count`) and `olmo2_probe` (`expected_probe_count`): `100%` survival across
        BOTH `align=False` AND `align=True`.
    """
    if len(olmo_r_rows) != required_count or len(olmo_t_rows) != required_count:
        raise RuntimeError(
            f"OLMo-2-7B R/T count mismatch: len(R)={len(olmo_r_rows)}, len(T)={len(olmo_t_rows)} != {required_count}!"
        )
    r_ids = [str(r.get("id") or "") for r in olmo_r_rows]
    t_ids = [str(t.get("id") or "") for t in olmo_t_rows]
    if any(not x for x in r_ids) or len(set(r_ids)) != required_count or r_ids != t_ids:
        raise RuntimeError("OLMo-2-7B R/T paired row IDs are non-unique or misaligned!")
    for idx, (rr, tr) in enumerate(zip(olmo_r_rows, olmo_t_rows)):
        if _prompt_norm_sha256(str(rr.get("prompt", ""))) != _prompt_norm_sha256(str(tr.get("prompt", ""))):
            raise RuntimeError(f"OLMo-2-7B R/T normalized prompt mismatch at row {idx} (id={r_ids[idx]!r})!")

    it_r_false, _ = tokenize_and_validate_sft_examples(
        [dict(x) for x in olmo_r_rows],
        student_tokenizer,
        cutoff_len=4096,
        truncation_policy="drop",
        teacher_tokenizer=teacher_tokenizer,
        teacher_chat_prefix_align=False,
    )
    if len(it_r_false) != required_count:
        raise RuntimeError(
            f"olmo2_step2_source_r failed OLMo-2-1124-7B Arm-R tokenization ({len(it_r_false)} != {required_count}, align=False)!"
        )

    it_r_true, _ = tokenize_and_validate_sft_examples(
        [dict(x) for x in olmo_r_rows],
        student_tokenizer,
        cutoff_len=4096,
        truncation_policy="drop",
        teacher_tokenizer=teacher_tokenizer,
        teacher_chat_prefix_align=True,
    )
    dropped_align_true_ids: List[str] = []
    if len(it_r_true) != required_count:
        if required_count - len(it_r_true) > len(allowed_source_r_align_true_overflow_ids):
            raise RuntimeError(
                f"olmo2_step2_source_r dropped {required_count - len(it_r_true)} rows at align=True "
                f"(exceeds allowed overflow whitelist {sorted(allowed_source_r_align_true_overflow_ids)})!"
            )
        for rr in olmo_r_rows:
            one_it, _ = tokenize_and_validate_sft_examples(
                [dict(rr)],
                student_tokenizer,
                cutoff_len=4096,
                truncation_policy="drop",
                teacher_tokenizer=teacher_tokenizer,
                teacher_chat_prefix_align=True,
            )
            if len(one_it) != 1:
                dropped_align_true_ids.append(str(rr["id"]))
        unexpected = set(dropped_align_true_ids) - set(allowed_source_r_align_true_overflow_ids)
        if unexpected:
            raise RuntimeError(
                f"olmo2_step2_source_r unexpected dropped row IDs at align=True: {sorted(unexpected)} "
                f"(allowed={sorted(allowed_source_r_align_true_overflow_ids)})!"
            )

    for label, rows, exp_n in (
        ("olmo2_step2_teacher_t", olmo_t_rows, required_count),
        ("olmo2_probe", olmo_probe_rows, expected_probe_count),
    ):
        for align_flag in (False, True):
            items, _ = tokenize_and_validate_sft_examples(
                [dict(x) for x in rows],
                student_tokenizer,
                cutoff_len=4096,
                truncation_policy="drop",
                teacher_tokenizer=teacher_tokenizer,
                teacher_chat_prefix_align=align_flag,
            )
            if len(items) != exp_n:
                raise RuntimeError(
                    f"{label} failed OLMo-2-1124-7B joint tokenization ({len(items)} != {exp_n}, align={align_flag})!"
                )

    return {
        "source_r_align_false_kept": len(it_r_false),
        "source_r_align_true_kept": len(it_r_true),
        "source_r_align_true_whitelisted_overflow_ids": dropped_align_true_ids,
        "teacher_t_both_align_kept": required_count,
        "probe_both_align_kept": expected_probe_count,
    }


def snapshot_lightweight_tokenizer_and_config_alias(
    broker: PrivateHfCredentialBroker,
    *,
    model_repo_id: str,
    hf_cache_dir: Path,
    alias_dir: Path,
) -> Path:
    """Download ONLY tokenizer/config metadata (excluding multi-GB weight blobs) and expose lexical symlink alias."""
    from huggingface_hub import snapshot_download

    assert_not_dev_shm_path(hf_cache_dir, "hf_cache_dir")
    assert_not_dev_shm_path(alias_dir, "alias_dir")
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    alias_dir.parent.mkdir(parents=True, exist_ok=True)
    # Access token strictly inside in-process trusted broker boundary (`_secret_token`), never via `os.environ`.
    tok_val = broker._secret_token  # noqa: SLF001
    snap_p = Path(
        snapshot_download(
            repo_id=model_repo_id,
            token=tok_val,
            cache_dir=str(hf_cache_dir),
            ignore_patterns=list(WEIGHT_BLOB_IGNORE_PATTERNS),
        )
    ).resolve()
    tmp_link = alias_dir.parent / f".tmp_meta_{alias_dir.name}_{os.getpid()}"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    tmp_link.symlink_to(snap_p, target_is_directory=True)
    if alias_dir.exists() and not alias_dir.is_symlink():
        shutil.rmtree(alias_dir)
    os.replace(str(tmp_link), str(alias_dir))
    return alias_dir


def validate_stage0_chunk_payload(
    doc: Any,
    *,
    expected_teacher_alias: str,
    expected_teacher_weights_sha256: str,
    expected_decoding_config: Mapping[str, Any],
    expected_prompts_sha256: str,
    expected_chunk_index: int,
    expected_prompt_ids: Optional[Sequence[str]] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Cryptographically validate a local or HF-restored Stage-0 teacher generation chunk."""
    if not isinstance(doc, Mapping):
        return None
    if (
        doc.get("schema") != "stage0_vllm_chunk_v137"
        or doc.get("teacher_alias") != expected_teacher_alias
        or doc.get("teacher_weights_sha256") != expected_teacher_weights_sha256
        or type(doc.get("chunk_index")) is not int
        or int(doc["chunk_index"]) != int(expected_chunk_index)
        or doc.get("input_prompts_sha256") != expected_prompts_sha256
        or not _strict_json_equal(doc.get("decoding_config"), dict(expected_decoding_config))
    ):
        return None
    recs = doc.get("records")
    if not isinstance(recs, list):
        return None
    allowed_ids = set(str(x) for x in expected_prompt_ids) if expected_prompt_ids is not None else None
    seen_rec_ids: Set[str] = set()
    for r in recs:
        if not isinstance(r, dict):
            return None
        rid = str(r.get("id") or "").strip()
        resp = str(r.get("response") or "").strip()
        fin = r.get("teacher_finish_reason")
        rsha = str(r.get("teacher_raw_text_sha256") or "")
        if (
            not rid
            or rid in seen_rec_ids
            or (allowed_ids is not None and rid not in allowed_ids)
            or not resp
            or fin not in ("stop", "length")
            or len(rsha) != 64
            or any(c not in "0123456789abcdef" for c in rsha)
        ):
            return None
        seen_rec_ids.add(rid)
    if doc.get("records_sha256") != _canonical_json_sha256(recs):
        return None
    return [dict(r) for r in recs]


def build_stage0_chunk_payload(
    *,
    teacher_alias: str,
    teacher_weights_sha256: str,
    decoding_config: Mapping[str, Any],
    chunk_index: int,
    input_prompts: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    clean_recs = [dict(r) for r in records]
    return {
        "schema": "stage0_vllm_chunk_v137",
        "teacher_alias": str(teacher_alias),
        "teacher_weights_sha256": str(teacher_weights_sha256),
        "chunk_index": int(chunk_index),
        "num_input_prompts": len(input_prompts),
        "num_valid_records": len(clean_recs),
        "input_prompts_sha256": _prompt_chunk_digest(input_prompts),
        "decoding_config": dict(decoding_config),
        "records_sha256": _canonical_json_sha256(clean_recs),
        "records": clean_recs,
    }


def _internal_chunked_vllm_teacher_worker(worker_req_json: Path) -> None:
    """
    Offline, secret-free child worker keeping ONE persistent `vLLM` engine on its assigned GPU slot and writing
    verified atomic `chunk_{k}.json` files every `chunk_size` prompts (`Spot` preemption window <= ~3 min).
    """
    verify_step3_preregistration_binding()
    for k in list(os.environ.keys()):
        if _is_secret_env_key(k):
            raise RuntimeError(f"Secret key {k!r} must not exist inside _internal_chunked_vllm_teacher_worker!")

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams  # type: ignore

    req = json.loads(worker_req_json.read_text(encoding="utf-8"))
    teacher_path = str(req["teacher_local_path"])
    teacher_alias = str(req["teacher_alias"])
    teacher_w_sha = str(req["teacher_weights_sha256"])
    chunks_spec: List[Dict[str, Any]] = list(req["pending_chunks"])
    if not chunks_spec:
        return

    dec = dict(FROZEN_TEACHER_DECODING_CONFIG)
    tok = AutoTokenizer.from_pretrained(teacher_path, local_files_only=True)
    cfg = AutoConfig.from_pretrained(teacher_path, local_files_only=True)
    vocab_n = int(getattr(cfg, "vocab_size", len(tok)))
    t_eos_set = resolve_model_eos_id_set(teacher_path, tok)
    max_model_len = min(int(getattr(cfg, "max_position_embeddings", 4096)), int(dec["cutoff_len"]))

    llm = LLM(
        model=teacher_path,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.85,
        max_model_len=max_model_len,
        seed=int(dec["seed"]),
    )
    sp = SamplingParams(
        temperature=float(dec["temperature"]),
        top_p=float(dec["top_p"]),
        max_tokens=int(dec["max_new_tokens"]),
        seed=int(dec["seed"]),
    )

    for ch in chunks_spec:
        c_idx = int(ch["chunk_index"])
        out_p = assert_not_dev_shm_path(ch["chunk_out_json"], "chunk_out_json")
        prompts: List[Dict[str, Any]] = list(ch["prompts"])

        prompt_token_inputs: List[Dict[str, List[int]]] = []
        kept_meta: List[Dict[str, Any]] = []
        for row in prompts:
            p_txt = str(row["prompt"])
            msgs = [{"role": "user", "content": p_txt}]
            try:
                rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            p_ids = list(tok.encode(rendered, add_special_tokens=False))
            if 0 < len(p_ids) <= int(dec["max_prompt_tokens"]):
                prompt_token_inputs.append({"prompt_token_ids": p_ids})
                kept_meta.append(row)

        outs = llm.generate(prompt_token_inputs, sp) if prompt_token_inputs else []
        records: List[Dict[str, Any]] = []
        for meta, out in zip(kept_meta, outs):
            comp = out.outputs[0]
            t_ids = [int(x) for x in comp.token_ids]
            if not t_ids or any((x < 0 or x >= vocab_n) for x in t_ids):
                continue
            raw_txt = str(comp.text)
            clean_txt = re.sub(r"^\s*<think>\s*</think>\s*", "", raw_txt).strip()
            if not clean_txt:
                continue
            fin = str(comp.finish_reason or "stop")
            if fin == "stop" and t_ids[-1] not in t_eos_set:
                continue
            rec = dict(meta)
            rec.update(
                {
                    "response": clean_txt,
                    "teacher_finish_reason": "length" if fin == "length" else "stop",
                    "teacher_stop_reason": None,
                    "teacher_raw_text_sha256": hashlib.sha256(raw_txt.encode("utf-8")).hexdigest(),
                }
            )
            records.append(rec)

        payload = build_stage0_chunk_payload(
            teacher_alias=teacher_alias,
            teacher_weights_sha256=teacher_w_sha,
            decoding_config=dec,
            chunk_index=c_idx,
            input_prompts=prompts,
            records=records,
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(f".json.tmp.{os.getpid()}")
        tmp_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp_p), str(out_p))


def run_spot_resumable_prepare_step3_assets(
    *,
    work_dir: Path,
    broker: PrivateHfCredentialBroker,
    slots: Sequence[LogicalGpuSlot],
    execution_mode: Literal["node_pool", "per_rank"] = "node_pool",
    chunk_size: int = 1500,
    reclaim_teacher_weights_after_use: bool = True,
    worker_runner_override: Optional[Callable[[Path], None]] = None,
) -> Dict[str, Any]:
    """
    Spot-resumable, low-disk replacement for `Stage 0` (`prepare_step3_assets`) producing
    `step3_corpora_manifest.json` + all 12 `MANDATORY_STEP3_CORPORA_FILES` + `bfcl_simple.jsonl`
    across BOTH `step3_h200_scale_crossfamily_v1/corpora` and `step3_corpora`.
    """
    if execution_mode != "node_pool":
        raise ValueError("`prepare_step3_assets_spot` must execute strictly in `--execution_mode node_pool`!")
    if not slots:
        raise ValueError("At least 1 GPU slot is required for Stage-0 asset generation.")
    if int(chunk_size) <= 0:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    from datasets import load_dataset  # type: ignore
    from transformers import AutoTokenizer

    verify_step3_preregistration_binding()
    w_dir = assert_not_dev_shm_path(work_dir, "work_dir")
    hf_cache = assert_not_dev_shm_path(w_dir / "hf_cache", "hf_cache")
    local_models = assert_not_dev_shm_path(w_dir / "local_models", "local_models")
    corp_dir = assert_not_dev_shm_path(w_dir / "step3_corpora", "step3_corpora")
    ckpt_dir = assert_not_dev_shm_path(w_dir / "stage0_ckpt", "stage0_ckpt")
    dl_cache = assert_not_dev_shm_path(w_dir / "tmp" / "_hf_dl", "dl_cache")
    for d in (hf_cache, local_models, corp_dir, ckpt_dir, dl_cache):
        d.mkdir(parents=True, exist_ok=True)

    rev = broker.verify_private_repo_and_get_revision()
    rfiles = broker.list_repo_files(revision=rev)

    # 1. Stage lightweight tokenizer/config metadata (<80 MB total) for all 7 aliases & verify EOS contracts
    alias_to_repo: Dict[str, str] = {}
    for pil in STEP3_PILLARS:
        alias_to_repo[pil.student_local_alias] = pil.student_repo_id
        alias_to_repo[pil.teacher_local_alias] = pil.teacher_repo_id

    for alias, repo_id in sorted(alias_to_repo.items()):
        alias_p = local_models / alias
        if not (alias_p / "config.json").is_file():
            snapshot_lightweight_tokenizer_and_config_alias(
                broker,
                model_repo_id=repo_id,
                hf_cache_dir=hf_cache,
                alias_dir=alias_p,
            )
    verify_staged_local_model_eos_contracts(local_models, load_tokenizers=True)

    # 2. Pull & authenticate all pinned Step-2 assets + official Gorilla `bfcl_simple.jsonl`
    for rel_hf, local_fn in STEP3_PINNED_STEP2_ASSET_MAP.items():
        if rel_hf not in rfiles:
            raise RuntimeError(f"Missing mandatory pinned Step-2 asset on Private HF: {rel_hf} @ {rev[:12]}")
        src_p = broker.download_private_file(filename=rel_hf, revision=rev, cache_dir=dl_cache)
        shutil.copy2(src_p, corp_dir / local_fn)
    verify_step2_pinned_assets_against_heldout_manifest(corp_dir)

    bfcl_rel = f"{H20D_STEP3_CORPORA_HF_DIR}/bfcl_simple.jsonl"
    if bfcl_rel not in rfiles:
        raise RuntimeError(f"Missing official Gorilla BFCL asset on Private HF: {bfcl_rel} @ {rev[:12]}")
    bfcl_dl = broker.download_private_file(filename=bfcl_rel, revision=rev, cache_dir=dl_cache)
    bfcl_dst = corp_dir / "bfcl_simple.jsonl"
    shutil.copy2(bfcl_dl, bfcl_dst)
    _, bfcl_sha, bfcl_src = load_bfcl_slice(
        bfcl_dst,
        require_official_file=True,
        expected_official_sha256=OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256,
        enforce_pinned_canonical_sha256=True,
    )
    if bfcl_src != "official_gorilla_bfcl_simple_jsonl" or bfcl_sha != OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256:
        raise RuntimeError(f"Official BFCL cryptographic check failed: src={bfcl_src!r}, sha={bfcl_sha!r}")

    # 3. Validate frozen OLMo-2 paired corpora under Arm-R (`align=False`) & KD (`align=False, True`) contracts
    olmo_r_rows = [json.loads(ln) for ln in (corp_dir / "olmo2_step2_source_r.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    olmo_t_rows = [json.loads(ln) for ln in (corp_dir / "olmo2_step2_teacher_t.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    olmo_p_rows = [json.loads(ln) for ln in (corp_dir / "olmo2_probe.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    olmo_rep = verify_olmo2_7b_paired_corpora_arm_contract(
        olmo_r_rows,
        olmo_t_rows,
        olmo_p_rows,
        student_tokenizer=AutoTokenizer.from_pretrained(str(local_models / "allenai__OLMo-2-1124-7B-Base")),
        teacher_tokenizer=AutoTokenizer.from_pretrained(str(local_models / "allenai__OLMo-2-1124-7B-Instruct")),
    )

    # 4. Build decontaminated reserve prompts & validate `llama31_probe.jsonl`
    common_r_rows = [json.loads(ln) for ln in (corp_dir / "base_common_r.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    bench_suites = load_benchmark_suites_from_hf(
        names=["mmlu", "arc_challenge", "gsm8k", "math500", "humaneval_plus", "mbpp_plus"]
    )
    used_ids = {str(r.get("id")) for r in common_r_rows}
    used_prompts = {str(r.get("prompt", "")).strip() for r in common_r_rows}
    raw_res_candidates: List[Dict[str, Any]] = []
    for src in DEFAULT_SEED_SOURCES:
        ds_iter = load_dataset(src.hf_id, src.subset, split=src.split, streaming=True)
        taken_src = 0
        for s_idx, row in enumerate(ds_iter):
            cid = f"{src.name}_{s_idx}"
            if cid in used_ids:
                continue
            p_txt = _extract_prompt_from_hf_row(row, src)
            g_txt = extract_ground_truth_response_from_hf_row(row, source_name=src.name)
            if not p_txt or not g_txt or p_txt.strip() in used_prompts:
                continue
            raw_res_candidates.append(
                {
                    "id": cid,
                    "prompt": p_txt.strip(),
                    "response": g_txt.strip(),
                    "domain": src.domain,
                    "source": src.name,
                    "teacher_finish_reason": "stop",
                    "teacher_stop_reason": None,
                }
            )
            used_ids.add(cid)
            used_prompts.add(p_txt.strip())
            taken_src += 1
            if taken_src >= 150:
                break
    clean_res_pool, _ = filter_benchmark_contaminated_rows(raw_res_candidates, bench_suites)
    reserve_r_rows = stratify_reserve_prompts_by_domain(clean_res_pool, per_domain_cap=250)

    q_probe_rows = [json.loads(ln) for ln in (corp_dir / "qwen3_probe.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    llama_stu_tok = AutoTokenizer.from_pretrained(str(local_models / "meta-llama__Llama-3.1-8B-Base"))
    llama_tea_tok = AutoTokenizer.from_pretrained(str(local_models / "meta-llama__Llama-3.1-8B-Instruct"))
    for align_flag in (False, True):
        tok_items, _ = tokenize_and_validate_sft_examples(
            q_probe_rows,
            llama_stu_tok,
            cutoff_len=4096,
            truncation_policy="drop",
            teacher_tokenizer=llama_tea_tok,
            teacher_chat_prefix_align=align_flag,
        )
        if len(tok_items) != len(q_probe_rows):
            raise RuntimeError(f"Llama-3.1 probe dropped rows ({len(tok_items)} != {len(q_probe_rows)}) at align={align_flag}!")
    (corp_dir / "llama31_probe.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in q_probe_rows) + "\n",
        encoding="utf-8",
    )

    all_input_rows = list(common_r_rows) + list(reserve_r_rows)
    chunks_all: List[List[Dict[str, Any]]] = [
        all_input_rows[start : start + int(chunk_size)]
        for start in range(0, len(all_input_rows), int(chunk_size))
    ]
    dec_cfg = dict(FROZEN_TEACHER_DECODING_CONFIG)

    def _generate_teacher_corpus_spot_resumable(teacher_alias: str, tag_prefix: str) -> Tuple[Path, Path, Dict[str, Any]]:
        r_out = corp_dir / f"{tag_prefix}_source_r.jsonl"
        t_out = corp_dir / f"{tag_prefix}_teacher_t.jsonl"

        teacher_repo_id = alias_to_repo[teacher_alias]
        teacher_cache = assert_not_dev_shm_path(w_dir / f"teacher_cache_{tag_prefix}", "teacher_cache")
        t_path = broker.snapshot_model_to_local_alias(
            model_repo_id=teacher_repo_id,
            hf_cache_dir=teacher_cache,
            alias_dir=local_models / teacher_alias,
        )
        t_w_sha = compute_model_dir_weights_sha256(t_path)

        # Pull any matching pre-existing Stage-0 chunks from Private HF
        cur_rev = broker.verify_private_repo_and_get_revision()
        cur_rfiles = broker.list_repo_files(revision=cur_rev)
        merged_t_by_id: Dict[str, Dict[str, Any]] = {}
        pending_chunks: List[Tuple[int, List[Dict[str, Any]], Path]] = []

        for c_idx, ch_rows in enumerate(chunks_all):
            exp_p_sha = _prompt_chunk_digest(ch_rows)
            exp_p_ids = [str(r["id"]) for r in ch_rows]
            local_cp = ckpt_dir / f"{tag_prefix}_chunk_{c_idx:03d}.json"
            hf_cp_rel = f"{STAGE0_CKPT_HF_DIR}/{tag_prefix}_chunk_{c_idx:03d}.json"

            restored_recs: Optional[List[Dict[str, Any]]] = None
            if local_cp.is_file():
                try:
                    restored_recs = validate_stage0_chunk_payload(
                        json.loads(local_cp.read_text(encoding="utf-8")),
                        expected_teacher_alias=teacher_alias,
                        expected_teacher_weights_sha256=t_w_sha,
                        expected_decoding_config=dec_cfg,
                        expected_prompts_sha256=exp_p_sha,
                        expected_chunk_index=c_idx,
                        expected_prompt_ids=exp_p_ids,
                    )
                except Exception:
                    restored_recs = None

            if restored_recs is None and hf_cp_rel in cur_rfiles:
                dl_cp = broker.download_private_file(filename=hf_cp_rel, revision=cur_rev, cache_dir=dl_cache)
                try:
                    doc_hf = json.loads(dl_cp.read_text(encoding="utf-8"))
                    restored_recs = validate_stage0_chunk_payload(
                        doc_hf,
                        expected_teacher_alias=teacher_alias,
                        expected_teacher_weights_sha256=t_w_sha,
                        expected_decoding_config=dec_cfg,
                        expected_prompts_sha256=exp_p_sha,
                        expected_chunk_index=c_idx,
                        expected_prompt_ids=exp_p_ids,
                    )
                    if restored_recs is not None:
                        shutil.copy2(dl_cp, local_cp)
                except Exception:
                    restored_recs = None

            if restored_recs is not None:
                for rec in restored_recs:
                    merged_t_by_id[str(rec["id"])] = rec
            else:
                local_cp.unlink(missing_ok=True)
                pending_chunks.append((c_idx, ch_rows, local_cp))

        if pending_chunks:
            uploaded_indices: Set[int] = set()
            upload_lock = threading.Lock()
            stop_watcher = threading.Event()

            def _upload_ready_chunks_once() -> None:
                with upload_lock:
                    for c_idx, ch_rows, local_cp in pending_chunks:
                        if c_idx in uploaded_indices or not local_cp.is_file():
                            continue
                        try:
                            doc_c = json.loads(local_cp.read_text(encoding="utf-8"))
                        except Exception:
                            continue
                        valid_r = validate_stage0_chunk_payload(
                            doc_c,
                            expected_teacher_alias=teacher_alias,
                            expected_teacher_weights_sha256=t_w_sha,
                            expected_decoding_config=dec_cfg,
                            expected_prompts_sha256=_prompt_chunk_digest(ch_rows),
                            expected_chunk_index=c_idx,
                            expected_prompt_ids=[str(r["id"]) for r in ch_rows],
                        )
                        if valid_r is None:
                            continue
                        hf_cp_rel = f"{STAGE0_CKPT_HF_DIR}/{tag_prefix}_chunk_{c_idx:03d}.json"
                        try:
                            broker.commit_files_atomic(
                                operations=[(hf_cp_rel, local_cp)],
                                commit_message=f"[neo-stage0-ckpt] Vault {tag_prefix} chunk {c_idx:03d}/{len(chunks_all) - 1:03d}",
                            )
                            uploaded_indices.add(c_idx)
                        except Exception:
                            pass

            def _watcher_loop() -> None:
                while not stop_watcher.wait(15.0):
                    _upload_ready_chunks_once()

            watcher_t = threading.Thread(target=_watcher_loop, daemon=True)
            watcher_t.start()
            try:
                n_s = len(slots)
                per_slot_pending = [pending_chunks[i::n_s] for i in range(n_s)]

                def _run_slot(s_idx: int) -> None:
                    slot_items = per_slot_pending[s_idx]
                    if not slot_items:
                        return
                    req_f = assert_not_dev_shm_path(w_dir / "tmp" / f"_spot_gen_{tag_prefix}_slot{s_idx}.json", "req_f")
                    req_f.parent.mkdir(parents=True, exist_ok=True)
                    req_payload = {
                        "teacher_local_path": str(t_path),
                        "teacher_alias": teacher_alias,
                        "teacher_weights_sha256": t_w_sha,
                        "pending_chunks": [
                            {
                                "chunk_index": c_i,
                                "chunk_out_json": str(cp_p),
                                "prompts": ch_r,
                            }
                            for c_i, ch_r, cp_p in slot_items
                        ],
                    }
                    req_f.write_text(json.dumps(req_payload, ensure_ascii=False), encoding="utf-8")
                    if worker_runner_override is not None:
                        worker_runner_override(req_f)
                        return
                    rpc_p = prepare_short_vllm_rpc_base_path(slots[s_idx].slot_index)
                    env_w = build_sanitized_worker_env(
                        work_dir=w_dir,
                        slot=slots[s_idx],
                        offline=True,
                        vllm_v1_multiprocessing="0",
                        broker=broker,
                        extra_env={"VLLM_RPC_BASE_PATH": str(rpc_p)},
                    )
                    cmd_w = [
                        sys.executable,
                        "-u",
                        "-m",
                        "neo_modern.prepare_step3_assets_spot",
                        "--_internal_chunked_vllm_worker",
                        str(req_f),
                    ]
                    try:
                        _run_sanitized_subprocess(
                            cmd_w,
                            env=env_w,
                            broker=broker,
                            log_path=w_dir / "logs" / f"spot_gen_{tag_prefix}_slot{s_idx}.log",
                        )
                    finally:
                        shutil.rmtree(rpc_p, ignore_errors=True)

                with concurrent.futures.ThreadPoolExecutor(max_workers=n_s) as pool:
                    futs = [pool.submit(_run_slot, i) for i in range(n_s)]
                    for f in futs:
                        f.result()
            finally:
                stop_watcher.set()
                watcher_t.join(timeout=30.0)
                _upload_ready_chunks_once()

            for c_idx, ch_rows, local_cp in pending_chunks:
                if not local_cp.is_file():
                    raise RuntimeError(f"Missing generated Stage-0 chunk output {local_cp}!")
                valid_r = validate_stage0_chunk_payload(
                    json.loads(local_cp.read_text(encoding="utf-8")),
                    expected_teacher_alias=teacher_alias,
                    expected_teacher_weights_sha256=t_w_sha,
                    expected_decoding_config=dec_cfg,
                    expected_prompts_sha256=_prompt_chunk_digest(ch_rows),
                    expected_chunk_index=c_idx,
                    expected_prompt_ids=[str(r["id"]) for r in ch_rows],
                )
                if valid_r is None:
                    raise RuntimeError(f"Generated Stage-0 chunk {local_cp} failed cryptographic integrity check!")
                for rec in valid_r:
                    merged_t_by_id[str(rec["id"])] = rec

        paired_r = [r for r in common_r_rows if str(r["id"]) in merged_t_by_id]
        paired_t = [merged_t_by_id[str(r["id"])] for r in paired_r]
        clean_r, clean_t, decon_rep = filter_benchmark_contaminated_pairs(paired_r, paired_t, bench_suites)

        res_paired_r = [r for r in reserve_r_rows if str(r["id"]) in merged_t_by_id]
        res_paired_t = [merged_t_by_id[str(r["id"])] for r in res_paired_r]
        clean_res_r, clean_res_t, _ = filter_benchmark_contaminated_pairs(res_paired_r, res_paired_t, bench_suites)

        is_q32 = "qwen3_32b" in tag_prefix
        stu_alias = "Qwen__Qwen3-14B-Base" if is_q32 else "meta-llama__Llama-3.1-8B-Base"
        s_tok = AutoTokenizer.from_pretrained(str(local_models / stu_alias))
        t_tok = AutoTokenizer.from_pretrained(str(t_path))
        final_r, final_t, joint_rep = enforce_exact_joint_valid_pair_count(
            clean_r,
            clean_t,
            s_tok,
            t_tok,
            reserve_r=clean_res_r,
            reserve_t=clean_res_t,
            required_count=STEP2_REQUIRED_EXAMPLES,
            cutoff_len=4096,
        )
        if is_q32:
            verify_qwen3_8b_14b_joint_token_parity(
                final_r,
                final_t,
                qwen8b_tokenizer=AutoTokenizer.from_pretrained(str(local_models / "Qwen__Qwen3-8B-Base")),
                qwen14b_tokenizer=s_tok,
                qwen32b_tokenizer=t_tok,
            )
        r_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_r) + "\n", encoding="utf-8")
        t_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_t) + "\n", encoding="utf-8")

        if reclaim_teacher_weights_after_use:
            # Re-point alias back to lightweight tokenizer/config snapshot and delete ~65GB/16GB teacher weight blobs!
            snapshot_lightweight_tokenizer_and_config_alias(
                broker,
                model_repo_id=teacher_repo_id,
                hf_cache_dir=hf_cache,
                alias_dir=local_models / teacher_alias,
            )
            shutil.rmtree(teacher_cache, ignore_errors=True)

        return r_out, t_out, {
            "teacher_weights_sha256": t_w_sha,
            "num_chunks": len(chunks_all),
            "decontamination": decon_rep,
            "joint_tokenization": joint_rep,
        }

    _, _, q32_rep = _generate_teacher_corpus_spot_resumable("Qwen__Qwen3-32B-Instruct", "qwen3_32b_step3")
    _, _, l31_rep = _generate_teacher_corpus_spot_resumable("meta-llama__Llama-3.1-8B-Instruct", "llama31_8b_step3")
    (corp_dir / "base_common_r.jsonl").unlink(missing_ok=True)

    corpora_digests = {
        fn: hashlib.sha256((corp_dir / fn).read_bytes()).hexdigest() for fn in MANDATORY_STEP3_CORPORA_FILES
    }
    corpora_digests["bfcl_simple.jsonl"] = bfcl_sha
    summary = {
        "step3_version": EXPECTED_STEP3_VERSION,
        "source_step2_revision": rev,
        "olmo2_7b_arm_contract_report": olmo_rep,
        "qwen3_32b_report": q32_rep,
        "llama31_8b_report": l31_rep,
        "corpora_sha256": corpora_digests,
    }
    sum_p = corp_dir / "step3_corpora_manifest.json"
    sum_p.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    verify_step3_corpora_against_manifest(corp_dir)

    all_14_names = (*MANDATORY_STEP3_CORPORA_FILES, "step3_corpora_manifest.json", "bfcl_simple.jsonl")
    upload_ops: List[Tuple[str, Path]] = []
    for fn in all_14_names:
        fp = corp_dir / fn
        if not fp.is_file() or fp.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty Step-3 output file before HF commit: {fp}")
        upload_ops.append((f"{STEP3_CORPORA_HF_DIR}/{fn}", fp))
        upload_ops.append((f"{H20D_STEP3_CORPORA_HF_DIR}/{fn}", fp))

    commit_url = broker.commit_files_atomic(
        operations=upload_ops,
        commit_message=(
            "[neo-step3] Freeze authenticated 32B & Llama-3.1-8B paired corpora + manifest + BFCL "
            f"(14 files mirrored across {STEP3_CORPORA_HF_DIR} & {H20D_STEP3_CORPORA_HF_DIR})"
        ),
    )
    summary["hf_commit"] = commit_url
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Spot-Resumable Low-Disk Step-3 Paired Corpora Builder")
    p.add_argument("--work_dir", default="/workspace/work_step3_assets")
    p.add_argument("--hf_token_file", required=False, default="")
    p.add_argument("--execution_mode", choices=["node_pool", "per_rank"], default="node_pool")
    p.add_argument("--chunk_size", type=int, default=1500)
    p.add_argument("--keep_teacher_weights", action="store_true")
    p.add_argument("--probe_unmasked_device_count", type=int, default=None)
    p.add_argument("--_internal_chunked_vllm_worker", default="", help=argparse.SUPPRESS)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args._internal_chunked_vllm_worker:
        req_p = assert_not_dev_shm_path(args._internal_chunked_vllm_worker, "--_internal_chunked_vllm_worker")
        _internal_chunked_vllm_teacher_worker(req_p)
        return 0

    w_dir = assert_not_dev_shm_path(args.work_dir, "--work_dir")
    tok_file = Path(args.hf_token_file) if args.hf_token_file else (w_dir / ".hf_token_stage2")
    broker = PrivateHfCredentialBroker.from_token_file(tok_file)
    slots = resolve_fleet_v42_gpu_slots(
        execution_mode=args.execution_mode,
        probed_device_count=args.probe_unmasked_device_count,
    )
    res = run_spot_resumable_prepare_step3_assets(
        work_dir=w_dir,
        broker=broker,
        slots=slots,
        execution_mode=args.execution_mode,
        chunk_size=int(args.chunk_size),
        reclaim_teacher_weights_after_use=(not bool(args.keep_teacher_weights)),
    )
    print(json.dumps({"status": "ok", "hf_commit": res.get("hf_commit"), "manifest_version": res["step3_version"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
