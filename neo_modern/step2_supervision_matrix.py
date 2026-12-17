"""Converged Post-External-Review Step-2 Paired Supervision-Source, Teacher-Conditioning & Cross-Family Matrix (`625` Steps).

Remediates all Pre-Run `L`-Gate findings (`Astra-6.3 @ ultra` P0-06, P0-07, P0-08, P0-11, P0-12, P0-13 + Claude P1-2):
  - Guaranteed `max_steps=625`, `10,000` jointly tokenization-valid paired examples across `R, T, K_bare, K_chat, P, E`
    with deterministic reserve replenishment and post-tokenization supervised label exposure parity (`<= 2%`) on `N`.
  - Unambiguous single-candidate within-source `R` recovery (no cross-source fallback, no `str(None)` coercion,
    no fabricated `teacher_finish_reason`, pinned dataset revisions, explicit `source_ground_truth:8_seed_datasets`).
  - Exact two-sided nearest-neighbor length matching for `N` + frozen teacher decoding config parity (`temp=0.2, top_p=0.95, max_new_tokens=2048, max_prompt_tokens=1900`).
  - Zero-overlap `MATH-Heldout-1600` excluding multi-box ambiguous gold solutions (`sol.count("\\\\boxed{") != 1`),
    registering every 4-shot demonstration problem and every probe prompt/response individually, verifying `500`
    exact `MATH-500` exclusions, and recording audited corpus/probe SHA-256s in the frozen manifest.
  - Same-seed unconfounded GPU scheduling (`31001 -> Card 0`, `31002 -> Card 1`, `31003 -> Card 2`) so every paired
    contrast (`T-R`, `T-N`, `K_chat-K_bare`, `P/E` factorial, `W_lambda`) executes on the exact same physical GPU.
  - Bracket-checked, bound-clamped `solve_kl_matched_lambda` and complete `Outcome II` (`max_interface_recovery_ratio >= 0.50`)
    + secondary Holm-corrected contrasts (`K_chat - T`, `T - K_bare`).
"""

from __future__ import annotations

import argparse
import bisect
from fractions import Fraction
import hashlib
import json
import math
import random
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple

import torch

from .contract_audit_eval import verify_frozen_stage2_files_untouched
from .data_pipeline import (
    DEFAULT_SEED_SOURCES,
    _build_benchmark_index,
    _canonical_hash,
    _extract_ngrams,
    _extract_prompt_from_hf_row,
    _normalize_text_tokens,
    verify_zero_benchmark_contamination,
)
from .eval_harness import (
    GSM8K_FEWSHOT_PREFIX,
    MATH_FEWSHOT_PREFIX,
    extract_boxed_answer,
    normalize_math_answer,
    paired_bootstrap_diff,
)
from .orchestrator import ExperimentSpec, _canonical_dedup_key, _lr_tag, compute_spec_hash
from .train_kd import tokenize_and_validate_sft_examples

STEP2_CORE_SEEDS: Tuple[int, ...] = (31001, 31002, 31003)
STEP2_EXTENSION_SEED: int = 31004
STEP2_FACTORIAL_SEEDS: Tuple[int, ...] = (31001, 31002)
STEP2_OLMO_PAIRED_SEEDS: Tuple[int, ...] = (31001, 31002)
STEP2_TARGET_STEPS: int = 625
STEP2_REQUIRED_EXAMPLES: int = 10000
STEP2_LORA_RANK: int = 8
STEP2_LEARNING_RATE: float = 2e-5

SOURCE_GROUND_TRUTH_GENERATOR_TAG = "source_ground_truth:8_seed_datasets"
R_GENERATOR_ID = SOURCE_GROUND_TRUTH_GENERATOR_TAG

_HIDDEN_MATH_TASK_CATEGORIES: Tuple[str, ...] = (
    "math",
    "reasoning",
    "data analysis",
    "data_analysis",
    "arithmetic",
    "algebra",
    "geometry",
    "calculus",
    "probability",
    "statistics",
    "quantitative",
)

FROZEN_TEACHER_DECODING_CONFIG: Dict[str, Any] = {
    "temperature": 0.2,
    "top_p": 0.95,
    "max_new_tokens": 2048,
    "max_prompt_tokens": 1900,
    "cutoff_len": 4096,
    "enable_thinking": False,
    "strip_empty_think": True,
    "seed": 42,
}

MATH_SEED_SOURCE_NAMES: Set[str] = {"numinamath_cot", "gsm8k_train", "math_train"}

_HIDDEN_MATH_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\\boxed\b"),
    re.compile(r"\\boxed\s*\{"),
    re.compile(r"(?:^|\s)####\s*[-+$0-9]"),
    re.compile(r"\\(?:d|t)?frac\s*\{"),
    re.compile(r"\\sqrt\s*[\[{]"),
    re.compile(r"\\(?:sum|int|prod|lim)_"),
    re.compile(r"\bsolve\s+for\s+[a-z]\b", re.IGNORECASE),
    re.compile(r"\bfind\s+the\s+(?:value|roots|derivative|integral|probability|remainder)\s+of\b", re.IGNORECASE),
    re.compile(r"\b(?:quadratic\s+equation|polynomial|eigenvalue|hypotenuse|isosceles|modulo\s+\d+)\b", re.IGNORECASE),
)

_SOURCE_ID_RE = re.compile(r"^([a-z0-9_]+)_(\d+)$")


# ==============================================================================
# 1. Source Ground-Truth Extraction, Joint 10k Tokenization & Arm N Construction
# ==============================================================================


def parse_seed_source_and_index(row_id: str) -> Optional[Tuple[str, int]]:
    """Parse canonical `<source_name>_<streaming_idx>` IDs such as `'openhermes_2_5_142'`."""
    known_names = sorted((s.name for s in DEFAULT_SEED_SOURCES), key=len, reverse=True)
    rid = str(row_id).strip()
    for sname in known_names:
        prefix = f"{sname}_"
        if rid.startswith(prefix):
            tail = rid[len(prefix) :]
            if tail.isdigit():
                return sname, int(tail)
    m = _SOURCE_ID_RE.match(rid)
    if m:
        return m.group(1), int(m.group(2))
    return None


def extract_ground_truth_response_from_hf_row(row: Dict[str, Any], source_name: str = "") -> Optional[str]:
    """
    Extract authentic dataset ground-truth response from any of the 8 heterogeneous HF seed sources.
    Strictly verifies `isinstance(val, str)` so `None` values are never coerced to `"None"`.
    """
    if "conversations" in row and isinstance(row["conversations"], list):
        for turn in row["conversations"]:
            if isinstance(turn, dict) and str(turn.get("from") or "").lower() in ("gpt", "assistant", "model"):
                raw_v = turn.get("value")
                if isinstance(raw_v, str) and raw_v.strip():
                    return raw_v.strip()
    if "messages" in row and isinstance(row["messages"], list):
        for turn in row["messages"]:
            if isinstance(turn, dict) and str(turn.get("role") or "").lower() == "assistant":
                raw_c = turn.get("content")
                if isinstance(raw_c, str) and raw_c.strip():
                    return raw_c.strip()

    field_order = (
        ("solution", "answer", "response", "output", "completion")
        if source_name in ("numinamath_cot", "math_train", "gsm8k_train", "magicoder_oss", "kodcode")
        else ("response", "output", "solution", "answer", "completion")
    )
    for key in field_order:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _prompt_norm_sha256(prompt: str) -> str:
    norm = re.sub(r"\s+", " ", str(prompt).strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def is_hidden_math_text(prompt: str, response: str = "", source_name: str = "", task_category: str = "") -> bool:
    """Screen out hidden mathematical problem-solving items (including Magpie `task_category`) for Arm `N`."""
    s_low = str(source_name).lower()
    if any(ms in s_low for ms in MATH_SEED_SOURCE_NAMES):
        return True
    cat_low = str(task_category or "").strip().lower()
    if cat_low and any(tok in cat_low for tok in _HIDDEN_MATH_TASK_CATEGORIES):
        return True
    combined = f"{prompt}\n{response}"
    return any(pat.search(combined) is not None for pat in _HIDDEN_MATH_PATTERNS)


def verify_teacher_decoding_parity(
    meta_t: Optional[Dict[str, Any]],
    decoding_n: Dict[str, Any],
    *,
    allow_pinned_historical_sha: Optional[str] = None,
) -> None:
    """
    Assert that Arm `N` and source teacher metadata match `FROZEN_TEACHER_DECODING_CONFIG` across all keys,
    rejecting absent or empty source decoding configs unless authenticated by an explicit pinned historical
    corpus SHA-256 (`Astra R10 §5.1` & `Astra R11 §5`).
    """
    if not isinstance(decoding_n, dict):
        raise ValueError(f"Expected dict for decoding_n, got {type(decoding_n).__name__}")
    frozen_keys = tuple(FROZEN_TEACHER_DECODING_CONFIG.keys())
    extra_n = set(decoding_n.keys()) - set(frozen_keys)
    if extra_n:
        raise ValueError(f"Unexpected extra keys in decoding_n: {sorted(extra_n)}")
    for key in frozen_keys:
        expected = FROZEN_TEACHER_DECODING_CONFIG[key]
        obs_n = decoding_n.get(key)
        if isinstance(expected, bool):
            if type(obs_n) is not bool or obs_n is not expected:
                raise ValueError(f"Arm N decoding mismatch on {key!r}: {obs_n!r} != frozen {expected!r}")
        elif isinstance(expected, int):
            if isinstance(obs_n, bool) or not isinstance(obs_n, int) or obs_n != expected:
                raise ValueError(f"Arm N decoding mismatch on {key!r}: {obs_n!r} != frozen {expected!r}")
        else:
            if isinstance(obs_n, bool) or not isinstance(obs_n, (int, float)) or not math.isfinite(float(obs_n)) or abs(float(obs_n) - float(expected)) > 1e-12:
                raise ValueError(f"Arm N decoding mismatch on {key!r}: {obs_n!r} != frozen {expected!r}")

    if not isinstance(meta_t, dict) or not meta_t:
        raise ValueError("Source teacher metadata must be a non-empty dictionary containing explicit decoding settings (`Astra R11 §5`)!")

    def _check_val(k: str, t_val: Any, src_lbl: str) -> None:
        exp = decoding_n[k]
        if isinstance(exp, bool):
            if type(t_val) is not bool or t_val is not exp:
                raise ValueError(f"Arm N vs Arm T ({src_lbl}) teacher decoding mismatch on {k!r}: N={exp!r} != T={t_val!r}")
        elif isinstance(exp, int):
            if isinstance(t_val, bool) or not isinstance(t_val, int) or t_val != exp:
                raise ValueError(f"Arm N vs Arm T ({src_lbl}) teacher decoding mismatch on {k!r}: N={exp!r} != T={t_val!r}")
        else:
            if isinstance(t_val, bool) or not isinstance(t_val, (int, float)) or not math.isfinite(float(t_val)) or abs(float(t_val) - float(exp)) > 1e-12:
                raise ValueError(f"Arm N vs Arm T ({src_lbl}) teacher decoding mismatch on {k!r}: N={exp!r} != T={t_val!r}")

    seen_cfg_dicts: List[Dict[str, Any]] = []
    for cfg_field in ("teacher_decoding_config", "decoding_config"):
        if cfg_field in meta_t:
            sub = meta_t[cfg_field]
            if not isinstance(sub, dict) or not sub:
                raise ValueError(f"Source metadata `{cfg_field}` must be a non-empty dict, got {sub!r} (`Astra R11 §5`)!")
            unknown_sub = set(sub.keys()) - set(frozen_keys)
            if unknown_sub:
                raise ValueError(f"Unexpected decoding keys in source `{cfg_field}`: {sorted(unknown_sub)}")
            missing_sub = set(frozen_keys) - set(sub.keys())
            if missing_sub:
                raise ValueError(f"Incomplete source `{cfg_field}` missing required keys {sorted(missing_sub)} (`Astra R11 §5`)!")
            for key in frozen_keys:
                if sub[key] is None:
                    raise ValueError(f"Null value for {key!r} in source `{cfg_field}`!")
                _check_val(key, sub[key], cfg_field)
            seen_cfg_dicts.append(sub)
    if len(seen_cfg_dicts) == 2 and seen_cfg_dicts[0] != seen_cfg_dicts[1]:
        raise ValueError(
            f"Contradictory `teacher_decoding_config` vs `decoding_config` in source metadata: {seen_cfg_dicts[0]} != {seen_cfg_dicts[1]}"
        )
    for key in frozen_keys:
        if key in meta_t and meta_t[key] is not None:
            _check_val(key, meta_t[key], "top_level_meta")
    if not seen_cfg_dicts:
        pinned_ok = bool(
            allow_pinned_historical_sha
            and str(meta_t.get("dataset_sha256") or "").strip() == str(allow_pinned_historical_sha).strip()
        )
        if not pinned_ok:
            raise ValueError(
                "Source teacher metadata omits `teacher_decoding_config`/`decoding_config` without matching pinned canonical corpus SHA-256 (`Astra R11 §5`)!"
            )


def write_verified_step2_corpus_with_meta(
    rows: Sequence[Dict[str, Any]],
    out_jsonl: str | Path,
    *,
    dataset_tag: str,
    generator_model: str,
    tokenizer_family: str,
    response_origin: str,
    teacher_decoding_config: Optional[Dict[str, Any]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write ASCII-safe JSONL corpus + cryptographic `.meta.json` sidecar compatible with `validate_dataset_identity`."""
    out_p = Path(out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    clean_rows = [dict(r) for r in rows]
    out_p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in clean_rows) + "\n",
        encoding="utf-8",
    )
    eff_gen = SOURCE_GROUND_TRUTH_GENERATOR_TAG if dataset_tag.endswith("_source_r") else generator_model
    meta: Dict[str, Any] = {
        "dataset_tag": dataset_tag,
        "probe_tag": (dataset_tag if dataset_tag.endswith("_probe") else None),
        "generator_model": eff_gen,
        "reference_teacher_model": generator_model,
        "response_origin": response_origin,
        "tokenizer_family": tokenizer_family,
        "num_examples": len(clean_rows),
        "total_records": len(clean_rows),
        "dataset_sha256": _canonical_hash(clean_rows),
        "responses_sha256": _canonical_hash([str(r.get("response", "")) for r in clean_rows]),
        "prompt_ids_sha256": _canonical_hash([r.get("id") for r in clean_rows]),
        "prompts_sha256": _canonical_hash([str(r.get("prompt", "")) for r in clean_rows]),
        "teacher_decoding_config": teacher_decoding_config,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra_meta:
        meta.update(extra_meta)
    Path(f"{out_p}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def recover_source_response_corpus(
    teacher_rows: Sequence[Dict[str, Any]],
    source_lookup: Dict[str, Dict[int, Dict[str, Any]]],
    *,
    source_revisions: Optional[Dict[str, str]] = None,
    min_prompt_agreement: float = 0.99,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Recover authentic ground-truth responses (`R`) paired 1:1 with teacher trajectories (`T`).

    - Primary match: `(source_name, source_idx)` with exact normalized-prompt hash check.
    - Fallback match: permitted ONLY within the SAME `source_name` AND ONLY when the normalized prompt
      hash maps to a unique (`len == 1`) response in that source (ambiguous prompts and cross-source
      substitutions are strictly rejected!).
    - Omits fabricated `teacher_finish_reason` metadata on `R` so `tokenize_and_validate_sft_examples`
      treats authentic human/dataset answers without fake teacher-truncation flags.
    """
    if not teacher_rows:
        raise ValueError("teacher_rows cannot be empty.")

    revs = source_revisions or {}
    hash_index: Dict[str, Dict[str, List[Tuple[int, str]]]] = {}
    for sname, idx_map in source_lookup.items():
        h_map: Dict[str, List[Tuple[int, str]]] = {}
        for s_idx, raw_row in sorted(idx_map.items()):
            src_spec = next((s for s in DEFAULT_SEED_SOURCES if s.name == sname), None)
            p_txt = (
                _extract_prompt_from_hf_row(raw_row, src_spec)
                if src_spec is not None
                else (str(raw_row.get("prompt")).strip() if isinstance(raw_row.get("prompt"), str) else None)
            )
            resp_txt = extract_ground_truth_response_from_hf_row(raw_row, source_name=sname)
            if p_txt and resp_txt:
                ph = _prompt_norm_sha256(p_txt)
                bucket = h_map.setdefault(ph, [])
                # Deduplicate identical response strings at different indices, but keep distinct responses to detect ambiguity!
                if not any(existing_resp == resp_txt for _, existing_resp in bucket):
                    bucket.append((int(s_idx), resp_txt))
        hash_index[sname] = h_map

    aligned_r: List[Dict[str, Any]] = []
    aligned_t: List[Dict[str, Any]] = []
    exact_idx_matches = 0
    unique_within_source_hash_matches = 0
    ambiguous_rejected = 0
    unmatched_ids: List[str] = []

    for trow in teacher_rows:
        rid = str(trow.get("id", ""))
        t_prompt = str(trow.get("prompt", ""))
        t_ph = _prompt_norm_sha256(t_prompt)
        parsed = parse_seed_source_and_index(rid)
        if parsed is None:
            unmatched_ids.append(rid)
            continue

        sname, sidx = parsed
        recovered_resp: Optional[str] = None
        matched_idx: Optional[int] = None

        cand_raw = source_lookup.get(sname, {}).get(sidx)
        if cand_raw is not None:
            src_spec = next((s for s in DEFAULT_SEED_SOURCES if s.name == sname), None)
            c_prompt = (
                _extract_prompt_from_hf_row(cand_raw, src_spec)
                if src_spec is not None
                else (str(cand_raw.get("prompt")).strip() if isinstance(cand_raw.get("prompt"), str) else None)
            )
            c_resp = extract_ground_truth_response_from_hf_row(cand_raw, source_name=sname)
            if c_prompt and c_resp and _prompt_norm_sha256(c_prompt) == t_ph:
                recovered_resp = c_resp
                matched_idx = sidx
                exact_idx_matches += 1

        if recovered_resp is None:
            cands = hash_index.get(sname, {}).get(t_ph, [])
            if len(cands) == 1:
                matched_idx, recovered_resp = cands[0]
                unique_within_source_hash_matches += 1
            elif len(cands) > 1:
                ambiguous_rejected += 1

        if recovered_resp is None or not recovered_resp.strip():
            unmatched_ids.append(rid)
            continue

        matched_src_row = source_lookup.get(sname, {}).get(matched_idx) if matched_idx is not None else None
        t_copy = dict(trow)
        if isinstance(matched_src_row, dict):
            src_cat = matched_src_row.get("task_category") or matched_src_row.get("category")
            if isinstance(src_cat, str) and src_cat.strip() and not t_copy.get("task_category"):
                t_copy["task_category"] = src_cat.strip()
        r_row = {
            "id": rid,
            "domain": trow.get("domain"),
            "source": f"ground_truth:{sname}",
            "source_dataset": sname,
            "source_row_index": matched_idx,
            "source_dataset_revision": revs.get(sname, "pinned_hf_stream"),
            "response_origin": "source_ground_truth",
            "prompt": t_prompt,
            "response": recovered_resp.strip(),
        }
        if t_copy.get("task_category"):
            r_row["task_category"] = t_copy["task_category"]
        aligned_r.append(r_row)
        aligned_t.append(t_copy)

    agreement_rate = len(aligned_r) / float(len(teacher_rows))
    if agreement_rate < min_prompt_agreement:
        raise ValueError(
            f"Source-response recovery agreement {agreement_rate:.4f} < required {min_prompt_agreement:.4f} "
            f"(unmatched={len(unmatched_ids)}, ambiguous_rejected={ambiguous_rejected}, sample={unmatched_ids[:5]})"
        )

    report = {
        "input_teacher_rows": len(teacher_rows),
        "common_verified_rows": len(aligned_r),
        "prompt_hash_agreement_rate": agreement_rate,
        "exact_source_index_matches": exact_idx_matches,
        "unique_within_source_hash_matches": unique_within_source_hash_matches,
        "ambiguous_prompt_rejections": ambiguous_rejected,
        "unmatched_dropped_count": len(unmatched_ids),
        "unmatched_sample_ids": unmatched_ids[:10],
        "source_revisions": revs,
    }
    return aligned_r, aligned_t, report


def filter_benchmark_contaminated_pairs(
    aligned_r: Sequence[Dict[str, Any]],
    aligned_t: Sequence[Dict[str, Any]],
    benchmark_suites: Dict[str, List[Dict[str, Any]]],
    *,
    ngram_size: int = 13,
    precomputed_index: Any = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Pre-filter paired `(R_i, T_i)` rows against Core-6 benchmark 13-grams, normalized prompts, AND
    Python function definitions (`def <func>(` in prompt OR response!) BEFORE joint tokenization
    (`Fable P0-1`), dropping the **entire pair** whenever either `R_i` or `T_i` hits a benchmark leak
    and recording exact drop counts by domain.
    """
    if len(aligned_r) != len(aligned_t):
        raise ValueError("aligned_r and aligned_t must have equal length.")
    idx_obj = precomputed_index if precomputed_index is not None else _build_benchmark_index(benchmark_suites, ngram_size=ngram_size)
    clean_r: List[Dict[str, Any]] = []
    clean_t: List[Dict[str, Any]] = []
    dropped_by_domain: Dict[str, int] = {}
    dropped_by_side = {"r_hit": 0, "t_hit": 0, "total_pairs_dropped": 0}
    sample_leaks: List[Dict[str, Any]] = []

    for r_row, t_row in zip(aligned_r, aligned_t):
        rep_r = verify_zero_benchmark_contamination(
            [r_row], benchmark_suites, ngram_size=ngram_size, raise_on_leak=False, _precomputed_index=idx_obj
        )
        rep_t = verify_zero_benchmark_contamination(
            [t_row], benchmark_suites, ngram_size=ngram_size, raise_on_leak=False, _precomputed_index=idx_obj
        )
        r_leak = rep_r.leaked_count > 0
        t_leak = rep_t.leaked_count > 0
        if r_leak or t_leak:
            dom = str(t_row.get("domain") or r_row.get("domain") or "unknown").strip().lower() or "unknown"
            dropped_by_domain[dom] = dropped_by_domain.get(dom, 0) + 1
            if r_leak:
                dropped_by_side["r_hit"] += 1
            if t_leak:
                dropped_by_side["t_hit"] += 1
            dropped_by_side["total_pairs_dropped"] += 1
            if len(sample_leaks) < 15:
                sample_leaks.append(
                    {
                        "id": t_row.get("id") or r_row.get("id"),
                        "domain": dom,
                        "r_leaks": rep_r.leaked_examples[:2],
                        "t_leaks": rep_t.leaked_examples[:2],
                    }
                )
            continue
        clean_r.append(dict(r_row))
        clean_t.append(dict(t_row))

    return clean_r, clean_t, {
        "input_pairs": len(aligned_r),
        "clean_pairs": len(clean_r),
        "dropped_by_domain": dropped_by_domain,
        **dropped_by_side,
        "sample_leaks": sample_leaks,
    }


def filter_benchmark_contaminated_rows(
    rows: Sequence[Dict[str, Any]],
    benchmark_suites: Dict[str, List[Dict[str, Any]]],
    *,
    ngram_size: int = 13,
    precomputed_index: Any = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Filter single-arm rows (such as `spare_teacher_rows` for `Arm N`) against prompt AND response
    benchmark 13-grams / `def <func>(` signatures BEFORE corpus assembly (`Fable P0-1`).
    """
    idx_obj = precomputed_index if precomputed_index is not None else _build_benchmark_index(benchmark_suites, ngram_size=ngram_size)
    clean_rows: List[Dict[str, Any]] = []
    dropped_by_domain: Dict[str, int] = {}
    for row in rows:
        rep = verify_zero_benchmark_contamination(
            [row], benchmark_suites, ngram_size=ngram_size, raise_on_leak=False, _precomputed_index=idx_obj
        )
        if rep.leaked_count > 0:
            dom = str(row.get("domain") or "unknown").strip().lower() or "unknown"
            dropped_by_domain[dom] = dropped_by_domain.get(dom, 0) + 1
            continue
        clean_rows.append(dict(row))
    return clean_rows, {
        "input_rows": len(rows),
        "clean_rows": len(clean_rows),
        "total_dropped": len(rows) - len(clean_rows),
        "dropped_by_domain": dropped_by_domain,
    }


def stratify_reserve_prompts_by_domain(
    prompts: Sequence[Dict[str, Any]],
    *,
    per_domain_cap: int = 200,
) -> List[Dict[str, Any]]:
    """
    Select a domain-stratified reserve prompt pool across `code`, `math`, and `general` (`Fable P0-1`)
    so code/math drops during response de-contamination or joint tokenization can be replaced like-for-like
    rather than taking `prompts[:500]` in source order (which previously contained zero code rows).
    """
    buckets: Dict[str, List[Dict[str, Any]]] = {"code": [], "math": [], "general": [], "other": []}
    for r in prompts:
        dom = str(r.get("domain") or "other").strip().lower()
        key = dom if dom in ("code", "math", "general") else "other"
        if len(buckets[key]) < per_domain_cap:
            buckets[key].append(dict(r))
    ordered: List[Dict[str, Any]] = []
    for k in ("code", "math", "general", "other"):
        ordered.extend(buckets[k])
    return ordered


def enforce_exact_joint_valid_pair_count(
    aligned_r: Sequence[Dict[str, Any]],
    aligned_t: Sequence[Dict[str, Any]],
    student_tokenizer: Any,
    teacher_tokenizer: Any,
    *,
    reserve_r: Optional[Sequence[Dict[str, Any]]] = None,
    reserve_t: Optional[Sequence[Dict[str, Any]]] = None,
    required_count: int = STEP2_REQUIRED_EXAMPLES,
    cutoff_len: int = 4096,
    target_domain_counts: Optional[Dict[str, int]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Guarantee that `R` and `T` (`align=False` AND `align=True` chat-prefix aligned) ALL survive
    `tokenize_and_validate_sft_examples(..., truncation_policy='drop')` with **zero dropped rows**
    and **exact `required_count` (`10,000`) unique paired examples** (= exact `625` steps at `mb=4, ga=4`),
    replenishing domain shortfalls like-for-like (`code -> code`, `math -> math`, `general -> general`) first (`Fable P0-1`),
    and verifying identical student response label sequences across bare-teacher and chat-teacher conditioning!
    """
    if len(aligned_r) != len(aligned_t):
        raise ValueError("aligned_r and aligned_t must have equal length.")
    res_r = list(reserve_r or ())
    res_t = list(reserve_t or ())
    if len(res_r) != len(res_t):
        raise ValueError("reserve_r and reserve_t must have equal length.")

    kept_r: List[Dict[str, Any]] = []
    kept_t: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    seen_p_hashes: Set[str] = set()
    dropped_tokenization = 0
    dropped_tokenization_by_domain: Dict[str, int] = {}
    kept_by_domain: Dict[str, int] = {}
    replenished_by_domain: Dict[str, int] = {}

    def _try_accept_pair(r_row: Dict[str, Any], t_row: Dict[str, Any], is_reserve: bool) -> bool:
        nonlocal dropped_tokenization
        rid = str(t_row.get("id", ""))
        if not rid or rid != str(r_row.get("id", "")) or rid in seen_ids:
            return False
        ph = _prompt_norm_sha256(str(t_row.get("prompt", "")))
        if ph != _prompt_norm_sha256(str(r_row.get("prompt", ""))) or ph in seen_p_hashes:
            return False

        proc_r, _ = tokenize_and_validate_sft_examples(
            [r_row], student_tokenizer, cutoff_len=cutoff_len, truncation_policy="drop", teacher_chat_prefix_align=False
        )
        proc_t_bare, _ = tokenize_and_validate_sft_examples(
            [t_row], student_tokenizer, cutoff_len=cutoff_len, truncation_policy="drop", teacher_chat_prefix_align=False
        )
        proc_t_chat, _ = tokenize_and_validate_sft_examples(
            [t_row],
            student_tokenizer,
            cutoff_len=cutoff_len,
            truncation_policy="drop",
            teacher_tokenizer=teacher_tokenizer,
            teacher_chat_prefix_align=True,
        )
        dom = str(t_row.get("domain") or r_row.get("domain") or "general").strip().lower() or "general"
        if len(proc_r) != 1 or len(proc_t_bare) != 1 or len(proc_t_chat) != 1:
            dropped_tokenization += 1
            dropped_tokenization_by_domain[dom] = dropped_tokenization_by_domain.get(dom, 0) + 1
            return False
        if proc_t_bare[0]["labels"] != proc_t_chat[0]["labels"] or proc_t_bare[0]["input_ids"] != proc_t_chat[0]["input_ids"]:
            raise RuntimeError(f"Student input/label divergence between bare and chat-aligned tokenization on {rid!r}!")

        seen_ids.add(rid)
        seen_p_hashes.add(ph)
        kept_r.append(dict(r_row))
        kept_t.append(dict(t_row))
        kept_by_domain[dom] = kept_by_domain.get(dom, 0) + 1
        if is_reserve:
            replenished_by_domain[dom] = replenished_by_domain.get(dom, 0) + 1
        return True

    primary_domain_totals: Dict[str, int] = {}
    for r_row, t_row in zip(aligned_r, aligned_t):
        dom = str(t_row.get("domain") or r_row.get("domain") or "general").strip().lower() or "general"
        primary_domain_totals[dom] = primary_domain_totals.get(dom, 0) + 1
        if len(kept_r) >= required_count:
            continue
        _try_accept_pair(r_row, t_row, is_reserve=False)

    primary_kept_count = len(kept_r)
    desired_domains = dict(target_domain_counts) if target_domain_counts else dict(primary_domain_totals)
    reserve_pairs = list(zip(res_r, res_t))

    # Pass 1 on reserve: domain-matched (`like-for-like`) replenishment for any domain below desired count!
    if len(kept_r) < required_count and reserve_pairs:
        for r_row, t_row in reserve_pairs:
            if len(kept_r) >= required_count:
                break
            dom = str(t_row.get("domain") or r_row.get("domain") or "general").strip().lower() or "general"
            if kept_by_domain.get(dom, 0) < desired_domains.get(dom, 0):
                _try_accept_pair(r_row, t_row, is_reserve=True)

    # Pass 2 on reserve: fill any remaining global slot if a domain reserve exhausted
    if len(kept_r) < required_count and reserve_pairs:
        for r_row, t_row in reserve_pairs:
            if len(kept_r) >= required_count:
                break
            _try_accept_pair(r_row, t_row, is_reserve=True)

    if len(kept_r) != required_count:
        raise ValueError(
            f"Joint tokenization-valid pair count ({len(kept_r)}) != required_count ({required_count}); "
            f"dropped_tokenization={dropped_tokenization}. Provide additional verified reserve pairs."
        )

    steps_at_16 = math.ceil(math.ceil(len(kept_r) / 4) / 4)
    return kept_r, kept_t, {
        "joint_valid_examples": len(kept_r),
        "dropped_during_joint_tokenization": dropped_tokenization,
        "dropped_during_joint_tokenization_by_domain": dropped_tokenization_by_domain,
        "replenished_from_reserve": len(kept_r) - primary_kept_count,
        "replenished_by_domain": replenished_by_domain,
        "final_domain_counts": kept_by_domain,
        "guaranteed_optimizer_steps_mb4_ga4": steps_at_16,
    }


def _supervised_label_count(
    row: Dict[str, Any],
    student_tokenizer: Optional[Any],
    cutoff_len: int = 4096,
) -> Optional[int]:
    """Return exact post-tokenization supervised label count (`labels[1:] != -100`), or `None` if dropped."""
    if student_tokenizer is None:
        txt = str(row.get("response", "")).strip()
        return (len(txt.split()) + 1) if txt else None
    proc, _ = tokenize_and_validate_sft_examples(
        [row], student_tokenizer, cutoff_len=cutoff_len, truncation_policy="drop", teacher_chat_prefix_align=False
    )
    if len(proc) != 1:
        return None
    return sum(1 for y in proc[0]["labels"][1:] if y != -100)


def build_non_math_replacement_corpus(
    aligned_t_rows: Sequence[Dict[str, Any]],
    candidate_non_math_teacher_rows: Sequence[Dict[str, Any]],
    *,
    forbidden_extra_ids: Optional[Set[str]] = None,
    forbidden_extra_prompt_hashes: Optional[Set[str]] = None,
    student_tokenizer: Optional[Any] = None,
    token_length_fn: Optional[Callable[[str], int]] = None,
    cutoff_len: int = 4096,
    max_token_exposure_rel_diff: float = 0.02,
    max_eos_rate_abs_diff: float = 0.02,
    max_full_corpus_eos_rate_abs_diff: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Construct the Non-Math Teacher-Text control corpus `N`:
      - Excludes all training & probe IDs and normalized prompt hashes;
      - Screens ALL replacement candidates AND retained `general`/`code` rows for hidden math;
      - Replaces any `domain == 'math'` row (AND any retained `general`/`code` row flagged with hidden math!)
        using exact two-sided nearest-neighbor supervised-token-length matching (`lo = pos - 1` vs `hi = pos`),
        guaranteeing 0 dropped rows on tokenization and `|L_N - L_T| / L_T <= 0.02`.
    """
    def _measure_len(r: Dict[str, Any]) -> Optional[int]:
        if token_length_fn is not None:
            resp = str(r.get("response", "")).strip()
            return int(token_length_fn(resp)) if resp else None
        return _supervised_label_count(r, student_tokenizer, cutoff_len=cutoff_len)

    used_ids: Set[str] = {str(r.get("id", "")) for r in aligned_t_rows} | set(forbidden_extra_ids or ())
    used_prompt_hashes: Set[str] = (
        {_prompt_norm_sha256(str(r.get("prompt", ""))) for r in aligned_t_rows}
        | set(forbidden_extra_prompt_hashes or ())
    )

    screened_pool: List[Tuple[int, Dict[str, Any]]] = []
    rejected_hidden_math = 0
    rejected_tokenization = 0
    for cand in candidate_non_math_teacher_rows:
        cid = str(cand.get("id", ""))
        dom = str(cand.get("domain", "")).lower()
        if dom not in ("general", "code"):
            continue
        if cid in used_ids:
            continue
        ph = _prompt_norm_sha256(str(cand.get("prompt", "")))
        if ph in used_prompt_hashes:
            continue
        if is_hidden_math_text(
            str(cand.get("prompt", "")),
            str(cand.get("response", "")),
            str(cand.get("source", "")),
            str(cand.get("task_category") or cand.get("category") or ""),
        ):
            rejected_hidden_math += 1
            continue
        sup_len = _measure_len(cand)
        if sup_len is None or sup_len <= 0:
            rejected_tokenization += 1
            continue
        used_ids.add(cid)
        used_prompt_hashes.add(ph)
        screened_pool.append((sup_len, dict(cand)))

    t_lens: List[int] = []
    replace_indices: List[int] = []
    retained_hidden_math_replaced = 0
    for i, r in enumerate(aligned_t_rows):
        rl = _measure_len(r)
        if rl is None or rl <= 0:
            raise ValueError(f"Aligned T row {r.get('id')!r} failed tokenization in build_non_math_replacement_corpus.")
        t_lens.append(rl)
        dom = str(r.get("domain", "")).lower()
        if dom == "math":
            replace_indices.append(i)
        elif is_hidden_math_text(
            str(r.get("prompt", "")),
            str(r.get("response", "")),
            str(r.get("source", "")),
            str(r.get("task_category") or r.get("category") or ""),
        ):
            replace_indices.append(i)
            retained_hidden_math_replaced += 1

    if len(set(replace_indices)) != len(replace_indices):
        raise AssertionError("Duplicate replacement indices detected in build_non_math_replacement_corpus.")

    if len(screened_pool) < len(replace_indices):
        raise ValueError(
            f"Insufficient screened non-math replacement candidates: need {len(replace_indices)}, "
            f"have {len(screened_pool)} (rejected_hidden_math={rejected_hidden_math}, rejected_tok={rejected_tokenization})."
        )

    def _is_stop_row(r: Dict[str, Any]) -> bool:
        """Match exact `train_kd.py` native-EOS semantics (`teacher_finish_reason == 'stop' and teacher_stop_reason is None` or trailing EOS token)."""
        if student_tokenizer is not None:
            _p_chk, _rep_chk = tokenize_and_validate_sft_examples(
                [r], student_tokenizer, cutoff_len=cutoff_len, truncation_policy="drop", teacher_chat_prefix_align=False
            )
            return bool(len(_p_chk) == 1 and int(_rep_chk.native_eos_examples) == 1)
        if "teacher_finish_reason" not in r and "teacher_stop_reason" not in r:
            return True
        return (r.get("teacher_finish_reason") == "stop") and (r.get("teacher_stop_reason") is None)

    # Separate screened pool into natural-stop vs length-truncated sub-pools when finish_reason metadata exists
    # so replacement rows match BOTH supervised token exposure (`<= 2%`) AND natural-EOS rate (`P1-2`)!
    stop_pool = sorted([p for p in screened_pool if _is_stop_row(p[1])], key=lambda pair: pair[0])
    trunc_pool = sorted([p for p in screened_pool if not _is_stop_row(p[1])], key=lambda pair: pair[0])
    stop_lens = [p[0] for p in stop_pool]
    stop_rows = [p[1] for p in stop_pool]
    trunc_lens = [p[0] for p in trunc_pool]
    trunc_rows = [p[1] for p in trunc_pool]

    def _pop_nearest_two_sided(lens_arr: List[int], rows_arr: List[Dict[str, Any]], desired: int) -> Tuple[int, Dict[str, Any]]:
        pos = bisect.bisect_left(lens_arr, desired)
        cands_k: List[int] = []
        if pos - 1 >= 0:
            cands_k.append(pos - 1)
        if pos < len(lens_arr):
            cands_k.append(pos)
        best_k = min(cands_k, key=lambda k: (abs(lens_arr[k] - desired), lens_arr[k]))
        return lens_arr.pop(best_k), rows_arr.pop(best_k)

    out_n: List[Dict[str, Any]] = [dict(r) for r in aligned_t_rows]
    n_lens: List[int] = list(t_lens)
    t_total_tokens = sum(t_lens)
    running_delta = 0
    replaced_t_stops = 0
    selected_n_stops = 0

    for r_idx in replace_indices:
        t_len = t_lens[r_idx]
        t_was_stop = _is_stop_row(aligned_t_rows[r_idx])
        if t_was_stop:
            replaced_t_stops += 1
        desired_len = max(1, t_len - running_delta)

        if t_was_stop and stop_lens:
            chosen_len, chosen_row = _pop_nearest_two_sided(stop_lens, stop_rows, desired_len)
        elif (not t_was_stop) and trunc_lens:
            chosen_len, chosen_row = _pop_nearest_two_sided(trunc_lens, trunc_rows, desired_len)
        elif stop_lens:
            chosen_len, chosen_row = _pop_nearest_two_sided(stop_lens, stop_rows, desired_len)
        else:
            chosen_len, chosen_row = _pop_nearest_two_sided(trunc_lens, trunc_rows, desired_len)

        if _is_stop_row(chosen_row):
            selected_n_stops += 1
        out_n[r_idx] = dict(chosen_row)
        n_lens[r_idx] = chosen_len
        running_delta += chosen_len - t_len

    n_total_tokens = sum(n_lens)
    rel_diff = abs(n_total_tokens - t_total_tokens) / float(max(t_total_tokens, 1))
    if rel_diff > max_token_exposure_rel_diff:
        raise ValueError(
            f"Non-math corpus N supervised-token exposure mismatch {rel_diff:.4f} > allowed {max_token_exposure_rel_diff:.4f} "
            f"(N={n_total_tokens} vs T={t_total_tokens})."
        )

    src_dist: Dict[str, int] = {}
    for r_idx in replace_indices:
        src_k = str(out_n[r_idx].get("source") or (parse_seed_source_and_index(str(out_n[r_idx].get("id", ""))) or ("unknown", 0))[0])
        src_dist[src_k] = src_dist.get(src_k, 0) + 1

    replace_idx_set = set(replace_indices)
    retained_t_stops = sum(
        1 for idx_t, r_t in enumerate(aligned_t_rows) if idx_t not in replace_idx_set and _is_stop_row(r_t)
    )
    total_corpus_cnt = max(len(out_n), 1)
    full_t_eos_rate = (retained_t_stops + replaced_t_stops) / float(total_corpus_cnt)
    full_n_eos_rate = (retained_t_stops + selected_n_stops) / float(total_corpus_cnt)
    full_eos_abs_diff = abs(full_n_eos_rate - full_t_eos_rate)

    n_rep_cnt = max(len(replace_indices), 1)
    rep_t_eos_rate = replaced_t_stops / float(n_rep_cnt)
    sel_n_eos_rate = selected_n_stops / float(n_rep_cnt)
    if len(replace_indices) > 0 and abs(sel_n_eos_rate - rep_t_eos_rate) > float(max_eos_rate_abs_diff) + 1e-12:
        raise ValueError(
            f"Non-math corpus N natural-EOS rate mismatch |{sel_n_eos_rate:.4f} - {rep_t_eos_rate:.4f}| "
            f"> allowed {max_eos_rate_abs_diff:.4f}; refusing termination-confounded replacement pool."
        )
    if (
        len(replace_indices) > 0
        and max_full_corpus_eos_rate_abs_diff is not None
        and full_eos_abs_diff > float(max_full_corpus_eos_rate_abs_diff) + 1e-12
    ):
        raise ValueError(
            f"Non-math corpus N full-corpus natural-EOS rate mismatch |{full_n_eos_rate:.4f} - {full_t_eos_rate:.4f}| "
            f"({full_eos_abs_diff:.4f}) > allowed {float(max_full_corpus_eos_rate_abs_diff):.4f}."
        )

    report = {
        "total_rows": len(out_n),
        "replaced_math_domain_rows": len(replace_indices) - retained_hidden_math_replaced,
        "replaced_hidden_math_in_general_code_rows": retained_hidden_math_replaced,
        "retained_clean_non_math_rows": len(out_n) - len(replace_indices),
        "rejected_hidden_math_candidates": rejected_hidden_math,
        "replacement_source_distribution": src_dist,
        "replaced_t_natural_eos_rate": rep_t_eos_rate,
        "selected_n_natural_eos_rate": sel_n_eos_rate,
        "full_t_natural_eos_rate": full_t_eos_rate,
        "full_n_natural_eos_rate": full_n_eos_rate,
        "full_corpus_eos_rate_abs_diff": full_eos_abs_diff,
        "t_total_supervised_tokens": t_total_tokens,
        "n_total_supervised_tokens": n_total_tokens,
        "relative_token_exposure_diff": rel_diff,
    }
    return out_n, report


# ==============================================================================
# 2. Zero-Overlap Stratified `MATH-Heldout-1600` Confirmatory Benchmark Builder
# ==============================================================================


def _canonical_math_problem_fingerprint(text: str) -> Tuple[str, Set[Tuple[str, ...]]]:
    """Build LaTeX-stripped normalized string + 8-gram set (falling back to full-token tuple for short questions)."""
    s = str(text).lower()
    s = re.sub(r"\\(?:left|right|displaystyle|text|mathrm|mathbf)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    toks = [t for t in s.split() if t]
    norm = " ".join(toks)
    ng8 = _extract_ngrams(toks, 8) if len(toks) >= 8 else ({tuple(toks)} if len(toks) >= 2 else set())
    return norm, ng8


def _split_individual_fewshot_demos() -> List[Dict[str, str]]:
    """Extract every individual demonstration question & answer from `MATH_FEWSHOT_PREFIX` and `GSM8K_FEWSHOT_PREFIX`."""
    demos: List[Dict[str, str]] = []
    for idx, blk in enumerate(MATH_FEWSHOT_PREFIX.strip().split("\n\n")):
        if "Problem:\n" in blk and "\nSolution:\n" in blk:
            q_part, s_part = blk.split("\nSolution:\n", 1)
            demos.append(
                {
                    "id": f"math_demo_{idx}",
                    "question": q_part.replace("Problem:\n", "", 1).strip(),
                    "response": s_part.strip(),
                }
            )
    for idx, blk in enumerate(GSM8K_FEWSHOT_PREFIX.strip().split("\n\n")):
        if "Question:" in blk and "\nAnswer:" in blk:
            q_part, a_part = blk.split("\nAnswer:", 1)
            demos.append(
                {
                    "id": f"gsm8k_demo_{idx}",
                    "question": q_part.replace("Question:", "", 1).strip(),
                    "response": a_part.strip(),
                }
            )
    return demos


def _count_all_boxed_occurrences(solution_text: str) -> int:
    """Count all `\\boxed{` and shorthand `\\boxed ` occurrences in a MATH reference solution."""
    return len(re.findall(r"\\boxed(?:\s*\{|\s+[-+0-9A-Za-z\\])", str(solution_text)))


def build_math_heldout_1600(
    full_math_test_rows: Sequence[Dict[str, Any]],
    *,
    math500_items: Sequence[Dict[str, Any]],
    gsm8k_test_items: Sequence[Dict[str, Any]],
    audited_training_corpora: Sequence[Dict[str, Any]],
    probe_items: Sequence[Dict[str, Any]],
    out_dir: str | Path,
    target_count: int = 1600,
    seed: int = 20261217,
    require_exact_500_math500_exclusions: bool = False,
    source_dataset_id: str = "DigitalLearningGmbH/MATH-lighteval",
    source_dataset_revision: str = "pinned_test_split",
    corpus_digests: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Construct the independent `1,600`-item zero-overlap confirmatory MATH test set stratified by
    `(subject, level)`:
      - Conservatively excludes multi-box / zero-box solutions (`_count_all_boxed_occurrences(sol) != 1`)
        when no explicit unambiguous `answer` column is supplied (eliminating multi-root gold truncation!).
      - Registers every 4-shot demonstration problem and every probe `prompt` and `response` INDIVIDUALLY
        so short questions like `'Compute $\\frac{1}{2} + \\frac{1}{3}$.'` can never leak!
      - Verifies zero contamination against training corpora, demonstrations, and probes.
    """
    forbidden_ids: Set[str] = set()
    forbidden_norms: Set[str] = set()
    forbidden_ng13: Set[Tuple[str, ...]] = set()
    forbidden_math_ng8: Set[Tuple[str, ...]] = set()
    forbidden_text_blobs: List[str] = []
    math500_norms: Set[str] = set()

    def _register_forbidden_text(txt: str, *, include_ng8: bool = True, include_substring_blob: bool = True) -> None:
        s = str(txt or "").strip()
        if not s:
            return
        toks13 = _normalize_text_tokens(s)
        if len(toks13) >= 13:
            forbidden_ng13.update(_extract_ngrams(toks13, 13))
        norm, ng8 = _canonical_math_problem_fingerprint(s)
        if norm:
            forbidden_norms.add(norm)
            if include_substring_blob and len(norm) >= 4:
                forbidden_text_blobs.append(f" {norm} ")
        if include_ng8 and ng8:
            forbidden_math_ng8.update(ng8)

    math500_id_to_indices: Dict[str, List[int]] = {}
    math500_ws_to_indices: Dict[str, List[int]] = {}
    math500_norm_to_indices: Dict[str, List[int]] = {}
    for m_idx, it in enumerate(math500_items):
        raw_id = str(it.get("unique_id") or it.get("id") or "").strip()
        if raw_id:
            forbidden_ids.add(raw_id)
            math500_id_to_indices.setdefault(raw_id, []).append(m_idx)
            if raw_id.startswith("math500_"):
                bare_id = raw_id[len("math500_") :]
                forbidden_ids.add(bare_id)
                math500_id_to_indices.setdefault(bare_id, []).append(m_idx)
        q_m500 = str(it.get("question") or it.get("problem") or "")
        ws_m500 = " ".join(q_m500.strip().split())
        if ws_m500:
            math500_ws_to_indices.setdefault(ws_m500, []).append(m_idx)
        m_norm, _ = _canonical_math_problem_fingerprint(q_m500)
        if m_norm:
            math500_norms.add(m_norm)
            math500_norm_to_indices.setdefault(m_norm, []).append(m_idx)
        _register_forbidden_text(q_m500, include_ng8=True)

    for it in gsm8k_test_items:
        _register_forbidden_text(str(it.get("question", "")), include_ng8=True)

    demo_items = _split_individual_fewshot_demos()
    for dm in demo_items:
        _register_forbidden_text(dm["question"], include_ng8=True)
        _register_forbidden_text(dm["response"], include_ng8=True)

    for pr in probe_items:
        _register_forbidden_text(str(pr.get("prompt") or pr.get("question") or ""), include_ng8=True)
        _register_forbidden_text(str(pr.get("response") or ""), include_ng8=True)

    for tr in audited_training_corpora:
        _register_forbidden_text(str(tr.get("prompt", "")), include_ng8=True)
        _register_forbidden_text(str(tr.get("response", "")), include_ng8=True)
    combined_forbidden_blob = "\n".join(forbidden_text_blobs)

    eligible_by_stratum: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    seen_cand_norms: Set[str] = set()
    seen_cand_ids: Set[str] = set()
    excluded_counts = {
        "math500_or_id": 0,
        "ambiguous_multi_or_zero_boxed_answer": 0,
        "unverifiable_answer": 0,
        "ngram13_or_exact_overlap": 0,
        "latex_ng8_neardup": 0,
        "duplicate_within_pool": 0,
    }

    matched_math500_distinct_indices: Set[int] = set()

    for idx, row in enumerate(full_math_test_rows):
        uid = str(row.get("unique_id") or row.get("id") or f"math_test_{idx}").strip()
        prob = str(row.get("problem") or row.get("question") or "").strip()
        ws_prob = " ".join(prob.split())
        sol = str(row.get("solution") or "")
        norm, ng8 = _canonical_math_problem_fingerprint(prob)

        id_hits = math500_id_to_indices.get(uid, []) + math500_id_to_indices.get(f"math500_{uid}", [])
        ws_hits = math500_ws_to_indices.get(ws_prob, []) if ws_prob else []
        if uid in forbidden_ids or f"math500_{uid}" in forbidden_ids or ws_hits or (norm and norm in math500_norms):
            # Credit distinct MATH-500 coverage STRICTLY on exact ID or exact whitespace-normalized problem text
            # (never on operator-stripped `norm`), while still excluding operator-stripped near-duplicates!
            if id_hits or ws_hits:
                matched_math500_distinct_indices.update(id_hits or ws_hits)
            excluded_counts["math500_or_id"] += 1
            continue

        ans_raw = str(row.get("answer") or "").strip()
        if not ans_raw:
            box_cnt = _count_all_boxed_occurrences(sol)
            if box_cnt != 1 or sol.count("\\boxed{") != 1:
                excluded_counts["ambiguous_multi_or_zero_boxed_answer"] += 1
                continue
            ans_raw = str(extract_boxed_answer(sol) or "").strip()
        elif sol and (_count_all_boxed_occurrences(sol) > 1 or sol.count("\\boxed{") > 1):
            # Even if an upstream mirror populated `answer` via last-box extraction, exclude multi-box solutions!
            excluded_counts["ambiguous_multi_or_zero_boxed_answer"] += 1
            continue

        if not prob or not ans_raw or normalize_math_answer(ans_raw) is None:
            excluded_counts["unverifiable_answer"] += 1
            continue

        cand_id = f"math_heldout_{uid}"
        if not norm or norm in seen_cand_norms or cand_id in seen_cand_ids:
            excluded_counts["duplicate_within_pool"] += 1
            continue
        if norm in forbidden_norms or (len(norm) >= 4 and f" {norm} " in combined_forbidden_blob):
            excluded_counts["ngram13_or_exact_overlap"] += 1
            continue
        toks13 = _normalize_text_tokens(prob)
        if len(toks13) >= 13 and any(ng in forbidden_ng13 for ng in _extract_ngrams(toks13, 13)):
            excluded_counts["ngram13_or_exact_overlap"] += 1
            continue
        if ng8 and any(g in forbidden_math_ng8 for g in ng8):
            excluded_counts["latex_ng8_neardup"] += 1
            continue

        seen_cand_norms.add(norm)
        seen_cand_ids.add(cand_id)
        subj = str(row.get("type") or row.get("subject") or "Unknown").strip()
        lvl = str(row.get("level") or "Level ?").strip()
        eligible_by_stratum.setdefault((subj, lvl), []).append(
            {
                "id": cand_id,
                "unique_id": uid,
                "subject": subj,
                "level": lvl,
                "question": prob,
                "answer": ans_raw,
            }
        )

    excluded_counts["math500_distinct_items_matched"] = len(matched_math500_distinct_indices)
    if require_exact_500_math500_exclusions and (
        len(math500_items) != 500
        or len(matched_math500_distinct_indices) != 500
        or excluded_counts["math500_or_id"] < 500
    ):
        raise ValueError(
            f"Expected all 500 distinct MATH-500 items to be matched & excluded from MATH test split, "
            f"got distinct_matched={len(matched_math500_distinct_indices)}/{len(math500_items)}, "
            f"total_math500_or_neardup_excluded={excluded_counts['math500_or_id']}"
        )

    total_eligible = sum(len(v) for v in eligible_by_stratum.values())
    if total_eligible < target_count:
        raise ValueError(
            f"Eligible zero-overlap MATH test pool ({total_eligible}) < target_count ({target_count}); "
            f"exclusions={excluded_counts}"
        )

    rng = random.Random(seed)
    strata = sorted(eligible_by_stratum.keys())
    quotas: Dict[Tuple[str, str], int] = {}
    remainders: List[Tuple[float, Tuple[str, str]]] = []
    for st in strata:
        pool = list(eligible_by_stratum[st])
        rng.shuffle(pool)
        eligible_by_stratum[st] = pool
        exact = target_count * (len(pool) / float(total_eligible))
        q = min(len(pool), int(math.floor(exact)))
        quotas[st] = q
        remainders.append((exact - q, st))

    while sum(quotas.values()) < target_count:
        for _, st in sorted(remainders, reverse=True):
            if sum(quotas.values()) >= target_count:
                break
            if quotas[st] < len(eligible_by_stratum[st]):
                quotas[st] += 1

    selected: List[Dict[str, Any]] = []
    for st in strata:
        selected.extend(eligible_by_stratum[st][: quotas[st]])
    selected.sort(key=lambda r: str(r["id"]))
    if len(selected) != target_count or len({r["id"] for r in selected}) != target_count:
        raise RuntimeError("MATH-Heldout selection count or ID uniqueness invariant failed.")

    # Verify zero overlap against training corpora, individual demonstrations, AND probe records
    all_forbidden_records = (
        list(audited_training_corpora)
        + [{"id": d["id"], "prompt": d["question"], "response": d["response"]} for d in demo_items]
        + [{"id": p.get("id"), "prompt": p.get("prompt", ""), "response": p.get("response", "")} for p in probe_items]
    )
    verify_zero_benchmark_contamination(
        all_forbidden_records,
        {"math_heldout_1600": selected},
        ngram_size=13,
        raise_on_leak=True,
    )

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    q_file = out_p / "math_heldout_1600_questions.jsonl"
    a_file = out_p / "math_heldout_1600_answers.jsonl"
    m_file = out_p / "math_heldout_1600_manifest.json"

    q_records = [
        {"id": r["id"], "unique_id": r["unique_id"], "subject": r["subject"], "level": r["level"], "question": r["question"]}
        for r in selected
    ]
    a_records = [{"id": r["id"], "answer": r["answer"], "normalized_answer": normalize_math_answer(r["answer"])} for r in selected]
    if [q["id"] for q in q_records] != [a["id"] for a in a_records]:
        raise RuntimeError("Question/answer ID alignment mismatch in MATH-Heldout-1600.")

    q_file.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in q_records) + "\n", encoding="utf-8")
    a_file.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in a_records) + "\n", encoding="utf-8")

    q_sha = hashlib.sha256(q_file.read_bytes()).hexdigest()
    a_sha = hashlib.sha256(a_file.read_bytes()).hexdigest()
    stratum_counts = {f"{st[0]}::{st[1]}": quotas[st] for st in strata if quotas[st] > 0}
    manifest = {
        "benchmark_name": "MATH-Heldout-1600",
        "source_dataset_id": source_dataset_id,
        "source_dataset_revision": source_dataset_revision,
        "target_count": target_count,
        "total_eligible_pool": total_eligible,
        "seed": seed,
        "questions_file": q_file.name,
        "answers_file": a_file.name,
        "questions_sha256": q_sha,
        "answers_sha256": a_sha,
        "selected_ids_sha256": _canonical_hash([q["id"] for q in q_records]),
        "audited_corpus_and_probe_sha256": corpus_digests or {},
        "excluded_counts": excluded_counts,
        "stratum_counts": stratum_counts,
        "audited_training_rows_checked": len(audited_training_corpora),
        "probe_rows_checked": len(probe_items),
        "fewshot_demos_checked": len(demo_items),
        "pretraining_disclosure": (
            "Zero detected overlap with audited fine-tuning corpora, few-shot demonstrations, or probes "
            "(exact normalized match, 13-gram, and stripped-LaTeX 8-gram; multi-box ambiguous solutions excluded). "
            "Public MATH test items overlap the widely distributed PRM800K split, so base pretraining exposure cannot be excluded."
        ),
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    manifest["manifest_body_sha256"] = _canonical_hash(manifest)
    m_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ==============================================================================
# 3. Declarative 26-Run Full 625-Step Registry & Same-Seed Unconfounded Schedule
# ==============================================================================


def build_step2_specs(
    *,
    max_steps: Optional[int] = STEP2_TARGET_STEPS,
    include_olmo2: bool = True,
    teacher_qwen3: str = "Qwen/Qwen3-8B",
    student_qwen3: str = "Qwen/Qwen3-1.7B-Base",
    teacher_olmo2: str = "allenai/OLMo-2-1124-7B-Instruct",
    student_olmo2: str = "allenai/OLMo-2-0425-1B",
) -> List[ExperimentSpec]:
    """
    Build the exact 26-run Step-2 paired specification list (`max_steps=625` locked before `spec_hash`!).
    """
    lr_s = _lr_tag(STEP2_LEARNING_RATE)
    specs: List[ExperimentSpec] = []
    seen_ids: Set[str] = set()
    seen_keys: Dict[Tuple[object, ...], str] = {}

    def _add(sp: ExperimentSpec) -> None:
        sp.spec_hash = compute_spec_hash(sp)
        key = _canonical_dedup_key(sp)
        if sp.run_id in seen_ids:
            raise ValueError(f"Duplicate Step-2 run_id: {sp.run_id}")
        if key in seen_keys:
            raise ValueError(f"Canonical spec collision between {sp.run_id} and {seen_keys[key]}")
        seen_ids.add(sp.run_id)
        seen_keys[key] = sp.run_id
        specs.append(sp)

    def _make(
        *,
        run_id: str,
        batch_group: str,
        dataset_tag: str,
        probe_tag: str,
        teacher: str,
        student: str,
        objective: Literal["ce", "skl"],
        kd_ratio: float,
        prefix_align: bool,
        eos_mode: Literal["standard", "ce_only"],
        seed: int,
        notes: str,
    ) -> ExperimentSpec:
        return ExperimentSpec(
            run_id=run_id,
            tier="tier1",
            stage="stage2_step2_supervision",
            batch_group=batch_group,
            dataset_tag=dataset_tag,
            probe_tag=probe_tag,
            teacher_model=teacher,
            student_model=student,
            parameterization="lora",
            scaling_rule="alpha_2r",
            lora_rank=STEP2_LORA_RANK,
            ref_rank=64,
            ref_scaling=2.0,
            learning_rate=STEP2_LEARNING_RATE,
            objective=objective,
            kd_ratio=kd_ratio,
            skew_beta=0.1,
            cutoff_len=4096,
            seed=seed,
            max_steps=max_steps,
            num_epochs=1.0,
            eos_kd_mode=eos_mode,
            teacher_chat_prefix_align=prefix_align,
            remap_teacher_eos=True,
            retain_adapter=True,
            retain_lora_adapter=True,
            disallow_oom_mb_backoff=True,
            include_zebralogic=False,
            notes=notes,
        )

    for sd in STEP2_CORE_SEEDS:
        _add(
            _make(
                run_id=f"p2_qwen3_1p7b_armR_source_sft_r8_lr{lr_s}_s{sd}",
                batch_group="STEP2_QWEN_CORE",
                dataset_tag="qwen3_step2_source_r",
                probe_tag="qwen3_probe",
                teacher=teacher_qwen3,
                student=student_qwen3,
                objective="ce",
                kd_ratio=0.0,
                prefix_align=False,
                eos_mode="standard",
                seed=sd,
                notes="Step-2 Arm R: Source-response ground-truth SFT (625 steps, 10k valid pairs)",
            )
        )
        _add(
            _make(
                run_id=f"p2_qwen3_1p7b_armN_nonmath_seqkd_r8_lr{lr_s}_s{sd}",
                batch_group="STEP2_QWEN_CORE",
                dataset_tag="qwen3_step2_nonmath_n",
                probe_tag="qwen3_probe",
                teacher=teacher_qwen3,
                student=student_qwen3,
                objective="ce",
                kd_ratio=0.0,
                prefix_align=False,
                eos_mode="standard",
                seed=sd,
                notes="Step-2 Arm N: Non-math teacher-text SeqKD (screened for hidden math, token-matched <=2%)",
            )
        )
        _add(
            _make(
                run_id=f"p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr{lr_s}_s{sd}",
                batch_group="STEP2_QWEN_CORE",
                dataset_tag="qwen3_step2_teacher_t",
                probe_tag="qwen3_probe",
                teacher=teacher_qwen3,
                student=student_qwen3,
                objective="ce",
                kd_ratio=0.0,
                prefix_align=False,
                eos_mode="standard",
                seed=sd,
                notes="Step-2 Arm T: Full teacher-text SeqKD (hard CE on 8B trajectories)",
            )
        )
        _add(
            _make(
                run_id=f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr{lr_s}_s{sd}",
                batch_group="STEP2_QWEN_CORE",
                dataset_tag="qwen3_step2_teacher_t",
                probe_tag="qwen3_probe",
                teacher=teacher_qwen3,
                student=student_qwen3,
                objective="skl",
                kd_ratio=0.5,
                prefix_align=False,
                eos_mode="standard",
                seed=sd,
                notes="Step-2 Arm K_bare: Out-of-contract bare-prompt teacher SKL + standard EOS",
            )
        )
        _add(
            _make(
                run_id=f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr{lr_s}_s{sd}",
                batch_group="STEP2_QWEN_CORE",
                dataset_tag="qwen3_step2_teacher_t",
                probe_tag="qwen3_probe",
                teacher=teacher_qwen3,
                student=student_qwen3,
                objective="skl",
                kd_ratio=0.5,
                prefix_align=True,
                eos_mode="ce_only",
                seed=sd,
                notes="Step-2 Arm K_chat: In-contract chat-conditioned teacher SKL (PA-KD) + ce_only EOS",
            )
        )

    for sd in STEP2_FACTORIAL_SEEDS:
        _add(
            _make(
                run_id=f"p2_qwen3_1p7b_armP_prefixonly_align1_std_r8_lr{lr_s}_s{sd}",
                batch_group="STEP2_QWEN_FACTORIAL",
                dataset_tag="qwen3_step2_teacher_t",
                probe_tag="qwen3_probe",
                teacher=teacher_qwen3,
                student=student_qwen3,
                objective="skl",
                kd_ratio=0.5,
                prefix_align=True,
                eos_mode="standard",
                seed=sd,
                notes="Step-2 Factorial Arm P: Chat-conditioned teacher prefix + standard EOS soft loss",
            )
        )
        _add(
            _make(
                run_id=f"p2_qwen3_1p7b_armE_eosonly_align0_ceonly_r8_lr{lr_s}_s{sd}",
                batch_group="STEP2_QWEN_FACTORIAL",
                dataset_tag="qwen3_step2_teacher_t",
                probe_tag="qwen3_probe",
                teacher=teacher_qwen3,
                student=student_qwen3,
                objective="skl",
                kd_ratio=0.5,
                prefix_align=False,
                eos_mode="ce_only",
                seed=sd,
                notes="Step-2 Factorial Arm E: Bare teacher prefix + ce_only EOS mask",
            )
        )

    if include_olmo2:
        _add(
            _make(
                run_id=f"p2_olmo2_1b_armR_source_sft_r8_lr{lr_s}_s{STEP2_OLMO_PAIRED_SEEDS[0]}",
                batch_group="STEP2_OLMO2_REPL",
                dataset_tag="olmo2_step2_source_r",
                probe_tag="olmo2_probe",
                teacher=teacher_olmo2,
                student=student_olmo2,
                objective="ce",
                kd_ratio=0.0,
                prefix_align=False,
                eos_mode="standard",
                seed=STEP2_OLMO_PAIRED_SEEDS[0],
                notes="Step-2 OLMo-2 Arm R: Source-response ground-truth SFT baseline",
            )
        )
        for sd in STEP2_OLMO_PAIRED_SEEDS:
            _add(
                _make(
                    run_id=f"p2_olmo2_1b_armT_teacher_seqkd_r8_lr{lr_s}_s{sd}",
                    batch_group="STEP2_OLMO2_REPL",
                    dataset_tag="olmo2_step2_teacher_t",
                    probe_tag="olmo2_probe",
                    teacher=teacher_olmo2,
                    student=student_olmo2,
                    objective="ce",
                    kd_ratio=0.0,
                    prefix_align=False,
                    eos_mode="standard",
                    seed=sd,
                    notes="Step-2 OLMo-2 Arm T: Teacher-text SeqKD (shared EOS 100257)",
                )
            )
            _add(
                _make(
                    run_id=f"p2_olmo2_1b_armKbare_skl_align0_std_r8_lr{lr_s}_s{sd}",
                    batch_group="STEP2_OLMO2_REPL",
                    dataset_tag="olmo2_step2_teacher_t",
                    probe_tag="olmo2_probe",
                    teacher=teacher_olmo2,
                    student=student_olmo2,
                    objective="skl",
                    kd_ratio=0.5,
                    prefix_align=False,
                    eos_mode="standard",
                    seed=sd,
                    notes="Step-2 OLMo-2 Arm K_bare: Bare teacher SKL (shared EOS 100257)",
                )
            )
            _add(
                _make(
                    run_id=f"p2_olmo2_1b_armKchat_pakd_align1_ceonly_r8_lr{lr_s}_s{sd}",
                    batch_group="STEP2_OLMO2_REPL",
                    dataset_tag="olmo2_step2_teacher_t",
                    probe_tag="olmo2_probe",
                    teacher=teacher_olmo2,
                    student=student_olmo2,
                    objective="skl",
                    kd_ratio=0.5,
                    prefix_align=True,
                    eos_mode="ce_only",
                    seed=sd,
                    notes="Step-2 OLMo-2 Arm K_chat: Chat-conditioned teacher PA-KD (shared EOS 100257)",
                )
            )

    return specs


def build_step2_extension_31004_specs(
    *,
    max_steps: int = STEP2_TARGET_STEPS,
    teacher_qwen3: str = "Qwen/Qwen3-8B",
    student_qwen3: str = "Qwen/Qwen3-1.7B-Base",
) -> List[ExperimentSpec]:
    """
    Build the pre-registered one-time full-block `seed=31004` extension (`5` Qwen core arms: `R, N, T, K_bare, K_chat`)
    permitted ONLY when the 3-seed (`31001..31003`) outcome tree returns `Outcome_Undecided...` (`Addendum 3 §2.3`).
    """
    lr_s = _lr_tag(STEP2_LEARNING_RATE)
    sd = STEP2_EXTENSION_SEED
    ext_specs: List[ExperimentSpec] = []
    for rid, dtag, obj, kdr, align, emode, note in (
        (f"p2_qwen3_1p7b_armR_source_sft_r8_lr{lr_s}_s{sd}", "qwen3_step2_source_r", "ce", 0.0, False, "standard", "One-time s31004 extension Arm R"),
        (f"p2_qwen3_1p7b_armN_nonmath_seqkd_r8_lr{lr_s}_s{sd}", "qwen3_step2_nonmath_n", "ce", 0.0, False, "standard", "One-time s31004 extension Arm N"),
        (f"p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr{lr_s}_s{sd}", "qwen3_step2_teacher_t", "ce", 0.0, False, "standard", "One-time s31004 extension Arm T"),
        (f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr{lr_s}_s{sd}", "qwen3_step2_teacher_t", "skl", 0.5, False, "standard", "One-time s31004 extension Arm K_bare"),
        (f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr{lr_s}_s{sd}", "qwen3_step2_teacher_t", "skl", 0.5, True, "ce_only", "One-time s31004 extension Arm K_chat"),
    ):
        sp = ExperimentSpec(
            run_id=rid,
            tier="tier1",
            stage="stage2_step2_supervision",
            batch_group="STEP2_QWEN_EXT31004",
            dataset_tag=dtag,
            probe_tag="qwen3_probe",
            teacher_model=teacher_qwen3,
            student_model=student_qwen3,
            parameterization="lora",
            scaling_rule="alpha_2r",
            lora_rank=STEP2_LORA_RANK,
            ref_rank=64,
            ref_scaling=2.0,
            learning_rate=STEP2_LEARNING_RATE,
            objective=obj,  # type: ignore[arg-type]
            kd_ratio=kdr,
            skew_beta=0.1,
            cutoff_len=4096,
            seed=sd,
            max_steps=max_steps,
            num_epochs=1.0,
            eos_kd_mode=emode,  # type: ignore[arg-type]
            teacher_chat_prefix_align=align,
            remap_teacher_eos=True,
            retain_adapter=True,
            retain_lora_adapter=True,
            disallow_oom_mb_backoff=True,
            include_zebralogic=False,
            notes=note,
        )
        sp.spec_hash = compute_spec_hash(sp)
        ext_specs.append(sp)
    return ext_specs


def build_dual_stream_gpu_schedule(
    specs: Optional[Sequence[ExperimentSpec]] = None,
    *,
    num_cards: int = 3,
) -> Dict[int, Dict[str, List[str]]]:
    """
    Unconfounded seed-blocked GPU schedule (`P0-13` fix):
      - All paired arms sharing a seed (`R, N, T, K_bare, K_chat, P, E` and matched `OLMo-2` arms)
        are co-located on the **EXACT SAME physical card** (`31001 -> Card 0`, `31002 -> Card 1`,
        `31003 -> Card 2` when `num_cards == 3`), eliminating any cross-GPU confounding on `T-R`,
        `T-N`, `K_chat-K_bare`, `P/E` factorial, or same-seed `$W_\\lambda$` `KL`-matching!
      - To balance load when `num_cards == 3` (since `31003` has no `P/E` factorial), `OLMo-2` seed
        `31002` (`3` runs: `T, K_bare, K_chat`) is placed as a self-contained same-seed block on Card 2,
        giving `Card 0 = 11 runs`, `Card 1 = 7 runs`, `Card 2 = 8 runs` — with **100% of within-seed
        paired contrasts (`Qwen` AND `OLMo-2`) co-located on the same physical card**!
    """
    if num_cards <= 0:
        raise ValueError("num_cards must be >= 1")
    all_specs = list(specs) if specs is not None else build_step2_specs()
    plan: Dict[int, Dict[str, List[str]]] = {
        c: {"primary_kd_stream": [], "companion_ce_stream": []} for c in range(num_cards)
    }

    seed_order = sorted({int(s.seed) for s in all_specs})
    seed_to_idx = {sd: idx for idx, sd in enumerate(seed_order)}

    for sp in all_specs:
        is_olmo = sp.batch_group == "STEP2_OLMO2_REPL"
        if num_cards == 3 and is_olmo and int(sp.seed) == 31002:
            # Keep all OLMo-2 s31002 arms together on Card 2 to balance Card 1's Qwen factorial load!
            card = 2
        else:
            card = seed_to_idx[int(sp.seed)] % num_cards
        stream = "companion_ce_stream" if sp.objective == "ce" else "primary_kd_stream"
        plan[card][stream].append(sp.run_id)
    return plan


def verify_teacher_student_subword_parity(
    student_tokenizer: Any,
    teacher_tokenizer: Any,
    sample_responses: Sequence[str],
    *,
    expected_shared_eos_id: Optional[int] = None,
    require_chat_template_eos: bool = True,
) -> Dict[str, Any]:
    """
    Pre-flight check verifying teacher/student content subword identity across the corpus and
    enforcing optional shared EOS token ID (e.g., `100257` on `OLMo-2`).
    """
    s_eos = getattr(student_tokenizer, "eos_token_id", None)
    t_eos = getattr(teacher_tokenizer, "eos_token_id", None)
    mismatches = 0
    checked = 0
    for txt in sample_responses:
        if not str(txt).strip():
            continue
        checked += 1
        s_ids = list(student_tokenizer.encode(str(txt), add_special_tokens=False))
        t_ids = list(teacher_tokenizer.encode(str(txt), add_special_tokens=False))
        if s_eos is not None and s_ids and s_ids[-1] == s_eos:
            s_ids = s_ids[:-1]
        if t_eos is not None and t_ids and t_ids[-1] == t_eos:
            t_ids = t_ids[:-1]
        if s_ids != t_ids:
            mismatches += 1
    if checked == 0:
        raise ValueError("sample_responses must contain at least one non-empty string.")
    chat_template_appends_eos: Optional[bool] = None
    if hasattr(teacher_tokenizer, "apply_chat_template") and getattr(teacher_tokenizer, "chat_template", None):
        try:
            rendered = teacher_tokenizer.apply_chat_template(
                [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}],
                tokenize=True,
                add_generation_prompt=False,
            )
            raw_r = rendered
            if isinstance(raw_r, dict) or hasattr(raw_r, "keys"):
                raw_r = raw_r.get("input_ids", [])
            elif hasattr(raw_r, "input_ids"):
                raw_r = getattr(raw_r, "input_ids")
            if hasattr(raw_r, "tolist"):
                raw_r = raw_r.tolist()
            r_list = list(raw_r) if isinstance(raw_r, (list, tuple)) else []
            if len(r_list) == 1 and isinstance(r_list[0], (list, tuple)):
                r_list = list(r_list[0])
            if r_list and t_eos is not None:
                chat_template_appends_eos = (int(r_list[-1]) == int(t_eos))
        except Exception:
            chat_template_appends_eos = None
    if expected_shared_eos_id is not None:
        if not (s_eos == t_eos == int(expected_shared_eos_id)):
            raise RuntimeError(
                f"Shared EOS invariant failed: student={s_eos}, teacher={t_eos}, expected={expected_shared_eos_id}"
            )
        if require_chat_template_eos and chat_template_appends_eos is not True:
            raise RuntimeError(
                f"Teacher chat template verification failed (got {chat_template_appends_eos!r}) for expected EOS {expected_shared_eos_id}!"
            )
    return {
        "checked_responses": checked,
        "subword_mismatch_count": mismatches,
        "subword_parity_ok": mismatches == 0,
        "student_eos_token_id": s_eos,
        "teacher_eos_token_id": t_eos,
        "shared_eos_token_id": (s_eos is not None and s_eos == t_eos),
        "teacher_chat_template_appends_eos": chat_template_appends_eos,
    }


# ==============================================================================
# 4. Bracket-Safe `$W_\lambda$` `KL` Solver & Statistical Outcome Tree
# ==============================================================================


def exact_kl_relative_error_and_within_tol(
    achieved_kl: float,
    target_kl: float,
    *,
    tol_fraction: Fraction = Fraction(1, 20),
) -> Tuple[Fraction, float, bool]:
    """
    Single shared exact-rational KL relative-error calculator used by solver, `$W_\\lambda$` writer,
    and `$W_\\lambda$` validator so exact 5% boundaries (`0.190` vs `0.200`) never diverge (`Astra R10-3`).
    """
    if (
        isinstance(achieved_kl, bool)
        or isinstance(target_kl, bool)
        or not isinstance(achieved_kl, (int, float))
        or not isinstance(target_kl, (int, float))
        or not math.isfinite(float(achieved_kl))
        or not math.isfinite(float(target_kl))
        or float(achieved_kl) < 0.0
        or float(target_kl) <= 0.0
    ):
        raise ValueError(f"Invalid KL values for exact relative error: achieved={achieved_kl!r}, target={target_kl!r}")
    ach_r = Fraction(str(float(achieved_kl)))
    tgt_r = Fraction(str(float(target_kl)))
    rel_r = abs(ach_r - tgt_r) / tgt_r
    return rel_r, float(rel_r), (rel_r <= tol_fraction)


def solve_kl_matched_lambda(
    eval_kl_at_lambda: Callable[[float], float],
    target_kl: float,
    *,
    rel_tol: float = 0.05,
    max_iters: int = 16,
    upper_bound: float = 1.25,
) -> Dict[str, Any]:
    """
    Solve `KL(orig || W_0 + lambda * Delta_W_{K_chat}) == target_kl` within `±rel_tol` (`±5%`)
    strictly inside `[0.0, upper_bound]` with finite-value and bracketing verification.
    """
    if not math.isfinite(target_kl) or target_kl <= 0.0:
        raise ValueError(f"target_kl must be finite and positive, got {target_kl}")
    if not math.isfinite(upper_bound) or upper_bound <= 0.0:
        raise ValueError(f"upper_bound must be finite and positive, got {upper_bound}")
    if not math.isfinite(rel_tol) or rel_tol <= 0.0:
        raise ValueError(f"rel_tol must be finite and positive, got {rel_tol}")

    ub = float(upper_bound)
    tol_r = Fraction(str(float(rel_tol)))
    trace: List[Tuple[float, float]] = []

    def _eval(lam: float) -> float:
        clamped = min(max(float(lam), 0.0), ub)
        val = float(eval_kl_at_lambda(clamped))
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Non-finite or negative KL={val} returned at lambda={clamped}")
        trace.append((clamped, val))
        return val

    def _pack_result(lam_s: float, kl_s: float, bracketed_flag: bool) -> Dict[str, Any]:
        rel_r, rel_f, ok_tol = exact_kl_relative_error_and_within_tol(kl_s, target_kl, tol_fraction=tol_r)
        return {
            "lambda_star": lam_s,
            "achieved_calibration_kl": kl_s,
            "target_kl": float(target_kl),
            "rel_tol": float(rel_tol),
            "relative_error": rel_f,
            "bracketed": bool(bracketed_flag),
            "converged_within_tol": ok_tol,
            "converged_within_5pct": (rel_r <= Fraction(1, 20)),
            "iterations": len(trace),
            "search_trace": trace,
        }

    kl_0 = _eval(0.0)
    if exact_kl_relative_error_and_within_tol(kl_0, target_kl, tol_fraction=tol_r)[2]:
        return _pack_result(0.0, kl_0, True)
    init_hi = min(1.0, ub)
    kl_hi = _eval(init_hi)

    if exact_kl_relative_error_and_within_tol(kl_hi, target_kl, tol_fraction=tol_r)[2]:
        return _pack_result(init_hi, kl_hi, (kl_0 <= target_kl <= kl_hi))

    lo = 0.0
    kl_lo = kl_0
    hi = init_hi
    if kl_hi < target_kl and ub > init_hi:
        lo, kl_lo = init_hi, kl_hi
        hi = ub
        kl_hi = _eval(hi)
        if exact_kl_relative_error_and_within_tol(kl_hi, target_kl, tol_fraction=tol_r)[2]:
            return _pack_result(hi, kl_hi, ((min(kl_lo, kl_hi) - 1e-12) <= target_kl <= (max(kl_lo, kl_hi) + 1e-12)))

    bracketed = (min(kl_lo, kl_hi) - 1e-12) <= target_kl <= (max(kl_lo, kl_hi) + 1e-12)
    best_lam, best_kl = min(trace, key=lambda pair: exact_kl_relative_error_and_within_tol(pair[1], target_kl, tol_fraction=tol_r)[0])

    if not bracketed:
        return _pack_result(best_lam, best_kl, False)

    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        kl_mid = _eval(mid)
        if exact_kl_relative_error_and_within_tol(kl_mid, target_kl, tol_fraction=tol_r)[0] < exact_kl_relative_error_and_within_tol(best_kl, target_kl, tol_fraction=tol_r)[0]:
            best_lam, best_kl = mid, kl_mid
        if exact_kl_relative_error_and_within_tol(kl_mid, target_kl, tol_fraction=tol_r)[2]:
            return _pack_result(mid, kl_mid, True)
        if (kl_lo <= kl_hi and kl_mid < target_kl) or (kl_lo > kl_hi and kl_mid > target_kl):
            lo, kl_lo = mid, kl_mid
        else:
            hi, kl_hi = mid, kl_mid

    return _pack_result(best_lam, best_kl, True)


def compute_two_by_two_prefix_eos_factorial(
    k_bare_scores: Sequence[float],
    prefix_only_scores: Sequence[float],
    eos_only_scores: Sequence[float],
    k_chat_scores: Sequence[float],
) -> Dict[str, Any]:
    """
    Exact `2x2` mechanism decomposition `(Delta_prefix, Delta_EOS, Interaction)` across paired seeds,
    distinguishing all 4 pre-registered mechanistic regimes (`P1-6`):
      1. `predominantly_teacher_prefix_conditioning`
      2. `predominantly_terminal_eos_masking`
      3. `redundant_or_gate_either_fix_suffices` (`P ≈ E ≈ K_chat >> K_bare`, `I <= -0.40 * Total`)
      4. `synergistic_and_gate_both_fixes_required` (`P ≈ E ≈ K_bare << K_chat`, `I >= +0.40 * Total`)
      5. `additive_dual_contribution` (both `Delta_prefix` and `Delta_EOS` positive, small `|I|`).
    """
    n = len(k_bare_scores)
    if not (len(prefix_only_scores) == n and len(eos_only_scores) == n and len(k_chat_scores) == n) or n == 0:
        raise ValueError("All four 2x2 factorial score sequences must be non-empty and equal length.")

    # Exact rational arithmetic via `Fraction.limit_denominator` prevents IEEE-754 boundary drift
    # (e.g., `(100, 800, 800, 1100) / 1319` -> `inter / tot == -400 / 1000 == -0.40` exact, NOT `-0.39999999999999997`, `Astra Round-7 #6`!)
    kb_r = [Fraction(float(x)).limit_denominator(10_000_000) for x in k_bare_scores]
    p_r = [Fraction(float(x)).limit_denominator(10_000_000) for x in prefix_only_scores]
    e_r = [Fraction(float(x)).limit_denominator(10_000_000) for x in eos_only_scores]
    kc_r = [Fraction(float(x)).limit_denominator(10_000_000) for x in k_chat_scores]

    per_seed_prefix_r = [Fraction(1, 2) * ((p - kb) + (kc - e)) for kb, p, e, kc in zip(kb_r, p_r, e_r, kc_r)]
    per_seed_eos_r = [Fraction(1, 2) * ((e - kb) + (kc - p)) for kb, p, e, kc in zip(kb_r, p_r, e_r, kc_r)]
    per_seed_inter_r = [kc - p - e + kb for kb, p, e, kc in zip(kb_r, p_r, e_r, kc_r)]
    per_seed_total_r = [kc - kb for kb, kc in zip(kb_r, kc_r)]

    mean_kb_r = sum(kb_r, Fraction(0)) / n
    mean_p_r = sum(p_r, Fraction(0)) / n
    mean_e_r = sum(e_r, Fraction(0)) / n
    mean_kc_r = sum(kc_r, Fraction(0)) / n
    d_pref_r = sum(per_seed_prefix_r, Fraction(0)) / n
    d_eos_r = sum(per_seed_eos_r, Fraction(0)) / n
    inter_r = sum(per_seed_inter_r, Fraction(0)) / n
    tot_r = sum(per_seed_total_r, Fraction(0)) / n

    per_seed_prefix = [float(x) for x in per_seed_prefix_r]
    per_seed_eos = [float(x) for x in per_seed_eos_r]
    per_seed_inter = [float(x) for x in per_seed_inter_r]

    mean_kb = float(mean_kb_r)
    mean_p = float(mean_p_r)
    mean_e = float(mean_e_r)
    mean_kc = float(mean_kc_r)
    d_pref = float(d_pref_r)
    d_eos = float(d_eos_r)
    inter = float(inter_r)
    tot = float(tot_r)

    dominant = "mixed_or_interaction"
    if abs(tot_r) >= Fraction(1, 100):
        p_gain_frac_r = (mean_p_r - mean_kb_r) / tot_r
        e_gain_frac_r = (mean_e_r - mean_kb_r) / tot_r
        inter_frac_r = inter_r / tot_r
        if p_gain_frac_r >= Fraction(70, 100) and e_gain_frac_r >= Fraction(70, 100) and inter_frac_r <= Fraction(-40, 100):
            dominant = "redundant_or_gate_either_fix_suffices"
        elif p_gain_frac_r <= Fraction(35, 100) and e_gain_frac_r <= Fraction(35, 100) and inter_frac_r >= Fraction(40, 100):
            dominant = "synergistic_and_gate_both_fixes_required"
        elif abs(inter_r) <= Fraction(35, 100) * abs(tot_r):
            if (d_pref_r / tot_r) >= Fraction(70, 100) and all((x * tot_r) > 0 for x in per_seed_prefix_r):
                dominant = "predominantly_teacher_prefix_conditioning"
            elif (d_eos_r / tot_r) >= Fraction(70, 100) and all((x * tot_r) > 0 for x in per_seed_eos_r):
                dominant = "predominantly_terminal_eos_masking"
            elif (d_pref_r / tot_r) >= Fraction(25, 100) and (d_eos_r / tot_r) >= Fraction(25, 100):
                dominant = "additive_dual_contribution"

    return {
        "n_seeds": n,
        "mean_k_bare": mean_kb,
        "mean_prefix_only_P": mean_p,
        "mean_eos_only_E": mean_e,
        "mean_k_chat": mean_kc,
        "total_k_chat_minus_k_bare": tot,
        "delta_prefix": d_pref,
        "delta_eos": d_eos,
        "interaction_I": inter,
        "per_seed_delta_prefix": per_seed_prefix,
        "per_seed_delta_eos": per_seed_eos,
        "per_seed_interaction": per_seed_inter,
        "attribution": dominant,
    }


def hierarchical_seed_item_bootstrap_diff(
    per_seed_a: Sequence[Sequence[float]],
    per_seed_b: Sequence[Sequence[float]],
    *,
    num_resamples: int = 4000,
    seed: int = 42,
    alpha: float = 0.05,
    tost_margin: float = 0.02,
) -> Dict[str, Any]:
    """
    Two-level `(seed × item)` hierarchical paired bootstrap accounting jointly for training-seed variance
    and benchmark-item variance (`P1-5`), plus Two One-Sided Tests (`TOST`) `90%` CI equivalence check
    for `|diff| < tost_margin` (`±2.0 pp`).
    """
    s_cnt = len(per_seed_a)
    if s_cnt == 0 or len(per_seed_b) != s_cnt:
        raise ValueError("per_seed_a and per_seed_b must be non-empty and match in seed count.")
    n_items = len(per_seed_a[0])
    if n_items == 0 or any(len(x) != n_items for x in per_seed_a) or any(len(x) != n_items for x in per_seed_b):
        raise ValueError("All seed item vectors must be non-empty and match in item count.")

    ta = torch.tensor(per_seed_a, dtype=torch.float64)
    tb = torch.tensor(per_seed_b, dtype=torch.float64)
    diff_mat = ta - tb  # shape: [S, N]
    obs_diff = float(diff_mat.sum().item()) / float(s_cnt * n_items)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    seed_idx = torch.randint(0, s_cnt, (num_resamples, s_cnt), generator=gen)
    item_idx = torch.randint(0, n_items, (num_resamples, n_items), generator=gen)

    # Gather [B, S, N] paired differences via two-stage resampling (seeds with replacement, items with replacement)
    sampled_seeds = diff_mat[seed_idx]  # [B, S, N]
    b_arange = torch.arange(num_resamples).unsqueeze(1).unsqueeze(2)
    s_arange = torch.arange(s_cnt).unsqueeze(0).unsqueeze(2)
    i_idx_exp = item_idx.unsqueeze(1).expand(num_resamples, s_cnt, n_items)
    boot_means = sampled_seeds[b_arange, s_arange, i_idx_exp].mean(dim=(1, 2))  # [B]

    ci_low = float(torch.quantile(boot_means, alpha / 2.0).item())
    ci_high = float(torch.quantile(boot_means, 1.0 - alpha / 2.0).item())
    tost_90_low = float(torch.quantile(boot_means, 0.05).item())
    tost_90_high = float(torch.quantile(boot_means, 0.95).item())
    p_le = float((boot_means <= 0.0).to(torch.float64).mean().item())
    p_ge = float((boot_means >= 0.0).to(torch.float64).mean().item())
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    # TOST p-value against [-tost_margin, +tost_margin]
    p_tost_lower = float((boot_means <= -abs(tost_margin)).to(torch.float64).mean().item())
    p_tost_upper = float((boot_means >= abs(tost_margin)).to(torch.float64).mean().item())
    p_tost = max(p_tost_lower, p_tost_upper)

    return {
        "diff": obs_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_two,
        "tost_margin": abs(tost_margin),
        "tost_90ci_low": tost_90_low,
        "tost_90ci_high": tost_90_high,
        "tost_p_value": p_tost,
        "tost_equivalent_90ci": (tost_90_low > -abs(tost_margin)) and (tost_90_high < abs(tost_margin)),
    }


def holm_bonferroni_adjust(p_values: Dict[str, float]) -> Dict[str, float]:
    """Compute monotone Holm-Bonferroni adjusted p-values keyed by contrast name."""
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for rank_i, (name, p_raw) in enumerate(ordered):
        mult = m - rank_i
        p_adj = min(1.0, float(p_raw) * mult)
        running_max = max(running_max, p_adj)
        adjusted[name] = running_max
    return adjusted


def evaluate_step2_outcome_tree(
    *,
    heldout_math_T_per_seed: Sequence[Sequence[float]],
    heldout_math_R_per_seed: Sequence[Sequence[float]],
    heldout_math_N_per_seed: Sequence[Sequence[float]],
    gsm8k_self_term_Kchat_per_seed: Sequence[Sequence[float]],
    gsm8k_self_term_Kbare_per_seed: Sequence[Sequence[float]],
    max_interface_recovery_ratio: Optional[float],
    heldout_math_Kchat_per_seed: Optional[Sequence[Sequence[float]]] = None,
    gsm8k_self_term_T_per_seed: Optional[Sequence[Sequence[float]]] = None,
    seed_ids: Sequence[int] = STEP2_CORE_SEEDS,
    expected_math_count: Optional[int] = 1600,
    expected_gsm_count: Optional[int] = 1319,
    item_ids_math: Optional[Sequence[Any]] = None,
    item_ids_gsm: Optional[Sequence[Any]] = None,
    tost_equivalence_margin: float = 0.02,
    require_tost_for_outcome_ii: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate the pre-registered Holm-corrected co-primary endpoints across the 3 paired seeds
    (`31001, 31002, 31003`) — or 4 seeds `(31001..31004)` under the pre-registered one-time undecided extension —
    reporting two-level `(seed × item)` hierarchical bootstrap + TOST `90%` CI equivalence test (`±2.0 pp`)
    alongside pooled item-level bootstrap, enforcing `max_interface_recovery_ratio >= 0.50` in `Outcome II`,
    and reporting secondary contrasts (`T - N`, `K_chat - T`, `T - K_bare`).
    """
    valid_seed_tuples = (STEP2_CORE_SEEDS, STEP2_CORE_SEEDS + (31004,))
    if tuple(int(s) for s in seed_ids) not in valid_seed_tuples:
        raise ValueError(f"Confirmatory Step-2 outcome tree requires exact seeds {valid_seed_tuples}, got {tuple(seed_ids)}")
    n_seeds = len(seed_ids)
    if not (
        len(heldout_math_T_per_seed) == n_seeds
        and len(heldout_math_R_per_seed) == n_seeds
        and len(heldout_math_N_per_seed) == n_seeds
        and len(gsm8k_self_term_Kchat_per_seed) == n_seeds
        and len(gsm8k_self_term_Kbare_per_seed) == n_seeds
    ):
        raise ValueError(f"Expected {n_seeds} paired seed sequences for every primary Step-2 arm.")

    # Astra Round-7 #1 Fix: Canonicalize item ordering by `str(item_id)` BEFORE any finite bootstrap resampling
    # so identical scientific observations under any item-ID permutation produce bit-for-bit identical outcomes!
    def _canonicalize_by_item_ids(
        ids_opt: Optional[Sequence[Any]],
        matrices: Sequence[Optional[Sequence[Sequence[float]]]],
        label_dom: str,
    ) -> Tuple[Optional[List[str]], List[Optional[List[List[float]]]]]:
        if ids_opt is None:
            return None, [[list(map(float, row)) for row in mat] if mat is not None else None for mat in matrices]
        norm_ids: List[str] = []
        for raw_i in ids_opt:
            if raw_i is None or isinstance(raw_i, bool) or not str(raw_i).strip():
                raise ValueError(f"{label_dom}: invalid empty/null item ID {raw_i!r} in outcome tree!")
            norm_ids.append(str(raw_i).strip())
        if len(set(norm_ids)) != len(norm_ids):
            raise ValueError(f"{label_dom}: duplicate item IDs in outcome tree!")
        order = sorted(range(len(norm_ids)), key=lambda k: norm_ids[k])
        sorted_ids = [norm_ids[k] for k in order]
        reordered_mats: List[Optional[List[List[float]]]] = []
        for mat in matrices:
            if mat is None:
                reordered_mats.append(None)
                continue
            if any(len(row) != len(norm_ids) for row in mat):
                raise ValueError(f"{label_dom}: seed vector length mismatch against item_ids ({len(norm_ids)})!")
            reordered_mats.append([[float(row[k]) for k in order] for row in mat])
        return sorted_ids, reordered_mats

    item_ids_math, (
        heldout_math_T_per_seed,
        heldout_math_R_per_seed,
        heldout_math_N_per_seed,
        heldout_math_Kchat_per_seed,
    ) = _canonicalize_by_item_ids(  # type: ignore[assignment]
        item_ids_math,
        (heldout_math_T_per_seed, heldout_math_R_per_seed, heldout_math_N_per_seed, heldout_math_Kchat_per_seed),
        "math_heldout_1600",
    )
    item_ids_gsm, (
        gsm8k_self_term_Kchat_per_seed,
        gsm8k_self_term_Kbare_per_seed,
        gsm8k_self_term_T_per_seed,
    ) = _canonicalize_by_item_ids(  # type: ignore[assignment]
        item_ids_gsm,
        (gsm8k_self_term_Kchat_per_seed, gsm8k_self_term_Kbare_per_seed, gsm8k_self_term_T_per_seed),
        "gsm8k_1319",
    )

    def _seed_level_student_t_ci95(seed_diffs: Sequence[float]) -> Dict[str, Any]:
        """Exact two-sided 95% seed-level Student-t interval (`df = S - 1`, `Fable P1-13` co-reporting)."""
        m_s = len(seed_diffs)
        mean_d = sum(seed_diffs) / float(m_s)
        if m_s < 2:
            return {"df": 0, "se": None, "ci95_low": None, "ci95_high": None}
        var_s = sum((x - mean_d) ** 2 for x in seed_diffs) / float(m_s - 1)
        se_s = math.sqrt(var_s / float(m_s))
        t_crit_95 = {2: 12.7062047364, 3: 4.30265272991, 4: 3.18244630528, 5: 2.7764451052}.get(m_s, 2.57058183661)
        return {
            "df": m_s - 1,
            "se": se_s,
            "ci95_low": mean_d - t_crit_95 * se_s,
            "ci95_high": mean_d + t_crit_95 * se_s,
        }

    def _avg_across_seeds(per_seed: Sequence[Sequence[float]], exp_n: Optional[int]) -> List[float]:
        n_items = len(per_seed[0])
        if n_items == 0 or any(len(s) != n_items for s in per_seed):
            raise ValueError("Empty or mismatched item counts across seeds.")
        if exp_n is not None and n_items != int(exp_n):
            raise ValueError(f"Expected {exp_n} items, got {n_items}")
        return [sum(float(per_seed[s][i]) for s in range(len(per_seed))) / float(len(per_seed)) for i in range(n_items)]

    avg_t_math = _avg_across_seeds(heldout_math_T_per_seed, expected_math_count)
    avg_r_math = _avg_across_seeds(heldout_math_R_per_seed, expected_math_count)
    avg_n_math = _avg_across_seeds(heldout_math_N_per_seed, expected_math_count)
    avg_kc_gsm = _avg_across_seeds(gsm8k_self_term_Kchat_per_seed, expected_gsm_count)
    avg_kb_gsm = _avg_across_seeds(gsm8k_self_term_Kbare_per_seed, expected_gsm_count)

    tr_seed_diffs = [(sum(t) - sum(r)) / float(len(t)) for t, r in zip(heldout_math_T_per_seed, heldout_math_R_per_seed)]
    tn_seed_diffs = [(sum(t) - sum(n)) / float(len(t)) for t, n in zip(heldout_math_T_per_seed, heldout_math_N_per_seed)]
    stop_seed_diffs = [(sum(kc) - sum(kb)) / float(len(kc)) for kc, kb in zip(gsm8k_self_term_Kchat_per_seed, gsm8k_self_term_Kbare_per_seed)]

    boot_tr_pooled = paired_bootstrap_diff(avg_t_math, avg_r_math, ids_a=item_ids_math, ids_b=item_ids_math)
    boot_tn_pooled = paired_bootstrap_diff(avg_t_math, avg_n_math, ids_a=item_ids_math, ids_b=item_ids_math)
    boot_stop_pooled = paired_bootstrap_diff(avg_kc_gsm, avg_kb_gsm, ids_a=item_ids_gsm, ids_b=item_ids_gsm)

    hier_tr = hierarchical_seed_item_bootstrap_diff(
        heldout_math_T_per_seed, heldout_math_R_per_seed, tost_margin=tost_equivalence_margin
    )
    hier_tn = hierarchical_seed_item_bootstrap_diff(
        heldout_math_T_per_seed, heldout_math_N_per_seed, tost_margin=tost_equivalence_margin
    )
    hier_stop = hierarchical_seed_item_bootstrap_diff(
        gsm8k_self_term_Kchat_per_seed, gsm8k_self_term_Kbare_per_seed, tost_margin=tost_equivalence_margin
    )

    holm_primary = holm_bonferroni_adjust(
        {
            "co_primary_T_minus_R_math1600": hier_tr["p_value"],
            "co_primary_Kchat_minus_Kbare_selfterm_gsm8k": hier_stop["p_value"],
        }
    )

    secondary_p: Dict[str, float] = {"T_minus_N_math1600": hier_tn["p_value"]}
    secondary_out: Dict[str, Any] = {
        "T_minus_N_math1600": {
            **hier_tn,
            "pooled_item_bootstrap": boot_tn_pooled,
            "per_seed_diffs": tn_seed_diffs,
            "seed_level_t_ci95": _seed_level_student_t_ci95(tn_seed_diffs),
        }
    }

    if heldout_math_Kchat_per_seed is not None:
        avg_kc_math = _avg_across_seeds(heldout_math_Kchat_per_seed, expected_math_count)
        boot_kct_p = paired_bootstrap_diff(avg_kc_math, avg_t_math, ids_a=item_ids_math, ids_b=item_ids_math)
        hier_kct = hierarchical_seed_item_bootstrap_diff(
            heldout_math_Kchat_per_seed, heldout_math_T_per_seed, tost_margin=tost_equivalence_margin
        )
        secondary_p["Kchat_minus_T_math1600"] = hier_kct["p_value"]
        secondary_out["Kchat_minus_T_math1600"] = {**hier_kct, "pooled_item_bootstrap": boot_kct_p}

    if gsm8k_self_term_T_per_seed is not None:
        avg_t_gsm = _avg_across_seeds(gsm8k_self_term_T_per_seed, expected_gsm_count)
        boot_tkb_p = paired_bootstrap_diff(avg_t_gsm, avg_kb_gsm, ids_a=item_ids_gsm, ids_b=item_ids_gsm)
        hier_tkb = hierarchical_seed_item_bootstrap_diff(
            gsm8k_self_term_T_per_seed, gsm8k_self_term_Kbare_per_seed, tost_margin=tost_equivalence_margin
        )
        secondary_p["T_minus_Kbare_selfterm_gsm8k"] = hier_tkb["p_value"]
        secondary_out["T_minus_Kbare_selfterm_gsm8k"] = {**hier_tkb, "pooled_item_bootstrap": boot_tkb_p}

    holm_secondary = holm_bonferroni_adjust(secondary_p)
    for k, adj_p in holm_secondary.items():
        secondary_out[k]["holm_p_value"] = adj_p

    mean_tr = float(hier_tr["diff"])
    mean_stop = float(hier_stop["diff"])
    tr_all_pos = all(d > 0.0 for d in tr_seed_diffs)
    stop_all_pos = all(d > 0.0 for d in stop_seed_diffs)
    tr_equiv_ok = bool(hier_tr["tost_equivalent_90ci"]) if require_tost_for_outcome_ii else (abs(mean_tr) <= tost_equivalence_margin)

    if (
        mean_stop >= 0.30
        and stop_all_pos
        and mean_tr >= 0.03
        and tr_all_pos
        and float(hier_tr["ci_low"]) > 0.0
        and holm_primary["co_primary_T_minus_R_math1600"] < 0.05
        and holm_primary["co_primary_Kchat_minus_Kbare_selfterm_gsm8k"] < 0.05
    ):
        outcome = "Outcome_I_Both_Competence_And_Contract_Transfer"
    elif (
        mean_stop >= 0.30
        and stop_all_pos
        and abs(mean_tr) <= tost_equivalence_margin
        and tr_equiv_ok
        and max_interface_recovery_ratio is not None
        and float(max_interface_recovery_ratio) >= 0.50
    ):
        outcome = "Outcome_II_Primarily_Contract_And_Source_Data_Transfer"
    elif (
        mean_stop < 0.10
        and max_interface_recovery_ratio is not None
        and float(max_interface_recovery_ratio) < 0.25
    ):
        outcome = "Outcome_III_Falsified_Stopping_And_Recovery_Claims"
    else:
        outcome = "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping"

    return {
        "outcome": outcome,
        "seed_ids": [int(s) for s in seed_ids],
        "T_minus_R_math1600": {
            **hier_tr,
            "pooled_item_bootstrap": boot_tr_pooled,
            "per_seed_diffs": tr_seed_diffs,
            "seed_level_t_ci95": _seed_level_student_t_ci95(tr_seed_diffs),
            "holm_p_value": holm_primary["co_primary_T_minus_R_math1600"],
        },
        "Kchat_minus_Kbare_selfterm_gsm8k": {
            **hier_stop,
            "pooled_item_bootstrap": boot_stop_pooled,
            "per_seed_diffs": stop_seed_diffs,
            "seed_level_t_ci95": _seed_level_student_t_ci95(stop_seed_diffs),
            "holm_p_value": holm_primary["co_primary_Kchat_minus_Kbare_selfterm_gsm8k"],
        },
        "secondary_contrasts": secondary_out,
        "max_interface_recovery_ratio": (
            float(max_interface_recovery_ratio) if max_interface_recovery_ratio is not None else None
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Step-2 Paired Supervision-Source & Teacher-Conditioning Matrix")
    ap.add_argument("--print_specs", action="store_true")
    ap.add_argument("--num_cards", type=int, default=3)
    ap.add_argument("--max_steps", type=int, default=STEP2_TARGET_STEPS)
    args = ap.parse_args()

    verify_frozen_stage2_files_untouched()
    specs = build_step2_specs(max_steps=args.max_steps)
    sched = build_dual_stream_gpu_schedule(specs, num_cards=args.num_cards)
    if args.print_specs:
        print(
            json.dumps(
                {
                    "total_specs": len(specs),
                    "target_steps": args.max_steps,
                    "dual_stream_schedule": sched,
                    "specs": [asdict(s) for s in specs],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
