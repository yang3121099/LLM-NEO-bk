"""Cloud-only teacher trajectory generator, contamination guard, and deterministic benchmark suite."""

from __future__ import annotations

import argparse
import ast
import gc
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

import torch

from .eval_harness import (
    EVAL_HARNESS_VERSION,
    EvalConfig,
    compute_core6_eval_protocol_hash,
    compute_eval_protocol_hash,
    compute_model_dir_weights_sha256,
    compute_zebralogic_eval_hash,
    extract_boxed_answer,
    extract_gsm8k_answer,
    format_gsm8k_prompt,
    format_math_prompt,
    format_mcq_prompt,
    format_prompt_for_protocol,
    normalize_math_answer,
    normalize_numeric_str,
    run_vllm_eval,
    score_mcq_loglikelihood,
    score_mcq_loglikelihood_batch,
)
from .probes import HorizonHealthStats, compute_competing_risks_cif, compute_horizon_and_format_health
from .train_kd import tokenize_and_validate_sft_examples
from .zebralogic_csp import (
    ZEBRALOGIC_CSP_500_ASSET_PATH,
    ZEBRALOGIC_CSP_500_SHA256,
    compute_file_sha256,
)

DomainName = Literal["general", "math", "code"]
CodeEvalProtocol = Literal["P0_default", "P1_no_fence_stop", "P2_plain_unopened", "P3_chat_template"]


@dataclass(frozen=True)
class SeedDatasetSource:
    """Deterministic open-source HuggingFace seed dataset specification."""

    name: str
    hf_id: str
    domain: DomainName
    subset: Optional[str] = None
    split: str = "train"
    prompt_fields: Tuple[str, ...] = ("instruction", "question", "prompt", "problem", "input")


DEFAULT_SEED_SOURCES: Tuple[SeedDatasetSource, ...] = (
    # General instruction pools
    SeedDatasetSource("magpie_align", "Magpie-Align/Magpie-Pro-300K-Filtered", "general", split="train"),
    SeedDatasetSource("openhermes_2_5", "teknium/OpenHermes-2.5", "general", split="train"),
    SeedDatasetSource("slimorca", "Open-Orca/SlimOrca-Dedup", "general", split="train"),
    # Math pools (strictly train splits, further n-gram deduplicated against GSM8K-test & MATH-500)
    SeedDatasetSource("numinamath_cot", "AI-MO/NuminaMath-CoT", "math", split="train"),
    SeedDatasetSource("gsm8k_train", "openai/gsm8k", "math", subset="main", split="train"),
    SeedDatasetSource("math_train", "DigitalLearningGmbH/MATH-lighteval", "math", split="train"),
    # Code pools (strictly hash/signature deduplicated against HumanEval+ & MBPP+)
    SeedDatasetSource("magicoder_oss", "ise-uiuc/Magicoder-OSS-Instruct-75K", "code", split="train"),
    SeedDatasetSource("kodcode", "KodCode/KodCode-Light-RL-10K", "code", split="train"),
)

DEFAULT_DOMAIN_WEIGHTS: Dict[DomainName, float] = {
    "general": 0.40,
    "math": 0.35,
    "code": 0.25,
}

BENCHMARK_SPECS: Dict[str, Dict[str, Any]] = {
    "mmlu": {"hf_id": "cais/mmlu", "subset": "all", "split": "test", "kind": "mcq"},
    "arc_challenge": {"hf_id": "allenai/ai2_arc", "subset": "ARC-Challenge", "split": "test", "kind": "mcq"},
    "gsm8k": {"hf_id": "openai/gsm8k", "subset": "main", "split": "test", "kind": "math"},
    "math500": {"hf_id": "HuggingFaceH4/MATH-500", "subset": None, "split": "test", "kind": "math"},
    "humaneval_plus": {"hf_id": "evalplus/humanevalplus", "subset": None, "split": "test", "kind": "code"},
    "mbpp_plus": {"hf_id": "evalplus/mbppplus", "subset": None, "split": "test", "kind": "code"},
    "zebralogic": {"hf_id": "allenai/ZebraLogicBench", "subset": "grid_mode", "split": "test", "kind": "logic"},
}

_STOP_BOILERPLATE_FUNCS: Set[str] = {
    "main",
    "solve",
    "solution",
    "helper",
    "test",
    "check",
    "foo",
    "bar",
    "f",
    "g",
}


def _normalize_text_tokens(text: str) -> List[str]:
    """Normalize text into lowercase alphanumeric/underscore tokens for n-gram contamination checks."""
    cleaned = re.sub(r"[^a-z0-9_]+", " ", text.lower())
    return [tok for tok in cleaned.split() if tok]


def _extract_ngrams(tokens: Sequence[str], n: int) -> Set[Tuple[str, ...]]:
    if len(tokens) < n or n <= 0:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_python_def_names(text: str) -> Set[str]:
    return {m.lower() for m in re.findall(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", text)}


def _canonical_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass
class ContaminationReport:
    """Zero-leakage audit report across all held-out evaluation benchmarks."""

    ngram_size: int
    total_train_checked: int
    leaked_count: int
    by_benchmark: Dict[str, int] = field(default_factory=dict)
    leaked_examples: List[Dict[str, Any]] = field(default_factory=list)
    passed: bool = True


def _build_benchmark_index(
    benchmark_suites: Dict[str, Sequence[Dict[str, Any]]],
    ngram_size: int = 13,
) -> Tuple[Dict[Tuple[str, ...], List[Tuple[str, str]]], Dict[str, List[Tuple[str, str]]], Dict[str, List[Tuple[str, str]]]]:
    """Index benchmark n-grams, normalized short-text hashes, and function entry points."""
    ngram_index: Dict[Tuple[str, ...], List[Tuple[str, str]]] = {}
    short_hash_index: Dict[str, List[Tuple[str, str]]] = {}
    func_index: Dict[str, List[Tuple[str, str]]] = {}

    for bench_name, items in benchmark_suites.items():
        for idx, item in enumerate(items):
            item_id = str(item.get("id", f"{bench_name}_{idx}"))
            text_parts = [
                str(item.get("question", "")),
                str(item.get("prompt", "")),
                str(item.get("problem", "")),
                str(item.get("puzzle", "")),
            ]
            combined = " ".join(p for p in text_parts if p).strip()
            toks = _normalize_text_tokens(combined)
            if toks:
                if len(toks) >= ngram_size:
                    for ng in _extract_ngrams(toks, ngram_size):
                        ngram_index.setdefault(ng, []).append((bench_name, item_id))
                elif len(toks) >= 5:
                    short_hash_index.setdefault(" ".join(toks), []).append((bench_name, item_id))

            entry = str(item.get("entry_point", "")).strip().lower()
            if entry and entry not in _STOP_BOILERPLATE_FUNCS:
                func_index.setdefault(entry, []).append((bench_name, item_id))
            for fn in _extract_python_def_names(combined):
                if fn not in _STOP_BOILERPLATE_FUNCS:
                    func_index.setdefault(fn, []).append((bench_name, item_id))

    return ngram_index, short_hash_index, func_index


def verify_zero_benchmark_contamination(
    records: Sequence[Dict[str, Any]],
    benchmark_suites: Dict[str, Sequence[Dict[str, Any]]],
    *,
    ngram_size: int = 13,
    raise_on_leak: bool = True,
    max_recorded_leaks: int = 50,
    _precomputed_index: Optional[
        Tuple[
            Dict[Tuple[str, ...], List[Tuple[str, str]]],
            Dict[str, List[Tuple[str, str]]],
            Dict[str, List[Tuple[str, str]]],
        ]
    ] = None,
) -> ContaminationReport:
    """
    Verify zero n-gram (13-gram), normalized text hash, or function-signature leakage against benchmarks.

    Covers `MMLU`, `ARC-C`, `GSM8K-test`, `MATH-500`, `HumanEval+`, and `MBPP+`.
    """
    if _precomputed_index is not None:
        ngram_idx, short_idx, func_idx = _precomputed_index
    else:
        ngram_idx, short_idx, func_idx = _build_benchmark_index(benchmark_suites, ngram_size=ngram_size)
    by_bench: Dict[str, int] = {k: 0 for k in benchmark_suites}
    leaks: List[Dict[str, Any]] = []

    for row_i, row in enumerate(records):
        prompt = str(row.get("prompt", ""))
        response = str(row.get("response", ""))
        full_text = f"{prompt}\n{response}".strip()
        toks = _normalize_text_tokens(full_text)
        prompt_toks = _normalize_text_tokens(prompt)

        hit: Optional[Tuple[str, str, str]] = None
        if len(toks) >= ngram_size:
            for ng in _extract_ngrams(toks, ngram_size):
                if ng in ngram_idx:
                    bname, bid = ngram_idx[ng][0]
                    hit = (bname, bid, f"{ngram_size}-gram")
                    break

        if hit is None and len(prompt_toks) >= 5:
            p_norm = " ".join(prompt_toks)
            if p_norm in short_idx:
                bname, bid = short_idx[p_norm][0]
                hit = (bname, bid, "normalized_prompt")
            else:
                for p_str, targets in short_idx.items():
                    if p_str in p_norm:
                        bname, bid = targets[0]
                        hit = (bname, bid, "normalized_substring")
                        break

        if hit is None:
            for fn in _extract_python_def_names(full_text):
                if fn in func_idx:
                    bname, bid = func_idx[fn][0]
                    hit = (bname, bid, f"func_sig:{fn}")
                    break

        if hit is not None:
            bname, bid, reason = hit
            by_bench[bname] = by_bench.get(bname, 0) + 1
            if len(leaks) < max_recorded_leaks:
                leaks.append(
                    {
                        "row_index": row_i,
                        "row_id": row.get("id"),
                        "benchmark": bname,
                        "benchmark_id": bid,
                        "reason": reason,
                    }
                )

    leaked_total = sum(by_bench.values())
    report = ContaminationReport(
        ngram_size=ngram_size,
        total_train_checked=len(records),
        leaked_count=leaked_total,
        by_benchmark=by_bench,
        leaked_examples=leaks,
        passed=(leaked_total == 0),
    )
    if raise_on_leak and not report.passed:
        raise ValueError(
            f"Benchmark contamination detected ({leaked_total} leaks across {by_bench}): {leaks[:5]}"
        )
    return report


def deduplicate_against_benchmarks(
    records: Sequence[Dict[str, Any]],
    benchmark_suites: Dict[str, Sequence[Dict[str, Any]]],
    *,
    ngram_size: int = 13,
) -> Tuple[List[Dict[str, Any]], int]:
    """Filter out exact duplicates and any candidate colliding with benchmark n-grams or signatures."""
    clean: List[Dict[str, Any]] = []
    seen_prompt_hashes: Set[str] = set()
    removed = 0
    pre_idx = _build_benchmark_index(benchmark_suites, ngram_size=ngram_size)

    for row in records:
        p_norm = " ".join(_normalize_text_tokens(str(row.get("prompt", ""))))
        if not p_norm:
            removed += 1
            continue
        p_hash = hashlib.sha256(p_norm.encode("utf-8")).hexdigest()
        if p_hash in seen_prompt_hashes:
            removed += 1
            continue
        rep = verify_zero_benchmark_contamination(
            [row],
            benchmark_suites,
            ngram_size=ngram_size,
            raise_on_leak=False,
            _precomputed_index=pre_idx,
        )
        if not rep.passed:
            removed += 1
            continue
        seen_prompt_hashes.add(p_hash)
        clean.append(dict(row))

    return clean, removed


def _extract_prompt_from_hf_row(row: Dict[str, Any], source: SeedDatasetSource) -> Optional[str]:
    """Normalize heterogeneous HF dataset schemas into a single user prompt string."""
    if "conversations" in row and isinstance(row["conversations"], list):
        for turn in row["conversations"]:
            if isinstance(turn, dict) and turn.get("from") in ("human", "user"):
                val = str(turn.get("value", "")).strip()
                if val:
                    return val
    if "messages" in row and isinstance(row["messages"], list):
        for turn in row["messages"]:
            if isinstance(turn, dict) and turn.get("role") == "user":
                val = str(turn.get("content", "")).strip()
                if val:
                    return val
    for key in source.prompt_fields:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            inp = str(row.get("input", "")).strip()
            if key == "instruction" and inp:
                return f"{val.strip()}\n\n{inp}"
            return val.strip()
    return None


def _load_seed_pools_from_hf(
    sources: Sequence[SeedDatasetSource],
    *,
    per_source_cap: int = 12000,
    seed: int = 42,
) -> Dict[DomainName, List[Dict[str, Any]]]:
    """Cloud-only HF loader for open-source seed prompt pools."""
    from datasets import load_dataset  # type: ignore

    pools: Dict[DomainName, List[Dict[str, Any]]] = {"general": [], "math": [], "code": []}
    for src in sources:
        ds = load_dataset(src.hf_id, src.subset, split=src.split, streaming=True)
        taken = 0
        for idx, row in enumerate(ds):
            prompt = _extract_prompt_from_hf_row(row, src)
            if not prompt:
                continue
            pools[src.domain].append(
                {
                    "id": f"{src.name}_{idx}",
                    "domain": src.domain,
                    "source": src.name,
                    "prompt": prompt,
                }
            )
            taken += 1
            if taken >= per_source_cap:
                break

    rng = random.Random(seed)
    for dom in pools:
        rng.shuffle(pools[dom])
    return pools


def _zebralogic_difficulty_tier(size_str: str) -> Literal["easy", "medium", "hard"]:
    """Map ZebraLogic grid dimension like '2*3' or '5*4' to easy/medium/hard difficulty tier."""
    m = re.findall(r"\d+", str(size_str))
    cells = (int(m[0]) * int(m[1])) if len(m) >= 2 else (int(m[0]) if m else 12)
    if cells <= 9:
        return "easy"
    if cells <= 15:
        return "medium"
    return "hard"


_ZEBRALOGIC_TIER_ALIASES = {
    "small": "easy",
    "easy": "easy",
    "medium": "medium",
    "large": "hard",
    "hard": "hard",
}


def _validate_zebralogic_items(items: Sequence[Dict[str, Any]], *, require_500: bool = False) -> None:
    if require_500 and len(items) != 500:
        raise ValueError(f"ZebraLogic-CSP-500 must contain exactly 500 items, got {len(items)}")
    ids = [str(it.get("id", "")) for it in items]
    if any(not i for i in ids) or len(set(ids)) != len(items):
        raise ValueError("ZebraLogic items must have non-empty unique IDs.")
    bad_placeholders = {"", "___", "?", "null", "none"}
    for it in items:
        if not str(it.get("question", "")).strip():
            raise ValueError(f"ZebraLogic item {it.get('id')!r} lacks question text.")
        sol = it.get("solution")
        if not isinstance(sol, dict):
            raise ValueError(f"ZebraLogic item {it.get('id')!r} lacks dict solution.")
        hdr = sol.get("header")
        rows = sol.get("rows")
        if not isinstance(hdr, list) or not hdr or not isinstance(rows, list) or not rows:
            raise ValueError(f"ZebraLogic item {it.get('id')!r} lacks non-empty solution header/rows.")
        for row in rows:
            if not isinstance(row, list) or len(row) != len(hdr):
                raise ValueError(f"ZebraLogic item {it.get('id')!r} row column mismatch.")
            for cell in row:
                if str(cell).strip().lower() in bad_placeholders:
                    raise ValueError(f"ZebraLogic item {it.get('id')!r} contains masked/empty cell {cell!r}.")


def load_zebralogic_suite(
    limit: Optional[int] = 500,
    *,
    cache_jsonl: Optional[str | Path] = None,
    seed: int = 42,
    raw_rows: Optional[Sequence[Dict[str, Any]]] = None,
    verify_sha256: bool = True,
    allow_custom_zebralogic_sha: bool = False,
) -> List[Dict[str, Any]]:
    """
    Load the offline unique-solution-certified `ZebraLogic-CSP-500` benchmark (ZERO silent network fallback).
    Enforces SHA-256 against `ZEBRALOGIC_CSP_500_SHA256` on ALL file paths unless `allow_custom_zebralogic_sha=True`.
    """
    rows: List[Dict[str, Any]] = []
    if raw_rows is not None:
        rows = [dict(r) for r in raw_rows]
    else:
        src_path = Path(cache_jsonl) if cache_jsonl is not None else ZEBRALOGIC_CSP_500_ASSET_PATH
        if not src_path.is_file():
            raise FileNotFoundError(
                f"Offline labeled ZebraLogic-CSP-500 cache not found: {src_path}. "
                "Network fallback is disabled to prevent unlabelled benchmarks."
            )
        if verify_sha256 and not allow_custom_zebralogic_sha:
            actual_sha = compute_file_sha256(src_path)
            if actual_sha != ZEBRALOGIC_CSP_500_SHA256:
                raise ValueError(
                    f"ZebraLogic-CSP-500 SHA-256 mismatch at {src_path}: {actual_sha} != {ZEBRALOGIC_CSP_500_SHA256}"
                )
        with open(src_path, "r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip():
                    rows.append(json.loads(ln))
        if not allow_custom_zebralogic_sha and len(rows) != 500:
            raise ValueError(f"ZebraLogic-CSP-500 file {src_path} must contain exactly 500 items, got {len(rows)}")

    by_tier: Dict[str, List[Dict[str, Any]]] = {"easy": [], "medium": [], "hard": []}
    for idx, row in enumerate(rows):
        size_str = str(row.get("size", ""))
        raw_tier = str(row.get("difficulty_tier") or _zebralogic_difficulty_tier(size_str)).lower()
        tier = _ZEBRALOGIC_TIER_ALIASES.get(raw_tier, _zebralogic_difficulty_tier(size_str))
        puzzle_text = str(row.get("question") or row.get("puzzle") or "").strip()
        sol = row.get("solution")
        if isinstance(sol, str):
            try:
                sol = json.loads(sol)
            except Exception:
                pass
        by_tier[tier].append(
            {
                "id": str(row.get("id", f"zl_{idx}")),
                "question": puzzle_text,
                "size": size_str,
                "difficulty_tier": tier,
                "solution": sol if isinstance(sol, dict) else {},
            }
        )

    rng = random.Random(seed)
    for tier in ("easy", "medium", "hard"):
        rng.shuffle(by_tier[tier])

    total_avail = sum(len(v) for v in by_tier.values())
    if limit is None or limit <= 0 or total_avail <= limit:
        selected = by_tier["easy"] + by_tier["medium"] + by_tier["hard"]
    else:
        selected = []
        quotas: Dict[str, int] = {}
        for tier in ("easy", "medium", "hard"):
            quotas[tier] = min(len(by_tier[tier]), int(limit * len(by_tier[tier]) / max(total_avail, 1)))
        rem = limit - sum(quotas.values())
        for tier in ("easy", "medium", "hard"):
            if rem <= 0:
                break
            add = min(rem, len(by_tier[tier]) - quotas[tier])
            quotas[tier] += add
            rem -= add
        for tier in ("easy", "medium", "hard"):
            selected.extend(by_tier[tier][: quotas[tier]])

    _validate_zebralogic_items(
        selected,
        require_500=(raw_rows is None and (limit is None or limit >= 500)),
    )
    return selected


def format_zebralogic_prompt(
    question: str,
    *,
    header: Optional[Sequence[str]] = None,
    protocol: str = "plain_fewshot",
    tokenizer: Any = None,
    system_prompt: Optional[str] = None,
) -> str:
    """Format a ZebraLogic grid puzzle instructing exact JSON `{header, rows}` output."""
    hdr_hint = (
        f"Use exact column headers {list(header)}. "
        if header
        else 'Include keys "header" (list of strings) and "rows" (list of lists of strings). '
    )
    prompt = (
        f"{question.strip()}\n\n"
        f"Solve the logic puzzle carefully and output your final grid solution as a single JSON object "
        f'{hdr_hint}wrapped in ```json ... ```.'
    )
    if protocol == "chat_template":
        return format_prompt_for_protocol(prompt, protocol, tokenizer=tokenizer, system_prompt=system_prompt)  # type: ignore[arg-type]
    return f"{prompt}\n\nSolution:\n"


def _norm_cell(val: Any) -> str:
    return re.sub(r"\s+", " ", str(val).strip().lower())


def _parse_zebralogic_prediction(text: str) -> Optional[Dict[str, Any]]:
    """Extract `{header, rows}` from JSON block, raw JSON object, or Markdown table."""
    candidates: List[str] = []
    for blk in re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(blk.strip())
    # Also scan balanced {...} JSON objects in reverse order (prefer final answer)
    for m in re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, flags=re.DOTALL):
        candidates.append(m.group(0).strip())
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("rows"), list):
            return obj
        if isinstance(obj, dict) and isinstance(obj.get("solution"), dict) and isinstance(obj["solution"].get("rows"), list):
            return obj["solution"]

    # Markdown table fallback: | col1 | col2 | ...
    table_lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|") and "|" in ln.strip()[1:]]
    if len(table_lines) >= 2:
        parsed_rows: List[List[str]] = []
        for ln in table_lines:
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if all(re.fullmatch(r"[-:\s]+", c or "-") for c in cells):
                continue
            parsed_rows.append(cells)
        if len(parsed_rows) >= 2:
            return {"header": parsed_rows[0], "rows": parsed_rows[1:]}
    return None


def extract_and_score_zebralogic(
    completion: str,
    gold_solution: Dict[str, Any],
) -> Tuple[bool, bool, Dict[str, Any]]:
    """
    Score a ZebraLogic completion against `gold_solution = {'header': [...], 'rows': [[...], ...]}`.
    Strictly enforces matching column header names/uniqueness & row shape; excludes fixed column 0
    (`House`) from `cell_acc` so only solved attribute cells contribute.
    """
    gold_header = [_norm_cell(h) for h in gold_solution.get("header", [])]
    gold_rows_raw = gold_solution.get("rows", [])
    if not gold_rows_raw or not gold_header:
        return False, False, {"reason": "empty_gold_rows", "cell_correct": 0, "cell_total": 0, "cell_acc": 0.0}
    gold_rows = [[_norm_cell(c) for c in row] for row in gold_rows_raw]
    attr_start = 1 if gold_header[0] == "house" and len(gold_header) > 1 else 0
    total_attr_cells = sum(len(r) - attr_start for r in gold_rows)

    pred = _parse_zebralogic_prediction(completion)
    if pred is None:
        return False, False, {"reason": "parse_failed", "cell_correct": 0, "cell_total": total_attr_cells, "cell_acc": 0.0}

    pred_rows_raw = pred.get("rows", [])
    if not isinstance(pred_rows_raw, list) or len(pred_rows_raw) == 0 or len(pred_rows_raw) != len(gold_rows):
        return False, False, {
            "parse_success": True,
            "reason": "row_count_mismatch",
            "pred_rows": len(pred_rows_raw) if isinstance(pred_rows_raw, list) else -1,
            "cell_correct": 0,
            "cell_total": total_attr_cells,
            "cell_acc": 0.0,
        }

    pred_header = [_norm_cell(h) for h in pred.get("header", [])] if isinstance(pred.get("header"), list) else []
    if (
        not pred_header
        or len(pred_header) != len(gold_header)
        or len(set(pred_header)) != len(gold_header)
        or set(pred_header) != set(gold_header)
    ):
        return False, False, {
            "parse_success": True,
            "reason": "header_mismatch",
            "pred_header": pred_header,
            "cell_correct": 0,
            "cell_total": total_attr_cells,
            "cell_acc": 0.0,
        }
    col_perm = [pred_header.index(h) for h in gold_header]

    norm_pred_rows: List[List[str]] = []
    for prow in pred_rows_raw:
        if not isinstance(prow, list) or len(prow) != len(gold_header):
            return False, False, {
                "parse_success": True,
                "reason": "col_count_mismatch",
                "cell_correct": 0,
                "cell_total": total_attr_cells,
                "cell_acc": 0.0,
            }
        cells = [_norm_cell(c) for c in prow]
        cells = [cells[idx] for idx in col_perm]
        norm_pred_rows.append(cells)

    attr_hits = sum(
        1
        for gr, pr in zip(gold_rows, norm_pred_rows)
        for gc, pc in zip(gr[attr_start:], pr[attr_start:])
        if gc == pc
    )
    full_exact = all(gr == pr for gr, pr in zip(gold_rows, norm_pred_rows))
    return full_exact, True, {
        "reason": "exact_match" if full_exact else "cell_mismatch",
        "cell_correct": attr_hits,
        "cell_total": total_attr_cells,
        "cell_acc": attr_hits / float(max(total_attr_cells, 1)),
    }


def load_benchmark_suites_from_hf(
    names: Optional[Sequence[str]] = None,
    *,
    limit_per_benchmark: Optional[int] = None,
    include_zebralogic: bool = False,
    zebralogic_cache_jsonl: Optional[str | Path] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Cloud-only deterministic loader for MMLU, ARC-C, GSM8K, MATH-500, HumanEval+, MBPP+, and optional ZebraLogic."""
    from datasets import load_dataset  # type: ignore

    default_names = [k for k in BENCHMARK_SPECS.keys() if k != "zebralogic" or include_zebralogic]
    target_names = list(names) if names is not None else default_names
    suites: Dict[str, List[Dict[str, Any]]] = {}
    for name in target_names:
        if name not in BENCHMARK_SPECS:
            raise ValueError(f"Unknown benchmark {name!r}; expected one of {sorted(BENCHMARK_SPECS)}")
        if name == "zebralogic":
            suites["zebralogic"] = load_zebralogic_suite(
                limit=limit_per_benchmark or 500,
                cache_jsonl=zebralogic_cache_jsonl,
            )
            continue
        spec = BENCHMARK_SPECS[name]
        ds = load_dataset(spec["hf_id"], spec["subset"], split=spec["split"])
        items: List[Dict[str, Any]] = []
        for idx, row in enumerate(ds):
            if limit_per_benchmark is not None and idx >= limit_per_benchmark:
                break
            if name == "mmlu":
                choices = list(row["choices"])
                ans_idx = int(row["answer"])
                letters = ["A", "B", "C", "D"][: len(choices)]
                q_txt = row["question"].strip() + "\n" + "\n".join(f"{l}. {c}" for l, c in zip(letters, choices))
                items.append({"id": f"mmlu_{idx}", "question": q_txt, "choices": [f" {l}" for l in letters], "answer_idx": ans_idx})
            elif name == "arc_challenge":
                texts = list(row["choices"]["text"])
                labels = list(row["choices"]["label"])
                ans_key = str(row["answerKey"]).strip()
                ans_idx = labels.index(ans_key) if ans_key in labels else 0
                q_txt = row["question"].strip() + "\n" + "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
                items.append({"id": f"arc_{row.get('id', idx)}", "question": q_txt, "choices": [f" {l}" for l in labels], "answer_idx": ans_idx})
            elif name == "gsm8k":
                gold = extract_gsm8k_answer(str(row["answer"])) or str(row["answer"]).strip()
                items.append({"id": f"gsm8k_{idx}", "question": str(row["question"]).strip(), "answer": gold})
            elif name == "math500":
                items.append({"id": f"math500_{row.get('unique_id', idx)}", "question": str(row["problem"]).strip(), "answer": str(row["answer"]).strip()})
            elif name == "humaneval_plus":
                items.append(
                    {
                        "id": str(row.get("task_id", f"he_{idx}")),
                        "question": str(row["prompt"]),
                        "entry_point": str(row["entry_point"]),
                        "test_code": str(row["test"]),
                    }
                )
            elif name == "mbpp_plus":
                test_list = row.get("test_list") or []
                test_code = str(row.get("test") or "\n".join(test_list))
                items.append(
                    {
                        "id": f"mbpp_{row.get('task_id', idx)}",
                        "question": str(row["prompt"]),
                        "entry_point": str(row.get("entry_point", "")),
                        "test_code": test_code,
                    }
                )
        suites[name] = items
    return suites


def _format_non_thinking_prompt(prompt: str, tokenizer: Any) -> str:
    """Format user prompt with `enable_thinking=False` enforced for Qwen3 non-thinking mode."""
    if hasattr(tokenizer, "apply_chat_template"):
        msgs = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return prompt


def _strip_empty_think_prefix(text: str) -> str:
    return re.sub(r"^\s*<think>\s*</think>\s*", "", text)


def infer_tokenizer_family(model_or_tag: Optional[str]) -> str:
    """Infer coarse model/tokenizer family (`qwen3`, `olmo2`, `qwen35`, `llama3`, or generic) from name/tag."""
    low = (model_or_tag or "").lower()
    if "olmo" in low:
        return "olmo2"
    if "qwen3.5" in low or "qwen3_5" in low or "qwen35" in low:
        return "qwen35"
    if "qwen3" in low or "self_kd_orig_1p7b" in low or "qwen" in low:
        return "qwen3"
    if "llama" in low:
        return "llama3"
    return "generic"


def generate_teacher_trajectories_vllm(
    output_dir: str | Path,
    *,
    teacher_model: str = "Qwen/Qwen3-8B",
    dataset_tag: Optional[str] = None,
    probe_tag: Optional[str] = None,
    train_output_jsonl: Optional[str | Path] = None,
    probe_output_jsonl: Optional[str | Path] = None,
    total_samples: int = 10000,
    probe_samples: int = 64,
    cutoff_len: int = 4096,
    max_new_tokens: int = 3072,
    temperature: float = 0.2,
    top_p: float = 0.95,
    seed: int = 42,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.88,
    domain_weights: Optional[Dict[DomainName, float]] = None,
    seed_pools: Optional[Dict[DomainName, Sequence[Dict[str, Any]]]] = None,
    benchmark_suites: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None,
    llm_factory: Optional[Callable[..., Any]] = None,
    tokenizer_factory: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """
    Sample 10,000 deduplicated prompts across General/Math/Code, generate non-thinking Qwen3-8B
    trajectories via vLLM, enforce zero benchmark contamination, and write `.jsonl` + `dataset_integrity.json`.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    weights = dict(domain_weights or DEFAULT_DOMAIN_WEIGHTS)
    rng = random.Random(seed)

    if benchmark_suites is None:
        benchmark_suites = load_benchmark_suites_from_hf()
    if seed_pools is None:
        seed_pools = _load_seed_pools_from_hf(DEFAULT_SEED_SOURCES, seed=seed)

    # Deduplicate each domain pool against benchmarks BEFORE sampling
    clean_pools: Dict[DomainName, List[Dict[str, Any]]] = {}
    removed_by_domain: Dict[str, int] = {}
    for dom in ("general", "math", "code"):
        c_list, rem = deduplicate_against_benchmarks(seed_pools.get(dom, []), benchmark_suites, ngram_size=13)
        rng.shuffle(c_list)
        clean_pools[dom] = c_list
        removed_by_domain[dom] = rem

    total_needed = total_samples + probe_samples
    w_sum = sum(weights.values())
    quotas: Dict[DomainName, int] = {
        "general": int(round(total_needed * (weights["general"] / w_sum))),
        "math": int(round(total_needed * (weights["math"] / w_sum))),
        "code": 0,
    }
    quotas["code"] = total_needed - quotas["general"] - quotas["math"]

    sampled: List[Dict[str, Any]] = []
    for dom in ("general", "math", "code"):
        avail = clean_pools[dom]
        take = min(quotas[dom], len(avail))
        sampled.extend(avail[:take])
    # Top up from remaining clean items if any domain was short
    if len(sampled) < total_needed:
        used_ids = {r.get("id") for r in sampled}
        leftovers = [r for dom in ("general", "math", "code") for r in clean_pools[dom] if r.get("id") not in used_ids]
        sampled.extend(leftovers[: total_needed - len(sampled)])
    rng.shuffle(sampled)

    if tokenizer_factory is not None:
        tokenizer = tokenizer_factory(teacher_model)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(teacher_model)

    formatted_prompts = [_format_non_thinking_prompt(str(row["prompt"]), tokenizer) for row in sampled]
    if llm_factory is not None:
        llm, sampling_params = llm_factory(
            teacher_model,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    else:
        from vllm import LLM, SamplingParams  # type: ignore

        llm = LLM(
            model=teacher_model,
            dtype="bfloat16",
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=cutoff_len,
        )
        sampling_params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_new_tokens, seed=seed)

    outputs = llm.generate(formatted_prompts, sampling_params)
    if len(outputs) != len(sampled):
        raise RuntimeError(f"vLLM generation count mismatch: got {len(outputs)} != expected {len(sampled)}")
    all_records: List[Dict[str, Any]] = []
    natural_eos_hits = 0
    for row, out in zip(sampled, outputs):
        comp = out.outputs[0]
        resp_text = _strip_empty_think_prefix(comp.text).strip()
        is_nat_eos = (comp.finish_reason == "stop") and (getattr(comp, "stop_reason", None) is None)
        if is_nat_eos:
            natural_eos_hits += 1
        all_records.append(
            {
                "id": row.get("id"),
                "domain": row.get("domain"),
                "source": row.get("source"),
                "prompt": row["prompt"],
                "response": resp_text,
                "teacher_finish_reason": comp.finish_reason,
                "teacher_num_tokens": len(comp.token_ids),
            }
        )
    del llm, outputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    probe_records = all_records[: min(probe_samples, len(all_records))]
    train_records = all_records[len(probe_records) : len(probe_records) + total_samples]

    # Hard contamination check on generated corpus
    contam_report = verify_zero_benchmark_contamination(
        train_records + probe_records, benchmark_suites, ngram_size=13, raise_on_leak=True
    )
    _, tok_integrity = tokenize_and_validate_sft_examples(
        train_records, tokenizer, cutoff_len=cutoff_len, truncation_policy="drop"
    )

    train_jsonl_path = Path(train_output_jsonl) if train_output_jsonl else (out_path / "train_10k.jsonl")
    probe_jsonl_path = Path(probe_output_jsonl) if probe_output_jsonl else (out_path / "probe.jsonl")
    train_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    probe_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(train_jsonl_path, "w", encoding="utf-8") as fh:
        for r in train_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(probe_jsonl_path, "w", encoding="utf-8") as fh:
        for r in probe_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    dataset_sha256 = _canonical_hash(train_records)
    responses_sha256 = _canonical_hash([str(r.get("response", "")) for r in train_records])
    probe_dataset_sha256 = _canonical_hash(probe_records)
    probe_responses_sha256 = _canonical_hash([str(r.get("response", "")) for r in probe_records])
    tok_family = infer_tokenizer_family(teacher_model)
    eff_tag = dataset_tag or (
        "olmo2_7b_10k" if tok_family == "olmo2" else (
            "qwen35_9b_10k" if tok_family == "qwen35" else "qwen3_8b_10k"
        )
    )
    eff_probe_tag = probe_tag or (
        f"{tok_family}_probe" if tok_family in ("qwen3", "olmo2", "qwen35") else "default_probe"
    )
    train_meta = {
        "dataset_tag": eff_tag,
        "generator_model": teacher_model,
        "tokenizer_family": tok_family,
        "num_examples": len(train_records),
        "total_records": len(train_records),
        "prompt_ids_sha256": _canonical_hash([r.get("id") for r in train_records]),
        "responses_sha256": responses_sha256,
        "dataset_sha256": dataset_sha256,
    }
    probe_meta = {
        "probe_tag": eff_probe_tag,
        "dataset_tag": eff_tag,
        "generator_model": teacher_model,
        "tokenizer_family": tok_family,
        "num_examples": len(probe_records),
        "total_records": len(probe_records),
        "prompt_ids_sha256": _canonical_hash([r.get("id") for r in probe_records]),
        "responses_sha256": probe_responses_sha256,
        "dataset_sha256": probe_dataset_sha256,
    }
    Path(f"{train_jsonl_path}.meta.json").write_text(json.dumps(train_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(f"{probe_jsonl_path}.meta.json").write_text(json.dumps(probe_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    integrity_payload = {
        "dataset_tag": eff_tag,
        "probe_tag": eff_probe_tag,
        "tokenizer_family": tok_family,
        "teacher_model": teacher_model,
        "enable_thinking": False,
        "seed": seed,
        "cutoff_len": cutoff_len,
        "total_train_records": len(train_records),
        "total_probe_records": len(probe_records),
        "dataset_sha256": dataset_sha256,
        "responses_sha256": responses_sha256,
        "teacher_natural_eos_rate": natural_eos_hits / max(len(all_records), 1),
        "token_integrity": asdict(tok_integrity),
        "dedup_removed_by_domain": removed_by_domain,
        "contamination_report": asdict(contam_report),
        "train_jsonl": str(train_jsonl_path),
        "probe_jsonl": str(probe_jsonl_path),
    }
    integrity_path = out_path / "dataset_integrity.json"
    with open(integrity_path, "w", encoding="utf-8") as fh:
        json.dump(integrity_payload, fh, indent=2, ensure_ascii=False)
    return integrity_payload


def generate_self_kd_trajectories(
    source_train_jsonl: str | Path,
    output_jsonl: str | Path,
    *,
    student_model: str = "Qwen/Qwen3-1.7B-Base",
    dataset_tag: str = "self_kd_orig_1p7b_10k",
    expected_count: Optional[int] = None,
    cutoff_len: int = 4096,
    max_new_tokens: int = 3072,
    temperature: float = 0.2,
    top_p: float = 0.95,
    seed: int = 42,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.85,
    use_chat_template: bool = False,
    llm_factory: Optional[Callable[..., Any]] = None,
    tokenizer_factory: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """
    Generate true Self-KD trajectories from the student's OWN initial weights (`student_model`)
    paired 1-to-1 with the exact prompt IDs of `source_train_jsonl`, releasing all vLLM memory on return.
    """
    src_path = Path(source_train_jsonl)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source prompt JSONL not found for Self-KD: {src_path}")
    src_rows = [json.loads(ln) for ln in src_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not src_rows:
        raise ValueError(f"Source prompt JSONL is empty: {src_path}")
    if expected_count is not None and len(src_rows) != expected_count:
        raise ValueError(f"Source prompt JSONL count {len(src_rows)} != expected_count {expected_count}")
    src_ids = [r.get("id") for r in src_rows]
    if any(i is None or str(i) == "" for i in src_ids) or len(set(src_ids)) != len(src_ids):
        raise ValueError(f"Source prompt JSONL {src_path} contains missing or duplicate IDs.")

    if tokenizer_factory is not None:
        tokenizer = tokenizer_factory(student_model)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(student_model)

    prompts = [
        _format_non_thinking_prompt(str(r["prompt"]), tokenizer) if use_chat_template else str(r["prompt"])
        for r in src_rows
    ]
    if llm_factory is not None:
        llm, sampling_params = llm_factory(
            student_model,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    else:
        from vllm import LLM, SamplingParams  # type: ignore

        llm = LLM(
            model=student_model,
            dtype="bfloat16",
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=cutoff_len,
        )
        sampling_params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_new_tokens, seed=seed)

    outputs = llm.generate(prompts, sampling_params)
    if len(outputs) != len(src_rows):
        raise RuntimeError(f"Self-KD generation count mismatch: got {len(outputs)} != expected {len(src_rows)}")
    out_records: List[Dict[str, Any]] = []
    nat_eos = 0
    for row, out in zip(src_rows, outputs):
        comp = out.outputs[0]
        resp = _strip_empty_think_prefix(comp.text).strip()
        if comp.finish_reason == "stop" and getattr(comp, "stop_reason", None) is None:
            nat_eos += 1
        out_records.append(
            {
                "id": row.get("id"),
                "domain": row.get("domain"),
                "source": f"self_kd:{student_model}",
                "prompt": row["prompt"],
                "response": resp,
                "teacher_finish_reason": comp.finish_reason,
                "teacher_stop_reason": getattr(comp, "stop_reason", None),
                "teacher_num_tokens": len(comp.token_ids),
            }
        )
    del llm, outputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_f = Path(output_jsonl)
    out_f.parent.mkdir(parents=True, exist_ok=True)
    tmp_f = Path(f"{out_f}.tmp")
    tmp_f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_records) + "\n", encoding="utf-8")
    os.replace(str(tmp_f), str(out_f))

    prompt_ids_hash = _canonical_hash(src_ids)
    responses_hash = _canonical_hash([r["response"] for r in out_records])
    dataset_sha256 = _canonical_hash(out_records)
    manifest = {
        "dataset_tag": dataset_tag,
        "generator_model": student_model,
        "tokenizer_family": infer_tokenizer_family(student_model),
        "seed": seed,
        "source_train_jsonl": str(src_path),
        "output_jsonl": str(out_f),
        "num_examples": len(out_records),
        "total_records": len(out_records),
        "prompt_ids_sha256": prompt_ids_hash,
        "source_prompts_sha256": _canonical_hash([str(r.get("prompt", "")) for r in src_rows]),
        "source_responses_sha256": _canonical_hash([str(r.get("response", "")) for r in src_rows]),
        "responses_sha256": responses_hash,
        "dataset_sha256": dataset_sha256,
        "use_chat_template": use_chat_template,
        "native_eos_rate": nat_eos / max(len(out_records), 1),
    }
    Path(f"{out_f}.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(f"{out_f}.meta.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def validate_dataset_identity(
    dataset_jsonl: str | Path,
    probe_jsonl: Optional[str | Path] = None,
    *,
    expected_dataset_tag: str,
    expected_probe_tag: Optional[str] = None,
    expected_generator_model: Optional[str] = None,
    expected_tokenizer_family: Optional[str] = None,
    source_prompt_jsonl: Optional[str | Path] = None,
    expected_count: Optional[int] = None,
    require_probe: bool = False,
    allow_missing_meta_for_default: bool = False,
) -> Dict[str, Any]:
    """
    Strictly verify a trajectory JSONL & optional probe JSONL match expected `dataset_tag`,
    `probe_tag`, generator teacher model, tokenizer family, SHA-256 content hashes, unique prompt IDs,
    and line counts before launching GPU workers. Refuses missing or empty `.meta.json`!
    """
    ds_p = Path(dataset_jsonl)
    if not ds_p.is_file() or ds_p.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty dataset_jsonl for dataset_tag={expected_dataset_tag!r}: {ds_p}")
    rows = [json.loads(ln) for ln in ds_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        raise ValueError(f"Dataset {ds_p} contains 0 rows.")
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"Dataset {ds_p} row count {len(rows)} != expected {expected_count}.")
    row_ids = [r.get("id") for r in rows]
    non_empty_ids = [i for i in row_ids if i is not None and str(i) != ""]
    if len(set(non_empty_ids)) != len(non_empty_ids):
        raise ValueError(f"Dataset {ds_p} has duplicate row IDs.")
    if non_empty_ids and len(non_empty_ids) != len(rows):
        raise ValueError(f"Dataset {ds_p} has missing row IDs on {len(rows) - len(non_empty_ids)} rows.")

    actual_dataset_sha256 = _canonical_hash(rows)
    actual_responses_sha256 = _canonical_hash([str(r.get("response", "")) for r in rows])
    actual_prompts_sha256 = _canonical_hash([str(r.get("prompt", "")) for r in rows])
    eff_family = expected_tokenizer_family or infer_tokenizer_family(expected_generator_model or expected_dataset_tag)

    meta_p = Path(f"{ds_p}.meta.json")
    if not meta_p.is_file():
        if allow_missing_meta_for_default and expected_dataset_tag == "qwen3_8b_10k":
            meta: Optional[Dict[str, Any]] = None
        else:
            raise ValueError(
                f"Missing sidecar .meta.json for dataset_tag={expected_dataset_tag!r} at {ds_p}; "
                "refusing unverified trajectory file."
            )
    else:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or not meta:
            raise ValueError(f"Empty or invalid sidecar {meta_p.name} for dataset {ds_p}; refusing unverified file.")

    if meta is not None:
        if meta.get("dataset_tag") != expected_dataset_tag:
            raise ValueError(
                f"Dataset {ds_p} metadata dataset_tag={meta.get('dataset_tag')!r} != expected {expected_dataset_tag!r}"
            )
        if expected_generator_model and meta.get("generator_model") != expected_generator_model:
            raise ValueError(
                f"Dataset {ds_p} generator_model={meta.get('generator_model')!r} != expected {expected_generator_model!r}"
            )
        if eff_family != "generic" and meta.get("tokenizer_family") and meta.get("tokenizer_family") != eff_family:
            raise ValueError(
                f"Dataset {ds_p} tokenizer_family={meta.get('tokenizer_family')!r} != expected {eff_family!r}"
            )
        meta_count = meta.get("num_examples") if meta.get("num_examples") is not None else meta.get("total_records")
        if meta_count is None or int(meta_count) != len(rows):
            raise ValueError(
                f"Dataset {ds_p} row count {len(rows)} != metadata num_examples/total_records={meta_count!r}"
            )
        if not meta.get("dataset_sha256") or meta.get("dataset_sha256") != actual_dataset_sha256:
            raise ValueError(f"Dataset {ds_p} dataset_sha256 missing or mismatch vs {meta_p.name}")
        if not meta.get("responses_sha256") or meta.get("responses_sha256") != actual_responses_sha256:
            raise ValueError(f"Dataset {ds_p} responses_sha256 missing or mismatch vs {meta_p.name}")
        if meta.get("prompt_ids_sha256") and all(i is not None for i in row_ids):
            actual_p_hash = _canonical_hash(row_ids)
            if actual_p_hash != meta["prompt_ids_sha256"]:
                raise ValueError(f"Dataset {ds_p} prompt_ids_sha256 mismatch vs {meta_p.name}")

    if source_prompt_jsonl is not None:
        src_p = Path(source_prompt_jsonl)
        if not src_p.is_file():
            raise FileNotFoundError(f"Missing source_prompt_jsonl {src_p} for {expected_dataset_tag!r}")
        src_rows = [json.loads(ln) for ln in src_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(src_rows) != len(rows) or _canonical_hash([r.get("id") for r in src_rows]) != _canonical_hash(row_ids):
            raise ValueError(
                f"Dataset {ds_p} prompt IDs do not match source_prompt_jsonl {source_prompt_jsonl}"
            )
        src_prompts_sha = _canonical_hash([str(r.get("prompt", "")) for r in src_rows])
        if src_prompts_sha != actual_prompts_sha256:
            raise ValueError(
                f"Dataset {ds_p} prompt texts do not match source_prompt_jsonl {source_prompt_jsonl}"
            )
        has_src_resp = any(bool(str(r.get("response", "")).strip()) for r in src_rows)
        if has_src_resp:
            src_resp_sha = _canonical_hash([str(r.get("response", "")) for r in src_rows])
            if src_resp_sha == actual_responses_sha256:
                raise ValueError(
                    f"Dataset {ds_p} responses_sha256 matches teacher {source_prompt_jsonl}; refusing copied teacher responses for Self-KD."
                )

    probe_meta: Optional[Dict[str, Any]] = None
    if require_probe:
        if not probe_jsonl or not Path(probe_jsonl).is_file() or Path(probe_jsonl).stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty probe_jsonl for dataset_tag={expected_dataset_tag!r}: {probe_jsonl!r}")
        pr_p = Path(probe_jsonl)
        p_rows = [json.loads(ln) for ln in pr_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not p_rows:
            raise ValueError(f"Probe {pr_p} contains 0 rows.")
        p_meta_p = Path(f"{pr_p}.meta.json")
        if not p_meta_p.is_file():
            raise ValueError(f"Missing sidecar .meta.json for probe {pr_p}; refusing unverified probe file.")
        probe_meta = json.loads(p_meta_p.read_text(encoding="utf-8"))
        if not isinstance(probe_meta, dict) or not probe_meta:
            raise ValueError(f"Empty or invalid probe sidecar {p_meta_p.name} at {pr_p}.")
        if expected_probe_tag and probe_meta.get("probe_tag") != expected_probe_tag:
            raise ValueError(
                f"Probe {pr_p} probe_tag={probe_meta.get('probe_tag')!r} != expected {expected_probe_tag!r}"
            )
        if eff_family != "generic" and probe_meta.get("tokenizer_family") and probe_meta.get("tokenizer_family") != eff_family:
            raise ValueError(
                f"Probe {pr_p} tokenizer_family={probe_meta.get('tokenizer_family')!r} != expected {eff_family!r}"
            )
        p_count = probe_meta.get("num_examples") if probe_meta.get("num_examples") is not None else probe_meta.get("total_records")
        if p_count is None or int(p_count) != len(p_rows):
            raise ValueError(
                f"Probe {pr_p} row count {len(p_rows)} != metadata num_examples/total_records={p_count!r}"
            )
        if not probe_meta.get("dataset_sha256") or probe_meta.get("dataset_sha256") != _canonical_hash(p_rows):
            raise ValueError(f"Probe {pr_p} dataset_sha256 missing or mismatch vs {p_meta_p.name}")
        p_resp_sha = _canonical_hash([str(r.get("response", "")) for r in p_rows])
        if not probe_meta.get("responses_sha256") or probe_meta.get("responses_sha256") != p_resp_sha:
            raise ValueError(f"Probe {pr_p} responses_sha256 missing or mismatch vs {p_meta_p.name}")

    return {
        "valid": True,
        "dataset_tag": expected_dataset_tag,
        "probe_tag": expected_probe_tag,
        "rows": len(rows),
        "meta": meta,
        "probe_meta": probe_meta,
    }


def generate_trajectories_subprocess(
    mode: Literal["self_kd", "teacher"],
    *,
    model: str,
    output_path: str | Path,
    source_train_jsonl: Optional[str | Path] = None,
    dataset_tag: Optional[str] = None,
    probe_tag: Optional[str] = None,
    train_output_jsonl: Optional[str | Path] = None,
    probe_output_jsonl: Optional[str | Path] = None,
    expected_count: Optional[int] = None,
    seed: int = 42,
    total_samples: int = 10000,
    probe_samples: int = 64,
    tensor_parallel_size: int = 1,
) -> Dict[str, Any]:
    """
    Execute vLLM trajectory generation inside a fresh child Python process so 100% of CUDA/vLLM
    GPU memory is reclaimed by the OS immediately on exit before training workers start.
    """
    cmd = [
        sys.executable,
        "-m",
        "neo_modern.data_pipeline",
        "--mode",
        mode,
        "--model",
        model,
        "--output_path",
        str(output_path),
        "--seed",
        str(seed),
        "--total_samples",
        str(total_samples),
        "--probe_samples",
        str(probe_samples),
        "--tensor_parallel_size",
        str(tensor_parallel_size),
    ]
    if source_train_jsonl is not None:
        cmd.extend(["--source_train_jsonl", str(source_train_jsonl)])
    if dataset_tag is not None:
        cmd.extend(["--dataset_tag", dataset_tag])
    if probe_tag is not None:
        cmd.extend(["--probe_tag", probe_tag])
    if train_output_jsonl is not None:
        cmd.extend(["--train_out_jsonl", str(train_output_jsonl)])
    if probe_output_jsonl is not None:
        cmd.extend(["--probe_out_jsonl", str(probe_output_jsonl)])
    if expected_count is not None:
        cmd.extend(["--expected_count", str(expected_count)])
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    out_txt = (proc.stdout or "").strip()
    if out_txt:
        brace = out_txt.rfind("{")
        if brace != -1:
            try:
                return json.loads(out_txt[brace:])
            except Exception:
                pass
    return {"status": "completed", "mode": mode, "output_path": str(output_path)}


MBPP_FEWSHOT_PREFIX = (
    "Write a function to find the minimum of two numbers.\n"
    "Your code should satisfy the following assertion:\n"
    "assert min_two(3, 5) == 3\n"
    "```python\n"
    "def min_two(a, b):\n"
    "    return a if a < b else b\n"
    "```\n\n"
    "Write a function to check whether an integer is even.\n"
    "Your code should satisfy the following assertion:\n"
    "assert is_even(4) is True\n"
    "```python\n"
    "def is_even(n):\n"
    "    return n % 2 == 0\n"
    "```\n\n"
)


_NON_TARGET_FUNC_NAMES: Set[str] = {
    "np",
    "math",
    "len",
    "abs",
    "round",
    "set",
    "list",
    "tuple",
    "dict",
    "str",
    "int",
    "float",
    "bool",
    "sorted",
    "sum",
    "min",
    "max",
    "isinstance",
    "all",
    "any",
    "assertion",
    "is_floats",
    "check",
    "print",
    "range",
    "enumerate",
    "zip",
}


def _extract_first_inputs_arity(test_code: str) -> Optional[int]:
    """Safely inspect `inputs = [...]` in EvalPlus MBPP+ test_code to infer argument count."""
    m = re.search(r"^\s*inputs\s*=\s*(\[.*)", test_code, flags=re.MULTILINE | re.DOTALL)
    if not m:
        return None
    tail = m.group(1)
    # Find matching closing bracket of the outer inputs list
    depth = 0
    end_pos = -1
    in_str: Optional[str] = None
    escaped = False
    for idx, ch in enumerate(tail):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str is not None:
            escaped = True
            continue
        if ch in ("'", '"'):
            if in_str is None:
                in_str = ch
            elif in_str == ch:
                in_str = None
            continue
        if in_str is not None:
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end_pos = idx + 1
                break
    if end_pos == -1:
        return None
    try:
        parsed = ast.literal_eval(tail[:end_pos])
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], (list, tuple)):
            return len(parsed[0])
    except Exception:
        return None
    return None


def extract_mbpp_target_info(
    test_code: str,
    entry_point: str = "",
) -> Tuple[Optional[str], Optional[str], Optional[int]]:
    """
    Extract `(fn_name, top_level_assert_line, first_input_arity)` from EvalPlus or classic MBPP test_code,
    skipping indented helper functions like `def assertion(...)` / `assert np.allclose(...)`.
    """
    helper_defs = {
        m.lower()
        for m in re.findall(r"^def\s+([A-Za-z_]\w*)\s*\(", test_code, flags=re.MULTILINE)
    }
    excluded = _NON_TARGET_FUNC_NAMES | helper_defs

    # 1. Top-level (non-indented) assert lines only
    top_assert: Optional[str] = None
    for m in re.finditer(r"^assert\s+([^\n]+)", test_code, flags=re.MULTILINE):
        line = f"assert {m.group(1).strip()}"
        if not re.match(r"^assert\s+(?:assertion|is_floats)\s*\(", line):
            top_assert = line
            break

    # 2. Target function name resolution
    fn_name: Optional[str] = entry_point.strip() or None
    if fn_name is None:
        for pat in (
            r"\bassertion\s*\(\s*([A-Za-z_]\w*)\s*\(",
            r"\bresults\s*=\s*\[\s*([A-Za-z_]\w*)\s*\(",
            r"^assert\s+(?:not\s+)?([A-Za-z_]\w*)\s*\(",
        ):
            for cand in re.findall(pat, test_code, flags=re.MULTILINE):
                if cand.lower() not in excluded:
                    fn_name = cand
                    break
            if fn_name is not None:
                break

    if fn_name is None and top_assert is not None:
        for cand in re.findall(r"\b([A-Za-z_]\w*)\s*\(", top_assert):
            if cand.lower() not in excluded:
                fn_name = cand
                break

    arity = _extract_first_inputs_arity(test_code)
    return fn_name, top_assert, arity


def extract_first_assert(test_code: str, entry_point: str = "") -> Optional[str]:
    """Extract the first top-level `assert ...` line (skipping EvalPlus helpers) or synthesize signature hint."""
    fn_name, top_assert, _ = extract_mbpp_target_info(test_code, entry_point=entry_point)
    if top_assert:
        return top_assert
    if fn_name:
        return f"assert {fn_name}(...)  # define def {fn_name}(...):"
    return None


def format_mbpp_prompt(
    question: str,
    *,
    test_code: str = "",
    entry_point: str = "",
    protocol: str = "plain_fewshot",
    tokenizer: Any = None,
    system_prompt: Optional[str] = None,
    open_fence: bool = True,
) -> str:
    """Build MBPP+ prompt explicitly specifying the target function name/arity and top-level assertion."""
    base_q = question.strip()
    fn_name, top_assert, arity = extract_mbpp_target_info(test_code, entry_point=entry_point)
    if top_assert and "Your code should satisfy" not in base_q and top_assert not in base_q:
        base_q = f"{base_q}\nYour code should satisfy the following assertion:\n{top_assert}"
    if fn_name and f"def {fn_name}" not in base_q:
        sig_args = ", ".join(f"arg{i + 1}" for i in range(arity)) if arity is not None else "..."
        base_q = f"{base_q}\nYour Python code MUST define the function `def {fn_name}({sig_args}):` matching the task specification."
    if protocol == "plain_fewshot":
        suffix = "\n```python\n" if open_fence else "\n"
        return f"{MBPP_FEWSHOT_PREFIX}{base_q}{suffix}"
    return format_prompt_for_protocol(base_q, protocol, tokenizer=tokenizer, system_prompt=system_prompt)  # type: ignore[arg-type]


def _truncate_raw_body_tail(raw: str, *, starts_indented: bool) -> str:
    """Stop raw completion before trailing top-level tests/examples without altering leading indent."""
    lines = raw.splitlines()
    kept: List[str] = []
    top_stop_prefixes = ("def ", "class ", "if __name__", "assert ", "print(", "# Test", "# Example", "```")
    for idx, ln in enumerate(lines):
        if idx > 0 and ln.strip():
            is_top_level = not ln[0].isspace()
            if (starts_indented and is_top_level) or ln.lstrip().startswith(top_stop_prefixes):
                if ln.startswith(top_stop_prefixes) or (starts_indented and is_top_level):
                    break
        kept.append(ln)
    return "\n".join(kept).rstrip()


def _extract_ast_entry_point_code(code: str, entry_point: str) -> Optional[str]:
    """When `code` is parseable Python AST and defines `entry_point`, preserve imports/helpers + target fn."""
    if not entry_point:
        return None
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    lines = code.splitlines()
    target_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry_point]
    if not target_nodes:
        return None
    kept_slices: List[str] = []
    target_node = target_nodes[-1]
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.ClassDef)) or (
            isinstance(node, ast.FunctionDef) and (node is target_node or node.name != entry_point)
        ):
            seg = "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
            if seg.strip():
                kept_slices.append(seg)
    return "\n\n".join(kept_slices).strip() or None


def _extract_python_code(
    text: str,
    entry_point: str = "",
    *,
    strategy: Literal["first", "last_def"] = "first",
    pre_opened_fence: bool = False,
) -> Optional[str]:
    """
    Extract candidate Python solution cleanly:
      - Handles `pre_opened_fence=True` (prompt ended with ````python\\n`) so the first closing ````
        cannot be misparsed as an opening fence.
      - `strategy='first'`: prefer first fenced block defining `entry_point` (or any `def `).
      - `strategy='last_def'`: prefer last fenced/AST-valid block defining `entry_point`.
    """
    if pre_opened_fence and "```" in text:
        head = text.split("```", 1)[0].lstrip("\r\n").rstrip()
        if head and (not entry_point or re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", head)):
            return _extract_ast_entry_point_code(head, entry_point) or head
        if strategy == "first" and head:
            return head

    fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        ordered = list(reversed(fenced)) if strategy == "last_def" else fenced
        chosen: Optional[str] = None
        if entry_point:
            pat = re.compile(rf"\bdef\s+{re.escape(entry_point)}\s*\(")
            for blk in ordered:
                if pat.search(blk):
                    chosen = blk
                    break
        if chosen is None:
            def_pat = re.compile(r"\bdef\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")
            for blk in ordered:
                if def_pat.search(blk):
                    chosen = blk
                    break
        if chosen is None:
            chosen = ordered[0]
        cleaned = chosen.lstrip("\r\n").rstrip()
        if cleaned and entry_point:
            return _extract_ast_entry_point_code(cleaned, entry_point) or cleaned
        return cleaned or None

    if "```" in text:
        before_close = text.split("```", 1)[0]
        if strategy == "last_def" and not pre_opened_fence and ("```python" in text or "```" in text):
            last_open = re.split(r"```(?:python)?\s*\n", text, flags=re.IGNORECASE)
            if len(last_open) > 1 and last_open[-1].strip():
                tail_blk = last_open[-1].split("```", 1)[0].lstrip("\r\n").rstrip()
                if tail_blk:
                    return (_extract_ast_entry_point_code(tail_blk, entry_point) if entry_point else None) or tail_blk
        if before_close.strip():
            text = before_close

    raw = text.lstrip("\r\n").rstrip()
    if not raw.strip():
        return None
    if strategy == "last_def":
        if entry_point:
            ast_cand = _extract_ast_entry_point_code(raw, entry_point)
            if ast_cand:
                return ast_cand
        def_matches = list(re.finditer(r"^def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", raw, flags=re.MULTILINE))
        if len(def_matches) >= 1:
            if entry_point:
                ep_matches = [m for m in def_matches if re.match(rf"^def\s+{re.escape(entry_point)}\s*\(", raw[m.start() :])]
                if ep_matches:
                    return raw[ep_matches[-1].start() :].rstrip() or None
            return raw[def_matches[-1].start() :].rstrip() or None
    if entry_point and f"def {entry_point}" not in raw:
        starts_indented = raw[0] in (" ", "\t")
        trimmed = _truncate_raw_body_tail(raw, starts_indented=starts_indented)
        return trimmed or None
    return raw


def classify_code_error(completion: str, exec_status: str, passed: bool) -> str:
    """
    Fine-grained code error taxonomy:
      {'pass', 'AssertionError', 'SyntaxError', 'IndentationError', 'Timeout', 'placeholder_stub', 'other_runtime_error'}
    """
    if passed:
        return "pass"
    low_comp = completion.lower()
    if (
        "your code here" in low_comp
        or "todo" in low_comp
        or re.search(r"def\s+\w+\([^)]*\)\s*:\s*\n\s*(?:pass|\.\.\.)\s*(?:\n|$)", completion)
    ):
        return "placeholder_stub"
    low_err = exec_status.lower()
    if low_err.startswith("timeout"):
        return "Timeout"
    if "indentationerror" in low_err:
        return "IndentationError"
    if "syntaxerror" in low_err:
        return "SyntaxError"
    if "assertionerror" in low_err:
        return "AssertionError"
    if exec_status == "empty_or_unparseable_code":
        return "placeholder_stub"
    return "other_runtime_error"


def _sandbox_clean_env(tmpdir: str) -> Dict[str, str]:
    """Strip host credentials & tokens before executing model-generated code."""
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": tmpdir,
        "TMPDIR": tmpdir,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _sandbox_rlimit_preexec(cpu_sec: int) -> Callable[[], None]:
    def _apply() -> None:
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec + 1))
            resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
        except Exception:
            pass

    return _apply


def execute_python_code_sandbox(
    prompt_prefix: str,
    completion: str,
    test_code: str,
    entry_point: str = "",
    *,
    timeout_sec: float = 6.0,
    extract_strategy: Literal["first", "last_def"] = "first",
    pre_opened_fence: bool = False,
) -> Tuple[bool, str]:
    """
    Execute HumanEval+/MBPP+ unit-test assertions in an isolated credential-stripped subprocess
    with hard CPU/FSIZE/wall-clock limits and explicit completion sentinel verification.
    """
    eff_entry = entry_point.strip()
    if not eff_entry and test_code:
        inferred_fn, _, _ = extract_mbpp_target_info(test_code)
        eff_entry = inferred_fn or ""

    extracted = _extract_python_code(
        completion, entry_point=eff_entry, strategy=extract_strategy, pre_opened_fence=pre_opened_fence
    )
    if not extracted:
        return False, "empty_or_unparseable_code"

    if eff_entry and re.search(rf"\bdef\s+{re.escape(eff_entry)}\s*\(", extracted):
        candidate_code = extracted
    elif prompt_prefix.strip() and eff_entry and f"def {eff_entry}" in prompt_prefix:
        if extracted[0] in (" ", "\t"):
            body = extracted
        else:
            body = "\n".join(("    " + ln) if ln.strip() else "" for ln in extracted.splitlines())
        candidate_code = f"{prompt_prefix.rstrip()}\n{body}\n"
    elif re.search(r"\bdef\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", extracted):
        candidate_code = extracted
    else:
        candidate_code = f"{prompt_prefix.rstrip()}\n{extracted}\n"

    sentinel = "__NEO_SANDBOX_PASS__"
    harness = (
        f"{candidate_code}\n\n"
        f"{test_code}\n\n"
        + (f"check({eff_entry})\n" if "def check(" in test_code and eff_entry else "")
        + f"print({sentinel!r})\n"
    )
    with tempfile.TemporaryDirectory(prefix="neo_code_sandbox_") as tmpdir:
        script_path = Path(tmpdir) / "run_test.py"
        script_path.write_text(harness, encoding="utf-8")
        try:
            preexec = _sandbox_rlimit_preexec(max(int(timeout_sec) + 2, 2)) if os.name == "posix" else None
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                env=_sandbox_clean_env(tmpdir),
                preexec_fn=preexec,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode == 0 and sentinel in (proc.stdout or ""):
                return True, "passed"
            if proc.returncode == 0:
                return False, "missing_pass_sentinel"
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            return False, (err[-1][:180] if err else f"returncode_{proc.returncode}")
        except subprocess.TimeoutExpired:
            return False, f"timeout_{timeout_sec}s"
        except Exception as exc:
            return False, f"sandbox_error:{type(exc).__name__}"


def _write_paired_records_compressed(records: Sequence[Dict[str, Any]], base_path: Path) -> Path:
    """
    Write paired item-level evaluation details as `<name>.jsonl.zst` (fallback `.jsonl.gz`).

    Uses string concatenation on `base_path.name` instead of `Path.with_suffix(...)` so decimal
    WiSE-FT suffixes like `paired_t1_full_lam0.25` / `lam0.5` / `lam0.75` NEVER truncate or collide!
    """
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else "")
    raw_bytes = payload.encode("utf-8")
    try:
        import zstandard as zstd  # type: ignore

        out_file = base_path.parent / f"{base_path.name}.jsonl.zst"
        tmp_file = base_path.parent / f"{base_path.name}.jsonl.zst.tmp"
        cctx = zstd.ZstdCompressor(level=6)
        tmp_file.write_bytes(cctx.compress(raw_bytes))
        os.replace(str(tmp_file), str(out_file))
        return out_file
    except ImportError:
        out_file = base_path.parent / f"{base_path.name}.jsonl.gz"
        tmp_file = base_path.parent / f"{base_path.name}.jsonl.gz.tmp"
        with gzip.open(tmp_file, "wb", compresslevel=6) as gf:
            gf.write(raw_bytes)
        os.replace(str(tmp_file), str(out_file))
        return out_file


def _evaluate_mcq_suite(
    model_path: str,
    suites: Dict[str, Sequence[Dict[str, Any]]],
    *,
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 32,
    on_benchmark_done: Optional[Callable[[str, Dict[str, Any], List[Dict[str, Any]]], None]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Run batched left-padded conditional log-likelihood evaluation on MMLU and ARC-Challenge."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype).to(device)
    if hasattr(model, "config"):
        model.config.use_cache = False
    model.eval()

    eff_bs = int(batch_size)
    if torch.cuda.is_available():
        try:
            if float(torch.cuda.get_device_properties(device).total_memory) < (40.0 * (1024.0**3)):
                eff_bs = min(eff_bs, 4)
        except Exception:
            pass

    summaries: Dict[str, Dict[str, Any]] = {}
    paired: List[Dict[str, Any]] = []
    try:
        for bname, items in suites.items():
            cur_bs = max(1, eff_bs)
            while True:
                try:
                    preds = score_mcq_loglikelihood_batch(model, tokenizer, items, batch_size=cur_bs, auto_format=True)
                    break
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and cur_bs > 1:
                        cur_bs = max(1, cur_bs // 2)
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    raise
            correct = 0
            bench_paired: List[Dict[str, Any]] = []
            for item, (pred_idx, _) in zip(items, preds):
                ok = 1.0 if int(pred_idx) == int(item["answer_idx"]) else 0.0
                correct += int(ok)
                row_p = {
                    "benchmark": bname,
                    "id": item.get("id"),
                    "correct": ok,
                    "num_tokens": 1,
                    "finish_reason": "stop",
                    "stop_reason": None,
                    "parsed_answer": str(pred_idx),
                }
                bench_paired.append(row_p)
                paired.append(row_p)
            bench_sum = {
                "protocol": "loglikelihood_mcq",
                "accuracy": correct / max(len(items), 1),
                "n_items": len(items),
            }
            summaries[bname] = bench_sum
            if on_benchmark_done is not None:
                on_benchmark_done(bname, bench_sum, bench_paired)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return summaries, paired


def _build_gen_prompts_and_stops(
    bname: str,
    items: Sequence[Dict[str, Any]],
    cfg: EvalConfig,
    tokenizer: Any,
    *,
    system_prompt: Optional[str] = None,
    code_eval_protocol: CodeEvalProtocol = "P0_default",
) -> Tuple[List[str], Optional[List[str]], str]:
    """
    Construct per-benchmark prompts and stop sequences.
    Supports code diagnostic protocols `P0_default`, `P1_no_fence_stop`, `P2_plain_unopened`, `P3_chat_template`.
    Returns `(prompts, stop_sequences, effective_prompt_protocol)`.
    """
    prompts: List[str] = []
    stop_seqs: Optional[List[str]] = list(cfg.stop_sequences) if cfg.stop_sequences else None
    eff_proto = cfg.protocol

    if bname == "gsm8k":
        prompts = [format_gsm8k_prompt(str(it["question"]), cfg.protocol, tokenizer=tokenizer, system_prompt=system_prompt) for it in items]
        if cfg.protocol == "plain_fewshot" and not stop_seqs:
            stop_seqs = ["\nQuestion:", "\n\nQuestion:"]
    elif bname == "math500":
        prompts = [format_math_prompt(str(it["question"]), cfg.protocol, tokenizer=tokenizer, system_prompt=system_prompt) for it in items]
        if cfg.protocol == "plain_fewshot" and not stop_seqs:
            stop_seqs = ["\nProblem:", "\n\nProblem:"]
    elif bname == "zebralogic":
        prompts = [
            format_zebralogic_prompt(
                str(it["question"]),
                header=(it.get("solution") or {}).get("header") if isinstance(it.get("solution"), dict) else None,
                protocol=cfg.protocol,
                tokenizer=tokenizer,
                system_prompt=system_prompt,
            )
            for it in items
        ]
        if cfg.protocol == "plain_fewshot" and not stop_seqs:
            stop_seqs = ["\n\nPuzzle:", "\nPuzzle:"]
    elif bname == "humaneval_plus":
        if code_eval_protocol == "P3_chat_template":
            eff_proto = "chat_template"
            prompts = [
                format_prompt_for_protocol(
                    str(it["question"]).rstrip()
                    + "\n\nReturn a single complete executable Python function in a ```python ... ``` code block.",
                    "chat_template",
                    tokenizer=tokenizer,
                    system_prompt=system_prompt,
                )
                for it in items
            ]
            stop_seqs = list(cfg.stop_sequences) if cfg.stop_sequences else None
        else:
            prompts = [
                format_prompt_for_protocol(str(it["question"]), cfg.protocol, tokenizer=tokenizer, system_prompt=system_prompt)
                for it in items
            ]
            if code_eval_protocol == "P2_plain_unopened":
                stop_seqs = None
            elif cfg.protocol == "plain_fewshot" and not stop_seqs:
                if any(str(it["question"]).lstrip().startswith(("def ", "from ", "import ")) for it in items):
                    stop_seqs = ["\ndef ", "\nclass ", "\nif __name__", "\n# Test"]
    elif bname == "mbpp_plus":
        if code_eval_protocol == "P3_chat_template":
            eff_proto = "chat_template"
            prompts = [
                format_mbpp_prompt(
                    str(it["question"]).rstrip()
                    + "\nReturn a single complete executable Python function in a ```python ... ``` code block.",
                    test_code=str(it.get("test_code", "")),
                    entry_point=str(it.get("entry_point", "")),
                    protocol="chat_template",
                    tokenizer=tokenizer,
                    system_prompt=system_prompt,
                    open_fence=False,
                )
                for it in items
            ]
            stop_seqs = list(cfg.stop_sequences) if cfg.stop_sequences else None
        else:
            use_open_fence = code_eval_protocol != "P2_plain_unopened"
            prompts = [
                format_mbpp_prompt(
                    str(it["question"]),
                    test_code=str(it.get("test_code", "")),
                    entry_point=str(it.get("entry_point", "")),
                    protocol=cfg.protocol,
                    tokenizer=tokenizer,
                    system_prompt=system_prompt,
                    open_fence=use_open_fence,
                )
                for it in items
            ]
            if code_eval_protocol == "P2_plain_unopened":
                stop_seqs = None
            elif cfg.protocol == "plain_fewshot" and not stop_seqs:
                if code_eval_protocol == "P1_no_fence_stop":
                    stop_seqs = ["\nassert ", "\n# Task"]
                else:
                    stop_seqs = ["```", "\nassert ", "\n# Task"]
    else:
        prompts = [
            format_prompt_for_protocol(str(it["question"]), cfg.protocol, tokenizer=tokenizer, system_prompt=system_prompt)
            for it in items
        ]
    return prompts, stop_seqs, eff_proto


def _run_shared_vllm_incremental(
    model_path: str,
    benchmark_batches: Sequence[Tuple[str, Sequence[Dict[str, Any]]]],
    cfg: EvalConfig,
    on_raw_benchmark_done: Callable[[str, List[Dict[str, Any]]], None],
    *,
    system_prompt: Optional[str] = None,
    code_eval_protocol: CodeEvalProtocol = "P0_default",
) -> None:
    """Load native vLLM once and run per-benchmark fewshot/stop sampling with incremental callbacks."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams  # type: ignore

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    llm = LLM(
        model=model_path,
        dtype=cfg.dtype,
        tensor_parallel_size=cfg.tensor_parallel_size,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        max_model_len=max(cfg.max_tokens + 1536, 4096),
    )
    try:
        for bname, items in benchmark_batches:
            prompts, stop_seqs, eff_proto = _build_gen_prompts_and_stops(
                bname, items, cfg, tokenizer, system_prompt=system_prompt, code_eval_protocol=code_eval_protocol
            )
            sampling = SamplingParams(
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_tokens=cfg.max_tokens,
                stop=stop_seqs,
            )
            if eff_proto == "chat_template":
                prompt_inputs: Any = [{"prompt_token_ids": tokenizer.encode(p, add_special_tokens=False)} for p in prompts]
            else:
                prompt_inputs = prompts
            outputs = llm.generate(prompt_inputs, sampling)
            if len(outputs) != len(items):
                raise RuntimeError(
                    f"vLLM eval generation count mismatch for {bname}: got {len(outputs)} != expected {len(items)}"
                )
            raw_list: List[Dict[str, Any]] = []
            for item, out in zip(items, outputs):
                comp = out.outputs[0]
                raw_list.append(
                    {
                        "id": item.get("id"),
                        "text": comp.text,
                        "num_tokens": len(comp.token_ids),
                        "finish_reason": comp.finish_reason,
                        "stop_reason": getattr(comp, "stop_reason", None),
                    }
                )
            on_raw_benchmark_done(bname, raw_list)
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _score_math_records(
    items: Sequence[Dict[str, Any]],
    raw_recs: Sequence[Dict[str, Any]],
    extractor: Callable[[str], Optional[str]],
    cfg: EvalConfig,
    valid_cif: Sequence[int],
    *,
    normalizer: Callable[[Optional[str]], Optional[str]] = normalize_numeric_str,
    strict_extractor: Optional[Callable[[str], Optional[str]]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    scored: List[Dict[str, Any]] = []
    correct_flags: List[float] = []
    strict_flags: List[float] = []
    for item, raw in zip(items, raw_recs):
        text = str(raw.get("text", ""))
        parsed = extractor(text)
        gold_raw = str(item["answer"]).strip()
        gold_norm = normalizer(gold_raw)
        parsed_norm = normalizer(parsed)
        ok = 1.0 if (parsed_norm is not None and gold_norm is not None and parsed_norm == gold_norm) else 0.0
        correct_flags.append(ok)
        strict_ok = ok
        if strict_extractor is not None:
            strict_parsed = strict_extractor(text)
            strict_norm = normalizer(strict_parsed)
            strict_ok = 1.0 if (strict_norm is not None and gold_norm is not None and strict_norm == gold_norm) else 0.0
        strict_flags.append(strict_ok)
        scored.append(
            {
                "id": item.get("id"),
                "text": text,
                "num_tokens": int(raw.get("num_tokens", 0)),
                "finish_reason": raw.get("finish_reason"),
                "stop_reason": raw.get("stop_reason"),
                "parsed_answer": parsed,
                "gold": gold_raw,
                "correct": ok,
                "strict_correct": strict_ok,
            }
        )
    health: HorizonHealthStats = compute_horizon_and_format_health(scored)
    n_items = max(len(correct_flags), 1)
    summary: Dict[str, Any] = {
        "protocol": cfg.protocol,
        "accuracy": sum(correct_flags) / n_items,
        "fallback_acc": sum(correct_flags) / n_items,
        "strict_boxed_acc": (sum(strict_flags) / n_items) if strict_extractor is not None else (sum(correct_flags) / n_items),
        "n_items": len(correct_flags),
        "natural_eos_rate": health.natural_eos_rate,
        "stop_string_rate": health.stop_string_rate,
        "length_trunc_rate": health.length_trunc_rate,
        "eos_stop_rate": health.eos_stop_rate,
        "max_tokens_truncation_rate": health.max_tokens_truncation_rate,
        "parse_failure_rate": health.parse_failure_rate,
        "repetition_loop_rate": health.repetition_loop_rate,
        "empty_rate": health.empty_rate,
        "length_mean": health.length_mean,
        "length_p90": health.length_p90,
    }
    if valid_cif:
        summary["cif"] = compute_competing_risks_cif(scored, valid_cif, max_observed_budget=cfg.max_tokens)
    return summary, scored


def _score_code_records(
    bname: str,
    items: Sequence[Dict[str, Any]],
    raw_recs: Sequence[Dict[str, Any]],
    cfg: EvalConfig,
    valid_cif: Sequence[int],
    code_timeout_sec: float,
    *,
    code_eval_protocol: CodeEvalProtocol = "P0_default",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    scored_recs: List[Dict[str, Any]] = []
    compact_paired: List[Dict[str, Any]] = []
    taxonomy_counts: Dict[str, int] = {}
    last_def_flags: List[float] = []
    pre_opened = (bname == "mbpp_plus") and (code_eval_protocol in ("P0_default", "P1_no_fence_stop"))

    for item, r in zip(items, raw_recs):
        text = str(r.get("text", ""))
        entry = str(item.get("entry_point", "")).strip()
        if not entry:
            inferred_fn, _, _ = extract_mbpp_target_info(str(item.get("test_code", "")))
            entry = inferred_fn or ""
        first_code = _extract_python_code(text, entry_point=entry, strategy="first", pre_opened_fence=pre_opened)
        last_code = _extract_python_code(text, entry_point=entry, strategy="last_def", pre_opened_fence=pre_opened)
        ok, reason = execute_python_code_sandbox(
            str(item.get("question", "")),
            text,
            str(item.get("test_code", "")),
            entry_point=entry,
            timeout_sec=code_timeout_sec,
            extract_strategy="first",
            pre_opened_fence=pre_opened,
        )
        if last_code == first_code:
            ok_last = ok
        else:
            ok_last, _ = execute_python_code_sandbox(
                str(item.get("question", "")),
                text,
                str(item.get("test_code", "")),
                entry_point=entry,
                timeout_sec=code_timeout_sec,
                extract_strategy="last_def",
                pre_opened_fence=pre_opened,
            )
        last_def_flags.append(1.0 if ok_last else 0.0)
        tax = classify_code_error(text, reason, ok)
        taxonomy_counts[tax] = taxonomy_counts.get(tax, 0) + 1
        rec_out = {
            "benchmark": bname,
            "id": item.get("id"),
            "text": text,
            "num_tokens": int(r.get("num_tokens", 0)),
            "finish_reason": r.get("finish_reason"),
            "stop_reason": r.get("stop_reason"),
            "parsed_answer": first_code,
            "correct": 1.0 if ok else 0.0,
            "correct_last_def": 1.0 if ok_last else 0.0,
            "exec_status": reason,
            "error_taxonomy": tax,
        }
        scored_recs.append(rec_out)
        compact_paired.append({k: v for k, v in rec_out.items() if k != "text"})

    health: HorizonHealthStats = compute_horizon_and_format_health(scored_recs)
    n_items = max(len(scored_recs), 1)
    acc_first = sum(r["correct"] for r in scored_recs) / n_items
    acc_last = sum(last_def_flags) / n_items
    code_summary: Dict[str, Any] = {
        "protocol": cfg.protocol,
        "code_eval_protocol": code_eval_protocol,
        "accuracy": acc_first,
        "acc_first_block": acc_first,
        "acc_last_def_block": acc_last,
        "n_items": len(scored_recs),
        "error_taxonomy_counts": taxonomy_counts,
        "natural_eos_rate": health.natural_eos_rate,
        "stop_string_rate": health.stop_string_rate,
        "length_trunc_rate": health.length_trunc_rate,
        "eos_stop_rate": health.eos_stop_rate,
        "max_tokens_truncation_rate": health.max_tokens_truncation_rate,
        "parse_failure_rate": health.parse_failure_rate,
        "repetition_loop_rate": health.repetition_loop_rate,
        "empty_rate": health.empty_rate,
        "length_mean": health.length_mean,
        "length_p90": health.length_p90,
    }
    if valid_cif:
        code_summary["cif"] = compute_competing_risks_cif(
            scored_recs, valid_cif, max_observed_budget=cfg.max_tokens
        )
    return code_summary, compact_paired


def _score_zebralogic_records(
    items: Sequence[Dict[str, Any]],
    raw_recs: Sequence[Dict[str, Any]],
    cfg: EvalConfig,
    valid_cif: Sequence[int],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Score ZebraLogic-CSP-500 completions reporting `puzzle_exact_acc`, `cell_acc`, and `format_valid_rate`."""
    scored: List[Dict[str, Any]] = []
    compact_paired: List[Dict[str, Any]] = []
    tier_stats: Dict[str, Dict[str, float]] = {
        "easy": {"n": 0.0, "correct": 0.0, "parsed": 0.0, "cell_hits": 0.0, "cell_total": 0.0},
        "medium": {"n": 0.0, "correct": 0.0, "parsed": 0.0, "cell_hits": 0.0, "cell_total": 0.0},
        "hard": {"n": 0.0, "correct": 0.0, "parsed": 0.0, "cell_hits": 0.0, "cell_total": 0.0},
    }
    total_parsed = 0
    total_cell_hits = 0
    total_cell_count = 0
    for item, raw in zip(items, raw_recs):
        text = str(raw.get("text", ""))
        gold_sol = item.get("solution") if isinstance(item.get("solution"), dict) else {}
        ok, parsed_ok, details = extract_and_score_zebralogic(text, gold_sol)
        raw_tier = str(item.get("difficulty_tier") or _zebralogic_difficulty_tier(str(item.get("size", "")))).lower()
        tier = _ZEBRALOGIC_TIER_ALIASES.get(raw_tier, "medium")
        c_hit = int(details.get("cell_correct", 0))
        c_tot = int(details.get("cell_total", 0))
        tier_stats[tier]["n"] += 1.0
        tier_stats[tier]["correct"] += 1.0 if ok else 0.0
        tier_stats[tier]["parsed"] += 1.0 if parsed_ok else 0.0
        tier_stats[tier]["cell_hits"] += float(c_hit)
        tier_stats[tier]["cell_total"] += float(c_tot)
        total_cell_hits += c_hit
        total_cell_count += c_tot
        if parsed_ok:
            total_parsed += 1
        row_out = {
            "benchmark": "zebralogic",
            "id": item.get("id"),
            "difficulty_tier": tier,
            "text": text,
            "num_tokens": int(raw.get("num_tokens", 0)),
            "finish_reason": raw.get("finish_reason"),
            "stop_reason": raw.get("stop_reason"),
            "parsed_answer": "parsed" if parsed_ok else None,
            "correct": 1.0 if ok else 0.0,
            "cell_acc": float(details.get("cell_acc", 0.0)),
            "format_parsed": 1.0 if parsed_ok else 0.0,
            "reason": details.get("reason"),
        }
        scored.append(row_out)
        compact_paired.append({k: v for k, v in row_out.items() if k != "text"})

    health: HorizonHealthStats = compute_horizon_and_format_health(scored)
    n_items = max(len(scored), 1)
    puzzle_exact_acc = sum(r["correct"] for r in scored) / n_items
    cell_acc = total_cell_hits / float(max(total_cell_count, 1))
    format_valid_rate = total_parsed / n_items
    by_difficulty = {
        t: {
            "n_items": int(st["n"]),
            "puzzle_exact_acc": st["correct"] / max(st["n"], 1.0),
            "accuracy": st["correct"] / max(st["n"], 1.0),
            "cell_acc": st["cell_hits"] / max(st["cell_total"], 1.0),
            "format_valid_rate": st["parsed"] / max(st["n"], 1.0),
        }
        for t, st in tier_stats.items()
    }
    summary: Dict[str, Any] = {
        "dataset_name": "zebralogic_csp_500",
        "zebralogic_sha256": ZEBRALOGIC_CSP_500_SHA256,
        "protocol": cfg.protocol,
        "accuracy": puzzle_exact_acc,
        "puzzle_exact_acc": puzzle_exact_acc,
        "cell_acc": cell_acc,
        "format_valid_rate": format_valid_rate,
        "format_parse_rate": format_valid_rate,
        "n_items": len(scored),
        "by_difficulty": by_difficulty,
        "natural_eos_rate": health.natural_eos_rate,
        "stop_string_rate": health.stop_string_rate,
        "length_trunc_rate": health.length_trunc_rate,
        "eos_stop_rate": health.eos_stop_rate,
        "max_tokens_truncation_rate": health.max_tokens_truncation_rate,
        "parse_failure_rate": health.parse_failure_rate,
        "repetition_loop_rate": health.repetition_loop_rate,
        "empty_rate": health.empty_rate,
        "length_mean": health.length_mean,
        "length_p90": health.length_p90,
    }
    if valid_cif:
        summary["cif"] = compute_competing_risks_cif(scored, valid_cif, max_observed_budget=cfg.max_tokens)
    return summary, compact_paired


def _read_paired_records_compressed(paired_path: Path) -> List[Dict[str, Any]]:
    raw = paired_path.read_bytes()
    if paired_path.name.endswith(".zst") or raw[:4] == b"\x28\xb5\x2f\xfd":
        import zstandard as zstd  # type: ignore

        text = zstd.ZstdDecompressor().decompress(raw).decode("utf-8")
    else:
        text = gzip.decompress(raw).decode("utf-8")
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def verify_eval_outputs(
    metrics_path: str | Path,
    *,
    expected_benchmarks: Optional[Sequence[str]] = None,
    expected_run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Strictly verify a single evaluation output (`metrics_*.json` + `paired_*.jsonl.zst/.gz`):
      - Checks non-empty `run_id` (and matches `expected_run_id` when specified)
      - Checks exact expected benchmark set with `n_items > 0`
      - Decompresses `paired_file` and checks row count, unique `(benchmark, id)` pairs, and exact hit count match!
    """
    mp = Path(metrics_path)
    if not mp.is_file() or mp.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty metrics file: {mp}")
    mdata = json.loads(mp.read_text(encoding="utf-8"))
    got_rid = str(mdata.get("run_id") or "")
    if not got_rid:
        raise ValueError(f"Metrics file {mp} missing non-empty `run_id`.")
    if expected_run_id is not None and got_rid != expected_run_id:
        raise ValueError(f"Metrics file {mp} run_id={got_rid!r} != expected {expected_run_id!r}")
    benches = mdata.get("benchmarks")
    if not isinstance(benches, dict) or not benches:
        raise ValueError(f"Metrics file {mp} contains no benchmarks.")

    if expected_benchmarks is not None:
        exp_set = set(expected_benchmarks)
        got_set = set(benches.keys())
        missing_b = [b for b in expected_benchmarks if b not in got_set]
        extra_b = [b for b in benches if b not in exp_set]
        if missing_b or extra_b:
            raise ValueError(
                f"Metrics file {mp} benchmark set mismatch: missing={missing_b}, extra={extra_b}"
            )

    for bname, binfo in benches.items():
        if int(binfo.get("n_items", 0)) <= 0:
            raise ValueError(f"Benchmark {bname!r} in {mp} has n_items={binfo.get('n_items')}")

    pf_str = mdata.get("paired_file")
    if not pf_str:
        raise ValueError(f"Metrics file {mp} missing `paired_file`.")
    pf = Path(pf_str)
    if not pf.is_file() or pf.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty paired archive {pf} referenced by {mp}")

    rows = _read_paired_records_compressed(pf)
    by_b: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        b = str(r.get("benchmark", ""))
        by_b.setdefault(b, []).append(r)

    for bname, binfo in benches.items():
        n_exp = int(binfo["n_items"])
        b_rows = by_b.get(bname, [])
        if len(b_rows) != n_exp:
            raise ValueError(f"Paired row count mismatch for {bname} in {pf}: {len(b_rows)} != {n_exp}")
        ids = [str(r.get("id", "")) for r in b_rows]
        if any(not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate or empty item IDs in paired archive for {bname}: {pf}")
        paired_hits = sum(float(r.get("correct", 0.0)) for r in b_rows)
        exp_hits = float(binfo["accuracy"]) * n_exp
        if abs(paired_hits - exp_hits) > 1e-4:
            raise ValueError(
                f"Paired hit count mismatch for {bname} in {pf}: paired_sum={paired_hits} vs summary={exp_hits}"
            )

    m_prov = mdata.get("provenance") or {}
    m_w_sha = str(mdata.get("weights_sha256") or m_prov.get("weights_sha256") or "")
    m_src_w_sha = str(mdata.get("source_weights_sha256") or m_prov.get("source_weights_sha256") or "")
    m_th = str(mdata.get("training_hash") or m_prov.get("training_hash") or "")
    m_sh = str(mdata.get("spec_hash") or m_prov.get("spec_hash") or "")

    return {
        "verified": True,
        "run_id": got_rid,
        "metrics_file": str(mp),
        "paired_file": str(pf),
        "paired_sha256": compute_file_sha256(pf),
        "weights_sha256": m_w_sha,
        "source_weights_sha256": m_src_w_sha,
        "training_hash": m_th,
        "spec_hash": m_sh,
        "total_items": len(rows),
        "benchmarks": sorted(benches.keys()),
    }


def write_eval_and_verified_markers(
    run_dir: str | Path,
    *,
    run_id: str,
    metrics_path: Optional[Path] = None,
    paired_path: Optional[Path] = None,
    provenance: Optional[Dict[str, Any]] = None,
    variant_metrics_paths: Optional[Sequence[Path]] = None,
    expected_benchmarks: Optional[Sequence[str]] = None,
) -> Tuple[Path, Path]:
    """
    Strictly verify EVERY variant metrics+paired archive via `verify_eval_outputs` BEFORE writing
    authoritative parent `EVAL_DONE.json` and `VERIFIED.json`.
    """
    rdir = Path(run_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    to_verify: List[Path] = list(variant_metrics_paths or ())
    if not to_verify and metrics_path is not None:
        to_verify = [Path(metrics_path)]

    verified_details: List[Dict[str, Any]] = []
    verified_ok = bool(to_verify)
    err_msg: Optional[str] = None
    for mp in to_verify:
        try:
            mp_p = Path(mp)
            exp_vid = mp_p.stem[len("metrics_") :] if mp_p.stem.startswith("metrics_") else None
            verified_details.append(verify_eval_outputs(mp_p, expected_benchmarks=expected_benchmarks, expected_run_id=exp_vid))
        except Exception as exc:
            verified_ok = False
            err_msg = f"{type(exc).__name__}: {exc}"
            break

    eval_done = rdir / "EVAL_DONE.json"
    verified_file = rdir / "VERIFIED.json"
    eval_hash = None
    core6_eval_hash = None
    zebralogic_eval_hash = None
    weights_sha256 = None
    source_weights_sha256 = None
    training_hash = None
    spec_hash = None
    if verified_details:
        first_m = json.loads(Path(verified_details[0]["metrics_file"]).read_text(encoding="utf-8"))
        first_prov = first_m.get("provenance") or {}
        eval_hash = first_m.get("eval_hash") or first_prov.get("eval_hash")
        core6_eval_hash = first_m.get("core6_eval_hash") or first_prov.get("core6_eval_hash")
        zebralogic_eval_hash = first_m.get("zebralogic_eval_hash") or first_prov.get("zebralogic_eval_hash")
        weights_sha256 = first_m.get("weights_sha256") or first_prov.get("weights_sha256")
        source_weights_sha256 = first_m.get("source_weights_sha256") or first_prov.get("source_weights_sha256")
        training_hash = first_m.get("training_hash") or first_prov.get("training_hash")
        spec_hash = first_m.get("spec_hash") or first_prov.get("spec_hash")
        for key_chk in ("source_weights_sha256", "training_hash", "spec_hash"):
            vals = {str(d.get(key_chk) or "") for d in verified_details if str(d.get(key_chk) or "")}
            if len(vals) > 1:
                verified_ok = False
                err_msg = f"Cross-variant {key_chk} conflict in {run_id}: {sorted(vals)}"
                break
    prov_out = dict(provenance or {})
    if core6_eval_hash and "core6_eval_hash" not in prov_out:
        prov_out["core6_eval_hash"] = core6_eval_hash
    if zebralogic_eval_hash is not None and "zebralogic_eval_hash" not in prov_out:
        prov_out["zebralogic_eval_hash"] = zebralogic_eval_hash
    if eval_hash and "eval_hash" not in prov_out:
        prov_out["eval_hash"] = eval_hash
    if weights_sha256 and "weights_sha256" not in prov_out:
        prov_out["weights_sha256"] = weights_sha256
    if source_weights_sha256 and "source_weights_sha256" not in prov_out:
        prov_out["source_weights_sha256"] = source_weights_sha256
    if training_hash and "training_hash" not in prov_out:
        prov_out["training_hash"] = training_hash
    if spec_hash and "spec_hash" not in prov_out:
        prov_out["spec_hash"] = spec_hash

    top_weights_sha256 = str(weights_sha256 or prov_out.get("weights_sha256") or "")
    top_source_weights_sha256 = str(source_weights_sha256 or prov_out.get("source_weights_sha256") or "")
    top_training_hash = str(training_hash or prov_out.get("training_hash") or "")
    top_spec_hash = str(spec_hash or prov_out.get("spec_hash") or "")
    blind_freeze_skipped = bool(prov_out.get("blind_freeze_barrier_skipped"))

    if verified_ok:
        for d in verified_details:
            if not (d.get("weights_sha256") and d.get("source_weights_sha256") and d.get("training_hash")):
                raise ValueError(
                    f"Cannot emit status='verified' for {d.get('run_id', run_id)!r}: missing non-empty "
                    "weights_sha256 / source_weights_sha256 / training_hash."
                )
        if not (top_weights_sha256 and top_source_weights_sha256 and top_training_hash):
            raise ValueError(
                f"Cannot emit status='verified' for {run_id!r}: missing non-empty top-level "
                "weights_sha256 / source_weights_sha256 / training_hash."
            )

    if not verified_ok:
        failed_payload = {
            "run_id": run_id,
            "status": "verification_failed",
            "eval_harness_version": EVAL_HARNESS_VERSION,
            "core6_eval_hash": core6_eval_hash,
            "zebralogic_eval_hash": zebralogic_eval_hash,
            "eval_hash": eval_hash,
            "spec_hash": top_spec_hash or None,
            "training_hash": top_training_hash or None,
            "weights_sha256": top_weights_sha256 or None,
            "source_weights_sha256": top_source_weights_sha256 or None,
            "error": err_msg or "no_metrics_provided",
        }
        tmp_v = Path(f"{verified_file}.tmp")
        tmp_v.write_text(json.dumps(failed_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp_v), str(verified_file))
        raise RuntimeError(f"Evaluation artifact verification failed for {run_id}: {err_msg}")

    eval_payload: Dict[str, Any] = {
        "run_id": run_id,
        "status": "completed",
        "eval_harness_version": EVAL_HARNESS_VERSION,
        "core6_eval_hash": core6_eval_hash,
        "zebralogic_eval_hash": zebralogic_eval_hash,
        "eval_hash": eval_hash,
        "spec_hash": top_spec_hash or None,
        "training_hash": top_training_hash or None,
        "weights_sha256": top_weights_sha256 or None,
        "source_weights_sha256": top_source_weights_sha256 or None,
        "metrics_file": str(metrics_path or to_verify[-1]),
        "paired_file": str(paired_path) if paired_path else verified_details[-1]["paired_file"],
        "verified_variants": [d["metrics_file"] for d in verified_details],
        "provenance": prov_out,
    }
    if blind_freeze_skipped:
        eval_payload["blind_freeze_barrier_skipped"] = True
    tmp_e = Path(f"{eval_done}.tmp")
    tmp_e.write_text(json.dumps(eval_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(tmp_e), str(eval_done))

    verified_payload: Dict[str, Any] = {
        "run_id": run_id,
        "status": "verified",
        "eval_harness_version": EVAL_HARNESS_VERSION,
        "core6_eval_hash": core6_eval_hash,
        "zebralogic_eval_hash": zebralogic_eval_hash,
        "eval_hash": eval_hash,
        "spec_hash": top_spec_hash or None,
        "training_hash": top_training_hash or None,
        "weights_sha256": top_weights_sha256 or None,
        "source_weights_sha256": top_source_weights_sha256 or None,
        "variants": verified_details,
        "provenance": prov_out,
    }
    if blind_freeze_skipped:
        verified_payload["blind_freeze_barrier_skipped"] = True
    tmp_v = Path(f"{verified_file}.tmp")
    tmp_v.write_text(json.dumps(verified_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(tmp_v), str(verified_file))
    return eval_done, verified_file


def run_full_benchmark_suite(
    model_path: str | Path,
    run_id: str,
    output_dir: str | Path,
    *,
    eval_cfg: Optional[EvalConfig] = None,
    benchmark_suites: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None,
    limit_per_benchmark: Optional[int] = None,
    cif_budgets: Sequence[int] = (256, 512, 1024, 2048),
    code_timeout_sec: float = 6.0,
    cleanup_model_dir: bool = False,
    owned_ephemeral_export: bool = False,
    target_benchmarks: Optional[Sequence[str]] = None,
    partial_metrics: Optional[Dict[str, Any]] = None,
    partial_metrics_path: Optional[str | Path] = None,
    on_benchmark_complete: Optional[Callable[[str, Dict[str, Any], Path], None]] = None,
    mcq_evaluator: Optional[Callable[[str, Dict[str, Sequence[Dict[str, Any]]]], Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]]] = None,
    vllm_evaluator: Optional[Callable[..., Tuple[Dict[str, Any], List[Dict[str, Any]]]]] = None,
    code_eval_protocol: CodeEvalProtocol = "P0_default",
    include_zebralogic: bool = False,
    zebralogic_cache_jsonl: Optional[str | Path] = None,
    provenance: Optional[Dict[str, Any]] = None,
    provenance_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Evaluate a model incrementally across selected benchmarks, flush `partial_metrics.json`,
    compute real `eval_hash`, strictly verify outputs via `verify_eval_outputs`, and delete ONLY
    `owned_ephemeral_export=True` temporary dirs after verification succeeds.
    """
    model_dir = Path(model_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = eval_cfg or EvalConfig(protocol="plain_fewshot", max_tokens=2048, gpu_memory_utilization=0.85)
    t0 = time.perf_counter()
    eval_verified = False

    merged_prov: Dict[str, Any] = dict(provenance or {})
    if provenance_dir is not None:
        pdir = Path(provenance_dir)
        manifest_f = pdir / "train_manifest.json"
        tdone_f = pdir / "TRAIN_DONE.json"
        ameta_f = pdir / "adapter_meta.json"
        if manifest_f.exists():
            merged_prov["train_manifest"] = json.loads(manifest_f.read_text(encoding="utf-8"))
        if tdone_f.exists():
            td = json.loads(tdone_f.read_text(encoding="utf-8"))
            if isinstance(td.get("provenance"), dict):
                for k, v in td["provenance"].items():
                    merged_prov.setdefault(k, v)
            if td.get("weights_sha256"):
                merged_prov.setdefault("source_weights_sha256", td["weights_sha256"])
        if ameta_f.exists():
            am = json.loads(ameta_f.read_text(encoding="utf-8"))
            if am.get("weights_sha256"):
                merged_prov.setdefault("source_weights_sha256", am["weights_sha256"])
            if am.get("training_hash"):
                merged_prov.setdefault("training_hash", am["training_hash"])

    core6_eval_hash = compute_core6_eval_protocol_hash(
        code_eval_protocol=code_eval_protocol,
        stop_sequences=cfg.stop_sequences,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
    )
    zebralogic_eval_hash = compute_zebralogic_eval_hash(
        include_zebralogic=include_zebralogic,
        zebralogic_sha256=(ZEBRALOGIC_CSP_500_SHA256 if include_zebralogic else None),
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
    )
    eval_hash = compute_eval_protocol_hash(
        code_eval_protocol=code_eval_protocol,
        include_zebralogic=include_zebralogic,
        zebralogic_sha256=(ZEBRALOGIC_CSP_500_SHA256 if include_zebralogic else None),
        stop_sequences=cfg.stop_sequences,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
    )
    merged_prov["eval_harness_version"] = EVAL_HARNESS_VERSION
    merged_prov["code_eval_protocol"] = code_eval_protocol
    merged_prov["include_zebralogic"] = bool(include_zebralogic)
    merged_prov["core6_eval_hash"] = core6_eval_hash
    merged_prov["zebralogic_eval_hash"] = zebralogic_eval_hash
    merged_prov["eval_hash"] = eval_hash

    eff_spec_hash = merged_prov.get("spec_hash")
    eff_training_hash = merged_prov.get("training_hash") or (
        merged_prov.get("train_manifest") or {}
    ).get("training_hash")
    eff_model_weights_sha256 = compute_model_dir_weights_sha256(model_path)
    eff_source_weights_sha256 = merged_prov.get("source_weights_sha256") or (
        merged_prov.get("weights_sha256") if provenance_dir is not None else None
    )
    if not eff_source_weights_sha256 and provenance_dir is not None:
        am_p = Path(provenance_dir) / "adapter_meta.json"
        if am_p.is_file():
            try:
                am_obj = json.loads(am_p.read_text(encoding="utf-8"))
                wf = str(am_obj.get("weights_file") or "")
                if wf and (Path(provenance_dir) / wf).is_file():
                    eff_source_weights_sha256 = compute_model_dir_weights_sha256(Path(provenance_dir) / wf)
            except Exception:
                pass
    if not eff_source_weights_sha256 and provenance_dir is None:
        eff_source_weights_sha256 = eff_model_weights_sha256
    if not eff_training_hash and provenance_dir is None and merged_prov.get("eval_only_model_source"):
        eff_training_hash = "eval_only_hf_repo"
    eff_model_id = str(model_dir)
    if eff_spec_hash:
        merged_prov["spec_hash"] = eff_spec_hash
    if eff_training_hash:
        merged_prov["training_hash"] = eff_training_hash
    merged_prov["weights_sha256"] = eff_model_weights_sha256
    if eff_source_weights_sha256:
        merged_prov["source_weights_sha256"] = eff_source_weights_sha256

    def _partial_matches(cand_partial: Dict[str, Any]) -> bool:
        prev_hash = cand_partial.get("eval_hash")
        prev_c6 = cand_partial.get("core6_eval_hash")
        prev_run_id = cand_partial.get("run_id")
        prev_spec_hash = cand_partial.get("spec_hash")
        prev_train_hash = cand_partial.get("training_hash")
        prev_w_sha = cand_partial.get("weights_sha256")
        prev_src_w_sha = cand_partial.get("source_weights_sha256")
        if prev_hash != eval_hash:
            return False
        if cand_partial.get("code_eval_protocol", code_eval_protocol) != code_eval_protocol:
            return False
        if prev_run_id and prev_run_id != run_id:
            return False
        if (eff_spec_hash or prev_c6 is not None) and prev_c6 != core6_eval_hash:
            return False
        if (prev_spec_hash or eff_spec_hash) and prev_spec_hash != eff_spec_hash:
            return False
        if (prev_train_hash or eff_training_hash) and prev_train_hash != eff_training_hash:
            return False
        if prev_w_sha != eff_model_weights_sha256:
            return False
        if (prev_src_w_sha or eff_source_weights_sha256) and prev_src_w_sha != eff_source_weights_sha256:
            return False
        return True

    partial_file = Path(partial_metrics_path) if partial_metrics_path else (out_dir / f"partial_metrics_{run_id}.json")
    init_partial: Dict[str, Any] = {}
    if partial_metrics is not None:
        if _partial_matches(partial_metrics):
            init_partial = dict(partial_metrics)
    elif partial_file.exists():
        cand_partial = json.loads(partial_file.read_text(encoding="utf-8"))
        if _partial_matches(cand_partial):
            init_partial = cand_partial

    summaries: Dict[str, Dict[str, Any]] = dict(init_partial.get("benchmarks", {}))
    paired_by_bench: Dict[str, List[Dict[str, Any]]] = {
        k: list(v) for k, v in init_partial.get("paired_by_benchmark", {}).items()
    }

    def _flush_benchmark(bname: str, bench_sum: Dict[str, Any], bench_paired: List[Dict[str, Any]]) -> None:
        summaries[bname] = bench_sum
        paired_by_bench[bname] = bench_paired
        payload = {
            "run_id": run_id,
            "status": "in_progress",
            "model_id": eff_model_id,
            "spec_hash": eff_spec_hash,
            "training_hash": eff_training_hash,
            "weights_sha256": eff_model_weights_sha256,
            "source_weights_sha256": eff_source_weights_sha256,
            "protocol": cfg.protocol,
            "code_eval_protocol": code_eval_protocol,
            "eval_harness_version": EVAL_HARNESS_VERSION,
            "core6_eval_hash": core6_eval_hash,
            "zebralogic_eval_hash": zebralogic_eval_hash,
            "eval_hash": eval_hash,
            "benchmarks": summaries,
            "paired_by_benchmark": paired_by_bench,
        }
        tmp_pf = Path(f"{partial_file}.tmp")
        tmp_pf.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp_pf), str(partial_file))
        if on_benchmark_complete is not None:
            on_benchmark_complete(bname, payload, partial_file)

    try:
        if benchmark_suites is None:
            benchmark_suites = load_benchmark_suites_from_hf(
                names=target_benchmarks,
                limit_per_benchmark=limit_per_benchmark,
                include_zebralogic=include_zebralogic,
                zebralogic_cache_jsonl=zebralogic_cache_jsonl,
            )
        elif limit_per_benchmark is not None:
            benchmark_suites = {k: list(v)[:limit_per_benchmark] for k, v in benchmark_suites.items()}

        allowed_benches = set(target_benchmarks) if target_benchmarks is not None else None

        # 1. MCQ log-likelihood benchmarks (MMLU -> ARC-Challenge), skipping already completed
        pending_mcq = [
            k for k in ("mmlu", "arc_challenge")
            if (allowed_benches is None or k in allowed_benches)
            and k in benchmark_suites and benchmark_suites[k] and k not in summaries
        ]
        if pending_mcq:
            if mcq_evaluator is None:
                _evaluate_mcq_suite(
                    str(model_dir),
                    {k: benchmark_suites[k] for k in pending_mcq},
                    on_benchmark_done=_flush_benchmark,
                )
            else:
                for bname in pending_mcq:
                    mcq_sum, mcq_paired = mcq_evaluator(str(model_dir), {bname: benchmark_suites[bname]})
                    if bname in mcq_sum:
                        b_rows = [r for r in mcq_paired if r.get("benchmark", bname) == bname]
                        _flush_benchmark(bname, mcq_sum[bname], b_rows)

        math_extractors: Dict[str, Callable[[str], Optional[str]]] = {
            "gsm8k": extract_gsm8k_answer,
            "math500": lambda txt: extract_boxed_answer(txt) or extract_gsm8k_answer(txt),
        }
        valid_cif = [b for b in cif_budgets if b <= cfg.max_tokens]
        gen_candidates = ["gsm8k", "math500", "humaneval_plus", "mbpp_plus"]
        if include_zebralogic or ("zebralogic" in benchmark_suites):
            gen_candidates.append("zebralogic")
        pending_gen = [
            b for b in gen_candidates
            if (allowed_benches is None or b in allowed_benches)
            and benchmark_suites.get(b) and b not in summaries
        ]

        def _handle_raw_gen(bname: str, raw_recs: List[Dict[str, Any]]) -> None:
            items = benchmark_suites[bname]
            if bname in math_extractors:
                norm_fn = normalize_math_answer if bname == "math500" else normalize_numeric_str
                strict_ext = extract_boxed_answer if bname == "math500" else None
                b_sum, b_scored = _score_math_records(
                    items,
                    raw_recs,
                    math_extractors[bname],
                    cfg,
                    valid_cif,
                    normalizer=norm_fn,
                    strict_extractor=strict_ext,
                )
                compact = [
                    {
                        "benchmark": bname,
                        "id": r.get("id"),
                        "correct": float(r.get("correct", 0.0)),
                        "strict_correct": float(r.get("strict_correct", r.get("correct", 0.0))),
                        "num_tokens": int(r.get("num_tokens", 0)),
                        "finish_reason": r.get("finish_reason"),
                        "stop_reason": r.get("stop_reason"),
                        "parsed_answer": r.get("parsed_answer"),
                    }
                    for r in b_scored
                ]
                _flush_benchmark(bname, b_sum, compact)
            elif bname == "zebralogic":
                z_sum, z_compact = _score_zebralogic_records(items, raw_recs, cfg, valid_cif)
                _flush_benchmark(bname, z_sum, z_compact)
            else:
                c_sum, c_compact = _score_code_records(
                    bname, items, raw_recs, cfg, valid_cif, code_timeout_sec, code_eval_protocol=code_eval_protocol
                )
                _flush_benchmark(bname, c_sum, c_compact)

        # 2 & 3. Generative Math, Code & ZebraLogic benchmarks (single shared vLLM load, incremental flush)
        if pending_gen:
            if vllm_evaluator is None:
                _run_shared_vllm_incremental(
                    str(model_dir),
                    [(b, benchmark_suites[b]) for b in pending_gen],
                    cfg,
                    on_raw_benchmark_done=_handle_raw_gen,
                    code_eval_protocol=code_eval_protocol,
                )
            else:
                import inspect

                accepts_bname = "benchmark_name" in inspect.signature(vllm_evaluator).parameters
                for bname in pending_gen:
                    items = benchmark_suites[bname]
                    extra_kw: Dict[str, Any] = {"benchmark_name": bname} if accepts_bname else {}
                    if bname in math_extractors:
                        b_sum, b_recs = vllm_evaluator(
                            str(model_dir),
                            items,
                            cfg,
                            extractor=math_extractors[bname],
                            cif_budgets=valid_cif,
                            **extra_kw,
                        )
                        compact = [
                            {
                                "benchmark": bname,
                                "id": r.get("id"),
                                "correct": float(r.get("correct", 0.0)),
                                "num_tokens": int(r.get("num_tokens", 0)),
                                "finish_reason": r.get("finish_reason"),
                                "stop_reason": r.get("stop_reason"),
                                "parsed_answer": r.get("parsed_answer"),
                            }
                            for r in b_recs
                        ]
                        _flush_benchmark(bname, b_sum, compact)
                    elif bname == "zebralogic":
                        zl_items = [dict(it, answer=it.get("answer", "")) for it in items]
                        _, raw_recs = vllm_evaluator(
                            str(model_dir),
                            zl_items,
                            cfg,
                            extractor=lambda t: t,
                            cif_budgets=None,
                            **extra_kw,
                        )
                        z_sum, z_compact = _score_zebralogic_records(items, raw_recs, cfg, valid_cif)
                        _flush_benchmark(bname, z_sum, z_compact)
                    else:
                        code_items = [dict(it, answer=it.get("answer", "")) for it in items]
                        _, raw_recs = vllm_evaluator(
                            str(model_dir),
                            code_items,
                            cfg,
                            extractor=lambda t: _extract_python_code(t),
                            cif_budgets=None,
                            **extra_kw,
                        )
                        c_sum, c_compact = _score_code_records(
                            bname, items, raw_recs, cfg, valid_cif, code_timeout_sec, code_eval_protocol=code_eval_protocol
                        )
                        _flush_benchmark(bname, c_sum, c_compact)

        ordered_names = ("mmlu", "arc_challenge", "gsm8k", "math500", "humaneval_plus", "mbpp_plus", "zebralogic")
        all_paired: List[Dict[str, Any]] = []
        for bname in list(ordered_names) + [k for k in paired_by_bench if k not in ordered_names]:
            all_paired.extend(paired_by_bench.get(bname, []))

        core_accs = [v["accuracy"] for k, v in summaries.items() if k != "zebralogic" and "accuracy" in v]
        all_accs = [v["accuracy"] for v in summaries.values() if "accuracy" in v]
        macro_avg = sum(core_accs) / len(core_accs) if core_accs else (sum(all_accs) / len(all_accs) if all_accs else 0.0)
        paired_path = _write_paired_records_compressed(all_paired, out_dir / f"paired_{run_id}")

        expected_benches = [k for k, v in benchmark_suites.items() if v and (allowed_benches is None or k in allowed_benches)]
        merged_prov["target_benchmarks"] = list(expected_benches)
        merged_prov["include_zebralogic"] = bool(include_zebralogic or ("zebralogic" in summaries))
        metrics_payload: Dict[str, Any] = {
            "run_id": run_id,
            "status": "completed",
            "protocol": cfg.protocol,
            "code_eval_protocol": code_eval_protocol,
            "include_zebralogic": bool(include_zebralogic or ("zebralogic" in summaries)),
            "target_benchmarks": list(expected_benches),
            "eval_harness_version": EVAL_HARNESS_VERSION,
            "core6_eval_hash": core6_eval_hash,
            "zebralogic_eval_hash": zebralogic_eval_hash,
            "eval_hash": eval_hash,
            "spec_hash": eff_spec_hash,
            "training_hash": eff_training_hash,
            "weights_sha256": eff_model_weights_sha256,
            "source_weights_sha256": eff_source_weights_sha256,
            "max_tokens": cfg.max_tokens,
            "macro_avg": macro_avg,
            "macro_avg_all": (sum(all_accs) / len(all_accs)) if all_accs else 0.0,
            "benchmarks": summaries,
            "paired_file": str(paired_path),
            "provenance": merged_prov,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
        metrics_path = out_dir / f"metrics_{run_id}.json"
        tmp_mp = Path(f"{metrics_path}.tmp")
        tmp_mp.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp_mp), str(metrics_path))

        verify_eval_outputs(metrics_path, expected_benchmarks=expected_benches, expected_run_id=run_id)
        eval_verified = True

        # Only write parent-level markers here if run_id IS the parent run itself (never premature multi-lambda variant!)
        if provenance_dir is not None and Path(provenance_dir).name == run_id:
            write_eval_and_verified_markers(
                provenance_dir,
                run_id=run_id,
                metrics_path=metrics_path,
                paired_path=paired_path,
                provenance=merged_prov,
                expected_benchmarks=expected_benches,
            )
        if partial_file.exists():
            partial_file.unlink()
        return metrics_payload
    finally:
        if cleanup_model_dir and owned_ephemeral_export and eval_verified and model_dir.exists():
            shutil.rmtree(model_dir, ignore_errors=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Subprocess-isolated Trajectory Generator for neo_modern")
    p.add_argument("--mode", required=True, choices=["self_kd", "teacher"])
    p.add_argument("--model", required=True)
    p.add_argument("--output_path", required=True)
    p.add_argument("--source_train_jsonl", default=None)
    p.add_argument("--dataset_tag", default=None)
    p.add_argument("--probe_tag", default=None)
    p.add_argument("--train_out_jsonl", default=None)
    p.add_argument("--probe_out_jsonl", default=None)
    p.add_argument("--expected_count", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--total_samples", type=int, default=10000)
    p.add_argument("--probe_samples", type=int, default=64)
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    cli_args = p.parse_args()
    if cli_args.mode == "self_kd":
        if not cli_args.source_train_jsonl:
            raise SystemExit("--source_train_jsonl is required for --mode self_kd")
        res = generate_self_kd_trajectories(
            cli_args.source_train_jsonl,
            cli_args.output_path,
            student_model=cli_args.model,
            dataset_tag=cli_args.dataset_tag or "self_kd_orig_1p7b_10k",
            expected_count=cli_args.expected_count,
            seed=cli_args.seed,
            tensor_parallel_size=cli_args.tensor_parallel_size,
        )
    else:
        res = generate_teacher_trajectories_vllm(
            cli_args.output_path,
            teacher_model=cli_args.model,
            dataset_tag=cli_args.dataset_tag,
            probe_tag=cli_args.probe_tag,
            train_output_jsonl=cli_args.train_out_jsonl,
            probe_output_jsonl=cli_args.probe_out_jsonl,
            total_samples=(cli_args.expected_count or cli_args.total_samples),
            probe_samples=cli_args.probe_samples,
            seed=cli_args.seed,
            tensor_parallel_size=cli_args.tensor_parallel_size,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
