#!/usr/bin/env python3
"""Deterministic statistical compiler, paired asset recoverer, blind selector, and Stage-1/Stage-2 hypothesis verifier."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore

    _HAS_NP = True
except ImportError:
    np = None  # type: ignore
    _HAS_NP = False

BENCH_ORDER = ("mmlu", "arc_challenge", "gsm8k", "math500", "humaneval_plus", "mbpp_plus")
CODE_BENCHES = ("humaneval_plus", "mbpp_plus")
EXPECTED_CODE_ITEMS = {"humaneval_plus": 164, "mbpp_plus": 378}
DEFAULT_BLIND_PREFIXES = ("s2_", "s2a_", "s2b_", "s2c_", "s2d1_", "s2d2_", "s2d3_")
DEFAULT_STAGE1_ROOT = "/Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/results_stage1"
DEFAULT_STAGE2_ROOT = "/Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/results_stage2"
BENCH_LABELS = {
    "mmlu": "MMLU",
    "arc_challenge": "ARC-C",
    "gsm8k": "GSM8K",
    "math500": "MATH-500",
    "humaneval_plus": "HumanEval+",
    "mbpp_plus": "MBPP+",
    "zebralogic": "ZebraLogic-CSP-500",
}
LRS = ("2e-5", "7e-5", "2e-4", "6e-4")


def _require_numpy(context: str) -> None:
    if not _HAS_NP or np is None:
        raise RuntimeError(f"NumPy is required for {context}; refusing silent fallback.")


def _esc_md(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _fmt_pct(val: Optional[float]) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val * 100.0:.2f}%"


def _fmt_pp(val: Optional[float], base: Optional[float]) -> str:
    if val is None or base is None or not (math.isfinite(val) and math.isfinite(base)):
        return "—"
    diff = (val - base) * 100.0
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.2f} pp"


def _fmt_num(val: Optional[float], digits: int = 4) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:.{digits}f}"


def _fmt_lr(val: Optional[float]) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return format(val, ".15g")


def _fmt_p(p: Optional[float]) -> str:
    if p is None or not math.isfinite(p):
        return "—"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan")
    mu = sum(vals) / n
    if n == 1:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in vals) / (n - 1)
    return mu, math.sqrt(var)


def _ranks(vals: Sequence[float]) -> List[float]:
    idxed = sorted(enumerate(vals), key=lambda kv: kv[1])
    out = [0.0] * len(vals)
    i = 0
    while i < len(idxed):
        j = i
        while j + 1 < len(idxed) and idxed[j + 1][1] == idxed[i][1]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            out[idxed[k][0]] = avg_r
        i = j + 1
    return out


def _pearson(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return float("nan")
    if any(not math.isfinite(a) or not math.isfinite(b) for a, b in zip(x, y)):
        return float("nan")
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return (num / den) if den > 1e-12 else float("nan")


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return float("nan")
    if any(not math.isfinite(a) or not math.isfinite(b) for a, b in zip(x, y)):
        return float("nan")
    return _pearson(_ranks(x), _ranks(y))


def _partial_spearman(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> float:
    if not (len(x) == len(y) == len(z)) or len(x) < 4:
        return float("nan")
    if any(not math.isfinite(a) or not math.isfinite(b) or not math.isfinite(c) for a, b, c in zip(x, y, z)):
        return float("nan")
    rx, ry, rz = _ranks(x), _ranks(y), _ranks(z)
    mz = sum(rz) / len(rz)
    var_z = sum((zi - mz) ** 2 for zi in rz)
    if var_z <= 1e-12:
        return float("nan")

    def _resid(rv: Sequence[float]) -> List[float]:
        mv = sum(rv) / len(rv)
        slope = sum((zi - mz) * (vi - mv) for zi, vi in zip(rz, rv)) / var_z
        return [vi - mv - slope * (zi - mz) for zi, vi in zip(rz, rv)]

    return _pearson(_resid(rx), _resid(ry))


def _poly_fit_r2(x: Sequence[float], y: Sequence[float], degree: int = 1) -> Dict[str, Any]:
    n = len(x)
    if n <= degree:
        return {"coeffs": [], "r2": float("nan"), "n": n}
    m = degree + 1
    A = [[0.0] * m for _ in range(m)]
    b = [0.0] * m
    for xi, yi in zip(x, y):
        pows = [xi**k for k in range(2 * degree + 1)]
        for r in range(m):
            b[r] += pows[r] * yi
            for c in range(m):
                A[r][c] += pows[r + c]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        b[col], b[piv] = b[piv], b[col]
        if abs(A[col][col]) < 1e-15:
            return {"coeffs": [], "r2": float("nan"), "n": n}
        for r in range(col + 1, m):
            fac = A[r][col] / A[col][col]
            b[r] -= fac * b[col]
            for c in range(col, m):
                A[r][c] -= fac * A[col][c]
    coeffs = [0.0] * m
    for r in range(m - 1, -1, -1):
        coeffs[r] = (b[r] - sum(A[r][c] * coeffs[c] for c in range(r + 1, m))) / A[r][r]

    my = sum(y) / n
    ss_tot = sum((yi - my) ** 2 for yi in y)
    ss_res = sum((yi - sum(coeffs[k] * (xi**k) for k in range(m))) ** 2 for xi, yi in zip(x, y))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-15 else float("nan")
    return {"coeffs": coeffs, "r2": r2, "n": n}


def _topk_hit(pred: Sequence[float], true: Sequence[float], k: int = 3, *, lower_is_better: bool = False) -> float:
    if len(pred) != len(true) or len(pred) < k:
        return float("nan")
    p_top = set(sorted(range(len(pred)), key=lambda i: pred[i], reverse=not lower_is_better)[:k])
    t_top = set(sorted(range(len(true)), key=lambda i: true[i], reverse=True)[:k])
    return len(p_top & t_top) / float(k)


def _regret_at_k(pred: Sequence[float], true: Sequence[float], k: int = 1, *, lower_is_better: bool = False) -> float:
    if len(pred) != len(true) or len(pred) < k:
        return float("nan")
    sel_idx = sorted(range(len(pred)), key=lambda i: pred[i], reverse=not lower_is_better)[:k]
    return max(true) - max(true[i] for i in sel_idx)


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdefABCDEF" for c in val)


def _is_valid_id_hash(val: Any, *, min_len: int = 16, allow_eval_only_tag: bool = False) -> bool:
    """Validate 16-char or 64-char lowercase hex spec_hash / training_hash (aligned with train_kd.py[:16] & orchestrator.py)."""
    if not isinstance(val, str):
        return False
    s = val.strip()
    if allow_eval_only_tag and s == "eval_only_hf_repo":
        return True
    return len(s) >= min_len and all(c in "0123456789abcdef" for c in s)


def _is_stage2_run_id(rid: str) -> bool:
    return str(rid).startswith(("s2_", "s2a_", "s2b_", "s2c_", "s2d", "s2eval_"))


def _holm_bonferroni(
    pvals: Sequence[Optional[float]],
    *,
    m_total: Optional[int] = None,
) -> List[Optional[float]]:
    valid = [(i, p) for i, p in enumerate(pvals) if p is not None and math.isfinite(p)]
    out: List[Optional[float]] = [None] * len(pvals)
    if not valid:
        return out
    m = max(len(valid), int(m_total)) if m_total is not None else len(valid)
    valid.sort(key=lambda kv: kv[1])
    running_max = 0.0
    for rank_idx, (orig_i, pv) in enumerate(valid):
        adj = min(1.0, (m - rank_idx) * pv)
        running_max = max(running_max, adj)
        out[orig_i] = running_max
    return out


def _bh_fdr(pvals: Sequence[Optional[float]]) -> List[Optional[float]]:
    valid = [(i, p) for i, p in enumerate(pvals) if p is not None and math.isfinite(p)]
    out: List[Optional[float]] = [None] * len(pvals)
    if not valid:
        return out
    m = len(valid)
    valid.sort(key=lambda kv: kv[1])
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_i, pv = valid[rank_idx]
        q = min(1.0, (m / float(rank_idx + 1)) * pv)
        running_min = min(running_min, q)
        out[orig_i] = running_min
    return out


def _read_paired_records(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    if path.suffix == ".zst":
        raw = subprocess.check_output(["zstd", "-dc", str(path)]).decode("utf-8")
    elif path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as gf:
            raw = gf.read()
    else:
        raw = path.read_text(encoding="utf-8")
    by_b: Dict[str, List[Dict[str, Any]]] = {}
    for ln in raw.splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        b = str(row["benchmark"])
        by_b.setdefault(b, []).append(row)
    return by_b


def _write_paired_zst(records: Sequence[Dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = ("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n").encode("utf-8")
    compressed = subprocess.check_output(["zstd", "-6", "-q", "-c"], input=payload)
    tmp = out_path.parent / (out_path.name + ".tmp")
    tmp.write_bytes(compressed)
    tmp.replace(out_path)


def _validate_benchmark_rows(rows: Sequence[Dict[str, Any]]) -> Tuple[int, float]:
    """Require non-empty unique item IDs and finite binary correctness."""
    seen_ids = set()
    hits = 0.0
    for r in rows:
        item_id = str(r.get("id") or "").strip()
        if not item_id or item_id in seen_ids:
            raise ValueError(f"Invalid or duplicate item_id in paired record: {item_id!r}")
        seen_ids.add(item_id)
        val = float(r["correct"])
        if not math.isfinite(val) or val not in (0.0, 1.0):
            raise ValueError(f"Non-binary/non-finite correctness {val} for id={item_id}")
        hits += val
    return len(rows), hits


def _resolve_manifest_and_config(
    run_meta: Dict[str, Any],
    linked_manifest: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    prov = run_meta.get("provenance") or {}
    tm = (
        prov.get("train_manifest")
        or run_meta.get("train_manifest")
        or linked_manifest
        or (run_meta if "amplitude_metrics" in run_meta else {})
    )
    cfg = tm.get("config") or {}
    return tm, cfg


def _expected_benches_for_run(
    run_meta: Dict[str, Any],
    linked_manifest: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[str, ...]]:
    """Determine required benchmark tuple strictly: explicit `target_benchmarks` first, else 2-bench/7-bench/6-bench."""
    benches = run_meta.get("benchmarks") or {}
    prov = run_meta.get("provenance") or {}
    tm, cfg = _resolve_manifest_and_config(run_meta, linked_manifest=linked_manifest)
    target_benches = (
        run_meta.get("target_benchmarks")
        or prov.get("target_benchmarks")
        or cfg.get("target_benchmarks")
        or tm.get("target_benchmarks")
    )
    if target_benches is not None and len(target_benches) > 0:
        return tuple(str(x) for x in target_benches)

    code_proto = str(run_meta.get("code_eval_protocol") or cfg.get("code_eval_protocol") or prov.get("code_eval_protocol") or "")

    is_code_only = (
        (
            bool(code_proto)
            and code_proto != "P0_default"
            and not any(b in benches for b in ("mmlu", "arc_challenge", "gsm8k", "math500", "zebralogic"))
        )
        or (len(benches) > 0 and set(benches.keys()) <= set(CODE_BENCHES) and not bool(cfg.get("include_zebralogic")))
    )
    if is_code_only:
        return CODE_BENCHES

    include_zebra = bool(
        run_meta.get("include_zebralogic")
        or cfg.get("include_zebralogic")
        or tm.get("include_zebralogic")
        or run_meta.get("zebralogic_eval_hash")
        or prov.get("zebralogic_eval_hash")
        or ("zebralogic" in benches)
    )
    if include_zebra:
        return BENCH_ORDER + ("zebralogic",)

    if all(b in benches for b in BENCH_ORDER):
        return BENCH_ORDER
    return None


def _verify_paired_matches_metrics(
    loaded: Dict[str, List[Dict[str, Any]]],
    run_meta: Dict[str, Any],
    linked_manifest: Optional[Dict[str, Any]] = None,
) -> bool:
    """Strict 0-item-tolerance verification for 6-bench, 7-bench (w/ ZebraLogic), or 2-bench code protocol."""
    req = _expected_benches_for_run(run_meta, linked_manifest=linked_manifest)
    if req is None:
        return False
    benches = run_meta.get("benchmarks") or {}
    if set(benches.keys()) != set(req) or set(loaded.keys()) != set(req):
        return False
    prov = run_meta.get("provenance") or {}
    tm, cfg = _resolve_manifest_and_config(run_meta, linked_manifest=linked_manifest)

    if req == CODE_BENCHES:
        limit_raw = (
            run_meta.get("limit_per_benchmark")
            or cfg.get("limit_per_benchmark")
            or tm.get("limit_per_benchmark")
            or prov.get("limit_per_benchmark")
        )
        if limit_raw is None or int(limit_raw) >= 378:
            for cb, exp_n in EXPECTED_CODE_ITEMS.items():
                if int((benches.get(cb) or {}).get("n_items") or -1) != exp_n:
                    return False

    for b in req:
        if b not in loaded:
            return False
        b_meta = benches.get(b)
        if not b_meta:
            return False
        rows = loaded[b]
        n_expected = int(b_meta["n_items"])
        try:
            n_got, hits_paired = _validate_benchmark_rows(rows)
        except Exception:
            return False
        if n_got != n_expected:
            return False
        acc_expected = float(b_meta.get("accuracy", b_meta.get("puzzle_exact_acc", 0.0)))
        hits_expected = acc_expected * n_expected
        if abs(hits_paired - hits_expected) > 1e-4:
            return False
    return True


def _paired_summary_tuple(loaded: Dict[str, List[Dict[str, Any]]], req: Tuple[str, ...] = BENCH_ORDER) -> Optional[Tuple[Tuple[int, int], ...]]:
    if any(b not in loaded for b in req):
        return None
    sig = []
    for b in req:
        try:
            n_it, hits_f = _validate_benchmark_rows(loaded[b])
        except Exception:
            return None
        sig.append((n_it, int(round(hits_f))))
    return tuple(sig)


def _run_summary_tuple(run_meta: Dict[str, Any], req: Tuple[str, ...] = BENCH_ORDER) -> Optional[Tuple[Tuple[int, int], ...]]:
    benches = run_meta.get("benchmarks") or {}
    if any(b not in benches for b in req):
        return None
    sig = []
    for b in req:
        n_it = int(benches[b]["n_items"])
        hits = int(round(float(benches[b]["accuracy"]) * n_it))
        sig.append((n_it, hits))
    return tuple(sig)


def recover_historical_paired_assets(
    results_root: Path,
    runs: Dict[str, Dict[str, Any]],
    train_manifests: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Path], Dict[str, Any]]:
    recovered_dir = results_root / "recovered_paired"
    recovered_from_partial: List[str] = []
    recovered_from_lam0: List[str] = []
    ambiguous_lam0_skipped: List[str] = []
    tm_map = train_manifests or {}

    sig_to_rids: Dict[Tuple[Tuple[int, int], ...], List[str]] = {}
    for rid, rm in runs.items():
        sg = _run_summary_tuple(rm, BENCH_ORDER)
        if sg is not None:
            sig_to_rids.setdefault(sg, []).append(rid)

    verified_paths: Dict[str, Path] = {}

    raw_paired = sorted(results_root.rglob("paired_*.jsonl*"))
    cand_by_stem: Dict[str, List[Tuple[float, Path]]] = {}
    for p in raw_paired:
        if "recovered_paired" in p.parts:
            continue
        nm = p.name
        if nm.endswith(".jsonl.zst"):
            stem = nm[len("paired_") : -len(".jsonl.zst")]
        elif nm.endswith(".jsonl.gz"):
            stem = nm[len("paired_") : -len(".jsonl.gz")]
        else:
            continue
        cand_by_stem.setdefault(stem, []).append((float(p.stat().st_mtime), p))

    for stem, cands in sorted(cand_by_stem.items()):
        cands.sort(key=lambda kv: (kv[0], str(kv[1])), reverse=True)
        for _, p in cands:
            try:
                loaded = _read_paired_records(p)
            except Exception:
                continue
            if stem in runs and stem not in verified_paths and _verify_paired_matches_metrics(loaded, runs[stem], linked_manifest=tm_map.get(stem)):
                verified_paths[stem] = p
                continue
            psig = _paired_summary_tuple(loaded, BENCH_ORDER)
            if psig is not None and stem.endswith("_lam0"):
                pref = stem + "."
                matching_rids = [cr for cr in sig_to_rids.get(psig, []) if cr.startswith(pref)]
                if len(matching_rids) > 1:
                    ambiguous_lam0_skipped.append(f"{p.relative_to(results_root)} -> {matching_rids}")
                elif len(matching_rids) == 1:
                    cand_rid = matching_rids[0]
                    if cand_rid not in verified_paths:
                        out_p = recovered_dir / f"paired_{cand_rid}.jsonl.zst"
                        if not out_p.exists():
                            flat = [dict(r, benchmark=b) for b in BENCH_ORDER for r in loaded[b]]
                            _write_paired_zst(flat, out_p)
                        verified_paths[cand_rid] = out_p
                        recovered_from_lam0.append(f"{cand_rid} <- {p.relative_to(results_root)}")

    partial_cands: Dict[str, List[Tuple[float, Path]]] = {}
    for p in sorted(results_root.rglob("*partial*.json")):
        if p.name.startswith("_summary_") or p.stat().st_size < 100_000:
            continue
        partial_cands.setdefault(p.name, []).append((float(p.stat().st_mtime), p))

    all_partials = sorted(
        (p for plist in partial_cands.values() for _, p in plist),
        key=lambda pp: (-pp.stat().st_size, str(pp)),
    )
    for p in all_partials:
        try:
            pd = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rid = str(pd.get("run_id") or "")
        if not rid or rid not in runs or rid in verified_paths:
            continue
        pb = pd.get("paired_by_benchmark") or {}
        if any(b not in pb for b in BENCH_ORDER):
            continue
        loaded = {b: pb[b] for b in BENCH_ORDER}
        if not _verify_paired_matches_metrics(loaded, runs[rid], linked_manifest=tm_map.get(rid)):
            continue
        out_p = recovered_dir / f"paired_{rid}.jsonl.zst"
        if not out_p.exists():
            flat = [dict(r, benchmark=b) for b in BENCH_ORDER for r in loaded[b]]
            _write_paired_zst(flat, out_p)
        verified_paths[rid] = out_p
        recovered_from_partial.append(f"{rid} <- {p.relative_to(results_root)}")

    if recovered_dir.is_dir():
        for p in sorted(recovered_dir.glob("paired_*.jsonl.zst")):
            rid = p.name[len("paired_") : -len(".jsonl.zst")]
            if rid in runs and rid not in verified_paths:
                try:
                    loaded = _read_paired_records(p)
                    if _verify_paired_matches_metrics(loaded, runs[rid], linked_manifest=tm_map.get(rid)):
                        verified_paths[rid] = p
                except Exception:
                    pass

    recovery_info = {
        "verified_paired_count": len(verified_paths),
        "recovered_from_partial": sorted(set(recovered_from_partial)),
        "recovered_from_lam0": sorted(set(recovered_from_lam0)),
        "ambiguous_lam0_skipped": sorted(set(ambiguous_lam0_skipped)),
    }
    return verified_paths, recovery_info


def paired_bootstrap_macro_and_benchmarks(
    paired_a: Dict[str, List[Dict[str, Any]]],
    paired_b: Dict[str, List[Dict[str, Any]]],
    *,
    num_resamples: int = 20000,
    seed: int = 42,
    bench_subset: Sequence[str] = BENCH_ORDER,
) -> Dict[str, Any]:
    _require_numpy("paired_bootstrap_macro_and_benchmarks")
    benches = [b for b in bench_subset if b in paired_a and b in paired_b]
    if len(benches) != len(bench_subset):
        raise ValueError(f"Incomplete benchmarks for paired bootstrap: expected {bench_subset}, got {benches}")

    aligned_diffs: Dict[str, List[float]] = {}
    obs_a: Dict[str, float] = {}
    obs_b: Dict[str, float] = {}

    for b in benches:
        _validate_benchmark_rows(paired_a[b])
        _validate_benchmark_rows(paired_b[b])
        map_a = {str(r["id"]).strip(): float(r["correct"]) for r in paired_a[b]}
        map_b = {str(r["id"]).strip(): float(r["correct"]) for r in paired_b[b]}
        if set(map_a.keys()) != set(map_b.keys()):
            raise ValueError(f"Mismatched item ID sets in {b}: {len(map_a)} vs {len(map_b)}")
        ordered_ids = [str(r["id"]).strip() for r in paired_a[b]]
        sa = [map_a[i] for i in ordered_ids]
        sb = [map_b[i] for i in ordered_ids]
        aligned_diffs[b] = [x - y for x, y in zip(sa, sb)]
        obs_a[b] = sum(sa) / len(sa)
        obs_b[b] = sum(sb) / len(sb)

    n_b = len(aligned_diffs)
    per_bench: Dict[str, Dict[str, float]] = {}
    rng = np.random.default_rng(seed)
    macro_boot = np.zeros(num_resamples, dtype=np.float64)
    macro_null = np.zeros(num_resamples, dtype=np.float64)

    for b, d_list in aligned_diffs.items():
        d_arr = np.asarray(d_list, dtype=np.float64)
        n = len(d_list)
        obs_d = float(d_arr.mean())
        n_neg = int(np.sum(d_arr == -1.0))
        n_zero = int(np.sum(d_arr == 0.0))
        n_pos = int(np.sum(d_arr == 1.0))
        probs = np.array([n_neg / n, n_zero / n, n_pos / n], dtype=np.float64)
        counts = rng.multinomial(n, probs, size=num_resamples)
        b_boot = (counts[:, 2] - counts[:, 0]) / float(n)
        k_nonzero = n_neg + n_pos
        if k_nonzero > 0:
            pos_flips = rng.binomial(k_nonzero, 0.5, size=num_resamples)
            b_null = (2.0 * pos_flips - k_nonzero) / float(n)
        else:
            b_null = np.zeros(num_resamples, dtype=np.float64)

        macro_boot += b_boot / n_b
        macro_null += b_null / n_b
        ci_low = float(np.quantile(b_boot, 0.025))
        ci_high = float(np.quantile(b_boot, 0.975))
        hits = int(np.sum(np.abs(b_null) >= abs(obs_d) - 1e-12))
        p_val = (hits + 1) / float(num_resamples + 1)
        per_bench[b] = {
            "n": float(n),
            "mean_a": obs_a[b],
            "mean_b": obs_b[b],
            "diff": obs_d,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "p_value": p_val,
        }

    macro_a = sum(obs_a.values()) / n_b
    macro_b = sum(obs_b.values()) / n_b
    obs_macro_diff = macro_a - macro_b
    m_ci_low = float(np.quantile(macro_boot, 0.025))
    m_ci_high = float(np.quantile(macro_boot, 0.975))
    m_hits = int(np.sum(np.abs(macro_null) >= abs(obs_macro_diff) - 1e-12))
    m_pval = (m_hits + 1) / float(num_resamples + 1)

    return {
        "num_resamples": num_resamples,
        "macro": {
            "mean_a": macro_a,
            "mean_b": macro_b,
            "diff": obs_macro_diff,
            "ci_low": m_ci_low,
            "ci_high": m_ci_high,
            "p_value": m_pval,
        },
        "benchmarks": per_bench,
    }


def joint_seed_item_bootstrap(
    paired_seeds: Sequence[Dict[str, List[Dict[str, Any]]]],
    paired_base: Any,
    *,
    num_resamples: int = 20000,
    seed: int = 123,
    eq_margin: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Exact joint (n_seeds x items) stratified bootstrap + conditional paired sign-randomization test.
    Supports either:
      - `paired_base` as a single benchmark dict (3-Seed arm vs single Orig/baseline), OR
      - `paired_base` as a sequence of length `len(paired_seeds)` (seed-aligned 3-Seed A vs 3-Seed B).
    """
    _require_numpy("joint_seed_item_bootstrap")
    if not paired_seeds:
        raise ValueError("paired_seeds must not be empty")
    n_seeds = len(paired_seeds)
    if isinstance(paired_base, (list, tuple)):
        if len(paired_base) != n_seeds:
            raise ValueError(f"Seed count mismatch: {n_seeds} vs {len(paired_base)}")
        base_list = list(paired_base)
    else:
        base_list = [paired_base] * n_seeds

    rng = np.random.default_rng(seed)

    seed_draws = rng.integers(0, n_seeds, size=(num_resamples, n_seeds))
    # Weight matrix [R, S]: fraction of times each seed s was drawn in resample r
    seed_weights = np.zeros((num_resamples, n_seeds), dtype=np.float64)
    for k in range(n_seeds):
        np.add.at(seed_weights, (np.arange(num_resamples), seed_draws[:, k]), 1.0)
    seed_weights /= float(n_seeds)

    macro_boot = np.zeros(num_resamples, dtype=np.float64)
    macro_null = np.zeros(num_resamples, dtype=np.float64)
    per_bench: Dict[str, Dict[str, float]] = {}

    for b in BENCH_ORDER:
        _validate_benchmark_rows(base_list[0][b])
        ordered_ids = [str(r["id"]).strip() for r in base_list[0][b]]
        id_set0 = set(ordered_ids)
        n = len(ordered_ids)
        cols = []
        means_a_s = []
        means_b_s = []
        for ps, pb in zip(paired_seeds, base_list):
            _validate_benchmark_rows(ps[b])
            _validate_benchmark_rows(pb[b])
            ms = {str(r["id"]).strip(): float(r["correct"]) for r in ps[b]}
            mb = {str(r["id"]).strip(): float(r["correct"]) for r in pb[b]}
            if set(ms.keys()) != id_set0 or set(mb.keys()) != id_set0:
                raise ValueError(f"Seed/base item mismatch in {b}")
            arr_a = np.array([ms[i] for i in ordered_ids], dtype=np.float64)
            arr_b = np.array([mb[i] for i in ordered_ids], dtype=np.float64)
            means_a_s.append(float(arr_a.mean()))
            means_b_s.append(float(arr_b.mean()))
            cols.append(arr_a - arr_b)
        mat = np.stack(cols, axis=1)  # [N, S]

        # Group items by exact S-tuple (d_0, ..., d_{S-1}) for exact paired joint multinomial sampling
        uniq_vecs, inv_idx, tup_counts = np.unique(mat, axis=0, return_inverse=True, return_counts=True)
        tup_probs = tup_counts.astype(np.float64) / float(n)
        boot_counts = rng.multinomial(n, tup_probs, size=num_resamples).astype(np.float64)  # [R, K]
        seed_means_boot = (boot_counts @ uniq_vecs) / float(n)  # [R, S]
        b_boot = np.sum(seed_weights * seed_means_boot, axis=1)  # [R]

        # Conditional sign-randomization test (fixing the observed S seeds, flipping each item's sign jointly)
        tup_avg_diffs = uniq_vecs.mean(axis=1)  # [K]
        b_null = np.zeros(num_resamples, dtype=np.float64)
        for k_idx, cnt_k in enumerate(tup_counts):
            if tup_avg_diffs[k_idx] == 0.0:
                continue
            pos_k = rng.binomial(int(cnt_k), 0.5, size=num_resamples).astype(np.float64)
            b_null += ((2.0 * pos_k - float(cnt_k)) * tup_avg_diffs[k_idx]) / float(n)

        obs_d = float(mat.mean())
        macro_boot += b_boot / len(BENCH_ORDER)
        macro_null += b_null / len(BENCH_ORDER)
        hits = int(np.sum(np.abs(b_null) >= abs(obs_d) - 1e-12))
        per_bench[b] = {
            "n": float(n),
            "mean_a": sum(means_a_s) / n_seeds,
            "mean_b": sum(means_b_s) / n_seeds,
            "obs_diff": obs_d,
            "ci_low": float(np.quantile(b_boot, 0.025)),
            "ci_high": float(np.quantile(b_boot, 0.975)),
            "p_cond": (hits + 1) / float(num_resamples + 1),
        }

    b_keys = list(BENCH_ORDER)
    q_vals = _bh_fdr([per_bench[k]["p_cond"] for k in b_keys])
    for k, qv in zip(b_keys, q_vals):
        per_bench[k]["q_bh"] = float(qv) if qv is not None else float("nan")

    obs_macro = sum(per_bench[b]["obs_diff"] for b in BENCH_ORDER) / len(BENCH_ORDER)
    macro_a = sum(per_bench[b]["mean_a"] for b in BENCH_ORDER) / len(BENCH_ORDER)
    macro_b = sum(per_bench[b]["mean_b"] for b in BENCH_ORDER) / len(BENCH_ORDER)
    ci_low = float(np.quantile(macro_boot, 0.025))
    ci_high = float(np.quantile(macro_boot, 0.975))
    m_hits = int(np.sum(np.abs(macro_null) >= abs(obs_macro) - 1e-12))
    out: Dict[str, Any] = {
        "n_seeds": n_seeds,
        "num_resamples": num_resamples,
        "mean_a": macro_a,
        "mean_b": macro_b,
        "obs_macro_diff": obs_macro,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_cond": (m_hits + 1) / float(num_resamples + 1),
        "benchmarks": per_bench,
    }
    if eq_margin is not None:
        out["eq_margin"] = eq_margin
        out["within_eq_margin"] = (ci_low >= -eq_margin and ci_high <= eq_margin)
    return out


def _extract_amplitude_from_manifest(
    run_meta: Dict[str, Any],
    linked_manifest: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, float]]:
    tm, cfg = _resolve_manifest_and_config(run_meta, linked_manifest=linked_manifest)
    amp = tm.get("amplitude_metrics") or {}
    if not amp:
        return None
    rank_raw = cfg.get("lora_rank")
    if rank_raw is None:
        rank_raw = tm.get("lora_rank")
    if rank_raw is None:
        rank_raw = amp.get("rank", 0)
    rank_val = float(rank_raw or 0.0)

    s_raw = amp.get("scaling_s", amp.get("s_r"))
    if s_raw is None:
        return None
    s_val = float(s_raw)

    eff_raw = amp.get("effective_lr", tm.get("effective_lr", cfg.get("learning_rate")))
    if eff_raw is None:
        return None
    eff_lr = float(eff_raw)

    u0_raw = amp.get("u0_s_eta")
    u_half_raw = amp.get("u05_sqrtr_s_eta")
    u1_raw = amp.get("u1_r_s_eta")
    u0 = float(u0_raw) if u0_raw is not None else s_val * eff_lr
    u_half = float(u_half_raw) if u_half_raw is not None else math.sqrt(max(rank_val, 0.0)) * s_val * eff_lr
    u1 = float(u1_raw) if u1_raw is not None else rank_val * s_val * eff_lr
    return {
        "rank": rank_val,
        "s_r": s_val,
        "scaling_s": s_val,
        "effective_lr": eff_lr,
        "u0": u0,
        "u_half": u_half,
        "u1": u1,
    }


def _extract_eval_hash(run_meta: Dict[str, Any], *, strict_stage2: bool = False) -> str:
    prov = run_meta.get("provenance") or {}
    top_eh = run_meta.get("eval_hash")
    prov_eh = prov.get("eval_hash")
    if top_eh and prov_eh and str(top_eh) != str(prov_eh):
        return f"CONFLICT:{top_eh}!={prov_eh}"
    if top_eh or prov_eh:
        return str(top_eh or prov_eh)
    if strict_stage2:
        return "unverified_missing_hash"
    return str(run_meta.get("eval_harness_version") or "legacy_unversioned")


def _get_core6_eval_hash(run_meta: Dict[str, Any], *, strict_stage2: bool = False) -> str:
    """Return shared main-6 protocol hash, flagging top-level vs provenance conflicts and forbidding version-only fallback on Stage-2."""
    prov = run_meta.get("provenance") or {}
    top_c6 = run_meta.get("core6_eval_hash")
    prov_c6 = prov.get("core6_eval_hash")
    if top_c6 and prov_c6 and str(top_c6) != str(prov_c6):
        return f"CONFLICT:{top_c6}!={prov_c6}"
    if top_c6 or prov_c6:
        # Also verify top-level vs provenance eval_hash didn't silently conflict
        eh = _extract_eval_hash(run_meta, strict_stage2=strict_stage2)
        if eh.startswith("CONFLICT:"):
            return eh
        return str(top_c6 or prov_c6)
    return _extract_eval_hash(run_meta, strict_stage2=strict_stage2)


def _get_zebralogic_eval_hash(run_meta: Dict[str, Any], *, strict_stage2: bool = False) -> str:
    prov = run_meta.get("provenance") or {}
    top_zh = run_meta.get("zebralogic_eval_hash")
    prov_zh = prov.get("zebralogic_eval_hash")
    if top_zh and prov_zh and str(top_zh) != str(prov_zh):
        return f"CONFLICT:{top_zh}!={prov_zh}"
    if top_zh or prov_zh:
        return str(top_zh or prov_zh)
    rid = str(run_meta.get("run_id") or "")
    if strict_stage2 or _is_stage2_run_id(rid):
        return "unverified_missing_zebralogic_hash"
    return _extract_eval_hash(run_meta, strict_stage2=False)


def _check_core6_protocol_consistency(
    runs_list: Sequence[Tuple[str, Dict[str, Any]]],
    *,
    allow_eval_hash_mismatch: bool = False,
    context: str = "comparison",
) -> Tuple[bool, str]:
    """
    Verify main-6 protocol equivalence via `_get_core6_eval_hash`, reject top-level vs provenance conflicts,
    forbid fallback to `eval_harness_version` / `legacy_unversioned` on Stage-2 (`s2*`) runs,
    and enforce uniform `eval_hash` within each `(has_zebralogic, code_eval_protocol)` stratum.
    """
    if allow_eval_hash_mismatch or not runs_list:
        return True, ""
    is_s2 = any(_is_stage2_run_id(rid) for rid, _ in runs_list)
    core6_hashes = {_get_core6_eval_hash(rm, strict_stage2=is_s2) for _, rm in runs_list}
    bad_c6 = [h for h in core6_hashes if h.startswith("CONFLICT:") or h in ("legacy_unversioned", "unverified_missing_hash")]
    if bad_c6:
        return False, f"{context}: invalid/conflicting core6_eval_hash {sorted(bad_c6)}"
    if len(core6_hashes) > 1:
        return False, f"{context}: mismatched core6_eval_hash values {sorted(core6_hashes)}"

    strata: Dict[Tuple[bool, str], set] = {}
    for _, rm in runs_list:
        bmap = rm.get("benchmarks") or {}
        key = ("zebralogic" in bmap, str(rm.get("code_eval_protocol") or (rm.get("provenance") or {}).get("code_eval_protocol") or ""))
        eh = _extract_eval_hash(rm, strict_stage2=is_s2)
        if eh.startswith("CONFLICT:") or (is_s2 and eh in ("legacy_unversioned", "unverified_missing_hash")):
            return False, f"{context}: invalid/conflicting eval_hash {eh!r}"
        strata.setdefault(key, set()).add(eh)
    bad_strata = {k: sorted(v) for k, v in strata.items() if len(v) > 1}
    if bad_strata:
        return False, f"{context}: within-stratum eval_hash mismatch {bad_strata}"
    zl_runs = [(rid, rm) for rid, rm in runs_list if "zebralogic" in (rm.get("benchmarks") or {})]
    if zl_runs:
        zl_hashes = {_get_zebralogic_eval_hash(rm, strict_stage2=is_s2) for _, rm in zl_runs}
        bad_zl = [
            h
            for h in zl_hashes
            if h.startswith("CONFLICT:")
            or (is_s2 and h in ("legacy_unversioned", "unverified_missing_hash", "unverified_missing_zebralogic_hash"))
        ]
        if bad_zl or len(zl_hashes) > 1:
            return False, f"{context}: invalid/conflicting zebralogic_eval_hash {sorted(zl_hashes)}"
    return True, ""


def _collect_deduplicated_assets_full(
    results_root: Path,
) -> Tuple[
    Dict[str, Dict[str, Any]],
    Dict[str, List[Dict[str, Any]]],
    Dict[str, Dict[str, Any]],
    Dict[str, Path],
    Dict[str, Any],
    Dict[str, Dict[str, Any]],
]:
    raw_manifest_count = 0
    dataset_sha_by_tag_raw: Dict[str, set] = {}
    dataset_sha_by_rid_raw: Dict[str, set] = {}
    missing_dataset_sha_raw: List[Dict[str, str]] = []
    corrupt_manifests_raw: List[Dict[str, str]] = []
    tm_cands: Dict[str, Tuple[int, int, str, Dict[str, Any]]] = {}
    for mp in sorted(results_root.rglob("train_manifest.json")):
        raw_manifest_count += 1
        rel_mp = str(mp.relative_to(results_root))
        try:
            md = json.loads(mp.read_text(encoding="utf-8"))
            if not isinstance(md, dict):
                raise ValueError("train_manifest.json is not a JSON object")
        except Exception as exc:
            corrupt_manifests_raw.append({"path": rel_mp, "error": str(exc)})
            continue
        rid = str(md.get("run_id") or mp.parent.name)
        dtag = str(md.get("dataset_tag") or (md.get("config") or {}).get("dataset_tag") or "")
        dsha = str(md.get("dataset_sha256") or "").strip()
        if not _is_hex64(dsha):
            missing_dataset_sha_raw.append({"run_id": rid, "dataset_tag": dtag, "path": rel_mp})
        else:
            if dtag:
                dataset_sha_by_tag_raw.setdefault(dtag, set()).add(dsha)
            dataset_sha_by_rid_raw.setdefault(rid, set()).add(dsha)
        t_steps = int(md.get("target_steps") or 0)
        mtime_ns = int(mp.stat().st_mtime_ns)
        cand_tm = (t_steps, mtime_ns, str(mp), md)
        if rid not in tm_cands or cand_tm[:3] > tm_cands[rid][:3]:
            tm_cands[rid] = cand_tm
    train_manifests: Dict[str, Dict[str, Any]] = {rid: v[3] for rid, v in tm_cands.items()}

    tag_conflicts_raw = {k: sorted(v) for k, v in dataset_sha_by_tag_raw.items() if len(v) > 1}
    rid_conflicts_raw = {k: sorted(v) for k, v in dataset_sha_by_rid_raw.items() if len(v) > 1}
    if corrupt_manifests_raw:
        dsha_status = "FAIL"
    elif raw_manifest_count == 0 or missing_dataset_sha_raw or (not dataset_sha_by_tag_raw and not dataset_sha_by_rid_raw):
        dsha_status = "MISSING"
    elif tag_conflicts_raw or rid_conflicts_raw:
        dsha_status = "CONFLICT"
    else:
        dsha_status = "PASS"
    dataset_sha_audit = {
        "status": dsha_status,
        "raw_manifest_count": raw_manifest_count,
        "corrupt_manifest_count": len(corrupt_manifests_raw),
        "corrupt_manifests": corrupt_manifests_raw,
        "missing_dataset_sha_count": len(missing_dataset_sha_raw),
        "missing_dataset_sha_runs": missing_dataset_sha_raw,
        "tag_conflicts": tag_conflicts_raw,
        "run_id_conflicts": rid_conflicts_raw,
    }

    metrics_cands: Dict[str, List[Tuple[int, int, str, int, Path, Dict[str, Any]]]] = {}
    raw_metrics_files = sorted(results_root.rglob("metrics_*.json"))
    for p in raw_metrics_files:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rid = str(d.get("run_id") or p.name[len("metrics_") : -len(".json")])
        benches = d.get("benchmarks") or {}
        is_verified_flag = int(str(d.get("status", "")).lower() in ("ok", "completed", "verified"))
        n_b = len(benches)
        ev_hash = _extract_eval_hash(d)
        mtime_ns = int(p.stat().st_mtime_ns)
        metrics_cands.setdefault(rid, []).append((is_verified_flag, n_b, ev_hash, mtime_ns, p, d))

    runs: Dict[str, Dict[str, Any]] = {}
    conflict_notes: List[Dict[str, Any]] = []
    for rid, cands in sorted(metrics_cands.items()):
        cands.sort(key=lambda t: (t[0], t[1], t[2] != "legacy_unversioned", t[2], t[3], str(t[4])))
        best_v, best_nb, best_eh, best_mt, best_p, best_d = cands[-1]
        distinct = {(t[1], t[2], round(float(t[5].get("macro_avg", 0.0)) * 100.0, 2)) for t in cands}
        if len(distinct) > 1:
            conflict_notes.append(
                {
                    "run_id": rid,
                    "chosen_path": str(best_p.relative_to(results_root)),
                    "chosen_eval_hash": best_eh,
                    "chosen_macro_pct": round(float(best_d.get("macro_avg", 0.0)) * 100.0, 2),
                    "other_versions": sorted(
                        {(round(float(t[5].get("macro_avg", 0.0)) * 100.0, 2), t[1], t[2]) for t in cands[:-1]}
                    ),
                }
            )
        rec = dict(best_d)
        rec["_source_path"] = str(best_p.relative_to(results_root))
        rec["_eval_hash"] = best_eh
        rec["_mtime"] = best_mt
        runs[rid] = rec

    probe_cands: Dict[str, Tuple[int, int, int, List[Dict[str, Any]]]] = {}
    for p in sorted(results_root.rglob("*probe*.jsonl")):
        lines = []
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    lines.append(json.loads(ln))
                except Exception:
                    continue
        if not lines:
            continue
        rid = str(lines[0].get("run_id") or p.parent.name)
        by_step: Dict[int, Dict[str, Any]] = {}
        for r in lines:
            if "step" in r:
                by_step[int(r["step"])] = r
        if not by_step:
            continue
        dedup_steps = [by_step[s] for s in sorted(by_step)]
        cand = (int(dedup_steps[-1]["step"]), len(dedup_steps), int(p.stat().st_mtime_ns), dedup_steps)
        if rid not in probe_cands or cand[:3] > probe_cands[rid][:3]:
            probe_cands[rid] = cand
    probes = {rid: v[3] for rid, v in probe_cands.items()}

    train_audit: Dict[str, Dict[str, Any]] = {}
    for p in sorted(results_root.rglob("train_metrics.jsonl")):
        steps: Dict[int, Dict[str, Any]] = {}
        rid = p.parent.name
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                rid = str(rec.get("run_id") or rid)
                if "step" in rec:
                    steps[int(rec["step"])] = rec
            except Exception:
                continue
        if not steps:
            continue
        max_s = max(steps)
        n_uniq = len(steps)
        last_rec = steps[max_s]
        prev = train_audit.get(rid)
        cand_entry = {
            "run_id": rid,
            "max_step": max_s,
            "unique_steps": n_uniq,
            "last_lr": float(last_rec.get("lr", float("nan"))),
            "last_tokens_sum": sum(float(r.get("train/valid_tokens") or 0.0) for r in steps.values()),
            "total_step_sec": sum(float(r.get("perf/step_sec") or 0.0) for r in steps.values()),
            "path": str(p.relative_to(results_root)),
        }
        if prev is None or (cand_entry["max_step"], cand_entry["unique_steps"]) > (prev["max_step"], prev["unique_steps"]):
            train_audit[rid] = cand_entry

    paired_paths, recovery_info = recover_historical_paired_assets(results_root, runs, train_manifests=train_manifests)

    main_6_complete = sum(1 for r in runs.values() if all(b in (r.get("benchmarks") or {}) for b in BENCH_ORDER))
    ood_zebra_cnt = sum(1 for r in runs.values() if "zebralogic" in (r.get("benchmarks") or {}))
    all_7_expected = 0
    all_7_complete = 0
    incomplete_zebralogic_runs: List[str] = []
    code_diag_cnt = 0
    for rid, r in sorted(runs.items()):
        exp_b = _expected_benches_for_run(r, linked_manifest=train_manifests.get(rid))
        bmap = r.get("benchmarks") or {}
        if exp_b == BENCH_ORDER + ("zebralogic",):
            all_7_expected += 1
            if all(b in bmap for b in exp_b):
                all_7_complete += 1
            else:
                incomplete_zebralogic_runs.append(rid)
        elif exp_b == CODE_BENCHES and all(b in bmap for b in CODE_BENCHES):
            code_diag_cnt += 1

    audit = {
        "total_raw_metrics_files": len(raw_metrics_files),
        "unique_runs": len(runs),
        "all_6_bench_complete": main_6_complete,
        "runs_with_zebralogic": ood_zebra_cnt,
        "all_7_bench_expected": all_7_expected,
        "all_7_bench_complete": all_7_complete,
        "incomplete_zebralogic_runs": incomplete_zebralogic_runs,
        "code_protocol_diagnostic_runs": code_diag_cnt,
        "unique_train_manifests": len(train_manifests),
        "dataset_sha_audit": dataset_sha_audit,
        "unique_probe_traces": len(probes),
        "unique_train_logs": len(train_audit),
        "verified_paired_files": len(paired_paths),
        "recovery_info": recovery_info,
        "version_conflicts_resolved": conflict_notes,
    }
    return runs, probes, train_audit, paired_paths, audit, train_manifests


def collect_deduplicated_assets(
    results_root: Path,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]], Dict[str, Path], Dict[str, Any]]:
    runs, probes, train_audit, paired_paths, audit, _ = _collect_deduplicated_assets_full(results_root)
    return runs, probes, train_audit, paired_paths, audit


def _bench_acc(run: Dict[str, Any], bname: str) -> Optional[float]:
    b = run.get("benchmarks", {}).get(bname)
    if not b or "accuracy" not in b:
        return None
    return float(b["accuracy"])


def _effective_scaling(rule: str, rank: int, ref_rank: int = 64, ref_scaling: float = 2.0) -> float:
    if rule == "alpha_2r":
        return float(ref_scaling)
    if rule == "rslora":
        return float(ref_scaling * math.sqrt(ref_rank / float(rank)))
    if rule == "fixed_alpha":
        return float(ref_scaling * (ref_rank / float(rank)))
    raise ValueError(rule)


def _lookup_t1_skl_lora(runs: Dict[str, Dict[str, Any]], rule: str, rank: int, lr: str, lam: str = "1") -> Optional[Dict[str, Any]]:
    if rank == 64:
        return runs.get(f"t1_skl_alpha2r_r64_lr{lr}_lam{lam}")
    if rule == "alpha_2r":
        return runs.get(f"t1_skl_alpha2r_r{rank}_lr{lr}")
    return runs.get(f"t1_skl_{rule}_r{rank}_lr{lr}")


def _lookup_t1_seqkd_lora(runs: Dict[str, Dict[str, Any]], rule: str, rank: int, lr: str) -> Optional[Dict[str, Any]]:
    if rank == 64:
        return runs.get(f"t1_seqkd_alpha2r_r64_lr{lr}")
    r_tag = rule.replace("_", "")
    return runs.get(f"t1_seqkd_{r_tag}_r{rank}_lr{lr}")


def _relative_cka_extract(step_rec: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], str]:
    if "probe/cka_d25" in step_rec and "probe/cka_d100" in step_rec:
        sv, fv = float(step_rec["probe/cka_d25"]), float(step_rec["probe/cka_d100"])
        if math.isfinite(sv) and math.isfinite(fv):
            return sv, fv, "explicit_d25_d100"
    for sk, fk, tag in (
        ("probe/cka_s7_t9", "probe/cka_s28_t36", "28->36 (Qwen3-1.7B)"),
        ("probe/cka_s9_t9", "probe/cka_s36_t36", "36->36 (Qwen3-4B)"),
        ("probe/cka_s4_t8", "probe/cka_s16_t32", "16->32 (OLMo/Llama-1B)"),
        ("probe/cka_s6_t8", "probe/cka_s24_t32", "24->32 (Qwen3.5-2B)"),
    ):
        if sk in step_rec and fk in step_rec:
            sv, fv = float(step_rec[sk]), float(step_rec[fk])
            if math.isfinite(sv) and math.isfinite(fv):
                return sv, fv, tag
    return None, None, "unknown"


def _render_md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(_esc_md(h) for h in headers) + " |",
        "| " + " | ".join([":---"] + [":---:" if i > 0 else ":---" for i in range(1, len(headers))]) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_esc_md(c) for c in row) + " |")
    return "\n".join(lines)


def _run_to_row(label: str, run: Optional[Dict[str, Any]], orig: Optional[Dict[str, Any]], extra_cols: Sequence[str] = ()) -> List[str]:
    if run is None:
        return [label, *extra_cols, "—", "—", "—", "—", "—", "—", "—", "—"]
    mac = float(run["macro_avg"])
    orig_mac = float(orig["macro_avg"]) if orig is not None else None
    cells = [label, *extra_cols]
    for b in BENCH_ORDER:
        cells.append(_fmt_pct(_bench_acc(run, b)))
    cells.append(_fmt_pct(mac))
    cells.append("0.00 pp (Base)" if run is orig else _fmt_pp(mac, orig_mac))
    return cells


def _summarize_code_failures(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    out = {
        "n": len(rows),
        "passed": 0,
        "syntax_err": 0,
        "indent_err": 0,
        "assert_err": 0,
        "other_err": 0,
        "placeholder_stub": 0,
        "len_trunc": 0,
    }
    for r in rows:
        es = str(r.get("exec_status") or "")
        if es == "passed":
            out["passed"] += 1
        elif es.startswith("SyntaxError"):
            out["syntax_err"] += 1
        elif es.startswith("IndentationError"):
            out["indent_err"] += 1
        elif es.startswith("AssertionError"):
            out["assert_err"] += 1
        else:
            out["other_err"] += 1
        if "Your code here" in str(r.get("parsed_answer") or ""):
            out["placeholder_stub"] += 1
        if r.get("finish_reason") == "length":
            out["len_trunc"] += 1
    return out


# === Pre-Registered Blind Early-Selection Freezing & Scoring ===
BLIND_SELECTORS = (
    ("min_u1", True, "Zero-cost min u_1 = r·s(r)·η"),
    ("min_effective_lr", True, "Zero-cost min effective_lr"),
    ("min_func_drift_kl", True, "Step-100 min D_KL(p_orig || p_theta)"),
    ("min_val_fkl", True, "Step-100 min Val-FKL"),
    ("max_cka_d25", False, "Step-100 max shallow CKA (d25)"),
    ("min_cka_d100", True, "Step-100 min final CKA (d100)"),
)


def _load_authoritative_stage2_specs() -> List[Any]:
    """Read-only load of authoritative Stage-2 registry (`neo_modern.stage2_specs.build_stage2_manifest`)."""
    import sys
    import types

    cand_roots = [
        Path(os.environ["NEO_REPO_ROOT"]) if os.environ.get("NEO_REPO_ROOT") else None,
        Path(__file__).resolve().parents[2],
        Path("/Users/yangrunming/Documents/work_space/LLM-Neo"),
    ]
    for neo_root in cand_roots:
        if neo_root is not None and (neo_root / "neo_modern" / "stage2_specs.py").is_file():
            if str(neo_root) not in sys.path:
                sys.path.insert(0, str(neo_root))
            break
    try:
        from neo_modern.stage2_specs import build_stage2_manifest  # type: ignore

        return list(build_stage2_manifest())
    except ImportError:
        class _Mod(types.ModuleType):
            __path__ = []  # type: ignore[assignment]

            def __getattr__(self, k: str) -> Any:
                if k.startswith("__"):
                    raise AttributeError(k)
                return type(k, (), {}) if k[:1].isupper() else (lambda *a, **kw: None)

        if "torch" not in sys.modules:
            t = _Mod("torch")
            t.bfloat16 = "bf16"  # type: ignore[attr-defined]
            t.float32 = "fp32"  # type: ignore[attr-defined]
            t.float16 = "fp16"  # type: ignore[attr-defined]
            t.no_grad = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
            for sub in (
                "nn",
                "nn.functional",
                "distributed",
                "utils",
                "utils.data",
                "utils.data.distributed",
                "cuda",
                "cuda.amp",
                "optim",
                "optim.lr_scheduler",
            ):
                m = _Mod("torch." + sub)
                sys.modules["torch." + sub] = m
                cur: Any = t
                parts = sub.split(".")
                for part in parts[:-1]:
                    cur = getattr(cur, part)
                setattr(cur, parts[-1], m)
            sys.modules["torch"] = t
        if "neo_modern" not in sys.modules:
            pkg = types.ModuleType("neo_modern")
            pkg.__path__ = [str(neo_root / "neo_modern")]  # type: ignore[attr-defined]
            sys.modules["neo_modern"] = pkg
        from neo_modern.stage2_specs import build_stage2_manifest  # type: ignore

        return list(build_stage2_manifest())


def _parse_blind_prefixes(
    run_prefix: Optional[str] = None,
    run_prefixes: Optional[Sequence[str]] = None,
) -> Tuple[str, ...]:
    if run_prefixes:
        cleaned = tuple(str(x).strip() for x in run_prefixes if str(x).strip())
        if cleaned:
            return cleaned
    if run_prefix and str(run_prefix).strip():
        cleaned = tuple(x.strip() for x in str(run_prefix).split(",") if x.strip())
        if cleaned:
            return cleaned
    return DEFAULT_BLIND_PREFIXES


def freeze_blind_rankings(
    results_root: Path,
    out_json: Path,
    *,
    run_prefix: Optional[str] = None,
    run_prefixes: Optional[Sequence[str]] = None,
    probe_step: int = 100,
    require_probes: bool = True,
    require_train_done: bool = True,
    freeze_at_step: Optional[int] = None,
    expected_count: Optional[int] = None,
    expected_probe_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Scan ONLY `train_manifest.json` + `TRAIN_DONE.json` + `probe_trace.jsonl` (never reading `metrics_*.json`).
    Enforces:
      - `TRAIN_DONE.json` presence & `completed_steps == target_steps` (unless `freeze_at_step` explicitly given,
        in which case step >= `freeze_at_step` is verified),
      - All 6 selector features finite (no NaN / silent candidate shrinkage),
      - Exact `expected_count` when specified,
      - Canonical JSON (`allow_nan=False`) with `candidate_run_ids` + `sha256`.
    """
    active_prefixes = _parse_blind_prefixes(run_prefix, run_prefixes)
    from neo_modern.stage2_specs import build_stage2_manifest

    reg_blind_by_id = {
        s.run_id: s.batch_group for s in build_stage2_manifest(batch_groups=["2D.1", "2D.2"])
    }
    cohort_probe_shas_in_tree: Dict[str, set[str]] = {}
    manifest_candidates_by_rid: Dict[
        str, List[Tuple[Tuple[int, str, str, str, str], Path, Dict[str, Any], Optional[str], Optional[bytes]]]
    ] = {}
    all_manifest_dirs_by_rid: Dict[str, List[Path]] = {}
    for mf_path in sorted(results_root.rglob("train_manifest.json")):
        try:
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rid = str(mf.get("run_id") or mf_path.parent.name)
        reg_grp = reg_blind_by_id.get(rid) or (
            str(mf.get("batch_group") or "") if str(mf.get("batch_group") or "") in ("2D.1", "2D.2") else None
        )
        if reg_grp:
            _tree_psha = str(mf.get("probe_sha256") or "").strip()
            if _tree_psha:
                cohort_probe_shas_in_tree.setdefault(reg_grp, set()).add(_tree_psha)
        if not rid.startswith(active_prefixes):
            continue
        rdir = mf_path.parent
        all_manifest_dirs_by_rid.setdefault(rid, []).append(rdir)
        pt_file = rdir / "probe_trace.jsonl"
        pt_bytes: Optional[bytes] = pt_file.read_bytes() if pt_file.is_file() else None
        pt_sha = hashlib.sha256(pt_bytes).hexdigest() if pt_bytes is not None else ""
        has_full_triple = int(
            (rdir / "TRAIN_DONE.json").is_file()
            and (rdir / "adapter_meta.json").is_file()
            and pt_bytes is not None
            and bool(mf.get("weights_sha256"))
            and bool(mf.get("training_hash"))
        )
        # Outcome-independent, filesystem-mtime-independent deterministic tie-breaker:
        # Prefer complete 3-file + local probe_trace bundles (`has_full_triple == 1`, so sort key `0`),
        # then lexicographically smallest `(training_hash, weights_sha256, probe_trace_sha256, canonical_rel_path)`.
        sort_key = (
            0 if has_full_triple else 1,
            str(mf.get("training_hash") or "~"),
            str(mf.get("weights_sha256") or "~"),
            pt_sha or "~",
            str(mf_path.relative_to(results_root)),
        )
        manifest_candidates_by_rid.setdefault(rid, []).append((sort_key, mf_path, mf, pt_sha or None, pt_bytes))

    manifest_by_rid: Dict[str, Tuple[Optional[str], Optional[bytes], Path, Dict[str, Any]]] = {}
    for rid, cand_list in manifest_candidates_by_rid.items():
        cand_list.sort(key=lambda item: item[0])
        _, best_mf_path, best_mf, best_pt_sha, best_pt_bytes = cand_list[0]
        manifest_by_rid[rid] = (best_pt_sha, best_pt_bytes, best_mf_path, best_mf)

    candidates: Dict[str, Dict[str, Any]] = {}
    candidate_spec_hashes: Dict[str, str] = {}
    candidate_weights_sha256: Dict[str, str] = {}
    candidate_training_hashes: Dict[str, str] = {}
    candidate_probe_trace_sha256: Dict[str, str] = {}
    candidate_probe_sha256: Dict[str, str] = {}
    missing_amp: List[str] = []
    missing_probes: List[str] = []
    incomplete_training: List[str] = []
    nonfinite_features: List[str] = []
    missing_spec_hashes: List[str] = []
    missing_identity_hashes: List[str] = []
    existing_eval_outputs: List[str] = []

    def _add_eval_id(bucket: set[str], raw_id: str) -> None:
        s = str(raw_id or "").strip()
        if not s:
            return
        bucket.add(s)
        if "_lam" in s:
            bucket.add(s.rsplit("_lam", 1)[0])

    existing_eval_ids: set[str] = set()
    for mp_ex in results_root.rglob("metrics_*.json"):
        _add_eval_id(existing_eval_ids, mp_ex.name[len("metrics_") : -len(".json")])
        try:
            m_obj = json.loads(mp_ex.read_text(encoding="utf-8"))
            _add_eval_id(existing_eval_ids, str(m_obj.get("run_id") or ""))
        except Exception:
            pass
    for part_ex in results_root.rglob("*partial*.json"):
        pnm = part_ex.name
        if pnm.endswith(".auth.json"):
            pnm = pnm[: -len(".auth.json")]
        if pnm.startswith("_summary_"):
            pnm = pnm[len("_summary_") :]
        if pnm.endswith("_partial_metrics.json"):
            _add_eval_id(existing_eval_ids, pnm[: -len("_partial_metrics.json")])
        elif pnm.endswith("_partial.json"):
            _add_eval_id(existing_eval_ids, pnm[: -len("_partial.json")])
        elif "_partial_metrics_" in pnm and pnm.endswith(".json"):
            _add_eval_id(existing_eval_ids, pnm.split("_partial_metrics_", 1)[0])
            _add_eval_id(existing_eval_ids, pnm.split("_partial_metrics_", 1)[1][: -len(".json")])
        elif pnm.startswith("partial_metrics_") and pnm.endswith(".json"):
            _add_eval_id(existing_eval_ids, pnm[len("partial_metrics_") : -len(".json")])
        elif pnm.startswith("partial_") and pnm.endswith(".json"):
            _add_eval_id(existing_eval_ids, pnm[len("partial_") : -len(".json")])
        try:
            part_obj = json.loads(part_ex.read_text(encoding="utf-8"))
            if isinstance(part_obj, dict):
                _add_eval_id(existing_eval_ids, str(part_obj.get("run_id") or ""))
        except Exception:
            pass
    for pp_ex in results_root.rglob("paired_*.jsonl*"):
        nm = pp_ex.name[len("paired_") :]
        for suf in (".jsonl.zst", ".jsonl.gz", ".jsonl"):
            if nm.endswith(suf):
                nm = nm[: -len(suf)]
                break
        _add_eval_id(existing_eval_ids, nm)
    for marker_name in ("EVAL_DONE.json", "VERIFIED.json"):
        for mk_p in results_root.rglob(marker_name):
            _add_eval_id(existing_eval_ids, mk_p.parent.name)
            try:
                mk_obj = json.loads(mk_p.read_text(encoding="utf-8"))
                _add_eval_id(existing_eval_ids, str(mk_obj.get("run_id") or ""))
                mk_vars = mk_obj.get("variants")
                if isinstance(mk_vars, dict):
                    for v_key, v_info in mk_vars.items():
                        _add_eval_id(existing_eval_ids, str(v_key))
                        if isinstance(v_info, dict) and v_info.get("run_id"):
                            _add_eval_id(existing_eval_ids, str(v_info.get("run_id")))
                elif isinstance(mk_vars, list):
                    for v_info in mk_vars:
                        if isinstance(v_info, dict) and v_info.get("run_id"):
                            _add_eval_id(existing_eval_ids, str(v_info.get("run_id")))
            except Exception:
                pass

    for rid, (_, _, mf_path, mf) in sorted(manifest_by_rid.items()):
        has_dir_marker = any(
            (d / "EVAL_DONE.json").is_file() or (d / "VERIFIED.json").is_file()
            for d in all_manifest_dirs_by_rid.get(rid, [mf_path.parent])
        )
        if rid in existing_eval_ids or has_dir_marker:
            existing_eval_outputs.append(rid)

    if existing_eval_outputs:
        raise RuntimeError(
            f"Refusing to freeze blind rankings after evaluation outputs already exist for candidate(s): {existing_eval_outputs}"
        )

    from neo_modern.orchestrator import (
        compute_canonical_registered_blind_target_and_hash,
        compute_canonical_spec_amplitude_metrics,
    )
    from neo_modern.scaling import (
        compute_amplitude_matched_lr,
        compute_update_amplitude_metrics,
        resolve_scaling_spec,
    )

    candidate_dataset_sha256: Dict[str, str] = {}
    reg_specs_by_id = {
        s.run_id: s for s in build_stage2_manifest(batch_groups=["2D.1", "2D.2"])
    }
    touched_reg_groups: set[str] = set()
    for _pref_chk in active_prefixes:
        if _pref_chk.startswith("s2d1"):
            touched_reg_groups.add("2D.1")
        if _pref_chk.startswith("s2d2"):
            touched_reg_groups.add("2D.2")
    for _rid_pre, (_, _, _, _mf_pre) in manifest_by_rid.items():
        if _rid_pre in reg_blind_by_id:
            touched_reg_groups.add(reg_blind_by_id[_rid_pre])
        elif str(_mf_pre.get("batch_group") or "") in ("2D.1", "2D.2"):
            touched_reg_groups.add(str(_mf_pre.get("batch_group")))
    if touched_reg_groups:
        if freeze_at_step is not None or not require_train_done:
            raise ValueError(
                f"Registered Stage-2 blind cohort(s) {sorted(touched_reg_groups)} strictly forbid step-level/partial freeze "
                f"(freeze_at_step={freeze_at_step!r}, require_train_done={require_train_done!r}); full completed 3-file bundles are mandatory."
            )
        if type(probe_step) is not int or probe_step != 100:
            raise ValueError(
                f"Registered Stage-2 blind cohort(s) {sorted(touched_reg_groups)} strictly mandate preregistered `probe_step=100` (got {probe_step!r})!"
            )
    for rid, (sel_pt_sha, sel_pt_bytes, mf_path, mf) in sorted(manifest_by_rid.items()):
        if rid in reg_blind_by_id:
            r_grp = reg_blind_by_id[rid]
            touched_reg_groups.add(r_grp)
            req_full_pref = "s2d1_" if r_grp == "2D.1" else "s2d2_"
            if req_full_pref not in active_prefixes:
                raise ValueError(
                    f"Refusing sub-cohort prefix slicing {active_prefixes} on registered Stage-2 {r_grp} candidate {rid!r}; "
                    f"must freeze full cohort prefix {req_full_pref!r}!"
                )
        elif str(mf.get("batch_group") or "") in ("2D.1", "2D.2"):
            touched_reg_groups.add(str(mf.get("batch_group")))
        amp_parsed = _extract_amplitude_from_manifest(mf)
        if amp_parsed is None:
            missing_amp.append(rid)
            continue
        if rid in reg_specs_by_id:
            canon_amp = compute_canonical_spec_amplitude_metrics(reg_specs_by_id[rid])
            exp_u1 = float(canon_amp["u1_r_s_eta"])
            exp_elr = float(canon_amp["effective_lr"])
            if (
                abs(float(amp_parsed["u1"]) - exp_u1) > max(1e-12, 1e-8 * abs(exp_u1))
                or abs(float(amp_parsed["effective_lr"]) - exp_elr) > max(1e-12, 1e-8 * abs(exp_elr))
            ):
                raise ValueError(
                    f"Tampered or inconsistent amplitude_metrics in train_manifest.json for registered candidate {rid!r}: "
                    f"manifest=(u1={amp_parsed['u1']}, lr={amp_parsed['effective_lr']}) != canonical=({exp_u1}, {exp_elr})"
                )
            amp_parsed["u1"] = exp_u1
            amp_parsed["effective_lr"] = exp_elr
        elif isinstance(mf.get("config"), dict) and "parameterization" in mf["config"] and "learning_rate" in mf["config"]:
            _cfg_d = mf["config"]
            _sc = resolve_scaling_spec(
                _cfg_d["parameterization"],
                _cfg_d.get("scaling_rule"),
                lora_rank=int(_cfg_d.get("lora_rank", 64)),
                ref_rank=int(_cfg_d.get("ref_rank", 64)),
                ref_scaling=float(_cfg_d.get("ref_scaling", 2.0)),
            )
            _elr = float(_cfg_d["learning_rate"])
            if _cfg_d.get("amplitude_match_power") is not None and _sc is not None:
                _anc = float(_cfg_d["ref_lr"] if _cfg_d.get("ref_lr") is not None else _cfg_d["learning_rate"])
                _elr = compute_amplitude_matched_lr(
                    int(_cfg_d.get("lora_rank", 64)),
                    _sc.expected_scaling,
                    amplitude_match_power=float(_cfg_d["amplitude_match_power"]),
                    ref_rank=int(_cfg_d.get("ref_rank", 64)),
                    ref_lr=_anc,
                    ref_scaling=float(_cfg_d.get("ref_scaling", 2.0)),
                )
            _exp_u1 = (
                float(compute_update_amplitude_metrics(int(_cfg_d.get("lora_rank", 64)), _sc.expected_scaling, _elr)["u1_r_s_eta"])
                if _sc is not None
                else _elr
            )
            if (
                abs(float(amp_parsed["u1"]) - _exp_u1) > max(1e-12, 1e-8 * abs(_exp_u1))
                or abs(float(amp_parsed["effective_lr"]) - _elr) > max(1e-12, 1e-8 * abs(_elr))
            ):
                raise ValueError(
                    f"Tampered or inconsistent amplitude_metrics vs config in train_manifest.json for {rid!r}: "
                    f"manifest=(u1={amp_parsed['u1']}, lr={amp_parsed['effective_lr']}) != config=({_exp_u1}, {_elr})"
                )
            amp_parsed["u1"] = _exp_u1
            amp_parsed["effective_lr"] = _elr

        # Training completion / step milestone guard
        target_steps = int(mf.get("target_steps") or 0)
        td_path = mf_path.parent / "TRAIN_DONE.json"
        td_obj: Dict[str, Any] = {}
        if freeze_at_step is None:
            if require_train_done:
                if not td_path.is_file():
                    incomplete_training.append(f"{rid}(missing TRAIN_DONE.json)")
                    continue
                try:
                    td_obj = json.loads(td_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    incomplete_training.append(f"{rid}(corrupt TRAIN_DONE.json:{exc})")
                    continue
                if td_obj.get("run_id") and str(td_obj["run_id"]) != rid:
                    incomplete_training.append(f"{rid}(TRAIN_DONE run_id={td_obj['run_id']})")
                    continue
                done_steps = int(td_obj.get("completed_steps", td_obj.get("step", -1)))
                if target_steps <= 0 or done_steps <= 0 or done_steps != target_steps:
                    incomplete_training.append(f"{rid}(completed={done_steps}!=target={target_steps})")
                    continue
                if rid in reg_specs_by_id:
                    exp_reg_steps, _ = compute_canonical_registered_blind_target_and_hash(
                        reg_specs_by_id[rid],
                        str(mf.get("dataset_sha256") or "0" * 64),
                    )
                    if target_steps != exp_reg_steps or done_steps != exp_reg_steps:
                        incomplete_training.append(
                            f"{rid}(premature/non-canonical steps completed={done_steps}, target={target_steps} != approved {exp_reg_steps})"
                        )
                        continue
                    ds_rep = mf.get("dataset_report")
                    if isinstance(ds_rep, dict) and ds_rep.get("kept_examples") is not None:
                        if int(ds_rep["kept_examples"]) != 10000:
                            incomplete_training.append(
                                f"{rid}(dataset kept_examples={ds_rep['kept_examples']} != canonical 10000)"
                            )
                            continue
        else:
            seen_max_step = -1
            for local_step_log in (mf_path.parent / "probe_trace.jsonl", mf_path.parent / "train_metrics.jsonl"):
                if local_step_log.is_file():
                    for ln in local_step_log.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if ln.strip():
                            try:
                                rec_s = json.loads(ln)
                                if not isinstance(rec_s, dict) or rec_s.get("run_id") != rid or type(rec_s.get("step")) is not int:
                                    raise RuntimeError(
                                        f"Contaminated, anonymous, or malformed record in {local_step_log} for {rid}"
                                    )
                                seen_max_step = max(seen_max_step, int(rec_s["step"]))
                            except RuntimeError:
                                raise
                            except Exception as exc_s:
                                raise RuntimeError(f"Malformed JSON line in {local_step_log} for {rid}: {exc_s}") from exc_s
            if seen_max_step < freeze_at_step:
                incomplete_training.append(f"{rid}(max_step={seen_max_step}<freeze_at_step={freeze_at_step})")
                continue

        step_rec = None
        local_probe = mf_path.parent / "probe_trace.jsonl"
        seen_probe_steps: set[int] = set()
        if sel_pt_bytes is not None:
            # Parse strictly from the EXACT immutable in-memory byte snapshot hashed into sel_pt_sha (never a second disk read!),
            # and verify the on-disk file has not mutated concurrently during discovery/parsing!
            if not local_probe.is_file() or hashlib.sha256(local_probe.read_bytes()).hexdigest() != sel_pt_sha:
                raise RuntimeError(
                    f"Concurrent mutation detected on {local_probe} for {rid} during blind freeze!"
                )
            for ln in sel_pt_bytes.decode("utf-8", errors="strict").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except Exception as exc_p:
                    raise RuntimeError(f"Malformed JSON record in {local_probe} for {rid}: {exc_p}") from exc_p
                if not isinstance(rec, dict):
                    raise RuntimeError(f"Non-object JSON record in {local_probe} for {rid}")
                rec_rid = rec.get("run_id")
                if not isinstance(rec_rid, str) or rec_rid.strip() != rid:
                    raise RuntimeError(
                        f"Anonymous or mismatched run_id={rec_rid!r} in {local_probe} (expected exact {rid!r})"
                    )
                rec_st = rec.get("step")
                if type(rec_st) is not int or rec_st < 0:
                    raise RuntimeError(f"Missing or non-integer step={rec_st!r} in {local_probe} for {rid}")
                if rec_st in seen_probe_steps:
                    raise RuntimeError(f"Duplicate step={rec_st} record in {local_probe} for {rid}")
                seen_probe_steps.add(rec_st)
                if rec_st == probe_step:
                    step_rec = rec
        # Cross-directory probe fallback is strictly forbidden in ALL blind-freeze modes!

        if step_rec is None:
            missing_probes.append(rid)
            continue

        sh, fn, _ = _relative_cka_extract(step_rec)
        kl_orig = step_rec.get("probe/func_drift_kl_orig_top64_tail")
        if kl_orig is None:
            kl_orig = step_rec.get("probe/func_drift_kl_orig")
        val_fkl = step_rec.get("probe/val_fkl")
        if val_fkl is None:
            val_fkl = step_rec.get("probe/kd")

        canon_u1_exact = float(amp_parsed["u1"])
        canon_elr_exact = float(amp_parsed["effective_lr"])
        if rid in reg_specs_by_id:
            _ca_exact = compute_canonical_spec_amplitude_metrics(reg_specs_by_id[rid])
            canon_u1_exact = float(_ca_exact["u1_r_s_eta"])
            canon_elr_exact = float(_ca_exact["effective_lr"])
        feat_map = {
            "min_u1": canon_u1_exact,
            "min_effective_lr": canon_elr_exact,
            "min_func_drift_kl": float(kl_orig) if kl_orig is not None else float("nan"),
            "min_val_fkl": float(val_fkl) if val_fkl is not None else float("nan"),
            "max_cka_d25": float(sh) if sh is not None else float("nan"),
            "min_cka_d100": float(fn) if fn is not None else float("nan"),
        }
        bad_keys = [k for k, v in feat_map.items() if not math.isfinite(v)]
        if bad_keys:
            nonfinite_features.append(f"{rid}:{bad_keys}")
            continue

        sp_h = str(mf.get("spec_hash") or (mf.get("config") or {}).get("spec_hash") or "").strip()
        if not _is_valid_id_hash(sp_h):
            missing_spec_hashes.append(rid)
            continue

        if rid in reg_specs_by_id and sp_h != reg_specs_by_id[rid].spec_hash:
            missing_spec_hashes.append(f"{rid}(spec_hash={sp_h}!=registry={reg_specs_by_id[rid].spec_hash})")
            continue

        mf_tr_h = str(mf.get("training_hash") or "").strip()
        mf_ds = str(mf.get("dataset_sha256") or "").strip()
        mf_w_sha = str(mf.get("weights_sha256") or "").strip()
        mf_pr_sha = str(mf.get("probe_sha256") or "").strip()
        mf_pt_sha = str(mf.get("probe_trace_sha256") or "").strip()
        if not _is_valid_id_hash(mf_tr_h):
            missing_identity_hashes.append(f"{rid}(train_manifest.training_hash invalid/missing)")
            continue
        if not _is_hex64(mf_ds):
            missing_identity_hashes.append(f"{rid}(train_manifest.dataset_sha256 invalid/missing)")
            continue
        if not _is_hex64(mf_pr_sha):
            missing_identity_hashes.append(f"{rid}(train_manifest.probe_sha256 invalid/missing)")
            continue
        if rid in reg_specs_by_id:
            exp_reg_st_h, exp_reg_th_h = compute_canonical_registered_blind_target_and_hash(
                reg_specs_by_id[rid], mf_ds
            )
            if mf_tr_h != exp_reg_th_h:
                missing_identity_hashes.append(
                    f"{rid}(train_manifest.training_hash={mf_tr_h} != canonical {exp_reg_th_h} at target_steps={exp_reg_st_h})"
                )
                continue

        if freeze_at_step is None and require_train_done:
            # Strict 3-file + TRAIN_DONE.provenance identity verification for weights, dataset, training_hash, probe_sha256, AND probe_trace_sha256!
            if not isinstance(td_obj.get("provenance"), dict):
                missing_identity_hashes.append(f"{rid}(TRAIN_DONE missing mandatory provenance dict)")
                continue
            td_prov = td_obj["provenance"]
            td_tr_h = str(td_obj.get("training_hash") or "").strip()
            td_w_sha = str(td_obj.get("weights_sha256") or "").strip()
            td_ds = str(td_obj.get("dataset_sha256") or "").strip()
            td_pr_sha = str(td_obj.get("probe_sha256") or "").strip()
            td_pt_sha = str(td_obj.get("probe_trace_sha256") or "").strip()
            td_prov_tr_h = str(td_prov.get("training_hash") or "").strip()
            td_prov_w_sha = str(td_prov.get("weights_sha256") or "").strip()
            td_prov_ds = str(td_prov.get("dataset_sha256") or "").strip()
            td_prov_pr_sha = str(td_prov.get("probe_sha256") or "").strip()
            td_prov_pt_sha = str(td_prov.get("probe_trace_sha256") or "").strip()
            if not _is_valid_id_hash(td_tr_h) or td_tr_h != mf_tr_h or (td_prov_tr_h and td_prov_tr_h != mf_tr_h):
                missing_identity_hashes.append(f"{rid}(TRAIN_DONE training_hash missing/mismatch)")
                continue
            if not _is_hex64(td_w_sha) or (td_prov_w_sha and td_prov_w_sha != td_w_sha):
                missing_identity_hashes.append(f"{rid}(TRAIN_DONE weights_sha256 invalid/mismatch)")
                continue
            if not _is_hex64(td_ds) or td_ds != mf_ds or (td_prov_ds and td_prov_ds != mf_ds):
                missing_identity_hashes.append(f"{rid}(TRAIN_DONE dataset_sha256 missing/mismatch)")
                continue
            if not _is_hex64(td_pr_sha) or td_pr_sha != mf_pr_sha or not _is_hex64(td_prov_pr_sha) or td_prov_pr_sha != mf_pr_sha:
                missing_identity_hashes.append(f"{rid}(TRAIN_DONE top-level/provenance probe_sha256 missing/mismatch)")
                continue
            if not _is_hex64(mf_w_sha) or mf_w_sha != td_w_sha:
                missing_identity_hashes.append(f"{rid}(train_manifest top-level weights_sha256 missing/mismatch)")
                continue
            am_path = mf_path.parent / "adapter_meta.json"
            if not am_path.is_file():
                missing_identity_hashes.append(f"{rid}(missing mandatory adapter_meta.json)")
                continue
            try:
                am_obj = json.loads(am_path.read_text(encoding="utf-8"))
                if not isinstance(am_obj, dict):
                    raise ValueError("adapter_meta.json is not a JSON object")
            except Exception as exc:
                missing_identity_hashes.append(f"{rid}(adapter_meta.json corrupt:{exc})")
                continue
            am_w = str(am_obj.get("weights_sha256") or "").strip()
            am_t = str(am_obj.get("training_hash") or "").strip()
            am_ds = str(am_obj.get("dataset_sha256") or "").strip()
            am_pr_sha = str(am_obj.get("probe_sha256") or "").strip()
            am_pt_sha = str(am_obj.get("probe_trace_sha256") or "").strip()
            if not _is_hex64(am_w) or am_w != td_w_sha:
                missing_identity_hashes.append(f"{rid}(adapter_meta.weights_sha256 missing/mismatch)")
                continue
            if not _is_valid_id_hash(am_t) or am_t != mf_tr_h:
                missing_identity_hashes.append(f"{rid}(adapter_meta.training_hash missing/mismatch)")
                continue
            if not _is_hex64(am_ds) or am_ds != mf_ds:
                missing_identity_hashes.append(f"{rid}(adapter_meta.dataset_sha256 missing/mismatch)")
                continue
            if not _is_hex64(am_pr_sha) or am_pr_sha != mf_pr_sha:
                missing_identity_hashes.append(f"{rid}(adapter_meta.probe_sha256 missing/mismatch)")
                continue
            if not local_probe.is_file() or not sel_pt_sha or not _is_hex64(sel_pt_sha):
                missing_identity_hashes.append(f"{rid}(missing co-located probe_trace.jsonl sha256)")
                continue
            # Require ALL 3 finalized copies (train_manifest, TRAIN_DONE, adapter_meta) + TRAIN_DONE.provenance to match sel_pt_sha!
            if (
                not _is_hex64(mf_pt_sha)
                or not _is_hex64(td_pt_sha)
                or not _is_hex64(am_pt_sha)
                or not _is_hex64(td_prov_pt_sha)
                or len({mf_pt_sha, td_pt_sha, am_pt_sha, td_prov_pt_sha, sel_pt_sha}) != 1
            ):
                missing_identity_hashes.append(
                    f"{rid}(3-file + TRAIN_DONE.provenance probe_trace_sha256 missing or mismatch vs probe_trace.jsonl {sel_pt_sha})"
                )
                continue
            mf_comp_st = int(mf.get("completed_steps") or td_obj.get("completed_steps") or 0)
            probe_ev = int(((mf.get("config") or {}) if isinstance(mf.get("config"), dict) else {}).get("eval_probe_every") or 100)
            req_ms_done = {0, mf_comp_st} | set(range(max(1, probe_ev), mf_comp_st + 1, max(1, probe_ev)))
            if mf_comp_st <= 0 or not req_ms_done.issubset(seen_probe_steps):
                missing_identity_hashes.append(
                    f"{rid}(probe_trace.jsonl missing required probe milestones up to completed_steps={mf_comp_st})"
                )
                continue
            eff_pt_sha = sel_pt_sha
        else:
            # Step-level freeze before TRAIN_DONE: reject any conflicting recorded digests across all metadata files,
            # and forbid resume_state.pt fallback if training has already completed (TRAIN_DONE.json / adapter_meta.json / completed_steps > 0)!
            if td_path.is_file() and not td_obj:
                try:
                    td_obj = json.loads(td_path.read_text(encoding="utf-8"))
                except Exception:
                    td_obj = {}
            td_prov_step = td_obj.get("provenance") if isinstance(td_obj.get("provenance"), dict) else {}
            am_step_p = mf_path.parent / "adapter_meta.json"
            am_step_obj: Dict[str, Any] = {}
            if am_step_p.is_file():
                try:
                    _amo = json.loads(am_step_p.read_text(encoding="utf-8"))
                    if isinstance(_amo, dict):
                        am_step_obj = _amo
                except Exception:
                    am_step_obj = {}
            td_w_sha = str(td_obj.get("weights_sha256") or "").strip()
            if not _is_hex64(td_w_sha or mf_w_sha):
                missing_identity_hashes.append(f"{rid}(missing hex64 weights_sha256 for blind freeze)")
                continue
            if sel_pt_bytes is None or not sel_pt_sha or not _is_hex64(sel_pt_sha):
                missing_identity_hashes.append(f"{rid}(missing co-located probe_trace.jsonl sha256)")
                continue
            recorded_pr_shas = {
                x
                for x in (
                    mf_pr_sha,
                    str(td_obj.get("probe_sha256") or "").strip(),
                    str(td_prov_step.get("probe_sha256") or "").strip(),
                    str(am_step_obj.get("probe_sha256") or "").strip(),
                )
                if x
            }
            if len(recorded_pr_shas) != 1:
                missing_identity_hashes.append(f"{rid}(step-freeze conflicting/missing probe_sha256 across metadata)")
                continue
            recorded_pt_shas = {
                x
                for x in (
                    mf_pt_sha,
                    str(td_obj.get("probe_trace_sha256") or "").strip(),
                    str(td_prov_step.get("probe_trace_sha256") or "").strip(),
                    str(am_step_obj.get("probe_trace_sha256") or "").strip(),
                )
                if x
            }
            if len(recorded_pt_shas) > 1:
                missing_identity_hashes.append(f"{rid}(step-freeze conflicting probe_trace_sha256 across metadata)")
                continue
            is_already_completed_bundle = bool(
                td_path.is_file()
                or am_step_p.is_file()
                or int(mf.get("completed_steps") or 0) > 0
            )
            if is_already_completed_bundle:
                # Completed bundle MUST carry all 3 files + TRAIN_DONE.provenance finalized probe_sha256 & probe_trace_sha256 copies!
                if (
                    not td_path.is_file()
                    or not am_step_p.is_file()
                    or not isinstance(td_obj.get("provenance"), dict)
                    or not _is_hex64(mf_pt_sha)
                    or str(td_obj.get("probe_sha256") or "").strip() != mf_pr_sha
                    or str(td_prov_step.get("probe_sha256") or "").strip() != mf_pr_sha
                    or str(am_step_obj.get("probe_sha256") or "").strip() != mf_pr_sha
                    or str(td_obj.get("probe_trace_sha256") or "").strip() != mf_pt_sha
                    or str(td_prov_step.get("probe_trace_sha256") or "").strip() != mf_pt_sha
                    or str(am_step_obj.get("probe_trace_sha256") or "").strip() != mf_pt_sha
                    or mf_pt_sha != sel_pt_sha
                ):
                    missing_identity_hashes.append(
                        f"{rid}(completed bundle in step-freeze missing TRAIN_DONE/adapter_meta or mismatched finalized 3-file+provenance probe digests)"
                    )
                    continue
                auth_pt_sha_step = mf_pt_sha
            else:
                auth_pt_sha_step = next(iter(recorded_pt_shas), "")
                if (
                    not _is_hex64(auth_pt_sha_step)
                    and freeze_at_step is not None
                    and (mf_path.parent / "resume_state.pt").is_file()
                ):
                    try:
                        import torch as _torch_bf

                        _ck_bf = _torch_bf.load(str(mf_path.parent / "resume_state.pt"), map_location="cpu", weights_only=False)
                        _ck_gstep = _ck_bf.get("global_step") if isinstance(_ck_bf, dict) else None
                        if (
                            isinstance(_ck_bf, dict)
                            and _ck_bf.get("run_id") == rid
                            and type(_ck_gstep) is int
                            and _ck_gstep >= freeze_at_step
                            and (not sp_h or _ck_bf.get("spec_hash") == sp_h)
                            and _ck_bf.get("training_hash") == mf_tr_h
                            and _ck_bf.get("dataset_sha256") == mf_ds
                            and _ck_bf.get("probe_sha256") == mf_pr_sha
                            and isinstance(_ck_bf.get("probe_trace_jsonl_text"), str)
                        ):
                            auth_pt_sha_step = hashlib.sha256(str(_ck_bf["probe_trace_jsonl_text"]).encode("utf-8")).hexdigest()
                    except Exception:
                        auth_pt_sha_step = ""
            if not _is_hex64(auth_pt_sha_step) or auth_pt_sha_step != sel_pt_sha:
                missing_identity_hashes.append(
                    f"{rid}(step-freeze probe_trace.jsonl sha256 {sel_pt_sha} missing or != authenticated {auth_pt_sha_step!r})"
                )
                continue
            td_w_sha = td_w_sha or mf_w_sha
            eff_pt_sha = sel_pt_sha

        if expected_probe_sha256 and mf_pr_sha != str(expected_probe_sha256).strip():
            missing_identity_hashes.append(
                f"{rid}(train_manifest.probe_sha256 {mf_pr_sha} != expected {expected_probe_sha256})"
            )
            continue

        candidates[rid] = {"run_id": rid, **feat_map}
        candidate_spec_hashes[rid] = sp_h
        candidate_weights_sha256[rid] = td_w_sha
        candidate_training_hashes[rid] = mf_tr_h
        candidate_dataset_sha256[rid] = mf_ds
        candidate_probe_trace_sha256[rid] = eff_pt_sha
        candidate_probe_sha256[rid] = mf_pr_sha

    if missing_amp:
        raise ValueError(f"Candidates missing amplitude_metrics in train_manifest.json: {missing_amp}")
    if incomplete_training:
        raise ValueError(f"Candidates failed training-completion check before blind freeze: {incomplete_training}")
    if require_probes and missing_probes:
        raise ValueError(f"Missing required step={probe_step} probe_trace records for candidates: {missing_probes}")
    if nonfinite_features:
        raise ValueError(f"Candidates contain non-finite/missing selector features at step={probe_step}: {nonfinite_features}")
    if missing_spec_hashes:
        raise ValueError(f"Candidates missing required spec_hash in train_manifest.json: {missing_spec_hashes}")
    if missing_identity_hashes:
        raise ValueError(f"Candidates missing or mismatched required hex64 weights_sha256 / hex>=16 training_hash: {missing_identity_hashes}")
    if not candidates:
        raise ValueError(f"No blind early-selection candidates matched prefixes={active_prefixes} under {results_root}")
    all_pshas = set(candidate_probe_sha256.values())
    if len(all_pshas) > 1:
        raise ValueError(
            f"Inconsistent probe_sha256 across blind freeze candidates (prefixes={active_prefixes}): {sorted(all_pshas)}"
        )
    for t_grp in sorted(touched_reg_groups):
        tree_grp_pshas = cohort_probe_shas_in_tree.get(t_grp, set()) | all_pshas
        if len(tree_grp_pshas) > 1:
            raise ValueError(
                f"Inconsistent probe_sha256 across registered Stage-2 cohort {t_grp!r} under {results_root}: {sorted(tree_grp_pshas)}"
            )
        grp_cand_dshas = {
            candidate_dataset_sha256[r]
            for r in candidates
            if r in reg_specs_by_id and reg_specs_by_id[r].batch_group == t_grp
        }
        if len(grp_cand_dshas) != 1:
            raise ValueError(
                f"Inconsistent dataset_sha256 across registered Stage-2 cohort {t_grp!r}: {sorted(grp_cand_dshas)}"
            )
    if touched_reg_groups:
        exp_reg_cohort_ids = {
            s.run_id for s in build_stage2_manifest(batch_groups=sorted(touched_reg_groups))
        }
        if set(candidates.keys()) != exp_reg_cohort_ids:
            miss_c = sorted(exp_reg_cohort_ids - set(candidates.keys()))
            extra_c = sorted(set(candidates.keys()) - exp_reg_cohort_ids)
            raise ValueError(
                f"Blind freeze for registered Stage-2 cohort(s) {sorted(touched_reg_groups)} MUST cover the complete cohort "
                f"({len(exp_reg_cohort_ids)} specs, found {len(candidates)}): missing={miss_c[:8]}, extra={extra_c[:8]}."
            )
    if expected_count is not None and len(candidates) != expected_count:
        raise ValueError(
            f"Blind freeze expected exactly {expected_count} candidates for prefixes={active_prefixes}, found {len(candidates)}: {sorted(candidates)}"
        )

    rankings: Dict[str, List[str]] = {}
    for sel_key, lower_better, _ in BLIND_SELECTORS:
        valid = [(rid, c[sel_key]) for rid, c in sorted(candidates.items())]
        valid.sort(key=lambda kv: (kv[1], kv[0]) if lower_better else (-kv[1], kv[0]))
        rankings[sel_key] = [rid for rid, _ in valid]
        assert len(rankings[sel_key]) == len(candidates)
    if set(rankings.keys()) != {k for k, _, _ in BLIND_SELECTORS}:
        raise ValueError(f"Incomplete blind selector set: {sorted(rankings)}")

    body = {
        "run_prefixes": list(active_prefixes),
        "run_prefix": ",".join(active_prefixes),
        "probe_step": probe_step,
        "freeze_at_step": freeze_at_step,
        "n_candidates": len(candidates),
        "candidate_run_ids": sorted(candidates.keys()),
        "candidate_spec_hashes": candidate_spec_hashes,
        "candidate_weights_sha256": candidate_weights_sha256,
        "candidate_training_hashes": candidate_training_hashes,
        "candidate_dataset_sha256": candidate_dataset_sha256,
        "candidate_probe_trace_sha256": candidate_probe_trace_sha256,
        "candidate_probe_sha256": candidate_probe_sha256,
        "candidates": candidates,
        "rankings": rankings,
    }
    raw_canon = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    body["sha256"] = hashlib.sha256(raw_canon.encode("utf-8")).hexdigest()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(body, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return body


def score_blind_rankings(
    frozen_json: Path,
    results_root: Path,
    *,
    allow_partial: bool = False,
    allow_eval_hash_mismatch: bool = False,
    expected_candidates_count: Optional[int] = None,
) -> Dict[str, Any]:
    frozen = json.loads(frozen_json.read_text(encoding="utf-8"))
    saved_hash = frozen.pop("sha256", "")
    recomp_hash = hashlib.sha256(
        json.dumps(frozen, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    if saved_hash != recomp_hash:
        raise ValueError(f"Frozen blind rankings SHA-256 mismatch: {saved_hash} != {recomp_hash}")

    raw_cand_list = frozen.get("candidate_run_ids")
    if not isinstance(raw_cand_list, list) or not raw_cand_list or len(set(raw_cand_list)) != len(raw_cand_list):
        raise ValueError("Frozen blind rankings missing or duplicate `candidate_run_ids`.")
    expected_cands = [str(x) for x in raw_cand_list]
    expected_cand_set = set(expected_cands)

    cands_dict = frozen.get("candidates")
    if not isinstance(cands_dict, dict) or set(cands_dict.keys()) != expected_cand_set:
        raise ValueError("Frozen blind rankings `candidates` keys do not strictly match `candidate_run_ids`.")
    if frozen.get("n_candidates") != len(expected_cands):
        raise ValueError(f"Frozen blind rankings `n_candidates`={frozen.get('n_candidates')!r} != {len(expected_cands)}.")
    if expected_candidates_count is not None and len(expected_cands) != expected_candidates_count:
        raise ValueError(
            f"Frozen blind rankings candidate count {len(expected_cands)} != expected_candidates {expected_candidates_count}."
        )

    cand_spec_hashes = frozen.get("candidate_spec_hashes")
    cand_w_hashes = frozen.get("candidate_weights_sha256")
    cand_t_hashes = frozen.get("candidate_training_hashes")
    cand_pt_hashes = frozen.get("candidate_probe_trace_sha256")
    cand_pr_hashes = frozen.get("candidate_probe_sha256")
    required_maps: List[Tuple[str, Any]] = [
        ("candidate_spec_hashes", cand_spec_hashes),
        ("candidate_weights_sha256", cand_w_hashes),
        ("candidate_training_hashes", cand_t_hashes),
    ]
    if (not allow_partial) or (cand_pt_hashes is not None) or (cand_pr_hashes is not None):
        required_maps.extend(
            [
                ("candidate_probe_trace_sha256", cand_pt_hashes),
                ("candidate_probe_sha256", cand_pr_hashes),
            ]
        )
    for map_name, mobj in required_maps:
        if not isinstance(mobj, dict) or set(mobj.keys()) != expected_cand_set:
            raise ValueError(f"Frozen blind rankings missing or incomplete `{map_name}`.")
        for cid, hv in mobj.items():
            if not isinstance(hv, str) or not hv.strip():
                raise ValueError(f"Frozen blind rankings `{map_name}` has empty hash for {cid!r}.")
            if map_name in ("candidate_weights_sha256", "candidate_probe_trace_sha256", "candidate_probe_sha256") and not _is_hex64(hv):
                raise ValueError(f"Frozen blind rankings `{map_name}` for {cid!r} must be 64-char hex, got {hv!r}.")
            if map_name in ("candidate_spec_hashes", "candidate_training_hashes") and not _is_valid_id_hash(hv):
                raise ValueError(f"Frozen blind rankings `{map_name}` for {cid!r} must be >=16-char lowercase hex, got {hv!r}.")

    regen_all_sc: Dict[str, Dict[str, float]] = {}
    auth_specs_by_rid_sc: Dict[str, Any] = {}
    verified_markers_by_rid_sc: Dict[str, Dict[str, Any]] = {}
    if not allow_partial:
        from neo_modern.orchestrator import (
            compute_canonical_registered_blind_target_and_hash,
            compute_canonical_spec_amplitude_metrics,
        )

        if frozen.get("freeze_at_step") is not None:
            raise ValueError(
                f"Strict blind scoring forbids step-level freeze JSON (`freeze_at_step`={frozen.get('freeze_at_step')!r}); "
                "requires full-cohort completed training freeze (`freeze_at_step=None`)."
            )
        raw_ps_sc = frozen.get("probe_step", 100)
        if type(raw_ps_sc) is not int or raw_ps_sc != 100:
            raise ValueError(
                f"Strict blind scoring mandates preregistered `probe_step == 100` for registered cohorts, got {raw_ps_sc!r}."
            )
        probe_step_sc = 100

        all_auth_specs = _load_authoritative_stage2_specs()
        prefixes_in_frozen = _parse_blind_prefixes(frozen.get("run_prefix"), frozen.get("run_prefixes"))
        touched_groups = sorted(
            {
                str(sp.batch_group)
                for sp in all_auth_specs
                if str(sp.run_id) in expected_cand_set or any(str(sp.run_id).startswith(p) for p in prefixes_in_frozen)
            }
        )
        if not touched_groups:
            raise ValueError(
                f"Blind scoring cannot match any authoritative Stage-2 registry group for prefixes={prefixes_in_frozen}, cands={sorted(expected_cand_set)[:5]}."
            )
        auth_group_specs = [sp for sp in all_auth_specs if str(sp.batch_group) in touched_groups]
        auth_ids = {str(sp.run_id) for sp in auth_group_specs}
        if expected_cand_set != auth_ids:
            missing_auth = sorted(auth_ids - expected_cand_set)
            extra_auth = sorted(expected_cand_set - auth_ids)
            raise ValueError(
                f"Blind scoring candidate set MUST strictly equal authoritative Stage-2 groups {touched_groups} "
                f"(expected {len(auth_ids)}, got {len(expected_cand_set)}): missing={missing_auth[:5]}, extra={extra_auth[:5]}."
            )
        assert isinstance(cand_pr_hashes, dict)
        assert isinstance(cand_pt_hashes, dict)
        for grp_n in touched_groups:
            grp_pr_set = {cand_pr_hashes[str(sp.run_id)] for sp in auth_group_specs if str(sp.batch_group) == grp_n}
            if len(grp_pr_set) != 1:
                raise ValueError(
                    f"Blind scoring inconsistent `candidate_probe_sha256` across registered cohort {grp_n!r}: {sorted(grp_pr_set)}"
                )

        # Locate authenticated 3-file + probe_trace.jsonl training bundle for every registered cohort candidate under results_root
        sc_bundles_by_rid: Dict[str, Tuple[Path, Dict[str, Any], Dict[str, Any], Dict[str, Any], bytes]] = {}
        for mf_sc_p in sorted(results_root.rglob("train_manifest.json")):
            try:
                mf_sc = json.loads(mf_sc_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(mf_sc, dict):
                continue
            rid_sc = str(mf_sc.get("run_id") or mf_sc_p.parent.name)
            if rid_sc not in auth_ids:
                continue
            rdir_sc = mf_sc_p.parent
            td_sc_p = rdir_sc / "TRAIN_DONE.json"
            am_sc_p = rdir_sc / "adapter_meta.json"
            pt_sc_p = rdir_sc / "probe_trace.jsonl"
            if not (td_sc_p.is_file() and am_sc_p.is_file() and pt_sc_p.is_file()):
                continue
            try:
                td_sc = json.loads(td_sc_p.read_text(encoding="utf-8"))
                am_sc = json.loads(am_sc_p.read_text(encoding="utf-8"))
                pt_sc_b = pt_sc_p.read_bytes()
            except Exception:
                continue
            if not (isinstance(td_sc, dict) and isinstance(am_sc, dict)):
                continue
            pt_sc_sha = hashlib.sha256(pt_sc_b).hexdigest()
            if pt_sc_sha == cand_pt_hashes.get(rid_sc) and rid_sc not in sc_bundles_by_rid:
                sc_bundles_by_rid[rid_sc] = (rdir_sc, mf_sc, td_sc, am_sc, pt_sc_b)
            elif rid_sc not in sc_bundles_by_rid:
                sc_bundles_by_rid[rid_sc] = (rdir_sc, mf_sc, td_sc, am_sc, pt_sc_b)

        for vf_sc_p in sorted(results_root.rglob("VERIFIED.json")):
            try:
                vf_sc_obj = json.loads(vf_sc_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(vf_sc_obj, dict) and vf_sc_obj.get("status") == "verified":
                vf_rid = str(vf_sc_obj.get("run_id") or vf_sc_p.parent.name)
                if vf_rid in auth_ids:
                    verified_markers_by_rid_sc[vf_rid] = vf_sc_obj

        for sp in auth_group_specs:
            rid = str(sp.run_id)
            auth_specs_by_rid_sc[rid] = sp
            exp_sh = str(getattr(sp, "spec_hash", "") or "")
            if not exp_sh or cand_spec_hashes[rid] != exp_sh:
                raise ValueError(
                    f"Blind scoring registry spec_hash mismatch for {rid!r}: frozen={cand_spec_hashes[rid]!r} != registry={exp_sh!r}."
                )
            canon_amp_sc = compute_canonical_spec_amplitude_metrics(sp)
            c_feats = cands_dict.get(rid)
            if not isinstance(c_feats, dict):
                raise ValueError(f"Blind scoring candidate {rid!r} missing feature dict.")
            exp_u1_sc = float(canon_amp_sc["u1_r_s_eta"])
            exp_elr_sc = float(canon_amp_sc["effective_lr"])
            if (
                abs(float(c_feats["min_u1"]) - exp_u1_sc) > max(1e-12, 1e-8 * abs(exp_u1_sc))
                or abs(float(c_feats["min_effective_lr"]) - exp_elr_sc) > max(1e-12, 1e-8 * abs(exp_elr_sc))
            ):
                raise ValueError(
                    f"Blind scoring unauthenticated amplitude mismatch for {rid!r}: "
                    f"frozen=({c_feats['min_u1']}, {c_feats['min_effective_lr']}) != canonical=({exp_u1_sc}, {exp_elr_sc})"
                )
            if rid not in sc_bundles_by_rid:
                raise ValueError(
                    f"Strict blind scoring requires co-located 3-file metadata (`train_manifest.json`, `TRAIN_DONE.json`, "
                    f"`adapter_meta.json`) + `probe_trace.jsonl` under {results_root} to authenticate step-{probe_step_sc} features for {rid!r}."
                )
            rdir_b, mf_b, td_b, am_b, pt_b_raw = sc_bundles_by_rid[rid]
            td_b_prov = td_b.get("provenance") if isinstance(td_b.get("provenance"), dict) else None
            if td_b_prov is None:
                raise ValueError(f"Blind scoring TRAIN_DONE.json missing provenance dict for {rid!r} at {rdir_b}.")
            t_st_b = mf_b.get("target_steps")
            c_st_b = td_b.get("completed_steps")
            if type(t_st_b) is not int or type(c_st_b) is not int or t_st_b <= 0 or c_st_b != t_st_b:
                raise ValueError(f"Blind scoring incomplete training steps ({c_st_b}!={t_st_b}) for {rid!r} at {rdir_b}.")
            ds_mf_b = str(mf_b.get("dataset_sha256") or "").strip()
            ds_td_b = str(td_b.get("dataset_sha256") or "").strip()
            ds_am_b = str(am_b.get("dataset_sha256") or "").strip()
            ds_pv_b = str(td_b_prov.get("dataset_sha256") or "").strip()
            if (
                not _is_hex64(ds_mf_b)
                or ds_td_b != ds_mf_b
                or ds_am_b != ds_mf_b
                or (ds_pv_b and ds_pv_b != ds_mf_b)
            ):
                raise ValueError(f"Blind scoring 3-file dataset_sha256 missing or mismatched for {rid!r} at {rdir_b}.")
            cand_ds_sc_map = frozen.get("candidate_dataset_sha256")
            if isinstance(cand_ds_sc_map, dict) and cand_ds_sc_map.get(rid) != ds_mf_b:
                raise ValueError(
                    f"Blind scoring dataset_sha256 mismatch vs frozen hash for {rid!r}: {ds_mf_b!r} != {cand_ds_sc_map.get(rid)!r}."
                )
            exp_tot_sc, exp_th_sc = compute_canonical_registered_blind_target_and_hash(sp, ds_mf_b)
            if t_st_b != exp_tot_sc or c_st_b != exp_tot_sc:
                raise ValueError(
                    f"Blind scoring premature/non-canonical training steps ({c_st_b}, target={t_st_b} != approved {exp_tot_sc}) for {rid!r}!"
                )
            if cand_t_hashes[rid] != exp_th_sc:
                raise ValueError(
                    f"Blind scoring non-canonical training_hash for {rid!r}: frozen={cand_t_hashes[rid]!r} != canonical={exp_th_sc!r}!"
                )
            if (
                str(mf_b.get("spec_hash") or "") != exp_sh
                or str(td_b_prov.get("spec_hash") or "") != exp_sh
                or str(am_b.get("spec_hash") or "") != exp_sh
            ):
                raise ValueError(f"Blind scoring 3-file spec_hash mismatch for {rid!r} at {rdir_b}.")
            exp_w_b = cand_w_hashes[rid]
            if (
                str(mf_b.get("weights_sha256") or "") != exp_w_b
                or str(td_b.get("weights_sha256") or "") != exp_w_b
                or str(am_b.get("weights_sha256") or "") != exp_w_b
                or (td_b_prov.get("weights_sha256") and str(td_b_prov.get("weights_sha256")) != exp_w_b)
            ):
                raise ValueError(f"Blind scoring 3-file weights_sha256 mismatch vs frozen hash for {rid!r} at {rdir_b}.")
            exp_t_b = cand_t_hashes[rid]
            if (
                str(mf_b.get("training_hash") or "") != exp_t_b
                or str(td_b.get("training_hash") or "") != exp_t_b
                or str(am_b.get("training_hash") or "") != exp_t_b
                or (td_b_prov.get("training_hash") and str(td_b_prov.get("training_hash")) != exp_t_b)
            ):
                raise ValueError(f"Blind scoring 3-file training_hash mismatch vs frozen hash for {rid!r} at {rdir_b}.")
            exp_pr_b = cand_pr_hashes[rid]
            if (
                str(mf_b.get("probe_sha256") or "").strip() != exp_pr_b
                or str(td_b.get("probe_sha256") or "").strip() != exp_pr_b
                or str(td_b_prov.get("probe_sha256") or "").strip() != exp_pr_b
                or str(am_b.get("probe_sha256") or "").strip() != exp_pr_b
            ):
                raise ValueError(f"Blind scoring 3-file+provenance probe_sha256 mismatch vs frozen hash for {rid!r} at {rdir_b}.")
            exp_pt_b = cand_pt_hashes[rid]
            live_pt_b = hashlib.sha256(pt_b_raw).hexdigest()
            if (
                live_pt_b != exp_pt_b
                or str(mf_b.get("probe_trace_sha256") or "").strip() != exp_pt_b
                or str(td_b.get("probe_trace_sha256") or "").strip() != exp_pt_b
                or str(td_b_prov.get("probe_trace_sha256") or "").strip() != exp_pt_b
                or str(am_b.get("probe_trace_sha256") or "").strip() != exp_pt_b
            ):
                raise ValueError(f"Blind scoring 3-file+provenance probe_trace_sha256 mismatch vs probe_trace.jsonl for {rid!r} at {rdir_b}.")
            seen_sc_steps: set[int] = set()
            step_rec_sc: Optional[Dict[str, Any]] = None
            for ln_sc in pt_b_raw.decode("utf-8", errors="strict").splitlines():
                if not ln_sc.strip():
                    continue
                row_sc = json.loads(ln_sc)
                if not isinstance(row_sc, dict) or row_sc.get("run_id") != rid:
                    raise ValueError(f"Blind scoring invalid run_id in {rdir_b / 'probe_trace.jsonl'} for {rid!r}.")
                st_sc = row_sc.get("step")
                if type(st_sc) is not int or st_sc < 0 or st_sc > c_st_b or st_sc in seen_sc_steps:
                    raise ValueError(f"Blind scoring invalid or duplicate step={st_sc!r} in {rdir_b / 'probe_trace.jsonl'} for {rid!r}.")
                seen_sc_steps.add(st_sc)
                if st_sc == probe_step_sc:
                    step_rec_sc = row_sc
            probe_ev_sc = int(((mf_b.get("config") or {}) if isinstance(mf_b.get("config"), dict) else {}).get("eval_probe_every") or 100)
            req_ms_sc = {0, c_st_b} | set(range(max(1, probe_ev_sc), c_st_b + 1, max(1, probe_ev_sc)))
            if not req_ms_sc.issubset(seen_sc_steps) or step_rec_sc is None:
                raise ValueError(f"Blind scoring incomplete milestones or missing step={probe_step_sc} in {rdir_b / 'probe_trace.jsonl'} for {rid!r}.")
            sh_sc, fn_sc, _ = _relative_cka_extract(step_rec_sc)
            kl_sc = step_rec_sc.get("probe/func_drift_kl_orig_top64_tail")
            if kl_sc is None:
                kl_sc = step_rec_sc.get("probe/func_drift_kl_orig")
            vfkl_sc = step_rec_sc.get("probe/val_fkl")
            if vfkl_sc is None:
                vfkl_sc = step_rec_sc.get("probe/kd")
            if sh_sc is None or fn_sc is None or kl_sc is None or vfkl_sc is None:
                raise ValueError(f"Blind scoring missing step={probe_step_sc} probe feature(s) in {rdir_b / 'probe_trace.jsonl'} for {rid!r}.")
            regen_feats_sc = {
                "min_func_drift_kl": float(kl_sc),
                "min_val_fkl": float(vfkl_sc),
                "max_cka_d25": float(sh_sc),
                "min_cka_d100": float(fn_sc),
            }
            for fk_sc, fv_sc in regen_feats_sc.items():
                got_fv = float(c_feats[fk_sc])
                if abs(got_fv - fv_sc) > max(1e-9, 1e-7 * abs(fv_sc)):
                    raise ValueError(
                        f"Blind scoring tampered frozen feature {fk_sc!r} for {rid!r}: frozen={got_fv} != authenticated probe_trace={fv_sc}"
                    )
            regen_all_sc[rid] = {
                "min_u1": exp_u1_sc,
                "min_effective_lr": exp_elr_sc,
                **regen_feats_sc,
            }
            if (rdir_b / "VERIFIED.json").is_file():
                try:
                    _coloc_vf = json.loads((rdir_b / "VERIFIED.json").read_text(encoding="utf-8"))
                    if isinstance(_coloc_vf, dict) and _coloc_vf.get("status") == "verified" and _coloc_vf.get("run_id") == rid:
                        verified_markers_by_rid_sc[rid] = _coloc_vf
                except Exception:
                    pass

    rankings_dict = frozen.get("rankings")
    expected_sel_keys = {k for k, _, _ in BLIND_SELECTORS}
    if not isinstance(rankings_dict, dict) or set(rankings_dict.keys()) != expected_sel_keys:
        got_sels = sorted(rankings_dict.keys()) if isinstance(rankings_dict, dict) else None
        raise ValueError(f"Frozen blind rankings selectors {got_sels} != exact required {sorted(expected_sel_keys)}.")

    # Validate ALL 6 selector permutations & exact regenerated feature orders BEFORE scanning/resolving any final metrics!
    validated_rankings: Dict[str, List[str]] = {}
    for sel_key, lower_better, _ in BLIND_SELECTORS:
        raw_ranked_obj = rankings_dict.get(sel_key)
        if not isinstance(raw_ranked_obj, list):
            raise ValueError(f"Frozen ranking for '{sel_key}' must be a list of candidate IDs.")
        raw_ranked = [str(x) for x in raw_ranked_obj]
        if len(set(raw_ranked)) != len(raw_ranked) or not set(raw_ranked).issubset(expected_cand_set):
            raise ValueError(f"Frozen ranking for '{sel_key}' contains duplicate or unknown candidate IDs.")
        if not allow_partial:
            if len(raw_ranked) != len(expected_cands) or set(raw_ranked) != expected_cand_set:
                raise ValueError(
                    f"Frozen ranking for '{sel_key}' must be a duplicate-free permutation of all {len(expected_cands)} candidates."
                )
            exp_sel_order = [
                r_id
                for r_id, _ in sorted(
                    ((r_id, float(regen_all_sc[r_id][sel_key])) for r_id in sorted(expected_cand_set)),
                    key=lambda kv: (kv[1], kv[0]) if lower_better else (-kv[1], kv[0]),
                )
            ]
            if raw_ranked != exp_sel_order:
                raise ValueError(
                    f"Frozen ranking for '{sel_key}' disagrees with exact regenerated canonical feature order!"
                )
        validated_rankings[sel_key] = raw_ranked

    runs, _, _, _, _, _ = _collect_deduplicated_assets_full(results_root)
    verified_cands: set[str] = set()
    eval_summary: Dict[str, Any] = {}
    for sel_key, lower_better, desc in BLIND_SELECTORS:
        raw_ranked = validated_rankings[sel_key]
        resolved: List[Tuple[str, Dict[str, Any]]] = []
        missing: List[str] = []
        for rid in raw_ranked:
            eval_rid = rid if rid in runs else f"{rid}_lam1"
            rm = runs.get(rid) or runs.get(f"{rid}_lam1")
            if rm is not None and "macro_avg" in rm:
                if rid not in verified_cands:
                    prov = rm.get("provenance") or {}
                    tm_prov = prov.get("train_manifest") or {}
                    epg_prov = prov.get("export_probe_consistency_gate") or rm.get("export_probe_consistency_gate") or {}
                    if not isinstance(epg_prov, dict):
                        epg_prov = {}
                    spec_vals = {
                        str(v).strip()
                        for v in (rm.get("spec_hash"), prov.get("spec_hash"), tm_prov.get("spec_hash"))
                        if v is not None and str(v).strip()
                    }
                    if len(spec_vals) != 1:
                        raise ValueError(
                            f"Blind scoring spec_hash missing/conflicting for {rid!r}: {sorted(spec_vals)}"
                        )
                    m_spec = next(iter(spec_vals))
                    if not _is_valid_id_hash(m_spec) or m_spec != cand_spec_hashes[rid]:
                        raise ValueError(
                            f"Blind scoring spec_hash mismatch for {rid!r}: metrics={m_spec!r} vs frozen={cand_spec_hashes[rid]!r}"
                        )
                    src_w_vals = {
                        str(v).strip()
                        for v in (rm.get("source_weights_sha256"), prov.get("source_weights_sha256"))
                        if v is not None and str(v).strip()
                    }
                    if len(src_w_vals) != 1:
                        raise ValueError(
                            f"Blind scoring source_weights_sha256 missing/conflicting for {rid!r}: {sorted(src_w_vals)}"
                        )
                    src_w = next(iter(src_w_vals))
                    if not _is_hex64(src_w) or src_w != cand_w_hashes[rid]:
                        raise ValueError(
                            f"Blind scoring source_weights_sha256 mismatch for {rid!r}: metrics={src_w!r} vs frozen={cand_w_hashes[rid]!r}"
                        )
                    tr_vals = {
                        str(v).strip()
                        for v in (rm.get("training_hash"), prov.get("training_hash"), tm_prov.get("training_hash"))
                        if v is not None and str(v).strip()
                    }
                    if len(tr_vals) != 1:
                        raise ValueError(
                            f"Blind scoring training_hash missing/conflicting for {rid!r}: {sorted(tr_vals)}"
                        )
                    tr_h = next(iter(tr_vals))
                    if not _is_valid_id_hash(tr_h) or tr_h != cand_t_hashes[rid]:
                        raise ValueError(
                            f"Blind scoring training_hash mismatch for {rid!r}: metrics={tr_h!r} vs frozen={cand_t_hashes[rid]!r}"
                        )
                    pr_vals = {
                        str(v).strip()
                        for v in (
                            rm.get("probe_sha256"),
                            prov.get("probe_sha256"),
                            tm_prov.get("probe_sha256"),
                            epg_prov.get("probe_sha256"),
                        )
                        if v is not None and str(v).strip()
                    }
                    if len(pr_vals) > 1:
                        raise ValueError(
                            f"Blind scoring conflicting probe_sha256 in metrics provenance for {rid!r}: {sorted(pr_vals)}"
                        )
                    if not allow_partial and not pr_vals:
                        raise ValueError(
                            f"Strict blind scoring requires non-empty `probe_sha256` in metrics provenance for {rid!r}."
                        )
                    if pr_vals and isinstance(cand_pr_hashes, dict):
                        got_pr_m = next(iter(pr_vals))
                        if not _is_hex64(got_pr_m) or got_pr_m != cand_pr_hashes[rid]:
                            raise ValueError(
                                f"Blind scoring probe_sha256 mismatch for {rid!r}: metrics={got_pr_m!r} vs frozen={cand_pr_hashes[rid]!r}"
                            )
                    pt_vals = {
                        str(v).strip()
                        for v in (
                            rm.get("probe_trace_sha256"),
                            prov.get("probe_trace_sha256"),
                            tm_prov.get("probe_trace_sha256"),
                        )
                        if v is not None and str(v).strip()
                    }
                    if len(pt_vals) > 1:
                        raise ValueError(
                            f"Blind scoring conflicting probe_trace_sha256 in metrics provenance for {rid!r}: {sorted(pt_vals)}"
                        )
                    if not allow_partial and not pt_vals:
                        raise ValueError(
                            f"Strict blind scoring requires non-empty `probe_trace_sha256` in metrics provenance for {rid!r}."
                        )
                    if pt_vals and isinstance(cand_pt_hashes, dict):
                        got_pt_m = next(iter(pt_vals))
                        if not _is_hex64(got_pt_m) or got_pt_m != cand_pt_hashes[rid]:
                            raise ValueError(
                                f"Blind scoring probe_trace_sha256 mismatch for {rid!r}: metrics={got_pt_m!r} vs frozen={cand_pt_hashes[rid]!r}"
                            )
                    if not allow_partial:
                        from neo_modern.encrypted_ckpt_transport import compute_bytes_sha256 as _cb_sha_sc
                        from neo_modern.orchestrator import (
                            _expected_benchmarks_for_spec as _exp_b_sc,
                            _expected_core6_eval_hash_for_spec as _exp_c6_sc,
                            _expected_eval_hash_for_spec as _exp_eh_sc,
                            _strict_verify_metrics_and_paired as _strict_v_sc,
                        )

                        sp_auth_sc = auth_specs_by_rid_sc[rid]
                        exp_c6_canon_sc = _exp_c6_sc(sp_auth_sc)
                        exp_eh_canon_sc = _exp_eh_sc(sp_auth_sc)
                        vf_rec_sc = verified_markers_by_rid_sc.get(rid)
                        if not isinstance(vf_rec_sc, dict) or vf_rec_sc.get("run_id") != rid or vf_rec_sc.get("status") != "verified":
                            raise ValueError(
                                f"Strict blind scoring requires authenticated `VERIFIED.json` receipt for {rid!r} under {results_root}!"
                            )
                        vf_prov_sc = vf_rec_sc.get("provenance") or {}
                        rdir_b_chk = sc_bundles_by_rid[rid][0]
                        ed_coloc_obj: Dict[str, Any] = {}
                        if (rdir_b_chk / "EVAL_DONE.json").is_file():
                            try:
                                _edo = json.loads((rdir_b_chk / "EVAL_DONE.json").read_text(encoding="utf-8"))
                                if isinstance(_edo, dict):
                                    ed_coloc_obj = _edo
                            except Exception:
                                ed_coloc_obj = {}
                        ed_coloc_prov = ed_coloc_obj.get("provenance") if isinstance(ed_coloc_obj.get("provenance"), dict) else {}
                        if any(
                            bool(flag_v)
                            for flag_v in (
                                rm.get("blind_freeze_barrier_skipped"),
                                prov.get("blind_freeze_barrier_skipped"),
                                vf_rec_sc.get("blind_freeze_barrier_skipped"),
                                vf_prov_sc.get("blind_freeze_barrier_skipped"),
                                ed_coloc_obj.get("blind_freeze_barrier_skipped"),
                                ed_coloc_prov.get("blind_freeze_barrier_skipped"),
                            )
                        ):
                            raise ValueError(
                                f"Strict blind scoring rejects explicitly bypassed receipt (`blind_freeze_barrier_skipped=True`) for {rid!r}!"
                            )
                        m_c6_vals = {
                            str(v).strip()
                            for v in (rm.get("core6_eval_hash"), rm.get("core6_protocol_hash"), prov.get("core6_eval_hash"))
                            if v is not None and str(v).strip()
                        }
                        m_eh_vals = {
                            str(v).strip()
                            for v in (rm.get("eval_hash"), rm.get("eval_protocol_hash"), prov.get("eval_hash"))
                            if v is not None and str(v).strip()
                        }
                        if len(m_c6_vals) != 1 or next(iter(m_c6_vals)) != exp_c6_canon_sc:
                            raise ValueError(
                                f"Strict blind scoring metrics core6_eval_hash mismatch/conflict for {rid!r}: "
                                f"metrics={sorted(m_c6_vals)} != canonical={exp_c6_canon_sc!r}!"
                            )
                        if len(m_eh_vals) != 1 or next(iter(m_eh_vals)) != exp_eh_canon_sc:
                            raise ValueError(
                                f"Strict blind scoring metrics eval_hash mismatch/conflict for {rid!r}: "
                                f"metrics={sorted(m_eh_vals)} != canonical={exp_eh_canon_sc!r}!"
                            )
                        vf_c6_sc = str(vf_rec_sc.get("core6_eval_hash") or vf_prov_sc.get("core6_eval_hash") or "")
                        vf_eh_sc = str(vf_rec_sc.get("eval_hash") or vf_prov_sc.get("eval_hash") or "")
                        vf_sh_sc = str(vf_rec_sc.get("spec_hash") or vf_prov_sc.get("spec_hash") or "")
                        if (
                            vf_sh_sc != sp_auth_sc.spec_hash
                            or vf_c6_sc != exp_c6_canon_sc
                            or vf_eh_sc != exp_eh_canon_sc
                            or str(vf_rec_sc.get("source_weights_sha256") or "") != cand_w_hashes[rid]
                            or str(vf_rec_sc.get("training_hash") or "") != cand_t_hashes[rid]
                        ):
                            raise ValueError(
                                f"Strict blind scoring `VERIFIED.json` protocol/identity mismatch for {rid!r}!"
                            )
                        vf_vars_sc = vf_rec_sc.get("variants")
                        matched_ve_sc = [
                            ve for ve in (vf_vars_sc if isinstance(vf_vars_sc, list) else ())
                            if isinstance(ve, dict) and ve.get("run_id") == eval_rid
                        ]
                        if len(matched_ve_sc) != 1:
                            raise ValueError(
                                f"Strict blind scoring `VERIFIED.json` missing variant entry for {eval_rid!r}!"
                            )
                        ve_sc = matched_ve_sc[0]
                        exp_msha_sc = str(ve_sc.get("metrics_sha256") or "").strip()
                        exp_psha_sc = str(ve_sc.get("paired_sha256") or "").strip()
                        exp_vw_sc = str(ve_sc.get("weights_sha256") or "").strip()
                        m_w_sc = str(rm.get("weights_sha256") or prov.get("weights_sha256") or "").strip()
                        if (
                            not _is_hex64(exp_msha_sc)
                            or not _is_hex64(exp_psha_sc)
                            or not _is_hex64(exp_vw_sc)
                            or m_w_sc != exp_vw_sc
                        ):
                            raise ValueError(
                                f"Strict blind scoring `VERIFIED.json` missing/mismatched variant SHA-256 digests for {eval_rid!r}!"
                            )
                        src_rel_sc = str(rm.get("_source_path") or "")
                        mp_disk_sc = results_root / src_rel_sc
                        if not mp_disk_sc.is_file() or _cb_sha_sc(mp_disk_sc) != exp_msha_sc:
                            raise ValueError(
                                f"Strict blind scoring metrics file {mp_disk_sc} missing or SHA-256 != VERIFIED.json metrics_sha256 ({exp_msha_sc})!"
                            )
                        rec_pf_sc = Path(str(rm.get("paired_file") or ""))
                        pf_disk_sc: Optional[Path] = None
                        if rec_pf_sc.is_file() and _cb_sha_sc(rec_pf_sc) == exp_psha_sc:
                            pf_disk_sc = rec_pf_sc
                        else:
                            for _p_ext_sc in (".jsonl.zst", ".jsonl.gz"):
                                for _cand_pf_sc in (
                                    mp_disk_sc.parent / f"paired_{eval_rid}{_p_ext_sc}",
                                    results_root / f"paired_{eval_rid}{_p_ext_sc}",
                                    *sorted(results_root.rglob(f"paired_{eval_rid}{_p_ext_sc}")),
                                ):
                                    if _cand_pf_sc.is_file() and _cb_sha_sc(_cand_pf_sc) == exp_psha_sc:
                                        pf_disk_sc = _cand_pf_sc
                                        break
                                if pf_disk_sc is not None:
                                    break
                        if pf_disk_sc is None:
                            raise ValueError(
                                f"Strict blind scoring paired archive for {eval_rid!r} missing or SHA-256 != VERIFIED.json paired_sha256 ({exp_psha_sc})!"
                            )
                        exp_benches_sc = _exp_b_sc(sp_auth_sc, None)
                        if pf_disk_sc == rec_pf_sc:
                            _strict_v_sc(mp_disk_sc, expected_benchmarks=exp_benches_sc, expected_run_id=eval_rid)
                        else:
                            tmp_rebound_mp = mp_disk_sc.parent / f".verify_rebound_{mp_disk_sc.name}.{os.getpid()}.tmp"
                            try:
                                rebound_m = json.loads(mp_disk_sc.read_text(encoding="utf-8"))
                                rebound_m["paired_file"] = str(pf_disk_sc)
                                tmp_rebound_mp.write_text(json.dumps(rebound_m), encoding="utf-8")
                                _strict_v_sc(tmp_rebound_mp, expected_benchmarks=exp_benches_sc, expected_run_id=eval_rid)
                            finally:
                                tmp_rebound_mp.unlink(missing_ok=True)
                    verified_cands.add(rid)
                resolved.append((rid, rm))
            else:
                missing.append(rid)
        if missing and not allow_partial:
            raise ValueError(f"Blind selector '{sel_key}' missing final metrics for candidate(s): {missing}")
        if len(resolved) < 2:
            raise ValueError(f"Blind selector '{sel_key}' has fewer than 2 evaluated candidates ({len(resolved)}).")
        ok_proto, proto_msg = _check_core6_protocol_consistency(
            resolved, allow_eval_hash_mismatch=allow_eval_hash_mismatch, context=f"Blind selector '{sel_key}'"
        )
        if not ok_proto:
            raise ValueError(proto_msg)

        ranked_ids = [rid for rid, _ in resolved]
        scores = [float(rm["macro_avg"]) for _, rm in resolved]
        best_true = max(scores)
        regret_1 = best_true - scores[0]
        k_top = min(3, len(scores))
        regret_3 = best_true - max(scores[:k_top])
        top3_true = set(sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k_top])
        top3_hit = len(set(range(k_top)) & top3_true) / float(k_top)
        rho = _spearman([-float(i) for i in range(len(scores))], scores)
        eval_summary[sel_key] = {
            "description": desc,
            "n_evaluated": len(ranked_ids),
            "top1_run_id": ranked_ids[0],
            "top1_macro": scores[0],
            "best_true_macro": best_true,
            "regret_at_1": regret_1,
            "regret_at_3": regret_3,
            "top3_hit": top3_hit,
            "spearman_rho": rho,
        }
    if not allow_partial and verified_cands != expected_cand_set:
        unverified = sorted(expected_cand_set - verified_cands)
        raise ValueError(f"Blind scoring completed without verifying all candidates: {unverified}")
    return {"sha256_verified": True, "n_candidates": len(expected_cands), "selectors": eval_summary}


def _resolve_analysis_mode(results_root: Path, runs: Dict[str, Dict[str, Any]], mode: str = "auto") -> str:
    if mode in ("stage1", "stage2"):
        return mode
    has_s2 = any(rid.startswith(("s2_", "s2a_", "s2b_", "s2c_", "s2d1_", "s2d2_", "s2d3_", "s2eval_")) for rid in runs)
    has_t1 = any(rid.startswith(("t1_", "t2_")) for rid in runs)
    if (results_root.name == "results_stage2" or has_s2) and not has_t1:
        return "stage2"
    return "stage1"


def _eval_stage2_family(
    family_name: str,
    comparisons: Sequence[Tuple[str, str, Sequence[str], Sequence[str], Optional[float]]],
    runs: Dict[str, Dict[str, Any]],
    get_paired: Any,
    *,
    num_bootstrap: int,
    allow_eval_hash_mismatch: bool,
) -> List[Dict[str, Any]]:
    """
    Evaluate a pre-registered Stage-2 comparison family (3-Seed `seed3` or 1-Seed `pair1`)
    with shared `core6_eval_hash` guard, optional equivalence margin (`eq_margin`), BH-FDR across benchmarks,
    and Holm-Bonferroni across the family.
    """
    out: List[Dict[str, Any]] = []
    for label, kind, ids_a, ids_b, eq_margin in comparisons:
        pairs_a = [(rid, runs.get(rid)) for rid in ids_a]
        pairs_b = [(rid, runs.get(rid)) for rid in ids_b]
        present_runs = [(rid, rm) for rid, rm in (pairs_a + pairs_b) if rm is not None]
        ok_proto, proto_msg = _check_core6_protocol_consistency(
            present_runs, allow_eval_hash_mismatch=allow_eval_hash_mismatch, context=f"{family_name} / {label}"
        )
        pa_list = [get_paired(rid) for rid in ids_a]
        pb_list = [get_paired(rid) for rid in ids_b]
        macs_a = [float(rm["macro_avg"]) for _, rm in pairs_a if rm and "macro_avg" in rm]
        macs_b = [float(rm["macro_avg"]) for _, rm in pairs_b if rm and "macro_avg" in rm]
        is_exploratory = "[Exploratory post-selection]" in label
        entry: Dict[str, Any] = {
            "label": label,
            "kind": kind,
            "is_exploratory": is_exploratory,
            "ids_a": list(ids_a),
            "ids_b": list(ids_b),
            "eq_margin": eq_margin,
            "mean_a_metrics": (sum(macs_a) / len(macs_a)) if macs_a else None,
            "mean_b_metrics": (sum(macs_b) / len(macs_b)) if macs_b else None,
            "protocol_ok": ok_proto,
            "paired_available": False,
        }
        if not ok_proto:
            entry["warning"] = proto_msg
        elif all(x is not None for x in pa_list) and all(x is not None for x in pb_list):
            if kind == "seed3":
                boot = joint_seed_item_bootstrap(
                    pa_list,
                    pb_list if len(pb_list) > 1 else pb_list[0],
                    num_resamples=num_bootstrap,
                    seed=42,
                    eq_margin=eq_margin,
                )
                entry["paired_available"] = True
                entry["bootstrap"] = {
                    "num_resamples": num_bootstrap,
                    "n_seeds": boot["n_seeds"],
                    "macro": {
                        "mean_a": boot["mean_a"],
                        "mean_b": boot["mean_b"],
                        "diff": boot["obs_macro_diff"],
                        "ci_low": boot["ci_low"],
                        "ci_high": boot["ci_high"],
                        "p_value": boot["p_cond"],
                        "within_eq_margin": boot.get("within_eq_margin"),
                    },
                    "benchmarks": boot["benchmarks"],
                }
            else:
                boot = paired_bootstrap_macro_and_benchmarks(pa_list[0], pb_list[0], num_resamples=num_bootstrap, seed=42)
                b_keys = [k for k in BENCH_ORDER if k in boot["benchmarks"]]
                b_qvals = _bh_fdr([boot["benchmarks"][k]["p_value"] for k in b_keys])
                for k, qv in zip(b_keys, b_qvals):
                    boot["benchmarks"][k]["q_bh"] = qv
                if eq_margin is not None:
                    bm = boot["macro"]
                    bm["within_eq_margin"] = (bm["ci_low"] >= -eq_margin and bm["ci_high"] <= eq_margin)
                entry["paired_available"] = True
                entry["bootstrap"] = boot
        out.append(entry)

    conf_indices = [i for i, e in enumerate(out) if not e["is_exploratory"]]
    conf_pvals = [out[i]["bootstrap"]["macro"]["p_value"] if out[i]["paired_available"] else None for i in conf_indices]
    conf_holms = _holm_bonferroni(conf_pvals, m_total=len(conf_indices))
    for i, ph in zip(conf_indices, conf_holms):
        if out[i]["paired_available"]:
            out[i]["bootstrap"]["macro"]["p_holm"] = ph
            out[i]["bootstrap"]["macro"]["holm_family_size"] = len(conf_indices)
    for e in out:
        if e["is_exploratory"] and e["paired_available"]:
            e["bootstrap"]["macro"]["p_holm"] = None
    return out


def _render_stage2_family_table(entries: Sequence[Dict[str, Any]]) -> str:
    rows: List[List[str]] = []
    for e in entries:
        ma = _fmt_pct(e["mean_a_metrics"])
        mb = _fmt_pct(e["mean_b_metrics"])
        diff_pp = _fmt_pp(e["mean_a_metrics"], e["mean_b_metrics"])
        if e["paired_available"]:
            bm = e["bootstrap"]["macro"]
            ci_str = f"[{bm['ci_low']*100:+.2f}, {bm['ci_high']*100:+.2f}] pp"
            p_str = _fmt_p(bm["p_value"])
            ph_str = _fmt_p(bm.get("p_holm"))
            eq_str = "—"
            if e.get("eq_margin") is not None:
                eq_str = "PASS" if bm.get("within_eq_margin") else "FAIL"
            pb = e["bootstrap"]["benchmarks"]
            b_str = ", ".join(
                f"{BENCH_LABELS[k]}:{pb[k].get('diff', pb[k].get('obs_diff', 0.0))*100:+.2f}pp(q={_fmt_p(pb[k].get('q_bh'))})"
                for k in BENCH_ORDER
                if k in pb
            )
        else:
            ci_str = e.get("warning") or "[缺完整 paired]"
            p_str = "—"
            ph_str = "—"
            eq_str = "—"
            b_str = "待补全配对资产"
        rows.append([e["label"], e["kind"], ma, mb, diff_pp, ci_str, p_str, ph_str, eq_str, b_str])
    return _render_md_table(
        ["对比假设 (A vs B)", "类型", "A Macro", "B Macro", "Δ (A−B)", "Macro 95% CI", "双侧 p", "$p_{\\text{Holm}}$", "等效判定", "分榜明细 (含 $q_{\\text{BH}}$)"],
        rows,
    )


def _best_lam_variant(runs: Dict[str, Dict[str, Any]], base_rid: str, lams: Sequence[str] = ("0.25", "0.5", "0.75", "1")) -> Optional[str]:
    cands = [f"{base_rid}_lam{lm}" for lm in lams if f"{base_rid}_lam{lm}" in runs]
    if not cands:
        return base_rid if base_rid in runs else None
    return max(cands, key=lambda r: float(runs[r].get("macro_avg", -1.0)))


def _build_stage2_inference_and_markdown(
    results_root: Path,
    out_dir: Path,
    runs: Dict[str, Dict[str, Any]],
    probes: Dict[str, List[Dict[str, Any]]],
    train_audit: Dict[str, Dict[str, Any]],
    paired_paths: Dict[str, Path],
    audit: Dict[str, Any],
    train_manifests: Dict[str, Dict[str, Any]],
    get_paired: Any,
    incomplete_logs: Sequence[Dict[str, Any]],
    *,
    num_bootstrap: int,
    allow_eval_hash_mismatch: bool,
) -> Tuple[Dict[str, Any], str]:
    # Pre-registered Stage-2 Hypothesis Families
    f2a_specs = [
        (
            "PA-KD r=8 lr=2e-5 (3-Seed) vs SKL r=8 lr=2e-5 (3-Seed)",
            "seed3",
            [f"s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s{s}" for s in (42, 43, 44)],
            [f"s2a_qwen3_1p7b_skl_r8_lr2e-05_s{s}" for s in (42, 43, 44)],
            None,
        ),
        (
            "PA-KD r=8 lr=2e-5 (3-Seed) vs SeqKD r=8 lr=2e-5 (3-Seed)",
            "seed3",
            [f"s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s{s}" for s in (42, 43, 44)],
            [f"s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s{s}" for s in (42, 43, 44)],
            None,
        ),
        (
            "PA-KD r=8 lr=2e-5 (s42) vs Self-KD OrigTraj r=8 (s42)",
            "pair1",
            ["s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s42"],
            ["s2a_qwen3_1p7b_selfkd_origtraj_r8_lr2e-05_s42"],
            None,
        ),
        (
            "PA-KD r=64 lr=2e-4 (s42) vs SKL r=64 lr=2e-4 (lam=1, s42)",
            "pair1",
            ["s2a_qwen3_1p7b_pakd_align1_ce_only_r64_lr0p0002_s42"],
            ["s2a_qwen3_1p7b_skl_r64_lr0p0002_s42_lam1"],
            None,
        ),
        (
            "PA-KD r=64 lr=2e-4 (s42) vs SeqKD r=64 lr=2e-4 (s42)",
            "pair1",
            ["s2a_qwen3_1p7b_pakd_align1_ce_only_r64_lr0p0002_s42"],
            ["s2a_qwen3_1p7b_seqkd_r64_lr0p0002_s42"],
            None,
        ),
    ]
    fam_2a = _eval_stage2_family("Batch 2A", f2a_specs, runs, get_paired, num_bootstrap=num_bootstrap, allow_eval_hash_mismatch=allow_eval_hash_mismatch)

    # MMLU non-inferiority check (> -0.5 pp lower bound) on PA-KD vs SeqKD
    mmlu_noninf = None
    if fam_2a[1]["paired_available"]:
        mb = fam_2a[1]["bootstrap"]["benchmarks"].get("mmlu")
        if mb:
            mmlu_noninf = {
                "diff_pp": mb["obs_diff"] * 100.0,
                "ci_low_pp": mb["ci_low"] * 100.0,
                "ci_high_pp": mb["ci_high"] * 100.0,
                "pass_noninferiority_gt_neg05pp": (mb["ci_low"] * 100.0 > -0.5),
            }

    # Pre-registered PA-KD EOS >= 90% & HumanEval+ SyntaxError & MMLU non-inferiority gates
    pakd_gate_arms = [
        ("PA-KD r=8 lr=2e-5 (s42)", "s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s42", "s2a_qwen3_1p7b_skl_r8_lr2e-05_s42"),
        ("PA-KD r=64 lr=2e-4 (s42)", "s2a_qwen3_1p7b_pakd_align1_ce_only_r64_lr0p0002_s42", "s2a_qwen3_1p7b_skl_r64_lr0p0002_s42_lam1"),
    ]
    orig_1p7_p = get_paired("s2eval_base_qwen3_1p7b_base_7bench_s42")
    he_syn_orig = _summarize_code_failures(orig_1p7_p["humaneval_plus"])["syntax_err"] if (orig_1p7_p and "humaneval_plus" in orig_1p7_p) else None
    pakd_gates: List[Dict[str, Any]] = []
    for glabel, prid, srid in pakd_gate_arms:
        prm = runs.get(prid)
        gsm_p = (prm or {}).get("benchmarks", {}).get("gsm8k", {})
        eos_p = gsm_p.get("natural_eos_rate", gsm_p.get("eos_stop_rate"))
        pp_p = get_paired(prid)
        pp_s = get_paired(srid)
        he_syn_p = _summarize_code_failures(pp_p["humaneval_plus"])["syntax_err"] if (pp_p and "humaneval_plus" in pp_p) else None
        he_syn_s = _summarize_code_failures(pp_s["humaneval_plus"])["syntax_err"] if (pp_s and "humaneval_plus" in pp_s) else None
        syn_pass: Optional[bool] = None
        if he_syn_p is not None and he_syn_s is not None and he_syn_orig is not None:
            syn_pass = (he_syn_p <= he_syn_orig + 2) and (he_syn_p < he_syn_s)
        pakd_gates.append(
            {
                "label": glabel,
                "run_id": prid,
                "baseline_run_id": srid,
                "gsm8k_natural_eos": float(eos_p) if eos_p is not None else None,
                "pass_eos_ge_90pct": (float(eos_p) >= 0.90) if eos_p is not None else None,
                "he_syntax_err": he_syn_p,
                "baseline_skl_he_syntax_err": he_syn_s,
                "orig_he_syntax_err": he_syn_orig,
                "he_syntax_eliminated": syn_pass,
            }
        )

    best_full_1p7_cand = []
    for lr_t in ("1e-06", "2p5e-06", "5e-06", "1e-05"):
        for lm in ("0.25", "0.5", "0.75", "1"):
            rname = f"s2b_qwen3_1p7b_fullkd_lr{lr_t}_s42_lam{lm}"
            if rname in runs:
                best_full_1p7_cand.append(rname)
    best_full_1p7 = max(best_full_1p7_cand, key=lambda r: float(runs[r]["macro_avg"])) if best_full_1p7_cand else "s2b_qwen3_1p7b_fullkd_lr5e-06_s42_lam0.5"
    best_dense_cand = [
        f"s2b_qwen3_1p7b_densekd_lr{lr_t}_s42_lam{lm}"
        for lr_t in ("1e-06", "2p5e-06", "5e-06", "1e-05")
        for lm in ("0.25", "0.5", "0.75", "1")
        if f"s2b_qwen3_1p7b_densekd_lr{lr_t}_s42_lam{lm}" in runs
    ]
    best_dense_1p7 = max(best_dense_cand, key=lambda r: float(runs[r]["macro_avg"])) if best_dense_cand else "s2b_qwen3_1p7b_densekd_lr5e-06_s42_lam0.5"

    f2b_specs = [
        (
            "SKL r=8@2e-5 (3-Seed) vs u1-matched r=64@2.5e-6 (3-Seed) [±1.0pp]",
            "seed3",
            [f"s2a_qwen3_1p7b_skl_r8_lr2e-05_s{s}" for s in (42, 43, 44)],
            [f"s2b_qwen3_1p7b_u1_r64_lr2p5e-06_s{s}" for s in (42, 43, 44)],
            0.010,
        ),
        (
            "SKL r=8@2e-5 (3-Seed) vs u1-matched r=512@3.125e-7 (3-Seed) [±1.0pp]",
            "seed3",
            [f"s2a_qwen3_1p7b_skl_r8_lr2e-05_s{s}" for s in (42, 43, 44)],
            [f"s2b_qwen3_1p7b_u1_r512_lr3p125e-07_s{s}" for s in (42, 43, 44)],
            0.010,
        ),
        (
            "SKL r=8@2e-5 (3-Seed) vs Full-KD 5e-6 (lam=1, 3-Seed)",
            "seed3",
            [f"s2a_qwen3_1p7b_skl_r8_lr2e-05_s{s}" for s in (42, 43, 44)],
            [f"s2b_qwen3_1p7b_fullkd_lr5e-06_s{s}_lam1" for s in (42, 43, 44)],
            None,
        ),
        (
            "SKL r=8@2e-5 (3-Seed) vs Full-KD 5e-6 (WiSE-FT lam=0.5, 3-Seed)",
            "seed3",
            [f"s2a_qwen3_1p7b_skl_r8_lr2e-05_s{s}" for s in (42, 43, 44)],
            [f"s2b_qwen3_1p7b_fullkd_lr5e-06_s{s}_lam0.5" for s in (42, 43, 44)],
            None,
        ),
        (
            "SKL r=8@2e-5 (s42) vs u0.5-matched r=64@7.07e-6 (s42)",
            "pair1",
            ["s2a_qwen3_1p7b_skl_r8_lr2e-05_s42"],
            ["s2b_qwen3_1p7b_u05_r64_lr7p07107e-06_s42"],
            None,
        ),
        (
            "SKL r=8@2e-5 (s42) vs u0.5-matched r=512@2.5e-6 (s42)",
            "pair1",
            ["s2a_qwen3_1p7b_skl_r8_lr2e-05_s42"],
            ["s2b_qwen3_1p7b_u05_r512_lr2p5e-06_s42"],
            None,
        ),
        (
            f"[Exploratory post-selection] SKL r=8@2e-5 (s42) vs Best Full-KD ({best_full_1p7})",
            "pair1",
            ["s2a_qwen3_1p7b_skl_r8_lr2e-05_s42"],
            [best_full_1p7],
            None,
        ),
        (
            f"[Exploratory post-selection] SKL r=8@2e-5 (s42) vs Best Dense-KD ({best_dense_1p7})",
            "pair1",
            ["s2a_qwen3_1p7b_skl_r8_lr2e-05_s42"],
            [best_dense_1p7],
            None,
        ),
    ]
    fam_2b = _eval_stage2_family("Batch 2B", f2b_specs, runs, get_paired, num_bootstrap=num_bootstrap, allow_eval_hash_mismatch=allow_eval_hash_mismatch)

    # Batch 2B Amplitude Competing Fits (u0 vs u0.5 vs u1 & continuous gamma) across Stage-2 1.7B SKL LoRA points
    s2_skl_pts: List[Dict[str, Any]] = []
    for rid, rm in sorted(runs.items()):
        if not rid.startswith(("s2a_qwen3_1p7b_skl_", "s2b_qwen3_1p7b_skl_", "s2b_qwen3_1p7b_u1_", "s2b_qwen3_1p7b_u05_")):
            continue
        if any(rid.endswith(f"_lam{x}") for x in ("0.25", "0.5", "0.75")):
            continue
        amp = _extract_amplitude_from_manifest(rm, linked_manifest=train_manifests.get(rid))
        if amp is None or amp["rank"] <= 0:
            continue
        s2_skl_pts.append({"run_id": rid, **amp, "macro_avg": float(rm["macro_avg"])})
    s2_amp_fit: Dict[str, Any] = {}
    if len(s2_skl_pts) >= 4:
        ys_s2 = [p["macro_avg"] * 100.0 for p in s2_skl_pts]
        vars_out = {}
        for vname, gexp in (("u_0 = s(r)·η (γ=0)", 0.0), ("u_{1/2} = √r·s(r)·η (γ=0.5)", 0.5), ("u_1 = r·s(r)·η (γ=1.0)", 1.0)):
            xs_raw = [(p["rank"] ** gexp) * p["s_r"] * p["effective_lr"] for p in s2_skl_pts]
            xs_log = [math.log10(max(v, 1e-18)) for v in xs_raw]
            vars_out[vname] = {
                "spearman": _spearman(xs_raw, ys_s2),
                "linear_r2": _poly_fit_r2(xs_log, ys_s2, degree=1)["r2"],
                "quad_r2": _poly_fit_r2(xs_log, ys_s2, degree=2)["r2"],
            }
        s2_amp_fit = {"n_points": len(s2_skl_pts), "vars": vars_out}

    f2c_specs = [
        (
            "On-Policy GKD (SRKL ce0) r=8@2e-5 (3-Seed) vs Offline SKL r=8@2e-5 (3-Seed) [±0.75pp]",
            "seed3",
            [f"s2c_qwen3_1p7b_gkd_srkl_ce0_r8_lr2e-05_s{s}" for s in (42, 43, 44)],
            [f"s2a_qwen3_1p7b_skl_r8_lr2e-05_s{s}" for s in (42, 43, 44)],
            0.0075,
        ),
        (
            "r=8@2e-5: Offline Mixed vs Offline SKL",
            "pair1",
            ["s2c_qwen3_1p7b_offline_mixed_srkl_r8_lr2e-05_s42"],
            ["s2a_qwen3_1p7b_skl_r8_lr2e-05_s42"],
            None,
        ),
        (
            "r=8@2e-5: On-Policy GKD (SRKL ce=0) vs Offline Mixed",
            "pair1",
            ["s2c_qwen3_1p7b_gkd_srkl_ce0_r8_lr2e-05_s42"],
            ["s2c_qwen3_1p7b_offline_mixed_srkl_r8_lr2e-05_s42"],
            None,
        ),
        (
            "r=8@2e-5: On-Policy SKL (ce=0.5) vs Offline Mixed",
            "pair1",
            ["s2c_qwen3_1p7b_gkd_skl_ce05_r8_lr2e-05_s42"],
            ["s2c_qwen3_1p7b_offline_mixed_srkl_r8_lr2e-05_s42"],
            None,
        ),
        (
            "r=8@2e-5: On-Policy GKD (SRKL ce=0) vs On-Policy SKL (ce=0.5)",
            "pair1",
            ["s2c_qwen3_1p7b_gkd_srkl_ce0_r8_lr2e-05_s42"],
            ["s2c_qwen3_1p7b_gkd_skl_ce05_r8_lr2e-05_s42"],
            None,
        ),
        (
            "r=64@2e-4: On-Policy GKD (SRKL ce=0) vs Offline SKL (lam=1)",
            "pair1",
            ["s2c_qwen3_1p7b_gkd_srkl_ce0_r64_lr0p0002_s42"],
            ["s2a_qwen3_1p7b_skl_r64_lr0p0002_s42_lam1"],
            None,
        ),
        (
            "r=64@2e-4: On-Policy GKD (SRKL ce=0) vs Offline SKL (WiSE-FT lam=0.5)",
            "pair1",
            ["s2c_qwen3_1p7b_gkd_srkl_ce0_r64_lr0p0002_s42"],
            ["s2a_qwen3_1p7b_skl_r64_lr0p0002_s42_lam0.5"],
            None,
        ),
        (
            "r=64@2e-4: On-Policy GKD (SRKL ce=0) vs Offline Mixed",
            "pair1",
            ["s2c_qwen3_1p7b_gkd_srkl_ce0_r64_lr0p0002_s42"],
            ["s2c_qwen3_1p7b_offline_mixed_srkl_r64_lr0p0002_s42"],
            None,
        ),
        (
            "r=64@2e-4: On-Policy SKL (ce=0.5) vs Offline Mixed",
            "pair1",
            ["s2c_qwen3_1p7b_gkd_skl_ce05_r64_lr0p0002_s42"],
            ["s2c_qwen3_1p7b_offline_mixed_srkl_r64_lr0p0002_s42"],
            None,
        ),
    ]
    fam_2c = _eval_stage2_family("Batch 2C", f2c_specs, runs, get_paired, num_bootstrap=num_bootstrap, allow_eval_hash_mismatch=allow_eval_hash_mismatch)

    best_4b_full_5e6 = _best_lam_variant(runs, "s2d1_qwen3_4b_fullkd_lr5e-06_s42") or "s2d1_qwen3_4b_fullkd_lr5e-06_s42_lam0.5"
    f2d_unified_specs = [
        # 2D.1 Qwen3-4B (fixed pre-registered confirmatory + exploratory post-selection)
        (
            "[2D.1] 4B SKL r=16 lr=2e-5 (3-Seed) vs Orig 4B",
            "seed3",
            [f"s2d1_qwen3_4b_skl_r16_lr2e-05_s{s}" for s in (42, 43, 44)],
            ["s2eval_base_qwen3_4b_base_7bench_s42"],
            None,
        ),
        (
            "[2D.1] 4B SKL r=16 lr=2e-5 (3-Seed) vs 4B SKL r=64 lr=2e-5 (3-Seed)",
            "seed3",
            [f"s2d1_qwen3_4b_skl_r16_lr2e-05_s{s}" for s in (42, 43, 44)],
            [f"s2d1_qwen3_4b_skl_r64_lr2e-05_s{s}" for s in (42, 43, 44)],
            None,
        ),
        (
            "[2D.1] 4B SKL r=16 lr=2e-5 (3-Seed) vs 4B SeqKD r=16 lr=2e-5 (3-Seed)",
            "seed3",
            [f"s2d1_qwen3_4b_skl_r16_lr2e-05_s{s}" for s in (42, 43, 44)],
            [f"s2d1_qwen3_4b_seqkd_r16_lr2e-05_s{s}" for s in (42, 43, 44)],
            None,
        ),
        (
            "[2D.1] 4B FKL r=16 lr=2e-5 (3-Seed) vs 4B SKL r=16 lr=2e-5 (3-Seed)",
            "seed3",
            [f"s2d1_qwen3_4b_fkl_r16_lr2e-05_s{s}" for s in (42, 43, 44)],
            [f"s2d1_qwen3_4b_skl_r16_lr2e-05_s{s}" for s in (42, 43, 44)],
            None,
        ),
        (
            "[2D.1] 4B SKL r=16 lr=2e-5 (s42) vs H200 4B Full-KD 5e-6 (WiSE-FT lam=0.5)",
            "pair1",
            ["s2d1_qwen3_4b_skl_r16_lr2e-05_s42"],
            ["s2d1_qwen3_4b_fullkd_lr5e-06_s42_lam0.5"],
            None,
        ),
        (
            "[2D.1] 4B SKL r=16 lr=2e-5 (s42) vs 4B u1-matched r=64 lr=5e-6",
            "pair1",
            ["s2d1_qwen3_4b_skl_r16_lr2e-05_s42"],
            ["s2d1_qwen3_4b_skl_u1_r64_lr5e-06_s42"],
            None,
        ),
        (
            f"[2D.1][Exploratory post-selection] 4B SKL r=16 (s42) vs Best H200 4B Full-KD ({best_4b_full_5e6})",
            "pair1",
            ["s2d1_qwen3_4b_skl_r16_lr2e-05_s42"],
            [best_4b_full_5e6],
            None,
        ),
        # 2D.2 OLMo-2 1B <- 7B
        (
            "[2D.2] OLMo-2 RKL r=8 lr=2e-5 (3-Seed) vs Orig OLMo-2 1B",
            "seed3",
            [f"s2d2_olmo2_rkl_r8_lr2e-05_s{s}" for s in (42, 43, 44)],
            ["s2eval_base_olmo2_1b_base_7bench_s42"],
            None,
        ),
        (
            "[2D.2] OLMo-2 RKL r=8 lr=2e-5 (3-Seed) vs OLMo-2 RKL r=64 lr=2e-5 (3-Seed)",
            "seed3",
            [f"s2d2_olmo2_rkl_r8_lr2e-05_s{s}" for s in (42, 43, 44)],
            [f"s2d2_olmo2_rkl_r64_lr2e-05_s{s}" for s in (42, 43, 44)],
            None,
        ),
        (
            "[2D.2] OLMo-2 RKL r=64 lr=2e-5 (3-Seed) vs OLMo-2 FKL r=64 lr=2e-5 (3-Seed)",
            "seed3",
            [f"s2d2_olmo2_rkl_r64_lr2e-05_s{s}" for s in (42, 43, 44)],
            [f"s2d2_olmo2_fkl_r64_lr2e-05_s{s}" for s in (42, 43, 44)],
            None,
        ),
        (
            "[2D.2] OLMo-2 RKL r=64 lr=2e-5 (s42) vs SeqKD r=64 lr=2e-5",
            "pair1",
            ["s2d2_olmo2_rkl_r64_lr2e-05_s42"],
            ["s2d2_olmo2_seqkd_r64_lr2e-05_s42"],
            None,
        ),
        (
            "[2D.2] OLMo-2 RKL r=8 lr=2e-5 (s42) vs u1-matched r=256 lr=5e-6",
            "pair1",
            ["s2d2_olmo2_rkl_r8_lr2e-05_s42"],
            ["s2d2_olmo2_rkl_u1_r256_lr5e-06_s42"],
            None,
        ),
        # 2D.3 Qwen3.5 Hybrid Gated DeltaNet
        (
            "[2D.3] Qwen3.5 SKL r=64 lr=2e-5 vs Orig Qwen3.5-2B",
            "pair1",
            ["s2d3_qwen35_skl_r64_lr2e-05_s42"],
            ["s2eval_base_qwen35_2b_base_7bench_s42"],
            None,
        ),
        (
            "[2D.3] Qwen3.5 PA-KD r=16 lr=2e-5 vs Qwen3.5 SKL r=64 lr=2e-5",
            "pair1",
            ["s2d3_qwen35_pakd_r16_lr2e-05_s42"],
            ["s2d3_qwen35_skl_r64_lr2e-05_s42"],
            None,
        ),
        (
            "[2D.3] Qwen3.5 SKL r=64 lr=2e-5 vs Qwen3.5 SeqKD r=64 lr=2e-5",
            "pair1",
            ["s2d3_qwen35_skl_r64_lr2e-05_s42"],
            ["s2d3_qwen35_seqkd_r64_lr2e-05_s42"],
            None,
        ),
    ]
    fam_2d = _eval_stage2_family("Batch 2D (Unified)", f2d_unified_specs, runs, get_paired, num_bootstrap=num_bootstrap, allow_eval_hash_mismatch=allow_eval_hash_mismatch)
    fam_2d1 = [e for e in fam_2d if e["label"].startswith("[2D.1]")]
    fam_2d2 = [e for e in fam_2d if e["label"].startswith("[2D.2]")]
    fam_2d3 = [e for e in fam_2d if e["label"].startswith("[2D.3]")]

    # ZebraLogic OOD consistency + summary (strictly reject CONFLICT / missing Stage-2 hashes!)
    zebra_runs = sorted((r for r in runs.values() if "zebralogic" in (r.get("benchmarks") or {})), key=lambda x: x["run_id"])
    zl_hashes = sorted({_get_zebralogic_eval_hash(zr, strict_stage2=True) for zr in zebra_runs})
    bad_zl_hashes = [
        h
        for h in zl_hashes
        if h.startswith("CONFLICT:")
        or h in ("legacy_unversioned", "unverified_missing_hash", "unverified_missing_zebralogic_hash")
    ]
    if (bad_zl_hashes or len(zl_hashes) > 1) and not allow_eval_hash_mismatch:
        raise ValueError(f"ZebraLogic OOD evaluation hash conflict/mismatch across runs: {zl_hashes}")

    # Cross-node dataset_sha256 consistency audit computed BEFORE dedup across ALL raw manifests
    dataset_sha_audit = audit.get("dataset_sha_audit") or {}
    dsha_status = str(dataset_sha_audit.get("status") or "MISSING")
    dataset_sha_conflicts = {
        **(dataset_sha_audit.get("tag_conflicts") or {}),
        **{f"run:{k}": v for k, v in (dataset_sha_audit.get("run_id_conflicts") or {}).items()},
    }

    # Batch 2B Cross-Rank Physical Drift table (D_W = weight_rel_frob & D_KL = func_drift_kl_orig_top64_tail)
    drift_2b_ids = [
        ("SKL Anchor r=8@2e-5 (s42)", "s2a_qwen3_1p7b_skl_r8_lr2e-05_s42"),
        ("u1 r=32@5e-6", "s2b_qwen3_1p7b_u1_r32_lr5e-06_s42"),
        ("u1 r=64@2.5e-6 (s42)", "s2b_qwen3_1p7b_u1_r64_lr2p5e-06_s42"),
        ("u1 r=128@1.25e-6", "s2b_qwen3_1p7b_u1_r128_lr1p25e-06_s42"),
        ("u1 r=512@3.125e-7 (s42)", "s2b_qwen3_1p7b_u1_r512_lr3p125e-07_s42"),
        ("u0.5 r=64@7.07e-6", "s2b_qwen3_1p7b_u05_r64_lr7p07107e-06_s42"),
        ("u0.5 r=512@2.5e-6", "s2b_qwen3_1p7b_u05_r512_lr2p5e-06_s42"),
    ]
    drift_2b_rows: List[Dict[str, Any]] = []
    for dlabel, drid in drift_2b_ids:
        tr = probes.get(drid)
        rm = runs.get(drid)
        tm_d = train_manifests.get(drid) or {}
        t_steps = int(tm_d.get("target_steps") or 0)
        if not tr and not rm:
            continue
        by_step = {int(r["step"]): r for r in (tr or [])}
        rec100 = by_step.get(100) or {}
        last_step = max(by_step.keys()) if by_step else -1
        final_complete = bool(tr) and t_steps > 0 and last_step == t_steps
        rec_fin = by_step.get(last_step, {}) if final_complete else {}
        final_status = "COMPLETE" if final_complete else (f"INCOMPLETE(step={last_step}/{t_steps})" if tr else "MISSING")
        drift_2b_rows.append(
            {
                "label": dlabel,
                "run_id": drid,
                "target_steps": t_steps,
                "last_probe_step": last_step,
                "final_complete": final_complete,
                "final_status": final_status,
                "dw_step100": rec100.get("probe/weight_rel_frob"),
                "dw_final": rec_fin.get("probe/weight_rel_frob") if final_complete else None,
                "dkl_step100": rec100.get("probe/func_drift_kl_orig_top64_tail", rec100.get("probe/func_drift_kl_orig")),
                "dkl_final": rec_fin.get("probe/func_drift_kl_orig_top64_tail", rec_fin.get("probe/func_drift_kl_orig")) if final_complete else None,
                "macro_avg": float(rm["macro_avg"]) if (rm and "macro_avg" in rm) else None,
            }
        )

    def _mean_complete_seed3_drift(seed_ids: Sequence[str]) -> Dict[str, Any]:
        dws: List[float] = []
        dkls: List[float] = []
        missing_or_inc: List[str] = []
        for srid in seed_ids:
            tr = probes.get(srid)
            tm_d = train_manifests.get(srid) or {}
            t_steps = int(tm_d.get("target_steps") or 0)
            by_step = {int(r["step"]): r for r in (tr or [])}
            last_step = max(by_step.keys()) if by_step else -1
            if not tr or t_steps <= 0 or last_step != t_steps:
                missing_or_inc.append(f"{srid}(step={last_step}/{t_steps})")
                continue
            rf = by_step[last_step]
            dw_v = rf.get("probe/weight_rel_frob")
            dkl_v = rf.get("probe/func_drift_kl_orig_top64_tail", rf.get("probe/func_drift_kl_orig"))
            if dw_v is None or dkl_v is None or not math.isfinite(float(dw_v)) or float(dw_v) <= 0.0 or not math.isfinite(float(dkl_v)):
                missing_or_inc.append(f"{srid}(invalid_final_probe)")
                continue
            dws.append(float(dw_v))
            dkls.append(float(dkl_v))
        if missing_or_inc or len(dws) != len(seed_ids):
            return {"complete": False, "missing_or_incomplete": missing_or_inc, "dw_mean": None, "dkl_mean": None}
        return {"complete": True, "missing_or_incomplete": [], "dw_mean": sum(dws) / len(dws), "dkl_mean": sum(dkls) / len(dkls)}

    dc_r8 = _mean_complete_seed3_drift([f"s2a_qwen3_1p7b_skl_r8_lr2e-05_s{s}" for s in (42, 43, 44)])
    dc_r64 = _mean_complete_seed3_drift([f"s2b_qwen3_1p7b_u1_r64_lr2p5e-06_s{s}" for s in (42, 43, 44)])
    dc_r512 = _mean_complete_seed3_drift([f"s2b_qwen3_1p7b_u1_r512_lr3p125e-07_s{s}" for s in (42, 43, 44)])
    drift_collapse_check: Dict[str, Any] = {
        "threshold_log10_dw_ratio_abs": 0.25,
        "threshold_dkl_abs_nats": 0.03,
        "r8_3seed": dc_r8,
        "r64_u1_3seed": dc_r64,
        "r512_u1_3seed": dc_r512,
        "status": "MISSING / INCOMPLETE",
        "pass": None,
    }
    if dc_r8["complete"] and dc_r512["complete"]:
        log10_dw_diff = abs(math.log10(dc_r512["dw_mean"] / dc_r8["dw_mean"]))
        dkl_diff = abs(dc_r512["dkl_mean"] - dc_r8["dkl_mean"])
        dc_pass = (log10_dw_diff <= 0.25) and (dkl_diff <= 0.03)
        drift_collapse_check["log10_dw_ratio_abs"] = log10_dw_diff
        drift_collapse_check["dkl_abs_diff_nats"] = dkl_diff
        drift_collapse_check["pass"] = dc_pass
        drift_collapse_check["status"] = "PASS" if dc_pass else "FAIL"

    code_proto_runs = sorted(
        (r for r in runs.values() if _expected_benches_for_run(r, linked_manifest=train_manifests.get(r["run_id"])) == CODE_BENCHES),
        key=lambda x: x["run_id"],
    )
    public_bases = sorted((r for r in runs.values() if r["run_id"].startswith("s2eval_base_")), key=lambda x: x["run_id"])
    q35_runs = sorted((r for r in runs.values() if r["run_id"].startswith("s2d3_qwen35_")), key=lambda x: x["run_id"])

    # Build Stage-2 Markdown Report
    md: List[str] = []
    md.append("# LLM-Neo (2027) Stage-2 独立全量实测总表与预注册统计推断报告")
    md.append("")
    md.append(
        f"> **数据源目录**：`{results_root}`（只读扫描 `{audit['total_raw_metrics_files']}` 份指标文件，去重得 **`{audit['unique_runs']}`** 个唯一评测变体、"
        f"**`{audit['unique_train_manifests']}`** 份训练 manifest、**`{audit['verified_paired_files']}`** 份 0 误差逐榜校验 `paired_*.jsonl.zst`；"
        f"7 榜 ZebraLogic 完整率：`{audit['all_7_bench_complete']}/{audit['all_7_bench_expected']}`；代码四协议诊断单元：`{audit['code_protocol_diagnostic_runs']}`）。"
    )
    if dsha_status == "PASS":
        dsha_msg = f"PASS (0 冲突, {dataset_sha_audit.get('raw_manifest_count', 0)} 份原始 manifest 全验)"
    elif dsha_status == "FAIL":
        dsha_msg = (
            f"MISSING / FAIL (损坏 train_manifest.json: {dataset_sha_audit.get('corrupt_manifest_count', 0)} 份, "
            f"缺失: {dataset_sha_audit.get('missing_dataset_sha_count', 0)} 份)"
        )
    elif dsha_status == "MISSING":
        dsha_msg = f"MISSING / FAIL (缺失有效 64 位 dataset_sha256: {dataset_sha_audit.get('missing_dataset_sha_count', 0)}/{dataset_sha_audit.get('raw_manifest_count', 0)})"
    else:
        dsha_msg = f"CONFLICT {dataset_sha_conflicts}"
    md.append(
        f"> **数据呈现规范**：所有对照组严格将基座 `Orig` 置于第 1 行；仅报原始分数与真实 `pp` 差值；主 6 榜统一校验 `core6_eval_hash`；"
        f"**跨节点 `dataset_sha256` 同源审计**：{dsha_msg}。"
    )
    md.append("")

    md.append("## 0. Stage-2 资产完整度、训练步数与公开基座 7 榜基线")
    if incomplete_logs:
        inc_rows = [
            [f"`{ta['run_id']}`", str(ta["max_step"]), str(ta.get("target_steps", "—")), _fmt_lr(ta["last_lr"]), f"`{ta['path']}`"]
            for ta in incomplete_logs
        ]
        md.append(_render_md_table(["Run ID", "最大记录 Step", "Target Steps", "末步 LR", "本地日志路径"], inc_rows))
    else:
        md.append("全部目标训练日志均达到 `target_steps`。")
    md.append("")
    hdr_6b = ["模型 / 实验臂", "MMLU", "ARC-C", "GSM8K", "MATH-500", "HumanEval+", "MBPP+", "6榜 Macro", "Δ vs Ref"]
    if public_bases:
        pb_rows = [_run_to_row(f"`{r['run_id']}`", r, r) for r in public_bases]
        md.append(_render_md_table(hdr_6b, pb_rows))
        md.append("")

    md.append("## 一、Batch 2A 预注册推断族（`PA-KD` 3-Seed 因果消融、自然 EOS 与 32 单元代码协议）")
    md.append(_render_stage2_family_table(fam_2a))
    if pakd_gates:
        gate_strs = []
        for g in pakd_gates:
            eos_tag = "MISSING" if g["pass_eos_ge_90pct"] is None else ("PASS >=90%" if g["pass_eos_ge_90pct"] else "FAIL <90%")
            syn_tag = (
                "MISSING"
                if g["he_syntax_eliminated"] is None
                else ("PASS (<=Orig+2 & <SKL)" if g["he_syntax_eliminated"] else "FAIL")
            )
            gate_strs.append(
                f"`{g['label']}`: GSM8K EOS={_fmt_pct(g['gsm8k_natural_eos'])} ({eos_tag}), "
                f"HE+ SyntaxErr={g['he_syntax_err']} (vs SKL {g['baseline_skl_he_syntax_err']} / Orig {g['orig_he_syntax_err']} -> {syn_tag})"
            )
        md.append("\n> **`PA-KD` 预注册门禁自动检定**：" + "；".join(gate_strs))
    if mmlu_noninf:
        md.append(
            f"\n> **MMLU 非劣性检定 (`PA-KD r=8` vs `SeqKD r=8`, 3-Seed)**：差值 `{mmlu_noninf['diff_pp']:+.2f} pp`，"
            f"95% CI `[{mmlu_noninf['ci_low_pp']:+.2f}, {mmlu_noninf['ci_high_pp']:+.2f}] pp`（下界 > `-0.50 pp` 判定：**"
            f"{'PASS' if mmlu_noninf['pass_noninferiority_gt_neg05pp'] else 'FAIL'}**）。"
        )
    else:
        md.append("\n> **MMLU 非劣性检定 (`PA-KD r=8` vs `SeqKD r=8`, 3-Seed)**：**MISSING**（缺少完整 3-Seed 配对数据，不予判定）。")
    md.append("")
    if code_proto_runs:
        md.append("### 1.2 代码四协议（`P0..P3`, `32` 单元）交叉诊断")
        cp_rows = []
        for cr in code_proto_runs:
            hb = cr["benchmarks"].get("humaneval_plus", {})
            mb = cr["benchmarks"].get("mbpp_plus", {})
            cp_rows.append(
                [
                    f"`{cr['run_id']}`",
                    str(cr.get("code_eval_protocol") or "—"),
                    _fmt_pct(hb.get("accuracy")),
                    _fmt_pct(mb.get("accuracy")),
                    _fmt_num(hb.get("length_mean"), 1),
                    _fmt_num(mb.get("length_mean"), 1),
                ]
            )
        md.append(_render_md_table(["Run ID", "Code Protocol", "HumanEval+", "MBPP+", "HE+ 均长", "MBPP+ 均长"], cp_rows))
        md.append("")

    md.append("## 二、Batch 2B 预注册推断族（$u_1$ vs $u_{1/2}$ 更新幅度匹配、低 LR 内点与 `Full/Dense-KD`）")
    md.append(_render_stage2_family_table(fam_2b))
    if drift_2b_rows:
        md.append("")
        md.append("### 2.2 跨秩物理漂移对照（$D_W$ 权重相对 Frobenius 漂移 & $D_{\\text{KL}}(p_{\\text{orig}}\\|p_\\theta)$）")
        d_md_rows = [
            [
                dr["label"],
                _fmt_num(dr["dw_step100"], 4),
                _fmt_num(dr["dw_final"], 4) if dr["final_complete"] else dr["final_status"],
                _fmt_num(dr["dkl_step100"], 4),
                _fmt_num(dr["dkl_final"], 4) if dr["final_complete"] else dr["final_status"],
                _fmt_pct(dr["macro_avg"]),
            ]
            for dr in drift_2b_rows
        ]
        md.append(_render_md_table(["实验臂", "$D_W$ (Step 100)", "$D_W$ (Final)", "$D_{\\text{KL}}$ (Step 100)", "$D_{\\text{KL}}$ (Final)", "6榜 Macro"], d_md_rows))
        if drift_collapse_check["status"] in ("PASS", "FAIL"):
            md.append(
                f"\n> **Batch 2B 3-Seed 等 $u_1$ 漂移塌缩辅助判定 (`r=8` vs `r=512`)**："
                f"$|\\log_{{10}}(D_W^{{512}}/D_W^{{8}})|={drift_collapse_check['log10_dw_ratio_abs']:.4f}$ (阈值 `<=0.25`)，"
                f"$|D_{{\\text{{KL}}}}^{{512}}-D_{{\\text{{KL}}}}^{{8}}|={drift_collapse_check['dkl_abs_diff_nats']:.4f}$ nats (阈值 `<=0.03`) -> "
                f"**{drift_collapse_check['status']}**（主裁决仍以 6 榜 Macro 3-Seed `±1.0 pp` 配对 CI 为准）。"
            )
        else:
            md.append("\n> **Batch 2B 3-Seed 等 $u_1$ 漂移塌缩辅助判定 (`r=8` vs `r=512`)**：**MISSING / INCOMPLETE**（部分 3-Seed 终步探针缺失或未达 `target_steps`，不予判定）。")
    if s2_amp_fit:
        af_rows = [
            [vn, _fmt_num(vd["spearman"], 4), _fmt_num(vd["linear_r2"], 4), _fmt_num(vd["quad_r2"], 4)]
            for vn, vd in s2_amp_fit["vars"].items()
        ]
        md.append("")
        md.append(f"### 2.3 Stage-2 1.7B `SKL` LoRA 更新幅度竞争拟合（$N={s2_amp_fit['n_points']}$）")
        md.append(_render_md_table(["缩放候选变量", "Spearman $\\rho$", "线性 $R^2$", "二次 $R^2$"], af_rows))
    md.append("")

    md.append("## 三、Batch 2C 预注册推断族（单变量解耦 `On-Policy GKD × 低漂移前沿`）")
    md.append(_render_stage2_family_table(fam_2c))
    md.append("")

    md.append("## 四、Batch 2D 跨尺度 `4B`、`OLMo-2` 与 `Qwen3.5` 预注册统一推断族（同族统一 Holm 校正）")
    md.append("### 4.1 `Qwen3-4B` (含 H200 `4B Full-KD`)")
    md.append(_render_stage2_family_table(fam_2d1))
    md.append("")
    md.append("### 4.2 `OLMo-2 1B <- 7B`")
    md.append(_render_stage2_family_table(fam_2d2))
    md.append("")
    md.append("### 4.3 `Qwen3.5 Hybrid Gated DeltaNet` (623 步完整梯度覆盖)")
    md.append(_render_stage2_family_table(fam_2d3))
    md.append("")
    if q35_runs:
        q35_base = runs.get("s2eval_base_qwen35_2b_base_7bench_s42")
        q35_tea = runs.get("s2eval_base_qwen35_9b_teacher_7bench_s42")
        q35_rows = [
            _run_to_row("**Orig (`Qwen3.5-2B`)**", q35_base, q35_base),
            _run_to_row("Teacher (`Qwen3.5-9B`)", q35_tea, q35_base),
        ] + [_run_to_row(f"`{r['run_id']}`", r, q35_base) for r in q35_runs]
        md.append(_render_md_table(hdr_6b, q35_rows))
        md.append("")

    if zebra_runs:
        md.append(f"## 五、`ZebraLogic-CSP-500` OOD 分层专表（`N={len(zebra_runs)}` 配置，`zebralogic_eval_hash` 唯一数=`{len(zl_hashes)}`）")
        z_rows = []
        for zr in zebra_runs:
            zb = zr["benchmarks"]["zebralogic"]
            bd = zb.get("by_difficulty") or {}
            easy_acc = (bd.get("easy") or {}).get("puzzle_exact_acc", zb.get("easy_acc"))
            med_acc = (bd.get("medium") or {}).get("puzzle_exact_acc", zb.get("medium_acc"))
            hard_acc = (bd.get("hard") or {}).get("puzzle_exact_acc", zb.get("hard_acc"))
            z_rows.append(
                [
                    f"`{zr['run_id']}`",
                    _fmt_pct(zb.get("puzzle_exact_acc", zb.get("accuracy"))),
                    _fmt_pct(zb.get("cell_acc")),
                    _fmt_pct(zb.get("format_valid_rate")),
                    _fmt_pct(easy_acc),
                    _fmt_pct(med_acc),
                    _fmt_pct(hard_acc),
                    str(zb.get("n_items", "—")),
                ]
            )
        md.append(_render_md_table(["Run ID", "Puzzle Exact", "Cell-Level", "Format Valid", "Easy", "Medium", "Hard", "N"], z_rows))
        md.append("")

    md_text = "\n".join(md)
    master_json = {
        "mode": "stage2",
        "audit": audit,
        "incomplete_train_logs": list(incomplete_logs),
        "runs": runs,
        "stage2_family_2a": fam_2a,
        "stage2_2a_mmlu_noninferiority": mmlu_noninf,
        "stage2_2a_pakd_gates": pakd_gates,
        "stage2_dataset_sha_audit": dataset_sha_audit,
        "stage2_dataset_sha_conflicts": dataset_sha_conflicts,
        "stage2_2b_drift_table": drift_2b_rows,
        "stage2_2b_drift_collapse_check": drift_collapse_check,
        "stage2_family_2b": fam_2b,
        "stage2_2b_amplitude_fits": s2_amp_fit,
        "stage2_family_2c": fam_2c,
        "stage2_family_2d": fam_2d,
        "stage2_family_2d1_4b": fam_2d1,
        "stage2_family_2d2_olmo2": fam_2d2,
        "stage2_family_2d3_qwen35": fam_2d3,
        "stage2_qwen35_runs": [r["run_id"] for r in q35_runs],
        "stage2_zebralogic_eval_hashes": zl_hashes,
        "stage2_zebralogic_runs": [r["run_id"] for r in zebra_runs],
        "stage2_code_protocol_runs": [r["run_id"] for r in code_proto_runs],
    }
    payload_json = json.dumps(master_json, indent=2, ensure_ascii=False)
    (out_dir / "master_stage2_metrics.json").write_text(payload_json, encoding="utf-8")
    (out_dir / "MASTER_STAGE2_TABLES.md").write_text(md_text, encoding="utf-8")
    return master_json, md_text


def build_analysis_and_markdown(
    results_root: Path,
    out_dir: Path,
    *,
    num_bootstrap: int = 20000,
    allow_eval_hash_mismatch: bool = False,
    mode: str = "auto",
) -> Tuple[Dict[str, Any], str]:
    _require_numpy("build_analysis_and_markdown")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs, probes, train_audit, paired_paths, audit, train_manifests = _collect_deduplicated_assets_full(results_root)
    resolved_mode = _resolve_analysis_mode(results_root, runs, mode=mode)
    audit["resolved_mode"] = resolved_mode

    orig_1p7 = runs.get("orig_qwen3_1p7b_base")
    teacher_8b = runs.get("teacher_qwen3_8b")
    orig_4b = runs.get("orig_qwen3_4b_base")

    paired_cache: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    def _get_verified_paired(rid: str) -> Optional[Dict[str, List[Dict[str, Any]]]]:
        if rid in paired_cache:
            return paired_cache[rid]
        p = paired_paths.get(rid)
        if p is None:
            return None
        loaded = _read_paired_records(p)
        if rid in runs and not _verify_paired_matches_metrics(loaded, runs[rid], linked_manifest=train_manifests.get(rid)):
            return None
        paired_cache[rid] = loaded
        return loaded

    incomplete_logs = []
    for rid, ta in sorted(train_audit.items()):
        tm = train_manifests.get(rid) or (runs.get(rid, {}).get("provenance") or {}).get("train_manifest") or {}
        target_steps = int(tm.get("target_steps") or 600)
        if rid.startswith(("t1_", "t2_", "t3_scale4b_", "s2_", "s2a_", "s2b_", "s2c_", "s2d")) and ta["max_step"] < target_steps:
            ta_copy = dict(ta)
            ta_copy["target_steps"] = target_steps
            incomplete_logs.append(ta_copy)

    if resolved_mode == "stage2":
        return _build_stage2_inference_and_markdown(
            results_root,
            out_dir,
            runs,
            probes,
            train_audit,
            paired_paths,
            audit,
            train_manifests,
            _get_verified_paired,
            incomplete_logs,
            num_bootstrap=num_bootstrap,
            allow_eval_hash_mismatch=allow_eval_hash_mismatch,
        )

    # --- TEST A: Paired Bootstrap Comparisons ---
    bootstrap_pairs_spec = [
        ("t1_skl_alpha2r_r8_lr2e-5", "orig_qwen3_1p7b_base", "SKL r=8 lr=2e-5 vs Orig"),
        ("t1_skl_alpha2r_r8_lr2e-5", "t1_skl_fullkd_lr2e-5_lam1", "SKL r=8 lr=2e-5 vs Full-KD (lam=1)"),
        ("t1_skl_alpha2r_r8_lr2e-5", "t1_skl_fullkd_lr2e-5_lam0.75", "SKL r=8 lr=2e-5 vs Full-KD (WiSE-FT lam=0.75)"),
        ("t1_skl_alpha2r_r8_lr2e-5", "t1_skl_fullkd_lr2e-5_lam0.5", "SKL r=8 lr=2e-5 vs Full-KD (WiSE-FT lam=0.5)"),
        ("t1_skl_alpha2r_r8_lr2e-5", "t1_skl_densekd_lr2e-5_lam0.5", "SKL r=8 lr=2e-5 vs Dense-KD (WiSE-FT lam=0.5)"),
        ("t1_skl_alpha2r_r8_lr2e-5", "t1_skl_densekd_lr2e-5_lam0.75", "SKL r=8 lr=2e-5 vs Dense-KD (WiSE-FT lam=0.75)"),
        ("t1_skl_alpha2r_r8_lr2e-5", "t1_seqkd_alpha2r_r8_lr2e-5", "SKL r=8 lr=2e-5 vs SeqKD r=8 lr=2e-5"),
        ("t1_skl_fullkd_lr2e-5_lam0.5", "orig_qwen3_1p7b_base", "Full-KD (WiSE-FT lam=0.5) vs Orig"),
        ("t1_skl_densekd_lr2e-5_lam0.5", "orig_qwen3_1p7b_base", "Dense-KD (WiSE-FT lam=0.5) vs Orig"),
        ("t1_skl_fullkd_lr2e-5_lam0.75", "orig_qwen3_1p7b_base", "Full-KD (WiSE-FT lam=0.75) vs Orig"),
        ("t1_skl_fullkd_lr2e-5_lam1", "orig_qwen3_1p7b_base", "Full-KD (lam=1) vs Orig"),
        ("t1_skl_densekd_lr2e-5_lam1", "orig_qwen3_1p7b_base", "Dense-KD (lam=1) vs Orig"),
        ("t1_skl_alpha2r_r64_lr2e-5_lam1", "t1_skl_alpha2r_r64_lr2e-5_lam0.5", "SKL r=64 lr=2e-5 lam=1 vs lam=0.5"),
        ("t1_skl_alpha2r_r64_lr2e-4_lam1", "t2_method_a_intruder_r64", "SKL r=64 lr=2e-4 vs Method A (Intruder)"),
        ("t1_skl_alpha2r_r64_lr2e-4_lam1", "t2_param_pissa_r64", "SKL r=64 lr=2e-4 vs PiSSA r=64"),
        ("t1_skl_alpha2r_r64_lr2e-4_lam1", "t2_method_b_seven_zone_r64", "SKL r=64 lr=2e-4 vs Method B (7-Zone)"),
        ("t1_skl_alpha2r_r64_lr2e-4_lam1", "t2_method_b_dft_r64", "SKL r=64 lr=2e-4 vs DFT"),
        ("t2_obj_onpolicy_gkd_r64", "t1_skl_alpha2r_r64_lr2e-4_lam1", "On-Policy GKD r=64 lr=2e-4 vs Offline SKL r=64 lr=2e-4"),
        ("t2_obj_onpolicy_gkd_r64", "t1_skl_alpha2r_r64_lr2e-4_lam0.5", "On-Policy GKD r=64 lr=2e-4 vs Offline SKL r=64 lr=2e-4 (WiSE-FT lam=0.5)"),
        ("t1_skl_alpha2r_r8_lr2e-5", "t2_obj_onpolicy_gkd_r64", "Offline SKL r=8 lr=2e-5 vs On-Policy GKD r=64 lr=2e-4"),
        ("t3_scale4b_skl_r16_lr2e-5", "orig_qwen3_4b_base", "4B SKL r=16 lr=2e-5 vs Orig 4B"),
        ("t3_scale4b_skl_r16_lr2e-5", "t3_scale4b_seqkd_r16_lr2e-5", "4B SKL r=16 lr=2e-5 vs 4B SeqKD r=16 lr=2e-5"),
        ("t3_scale4b_skl_r16_lr2e-5", "t3_scale4b_skl_r64_lr2e-5", "4B SKL r=16 lr=2e-5 vs 4B SKL r=64 lr=2e-5"),
        ("t3_scale4b_fkl_r64_lr1e-4", "t3_scale4b_skl_r64_lr1e-4", "4B FKL r=64 lr=1e-4 vs 4B SKL r=64 lr=1e-4"),
        ("t3_olmo_rkl_r64", "t3_olmo_fkl_r64", "OLMo-2 1B RKL r=64 vs FKL r=64"),
    ]
    bootstrap_results: List[Dict[str, Any]] = []
    for rid_a, rid_b, label in bootstrap_pairs_spec:
        pa = _get_verified_paired(rid_a)
        pb = _get_verified_paired(rid_b)
        ra = runs.get(rid_a)
        rb = runs.get(rid_b)
        eh_a = _get_core6_eval_hash(ra) if ra else None
        eh_b = _get_core6_eval_hash(rb) if rb else None
        ok_proto, proto_msg = _check_core6_protocol_consistency(
            [(rid_a, ra), (rid_b, rb)] if (ra and rb) else [],
            allow_eval_hash_mismatch=allow_eval_hash_mismatch,
            context=label,
        )
        eh_mismatch = not ok_proto
        entry: Dict[str, Any] = {
            "label": label,
            "run_a": rid_a,
            "run_b": rid_b,
            "eval_hash_a": eh_a,
            "eval_hash_b": eh_b,
            "eval_hash_mismatch": eh_mismatch,
            "macro_a_metrics": float(ra["macro_avg"]) if ra else None,
            "macro_b_metrics": float(rb["macro_avg"]) if rb else None,
            "paired_available": (pa is not None and pb is not None and not eh_mismatch),
        }
        if eh_mismatch:
            entry["warning"] = proto_msg
        elif pa is not None and pb is not None:
            boot = paired_bootstrap_macro_and_benchmarks(pa, pb, num_resamples=num_bootstrap, seed=42)
            b_keys = [k for k in BENCH_ORDER if k in boot["benchmarks"]]
            b_qvals = _bh_fdr([boot["benchmarks"][k]["p_value"] for k in b_keys])
            for k, qv in zip(b_keys, b_qvals):
                boot["benchmarks"][k]["q_bh"] = qv
            entry["bootstrap"] = boot
        bootstrap_results.append(entry)

    macro_pvals = [br["bootstrap"]["macro"]["p_value"] if br["paired_available"] else None for br in bootstrap_results]
    macro_holms = _holm_bonferroni(macro_pvals)
    for br, ph in zip(bootstrap_results, macro_holms):
        if br["paired_available"]:
            br["bootstrap"]["macro"]["p_holm"] = ph

    # Fixed Joint (3-Seed x Item) Stratified Bootstrap (enforce shared core6_eval_hash)
    seed_rids_3 = ("t1_skl_alpha2r_r8_lr2e-5", "t1_seed43_skl_alpha2r_r8_lr2e-5", "t1_seed44_skl_alpha2r_r8_lr2e-5")
    p_orig = _get_verified_paired("orig_qwen3_1p7b_base")
    p_seeds = [_get_verified_paired(r) for r in seed_rids_3]
    seed_run_pairs = [(r, runs[r]) for r in seed_rids_3 if r in runs]
    if orig_1p7 is not None:
        seed_run_pairs.append(("orig_qwen3_1p7b_base", orig_1p7))
    seed_hashes_ok, _ = _check_core6_protocol_consistency(
        seed_run_pairs, allow_eval_hash_mismatch=allow_eval_hash_mismatch, context="Stage-1 3-Seed vs Orig"
    )
    joint_3seed_boot = {}
    if seed_hashes_ok and p_orig is not None and all(p is not None for p in p_seeds):
        joint_3seed_boot = joint_seed_item_bootstrap(p_seeds, p_orig, num_resamples=num_bootstrap, seed=123)  # type: ignore[arg-type]

    # --- TEST B & NEW TABLE B-2: Rank-Coupled Update Magnitude Scaling (manifest-first, fallback Stage-1 rule) ---
    scaling_points: List[Dict[str, Any]] = []
    orig_mmlu = _bench_acc(orig_1p7, "mmlu") if orig_1p7 else None
    orig_arcc = _bench_acc(orig_1p7, "arc_challenge") if orig_1p7 else None
    for rule in ("alpha_2r", "rslora", "fixed_alpha"):
        for rank in (8, 32, 64, 128, 512):
            if rule in ("rslora", "fixed_alpha") and rank == 32:
                continue
            for lr_s in LRS:
                r_obj = _lookup_t1_skl_lora(runs, rule, rank, lr_s)
                if r_obj is None:
                    continue
                mf_amp = _extract_amplitude_from_manifest(r_obj, linked_manifest=train_manifests.get(r_obj["run_id"]))
                if mf_amp is not None:
                    s_val = mf_amp["s_r"]
                    eta = mf_amp["effective_lr"]
                    u0, u_half, u1 = mf_amp["u0"], mf_amp["u_half"], mf_amp["u1"]
                else:
                    s_val = _effective_scaling(rule, rank)
                    eta = float(lr_s)
                    u0, u_half, u1 = s_val * eta, math.sqrt(rank) * s_val * eta, rank * s_val * eta
                mac = float(r_obj["macro_avg"])
                mmlu_acc = _bench_acc(r_obj, "mmlu")
                arcc_acc = _bench_acc(r_obj, "arc_challenge")
                gsm = _bench_acc(r_obj, "gsm8k")
                m500 = _bench_acc(r_obj, "math500")
                he = _bench_acc(r_obj, "humaneval_plus")
                mbpp = _bench_acc(r_obj, "mbpp_plus")
                math2 = (gsm + m500) / 2.0 if (gsm is not None and m500 is not None) else None
                nonmath4 = (
                    (mmlu_acc + arcc_acc + he + mbpp) / 4.0
                    if all(v is not None for v in (mmlu_acc, arcc_acc, he, mbpp))
                    else None
                )
                scaling_points.append(
                    {
                        "run_id": r_obj["run_id"],
                        "rule": rule,
                        "rank": rank,
                        "lr": eta,
                        "lr_str": lr_s,
                        "s_r": s_val,
                        "eff_step": u0,
                        "u0": u0,
                        "u_half": u_half,
                        "u1": u1,
                        "log10_eff_step": math.log10(u0),
                        "macro_avg": mac,
                        "math2": math2,
                        "nonmath4": nonmath4,
                        "mmlu": mmlu_acc,
                        "mmlu_delta": (mmlu_acc - orig_mmlu) if (mmlu_acc is not None and orig_mmlu is not None) else None,
                        "arcc_delta": (arcc_acc - orig_arcc) if (arcc_acc is not None and orig_arcc is not None) else None,
                    }
                )

    seqkd_points: List[Dict[str, Any]] = []
    for rule in ("alpha_2r", "fixed_alpha"):
        for rank in (8, 64, 512):
            for lr_s in LRS:
                r_obj = _lookup_t1_seqkd_lora(runs, rule, rank, lr_s)
                if r_obj is None:
                    continue
                mf_amp = _extract_amplitude_from_manifest(r_obj, linked_manifest=train_manifests.get(r_obj["run_id"]))
                if mf_amp is not None:
                    s_val, eta, u0, u_half, u1 = mf_amp["s_r"], mf_amp["effective_lr"], mf_amp["u0"], mf_amp["u_half"], mf_amp["u1"]
                else:
                    s_val = _effective_scaling(rule, rank)
                    eta = float(lr_s)
                    u0, u_half, u1 = s_val * eta, math.sqrt(rank) * s_val * eta, rank * s_val * eta
                gsm = _bench_acc(r_obj, "gsm8k")
                m500 = _bench_acc(r_obj, "math500")
                mmlu_acc = _bench_acc(r_obj, "mmlu")
                arcc_acc = _bench_acc(r_obj, "arc_challenge")
                he = _bench_acc(r_obj, "humaneval_plus")
                mbpp = _bench_acc(r_obj, "mbpp_plus")
                seqkd_points.append(
                    {
                        "run_id": r_obj["run_id"],
                        "rule": rule,
                        "rank": rank,
                        "lr": eta,
                        "lr_str": lr_s,
                        "s_r": s_val,
                        "eff_step": u0,
                        "u0": u0,
                        "u_half": u_half,
                        "u1": u1,
                        "log10_eff_step": math.log10(u0),
                        "macro_avg": float(r_obj["macro_avg"]),
                        "math2": (gsm + m500) / 2.0 if (gsm is not None and m500 is not None) else None,
                        "nonmath4": (mmlu_acc + arcc_acc + he + mbpp) / 4.0 if all(v is not None for v in (mmlu_acc, arcc_acc, he, mbpp)) else None,
                    }
                )

    uniq_scaling_pts = list({p["run_id"]: p for p in scaling_points}.values())
    uniq_seqkd_pts = list({p["run_id"]: p for p in seqkd_points}.values())

    def _fit_power_family(pts: Sequence[Dict[str, Any]], tag: str) -> Dict[str, Any]:
        ys = [p["macro_avg"] * 100.0 for p in pts]
        res: Dict[str, Any] = {"tag": tag, "n": len(pts), "vars": {}}
        for vname, gexp in (("u_0 = s(r)·η (γ=0)", 0.0), ("u_{1/2} = √r·s(r)·η (γ=0.5)", 0.5), ("u_1 = r·s(r)·η (γ=1.0)", 1.0)):
            xs_raw = [(p["rank"] ** gexp) * p["s_r"] * p["lr"] for p in pts]
            xs_log = [math.log10(v) for v in xs_raw]
            res["vars"][vname] = {
                "gamma": gexp,
                "spearman": _spearman(xs_raw, ys),
                "pearson_log": _pearson(xs_log, ys),
                "linear_r2": _poly_fit_r2(xs_log, ys, degree=1)["r2"],
                "quad_r2": _poly_fit_r2(xs_log, ys, degree=2)["r2"],
            }
        best_g, best_abs, best_rho, best_r2 = 0.0, -1.0, 0.0, 0.0
        for g_int in range(0, 31):
            g = g_int * 0.05
            xs_raw = [(p["rank"] ** g) * p["s_r"] * p["lr"] for p in pts]
            rho = _spearman(xs_raw, ys)
            if math.isfinite(rho) and abs(rho) > best_abs:
                best_abs = abs(rho)
                best_g, best_rho = g, rho
                best_r2 = _poly_fit_r2([math.log10(v) for v in xs_raw], ys, degree=1)["r2"]
        res["best_gamma_grid"] = {"gamma": best_g, "spearman": best_rho, "linear_r2": best_r2}
        return res

    uniq_skl_43 = [p for p in uniq_scaling_pts if p["run_id"] != "t1_skl_alpha2r_r8_lr2e-4"]
    seq_ids = {(p["rule"], p["rank"], p["lr_str"]) for p in uniq_seqkd_pts}
    shared_20_skl = [p for p in uniq_scaling_pts if (p["rule"], p["rank"], p["lr_str"]) in seq_ids]
    power_fits = [
        _fit_power_family(uniq_scaling_pts, "SKL LoRA Full Grid (N=44)"),
        _fit_power_family(uniq_skl_43, "SKL LoRA Excl. 313-step r8_lr2e-4 (N=43)"),
        _fit_power_family(uniq_seqkd_pts, "SeqKD LoRA Grid (N=20)"),
        _fit_power_family(shared_20_skl, "SKL on SeqKD-Shared 20 Grid (N=20)"),
    ]

    xs_skl = [p["log10_eff_step"] for p in uniq_scaling_pts]
    ys_skl = [p["macro_avg"] * 100.0 for p in uniq_scaling_pts]
    ys_mmlu_d = [p["mmlu_delta"] * 100.0 for p in uniq_scaling_pts if p["mmlu_delta"] is not None]
    xs_mmlu_d = [p["log10_eff_step"] for p in uniq_scaling_pts if p["mmlu_delta"] is not None]
    xs_seq = [p["log10_eff_step"] for p in uniq_seqkd_pts]
    ys_seq = [p["macro_avg"] * 100.0 for p in uniq_seqkd_pts]
    scaling_fits = {
        "skl_macro_vs_log10_eff_step": {
            "spearman": _spearman(xs_skl, ys_skl),
            "linear": _poly_fit_r2(xs_skl, ys_skl, degree=1),
            "quadratic": _poly_fit_r2(xs_skl, ys_skl, degree=2),
        },
        "skl_mmlu_delta_vs_log10_eff_step": {
            "spearman": _spearman(xs_mmlu_d, ys_mmlu_d),
            "linear": _poly_fit_r2(xs_mmlu_d, ys_mmlu_d, degree=1),
        },
        "seqkd_macro_vs_log10_eff_step": {
            "spearman": _spearman(xs_seq, ys_seq),
            "linear": _poly_fit_r2(xs_seq, ys_seq, degree=1),
            "quadratic": _poly_fit_r2(xs_seq, ys_seq, degree=2),
        },
        "power_family_fits": power_fits,
    }

    eff_step_groups: Dict[str, List[Dict[str, Any]]] = {}
    for p in uniq_scaling_pts:
        eff_step_groups.setdefault(f"{p['eff_step']:.1e}", []).append(p)
    matched_eff_collisions = {k: v for k, v in sorted(eff_step_groups.items(), key=lambda kv: float(kv[0])) if len(v) >= 2}

    # --- TEST C & NEW TABLE C-2 ---
    skl_lookup_by_id = {p["run_id"]: p for p in uniq_scaling_pts}
    probe_joined: List[Dict[str, Any]] = []
    rel_depth_counts: Dict[str, int] = {}
    for p_rid, trace in sorted(probes.items()):
        m_run = runs.get(p_rid) or runs.get(f"{p_rid}_lam1")
        if m_run is None or "macro_avg" not in m_run:
            continue
        by_s = {int(r["step"]): r for r in trace}
        s_final = trace[-1]
        _, _, map_tag = _relative_cka_extract(s_final)
        cka_final = s_final.get("probe/cka_mean")
        if cka_final is None or not math.isfinite(float(cka_final)):
            continue
        rel_depth_counts[map_tag] = rel_depth_counts.get(map_tag, 0) + 1

        def _enrich(rec: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            if rec is None:
                return None
            sh, fn, _ = _relative_cka_extract(rec)
            out_r = dict(rec)
            if sh is not None:
                out_r["_rel_shallow"] = sh
            if fn is not None:
                out_r["_rel_final"] = fn
            return out_r

        sp_meta = skl_lookup_by_id.get(m_run["run_id"])
        mf_amp = _extract_amplitude_from_manifest(m_run, linked_manifest=train_manifests.get(m_run["run_id"]))
        u1_val = mf_amp["u1"] if mf_amp else (sp_meta["u1"] if sp_meta else None)
        probe_joined.append(
            {
                "probe_run_id": p_rid,
                "metrics_run_id": m_run["run_id"],
                "macro_avg": float(m_run["macro_avg"]),
                "mmlu": _bench_acc(m_run, "mmlu"),
                "map_tag": map_tag,
                "u1": u1_val,
                "log10_u1": math.log10(u1_val) if (u1_val and u1_val > 0) else None,
                "final_step": int(s_final["step"]),
                "s50": _enrich(by_s.get(50)),
                "s100": _enrich(by_s.get(100)),
                "s_final": _enrich(s_final),
            }
        )

    def _probe_corr_subset(items: Sequence[Dict[str, Any]], tag: str, *, include_partial: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {"tag": tag, "n_runs": len(items)}
        metric_specs = [
            ("probe/cka_mean", "CKA Mean", False),
            ("_rel_final", "CKA 末层 (相对 d100)", False),
            ("_rel_shallow", "CKA 浅层 (相对 d25)", False),
            ("probe/cka_s28_t36", "CKA 末层 (s28_t36 固定键)", False),
            ("probe/cka_s7_t9", "CKA 浅层 (s7_t9 固定键)", False),
            ("probe/kd", "-Val KD (越低越好)", True),
            ("probe/ce", "-Val CE (越低越好)", True),
        ]
        for stage_key in ("s50", "s100", "s_final"):
            sub = [it for it in items if it[stage_key] is not None]
            if len(sub) < 4:
                continue
            res_stage: Dict[str, Any] = {}
            for metric_key, mlabel, neg in metric_specs:
                valid = [
                    it
                    for it in sub
                    if metric_key in it[stage_key] and math.isfinite(float(it[stage_key][metric_key]))
                ]
                if len(valid) < 4:
                    continue
                xs_raw = [float(it[stage_key][metric_key]) for it in valid]
                xs_signed = [-x if neg else x for x in xs_raw]
                ys_m = [it["macro_avg"] for it in valid]
                part_rho = float("nan")
                if include_partial:
                    with_u1 = [it for it in valid if it.get("log10_u1") is not None]
                    if len(with_u1) >= 6:
                        part_rho = _partial_spearman(
                            [-float(it[stage_key][metric_key]) if neg else float(it[stage_key][metric_key]) for it in with_u1],
                            [it["macro_avg"] for it in with_u1],
                            [float(it["log10_u1"]) for it in with_u1],
                        )
                res_stage[metric_key] = {
                    "label": mlabel,
                    "n_valid": len(valid),
                    "spearman_raw": _spearman(xs_raw, ys_m),
                    "spearman_signed": _spearman(xs_signed, ys_m),
                    "partial_spearman_u1": part_rho,
                    "top3_hit": _topk_hit(xs_raw, ys_m, k=3, lower_is_better=neg),
                    "top5_hit": _topk_hit(xs_raw, ys_m, k=5, lower_is_better=neg),
                    "regret_at_1": _regret_at_k(xs_raw, ys_m, k=1, lower_is_better=neg),
                    "regret_at_3": _regret_at_k(xs_raw, ys_m, k=3, lower_is_better=neg),
                }
            out[stage_key] = res_stage
        return out

    t1_skl_probes = [it for it in probe_joined if it["probe_run_id"].startswith("t1_skl_") and "seed" not in it["probe_run_id"]]
    t1_skl_lora_probes = [it for it in t1_skl_probes if "fullkd" not in it["probe_run_id"] and "densekd" not in it["probe_run_id"]]
    s4b_all_probes = [it for it in probe_joined if it["probe_run_id"].startswith("t3_scale4b_")]
    s4b_skl_probes = [it for it in s4b_all_probes if "_skl_" in it["probe_run_id"]]
    probe_correlations = {
        "all_distilled_with_cka": _probe_corr_subset(probe_joined, "All Distilled Runs w/ CKA"),
        "tier1_skl_all": _probe_corr_subset(t1_skl_probes, "Tier-1 SKL (LoRA + Dense + Full)"),
        "tier1_skl_lora_only": _probe_corr_subset(t1_skl_lora_probes, "Tier-1 SKL LoRA Only", include_partial=True),
        "scale4b_all": _probe_corr_subset(s4b_all_probes, "4B All Distilled w/ CKA"),
        "scale4b_skl_only": _probe_corr_subset(s4b_skl_probes, "4B SKL Only"),
    }

    # --- NEW TABLE E-1 ---
    e1_targets = [
        ("Orig (`Qwen3-1.7B-Base`)", "orig_qwen3_1p7b_base"),
        ("Teacher (`Qwen3-8B`)", "teacher_qwen3_8b"),
        ("`t1_seqkd_alpha2r_r8_lr2e-5`", "t1_seqkd_alpha2r_r8_lr2e-5"),
        ("`t1_seqkd_alpha2r_r64_lr2e-4`", "t1_seqkd_alpha2r_r64_lr2e-4"),
        ("`t1_skl_alpha2r_r8_lr2e-5`", "t1_skl_alpha2r_r8_lr2e-5"),
        ("`t1_skl_alpha2r_r64_lr2e-4_lam1`", "t1_skl_alpha2r_r64_lr2e-4_lam1"),
        ("`t2_obj_onpolicy_gkd_r64`", "t2_obj_onpolicy_gkd_r64"),
        ("`t2_method_b_dft_r64`", "t2_method_b_dft_r64"),
        ("Orig 4B (`Qwen3-4B-Base`)", "orig_qwen3_4b_base"),
        ("`t3_scale4b_skl_r16_lr2e-5`", "t3_scale4b_skl_r16_lr2e-5"),
        ("`t3_scale4b_seqkd_r16_lr2e-5`", "t3_scale4b_seqkd_r16_lr2e-5"),
        ("Qwen3.5 Orig (`t3_qwen35_orig`)", "t3_qwen35_orig"),
        ("Qwen3.5 Teacher (`t3_qwen35_teacher`)", "t3_qwen35_teacher"),
        ("Qwen3.5 `SeqKD r64`", "t3_qwen35_seqkd_r64"),
        ("Qwen3.5 `SKL r8`", "t3_qwen35_skl_r8"),
        ("Qwen3.5 `SKL r64`", "t3_qwen35_skl_r64"),
        ("Qwen3.5 `SKL r256`", "t3_qwen35_skl_r256"),
        ("Qwen3.5 `Method AB r64`", "t3_qwen35_method_ab_r64"),
    ]
    e1_rows_data: List[Dict[str, Any]] = []
    for lbl, rid in e1_targets:
        rm = runs.get(rid)
        if not rm:
            continue
        benches = rm.get("benchmarks", {})
        gsm_b = benches.get("gsm8k", {})
        he_b = benches.get("humaneval_plus", {})
        mbpp_b = benches.get("mbpp_plus", {})
        pr = _get_verified_paired(rid)
        he_stat = _summarize_code_failures(pr["humaneval_plus"]) if (pr and "humaneval_plus" in pr) else None
        mbpp_stat = _summarize_code_failures(pr["mbpp_plus"]) if (pr and "mbpp_plus" in pr) else None
        e1_rows_data.append(
            {
                "label": lbl,
                "run_id": rid,
                "gsm_eos": gsm_b.get("eos_stop_rate"),
                "gsm_len": gsm_b.get("length_mean"),
                "he_eos": he_b.get("eos_stop_rate"),
                "he_len": he_b.get("length_mean"),
                "he_acc": he_b.get("accuracy"),
                "he_stat": he_stat,
                "mbpp_eos": mbpp_b.get("eos_stop_rate"),
                "mbpp_len": mbpp_b.get("length_mean"),
                "mbpp_acc": mbpp_b.get("accuracy"),
                "mbpp_stat": mbpp_stat,
            }
        )

    # --- TEST D: 3-Seed Stats ---
    seed_groups_spec = [
        ("SKL alpha_2r r=8 lr=2e-5 (Peak 3-Seed)", ["t1_skl_alpha2r_r8_lr2e-5", "t1_seed43_skl_alpha2r_r8_lr2e-5", "t1_seed44_skl_alpha2r_r8_lr2e-5"]),
        ("SKL alpha_2r r=64 lr=2e-5 (lam=1, 2 seeds)", ["t1_skl_alpha2r_r64_lr2e-5_lam1", "t1_seed43_skl_alpha2r_r64_lr2e-5"]),
        ("SKL alpha_2r r=8 lr=7e-5", ["t1_skl_alpha2r_r8_lr7e-5", "t1_seed43_skl_alpha2r_r8_lr7e-5", "t1_seed44_skl_alpha2r_r8_lr7e-5"]),
        ("SKL alpha_2r r=64 lr=7e-5 (lam=1)", ["t1_skl_alpha2r_r64_lr7e-5_lam1", "t1_seed43_skl_alpha2r_r64_lr7e-5", "t1_seed44_skl_alpha2r_r64_lr7e-5"]),
        ("SeqKD alpha_2r r=8 lr=7e-5", ["t1_seqkd_alpha2r_r8_lr7e-5", "t1_seed43_seqkd_alpha2r_r8_lr7e-5", "t1_seed44_seqkd_alpha2r_r8_lr7e-5"]),
        ("SeqKD alpha_2r r=64 lr=7e-5", ["t1_seqkd_alpha2r_r64_lr7e-5", "t1_seed43_seqkd_alpha2r_r64_lr7e-5", "t1_seed44_seqkd_alpha2r_r64_lr7e-5"]),
        ("SeqKD alpha_2r r=512 lr=7e-5", ["t1_seqkd_alpha2r_r512_lr7e-5", "t1_seed43_seqkd_alpha2r_r512_lr7e-5", "t1_seed44_seqkd_alpha2r_r512_lr7e-5"]),
        ("Method A Intruder r=64 lr=2e-4 (2 seeds)", ["t2_method_a_intruder_r64", "t2_seed43_method_a_intruder_r64"]),
    ]
    seed_stats: List[Dict[str, Any]] = []
    for label, rids in seed_groups_spec:
        present = [runs[r] for r in rids if r in runs]
        if not present:
            continue
        macs = [float(r["macro_avg"]) for r in present]
        mu, sd = _mean_std(macs)
        per_b = {}
        for b in BENCH_ORDER:
            bvs_clean = [v for v in (_bench_acc(r, b) for r in present) if v is not None]
            if bvs_clean:
                bm, bs = _mean_std(bvs_clean)
                per_b[b] = {"mean": bm, "std": bs}
        seed_stats.append(
            {
                "label": label,
                "run_ids": [r["run_id"] for r in present],
                "n_seeds": len(present),
                "macro_values": macs,
                "macro_mean": mu,
                "macro_std": sd,
                "benchmarks": per_b,
            }
        )

    # Stage-2 optional OOD ZebraLogic & 2-bench Code Protocol diagnostic tables
    zebra_runs = sorted((r for r in runs.values() if "zebralogic" in (r.get("benchmarks") or {})), key=lambda x: x["run_id"])
    code_proto_runs = sorted(
        (r for r in runs.values() if set((r.get("benchmarks") or {}).keys()) == set(CODE_BENCHES)),
        key=lambda x: x["run_id"],
    )

    mem_4b_path = results_root / "stage05_a100_80g_4b_memory_table_full.json"
    mem_4b = json.loads(mem_4b_path.read_text(encoding="utf-8")) if mem_4b_path.exists() else {}

    # === Assemble Markdown Document V2 ===
    md: List[str] = []
    md.append("# LLM-Neo (2027) Stage-1/2/3 实测总表与升级版物理诊断报告 (V2)")
    md.append("")
    md.append(
        f"> **数据源目录**：`{results_root}`（只读扫描 `{audit['total_raw_metrics_files']}` 份原始文件，确定性去重得 **`{audit['unique_runs']}`** 组唯一评测模型、"
        f"**`{audit['unique_probe_traces']}`** 条 `probe_trace.jsonl`、**`{audit['verified_paired_files']}`** 份 0 误差逐榜校验 `paired_*.jsonl.zst`；主 6 榜完整率：`{audit['all_6_bench_complete']}/{audit['unique_runs']}`）。"
    )
    md.append(
        f"> **零成本资产恢复结果**：从历史完整 `partial` 与截断 `lam0` 档案共找回并精确核验 `{len(audit['recovery_info']['recovered_from_partial'])}` + `{len(audit['recovery_info']['recovered_from_lam0'])}` 份独立 `paired` 文件（已归档至 `results_stage1/recovered_paired/`）；Bootstrap 升级至 **`{num_bootstrap:,}` 次**（修复 3-Seed 联合重抽为每轮同抽 3 种子共享题号，并追加 Holm-Bonferroni & BH-FDR 校正）。"
    )
    md.append("> **数据呈现规范**：所有对比表均严格将未训练基座 `Orig` 置于第 1 行；仅报告原始准确率与真实 `pp` 差值，不使用任何“保留了 X% 增益”修辞。")
    md.append("")

    md.append("## 0. 资产去重校验、训练日志步数审计与 Stage-0.5 显存壁垒")
    md.append("")
    md.append("### 0.1 跨节点版本冲突去重记录（按验证态 + 完整度 + `eval_hash` + 最新时间戳选优）")
    if audit["version_conflicts_resolved"]:
        conf_rows = [
            [
                c["run_id"],
                f"{c['chosen_macro_pct']:.2f}%",
                c["chosen_eval_hash"],
                ", ".join(f"{v[0]:.2f}% ({v[1]}b)" for v in c["other_versions"]),
                f"`{c['chosen_path']}`",
            ]
            for c in audit["version_conflicts_resolved"]
        ]
        md.append(_render_md_table(["Run ID", "选用最新版本 Macro", "Eval Hash", "已淘汰旧版本 Macro", "选用来源路径"], conf_rows))
    else:
        md.append("无版本冲突。")
    md.append("")

    md.append("### 0.2 本地回收集训练尾段日志步数审计（`train_metrics.jsonl` 低于 600 步记录透明公示）")
    if incomplete_logs:
        inc_rows = [
            [
                f"`{ta['run_id']}`",
                str(ta["max_step"]),
                str(ta["unique_steps"]),
                _fmt_lr(ta["last_lr"]),
                f"`{ta['path']}`",
            ]
            for ta in incomplete_logs
        ]
        md.append(_render_md_table(["Run ID", "最大记录 Step", "唯一步数", "末步 LR", "本地日志路径"], inc_rows))
    else:
        md.append("所有目标本地回收集均完整达到目标步数。")
    md.append("")

    if mem_4b:
        md.append("### 0.3 Stage-0.5 `NVIDIA A100 80GB PCIe` (`79.25 GiB`) 4B 显存壁垒实测（每臂 3 步压测，FP32 主权重+AdamW）")
        mem_rows = [
            [
                f"seq={r.get('seq_len')}, mb={r.get('per_device_batch_size')}",
                str(r.get("arm")),
                f"{r.get('trainable_pct', 0.0):.2f}%",
                str(r.get("status", "")).upper(),
                f"{r.get('peak_allocated_gib', 0.0):.2f} GiB",
                f"{r.get('peak_reserved_gib', 0.0):.2f} GiB",
            ]
            for r in mem_4b.get("rows", [])
        ]
        md.append(_render_md_table(["长度与微批", "参数化方案", "可训练参数占比", "状态", "峰值 Allocated", "峰值 Reserved"], mem_rows))
        md.append("")

    # Hypothesis A
    md.append("## 一、检验 A：固定前向乘数下的秩谱、`WiSE-FT` 恢复与 20,000 次分层配对检验")
    md.append("")
    hdr_6b = ["模型 / 实验臂", "MMLU", "ARC-C", "GSM8K", "MATH-500", "HumanEval+", "MBPP+", "6榜 Macro", "Δ vs Orig"]
    for lr_s in ("2e-5", "7e-5"):
        md.append(f"### 1.{1 if lr_s=='2e-5' else 2} `lr = {lr_s}` 下的 Rank 对比 vs `Dense-KD` vs `Full-KD` (含 `WiSE-FT`)")
        rows_a: List[List[str]] = [
            _run_to_row("**Orig (`Qwen3-1.7B-Base`)**", orig_1p7, orig_1p7),
            _run_to_row("Teacher (`Qwen3-8B`)", teacher_8b, orig_1p7),
        ]
        for rnk in (8, 32, 64, 128, 512):
            rows_a.append(_run_to_row(f"LoRA `alpha_2r` `r={rnk}` (`lam=1`)", _lookup_t1_skl_lora(runs, "alpha_2r", rnk, lr_s, lam="1"), orig_1p7))
        if lr_s == "2e-5":
            for lam in ("0.25", "0.5", "0.75"):
                rows_a.append(_run_to_row(f"LoRA `alpha_2r` `r=64` (`WiSE-FT lam={lam}`)", runs.get(f"t1_skl_alpha2r_r64_lr{lr_s}_lam{lam}"), orig_1p7))
        for lam in ("1", "0.75", "0.5", "0.25"):
            rows_a.append(_run_to_row(f"Same-Module `Dense-KD` (`lam={lam}`)", runs.get(f"t1_skl_densekd_lr{lr_s}_lam{lam}"), orig_1p7))
        for lam in ("1", "0.75", "0.5", "0.25"):
            rows_a.append(_run_to_row(f"`Full-KD` (`lam={lam}`)", runs.get(f"t1_skl_fullkd_lr{lr_s}_lam{lam}"), orig_1p7))
        md.append(_render_md_table(hdr_6b, rows_a))
        md.append("")

    md.append(f"### 1.3 `{num_bootstrap:,}` 次逐题分层配对 Bootstrap 95% CI、随机化双侧 p 值与 Holm/BH 多重校正")
    if joint_3seed_boot:
        jb_b = joint_3seed_boot["benchmarks"]
        jb_str = ", ".join(
            f"{BENCH_LABELS[k]}:{jb_b[k]['obs_diff']*100:+.2f}pp(CI[{jb_b[k]['ci_low']*100:+.2f},{jb_b[k]['ci_high']*100:+.2f}],p_cond={_fmt_p(jb_b[k]['p_cond'])},q={_fmt_p(jb_b[k]['q_bh'])})"
            for k in BENCH_ORDER
        )
        md.append(
            f"> **3-Seed (`{{42,43,44}}`) 联合 `(3种子 × 题目)` 分层配对校验**（`SKL r=8 lr=2e-5` vs `Orig`）：平均差值 **`{joint_3seed_boot['obs_macro_diff']*100:+.2f} pp`**，"
            f"`95% Joint Bootstrap CI` = **`[{joint_3seed_boot['ci_low']*100:+.2f}, {joint_3seed_boot['ci_high']*100:+.2f}] pp`**，固定三批条件随机化双侧 `p_cond` = **`{_fmt_p(joint_3seed_boot['p_cond'])}`**。  \n"
            f"> **3-Seed 分科均值差值明细**：{jb_str}"
        )
    boot_rows: List[List[str]] = []
    for br in bootstrap_results:
        ma = _fmt_pct(br["macro_a_metrics"])
        mb = _fmt_pct(br["macro_b_metrics"])
        diff_pp = _fmt_pp(br["macro_a_metrics"], br["macro_b_metrics"])
        if br["paired_available"]:
            bm = br["bootstrap"]["macro"]
            ci_str = f"[{bm['ci_low']*100:+.2f}, {bm['ci_high']*100:+.2f}] pp"
            p_str = _fmt_p(bm["p_value"])
            ph_str = _fmt_p(bm["p_holm"])
            pb = br["bootstrap"]["benchmarks"]
            sig_benches = ", ".join(
                f"{BENCH_LABELS[k]}:{pb[k]['diff']*100:+.2f}pp(p={_fmt_p(pb[k]['p_value'])},q={_fmt_p(pb[k]['q_bh'])})"
                for k in BENCH_ORDER
                if k in pb
            )
        else:
            ci_str = "[缺独立 paired 文件]"
            p_str = "—"
            ph_str = "—"
            sig_benches = "仅有聚合 metrics_*.json 差值"
        boot_rows.append([br["label"], ma, mb, diff_pp, ci_str, p_str, ph_str, sig_benches])
    md.append(
        _render_md_table(
            ["对比组 (A vs B)", "A Macro", "B Macro", "Δ (A−B)", "Macro 95% CI", "双侧 p", "$p_{\\text{Holm}}$", "分科配对差值明细 (含 $q_{\\text{BH}}$)"],
            boot_rows,
        )
    )
    md.append("")

    # Hypothesis B & B-2
    md.append("## 二、检验 B：三维缩放法则（`Rank × LR × Scaling Rule`）与秩耦合更新幅度规律")
    md.append("")
    md.append("### 2.1 `Tier-1` `Skew-KL` (`lam=1`) 完整 2D 矩阵（6 榜 Macro / MMLU）")
    t1_skl_rows: List[List[str]] = [
        ["**Orig (`Qwen3-1.7B-Base`)**", "—", "—", _fmt_pct(orig_1p7["macro_avg"]) if orig_1p7 else "—", "—", "—", "—"]
    ]
    for rule, ranks in (("alpha_2r", (8, 32, 64, 128, 512)), ("rslora", (8, 64, 128, 512)), ("fixed_alpha", (8, 64, 128, 512))):
        for rnk in ranks:
            s_val = _effective_scaling(rule, rnk)
            note = " *(共享锚点)*" if (rnk == 64 and rule != "alpha_2r") else ""
            row = [f"`{rule}`{note}", f"`r={rnk}`", f"{s_val:.4g}"]
            for lr_s in LRS:
                ro = _lookup_t1_skl_lora(runs, rule, rnk, lr_s)
                row.append("—" if ro is None else f"{float(ro['macro_avg'])*100:.2f}% ({_bench_acc(ro,'mmlu')*100:.1f})")
            t1_skl_rows.append(row)
    for tag, p_label in (("densekd", "Same-Module `Dense-KD`"), ("fullkd", "`Full-KD` (缺 6e-4 OOM/跳过)")):
        row = [p_label, "Full/Dense", "1.0"]
        for lr_s in LRS:
            ro = runs.get(f"t1_skl_{tag}_lr{lr_s}_lam1")
            row.append("—" if ro is None else f"{float(ro['macro_avg'])*100:.2f}% ({_bench_acc(ro,'mmlu')*100:.1f})")
        t1_skl_rows.append(row)
    md.append(_render_md_table(["缩放规则 / 方案", "Rank", "$s(r)$", "`lr=2e-5` (MMLU)", "`lr=7e-5` (MMLU)", "`lr=2e-4` (MMLU)", "`lr=6e-4` (MMLU)"], t1_skl_rows))
    md.append("")

    md.append("### 2.2 同轨迹 `SeqKD (CE)` 对照 2D 矩阵（6 榜 Macro / MMLU）")
    seq_rows: List[List[str]] = [["**Orig (`Qwen3-1.7B-Base`)**", "—", "—", _fmt_pct(orig_1p7["macro_avg"]) if orig_1p7 else "—", "—", "—", "—"]]
    for rule in ("alpha_2r", "fixed_alpha"):
        for rnk in (8, 64, 512):
            s_val = _effective_scaling(rule, rnk)
            note = " *(共享锚点)*" if (rnk == 64 and rule == "fixed_alpha") else ""
            row = [f"`{rule}`{note}", f"`r={rnk}`", f"{s_val:.4g}"]
            for lr_s in LRS:
                ro = _lookup_t1_seqkd_lora(runs, rule, rnk, lr_s)
                row.append("—" if ro is None else f"{float(ro['macro_avg'])*100:.2f}% ({_bench_acc(ro,'mmlu')*100:.1f})")
            seq_rows.append(row)
    md.append(_render_md_table(["缩放规则", "Rank", "$s(r)$", "`lr=2e-5` (MMLU)", "`lr=7e-5` (MMLU)", "`lr=2e-4` (MMLU)", "`lr=6e-4` (MMLU)"], seq_rows))
    md.append("")

    md.append("### 2.3 新表 B-2：秩耦合更新幅度缩放定律（$u_0=s(r)\\eta$ vs $u_{1/2}=\\sqrt{r}s(r)\\eta$ vs $u_1=r\\cdot s(r)\\cdot\\eta$）与分域权衡")
    b2_rows: List[List[str]] = []
    for pf in power_fits:
        for vname, vd in pf["vars"].items():
            b2_rows.append(
                [
                    pf["tag"],
                    str(pf["n"]),
                    vname,
                    _fmt_num(vd["spearman"], 4),
                    _fmt_num(vd["pearson_log"], 4),
                    _fmt_num(vd["linear_r2"], 4),
                    _fmt_num(vd["quad_r2"], 4),
                ]
            )
        bg = pf["best_gamma_grid"]
        b2_rows.append(
            [
                pf["tag"],
                str(pf["n"]),
                f"Grid 最优 $\\hat{{\\gamma}}={bg['gamma']:.2f}$",
                _fmt_num(bg["spearman"], 4),
                "—",
                _fmt_num(bg["linear_r2"], 4),
                "—",
            ]
        )
    md.append(_render_md_table(["检验子集", "$N$", "缩放候选变量", "Spearman $\\rho$", "Pearson $r$ (对 $\\log_{10}u$)", "线性 $R^2$", "二次 $R^2$"], b2_rows))
    md.append("")

    orig_m2 = ((_bench_acc(orig_1p7, "gsm8k") or 0.0) + (_bench_acc(orig_1p7, "math500") or 0.0)) / 2.0 if orig_1p7 else None
    orig_nm4 = (
        ((_bench_acc(orig_1p7, "mmlu") or 0.0) + (_bench_acc(orig_1p7, "arc_challenge") or 0.0) + (_bench_acc(orig_1p7, "humaneval_plus") or 0.0) + (_bench_acc(orig_1p7, "mbpp_plus") or 0.0)) / 4.0
        if orig_1p7
        else None
    )
    bins = [
        ("极低幅度 $u_1 \\in [10^{-4}, 5\\times 10^{-4}]$", lambda u: u <= 5e-4),
        ("低幅度 $u_1 \\in (5\\times 10^{-4}, 2\\times 10^{-3}]$", lambda u: 5e-4 < u <= 2e-3),
        ("中幅度 $u_1 \\in (2\\times 10^{-3}, 1\\times 10^{-2}]$", lambda u: 2e-3 < u <= 1e-2),
        ("高幅度 $u_1 \\in (1\\times 10^{-2}, 1\\times 10^{-1}]$", lambda u: 1e-2 < u <= 1e-1),
        ("极大崩塌区 $u_1 > 1\\times 10^{-1}$", lambda u: u > 1e-1),
    ]
    bin_rows: List[List[str]] = [
        ["**Orig (`Qwen3-1.7B-Base`)**", "1", _fmt_pct(orig_m2), "0.00 pp", _fmt_pct(orig_nm4), "0.00 pp", _fmt_pct(orig_1p7["macro_avg"]) if orig_1p7 else "—"]
    ]
    for b_lbl, pred_fn in bins:
        sub = [p for p in uniq_scaling_pts if pred_fn(p["u1"])]
        if not sub:
            continue
        m2_mean = sum(p["math2"] for p in sub if p["math2"] is not None) / len(sub)
        nm4_mean = sum(p["nonmath4"] for p in sub if p["nonmath4"] is not None) / len(sub)
        mac_mean = sum(p["macro_avg"] for p in sub) / len(sub)
        bin_rows.append(
            [
                b_lbl,
                str(len(sub)),
                _fmt_pct(m2_mean),
                _fmt_pp(m2_mean, orig_m2),
                _fmt_pct(nm4_mean),
                _fmt_pp(nm4_mean, orig_nm4),
                _fmt_pct(mac_mean),
            ]
        )
    md.append(_render_md_table(["$u_1 = r\\cdot s(r)\\cdot\\eta$ 区间", "点数", "数学 2 榜均值", "Δ Math-2", "非数学 4 榜均值", "Δ NonMath-4", "6榜 Macro 均值"], bin_rows))
    md.append("")

    coll_rows: List[List[str]] = []
    for eff_k, pts in matched_eff_collisions.items():
        if len(pts) < 2:
            continue
        desc = " / ".join(f"{p['rule']} r={p['rank']} lr={p['lr_str']}: **{p['macro_avg']*100:.2f}%** ($u_1$={p['u1']:.2e})" for p in pts)
        spread = (max(p["macro_avg"] for p in pts) - min(p["macro_avg"] for p in pts)) * 100.0
        coll_rows.append([f"`{eff_k}`", f"{len(pts)}", f"{spread:.2f} pp", desc])
    if coll_rows:
        md.append(_render_md_table(["等 $s(r)\\cdot\\eta$ ($u_0$)", "碰撞点数", "极差", "跨规则对比明细 (附 $u_1$)"], coll_rows))
        md.append("")

    # Hypothesis C & C-2
    md.append("## 三、检验 C：相对深度 Jackknife CKA 修正、偏秩相关与 4B 回顾性早筛反证")
    md.append("")
    md.append(f"### 3.1 新表 C-2a：跨家族相对深度映射（有效总集分布：`{rel_depth_counts}`）与控制 $\\log_{{10}}(r\\cdot s(r)\\cdot\\eta)$ 偏相关")
    md.append("> **注**：`t1_skl_alpha2r_r8_lr2e-4` 本地日志仅见至 `step=313`（探针止于 `step=300`），因此 `s_final` 行包含其 Step 300 探针。")
    c2_rows: List[List[str]] = []
    for g_key in ("all_distilled_with_cka", "tier1_skl_all", "tier1_skl_lora_only"):
        g_data = probe_correlations.get(g_key, {})
        for stg in ("s50", "s100", "s_final"):
            st_d = g_data.get(stg)
            if not st_d:
                continue
            for mkey in ("probe/cka_mean", "_rel_final", "_rel_shallow", "probe/cka_s28_t36", "probe/cka_s7_t9", "probe/kd", "probe/ce"):
                mdict = st_d.get(mkey)
                if not mdict:
                    continue
                c2_rows.append(
                    [
                        g_data["tag"],
                        stg,
                        mdict["label"],
                        str(mdict["n_valid"]),
                        _fmt_num(mdict["spearman_signed"], 4),
                        _fmt_num(mdict["partial_spearman_u1"], 4),
                        _fmt_num(mdict["top3_hit"], 3),
                        _fmt_num(mdict["top5_hit"], 3),
                        f"{mdict['regret_at_1']*100:.2f} pp" if math.isfinite(mdict["regret_at_1"]) else "—",
                    ]
                )
    md.append(_render_md_table(["运行集合", "探针步数", "预测指标", "有效 $N$", "方向对齐 Spearman $\\rho$", "控制 $u_1$ 偏 $\\rho$", "Top-3", "Top-5", "Regret@1"], c2_rows))
    md.append("")

    md.append("### 3.2 新表 C-2b：4B (`t3_scale4b_*`) Step-100 探针回顾性早筛 `Regret@1 / @3` 反证表")
    r4b_rows: List[List[str]] = []
    for g_key in ("scale4b_all", "scale4b_skl_only"):
        g_data = probe_correlations.get(g_key, {})
        st_d = g_data.get("s100")
        if not st_d:
            continue
        for mkey in ("_rel_shallow", "_rel_final", "probe/cka_mean", "probe/kd", "probe/ce"):
            mdict = st_d.get(mkey)
            if not mdict:
                continue
            r4b_rows.append(
                [
                    g_data["tag"],
                    mdict["label"],
                    str(mdict["n_valid"]),
                    _fmt_num(mdict["spearman_signed"], 4),
                    _fmt_num(mdict["top3_hit"], 3),
                    f"{mdict['regret_at_1']*100:.2f} pp",
                    f"{mdict['regret_at_3']*100:.2f} pp",
                ]
            )
        if "_rel_final" in st_d:
            valid4b = [it for it in (s4b_all_probes if g_key == "scale4b_all" else s4b_skl_probes) if it["s100"] and "_rel_final" in it["s100"]]
            xs4 = [float(it["s100"]["_rel_final"]) for it in valid4b]
            ys4 = [it["macro_avg"] for it in valid4b]
            r4b_rows.append(
                [
                    g_data["tag"],
                    "-CKA 末层 (d100 越低越好, 探索)",
                    str(len(valid4b)),
                    _fmt_num(-_spearman(xs4, ys4), 4),
                    _fmt_num(_topk_hit(xs4, ys4, k=3, lower_is_better=True), 3),
                    f"{_regret_at_k(xs4, ys4, k=1, lower_is_better=True)*100:.2f} pp",
                    f"{_regret_at_k(xs4, ys4, k=3, lower_is_better=True)*100:.2f} pp",
                ]
            )
    md.append(_render_md_table(["4B 集合", "Step-100 选择器", "有效 $N$", "Spearman $\\rho$", "Top-3", "Regret@1", "Regret@3"], r4b_rows))
    md.append("")

    # Hypothesis D + Remaining Sections
    md.append("## 四、检验 D：多随机种子、`Tier-2` 方法、4B 扩展与跨三家族实测")
    md.append("")
    md.append("### 4.1 3-Seed (`seed ∈ {42, 43, 44}`) 均值 ± 标准差")
    s_rows: List[List[str]] = []
    for ss in seed_stats:
        vals_str = ", ".join(f"{v*100:.2f}%" for v in ss["macro_values"])
        b_str = f"{ss['benchmarks'].get('mmlu',{}).get('mean',0)*100:.2f}±{ss['benchmarks'].get('mmlu',{}).get('std',0)*100:.2f}%"
        m_str = f"{ss['benchmarks'].get('math500',{}).get('mean',0)*100:.2f}±{ss['benchmarks'].get('math500',{}).get('std',0)*100:.2f}%"
        s_rows.append([ss["label"], str(ss["n_seeds"]), f"**{ss['macro_mean']*100:.2f}% ± {ss['macro_std']*100:.2f}%**", vals_str, b_str, m_str])
    md.append(_render_md_table(["配置组", "Seeds", "6榜 Macro Mean ± SD", "各种子实测值", "MMLU Mean±SD", "MATH-500 Mean±SD"], s_rows))
    md.append("")

    md.append("### 4.2 `Tier-2` 目标、参数化与方法 A/B 对照表 (`r=64, lr=2e-4`)")
    t2_list = [
        ("**Orig (`Qwen3-1.7B-Base`)**", orig_1p7),
        ("Anchor: `SKL` (`rslora/alpha2r r=64, lam=1`)", runs.get("t1_skl_alpha2r_r64_lr2e-4_lam1")),
        ("Anchor + `WiSE-FT lam=0.5`", runs.get("t1_skl_alpha2r_r64_lr2e-4_lam0.5")),
        ("Anchor: `SeqKD (CE)` (`r=64`)", runs.get("t1_seqkd_alpha2r_r64_lr2e-4")),
        ("Objective: `FKL`", runs.get("t2_obj_fkl_r64")),
        ("Objective: `RKL`", runs.get("t2_obj_rkl_r64")),
        ("Objective: `SRKL`", runs.get("t2_obj_srkl_r64")),
        ("Objective: `On-Policy GKD`", runs.get("t2_obj_onpolicy_gkd_r64")),
        ("Param: `DoRA`", runs.get("t2_param_dora_r64")),
        ("Param: `LoRA+`", runs.get("t2_param_loraplus_r64")),
        ("Param: `PiSSA`", runs.get("t2_param_pissa_r64")),
        ("Method A: `Intruder-Threshold`", runs.get("t2_method_a_intruder_r64")),
        ("Method A Ctrl: `Global Norm`", runs.get("t2_method_a_global_norm_r64")),
        ("Method A Ctrl: `Random Layer`", runs.get("t2_method_a_random_layer_r64")),
        ("Method B: `7-Zone (w_fmt=0.5)`", runs.get("t2_method_b_seven_zone_r64")),
        ("Method B Ctrl: `DFT`", runs.get("t2_method_b_dft_r64")),
        ("Method B Ctrl: `Random Permute`", runs.get("t2_method_b_random_permute_r64")),
    ]
    md.append(_render_md_table(hdr_6b, [_run_to_row(lbl, ro, orig_1p7) for lbl, ro in t2_list]))
    md.append("")

    md.append("### 4.3 `4B` 尺度扩展实测（`Qwen3-8B -> Qwen3-4B-Base`）")
    s4b_rows = [
        _run_to_row("**Orig (`Qwen3-4B-Base`)**", orig_4b, orig_4b),
        _run_to_row("Teacher (`Qwen3-8B`)", teacher_8b, orig_4b),
    ]
    for rid in sorted(r for r in runs if r.startswith("t3_scale4b_")):
        s4b_rows.append(_run_to_row(f"`{rid}`", runs[rid], orig_4b))
    md.append(_render_md_table(hdr_6b, s4b_rows))
    md.append("")

    md.append("### 4.4 跨三家族验证（`OLMo-2 1B`、`Llama-3-pruned-1B`、`Qwen3.5 Hybrid Gated DeltaNet`）")
    for fam_title, orig_id, tea_id, prefix, order_hint in [
        ("OLMo-2 家族 (`OLMo-2-7B-Instruct -> OLMo-2-1B`)", "t3_olmo_orig_1b", "t3_olmo_teacher_7b", "t3_olmo_", ["t3_olmo_ce_r8", "t3_olmo_ce_r64", "t3_olmo_fkl_r64", "t3_olmo_rkl_r64", "t3_olmo_skl_r64", "t3_olmo_method_b_r64"]),
        ("Llama-3 剪枝恢复 (`Llama-3.1-8B-Instruct -> Llama-3-pruned-1B`)", "t3_llama_orig_1b", "t3_llama_teacher_8b", "t3_llama_", ["t3_llama_pruned_ce_r8", "t3_llama_pruned_ce_r64", "t3_llama_pruned_rkl_r64", "t3_llama_pruned_skl_r64", "t3_llama_pruned_method_b_r64"]),
        ("Qwen3.5 混合线性注意力 (`Gated DeltaNet`)", "t3_qwen35_orig", "t3_qwen35_teacher", "t3_qwen35_", ["t3_qwen35_seqkd_r64", "t3_qwen35_skl_r8", "t3_qwen35_skl_r64", "t3_qwen35_skl_r256", "t3_qwen35_method_ab_r64"]),
    ]:
        md.append(f"#### {fam_title}")
        fam_orig = runs.get(orig_id)
        fam_tea = runs.get(tea_id)
        fam_rows = [
            _run_to_row(f"**Orig (`{orig_id}`)**", fam_orig, fam_orig),
            _run_to_row(f"Teacher (`{tea_id}`)", fam_tea, fam_orig),
        ]
        seen_f = {orig_id, tea_id}
        for rid in order_hint + sorted(r for r in runs if r.startswith(prefix) and r not in seen_f):
            if rid in seen_f or rid not in runs:
                continue
            seen_f.add(rid)
            fam_rows.append(_run_to_row(f"`{rid}`", runs[rid], fam_orig))
        md.append(_render_md_table(hdr_6b, fam_rows))
        md.append("")

    md.append("### 4.5 `2×2` 截断与基座边界诊断（`Base vs Instruct × cutoff 512 vs 4096`, `r=64, lr=2e-4`）")
    b_rows = [
        _run_to_row("**Orig (`Qwen3-1.7B-Base`)**", orig_1p7, orig_1p7),
        _run_to_row("Base × `cutoff=512` (`t3_boundary_base_cut512_r64`)", runs.get("t3_boundary_base_cut512_r64"), orig_1p7),
        _run_to_row("Base × `cutoff=4096` (`t1_skl_alpha2r_r64_lr2e-4_lam1`)", runs.get("t1_skl_alpha2r_r64_lr2e-4_lam1"), orig_1p7),
        _run_to_row("Instruct × `cutoff=512` (`t3_boundary_instruct_cut512_r64`)", runs.get("t3_boundary_instruct_cut512_r64"), orig_1p7),
        _run_to_row("Instruct × `cutoff=4096` (`t3_boundary_instruct_cut4096_r64`)", runs.get("t3_boundary_instruct_cut4096_r64"), orig_1p7),
    ]
    md.append(_render_md_table(hdr_6b, b_rows))
    md.append("")

    # NEW TABLE E-1
    md.append("## 五、新表 E-1：自然 EOS 率与 `HumanEval+ / Qwen3.5 MBPP+` 逐题失败分类表")
    md.append("")
    e1_rows: List[List[str]] = []
    for er in e1_rows_data:
        hs = er["he_stat"]
        ms = er["mbpp_stat"]
        he_fail = (
            f"Pass={hs['passed']}/164, Syn={hs['syntax_err']}, Ind={hs['indent_err']}, Stub={hs['placeholder_stub']}, Trunc={hs['len_trunc']}"
            if hs
            else "[缺 paired]"
        )
        mb_fail = (
            f"Pass={ms['passed']}/378, Syn={ms['syntax_err']}, Ind={ms['indent_err']}, Stub={ms['placeholder_stub']}, Trunc={ms['len_trunc']}"
            if ms
            else "[缺 paired]"
        )
        e1_rows.append(
            [
                er["label"],
                _fmt_pct(er["gsm_eos"]),
                _fmt_num(er["gsm_len"], 1),
                _fmt_pct(er["he_acc"]),
                _fmt_num(er["he_len"], 1),
                he_fail,
                _fmt_pct(er["mbpp_acc"]),
                _fmt_num(er["mbpp_len"], 1),
                mb_fail,
            ]
        )
    md.append(
        _render_md_table(
            ["模型 / 实验臂", "GSM8K 自然 EOS", "GSM8K 均长", "HE+ 得分", "HE+ 均长", "HE+ 逐题错因统计", "MBPP+ 得分", "MBPP+ 均长", "MBPP+ 逐题错因统计"],
            e1_rows,
        )
    )
    md.append("")

    if zebra_runs:
        md.append("## 六、OOD 分层基准：`ZebraLogic-CSP-500` 独立汇总（不混入 6 主榜 Macro）")
        z_rows = []
        for zr in zebra_runs:
            zb = zr["benchmarks"]["zebralogic"]
            z_rows.append(
                [
                    f"`{zr['run_id']}`",
                    _fmt_pct(zb.get("puzzle_exact_acc", zb.get("accuracy"))),
                    _fmt_pct(zb.get("cell_acc")),
                    _fmt_pct(zb.get("format_valid_rate")),
                    str(zb.get("n_items", "—")),
                ]
            )
        md.append(_render_md_table(["Run ID", "Puzzle Exact Acc", "Cell-Level Acc", "Format Valid Rate", "N"], z_rows))
        md.append("")

    if code_proto_runs:
        md.append("## 七、代码四协议（`P0..P3`）纯评测诊断专表")
        cp_rows = []
        for cr in code_proto_runs:
            hb = cr["benchmarks"].get("humaneval_plus", {})
            mb = cr["benchmarks"].get("mbpp_plus", {})
            cp_rows.append(
                [
                    f"`{cr['run_id']}`",
                    str(cr.get("code_eval_protocol") or hb.get("protocol") or "—"),
                    _fmt_pct(hb.get("accuracy")),
                    _fmt_pct(mb.get("accuracy")),
                    _fmt_num(hb.get("length_mean"), 1),
                    _fmt_num(mb.get("length_mean"), 1),
                ]
            )
        md.append(_render_md_table(["Run ID", "Code Protocol", "HumanEval+", "MBPP+", "HE+ 均长", "MBPP+ 均长"], cp_rows))
        md.append("")

    md_text = "\n".join(md)
    master_json = {
        "audit": audit,
        "incomplete_train_logs": incomplete_logs,
        "runs": runs,
        "test_a_bootstrap": bootstrap_results,
        "test_a_joint_3seed": joint_3seed_boot,
        "test_b_scaling_points": scaling_points,
        "test_b_seqkd_points": seqkd_points,
        "test_b_fits": scaling_fits,
        "test_b_matched_eff_collisions": matched_eff_collisions,
        "test_c_probe_correlations": probe_correlations,
        "test_c_rel_depth_counts": rel_depth_counts,
        "test_d_seed_stats": seed_stats,
        "test_e_failure_taxonomy": e1_rows_data,
        "memory_4b_table": mem_4b,
    }

    payload_json = json.dumps(master_json, indent=2, ensure_ascii=False)
    (out_dir / "master_stage1_176_metrics.json").write_text(payload_json, encoding="utf-8")
    (out_dir / "master_173_metrics.json").write_text(payload_json, encoding="utf-8")
    (out_dir / "MASTER_EMPIRICAL_TABLES_V2.md").write_text(md_text, encoding="utf-8")
    (out_dir / "MASTER_EMPIRICAL_TABLES.md").write_text(md_text, encoding="utf-8")
    return master_json, md_text


def main() -> None:
    p = argparse.ArgumentParser(description="Compile deduplicated LLM-Neo empirical tables, blind rankings, and V2 tests.")
    p.add_argument(
        "--results_root",
        default=DEFAULT_STAGE1_ROOT,
        help="Root directory of collected results/runs",
    )
    p.add_argument(
        "--stage2_root",
        nargs="?",
        const=DEFAULT_STAGE2_ROOT,
        default="",
        help="Use Stage-2 isolated results root (defaults to results_stage2 when flag passed without value)",
    )
    p.add_argument(
        "--out_dir",
        default="/Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/analysis",
    )
    p.add_argument("--mode", choices=("auto", "stage1", "stage2"), default="auto", help="Compilation mode (stage2 writes isolated MASTER_STAGE2_TABLES.md)")
    p.add_argument("--num_bootstrap", type=int, default=20000)
    p.add_argument("--allow_eval_hash_mismatch", action="store_true")
    p.add_argument("--freeze_blind_rankings", default="", help="Write SHA-256 frozen Step-100 blind rankings JSON and exit")
    p.add_argument("--score_blind_rankings", default="", help="Verify and score a frozen blind rankings JSON against final metrics")
    p.add_argument("--batch_prefix", default="", help="Comma-separated run_id prefixes for blind ranking freezing (e.g. s2d1_,s2d2_)")
    p.add_argument("--blind_prefix", default="", help="Alias for --batch_prefix")
    p.add_argument("--probe_step", type=int, default=100)
    p.add_argument("--freeze_at_step", type=int, default=None, help="Freeze mid-run once all candidates reach step >= N instead of requiring TRAIN_DONE.json")
    p.add_argument("--expected_candidates", type=int, default=None, help="Require exact candidate count N when freezing blind rankings")
    p.add_argument("--allow_missing_train_done", action="store_true", help="Emergency bypass for missing TRAIN_DONE.json check")
    args = p.parse_args()

    effective_root = Path(args.stage2_root) if args.stage2_root else Path(args.results_root)
    prefix_arg = args.batch_prefix or args.blind_prefix or None

    if args.freeze_blind_rankings:
        res = freeze_blind_rankings(
            effective_root,
            Path(args.freeze_blind_rankings),
            run_prefix=prefix_arg,
            probe_step=args.probe_step,
            require_train_done=(not args.allow_missing_train_done),
            freeze_at_step=args.freeze_at_step,
            expected_count=args.expected_candidates,
        )
        print(json.dumps({"frozen_sha256": res["sha256"], "n_candidates": res["n_candidates"], "run_prefixes": res["run_prefixes"]}, indent=2, ensure_ascii=False))
        return

    if args.score_blind_rankings:
        res = score_blind_rankings(
            Path(args.score_blind_rankings),
            effective_root,
            allow_eval_hash_mismatch=args.allow_eval_hash_mismatch,
            expected_candidates_count=args.expected_candidates,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    master_json, _ = build_analysis_and_markdown(
        effective_root,
        Path(args.out_dir),
        num_bootstrap=args.num_bootstrap,
        allow_eval_hash_mismatch=args.allow_eval_hash_mismatch,
        mode=("stage2" if (args.stage2_root and args.mode == "auto") else args.mode),
    )
    print(json.dumps(master_json["audit"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
