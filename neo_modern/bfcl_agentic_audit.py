"""Zero-Extra-Training Agentic Function-Calling (`BFCL`-Style Single-Turn AST) Three-Score Audit.

Extends the Three-Score decomposition (`Score C` raw self-terminated, `Score A` strict first-call extracted,
`Score B` explicit `<tool_call>` stop-contract wrapped) from math/code to structured JSON tool calling:
  - Works 100% offline (`HF_HUB_OFFLINE=1` / `--local_only`) via either a pre-staged `bfcl_simple.jsonl`
    file (`benchmark_source = "prestaged_bfcl_simple_jsonl"`) or an embedded deterministic 60-item multi-domain
    function-calling AST suite (`benchmark_source = "embedded_synthetic_tool_ast_60"`).
  - Enforces strict first-candidate scoring on `Score A` (never falls back to a 2nd tool call if the 1st fails)
    and strict closed-contract boundary checking on `Score B` (`Astra #6.6` & `Opus P1-7, #42` remediations).
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class BfclSimpleItem:
    """Single-turn function-calling evaluation item with typed AST ground truth (normalized or official Gorilla BFCL)."""

    item_id: str
    domain: str
    user_query: str
    tools_schema: Tuple[Dict[str, Any], ...]
    expected_func_name: str
    expected_args: Dict[str, Any]
    required_keys: Tuple[str, ...]
    expected_arg_candidates: Optional[Dict[str, Tuple[Any, ...]]] = None


def build_embedded_canonical_bfcl_slice() -> List[BfclSimpleItem]:
    """Build deterministic 60-item single-turn function-calling AST suite (`6` domains x `10` items)."""
    items: List[BfclSimpleItem] = []

    for idx, (region, gpus, max_price, spot) in enumerate(
        [
            ("eu-north1", 8, 1.85, True),
            ("us-central1", 4, 2.10, True),
            ("eu-west1", 2, 2.45, False),
            ("ap-northeast1", 1, 0.88, True),
            ("us-east1", 8, 1.38, True),
            ("eu-north2", 4, 1.05, False),
            ("us-west2", 2, 1.75, True),
            ("ap-southeast1", 8, 2.25, False),
            ("eu-central1", 1, 0.95, True),
            ("ca-central1", 4, 1.60, True),
        ]
    ):
        mode_txt = "spot" if spot else "on-demand"
        items.append(
            BfclSimpleItem(
                item_id=f"bfcl_cloud_{idx:02d}",
                domain="cloud_ops",
                user_query=(
                    f"Provision {gpus} H200 GPUs in region '{region}' using {mode_txt} billing "
                    f"with a maximum hourly bid of ${max_price:.2f} per GPU."
                ),
                tools_schema=(
                    {
                        "name": "provision_gpu_cluster",
                        "description": "Allocate a GPU compute instance in a specific region.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "region": {"type": "string"},
                                "gpu_count": {"type": "integer"},
                                "max_usd_per_hour": {"type": "number"},
                                "use_spot": {"type": "boolean"},
                            },
                            "required": ["region", "gpu_count", "max_usd_per_hour", "use_spot"],
                        },
                    },
                    {
                        "name": "terminate_gpu_cluster",
                        "description": "Terminate an active GPU cluster by instance ID.",
                        "parameters": {
                            "type": "object",
                            "properties": {"instance_id": {"type": "string"}},
                            "required": ["instance_id"],
                        },
                    },
                ),
                expected_func_name="provision_gpu_cluster",
                expected_args={"region": region, "gpu_count": gpus, "max_usd_per_hour": max_price, "use_spot": spot},
                required_keys=("region", "gpu_count", "max_usd_per_hour", "use_spot"),
            )
        )

    for idx, (principal, rate_pct, years, comp) in enumerate(
        [
            (10000, 4.5, 5, "monthly"),
            (25000, 3.25, 10, "quarterly"),
            (50000, 5.0, 3, "annually"),
            (12000, 6.2, 8, "monthly"),
            (80000, 2.75, 15, "annually"),
            (15000, 4.0, 4, "quarterly"),
            (30000, 5.5, 7, "monthly"),
            (45000, 3.8, 6, "quarterly"),
            (60000, 4.25, 12, "annually"),
            (20000, 7.1, 2, "monthly"),
        ]
    ):
        items.append(
            BfclSimpleItem(
                item_id=f"bfcl_fin_{idx:02d}",
                domain="finance",
                user_query=(
                    f"Compute the compound return on a principal of {principal} USD at an annual interest rate "
                    f"of {rate_pct}% over {years} years, compounded {comp}."
                ),
                tools_schema=(
                    {
                        "name": "compute_compound_interest",
                        "description": "Calculate final balance under compound interest.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "principal_usd": {"type": "number"},
                                "annual_rate_percent": {"type": "number"},
                                "duration_years": {"type": "integer"},
                                "compounding": {"type": "string", "enum": ["monthly", "quarterly", "annually"]},
                            },
                            "required": ["principal_usd", "annual_rate_percent", "duration_years", "compounding"],
                        },
                    },
                ),
                expected_func_name="compute_compound_interest",
                expected_args={
                    "principal_usd": principal,
                    "annual_rate_percent": rate_pct,
                    "duration_years": years,
                    "compounding": comp,
                },
                required_keys=("principal_usd", "annual_rate_percent", "duration_years", "compounding"),
            )
        )

    for idx, (topic, yr_min, limit_n, oa_only) in enumerate(
        [
            ("knowledge distillation", 2024, 25, True),
            ("low-rank adaptation", 2023, 50, False),
            ("speculative decoding", 2025, 15, True),
            ("protein folding diffusion", 2022, 30, True),
            ("kv cache quantization", 2024, 20, False),
            ("reinforcement learning verifier", 2025, 40, True),
            ("linear attention hybrid", 2024, 10, True),
            ("sparse mixture of experts", 2023, 35, False),
            ("mechanistic interpretability", 2024, 25, True),
            ("conformal prediction calibration", 2022, 20, False),
        ]
    ):
        oa_phrase = "open-access papers only" if oa_only else "including subscription papers"
        items.append(
            BfclSimpleItem(
                item_id=f"bfcl_sci_{idx:02d}",
                domain="science_search",
                user_query=(
                    f"Search academic papers on '{topic}' published in or after {yr_min}, "
                    f"returning at most {limit_n} results ({oa_phrase})."
                ),
                tools_schema=(
                    {
                        "name": "search_scholarly_papers",
                        "description": "Search scholarly publications by topic and year filter.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string"},
                                "min_year": {"type": "integer"},
                                "max_results": {"type": "integer"},
                                "open_access_only": {"type": "boolean"},
                            },
                            "required": ["query", "min_year", "max_results", "open_access_only"],
                        },
                    },
                ),
                expected_func_name="search_scholarly_papers",
                expected_args={"query": topic, "min_year": yr_min, "max_results": limit_n, "open_access_only": oa_only},
                required_keys=("query", "min_year", "max_results", "open_access_only"),
            )
        )

    for idx, (table_n, metric_col, group_col, top_k) in enumerate(
        [
            ("orders", "revenue_usd", "country", 5),
            ("inference_logs", "latency_ms", "model_id", 10),
            ("subscriptions", "mrr_usd", "plan_tier", 3),
            ("gpu_jobs", "gpu_hours", "project_slug", 8),
            ("shipments", "weight_kg", "warehouse_id", 6),
            ("page_views", "dwell_seconds", "referrer", 12),
            ("tickets", "resolution_hours", "severity", 4),
            ("experiments", "macro_score", "optimizer", 5),
            ("sensors", "temperature_c", "zone_id", 7),
            ("transactions", "fee_usd", "payment_method", 5),
        ]
    ):
        items.append(
            BfclSimpleItem(
                item_id=f"bfcl_db_{idx:02d}",
                domain="database_analytics",
                user_query=(
                    f"Aggregate the average of column '{metric_col}' from table '{table_n}' "
                    f"grouped by '{group_col}', returning the top {top_k} groups."
                ),
                tools_schema=(
                    {
                        "name": "aggregate_table_metric",
                        "description": "Compute grouped mean metric over an analytics table.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "table_name": {"type": "string"},
                                "metric_column": {"type": "string"},
                                "group_by": {"type": "string"},
                                "limit": {"type": "integer"},
                            },
                            "required": ["table_name", "metric_column", "group_by", "limit"],
                        },
                    },
                ),
                expected_func_name="aggregate_table_metric",
                expected_args={"table_name": table_n, "metric_column": metric_col, "group_by": group_col, "limit": top_k},
                required_keys=("table_name", "metric_column", "group_by", "limit"),
            )
        )

    for idx, (path_s, algo_s, recursive_b) in enumerate(
        [
            ("/var/tmp/runs/exp01", "sha256", True),
            ("/data/checkpoints/qwen3_8b", "sha256", False),
            ("/opt/corpora/math_heldout", "sha512", True),
            ("/srv/backups/daily_20261218", "md5", False),
            ("/var/tmp/prestage/models", "sha256", True),
            ("/workspace/exports/bundle_v2", "sha512", False),
            ("/mnt/nvme0/datasets/mmlu", "sha256", True),
            ("/var/log/cluster/audit", "md5", True),
            ("/tmp/artifacts/eval_p0", "sha256", False),
            ("/opt/releases/v1_5_locked", "sha512", True),
        ]
    ):
        rec_txt = "recursively across subdirectories" if recursive_b else "without recursion (top-level files only)"
        items.append(
            BfclSimpleItem(
                item_id=f"bfcl_fs_{idx:02d}",
                domain="filesystem",
                user_query=f"Verify {algo_s} file digests in directory '{path_s}' {rec_txt}.",
                tools_schema=(
                    {
                        "name": "verify_directory_checksums",
                        "description": "Compute cryptographic digests of files in a directory.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "directory_path": {"type": "string"},
                                "hash_algorithm": {"type": "string", "enum": ["md5", "sha256", "sha512"]},
                                "recursive": {"type": "boolean"},
                            },
                            "required": ["directory_path", "hash_algorithm", "recursive"],
                        },
                    },
                ),
                expected_func_name="verify_directory_checksums",
                expected_args={"directory_path": path_s, "hash_algorithm": algo_s, "recursive": recursive_b},
                required_keys=("directory_path", "hash_algorithm", "recursive"),
            )
        )

    for idx, (mat_id, rank_r, dtype_s, full_svd_b) in enumerate(
        [
            ("layer_0.q_proj", 16, "float64", True),
            ("layer_7.v_proj", 64, "float32", False),
            ("layer_15.down_proj", 8, "float64", True),
            ("layer_23.up_proj", 32, "float64", True),
            ("layer_31.o_proj", 64, "float32", True),
            ("layer_3.k_proj", 16, "float64", False),
            ("layer_11.gate_proj", 8, "float32", False),
            ("layer_19.q_proj", 32, "float64", True),
            ("layer_27.down_proj", 16, "float64", True),
            ("lm_head.adapter", 64, "float64", False),
        ]
    ):
        svd_txt = "computing full singular vectors" if full_svd_b else "computing singular values only"
        items.append(
            BfclSimpleItem(
                item_id=f"bfcl_svd_{idx:02d}",
                domain="spectral_ops",
                user_query=(
                    f"Run SVD spectrum analysis on adapter module '{mat_id}' with nominal rank {rank_r} "
                    f"in {dtype_s} precision, {svd_txt}."
                ),
                tools_schema=(
                    {
                        "name": "analyze_adapter_svd",
                        "description": "Compute singular value spectrum of a LoRA adapter module.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "module_name": {"type": "string"},
                                "nominal_rank": {"type": "integer"},
                                "precision": {"type": "string", "enum": ["float32", "float64"]},
                                "compute_vectors": {"type": "boolean"},
                            },
                            "required": ["module_name", "nominal_rank", "precision", "compute_vectors"],
                        },
                    },
                ),
                expected_func_name="analyze_adapter_svd",
                expected_args={
                    "module_name": mat_id,
                    "nominal_rank": rank_r,
                    "precision": dtype_s,
                    "compute_vectors": full_svd_b,
                },
                required_keys=("module_name", "nominal_rank", "precision", "compute_vectors"),
            )
        )

    return items


def _extract_gorilla_user_query(raw_q: Any) -> str:
    """Extract non-empty user utterance from Gorilla BFCL `question` (`[[{'role': 'user', 'content': ...}]]` or str)."""
    if isinstance(raw_q, str):
        s = raw_q.strip()
        if not s:
            raise ValueError("Empty Gorilla BFCL `question` string prohibited (`Astra R2 P0-04`)!")
        return s
    if isinstance(raw_q, (list, tuple)):
        parts: List[str] = []
        for turn in raw_q:
            if isinstance(turn, (list, tuple)):
                for msg in turn:
                    if isinstance(msg, Mapping) and str(msg.get("content", "")).strip():
                        parts.append(str(msg["content"]).strip())
            elif isinstance(turn, Mapping) and str(turn.get("content", "")).strip():
                parts.append(str(turn["content"]).strip())
        if parts:
            return "\n".join(parts)
    raise ValueError(f"Unsupported or empty Gorilla BFCL `question` structure: {raw_q!r}")


def _resolve_gorilla_matched_tool(tools: Sequence[Mapping[str, Any]], exp_fn: str, iid: str) -> Mapping[str, Any]:
    """Validate Gorilla tool definitions and resolve target function (exact name or unique dotted suffix `simple_363`)."""
    if not tools:
        raise ValueError(f"Empty Gorilla BFCL `function` tool list on {iid} (`Astra R2 P0-04`)!")
    by_name: Dict[str, Mapping[str, Any]] = {}
    for t in tools:
        if not isinstance(t, Mapping):
            raise ValueError(f"Invalid non-dict Gorilla tool entry on {iid}: {t!r}")
        t_name = str(t.get("name") or "").strip()
        params = t.get("parameters")
        props = params.get("properties") if isinstance(params, Mapping) else None
        if not t_name or not isinstance(props, Mapping):
            raise ValueError(f"Gorilla tool {t_name!r} on {iid} missing `name` or `parameters.properties` dict!")
        if t_name in by_name:
            raise ValueError(f"Duplicate Gorilla tool name {t_name!r} on {iid}!")
        by_name[t_name] = t
    if exp_fn in by_name:
        return by_name[exp_fn]
    suffix_matches = [t for name, t in by_name.items() if name.endswith("." + exp_fn)]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    raise ValueError(
        f"Gorilla BFCL `ground_truth` function {exp_fn!r} on {iid} not found in tool schema {list(by_name)} (`Astra R2 P0-04`)!"
    )


def _parse_single_bfcl_jsonl_row(row: Mapping[str, Any]) -> Tuple[BfclSimpleItem, bool]:
    """Parse either normalized `BfclSimpleItem` dict or official Gorilla BFCL (`id, question, function, ground_truth`)."""
    if "question" in row and "function" in row and "ground_truth" in row:
        iid = str(row.get("id") or row.get("item_id") or "")
        if not iid:
            raise ValueError(f"Official BFCL row missing `id`: {row!r}")
        u_query = _extract_gorilla_user_query(row["question"])
        raw_funcs = row["function"]
        if not isinstance(raw_funcs, (list, tuple)) or len(raw_funcs) == 0:
            raise ValueError(f"Official BFCL `function` on {iid} must be a non-empty list (`Astra R2 P0-04`)!")
        tools = tuple(dict(f) for f in raw_funcs if isinstance(f, Mapping))
        if len(tools) != len(raw_funcs):
            raise ValueError(f"Malformed tool object in `function` list on {iid}!")
        gt_raw = row["ground_truth"]
        gt_entry = gt_raw[0] if isinstance(gt_raw, (list, tuple)) and gt_raw else gt_raw
        if not isinstance(gt_entry, Mapping) or len(gt_entry) != 1:
            raise ValueError(f"Expected single-function Gorilla BFCL `ground_truth` dict on {iid}, got {gt_raw!r}")
        exp_fn, raw_arg_map = next(iter(gt_entry.items()))
        exp_fn_s = str(exp_fn).strip()
        if not exp_fn_s or not isinstance(raw_arg_map, Mapping):
            raise ValueError(f"Malformed Gorilla BFCL ground_truth on {iid}: fn={exp_fn!r}, args={raw_arg_map!r}")
        matched_tool = _resolve_gorilla_matched_tool(tools, exp_fn_s, iid)
        schema_props = matched_tool["parameters"]["properties"]
        if not set(str(k) for k in raw_arg_map.keys()).issubset(set(str(k) for k in schema_props.keys())):
            raise ValueError(
                f"Gorilla BFCL ground_truth keys {list(raw_arg_map)} on {iid} not in tool properties {list(schema_props)} (`Astra R2 P0-04`)!"
            )
        cand_map: Dict[str, Tuple[Any, ...]] = {}
        primary_args: Dict[str, Any] = {}
        req_keys: List[str] = []
        for ak, av in raw_arg_map.items():
            cands = tuple(av) if isinstance(av, list) else (av,)
            if not cands:
                cands = ("",)
            cand_map[str(ak)] = cands
            non_empty = [c for c in cands if c != "" and c is not None]
            primary_args[str(ak)] = non_empty[0] if non_empty else cands[0]
            if "" not in cands and None not in cands:
                req_keys.append(str(ak))
        return (
            BfclSimpleItem(
                item_id=iid,
                domain=str(row.get("domain") or iid.split("_")[0] or "bfcl_simple"),
                user_query=u_query,
                tools_schema=tools,
                expected_func_name=exp_fn_s,
                expected_args=primary_args,
                required_keys=tuple(sorted(req_keys)),
                expected_arg_candidates=cand_map,
            ),
            True,
        )

    return (
        BfclSimpleItem(
            item_id=str(row["item_id"]),
            domain=str(row.get("domain", "general")),
            user_query=str(row["user_query"]),
            tools_schema=tuple(row["tools_schema"]),
            expected_func_name=str(row["expected_func_name"]),
            expected_args=dict(row["expected_args"]),
            required_keys=tuple(row.get("required_keys") or sorted(row["expected_args"].keys())),
            expected_arg_candidates=(
                {str(k): tuple(v) for k, v in row["expected_arg_candidates"].items()}
                if isinstance(row.get("expected_arg_candidates"), Mapping)
                else None
            ),
        ),
        False,
    )


OFFICIAL_GORILLA_BFCL_SIMPLE_NUM_ITEMS: int = 400
OFFICIAL_GORILLA_BFCL_UPSTREAM_REVISION: str = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256: str = "bbf1885a7b555bc11a8c11896c872048f875d7492faff8201bb864a954783954"


def _assert_64hex_sha(val: str, label: str) -> str:
    s = str(val or "").strip().lower()
    if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        raise ValueError(f"{label} must be a non-empty 64-char hex SHA-256 digest (`Astra R2 P0-04`), got {val!r}")
    return s


def load_bfcl_slice(
    jsonl_path: Optional[Path] = None,
    *,
    require_official_file: bool = False,
    expected_official_num_items: Optional[int] = OFFICIAL_GORILLA_BFCL_SIMPLE_NUM_ITEMS,
    expected_official_sha256: str = "",
    enforce_pinned_canonical_sha256: Optional[bool] = None,
) -> Tuple[List[BfclSimpleItem], str, str]:
    """
    Load pre-staged `bfcl_simple.jsonl` (official Gorilla BFCL or normalized JSONL).
    When `require_official_file=True` (`Opus P1-6` & `Astra R2 P0-04 / R3 P2-03` strict formal gate):
      - Requires `jsonl_path` on disk.
      - Defaults `enforce_pinned_canonical_sha256` to `True` on the formal 400-item count so trailing-newline
        or unauthenticated 400-row files are rejected automatically even without explicit caller flags.
      - Validates row schema and `expected_official_num_items` FIRST, then enforces 64-hex SHA-256 parity.
    """
    eff_enforce_pinned = (
        bool(require_official_file and expected_official_num_items == OFFICIAL_GORILLA_BFCL_SIMPLE_NUM_ITEMS)
        if enforce_pinned_canonical_sha256 is None
        else bool(enforce_pinned_canonical_sha256)
    )
    if require_official_file:
        if expected_official_sha256 != "" or eff_enforce_pinned:
            exp_norm = (
                _assert_64hex_sha(expected_official_sha256, "expected_official_sha256")
                if expected_official_sha256 != ""
                else OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256
            )
            if eff_enforce_pinned and exp_norm != OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256:
                raise ValueError(
                    f"Manifest BFCL SHA-256 ({exp_norm}) does not match pre-registered canonical Gorilla BFCL SHA-256 "
                    f"({OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256}; `Addendum 4C.2 §1` / `Astra R2 P0-04`)!"
                )
        else:
            exp_norm = ""
    else:
        exp_norm = _assert_64hex_sha(expected_official_sha256, "expected_official_sha256") if expected_official_sha256.strip() else ""

    if jsonl_path is not None and Path(jsonl_path).is_file():
        raw_bytes = Path(jsonl_path).read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        items: List[BfclSimpleItem] = []
        seen_ids = set()
        gorilla_flags: List[bool] = []
        for line_no, line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            parsed_it, is_gorilla = _parse_single_bfcl_jsonl_row(row)
            if not parsed_it.item_id or parsed_it.item_id != parsed_it.item_id.strip():
                raise ValueError(f"Empty or whitespace-padded BFCL item_id {parsed_it.item_id!r} at line {line_no}!")
            if parsed_it.item_id in seen_ids:
                raise ValueError(f"Duplicate BFCL item_id {parsed_it.item_id!r} at line {line_no} in {jsonl_path}!")
            seen_ids.add(parsed_it.item_id)
            items.append(parsed_it)
            gorilla_flags.append(bool(is_gorilla))
        if not items:
            raise ValueError(f"Pre-staged BFCL file {jsonl_path} contains 0 valid items!")
        if any(gorilla_flags) and not all(gorilla_flags):
            raise ValueError(f"Mixed Gorilla and non-Gorilla rows prohibited in {jsonl_path} (`Opus P1-6` / `Astra P0-05`)!")
        all_gorilla = all(gorilla_flags)
        src_tag = "official_gorilla_bfcl_simple_jsonl" if all_gorilla else "prestaged_bfcl_simple_jsonl"
        if require_official_file:
            if src_tag != "official_gorilla_bfcl_simple_jsonl":
                raise ValueError(
                    f"Formal evaluation requires official Gorilla BFCL schema (`official_gorilla_bfcl_simple_jsonl`), "
                    f"got {src_tag!r} in {jsonl_path} (serialized synthetic/custom slices prohibited)!"
                )
            if expected_official_num_items is not None and len(items) != int(expected_official_num_items):
                raise ValueError(
                    f"Official Gorilla BFCL simple item count mismatch in {jsonl_path}: "
                    f"got {len(items)} != expected {expected_official_num_items}!"
                )
        if exp_norm and digest != exp_norm:
            raise ValueError(
                f"Official BFCL SHA-256 mismatch on {jsonl_path}: disk={digest} != expected={exp_norm}"
            )
        if eff_enforce_pinned and digest != OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256:
            raise ValueError(
                f"Official BFCL SHA-256 on {jsonl_path} ({digest}) != pinned canonical Gorilla SHA-256 ({OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256})!"
            )
        return items, digest, src_tag

    if require_official_file:
        raise FileNotFoundError(
            f"Official pre-staged bfcl_simple.jsonl is mandatory for formal non-smoke evaluation "
            f"(missing {jsonl_path}); silent fallback to 60-item synthetic slice is prohibited (`Addendum 4C §2 Gate G4`)!"
        )

    items = build_embedded_canonical_bfcl_slice()
    canonical_json = json.dumps([asdict(x) for x in items], sort_keys=True, separators=(",", ":")).encode("utf-8")
    return items, hashlib.sha256(canonical_json).hexdigest(), "embedded_synthetic_tool_ast_60"


def format_bfcl_prompt(item: BfclSimpleItem, *, wrapped_contract: bool = False) -> str:
    """Format single-turn function-calling prompt (fixing single-brace JSON template in `wrapped_contract=True`)."""
    tools_str = json.dumps(list(item.tools_schema), ensure_ascii=False, indent=2)
    if wrapped_contract:
        return (
            "You are given the following JSON tool definitions:\n"
            f"{tools_str}\n\n"
            'Output ONLY a single JSON object `{"name": "<tool_name>", "arguments": {...}}` '
            "wrapped inside `<tool_call>` and `</tool_call>` tags.\n"
            f"User request: {item.user_query}\n"
            "Tool call:\n<tool_call>\n"
        )
    return (
        "Available JSON tools:\n"
        f"{tools_str}\n\n"
        "Respond with ONLY a valid JSON object of the form "
        '`{"name": "<function_name>", "arguments": {<key>: <value>}}` and stop immediately.\n'
        f"Request: {item.user_query}\n"
        "JSON response:\n"
    )


def _extract_balanced_json_at(text: str, start: int) -> Tuple[Optional[str], str]:
    if start < 0 or start >= len(text) or text[start] != "{":
        return None, text
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1], text[idx + 1 :]
    return None, text[start:]


def _dotted_ast_func_name(node: ast.AST) -> Optional[str]:
    """Resolve `foo` or dotted `pkg.mod.foo` (`Opus R2 §四`: 166/400 Gorilla BFCL items have dotted names!)."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_ast_func_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else None
    return None


def _extract_python_call_at(text: str, match_obj: re.Match[str]) -> Tuple[Optional[Tuple[str, Dict[str, Any]]], str]:
    start = match_obj.start()
    open_p = text.find("(", start)
    if open_p < 0:
        return None, text[start:]
    depth = 0
    in_q: Optional[str] = None
    esc = False
    end_idx: Optional[int] = None
    for i in range(open_p, len(text)):
        c = text[i]
        if in_q is not None:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == in_q:
                in_q = None
            continue
        if c in ("'", '"'):
            in_q = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                end_idx = i
                break
    if end_idx is None:
        return None, text[start:]
    expr_s = text[start : end_idx + 1]
    rem = text[end_idx + 1 :]
    try:
        tree = ast.parse(expr_s, mode="eval")
        if not isinstance(tree.body, ast.Call):
            return None, rem
        fn_dotted = _dotted_ast_func_name(tree.body.func)
        if not fn_dotted or tree.body.args:
            return None, rem
        kwargs: Dict[str, Any] = {}
        for kw in tree.body.keywords:
            if kw.arg is None:
                return None, rem
            kwargs[kw.arg] = ast.literal_eval(kw.value)
        return (fn_dotted, kwargs), rem
    except Exception:
        return None, rem


def _parse_json_tool_dict(j_blk: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    try:
        obj = json.loads(j_blk)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    fn = obj.get("name") or obj.get("function") or obj.get("tool")
    args = obj.get("arguments") if "arguments" in obj else obj.get("parameters")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return None
    if not isinstance(fn, str) or not isinstance(args, dict):
        return None
    return (fn.strip(), args)


def parse_tool_call_candidate(
    text: str,
    *,
    strict_raw_only: bool,
    allow_markdown_fence: bool = True,
    known_tool_names: Optional[Sequence[str]] = None,
) -> Tuple[Optional[Tuple[str, Dict[str, Any]]], bool]:
    """
    Parse `(func_name, arguments_dict)` from model completion:
      - `strict_raw_only=True`: requires the ENTIRE output (modulo optional single ```json fence when
        `allow_markdown_fence=True`) to be ONE valid JSON tool call with zero trailing prose/chatter.
      - `strict_raw_only=False` (`Score A`): inspects ONLY the VERY FIRST syntactic tool-call candidate (`{...}` or
        known `tool_name(...)` by earliest character offset) and NEVER falls through to a second tool call.
    """
    stripped = text.strip()
    if not stripped:
        return None, False

    if strict_raw_only:
        candidate = stripped
        if candidate.startswith("```"):
            if not allow_markdown_fence:
                return None, True
            m_fence = re.fullmatch(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, flags=re.DOTALL)
            if m_fence is None:
                return None, True
            candidate = m_fence.group(1).strip()
        parsed = _parse_json_tool_dict(candidate)
        if parsed is None:
            return None, True
        return parsed, False

    j_pos = stripped.find("{")
    if known_tool_names:
        alt = "|".join(re.escape(str(n)) for n in sorted(set(str(x) for x in known_tool_names if str(x)), key=len, reverse=True))
        py_pat = rf"(?<![A-Za-z0-9_.])({alt})\s*\(" if alt else r"([A-Za-z_][A-Za-z0-9_.]*)\s*\("
    else:
        py_pat = r"([A-Za-z_][A-Za-z0-9_.]*)\s*\("
    m_py = re.search(py_pat, stripped)
    py_pos = m_py.start() if m_py is not None else -1

    if j_pos < 0 and py_pos < 0:
        return None, True

    # Strictly commit to whichever candidate appears FIRST in the text (`Astra #6.6`)
    if j_pos >= 0 and (py_pos < 0 or j_pos <= py_pos):
        j_blk, rem = _extract_balanced_json_at(stripped, j_pos)
        rem_clean = re.sub(r"^[\s`]*", "", rem).strip()
        has_chatter = len(rem_clean) > 0
        if j_blk is None:
            return None, True
        return _parse_json_tool_dict(j_blk), has_chatter

    assert m_py is not None
    parsed_py, rem = _extract_python_call_at(stripped, m_py)
    rem_clean = re.sub(r"^[\s`]*", "", rem).strip()
    has_chatter = len(rem_clean) > 0
    return parsed_py, has_chatter


def _values_ast_equivalent(expected: Any, actual: Any, *, gorilla_nested_candidates: bool = False) -> bool:
    """Typed AST value comparison forbidding `bool` <-> `int` confusion (with Gorilla nested-dict candidate lists)."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(expected, bool) and isinstance(actual, bool) and (expected is actual)
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if not (math.isfinite(float(expected)) and math.isfinite(float(actual))):
            return False
        return abs(float(expected) - float(actual)) <= 1e-6 * max(1.0, abs(float(expected)))
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _values_ast_equivalent(e, a, gorilla_nested_candidates=gorilla_nested_candidates)
            for e, a in zip(expected, actual)
        )
    if isinstance(expected, dict) and isinstance(actual, dict):
        if gorilla_nested_candidates:
            if not set(actual.keys()).issubset(set(expected.keys())):
                return False
            for ek, ev in expected.items():
                if isinstance(ev, list):
                    sub_req = ("" not in ev) and (None not in ev)
                    if ek not in actual:
                        if sub_req:
                            return False
                        continue
                    av = actual[ek]
                    if not any(
                        _values_ast_equivalent(sub_cv, av, gorilla_nested_candidates=True)
                        for sub_cv in ev
                        if sub_cv != "" or av == ""
                    ):
                        return False
                else:
                    if ek not in actual or not _values_ast_equivalent(ev, actual[ek], gorilla_nested_candidates=True):
                        return False
            return True
        return set(expected.keys()) == set(actual.keys()) and all(
            _values_ast_equivalent(expected[k], actual[k]) for k in expected
        )
    return expected == actual


def _accepted_func_names_for_item(item: BfclSimpleItem) -> Tuple[str, ...]:
    names = [item.expected_func_name]
    tool_names = [str(t.get("name") or "").strip() for t in item.tools_schema if isinstance(t, Mapping)]
    if item.expected_func_name not in tool_names:
        suf = [tn for tn in tool_names if tn.endswith("." + item.expected_func_name)]
        if len(suf) == 1:
            names.append(suf[0])
    return tuple(names)


def check_bfcl_ast_match(item: BfclSimpleItem, parsed: Optional[Tuple[str, Dict[str, Any]]]) -> bool:
    """Verify exact function name match, required parameter presence, no spurious keys, and typed value equivalence."""
    if parsed is None:
        return False
    fn_name, args = parsed
    if fn_name not in _accepted_func_names_for_item(item):
        return False
    allowed_keys = set(item.expected_arg_candidates.keys()) if item.expected_arg_candidates is not None else set(item.expected_args.keys())
    if not set(item.required_keys).issubset(args.keys()):
        return False
    if not set(args.keys()).issubset(allowed_keys):
        return False
    if item.expected_arg_candidates is not None:
        for k, actual_v in args.items():
            cands = item.expected_arg_candidates[k]
            if not any(
                _values_ast_equivalent(cv, actual_v, gorilla_nested_candidates=True)
                for cv in cands
                if cv != "" or actual_v == ""
            ):
                return False
        return True
    for k, exp_v in item.expected_args.items():
        if k not in args or not _values_ast_equivalent(exp_v, args[k]):
            return False
    return True


def score_bfcl_three_score_generations(
    items: Sequence[BfclSimpleItem],
    *,
    raw_generations: Sequence[Mapping[str, Any]],
    wrapped_generations: Sequence[Mapping[str, Any]],
    dataset_sha256: str,
    run_id: str,
    benchmark_source: str = "embedded_synthetic_tool_ast_60",
) -> Dict[str, Any]:
    """
    Score raw (unstopped) and `<tool_call>`-wrapped completions across `items`:
      - `Score C`: raw completion naturally emitted EOS AND entire response is one valid matching JSON tool call.
      - `Score A`: very first tool-call block in raw completion matches AST (regardless of trailing chatter).
      - `Score B`: wrapped completion explicitly closed `</tool_call>` (either literal tag in text, `stop_reason == '</tool_call>'`,
        or natural EOS with zero trailing chatter inside the tag) AND the interior JSON matches AST (`Astra #6.6` fix!).
    """
    if len(raw_generations) != len(items) or len(wrapped_generations) != len(items):
        raise ValueError(
            f"BFCL length mismatch: items={len(items)}, raw={len(raw_generations)}, wrapped={len(wrapped_generations)}"
        )
    n = len(items)
    if n == 0:
        raise ValueError("BFCL items list cannot be empty.")

    score_c_hits = 0
    score_a_hits = 0
    score_b_hits = 0
    nat_eos_hits = 0
    raw_json_ok = 0
    first_json_ok = 0
    chatter_count = 0
    total_raw_tokens = 0
    per_item: List[Dict[str, Any]] = []

    for it, raw_g, wrap_g in zip(items, raw_generations, wrapped_generations):
        raw_txt = str(raw_g.get("text", ""))
        ended_eos = bool(raw_g.get("ended_with_eos", False))
        n_tok = int(raw_g.get("num_tokens", 0))
        total_raw_tokens += n_tok
        if ended_eos:
            nat_eos_hits += 1

        tool_names = [str(t.get("name", "")) for t in it.tools_schema if t.get("name")]
        parsed_strict, _ = parse_tool_call_candidate(raw_txt, strict_raw_only=True)
        parsed_first, has_chatter = parse_tool_call_candidate(
            raw_txt, strict_raw_only=False, known_tool_names=tool_names
        )
        if parsed_strict is not None:
            raw_json_ok += 1
        if parsed_first is not None:
            first_json_ok += 1
        if has_chatter or not ended_eos:
            chatter_count += 1

        ok_c = bool(ended_eos and check_bfcl_ast_match(it, parsed_strict))
        ok_a = check_bfcl_ast_match(it, parsed_first)

        # Strict Score B boundary verification (`Astra R2 #6`):
        # MUST close `</tool_call>` explicitly (via literal tag or stop_reason == '</tool_call>') AND interior
        # must be pure bare JSON (markdown ```json fences inside <tool_call> rejected!).
        raw_wrap_txt = str(wrap_g.get("text", ""))
        wrap_stop_reason = str(wrap_g.get("stop_reason") or "")
        closed_by_tag = ("</tool_call>" in raw_wrap_txt) or (wrap_stop_reason == "</tool_call>")
        interior_wrap = raw_wrap_txt.split("</tool_call>")[0] if "</tool_call>" in raw_wrap_txt else raw_wrap_txt
        parsed_wrap_bare, _ = parse_tool_call_candidate(
            interior_wrap, strict_raw_only=True, allow_markdown_fence=False
        )
        ok_b = bool(closed_by_tag and check_bfcl_ast_match(it, parsed_wrap_bare))

        score_c_hits += int(ok_c)
        score_a_hits += int(ok_a)
        score_b_hits += int(ok_b)
        per_item.append(
            {
                "item_id": it.item_id,
                "domain": it.domain,
                "ended_with_eos": ended_eos,
                "num_tokens": n_tok,
                "score_c_self_terminated_ast": ok_c,
                "score_a_first_call_ast": ok_a,
                "score_b_wrapped_contract_ast": ok_b,
            }
        )

    denom = float(n)
    score_c = 100.0 * (score_c_hits / denom)
    score_a = 100.0 * (score_a_hits / denom)
    score_b = 100.0 * (score_b_hits / denom)
    return {
        "run_id": run_id,
        "benchmark": "single_turn_tool_ast_three_score_v1.1",
        "benchmark_source": benchmark_source,
        "dataset_sha256": dataset_sha256,
        "num_items": n,
        "score_c_raw_self_terminated_ast_pct": score_c,
        "score_a_first_call_extracted_ast_pct": score_a,
        "score_b_contract_wrapped_ast_pct": score_b,
        "contract_gap_a_minus_c_pp": score_a - score_c,
        "contract_rescue_b_minus_c_pp": score_b - score_c,
        "natural_eos_rate_pct": 100.0 * (nat_eos_hits / denom),
        "raw_strict_json_parse_rate_pct": 100.0 * (raw_json_ok / denom),
        "first_block_json_parse_rate_pct": 100.0 * (first_json_ok / denom),
        "trailing_chatter_or_nonstop_rate_pct": 100.0 * (chatter_count / denom),
        "mean_raw_tokens": total_raw_tokens / denom,
        "paired_items": per_item,
    }


def evaluate_model_on_bfcl_three_score_hf_or_vllm(
    generate_fn: Callable[[List[str], List[str], int], List[Dict[str, Any]]],
    *,
    run_id: str,
    bfcl_jsonl_path: Optional[Path] = None,
    max_new_tokens: int = 256,
    require_official_file: bool = False,
    expected_official_num_items: Optional[int] = OFFICIAL_GORILLA_BFCL_SIMPLE_NUM_ITEMS,
    expected_official_sha256: str = "",
    enforce_pinned_canonical_sha256: Optional[bool] = None,
) -> Dict[str, Any]:
    """Driver accepting deterministic batch generator `generate_fn(prompts, stop_strings, max_tokens)`."""
    items, digest, src_kind = load_bfcl_slice(
        bfcl_jsonl_path,
        require_official_file=require_official_file,
        expected_official_num_items=expected_official_num_items,
        expected_official_sha256=expected_official_sha256,
        enforce_pinned_canonical_sha256=enforce_pinned_canonical_sha256,
    )
    raw_prompts = [format_bfcl_prompt(it, wrapped_contract=False) for it in items]
    wrap_prompts = [format_bfcl_prompt(it, wrapped_contract=True) for it in items]

    raw_gens = generate_fn(raw_prompts, [], int(max_new_tokens))
    wrap_gens = generate_fn(wrap_prompts, ["</tool_call>"], int(max_new_tokens))
    return score_bfcl_three_score_generations(
        items,
        raw_generations=raw_gens,
        wrapped_generations=wrap_gens,
        dataset_sha256=digest,
        run_id=run_id,
        benchmark_source=src_kind,
    )
