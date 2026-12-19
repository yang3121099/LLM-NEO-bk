"""Batch-04 `1x8 H200` (`Fleet-v5.0-Manual`) Pure `--local_only` 2-GPU Per-Pillar Lane Runner & Agentic Tool Audit.

Closes all Round-1 and Round-2 `Opus 5.5 @ xhigh` and `Astra @ ultra` pre-run findings while keeping
all 12 `Addendum 3 v2.11` locked files AND `neo_modern/step3_scale_crossfamily_fleet.py` 100% untouched:
  - Short `VLLM_RPC_BASE_PATH` (`/var/tmp/b04_ipc_<pid>_s<slot>`, verified `len + 38 <= 104`) injected via
    `extra_env` so Linux `AF_UNIX` 107-byte ZMQ IPC paths never fail even in deep `smoke_isolated/` trees (`Opus R2-P0 #1`).
  - Always inspects resolved `work_dir / hf_cache` target for `token` / `stored_tokens` and pre-flights both
    Core-6 AND `cais/mmlu` `validation` split (`Astra R2 #11`).
  - Rejects orphan multi-shard weight files (`model-00001-of-00004.safetensors` without index or missing sibling
    shards `1..N`, `Astra R2 #12`).
  - Strips all 3 Llama-3.1 stop tokens (`{128001, 128008, 128009}`) from probe response tails and skips empty
    responses before sampling `logits[0, -1, :]` (`Astra R2 #13`).
  - Verifies post-eval `_is_valid_cached_p0_eval`, preserves byte-exact `src_json` bytes in `export_verified_json_copy`
    so `p0_eval_gpu_provenance` `metrics_sha256` never drifts, checks full BFCL payload fields on cache hits,
    calls `verify_step3_preregistration_binding()` inside `--_internal_bfcl_worker`, and enforces 2 distinct
    physical GPU UUIDs up front on 2-GPU lanes (`Astra R2 #14, #15`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .bfcl_agentic_audit import (
    OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256,
    evaluate_model_on_bfcl_three_score_hf_or_vllm,
    load_bfcl_slice,
)
from .contract_audit_eval import (
    export_peft_adapter_dir_from_bundle,
    resolve_model_eos_id_set,
)
from .eval_harness import compute_model_dir_weights_sha256
from .hcd import (
    compute_tokenizer_files_sha256,
    ensure_transformers_pretrained_config_dtype_property,
    resolve_union_stop_ids,
    verify_bundle_adapter_meta_for_merge,
    verify_hcd_arm_config_file,
)
from .orchestrator import ExperimentSpec, compute_spec_hash
from .step3_scale_crossfamily_fleet import (
    EXPECTED_ALIAS_EOS_SETS,
    EXPECTED_STEP3_VERSION,
    LogicalGpuSlot,
    PILLARS_BY_ID,
    REPO_ROOT,
    STEP3_PILLARS,
    Step3PillarConfig,
    _assert_64hex,
    _build_train_kd_cli_for_spec,
    _extract_single_assigned_gpu_uuid_from_hw,
    _extract_train_done_spec_hash,
    _is_valid_cached_audit_eval,
    _is_valid_cached_p0_eval,
    _purge_stale_p0_eval_state,
    assert_mapping_and_cmd_free_of_observed_secrets,
    assert_not_dev_shm_path,
    build_sanitized_worker_env,
    build_step3_orig_p0_spec,
    build_step3_specs,
    resolve_fleet_v42_gpu_slots,
    scrub_process_secret_env,
    verify_pillar_single_gpu_parity,
    verify_step3_preregistration_binding,
)
from .tools.run_post_review_campaign import compute_heldout1600_normalized_gold_map_sha256
from .train_kd import merge_saved_bundle_to_export_dir

MAX_ACCEPTANCE_JSON_BYTES: int = 5 * 1024 * 1024  # 5 MiB strict Batch-04 contract cap
LINUX_AF_UNIX_MAX_SAFE_RPC_BASE_LEN: int = 66     # 66 + 1 ('/') + 37 (uuid4/ipc suffix) = 104 < 107 bytes!
BATCH04_VERSION: str = "batch04_fleet_v50_manual_local_only_v1.3.7"
BATCH04_EVAL_SCHEMA_MP0: str = "batch04_eval_v1.3.7_mp0"
BATCH04_METHOD_EXTENSION_PILLARS: Tuple[str, ...] = (
    "P1_QWEN3_8B_FROM_32B",
    "P3_LLAMA31_8B",
)
BATCH04_METHOD_EXTENSION_SEEDS: Tuple[int, ...] = (31001, 31002)

LLAMA31_STOP_TOKENS: Dict[str, int] = {
    "end_of_text_128001": 128001,
    "eom_id_128008": 128008,
    "eot_id_128009": 128009,
}

UNGATED_LLAMA31_MIRROR_FALLBACKS: Dict[str, Tuple[str, ...]] = {
    "meta-llama__Llama-3.1-8B-Base": (
        "meta-llama/Llama-3.1-8B",
        "unsloth/Meta-Llama-3.1-8B",
    ),
    "meta-llama__Llama-3.1-8B-Instruct": (
        "meta-llama/Llama-3.1-8B-Instruct",
        "unsloth/Meta-Llama-3.1-8B-Instruct",
    ),
}

WHITELISTED_SYSTEM_ENV_KEYS: Tuple[str, ...] = (
    "PATH",
    "LD_LIBRARY_PATH",
    "LIBRARY_PATH",
    "CPATH",
    "CUDA_HOME",
    "CUDA_PATH",
    "CUDA_DEVICE_ORDER",
    "LANG",
    "LC_ALL",
    "USER",
    "LOGNAME",
    "HOME",
    "SHELL",
    "TERM",
    "SYSTEMROOT",
)

_SHARD_FILENAME_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>[0-9]{5})-of-(?P<total>[0-9]{5})\.(?P<ext>safetensors|bin)$")


def prepare_short_vllm_rpc_base_path(slot_index: int, *, root_dir: Path = Path("/var/tmp")) -> Path:
    """
    Create a short, `/dev/shm`-free IPC directory for `VLLM_RPC_BASE_PATH` guaranteed `<= 66` chars
    so `vLLM` v1 ZMQ `AF_UNIX` sockets (`+<37-char-uuid>`) stay strictly below Linux's 107-byte `sun_path` limit
    (`Opus R2-P0 #1` fix!).
    """
    clean_root = assert_not_dev_shm_path(root_dir, "vllm_rpc root_dir")
    rpc_dir = clean_root / f"b04ipc_{os.getpid()}_{int(slot_index)}"
    rpc_str = str(rpc_dir)
    if len(rpc_str) > LINUX_AF_UNIX_MAX_SAFE_RPC_BASE_LEN:
        raise ValueError(
            f"VLLM_RPC_BASE_PATH {rpc_str!r} length {len(rpc_str)} exceeds {LINUX_AF_UNIX_MAX_SAFE_RPC_BASE_LEN} "
            "(would overflow Linux 107-byte AF_UNIX ZMQ socket limit)!"
        )
    rpc_dir.mkdir(parents=True, exist_ok=True)
    return rpc_dir


def build_whitelisted_offline_worker_env(
    *,
    work_dir: Path,
    slot: LogicalGpuSlot,
    vllm_v1_multiprocessing: str = "0",
    orch_vllm_util: str = "0.55",
    extra_env: Optional[Mapping[str, str]] = None,
    rpc_root_dir: Path = Path("/var/tmp"),
) -> Dict[str, str]:
    """Build worker env from a strict system whitelist + short `VLLM_RPC_BASE_PATH` (`Opus R2-P0 #1` & `Astra #4.2`)."""
    clean_base = {k: os.environ[k] for k in WHITELISTED_SYSTEM_ENV_KEYS if k in os.environ}
    rpc_dir = prepare_short_vllm_rpc_base_path(slot.slot_index, root_dir=rpc_root_dir)
    merged_extra: Dict[str, str] = {"VLLM_RPC_BASE_PATH": str(rpc_dir)}
    if extra_env:
        merged_extra.update({str(k): str(v) for k, v in extra_env.items()})
    return build_sanitized_worker_env(
        work_dir=work_dir,
        slot=slot,
        base_env=clean_base,
        offline=True,
        vllm_v1_multiprocessing="1" if str(vllm_v1_multiprocessing) == "1" else "0",
        orch_vllm_util=orch_vllm_util,
        broker=None,
        extra_env=merged_extra,
    )


def _assert_json_tree_finite(obj: Any, path: str = "$") -> None:
    """Recursively reject `NaN`, `+Inf`, and `-Inf` anywhere in an acceptance JSON tree."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} prohibited in acceptance JSON at {path}!")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_json_tree_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_json_tree_finite(v, f"{path}[{idx}]")


def write_strict_acceptance_json(out_path: Path, payload: Mapping[str, Any]) -> Path:
    """Validate `payload` has zero `NaN/Inf`, resides off `/dev/shm`, and serializes to `< 5 MiB`."""
    clean_p = assert_not_dev_shm_path(out_path, "acceptance JSON output path")
    _assert_json_tree_finite(payload)
    encoded = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if len(encoded) >= MAX_ACCEPTANCE_JSON_BYTES:
        raise ValueError(
            f"Acceptance JSON {clean_p} size {len(encoded)} bytes exceeds 5 MiB limit ({MAX_ACCEPTANCE_JSON_BYTES})!"
        )
    clean_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = clean_p.parent / f".{clean_p.name}.tmp_{os.getpid()}"
    tmp_p.write_bytes(encoded)
    os.replace(str(tmp_p), str(clean_p))
    return clean_p


def export_verified_json_copy(src_json: Path, dst_json: Path) -> Dict[str, Any]:
    """
    Validate `src_json` (`< 5 MiB`, valid JSON object, zero `NaN/Inf`) and copy raw bytes **verbatim**
    so `metrics_<rid>.json` SHA-256 continues to match `p0_eval_gpu_provenance["metrics_sha256"]` (`Astra R2 #14`).
    """
    clean_dst = assert_not_dev_shm_path(dst_json, "exported acceptance JSON path")
    raw_bytes = src_json.read_bytes()
    if len(raw_bytes) >= MAX_ACCEPTANCE_JSON_BYTES:
        raise ValueError(f"JSON file {src_json} size {len(raw_bytes)} exceeds 5 MiB limit!")
    doc = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(doc, Mapping):
        raise ValueError(f"Expected JSON object in {src_json}, got {type(doc).__name__}")
    _assert_json_tree_finite(doc)
    clean_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = clean_dst.parent / f".{clean_dst.name}.tmp_{os.getpid()}"
    tmp_p.write_bytes(raw_bytes)
    os.replace(str(tmp_p), str(clean_dst))
    return dict(doc)


def _run_local_offline_subprocess(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path = REPO_ROOT,
    log_path: Optional[Path] = None,
) -> None:
    """Execute a sanitized worker subprocess strictly offline (`HF_HUB_OFFLINE=1`)."""
    for req_k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        if str(env.get(req_k) or "") != "1":
            raise RuntimeError(f"Batch-04 --local_only violation: worker env missing {req_k}='1'!")
    for forbidden_cache_k in ("HF_DATASETS_CACHE", "TRANSFORMERS_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if forbidden_cache_k in env:
            raise RuntimeError(f"External cache override {forbidden_cache_k} prohibited in offline worker env!")
    rpc_p = str(env.get("VLLM_RPC_BASE_PATH") or "")
    if not rpc_p or len(rpc_p) > LINUX_AF_UNIX_MAX_SAFE_RPC_BASE_LEN:
        raise RuntimeError(f"Missing or overly long VLLM_RPC_BASE_PATH={rpc_p!r} (len={len(rpc_p)})!")
    assert_not_dev_shm_path(rpc_p, "VLLM_RPC_BASE_PATH")
    assert_mapping_and_cmd_free_of_observed_secrets(env, cmd)
    if log_path is not None:
        assert_not_dev_shm_path(log_path, "worker log_path")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(list(cmd), cwd=str(cwd), env=dict(env), stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-45:])
            raise RuntimeError(f"Offline worker failed (rc={proc.returncode}, log={log_path}):\n{tail}")
    else:
        subprocess.run(list(cmd), cwd=str(cwd), env=dict(env), check=True)


def resolve_selected_pillars(pillar_filter: str) -> List[Step3PillarConfig]:
    """Parse `--pillar_filter` (`ALL` or comma-separated pillar IDs / short tags `P1,P2,P3,P4`)."""
    raw = str(pillar_filter or "ALL").strip()
    if not raw or raw.upper() == "ALL":
        return list(STEP3_PILLARS)
    short_map = {
        "P1": "P1_QWEN3_8B_FROM_32B",
        "P2": "P2_QWEN3_14B_FROM_32B",
        "P3": "P3_LLAMA31_8B",
        "P4": "P4_OLMO2_7B",
    }
    selected: List[Step3PillarConfig] = []
    seen = set()
    for part in [x.strip() for x in raw.split(",") if x.strip()]:
        canonical = short_map.get(part.upper(), part)
        if canonical not in PILLARS_BY_ID:
            raise ValueError(f"Unknown pillar_filter token {part!r}; valid IDs: {sorted(PILLARS_BY_ID.keys())}")
        if canonical not in seen:
            selected.append(PILLARS_BY_ID[canonical])
            seen.add(canonical)
    if not selected:
        raise ValueError(f"Empty pillar selection from pillar_filter={pillar_filter!r} (`Astra P0-04`)!")
    return selected


def is_hcd_batch04_spec(sp: ExperimentSpec) -> bool:
    """Return True iff `sp` is a Batch-04 `Arm HCD` (`_armHCD_`) two-channel hazard-contrastive spec."""
    return "_armHCD_" in str(sp.run_id)


def build_batch04_extended_step3_specs(
    *,
    local_models_root: Optional[Path] = None,
    max_steps: int = 625,
    include_method_extension: bool = True,
) -> List[ExperimentSpec]:
    """
    Build the `Batch-04 v1.3` (`Addendum 4C §2 Gate G4` / `Wave-5 §1.6, §2`) specification registry:
      - Inherits all 21 locked `Step-3` diagnostic specs untouched (`build_step3_specs`).
      - Appends 2-seed (`31001, 31002`) `Arm P` (chat-template prefix only, `eos_kd_mode='standard'`),
        2-seed (`31001, 31002`) `Arm HCD` (chat-aligned teacher content SKL + `Orig` stop-hazard anchor, `kd_ratio=0.5`),
        and `Arm K_chat` seed-2 (`31002`, matching existing `31001`) on `P1 (Qwen3-8B <- 32B)` and `P3 (Llama-3.1-8B)`
        (`21 + 10 = 31` total runs).
    """
    specs = list(build_step3_specs(local_models_root=local_models_root, max_steps=max_steps))
    if not include_method_extension:
        return specs

    seen_ids = {sp.run_id for sp in specs}
    pillar_slug_map = {
        "P1_QWEN3_8B_FROM_32B": "qwen3_8b_base_from32b",
        "P3_LLAMA31_8B": "llama31_8b_base",
    }

    for pid in BATCH04_METHOD_EXTENSION_PILLARS:
        pil = PILLARS_BY_ID[pid]
        slug = pillar_slug_map[pid]
        stu_ref = (
            os.path.abspath(str(local_models_root / pil.student_local_alias))
            if local_models_root is not None
            else pil.student_repo_id
        )
        tea_ref = (
            os.path.abspath(str(local_models_root / pil.teacher_local_alias))
            if local_models_root is not None
            else pil.teacher_repo_id
        )

        def _append_ext(run_id_s: str, eos_mode: str, note_s: str, sd_val: int) -> None:
            if run_id_s in seen_ids:
                return
            sp = ExperimentSpec(
                run_id=run_id_s,
                tier="tier1",
                stage="stage3_h200_scale_crossfamily",
                batch_group=pil.pillar_id,
                dataset_tag=pil.teacher_t_dataset_tag,
                probe_tag=pil.probe_tag,
                teacher_model=tea_ref,
                student_model=stu_ref,
                parameterization="lora",
                scaling_rule="alpha_2r",
                lora_rank=8,
                ref_rank=64,
                ref_scaling=2.0,
                learning_rate=2e-5,
                objective="skl",
                kd_ratio=0.5,
                skew_beta=0.1,
                cutoff_len=4096,
                seed=int(sd_val),
                max_steps=int(max_steps),
                num_epochs=1.0,
                eos_kd_mode=eos_mode,  # type: ignore[arg-type]
                teacher_chat_prefix_align=True,
                remap_teacher_eos=True,
                retain_adapter=True,
                retain_lora_adapter=True,
                disallow_oom_mb_backoff=True,
                require_min_vram_gib=80,
                include_zebralogic=False,
                notes=note_s,
            )
            sp.spec_hash = compute_spec_hash(sp)
            seen_ids.add(sp.run_id)
            specs.append(sp)

        for sd in BATCH04_METHOD_EXTENSION_SEEDS:
            _append_ext(
                f"s3_{slug}_armP_r8_lr2e-05_s{sd}",
                "standard",
                f"{pil.pillar_id} Arm P (seed {sd}): Chat-prefix aligned teacher SKL + standard EOS (Addendum 4C Gate G4)",
                sd,
            )
            _append_ext(
                f"s3_{slug}_armHCD_r8_lr2e-05_s{sd}",
                "masked",
                f"{pil.pillar_id} Arm HCD (seed {sd}): Two-channel content SKL + Orig stop-hazard anchor (k=0.5, Addendum 4C Gate G4)",
                sd,
            )
            if sd != 31001:
                _append_ext(
                    f"s3_{slug}_armKchat_r8_lr2e-05_s{sd}",
                    "ce_only",
                    f"{pil.pillar_id} Arm K_chat (r=8, seed {sd}): Matched 2nd seed for HCD vs max(P, K_chat) Gate G4",
                    sd,
                )
    return specs


def _build_batch04_train_cli_for_spec(
    sp: ExperimentSpec,
    *,
    pillar: Step3PillarConfig,
    dataset_jsonl: Path,
    probe_jsonl: Path,
    run_out_dir: Path,
) -> List[str]:
    """Build offline training CLI, routing `_armHCD_` specs through `neo_modern.hcd` over locked `train_kd.py`."""
    base_cmd = _build_train_kd_cli_for_spec(
        sp,
        pillar=pillar,
        dataset_jsonl=dataset_jsonl,
        probe_jsonl=probe_jsonl,
        run_out_dir=run_out_dir,
    )
    if not is_hcd_batch04_spec(sp):
        return base_cmd
    # base_cmd starts with `[sys.executable, "-u", "-m", "neo_modern.train_kd", ...flags...]`
    tkd_flags = base_cmd[4:]
    return [
        sys.executable,
        "-u",
        "-m",
        "neo_modern.hcd",
        "--arm_mode",
        "hcd",
        "--content_objective",
        "skl",
        "--stop_mode",
        "keep",
        "--mu_stop",
        "1.0",
        "--",
        *tkd_flags,
    ]


def plan_2gpu_lane_for_pillar(
    pillar: Step3PillarConfig,
    specs: Sequence[ExperimentSpec],
    slots: Sequence[LogicalGpuSlot],
) -> Dict[str, Any]:
    """Schedule training across lane GPUs, pinning canonical eval to `slot 0` and BFCL sidecar to `slot 1`."""
    if not slots:
        raise ValueError("slots must be non-empty")
    p_specs = [sp for sp in specs if sp.batch_group == pillar.pillar_id]
    n_s = len(slots)
    train_queues: Dict[int, List[str]] = {i: [] for i in range(n_s)}
    loads: Dict[int, float] = {i: 0.0 for i in range(n_s)}

    def _w(sp: ExperimentSpec) -> float:
        w = 1.25 if sp.objective != "ce" else 1.0
        if is_hcd_batch04_spec(sp):
            w *= 1.15
        if sp.lora_rank >= 64:
            w *= 1.15
        return w

    for sp in sorted(p_specs, key=lambda x: (-_w(x), x.run_id)):
        best = min(range(n_s), key=lambda i: (loads[i], i))
        train_queues[best].append(sp.run_id)
        loads[best] += _w(sp)

    return {
        "pillar_id": pillar.pillar_id,
        "num_lane_slots": n_s,
        "slot_cvd_tokens": [s.assigned_cvd_token for s in slots],
        "train_queues": train_queues,
        "estimated_train_loads": {k: round(v, 3) for k, v in loads.items()},
        "canonical_p0_and_threescore_eval_slot": 0,
        "agentic_bfcl_and_stop_mass_eval_slot": (1 if n_s >= 2 else 0),
        "num_pillar_train_runs": len(p_specs),
    }


def _verify_complete_model_weights_in_dir(alias_dir: Path) -> str:
    """
    Verify `alias_dir` has complete weight files — checking `index.json` shard lists AND verifying that
    any `*-0000k-of-0000N.(safetensors|bin)` multi-shard files have their complete `1..N` sibling set even
    if `index.json` was omitted (`Astra R2 #12` fix!).
    """
    if not alias_dir.exists():
        raise FileNotFoundError(f"Model directory does not exist: {alias_dir}")
    if not (alias_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {alias_dir}")

    idx_json = alias_dir / "model.safetensors.index.json"
    bin_idx_json = alias_dir / "pytorch_model.bin.index.json"
    if idx_json.is_file():
        idx_doc = json.loads(idx_json.read_text(encoding="utf-8"))
        shards = sorted({str(v) for v in (idx_doc.get("weight_map") or {}).values()})
        if not shards:
            raise FileNotFoundError(f"Empty weight_map in {idx_json}")
        for sh in shards:
            sp = alias_dir / sh
            if not sp.is_file() or sp.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty safetensors shard {sp} referenced by {idx_json}")
    elif bin_idx_json.is_file():
        idx_doc = json.loads(bin_idx_json.read_text(encoding="utf-8"))
        shards = sorted({str(v) for v in (idx_doc.get("weight_map") or {}).values()})
        if not shards:
            raise FileNotFoundError(f"Empty weight_map in {bin_idx_json}")
        for sh in shards:
            sp = alias_dir / sh
            if not sp.is_file() or sp.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty bin shard {sp} referenced by {bin_idx_json}")
    else:
        weight_files = [
            p for p in alias_dir.iterdir()
            if p.is_file() and (p.name.endswith(".safetensors") or p.name.endswith(".bin")) and p.stat().st_size > 0
        ]
        if not weight_files:
            raise FileNotFoundError(f"No non-empty weight files (.safetensors/.bin) found in {alias_dir}")
        # Reject orphan multi-shard files (`model-00001-of-00004.safetensors` without index or missing 2..4)
        for wf in weight_files:
            m_sh = _SHARD_FILENAME_RE.match(wf.name)
            if m_sh is not None:
                pref = m_sh.group("prefix")
                total_n = int(m_sh.group("total"))
                ext = m_sh.group("ext")
                expected_idx_file = alias_dir / f"{pref}.{ext}.index.json"
                if total_n > 1 and not expected_idx_file.is_file():
                    raise FileNotFoundError(
                        f"Multi-shard weight {wf.name} present without {expected_idx_file.name} in {alias_dir}!"
                    )
                for k_i in range(1, total_n + 1):
                    sib = alias_dir / f"{pref}-{k_i:05d}-of-{total_n:05d}.{ext}"
                    if not sib.is_file() or sib.stat().st_size == 0:
                        raise FileNotFoundError(f"Incomplete sharded model in {alias_dir}: missing {sib.name}")

    return compute_model_dir_weights_sha256(alias_dir)


def check_prestaged_pillar_models_and_corpora(
    pillar: Step3PillarConfig,
    models_root: Path,
    corp_dir: Path,
    *,
    load_tokenizers: bool = False,
    expected_manifest_sha256: str = "",
    require_official_bfcl: bool = False,
) -> Tuple[bool, List[str], Dict[str, List[int]], Dict[str, str], Dict[str, str]]:
    """Verify complete model weight shards and pillar-required corpora/probes/Heldout-1600."""
    missing_reasons: List[str] = []
    verified_eos: Dict[str, List[int]] = {}
    model_shas: Dict[str, str] = {}

    for alias in (pillar.student_local_alias, pillar.teacher_local_alias):
        ap = models_root / alias
        try:
            w_sha = _verify_complete_model_weights_in_dir(ap)
            model_shas[alias] = w_sha
        except FileNotFoundError as exc_m:
            missing_reasons.append(f"model:{alias} ({exc_m})")
            continue
        tok = None
        if load_tokenizers:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(ap), local_files_only=True)
        got_eos = resolve_model_eos_id_set(ap, tok)
        exp_eos = EXPECTED_ALIAS_EOS_SETS[alias]
        if got_eos != exp_eos:
            raise RuntimeError(
                f"Pre-staged alias {alias!r} ({ap}) EOS set {sorted(got_eos)} != expected {sorted(exp_eos)}!"
            )
        verified_eos[alias] = sorted(got_eos)

    req_corpora = (
        f"{pillar.source_r_dataset_tag}.jsonl",
        f"{pillar.teacher_t_dataset_tag}.jsonl",
        f"{pillar.probe_tag}.jsonl",
        "math_heldout_1600_questions.jsonl",
        "math_heldout_1600_answers.jsonl",
        "math_heldout_1600_manifest.json",
    )
    man_p = corp_dir / "step3_corpora_manifest.json"
    verified_corp: Dict[str, str] = {}
    if not man_p.is_file():
        missing_reasons.append(f"corpora_manifest:{man_p}")
    else:
        man_bytes = man_p.read_bytes()
        if expected_manifest_sha256.strip():
            act_m_sha = hashlib.sha256(man_bytes).hexdigest()
            if act_m_sha != expected_manifest_sha256.strip().lower():
                raise RuntimeError(
                    f"step3_corpora_manifest.json SHA-256 mismatch: {act_m_sha} != {expected_manifest_sha256}"
                )
        man = json.loads(man_bytes.decode("utf-8"))
        if man.get("step3_version") != EXPECTED_STEP3_VERSION:
            raise RuntimeError(f"Corpora manifest version mismatch: {man.get('step3_version')!r}")
        declared = man.get("corpora_sha256")
        if not isinstance(declared, Mapping):
            raise RuntimeError(f"Invalid corpora_sha256 mapping in {man_p}")
        for fn in req_corpora:
            fp = corp_dir / fn
            if fn not in declared or not fp.is_file():
                missing_reasons.append(f"corpus:{fn}")
                continue
            act_c_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
            exp_c_sha = str(declared[fn]).strip().lower()
            if act_c_sha != exp_c_sha:
                raise RuntimeError(f"Corpus SHA-256 mismatch on {fn}: disk={act_c_sha} != manifest={exp_c_sha}")
            verified_corp[fn] = act_c_sha

    if require_official_bfcl:
        bfcl_p = corp_dir / "bfcl_simple.jsonl"
        declared_map = (
            json.loads(man_p.read_bytes().decode("utf-8")).get("corpora_sha256", {})
            if man_p.is_file()
            else {}
        )
        if not bfcl_p.is_file() or bfcl_p.stat().st_size == 0:
            missing_reasons.append("corpus:bfcl_simple.jsonl (mandatory official Gorilla BFCL file missing)")
        else:
            try:
                if "bfcl_simple.jsonl" in declared_map:
                    exp_b_sha = _assert_64hex(declared_map["bfcl_simple.jsonl"], "corpora_sha256['bfcl_simple.jsonl']")
                else:
                    exp_b_sha = OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256
                _, act_b_sha, b_src = load_bfcl_slice(
                    bfcl_p,
                    require_official_file=True,
                    expected_official_sha256=exp_b_sha,
                    enforce_pinned_canonical_sha256=True,
                )
                if b_src != "official_gorilla_bfcl_simple_jsonl":
                    missing_reasons.append(f"corpus:bfcl_simple.jsonl (invalid non-official source {b_src!r})")
                else:
                    verified_corp["bfcl_simple.jsonl"] = act_b_sha
            except Exception as exc_b:
                missing_reasons.append(f"corpus:bfcl_simple.jsonl ({exc_b})")

    return (len(missing_reasons) == 0), missing_reasons, verified_eos, model_shas, verified_corp


def bind_and_verify_prestaged_hf_cache(
    work_dir: Path,
    prestage_assets_dir: Path,
    *,
    slot: LogicalGpuSlot,
    verify_offline_datasets: bool = True,
) -> Path:
    """
    Bind pre-staged `hf_cache`, ALWAYS audit BOTH `src_cache` and resolved `work_dir / hf_cache` for
    forbidden `token` / `stored_tokens` files (`Astra R2 #11` fix), and pre-flight verify both Core-6
    AND `cais/mmlu` `validation` split offline!
    """
    src_cache = assert_not_dev_shm_path(prestage_assets_dir / "hf_cache", "prestage hf_cache")
    if not src_cache.is_dir():
        raise FileNotFoundError(
            f"Missing pre-staged offline benchmark cache directory {src_cache} (required under --local_only)!"
        )
    dst_cache = work_dir / "hf_cache"
    if not dst_cache.exists():
        dst_cache.parent.mkdir(parents=True, exist_ok=True)
        dst_cache.symlink_to(src_cache.resolve(), target_is_directory=True)
    elif dst_cache.resolve() != src_cache.resolve():
        raise RuntimeError(
            f"Existing {dst_cache} resolves to {dst_cache.resolve()} != prestage {src_cache.resolve()} (`Astra R2 #11`)!"
        )

    for dir_to_scan in {src_cache.resolve(), dst_cache.resolve()}:
        assert_not_dev_shm_path(dir_to_scan, "resolved hf_cache")
        for forbidden_tok in ("token", "stored_tokens"):
            for hit in dir_to_scan.rglob(forbidden_tok):
                if hit.is_file():
                    raise RuntimeError(f"Credential file {hit} detected inside hf_cache!")

    if verify_offline_datasets:
        env_chk = build_whitelisted_offline_worker_env(work_dir=work_dir, slot=slot)
        code_chk = (
            "from datasets import load_dataset; "
            "from neo_modern.contract_audit_eval import load_benchmark_suites_from_hf; "
            "suites = load_benchmark_suites_from_hf(); "
            "mmlu_val = load_dataset('cais/mmlu', 'all', split='validation'); "
            "assert suites and len(suites) >= 2 and len(mmlu_val) > 0, 'Offline benchmark/MMLU-val empty'"
        )
        _run_local_offline_subprocess(
            [sys.executable, "-u", "-c", code_chk],
            env=env_chk,
            log_path=work_dir / "logs" / "preflight_offline_datasets_check.log",
        )
    return dst_cache


def compute_terminal_llama31_stop_mass_from_logits(
    next_token_logits_after_response: "Any",
) -> Dict[str, float]:
    """Compute exact probability mass on `128001`, `128008 (<|eom_id|>)`, and `128009 (<|eot_id|>)` at `logits[-1]`."""
    import torch

    probs = torch.log_softmax(next_token_logits_after_response.float(), dim=-1).exp()
    out: Dict[str, float] = {}
    for name_k, tid_v in LLAMA31_STOP_TOKENS.items():
        if tid_v >= probs.numel():
            raise ValueError(f"Llama stop token {tid_v} exceeds vocab size {probs.numel()}")
        out[name_k] = float(probs[tid_v].item())
    out["sum_all_3_stops"] = sum(out.values())
    return out


def strip_llama31_trailing_stop_ids(
    prompt_text: str,
    response_text: str,
    tokenizer: Any,
    extra_eos_ids: Set[int],
) -> Optional[List[int]]:
    """
    Tokenize `(prompt_text, response_text)` for Llama-3.1 terminal stop-mass auditing (`Astra R2 #13` fix):
      - Rejects empty/whitespace-only `response_text`.
      - Strips ALL 3 Llama stop IDs (`{128001, 128008, 128009} | extra_eos_ids`) from the end of `raw_ids`,
        ensuring at least 1 non-stop response token remains after `prompt_ids`.
    """
    if not str(response_text or "").strip():
        return None
    all_llama_stops = set(LLAMA31_STOP_TOKENS.values()) | set(extra_eos_ids)
    p_ids = list(tokenizer.encode(str(prompt_text or ""), add_special_tokens=True))
    while p_ids and int(p_ids[-1]) in all_llama_stops:
        p_ids.pop()
    full_ids = list(tokenizer.encode(str(prompt_text or "") + str(response_text), add_special_tokens=True))
    while full_ids and int(full_ids[-1]) in all_llama_stops:
        full_ids.pop()
    if len(full_ids) <= len(p_ids) or len(full_ids) < 2 or len(full_ids) > 2048:
        return None
    return full_ids


def _internal_bfcl_and_stop_mass_worker(req_json_path: Path) -> None:
    """Compiled standalone module worker (`--_internal_bfcl_worker <req.json>`)."""
    verify_step3_preregistration_binding()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from .contract_audit_eval import _collect_hardware_and_stack_provenance

    kw = json.loads(req_json_path.read_text(encoding="utf-8"))
    model_path = str(kw["model_path"])
    peft_dir = kw.get("peft_dir")
    use_lora = peft_dir is not None
    max_lora_rank = max(int(kw.get("max_lora_rank", 64)), 8)

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    eos_set = resolve_model_eos_id_set(Path(model_path), tok)

    llm = LLM(
        model=model_path,
        enable_lora=use_lora,
        max_lora_rank=max_lora_rank,
        gpu_memory_utilization=0.55,
        dtype="bfloat16",
        max_model_len=4096,
        enforce_eager=False,
    )
    lreq = LoRARequest("adapter", 1, str(peft_dir)) if use_lora else None

    def _gen(prompts: List[str], stops: List[str], max_toks: int) -> List[Dict[str, Any]]:
        sp = SamplingParams(
            temperature=0.0,
            max_tokens=int(max_toks),
            stop=list(stops) if stops else None,
            ignore_eos=False,
        )
        outs = llm.generate(prompts, sp, lora_request=lreq)
        res: List[Dict[str, Any]] = []
        for o in outs:
            g = o.outputs[0]
            tids = list(g.token_ids or ())
            stop_r = getattr(g, "stop_reason", None)
            ended_eos = bool(tids and int(tids[-1]) in eos_set) or (
                not stops and str(g.finish_reason) == "stop" and stop_r is None
            )
            res.append(
                {
                    "text": g.text,
                    "ended_with_eos": ended_eos,
                    "stop_reason": str(stop_r) if stop_r is not None else "",
                    "num_tokens": len(tids),
                }
            )
        return res

    bfcl_p = Path(kw["bfcl_jsonl"]) if kw.get("bfcl_jsonl") else None
    req_official_bfcl = bool(kw.get("require_official_bfcl", False))
    exp_bfcl_sha = str(kw.get("expected_bfcl_sha256") or "")
    doc = evaluate_model_on_bfcl_three_score_hf_or_vllm(
        _gen,
        run_id=str(kw["run_id"]),
        bfcl_jsonl_path=bfcl_p,
        require_official_file=req_official_bfcl,
        expected_official_sha256=exp_bfcl_sha if req_official_bfcl else "",
        enforce_pinned_canonical_sha256=req_official_bfcl,
    )
    hw = _collect_hardware_and_stack_provenance()
    eval_uuid = _extract_single_assigned_gpu_uuid_from_hw(hw, f"BFCL worker ({kw['run_id']})")
    doc["hardware_and_stack"] = hw
    doc["eval_gpu_uuid"] = eval_uuid
    doc["cache_provenance"] = dict(kw["expected_cache_provenance"])

    del llm
    torch.cuda.empty_cache()

    if kw.get("llama_probe_jsonl"):
        probe_rows = [
            json.loads(ln)
            for ln in Path(kw["llama_probe_jsonl"]).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        mdl = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).cuda().eval()
        if use_lora:
            from peft import PeftModel

            mdl = PeftModel.from_pretrained(mdl, str(peft_dir)).eval()

        masses: Dict[str, List[float]] = {k: [] for k in LLAMA31_STOP_TOKENS}
        valid_evaluated = 0
        with torch.no_grad():
            for row in probe_rows[:64]:
                clean_ids = strip_llama31_trailing_stop_ids(
                    str(row.get("prompt", "")),
                    str(row.get("response", "")),
                    tok,
                    eos_set,
                )
                if clean_ids is None:
                    continue
                in_t = torch.tensor([clean_ids], dtype=torch.long, device="cuda")
                term_logits = mdl(input_ids=in_t).logits[0, -1, :]
                m_one = compute_terminal_llama31_stop_mass_from_logits(term_logits)
                for k_s in LLAMA31_STOP_TOKENS:
                    masses[k_s].append(m_one[k_s])
                valid_evaluated += 1
        if valid_evaluated == 0:
            raise RuntimeError("Zero valid un-truncated Llama-3.1 probe items <= 2048 tokens for 128008 stop-mass audit!")
        mean_m = {k_s: (sum(v) / float(valid_evaluated)) for k_s, v in masses.items()}
        mean_m["sum_all_3_stops"] = sum(mean_m.values())
        mean_m["num_evaluated_probe_sequences"] = float(valid_evaluated)
        doc["llama31_terminal_stop_mass"] = mean_m

    write_strict_acceptance_json(Path(kw["out_json"]), doc)


def _internal_p0_eval_worker(req_json_path: Path) -> None:
    """Compiled module worker for single-card P0 Core-6 evaluation (`Astra R3 P2-04`: installs legacy dtype property before merge)."""
    from .contract_audit_eval import _collect_hardware_and_stack_provenance
    from .orchestrator import ExperimentSpec, detect_hardware_profile, run_single_experiment
    from .step3_scale_crossfamily_fleet import _locate_unique_p0_paired_file

    verify_step3_preregistration_binding()
    scrub_process_secret_env()
    ensure_transformers_pretrained_config_dtype_property()
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise RuntimeError("P0 evaluation worker requires VLLM_ENABLE_V1_MULTIPROCESSING=0!")
    kw = json.loads(req_json_path.read_text(encoding="utf-8"))
    sp = ExperimentSpec(**kw["spec"])
    prof = detect_hardware_profile()
    assert_not_dev_shm_path(prof.merged_temp_root, "profile.merged_temp_root")
    run_single_experiment(
        sp,
        dataset_jsonl=kw["dataset_jsonl"],
        probe_jsonl=kw["probe_jsonl"],
        output_root=kw["runs_dir"],
        results_dir=kw["res_p0_dir"],
        profile=prof,
        eval_pending_only=(not bool(kw["is_orig"])),
        skip_blind_freeze_barrier=True,
        hf_sync=False,
    )
    hw_ev = _collect_hardware_and_stack_provenance()
    res_d = Path(kw["res_p0_dir"])
    mp = res_d / f"metrics_{sp.run_id}.json"
    pp = _locate_unique_p0_paired_file(res_d, sp.run_id)
    if not (mp.is_file() and pp is not None):
        raise RuntimeError(f"Missing P0 metrics/paired file after run_single_experiment on {sp.run_id}!")
    write_strict_acceptance_json(
        res_d / f"p0_eval_gpu_provenance_{sp.run_id}.json",
        {
            "run_id": sp.run_id,
            "spec_hash": sp.spec_hash,
            "batch04_eval_schema": kw["eval_schema"],
            "vllm_v1_multiprocessing": "0",
            "source_weights_sha256": kw["expected_source_weights_sha256"],
            "metrics_sha256": hashlib.sha256(mp.read_bytes()).hexdigest(),
            "paired_sha256": hashlib.sha256(pp.read_bytes()).hexdigest(),
            "eval_hardware_and_stack": hw_ev,
        },
    )


def _internal_three_score_audit_worker(req_json_path: Path) -> None:
    """
    Compiled module worker for Three-Score + Heldout-1600 evaluation (`Opus R3 P0-C` & `Astra R3 P0-03 & P1-02`):
    Eliminates fragile inline `python -c` strings, verifies actual `merged_weights_sha256`, records generation
    budgets (`2,048`), and writes `audit_heldout1600_p0_paired_<rid>.json` + `audit_eval_mp0_provenance_<rid>.json`.
    """
    from . import contract_audit_eval as cae

    verify_step3_preregistration_binding()
    scrub_process_secret_env()
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise RuntimeError("Three-Score audit worker requires VLLM_ENABLE_V1_MULTIPROCESSING=0!")
    kw = json.loads(req_json_path.read_text(encoding="utf-8"))
    out_d = assert_not_dev_shm_path(kw["out_dir"], "audit_worker out_dir")
    rid = str(kw["run_id"])
    m_path_str = str(kw["model_path"])
    act_merged_sha = compute_model_dir_weights_sha256(Path(m_path_str))
    if act_merged_sha != str(kw["merged_weights_sha256"]):
        raise RuntimeError(
            f"Merged model SHA-256 drift inside audit worker on {rid}: {act_merged_sha} != {kw['merged_weights_sha256']}"
        )

    hq_b = Path(kw["hq"]).read_bytes()
    ha_b = Path(kw["ha"]).read_bytes()
    hq_sha = hashlib.sha256(hq_b).hexdigest()
    ha_sha = hashlib.sha256(ha_b).hexdigest()
    exp_hids = [str(json.loads(ln)["id"]) for ln in hq_b.decode("utf-8").splitlines() if ln.strip()]

    captured: Dict[str, Any] = {}
    observed_budgets: Dict[str, int] = {}
    orig_gen = cae._vllm_generate_multi_batches
    orig_st = cae.score_termination_intervention_records

    def _wrap_gen(mp_arg: Any, reqs: Any, *ga: Any, **gk: Any) -> Any:
        if isinstance(reqs, (list, tuple)):
            for rq in reqs:
                if isinstance(rq, Mapping) and "tag" in rq and "max_tokens" in rq:
                    observed_budgets[str(rq["tag"])] = int(rq["max_tokens"])
        for btag in ("gsm8k_nostop", "held1600_p0", "held1600_fair"):
            if observed_budgets.get(btag) != 2048:
                raise RuntimeError(f"Batch-04 Three-Score generation budget drift on {rid}: {observed_budgets}")
        return orig_gen(mp_arg, reqs, *ga, **gk)

    def _wrap_st(bench: str, items: Any, gens: Any, *sa: Any, **sk: Any) -> Any:
        s_d, r_l = orig_st(bench, items, gens, *sa, **sk)
        if (
            bench == "math500"
            and "p0" not in captured
            and isinstance(r_l, list)
            and [str(x.get("id")) for x in r_l] == exp_hids
        ):
            captured["p0"] = (s_d, r_l)
        return s_d, r_l

    cae._vllm_generate_multi_batches = _wrap_gen  # type: ignore[assignment]
    cae.score_termination_intervention_records = _wrap_st  # type: ignore[assignment]
    try:
        doc = cae.run_three_score_model_audit(
            m_path_str,
            run_id=rid,
            out_dir=out_d,
            orig_model_path=kw["orig_model_path"],
            probe_jsonl=Path(kw["probe_jsonl"]) if kw.get("probe_jsonl") else None,
            heldout_math_questions_jsonl=Path(kw["hq"]),
            heldout_math_answers_jsonl=Path(kw["ha"]),
            bundle_dir_for_runtime=Path(kw["bundle_dir"]) if kw.get("bundle_dir") else None,
            max_lora_rank=int(kw["max_lora_rank"]),
            include_code_grid=True,
            include_mcq_cyclic=True,
        )
    finally:
        cae._vllm_generate_multi_batches = orig_gen
        cae.score_termination_intervention_records = orig_st  # type: ignore[assignment]

    if "p0" not in captured:
        raise RuntimeError(f"Failed to capture Heldout-1600 plain_4shot_eos_only records on {rid}!")
    p0_s, p0_r = captured["p0"]
    req_b_dict = {k: int(observed_budgets[k]) for k in ("gsm8k_nostop", "held1600_p0", "held1600_fair")}
    p0_pair_p = out_d / f"audit_heldout1600_p0_paired_{rid}.json"
    write_strict_acceptance_json(
        p0_pair_p,
        {
            "run_id": rid,
            "questions_sha256": hq_sha,
            "answers_sha256": ha_sha,
            "gold_map_sha256": str(p0_s.get("gold_map_sha256") or ""),
            "observed_generation_budgets": req_b_dict,
            "ids": [str(r["id"]) for r in p0_r],
            "p0_first_answer_correct": [bool(r["first_answer_correct"]) for r in p0_r],
            "p0_self_terminated_correct": [bool(r["self_terminated_correct"]) for r in p0_r],
            "p0_natural_eos_before_next_question": [bool(r["natural_eos_before_next_question"]) for r in p0_r],
        },
    )
    aud_p = out_d / f"audit_metrics_{rid}.json"
    write_strict_acceptance_json(aud_p, doc)
    gsm_p = out_d / f"audit_gsm8k_paired_{rid}.json"
    held_p = out_d / f"audit_heldout1600_paired_{rid}.json"
    write_strict_acceptance_json(
        out_d / f"audit_eval_mp0_provenance_{rid}.json",
        {
            "run_id": rid,
            "weights_sha256": kw["weights_sha256"],
            "merged_weights_sha256": act_merged_sha,
            "hq_sha256": hq_sha,
            "ha_sha256": ha_sha,
            "observed_generation_budgets": req_b_dict,
            "batch04_eval_schema": kw["eval_schema"],
            "vllm_v1_multiprocessing": "0",
            "metrics_sha256": hashlib.sha256(aud_p.read_bytes()).hexdigest(),
            "gsm8k_paired_sha256": hashlib.sha256(gsm_p.read_bytes()).hexdigest(),
            "heldout1600_paired_sha256": hashlib.sha256(held_p.read_bytes()).hexdigest(),
            "heldout1600_p0_paired_sha256": hashlib.sha256(p0_pair_p.read_bytes()).hexdigest(),
        },
    )


def _probe_offline_slot_gpu_uuid(work_dir: Path, slot: LogicalGpuSlot) -> str:
    out_u = work_dir / "tmp" / f"_b04_slot_uuid_{slot.slot_index}_{os.getpid()}.json"
    out_u.parent.mkdir(parents=True, exist_ok=True)
    env_u = build_whitelisted_offline_worker_env(work_dir=work_dir, slot=slot)
    code_u = (
        "import json, sys; from pathlib import Path; "
        "from neo_modern.contract_audit_eval import _collect_hardware_and_stack_provenance; "
        "Path(sys.argv[1]).write_text(json.dumps(_collect_hardware_and_stack_provenance()))"
    )
    _run_local_offline_subprocess([sys.executable, "-u", "-c", code_u, str(out_u)], env=env_u)
    hw_doc = json.loads(out_u.read_text(encoding="utf-8"))
    out_u.unlink(missing_ok=True)
    return _extract_single_assigned_gpu_uuid_from_hw(hw_doc, f"Batch-04 slot {slot.slot_index} UUID probe")


def _is_valid_cached_bfcl_json(
    out_json: Path,
    *,
    run_id: str,
    slot_gpu_uuid: str,
    bfcl_dataset_sha256: str,
    expected_item_ids: Sequence[str],
    expected_prov: Mapping[str, Any],
    require_llama_stop_mass: bool,
    max_llama_probe_rows: int = 64,
    require_official_bfcl_source: bool = False,
) -> bool:
    """
    Authenticate body fields, exact ordered `expected_item_ids`, `Score C => ended_with_eos`, recomputed
    summary percentages (`0..100`), integer Llama probe count `1..max_llama_probe_rows`, AND provenance (`Astra R4 #1`).
    """
    if not out_json.is_file():
        return False
    try:
        cached = json.loads(out_json.read_text(encoding="utf-8"))
        _assert_json_tree_finite(cached)
        if (
            cached.get("run_id") != run_id
            or cached.get("dataset_sha256") != bfcl_dataset_sha256
            or cached.get("eval_gpu_uuid") != slot_gpu_uuid
            or cached.get("cache_provenance") != dict(expected_prov)
        ):
            return False
        if require_official_bfcl_source and cached.get("benchmark_source") != "official_gorilla_bfcl_simple_jsonl":
            return False
        exp_ids = [str(x) for x in expected_item_ids]
        n_items = int(cached.get("num_items", 0))
        items = cached.get("paired_items")
        if n_items <= 0 or n_items != len(exp_ids) or not isinstance(items, list) or len(items) != n_items:
            return False

        observed_ids: List[str] = []
        c_hits = a_hits = b_hits = eos_hits = 0
        for row in items:
            if not isinstance(row, Mapping):
                return False
            raw_iid = row.get("item_id")
            if not isinstance(raw_iid, str) or not raw_iid:
                return False
            observed_ids.append(raw_iid)
            for req_bool_k in (
                "ended_with_eos",
                "score_c_self_terminated_ast",
                "score_a_first_call_ast",
                "score_b_wrapped_contract_ast",
            ):
                if not isinstance(row.get(req_bool_k), bool):
                    return False
            # Logical implication: Score C (self-terminated raw AST) CANNOT be True when ended_with_eos is False!
            if bool(row["score_c_self_terminated_ast"]) and not bool(row["ended_with_eos"]):
                return False
            eos_hits += int(row["ended_with_eos"])
            c_hits += int(row["score_c_self_terminated_ast"])
            a_hits += int(row["score_a_first_call_ast"])
            b_hits += int(row["score_b_wrapped_contract_ast"])

        if observed_ids != exp_ids:
            return False

        denom = float(n_items)
        for field_k, hits in (
            ("score_c_raw_self_terminated_ast_pct", c_hits),
            ("score_a_first_call_extracted_ast_pct", a_hits),
            ("score_b_contract_wrapped_ast_pct", b_hits),
            ("natural_eos_rate_pct", eos_hits),
        ):
            val = cached.get(field_k)
            if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 100.0):
                return False
            if not math.isclose(float(val), 100.0 * (hits / denom), abs_tol=1e-6):
                return False

        if require_llama_stop_mass:
            lm = cached.get("llama31_terminal_stop_mass")
            if not isinstance(lm, Mapping):
                return False
            raw_n_pr = lm.get("num_evaluated_probe_sequences")
            if (
                isinstance(raw_n_pr, bool)
                or not isinstance(raw_n_pr, (int, float))
                or not float(raw_n_pr).is_integer()
                or not (1 <= int(raw_n_pr) <= int(max_llama_probe_rows))
            ):
                return False
            s_total = 0.0
            for k_stop in LLAMA31_STOP_TOKENS:
                v_stop = lm.get(k_stop)
                if not isinstance(v_stop, (int, float)) or not (0.0 <= float(v_stop) <= 1.0):
                    return False
                s_total += float(v_stop)
            if not (0.0 <= s_total <= 1.0 + 1e-5):
                return False
            if not math.isclose(float(lm.get("sum_all_3_stops", -1.0)), s_total, abs_tol=1e-6):
                return False
        return True
    except Exception:
        return False


def _run_bfcl_and_llama_stop_mass_subprocess(
    *,
    work_dir: Path,
    slot: LogicalGpuSlot,
    slot_gpu_uuid: str,
    model_path: Path,
    base_weights_sha256: str,
    run_id: str,
    out_dir: Path,
    bundle_dir: Optional[Path] = None,
    adapter_weights_sha256: str = "",
    bfcl_jsonl_path: Optional[Path] = None,
    bfcl_dataset_sha256: str = "",
    bfcl_expected_item_ids: Sequence[str] = (),
    llama_probe_jsonl: Optional[Path] = None,
    llama_probe_sha256: str = "",
    max_lora_rank: int = 64,
    require_official_bfcl: bool = True,
) -> Path:
    """Launch `--_internal_bfcl_worker` with full cryptographic cache provenance & isolated PEFT export."""
    out_json = out_dir / f"bfcl_three_score_{run_id}.json"
    expected_prov = {
        "batch04_version": BATCH04_VERSION,
        "run_id": run_id,
        "eval_gpu_uuid": slot_gpu_uuid,
        "base_weights_sha256": base_weights_sha256,
        "adapter_weights_sha256": adapter_weights_sha256,
        "bfcl_dataset_sha256": bfcl_dataset_sha256,
        "llama_probe_sha256": llama_probe_sha256,
    }
    has_llama_probe = bool(llama_probe_jsonl and llama_probe_jsonl.is_file())
    max_pr_rows = 64
    if has_llama_probe and llama_probe_jsonl is not None:
        total_pr_lines = sum(1 for ln in llama_probe_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
        max_pr_rows = min(64, total_pr_lines)
    if _is_valid_cached_bfcl_json(
        out_json,
        run_id=run_id,
        slot_gpu_uuid=slot_gpu_uuid,
        bfcl_dataset_sha256=bfcl_dataset_sha256,
        expected_item_ids=bfcl_expected_item_ids,
        expected_prov=expected_prov,
        require_llama_stop_mass=has_llama_probe,
        max_llama_probe_rows=max_pr_rows,
        require_official_bfcl_source=require_official_bfcl,
    ):
        return out_json
    out_json.unlink(missing_ok=True)

    peft_tmp: Optional[Path] = None
    req_json = work_dir / "tmp" / f"_bfcl_req_{run_id}_slot{slot.slot_index}_{os.getpid()}.json"
    req_json.parent.mkdir(parents=True, exist_ok=True)
    try:
        if bundle_dir is not None:
            peft_tmp = assert_not_dev_shm_path(work_dir / "tmp" / f"_peft_bfcl_{run_id}_{os.getpid()}", "peft_tmp")
            shutil.rmtree(peft_tmp, ignore_errors=True)
            export_peft_adapter_dir_from_bundle(bundle_dir, peft_tmp)

        req_payload = {
            "model_path": str(model_path),
            "run_id": run_id,
            "out_json": str(out_json),
            "peft_dir": str(peft_tmp) if peft_tmp is not None else None,
            "bfcl_jsonl": str(bfcl_jsonl_path) if (bfcl_jsonl_path and bfcl_jsonl_path.is_file()) else None,
            "require_official_bfcl": bool(require_official_bfcl),
            "expected_bfcl_sha256": str(bfcl_dataset_sha256) if require_official_bfcl else "",
            "llama_probe_jsonl": str(llama_probe_jsonl) if has_llama_probe else None,
            "max_lora_rank": int(max_lora_rank),
            "expected_cache_provenance": expected_prov,
        }
        req_json.write_text(json.dumps(req_payload, indent=2), encoding="utf-8")
        env_b = build_whitelisted_offline_worker_env(
            work_dir=work_dir,
            slot=slot,
            vllm_v1_multiprocessing="0",
            orch_vllm_util="0.55",
        )
        _run_local_offline_subprocess(
            [
                sys.executable,
                "-u",
                "-m",
                "neo_modern.batch04_8xh200_lane_runner",
                "--_internal_bfcl_worker",
                str(req_json),
            ],
            env=env_b,
            log_path=work_dir / "logs" / f"bfcl_{run_id}_slot{slot.slot_index}.log",
        )
    finally:
        req_json.unlink(missing_ok=True)
        if peft_tmp is not None:
            shutil.rmtree(peft_tmp, ignore_errors=True)
    if not _is_valid_cached_bfcl_json(
        out_json,
        run_id=run_id,
        slot_gpu_uuid=slot_gpu_uuid,
        bfcl_dataset_sha256=bfcl_dataset_sha256,
        expected_item_ids=bfcl_expected_item_ids,
        expected_prov=expected_prov,
        require_llama_stop_mass=has_llama_probe,
        max_llama_probe_rows=max_pr_rows,
        require_official_bfcl_source=require_official_bfcl,
    ):
        raise RuntimeError(f"Post-eval BFCL output verification failed on {run_id}!")
    return out_json


def run_batch04_pillar_lane(
    *,
    pillar: Step3PillarConfig,
    work_dir: Path,
    prestage_assets_dir: Path,
    output_root: Path,
    slots: Sequence[LogicalGpuSlot],
    is_smoke: bool = False,
    allow_skip_missing_gated_llama: bool = False,
    allow_single_gpu_lane: bool = False,
    verify_offline_datasets_preflight: bool = True,
    include_method_extension: bool = True,
) -> Dict[str, Any]:
    """
    Execute one 2-GPU pillar lane strictly `--local_only`:
      - Requires `len(slots) == 2` by default (`Astra R2 #15`: rejects accidental 1-GPU or un-sliced 8-GPU lane binding)
        and verifies distinct physical GPU UUIDs (`canon_uuid != bfcl_uuid`) BEFORE training starts!
      - Enforces `Addendum 4C §2 Gate G4` (`Wave-5 §2`) non-negotiable integrity gates:
        1. `vllm_v1_multiprocessing="0"` on all evaluation subprocesses.
        2. Formal (non-smoke) lanes strictly forbid `allow_skip_missing_gated_llama` (`P3_LLAMA31_8B` mandatory!).
        3. Formal (non-smoke) lanes strictly require pre-staged official `bfcl_simple.jsonl` (zero synthetic fallback!).
    """
    verify_step3_preregistration_binding()
    scrub_process_secret_env()
    if allow_skip_missing_gated_llama and not is_smoke:
        raise ValueError(
            "`allow_skip_missing_gated_llama=True` is strictly prohibited outside `is_smoke=True` (`Addendum 4C §2 Gate G4`); "
            "formal Batch-04 production runs MUST pre-stage complete P3_LLAMA31_8B weights!"
        )
    if allow_single_gpu_lane and not is_smoke:
        raise ValueError(
            "`--allow_single_gpu_lane` is restricted strictly to `is_smoke=True` (`llmneo_smoke_step3`); "
            "formal Batch-04 production lanes MUST run on 2 distinct physical GPU slots (`Astra R3 #6`)!"
        )
    if len(slots) != 2 and not (allow_single_gpu_lane and is_smoke and len(slots) == 1):
        raise ValueError(
            f"Batch-04 2-GPU lane for {pillar.pillar_id} requires exactly 2 GPU slots in outer CUDA_VISIBLE_DEVICES "
            f"(got {len(slots)} slots; `--allow_single_gpu_lane` is permitted only in smoke mode) (`Astra R2 #15, R3 #6`)!"
        )

    base_w_dir = assert_not_dev_shm_path(work_dir, "--work_dir")
    pre_dir = assert_not_dev_shm_path(prestage_assets_dir, "--prestage_assets_dir")
    base_out_root = assert_not_dev_shm_path(output_root, "--output_root")

    w_dir = (base_w_dir / "smoke_isolated") if is_smoke else base_w_dir
    out_root = (base_out_root / "smoke_isolated") if is_smoke else base_out_root
    lane_out = out_root / pillar.pillar_id
    lane_out.mkdir(parents=True, exist_ok=True)
    # Invalidate any stale lane acceptance summary before starting (`Astra P0-04`)
    (lane_out / "acceptance_summary.json").unlink(missing_ok=True)

    models_root = pre_dir / "models"
    corp_dir = pre_dir / "corpora"
    bfcl_jsonl = corp_dir / "bfcl_simple.jsonl"

    all_present, missing_reasons, verified_eos, model_shas, verified_corp_shas = check_prestaged_pillar_models_and_corpora(
        pillar, models_root, corp_dir, load_tokenizers=False, require_official_bfcl=(not is_smoke)
    )
    if not all_present:
        if pillar.pillar_id == "P3_LLAMA31_8B" and allow_skip_missing_gated_llama and is_smoke:
            skip_status = (
                "SMOKE_SINGLE_GPU_DEBUG_ONLY"
                if (is_smoke and (allow_single_gpu_lane or len(slots) == 1))
                else "SKIPPED_NO_GATED_TOKEN"
            )
            skip_doc = {
                "batch04_version": BATCH04_VERSION,
                "status": skip_status,
                "skip_reason": "SKIPPED_NO_GATED_TOKEN",
                "pillar_id": pillar.pillar_id,
                "missing_assets": missing_reasons,
                "ungated_mirror_candidates": UNGATED_LLAMA31_MIRROR_FALLBACKS,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            write_strict_acceptance_json(lane_out / "SKIPPED_NO_GATED_TOKEN.json", skip_doc)
            write_strict_acceptance_json(lane_out / "acceptance_summary.json", skip_doc)
            return skip_doc
        raise FileNotFoundError(
            f"Missing or incomplete pre-staged assets for {pillar.pillar_id} under {pre_dir}: {missing_reasons}"
        )

    _, _, verified_eos, model_shas, verified_corp_shas = check_prestaged_pillar_models_and_corpora(
        pillar, models_root, corp_dir, load_tokenizers=True, require_official_bfcl=(not is_smoke)
    )
    bind_and_verify_prestaged_hf_cache(
        w_dir, pre_dir, slot=slots[0], verify_offline_datasets=verify_offline_datasets_preflight
    )

    # Pre-flight probe GPU UUIDs BEFORE training so identical-UUID misconfiguration fails immediately (`Astra R2 #15`)
    probed_slot_uuids = [_probe_offline_slot_gpu_uuid(w_dir, sl) for sl in slots]
    if len(slots) >= 2 and len(set(probed_slot_uuids)) != len(slots):
        raise RuntimeError(f"Lane slots mapped to duplicate physical GPU UUIDs before training: {probed_slot_uuids}!")

    target_steps = 4 if is_smoke else 625
    all_specs = build_batch04_extended_step3_specs(
        local_models_root=models_root,
        max_steps=target_steps,
        include_method_extension=include_method_extension,
    )
    pillar_specs = [sp for sp in all_specs if sp.batch_group == pillar.pillar_id]
    if is_smoke:
        kd_smoke = [sp for sp in pillar_specs if "armKchat_r8" in sp.run_id][:1]
        hcd_smoke = [sp for sp in pillar_specs if is_hcd_batch04_spec(sp)][:1]
        if len(slots) >= 2 and hcd_smoke:
            selected_smoke = kd_smoke + hcd_smoke
        else:
            selected_smoke = hcd_smoke if hcd_smoke else (kd_smoke if kd_smoke else pillar_specs[:1])
        pillar_specs = selected_smoke
        for sp in pillar_specs:
            sp.eval_limit = 16
            sp.spec_hash = compute_spec_hash(sp)

    specs_by_id = {sp.run_id: sp for sp in pillar_specs}
    lane_plan = plan_2gpu_lane_for_pillar(pillar, pillar_specs, slots)

    runs_dir = w_dir / "runs_step3"
    res_dir = w_dir / "results_step3"
    res_p0_dir = w_dir / "results_step3_p0"
    res_bfcl_dir = w_dir / "results_step3_bfcl"
    for d in (runs_dir, res_dir, res_p0_dir, res_bfcl_dir):
        d.mkdir(parents=True, exist_ok=True)

    hq_p = corp_dir / "math_heldout_1600_questions.jsonl"
    ha_p = corp_dir / "math_heldout_1600_answers.jsonl"
    exp_hq_sha = verified_corp_shas[hq_p.name]
    exp_ha_sha = verified_corp_shas[ha_p.name]
    expected_held_ids = [
        str(json.loads(ln)["id"]) for ln in hq_p.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    exp_hgold_sha = compute_heldout1600_normalized_gold_map_sha256(
        [json.loads(ln) for ln in ha_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    )
    exp_pillar_union_stops = resolve_union_stop_ids(
        verified_eos[pillar.student_local_alias],
        verified_eos[pillar.teacher_local_alias],
    )
    exp_eff_bsz = int(pillar.per_device_batch_size) * int(pillar.grad_accum_steps)
    stu_base_p = models_root / pillar.student_local_alias
    tea_p = models_root / pillar.teacher_local_alias
    pr_p = corp_dir / f"{pillar.probe_tag}.jsonl"
    orig_w_sha = model_shas[pillar.student_local_alias]
    tea_w_sha = model_shas[pillar.teacher_local_alias]
    stu_tok_sha_pillar = compute_tokenizer_files_sha256(stu_base_p)
    tea_tok_sha_pillar = compute_tokenizer_files_sha256(tea_p)

    def _verify_batch04_hcd_bundle(rdir: Path, sp: ExperimentSpec, act_fw: str, exp_ds_sha: str, exp_pr_sha: str) -> bool:
        req_steps = int(sp.max_steps or target_steps)
        min_samples = (req_steps * exp_eff_bsz) if (not is_smoke) else 1
        return verify_hcd_arm_config_file(
            rdir / "hcd_arm_config.json",
            expected_run_id=sp.run_id,
            expected_spec_hash=sp.spec_hash,
            expected_weights_sha256=act_fw,
            expected_arm_mode="hcd",
            expected_content_objective="skl",
            expected_stop_mode="keep",
            expected_mu_stop=1.0,
            expected_kl_orig_coef=0.5,
            expected_kd_ratio=float(sp.kd_ratio),
            expected_prefix_align=bool(sp.teacher_chat_prefix_align),
            expected_union_stop_ids=exp_pillar_union_stops,
            expected_max_steps=req_steps,
            expected_per_device_batch_size=int(pillar.per_device_batch_size),
            expected_grad_accum_steps=int(pillar.grad_accum_steps),
            expected_effective_batch_size=exp_eff_bsz,
            expected_min_samples_consumed=min_samples,
            expected_lora_rank=int(sp.lora_rank or 8),
            expected_learning_rate=float(sp.learning_rate),
            expected_seed=int(sp.seed),
            expected_student_weights_sha256=orig_w_sha,
            expected_teacher_weights_sha256=tea_w_sha,
            expected_student_tokenizer_sha256=stu_tok_sha_pillar,
            expected_teacher_tokenizer_sha256=tea_tok_sha_pillar,
            expected_dataset_sha256=exp_ds_sha,
            expected_probe_sha256=exp_pr_sha,
        )

    def _verify_batch04_bundle_merge_meta(rdir: Path, sp: ExperimentSpec) -> bool:
        return verify_bundle_adapter_meta_for_merge(
            rdir,
            expected_run_id=sp.run_id,
            expected_student_model=str(stu_base_p),
            expected_lora_rank=int(sp.lora_rank or 8),
            expected_base_student_weights_sha256=orig_w_sha,
            expected_spec_hash=sp.spec_hash,
            expected_parameterization=str(sp.parameterization or "lora"),
            expected_scaling_rule=str(sp.scaling_rule or "alpha_2r"),
            expected_ref_rank=int(sp.ref_rank),
            expected_ref_scaling=float(sp.ref_scaling),
            expected_init_lora_weights=sp.init_lora_weights,
            expected_target_modules=sp.target_modules,
            require_train_done=True,
        )

    def _train_worker(slot: LogicalGpuSlot) -> List[str]:
        s_idx = slot.slot_index
        done: List[str] = []
        for rid in lane_plan["train_queues"][s_idx]:
            sp = specs_by_id[rid]
            rdir = runs_dir / rid
            ds_p = corp_dir / f"{sp.dataset_tag}.jsonl"
            pr_p = corp_dir / f"{sp.probe_tag}.jsonl"
            exp_ds_sha = verified_corp_shas[ds_p.name]
            exp_pr_sha = verified_corp_shas[pr_p.name]

            td_p = rdir / "TRAIN_DONE.json"
            w_p = rdir / "adapter_weights.safetensors"
            b_dig_p = rdir / "step3_bundle_digests.json"
            if td_p.is_file() and w_p.is_file():
                td_doc = json.loads(td_p.read_text(encoding="utf-8"))
                act_fw = compute_model_dir_weights_sha256(w_p)
                hcd_cfg_ok = (not is_hcd_batch04_spec(sp)) or _verify_batch04_hcd_bundle(rdir, sp, act_fw, exp_ds_sha, exp_pr_sha)
                if (
                    hcd_cfg_ok
                    and _verify_batch04_bundle_merge_meta(rdir, sp)
                    and int(td_doc.get("completed_steps", 0)) == int(sp.max_steps or target_steps)
                    and _extract_train_done_spec_hash(td_doc) == sp.spec_hash
                    and td_doc.get("dataset_sha256") == exp_ds_sha
                    and td_doc.get("probe_sha256") == exp_pr_sha
                    and act_fw == str(td_doc.get("weights_sha256") or "")
                ):
                    done.append(rid)
                    continue

            env_tr = build_whitelisted_offline_worker_env(
                work_dir=w_dir,
                slot=slot,
                vllm_v1_multiprocessing="0",
                extra_env={
                    "NEO_EXPECTED_DATASET_SHA256": exp_ds_sha,
                    "NEO_EXPECTED_PROBE_SHA256": exp_pr_sha,
                },
            )
            cmd_tr = _build_batch04_train_cli_for_spec(
                sp, pillar=pillar, dataset_jsonl=ds_p, probe_jsonl=pr_p, run_out_dir=rdir
            )
            _run_local_offline_subprocess(
                cmd_tr,
                env=env_tr,
                log_path=w_dir / "logs" / f"train_{rid}_slot{s_idx}.log",
            )
            w_sha = compute_model_dir_weights_sha256(w_p)
            td_doc = json.loads(td_p.read_text(encoding="utf-8"))
            if _assert_64hex(td_doc.get("weights_sha256"), f"TRAIN_DONE[{rid}].weights_sha256") != w_sha:
                raise RuntimeError(f"Post-train weights_sha256 mismatch on {rid}!")
            if is_hcd_batch04_spec(sp) and not _verify_batch04_hcd_bundle(rdir, sp, w_sha, exp_ds_sha, exp_pr_sha):
                raise RuntimeError(f"Post-train HCD arm config/geometry verification failed on {rid} (`Astra R2 P0-02`)!")
            if not _verify_batch04_bundle_merge_meta(rdir, sp):
                raise RuntimeError(f"Post-train bundle `adapter_meta.json` merge configuration verification failed on {rid} (`Astra R6 P1-02`)!")
            (rdir / "resume_state.pt").unlink(missing_ok=True)
            write_strict_acceptance_json(
                b_dig_p,
                {
                    "run_id": rid,
                    "spec_hash": sp.spec_hash,
                    "dataset_sha256": exp_ds_sha,
                    "probe_sha256": exp_pr_sha,
                    "adapter_file_weights_sha256": w_sha,
                    "bundle_dir_weights_sha256": compute_model_dir_weights_sha256(rdir),
                },
            )
            done.append(rid)
        return done

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as pool:
        futs = [pool.submit(_train_worker, sl) for sl in slots]
        trained_ids = [rid for f in futs for rid in f.result()]

    canon_idx = lane_plan["canonical_p0_and_threescore_eval_slot"]
    side_idx = lane_plan["agentic_bfcl_and_stop_mass_eval_slot"]
    canon_slot = slots[canon_idx]
    side_slot = slots[side_idx]

    orig_p0_spec = build_step3_orig_p0_spec(pillar, local_models_root=models_root)
    if is_smoke:
        orig_p0_spec.eval_limit = 16
        orig_p0_spec.spec_hash = compute_spec_hash(orig_p0_spec)

    ensure_transformers_pretrained_config_dtype_property()
    bfcl_items_loaded, bfcl_ds_sha, _ = load_bfcl_slice(
        bfcl_jsonl if bfcl_jsonl.is_file() else None,
        require_official_file=(not is_smoke),
        expected_official_sha256=verified_corp_shas.get("bfcl_simple.jsonl", "") if (not is_smoke) else "",
        enforce_pinned_canonical_sha256=(not is_smoke),
    )
    bfcl_item_ids = [it.item_id for it in bfcl_items_loaded]

    def _run_canonical_evals_on_slot0() -> str:
        u0 = probed_slot_uuids[canon_idx]

        def _has_mp0_p0_prov(prov_p: Path, rid: str, exp_sw_sha: str) -> bool:
            mp = res_p0_dir / f"metrics_{rid}.json"
            if not (prov_p.is_file() and mp.is_file()):
                return False
            try:
                pdoc = json.loads(prov_p.read_text(encoding="utf-8"))
                return (
                    pdoc.get("run_id") == rid
                    and pdoc.get("vllm_v1_multiprocessing") == "0"
                    and pdoc.get("batch04_eval_schema") == BATCH04_EVAL_SCHEMA_MP0
                    and pdoc.get("source_weights_sha256") == exp_sw_sha
                    and pdoc.get("metrics_sha256") == hashlib.sha256(mp.read_bytes()).hexdigest()
                )
            except Exception:
                return False

        def _has_mp0_audit_prov(
            prov_p: Path,
            rid: str,
            exp_w_sha: str,
            *,
            exp_merged_sha: Optional[str] = None,
            exp_probe_sha: Optional[str] = None,
        ) -> bool:
            from .colab_demos_and_dual_vllm import verify_audit_eval_with_p0_paired

            return verify_audit_eval_with_p0_paired(
                res_dir,
                run_id=rid,
                prov_path=prov_p,
                expected_hq_sha=exp_hq_sha,
                expected_ha_sha=exp_ha_sha,
                expected_held_ids=expected_held_ids,
                expected_audit_weights_sha256=exp_w_sha,
                expected_merged_weights_sha256=exp_merged_sha,
                expected_probe_sha256=exp_probe_sha,
                expected_eval_schema=BATCH04_EVAL_SCHEMA_MP0,
            )

        def _p0_one(sp_obj: ExperimentSpec, exp_sw_sha: str, ds_p: Optional[Path], pr_in: Optional[Path], is_orig: bool) -> None:
            p0_prov_p = res_p0_dir / f"p0_eval_gpu_provenance_{sp_obj.run_id}.json"
            if _has_mp0_p0_prov(p0_prov_p, sp_obj.run_id, exp_sw_sha) and _is_valid_cached_p0_eval(
                res_p0_dir, sp_obj, expected_source_weights_sha256=exp_sw_sha, expected_eval_gpu_uuid=u0
            ):
                return
            _purge_stale_p0_eval_state(runs_dir, res_p0_dir, sp_obj.run_id)
            p0_prov_p.unlink(missing_ok=True)
            env_p0 = build_whitelisted_offline_worker_env(
                work_dir=w_dir,
                slot=canon_slot,
                vllm_v1_multiprocessing="0",
                orch_vllm_util="0.55",
                extra_env={"NEO_ALLOW_80G_ALL_STAGE2": "1", "NEO_ALLOW_94G_FOR_130G_SPECS": "1"},
            )
            req_p0 = w_dir / "tmp" / f"_p0_req_{sp_obj.run_id}_{os.getpid()}.json"
            req_p0.parent.mkdir(parents=True, exist_ok=True)
            req_p0.write_text(
                json.dumps(
                    {
                        "spec": asdict(sp_obj),
                        "runs_dir": str(runs_dir),
                        "res_p0_dir": str(res_p0_dir),
                        "dataset_jsonl": str(ds_p) if ds_p else "",
                        "probe_jsonl": str(pr_in) if pr_in else None,
                        "is_orig": bool(is_orig),
                        "expected_source_weights_sha256": exp_sw_sha,
                        "eval_schema": BATCH04_EVAL_SCHEMA_MP0,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            try:
                _run_local_offline_subprocess(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "neo_modern.batch04_8xh200_lane_runner",
                        "--_internal_p0_worker",
                        str(req_p0),
                    ],
                    env=env_p0,
                    log_path=w_dir / "logs" / f"eval_p0_{sp_obj.run_id}_slot{canon_slot.slot_index}.log",
                )
            finally:
                req_p0.unlink(missing_ok=True)
            if not (_has_mp0_p0_prov(p0_prov_p, sp_obj.run_id, exp_sw_sha) and _is_valid_cached_p0_eval(
                res_p0_dir, sp_obj, expected_source_weights_sha256=exp_sw_sha, expected_eval_gpu_uuid=u0
            )):
                raise RuntimeError(f"Post-eval P0 artifact/provenance validation failed for {sp_obj.run_id}!")

        def _audit_one(
            m_path: Optional[Path],
            rid: str,
            exp_w_sha: str,
            orig_in: Optional[Path],
            pr_in: Optional[Path],
            b_dir_for_runtime: Optional[Path] = None,
            max_r: int = 64,
        ) -> None:
            if is_smoke:
                assert m_path is not None
                env_sm = build_whitelisted_offline_worker_env(work_dir=w_dir, slot=canon_slot)
                out_sm = res_dir / f"audit_metrics_{rid}.json"
                code_sm = (
                    "import json, sys; from pathlib import Path; "
                    "from neo_modern.contract_audit_eval import _collect_hardware_and_stack_provenance, verify_sidecar_code_sandbox_preflight; "
                    "from neo_modern.batch04_8xh200_lane_runner import write_strict_acceptance_json; "
                    "verify_sidecar_code_sandbox_preflight(); "
                    "rid, wsha, outp = sys.argv[1], sys.argv[2], Path(sys.argv[3]); "
                    "write_strict_acceptance_json(outp, {'run_id': rid, 'smoke_mode': True, "
                    "'weights_sha256': wsha, 'hardware_and_stack': _collect_hardware_and_stack_provenance()})"
                )
                _run_local_offline_subprocess([sys.executable, "-u", "-c", code_sm, rid, exp_w_sha, str(out_sm)], env=env_sm)
                return

            exp_pr_sha_opt = verified_corp_shas[pr_in.name] if pr_in is not None else None
            aud_prov_p = res_dir / f"audit_eval_mp0_provenance_{rid}.json"

            # Resolve exact `expected_merged_sha` even when `m_path is None` via authenticated `step3_bundle_digests.json`
            # bound to `adapter_file_weights_sha256`, `bundle_dir_weights_sha256`, `base_student_weights_sha256`, AND
            # `adapter_meta_sha256` + validated `adapter_meta.json` merge config (`Astra R4 P1-02` & `R5 P1-02` fix!)
            pre_merged_sha: Optional[str] = None
            if b_dir_for_runtime is not None:
                sp_rt = specs_by_id.get(rid)
                if sp_rt is None or not _verify_batch04_bundle_merge_meta(b_dir_for_runtime, sp_rt):
                    raise RuntimeError(
                        f"Bundle {b_dir_for_runtime} failed pre-merge/cache `adapter_meta.json` configuration authentication for {rid} (`Astra R6 P1-02`)!"
                    )
            if m_path is not None:
                pre_merged_sha = compute_model_dir_weights_sha256(m_path)
            elif b_dir_for_runtime is not None:
                bdig_p = b_dir_for_runtime / "step3_bundle_digests.json"
                am_p_rt = b_dir_for_runtime / "adapter_meta.json"
                if bdig_p.is_file() and am_p_rt.is_file():
                    try:
                        am_sha_now = hashlib.sha256(am_p_rt.read_bytes()).hexdigest()
                        bdig = json.loads(bdig_p.read_text(encoding="utf-8"))
                        act_fw_now = compute_model_dir_weights_sha256(b_dir_for_runtime / "adapter_weights.safetensors")
                        if (
                            isinstance(bdig, Mapping)
                            and bdig.get("run_id") == rid
                            and bdig.get("adapter_meta_sha256") == am_sha_now
                            and bdig.get("adapter_file_weights_sha256") == act_fw_now
                            and bdig.get("bundle_dir_weights_sha256") == exp_w_sha
                            and bdig.get("base_student_weights_sha256") == orig_w_sha
                        ):
                            cand_m = str(bdig.get("merged_bf16_lam1_weights_sha256") or "")
                            if len(cand_m) == 64 and all(c in "0123456789abcdef" for c in cand_m):
                                pre_merged_sha = cand_m
                    except Exception:
                        pre_merged_sha = None

            if (
                pre_merged_sha is not None
                and _has_mp0_audit_prov(
                    aud_prov_p,
                    rid,
                    exp_w_sha,
                    exp_merged_sha=pre_merged_sha,
                    exp_probe_sha=exp_pr_sha_opt,
                )
                and _is_valid_cached_audit_eval(
                    res_dir, rid, expected_q_sha=exp_hq_sha, expected_a_sha=exp_ha_sha,
                    expected_gold_sha=exp_hgold_sha, expected_weights_sha256=exp_w_sha, expected_eval_gpu_uuid=u0,
                )
            ):
                return

            merged_tmp_local: Optional[Path] = None
            try:
                if m_path is None:
                    assert b_dir_for_runtime is not None
                    merged_tmp_local = assert_not_dev_shm_path(w_dir / "tmp" / f"_merged_{rid}", "merged_tmp")
                    shutil.rmtree(merged_tmp_local, ignore_errors=True)
                    exp_list = merge_saved_bundle_to_export_dir(b_dir_for_runtime, merged_tmp_local, wise_ft_lambdas="1.0", bf16=True)
                    eff_m_path = Path(exp_list[0][1])
                else:
                    eff_m_path = m_path
                eff_merged_sha = compute_model_dir_weights_sha256(eff_m_path)
                if b_dir_for_runtime is not None:
                    bdig_p = b_dir_for_runtime / "step3_bundle_digests.json"
                    bdig_upd: Dict[str, Any] = {"run_id": rid}
                    if bdig_p.is_file():
                        try:
                            parsed_old = json.loads(bdig_p.read_text(encoding="utf-8"))
                            if isinstance(parsed_old, dict):
                                bdig_upd = parsed_old
                        except Exception:
                            bdig_upd = {"run_id": rid}
                    bdig_upd["run_id"] = rid
                    bdig_upd["adapter_meta_sha256"] = hashlib.sha256((b_dir_for_runtime / "adapter_meta.json").read_bytes()).hexdigest()
                    bdig_upd["adapter_file_weights_sha256"] = compute_model_dir_weights_sha256(b_dir_for_runtime / "adapter_weights.safetensors")
                    bdig_upd["bundle_dir_weights_sha256"] = exp_w_sha
                    bdig_upd["base_student_weights_sha256"] = orig_w_sha
                    bdig_upd["merged_bf16_lam1_weights_sha256"] = eff_merged_sha
                    write_strict_acceptance_json(bdig_p, bdig_upd)

                for stale_a in res_dir.glob(f"audit_*_{rid}.json"):
                    if stale_a.is_file():
                        stale_a.unlink(missing_ok=True)
                aud_prov_p.unlink(missing_ok=True)
                env_a = build_whitelisted_offline_worker_env(work_dir=w_dir, slot=canon_slot, vllm_v1_multiprocessing="0")
                req_aud = w_dir / "tmp" / f"_audit_req_{rid}_{os.getpid()}.json"
                req_aud.parent.mkdir(parents=True, exist_ok=True)
                req_aud.write_text(
                    json.dumps(
                        {
                            "model_path": str(eff_m_path),
                            "run_id": rid,
                            "out_dir": str(res_dir),
                            "orig_model_path": str(orig_in) if orig_in else None,
                            "probe_jsonl": str(pr_in) if pr_in else None,
                            "hq": str(hq_p),
                            "ha": str(ha_p),
                            "bundle_dir": str(b_dir_for_runtime) if b_dir_for_runtime else None,
                            "max_lora_rank": int(max_r),
                            "eval_schema": BATCH04_EVAL_SCHEMA_MP0,
                            "weights_sha256": exp_w_sha,
                            "merged_weights_sha256": eff_merged_sha,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                try:
                    _run_local_offline_subprocess(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "neo_modern.batch04_8xh200_lane_runner",
                            "--_internal_audit_worker",
                            str(req_aud),
                        ],
                        env=env_a,
                        log_path=w_dir / "logs" / f"eval_audit_{rid}_slot{canon_slot.slot_index}.log",
                    )
                finally:
                    req_aud.unlink(missing_ok=True)

                if not (
                    _has_mp0_audit_prov(
                        aud_prov_p,
                        rid,
                        exp_w_sha,
                        exp_merged_sha=eff_merged_sha,
                        exp_probe_sha=exp_pr_sha_opt,
                    )
                    and _is_valid_cached_audit_eval(
                        res_dir, rid, expected_q_sha=exp_hq_sha, expected_a_sha=exp_ha_sha,
                        expected_gold_sha=exp_hgold_sha, expected_weights_sha256=exp_w_sha, expected_eval_gpu_uuid=u0,
                    )
                ):
                    raise RuntimeError(f"Post-eval Three-Score/Heldout-1600 validation failed for {rid}!")
            finally:
                if merged_tmp_local is not None:
                    shutil.rmtree(merged_tmp_local, ignore_errors=True)

        _p0_one(orig_p0_spec, orig_w_sha, None, None, True)
        _audit_one(stu_base_p, pillar.orig_run_id, orig_w_sha, stu_base_p, pr_p)
        if not is_smoke:
            _audit_one(tea_p, pillar.teacher_audit_run_id, tea_w_sha, None, None)

        for sp in pillar_specs:
            b_dir = runs_dir / sp.run_id
            fw_sha = compute_model_dir_weights_sha256(b_dir / "adapter_weights.safetensors")
            dw_sha = compute_model_dir_weights_sha256(b_dir)
            if not _verify_batch04_bundle_merge_meta(b_dir, sp):
                raise RuntimeError(f"Bundle {b_dir} failed pre-eval `adapter_meta.json` merge configuration check on {sp.run_id} (`Astra R6 P1-02`)!")
            _p0_one(sp, fw_sha, corp_dir / f"{sp.dataset_tag}.jsonl", pr_p, False)
            if is_smoke:
                merged_tmp = assert_not_dev_shm_path(w_dir / "tmp" / f"_merged_{sp.run_id}", "merged_tmp")
                shutil.rmtree(merged_tmp, ignore_errors=True)
                exp_list = merge_saved_bundle_to_export_dir(b_dir, merged_tmp, wise_ft_lambdas="1.0", bf16=True)
                m_dir = Path(exp_list[0][1])
                try:
                    _audit_one(
                        m_dir,
                        sp.run_id,
                        dw_sha,
                        stu_base_p,
                        pr_p,
                        b_dir_for_runtime=b_dir,
                        max_r=max(int(sp.lora_rank or 8), 8),
                    )
                finally:
                    shutil.rmtree(merged_tmp, ignore_errors=True)
            else:
                _audit_one(
                    None,
                    sp.run_id,
                    dw_sha,
                    stu_base_p,
                    pr_p,
                    b_dir_for_runtime=b_dir,
                    max_r=max(int(sp.lora_rank or 8), 8),
                )
        return u0

    def _run_bfcl_sidecars_on_side_slot() -> Tuple[str, Dict[str, Any]]:
        u1 = probed_slot_uuids[side_idx]
        is_llama = pillar.pillar_id == "P3_LLAMA31_8B"
        llama_pr = pr_p if is_llama else None
        llama_pr_sha = verified_corp_shas[pr_p.name] if is_llama else ""
        bfcl_summaries: Dict[str, Any] = {}

        cohort_entries: List[Tuple[str, Path, str, Optional[Path], str, int]] = [
            (pillar.orig_run_id, stu_base_p, orig_w_sha, None, "", 8),
        ]
        if not is_smoke:
            cohort_entries.append((pillar.teacher_audit_run_id, tea_p, tea_w_sha, None, "", 8))
        for sp in pillar_specs:
            b_d = runs_dir / sp.run_id
            fw_s = compute_model_dir_weights_sha256(b_d / "adapter_weights.safetensors")
            cohort_entries.append((sp.run_id, stu_base_p, orig_w_sha, b_d, fw_s, max(int(sp.lora_rank or 8), 8)))

        for rid_m, m_path, base_sha, b_dir, ad_sha, max_r in cohort_entries:
            out_b = _run_bfcl_and_llama_stop_mass_subprocess(
                work_dir=w_dir,
                slot=side_slot,
                slot_gpu_uuid=u1,
                model_path=m_path,
                base_weights_sha256=base_sha,
                run_id=rid_m,
                out_dir=res_bfcl_dir,
                bundle_dir=b_dir,
                adapter_weights_sha256=ad_sha,
                bfcl_jsonl_path=bfcl_jsonl if bfcl_jsonl.is_file() else None,
                bfcl_dataset_sha256=bfcl_ds_sha,
                bfcl_expected_item_ids=bfcl_item_ids,
                llama_probe_jsonl=llama_pr,
                llama_probe_sha256=llama_pr_sha,
                max_lora_rank=max_r,
                require_official_bfcl=(not is_smoke),
            )
            b_doc = export_verified_json_copy(out_b, lane_out / out_b.name)
            if str(b_doc.get("eval_gpu_uuid") or "") != u1:
                raise RuntimeError(f"BFCL single-card parity mismatch on {rid_m}: {b_doc.get('eval_gpu_uuid')} != {u1}")
            bfcl_summaries[rid_m] = {
                "benchmark_source": b_doc.get("benchmark_source"),
                "score_c_self_term_pct": b_doc["score_c_raw_self_terminated_ast_pct"],
                "score_a_first_call_pct": b_doc["score_a_first_call_extracted_ast_pct"],
                "score_b_wrapped_pct": b_doc["score_b_contract_wrapped_ast_pct"],
                "natural_eos_pct": b_doc["natural_eos_rate_pct"],
                "llama31_terminal_stop_mass": b_doc.get("llama31_terminal_stop_mass"),
            }
        return u1, bfcl_summaries

    if canon_slot.slot_index != side_slot.slot_index:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ev_pool:
            fut_c = ev_pool.submit(_run_canonical_evals_on_slot0)
            fut_b = ev_pool.submit(_run_bfcl_sidecars_on_side_slot)
            canon_uuid = fut_c.result()
            bfcl_uuid, bfcl_map = fut_b.result()
    else:
        canon_uuid = _run_canonical_evals_on_slot0()
        bfcl_uuid, bfcl_map = _run_bfcl_sidecars_on_side_slot()

    expected_audit_ids = [pillar.orig_run_id] + ([] if is_smoke else [pillar.teacher_audit_run_id]) + [sp.run_id for sp in pillar_specs]
    expected_p0_ids = [pillar.orig_run_id] + [sp.run_id for sp in pillar_specs]

    audit_docs = {
        rid: export_verified_json_copy(res_dir / f"audit_metrics_{rid}.json", lane_out / f"audit_metrics_{rid}.json")
        for rid in expected_audit_ids
    }
    p0_prov_docs = {
        rid: export_verified_json_copy(
            res_p0_dir / f"p0_eval_gpu_provenance_{rid}.json",
            lane_out / f"p0_eval_gpu_provenance_{rid}.json",
        )
        for rid in expected_p0_ids
    }
    verified_uuid = verify_pillar_single_gpu_parity(
        pillar.pillar_id,
        audit_docs,
        p0_eval_provenance_by_run_id=p0_prov_docs,
        required_p0_run_ids=expected_p0_ids,
    )
    if verified_uuid != canon_uuid:
        raise RuntimeError(f"Canonical eval GPU UUID drift: verified={verified_uuid} != probed={canon_uuid}!")

    p0_macro_by_run: Dict[str, float] = {}
    for rid in expected_p0_ids:
        m_doc = export_verified_json_copy(res_p0_dir / f"metrics_{rid}.json", lane_out / f"metrics_{rid}.json")
        p0_macro_by_run[rid] = 100.0 * float(m_doc["macro_avg"])

    heldout_plain_by_run: Dict[str, Dict[str, Any]] = {}
    if not is_smoke:
        for rid, adoc in audit_docs.items():
            export_verified_json_copy(
                res_dir / f"audit_heldout1600_p0_paired_{rid}.json",
                lane_out / f"audit_heldout1600_p0_paired_{rid}.json",
            )
            hp0_doc = json.loads((res_dir / f"audit_heldout1600_p0_paired_{rid}.json").read_text(encoding="utf-8"))
            mh_p0 = (((adoc.get("gates") or {}).get("math_heldout_1600") or {}).get("plain_4shot_eos_only")) or {}
            fa_hits = sum(1 for x in (hp0_doc.get("p0_first_answer_correct") or ()) if bool(x))
            st_hits = sum(1 for x in (hp0_doc.get("p0_self_terminated_correct") or ()) if bool(x))
            heldout_plain_by_run[rid] = {
                "n_items": 1600,
                "first_answer_hits": fa_hits,
                "self_terminated_hits": st_hits,
                "first_answer_pct": 100.0 * float(mh_p0["first_answer_accuracy"]),
                "self_terminated_pct": 100.0 * float(mh_p0["self_terminated_accuracy"]),
            }

    if is_smoke and len(slots) == 1:
        acceptance_status = "SMOKE_SINGLE_GPU_DEBUG_ONLY"
    elif is_smoke:
        acceptance_status = "SMOKE_2GPU_OK"
    elif not include_method_extension:
        acceptance_status = "DIAGNOSIS_ONLY_21_LANE_OK"
    else:
        acceptance_status = "LANE_ACCEPTANCE_OK"

    summary = {
        "batch04_version": BATCH04_VERSION,
        "step3_version": EXPECTED_STEP3_VERSION,
        "status": acceptance_status,
        "smoke_mode": bool(is_smoke),
        "include_method_extension": bool(include_method_extension),
        "local_only": True,
        "pillar_id": pillar.pillar_id,
        "verified_eos_sets": verified_eos,
        "lane_probed_gpu_uuids": list(probed_slot_uuids),
        "canonical_eval_gpu_uuid": verified_uuid,
        "bfcl_eval_gpu_uuid": bfcl_uuid,
        "trained_runs": trained_ids,
        "p0_core6_macro_pct_by_run": p0_macro_by_run,
        "heldout1600_plain_by_run": heldout_plain_by_run,
        "bfcl_three_score_by_run": bfcl_map,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_strict_acceptance_json(lane_out / "acceptance_summary.json", summary)
    return summary


def compute_batch04_gate_g4_method_verdict(
    lane_summaries: Mapping[str, Mapping[str, Any]],
    *,
    require_formal_1600: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate `Addendum 4C §2 Gate G4` + `Addendum 4C.2 §4` (`Astra R2 P1-02 & §四`, `Opus R2 P2-4`):
    Uses componentwise `max(Arm P, Arm K_chat)` per seed on BOTH self-terminated accuracy AND first-answer accuracy,
    with exact integer hit counts across `2 seeds x 1,600 = 3,200` items per pillar (`>= +160` ST hits = `+5.0 pp`,
    `>= -64` FA hits = `-2.0 pp`, and positive ST gain on all 4 `(pillar, seed)` pairs), plus individual paired deltas.
    """
    pillar_slug_map = {
        "P1_QWEN3_8B_FROM_32B": "qwen3_8b_base_from32b",
        "P3_LLAMA31_8B": "llama31_8b_base",
    }
    by_pillar: Dict[str, Any] = {}
    all_pairs_positive_st = True
    all_pillars_meet_thresholds = True

    def _resolve_hits(entry: Mapping[str, Any], hits_k: str, pct_k: str, n_it: int) -> Tuple[int, bool]:
        if hits_k in entry and isinstance(entry[hits_k], int) and not isinstance(entry[hits_k], bool):
            return int(entry[hits_k]), True
        raw_hits = (float(entry[pct_k]) / 100.0) * float(n_it)
        rounded = int(round(raw_hits))
        return rounded, math.isclose(raw_hits, float(rounded), abs_tol=1e-6)

    for pid, slug in pillar_slug_map.items():
        l_rep = lane_summaries.get(pid)
        if not isinstance(l_rep, Mapping):
            return {"evaluated": False, "reason": f"missing_pillar:{pid}", "gate_g4_method_go": False}
        h_map = l_rep.get("heldout1600_plain_by_run")
        if not isinstance(h_map, Mapping) or not h_map:
            return {"evaluated": False, "reason": f"missing_heldout1600_metrics:{pid}", "gate_g4_method_go": False}

        seed_rows: List[Dict[str, Any]] = []
        sum_dst_hits = 0
        sum_dfa_hits = 0
        sum_n_items = 0
        all_int_exact = True

        for sd in BATCH04_METHOD_EXTENSION_SEEDS:
            r_hcd = f"s3_{slug}_armHCD_r8_lr2e-05_s{sd}"
            r_p = f"s3_{slug}_armP_r8_lr2e-05_s{sd}"
            r_kc = f"s3_{slug}_armKchat_r8_lr2e-05_s{sd}"
            if not all(r in h_map for r in (r_hcd, r_p, r_kc)):
                return {"evaluated": False, "reason": f"missing_method_seed_runs:{pid}:s{sd}", "gate_g4_method_go": False}
            m_hcd = h_map[r_hcd]
            m_p = h_map[r_p]
            m_kc = h_map[r_kc]
            if require_formal_1600:
                for m_arm in (m_hcd, m_p, m_kc):
                    if not (
                        isinstance(m_arm.get("n_items"), int)
                        and (not isinstance(m_arm.get("n_items"), bool))
                        and int(m_arm["n_items"]) == 1600
                        and isinstance(m_arm.get("first_answer_hits"), int)
                        and (not isinstance(m_arm.get("first_answer_hits"), bool))
                        and isinstance(m_arm.get("self_terminated_hits"), int)
                        and (not isinstance(m_arm.get("self_terminated_hits"), bool))
                    ):
                        return {"evaluated": False, "reason": f"missing_explicit_1600_integer_hits:{pid}:s{sd}", "gate_g4_method_go": False}
            n_it = int(m_hcd.get("n_items", 1600))

            hcd_st_h, ok1 = _resolve_hits(m_hcd, "self_terminated_hits", "self_terminated_pct", n_it)
            p_st_h, ok2 = _resolve_hits(m_p, "self_terminated_hits", "self_terminated_pct", n_it)
            kc_st_h, ok3 = _resolve_hits(m_kc, "self_terminated_hits", "self_terminated_pct", n_it)
            hcd_fa_h, ok4 = _resolve_hits(m_hcd, "first_answer_hits", "first_answer_pct", n_it)
            p_fa_h, ok5 = _resolve_hits(m_p, "first_answer_hits", "first_answer_pct", n_it)
            kc_fa_h, ok6 = _resolve_hits(m_kc, "first_answer_hits", "first_answer_pct", n_it)
            all_int_exact = all_int_exact and ok1 and ok2 and ok3 and ok4 and ok5 and ok6
            if require_formal_1600 and not all_int_exact:
                return {"evaluated": False, "reason": f"non_integer_1600_hits:{pid}:s{sd}", "gate_g4_method_go": False}
            if n_it <= 0:
                return {"evaluated": False, "reason": f"non_positive_n_items:{pid}:s{sd}", "gate_g4_method_go": False}

            # Feasibility (`0 <= ST <= FA <= N`) & reported-percentage consistency (`Astra R5 §四` fix!)
            if all_int_exact:
                for arm_tag, m_arm, st_h_v, fa_h_v in (
                    ("armHCD", m_hcd, hcd_st_h, hcd_fa_h),
                    ("armP", m_p, p_st_h, p_fa_h),
                    ("armKchat", m_kc, kc_st_h, kc_fa_h),
                ):
                    if not (0 <= st_h_v <= fa_h_v <= n_it):
                        return {"evaluated": False, "reason": f"infeasible_hit_bounds:{pid}:s{sd}:{arm_tag}", "gate_g4_method_go": False}
                    exp_st_p = 100.0 * float(st_h_v) / float(n_it)
                    exp_fa_p = 100.0 * float(fa_h_v) / float(n_it)
                    if "self_terminated_pct" in m_arm and not math.isclose(float(m_arm["self_terminated_pct"]), exp_st_p, abs_tol=1e-6):
                        return {"evaluated": False, "reason": f"inconsistent_st_pct:{pid}:s{sd}:{arm_tag}", "gate_g4_method_go": False}
                    if "first_answer_pct" in m_arm and not math.isclose(float(m_arm["first_answer_pct"]), exp_fa_p, abs_tol=1e-6):
                        return {"evaluated": False, "reason": f"inconsistent_fa_pct:{pid}:s{sd}:{arm_tag}", "gate_g4_method_go": False}

            hcd_st_pct = (100.0 * float(hcd_st_h) / float(n_it)) if all_int_exact else float(m_hcd["self_terminated_pct"])
            p_st_pct = (100.0 * float(p_st_h) / float(n_it)) if all_int_exact else float(m_p["self_terminated_pct"])
            kc_st_pct = (100.0 * float(kc_st_h) / float(n_it)) if all_int_exact else float(m_kc["self_terminated_pct"])
            hcd_fa_pct = (100.0 * float(hcd_fa_h) / float(n_it)) if all_int_exact else float(m_hcd["first_answer_pct"])
            p_fa_pct = (100.0 * float(p_fa_h) / float(n_it)) if all_int_exact else float(m_p["first_answer_pct"])
            kc_fa_pct = (100.0 * float(kc_fa_h) / float(n_it)) if all_int_exact else float(m_kc["first_answer_pct"])

            # Componentwise `max(Arm P, Arm K_chat)` (`Addendum 4C.2 §4` / `Astra R2 §四`)
            ref_st_pct = max(p_st_pct, kc_st_pct)
            ref_fa_pct = max(p_fa_pct, kc_fa_pct)
            ref_st_h = max(p_st_h, kc_st_h)
            ref_fa_h = max(p_fa_h, kc_fa_h)

            d_st = hcd_st_pct - ref_st_pct
            d_fa = hcd_fa_pct - ref_fa_pct
            dst_h = hcd_st_h - ref_st_h
            dfa_h = hcd_fa_h - ref_fa_h

            is_pos = (dst_h > 0) if all_int_exact else (d_st > 0.0)
            if not is_pos:
                all_pairs_positive_st = False

            sum_dst_hits += dst_h
            sum_dfa_hits += dfa_h
            sum_n_items += n_it
            seed_rows.append(
                {
                    "seed": sd,
                    "n_items": n_it,
                    "stronger_st_baseline": "armP" if p_st_pct >= kc_st_pct else "armKchat",
                    "stronger_fa_baseline": "armP" if p_fa_pct >= kc_fa_pct else "armKchat",
                    "hcd_self_terminated_pct": hcd_st_pct,
                    "componentwise_max_self_terminated_pct": ref_st_pct,
                    "delta_self_terminated_pp": d_st,
                    "delta_vs_armP_self_terminated_pp": hcd_st_pct - p_st_pct,
                    "delta_vs_armKchat_self_terminated_pp": hcd_st_pct - kc_st_pct,
                    "hcd_first_answer_pct": hcd_fa_pct,
                    "componentwise_max_first_answer_pct": ref_fa_pct,
                    "delta_first_answer_pp": d_fa,
                    "delta_vs_armP_first_answer_pp": hcd_fa_pct - p_fa_pct,
                    "delta_vs_armKchat_first_answer_pp": hcd_fa_pct - kc_fa_pct,
                    "delta_self_terminated_hits": dst_h,
                    "delta_first_answer_hits": dfa_h,
                }
            )

        mean_dst = sum(r["delta_self_terminated_pp"] for r in seed_rows) / float(len(seed_rows))
        mean_dfa = sum(r["delta_first_answer_pp"] for r in seed_rows) / float(len(seed_rows))
        if all_int_exact and sum_n_items > 0:
            pil_ok = (100 * sum_dst_hits >= 5 * sum_n_items) and (100 * sum_dfa_hits >= -2 * sum_n_items)
        else:
            pil_ok = (mean_dst >= 5.0 - 1e-9) and (mean_dfa >= -2.0 - 1e-9)
        all_pillars_meet_thresholds = all_pillars_meet_thresholds and pil_ok
        by_pillar[pid] = {
            "comparison_rule": "componentwise_max_armP_armKchat",
            "exact_integer_hits_verified": all_int_exact,
            "total_items_2seed": sum_n_items,
            "sum_delta_self_terminated_hits": sum_dst_hits,
            "sum_delta_first_answer_hits": sum_dfa_hits,
            "mean_delta_self_terminated_pp": mean_dst,
            "mean_delta_first_answer_pp": mean_dfa,
            "meets_plus5_st_and_minus2_fa": pil_ok,
            "per_seed": seed_rows,
        }

    return {
        "evaluated": True,
        "comparison_rule": "componentwise_max_armP_armKchat",
        "all_four_pillar_seed_pairs_positive_st": all_pairs_positive_st,
        "all_pillars_meet_plus5_st_and_minus2_fa": all_pillars_meet_thresholds,
        "gate_g4_method_go": bool(all_pairs_positive_st and all_pillars_meet_thresholds),
        "by_pillar": by_pillar,
    }


LANE_TASK_PILLAR_MAP: Dict[str, str] = {
    "llmneo_step3_lane_a": "P1_QWEN3_8B_FROM_32B",
    "llmneo_step3_lane_b": "P2_QWEN3_14B_FROM_32B",
    "llmneo_step3_lane_c": "P3_LLAMA31_8B",
    "llmneo_step3_lane_d": "P4_OLMO2_7B",
}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Batch-04 1x8 H200 Fleet-v5.0-Manual Local-Only 2-GPU Lane Runner")
    p.add_argument(
        "--task",
        choices=[
            "print_lane_plan",
            "llmneo_smoke_step3",
            "llmneo_step3_lane",
            "llmneo_step3_lane_a",
            "llmneo_step3_lane_b",
            "llmneo_step3_lane_c",
            "llmneo_step3_lane_d",
            "llmneo_step3_all_8gpu",
            "llmneo_bfcl_selftest",
        ],
        default="print_lane_plan",
    )
    p.add_argument("--local_only", action="store_true", help="Enforce 100% offline zero-HF execution")
    p.add_argument("--work_dir", default="/var/tmp/neo_batch04_work")
    p.add_argument("--prestage_assets_dir", default="/var/tmp/neo_batch04_work/prestage_assets")
    p.add_argument("--output_root", default="/var/tmp/neo_batch04_work/outputs")
    p.add_argument("--pillar_filter", default="ALL")
    p.add_argument("--probe_unmasked_device_count", type=int, default=None)
    p.add_argument("--strict_fail_on_missing_llama", action="store_true", help="Default in formal runs; forces fail in smoke too")
    p.add_argument("--diagnosis_only_21_specs", action="store_true", help="Disable +10 P/HCD/Kchat-s2 method extension")
    p.add_argument("--allow_single_gpu_lane", action="store_true")
    p.add_argument("--_internal_bfcl_worker", default="", help=argparse.SUPPRESS)
    p.add_argument("--_internal_p0_worker", default="", help=argparse.SUPPRESS)
    p.add_argument("--_internal_audit_worker", default="", help=argparse.SUPPRESS)
    return p


def _pre_unlink_master_acceptance_from_raw_argv(argv: Optional[Sequence[str]]) -> None:
    """Unlink stale `acceptance_summary.json` BEFORE `argparse.parse_args()` can exit on bad flags (`Astra R3 P2-02`)."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if any(k in raw for k in ("--_internal_bfcl_worker", "--_internal_p0_worker", "--_internal_audit_worker")):
        return
    out_r = "/var/tmp/neo_batch04_work/outputs"
    tsk = "print_lane_plan"
    for i, tok in enumerate(raw):
        if tok == "--output_root" and i + 1 < len(raw):
            out_r = raw[i + 1]
        elif tok.startswith("--output_root="):
            out_r = tok.split("=", 1)[1]
        elif tok == "--task" and i + 1 < len(raw):
            tsk = raw[i + 1]
        elif tok.startswith("--task="):
            tsk = tok.split("=", 1)[1]
    if tsk and tsk != "print_lane_plan":
        try:
            op = Path(out_r)
            sub = (op / "smoke_isolated") if tsk == "llmneo_smoke_step3" else op
            (sub / f"{tsk}_master" / "acceptance_summary.json").unlink(missing_ok=True)
        except Exception:
            pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    _pre_unlink_master_acceptance_from_raw_argv(argv)
    args = build_arg_parser().parse_args(argv)
    if args._internal_bfcl_worker:
        _internal_bfcl_and_stop_mass_worker(assert_not_dev_shm_path(args._internal_bfcl_worker, "--_internal_bfcl_worker"))
        return 0
    if args._internal_p0_worker:
        _internal_p0_eval_worker(assert_not_dev_shm_path(args._internal_p0_worker, "--_internal_p0_worker"))
        return 0
    if args._internal_audit_worker:
        _internal_three_score_audit_worker(assert_not_dev_shm_path(args._internal_audit_worker, "--_internal_audit_worker"))
        return 0

    w_dir = assert_not_dev_shm_path(args.work_dir, "--work_dir")
    pre_dir = assert_not_dev_shm_path(args.prestage_assets_dir, "--prestage_assets_dir")
    out_root = assert_not_dev_shm_path(args.output_root, "--output_root")
    is_smoke = args.task == "llmneo_smoke_step3"
    out_sub = (out_root / "smoke_isolated") if is_smoke else out_root
    master_json_path = out_sub / f"{args.task}_master" / "acceptance_summary.json"
    if args.task != "print_lane_plan":
        # Unlink stale master marker immediately BEFORE argument/slot/preflight checks (`Astra R2 P1-04`)!
        master_json_path.unlink(missing_ok=True)
    verify_step3_preregistration_binding()

    if args.task == "llmneo_bfcl_selftest":
        items, digest, src_kind = load_bfcl_slice()
        out_p = write_strict_acceptance_json(
            out_root / "bfcl_selftest" / "acceptance_summary.json",
            {
                "batch04_version": BATCH04_VERSION,
                "status": "BFCL_SELFTEST_OK",
                "integrity_acceptance_ok": False,
                "benchmark_source": src_kind,
                "num_bfcl_items": len(items),
                "bfcl_slice_sha256": digest,
            },
        )
        print(json.dumps({"status": "BFCL_SELFTEST_OK", "summary": str(out_p)}))
        return 0

    eff_filter = LANE_TASK_PILLAR_MAP.get(args.task, args.pillar_filter)
    pillars = resolve_selected_pillars(eff_filter)
    slots = resolve_fleet_v42_gpu_slots(
        execution_mode="node_pool",
        probed_device_count=args.probe_unmasked_device_count,
    )
    specs = build_batch04_extended_step3_specs(include_method_extension=(not args.diagnosis_only_21_specs))

    if args.task == "print_lane_plan":
        lane_plans = {}
        if len(pillars) == 4 and len(slots) == 8:
            for idx, pil in enumerate(pillars):
                lane_slots = slots[2 * idx : 2 * idx + 2]
                reindexed = [
                    LogicalGpuSlot(
                        slot_index=j,
                        total_slots=len(lane_slots),
                        assigned_cvd_token=sl.assigned_cvd_token,
                        preserve_outer_cvd_untouched=False,
                        outer_cvd_raw=sl.outer_cvd_raw,
                    )
                    for j, sl in enumerate(lane_slots)
                ]
                lane_plans[pil.pillar_id] = plan_2gpu_lane_for_pillar(pil, specs, reindexed)
        else:
            for pil in pillars:
                lane_plans[pil.pillar_id] = plan_2gpu_lane_for_pillar(pil, specs, slots)
        doc = {
            "batch04_version": BATCH04_VERSION,
            "local_only": bool(args.local_only),
            "selected_pillars": [p.pillar_id for p in pillars],
            "total_visible_slots": len(slots),
            "lanes": lane_plans,
        }
        print(json.dumps(doc, indent=2, allow_nan=False))
        return 0

    if not args.local_only:
        raise ValueError("Batch-04 execution tasks require `--local_only` to enforce zero external network I/O!")

    if args.task == "llmneo_step3_all_8gpu" and (len(pillars) != 4 or len(slots) != 8):
        raise ValueError(
            f"`--task llmneo_step3_all_8gpu` requires all 4 pillars (including P3_LLAMA31_8B) and 8 visible GPU slots "
            f"(got pillars={[p.pillar_id for p in pillars]}, slots={len(slots)}; `Opus P1-7` & `Astra P0-04`)!"
        )

    # Pre-flight ALL selected pillars (especially P3_LLAMA31_8B & official Gorilla BFCL) BEFORE launching any 8-GPU lane
    # so missing gated Llama or non-official BFCL aborts at t=0s without wasting GPU hours (`Opus P1-7` & `Astra P0-05`)!
    if not is_smoke:
        for pil_chk in pillars:
            ok_pre, miss_pre, _, _, _ = check_prestaged_pillar_models_and_corpora(
                pil_chk, pre_dir / "models", pre_dir / "corpora", load_tokenizers=False, require_official_bfcl=True
            )
            if not ok_pre:
                raise FileNotFoundError(
                    f"Pre-flight check failed for {pil_chk.pillar_id} under {pre_dir} before launching Batch-04: {miss_pre}"
                )

    allow_skip_llama_eff = bool(is_smoke and (not args.strict_fail_on_missing_llama))
    if (args.task in ("llmneo_step3_all_8gpu", "llmneo_smoke_step3")) and len(pillars) == 4 and len(slots) == 8:
        # Upfront global 8-GPU physical UUID uniqueness preflight BEFORE launching 4 lanes (`Opus R3 P2-3`)!
        upfront_8_uuids = [_probe_offline_slot_gpu_uuid(w_dir, sl) for sl in slots]
        if len(set(upfront_8_uuids)) != 8:
            raise RuntimeError(
                f"Batch-04 8-GPU preflight detected duplicate physical GPU UUIDs across lanes BEFORE training: {upfront_8_uuids}!"
            )
        lane_summaries: Dict[str, Any] = {}

        def _launch_2gpu_lane(idx_pil: Tuple[int, Step3PillarConfig]) -> Tuple[str, Dict[str, Any]]:
            idx, pil = idx_pil
            raw_pair = slots[2 * idx : 2 * idx + 2]
            lane_slots = [
                LogicalGpuSlot(
                    slot_index=j,
                    total_slots=2,
                    assigned_cvd_token=sl.assigned_cvd_token,
                    preserve_outer_cvd_untouched=False,
                    outer_cvd_raw=sl.outer_cvd_raw,
                )
                for j, sl in enumerate(raw_pair)
            ]
            rep = run_batch04_pillar_lane(
                pillar=pil,
                work_dir=w_dir / f"lane_{pil.pillar_id}",
                prestage_assets_dir=pre_dir,
                output_root=out_root,
                slots=lane_slots,
                is_smoke=is_smoke,
                allow_skip_missing_gated_llama=allow_skip_llama_eff,
                allow_single_gpu_lane=bool(args.allow_single_gpu_lane),
                include_method_extension=(not args.diagnosis_only_21_specs),
            )
            return pil.pillar_id, rep

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as lpool:
            for pid, rep in lpool.map(_launch_2gpu_lane, enumerate(pillars)):
                lane_summaries[pid] = rep
    else:
        if len(pillars) > 1:
            raise ValueError(
                f"Multi-pillar execution ({[p.pillar_id for p in pillars]}) requires 8 visible GPU slots "
                f"(got {len(slots)}); for a single 2-GPU lane pass `--pillar_filter P1|P2|P3|P4` or `--task llmneo_step3_lane_{{a..d}}`!"
            )
        lane_summaries = {}
        for pil in pillars:
            lane_summaries[pil.pillar_id] = run_batch04_pillar_lane(
                pillar=pil,
                work_dir=w_dir / f"lane_{pil.pillar_id}",
                prestage_assets_dir=pre_dir,
                output_root=out_root,
                slots=slots,
                is_smoke=is_smoke,
                allow_skip_missing_gated_llama=allow_skip_llama_eff,
                allow_single_gpu_lane=bool(args.allow_single_gpu_lane),
                include_method_extension=(not args.diagnosis_only_21_specs),
            )

    is_single_gpu_debug = bool(args.allow_single_gpu_lane or len(slots) == 1)
    any_skipped_llama = any(rep.get("status") == "SKIPPED_NO_GATED_TOKEN" for rep in lane_summaries.values())
    all_trained_union = {rid for rep in lane_summaries.values() for rid in (rep.get("trained_runs") or ())}
    expected_full_31_ids = {
        sp.run_id
        for sp in build_batch04_extended_step3_specs(
            local_models_root=(pre_dir / "models"),
            max_steps=625,
            include_method_extension=True,
        )
    }
    expected_diag_21_ids = {
        sp.run_id
        for sp in build_batch04_extended_step3_specs(
            local_models_root=(pre_dir / "models"),
            max_steps=625,
            include_method_extension=False,
        )
    }
    observed_all_gpu_uuids: List[str] = []
    for rep in lane_summaries.values():
        u_list = rep.get("lane_probed_gpu_uuids")
        if isinstance(u_list, list) and u_list:
            observed_all_gpu_uuids.extend(str(u) for u in u_list if str(u))
        else:
            for uk in ("canonical_eval_gpu_uuid", "bfcl_eval_gpu_uuid"):
                if rep.get(uk):
                    observed_all_gpu_uuids.append(str(rep[uk]))
    global_8uuid_distinct = (len(observed_all_gpu_uuids) == 8) and (len(set(observed_all_gpu_uuids)) == 8)

    full_4pillar_31run_ok = (
        (not is_smoke)
        and (not args.diagnosis_only_21_specs)
        and (not is_single_gpu_debug)
        and set(lane_summaries.keys()) == set(PILLARS_BY_ID.keys())
        and all(rep.get("status") == "LANE_ACCEPTANCE_OK" for rep in lane_summaries.values())
        and (all_trained_union == expected_full_31_ids)
        and global_8uuid_distinct
    )
    full_4pillar_diag21_ok = (
        (not is_smoke)
        and bool(args.diagnosis_only_21_specs)
        and (not is_single_gpu_debug)
        and set(lane_summaries.keys()) == set(PILLARS_BY_ID.keys())
        and all(rep.get("status") == "DIAGNOSIS_ONLY_21_LANE_OK" for rep in lane_summaries.values())
        and (all_trained_union == expected_diag_21_ids)
        and global_8uuid_distinct
    )

    if full_4pillar_31run_ok:
        master_status = "ACCEPTANCE_OK"
    elif is_single_gpu_debug:
        master_status = "SMOKE_SINGLE_GPU_DEBUG_ONLY"
    elif any_skipped_llama:
        master_status = "INCOMPLETE_SKIPPED_NO_GATED_LLAMA"
    elif is_smoke and all(rep.get("status") == "SMOKE_2GPU_OK" for rep in lane_summaries.values()):
        if len(lane_summaries) == 4 and not global_8uuid_distinct:
            master_status = "INCOMPLETE_DUPLICATE_CROSS_LANE_GPU_UUID"
        else:
            master_status = "SMOKE_2GPU_OK"
    elif full_4pillar_diag21_ok:
        master_status = "DIAGNOSIS_ONLY_21_OK"
    elif (not is_smoke) and args.diagnosis_only_21_specs and len(lane_summaries) == 1 and all(
        rep.get("status") == "DIAGNOSIS_ONLY_21_LANE_OK" for rep in lane_summaries.values()
    ):
        master_status = "DIAGNOSIS_ONLY_21_LANE_OK"
    elif (not is_smoke) and len(lane_summaries) == 1 and all(
        rep.get("status") == "LANE_ACCEPTANCE_OK" for rep in lane_summaries.values()
    ):
        master_status = "LANE_ACCEPTANCE_OK"
    else:
        master_status = "SMOKE_OR_PARTIAL_INCOMPLETE"

    g4_method_verdict = (
        compute_batch04_gate_g4_method_verdict(lane_summaries, require_formal_1600=True)
        if full_4pillar_31run_ok
        else {"evaluated": False, "reason": f"requires_full_4pillar_31run_acceptance_ok:{master_status}", "gate_g4_method_go": False}
    )

    master_out = write_strict_acceptance_json(
        master_json_path,
        {
            "batch04_version": BATCH04_VERSION,
            "status": master_status,
            "integrity_acceptance_ok": (master_status == "ACCEPTANCE_OK"),
            "global_8gpu_uuids_distinct": global_8uuid_distinct if len(lane_summaries) == 4 else None,
            "observed_gpu_uuids": observed_all_gpu_uuids,
            "gate_g4_method_verdict": g4_method_verdict,
            "task": args.task,
            "smoke_mode": bool(is_smoke),
            "diagnosis_only_21_specs": bool(args.diagnosis_only_21_specs),
            "local_only": True,
            "num_total_trained_runs": len(all_trained_union),
            "lanes": lane_summaries,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    print(json.dumps({"status": master_status, "master_acceptance_json": str(master_out)}))
    if master_status.startswith("INCOMPLETE_") or master_status == "SMOKE_OR_PARTIAL_INCOMPLETE":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
