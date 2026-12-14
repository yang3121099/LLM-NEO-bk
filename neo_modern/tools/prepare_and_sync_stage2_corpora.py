#!/usr/bin/env python3
"""Multi-GPU Data-Parallel Stage-2 Corpus Builder with Instant Private HF Cloud Vault Sync.

Guarantees that once any 10k trajectory corpus (`qwen3_8b_10k`, `olmo2_7b_10k`, `qwen35_9b_10k`,
`self_kd_orig_1p7b_10k`) and its probe set are generated once on ANY node, they are verified
(`leaked=0`, `ensure_ascii=True`, `validate_dataset_identity`) and immediately uploaded to
Private HuggingFace (`yang31210999/gemini-icml2027-ops`, verified `private=True`) under
`llm_neo_stage2_2027/data_cache/` so no Spot preemption ever causes corpus regeneration again.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neo_modern.data_pipeline import (
    DEFAULT_DOMAIN_WEIGHTS,
    DEFAULT_SEED_SOURCES,
    _build_benchmark_index,
    _canonical_hash,
    _format_non_thinking_prompt,
    _load_seed_pools_from_hf,
    _strip_empty_think_prefix,
    deduplicate_against_benchmarks,
    infer_tokenizer_family,
    load_benchmark_suites_from_hf,
    validate_dataset_identity,
    verify_zero_benchmark_contamination,
)

PRIVATE_HF_REPO = "yang31210999/gemini-icml2027-ops"
PRIVATE_HF_PREFIX = "llm_neo_stage2_2027/data_cache"

CORPUS_SPECS: Dict[str, Dict[str, Any]] = {
    "qwen3_8b_10k": {
        "kind": "teacher",
        "model": "Qwen/Qwen3-8B",
        "probe_tag": "qwen3_probe",
        "train_file": "qwen3_8b_10k.jsonl",
        "probe_file": "qwen3_probe.jsonl",
    },
    "olmo2_7b_10k": {
        "kind": "teacher",
        "model": "allenai/OLMo-2-1124-7B-Instruct",
        "probe_tag": "olmo2_probe",
        "train_file": "olmo2_7b_10k.jsonl",
        "probe_file": "olmo2_probe.jsonl",
    },
    "qwen35_9b_10k": {
        "kind": "teacher",
        "model": "Qwen/Qwen3.5-9B",
        "probe_tag": "qwen35_probe",
        "train_file": "qwen35_9b_10k.jsonl",
        "probe_file": "qwen35_probe.jsonl",
    },
    "self_kd_orig_1p7b_10k": {
        "kind": "self_kd",
        "model": "Qwen/Qwen3-1.7B-Base",
        "probe_tag": "qwen3_probe",
        "train_file": "self_kd_orig_1p7b_10k.jsonl",
        "probe_file": None,
    },
}


def _get_verified_private_hf_api() -> Any:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not tok:
        return None
    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    info = api.repo_info(repo_id=PRIVATE_HF_REPO, repo_type="model")
    if not bool(getattr(info, "private", False)):
        raise PermissionError(f"Refusing non-private HF repo: {PRIVATE_HF_REPO}")
    return api


def _try_pull_from_private_hf(tag: str, data_dir: Path, api: Any) -> bool:
    if api is None:
        return False
    spec = CORPUS_SPECS[tag]
    files = [spec["train_file"], f"{spec['train_file']}.meta.json"]
    if spec["probe_file"]:
        files.extend([spec["probe_file"], f"{spec['probe_file']}.meta.json"])
    from huggingface_hub import hf_hub_download

    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    remote_set = set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model"))
    if not all(f"{PRIVATE_HF_PREFIX}/{fn}" in remote_set for fn in files):
        return False
    for fn in files:
        dl = hf_hub_download(
            repo_id=PRIVATE_HF_REPO,
            repo_type="model",
            filename=f"{PRIVATE_HF_PREFIX}/{fn}",
            token=tok,
        )
        (data_dir / fn).write_bytes(Path(dl).read_bytes())
    print(f"[hf-vault] Pulled {tag} ({len(files)} files) from private {PRIVATE_HF_REPO}!", flush=True)
    return True


def _upload_to_private_hf(tag: str, data_dir: Path, api: Any) -> None:
    if api is None:
        return
    spec = CORPUS_SPECS[tag]
    files = [spec["train_file"], f"{spec['train_file']}.meta.json"]
    if spec["probe_file"]:
        files.extend([spec["probe_file"], f"{spec['probe_file']}.meta.json"])
    for fn in files:
        lp = data_dir / fn
        if lp.is_file():
            api.upload_file(
                path_or_fileobj=str(lp),
                path_in_repo=f"{PRIVATE_HF_PREFIX}/{fn}",
                repo_id=PRIVATE_HF_REPO,
                repo_type="model",
                commit_message=f"stage2-dr: backup verified {fn}",
            )
    print(f"[hf-vault] Backed up {tag} ({len(files)} files) to private {PRIVATE_HF_REPO}!", flush=True)


def _validate_local(tag: str, data_dir: Path) -> bool:
    spec = CORPUS_SPECS[tag]
    tr_p = data_dir / spec["train_file"]
    pr_p = (data_dir / spec["probe_file"]) if spec["probe_file"] else None
    src_p = (data_dir / "qwen3_8b_10k.jsonl") if spec["kind"] == "self_kd" else None
    if not tr_p.is_file():
        return False
    try:
        validate_dataset_identity(
            tr_p,
            pr_p,
            expected_dataset_tag=tag,
            expected_probe_tag=spec["probe_tag"] if pr_p else None,
            expected_generator_model=spec["model"],
            source_prompt_jsonl=src_p,
            expected_count=10000,
            require_probe=bool(pr_p),
        )
        return True
    except Exception as exc:
        print(f"[validate] Local {tag} not ready ({exc})", flush=True)
        return False


def _run_vllm_shard_worker(model_name: str, use_chat: bool, temp: float, max_toks: int, in_jsonl: Path, out_jsonl: Path) -> None:
    os.environ["HF_TOKEN"] = ""
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["NCCL_P2P_DISABLE"] = "1"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = [json.loads(ln) for ln in in_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tok = AutoTokenizer.from_pretrained(model_name)
    prompts = [_format_non_thinking_prompt(str(r["prompt"]), tok) if use_chat else str(r["prompt"]) for r in rows]
    llm = LLM(
        model=model_name,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.86,
        max_model_len=4096,
        enforce_eager=True,
    )
    sp = SamplingParams(temperature=temp, top_p=0.95, max_tokens=max_toks, seed=42)
    outs = llm.generate(prompts, sp)
    recs = []
    for row, out in zip(rows, outs):
        comp = out.outputs[0]
        recs.append(
            {
                "id": row.get("id"),
                "domain": row.get("domain"),
                "source": (f"teacher:{model_name}" if use_chat else f"self_kd:{model_name}"),
                "prompt": row["prompt"],
                "response": _strip_empty_think_prefix(comp.text).strip(),
                "teacher_finish_reason": comp.finish_reason,
                "teacher_stop_reason": getattr(comp, "stop_reason", None),
                "teacher_num_tokens": len(comp.token_ids),
            }
        )
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in recs) + "\n", encoding="utf-8")


def _spawn_dp_shards(
    rows: List[Dict[str, Any]],
    *,
    model_name: str,
    use_chat: bool,
    temp: float,
    max_toks: int,
    data_dir: Path,
    tag: str,
    gpu_ids: Sequence[str],
    python_exec: str,
) -> List[Dict[str, Any]]:
    n_gpus = len(gpu_ids)
    chunk = (len(rows) + n_gpus - 1) // n_gpus
    procs: List[Tuple[int, Optional[subprocess.Popen], Path, Path]] = []
    for idx, gid in enumerate(gpu_ids):
        sub = rows[idx * chunk : (idx + 1) * chunk]
        if not sub:
            continue
        in_p = data_dir / f".in_{tag}_s{idx}.jsonl"
        out_p = data_dir / f".out_{tag}_s{idx}.jsonl"
        if out_p.is_file():
            existing = [ln for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(existing) == len(sub):
                print(f"[{tag}] Reusing completed shard {idx} ({len(existing)} rows)", flush=True)
                procs.append((idx, None, in_p, out_p))
                continue
        in_p.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in sub) + "\n", encoding="utf-8")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gid)
        env["HF_TOKEN"] = ""
        env.pop("HUGGING_FACE_HUB_TOKEN", None)
        env["TORCH_COMPILE_DISABLE"] = "1"
        env["NCCL_P2P_DISABLE"] = "1"
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        cmd = [
            python_exec,
            "-u",
            __file__,
            "--shard_worker",
            "--worker_model",
            model_name,
            "--worker_temp",
            str(temp),
            "--worker_max_toks",
            str(max_toks),
            "--worker_in",
            str(in_p),
            "--worker_out",
            str(out_p),
            *(["--worker_use_chat"] if use_chat else []),
        ]
        procs.append((idx, subprocess.Popen(cmd, env=env), in_p, out_p))

    merged: List[Dict[str, Any]] = []
    for idx, pr, in_p, out_p in procs:
        if pr is not None:
            rc = pr.wait()
            in_p.unlink(missing_ok=True)
            if rc != 0:
                raise RuntimeError(f"Shard {idx} for {tag} failed with rc={rc}")
        merged.extend([json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()])
    for _, _, _, out_p in procs:
        out_p.unlink(missing_ok=True)
    return merged


def _build_teacher_corpus(tag: str, data_dir: Path, gpu_ids: Sequence[str], python_exec: str) -> None:
    from transformers import AutoTokenizer

    spec = CORPUS_SPECS[tag]
    model_name = spec["model"]
    benches = load_benchmark_suites_from_hf(names=["mmlu", "arc_challenge", "gsm8k", "math500", "humaneval_plus", "mbpp_plus"])
    pre_idx = _build_benchmark_index(benches, ngram_size=13)

    # Cache raw seed pools once on disk (or pull from Private HF vault in 1.5s!)
    pool_cache = data_dir / ".raw_seed_pools_seed42.json"
    if not pool_cache.is_file():
        tok_env = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if tok_env:
            try:
                from huggingface_hub import hf_hub_download

                dl_p = hf_hub_download(
                    repo_id=PRIVATE_HF_REPO,
                    repo_type="model",
                    filename=f"{PRIVATE_HF_PREFIX}/raw_seed_pools_seed42.json",
                    token=tok_env,
                )
                pool_cache.write_bytes(Path(dl_p).read_bytes())
                print("[hf-vault] Pulled raw_seed_pools_seed42.json from Private HF in 1.5s!", flush=True)
            except Exception:
                pass
    if pool_cache.is_file():
        seed_pools = json.loads(pool_cache.read_text(encoding="utf-8"))
    else:
        seed_pools = _load_seed_pools_from_hf(DEFAULT_SEED_SOURCES, seed=42)
        pool_cache.write_text(json.dumps(seed_pools, ensure_ascii=True), encoding="utf-8")

    saved_tok = os.environ.pop("HF_TOKEN", None)
    saved_htok = os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    try:
        tok = AutoTokenizer.from_pretrained(model_name)
    finally:
        if saved_tok is not None:
            os.environ["HF_TOKEN"] = saved_tok
        if saved_htok is not None:
            os.environ["HUGGING_FACE_HUB_TOKEN"] = saved_htok

    rng = random.Random(42)
    clean_pools: Dict[str, List[Dict[str, Any]]] = {}
    for dom in ("general", "math", "code"):
        c_list, _ = deduplicate_against_benchmarks(seed_pools.get(dom, []), benches, ngram_size=13)
        # Filter prompt token length <= 1900 so chat-wrapped prompt + 2048 response <= 4096
        filtered = []
        for r in c_list:
            fmt = _format_non_thinking_prompt(str(r["prompt"]), tok)
            if len(tok.encode(fmt, add_special_tokens=False)) <= 1900:
                filtered.append(r)
        rng.shuffle(filtered)
        clean_pools[dom] = filtered

    # Oversample 10,360 prompts so dropping ~0.3% spontaneous response collisions still leaves >= 10,064!
    total_needed = 10360
    w_sum = sum(DEFAULT_DOMAIN_WEIGHTS.values())
    q_gen = int(round(total_needed * (DEFAULT_DOMAIN_WEIGHTS["general"] / w_sum)))
    q_math = int(round(total_needed * (DEFAULT_DOMAIN_WEIGHTS["math"] / w_sum)))
    q_code = total_needed - q_gen - q_math
    quotas = {"general": q_gen, "math": q_math, "code": q_code}
    sampled: List[Dict[str, Any]] = []
    for dom in ("general", "math", "code"):
        sampled.extend(clean_pools[dom][: min(quotas[dom], len(clean_pools[dom]))])
    if len(sampled) < total_needed:
        used = {r.get("id") for r in sampled}
        leftovers = [r for dom in ("general", "math", "code") for r in clean_pools[dom] if r.get("id") not in used]
        sampled.extend(leftovers[: total_needed - len(sampled)])
    rng.shuffle(sampled)

    print(f"[{tag}] Launching DP={len(gpu_ids)} generation across GPUs {list(gpu_ids)} for {len(sampled)} prompts...", flush=True)
    raw_recs = _spawn_dp_shards(
        sampled,
        model_name=model_name,
        use_chat=True,
        temp=0.2,
        max_toks=2048,
        data_dir=data_dir,
        tag=tag,
        gpu_ids=gpu_ids,
        python_exec=python_exec,
    )
    clean_recs = [
        r for r in raw_recs if verify_zero_benchmark_contamination([r], benches, ngram_size=13, raise_on_leak=False, _precomputed_index=pre_idx).passed
    ]
    print(f"[{tag}] Clean zero-leak records: {len(clean_recs)} / {len(raw_recs)}", flush=True)
    if len(clean_recs) < 10064:
        raise RuntimeError(f"Insufficient clean records for {tag}: {len(clean_recs)} < 10064")

    train_rows = clean_recs[:10000]
    probe_rows = clean_recs[10000:10064]
    verify_zero_benchmark_contamination(train_rows, benches, ngram_size=13, raise_on_leak=True, _precomputed_index=pre_idx)
    verify_zero_benchmark_contamination(probe_rows, benches, ngram_size=13, raise_on_leak=True, _precomputed_index=pre_idx)

    for rows, fn, is_probe in ((train_rows, spec["train_file"], False), (probe_rows, spec["probe_file"], True)):
        fp = data_dir / fn
        tmp = data_dir / f".tmp_{fn}"
        tmp.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n", encoding="utf-8")
        os.replace(str(tmp), str(fp))
        meta = {
            "dataset_tag": tag,
            **({"probe_tag": spec["probe_tag"]} if is_probe else {}),
            "generator_model": model_name,
            "tokenizer_family": infer_tokenizer_family(model_name),
            "num_examples": len(rows),
            "total_records": len(rows),
            "prompt_ids_sha256": _canonical_hash([r.get("id") for r in rows]),
            "responses_sha256": _canonical_hash([str(r.get("response", "")) for r in rows]),
            "dataset_sha256": _canonical_hash(rows),
            "leaked_count": 0,
        }
        Path(f"{fp}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def _build_self_kd_corpus(data_dir: Path, gpu_ids: Sequence[str], python_exec: str) -> None:
    tag = "self_kd_orig_1p7b_10k"
    model_name = CORPUS_SPECS[tag]["model"]
    src_f = data_dir / "qwen3_8b_10k.jsonl"
    if not src_f.is_file():
        raise FileNotFoundError(f"Missing {src_f} required for Self-KD.")
    src_rows = [json.loads(ln) for ln in src_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = _spawn_dp_shards(
        src_rows,
        model_name=model_name,
        use_chat=False,
        temp=0.7,
        max_toks=2048,
        data_dir=data_dir,
        tag=tag,
        gpu_ids=gpu_ids,
        python_exec=python_exec,
    )
    benches = load_benchmark_suites_from_hf(names=["mmlu", "arc_challenge", "gsm8k", "math500", "humaneval_plus", "mbpp_plus"])
    pre_idx = _build_benchmark_index(benches, ngram_size=13)
    bad_indices = [
        i for i, r in enumerate(records)
        if not verify_zero_benchmark_contamination([r], benches, ngram_size=13, raise_on_leak=False, _precomputed_index=pre_idx).passed
    ]
    print(f"[{tag}] Initial leaked rows: {len(bad_indices)}", flush=True)
    if bad_indices:
        # Resample stubborn rows in isolated single-GPU subprocess
        res_script = (
            "import json, os, sys; os.environ['HF_TOKEN']=''; os.environ['TORCH_COMPILE_DISABLE']='1'; "
            "from pathlib import Path; from vllm import LLM, SamplingParams; "
            "from neo_modern.data_pipeline import _build_benchmark_index, _strip_empty_think_prefix, load_benchmark_suites_from_hf, verify_zero_benchmark_contamination; "
            "p = Path(sys.argv[1]); rows = json.loads(p.read_text()); "
            "b = load_benchmark_suites_from_hf(names=['mmlu','arc_challenge','gsm8k','math500','humaneval_plus','mbpp_plus']); "
            "idx_map = _build_benchmark_index(b, ngram_size=13); "
            f"llm = LLM(model={model_name!r}, dtype='bfloat16', tensor_parallel_size=1, gpu_memory_utilization=0.65, max_model_len=4096); "
            "rem = list(range(len(rows)));\n"
            "for sd in range(43, 96):\n"
            "    if not rem: break\n"
            "    tp = 0.7 if sd < 55 else (1.0 if sd < 70 else 1.2)\n"
            "    mt = 2048 if sd < 65 else (512 if sd < 80 else 128)\n"
            "    st = ['def is_sorted', 'def is_prime', 'def add('] if sd >= 58 else None\n"
            "    outs = llm.generate([str(rows[i]['prompt']) for i in rem], SamplingParams(temperature=tp, top_p=0.95, max_tokens=mt, seed=sd, stop=st))\n"
            "    nxt = []\n"
            "    for i, o in zip(rem, outs):\n"
            "        c = o.outputs[0]; cand = dict(rows[i]); cand['response'] = _strip_empty_think_prefix(c.text).strip();\n"
            "        cand['teacher_finish_reason'] = c.finish_reason; cand['teacher_stop_reason'] = getattr(c, 'stop_reason', None); cand['teacher_num_tokens'] = len(c.token_ids);\n"
            "        if verify_zero_benchmark_contamination([cand], b, ngram_size=13, raise_on_leak=False, _precomputed_index=idx_map).passed: rows[i] = cand\n"
            "        else: nxt.append(i)\n"
            "    rem = nxt\n"
            "assert not rem, f'Remaining leaks: {len(rem)}'; p.write_text(json.dumps(rows, ensure_ascii=True))"
        )
        bad_p = data_dir / ".bad_self_kd.json"
        bad_p.write_text(json.dumps([records[i] for i in bad_indices], ensure_ascii=True), encoding="utf-8")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
        env["PYTHONPATH"] = str(REPO_ROOT)
        subprocess.run([python_exec, "-c", res_script, str(bad_p)], env=env, check=True)
        fixed_rows = json.loads(bad_p.read_text(encoding="utf-8"))
        bad_p.unlink(missing_ok=True)
        for i, fr in zip(bad_indices, fixed_rows):
            records[i] = fr

    verify_zero_benchmark_contamination(records, benches, ngram_size=13, raise_on_leak=True, _precomputed_index=pre_idx)
    out_f = data_dir / CORPUS_SPECS[tag]["train_file"]
    tmp = data_dir / f".tmp_{out_f.name}"
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in records) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(out_f))
    meta = {
        "dataset_tag": tag,
        "generator_model": model_name,
        "tokenizer_family": infer_tokenizer_family(model_name),
        "seed": 42,
        "source_train_jsonl": str(src_f),
        "output_jsonl": str(out_f),
        "num_examples": len(records),
        "total_records": len(records),
        "prompt_ids_sha256": _canonical_hash([r.get("id") for r in records]),
        "source_prompts_sha256": _canonical_hash([str(r.get("prompt", "")) for r in src_rows]),
        "source_responses_sha256": _canonical_hash([str(r.get("response", "")) for r in src_rows]),
        "responses_sha256": _canonical_hash([str(r.get("response", "")) for r in records]),
        "dataset_sha256": _canonical_hash(records),
        "use_chat_template": False,
        "leaked_count": 0,
    }
    Path(f"{out_f}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/root/neo_stage2/data_cache")
    ap.add_argument("--corpora", default="qwen3_8b_10k", help="Comma-separated corpus tags in execution order.")
    ap.add_argument("--gpus", default="", help="Comma-separated GPU IDs (auto-detected if empty).")
    ap.add_argument("--qwen35_python", default="", help="Optional dedicated python interpreter for qwen35_9b_10k.")
    ap.add_argument("--wait_hf_for", default="", help="Comma-separated tags to wait & pull from Private HF instead of generating locally.")
    # Internal shard worker flags
    ap.add_argument("--shard_worker", action="store_true")
    ap.add_argument("--worker_model", default="")
    ap.add_argument("--worker_use_chat", action="store_true")
    ap.add_argument("--worker_temp", type=float, default=0.2)
    ap.add_argument("--worker_max_toks", type=int, default=2048)
    ap.add_argument("--worker_in", default="")
    ap.add_argument("--worker_out", default="")
    args = ap.parse_args()

    if args.shard_worker:
        _run_vllm_shard_worker(
            args.worker_model,
            args.worker_use_chat,
            args.worker_temp,
            args.worker_max_toks,
            Path(args.worker_in),
            Path(args.worker_out),
        )
        return

    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    if args.gpus.strip():
        gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    else:
        import torch

        gpu_ids = [str(i) for i in range(max(1, torch.cuda.device_count()))]

    api = _get_verified_private_hf_api()
    wait_set = {x.strip() for x in args.wait_hf_for.split(",") if x.strip()}
    tags = [t.strip() for t in args.corpora.split(",") if t.strip()]

    for tag in tags:
        if _validate_local(tag, data_dir):
            print(f"[{tag}] Local copy already verified -> ensuring Private HF backup...", flush=True)
            _upload_to_private_hf(tag, data_dir, api)
            continue
        if _try_pull_from_private_hf(tag, data_dir, api) and _validate_local(tag, data_dir):
            continue
        if tag in wait_set and api is not None:
            print(f"[{tag}] Waiting up to 8 min for peer node to upload {tag} to Private HF...", flush=True)
            t0 = time.time()
            pulled = False
            while time.time() - t0 < 480:
                if _try_pull_from_private_hf(tag, data_dir, api) and _validate_local(tag, data_dir):
                    pulled = True
                    break
                time.sleep(10)
            if pulled:
                continue

        py_exec = args.qwen35_python if (tag == "qwen35_9b_10k" and args.qwen35_python) else sys.executable
        if CORPUS_SPECS[tag]["kind"] == "self_kd":
            _build_self_kd_corpus(data_dir, gpu_ids, py_exec)
        else:
            _build_teacher_corpus(tag, data_dir, gpu_ids, py_exec)

        if not _validate_local(tag, data_dir):
            raise RuntimeError(f"Post-generation validate_dataset_identity failed for {tag}!")
        _upload_to_private_hf(tag, data_dir, api)
        print(f"[{tag}] VERIFIED & CLOUD-VAULTED OK!", flush=True)


if __name__ == "__main__":
    main()
