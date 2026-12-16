"""Zero-mutation forensic & multi-interface MATH-500 / GSM8K diagnostic runner (Wave-3 G1 / G4).

Leaves `eval_harness.py` and `data_pipeline.py` byte-for-byte untouched so the frozen
Core-6 evaluation protocol hash (`bc4005e786aa9e9668b0f8db3416c361da3bece898d346091b834e1a88471a18`)
is strictly preserved, while adding:
  1. Exact collated exported-model probe CE verification (`collate_distill_batch` + `evaluate_heldout_probe`
     reproducing `train_manifest.json` cutoff, `teacher_chat_prefix_align`, and `probe/valid_tokens`);
  2. Strict separation of Core-6 fallback accuracy (`extract_boxed_answer or extract_gsm8k_answer`),
     strict first-balanced-`\\boxed{}` accuracy, strict last-balanced-`\\boxed{}` accuracy, malformed box
     counts, and benchmark-specific literal vs. normalized 4-shot demonstration answer matches;
  3. Five diagnostic prompt protocols (`4shot_plain`, `0shot_template_only` [unchanged template with demos
     removed], `4shot_counterbalanced` [different 4-shot demo answers], `0shot_cot_instruct`, `chat_template`);
  4. Incremental per-interface full raw generation text archival (`.jsonl.zst` / `.jsonl.gz`) + protocol SHA-256.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from neo_modern.data_pipeline import (
    _build_gen_prompts_and_stops,
    load_benchmark_suites_from_hf,
)
from neo_modern.encrypted_ckpt_transport import compute_bytes_sha256
from neo_modern.eval_harness import (
    EvalConfig,
    compute_model_dir_weights_sha256,
    extract_boxed_answer,
    extract_gsm8k_answer,
    format_prompt_for_protocol,
    normalize_math_answer,
    normalize_numeric_str,
)
from neo_modern.train_kd import (
    collate_distill_batch,
    evaluate_heldout_probe,
    merge_saved_bundle_to_export_dir,
    tokenize_and_validate_sft_examples,
)

DIAG_FORENSICS_VERSION = "wave3_forensics_v2.0"

# Exact 4-shot demonstration answers in `eval_harness.py:337-359`
MATH_4SHOT_LITERAL_ANSWERS = frozenset({"[2,5)", "24", "16", "\\frac{5}{6}"})
MATH_4SHOT_NORMALIZED_ANSWERS = frozenset(
    x for x in (normalize_math_answer(a) for a in MATH_4SHOT_LITERAL_ANSWERS) if x is not None
)
MATH_4SHOT_LEGACY_E0_SET = frozenset({"[2,5)", "[2, 5)", "24", "\\text{24}", "16", "\\frac{5}{6}", "2", "12"})

GSM8K_4SHOT_LITERAL_ANSWERS = frozenset({"72", "10", "5", "42"})
GSM8K_4SHOT_NORMALIZED_ANSWERS = frozenset(
    x for x in (normalize_numeric_str(a) for a in GSM8K_4SHOT_LITERAL_ANSWERS) if x is not None
)

# Counterbalanced 4-shot prefix with distinct demonstration answers (`[-3,7)`, `35`, `18`, `\frac{7}{12}`)
COUNTERBALANCED_MATH_FEWSHOT_PREFIX = (
    "Problem:\nFind the domain of the expression $\\frac{\\sqrt{x+3}}{\\sqrt{7-x}}$.\n"
    "Solution:\nThe expressions inside each square root must be non-negative. Therefore, $x + 3 \\ge 0$ so $x \\ge -3$, "
    "and $7 - x > 0$ so $x < 7$. Therefore, the domain is $[-3, 7)$. The final answer is $\\boxed{[-3,7)}$.\n\n"
    "Problem:\nIf $\\det \\mathbf{A} = 5$ and $\\det \\mathbf{B} = 7$, then find $\\det (\\mathbf{A} \\mathbf{B})$.\n"
    "Solution:\nWe have $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (5)(7) = 35$. "
    "The final answer is $\\boxed{35}$.\n\n"
    "Problem:\nA crate holds two 27-pound blocks lifted 10 times. Using two 15-pound blocks instead, how many lifts match the total weight?\n"
    "Solution:\nTotal weight is $2 \\cdot 10 \\cdot 27 = 540$ pounds. With $2 \\cdot 15 \\cdot n = 30n = 540$, we get $n = 18$. "
    "The final answer is $\\boxed{18}$.\n\n"
    "Problem:\nCompute $\\frac{1}{3} + \\frac{1}{4}$.\n"
    "Solution:\nFinding a common denominator of 12, we get $\\frac{4}{12} + \\frac{3}{12} = \\frac{7}{12}$. "
    "The final answer is $\\boxed{\\frac{7}{12}}$.\n\n"
)
COUNTERBALANCED_MATH_ANSWERS_NORM = frozenset(
    x for x in (normalize_math_answer(a) for a in ("[-3,7)", "35", "18", "\\frac{7}{12}")) if x is not None
)

# Counterbalanced GSM8K 4-shot prefix with distinct numeric answers (`19`, `63`, `84`, `135`) disjoint from (`72`, `10`, `5`, `42`)
COUNTERBALANCED_GSM8K_FEWSHOT_PREFIX = (
    "Question: Mia had 31 stickers. She gave 7 to Leo and 5 to Ava. How many stickers does Mia have left?\n"
    "Answer: Mia gave away 7 + 5 = 12 stickers in total. Subtracting from 31 gives 31 - 12 = 19. #### 19\n\n"
    "Question: A baker packs 9 muffins into each box. How many muffins are needed to fill 7 boxes?\n"
    "Answer: Each of the 7 boxes holds 9 muffins, so 9 * 7 = 63 muffins are needed. #### 63\n\n"
    "Question: Noah reads 14 pages every evening. How many pages will he read in 6 evenings?\n"
    "Answer: Multiplying 14 pages per evening by 6 evenings gives 14 * 6 = 84 pages. #### 84\n\n"
    "Question: A ticket costs $27. How much do 5 tickets cost altogether?\n"
    "Answer: Five tickets at $27 each cost 27 * 5 = 135 dollars. #### 135\n\n"
)
COUNTERBALANCED_GSM8K_ANSWERS_NORM = frozenset(
    x for x in (normalize_numeric_str(a) for a in ("19", "63", "84", "135")) if x is not None
)


def load_jsonl_records(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def extract_all_boxed_with_malformed(text: str) -> Tuple[List[str], int]:
    """Return `(balanced_boxes_in_order, malformed_unclosed_box_count)`."""
    boxes: List[str] = []
    malformed = 0
    idx = 0
    needle = "\\boxed{"
    n = len(text)
    while idx < n:
        pos = text.find(needle, idx)
        if pos == -1:
            break
        depth = 0
        start = pos + len(needle)
        end_pos = -1
        for p in range(start, n):
            ch = text[p]
            if ch == "{":
                depth += 1
            elif ch == "}":
                if depth == 0:
                    end_pos = p
                    break
                depth -= 1
        if end_pos == -1:
            malformed += 1
            idx = start
            continue
        boxes.append(text[start:end_pos].strip())
        idx = end_pos + 1
    return boxes, malformed


def build_math_diagnostic_prompts_and_stops(
    bname: str,
    items: Sequence[Dict[str, Any]],
    interface_mode: str,
    tokenizer: Any,
) -> Tuple[List[str], Optional[List[str]], str]:
    """Build prompts & stop strings across 5 controlled diagnostic interfaces."""
    if interface_mode == "4shot_plain":
        cfg = EvalConfig(protocol="plain_fewshot", max_tokens=2048)
        return _build_gen_prompts_and_stops(bname, items, cfg, tokenizer)
    if interface_mode == "0shot_template_only":
        # Exact same template as 4shot_plain (`Problem:\n...\nSolution:\n` or `Question: ...\nAnswer:`) with ONLY demos removed!
        if bname == "math500":
            prompts = [f"Problem:\n{str(it['question']).strip()}\nSolution:\n" for it in items]
            return prompts, ["\nProblem:", "\n\nProblem:"], "plain_0shot_template_only"
        prompts = [f"Question: {str(it['question']).strip()}\nAnswer:" for it in items]
        return prompts, ["\nQuestion:", "\n\nQuestion:"], "plain_0shot_template_only"
    if interface_mode == "4shot_counterbalanced":
        if bname == "math500":
            prompts = [f"{COUNTERBALANCED_MATH_FEWSHOT_PREFIX}Problem:\n{str(it['question']).strip()}\nSolution:\n" for it in items]
            return prompts, ["\nProblem:", "\n\nProblem:"], "plain_4shot_counterbalanced"
        prompts = [f"{COUNTERBALANCED_GSM8K_FEWSHOT_PREFIX}Question: {str(it['question']).strip()}\nAnswer:" for it in items]
        return prompts, ["\nQuestion:", "\n\nQuestion:"], "plain_4shot_counterbalanced"
    if interface_mode == "0shot_cot_instruct":
        if bname == "math500":
            prompts = [
                f"Problem:\n{str(it['question']).strip()}\n"
                "Please reason step by step, and put your final answer within \\boxed{}.\nSolution:\n"
                for it in items
            ]
            return prompts, ["\nProblem:", "\n\nProblem:"], "plain_0shot_cot"
        prompts = [
            f"Question: {str(it['question']).strip()}\n"
            "Please reason step by step, and end your final numeric answer with #### <answer>.\nAnswer:"
            for it in items
        ]
        return prompts, ["\nQuestion:", "\n\nQuestion:"], "plain_0shot_cot"
    if interface_mode == "chat_template":
        suffix = (
            "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
            if bname == "math500"
            else "\n\nPlease reason step by step, and end your final answer with `#### <answer>`."
        )
        prompts = [
            format_prompt_for_protocol(
                str(it["question"]).strip() + suffix,
                "chat_template",
                tokenizer=tokenizer,
            )
            for it in items
        ]
        stops: List[str] = ["<|im_end|>", "<|endoftext|>"]
        eos_tok = getattr(tokenizer, "eos_token", None)
        if isinstance(eos_tok, str) and eos_tok and eos_tok not in stops:
            stops.append(eos_tok)
        return prompts, stops, "chat_template"
    raise ValueError(f"Unsupported interface_mode={interface_mode!r}")


def compute_diagnostic_protocol_hash(
    interfaces: Sequence[str],
    benchmarks: Sequence[str],
    max_tokens: int,
) -> str:
    payload = {
        "version": DIAG_FORENSICS_VERSION,
        "interfaces": list(interfaces),
        "benchmarks": list(benchmarks),
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "top_p": 1.0,
        "counterbalanced_prefix_sha256": hashlib.sha256(
            (COUNTERBALANCED_MATH_FEWSHOT_PREFIX + "\n---\n" + COUNTERBALANCED_GSM8K_FEWSHOT_PREFIX).encode("utf-8")
        ).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def score_forensic_math_item(
    bname: str,
    gold_raw: str,
    text: str,
    num_tokens: int,
    finish_reason: Optional[str],
    stop_reason: Any,
    item_id: Any,
) -> Dict[str, Any]:
    """Strictly separate Core-6 fallback accuracy from strict first-balanced-box & last-balanced-box accuracy."""
    boxes, malformed_box_cnt = extract_all_boxed_with_malformed(text)
    if bname == "math500":
        core6_parsed = extract_boxed_answer(text) or extract_gsm8k_answer(text)
        strict_first_box = boxes[0] if len(boxes) >= 1 else None
        strict_last_box = boxes[-1] if len(boxes) >= 1 else None

        gold_norm = normalize_math_answer(gold_raw)
        core6_norm = normalize_math_answer(core6_parsed)
        first_box_norm = normalize_math_answer(strict_first_box)
        last_box_norm = normalize_math_answer(strict_last_box)

        core6_ok = float(core6_norm is not None and gold_norm is not None and core6_norm == gold_norm)
        strict_first_ok = float(first_box_norm is not None and gold_norm is not None and first_box_norm == gold_norm)
        strict_last_ok = float(last_box_norm is not None and gold_norm is not None and last_box_norm == gold_norm)

        demo_lit_wrong = (not core6_ok) and (str(core6_parsed or "").strip() in MATH_4SHOT_LITERAL_ANSWERS)
        demo_norm_wrong = (not core6_ok) and (core6_norm in MATH_4SHOT_NORMALIZED_ANSWERS)
        counter_demo_norm_wrong = (not core6_ok) and (core6_norm in COUNTERBALANCED_MATH_ANSWERS_NORM)
        legacy_e0_wrong = (not core6_ok) and (str(core6_parsed or "").strip() in MATH_4SHOT_LEGACY_E0_SET)
    else:
        core6_parsed = extract_gsm8k_answer(text)
        strict_first_box = None
        strict_last_box = None
        gold_norm = normalize_numeric_str(gold_raw)
        core6_norm = normalize_numeric_str(core6_parsed)
        core6_ok = float(core6_norm is not None and gold_norm is not None and core6_norm == gold_norm)
        strict_first_ok = core6_ok
        strict_last_ok = core6_ok
        demo_lit_wrong = (not core6_ok) and (str(core6_parsed or "").strip() in GSM8K_4SHOT_LITERAL_ANSWERS)
        demo_norm_wrong = (not core6_ok) and (core6_norm in GSM8K_4SHOT_NORMALIZED_ANSWERS)
        counter_demo_norm_wrong = (not core6_ok) and (core6_norm in COUNTERBALANCED_GSM8K_ANSWERS_NORM)
        legacy_e0_wrong = demo_lit_wrong

    return {
        "benchmark": bname,
        "id": item_id,
        "gold": gold_raw,
        "gold_norm": gold_norm,
        "num_tokens": int(num_tokens),
        "finish_reason": finish_reason,
        "stop_reason": stop_reason,
        "num_balanced_boxes": len(boxes),
        "malformed_unclosed_boxes": malformed_box_cnt,
        "all_boxes": boxes[:8],
        "core6_parsed": core6_parsed,
        "strict_first_box": strict_first_box,
        "strict_last_box": strict_last_box,
        "core6_correct": core6_ok,
        "strict_first_box_correct": strict_first_ok,
        "strict_last_box_correct": strict_last_ok,
        "first_right_last_wrong": bool(strict_first_ok == 1.0 and strict_last_ok == 0.0),
        "first_wrong_last_right": bool(strict_first_ok == 0.0 and strict_last_ok == 1.0),
        "demo_literal_wrong": bool(demo_lit_wrong),
        "demo_normalized_wrong": bool(demo_norm_wrong),
        "counterbalanced_demo_normalized_wrong": bool(counter_demo_norm_wrong),
        "legacy_e0_wrong": bool(legacy_e0_wrong),
        "text": text,
    }


def _write_compressed_jsonl(rows: Sequence[Dict[str, Any]], base_path: Path) -> Path:
    payload = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")
    try:
        import zstandard as zstd  # type: ignore

        out_p = base_path.with_suffix(".jsonl.zst")
        tmp_p = base_path.with_suffix(".jsonl.zst.tmp")
        tmp_p.write_bytes(zstd.ZstdCompressor(level=5).compress(payload))
        os.replace(str(tmp_p), str(out_p))
        return out_p
    except ImportError:
        out_p = base_path.with_suffix(".jsonl.gz")
        tmp_p = base_path.with_suffix(".jsonl.gz.tmp")
        tmp_p.write_bytes(gzip.compress(payload))
        os.replace(str(tmp_p), str(out_p))
        return out_p


def compare_exported_model_dirs(dir_a: str | Path, dir_b: str | Path) -> Dict[str, Any]:
    """Compare all floating/integer weight tensors across two exported HF model directories (`in_process` vs `remerge`)."""
    from safetensors.torch import load_file

    pa = Path(dir_a)
    pb = Path(dir_b)

    def _load_all_tensors(d: Path) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        st_files = sorted(d.glob("*.safetensors"))
        if st_files:
            for sf in st_files:
                out.update(load_file(str(sf), device="cpu"))
            return out
        bin_files = sorted(d.glob("pytorch_model*.bin"))
        for bf in bin_files:
            sd = torch.load(str(bf), map_location="cpu", weights_only=True)
            if isinstance(sd, dict):
                out.update(sd)
        return out

    ta = _load_all_tensors(pa)
    tb = _load_all_tensors(pb)
    if not ta or not tb:
        raise RuntimeError(f"Empty exported weight tensor set in compare_exported_model_dirs: len(a)={len(ta)}, len(b)={len(tb)}")
    keys_a = set(ta.keys())
    keys_b = set(tb.keys())
    if keys_a != keys_b:
        raise RuntimeError(
            f"Exported model key mismatch: only_in_a={sorted(keys_a - keys_b)[:10]}, only_in_b={sorted(keys_b - keys_a)[:10]}"
        )
    max_abs_diff = 0.0
    mismatched_keys: List[str] = []
    for k in sorted(keys_a):
        va = ta[k]
        vb = tb[k]
        if va.shape != vb.shape or va.dtype != vb.dtype:
            raise RuntimeError(f"Exported tensor shape/dtype mismatch on {k}: {va.shape}/{va.dtype} vs {vb.shape}/{vb.dtype}")
        if va.numel() > 0 and (not bool(torch.isfinite(va).all().item()) or not bool(torch.isfinite(vb).all().item())):
            raise RuntimeError(f"Non-finite (NaN/Inf) exported tensor values detected on {k}!")
        diff = float((va.to(torch.float32) - vb.to(torch.float32)).abs().max().item()) if va.numel() > 0 else 0.0
        if not math.isfinite(diff):
            raise RuntimeError(f"Non-finite exported tensor diff on {k}: {diff}")
        bitwise_eq = (
            bool(torch.equal(va.detach().cpu().contiguous().view(torch.uint8), vb.detach().cpu().contiguous().view(torch.uint8)))
            if va.numel() > 0
            else True
        )
        if not bitwise_eq and diff == 0.0:
            diff = float.fromhex("0x1.0p-149")
        if diff > max_abs_diff:
            max_abs_diff = diff
        if diff > 0.0 or (not bitwise_eq):
            mismatched_keys.append(k)
    sha_a = compute_model_dir_weights_sha256(pa)
    sha_b = compute_model_dir_weights_sha256(pb)
    return {
        "n_tensors": len(keys_a),
        "mismatched_tensor_count": len(mismatched_keys),
        "mismatched_keys_sample": mismatched_keys[:16],
        "max_abs_diff": max_abs_diff,
        "exact_zero_diff": bool(math.isfinite(max_abs_diff) and max_abs_diff == 0.0 and len(mismatched_keys) == 0),
        "dir_a_weights_sha256": sha_a,
        "dir_b_weights_sha256": sha_b,
        "weights_sha256_equal": bool(sha_a == sha_b),
    }


def verify_exported_model_probe_ce(
    exported_model_dir: str | Path,
    probe_jsonl: str | Path,
    *,
    train_manifest: Optional[Dict[str, Any]] = None,
    expected_final_probe_rec: Optional[Dict[str, Any]] = None,
    expected_probe_sha256: Optional[str] = None,
    max_allowed_ce_diff: float = 0.01,
    enforce_gate: bool = False,
) -> Dict[str, Any]:
    """Reload merged BF16 export and compute exact teacher-forced `probe/ce` against `probe_trace.jsonl`."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not probe_jsonl or not Path(probe_jsonl).is_file():
        raise FileNotFoundError(f"Probe JSONL required for export CE verification does not exist: {probe_jsonl!r}")
    if enforce_gate:
        if train_manifest is None or not isinstance(train_manifest, dict):
            raise RuntimeError("Export probe consistency gate (enforce_gate=True) requires non-empty train_manifest!")
        if expected_final_probe_rec is None or not isinstance(expected_final_probe_rec, dict):
            raise RuntimeError("Export probe consistency gate (enforce_gate=True) requires non-empty expected_final_probe_rec!")

    probe_sha = compute_bytes_sha256(probe_jsonl)
    manifest_probe_sha = str((train_manifest or {}).get("probe_sha256") or "").strip() or None
    if expected_probe_sha256 and manifest_probe_sha and expected_probe_sha256 != manifest_probe_sha:
        raise RuntimeError(
            f"Contradictory expected_probe_sha256 ({expected_probe_sha256}) vs train_manifest['probe_sha256'] ({manifest_probe_sha})!"
        )
    eff_expected_probe_sha = expected_probe_sha256 or manifest_probe_sha
    if enforce_gate and (not eff_expected_probe_sha or len(eff_expected_probe_sha) != 64):
        raise RuntimeError(
            "Export probe consistency gate (enforce_gate=True) requires 64-char hex expected_probe_sha256 or train_manifest['probe_sha256']!"
        )
    if eff_expected_probe_sha and probe_sha != eff_expected_probe_sha:
        raise RuntimeError(
            f"Probe dataset SHA-256 mismatch: actual {probe_sha} != expected {eff_expected_probe_sha}"
        )

    if expected_final_probe_rec is not None:
        if "probe/ce" not in expected_final_probe_rec or "probe/valid_tokens" not in expected_final_probe_rec:
            raise KeyError(f"Final probe record missing 'probe/ce' or 'probe/valid_tokens': {list(expected_final_probe_rec.keys())}")
        raw_rec_step = expected_final_probe_rec.get("step")
        if type(raw_rec_step) is not int or raw_rec_step <= 0:
            raise RuntimeError(f"Final probe record requires positive integer step, got {raw_rec_step!r}")
        if train_manifest is not None:
            man_rid = str(train_manifest.get("run_id") or "")
            rec_rid = str(expected_final_probe_rec.get("run_id") or "")
            if not man_rid or rec_rid != man_rid:
                raise RuntimeError(f"Probe record run_id mismatch: {rec_rid!r} != manifest {man_rid!r}")
            comp_steps = train_manifest.get("completed_steps")
            targ_steps = train_manifest.get("target_steps")
            if type(comp_steps) is not int or type(targ_steps) is not int:
                raise RuntimeError(
                    f"Manifest completed_steps ({comp_steps!r}) and target_steps ({targ_steps!r}) must be strict integers"
                )
            if comp_steps <= 0 or targ_steps <= 0 or comp_steps != targ_steps or raw_rec_step != comp_steps:
                raise RuntimeError(
                    f"Stale or incomplete final probe step for {man_rid}: probe_step={raw_rec_step}, "
                    f"completed_steps={comp_steps}, target_steps={targ_steps}"
                )
        pre_inproc_ce = float(expected_final_probe_rec["probe/ce"])
        pre_inproc_toks = float(expected_final_probe_rec["probe/valid_tokens"])
        if not math.isfinite(pre_inproc_ce) or not math.isfinite(pre_inproc_toks) or pre_inproc_toks <= 0.0:
            raise RuntimeError(
                f"Invalid non-finite or non-positive in-process probe record: ce={pre_inproc_ce}, valid_tokens={pre_inproc_toks}"
            )

    cfg_dict = (train_manifest or {}).get("config") or {}
    cutoff_len = int(cfg_dict.get("cutoff_len") or 4096)
    mb = max(1, int(cfg_dict.get("per_device_batch_size") or 4))
    ignore_idx = int(cfg_dict.get("ignore_index") or -100)
    prefix_align = bool(cfg_dict.get("teacher_chat_prefix_align") or False)
    teacher_tok_name = cfg_dict.get("teacher_tokenizer_name_or_path") or cfg_dict.get("teacher_model")

    has_cuda_dev = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    device = torch.device("cuda:0" if has_cuda_dev else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(str(exported_model_dir))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    teacher_tok = None
    teacher_pad_id = tok.pad_token_id
    if prefix_align and teacher_tok_name:
        teacher_tok = AutoTokenizer.from_pretrained(str(teacher_tok_name))
        if teacher_tok.pad_token_id is None:
            teacher_tok.pad_token = teacher_tok.eos_token
        teacher_pad_id = teacher_tok.pad_token_id

    raw_probe = load_jsonl_records(probe_jsonl)
    probe_items, _ = tokenize_and_validate_sft_examples(
        raw_probe,
        tok,
        cutoff_len=cutoff_len,
        truncation_policy="drop",
        ignore_index=ignore_idx,
        teacher_tokenizer=teacher_tok,
        teacher_chat_prefix_align=prefix_align,
    )
    if not probe_items:
        raise RuntimeError(f"Probe tokenization produced 0 items from {probe_jsonl}")

    batches = [
        collate_distill_batch(
            probe_items[i : i + mb],
            tok.pad_token_id,
            ignore_index=ignore_idx,
            teacher_pad_token_id=teacher_pad_id,
        )
        for i in range(0, len(probe_items), mb)
    ]

    model = AutoModelForCausalLM.from_pretrained(str(exported_model_dir), torch_dtype=dtype).to(device)
    model.eval()
    try:
        res = evaluate_heldout_probe(
            model,
            None,
            batches,
            objective="ce",
            ignore_index=ignore_idx,
            use_bf16=(device.type == "cuda"),
        )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    exported_ce = float(res["probe/ce"])
    exported_valid_toks = float(res["probe/valid_tokens"])
    if not math.isfinite(exported_ce) or not math.isfinite(exported_valid_toks) or exported_valid_toks <= 0.0:
        raise RuntimeError(f"Invalid exported probe metrics: ce={exported_ce}, valid_tokens={exported_valid_toks}")

    probe_sha = compute_bytes_sha256(probe_jsonl)
    manifest_probe_sha = str((train_manifest or {}).get("probe_sha256") or "").strip() or None
    if expected_probe_sha256 and manifest_probe_sha and expected_probe_sha256 != manifest_probe_sha:
        raise RuntimeError(
            f"Contradictory expected_probe_sha256 ({expected_probe_sha256}) vs train_manifest['probe_sha256'] ({manifest_probe_sha})!"
        )
    eff_expected_probe_sha = expected_probe_sha256 or manifest_probe_sha
    if eff_expected_probe_sha and probe_sha != eff_expected_probe_sha:
        raise RuntimeError(
            f"Probe dataset SHA-256 mismatch: actual {probe_sha} != expected {eff_expected_probe_sha}"
        )

    exported_model_w_sha = compute_model_dir_weights_sha256(exported_model_dir)
    gate_info: Dict[str, Any] = {
        "probe_sha256": probe_sha,
        "expected_probe_sha256": eff_expected_probe_sha,
        "exported_weights_sha256": exported_model_w_sha,
        "exported_probe_ce": exported_ce,
        "exported_valid_tokens": exported_valid_toks,
        "cutoff_len": cutoff_len,
        "micro_batch": mb,
    }
    if train_manifest is not None and isinstance(train_manifest, dict):
        if train_manifest.get("run_id"):
            gate_info["run_id"] = str(train_manifest["run_id"])
        if train_manifest.get("weights_sha256"):
            gate_info["source_weights_sha256"] = str(train_manifest["weights_sha256"])
        if train_manifest.get("training_hash"):
            gate_info["training_hash"] = str(train_manifest["training_hash"])
    if expected_final_probe_rec is not None:
        if "probe/ce" not in expected_final_probe_rec or "probe/valid_tokens" not in expected_final_probe_rec:
            raise KeyError(f"Final probe record missing 'probe/ce' or 'probe/valid_tokens': {list(expected_final_probe_rec.keys())}")
        raw_rec_step2 = expected_final_probe_rec.get("step")
        if type(raw_rec_step2) is not int or raw_rec_step2 <= 0:
            raise RuntimeError(f"Final probe record requires positive integer step, got {raw_rec_step2!r}")
        if train_manifest is not None:
            man_rid = str(train_manifest.get("run_id") or "")
            rec_rid = str(expected_final_probe_rec.get("run_id") or "")
            if not man_rid or rec_rid != man_rid:
                raise RuntimeError(f"Probe record run_id mismatch: {rec_rid!r} != manifest {man_rid!r}")
            comp_steps = train_manifest.get("completed_steps")
            targ_steps = train_manifest.get("target_steps")
            if type(comp_steps) is not int or type(targ_steps) is not int:
                raise RuntimeError(
                    f"Manifest completed_steps ({comp_steps!r}) and target_steps ({targ_steps!r}) must be strict integers"
                )
            if comp_steps <= 0 or targ_steps <= 0 or comp_steps != targ_steps or raw_rec_step2 != comp_steps:
                raise RuntimeError(
                    f"Stale or incomplete final probe step for {man_rid}: probe_step={raw_rec_step2}, "
                    f"completed_steps={comp_steps}, target_steps={targ_steps}"
                )
        inproc_ce = float(expected_final_probe_rec["probe/ce"])
        inproc_toks = float(expected_final_probe_rec["probe/valid_tokens"])
        if (
            not math.isfinite(inproc_ce)
            or not math.isfinite(inproc_toks)
            or inproc_toks <= 0.0
            or abs(inproc_toks - exported_valid_toks) > 1e-3
        ):
            raise RuntimeError(
                f"Invalid or mismatched probe token-count/CE between in-process (ce={inproc_ce}, toks={inproc_toks}) "
                f"and exported (ce={exported_ce}, toks={exported_valid_toks})!"
            )
        abs_diff = abs(exported_ce - inproc_ce)
        gate_info["inproc_final_probe_ce"] = inproc_ce
        gate_info["inproc_valid_tokens"] = inproc_toks
        gate_info["inproc_final_step"] = expected_final_probe_rec.get("step")
        gate_info["abs_probe_ce_diff"] = abs_diff
        gate_info["passed"] = bool(math.isfinite(abs_diff) and abs_diff <= max_allowed_ce_diff)
        if enforce_gate and not gate_info["passed"]:
            raise RuntimeError(
                f"Export failed probe consistency gate: |exported_ce ({exported_ce:.6f}) - inproc_ce ({inproc_ce:.6f})| "
                f"= {abs_diff:.6f} > {max_allowed_ce_diff}"
            )
    return gate_info


def run_forensic_eval_on_target(
    label: str,
    model_or_bundle: str,
    out_dir: Path,
    *,
    is_bundle: bool,
    interfaces: Sequence[str],
    benchmarks: Sequence[str],
    probe_jsonl: Optional[str] = None,
    expected_source_weights_sha256: Optional[str] = None,
    expected_training_hash: Optional[str] = None,
    expected_probe_sha256: Optional[str] = None,
    provenance_dir: Optional[str | Path] = None,
    remerged_export_out_dir: Optional[str | Path] = None,
    gpu_memory_utilization: float = 0.78,
    max_tokens: int = 2048,
    enforce_probe_gate: bool = True,
    enforce_hardware_gate: bool = True,
) -> Dict[str, Any]:
    """Evaluate an HF model, merged export dir, or saved LoRA/Full bundle across interfaces with full text archival."""
    from neo_modern.orchestrator import (
        _collect_software_stack_versions,
        detect_hardware_profile,
        validate_wave3_datacenter_hardware,
    )
    from transformers import AutoTokenizer

    try:
        diag_profile: Optional[Any] = detect_hardware_profile(strict_arch_check=False)
    except RuntimeError:
        if enforce_hardware_gate:
            raise
        diag_profile = None
    if enforce_hardware_gate:
        assert diag_profile is not None
        validate_wave3_datacenter_hardware(diag_profile, context_label=f"diag_math_forensics:{label}")

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_export_root: Optional[Path] = None
    eval_path = model_or_bundle
    bundle_sha: Optional[str] = None
    bundle_train_hash: Optional[str] = None
    train_manifest: Optional[Dict[str, Any]] = None
    final_probe_rec: Optional[Dict[str, Any]] = None
    pdir = Path(model_or_bundle) if is_bundle else (Path(provenance_dir) if provenance_dir else None)

    if is_bundle:
        bdir = Path(model_or_bundle)
        meta = json.loads((bdir / "adapter_meta.json").read_text(encoding="utf-8"))
        w_file = bdir / str(meta["weights_file"])
        actual_w_sha = compute_model_dir_weights_sha256(w_file)
        bundle_sha = str(meta.get("weights_sha256") or actual_w_sha)
        if bundle_sha != actual_w_sha:
            raise RuntimeError(f"Bundle {bdir} weights_sha256 mismatch: meta={bundle_sha} vs actual={actual_w_sha}")
        if expected_source_weights_sha256 and bundle_sha != expected_source_weights_sha256:
            raise RuntimeError(
                f"Historical identity mismatch for {label}: got {bundle_sha} != expected {expected_source_weights_sha256}"
            )
        bundle_train_hash = str(meta.get("training_hash") or "").strip() or None
        man_p = bdir / "train_manifest.json"
        if man_p.is_file():
            train_manifest = json.loads(man_p.read_text(encoding="utf-8"))
            man_w_sha = str(train_manifest.get("weights_sha256") or "").strip() or None
            if man_w_sha and man_w_sha != actual_w_sha:
                raise RuntimeError(
                    f"Bundle {bdir} train_manifest.weights_sha256={man_w_sha} contradicts actual adapter weights_sha256={actual_w_sha}!"
                )
            man_th = str(train_manifest.get("training_hash") or "").strip() or None
            if bundle_train_hash and man_th and bundle_train_hash != man_th:
                raise RuntimeError(f"Bundle {bdir} training_hash mismatch: adapter_meta={bundle_train_hash} vs manifest={man_th}")
            bundle_train_hash = bundle_train_hash or man_th
        if expected_training_hash and bundle_train_hash != expected_training_hash:
            raise RuntimeError(
                f"Historical training_hash mismatch for {label}: got {bundle_train_hash!r} != expected {expected_training_hash!r}"
            )
        ptrace = bdir / "probe_trace.jsonl"
        if ptrace.is_file():
            lines = [json.loads(ln) for ln in ptrace.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                final_probe_rec = lines[-1]
                if train_manifest and final_probe_rec.get("run_id") != train_manifest.get("run_id"):
                    raise RuntimeError("probe_trace.jsonl run_id does not match train_manifest.json!")
        if enforce_probe_gate:
            if not probe_jsonl or not Path(probe_jsonl).is_file():
                raise RuntimeError(f"Bundle forensic eval {label} requires existing --probe_jsonl when enforce_probe_gate=True!")
            if train_manifest is None or final_probe_rec is None:
                raise RuntimeError(
                    f"Bundle forensic eval {label} missing mandatory train_manifest.json or non-empty probe_trace.jsonl in {bdir}!"
                )
        if remerged_export_out_dir:
            target_merge_dir = Path(remerged_export_out_dir)
            if target_merge_dir.exists():
                shutil.rmtree(target_merge_dir, ignore_errors=True)
            target_merge_dir.parent.mkdir(parents=True, exist_ok=True)
        else:
            tmp_dir_parent = "/var/tmp" if Path("/var/tmp").is_dir() else None
            tmp_export_root = Path(tempfile.mkdtemp(prefix=f"diag_remerge_{label}_", dir=tmp_dir_parent))
            target_merge_dir = tmp_export_root / "merged"
        exported = merge_saved_bundle_to_export_dir(
            bdir,
            target_merge_dir,
            wise_ft_lambdas="1.0",
            bf16=torch.cuda.is_available(),
        )
        eval_path = str(exported[0][1])
    elif pdir is not None and pdir.is_dir():
        if (pdir / "adapter_meta.json").is_file():
            am_obj = json.loads((pdir / "adapter_meta.json").read_text(encoding="utf-8"))
            bundle_sha = str(am_obj.get("weights_sha256") or "") or None
            bundle_train_hash = str(am_obj.get("training_hash") or "") or None
        if (pdir / "train_manifest.json").is_file():
            train_manifest = json.loads((pdir / "train_manifest.json").read_text(encoding="utf-8"))
            man_w_sha2 = str(train_manifest.get("weights_sha256") or "").strip() or None
            if bundle_sha and man_w_sha2 and bundle_sha != man_w_sha2:
                raise RuntimeError(
                    f"Provenance {pdir} weights_sha256 conflict: adapter_meta={bundle_sha} != train_manifest={man_w_sha2}!"
                )
            man_th2 = str(train_manifest.get("training_hash") or "").strip() or None
            if bundle_train_hash and man_th2 and bundle_train_hash != man_th2:
                raise RuntimeError(
                    f"Provenance {pdir} training_hash conflict: adapter_meta={bundle_train_hash} != train_manifest={man_th2}!"
                )
            bundle_sha = bundle_sha or man_w_sha2
            bundle_train_hash = bundle_train_hash or man_th2
        if expected_source_weights_sha256 and bundle_sha != expected_source_weights_sha256:
            raise RuntimeError(f"Provenance source_weights_sha256 mismatch for {label}: {bundle_sha} != {expected_source_weights_sha256}")
        if expected_training_hash and bundle_train_hash != expected_training_hash:
            raise RuntimeError(f"Provenance training_hash mismatch for {label}: {bundle_train_hash} != {expected_training_hash}")
        if (pdir / "probe_trace.jsonl").is_file():
            lines = [json.loads(ln) for ln in (pdir / "probe_trace.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                final_probe_rec = lines[-1]
        if enforce_probe_gate:
            if not probe_jsonl or not Path(probe_jsonl).is_file() or train_manifest is None or final_probe_rec is None:
                raise RuntimeError(
                    f"Exported-dir forensic eval {label} with provenance_dir requires probe_jsonl, train_manifest.json, and probe_trace.jsonl!"
                )

    try:
        merged_sha = compute_model_dir_weights_sha256(eval_path) if Path(eval_path).is_dir() else "hf_hub_repo"
        probe_gate: Dict[str, Any] = {}
        must_check_probe = bool((is_bundle or pdir is not None) and enforce_probe_gate)
        if must_check_probe or (probe_jsonl and Path(probe_jsonl).is_file()):
            if not probe_jsonl or not Path(probe_jsonl).is_file():
                raise RuntimeError(f"Missing required probe_jsonl for {label} when enforce_probe_gate=True")
            probe_gate = verify_exported_model_probe_ce(
                eval_path,
                probe_jsonl,
                train_manifest=train_manifest,
                expected_final_probe_rec=final_probe_rec,
                expected_probe_sha256=expected_probe_sha256,
                enforce_gate=must_check_probe,
            )

        suites = load_benchmark_suites_from_hf(names=list(benchmarks))
        tokenizer = AutoTokenizer.from_pretrained(eval_path)
        proto_hash = compute_diagnostic_protocol_hash(interfaces, benchmarks, max_tokens)

        from vllm import LLM, SamplingParams  # type: ignore

        llm = LLM(
            model=eval_path,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max(max_tokens + 1536, 4096),
        )
        results_by_iface: Dict[str, Any] = {}
        iface_archives: Dict[str, str] = {}
        try:
            for iface in interfaces:
                iface_res: Dict[str, Any] = {}
                iface_rows: List[Dict[str, Any]] = []
                for bname in benchmarks:
                    items = suites[bname]
                    prompts, stops, eff_proto = build_math_diagnostic_prompts_and_stops(bname, items, iface, tokenizer)
                    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens, stop=stops)
                    if eff_proto == "chat_template":
                        p_in: Any = [{"prompt_token_ids": tokenizer.encode(p, add_special_tokens=False)} for p in prompts]
                    else:
                        p_in = prompts
                    outputs = llm.generate(p_in, sampling)
                    if len(outputs) != len(items):
                        raise RuntimeError(f"Generation count mismatch on {bname}/{iface}: {len(outputs)} != {len(items)}")

                    scored_rows: List[Dict[str, Any]] = []
                    seen_ids = set()
                    for it, out in zip(items, outputs):
                        iid = str(it.get("id") or "")
                        if not iid or iid in seen_ids:
                            raise RuntimeError(f"Duplicate or empty item ID {iid!r} in {bname}/{iface}")
                        seen_ids.add(iid)
                        comp = out.outputs[0]
                        rec = score_forensic_math_item(
                            bname=bname,
                            gold_raw=str(it["answer"]).strip(),
                            text=comp.text,
                            num_tokens=len(comp.token_ids),
                            finish_reason=comp.finish_reason,
                            stop_reason=getattr(comp, "stop_reason", None),
                            item_id=iid,
                        )
                        rec["interface"] = iface
                        rec["label"] = label
                        scored_rows.append(rec)
                        iface_rows.append(rec)

                    n = len(scored_rows)
                    iface_res[bname] = {
                        "n_items": n,
                        "core6_fallback_acc": sum(r["core6_correct"] for r in scored_rows) / n,
                        "strict_first_box_acc": sum(r["strict_first_box_correct"] for r in scored_rows) / n,
                        "strict_last_box_acc": sum(r["strict_last_box_correct"] for r in scored_rows) / n,
                        "strict_first_minus_last_pp": (
                            sum(r["strict_first_box_correct"] - r["strict_last_box_correct"] for r in scored_rows)
                            / n
                            * 100.0
                        ),
                        "first_right_last_wrong_rate": sum(1.0 for r in scored_rows if r["first_right_last_wrong"]) / n,
                        "first_wrong_last_right_rate": sum(1.0 for r in scored_rows if r["first_wrong_last_right"]) / n,
                        "zero_box_rate": sum(1.0 for r in scored_rows if r["num_balanced_boxes"] == 0) / n,
                        "multi_box_rate": sum(1.0 for r in scored_rows if r["num_balanced_boxes"] >= 2) / n,
                        "malformed_box_rate": sum(1.0 for r in scored_rows if r["malformed_unclosed_boxes"] > 0) / n,
                        "demo_literal_wrong_rate": sum(1.0 for r in scored_rows if r["demo_literal_wrong"]) / n,
                        "demo_normalized_wrong_rate": sum(1.0 for r in scored_rows if r["demo_normalized_wrong"]) / n,
                        "counterbalanced_demo_wrong_rate": sum(
                            1.0 for r in scored_rows if r["counterbalanced_demo_normalized_wrong"]
                        )
                        / n,
                        "legacy_e0_wrong_rate": sum(1.0 for r in scored_rows if r["legacy_e0_wrong"]) / n,
                        "natural_eos_rate": sum(
                            1.0 for r in scored_rows if r["finish_reason"] == "stop" and r["stop_reason"] is None
                        )
                        / n,
                        "mean_tokens": sum(r["num_tokens"] for r in scored_rows) / n,
                    }
                # Incremental persistence per completed interface!
                arc_p = _write_compressed_jsonl(iface_rows, out_dir / f"forensic_texts_{label}_{iface}")
                iface_archives[iface] = str(arc_p)
                results_by_iface[iface] = iface_res
        finally:
            del llm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        summary = {
            "label": label,
            "forensics_version": DIAG_FORENSICS_VERSION,
            "diagnostic_protocol_hash": proto_hash,
            "source": model_or_bundle,
            "is_bundle": is_bundle,
            "export_path_mode": "saved_bundle_remerge" if is_bundle else ("in_process_export" if pdir is not None else "hf_base_model"),
            "bundle_weights_sha256": bundle_sha,
            "training_hash": bundle_train_hash,
            "evaluated_export_weights_sha256": merged_sha,
            "probe_consistency_gate": probe_gate,
            "training_provenance": {
                "run_id": (train_manifest or {}).get("run_id"),
                "spec_hash": (train_manifest or {}).get("spec_hash"),
                "git_rev": (train_manifest or {}).get("git_rev"),
                "dataset_sha256": (train_manifest or {}).get("dataset_sha256"),
                "probe_sha256": (train_manifest or {}).get("probe_sha256"),
                "per_device_batch_size": ((train_manifest or {}).get("config") or {}).get("per_device_batch_size"),
                "grad_accum_steps": ((train_manifest or {}).get("config") or {}).get("grad_accum_steps"),
                "completed_steps": (train_manifest or {}).get("completed_steps"),
                "target_steps": (train_manifest or {}).get("target_steps"),
                "gpu_devices": (train_manifest or {}).get("gpu_devices"),
                "software_stack": (train_manifest or {}).get("software_stack"),
                "host_provenance_history": (train_manifest or {}).get("host_provenance_history"),
            }
            if train_manifest
            else None,
            "diagnostic_provenance": {
                "gpu_devices": [
                    {"name": d.name, "vram_gb": round(float(d.vram_gb), 2)}
                    for d in ((diag_profile.devices if diag_profile is not None else None) or [])
                ],
                "cuda_arch_list": list((diag_profile.cuda_arch_list if diag_profile is not None else None) or []),
                "software_stack": _collect_software_stack_versions(),
            },
            "interfaces": results_by_iface,
            "raw_text_archives_by_interface": iface_archives,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        sum_p = out_dir / f"forensic_summary_{label}.json"
        tmp_s = out_dir / f"forensic_summary_{label}.json.tmp"
        tmp_s.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp_s), str(sum_p))
        return summary
    finally:
        if tmp_export_root is not None and tmp_export_root.exists():
            shutil.rmtree(tmp_export_root, ignore_errors=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave-3 G1/G4 MATH-500 & GSM8K Forensic Re-Merge & Multi-Interface Runner")
    p.add_argument("--label", required=True)
    p.add_argument("--model_or_bundle", required=True)
    p.add_argument("--is_bundle", action="store_true")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--interfaces", default="4shot_plain,0shot_template_only,chat_template")
    p.add_argument("--benchmarks", default="math500,gsm8k")
    p.add_argument("--probe_jsonl", default="")
    p.add_argument("--expected_source_weights_sha256", default="")
    p.add_argument("--expected_training_hash", default="")
    p.add_argument("--expected_probe_sha256", default="")
    p.add_argument("--provenance_dir", default="")
    p.add_argument("--remerged_export_out_dir", default="")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.78)
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--no_enforce_probe_gate", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    ifaces = [x.strip() for x in args.interfaces.split(",") if x.strip()]
    benches = [x.strip() for x in args.benchmarks.split(",") if x.strip()]
    res = run_forensic_eval_on_target(
        label=args.label,
        model_or_bundle=args.model_or_bundle,
        out_dir=Path(args.out_dir),
        is_bundle=args.is_bundle,
        interfaces=ifaces,
        benchmarks=benches,
        probe_jsonl=(args.probe_jsonl or None),
        expected_source_weights_sha256=(args.expected_source_weights_sha256 or None),
        expected_training_hash=(args.expected_training_hash or None),
        expected_probe_sha256=(args.expected_probe_sha256 or None),
        provenance_dir=(args.provenance_dir or None),
        remerged_export_out_dir=(args.remerged_export_out_dir or None),
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_tokens=args.max_tokens,
        enforce_probe_gate=(not args.no_enforce_probe_gate),
        enforce_hardware_gate=True,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
