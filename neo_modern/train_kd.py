"""Modern CausalLM knowledge distillation trainer with EOS integrity, Method A/B hooks, and DDP parity."""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import random
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from .eval_harness import EVAL_HARNESS_VERSION, compute_model_dir_weights_sha256
from .losses import (
    DistillationObjective,
    EosKdMode,
    VocabPolicy,
    WeightScope,
    _terminal_eos_mask,
    build_on_policy_rollout_batch_with_stats,
    compute_chunked_kd_loss,
    compute_offline_topk_kd_loss,
    prepare_teacher_inputs,
)
from .probes import (
    block_bootstrap_cka,
    build_seven_zone_token_weights,
    cache_orig_probe_topk,
    capture_base_weight_snapshot,
    compute_chunked_orig_drift_kl,
    compute_intruder_threshold_damping,
    compute_lora_top_singular_value_exact,
    compute_model_weight_drift_metrics,
    extract_valid_token_hidden_states,
    map_relative_layers,
)
from .scaling import (
    ParameterizationMode,
    ScalingRule,
    apply_parameterization,
    build_optimizer_param_groups,
    compute_amplitude_matched_lr,
    compute_update_amplitude_metrics,
    export_wise_ft_model,
    extract_lora_deltas_fp32,
    resolve_scaling_spec,
)

TruncationPolicy = Literal["drop", "preserve_eos", "warn_only"]


@dataclass
class DatasetIntegrityReport:
    """Audit summary of dataset tokenization and EOS integrity under `cutoff_len`."""

    total_examples: int
    kept_examples: int
    dropped_examples: int
    truncated_examples: int
    native_eos_examples: int
    eos_present_rate: float
    zero_valid_label_examples: int
    teacher_native_eos_count: int = 0
    appended_eos_count: int = 0
    teacher_length_truncated_count: int = 0


def _format_teacher_chat_prompt(prompt: str, tokenizer: Any) -> str:
    """Format prompt using teacher's native chat template (`enable_thinking=False` when supported)."""
    if hasattr(tokenizer, "apply_chat_template"):
        msgs = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return prompt


def tokenize_and_validate_sft_examples(
    examples: Sequence[Dict[str, Any]],
    tokenizer: Any,
    *,
    cutoff_len: int = 2048,
    truncation_policy: TruncationPolicy = "drop",
    ignore_index: int = -100,
    teacher_tokenizer: Any = None,
    teacher_chat_prefix_align: bool = False,
) -> Tuple[List[Dict[str, Any]], DatasetIntegrityReport]:
    """
    Tokenize `(prompt, response)` records while enforcing joint teacher/student `cutoff_len` symmetry,
    strict EOS origin accounting (never faking EOS on `teacher_finish_reason == 'length'`), and
    optional teacher chat-prefix alignment (`--teacher_chat_prefix_align`).
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        raise ValueError("Tokenizer must define `eos_token_id`.")

    t_tok = teacher_tokenizer or tokenizer
    t_eos_id = getattr(t_tok, "eos_token_id", eos_id)
    if t_eos_id is None:
        t_eos_id = eos_id

    processed: List[Dict[str, Any]] = []
    truncated = 0
    dropped = 0
    native_eos = 0
    eos_present = 0
    zero_valid = 0
    teacher_native_eos_count = 0
    appended_eos_count = 0
    teacher_length_truncated_count = 0

    for ex in examples:
        if teacher_chat_prefix_align and ("teacher_topk_indices" in ex or "teacher_topk_logprobs" in ex):
            raise ValueError(
                "teacher_chat_prefix_align is incompatible with pre-cached teacher_topk_indices; "
                "use response-indexed online teacher logits instead."
            )
        prompt_text = str(ex.get("prompt", ""))
        response_text = str(ex.get("response", ""))
        p_ids = list(tokenizer.encode(prompt_text, add_special_tokens=True))
        r_raw = list(tokenizer.encode(response_text, add_special_tokens=False))
        t_fin = ex.get("teacher_finish_reason")
        t_stop_reason = ex.get("teacher_stop_reason")
        teacher_len_trunc = (t_fin == "length")
        if teacher_len_trunc and r_raw and r_raw[-1] == eos_id:
            raise ValueError(
                f"Contradictory teacher_finish_reason='length' with re-encoded trailing EOS token ({eos_id}) on id={ex.get('id')!r} (`Astra R14-3B` fail-closed)!"
            )
        had_text_eos = bool(r_raw and r_raw[-1] == eos_id) and (not teacher_len_trunc)
        had_teacher_native_stop = (t_fin == "stop") and (t_stop_reason is None)

        if teacher_len_trunc:
            # Never fabricate, force-supervise, or classify a trailing literal EOS token as native EOS on length-truncated teacher answers (`Astra R14-3B`)!
            r_ids = list(r_raw)
        elif had_text_eos:
            r_ids = list(r_raw)
        else:
            r_ids = list(r_raw) + [int(eos_id)]

        tp_ids: Optional[List[int]] = None
        if teacher_chat_prefix_align:
            if len(p_ids) == 0:
                raise ValueError("teacher_chat_prefix_align requires non-empty student prompt tokens.")
            t_prompt_text = _format_teacher_chat_prompt(prompt_text, t_tok)
            tp_ids = list(t_tok.encode(t_prompt_text, add_special_tokens=False))
            if len(tp_ids) == 0:
                raise ValueError("teacher_chat_prefix_align produced empty teacher prompt tokens.")

        eff_prefix_len = max(len(p_ids), len(tp_ids) if tp_ids is not None else 0)
        was_truncated = False
        if eff_prefix_len + len(r_ids) > cutoff_len:
            truncated += 1
            was_truncated = True
            if truncation_policy == "drop":
                dropped += 1
                continue
            elif truncation_policy == "preserve_eos":
                if eff_prefix_len >= cutoff_len:
                    dropped += 1
                    continue
                avail_r = cutoff_len - eff_prefix_len
                if teacher_len_trunc:
                    r_ids = r_ids[:avail_r]
                else:
                    r_ids = (r_ids[: avail_r - 1] + [int(eos_id)]) if avail_r >= 1 else []
            elif truncation_policy == "warn_only":
                if eff_prefix_len >= cutoff_len:
                    p_ids = p_ids[: max(cutoff_len - 1, 0)]
                    if tp_ids is not None:
                        tp_ids = tp_ids[: max(cutoff_len - 1, 0)]
                avail_r = max(cutoff_len - max(len(p_ids), len(tp_ids) if tp_ids is not None else 0), 0)
                r_ids = r_ids[:avail_r]
            else:
                raise ValueError(f"Unknown truncation_policy: {truncation_policy}")

        input_ids = p_ids + r_ids
        labels = [ignore_index] * len(p_ids) + r_ids
        valid_count = sum(1 for y in labels[1:] if y != ignore_index)
        if valid_count == 0:
            zero_valid += 1
            dropped += 1
            continue

        if r_ids and r_ids[-1] == eos_id and not teacher_len_trunc:
            eos_present += 1
            if not was_truncated and (had_text_eos or had_teacher_native_stop):
                native_eos += 1
        if not teacher_len_trunc and (had_text_eos or had_teacher_native_stop):
            teacher_native_eos_count += 1
        if teacher_len_trunc:
            teacher_length_truncated_count += 1
        elif not had_text_eos:
            appended_eos_count += 1

        row: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
            "prompt_len": len(p_ids),
            "sample_id": ex.get("id"),
        }

        if teacher_chat_prefix_align and tp_ids is not None:
            has_trailing_eos = bool(r_ids and r_ids[-1] == eos_id and not teacher_len_trunc)
            r_content_ids = r_ids[:-1] if has_trailing_eos else list(r_ids)
            tr_raw = list(t_tok.encode(response_text, add_special_tokens=False))
            if len(tr_raw) < len(r_content_ids) or tr_raw[: len(r_content_ids)] != r_content_ids:
                raise ValueError(
                    "teacher_chat_prefix_align subword mismatch between teacher and student response tokens: "
                    f"student[:8]={r_content_ids[:8]} vs teacher[:8]={tr_raw[:8]}"
                )
            tr_seq = list(r_content_ids) + ([int(t_eos_id)] if has_trailing_eos else [])
            row["teacher_input_ids"] = tp_ids + tr_seq
            row["teacher_attention_mask"] = [1] * len(row["teacher_input_ids"])
            row["teacher_labels"] = [ignore_index] * len(tp_ids) + tr_seq
            row["teacher_prompt_ids"] = tp_ids
            row["teacher_prompt_mask"] = [1] * len(tp_ids)

        if "teacher_topk_indices" in ex and "teacher_topk_logprobs" in ex:
            row["teacher_topk_indices"] = ex["teacher_topk_indices"][: len(input_ids)]
            row["teacher_topk_logprobs"] = ex["teacher_topk_logprobs"][: len(input_ids)]
            if "teacher_tail_logprob" in ex:
                row["teacher_tail_logprob"] = ex["teacher_tail_logprob"][: len(input_ids)]
        processed.append(row)

    kept = len(processed)
    report = DatasetIntegrityReport(
        total_examples=len(examples),
        kept_examples=kept,
        dropped_examples=dropped,
        truncated_examples=truncated,
        native_eos_examples=native_eos,
        eos_present_rate=(eos_present / kept) if kept > 0 else 0.0,
        zero_valid_label_examples=zero_valid,
        teacher_native_eos_count=teacher_native_eos_count,
        appended_eos_count=appended_eos_count,
        teacher_length_truncated_count=teacher_length_truncated_count,
    )
    return processed, report


class JsonlDistillDataset(Dataset):
    """Simple in-memory tokenized dataset with optional offline teacher top-K cache."""

    def __init__(self, items: List[Dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def collate_distill_batch(
    features: Sequence[Dict[str, Any]],
    pad_token_id: int,
    ignore_index: int = -100,
    pad_to_multiple_of: int = 8,
    teacher_pad_token_id: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Right-pad variable-length sequences cleanly without altering prompt/response boundary masks."""
    max_len = max(len(f["input_ids"]) for f in features)
    if pad_to_multiple_of > 1 and max_len % pad_to_multiple_of != 0:
        max_len = ((max_len // pad_to_multiple_of) + 1) * pad_to_multiple_of

    bsz = len(features)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), ignore_index, dtype=torch.long)

    for i, f in enumerate(features):
        n = len(f["input_ids"])
        input_ids[i, :n] = torch.tensor(f["input_ids"], dtype=torch.long)
        attention_mask[i, :n] = torch.tensor(f["attention_mask"], dtype=torch.long)
        labels[i, :n] = torch.tensor(f["labels"], dtype=torch.long)

    batch: Dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
    if "teacher_input_ids" in features[0]:
        t_pad = pad_token_id if teacher_pad_token_id is None else int(teacher_pad_token_id)
        t_max = max(len(f["teacher_input_ids"]) for f in features)
        if pad_to_multiple_of > 1 and t_max % pad_to_multiple_of != 0:
            t_max = ((t_max // pad_to_multiple_of) + 1) * pad_to_multiple_of
        t_ids = torch.full((bsz, t_max), t_pad, dtype=torch.long)
        t_mask = torch.zeros((bsz, t_max), dtype=torch.long)
        t_lbls = torch.full((bsz, t_max), ignore_index, dtype=torch.long)
        for i, f in enumerate(features):
            nt = len(f["teacher_input_ids"])
            t_ids[i, :nt] = torch.tensor(f["teacher_input_ids"], dtype=torch.long)
            t_mask[i, :nt] = torch.tensor(f["teacher_attention_mask"], dtype=torch.long)
            t_lbls[i, :nt] = torch.tensor(f["teacher_labels"], dtype=torch.long)
        batch["teacher_input_ids"] = t_ids
        batch["teacher_attention_mask"] = t_mask
        batch["teacher_labels"] = t_lbls

        tp_max = max(len(f["teacher_prompt_ids"]) for f in features)
        tp_ids = torch.full((bsz, tp_max), t_pad, dtype=torch.long)
        tp_mask = torch.zeros((bsz, tp_max), dtype=torch.long)
        for i, f in enumerate(features):
            ntp = len(f["teacher_prompt_ids"])
            tp_ids[i, :ntp] = torch.tensor(f["teacher_prompt_ids"], dtype=torch.long)
            tp_mask[i, :ntp] = torch.tensor(f["teacher_prompt_mask"], dtype=torch.long)
        batch["teacher_prompt_ids"] = tp_ids
        batch["teacher_prompt_mask"] = tp_mask

    if "teacher_topk_indices" in features[0]:
        top_k = len(features[0]["teacher_topk_indices"][0])
        t_idx = torch.zeros((bsz, max_len, top_k), dtype=torch.long)
        t_logp = torch.full((bsz, max_len, top_k), -100.0, dtype=torch.float32)
        for i, f in enumerate(features):
            m = min(len(f["teacher_topk_indices"]), max_len)
            t_idx[i, :m] = torch.tensor(f["teacher_topk_indices"][:m], dtype=torch.long)
            t_logp[i, :m] = torch.tensor(f["teacher_topk_logprobs"][:m], dtype=torch.float32)
        batch["teacher_topk_indices"] = t_idx
        batch["teacher_topk_logprobs"] = t_logp
        if "teacher_tail_logprob" in features[0]:
            t_tail = torch.full((bsz, max_len), -100.0, dtype=torch.float32)
            for i, f in enumerate(features):
                m = min(len(f["teacher_tail_logprob"]), max_len)
                t_tail[i, :m] = torch.tensor(f["teacher_tail_logprob"][:m], dtype=torch.float32)
            batch["teacher_tail_logprob"] = t_tail

    return batch


@torch.no_grad()
def evaluate_heldout_probe(
    student_model: torch.nn.Module,
    teacher_model: Optional[torch.nn.Module],
    probe_batches: Sequence[Dict[str, torch.Tensor]],
    *,
    objective: DistillationObjective = "fkl",
    temperature: float = 1.0,
    skew_beta: float = 0.1,
    chunk_size: int = 64,
    ignore_index: int = -100,
    vocab_policy: VocabPolicy = "strict",
    base_snapshot: Optional[Dict[str, Any]] = None,
    orig_probe_topk: Optional[Sequence[Dict[str, Any]]] = None,
    student_eos_token_id: Optional[int] = None,
    teacher_eos_token_id: Optional[int] = None,
    use_bf16: bool = False,
) -> Dict[str, float]:
    """
    Evaluate validation CE, fixed `probe/val_fkl`, objective KD, relative-depth Debiased Linear CKA
    (`probe/cka_d25..d100`), weight relative drift (`probe/weight_rel_frob`, `probe/delta_stable_rank`),
    and chunked functional drift (`probe/func_drift_kl_orig_top64_tail`).
    """
    was_training = student_model.training
    student_model.eval()
    device = next(student_model.parameters()).device
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda"))

    total_ce = 0.0
    total_kd = 0.0
    total_val_fkl = 0.0
    total_func_drift = 0.0
    total_tokens = 0
    layer_blocks_x: Dict[int, List[torch.Tensor]] = {}
    layer_blocks_y: Dict[int, List[torch.Tensor]] = {}
    layer_pairs: Optional[List[Tuple[int, int]]] = None
    depth_map: List[Tuple[str, int, int]] = []

    for b_idx, batch in enumerate(probe_batches):
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        labels = b["labels"]
        s_in = prepare_teacher_inputs(b)
        with amp_ctx:
            s_out = student_model(**s_in, output_hidden_states=(teacher_model is not None), return_dict=True)
        t_logits = None
        t_out = None
        t_labels = b.get("teacher_labels")
        if teacher_model is not None:
            with amp_ctx:
                if "teacher_input_ids" in b:
                    t_in: Dict[str, torch.Tensor] = {"input_ids": b["teacher_input_ids"]}
                    if "teacher_attention_mask" in b:
                        t_in["attention_mask"] = b["teacher_attention_mask"]
                    t_out = teacher_model(**t_in, output_hidden_states=True, return_dict=True)
                else:
                    t_out = teacher_model(**s_in, output_hidden_states=True, return_dict=True)
            t_logits = t_out.logits

        loss_out = compute_chunked_kd_loss(
            s_out.logits,
            labels,
            teacher_logits=t_logits,
            teacher_labels=t_labels,
            objective=objective if teacher_model is not None else "ce",
            kd_ratio=1.0 if teacher_model is not None else 0.0,
            temperature=temperature,
            skew_beta=skew_beta,
            chunk_size=chunk_size,
            ignore_index=ignore_index,
            always_compute_ce_for_log=True,
            vocab_policy=vocab_policy,
            student_eos_token_id=student_eos_token_id,
            teacher_eos_token_id=teacher_eos_token_id,
        )
        total_ce += float(loss_out.ce_sum.item())
        total_kd += float(loss_out.kd_sum.item())
        total_tokens += loss_out.valid_tokens

        if teacher_model is not None and t_logits is not None:
            if objective == "fkl" and abs(temperature - 1.0) < 1e-9:
                total_val_fkl += float(loss_out.kd_sum.item())
            else:
                fkl_out = compute_chunked_kd_loss(
                    s_out.logits,
                    labels,
                    teacher_logits=t_logits,
                    teacher_labels=t_labels,
                    objective="fkl",
                    kd_ratio=1.0,
                    temperature=1.0,
                    chunk_size=chunk_size,
                    ignore_index=ignore_index,
                    always_compute_ce_for_log=False,
                    vocab_policy=vocab_policy,
                    student_eos_token_id=student_eos_token_id,
                    teacher_eos_token_id=teacher_eos_token_id,
                )
                total_val_fkl += float(fkl_out.kd_sum.item())

        if orig_probe_topk is not None and b_idx < len(orig_probe_topk):
            oc = orig_probe_topk[b_idx]
            kl_chunk_sum, _ = compute_chunked_orig_drift_kl(
                s_out.logits,
                labels,
                oc,
                ignore_index=ignore_index,
                token_chunk_size=128,
            )
            total_func_drift += kl_chunk_sum

        if teacher_model is not None and s_out.hidden_states is not None and t_out is not None and t_out.hidden_states is not None:
            n_s = len(s_out.hidden_states) - 1
            n_t = len(t_out.hidden_states) - 1
            if layer_pairs is None:
                layer_pairs = map_relative_layers(n_s, n_t)
                depth_map = [
                    (
                        tag,
                        min(max(int(round(frac * n_s)), 1), n_s),
                        min(max(int(round((min(max(int(round(frac * n_s)), 1), n_s) / n_s) * n_t)), 1), n_t),
                    )
                    for tag, frac in (("d25", 0.25), ("d50", 0.50), ("d75", 0.75), ("d100", 1.00))
                ]
            needed_pairs = set(layer_pairs) | {(si, ti) for _, si, ti in depth_map}
            eff_t_lbl = t_labels if t_labels is not None else labels
            for s_idx, t_idx in needed_pairs:
                _, s_blocks = extract_valid_token_hidden_states(s_out.hidden_states[s_idx], labels, ignore_index=ignore_index)
                _, t_blocks = extract_valid_token_hidden_states(t_out.hidden_states[t_idx], eff_t_lbl, ignore_index=ignore_index)
                layer_blocks_x.setdefault(s_idx, []).extend([blk.cpu() for blk in s_blocks])
                layer_blocks_y.setdefault(t_idx, []).extend([blk.cpu() for blk in t_blocks])

    if was_training:
        student_model.train()

    tok_denom = max(total_tokens, 1)
    metrics: Dict[str, float] = {
        "probe/valid_tokens": float(total_tokens),
        "probe/ce": total_ce / tok_denom,
        "probe/kd": (total_kd / tok_denom) if teacher_model is not None else float("nan"),
        "probe/val_fkl": (total_val_fkl / tok_denom) if teacher_model is not None else float("nan"),
    }
    if orig_probe_topk is not None:
        drift_val = total_func_drift / tok_denom
        metrics["probe/func_drift_kl_orig_top64_tail"] = drift_val
        metrics["probe/func_drift_kl_orig"] = drift_val
    if base_snapshot is not None:
        metrics.update(compute_model_weight_drift_metrics(student_model, base_snapshot))

    cka_cache: Dict[Tuple[int, int], Dict[str, float]] = {}
    cka_scores: List[float] = []
    if layer_pairs:
        for s_idx, t_idx in layer_pairs:
            bx = layer_blocks_x.get(s_idx, [])
            by = layer_blocks_y.get(t_idx, [])
            if bx and by:
                boot = block_bootstrap_cka(bx, by, method="jackknife")
                cka_cache[(s_idx, t_idx)] = boot
                val = boot["point"]
                metrics[f"probe/cka_s{s_idx}_t{t_idx}"] = val
                metrics[f"probe/cka_s{s_idx}_t{t_idx}_se"] = boot["std"]
                if math.isfinite(val):
                    cka_scores.append(val)
    for tag, s_idx, t_idx in depth_map:
        boot = cka_cache.get((s_idx, t_idx))
        if boot is None:
            bx = layer_blocks_x.get(s_idx, [])
            by = layer_blocks_y.get(t_idx, [])
            if bx and by:
                boot = block_bootstrap_cka(bx, by, method="jackknife")
                cka_cache[(s_idx, t_idx)] = boot
        if boot is not None:
            metrics[f"probe/cka_{tag}"] = boot["point"]
            metrics[f"probe/cka_{tag}_se"] = boot["std"]
    metrics["probe/cka_mean"] = sum(cka_scores) / len(cka_scores) if cka_scores else float("nan")
    return metrics


@torch.no_grad()
def compute_base_bulk_edges(model: torch.nn.Module) -> Dict[str, float]:
    """Precompute top singular value proxy / bulk edge theta_bar for Intruder-Threshold gating."""
    edges: Dict[str, float] = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "base_layer"):
            base_w = getattr(mod.base_layer, "weight", None)
            if base_w is not None and base_w.ndim == 2:
                # 95th percentile singular value or spectral norm / sqrt(min(m,n)) bulk proxy
                s_vals = torch.linalg.svdvals(base_w.detach().to(torch.float32))
                # Use median * 2 or 90th percentile bulk edge (outlier-robust)
                q_idx = max(0, min(s_vals.numel() - 1, int(0.05 * s_vals.numel())))
                edges[name] = float(s_vals[q_idx].item())
    return edges


@torch.no_grad()
def apply_intruder_threshold_grad_damping(
    model: torch.nn.Module,
    bulk_edges: Dict[str, float],
    *,
    adapter_name: str = "default",
    sharpness: float = 4.0,
    min_scale: float = 0.1,
    damping_mode: Literal["intruder", "global_norm", "random_layer"] = "intruder",
    rng: Optional[random.Random] = None,
) -> Dict[str, float]:
    """
    Method A: Compute exact sigma_1(BA) per LoRA layer and scale gradients by `compute_intruder_threshold_damping`.
    Supports `global_norm` (equal-norm uniform scaling) and `random_layer` (permuted scales) controls.
    """
    layer_records: List[Tuple[torch.nn.Parameter, torch.nn.Parameter, float, float]] = []
    for name, mod in model.named_modules():
        if name not in bulk_edges:
            continue
        lora_a = getattr(mod, "lora_A", None)
        lora_b = getattr(mod, "lora_B", None)
        scaling = getattr(mod, "scaling", None)
        if lora_a and lora_b and scaling and adapter_name in lora_a:
            wa = lora_a[adapter_name].weight
            wb = lora_b[adapter_name].weight
            s_val = float(scaling[adapter_name])
            sig1 = compute_lora_top_singular_value_exact(wb, wa)
            theta = bulk_edges[name]
            ratio = (abs(s_val) * sig1) / max(theta, 1e-12)
            damp = compute_intruder_threshold_damping(
                sig1, s_val, theta, sharpness=sharpness, min_scale=min_scale
            )
            layer_records.append((wa, wb, damp, ratio))
    if not layer_records:
        return {"method_a/damped_frac": 0.0, "method_a/min_scale": 1.0, "method_a/max_ratio": 0.0}

    scales = [r[2] for r in layer_records]
    ratios = [r[3] for r in layer_records]
    if damping_mode == "global_norm":
        mean_scale = sum(scales) / float(len(scales))
        applied_scales = [mean_scale] * len(scales)
    elif damping_mode == "random_layer":
        applied_scales = list(scales)
        (rng or random).shuffle(applied_scales)
    else:
        applied_scales = scales

    for (wa, wb, _, _), damp in zip(layer_records, applied_scales):
        if damp < 1.0 - 1e-6:
            if wa.grad is not None:
                wa.grad.mul_(damp)
            if wb.grad is not None:
                wb.grad.mul_(damp)
    damped = sum(1 for sc in applied_scales if sc < 0.99)
    return {
        "method_a/damped_frac": damped / float(len(applied_scales)),
        "method_a/min_scale": min(applied_scales),
        "method_a/max_ratio": max(ratios),
    }


@dataclass
class TrainKDConfig:
    """Explicit, reproducible training configuration for `neo_modern.train_kd`."""

    student_model: str
    dataset_jsonl: str
    output_dir: str
    run_id: str = "run_001"
    teacher_model: Optional[str] = None
    probe_jsonl: Optional[str] = None
    export_dir: Optional[str] = None
    wise_ft_lambdas: str = "1.0"
    parameterization: ParameterizationMode = "lora"
    scaling_rule: Optional[ScalingRule] = None
    lora_rank: int = 64
    ref_rank: int = 64
    ref_scaling: float = 2.0
    amplitude_match_power: Optional[float] = None
    ref_lr: Optional[float] = None
    loraplus_lr_ratio: Optional[float] = None
    init_lora_weights: Optional[str] = None
    target_modules: Optional[List[str]] = None
    objective: DistillationObjective = "skl"
    on_policy_objective: DistillationObjective = "srkl"
    on_policy_loss_type: Optional[DistillationObjective] = None
    offline_mixed_loss_control: bool = False
    kd_ratio: float = 0.5
    temperature: float = 1.0
    skew_beta: float = 0.1
    eos_kd_mode: EosKdMode = "standard"
    teacher_chat_prefix_align: bool = False
    teacher_tokenizer_name_or_path: Optional[str] = None
    on_policy_prob: float = 0.0
    on_policy_max_new_tokens: int = 512
    on_policy_ce_ratio: float = 0.0
    use_seven_zone_weights: bool = False
    seven_zone_format_weight: float = 0.5
    token_weight_mode: Literal["seven_zone", "dft", "random_permute"] = "seven_zone"
    weight_scope: WeightScope = "kd_only"
    use_intruder_damping: bool = False
    damping_mode: Literal["intruder", "global_norm", "random_layer"] = "intruder"
    intruder_sharpness: float = 4.0
    intruder_min_scale: float = 0.1
    vocab_policy: VocabPolicy = "strict"
    chunk_size: int = 64
    cutoff_len: int = 2048
    truncation_policy: TruncationPolicy = "drop"
    ignore_index: int = -100
    per_device_batch_size: int = 1
    grad_accum_steps: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    num_epochs: float = 1.0
    max_steps: Optional[int] = None
    warmup_ratio: float = 0.1
    seed: int = 42
    eval_probe_every: int = 50
    save_every_steps: Optional[int] = None
    resume_from_checkpoint: Optional[str] = None
    attn_implementation: str = "sdpa"
    bf16: bool = True
    fp32_master_weights: bool = True
    gradient_checkpointing: bool = True
    require_probe: bool = False
    dataset_tag: str = "qwen3_8b_10k"
    probe_tag: str = "default"
    disallow_oom_mb_backoff: bool = False
    remap_teacher_eos: bool = True
    spec_hash: str = ""


def _validate_config(cfg: TrainKDConfig) -> None:
    if cfg.eval_probe_every <= 0:
        raise ValueError(f"eval_probe_every must be > 0, got {cfg.eval_probe_every}")
    if cfg.grad_accum_steps <= 0:
        raise ValueError(f"grad_accum_steps must be > 0, got {cfg.grad_accum_steps}")
    if cfg.eos_kd_mode not in ("standard", "ce_only", "masked"):
        raise ValueError(f"Unsupported eos_kd_mode={cfg.eos_kd_mode!r}")
    if cfg.amplitude_match_power is not None and float(cfg.amplitude_match_power) not in (0.0, 0.5, 1.0):
        raise ValueError(f"amplitude_match_power must be in {{0.0, 0.5, 1.0}}, got {cfg.amplitude_match_power}")
    if cfg.objective != "ce" and cfg.kd_ratio > 0.0 and not cfg.teacher_model:
        raise ValueError(f"teacher_model is required upfront when objective={cfg.objective!r} and kd_ratio={cfg.kd_ratio}.")
    resolve_scaling_spec(
        cfg.parameterization,
        cfg.scaling_rule,
        lora_rank=cfg.lora_rank,
        ref_rank=cfg.ref_rank,
        ref_scaling=cfg.ref_scaling,
        init_lora_weights=cfg.init_lora_weights,
        target_modules=cfg.target_modules,
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _count_step_valid_tokens(
    micro_batches: Sequence[Dict[str, torch.Tensor]],
    device: torch.device,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Count exact shifted valid tokens across all micro-batches in an optimizer step (and all DDP ranks)."""
    local_count = 0
    for mb in micro_batches:
        lbl = mb["labels"]
        if lbl.size(1) >= 2:
            local_count += int(lbl[:, 1:].ne(ignore_index).sum().item())
    t = torch.tensor(float(local_count), dtype=torch.float32, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def _count_step_kd_tokens(
    micro_batches: Sequence[Dict[str, torch.Tensor]],
    device: torch.device,
    eos_token_id: Optional[int],
    ignore_index: int = -100,
) -> torch.Tensor:
    """Count exact shifted non-terminal-EOS KD tokens across micro-batches matching `_terminal_eos_mask`."""
    local_count = 0
    for mb in micro_batches:
        lbl = mb["labels"]
        if lbl.size(1) >= 2:
            shifted = lbl[:, 1:]
            mask = shifted.ne(ignore_index)
            if eos_token_id is not None:
                term_eos = _terminal_eos_mask(shifted, mask, int(eos_token_id))
                mask = mask & (~term_eos)
            local_count += int(mask.sum().item())
    t = torch.tensor(float(local_count), dtype=torch.float32, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def _git_revision() -> str:
    here = Path(__file__).resolve().parent
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(here)).decode().strip()
    except Exception:
        pass
    for cand in (here / "GIT_REV", here.parent / "GIT_REV"):
        if cand.exists():
            txt = cand.read_text(encoding="utf-8").strip()
            if txt:
                return txt
    env_rev = os.environ.get("NEO_GIT_REV", "").strip()
    return env_rev or "unknown"


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def compute_expected_total_steps_and_training_hash(
    cfg: TrainKDConfig,
    *,
    world_size: int = 1,
    return_num_train_items: bool = False,
) -> Any:
    """Compute trainer-identical `(dataset_sha256, total_steps, training_hash[, num_train_items])` using actual tokenized items & DataLoader geometry."""
    from transformers import AutoTokenizer

    ds_raw_bytes = Path(cfg.dataset_jsonl).read_bytes()
    dataset_sha256 = hashlib.sha256(ds_raw_bytes).hexdigest()
    exp_ds_env = os.environ.get("NEO_EXPECTED_DATASET_SHA256", "").strip()
    if exp_ds_env and dataset_sha256 != exp_ds_env:
        raise ValueError(
            f"Dataset SHA-256 mismatch before tokenization in compute_expected_total_steps_and_training_hash: "
            f"actual={dataset_sha256} != expected={exp_ds_env} (`Astra R15-5/R16 §5.3` fail-closed)!"
        )
    exp_pr_env = os.environ.get("NEO_EXPECTED_PROBE_SHA256", "").strip()
    if exp_pr_env:
        if not cfg.probe_jsonl:
            raise ValueError(
                f"NEO_EXPECTED_PROBE_SHA256={exp_pr_env} set without cfg.probe_jsonl in compute_expected_total_steps_and_training_hash (`Astra R16 §5.3` fail-closed)!"
            )
        pr_chk_sha = hashlib.sha256(Path(cfg.probe_jsonl).read_bytes()).hexdigest()
        if pr_chk_sha != exp_pr_env:
            raise ValueError(
                f"Probe SHA-256 mismatch before tokenization in compute_expected_total_steps_and_training_hash: "
                f"actual={pr_chk_sha} != expected={exp_pr_env} (`Astra R15-5/R16 §5.3` fail-closed)!"
            )
    raw_train = [json.loads(ln) for ln in ds_raw_bytes.decode("utf-8").splitlines() if ln.strip()]
    del ds_raw_bytes
    tokenizer = AutoTokenizer.from_pretrained(cfg.student_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    teacher_tokenizer = tokenizer
    t_tok_path = cfg.teacher_tokenizer_name_or_path or cfg.teacher_model
    if t_tok_path and t_tok_path != cfg.student_model:
        teacher_tokenizer = AutoTokenizer.from_pretrained(t_tok_path)
        if teacher_tokenizer.pad_token_id is None and getattr(teacher_tokenizer, "eos_token_id", None) is not None:
            teacher_tokenizer.pad_token = teacher_tokenizer.eos_token
    train_items, _ = tokenize_and_validate_sft_examples(
        raw_train,
        tokenizer,
        cutoff_len=cfg.cutoff_len,
        truncation_policy=cfg.truncation_policy,
        ignore_index=cfg.ignore_index,
        teacher_tokenizer=teacher_tokenizer,
        teacher_chat_prefix_align=cfg.teacher_chat_prefix_align,
    )
    eff_ws = max(1, int(world_size))
    per_rank_items = int(math.ceil(len(train_items) / eff_ws)) if eff_ws > 1 else len(train_items)
    loader_len = int(math.ceil(per_rank_items / max(1, int(cfg.per_device_batch_size))))
    steps_per_epoch = max(1, int(math.ceil(loader_len / max(1, int(cfg.grad_accum_steps)))))
    total_steps = (
        int(cfg.max_steps)
        if cfg.max_steps is not None
        else max(1, int(math.ceil(steps_per_epoch * float(cfg.num_epochs))))
    )
    th = _compute_training_hash(cfg, dataset_sha256, total_steps)
    if return_num_train_items:
        return dataset_sha256, total_steps, th, len(train_items)
    return dataset_sha256, total_steps, th


def compute_expected_resume_cursor(
    global_step: int,
    *,
    num_train_items: int,
    per_device_batch_size: int,
    grad_accum_steps: int,
    world_size: int = 1,
) -> Tuple[int, int, int, int]:
    """Return exact deterministic `(start_epoch, resume_batch_idx, epoch_samples_consumed, total_samples_consumed)` at `global_step`."""
    if global_step <= 0 or num_train_items <= 0 or per_device_batch_size <= 0 or grad_accum_steps <= 0:
        raise ValueError("global_step, num_train_items, per_device_batch_size, and grad_accum_steps must all be positive.")
    eff_ws = max(1, int(world_size))
    per_rank_items = int(math.ceil(num_train_items / eff_ws)) if eff_ws > 1 else int(num_train_items)
    n_batches = max(1, int(math.ceil(per_rank_items / int(per_device_batch_size))))
    steps_per_epoch = max(1, int(math.ceil(n_batches / int(grad_accum_steps))))
    full_epochs = int(global_step) // steps_per_epoch
    rem_steps = int(global_step) % steps_per_epoch
    if rem_steps == 0:
        exp_epoch = full_epochs
        exp_batch_idx = 0
        exp_epoch_samples = 0
    else:
        exp_epoch = full_epochs
        exp_batch_idx = rem_steps * int(grad_accum_steps)
        exp_epoch_samples = min(per_rank_items, exp_batch_idx * int(per_device_batch_size))
    exp_total_samples = full_epochs * per_rank_items + exp_epoch_samples
    return exp_epoch, exp_batch_idx, exp_epoch_samples, exp_total_samples


def _normalize_python_rng_state(val: Any) -> Any:
    """Recursively normalize list-serialized Python RNG state back to nested tuples required by `random.setstate`."""
    if isinstance(val, (list, tuple)):
        return tuple(_normalize_python_rng_state(x) for x in val)
    return val


def validate_resume_checkpoint_payload(
    resume_ckpt: Any,
    cfg: TrainKDConfig,
    *,
    expected_dataset_sha256: Optional[str] = None,
    expected_total_steps: Optional[int] = None,
    expected_training_hash: Optional[str] = None,
    expected_probe_sha256: Optional[str] = None,
    expected_num_train_items: Optional[int] = None,
    expected_trainable_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
    world_size: int = 1,
    require_probe_history: bool = False,
) -> int:
    """Shared fail-closed validator across local, encrypted public-scratch, legacy remote, and trainer resume paths."""
    if not isinstance(resume_ckpt, dict):
        raise ValueError("Resume checkpoint payload is not a dictionary.")
    if resume_ckpt.get("run_id") != cfg.run_id:
        raise ValueError(f"Checkpoint run_id={resume_ckpt.get('run_id')!r} != expected {cfg.run_id!r}.")
    if cfg.spec_hash and resume_ckpt.get("spec_hash") != cfg.spec_hash:
        raise ValueError(f"Checkpoint spec_hash={resume_ckpt.get('spec_hash')!r} != expected {cfg.spec_hash!r}.")
    raw_gstep = resume_ckpt.get("global_step")
    if type(raw_gstep) is not int or raw_gstep <= 0:
        raise ValueError(f"Checkpoint global_step={raw_gstep!r} must be a positive integer.")
    if expected_total_steps is not None and raw_gstep >= int(expected_total_steps):
        raise ValueError(f"Checkpoint global_step={raw_gstep} >= expected_total_steps={expected_total_steps}.")
    if expected_dataset_sha256 is not None and resume_ckpt.get("dataset_sha256") != expected_dataset_sha256:
        raise ValueError(
            f"Checkpoint dataset_sha256={resume_ckpt.get('dataset_sha256')!r} != expected {expected_dataset_sha256!r}."
        )
    if expected_training_hash is not None and resume_ckpt.get("training_hash") != expected_training_hash:
        raise ValueError(
            f"Checkpoint training_hash={resume_ckpt.get('training_hash')!r} != expected {expected_training_hash!r}."
        )
    if resume_ckpt.get("world_size") != int(world_size):
        raise ValueError(f"Checkpoint world_size={resume_ckpt.get('world_size')!r} != current {world_size}.")
    curr_eff_bsz = int(cfg.per_device_batch_size) * int(cfg.grad_accum_steps)
    if resume_ckpt.get("effective_batch") != curr_eff_bsz:
        raise ValueError(
            f"Checkpoint effective_batch={resume_ckpt.get('effective_batch')!r} != current {curr_eff_bsz}."
        )
    saved_mb = resume_ckpt.get("saved_micro_batch_size")
    saved_ga = resume_ckpt.get("saved_grad_accum_steps")
    if type(saved_mb) is not int or type(saved_ga) is not int or saved_mb <= 0 or saved_ga <= 0:
        raise ValueError(f"Checkpoint missing or invalid (saved_micro_batch_size, saved_grad_accum_steps)=({saved_mb!r}, {saved_ga!r}).")
    if saved_mb * saved_ga != curr_eff_bsz:
        raise ValueError(f"Checkpoint saved_mb*saved_ga={saved_mb * saved_ga} != effective_batch={curr_eff_bsz}.")
    if (cfg.on_policy_prob > 0.0 or cfg.disallow_oom_mb_backoff) and (saved_mb, saved_ga) != (
        int(cfg.per_device_batch_size),
        int(cfg.grad_accum_steps),
    ):
        raise ValueError(
            f"Locked/on-policy schedule forbids cross-(mb,ga) resume from ({saved_mb},{saved_ga}) to ({cfg.per_device_batch_size},{cfg.grad_accum_steps})."
        )

    # Require complete recoverable model, optimizer, scheduler, RNG, and exact schedule-consistent cursor state!
    tsd = resume_ckpt.get("trainable_state_dict")
    osd = resume_ckpt.get("optimizer_state_dict")
    ssd = resume_ckpt.get("scheduler_state_dict")
    raw_epoch = resume_ckpt.get("start_epoch")
    raw_bidx = resume_ckpt.get("resume_batch_idx")
    raw_ep_samp = resume_ckpt.get("epoch_samples_consumed")
    raw_tot_samp = resume_ckpt.get("total_samples_consumed")
    raw_samp = resume_ckpt.get("samples_consumed")
    if not isinstance(tsd, dict) or not tsd or not all(isinstance(k, str) and k and torch.is_tensor(v) for k, v in tsd.items()):
        raise ValueError("Checkpoint missing or invalid non-empty Tensor trainable_state_dict.")
    for tk, tv in tsd.items():
        if tv.numel() > 0 and not bool(torch.isfinite(tv).all().item()):
            raise ValueError(f"Checkpoint trainable tensor {tk!r} contains NaN/Inf!")
    if expected_trainable_shapes is not None:
        if set(tsd.keys()) != set(expected_trainable_shapes.keys()):
            missing_p = sorted(set(expected_trainable_shapes.keys()) - set(tsd.keys()))[:5]
            extra_p = sorted(set(tsd.keys()) - set(expected_trainable_shapes.keys()))[:5]
            raise ValueError(
                f"Checkpoint trainable_state_dict parameter set mismatch: missing={missing_p}, extra={extra_p}"
            )
        if list(tsd.keys()) != list(expected_trainable_shapes.keys()):
            raise ValueError(
                "Checkpoint trainable_state_dict parameter ordering does not match canonical model.named_parameters() order!"
            )
        for tk, exp_shape in expected_trainable_shapes.items():
            if tuple(tsd[tk].shape) != tuple(exp_shape):
                raise ValueError(f"Checkpoint trainable tensor {tk!r} shape {tuple(tsd[tk].shape)} != expected {tuple(exp_shape)}")
    elif cfg.parameterization in ("lora", "rslora", "fixed_alpha", "dora"):
        a_prefixes: Dict[str, Tuple[int, ...]] = {}
        b_prefixes: Dict[str, Tuple[int, ...]] = {}
        mag_prefixes: set[str] = set()
        for tk, tv in tsd.items():
            if ".lora_A." in tk:
                pref = tk.split(".lora_A.", 1)[0]
                if tv.ndim != 2 or int(tv.shape[0]) != int(cfg.lora_rank):
                    raise ValueError(f"Checkpoint LoRA A tensor {tk!r} shape {tuple(tv.shape)} != rank {cfg.lora_rank}")
                a_prefixes[pref] = tuple(tv.shape)
            elif ".lora_B." in tk:
                pref = tk.split(".lora_B.", 1)[0]
                if tv.ndim != 2 or int(tv.shape[1]) != int(cfg.lora_rank):
                    raise ValueError(f"Checkpoint LoRA B tensor {tk!r} shape {tuple(tv.shape)} != rank {cfg.lora_rank}")
                b_prefixes[pref] = tuple(tv.shape)
            elif "lora_magnitude_vector" in tk:
                pref = tk.split(".lora_magnitude_vector", 1)[0]
                mag_prefixes.add(pref)
        if not a_prefixes or set(a_prefixes.keys()) != set(b_prefixes.keys()):
            raise ValueError(
                f"Checkpoint LoRA trainable_state_dict has unpaired lora_A/lora_B modules: "
                f"only_A={sorted(set(a_prefixes) - set(b_prefixes))[:5]}, only_B={sorted(set(b_prefixes) - set(a_prefixes))[:5]}"
            )
        if cfg.parameterization == "dora" and mag_prefixes != set(a_prefixes.keys()):
            raise ValueError("Checkpoint DoRA trainable_state_dict missing paired lora_magnitude_vector tensors.")
        resolved_spec = resolve_scaling_spec(
            cfg.parameterization,
            cfg.scaling_rule,
            lora_rank=cfg.lora_rank,
            ref_rank=cfg.ref_rank,
            ref_scaling=cfg.ref_scaling,
            init_lora_weights=cfg.init_lora_weights,
            target_modules=cfg.target_modules,
        )
        eff_targets = resolved_spec.target_modules if resolved_spec is not None else cfg.target_modules
        req_mod_suffixes = set(
            eff_targets
            if isinstance(eff_targets, (list, tuple))
            else ([x.strip() for x in str(eff_targets).split(",") if x.strip()] if eff_targets is not None else [])
        )
        present_mod_suffixes = {p.rsplit(".", 1)[-1] for p in a_prefixes.keys()}
        if req_mod_suffixes and present_mod_suffixes != req_mod_suffixes:
            raise ValueError(
                f"Checkpoint LoRA target module coverage {sorted(present_mod_suffixes)} != required {sorted(req_mod_suffixes)}"
            )
        layer_indices = {
            p.split(".layers.", 1)[1].split(".", 1)[0]
            for p in a_prefixes.keys()
            if ".layers." in p
        }
        if layer_indices:
            for l_idx in sorted(layer_indices):
                l_mods = {
                    p.rsplit(".", 1)[-1]
                    for p in a_prefixes.keys()
                    if f".layers.{l_idx}." in p
                }
                if req_mod_suffixes and l_mods != req_mod_suffixes:
                    raise ValueError(
                        f"Checkpoint LoRA layer {l_idx} missing target modules: got {sorted(l_mods)} != {sorted(req_mod_suffixes)}"
                    )

    if not isinstance(osd, dict) or not isinstance(osd.get("state"), dict) or not isinstance(osd.get("param_groups"), list) or not osd["param_groups"]:
        raise ValueError("Checkpoint missing or invalid optimizer_state_dict.")
    _sc_for_lr = resolve_scaling_spec(
        cfg.parameterization,
        cfg.scaling_rule,
        lora_rank=cfg.lora_rank,
        ref_rank=cfg.ref_rank,
        ref_scaling=cfg.ref_scaling,
        init_lora_weights=cfg.init_lora_weights,
        target_modules=cfg.target_modules,
    )
    _eff_base_lr = float(cfg.learning_rate)
    if cfg.amplitude_match_power is not None and _sc_for_lr is not None:
        _anchor_lr = float(cfg.ref_lr if cfg.ref_lr is not None else cfg.learning_rate)
        _eff_base_lr = compute_amplitude_matched_lr(
            cfg.lora_rank,
            _sc_for_lr.expected_scaling,
            amplitude_match_power=float(cfg.amplitude_match_power),
            ref_rank=cfg.ref_rank,
            ref_lr=_anchor_lr,
            ref_scaling=cfg.ref_scaling,
        )
    if not math.isfinite(_eff_base_lr) or _eff_base_lr <= 0.0:
        raise ValueError(f"Invalid effective base learning_rate={_eff_base_lr!r} during checkpoint validation.")

    _no_decay_toks = ("bias", "layernorm", "layer_norm", "rmsnorm", "rms_norm", ".norm.", "lora_magnitude_vector")
    _sim_groups: Dict[Tuple[str, float, float], List[Tuple[str, Tuple[int, ...]]]] = {}
    _ordered_source_shapes: List[Tuple[str, Tuple[int, ...]]] = (
        [(k, tuple(sh)) for k, sh in expected_trainable_shapes.items()]
        if expected_trainable_shapes is not None
        else [(k, tuple(v.shape)) for k, v in tsd.items()]
    )
    for _tname, _tshape in _ordered_source_shapes:
        _is_nd = len(_tshape) <= 1 or any(_tok in _tname.lower() for _tok in _no_decay_toks)
        _wd = 0.0 if _is_nd else float(cfg.weight_decay)
        if cfg.loraplus_lr_ratio is not None:
            if "lora_embedding_B" in _tname:
                _gk = ("lora_emb_b", 1e-6, _wd)
            elif "lora_B" in _tname and len(_tshape) >= 2:
                _gk = ("lora_b", float(_eff_base_lr) * float(cfg.loraplus_lr_ratio), _wd)
            elif "lora_A" in _tname or "lora_embedding_A" in _tname:
                _gk = ("lora_a", float(_eff_base_lr), _wd)
            else:
                _gk = ("other_trainable", float(_eff_base_lr), _wd)
        else:
            _gk = ("decay" if _wd > 0 else "no_decay", float(_eff_base_lr), _wd)
        _sim_groups.setdefault(_gk, []).append((_tname, _tshape))
    _expected_group_specs: List[Tuple[str, float, float, List[int], List[Tuple[str, Tuple[int, ...]]]]] = []
    _running_pid = 0
    for (_gtag, _glr, _gwd), _gitems in _sim_groups.items():
        if not _gitems:
            continue
        _gpids = list(range(_running_pid, _running_pid + len(_gitems)))
        _running_pid += len(_gitems)
        _expected_group_specs.append((_gtag, float(_glr), float(_gwd), _gpids, _gitems))

    if len(osd["param_groups"]) != len(_expected_group_specs):
        raise ValueError(
            f"Checkpoint optimizer_state_dict group count {len(osd['param_groups'])} != expected {len(_expected_group_specs)} "
            "(parameter group splitting/merging is forbidden)."
        )
    _canon_opt_probe = torch.optim.AdamW(
        [
            {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": _eg_lr, "weight_decay": _eg_wd}
            for _, _eg_lr, _eg_wd, _, _ in _expected_group_specs
        ]
    )
    _canon_pgs = _canon_opt_probe.state_dict()["param_groups"]
    opt_param_ids: List[Any] = []
    for _g_idx, (pg, _canon_pg, (_exp_gtag, _exp_glr, _exp_gwd, _exp_gpids, _)) in enumerate(
        zip(osd["param_groups"], _canon_pgs, _expected_group_specs)
    ):
        if not isinstance(pg, dict) or not isinstance(pg.get("params"), list) or "lr" not in pg:
            raise ValueError(f"Checkpoint optimizer_state_dict param_group[{_g_idx}] is malformed.")
        if (
            len(pg["params"]) != len(_exp_gpids)
            or any(type(pid) is not int for pid in pg["params"])
            or pg["params"] != _exp_gpids
        ):
            raise ValueError(
                f"Checkpoint optimizer_state_dict param_group[{_g_idx}] ({_exp_gtag}) parameter boundary mismatch: "
                f"got {pg['params'][:8]} (len={len(pg['params'])}) != expected {_exp_gpids[:8]} (len={len(_exp_gpids)})."
            )
        _pg_lr = pg["lr"]
        if isinstance(_pg_lr, bool) or not isinstance(_pg_lr, (int, float)) or not math.isfinite(float(_pg_lr)) or float(_pg_lr) < 0.0:
            raise ValueError(f"Checkpoint optimizer_state_dict param_group[{_g_idx}] has non-finite or negative lr={_pg_lr!r}.")
        if "initial_lr" in pg:
            _pg_ilr = pg["initial_lr"]
            if (
                isinstance(_pg_ilr, bool)
                or not isinstance(_pg_ilr, (int, float))
                or not math.isfinite(float(_pg_ilr))
                or abs(float(_pg_ilr) - _exp_glr) > max(1e-15, 1e-12 * abs(_exp_glr))
            ):
                raise ValueError(
                    f"Checkpoint optimizer_state_dict param_group[{_g_idx}] initial_lr={_pg_ilr!r} != canonical {_exp_glr}."
                )
        for _req_opt_k in (
            "weight_decay",
            "eps",
            "betas",
            "amsgrad",
            "maximize",
            "capturable",
            "differentiable",
            "foreach",
            "fused",
            "decoupled_weight_decay",
        ):
            if _req_opt_k in _canon_pg and _req_opt_k not in pg:
                raise ValueError(
                    f"Checkpoint optimizer_state_dict param_group[{_g_idx}] missing mandatory AdamW field {_req_opt_k!r}."
                )
        _pg_wd = pg.get("weight_decay")
        if (
            isinstance(_pg_wd, bool)
            or not isinstance(_pg_wd, (int, float))
            or not math.isfinite(float(_pg_wd))
            or abs(float(_pg_wd) - _exp_gwd) > 1e-12
        ):
            raise ValueError(
                f"Checkpoint optimizer_state_dict param_group[{_g_idx}] weight_decay={_pg_wd!r} != canonical {_exp_gwd}."
            )
        _pg_eps = pg.get("eps")
        _exp_eps = float(_canon_pg.get("eps", 1e-8))
        if (
            isinstance(_pg_eps, bool)
            or not isinstance(_pg_eps, (int, float))
            or not math.isfinite(float(_pg_eps))
            or abs(float(_pg_eps) - _exp_eps) > max(1e-18, 1e-12 * abs(_exp_eps))
        ):
            raise ValueError(
                f"Checkpoint optimizer_state_dict param_group[{_g_idx}] eps={_pg_eps!r} != canonical {_exp_eps}."
            )
        _pg_betas = pg.get("betas")
        _exp_betas = tuple(float(x) for x in _canon_pg.get("betas", (0.9, 0.999)))
        if (
            not isinstance(_pg_betas, (list, tuple))
            or len(_pg_betas) != 2
            or any(
                isinstance(_b, bool)
                or not isinstance(_b, (int, float))
                or not math.isfinite(float(_b))
                or not (0.0 <= float(_b) < 1.0)
                for _b in _pg_betas
            )
            or any(abs(float(_gb) - _eb) > 1e-12 for _gb, _eb in zip(_pg_betas, _exp_betas))
        ):
            raise ValueError(
                f"Checkpoint optimizer_state_dict param_group[{_g_idx}] betas={_pg_betas!r} != canonical {_exp_betas}."
            )
        for _bool_flag in ("amsgrad", "maximize", "capturable", "differentiable"):
            if _bool_flag in pg:
                _exp_bf = bool(_canon_pg.get(_bool_flag, False))
                if not isinstance(pg[_bool_flag], bool) or pg[_bool_flag] is not _exp_bf:
                    raise ValueError(
                        f"Checkpoint optimizer_state_dict param_group[{_g_idx}] {_bool_flag}={pg[_bool_flag]!r} != canonical {_exp_bf!r}."
                    )
        for _opt_flag in ("foreach", "fused", "decoupled_weight_decay"):
            if _opt_flag in pg and pg[_opt_flag] is not None and not isinstance(pg[_opt_flag], bool):
                raise ValueError(
                    f"Checkpoint optimizer_state_dict param_group[{_g_idx}] {_opt_flag}={pg[_opt_flag]!r} must be bool or None."
                )
            if _opt_flag in _canon_pg:
                _exp_of = _canon_pg[_opt_flag]
                if pg.get(_opt_flag) is not _exp_of:
                    raise ValueError(
                        f"Checkpoint optimizer_state_dict param_group[{_g_idx}] {_opt_flag}={pg.get(_opt_flag)!r} != canonical {_exp_of!r}."
                    )
            elif _opt_flag == "decoupled_weight_decay" and _opt_flag in pg and pg[_opt_flag] is not True:
                raise ValueError(
                    f"Checkpoint optimizer_state_dict param_group[{_g_idx}] decoupled_weight_decay={pg[_opt_flag]!r} != True."
                )
        if "group_name" in pg and pg["group_name"] != _exp_gtag:
            raise ValueError(
                f"Checkpoint optimizer_state_dict param_group[{_g_idx}] group_name={pg['group_name']!r} != expected {_exp_gtag!r}."
            )
        for _hk, _hv in pg.items():
            if _hk == "params" or isinstance(_hv, bool) or _hv is None:
                continue
            if isinstance(_hv, (int, float)) and not math.isfinite(float(_hv)):
                raise ValueError(
                    f"Checkpoint optimizer_state_dict param_group[{_g_idx}][{_hk!r}]={_hv!r} is non-finite!"
                )
        opt_param_ids.extend(pg["params"])
    expected_param_ids = list(range(len(tsd)))
    if len(opt_param_ids) != len(tsd) or any(type(pid) is not int for pid in opt_param_ids) or opt_param_ids != expected_param_ids:
        raise ValueError(
            f"Checkpoint optimizer_state_dict parameter IDs {opt_param_ids[:8]} (len={len(opt_param_ids)}) != canonical 0..{len(tsd) - 1}."
        )
    state_keys = list(osd["state"].keys())
    if (
        len(state_keys) != len(tsd)
        or any(type(sk) is not int for sk in state_keys)
        or set(state_keys) != set(expected_param_ids)
    ):
        raise ValueError(
            f"Checkpoint optimizer_state_dict state IDs {sorted(str(k) for k in state_keys)[:8]} (len={len(state_keys)}) "
            f"!= canonical 0..{len(tsd) - 1} at step {raw_gstep}."
        )
    _ordered_opt_shapes = [_item for _, _, _, _, _grp_items in _expected_group_specs for _item in _grp_items]
    for _pid in expected_param_ids:
        _pst = osd["state"].get(_pid)
        if not isinstance(_pst, dict) or "step" not in _pst or "exp_avg" not in _pst or "exp_avg_sq" not in _pst:
            raise ValueError(
                f"Checkpoint optimizer_state_dict[{_pid}] missing mandatory AdamW fields ('step', 'exp_avg', 'exp_avg_sq')."
            )
        _raw_ost = _pst["step"]
        if isinstance(_raw_ost, bool):
            raise ValueError(f"Checkpoint optimizer_state_dict[{_pid}]['step'] cannot be bool.")
        if torch.is_tensor(_raw_ost):
            if _raw_ost.numel() != 1 or not bool(torch.isfinite(_raw_ost).all().item()):
                raise ValueError(f"Checkpoint optimizer_state_dict[{_pid}]['step'] tensor is non-scalar or non-finite.")
            _ost_f = float(_raw_ost.detach().cpu().item())
            if not _ost_f.is_integer():
                raise ValueError(f"Checkpoint optimizer_state_dict[{_pid}]['step']={_ost_f} is not an exact integer.")
            _ost_i = int(_ost_f)
        elif type(_raw_ost) is int:
            _ost_i = _raw_ost
        elif isinstance(_raw_ost, float) and math.isfinite(_raw_ost) and _raw_ost.is_integer():
            _ost_i = int(_raw_ost)
        else:
            raise ValueError(f"Checkpoint optimizer_state_dict[{_pid}]['step']={_raw_ost!r} is malformed.")
        if _ost_i != raw_gstep:
            raise ValueError(
                f"Checkpoint optimizer_state_dict[{_pid}]['step']={_ost_i} != global_step={raw_gstep}."
            )
        _exp_pname, _exp_pshape = _ordered_opt_shapes[_pid]
        for _mk in ("exp_avg", "exp_avg_sq"):
            _mt = _pst.get(_mk)
            if not torch.is_tensor(_mt) or tuple(_mt.shape) != _exp_pshape:
                raise ValueError(
                    f"Checkpoint optimizer_state_dict[{_pid}][{_mk!r}] for {_exp_pname!r} missing or shape "
                    f"{tuple(_mt.shape) if torch.is_tensor(_mt) else None} != expected {_exp_pshape}."
                )
            if _mt.numel() > 0 and not bool(torch.isfinite(_mt).all().item()):
                raise ValueError(f"Checkpoint optimizer_state_dict[{_pid}][{_mk!r}] contains NaN/Inf!")
            if _mk == "exp_avg_sq" and _mt.numel() > 0 and bool((_mt < 0).any().item()):
                raise ValueError(f"Checkpoint optimizer_state_dict[{_pid}]['exp_avg_sq'] contains negative variance!")

    from transformers import get_cosine_schedule_with_warmup as _get_cos_sched_chk

    raw_ckpt_tot = resume_ckpt.get("total_steps")
    if expected_total_steps is not None:
        if type(expected_total_steps) is not int or expected_total_steps <= 0:
            raise ValueError(f"Invalid expected_total_steps={expected_total_steps!r}.")
        if raw_ckpt_tot is not None and (type(raw_ckpt_tot) is not int or raw_ckpt_tot != expected_total_steps):
            raise ValueError(f"Checkpoint total_steps={raw_ckpt_tot!r} != expected_total_steps={expected_total_steps}.")
        _sched_tot_steps = int(expected_total_steps)
    elif type(raw_ckpt_tot) is int and raw_ckpt_tot > raw_gstep:
        _sched_tot_steps = int(raw_ckpt_tot)
    else:
        raise ValueError("Canonical expected_total_steps (or persisted total_steps > global_step) is required for resume!")
    _sched_warmup = int(_sched_tot_steps * float(cfg.warmup_ratio))
    _ref_opt = torch.optim.AdamW(
        [
            {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": _eg_lr, "weight_decay": _eg_wd}
            for _, _eg_lr, _eg_wd, _, _ in _expected_group_specs
        ]
    )
    _ref_sched = _get_cos_sched_chk(
        _ref_opt,
        num_warmup_steps=_sched_warmup,
        num_training_steps=_sched_tot_steps,
    )
    _allowed_sched_keys = set(_ref_sched.state_dict().keys()) | {
        "last_epoch",
        "base_lrs",
        "_last_lr",
        "verbose",
        "_step_count",
        "_get_lr_called_within_step",
        "lr_lambdas",
        "_is_initial",
    }
    if (
        not isinstance(ssd, dict)
        or not ssd
        or not set(ssd.keys()).issubset(_allowed_sched_keys)
        or type(ssd.get("last_epoch")) is not int
        or ssd["last_epoch"] != raw_gstep
        or not isinstance(ssd.get("base_lrs"), list)
        or len(ssd["base_lrs"]) != len(_expected_group_specs)
        or not isinstance(ssd.get("_last_lr"), list)
        or len(ssd["_last_lr"]) != len(_expected_group_specs)
    ):
        raise ValueError("Checkpoint missing, empty, or group/step-inconsistent scheduler_state_dict.")
    if "lr_lambdas" in ssd and ssd["lr_lambdas"] is not None:
        _n_grp_sched = len(_expected_group_specs)
        if not isinstance(ssd["lr_lambdas"], list) or ssd["lr_lambdas"] not in (
            [None] * _n_grp_sched,
            [{}] * _n_grp_sched,
        ):
            raise ValueError("Checkpoint scheduler_state_dict contains unexpected serialized lr_lambdas.")

    for _ in range(raw_gstep):
        _ref_sched.step()
    _exp_base_lrs = [float(x) for x in _ref_sched.base_lrs]
    _exp_cur_lrs = [float(pg["lr"]) for pg in _ref_opt.param_groups]
    _ref_sched.step()
    _exp_next_lrs = [float(pg["lr"]) for pg in _ref_opt.param_groups]

    for _gi, (_got_blr, _got_llr, _exp_blr, _exp_clr) in enumerate(
        zip(ssd["base_lrs"], ssd["_last_lr"], _exp_base_lrs, _exp_cur_lrs)
    ):
        if isinstance(_got_blr, bool) or not isinstance(_got_blr, (int, float)) or not math.isfinite(float(_got_blr)):
            raise ValueError(f"Checkpoint scheduler_state_dict base_lrs[{_gi}]={_got_blr!r} is non-finite.")
        if abs(float(_got_blr) - _exp_blr) > max(1e-15, 1e-12 * abs(_exp_blr)):
            raise ValueError(
                f"Checkpoint scheduler_state_dict base_lrs[{_gi}]={_got_blr!r} != canonical {_exp_blr}!"
            )
        if isinstance(_got_llr, bool) or not isinstance(_got_llr, (int, float)) or not math.isfinite(float(_got_llr)):
            raise ValueError(f"Checkpoint scheduler_state_dict _last_lr[{_gi}]={_got_llr!r} is non-finite.")
        if abs(float(_got_llr) - _exp_clr) > max(1e-15, 1e-9 * max(1e-12, abs(_exp_clr))):
            raise ValueError(
                f"Checkpoint scheduler_state_dict _last_lr[{_gi}]={_got_llr!r} != canonical step-{raw_gstep} LR {_exp_clr}!"
            )
        _pg_cur_lr = float(osd["param_groups"][_gi]["lr"])
        if abs(_pg_cur_lr - _exp_clr) > max(1e-15, 1e-9 * max(1e-12, abs(_exp_clr))):
            raise ValueError(
                f"Checkpoint optimizer_state_dict param_group[{_gi}]['lr']={_pg_cur_lr!r} != canonical step-{raw_gstep} LR {_exp_clr}!"
            )

    try:
        _probe_opt = torch.optim.AdamW(
            [
                {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": _eg_lr, "weight_decay": _eg_wd}
                for _, _eg_lr, _eg_wd, _, _ in _expected_group_specs
            ]
        )
        _probe_sched = _get_cos_sched_chk(
            _probe_opt,
            num_warmup_steps=_sched_warmup,
            num_training_steps=_sched_tot_steps,
        )
        _probe_sched.load_state_dict(copy.deepcopy(ssd))
        _probe_sched.step()
        _got_next_lrs = [float(pg["lr"]) for pg in _probe_opt.param_groups]
    except Exception as _sched_exc:
        raise ValueError(f"Checkpoint scheduler_state_dict failed restoration/step probe: {_sched_exc}") from _sched_exc
    for _gi, (_gn_lr, _en_lr) in enumerate(zip(_got_next_lrs, _exp_next_lrs)):
        if not math.isfinite(_gn_lr) or abs(_gn_lr - _en_lr) > max(1e-15, 1e-9 * max(1e-12, abs(_en_lr))):
            raise ValueError(
                f"Checkpoint scheduler trajectory mismatch at step {raw_gstep + 1} for group {_gi}: got {_gn_lr} != canonical {_en_lr}!"
            )

    if (
        type(raw_epoch) is not int
        or raw_epoch < 0
        or type(raw_bidx) is not int
        or raw_bidx < 0
        or type(raw_ep_samp) is not int
        or raw_ep_samp < 0
        or type(raw_tot_samp) is not int
        or raw_tot_samp <= 0
    ):
        raise ValueError(
            f"Checkpoint missing or invalid integer cursor fields: epoch={raw_epoch!r}, batch_idx={raw_bidx!r}, "
            f"epoch_samples={raw_ep_samp!r}, total_samples={raw_tot_samp!r}."
        )
    if raw_samp is not None and (type(raw_samp) is not int or raw_samp != raw_tot_samp):
        raise ValueError(f"Checkpoint samples_consumed={raw_samp!r} != total_samples_consumed={raw_tot_samp!r}.")
    if expected_num_train_items is not None:
        exp_ep, exp_bidx, exp_ep_samp, exp_tot_samp = compute_expected_resume_cursor(
            raw_gstep,
            num_train_items=int(expected_num_train_items),
            per_device_batch_size=saved_mb,
            grad_accum_steps=saved_ga,
            world_size=int(world_size),
        )
        if (raw_epoch, raw_bidx, raw_ep_samp, raw_tot_samp) != (exp_ep, exp_bidx, exp_ep_samp, exp_tot_samp):
            raise ValueError(
                f"Checkpoint cursor mismatch at step={raw_gstep}: got (epoch={raw_epoch}, batch_idx={raw_bidx}, "
                f"epoch_samples={raw_ep_samp}, total_samples={raw_tot_samp}) != expected "
                f"({exp_ep}, {exp_bidx}, {exp_ep_samp}, {exp_tot_samp})."
            )

    def _normalize_py_rng_tuple(val: Any) -> Any:
        if isinstance(val, list):
            return tuple(_normalize_py_rng_tuple(x) for x in val)
        if isinstance(val, tuple):
            return tuple(_normalize_py_rng_tuple(x) for x in val)
        return val

    for req_byte_rng in ("loader_gen_state", "epoch_loader_gen_state", "data_gen_state", "torch_cpu_rng_state"):
        r_ten = resume_ckpt.get(req_byte_rng)
        if not torch.is_tensor(r_ten) or r_ten.dtype != torch.uint8 or r_ten.ndim != 1 or r_ten.numel() <= 0:
            raise ValueError(f"Checkpoint missing or invalid uint8 ByteTensor RNG state {req_byte_rng!r}.")
        try:
            _g_chk = torch.Generator(device="cpu")
            _g_chk.set_state(r_ten.detach().cpu())
        except Exception as exc_rng:
            raise ValueError(
                f"Checkpoint ByteTensor RNG state {req_byte_rng!r} (len={r_ten.numel()}) cannot be restored into torch.Generator: {exc_rng}"
            ) from exc_rng
    cuda_rng_list = resume_ckpt.get("torch_cuda_rng_state")
    if cuda_rng_list is not None:
        if not isinstance(cuda_rng_list, (list, tuple)) or any(
            (not torch.is_tensor(ct) or ct.dtype != torch.uint8 or ct.ndim != 1 or ct.numel() <= 0)
            for ct in cuda_rng_list
        ):
            raise ValueError("Checkpoint contains malformed torch_cuda_rng_state list.")
    for req_py_rng in ("python_rng_state", "rollout_rng_state"):
        p_st = resume_ckpt.get(req_py_rng)
        if not isinstance(p_st, (tuple, list)) or len(p_st) != 3:
            raise ValueError(f"Checkpoint missing or malformed Python RNG state {req_py_rng!r}.")
        try:
            _py_norm = _normalize_python_rng_state(p_st)
            _py_chk = random.Random()
            _py_chk.setstate(_py_norm)
            resume_ckpt[req_py_rng] = _py_norm
        except Exception as exc_pyrng:
            raise ValueError(
                f"Checkpoint Python RNG state {req_py_rng!r} failed random.Random().setstate(): {exc_pyrng}"
            ) from exc_pyrng
    if expected_num_train_items is not None and int(world_size) == 1:
        _g_sim = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 30013)
        _sim_dl = DataLoader(
            range(int(expected_num_train_items)),
            batch_size=max(1, int(saved_mb)),
            shuffle=True,
            generator=_g_sim,
        )
        _iters_before_ep = (raw_epoch - 1) if (raw_ep_samp == 0 and raw_epoch > 0) else raw_epoch
        for _ in range(max(0, _iters_before_ep)):
            next(iter(_sim_dl))
        _exp_ep_gen_state = _g_sim.get_state().clone()
        if not torch.equal(resume_ckpt["epoch_loader_gen_state"].detach().cpu(), _exp_ep_gen_state):
            raise ValueError(
                f"Checkpoint epoch_loader_gen_state does not match deterministic epoch shuffle state for "
                f"(seed={cfg.seed}, start_epoch={raw_epoch}, epoch_samples={raw_ep_samp})!"
            )
        next(iter(_sim_dl))
        _exp_ld_gen_state = _g_sim.get_state().clone()
        if not torch.equal(resume_ckpt["loader_gen_state"].detach().cpu(), _exp_ld_gen_state):
            raise ValueError(
                f"Checkpoint loader_gen_state does not match deterministic DataLoader shuffle state for "
                f"(seed={cfg.seed}, start_epoch={raw_epoch}, epoch_samples={raw_ep_samp})!"
            )

    must_check_probe = bool(
        require_probe_history
        or cfg.require_probe
        or (expected_probe_sha256 is not None)
        or (resume_ckpt.get("probe_sha256") is not None)
    )
    if must_check_probe:
        if resume_ckpt.get("probe_sha256") != expected_probe_sha256:
            raise ValueError(
                f"Checkpoint probe_sha256={resume_ckpt.get('probe_sha256')!r} != current {expected_probe_sha256!r}."
            )
        pt_text = resume_ckpt.get("probe_trace_jsonl_text")
        if not isinstance(pt_text, str):
            raise ValueError("Checkpoint missing authenticated probe_trace_jsonl_text string.")
        seen_st: set[int] = set()
        for ln in pt_text.splitlines():
            if not ln.strip():
                continue
            row_j = json.loads(ln)
            if not isinstance(row_j, dict) or row_j.get("run_id") != cfg.run_id:
                raise ValueError("Checkpoint probe_trace_jsonl_text has anonymous or mismatched run_id.")
            st = row_j.get("step")
            if type(st) is not int or st < 0 or st > raw_gstep or st in seen_st:
                raise ValueError(
                    f"Checkpoint probe_trace_jsonl_text has invalid, future, or duplicate step={st!r} at global_step={raw_gstep}."
                )
            if "probe/ce" not in row_j or not math.isfinite(float(row_j["probe/ce"])):
                raise ValueError("Checkpoint probe_trace_jsonl_text row missing finite 'probe/ce'.")
            seen_st.add(st)
        req_milestones = {0} | set(
            range(int(cfg.eval_probe_every), raw_gstep + 1, max(1, int(cfg.eval_probe_every)))
        )
        if not req_milestones.issubset(seen_st):
            missing_ms = sorted(req_milestones - seen_st)
            raise ValueError(
                f"Checkpoint probe_trace_jsonl_text missing required probe milestones {missing_ms} at global_step={raw_gstep}."
            )
    return raw_gstep


def _compute_training_hash(cfg: TrainKDConfig, dataset_sha256: str, total_steps: int) -> str:
    payload = {
        "spec_hash": cfg.spec_hash,
        "student_model": cfg.student_model,
        "teacher_model": cfg.teacher_model,
        "dataset_tag": cfg.dataset_tag,
        "probe_tag": cfg.probe_tag,
        "dataset_sha256": dataset_sha256,
        "parameterization": cfg.parameterization,
        "scaling_rule": cfg.scaling_rule,
        "lora_rank": cfg.lora_rank,
        "ref_rank": cfg.ref_rank,
        "ref_scaling": cfg.ref_scaling,
        "ref_lr": cfg.ref_lr,
        "loraplus_lr_ratio": cfg.loraplus_lr_ratio,
        "init_lora_weights": cfg.init_lora_weights,
        "target_modules": list(cfg.target_modules) if cfg.target_modules is not None else None,
        "objective": cfg.objective,
        "kd_ratio": cfg.kd_ratio,
        "eos_kd_mode": cfg.eos_kd_mode,
        "remap_teacher_eos": cfg.remap_teacher_eos,
        "teacher_chat_prefix_align": cfg.teacher_chat_prefix_align,
        "on_policy_prob": cfg.on_policy_prob,
        "on_policy_loss_type": cfg.on_policy_loss_type or cfg.on_policy_objective,
        "on_policy_ce_ratio": cfg.on_policy_ce_ratio,
        "offline_mixed_loss_control": cfg.offline_mixed_loss_control,
        "use_intruder_damping": cfg.use_intruder_damping,
        "damping_mode": cfg.damping_mode,
        "use_seven_zone_weights": cfg.use_seven_zone_weights,
        "seven_zone_format_weight": cfg.seven_zone_format_weight,
        "token_weight_mode": cfg.token_weight_mode,
        "weight_scope": cfg.weight_scope,
        "learning_rate": cfg.learning_rate,
        "amplitude_match_power": cfg.amplitude_match_power,
        "seed": cfg.seed,
        "cutoff_len": cfg.cutoff_len,
        "total_steps": total_steps,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _atomic_torch_save(payload: Dict[str, Any], target_path: Path) -> Path:
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, str(tmp_path))
    os.replace(str(tmp_path), str(target_path))
    return target_path


def save_trainable_bundle(
    model: torch.nn.Module,
    out_dir: Path,
    cfg: TrainKDConfig,
) -> Path:
    """Save lightweight trainable weights (`adapter_weights.safetensors` or `tuned_weights.safetensors`) + meta."""
    from safetensors.torch import save_file

    base_stu = model.module if hasattr(model, "module") else model
    is_lora = cfg.parameterization in ("lora", "rslora", "fixed_alpha", "dora")
    tensors = {
        k: v.detach().cpu().contiguous()
        for k, v in base_stu.named_parameters()
        if v.requires_grad
    }
    w_name = "adapter_weights.safetensors" if is_lora else "tuned_weights.safetensors"
    w_path = out_dir / w_name
    tmp_w = w_path.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp_w))
    os.replace(str(tmp_w), str(w_path))
    weights_sha256 = compute_model_dir_weights_sha256(w_path)

    sc_meta = (
        resolve_scaling_spec(
            cfg.parameterization,
            cfg.scaling_rule,
            lora_rank=cfg.lora_rank,
            ref_rank=cfg.ref_rank,
            ref_scaling=cfg.ref_scaling,
            init_lora_weights=cfg.init_lora_weights,
            target_modules=cfg.target_modules,
        )
        if is_lora
        else None
    )
    meta = {
        "run_id": cfg.run_id,
        "student_model": cfg.student_model,
        "parameterization": cfg.parameterization,
        "scaling_rule": cfg.scaling_rule,
        "lora_rank": cfg.lora_rank,
        "lora_alpha": float(sc_meta.lora_alpha) if sc_meta is not None else None,
        "scaling_s": float(sc_meta.expected_scaling) if sc_meta is not None else 1.0,
        "ref_rank": cfg.ref_rank,
        "ref_scaling": cfg.ref_scaling,
        "init_lora_weights": cfg.init_lora_weights,
        "target_modules": cfg.target_modules,
        "wise_ft_lambdas": cfg.wise_ft_lambdas,
        "weights_file": w_name,
        "weights_sha256": weights_sha256,
        "is_lora": is_lora,
        "spec_hash": cfg.spec_hash,
    }
    meta_path = out_dir / "adapter_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return w_path


def merge_saved_bundle_to_export_dir(
    bundle_dir: str | Path,
    export_dir: str | Path,
    *,
    wise_ft_lambdas: Optional[str] = None,
    bf16: bool = True,
) -> List[Tuple[float, Path]]:
    """
    Reconstruct FP32->BF16 merged HuggingFace model(s) from a saved trainable bundle without retraining.
    """
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bdir = Path(bundle_dir)
    meta = json.loads((bdir / "adapter_meta.json").read_text(encoding="utf-8"))
    student_model = meta["student_model"]
    param_mode: ParameterizationMode = meta["parameterization"]
    lambdas_str = wise_ft_lambdas or meta.get("wise_ft_lambdas", "1.0")
    lambdas = [float(x.strip()) for x in lambdas_str.split(",") if x.strip()]
    out_dtype = torch.bfloat16 if (bf16 and torch.cuda.is_available()) else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(student_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    clean_base = AutoModelForCausalLM.from_pretrained(student_model, torch_dtype=torch.float32)
    weights_sd = load_file(str(bdir / meta["weights_file"]))
    exp_base = Path(export_dir)
    exported: List[Tuple[float, Path]] = []

    if meta.get("is_lora", False):
        init_mode = meta.get("init_lora_weights")
        work_dtype = out_dtype if (isinstance(init_mode, str) and init_mode.lower().startswith("pissa")) else torch.float32
        work_model = AutoModelForCausalLM.from_pretrained(student_model, torch_dtype=work_dtype)
        spec = resolve_scaling_spec(
            param_mode,
            meta.get("scaling_rule"),
            lora_rank=int(meta.get("lora_rank", 64)),
            ref_rank=int(meta.get("ref_rank", 64)),
            ref_scaling=float(meta.get("ref_scaling", 2.0)),
            init_lora_weights=meta.get("init_lora_weights"),
            target_modules=meta.get("target_modules"),
        )
        work_model = apply_parameterization(
            work_model,
            mode=param_mode,
            spec=spec,
            target_modules=meta.get("target_modules"),
        )
        def _canon_lora_k(k: str) -> str:
            c = k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k
            for _pfx in ("base_model.model.", "base_model."):
                if c.startswith(_pfx):
                    c = c[len(_pfx) :]
                    break
            return re.sub(r"\.(lora_A|lora_B|lora_magnitude_vector)\.default\.", r".\1.", c)

        saved_canon: Dict[str, torch.Tensor] = {}
        for k, v in weights_sd.items():
            ck = _canon_lora_k(k)
            if ck in saved_canon:
                raise KeyError(f"Duplicate canonical LoRA tensor key {ck!r} in {bdir}")
            saved_canon[ck] = v
        trainable_canon: Dict[str, torch.nn.Parameter] = {}
        for k, p in work_model.named_parameters():
            if p.requires_grad:
                ck = _canon_lora_k(k)
                if ck in trainable_canon:
                    raise KeyError(f"Duplicate canonical trainable LoRA key {ck!r} in reconstructed model")
                trainable_canon[ck] = p
        if not saved_canon or set(saved_canon.keys()) != set(trainable_canon.keys()):
            missing_t = sorted(set(trainable_canon.keys()) - set(saved_canon.keys()))[:8]
            extra_s = sorted(set(saved_canon.keys()) - set(trainable_canon.keys()))[:8]
            raise RuntimeError(
                f"Incomplete cross-wrapper LoRA parameter coverage in {bdir}: missing={missing_t}, extra={extra_s}"
            )
        with torch.no_grad():
            for ck, v in saved_canon.items():
                p = trainable_canon[ck]
                if tuple(v.shape) != tuple(p.shape):
                    raise ValueError(f"LoRA shape mismatch on {ck!r}: saved={tuple(v.shape)} != model={tuple(p.shape)}")
                if not torch.isfinite(v).all():
                    raise ValueError(f"Non-finite LoRA weight detected on {ck!r} in {bdir}")
                p.copy_(v.to(device=p.device, dtype=p.dtype))
        deltas, extra_tuned = extract_lora_deltas_fp32(work_model, base_state_dict=clean_base.state_dict())
        for lam in lambdas:
            target = exp_base if len(lambdas) == 1 else Path(f"{exp_base}_lam{lam:g}")
            export_wise_ft_model(
                clean_base,
                target,
                delta_state_dict=deltas,
                extra_tuned_state_dict=extra_tuned or None,
                lam=lam,
                out_dtype=out_dtype,
                tokenizer=tokenizer,
            )
            exported.append((lam, target))
    else:
        tuned_sd = {k: v.detach().cpu() for k, v in clean_base.state_dict().items()}
        for k, v in weights_sd.items():
            tuned_sd[k] = v.detach().cpu()
        for lam in lambdas:
            target = exp_base if len(lambdas) == 1 else Path(f"{exp_base}_lam{lam:g}")
            export_wise_ft_model(
                clean_base,
                target,
                tuned_state_dict=tuned_sd,
                lam=lam,
                out_dtype=out_dtype,
                tokenizer=tokenizer,
            )
            exported.append((lam, target))
    _exp_prov_doc = {
        "run_id": meta.get("run_id") or bdir.name,
        "spec_hash": meta.get("spec_hash") or "",
        "source_weights_sha256": meta.get("weights_sha256") or "",
        "training_hash": meta.get("training_hash") or "",
        "bundle_dir_name": bdir.name,
    }
    for _lam_e, _targ_e in exported:
        _prov_tmp = _targ_e / f".neo_export_provenance.json.{os.getpid()}.tmp"
        _prov_tmp.write_text(
            json.dumps({**_exp_prov_doc, "wise_ft_lambda": _lam_e}, indent=2),
            encoding="utf-8",
        )
        os.replace(str(_prov_tmp), str(_targ_e / ".neo_export_provenance.json"))
    return exported


def _collect_injected_modules_and_counts(model: torch.nn.Module) -> Tuple[List[str], int, int]:
    """Return sorted module names hosting trainable weights plus exact trainable/total param counts."""
    base_stu = model.module if hasattr(model, "module") else model
    injected: List[str] = []
    seen = set()
    for name, mod in base_stu.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            if any(p.requires_grad for p in mod.parameters()):
                if name not in seen:
                    injected.append(name)
                    seen.add(name)
    for pname, p in base_stu.named_parameters():
        if not p.requires_grad:
            continue
        mod_name = pname.rsplit(".", 1)[0] if "." in pname else pname
        if any(mod_name == x or mod_name.startswith(f"{x}.") for x in seen):
            continue
        if mod_name not in seen:
            injected.append(mod_name)
            seen.add(mod_name)
    trainable = sum(p.numel() for p in base_stu.parameters() if p.requires_grad)
    total = sum(p.numel() for p in base_stu.parameters())
    return injected, int(trainable), int(total)


_BAD_TRAIN_GPU_PLACEHOLDERS = {
    "", "n/a", "na", "none", "null", "unknown", "unavailable", "cpu", "mock", "dummy", "fake", "placeholder", "tbd", "-",
}


def _validate_train_gpu_pair_strict(g_obj: Any, ctx_lbl: str) -> Tuple[str, str]:
    if not isinstance(g_obj, dict):
        raise RuntimeError(f"Missing or non-dict physical GPU record on {ctx_lbl} (`Astra R10-4`)!")
    raw_n = g_obj.get("name")
    raw_u = g_obj.get("uuid")
    gn = str(raw_n or "").strip() if not isinstance(raw_n, bool) else ""
    gu = str(raw_u or "").strip() if not isinstance(raw_u, bool) else ""
    u_body = re.sub(r"^(?:gpu-|mig-)", "", gu, flags=re.IGNORECASE)
    u_alnum = re.sub(r"[^0-9a-zA-Z]", "", u_body)
    if (
        gn.lower() in _BAD_TRAIN_GPU_PLACEHOLDERS
        or gu.lower() in _BAD_TRAIN_GPU_PLACEHOLDERS
        or len(gn) < 3
        or len(gu) < 5
        or len(u_alnum) < 4
        or set(u_alnum) <= {"0"}
        or not any(ch.isdigit() or ch in "abcdefABCDEF" for ch in u_alnum)
    ):
        raise RuntimeError(
            f"Invalid, placeholder, or all-zero GPU identity on {ctx_lbl}: name={gn!r}, uuid={gu!r} (`Astra R10-4`)!"
        )
    return (gn, gu)


def resolve_and_package_trainer_gpu_provenance(
    *,
    run_id: str,
    local_rank: int,
    cvd_train: str,
    smi_gpus: List[Dict[str, str]],
    train_gpu_devices: List[Dict[str, Any]],
    train_software_stack: Dict[str, str],
    git_rev: str,
    prior_host_history: Sequence[Dict[str, Any]] = (),
    strict_require_gpu: bool = False,
    started_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Separate PyTorch logical device enumeration (`gpu_devices`) from physical `nvidia-smi` enumeration (`gpus`)
    (`Astra R12-5`), reconciling `assigned_physical_gpu`, `cuda_runtime_device`, `gpu_devices`, and `gpus` across
    physical GPU indices `0, 1, 2, ...` and UUID-based `CUDA_VISIBLE_DEVICES`.
    """
    assigned_train_gpu: Optional[Dict[str, str]] = None
    cuda_runtime_gpu: Optional[Dict[str, Any]] = None
    logical_devs = [dict(d) for d in train_gpu_devices]
    phys_smi = [dict(g) for g in smi_gpus]
    cvd_norm = str(cvd_train or "").strip()

    if local_rank < len(logical_devs):
        _act_dev = logical_devs[local_rank]
        cuda_runtime_gpu = {"index": int(local_rank), "name": str(_act_dev.get("name") or ""), "uuid": str(_act_dev.get("uuid") or "")}

    smi_candidate: Optional[Dict[str, str]] = None
    if phys_smi:
        if cvd_norm and cvd_norm.lower() != "all":
            _toks = [t.strip() for t in cvd_norm.split(",") if t.strip()]
            _sel_tok = _toks[local_rank] if local_rank < len(_toks) else _toks[0]
            _sel_num = str(int(_sel_tok)) if _sel_tok.isdigit() else None
            for _sg in phys_smi:
                _sg_idx = str(_sg.get("index") or "").strip()
                _sg_num = str(int(_sg_idx)) if _sg_idx.isdigit() else None
                if _sg_idx == _sel_tok or (_sel_num is not None and _sg_num == _sel_num) or _sg.get("uuid") == _sel_tok:
                    smi_candidate = {"name": str(_sg["name"]), "uuid": str(_sg["uuid"])}
                    break
        elif local_rank < len(phys_smi):
            smi_candidate = {"name": str(phys_smi[local_rank]["name"]), "uuid": str(phys_smi[local_rank]["uuid"])}

    if cuda_runtime_gpu and cuda_runtime_gpu.get("uuid"):
        _c_uuid = str(cuda_runtime_gpu["uuid"])
        _c_name = str(cuda_runtime_gpu["name"])
        if smi_candidate is not None and smi_candidate.get("uuid") and smi_candidate["uuid"] != _c_uuid:
            raise RuntimeError(
                f"CUDA runtime device {cuda_runtime_gpu} conflicts with nvidia-smi mapping {smi_candidate} "
                f"(CUDA_VISIBLE_DEVICES={cvd_norm!r}); refusing contradictory GPU provenance (`Astra R10-4`)!"
            )
        _matched_by_uuid = next(({"name": str(g["name"]), "uuid": str(g["uuid"])} for g in phys_smi if g.get("uuid") == _c_uuid), None)
        if _matched_by_uuid is not None and _matched_by_uuid["name"] != _c_name:
            raise RuntimeError(
                f"CUDA runtime device name {_c_name!r} conflicts with nvidia-smi name {_matched_by_uuid['name']!r} for UUID {_c_uuid} (`Astra R10-4`)!"
            )
        assigned_train_gpu = _matched_by_uuid if _matched_by_uuid is not None else {"name": _c_name, "uuid": _c_uuid}
    elif smi_candidate is not None:
        assigned_train_gpu = smi_candidate
        if local_rank < len(logical_devs) and not logical_devs[local_rank].get("uuid"):
            logical_devs[local_rank]["uuid"] = smi_candidate["uuid"]
        if cuda_runtime_gpu is not None and not cuda_runtime_gpu.get("uuid"):
            cuda_runtime_gpu["uuid"] = smi_candidate["uuid"]

    if strict_require_gpu:
        _ap_checked = _validate_train_gpu_pair_strict(assigned_train_gpu, f"{run_id} active CUDA device")
        if local_rank >= len(logical_devs) or _validate_train_gpu_pair_strict(logical_devs[local_rank], f"{run_id} train_gpu_devices[{local_rank}]") != _ap_checked:
            raise RuntimeError(f"Active train_gpu_devices[{local_rank}] disagrees with assigned_physical_gpu {_ap_checked} on {run_id} (`Astra R10-4`)!")

    ts_utc = started_at_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cvd_recorded = cvd_norm or "all"
    current_host_segment: Dict[str, Any] = {
        "started_at_utc": ts_utc,
        "git_rev": git_rev,
        "segment_start_step": 0,
        "assigned_physical_gpu": assigned_train_gpu,
        "cuda_runtime_device": cuda_runtime_gpu,
        "gpu_devices": logical_devs,
        "gpus": phys_smi,
        "cuda_visible_devices": cvd_recorded,
        "software_stack": dict(train_software_stack),
    }
    host_history: List[Dict[str, Any]] = [*list(prior_host_history), current_host_segment]
    return {
        "assigned_physical_gpu": assigned_train_gpu,
        "cuda_runtime_device": cuda_runtime_gpu,
        "gpu_devices": logical_devs,
        "gpus": phys_smi,
        "cuda_visible_devices": cvd_recorded,
        "current_host_segment": current_host_segment,
        "host_provenance_history": host_history,
    }


def run_training(
    cfg: TrainKDConfig,
    *,
    on_checkpoint_saved: Optional[Callable[[Path, int], None]] = None,
) -> Dict[str, Any]:
    """Execute end-to-end modern distillation run with step-0 probes, PA-KD, cross-(mb,ga) resume, and DDP parity."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    _validate_config(cfg)
    _set_seed(cfg.seed)
    rollout_rng = random.Random(cfg.seed + 10007)
    data_gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 20011)
    loader_gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 30013)

    global_rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_dist = world_size > 1
    if is_dist and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    is_main = global_rank == 0

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_num_threads(2)
        except Exception:
            pass
    use_amp_bf16 = cfg.bf16 and torch.cuda.is_available()
    load_dtype = torch.float32 if (use_amp_bf16 and cfg.fp32_master_weights and cfg.parameterization in ("full", "same_module_dense")) else (
        torch.bfloat16 if use_amp_bf16 else torch.float32
    )
    export_dtype = torch.bfloat16 if use_amp_bf16 else torch.float32

    out_dir = Path(cfg.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.student_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    teacher_tokenizer = tokenizer
    t_tok_path = cfg.teacher_tokenizer_name_or_path or cfg.teacher_model
    if t_tok_path and t_tok_path != cfg.student_model:
        teacher_tokenizer = AutoTokenizer.from_pretrained(t_tok_path)
        if teacher_tokenizer.pad_token_id is None and getattr(teacher_tokenizer, "eos_token_id", None) is not None:
            teacher_tokenizer.pad_token = teacher_tokenizer.eos_token
    teacher_pad_id = getattr(teacher_tokenizer, "pad_token_id", tokenizer.pad_token_id)
    raw_teacher_eos_id = getattr(teacher_tokenizer, "eos_token_id", tokenizer.eos_token_id)
    eff_teacher_eos_id = raw_teacher_eos_id if cfg.remap_teacher_eos else None

    ds_raw_bytes = Path(cfg.dataset_jsonl).read_bytes()
    dataset_sha256 = hashlib.sha256(ds_raw_bytes).hexdigest()
    exp_ds_env = os.environ.get("NEO_EXPECTED_DATASET_SHA256", "").strip()
    if exp_ds_env and dataset_sha256 != exp_ds_env:
        raise ValueError(
            f"Dataset SHA-256 mismatch before tokenization in run_train_kd: "
            f"actual={dataset_sha256} != expected={exp_ds_env} (`Astra R15-5` fail-closed)!"
        )
    pr_raw_bytes: Optional[bytes] = None
    probe_sha256: Optional[str] = None
    exp_pr_env = os.environ.get("NEO_EXPECTED_PROBE_SHA256", "").strip()
    if cfg.probe_jsonl:
        pr_raw_bytes = Path(cfg.probe_jsonl).read_bytes()
        probe_sha256 = hashlib.sha256(pr_raw_bytes).hexdigest()
        if exp_pr_env and probe_sha256 != exp_pr_env:
            raise ValueError(
                f"Probe SHA-256 mismatch before tokenization in run_train_kd: "
                f"actual={probe_sha256} != expected={exp_pr_env} (`Astra R15-5/R16 §5.3` fail-closed)!"
            )
    elif exp_pr_env:
        raise ValueError(
            f"NEO_EXPECTED_PROBE_SHA256={exp_pr_env} set without cfg.probe_jsonl in run_train_kd (`Astra R16 §5.3` fail-closed)!"
        )
    raw_train = [json.loads(ln) for ln in ds_raw_bytes.decode("utf-8").splitlines() if ln.strip()]
    del ds_raw_bytes
    train_items, integrity = tokenize_and_validate_sft_examples(
        raw_train,
        tokenizer,
        cutoff_len=cfg.cutoff_len,
        truncation_policy=cfg.truncation_policy,
        ignore_index=cfg.ignore_index,
        teacher_tokenizer=teacher_tokenizer,
        teacher_chat_prefix_align=cfg.teacher_chat_prefix_align,
    )
    if is_main:
        with open(out_dir / "dataset_integrity.json", "w", encoding="utf-8") as f:
            json.dump(asdict(integrity), f, indent=2)

    probe_batches: List[Dict[str, torch.Tensor]] = []
    if pr_raw_bytes is not None:
        raw_probe = [json.loads(ln) for ln in pr_raw_bytes.decode("utf-8").splitlines() if ln.strip()]
        del pr_raw_bytes
        probe_items, _ = tokenize_and_validate_sft_examples(
            raw_probe,
            tokenizer,
            cutoff_len=cfg.cutoff_len,
            truncation_policy="drop",
            ignore_index=cfg.ignore_index,
            teacher_tokenizer=teacher_tokenizer,
            teacher_chat_prefix_align=cfg.teacher_chat_prefix_align,
        )
        for i in range(0, len(probe_items), max(1, cfg.per_device_batch_size)):
            probe_batches.append(
                collate_distill_batch(
                    probe_items[i : i + cfg.per_device_batch_size],
                    tokenizer.pad_token_id,
                    ignore_index=cfg.ignore_index,
                    teacher_pad_token_id=teacher_pad_id,
                )
            )
    if cfg.require_probe and not probe_batches:
        raise RuntimeError(
            f"require_probe=True but probe_batches is empty (probe_jsonl={cfg.probe_jsonl!r})."
        )

    student = AutoModelForCausalLM.from_pretrained(
        cfg.student_model,
        torch_dtype=load_dtype,
        attn_implementation=cfg.attn_implementation,
    ).to(device)
    if hasattr(student, "config"):
        student.config.use_cache = False
    if cfg.gradient_checkpointing and hasattr(student, "gradient_checkpointing_enable"):
        student.config.use_cache = False
        try:
            student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            student.gradient_checkpointing_enable()
        if hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()

    spec = resolve_scaling_spec(
        cfg.parameterization,
        cfg.scaling_rule,
        lora_rank=cfg.lora_rank,
        ref_rank=cfg.ref_rank,
        ref_scaling=cfg.ref_scaling,
        init_lora_weights=cfg.init_lora_weights,
        target_modules=cfg.target_modules,
    )
    student = apply_parameterization(
        student,
        mode=cfg.parameterization,
        spec=spec,
        target_modules=cfg.target_modules,
    )
    student.train()
    bulk_edges = compute_base_bulk_edges(student) if cfg.use_intruder_damping else {}
    actual_injected_modules, trainable_param_count, total_param_count = _collect_injected_modules_and_counts(student)

    # Resolve declarative amplitude-matched LR when amplitude_match_power is specified
    effective_lr = float(cfg.learning_rate)
    if cfg.amplitude_match_power is not None and spec is not None:
        anchor_lr = float(cfg.ref_lr if cfg.ref_lr is not None else cfg.learning_rate)
        effective_lr = compute_amplitude_matched_lr(
            cfg.lora_rank,
            spec.expected_scaling,
            amplitude_match_power=float(cfg.amplitude_match_power),
            ref_rank=cfg.ref_rank,
            ref_lr=anchor_lr,
            ref_scaling=cfg.ref_scaling,
        )
    if spec is not None:
        amplitude_metrics = compute_update_amplitude_metrics(cfg.lora_rank, spec.expected_scaling, effective_lr)
        amplitude_metrics["scaling_s"] = float(spec.expected_scaling)
    else:
        amplitude_metrics = {
            "effective_lr": effective_lr,
            "u0_s_eta": effective_lr,
            "u05_sqrtr_s_eta": effective_lr,
            "u1_r_s_eta": effective_lr,
            "scaling_s": 1.0,
        }

    # Capture clean step-0 snapshot & probe top-K BEFORE loading any resume_state.pt
    base_snapshot = capture_base_weight_snapshot(student)
    orig_probe_topk = cache_orig_probe_topk(student, probe_batches, top_k=64, ignore_index=cfg.ignore_index) if probe_batches else None

    teacher = None
    if cfg.teacher_model and (cfg.objective != "ce" or cfg.probe_jsonl):
        teacher = AutoModelForCausalLM.from_pretrained(
            cfg.teacher_model,
            torch_dtype=torch.bfloat16 if use_amp_bf16 else torch.float32,
            attn_implementation=cfg.attn_implementation,
        ).to(device)
        teacher.eval()
        if hasattr(teacher, "config"):
            teacher.config.use_cache = False
        for p in teacher.parameters():
            p.requires_grad_(False)

    small_vram_card = False
    card_vram_gb = 80.0
    if torch.cuda.is_available():
        try:
            card_vram_gb = float(torch.cuda.get_device_properties(device).total_memory) / (1024.0**3)
            small_vram_card = card_vram_gb < 36.0
        except Exception:
            small_vram_card = False
    teacher_probe_only = (
        teacher is not None
        and cfg.objective == "ce"
        and cfg.on_policy_prob == 0.0
        and (not cfg.offline_mixed_loss_control)
    )
    need_4b_full_80g_offload = (
        card_vram_gb < 88.0 and ("4B" in cfg.student_model) and (cfg.parameterization == "full")
    )
    if (small_vram_card or need_4b_full_80g_offload) and (not teacher_probe_only) and teacher is not None:
        t_bytes = sum(p.numel() * p.element_size() for p in teacher.parameters())
        if t_bytes > int(10 * (1024**3)):
            offload_mods: List[torch.nn.Module] = []
            if hasattr(teacher, "lm_head") and isinstance(teacher.lm_head, torch.nn.Module):
                # Only offload lm_head if not tied to input embeddings
                in_emb = teacher.get_input_embeddings() if hasattr(teacher, "get_input_embeddings") else None
                if in_emb is None or getattr(in_emb, "weight", None) is not getattr(teacher.lm_head, "weight", None):
                    offload_mods.append(teacher.lm_head)
            t_inner = getattr(teacher, "model", None)
            t_layers = getattr(t_inner, "layers", None) if t_inner is not None else None
            _raw_noff = os.environ.get("NEO_TEACHER_OFFLOAD_LAYERS")
            n_off = (
                int(_raw_noff)
                if (_raw_noff is not None and str(_raw_noff).strip() != "")
                else (8 if need_4b_full_80g_offload else 4)
            )
            if t_layers is not None:
                if n_off < 0 or n_off > len(t_layers):
                    raise ValueError(
                        f"Invalid NEO_TEACHER_OFFLOAD_LAYERS={n_off}; expected integer in 0..{len(t_layers)}."
                    )
                if n_off > 0 and len(t_layers) >= min(8, n_off):
                    for lyr in list(t_layers)[-n_off:]:
                        offload_mods.append(lyr)
            for mod in offload_mods:
                mod.to("cpu")
                mod.register_forward_pre_hook(lambda m, inp: m.to(device) and None)
                mod.register_forward_hook(lambda m, inp, out: (m.to("cpu"), None)[1])
            torch.cuda.empty_cache()

    dataset = JsonlDistillDataset(train_items)
    sampler = DistributedSampler(dataset, shuffle=True, seed=cfg.seed) if is_dist else None
    loader = DataLoader(
        dataset,
        batch_size=cfg.per_device_batch_size,
        shuffle=(sampler is None),
        generator=loader_gen if sampler is None else None,
        sampler=sampler,
        collate_fn=lambda fs: collate_distill_batch(
            fs, tokenizer.pad_token_id, ignore_index=cfg.ignore_index, teacher_pad_token_id=teacher_pad_id
        ),
    )

    param_groups = build_optimizer_param_groups(
        student,
        base_lr=effective_lr,
        weight_decay=cfg.weight_decay,
        loraplus_lr_ratio=cfg.loraplus_lr_ratio,
    )
    optimizer = torch.optim.AdamW(param_groups)
    steps_per_epoch = max(1, math.ceil(len(loader) / cfg.grad_accum_steps))
    total_steps = cfg.max_steps if cfg.max_steps is not None else max(1, int(math.ceil(steps_per_epoch * cfg.num_epochs)))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * cfg.warmup_ratio), num_training_steps=total_steps
    )

    git_rev = _git_revision()
    training_hash = _compute_training_hash(cfg, dataset_sha256, total_steps)
    train_gpu_devices: List[Dict[str, Any]] = []
    smi_gpus: List[Dict[str, str]] = []
    cvd_train = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if torch.cuda.is_available():
        try:
            smi_out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total", "--format=csv,noheader"],
                text=True,
            ).strip()
            for _sln in smi_out.splitlines():
                _sp = [p.strip() for p in _sln.split(",")]
                if len(_sp) >= 4 and _sp[1] and _sp[2]:
                    smi_gpus.append({"index": _sp[0], "name": _sp[1], "uuid": _sp[2], "memory": _sp[3]})
        except Exception:
            pass
        for d_idx in range(torch.cuda.device_count()):
            p_dev = torch.cuda.get_device_properties(d_idx)
            raw_uuid = getattr(p_dev, "uuid", None)
            dev_uuid = (
                f"GPU-{raw_uuid}"
                if raw_uuid is not None and str(raw_uuid).strip() and not str(raw_uuid).startswith(("GPU-", "MIG-"))
                else (str(raw_uuid).strip() if raw_uuid is not None else "")
            )
            dev_name = str(getattr(p_dev, "name", "") or "").strip()
            train_gpu_devices.append(
                {
                    "index": d_idx,
                    "name": dev_name or "unknown",
                    "uuid": dev_uuid,
                    "vram_gb": round(float(getattr(p_dev, "total_memory", 0)) / (1024**3), 2),
                    "sm_arch": f"sm_{getattr(p_dev, 'major', 0)}{getattr(p_dev, 'minor', 0)}",
                }
            )
    elif os.environ.get("NEO_TEST_MOCK_ASSIGNED_GPU_JSON", "").strip():
        _mock_g = json.loads(os.environ["NEO_TEST_MOCK_ASSIGNED_GPU_JSON"])
        _m_name = str(_mock_g.get("name") or "")
        _m_uuid = str(_mock_g.get("uuid") or "")
        train_gpu_devices = [{"index": 0, "name": _m_name, "uuid": _m_uuid, "vram_gb": 96.0, "sm_arch": "sm_120"}]
        if isinstance(_mock_g.get("smi_gpus"), list):
            smi_gpus = [dict(x) for x in _mock_g["smi_gpus"] if isinstance(x, dict)]

    train_software_stack: Dict[str, str] = {
        "torch": str(getattr(torch, "__version__", "unknown")),
        "cuda": str(getattr(torch.version, "cuda", "none")),
    }
    for _pkg in ("transformers", "vllm", "safetensors"):
        try:
            import importlib.metadata as _im_meta

            train_software_stack[_pkg] = str(_im_meta.version(_pkg))
        except Exception:
            train_software_stack[_pkg] = "unavailable"
    prior_host_history: List[Dict[str, Any]] = []
    existing_man_p = out_dir / "train_manifest.json"
    if existing_man_p.is_file():
        try:
            _prev_m = json.loads(existing_man_p.read_text(encoding="utf-8"))
            if (
                isinstance(_prev_m, dict)
                and _prev_m.get("run_id") == cfg.run_id
                and isinstance(_prev_m.get("host_provenance_history"), list)
            ):
                prior_host_history.extend(_prev_m["host_provenance_history"])
        except Exception:
            pass

    _strict_gpu_req = (
        str(cfg.run_id).startswith("p2_")
        or os.environ.get("NEO_STRICT_SAME_PHYSICAL_GPU_RESUME", "").strip() == "1"
    ) and (torch.cuda.is_available() or bool(os.environ.get("NEO_TEST_MOCK_ASSIGNED_GPU_JSON", "").strip()))
    _gpu_pkg = resolve_and_package_trainer_gpu_provenance(
        run_id=str(cfg.run_id),
        local_rank=local_rank,
        cvd_train=cvd_train,
        smi_gpus=smi_gpus,
        train_gpu_devices=train_gpu_devices,
        train_software_stack=train_software_stack,
        git_rev=git_rev,
        prior_host_history=prior_host_history,
        strict_require_gpu=_strict_gpu_req,
    )
    assigned_train_gpu = _gpu_pkg["assigned_physical_gpu"]
    cuda_runtime_gpu = _gpu_pkg["cuda_runtime_device"]
    train_gpu_devices = _gpu_pkg["gpu_devices"]
    smi_gpus = _gpu_pkg["gpus"]
    current_host_segment = _gpu_pkg["current_host_segment"]
    host_provenance_history = _gpu_pkg["host_provenance_history"]
    provenance_summary: Dict[str, Any] = {
        "run_id": cfg.run_id,
        "spec_hash": cfg.spec_hash,
        "git_rev": git_rev,
        "eval_harness_version": EVAL_HARNESS_VERSION,
        "dataset_tag": cfg.dataset_tag,
        "probe_tag": cfg.probe_tag,
        "dataset_sha256": dataset_sha256,
        "probe_sha256": probe_sha256,
        "training_hash": training_hash,
        "assigned_physical_gpu": assigned_train_gpu,
        "cuda_runtime_device": cuda_runtime_gpu,
        "gpu_devices": train_gpu_devices,
        "gpus": smi_gpus,
        "cuda_visible_devices": _gpu_pkg["cuda_visible_devices"],
        "software_stack": train_software_stack,
        "host_provenance_history": host_provenance_history,
        "student_eos_token_id": tokenizer.eos_token_id,
        "teacher_eos_token_id": raw_teacher_eos_id,
        "remap_teacher_eos": cfg.remap_teacher_eos,
        "world_size": world_size,
        "target_steps": total_steps,
        "effective_lr": effective_lr,
        "amplitude_metrics": amplitude_metrics,
        "actual_injected_modules": actual_injected_modules,
        "trainable_param_count": trainable_param_count,
        "total_param_count": total_param_count,
        "teacher_native_eos_count": integrity.teacher_native_eos_count,
        "appended_eos_count": integrity.appended_eos_count,
        "teacher_length_truncated_count": integrity.teacher_length_truncated_count,
        "config": asdict(cfg),
    }
    if is_main:
        manifest_path = out_dir / "train_manifest.json"
        tmp_man = Path(f"{manifest_path}.tmp")
        tmp_man.write_text(json.dumps(provenance_summary, indent=2), encoding="utf-8")
        os.replace(str(tmp_man), str(manifest_path))

    if is_dist:
        student = torch.nn.parallel.DistributedDataParallel(
            student, device_ids=[local_rank] if torch.cuda.is_available() else None
        )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    metrics_log_path = out_dir / "train_metrics.jsonl"
    probe_log_path = out_dir / "probe_trace.jsonl"
    rollout_log_path = out_dir / "rollout_trace.jsonl"
    global_step = 0
    start_epoch = 0
    resume_epoch_samples = 0
    total_samples_consumed = 0
    effective_supervised_tokens = 0
    resume_ckpt: Optional[Dict[str, Any]] = None
    pending_inner_rng_restore: Optional[Dict[str, Any]] = None

    ckpt_candidate: Optional[Path] = None
    if cfg.resume_from_checkpoint:
        if cfg.resume_from_checkpoint == "auto":
            cand = out_dir / "resume_state.pt"
            if cand.exists():
                ckpt_candidate = cand
        else:
            cand = Path(cfg.resume_from_checkpoint)
            if cand.exists():
                ckpt_candidate = cand

    if ckpt_candidate is not None:
        resume_ckpt = torch.load(str(ckpt_candidate), map_location="cpu", weights_only=False)
        base_stu = student.module if hasattr(student, "module") else student
        param_map = dict(base_stu.named_parameters())
        expected_trainable_shapes = {
            k: tuple(p.shape) for k, p in base_stu.named_parameters() if p.requires_grad
        }
        validate_resume_checkpoint_payload(
            resume_ckpt,
            cfg,
            expected_dataset_sha256=dataset_sha256,
            expected_total_steps=total_steps,
            expected_training_hash=training_hash,
            expected_probe_sha256=probe_sha256,
            expected_num_train_items=len(dataset),
            expected_trainable_shapes=expected_trainable_shapes,
            world_size=world_size,
            require_probe_history=bool(cfg.require_probe or bool(probe_batches)),
        )
        with torch.no_grad():
            for pname, pval in resume_ckpt["trainable_state_dict"].items():
                param_map[pname].copy_(pval.to(device=param_map[pname].device, dtype=param_map[pname].dtype))
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        global_step = int(resume_ckpt["global_step"])
        start_epoch = int(resume_ckpt["start_epoch"])
        saved_mb = int(resume_ckpt.get("saved_micro_batch_size", cfg.per_device_batch_size))
        saved_ga = int(resume_ckpt.get("saved_grad_accum_steps", cfg.grad_accum_steps))
        if (cfg.on_policy_prob > 0.0 or cfg.disallow_oom_mb_backoff) and (saved_mb, saved_ga) != (cfg.per_device_batch_size, cfg.grad_accum_steps):
            raise ValueError(
                f"On-Policy/locked GKD forbids cross-(mb,ga) resume from ({saved_mb},{saved_ga}) to ({cfg.per_device_batch_size},{cfg.grad_accum_steps})."
            )
        resume_epoch_samples = int(
            resume_ckpt.get("epoch_samples_consumed", int(resume_ckpt.get("resume_batch_idx", 0)) * saved_mb)
        )
        total_samples_consumed = int(resume_ckpt.get("total_samples_consumed", resume_epoch_samples))
        effective_supervised_tokens = int(resume_ckpt.get("effective_supervised_tokens", 0))
        if (saved_mb, saved_ga) != (cfg.per_device_batch_size, cfg.grad_accum_steps) and is_main:
            print(
                f"[resume] Re-aligned checkpoint from (mb={saved_mb}, ga={saved_ga}) -> "
                f"(mb={cfg.per_device_batch_size}, ga={cfg.grad_accum_steps}): "
                f"epoch_samples={resume_epoch_samples}, step={global_step}"
            )
        pending_inner_rng_restore = resume_ckpt
        if resume_epoch_samples == 0 and "loader_gen_state" in resume_ckpt:
            loader_gen.set_state(resume_ckpt["loader_gen_state"])
        strict_gpu_resume = str(cfg.run_id).startswith("p2_") or os.environ.get("NEO_STRICT_SAME_PHYSICAL_GPU_RESUME", "").strip() == "1"
        raw_ckpt_hist = resume_ckpt.get("host_provenance_history")
        if strict_gpu_resume:
            cur_pair = _validate_train_gpu_pair_strict(assigned_train_gpu, f"{cfg.run_id} resume current GPU")
            if not isinstance(raw_ckpt_hist, list) or len(raw_ckpt_hist) == 0:
                raise RuntimeError(
                    f"Checkpoint for {cfg.run_id} has missing or empty `host_provenance_history`; "
                    f"refusing unverified resume (`Astra R10-4`)!"
                )
            prev_step_seen = -1
            for _sidx, _seg in enumerate(raw_ckpt_hist):
                if not isinstance(_seg, dict):
                    raise RuntimeError(f"Non-object segment[{_sidx}] in checkpoint `host_provenance_history` on {cfg.run_id} (`Astra R10-4`)!")
                _ppair = _validate_train_gpu_pair_strict(_seg.get("assigned_physical_gpu"), f"{cfg.run_id} checkpoint segment[{_sidx}]")
                if _ppair != cur_pair:
                    raise RuntimeError(
                        f"Cross-GPU mid-run checkpoint resume forbidden on {cfg.run_id} (`Addendum 3 §1` / `Astra R9-4` / `R10-4`): "
                        f"checkpoint segment[{_sidx}] trained on {_ppair} != current GPU {cur_pair}!"
                    )
                _seg_devs = _seg.get("gpu_devices")
                if not isinstance(_seg_devs, list) or len(_seg_devs) == 0:
                    raise RuntimeError(
                        f"Checkpoint segment[{_sidx}] on {cfg.run_id} lacks mandatory non-empty `gpu_devices` record (`Astra R10-4`)!"
                    )
                _act_sdev = _seg_devs[local_rank] if local_rank < len(_seg_devs) else _seg_devs[0]
                if _validate_train_gpu_pair_strict(_act_sdev, f"{cfg.run_id} checkpoint segment[{_sidx}] gpu_devices") != cur_pair:
                    raise RuntimeError(
                        f"Checkpoint segment[{_sidx}] `gpu_devices` contradicts `assigned_physical_gpu` {cur_pair} on {cfg.run_id} (`Astra R10-4`)!"
                    )
                if _sidx == 0:
                    if (
                        "segment_start_step" not in _seg
                        or type(_seg.get("segment_start_step")) is not int
                        or int(_seg["segment_start_step"]) != 0
                        or ("resumed_from_step" in _seg and (type(_seg["resumed_from_step"]) is not int or int(_seg["resumed_from_step"]) != 0))
                    ):
                        raise RuntimeError(
                            f"Incomplete checkpoint GPU history on {cfg.run_id}: initial segment[0] lacks explicit integer `segment_start_step=0` (`Astra R11-5`)!"
                        )
                    _raw_seg_start = 0
                else:
                    _raw_seg_start = _seg.get("resumed_from_step")
                    if type(_raw_seg_start) is not int or (
                        "segment_start_step" in _seg and _seg.get("segment_start_step") != _raw_seg_start
                    ):
                        raise RuntimeError(
                            f"Incomplete step provenance on checkpoint segment[{_sidx}] of {cfg.run_id}: missing integer `resumed_from_step` (`Astra R10-4/R11-5`)!"
                        )
                    if not (prev_step_seen < _raw_seg_start < global_step):
                        raise RuntimeError(
                            f"Non-monotonic or out-of-range checkpoint GPU history on {cfg.run_id}: segment[{_sidx}] step={_raw_seg_start} vs prev={prev_step_seen}, global_step={global_step} (`Astra R10-4/R11-5`)!"
                        )
                prev_step_seen = _raw_seg_start
        if isinstance(raw_ckpt_hist, list) and raw_ckpt_hist:
            host_provenance_history = [
                *list(raw_ckpt_hist),
                {**current_host_segment, "segment_start_step": global_step, "resumed_from_step": global_step},
            ]
            provenance_summary["host_provenance_history"] = host_provenance_history
            if is_main:
                manifest_path = out_dir / "train_manifest.json"
                tmp_man = Path(f"{manifest_path}.tmp")
                tmp_man.write_text(json.dumps(provenance_summary, indent=2), encoding="utf-8")
                os.replace(str(tmp_man), str(manifest_path))
        if is_main:
            ckpt_log_map = (
                (metrics_log_path, "train_metrics_jsonl_text"),
                (probe_log_path, "probe_trace_jsonl_text"),
                (rollout_log_path, "rollout_trace_jsonl_text"),
            )
            for log_p, ckpt_key in ckpt_log_map:
                has_embedded = ckpt_key in resume_ckpt and isinstance(resume_ckpt.get(ckpt_key), str)
                if ckpt_key == "probe_trace_jsonl_text" and (cfg.require_probe or bool(probe_batches)) and not has_embedded:
                    raise ValueError(
                        f"Checkpoint for {cfg.run_id} lacks authenticated probe_trace_jsonl_text; refusing unauthenticated node-local probe fallback."
                    )
                # Prohibit unauthenticated node-local log fallback across resumes: restore strictly from authenticated checkpoint state!
                raw_lines: List[str] = str(resume_ckpt[ckpt_key]).splitlines() if has_embedded else []
                kept_lines: List[str] = []
                seen_steps: set[int] = set()
                for ln in raw_lines:
                    if not ln.strip():
                        continue
                    try:
                        row_j = json.loads(ln)
                    except Exception as exc_ln:
                        if ckpt_key == "probe_trace_jsonl_text":
                            raise ValueError(f"Malformed JSON row in authenticated {ckpt_key}: {exc_ln}") from exc_ln
                        continue
                    if not isinstance(row_j, dict):
                        if ckpt_key == "probe_trace_jsonl_text":
                            raise ValueError(f"Non-object JSON row in authenticated {ckpt_key}")
                        continue
                    row_rid = row_j.get("run_id")
                    if not isinstance(row_rid, str) or not row_rid.strip() or row_rid.strip() != str(cfg.run_id):
                        if ckpt_key == "probe_trace_jsonl_text":
                            raise ValueError(
                                f"Anonymous or mismatched run_id={row_rid!r} in authenticated probe_trace_jsonl_text for {cfg.run_id}"
                            )
                        continue
                    raw_st = row_j.get("step") if "step" in row_j else row_j.get("rollout_step")
                    if type(raw_st) is not int or raw_st < 0:
                        if ckpt_key == "probe_trace_jsonl_text":
                            raise ValueError(f"Invalid or missing integer step={raw_st!r} in authenticated probe_trace_jsonl_text")
                        continue
                    if raw_st > global_step:
                        if ckpt_key == "probe_trace_jsonl_text":
                            raise ValueError(
                                f"Future probe step={raw_st} > global_step={global_step} in authenticated probe_trace_jsonl_text for {cfg.run_id}"
                            )
                        continue
                    if ckpt_key == "probe_trace_jsonl_text" and raw_st in seen_steps:
                        raise ValueError(f"Duplicate probe step={raw_st} in authenticated probe_trace_jsonl_text for {cfg.run_id}")
                    seen_steps.add(raw_st)
                    kept_lines.append(ln)
                log_p.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")
    elif is_main:
        for log_p in (metrics_log_path, probe_log_path, rollout_log_path):
            if log_p.exists():
                log_p.unlink()

    # Step-0 zero-drift baseline probe before any optimizer step
    if is_main and probe_batches and global_step == 0:
        base_stu = student.module if hasattr(student, "module") else student
        step0_probe = evaluate_heldout_probe(
            base_stu,
            teacher,
            probe_batches,
            objective=cfg.objective,
            temperature=cfg.temperature,
            skew_beta=cfg.skew_beta,
            chunk_size=cfg.chunk_size,
            ignore_index=cfg.ignore_index,
            vocab_policy=cfg.vocab_policy,
            base_snapshot=base_snapshot,
            orig_probe_topk=orig_probe_topk,
            student_eos_token_id=tokenizer.eos_token_id,
            teacher_eos_token_id=eff_teacher_eos_id,
            use_bf16=use_amp_bf16,
        )
        with open(probe_log_path, "a", encoding="utf-8") as pf:
            pf.write(json.dumps({"run_id": cfg.run_id, "step": 0, **step0_probe}) + "\n")
    if is_dist and probe_batches and global_step == 0:
        dist.barrier()
    if small_vram_card and teacher_probe_only and teacher is not None:
        teacher.to("cpu")
        torch.cuda.empty_cache()

    eff_on_policy_obj: DistillationObjective = cfg.on_policy_loss_type or cfg.on_policy_objective
    save_interval = cfg.save_every_steps if cfg.save_every_steps is not None else (total_steps // 4)
    total_epochs = int(math.ceil(cfg.num_epochs))
    stop_training = global_step >= total_steps

    for epoch in range(start_epoch, total_epochs):
        if stop_training:
            break
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch_samples_target = resume_epoch_samples if (resume_ckpt is not None and epoch == start_epoch) else 0
        if resume_ckpt is not None and epoch == start_epoch and epoch_samples_target > 0 and "epoch_loader_gen_state" in resume_ckpt:
            loader_gen.set_state(resume_ckpt["epoch_loader_gen_state"])
        epoch_loader_gen_state = loader_gen.get_state()

        skip_batches = epoch_samples_target // cfg.per_device_batch_size
        intra_skip = epoch_samples_target % cfg.per_device_batch_size
        epoch_samples_consumed = epoch_samples_target

        micro_buffer: List[Dict[str, torch.Tensor]] = []
        n_batches = len(loader)

        for batch_idx, batch in enumerate(loader):
            if resume_ckpt is not None and epoch == start_epoch:
                if batch_idx < skip_batches:
                    continue
                if batch_idx == skip_batches and intra_skip > 0:
                    batch = {k: v[intra_skip:] if torch.is_tensor(v) else v for k, v in batch.items()}
                    if batch["input_ids"].size(0) == 0:
                        continue
            if pending_inner_rng_restore is not None:
                random.setstate(_normalize_python_rng_state(pending_inner_rng_restore["python_rng_state"]))
                rollout_rng.setstate(_normalize_python_rng_state(pending_inner_rng_restore["rollout_rng_state"]))
                torch.set_rng_state(pending_inner_rng_restore["torch_cpu_rng_state"])
                data_gen.set_state(pending_inner_rng_restore["data_gen_state"])
                if torch.cuda.is_available() and pending_inner_rng_restore.get("torch_cuda_rng_state") is not None:
                    torch.cuda.set_rng_state_all(pending_inner_rng_restore["torch_cuda_rng_state"])
                pending_inner_rng_restore = None
                resume_ckpt = None

            if global_step >= total_steps:
                stop_training = True
                micro_buffer.clear()
                break
            b_rows = int(batch["input_ids"].size(0))
            epoch_samples_consumed += b_rows
            total_samples_consumed += b_rows
            micro_buffer.append(batch)
            is_flush = (len(micro_buffer) == cfg.grad_accum_steps) or (batch_idx == n_batches - 1)
            if not is_flush:
                continue

            step_t0 = time.perf_counter()
            rollout_t0 = time.perf_counter()
            processed_buffer: List[Tuple[Dict[str, torch.Tensor], bool]] = []
            step_rollout_stats: List[Dict[str, float]] = []
            for mb in micro_buffer:
                mb_dev = {k: v.to(device) if torch.is_tensor(v) else v for k, v in mb.items()}
                is_on_policy = False
                if cfg.on_policy_prob > 0.0 and rollout_rng.random() < cfg.on_policy_prob:
                    base_stu = student.module if hasattr(student, "module") else student
                    new_ids, new_mask, new_lbl, t_ids, t_mask, t_lbl, r_stats = build_on_policy_rollout_batch_with_stats(
                        base_stu,
                        mb_dev["input_ids"],
                        mb_dev["labels"],
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                        attention_mask=mb_dev["attention_mask"],
                        max_new_tokens=cfg.on_policy_max_new_tokens,
                        max_total_len=cfg.cutoff_len,
                        ignore_index=cfg.ignore_index,
                        teacher_prompt_ids=mb_dev.get("teacher_prompt_ids"),
                        teacher_prompt_mask=mb_dev.get("teacher_prompt_mask"),
                    )
                    mb_dev = {"input_ids": new_ids, "attention_mask": new_mask, "labels": new_lbl}
                    if t_ids is not None:
                        mb_dev["teacher_input_ids"] = t_ids
                        mb_dev["teacher_attention_mask"] = t_mask
                        mb_dev["teacher_labels"] = t_lbl
                    step_rollout_stats.append(r_stats)
                    is_on_policy = True
                processed_buffer.append((mb_dev, is_on_policy))
            rollout_dt = max(time.perf_counter() - rollout_t0, 0.0) if step_rollout_stats else 0.0
            train_compute_t0 = time.perf_counter()

            total_step_tokens = _count_step_valid_tokens(
                [p[0] for p in processed_buffer], device, ignore_index=cfg.ignore_index
            )
            if float(total_step_tokens.item()) <= 0.0:
                micro_buffer.clear()
                continue
            total_step_kd_tokens: Optional[torch.Tensor] = None
            if cfg.eos_kd_mode == "masked":
                total_step_kd_tokens = _count_step_kd_tokens(
                    [p[0] for p in processed_buffer],
                    device,
                    eos_token_id=tokenizer.eos_token_id,
                    ignore_index=cfg.ignore_index,
                )

            optimizer.zero_grad(set_to_none=True)
            step_ce = 0.0
            step_kd = 0.0
            online_examples = 0
            offline_examples = 0
            online_valid_tokens = 0
            offline_valid_tokens = 0
            ce_coeff_tok_sum = 0.0
            skl_coeff_tok_sum = 0.0
            srkl_coeff_tok_sum = 0.0
            t_eos_id = eff_teacher_eos_id
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp_bf16 else contextlib.nullcontext()

            for mb_idx, (mb_dev, is_on_policy) in enumerate(processed_buffer):
                labels = mb_dev["labels"]
                stu_inputs = prepare_teacher_inputs(mb_dev)
                sync_ctx = (
                    student.no_sync()
                    if (is_dist and mb_idx < len(processed_buffer) - 1 and hasattr(student, "no_sync"))
                    else contextlib.nullcontext()
                )
                tok_weights = None
                if cfg.use_seven_zone_weights and cfg.token_weight_mode in ("seven_zone", "random_permute"):
                    tok_texts = [
                        tokenizer.convert_ids_to_tokens(mb_dev["input_ids"][b].tolist())
                        for b in range(mb_dev["input_ids"].size(0))
                    ]
                    tok_weights = build_seven_zone_token_weights(
                        labels,
                        tok_texts,
                        eos_token_id=tokenizer.eos_token_id,
                        format_weight=cfg.seven_zone_format_weight,
                        ignore_index=cfg.ignore_index,
                        normalize_mean=True,
                    )
                    if cfg.token_weight_mode == "random_permute":
                        for b_idx in range(tok_weights.size(0)):
                            active = labels[b_idx, 1:].ne(cfg.ignore_index)
                            if active.any():
                                vals = tok_weights[b_idx, 1:][active]
                                perm = torch.randperm(vals.numel(), generator=data_gen).to(vals.device)
                                tok_weights[b_idx, 1:][active] = vals[perm]

                with sync_ctx:
                    if is_on_policy:
                        mb_obj = eff_on_policy_obj
                        mb_kd_ratio = 1.0 - cfg.on_policy_ce_ratio
                    elif cfg.offline_mixed_loss_control and rollout_rng.random() < 0.5:
                        mb_obj = "srkl"
                        mb_kd_ratio = 1.0 - cfg.on_policy_ce_ratio
                    else:
                        mb_obj = cfg.objective
                        mb_kd_ratio = cfg.kd_ratio

                    cross_teacher_override = (
                        os.environ.get("NEO_DISABLE_OFFLINE_TOPK") == "1"
                        or (cfg.dataset_tag == "qwen3_8b_10k" and bool(cfg.teacher_model) and cfg.teacher_model != "Qwen/Qwen3-8B")
                        or (cfg.dataset_tag == "self_kd_orig_1p7b_10k" and bool(cfg.teacher_model) and cfg.teacher_model != "Qwen/Qwen3-1.7B-Base")
                        or (cfg.dataset_tag == "olmo2_7b_10k" and bool(cfg.teacher_model) and cfg.teacher_model != "allenai/OLMo-2-1124-7B-Instruct")
                    )
                    use_offline_topk = ("teacher_topk_indices" in mb_dev) and (not is_on_policy) and (not cross_teacher_override)
                    t_logits = None
                    t_labels = None
                    if (not use_offline_topk) and teacher is not None and mb_obj != "ce" and mb_kd_ratio > 0.0:
                        with torch.no_grad(), amp_ctx:
                            if "teacher_input_ids" in mb_dev:
                                t_in: Dict[str, torch.Tensor] = {"input_ids": mb_dev["teacher_input_ids"]}
                                if "teacher_attention_mask" in mb_dev:
                                    t_in["attention_mask"] = mb_dev["teacher_attention_mask"]
                                t_logits = teacher(**t_in, output_hidden_states=False, return_dict=True).logits
                                t_labels = mb_dev.get("teacher_labels")
                            else:
                                t_logits = teacher(**stu_inputs, output_hidden_states=False, return_dict=True).logits
                        if small_vram_card and t_logits is not None:
                            t_logits = t_logits.to("cpu")

                    with amp_ctx:
                        stu_out = student(**stu_inputs, output_hidden_states=False, return_dict=True)
                    stu_logits = stu_out.logits
                    del stu_out

                    if cfg.use_seven_zone_weights and cfg.token_weight_mode == "dft":
                        with torch.no_grad():
                            s_logits_det = stu_logits.detach().float()
                            tok_weights = torch.zeros_like(labels, dtype=torch.float32)
                            if labels.size(1) >= 2:
                                valid_mask = labels[:, 1:].ne(cfg.ignore_index)
                                safe_y = labels[:, 1:].clamp_min(0)
                                probs_y = torch.softmax(s_logits_det[:, :-1, :], dim=-1).gather(
                                    -1, safe_y.unsqueeze(-1)
                                ).squeeze(-1)
                                tok_weights[:, 1:] = torch.where(valid_mask, probs_y, torch.zeros_like(probs_y))
                            del s_logits_det

                    eff_weight_scope = "both" if (cfg.use_seven_zone_weights and cfg.token_weight_mode == "dft") else cfg.weight_scope
                    if use_offline_topk:
                        if mb_obj not in ("fkl", "rkl", "skl", "srkl"):
                            raise ValueError(f"Offline top-K cache does not support objective={mb_obj!r}")
                        loss_out = compute_offline_topk_kd_loss(
                            stu_logits,
                            labels,
                            mb_dev["teacher_topk_indices"],
                            mb_dev["teacher_topk_logprobs"],
                            mb_dev.get("teacher_tail_logprob"),
                            objective=mb_obj,  # type: ignore[arg-type]
                            kd_ratio=mb_kd_ratio,
                            temperature=cfg.temperature,
                            skew_beta=cfg.skew_beta,
                            chunk_size=cfg.chunk_size,
                            ignore_index=cfg.ignore_index,
                            total_valid_tokens_in_step=total_step_tokens,
                            total_kd_tokens_in_step=total_step_kd_tokens,
                            loss_scale=float(world_size),
                            token_weights=tok_weights,
                            weight_scope=eff_weight_scope,
                            eos_kd_mode=cfg.eos_kd_mode,
                            eos_token_id=tokenizer.eos_token_id,
                        )
                    else:
                        loss_out = compute_chunked_kd_loss(
                            stu_logits,
                            labels,
                            teacher_logits=t_logits,
                            teacher_labels=t_labels,
                            objective=mb_obj,
                            kd_ratio=mb_kd_ratio,
                            temperature=cfg.temperature,
                            skew_beta=cfg.skew_beta,
                            chunk_size=cfg.chunk_size,
                            ignore_index=cfg.ignore_index,
                            total_valid_tokens_in_step=total_step_tokens,
                            total_kd_tokens_in_step=total_step_kd_tokens,
                            loss_scale=float(world_size),
                            token_weights=tok_weights,
                            weight_scope=eff_weight_scope,
                            vocab_policy=cfg.vocab_policy,
                            eos_kd_mode=cfg.eos_kd_mode,
                            eos_token_id=tokenizer.eos_token_id,
                            student_eos_token_id=tokenizer.eos_token_id,
                            teacher_eos_token_id=t_eos_id,
                        )
                        del t_logits
                    del stu_logits

                    loss_out.loss.backward()
                step_ce += float(loss_out.ce_sum.item())
                step_kd += float(loss_out.kd_sum.item())
                mb_rows = int(mb_dev["input_ids"].size(0))
                mb_vtok = int(loss_out.valid_tokens)
                if is_on_policy:
                    online_examples += mb_rows
                    online_valid_tokens += mb_vtok
                else:
                    offline_examples += mb_rows
                    offline_valid_tokens += mb_vtok
                ce_coeff_tok_sum += (1.0 - mb_kd_ratio) * mb_vtok
                if mb_obj == "skl":
                    skl_coeff_tok_sum += mb_kd_ratio * mb_vtok
                elif mb_obj == "srkl":
                    srkl_coeff_tok_sum += mb_kd_ratio * mb_vtok

            damp_metrics: Dict[str, float] = {}
            if cfg.use_intruder_damping:
                base_stu = student.module if hasattr(student, "module") else student
                damp_metrics = apply_intruder_threshold_grad_damping(
                    base_stu,
                    bulk_edges,
                    sharpness=cfg.intruder_sharpness,
                    min_scale=cfg.intruder_min_scale,
                    damping_mode=cfg.damping_mode,
                    rng=rollout_rng,
                )

            if global_step == 0 and "grad_coverage_frac" not in provenance_summary:
                base_stu = student.module if hasattr(student, "module") else student
                req_params = [p for p in base_stu.parameters() if p.requires_grad]
                nonzero_finite = sum(
                    1
                    for p in req_params
                    if p.grad is not None and torch.isfinite(p.grad).all().item() and float(p.grad.abs().sum().item()) > 0.0
                )
                grad_cov = nonzero_finite / float(max(len(req_params), 1))
                provenance_summary["grad_coverage_frac"] = grad_cov
                deltanet_keys = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
                has_deltanet_targets = bool(cfg.target_modules and any(k in cfg.target_modules for k in ("in_proj_qkv", "in_proj_z", "in_proj_a")))
                if has_deltanet_targets:
                    dn_params = [
                        p
                        for n, p in base_stu.named_parameters()
                        if p.requires_grad and any(f".{dk}." in n or n.endswith(f".{dk}") or dk in n for dk in deltanet_keys)
                    ]
                    if not dn_params:
                        raise RuntimeError("Expected Gated DeltaNet trainable parameters, found 0")
                    provenance_summary["gated_deltanet_matched_modules"] = len(dn_params)
                    dn_nz = sum(
                        1
                        for p in dn_params
                        if p.grad is not None and torch.isfinite(p.grad).all().item() and float(p.grad.abs().sum().item()) > 0.0
                    )
                    dn_cov = dn_nz / float(len(dn_params))
                    provenance_summary["gated_deltanet_grad_coverage_frac"] = dn_cov
                    if dn_cov <= 0.0:
                        raise RuntimeError(
                            "Qwen3.5 Gated DeltaNet gradient coverage is 0.0 at step 0; target_modules failed to receive gradients."
                        )

            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            if need_4b_full_80g_offload:
                _prev_foreach = [pg.get("foreach") for pg in optimizer.param_groups]
                try:
                    for pg in optimizer.param_groups:
                        pg["foreach"] = False
                    optimizer.step()
                finally:
                    for pg, prev_f in zip(optimizer.param_groups, _prev_foreach):
                        pg["foreach"] = prev_f
            else:
                optimizer.step()
            scheduler.step()
            global_step += 1
            effective_supervised_tokens += int(total_step_tokens.item())
            micro_buffer.clear()

            if is_dist:
                totals = torch.tensor(
                    [
                        step_ce,
                        step_kd,
                        float(online_examples),
                        float(offline_examples),
                        float(online_valid_tokens),
                        float(offline_valid_tokens),
                        ce_coeff_tok_sum,
                        skl_coeff_tok_sum,
                        srkl_coeff_tok_sum,
                    ],
                    dtype=torch.float64,
                    device=device,
                )
                dist.all_reduce(totals, op=dist.ReduceOp.SUM)
                step_ce, step_kd = float(totals[0].item()), float(totals[1].item())
                online_examples = int(totals[2].item())
                offline_examples = int(totals[3].item())
                online_valid_tokens = int(totals[4].item())
                offline_valid_tokens = int(totals[5].item())
                ce_coeff_tok_sum = float(totals[6].item())
                skl_coeff_tok_sum = float(totals[7].item())
                srkl_coeff_tok_sum = float(totals[8].item())

            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            train_compute_dt = max(time.perf_counter() - train_compute_t0, 1e-6)
            step_dt = max(time.perf_counter() - step_t0, 1e-6)

            if is_main:
                tok_f = max(float(total_step_tokens.item()), 1.0)
                kd_tok_f = (
                    max(float(total_step_kd_tokens.item()), 1.0)
                    if (cfg.eos_kd_mode == "masked" and total_step_kd_tokens is not None)
                    else tok_f
                )
                tot_mode_tok = max(float(online_valid_tokens + offline_valid_tokens), 1.0)
                rec: Dict[str, Any] = {
                    "run_id": cfg.run_id,
                    "step": global_step,
                    "lr": scheduler.get_last_lr()[0],
                    "train/ce": step_ce / tok_f,
                    "train/kd": step_kd / kd_tok_f,
                    "train/valid_tokens": float(total_step_tokens.item()),
                    "train/kd_tokens": kd_tok_f,
                    "train/effective_supervised_tokens": effective_supervised_tokens,
                    "train/online_examples": online_examples,
                    "train/offline_examples": offline_examples,
                    "train/online_valid_tokens": online_valid_tokens,
                    "train/offline_valid_tokens": offline_valid_tokens,
                    "train/realized_online_token_ratio": online_valid_tokens / tot_mode_tok,
                    "train/realized_ce_coefficient": ce_coeff_tok_sum / tot_mode_tok,
                    "train/realized_skl_coefficient": skl_coeff_tok_sum / tot_mode_tok,
                    "train/realized_srkl_coefficient": srkl_coeff_tok_sum / tot_mode_tok,
                    "perf/step_sec": step_dt,
                    "perf/rollout_sec": rollout_dt,
                    "perf/train_compute_sec": train_compute_dt,
                    "perf/tok_per_sec": tok_f / step_dt,
                }
                if step_rollout_stats:
                    n_rs = float(len(step_rollout_stats))
                    r_summary = {
                        "rollout_step": global_step,
                        "rollout_mean_len": sum(s["rollout_mean_len"] for s in step_rollout_stats) / n_rs,
                        "rollout_natural_eos_rate": sum(s["rollout_natural_eos_rate"] for s in step_rollout_stats) / n_rs,
                        "rollout_trunc_rate": sum(s["rollout_trunc_rate"] for s in step_rollout_stats) / n_rs,
                    }
                    rec.update({f"rollout/{k}": v for k, v in r_summary.items() if k != "rollout_step"})
                    with open(rollout_log_path, "a", encoding="utf-8") as rf:
                        rf.write(json.dumps({"run_id": cfg.run_id, **r_summary}) + "\n")
                if torch.cuda.is_available():
                    rec["perf/max_mem_alloc_gb"] = torch.cuda.max_memory_allocated(device) / (1024.0**3)
                    rec["perf/max_mem_reserved_gb"] = torch.cuda.max_memory_reserved(device) / (1024.0**3)
                rec.update(damp_metrics)

                if probe_batches and (global_step % cfg.eval_probe_every == 0 or global_step == total_steps):
                    if small_vram_card and teacher_probe_only and teacher is not None:
                        teacher.to(device)
                    base_stu = student.module if hasattr(student, "module") else student
                    probe_res = evaluate_heldout_probe(
                        base_stu,
                        teacher,
                        probe_batches,
                        objective=cfg.objective,
                        temperature=cfg.temperature,
                        skew_beta=cfg.skew_beta,
                        chunk_size=cfg.chunk_size,
                        ignore_index=cfg.ignore_index,
                        vocab_policy=cfg.vocab_policy,
                        base_snapshot=base_snapshot,
                        orig_probe_topk=orig_probe_topk,
                        student_eos_token_id=tokenizer.eos_token_id,
                        teacher_eos_token_id=t_eos_id,
                        use_bf16=use_amp_bf16,
                    )
                    if small_vram_card and teacher_probe_only and teacher is not None:
                        teacher.to("cpu")
                        torch.cuda.empty_cache()
                    rec.update(probe_res)
                    with open(probe_log_path, "a", encoding="utf-8") as pf:
                        pf.write(json.dumps({"run_id": cfg.run_id, "step": global_step, **probe_res}) + "\n")
                with open(metrics_log_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")

            if is_main and save_interval > 0 and (global_step % save_interval == 0) and global_step < total_steps:
                is_epoch_end = batch_idx == n_batches - 1
                next_epoch = epoch + 1 if is_epoch_end else epoch
                next_batch_idx = 0 if is_epoch_end else (batch_idx + 1)
                next_epoch_samples = 0 if is_epoch_end else epoch_samples_consumed
                base_stu = student.module if hasattr(student, "module") else student
                ckpt_payload: Dict[str, Any] = {
                    "run_id": cfg.run_id,
                    "spec_hash": cfg.spec_hash,
                    "global_step": global_step,
                    "total_steps": int(total_steps),
                    "start_epoch": next_epoch,
                    "resume_batch_idx": next_batch_idx,
                    "epoch_samples_consumed": next_epoch_samples,
                    "samples_consumed": total_samples_consumed,
                    "total_samples_consumed": total_samples_consumed,
                    "world_size": world_size,
                    "dataset_sha256": dataset_sha256,
                    "probe_sha256": probe_sha256,
                    "training_hash": training_hash,
                    "effective_batch": cfg.per_device_batch_size * cfg.grad_accum_steps,
                    "saved_micro_batch_size": cfg.per_device_batch_size,
                    "saved_grad_accum_steps": cfg.grad_accum_steps,
                    "effective_supervised_tokens": effective_supervised_tokens,
                    "epoch_loader_gen_state": epoch_loader_gen_state,
                    "loader_gen_state": loader_gen.get_state(),
                    "data_gen_state": data_gen.get_state(),
                    "rollout_rng_state": rollout_rng.getstate(),
                    "python_rng_state": random.getstate(),
                    "torch_cpu_rng_state": torch.get_rng_state(),
                    "torch_cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "trainable_state_dict": {
                        k: v.detach().cpu().clone() for k, v in base_stu.named_parameters() if v.requires_grad
                    },
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "host_provenance_history": host_provenance_history,
                    "probe_trace_jsonl_text": probe_log_path.read_text(encoding="utf-8") if probe_log_path.is_file() else "",
                    "train_metrics_jsonl_text": metrics_log_path.read_text(encoding="utf-8") if metrics_log_path.is_file() else "",
                    "rollout_trace_jsonl_text": rollout_log_path.read_text(encoding="utf-8") if rollout_log_path.is_file() else "",
                }
                ckpt_file = _atomic_torch_save(ckpt_payload, out_dir / "resume_state.pt")
                if on_checkpoint_saved is not None:
                    on_checkpoint_saved(ckpt_file, global_step)

            if is_dist and probe_batches and (global_step % cfg.eval_probe_every == 0 or global_step == total_steps):
                dist.barrier()

    if global_step != total_steps:
        raise RuntimeError(
            f"Training ended at global_step={global_step} != target_steps={total_steps}; refusing to emit TRAIN_DONE.json."
        )

    saved_weights_sha256: Optional[str] = None
    if is_main:
        saved_w_path = save_trainable_bundle(student, out_dir, cfg)
        saved_weights_sha256 = compute_model_dir_weights_sha256(saved_w_path)
        if (out_dir / "adapter_meta.json").is_file():
            m_upd = json.loads((out_dir / "adapter_meta.json").read_text(encoding="utf-8"))
            m_upd["training_hash"] = training_hash
            m_upd["dataset_sha256"] = dataset_sha256
            m_upd["weights_sha256"] = saved_weights_sha256
            tmp_am = Path(f"{out_dir / 'adapter_meta.json'}.tmp")
            tmp_am.write_text(json.dumps(m_upd, indent=2), encoding="utf-8")
            os.replace(str(tmp_am), str(out_dir / "adapter_meta.json"))
        manifest_path = out_dir / "train_manifest.json"
        if manifest_path.is_file():
            man_upd = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            man_upd = dict(provenance_summary)
        man_upd["weights_sha256"] = saved_weights_sha256
        man_upd["completed_steps"] = global_step
        man_upd["effective_supervised_tokens"] = effective_supervised_tokens
        man_upd["samples_consumed"] = total_samples_consumed
        tmp_man = Path(f"{manifest_path}.tmp")
        tmp_man.write_text(json.dumps(man_upd, indent=2), encoding="utf-8")
        os.replace(str(tmp_man), str(manifest_path))

    if is_main and cfg.export_dir:
        base_stu = student.module if hasattr(student, "module") else student
        lambdas = [float(x.strip()) for x in cfg.wise_ft_lambdas.split(",") if x.strip()]
        clean_base = AutoModelForCausalLM.from_pretrained(cfg.student_model, torch_dtype=torch.float32)
        _inproc_prov_doc = {
            "run_id": cfg.run_id,
            "spec_hash": cfg.spec_hash or "",
            "source_weights_sha256": saved_weights_sha256 or "",
            "training_hash": training_hash,
            "bundle_dir_name": out_dir.name,
        }
        if cfg.parameterization in ("lora", "rslora", "fixed_alpha", "dora"):
            deltas, extra_tuned = extract_lora_deltas_fp32(base_stu, base_state_dict=clean_base.state_dict())
            for lam in lambdas:
                target = Path(cfg.export_dir) if len(lambdas) == 1 else Path(f"{cfg.export_dir}_lam{lam:g}")
                export_wise_ft_model(
                    clean_base,
                    target,
                    delta_state_dict=deltas,
                    extra_tuned_state_dict=extra_tuned or None,
                    lam=lam,
                    out_dtype=export_dtype,
                    tokenizer=tokenizer,
                )
                _ip_tmp = target / f".neo_export_provenance.json.{os.getpid()}.tmp"
                _ip_tmp.write_text(json.dumps({**_inproc_prov_doc, "wise_ft_lambda": lam}, indent=2), encoding="utf-8")
                os.replace(str(_ip_tmp), str(target / ".neo_export_provenance.json"))
        else:
            tuned_sd = {k: v.detach().cpu() for k, v in base_stu.state_dict().items()}
            for lam in lambdas:
                target = Path(cfg.export_dir) if len(lambdas) == 1 else Path(f"{cfg.export_dir}_lam{lam:g}")
                export_wise_ft_model(
                    clean_base,
                    target,
                    tuned_state_dict=tuned_sd,
                    lam=lam,
                    out_dtype=export_dtype,
                    tokenizer=tokenizer,
                )
                _ip_tmp = target / f".neo_export_provenance.json.{os.getpid()}.tmp"
                _ip_tmp.write_text(json.dumps({**_inproc_prov_doc, "wise_ft_lambda": lam}, indent=2), encoding="utf-8")
                os.replace(str(_ip_tmp), str(target / ".neo_export_provenance.json"))

    final_probe_trace_sha256: Optional[str] = None
    if is_main and probe_log_path.is_file():
        final_probe_trace_sha256 = _file_sha256(probe_log_path)

    final_provenance = dict(provenance_summary)
    final_provenance["completed_steps"] = global_step
    final_provenance["effective_supervised_tokens"] = effective_supervised_tokens
    final_provenance["samples_consumed"] = total_samples_consumed
    if saved_weights_sha256 is not None:
        final_provenance["weights_sha256"] = saved_weights_sha256
    if probe_sha256 is not None:
        final_provenance["probe_sha256"] = probe_sha256
    if final_probe_trace_sha256 is not None:
        final_provenance["probe_trace_sha256"] = final_probe_trace_sha256

    if is_main:
        manifest_final_p = out_dir / "train_manifest.json"
        tmp_mf = Path(f"{manifest_final_p}.tmp")
        tmp_mf.write_text(json.dumps(final_provenance, indent=2), encoding="utf-8")
        os.replace(str(tmp_mf), str(manifest_final_p))

        train_gpu_prov_p = out_dir / "training_gpu_provenance.json"
        tmp_tgp = Path(f"{train_gpu_prov_p}.tmp")
        tmp_tgp.write_text(
            json.dumps(
                {
                    "run_id": cfg.run_id,
                    "assigned_physical_gpu": assigned_train_gpu,
                    "cuda_runtime_device": cuda_runtime_gpu,
                    "gpu_devices": train_gpu_devices,
                    "gpus": smi_gpus,
                    "host_provenance_history": host_provenance_history,
                    "software_stack": train_software_stack,
                    "cuda_visible_devices": _gpu_pkg["cuda_visible_devices"],
                    "dataset_sha256": dataset_sha256,
                    "probe_sha256": probe_sha256,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(str(tmp_tgp), str(train_gpu_prov_p))

        am_final_p = out_dir / "adapter_meta.json"
        if am_final_p.is_file():
            try:
                am_doc = json.loads(am_final_p.read_text(encoding="utf-8"))
                if isinstance(am_doc, dict):
                    if probe_sha256 is not None:
                        am_doc["probe_sha256"] = probe_sha256
                    if final_probe_trace_sha256 is not None:
                        am_doc["probe_trace_sha256"] = final_probe_trace_sha256
                    tmp_am = Path(f"{am_final_p}.tmp")
                    tmp_am.write_text(json.dumps(am_doc, indent=2), encoding="utf-8")
                    os.replace(str(tmp_am), str(am_final_p))
            except Exception:
                pass

        train_done_payload = {
            "run_id": cfg.run_id,
            "status": "train_completed",
            "target_steps": total_steps,
            "completed_steps": global_step,
            "steps": global_step,
            "effective_supervised_tokens": effective_supervised_tokens,
            "weights_sha256": saved_weights_sha256,
            "training_hash": training_hash,
            "dataset_sha256": dataset_sha256,
            "probe_sha256": probe_sha256,
            "probe_trace_sha256": final_probe_trace_sha256,
            "integrity": asdict(integrity),
            "provenance": final_provenance,
        }
        td_path = out_dir / "TRAIN_DONE.json"
        tmp_td = Path(f"{td_path}.tmp")
        tmp_td.write_text(json.dumps(train_done_payload, indent=2), encoding="utf-8")
        os.replace(str(tmp_td), str(td_path))

    return {
        "steps": global_step,
        "target_steps": total_steps,
        "completed_steps": global_step,
        "effective_supervised_tokens": effective_supervised_tokens,
        "samples_consumed": total_samples_consumed,
        "integrity": asdict(integrity),
        "provenance": final_provenance,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Modern LLM-Neo Distillation Trainer")
    p.add_argument("--student_model", required=True)
    p.add_argument("--dataset_jsonl", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_id", default="run_001")
    p.add_argument("--teacher_model", default=None)
    p.add_argument("--probe_jsonl", default=None)
    p.add_argument("--export_dir", default=None)
    p.add_argument("--wise_ft_lambdas", default="1.0")
    p.add_argument("--parameterization", default="lora", choices=["lora", "rslora", "fixed_alpha", "dora", "same_module_dense", "full"])
    p.add_argument("--scaling_rule", default=None, choices=["alpha_2r", "rslora", "fixed_alpha"])
    p.add_argument("--lora_rank", type=int, default=64)
    p.add_argument("--ref_rank", type=int, default=64)
    p.add_argument("--ref_scaling", type=float, default=2.0)
    p.add_argument("--amplitude_match_power", type=float, default=None, choices=[0.0, 0.5, 1.0])
    p.add_argument("--ref_lr", type=float, default=None)
    p.add_argument("--loraplus_lr_ratio", type=float, default=None)
    p.add_argument("--init_lora_weights", default=None)
    p.add_argument("--target_modules", default=None, help="Comma-separated target linear module names")
    p.add_argument("--objective", default="skl", choices=["ce", "fkl", "rkl", "skl", "srkl", "jsd"])
    p.add_argument("--on_policy_objective", default="srkl", choices=["ce", "fkl", "rkl", "skl", "srkl", "jsd"])
    p.add_argument("--on_policy_loss_type", default=None, choices=["ce", "fkl", "rkl", "skl", "srkl", "jsd"])
    p.add_argument("--offline_mixed_loss_control", action="store_true")
    p.add_argument("--kd_ratio", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--skew_beta", type=float, default=0.1)
    p.add_argument("--eos_kd_mode", default="standard", choices=["standard", "ce_only", "masked"])
    p.add_argument("--teacher_chat_prefix_align", action="store_true")
    p.add_argument("--teacher_tokenizer_name_or_path", default=None)
    p.add_argument("--on_policy_prob", type=float, default=0.0)
    p.add_argument("--on_policy_max_new_tokens", type=int, default=512)
    p.add_argument("--on_policy_ce_ratio", type=float, default=0.0)
    p.add_argument("--use_seven_zone_weights", action="store_true")
    p.add_argument("--seven_zone_format_weight", type=float, default=0.5)
    p.add_argument("--token_weight_mode", default="seven_zone", choices=["seven_zone", "dft", "random_permute"])
    p.add_argument("--weight_scope", default="kd_only", choices=["kd_only", "both"])
    p.add_argument("--use_intruder_damping", action="store_true")
    p.add_argument("--damping_mode", default="intruder", choices=["intruder", "global_norm", "random_layer"])
    p.add_argument("--intruder_sharpness", type=float, default=4.0)
    p.add_argument("--intruder_min_scale", type=float, default=0.1)
    p.add_argument("--vocab_policy", default="strict", choices=["strict", "truncate_shared"])
    p.add_argument("--chunk_size", type=int, default=64)
    p.add_argument("--cutoff_len", type=int, default=2048)
    p.add_argument("--truncation_policy", default="drop", choices=["drop", "preserve_eos", "warn_only"])
    p.add_argument("--per_device_batch_size", type=int, default=1)
    p.add_argument("--grad_accum_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--num_epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_probe_every", type=int, default=50)
    p.add_argument("--save_every_steps", type=int, default=None, help="Rolling checkpoint interval (default ~25% of total_steps)")
    p.add_argument("--resume_from_checkpoint", default=None, help="Path to resume_state.pt or 'auto'")
    p.add_argument("--attn_implementation", default="sdpa")
    p.add_argument("--no_bf16", action="store_true")
    p.add_argument("--no_fp32_master_weights", action="store_true")
    p.add_argument("--no_gradient_checkpointing", action="store_true")
    p.add_argument("--require_probe", action="store_true")
    p.add_argument("--dataset_tag", default="qwen3_8b_10k")
    p.add_argument("--probe_tag", default="default")
    p.add_argument("--disallow_oom_mb_backoff", action="store_true")
    p.add_argument("--no_remap_teacher_eos", action="store_true")
    p.add_argument("--spec_hash", default="")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    cfg = TrainKDConfig(
        student_model=args.student_model,
        dataset_jsonl=args.dataset_jsonl,
        output_dir=args.output_dir,
        run_id=args.run_id,
        teacher_model=args.teacher_model,
        probe_jsonl=args.probe_jsonl,
        export_dir=args.export_dir,
        wise_ft_lambdas=args.wise_ft_lambdas,
        parameterization=args.parameterization,
        scaling_rule=args.scaling_rule,
        lora_rank=args.lora_rank,
        ref_rank=args.ref_rank,
        ref_scaling=args.ref_scaling,
        amplitude_match_power=args.amplitude_match_power,
        ref_lr=args.ref_lr,
        loraplus_lr_ratio=args.loraplus_lr_ratio,
        init_lora_weights=args.init_lora_weights,
        target_modules=[x.strip() for x in args.target_modules.split(",") if x.strip()] if args.target_modules else None,
        objective=args.objective,
        on_policy_objective=args.on_policy_objective,
        on_policy_loss_type=args.on_policy_loss_type,
        offline_mixed_loss_control=args.offline_mixed_loss_control,
        kd_ratio=args.kd_ratio,
        temperature=args.temperature,
        skew_beta=args.skew_beta,
        eos_kd_mode=args.eos_kd_mode,
        teacher_chat_prefix_align=args.teacher_chat_prefix_align,
        teacher_tokenizer_name_or_path=args.teacher_tokenizer_name_or_path,
        on_policy_prob=args.on_policy_prob,
        on_policy_max_new_tokens=args.on_policy_max_new_tokens,
        on_policy_ce_ratio=args.on_policy_ce_ratio,
        use_seven_zone_weights=args.use_seven_zone_weights,
        seven_zone_format_weight=args.seven_zone_format_weight,
        token_weight_mode=args.token_weight_mode,
        weight_scope=args.weight_scope,
        use_intruder_damping=args.use_intruder_damping,
        damping_mode=args.damping_mode,
        intruder_sharpness=args.intruder_sharpness,
        intruder_min_scale=args.intruder_min_scale,
        vocab_policy=args.vocab_policy,
        chunk_size=args.chunk_size,
        cutoff_len=args.cutoff_len,
        truncation_policy=args.truncation_policy,
        per_device_batch_size=args.per_device_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_epochs=args.num_epochs,
        max_steps=args.max_steps,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        eval_probe_every=args.eval_probe_every,
        save_every_steps=args.save_every_steps,
        resume_from_checkpoint=args.resume_from_checkpoint,
        attn_implementation=args.attn_implementation,
        bf16=not args.no_bf16,
        fp32_master_weights=not args.no_fp32_master_weights,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        require_probe=args.require_probe,
        dataset_tag=args.dataset_tag,
        probe_tag=args.probe_tag,
        disallow_oom_mb_backoff=args.disallow_oom_mb_backoff,
        remap_teacher_eos=not args.no_remap_teacher_eos,
        spec_hash=args.spec_hash,
    )
    run_training(cfg)
