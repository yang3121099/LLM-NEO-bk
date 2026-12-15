"""Chunked full-vocabulary distillation losses with exact CausalLM alignment, PA-KD EOS decoupling, and GKD rollout."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

DistillationObjective = Literal["ce", "fkl", "rkl", "skl", "srkl", "jsd"]
WeightScope = Literal["both", "kd_only"]
VocabPolicy = Literal["strict", "truncate_shared"]
EosKdMode = Literal["standard", "ce_only", "masked"]


@dataclass
class DistillationLossOutput:
    """Structured output for distillation loss computation."""

    loss: torch.Tensor
    ce_loss: torch.Tensor
    kd_loss: torch.Tensor
    valid_tokens: int
    ce_sum: torch.Tensor
    kd_sum: torch.Tensor
    kd_tokens: int = 0


def prepare_teacher_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Whitelist clean forward keys for teacher/student models, stripping labels and cache tensors."""
    allowed = {"input_ids", "attention_mask", "position_ids", "inputs_embeds", "past_key_values"}
    return {k: v for k, v in inputs.items() if k in allowed}


def _zero_loss_like(tensor: torch.Tensor) -> torch.Tensor:
    """Return a scalar differentiable zero tensor attached to `tensor` to keep DDP autograd intact."""
    return tensor.sum() * 0.0


def _safe_p_log_ratio(probs: torch.Tensor, log_a: torch.Tensor, log_b: torch.Tensor) -> torch.Tensor:
    """Compute sum_v p_v * (log_a_v - log_b_v) safely without 0 * inf -> NaN."""
    diff = torch.where(probs > 0.0, probs * (log_a - log_b), torch.zeros_like(probs))
    return diff.sum(dim=-1)


def _compute_token_divergence(
    log_q: torch.Tensor,
    log_p: torch.Tensor,
    objective: DistillationObjective,
    skew_beta: float,
) -> torch.Tensor:
    """Compute per-token divergence in fp32 without detaching student probabilities."""
    if objective == "fkl":
        p = log_p.exp()
        return _safe_p_log_ratio(p, log_p, log_q)

    if objective == "rkl":
        q = log_q.exp()
        return _safe_p_log_ratio(q, log_q, log_p)

    if objective == "skl":
        if skew_beta <= 0.0:
            p = log_p.exp()
            return _safe_p_log_ratio(p, log_p, log_q)
        if skew_beta >= 1.0:
            return (log_q * 0.0).sum(dim=-1)
        log_mix = torch.logaddexp(
            math.log(skew_beta) + log_p,
            math.log1p(-skew_beta) + log_q,
        )
        p = log_p.exp()
        return _safe_p_log_ratio(p, log_p, log_mix)

    if objective == "srkl":
        if skew_beta <= 0.0:
            q = log_q.exp()
            return _safe_p_log_ratio(q, log_q, log_p)
        if skew_beta >= 1.0:
            return (log_q * 0.0).sum(dim=-1)
        log_mix = torch.logaddexp(
            math.log1p(-skew_beta) + log_p,
            math.log(skew_beta) + log_q,
        )
        q = log_q.exp()
        return _safe_p_log_ratio(q, log_q, log_mix)

    if objective == "jsd":
        if skew_beta <= 0.0 or skew_beta >= 1.0:
            return (log_q * 0.0).sum(dim=-1)
        log_mix = torch.logaddexp(
            math.log(skew_beta) + log_p,
            math.log1p(-skew_beta) + log_q,
        )
        p = log_p.exp()
        q = log_q.exp()
        kl_t = _safe_p_log_ratio(p, log_p, log_mix)
        kl_s = _safe_p_log_ratio(q, log_q, log_mix)
        return skew_beta * kl_t + (1.0 - skew_beta) * kl_s

    raise ValueError(f"Unsupported distillation objective: {objective}")


def _align_vocab(
    s_chunk: torch.Tensor,
    t_chunk: torch.Tensor,
    vocab_policy: VocabPolicy,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if s_chunk.size(-1) == t_chunk.size(-1):
        return s_chunk, t_chunk
    if vocab_policy == "strict":
        raise ValueError(
            f"Vocab size mismatch: student={s_chunk.size(-1)} vs teacher={t_chunk.size(-1)}. "
            "Use SeqKD or explicitly pass vocab_policy='truncate_shared' for shared-prefix tokenizers."
        )
    v_min = min(s_chunk.size(-1), t_chunk.size(-1))
    return s_chunk[..., :v_min], t_chunk[..., :v_min]


def remap_teacher_eos_logits(
    teacher_logits: torch.Tensor,
    student_eos_token_id: Optional[int],
    teacher_eos_token_id: Optional[int],
) -> torch.Tensor:
    """
    Merge teacher EOS probability mass (`teacher_eos_token_id`, e.g. `<|im_end|>`) into
    `student_eos_token_id` (e.g. `<|endoftext|>`) via numerically exact `logaddexp`, preventing
    teacher/student EOS token symbol conflicts in `PA-KD` alignment.
    """
    if (
        student_eos_token_id is None
        or teacher_eos_token_id is None
        or int(student_eos_token_id) == int(teacher_eos_token_id)
    ):
        return teacher_logits
    s_id = int(student_eos_token_id)
    t_id = int(teacher_eos_token_id)
    vocab_n = teacher_logits.size(-1)
    if s_id < 0 or s_id >= vocab_n or t_id < 0 or t_id >= vocab_n:
        return teacher_logits
    out = teacher_logits.clone()
    out[..., s_id] = torch.logaddexp(out[..., s_id].float(), out[..., t_id].float()).to(out.dtype)
    # Use -1e4 instead of finfo.min / -inf so pure RKL/SRKL (q * (log_q - log_p)) stays finite
    out[..., t_id] = -1.0e4
    return out


def _terminal_eos_mask(
    labels: torch.Tensor,
    label_mask: torch.Tensor,
    eos_token_id: int,
) -> torch.Tensor:
    """Identify ONLY the terminal supervised token per row when it equals `eos_token_id`."""
    pos_grid = torch.arange(label_mask.size(1), device=label_mask.device).unsqueeze(0).expand_as(label_mask)
    masked_pos = torch.where(label_mask, pos_grid, torch.full_like(pos_grid, -1))
    last_pos = masked_pos.max(dim=1, keepdim=True).values
    is_last_valid = label_mask & (pos_grid == last_pos) & (last_pos >= 0)
    return is_last_valid & labels.eq(int(eos_token_id))


def compute_chunked_kd_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: Optional[torch.Tensor] = None,
    *,
    objective: DistillationObjective = "fkl",
    kd_ratio: float = 0.5,
    temperature: float = 1.0,
    skew_beta: float = 0.1,
    chunk_size: int = 128,
    ignore_index: int = -100,
    total_valid_tokens_in_step: Optional[float | torch.Tensor] = None,
    total_kd_tokens_in_step: Optional[float | torch.Tensor] = None,
    loss_scale: float = 1.0,
    shift_inputs: bool = True,
    token_weights: Optional[torch.Tensor] = None,
    weight_scope: WeightScope = "kd_only",
    always_compute_ce_for_log: bool = True,
    vocab_policy: VocabPolicy = "strict",
    eos_kd_mode: EosKdMode = "standard",
    eos_token_id: Optional[int] = None,
    eos_mask: Optional[torch.Tensor] = None,
    teacher_labels: Optional[torch.Tensor] = None,
    student_eos_token_id: Optional[int] = None,
    teacher_eos_token_id: Optional[int] = None,
) -> DistillationLossOutput:
    """
    Compute exact full-vocabulary CausalLM CE + KD loss in token chunks.

    PA-KD extensions:
      - `teacher_labels`: when teacher uses chat-template prefix while student uses bare prompt,
        aligns `teacher_logits` via `teacher_labels` against `student_logits` via `labels`.
      - `eos_kd_mode`:
          * `'standard'`: EOS token receives both CE and KD.
          * `'ce_only'`: EOS token receives hard-label CE only (zero soft KD at EOS); KD denominator unchanged.
          * `'masked'`: EOS token receives hard-label CE only AND is excluded from KD denominator.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= kd_ratio <= 1.0):
        raise ValueError(f"kd_ratio must be in [0, 1], got {kd_ratio}")
    if not (0.0 <= skew_beta <= 1.0):
        raise ValueError(f"skew_beta must be in [0, 1], got {skew_beta}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if eos_kd_mode not in ("standard", "ce_only", "masked"):
        raise ValueError(f"Unsupported eos_kd_mode: {eos_kd_mode!r}")
    if eos_kd_mode != "standard" and eos_token_id is None and eos_mask is None:
        raise ValueError("eos_token_id or eos_mask must be provided when eos_kd_mode != 'standard'.")
    if eos_kd_mode != "standard" and kd_ratio >= 1.0:
        raise ValueError(
            f"kd_ratio={kd_ratio} with eos_kd_mode={eos_kd_mode!r} would zero both CE and KD gradients on EOS."
        )
    if objective != "ce" and kd_ratio > 0.0 and teacher_logits is None:
        raise ValueError(f"teacher_logits is required when objective={objective!r} and kd_ratio > 0.")

    if shift_inputs:
        if student_logits.size(1) < 2 or labels.size(1) < 2:
            zero = _zero_loss_like(student_logits)
            return DistillationLossOutput(zero, zero, zero, 0, zero, zero, 0)
        if student_logits.shape[:2] != labels.shape:
            raise ValueError(f"Shape mismatch between logits {student_logits.shape[:2]} and labels {labels.shape}.")
        valid_shifted = labels[:, 1:].ne(ignore_index)
        logit_mask = torch.zeros_like(labels, dtype=torch.bool)
        logit_mask[:, :-1] = valid_shifted
        label_mask = torch.zeros_like(labels, dtype=torch.bool)
        label_mask[:, 1:] = valid_shifted

        if teacher_logits is not None:
            if teacher_labels is not None:
                if teacher_logits.shape[:2] != teacher_labels.shape:
                    raise ValueError(
                        f"teacher_logits shape {teacher_logits.shape[:2]} != teacher_labels {teacher_labels.shape}."
                    )
                t_valid_shifted = teacher_labels[:, 1:].ne(ignore_index)
                t_logit_mask = torch.zeros_like(teacher_labels, dtype=torch.bool)
                t_logit_mask[:, :-1] = t_valid_shifted
            else:
                if teacher_logits.shape[:2] != student_logits.shape[:2]:
                    raise ValueError(
                        f"Teacher logits shape {teacher_logits.shape[:2]} must match student {student_logits.shape[:2]}."
                    )
                t_logit_mask = logit_mask
        else:
            t_logit_mask = None
    else:
        if student_logits.shape[:2] != labels.shape:
            raise ValueError(f"Shape mismatch between logits {student_logits.shape[:2]} and labels {labels.shape}.")
        valid_shifted = labels.ne(ignore_index)
        logit_mask = valid_shifted
        label_mask = valid_shifted
        if teacher_logits is not None:
            if teacher_labels is not None:
                if teacher_logits.shape[:2] != teacher_labels.shape:
                    raise ValueError("teacher_logits shape != teacher_labels shape.")
                t_logit_mask = teacher_labels.ne(ignore_index)
            else:
                if teacher_logits.shape[:2] != student_logits.shape[:2]:
                    raise ValueError(
                        f"Teacher logits shape {teacher_logits.shape[:2]} must match student {student_logits.shape[:2]}."
                    )
                t_logit_mask = logit_mask
        else:
            t_logit_mask = None

    if token_weights is not None and token_weights.shape != labels.shape:
        raise ValueError(f"token_weights shape {token_weights.shape} must match labels shape {labels.shape}.")
    if eos_mask is not None and eos_mask.shape != labels.shape:
        raise ValueError(f"eos_mask shape {eos_mask.shape} must match labels shape {labels.shape}.")

    flat_logit_mask = logit_mask.reshape(-1)
    flat_label_mask = label_mask.reshape(-1)
    valid_tokens = int(flat_label_mask.sum().item())

    if valid_tokens == 0:
        zero = _zero_loss_like(student_logits)
        return DistillationLossOutput(zero, zero, zero, 0, zero, zero, 0)

    v_s = student_logits.size(-1)
    if t_logit_mask is not None:
        if not torch.equal(logit_mask.sum(dim=1), t_logit_mask.sum(dim=1)):
            raise ValueError(
                f"Per-example KD alignment mismatch: student={logit_mask.sum(dim=1).tolist()} vs "
                f"teacher={t_logit_mask.sum(dim=1).tolist()}"
            )
    s_flat = student_logits.reshape(-1, v_s)
    logit_coords = torch.nonzero(flat_logit_mask, as_tuple=False).squeeze(-1)
    y_valid = labels.reshape(-1)[flat_label_mask]
    if teacher_logits is not None and t_logit_mask is not None:
        t_flat: Optional[torch.Tensor] = teacher_logits.reshape(-1, teacher_logits.size(-1)).detach()
        t_coords: Optional[torch.Tensor] = torch.nonzero(t_logit_mask.reshape(-1), as_tuple=False).squeeze(-1)
        if int(t_coords.numel()) != valid_tokens:
            raise ValueError(
                f"Teacher-student response length mismatch: student={valid_tokens} vs teacher={int(t_coords.numel())}."
            )
    else:
        t_flat = None
        t_coords = None

    w_valid = token_weights.reshape(-1)[flat_label_mask].detach().float() if token_weights is not None else None
    if eos_kd_mode != "standard":
        if eos_mask is not None:
            eos_valid = eos_mask.reshape(-1)[flat_label_mask].bool()
        else:
            eos_term = _terminal_eos_mask(labels, label_mask, int(eos_token_id))  # type: ignore[arg-type]
            eos_valid = eos_term.reshape(-1)[flat_label_mask].bool()
        eos_count = int(eos_valid.sum().item())
        kd_tokens = valid_tokens - eos_count
    else:
        eos_valid = None
        kd_tokens = valid_tokens

    if t_flat is not None and vocab_policy == "strict" and v_s != t_flat.size(-1):
        raise ValueError(
            f"Vocab size mismatch: student={v_s} vs teacher={t_flat.size(-1)}. "
            "Use SeqKD or explicitly pass vocab_policy='truncate_shared' for shared-prefix tokenizers."
        )

    ce_weight = 1.0 - kd_ratio if objective != "ce" else 1.0
    kd_weight = kd_ratio if objective != "ce" else 0.0

    ce_sum = student_logits.new_zeros((), dtype=torch.float32)
    ce_log_sum = student_logits.new_zeros((), dtype=torch.float32)
    kd_sum = student_logits.new_zeros((), dtype=torch.float32)
    t_sq = float(temperature * temperature)
    inv_t = 1.0 / float(temperature)

    for start in range(0, valid_tokens, chunk_size):
        end = min(start + chunk_size, valid_tokens)
        s_chunk = s_flat[logit_coords[start:end]].float()
        y_chunk = y_valid[start:end]
        w_chunk = w_valid[start:end] if w_valid is not None else None

        if ce_weight > 0.0:
            ce_tok = F.cross_entropy(s_chunk, y_chunk, reduction="none")
            ce_log_sum = ce_log_sum + ce_tok.detach().sum()
            if w_chunk is not None and weight_scope == "both":
                ce_tok = ce_tok * w_chunk
            ce_sum = ce_sum + ce_tok.sum()
        elif always_compute_ce_for_log:
            with torch.no_grad():
                ce_log_sum = ce_log_sum + F.cross_entropy(s_chunk, y_chunk, reduction="sum")

        if kd_weight > 0.0 and t_flat is not None and t_coords is not None:
            t_idx = t_coords[start:end].to(t_flat.device)
            t_raw = t_flat[t_idx].to(device=s_chunk.device, dtype=torch.float32)
            t_chunk = remap_teacher_eos_logits(
                t_raw,
                student_eos_token_id=student_eos_token_id,
                teacher_eos_token_id=teacher_eos_token_id,
            )
            s_kd, t_kd = _align_vocab(s_chunk, t_chunk, vocab_policy=vocab_policy)
            with torch.no_grad():
                log_p = F.log_softmax(t_kd * inv_t, dim=-1)
            log_q = F.log_softmax(s_kd * inv_t, dim=-1)
            kl_tok = _compute_token_divergence(log_q, log_p, objective=objective, skew_beta=skew_beta)
            if eos_valid is not None:
                is_eos_c = eos_valid[start:end]
                kl_tok = torch.where(is_eos_c, torch.zeros_like(kl_tok), kl_tok)
            if w_chunk is not None:
                kl_tok = kl_tok * w_chunk
            kd_sum = kd_sum + t_sq * kl_tok.sum()

    if total_valid_tokens_in_step is not None:
        if isinstance(total_valid_tokens_in_step, torch.Tensor):
            denom = total_valid_tokens_in_step.to(device=ce_sum.device, dtype=torch.float32).clamp_min(1e-8)
        else:
            denom = ce_sum.new_tensor(max(float(total_valid_tokens_in_step), 1e-8))
    else:
        denom = ce_sum.new_tensor(float(valid_tokens))

    if eos_kd_mode == "masked":
        if total_kd_tokens_in_step is not None:
            if isinstance(total_kd_tokens_in_step, torch.Tensor):
                kd_denom = total_kd_tokens_in_step.to(device=ce_sum.device, dtype=torch.float32).clamp_min(1.0)
            else:
                kd_denom = ce_sum.new_tensor(max(float(total_kd_tokens_in_step), 1.0))
        else:
            kd_denom = ce_sum.new_tensor(float(max(kd_tokens, 1)))
    else:
        kd_denom = denom

    scale_f = float(loss_scale)
    ce_mean = ce_sum / denom
    kd_mean = kd_sum / kd_denom
    total_loss = scale_f * (ce_weight * ce_mean + kd_weight * kd_mean)
    return DistillationLossOutput(
        loss=total_loss,
        ce_loss=(ce_log_sum / ce_sum.new_tensor(float(valid_tokens))).detach(),
        kd_loss=(kd_sum / ce_sum.new_tensor(float(max(kd_tokens if eos_kd_mode == "masked" else valid_tokens, 1)))).detach(),
        valid_tokens=valid_tokens,
        ce_sum=ce_log_sum.detach(),
        kd_sum=kd_sum.detach(),
        kd_tokens=kd_tokens,
    )


def compute_offline_topk_kd_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_topk_indices: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    teacher_tail_logprob: Optional[torch.Tensor] = None,
    *,
    objective: Literal["fkl", "rkl", "skl", "srkl"] = "fkl",
    kd_ratio: float = 0.5,
    temperature: float = 1.0,
    skew_beta: float = 0.1,
    chunk_size: int = 128,
    ignore_index: int = -100,
    total_valid_tokens_in_step: Optional[float | torch.Tensor] = None,
    total_kd_tokens_in_step: Optional[float | torch.Tensor] = None,
    loss_scale: float = 1.0,
    shift_inputs: bool = True,
    token_weights: Optional[torch.Tensor] = None,
    weight_scope: WeightScope = "kd_only",
    always_compute_ce_for_log: bool = True,
    eos_kd_mode: EosKdMode = "standard",
    eos_token_id: Optional[int] = None,
    eos_mask: Optional[torch.Tensor] = None,
    teacher_labels: Optional[torch.Tensor] = None,
    student_eos_token_id: Optional[int] = None,
    teacher_eos_token_id: Optional[int] = None,
) -> DistillationLossOutput:
    """
    Compute coarse-grained KD loss from pre-cached teacher top-K indices/log-probs plus a tail probability bucket.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= kd_ratio <= 1.0):
        raise ValueError(f"kd_ratio must be in [0, 1], got {kd_ratio}")
    if not (0.0 <= skew_beta <= 1.0):
        raise ValueError(f"skew_beta must be in [0, 1], got {skew_beta}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if objective not in ("fkl", "rkl", "skl", "srkl"):
        raise ValueError(f"Unsupported offline top-K objective: {objective!r}")
    if eos_kd_mode != "standard" and eos_token_id is None and eos_mask is None:
        raise ValueError("eos_token_id or eos_mask must be provided when eos_kd_mode != 'standard'.")
    if eos_kd_mode != "standard" and kd_ratio >= 1.0:
        raise ValueError(
            f"kd_ratio={kd_ratio} with eos_kd_mode={eos_kd_mode!r} would zero both CE and KD gradients on EOS."
        )

    if shift_inputs:
        if student_logits.size(1) < 2 or labels.size(1) < 2:
            zero = _zero_loss_like(student_logits)
            return DistillationLossOutput(zero, zero, zero, 0, zero, zero, 0)
        t_ref_shape = teacher_labels.shape if teacher_labels is not None else labels.shape
        if teacher_topk_indices.shape[:2] != t_ref_shape or teacher_topk_logprobs.shape != teacher_topk_indices.shape:
            raise ValueError("teacher_topk_indices and teacher_topk_logprobs must match labels/teacher_labels shape.")
        if teacher_tail_logprob is not None and teacher_tail_logprob.shape != t_ref_shape:
            raise ValueError("teacher_tail_logprob must match labels/teacher_labels shape.")
        valid_shifted = labels[:, 1:].ne(ignore_index)
        logit_mask = torch.zeros_like(labels, dtype=torch.bool)
        logit_mask[:, :-1] = valid_shifted
        label_mask = torch.zeros_like(labels, dtype=torch.bool)
        label_mask[:, 1:] = valid_shifted
        if teacher_labels is not None:
            t_valid_shifted = teacher_labels[:, 1:].ne(ignore_index)
            t_mask = torch.zeros_like(teacher_labels, dtype=torch.bool)
            t_mask[:, :-1] = t_valid_shifted
        else:
            t_mask = logit_mask
    else:
        t_ref_shape = teacher_labels.shape if teacher_labels is not None else labels.shape
        if teacher_topk_indices.shape[:2] != t_ref_shape or teacher_topk_logprobs.shape != teacher_topk_indices.shape:
            raise ValueError("teacher_topk_indices and teacher_topk_logprobs must match labels shape.")
        valid_shifted = labels.ne(ignore_index)
        logit_mask = valid_shifted
        label_mask = valid_shifted
        t_mask = teacher_labels.ne(ignore_index) if teacher_labels is not None else valid_shifted

    if token_weights is not None and token_weights.shape != labels.shape:
        raise ValueError(f"token_weights shape {token_weights.shape} must match labels {labels.shape}.")

    flat_logit_mask = logit_mask.reshape(-1)
    flat_label_mask = label_mask.reshape(-1)
    flat_t_mask = t_mask.reshape(-1)
    valid_tokens = int(flat_label_mask.sum().item())
    if valid_tokens == 0:
        zero = _zero_loss_like(student_logits)
        return DistillationLossOutput(zero, zero, zero, 0, zero, zero, 0)

    vocab_size = student_logits.size(-1)
    top_k = teacher_topk_indices.size(-1)
    if not torch.equal(logit_mask.sum(dim=1), t_mask.sum(dim=1)):
        raise ValueError(
            f"Per-example offline top-K alignment mismatch: student={logit_mask.sum(dim=1).tolist()} vs "
            f"teacher={t_mask.sum(dim=1).tolist()}"
        )
    s_valid = student_logits.reshape(-1, vocab_size)[flat_logit_mask]
    y_valid = labels.reshape(-1)[flat_label_mask]
    idx_valid = teacher_topk_indices.reshape(-1, top_k)[flat_t_mask]
    if idx_valid.size(0) != valid_tokens:
        raise ValueError(f"Teacher-student offline top-K token count mismatch: {idx_valid.size(0)} vs {valid_tokens}.")
    logp_valid = teacher_topk_logprobs.reshape(-1, top_k)[flat_t_mask].detach()
    tail_valid = teacher_tail_logprob.reshape(-1)[flat_t_mask].detach() if teacher_tail_logprob is not None else None
    w_valid = token_weights.reshape(-1)[flat_label_mask].detach().float() if token_weights is not None else None

    if eos_kd_mode != "standard":
        if eos_mask is not None:
            eos_valid = eos_mask.reshape(-1)[flat_label_mask].bool()
        else:
            eos_term = _terminal_eos_mask(labels, label_mask, int(eos_token_id))  # type: ignore[arg-type]
            eos_valid = eos_term.reshape(-1)[flat_label_mask].bool()
        kd_tokens = valid_tokens - int(eos_valid.sum().item())
    else:
        eos_valid = None
        kd_tokens = valid_tokens

    ce_sum = student_logits.new_zeros((), dtype=torch.float32)
    ce_log_sum = student_logits.new_zeros((), dtype=torch.float32)
    kd_sum = student_logits.new_zeros((), dtype=torch.float32)
    ce_weight = 1.0 - kd_ratio
    kd_weight = kd_ratio
    inv_t = 1.0 / float(temperature)
    t_sq = float(temperature * temperature)
    include_tail = top_k < vocab_size

    for start in range(0, valid_tokens, chunk_size):
        end = min(start + chunk_size, valid_tokens)
        s_chunk = s_valid[start:end].float()
        y_chunk = y_valid[start:end]
        w_chunk = w_valid[start:end] if w_valid is not None else None

        if ce_weight > 0.0:
            ce_tok = F.cross_entropy(s_chunk, y_chunk, reduction="none")
            ce_log_sum = ce_log_sum + ce_tok.detach().sum()
            if w_chunk is not None and weight_scope == "both":
                ce_tok = ce_tok * w_chunk
            ce_sum = ce_sum + ce_tok.sum()
        elif always_compute_ce_for_log:
            with torch.no_grad():
                ce_log_sum = ce_log_sum + F.cross_entropy(s_chunk, y_chunk, reduction="sum")

        if kd_weight > 0.0:
            idx_c = idx_valid[start:end]
            log_q_full = F.log_softmax(s_chunk * inv_t, dim=-1)
            log_q_top = torch.gather(log_q_full, dim=-1, index=idx_c)

            if include_tail:
                masked_q = log_q_full.scatter(-1, idx_c, float("-inf"))
                log_q_tail = torch.logsumexp(masked_q, dim=-1, keepdim=True).clamp(min=-45.0)
                log_q_cat = torch.cat([log_q_top, log_q_tail], dim=-1)
            else:
                log_q_cat = log_q_top

            with torch.no_grad():
                log_p_top = logp_valid[start:end].float()
                if include_tail:
                    if tail_valid is not None:
                        log_p_tail = tail_valid[start:end].float().unsqueeze(-1)
                    else:
                        p_top_sum = log_p_top.to(torch.float64).exp().sum(dim=-1, keepdim=True)
                        rem = (1.0 - p_top_sum).clamp(min=1e-15)
                        log_p_tail = torch.log(rem).to(torch.float32)
                    log_p_cat = torch.cat([log_p_top, log_p_tail], dim=-1)
                else:
                    log_p_cat = log_p_top

            kl_tok = _compute_token_divergence(log_q_cat, log_p_cat, objective=objective, skew_beta=skew_beta)
            if eos_valid is not None:
                kl_tok = torch.where(eos_valid[start:end], torch.zeros_like(kl_tok), kl_tok)
            if w_chunk is not None:
                kl_tok = kl_tok * w_chunk
            kd_sum = kd_sum + t_sq * kl_tok.sum()

    if total_valid_tokens_in_step is not None:
        if isinstance(total_valid_tokens_in_step, torch.Tensor):
            denom = total_valid_tokens_in_step.to(device=ce_sum.device, dtype=torch.float32).clamp_min(1e-8)
        else:
            denom = ce_sum.new_tensor(max(float(total_valid_tokens_in_step), 1e-8))
    else:
        denom = ce_sum.new_tensor(float(valid_tokens))

    if eos_kd_mode == "masked":
        if total_kd_tokens_in_step is not None:
            if isinstance(total_kd_tokens_in_step, torch.Tensor):
                kd_denom = total_kd_tokens_in_step.to(device=ce_sum.device, dtype=torch.float32).clamp_min(1.0)
            else:
                kd_denom = ce_sum.new_tensor(max(float(total_kd_tokens_in_step), 1.0))
        else:
            kd_denom = ce_sum.new_tensor(float(max(kd_tokens, 1)))
    else:
        kd_denom = denom

    scale_f = float(loss_scale)
    ce_mean = ce_sum / denom
    kd_mean = kd_sum / kd_denom
    return DistillationLossOutput(
        loss=scale_f * (ce_weight * ce_mean + kd_weight * kd_mean),
        ce_loss=(ce_log_sum / ce_sum.new_tensor(float(valid_tokens))).detach(),
        kd_loss=(kd_sum / ce_sum.new_tensor(float(max(kd_tokens if eos_kd_mode == "masked" else valid_tokens, 1)))).detach(),
        valid_tokens=valid_tokens,
        ce_sum=ce_log_sum.detach(),
        kd_sum=kd_sum.detach(),
        kd_tokens=kd_tokens,
    )


class ChunkedDistillationLoss(nn.Module):
    """Stateful wrapper around `compute_chunked_kd_loss`."""

    def __init__(
        self,
        objective: DistillationObjective = "fkl",
        kd_ratio: float = 0.5,
        temperature: float = 1.0,
        skew_beta: float = 0.1,
        chunk_size: int = 512,
        ignore_index: int = -100,
        weight_scope: WeightScope = "kd_only",
        vocab_policy: VocabPolicy = "strict",
        eos_kd_mode: EosKdMode = "standard",
        eos_token_id: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.objective: DistillationObjective = objective
        self.kd_ratio = kd_ratio
        self.temperature = temperature
        self.skew_beta = skew_beta
        self.chunk_size = chunk_size
        self.ignore_index = ignore_index
        self.weight_scope: WeightScope = weight_scope
        self.vocab_policy: VocabPolicy = vocab_policy
        self.eos_kd_mode: EosKdMode = eos_kd_mode
        self.eos_token_id = eos_token_id

    def forward(
        self,
        student_logits: torch.Tensor,
        labels: torch.Tensor,
        teacher_logits: Optional[torch.Tensor] = None,
        total_valid_tokens_in_step: Optional[float | torch.Tensor] = None,
        total_kd_tokens_in_step: Optional[float | torch.Tensor] = None,
        loss_scale: float = 1.0,
        shift_inputs: bool = True,
        token_weights: Optional[torch.Tensor] = None,
        teacher_labels: Optional[torch.Tensor] = None,
        student_eos_token_id: Optional[int] = None,
        teacher_eos_token_id: Optional[int] = None,
    ) -> DistillationLossOutput:
        return compute_chunked_kd_loss(
            student_logits=student_logits,
            labels=labels,
            teacher_logits=teacher_logits,
            objective=self.objective,
            kd_ratio=self.kd_ratio,
            temperature=self.temperature,
            skew_beta=self.skew_beta,
            chunk_size=self.chunk_size,
            ignore_index=self.ignore_index,
            total_valid_tokens_in_step=total_valid_tokens_in_step,
            total_kd_tokens_in_step=total_kd_tokens_in_step,
            loss_scale=loss_scale,
            shift_inputs=shift_inputs,
            token_weights=token_weights,
            weight_scope=self.weight_scope,
            vocab_policy=self.vocab_policy,
            eos_kd_mode=self.eos_kd_mode,
            eos_token_id=self.eos_token_id,
            teacher_labels=teacher_labels,
            student_eos_token_id=student_eos_token_id,
            teacher_eos_token_id=teacher_eos_token_id,
        )


def build_on_policy_rollout_batch_with_stats(
    student_model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    eos_token_id: int,
    pad_token_id: int,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    max_new_tokens: int = 512,
    max_total_len: Optional[int] = None,
    temperature: float = 1.0,
    top_p: float = 1.0,
    ignore_index: int = -100,
    teacher_prompt_ids: Optional[torch.Tensor] = None,
    teacher_prompt_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, float]]:
    """
    Generate batched on-policy student rollouts (GKD) with KV-cache enabled and rollout telemetry.

    If `teacher_prompt_ids` is provided (teacher chat-template prefixes), also constructs aligned
    `(teacher_input_ids, teacher_attention_mask, teacher_labels)` sharing the exact generated response tokens!
    """
    was_training = student_model.training
    cfg = getattr(student_model, "config", None)
    prev_use_cache = getattr(cfg, "use_cache", None) if cfg is not None else None
    if cfg is not None:
        cfg.use_cache = True
    student_model.eval()

    device = input_ids.device
    bsz = input_ids.size(0)
    if attention_mask is None:
        attention_mask = input_ids.ne(pad_token_id).long()

    prompt_lens = []
    prompts = []
    for i in range(bsz):
        seq_real_len = int(attention_mask[i].sum().item())
        non_ign = (labels[i, :seq_real_len] != ignore_index).nonzero(as_tuple=False)
        p_len = int(non_ign[0].item()) if non_ign.numel() > 0 else seq_real_len
        prompt_lens.append(p_len)
        prompts.append(input_ids[i, :p_len])

    max_p_len = max(max(prompt_lens, default=1), 1)
    left_padded = torch.full((bsz, max_p_len), pad_token_id, dtype=input_ids.dtype, device=device)
    left_mask = torch.zeros((bsz, max_p_len), dtype=torch.long, device=device)
    for i, p in enumerate(prompts):
        plen = p.size(0)
        if plen > 0:
            left_padded[i, max_p_len - plen :] = p
            left_mask[i, max_p_len - plen :] = 1

    eff_max_new = int(max_new_tokens)
    if max_total_len is not None:
        max_tp_len = int(teacher_prompt_mask.sum(dim=1).max().item()) if teacher_prompt_mask is not None else (
            int(teacher_prompt_ids.size(1)) if teacher_prompt_ids is not None else 0
        )
        eff_max_new = max(1, min(eff_max_new, int(max_total_len) - max(max_p_len, max_tp_len)))
    do_sample = temperature > 0.0
    gen_kwargs: Dict[str, Any] = {
        "input_ids": left_padded,
        "attention_mask": left_mask,
        "max_new_tokens": eff_max_new,
        "do_sample": do_sample,
        "eos_token_id": eos_token_id,
        "pad_token_id": pad_token_id,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    if dist.is_available() and dist.is_initialized():
        gen_kwargs["synced_gpus"] = True

    with torch.no_grad():
        try:
            generated = student_model.generate(**gen_kwargs)
        except TypeError:
            gen_kwargs.pop("use_cache", None)
            gen_kwargs.pop("synced_gpus", None)
            generated = student_model.generate(**gen_kwargs)

    if cfg is not None and prev_use_cache is not None:
        cfg.use_cache = prev_use_cache
    if was_training:
        student_model.train()

    seqs = []
    lbls = []
    t_seqs: List[torch.Tensor] = []
    t_lbls: List[torch.Tensor] = []
    gen_lengths: List[int] = []
    nat_eos_hits = 0
    trunc_hits = 0

    for i in range(bsz):
        plen = prompt_lens[i]
        prompt_toks = prompts[i]
        if plen == 0:
            seqs.append(input_ids[i, :1])
            lbls.append(torch.full((1,), ignore_index, dtype=labels.dtype, device=device))
            if teacher_prompt_ids is not None:
                t_seqs.append(teacher_prompt_ids[i, :1])
                t_lbls.append(torch.full((1,), ignore_index, dtype=labels.dtype, device=device))
            continue
        gen_toks = generated[i, max_p_len:]
        eos_pos = (gen_toks == eos_token_id).nonzero(as_tuple=False)
        if eos_pos.numel() > 0:
            gen_toks = gen_toks[: int(eos_pos[0].item()) + 1]
            nat_eos_hits += 1
        else:
            trunc_hits += 1
        gen_lengths.append(int(gen_toks.size(0)))

        full_seq = torch.cat([prompt_toks, gen_toks], dim=0)
        full_lbl = torch.cat(
            [
                torch.full((plen,), ignore_index, dtype=labels.dtype, device=device),
                gen_toks.to(dtype=labels.dtype),
            ],
            dim=0,
        )
        seqs.append(full_seq)
        lbls.append(full_lbl)

        if teacher_prompt_ids is not None:
            if teacher_prompt_mask is not None:
                tp_len = int(teacher_prompt_mask[i].sum().item())
            else:
                tp_len = int(teacher_prompt_ids.size(1))
            tp_toks = teacher_prompt_ids[i, :tp_len]
            t_seqs.append(torch.cat([tp_toks, gen_toks], dim=0))
            t_lbls.append(
                torch.cat(
                    [
                        torch.full((tp_len,), ignore_index, dtype=labels.dtype, device=device),
                        gen_toks.to(dtype=labels.dtype),
                    ],
                    dim=0,
                )
            )

    max_total = max(s.size(0) for s in seqs)
    out_ids = torch.full((bsz, max_total), pad_token_id, dtype=input_ids.dtype, device=device)
    out_mask = torch.zeros((bsz, max_total), dtype=torch.long, device=device)
    out_labels = torch.full((bsz, max_total), ignore_index, dtype=labels.dtype, device=device)
    for i, (s, l) in enumerate(zip(seqs, lbls)):
        n = s.size(0)
        out_ids[i, :n] = s
        out_mask[i, :n] = 1
        out_labels[i, :n] = l

    t_out_ids = t_out_mask = t_out_labels = None
    if teacher_prompt_ids is not None:
        t_max_total = max(s.size(0) for s in t_seqs)
        t_out_ids = torch.full((bsz, t_max_total), pad_token_id, dtype=input_ids.dtype, device=device)
        t_out_mask = torch.zeros((bsz, t_max_total), dtype=torch.long, device=device)
        t_out_labels = torch.full((bsz, t_max_total), ignore_index, dtype=labels.dtype, device=device)
        for i, (s, l) in enumerate(zip(t_seqs, t_lbls)):
            n = s.size(0)
            t_out_ids[i, :n] = s
            t_out_mask[i, :n] = 1
            t_out_labels[i, :n] = l

    n_valid_rows = max(len(gen_lengths), 1)
    stats = {
        "rollout_count": float(len(gen_lengths)),
        "rollout_mean_len": sum(gen_lengths) / float(n_valid_rows),
        "rollout_natural_eos_rate": nat_eos_hits / float(n_valid_rows),
        "rollout_trunc_rate": trunc_hits / float(n_valid_rows),
    }
    return out_ids, out_mask, out_labels, t_out_ids, t_out_mask, t_out_labels, stats


def build_on_policy_rollout_batch(
    student_model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    eos_token_id: int,
    pad_token_id: int,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    max_new_tokens: int = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backwards-compatible 3-tuple wrapper around `build_on_policy_rollout_batch_with_stats`."""
    out_ids, out_mask, out_labels, _, _, _, _ = build_on_policy_rollout_batch_with_stats(
        student_model=student_model,
        input_ids=input_ids,
        labels=labels,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        ignore_index=ignore_index,
    )
    return out_ids, out_mask, out_labels
