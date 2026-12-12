"""Chunked full-vocabulary distillation losses with exact CausalLM alignment and global token normalization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DistillationObjective = Literal["ce", "fkl", "rkl", "skl", "srkl", "jsd"]


@dataclass
class DistillationLossOutput:
    """Structured output for distillation loss computation."""

    loss: torch.Tensor
    ce_loss: torch.Tensor
    kd_loss: torch.Tensor
    valid_tokens: int
    ce_sum: torch.Tensor
    kd_sum: torch.Tensor


def prepare_teacher_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Strip student-only keys such as `labels` so the teacher skips full-vocab CrossEntropyLoss."""
    excluded = {"labels", "num_items_in_batch", "return_loss"}
    return {k: v for k, v in inputs.items() if k not in excluded}


def _zero_loss_like(tensor: torch.Tensor) -> torch.Tensor:
    """Return a scalar differentiable zero tensor attached to `tensor` to keep DDP autograd intact."""
    return tensor.sum() * 0.0


def _compute_token_divergence(
    log_q: torch.Tensor,
    log_p: torch.Tensor,
    objective: DistillationObjective,
    skew_beta: float,
) -> torch.Tensor:
    """Compute per-token divergence in fp32 without detaching student probabilities."""
    if objective == "fkl":
        p = log_p.exp()
        return (p * (log_p - log_q)).sum(dim=-1)

    if objective == "rkl":
        q = log_q.exp()
        return (q * (log_q - log_p)).sum(dim=-1)

    if objective == "skl":
        # DistiLLM Skew KL: KL(p_T || beta * p_T + (1 - beta) * p_S)
        if skew_beta <= 0.0:
            log_mix = log_q
        elif skew_beta >= 1.0:
            log_mix = log_p
        else:
            log_mix = torch.logaddexp(
                math.log(skew_beta) + log_p,
                math.log1p(-skew_beta) + log_q,
            )
        p = log_p.exp()
        return (p * (log_p - log_mix)).sum(dim=-1)

    if objective == "srkl":
        # DistiLLM-2 Symmetric/Skew Reverse KL: KL(p_S || (1 - beta) * p_T + beta * p_S)
        if skew_beta <= 0.0:
            log_mix = log_p
        elif skew_beta >= 1.0:
            log_mix = log_q
        else:
            log_mix = torch.logaddexp(
                math.log1p(-skew_beta) + log_p,
                math.log(skew_beta) + log_q,
            )
        q = log_q.exp()
        return (q * (log_q - log_mix)).sum(dim=-1)

    if objective == "jsd":
        # Generalized JSD: beta * KL(p_T || m) + (1 - beta) * KL(p_S || m), m = beta*p_T + (1-beta)*p_S
        if skew_beta <= 0.0:
            return _compute_token_divergence(log_q, log_p, "rkl", 0.0)
        if skew_beta >= 1.0:
            return _compute_token_divergence(log_q, log_p, "fkl", 0.0)
        log_mix = torch.logaddexp(
            math.log(skew_beta) + log_p,
            math.log1p(-skew_beta) + log_q,
        )
        p = log_p.exp()
        q = log_q.exp()
        kl_t = (p * (log_p - log_mix)).sum(dim=-1)
        kl_s = (q * (log_q - log_mix)).sum(dim=-1)
        return skew_beta * kl_t + (1.0 - skew_beta) * kl_s

    raise ValueError(f"Unsupported distillation objective: {objective}")


def compute_chunked_kd_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: Optional[torch.Tensor] = None,
    *,
    objective: DistillationObjective = "fkl",
    kd_ratio: float = 0.5,
    temperature: float = 1.0,
    skew_beta: float = 0.1,
    chunk_size: int = 512,
    ignore_index: int = -100,
    total_valid_tokens_in_step: Optional[float | torch.Tensor] = None,
    shift_inputs: bool = True,
) -> DistillationLossOutput:
    """
    Compute exact full-vocabulary CausalLM CE + KD loss in token chunks to prevent fp32 vocab OOM.

    Args:
        student_logits: [B, T, V] raw logits from student model (or [B, T-1, V] if `shift_inputs=False`).
        labels: [B, T] token labels with `ignore_index` on prompt/pad tokens (or [B, T-1] if `shift_inputs=False`).
        teacher_logits: Optional [B, T, V] raw logits from teacher (detached internally).
        objective: One of {'ce', 'fkl', 'rkl', 'skl', 'srkl', 'jsd'}.
        kd_ratio: Mixing weight alpha in [0, 1] for total_loss = (1 - alpha) * CE + alpha * KD.
        temperature: Softmax temperature T > 0; KD term is scaled by T^2.
        skew_beta: Mixing coefficient beta in [0, 1] for SKL / SRKL / JSD.
        chunk_size: Number of valid tokens per fp32 vocabulary chunk.
        ignore_index: Label index masked out from loss (default -100).
        total_valid_tokens_in_step: Optional global denominator across gradient accumulation / DDP ranks.
        shift_inputs: If True (default for CausalLM), align logits[:, :-1, :] with labels[:, 1:].
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= kd_ratio <= 1.0):
        raise ValueError(f"kd_ratio must be in [0, 1], got {kd_ratio}")
    if not (0.0 <= skew_beta <= 1.0):
        raise ValueError(f"skew_beta must be in [0, 1], got {skew_beta}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if objective != "ce" and kd_ratio > 0.0 and teacher_logits is None:
        raise ValueError(f"teacher_logits is required when objective={objective!r} and kd_ratio > 0.")

    if shift_inputs:
        if student_logits.size(1) < 2 or labels.size(1) < 2:
            zero = _zero_loss_like(student_logits)
            return DistillationLossOutput(zero, zero, zero, 0, zero, zero)
        s_logits = student_logits[:, :-1, :]
        s_labels = labels[:, 1:]
        t_logits = teacher_logits[:, :-1, :] if teacher_logits is not None else None
    else:
        s_logits = student_logits
        s_labels = labels
        t_logits = teacher_logits

    if s_logits.shape[:2] != s_labels.shape:
        raise ValueError(f"Shape mismatch between logits {s_logits.shape[:2]} and labels {s_labels.shape}.")
    if t_logits is not None and t_logits.shape != s_logits.shape:
        raise ValueError(f"Teacher logits shape {t_logits.shape} must match student logits shape {s_logits.shape}.")

    valid_mask = s_labels.ne(ignore_index)
    flat_mask = valid_mask.reshape(-1)
    valid_tokens = int(flat_mask.sum().item())

    if valid_tokens == 0:
        zero = _zero_loss_like(student_logits)
        return DistillationLossOutput(zero, zero, zero, 0, zero, zero)

    vocab_size = s_logits.size(-1)
    s_valid = s_logits.reshape(-1, vocab_size)[flat_mask]
    y_valid = s_labels.reshape(-1)[flat_mask]
    t_valid = t_logits.reshape(-1, vocab_size)[flat_mask].detach() if t_logits is not None else None

    ce_weight = 1.0 - kd_ratio if objective != "ce" else 1.0
    kd_weight = kd_ratio if objective != "ce" else 0.0

    ce_sum = student_logits.new_zeros((), dtype=torch.float32)
    kd_sum = student_logits.new_zeros((), dtype=torch.float32)
    t_sq = float(temperature * temperature)
    inv_t = 1.0 / float(temperature)

    for start in range(0, valid_tokens, chunk_size):
        end = min(start + chunk_size, valid_tokens)
        s_chunk = s_valid[start:end].float()
        y_chunk = y_valid[start:end]

        if ce_weight > 0.0:
            ce_sum = ce_sum + F.cross_entropy(s_chunk, y_chunk, reduction="sum")

        if kd_weight > 0.0 and t_valid is not None:
            with torch.no_grad():
                t_chunk = t_valid[start:end].float()
                log_p = F.log_softmax(t_chunk * inv_t, dim=-1)
            log_q = F.log_softmax(s_chunk * inv_t, dim=-1)
            kl_tok = _compute_token_divergence(log_q, log_p, objective=objective, skew_beta=skew_beta)
            kd_sum = kd_sum + t_sq * kl_tok.sum()

    if total_valid_tokens_in_step is not None:
        if isinstance(total_valid_tokens_in_step, torch.Tensor):
            denom = total_valid_tokens_in_step.to(device=ce_sum.device, dtype=torch.float32).clamp_min(1.0)
        else:
            denom = ce_sum.new_tensor(max(float(total_valid_tokens_in_step), 1.0))
    else:
        denom = ce_sum.new_tensor(float(valid_tokens))

    ce_mean = ce_sum / denom
    kd_mean = kd_sum / denom
    total_loss = ce_weight * ce_mean + kd_weight * kd_mean
    return DistillationLossOutput(
        loss=total_loss,
        ce_loss=ce_mean.detach(),
        kd_loss=kd_mean.detach(),
        valid_tokens=valid_tokens,
        ce_sum=ce_sum.detach(),
        kd_sum=kd_sum.detach(),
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
    chunk_size: int = 512,
    ignore_index: int = -100,
    total_valid_tokens_in_step: Optional[float | torch.Tensor] = None,
    shift_inputs: bool = True,
) -> DistillationLossOutput:
    """
    Compute coarse-grained KD loss from pre-cached teacher top-K indices/log-probs plus a tail probability bucket.

    Note: `teacher_topk_logprobs` are assumed to be normalized at `temperature` (if `teacher_tail_logprob` is None,
    the residual probability `1 - sum_k p_k` is inferred and clamped to >= 1e-12).
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if shift_inputs:
        if student_logits.size(1) < 2 or labels.size(1) < 2:
            zero = _zero_loss_like(student_logits)
            return DistillationLossOutput(zero, zero, zero, 0, zero, zero)
        s_logits = student_logits[:, :-1, :]
        s_labels = labels[:, 1:]
        t_idx = teacher_topk_indices[:, :-1, :] if teacher_topk_indices.size(1) == student_logits.size(1) else teacher_topk_indices
        t_logp = teacher_topk_logprobs[:, :-1, :] if teacher_topk_logprobs.size(1) == student_logits.size(1) else teacher_topk_logprobs
        t_tail = (
            teacher_tail_logprob[:, :-1]
            if (teacher_tail_logprob is not None and teacher_tail_logprob.size(1) == student_logits.size(1))
            else teacher_tail_logprob
        )
    else:
        s_logits = student_logits
        s_labels = labels
        t_idx = teacher_topk_indices
        t_logp = teacher_topk_logprobs
        t_tail = teacher_tail_logprob

    valid_mask = s_labels.ne(ignore_index)
    flat_mask = valid_mask.reshape(-1)
    valid_tokens = int(flat_mask.sum().item())
    if valid_tokens == 0:
        zero = _zero_loss_like(student_logits)
        return DistillationLossOutput(zero, zero, zero, 0, zero, zero)

    vocab_size = s_logits.size(-1)
    top_k = t_idx.size(-1)
    s_valid = s_logits.reshape(-1, vocab_size)[flat_mask]
    y_valid = s_labels.reshape(-1)[flat_mask]
    idx_valid = t_idx.reshape(-1, top_k)[flat_mask]
    logp_valid = t_logp.reshape(-1, top_k)[flat_mask].detach()
    tail_valid = t_tail.reshape(-1)[flat_mask].detach() if t_tail is not None else None

    ce_sum = student_logits.new_zeros((), dtype=torch.float32)
    kd_sum = student_logits.new_zeros((), dtype=torch.float32)
    ce_weight = 1.0 - kd_ratio
    kd_weight = kd_ratio
    inv_t = 1.0 / float(temperature)
    t_sq = float(temperature * temperature)

    for start in range(0, valid_tokens, chunk_size):
        end = min(start + chunk_size, valid_tokens)
        s_chunk = s_valid[start:end].float()
        y_chunk = y_valid[start:end]
        if ce_weight > 0.0:
            ce_sum = ce_sum + F.cross_entropy(s_chunk, y_chunk, reduction="sum")

        if kd_weight > 0.0:
            idx_c = idx_valid[start:end]
            log_q_full = F.log_softmax(s_chunk * inv_t, dim=-1)
            log_q_top = torch.gather(log_q_full, dim=-1, index=idx_c)
            q_top_sum = log_q_top.exp().sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-12)
            log_q_tail = torch.log1p(-q_top_sum)
            log_q_cat = torch.cat([log_q_top, log_q_tail], dim=-1)

            with torch.no_grad():
                log_p_top = logp_valid[start:end].float()
                if tail_valid is not None:
                    log_p_tail = tail_valid[start:end].float().unsqueeze(-1)
                else:
                    p_top_sum = log_p_top.exp().sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-12)
                    log_p_tail = torch.log1p(-p_top_sum)
                log_p_cat = torch.cat([log_p_top, log_p_tail], dim=-1)

            kl_tok = _compute_token_divergence(log_q_cat, log_p_cat, objective=objective, skew_beta=skew_beta)
            kd_sum = kd_sum + t_sq * kl_tok.sum()

    if total_valid_tokens_in_step is not None:
        if isinstance(total_valid_tokens_in_step, torch.Tensor):
            denom = total_valid_tokens_in_step.to(device=ce_sum.device, dtype=torch.float32).clamp_min(1.0)
        else:
            denom = ce_sum.new_tensor(max(float(total_valid_tokens_in_step), 1.0))
    else:
        denom = ce_sum.new_tensor(float(valid_tokens))

    ce_mean = ce_sum / denom
    kd_mean = kd_sum / denom
    return DistillationLossOutput(
        loss=ce_weight * ce_mean + kd_weight * kd_mean,
        ce_loss=ce_mean.detach(),
        kd_loss=kd_mean.detach(),
        valid_tokens=valid_tokens,
        ce_sum=ce_sum.detach(),
        kd_sum=kd_sum.detach(),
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
    ) -> None:
        super().__init__()
        self.objective: DistillationObjective = objective
        self.kd_ratio = kd_ratio
        self.temperature = temperature
        self.skew_beta = skew_beta
        self.chunk_size = chunk_size
        self.ignore_index = ignore_index

    def forward(
        self,
        student_logits: torch.Tensor,
        labels: torch.Tensor,
        teacher_logits: Optional[torch.Tensor] = None,
        total_valid_tokens_in_step: Optional[float | torch.Tensor] = None,
        shift_inputs: bool = True,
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
            shift_inputs=shift_inputs,
        )


def build_on_policy_rollout_batch(
    student_model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    eos_token_id: int,
    pad_token_id: int,
    *,
    max_new_tokens: int = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate on-policy student rollouts from prompt prefixes (GKD mode) without gradients.

    Each sequence's prompt is taken as the prefix before the first non-`ignore_index` label.
    Returns `(new_input_ids, new_attention_mask, new_labels)` ready for teacher scoring & student forward.
    """
    was_training = student_model.training
    student_model.eval()
    device = input_ids.device
    bsz = input_ids.size(0)

    prompt_lens = []
    prompts = []
    for i in range(bsz):
        non_ign = (labels[i] != ignore_index).nonzero(as_tuple=False)
        p_len = int(non_ign[0].item()) if non_ign.numel() > 0 else int(input_ids.size(1))
        prompt_lens.append(p_len)
        prompts.append(input_ids[i, :p_len])

    max_p_len = max(prompt_lens) if prompt_lens else 1
    left_padded = torch.full((bsz, max_p_len), pad_token_id, dtype=input_ids.dtype, device=device)
    left_mask = torch.zeros((bsz, max_p_len), dtype=torch.long, device=device)
    for i, p in enumerate(prompts):
        plen = p.size(0)
        if plen > 0:
            left_padded[i, max_p_len - plen :] = p
            left_mask[i, max_p_len - plen :] = 1

    with torch.no_grad():
        generated = student_model.generate(
            input_ids=left_padded,
            attention_mask=left_mask,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )

    if was_training:
        student_model.train()

    # Strip left padding and rebuild clean right-padded sequences + aligned labels
    seqs = []
    lbls = []
    for i in range(bsz):
        plen = prompt_lens[i]
        prompt_toks = prompts[i]
        gen_toks = generated[i, max_p_len:]
        eos_pos = (gen_toks == eos_token_id).nonzero(as_tuple=False)
        if eos_pos.numel() > 0:
            gen_toks = gen_toks[: int(eos_pos[0].item()) + 1]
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

    max_total = max(s.size(0) for s in seqs)
    out_ids = torch.full((bsz, max_total), pad_token_id, dtype=input_ids.dtype, device=device)
    out_mask = torch.zeros((bsz, max_total), dtype=torch.long, device=device)
    out_labels = torch.full((bsz, max_total), ignore_index, dtype=labels.dtype, device=device)
    for i, (s, l) in enumerate(zip(seqs, lbls)):
        n = s.size(0)
        out_ids[i, :n] = s
        out_mask[i, :n] = 1
        out_labels[i, :n] = l

    return out_ids, out_mask, out_labels
