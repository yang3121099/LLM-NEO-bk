"""Hazard-Contrastive Distillation (HCD), Contract-Preserving Decoding (CPD), and Competitor Stop-Bias Controls.

Implements the exact two-channel stop-vs-content factorization (`Theorem 1` & `Theorem 2` of
`Addendum 4 v1.3` / `Addendum 4B`):
  1. Vocabulary partition `V = S sqcup C` into stop-token set `S = B_S cup B_T` (`1 <= |S| < V`) and
     content set `C = V \\ S` (via `resolve_union_stop_ids`).
  2. Content-conditioned distributions `q_C(c) = softmax_{c in C}(z_{S, c})` and `p_C(c) = softmax_{c in C}(z_{T, c})`,
     weighted by `(1 - H_t) * m_{support, t}` (`Addendum 4 §1.2`: `H_t = h_0` for `keep`, `1[y_t in S]` for `label`,
     `h_mix` for `mix`, `0` for `free`), with an `h_T`-free support mask and per-row `teacher_labels` parity check
     (`Astra R2 #7` fix).
  3. Zero-training `CPD` (`Contract-Preserving Decoding`) with row-centered 2-channel binary `log_softmax`,
     exact self-swap identity preserving `argmax` ties, FP64 normalization error audit, and unified threshold
     enforcement across both self-swap and cross-swap paths (`Astra R2 #5` fix).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, Literal, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .losses import (
    DistillationLossOutput,
    DistillationObjective,
    _compute_token_divergence,
    _safe_p_log_ratio,
    _zero_loss_like,
    remap_teacher_eos_logits,
)

HcdStopMode = Literal["keep", "label", "mix", "free"]
HcdArmObjective = Literal[
    "hcd",
    "standard_kd",
    "jsd_0p1",
    "simpleopd_mask_kl",
    "c2_top10_stop_anchor",
]

CPD_MAX_ALLOWED_INVARIANT_ERR: float = 1e-4


@dataclass(frozen=True)
class VocabStopPartition:
    """Disjoint vocabulary partition `V = S sqcup C` cached on device."""

    vocab_size: int
    stop_ids: Tuple[int, ...]
    stop_idx: torch.Tensor
    content_idx: torch.Tensor
    is_stop_vocab_mask: torch.Tensor


@dataclass
class HcdLossOutput:
    """Structured output and telemetry for HCD and competitor stop-bias losses."""

    loss: torch.Tensor
    content_loss: torch.Tensor
    stop_loss: torch.Tensor
    ce_loss: torch.Tensor
    valid_tokens: int
    content_tokens: int
    mean_student_stop_hazard: float
    mean_teacher_stop_hazard: float
    mean_orig_stop_hazard: float
    ce_sum: Optional[torch.Tensor] = None
    kd_sum: Optional[torch.Tensor] = None
    content_sum: Optional[torch.Tensor] = None
    stop_sum: Optional[torch.Tensor] = None


def resolve_union_stop_ids(*stop_id_collections: Iterable[int]) -> Tuple[int, ...]:
    """Return sorted union `B_S cup B_T` so foreign teacher stop tokens never fall into content set `C`."""
    merged = sorted({int(tok) for col in stop_id_collections for tok in col})
    if not merged:
        raise ValueError("resolve_union_stop_ids requires at least one stop token ID.")
    return tuple(merged)


def build_vocab_stop_partition(
    vocab_size: int,
    stop_token_ids: Sequence[int],
    *,
    device: Optional[torch.device] = None,
) -> VocabStopPartition:
    """Validate and construct disjoint index tensors `(stop_idx, content_idx)` for `V = S sqcup C`."""
    if int(vocab_size) < 2:
        raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
    uniq_stops = sorted({int(x) for x in stop_token_ids})
    if not uniq_stops:
        raise ValueError("stop_token_ids must contain at least one valid token ID.")
    for sid in uniq_stops:
        if sid < 0 or sid >= int(vocab_size):
            raise ValueError(f"stop_token_id {sid} out of range [0, {vocab_size})")
    if len(uniq_stops) >= int(vocab_size):
        raise ValueError("stop_token_ids cannot cover the entire vocabulary (content set C must be non-empty).")

    dev = device if device is not None else torch.device("cpu")
    is_stop = torch.zeros((int(vocab_size),), dtype=torch.bool, device=dev)
    stop_idx = torch.tensor(uniq_stops, dtype=torch.long, device=dev)
    is_stop[stop_idx] = True
    content_idx = torch.nonzero(~is_stop, as_tuple=False).squeeze(-1)
    return VocabStopPartition(
        vocab_size=int(vocab_size),
        stop_ids=tuple(uniq_stops),
        stop_idx=stop_idx,
        content_idx=content_idx,
        is_stop_vocab_mask=is_stop,
    )


def compute_exact_stop_continue_logprobs(
    logits: torch.Tensor,
    partition: VocabStopPartition,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose full-vocab `logits` `[..., V]` in FP32 into `(log_h, log_1m_h, log_q_stop_cond, log_q_content_cond)`."""
    if logits.size(-1) != partition.vocab_size:
        raise ValueError(f"Expected logits last dim {partition.vocab_size}, got {logits.size(-1)}")
    z = logits.float()
    stop_idx = partition.stop_idx.to(z.device)
    content_idx = partition.content_idx.to(z.device)

    z_stop = torch.index_select(z, dim=-1, index=stop_idx)
    z_content = torch.index_select(z, dim=-1, index=content_idx)

    log_q_stop_cond = F.log_softmax(z_stop, dim=-1)
    log_q_content_cond = F.log_softmax(z_content, dim=-1)

    lse_stop = torch.logsumexp(z_stop, dim=-1)
    lse_content = torch.logsumexp(z_content, dim=-1)
    two_ch = F.log_softmax(torch.stack([lse_stop, lse_content], dim=-1), dim=-1)
    log_h = two_ch[..., 0]
    log_1m_h = two_ch[..., 1]
    return log_h, log_1m_h, log_q_stop_cond, log_q_content_cond


def bernoulli_kl_from_log_hazards(
    log_h_target: torch.Tensor,
    log_1m_h_target: torch.Tensor,
    log_h_pred: torch.Tensor,
    log_1m_h_pred: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 `KL(Bern(h_target) || Bern(h_pred))` free of `0 * inf` or `1 - exp(log_h)` cancellation."""
    p_stop = log_h_target.exp()
    p_cont = log_1m_h_target.exp()
    safe_pred_stop = torch.where(torch.isfinite(log_h_pred), log_h_pred, torch.full_like(log_h_pred, -80.0))
    safe_pred_cont = torch.where(torch.isfinite(log_1m_h_pred), log_1m_h_pred, torch.full_like(log_1m_h_pred, -80.0))
    term_stop = torch.where(p_stop > 0.0, p_stop * (log_h_target - safe_pred_stop), torch.zeros_like(p_stop))
    term_cont = torch.where(p_cont > 0.0, p_cont * (log_1m_h_target - safe_pred_cont), torch.zeros_like(p_cont))
    return (term_stop + term_cont).clamp_min(0.0)


def compute_hcd_or_control_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    stop_token_ids: Sequence[int],
    teacher_labels: Optional[torch.Tensor] = None,
    orig_student_logits: Optional[torch.Tensor] = None,
    arm_mode: HcdArmObjective = "hcd",
    content_objective: DistillationObjective = "skl",
    stop_mode: HcdStopMode = "keep",
    mu_stop: float = 1.0,
    mix_lambda: float = 0.15,
    skew_beta: float = 0.1,
    kd_ratio: float = 1.0,
    temperature: float = 1.0,
    kl_orig_coef: float = 0.5,
    c2_top_entropy_frac: float = 0.10,
    mask_content_on_stop_label: bool = True,
    weight_content_by_continue_target: bool = True,
    chunk_size: int = 128,
    ignore_index: int = -100,
    shift_inputs: bool = True,
    total_valid_tokens_in_step: Optional[float | torch.Tensor] = None,
    total_content_tokens_in_step: Optional[float | torch.Tensor] = None,
    loss_scale: float = 1.0,
) -> HcdLossOutput:
    """
    Compute chunked FP32 HCD loss (or exact matched competitor controls) aligned with CausalLM next-token shift.

    Enforces per-sample (`row b`) 1-to-1 supervised token parity when `teacher_labels` is passed (`Astra R2 #7` fix)
    and applies exact `(1 - H_t)` target continue-mass weighting on `L_content` (`Addendum 4 §1.2`).
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= kd_ratio <= 1.0):
        raise ValueError(f"kd_ratio must be in [0, 1], got {kd_ratio}")
    if arm_mode == "hcd" and stop_mode == "keep" and orig_student_logits is None:
        raise ValueError("HCD stop_mode='keep' requires orig_student_logits.")
    if arm_mode in ("simpleopd_mask_kl", "c2_top10_stop_anchor") and orig_student_logits is None:
        raise ValueError(f"arm_mode={arm_mode!r} requires orig_student_logits for KL(q || q_0) regularization.")

    if student_logits.ndim != 3 or teacher_logits.ndim != 3:
        raise ValueError(f"Expected 3D [B, T, V] logits, got student={student_logits.shape}, teacher={teacher_logits.shape}")
    if student_logits.size(0) != teacher_logits.size(0) or student_logits.size(2) != teacher_logits.size(2):
        raise ValueError(f"Batch/vocab mismatch: student={student_logits.shape} vs teacher={teacher_logits.shape}")
    if labels.shape != student_logits.shape[:2]:
        raise ValueError(f"labels shape {labels.shape} != student_logits[:2] {student_logits.shape[:2]}")

    if teacher_labels is None:
        if teacher_logits.size(1) != student_logits.size(1):
            raise ValueError(
                f"Teacher sequence length {teacher_logits.size(1)} != student {student_logits.size(1)}; "
                "pass `teacher_labels` when teacher uses a chat-aligned prompt prefix!"
            )
        t_labels_eff = labels
    else:
        if teacher_labels.shape != teacher_logits.shape[:2]:
            raise ValueError(f"teacher_labels shape {teacher_labels.shape} != teacher_logits[:2] {teacher_logits.shape[:2]}")
        t_labels_eff = teacher_labels

    if orig_student_logits is not None and orig_student_logits.shape != student_logits.shape:
        raise ValueError(f"orig_student_logits shape {orig_student_logits.shape} != student_logits {student_logits.shape}")

    if shift_inputs:
        s_shift = student_logits[:, :-1, :]
        t_shift = teacher_logits[:, :-1, :]
        lbl_shift = labels[:, 1:]
        tlbl_shift = t_labels_eff[:, 1:]
        o_shift = orig_student_logits[:, :-1, :] if orig_student_logits is not None else None
    else:
        s_shift = student_logits
        t_shift = teacher_logits
        lbl_shift = labels
        tlbl_shift = t_labels_eff
        o_shift = orig_student_logits

    vocab_n = s_shift.size(-1)
    partition = build_vocab_stop_partition(vocab_n, stop_token_ids, device=s_shift.device)

    # Per-sample (`row b`) supervised token equality verification (`Astra R2 #7` + `Astra v1.3 P0-02` fix):
    # Enforces exact row-by-row token count, content-token identity, and stop-position alignment while permitting
    # heterogeneous native stop IDs (`y_S in S` vs `y_T in S`, e.g., Qwen 151643 vs 151645 or Llama 128001 vs 128009)!
    if teacher_labels is not None:
        t_vocab_n = t_shift.size(-1)
        for b_idx in range(lbl_shift.size(0)):
            ys_b = lbl_shift[b_idx][lbl_shift[b_idx].ne(ignore_index)]
            yt_b = tlbl_shift[b_idx][tlbl_shift[b_idx].ne(ignore_index)]
            if ys_b.numel() != yt_b.numel():
                raise ValueError(
                    f"Per-sample supervised response mismatch on batch row {b_idx}: "
                    f"student_len={ys_b.numel()} vs teacher_len={yt_b.numel()}!"
                )
            if ys_b.numel() > 0:
                if bool((ys_b < 0).any().item()) or bool((ys_b >= vocab_n).any().item()):
                    raise ValueError(f"Out-of-range student supervised token on row {b_idx}!")
                if bool((yt_b < 0).any().item()) or bool((yt_b >= max(vocab_n, t_vocab_n)).any().item()):
                    raise ValueError(f"Out-of-range teacher supervised token on row {b_idx}!")
                ys_is_stop = partition.is_stop_vocab_mask[ys_b]
                yt_in_s_range = yt_b < vocab_n
                yt_is_stop = torch.zeros_like(ys_is_stop)
                yt_is_stop[yt_in_s_range] = partition.is_stop_vocab_mask[yt_b[yt_in_s_range]]
                if not bool(torch.equal(ys_is_stop, yt_is_stop)) or not bool(
                    torch.equal(ys_b[~ys_is_stop], yt_b[~yt_is_stop])
                ):
                    raise ValueError(
                        f"Per-sample supervised response mismatch on batch row {b_idx}: "
                        f"content or stop-position alignment differs between student and teacher!"
                    )

    valid_coords = torch.nonzero(lbl_shift.ne(ignore_index), as_tuple=False)
    t_valid_coords = torch.nonzero(tlbl_shift.ne(ignore_index), as_tuple=False)
    n_valid = int(valid_coords.size(0))

    if n_valid == 0:
        z = _zero_loss_like(student_logits)
        return HcdLossOutput(
            loss=z,
            content_loss=z.detach(),
            stop_loss=z.detach(),
            ce_loss=z.detach(),
            valid_tokens=0,
            content_tokens=0,
            mean_student_stop_hazard=0.0,
            mean_teacher_stop_hazard=0.0,
            mean_orig_stop_hazard=0.0,
            ce_sum=z.detach(),
            kd_sum=z.detach(),
        )

    temp = float(temperature)
    t2 = temp * temp

    content_sum = torch.zeros((), dtype=torch.float32, device=s_shift.device)
    stop_sum = torch.zeros((), dtype=torch.float32, device=s_shift.device)
    ce_sum = torch.zeros((), dtype=torch.float32, device=s_shift.device)
    n_content_total = 0
    n_ce_content_total = 0
    sum_h_s = 0.0
    sum_h_t = 0.0
    sum_h_0 = 0.0

    c2_entropy_cutoff: Optional[float] = None
    if arm_mode == "c2_top10_stop_anchor":
        ent_vals = []
        with torch.no_grad():
            for st in range(0, n_valid, chunk_size):
                rc = valid_coords[st : min(st + chunk_size, n_valid)]
                sc = s_shift[rc[:, 0], rc[:, 1], :].float() / temp
                lp = F.log_softmax(sc, dim=-1)
                ent = -(lp.exp() * lp).sum(dim=-1)
                ent_vals.append(ent)
            all_ent = torch.cat(ent_vals, dim=0)
            k_top = max(1, int(math.ceil(float(c2_top_entropy_frac) * float(all_ent.numel()))))
            c2_entropy_cutoff = float(torch.topk(all_ent, k=k_top).values[-1].item())

    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        rc = valid_coords[start:end]
        trc = t_valid_coords[start:end]
        s_chunk = s_shift[rc[:, 0], rc[:, 1], :].float()
        t_chunk = t_shift[trc[:, 0], trc[:, 1], :].detach().float()
        y_chunk = lbl_shift[rc[:, 0], rc[:, 1]].long()
        o_chunk = o_shift[rc[:, 0], rc[:, 1], :].detach().float() if o_shift is not None else None

        if kd_ratio < 1.0 and arm_mode != "hcd":
            ce_sum = ce_sum + F.cross_entropy(s_chunk, y_chunk, reduction="sum")

        s_scaled = s_chunk / temp
        t_scaled = t_chunk / temp
        o_scaled = (o_chunk / temp) if o_chunk is not None else None

        log_h_s, log_1m_h_s, log_qs_stop, log_qs_cont = compute_exact_stop_continue_logprobs(s_scaled, partition)
        if kd_ratio < 1.0 and arm_mode == "hcd":
            # Exact two-channel HCD content-conditioned hard-CE (`-log q_C(y_t)` on `y_t in C`, `Addendum 4C §1 E2`):
            # Avoids full-vocab `-log(1 - h_S)` interior continuation stop-suppression on long teacher CoT traces!
            _, _, _, log_qs_cont_t1 = (
                (log_h_s, log_1m_h_s, log_qs_stop, log_qs_cont)
                if abs(temp - 1.0) < 1e-12
                else compute_exact_stop_continue_logprobs(s_chunk, partition)
            )
            y_is_cont = ~partition.is_stop_vocab_mask[y_chunk]
            n_ce_c = int(y_is_cont.sum().item())
            n_ce_content_total += n_ce_c
            if n_ce_c > 0:
                local_ce_targets = torch.searchsorted(partition.content_idx, y_chunk[y_is_cont])
                ce_sum = ce_sum + F.nll_loss(log_qs_cont_t1[y_is_cont], local_ce_targets, reduction="sum")
        with torch.no_grad():
            log_h_t, log_1m_h_t, _, log_pt_cont = compute_exact_stop_continue_logprobs(t_scaled, partition)
            sum_h_s += float(log_h_s.detach().exp().sum().item())
            sum_h_t += float(log_h_t.exp().sum().item())
            if o_scaled is not None:
                log_h_0, log_1m_h_0, log_q0_stop, _ = compute_exact_stop_continue_logprobs(o_scaled, partition)
                sum_h_0 += float(log_h_0.exp().sum().item())
            else:
                log_h_0 = log_1m_h_0 = log_q0_stop = None

        is_stop_lbl = partition.is_stop_vocab_mask[y_chunk]

        if arm_mode == "hcd":
            # Compute target continue weight `(1 - H_t)` per Addendum 4 §1.2 (strictly h_T-free for keep/label/free!)
            log_h_mix: Optional[torch.Tensor] = None
            log_1m_h_mix: Optional[torch.Tensor] = None
            if stop_mode == "mix":
                if o_scaled is None or log_h_0 is None or log_1m_h_0 is None or log_q0_stop is None:
                    raise ValueError("HCD stop_mode='mix' requires orig_student_logits.")
                lam = min(max(float(mix_lambda), 0.0), 1.0)
                logit_0 = (log_h_0 - log_1m_h_0).clamp(-30.0, 30.0)
                logit_t = (log_h_t - log_1m_h_t).clamp(-30.0, 30.0)
                logit_mix = (1.0 - lam) * logit_0 + lam * logit_t
                log_h_mix = F.logsigmoid(logit_mix)
                log_1m_h_mix = F.logsigmoid(-logit_mix)

            if mask_content_on_stop_label:
                cont_mask = ~is_stop_lbl
            else:
                cont_mask = torch.ones_like(is_stop_lbl, dtype=torch.bool)
            n_c = int(cont_mask.sum().item())
            n_content_total += n_c
            if n_c > 0:
                div_c = _compute_token_divergence(
                    log_qs_cont[cont_mask],
                    log_pt_cont[cont_mask],
                    objective=content_objective,
                    skew_beta=skew_beta,
                )
                if weight_content_by_continue_target:
                    if stop_mode == "keep" and log_1m_h_0 is not None:
                        omega_c = log_1m_h_0[cont_mask].exp().detach()
                    elif stop_mode == "mix" and log_1m_h_mix is not None:
                        omega_c = log_1m_h_mix[cont_mask].exp().detach()
                    elif stop_mode == "label":
                        omega_c = (~is_stop_lbl[cont_mask]).float()
                    else:
                        omega_c = torch.ones_like(div_c)
                    div_c = div_c * omega_c
                content_sum = content_sum + (div_c.sum() * t2)

            if stop_mode == "free" or float(mu_stop) == 0.0:
                pass
            elif stop_mode == "keep":
                assert log_h_0 is not None and log_1m_h_0 is not None and log_q0_stop is not None
                b_kl = bernoulli_kl_from_log_hazards(log_h_0, log_1m_h_0, log_h_s, log_1m_h_s)
                if len(partition.stop_ids) > 1:
                    q0_stop_probs = log_q0_stop.exp()
                    within_s_kl = _safe_p_log_ratio(q0_stop_probs, log_q0_stop, log_qs_stop)
                    b_kl = b_kl + log_h_0.exp() * within_s_kl
                stop_sum = stop_sum + float(mu_stop) * (b_kl.sum() * t2)
            elif stop_mode == "label":
                y_stop_float = is_stop_lbl.float()
                bce = -(y_stop_float * log_h_s + (1.0 - y_stop_float) * log_1m_h_s)
                if len(partition.stop_ids) > 1 and bool(is_stop_lbl.any().item()):
                    stop_rows = torch.nonzero(is_stop_lbl, as_tuple=False).squeeze(-1)
                    y_stop_ids = y_chunk[stop_rows]
                    local_s_targets = torch.searchsorted(partition.stop_idx, y_stop_ids)
                    within_ce = F.nll_loss(log_qs_stop[stop_rows], local_s_targets, reduction="none")
                    bce = bce.clone()
                    bce[stop_rows] = bce[stop_rows] + within_ce
                stop_sum = stop_sum + float(mu_stop) * bce.sum()
            elif stop_mode == "mix":
                assert log_h_mix is not None and log_1m_h_mix is not None and log_q0_stop is not None
                b_kl = bernoulli_kl_from_log_hazards(log_h_mix, log_1m_h_mix, log_h_s, log_1m_h_s)
                if len(partition.stop_ids) > 1:
                    q0_stop_probs = log_q0_stop.exp()
                    within_s_kl = _safe_p_log_ratio(q0_stop_probs, log_q0_stop, log_qs_stop)
                    b_kl = b_kl + log_h_mix.exp() * within_s_kl
                stop_sum = stop_sum + float(mu_stop) * (b_kl.sum() * t2)
            else:
                raise ValueError(f"Unsupported HCD stop_mode: {stop_mode!r}")

        elif arm_mode == "standard_kd":
            log_q = F.log_softmax(s_scaled, dim=-1)
            log_p = F.log_softmax(t_scaled, dim=-1)
            div = _compute_token_divergence(log_q, log_p, objective=content_objective, skew_beta=skew_beta)
            content_sum = content_sum + (div.sum() * t2)
            n_content_total += int(end - start)

        elif arm_mode == "jsd_0p1":
            log_q = F.log_softmax(s_scaled, dim=-1)
            log_p = F.log_softmax(t_scaled, dim=-1)
            div = _compute_token_divergence(log_q, log_p, objective="jsd", skew_beta=0.1)
            content_sum = content_sum + (div.sum() * t2)
            n_content_total += int(end - start)

        elif arm_mode == "simpleopd_mask_kl":
            assert o_scaled is not None
            log_q = F.log_softmax(s_scaled, dim=-1)
            log_p = F.log_softmax(t_scaled, dim=-1)
            log_q0 = F.log_softmax(o_scaled, dim=-1)
            safe_log_p = torch.where(torch.isfinite(log_p), log_p, torch.full_like(log_p, -1.0e4))
            q_prob = log_q.exp()
            not_stop = (~partition.is_stop_vocab_mask).unsqueeze(0).float()
            neg_adv_masked = (log_q.detach() - safe_log_p.detach()) * not_stop
            masked_opd_surrogate = (q_prob * neg_adv_masked).sum(dim=-1)
            full_kl_orig = _safe_p_log_ratio(q_prob, log_q, log_q0)
            content_sum = content_sum + (masked_opd_surrogate.sum() * t2)
            stop_sum = stop_sum + float(kl_orig_coef) * (full_kl_orig.sum() * t2)
            n_content_total += int(end - start)

        elif arm_mode == "c2_top10_stop_anchor":
            assert o_scaled is not None and c2_entropy_cutoff is not None
            log_q = F.log_softmax(s_scaled, dim=-1)
            log_p = F.log_softmax(t_scaled, dim=-1)
            log_q0 = F.log_softmax(o_scaled, dim=-1)
            div = _compute_token_divergence(log_q, log_p, objective=content_objective, skew_beta=skew_beta)
            content_sum = content_sum + (div.sum() * t2)
            with torch.no_grad():
                ent = -(log_q.detach().exp() * log_q.detach()).sum(dim=-1)
                anchor_mask = is_stop_lbl | (ent >= c2_entropy_cutoff)
            if bool(anchor_mask.any().item()):
                q_a = log_q[anchor_mask].exp()
                kl_a = _safe_p_log_ratio(q_a, log_q[anchor_mask], log_q0[anchor_mask])
                stop_sum = stop_sum + float(kl_orig_coef) * (kl_a.sum() * t2)
            n_content_total += int(end - start)
        else:
            raise ValueError(f"Unsupported arm_mode: {arm_mode!r}")

    local_valid_f = float(max(n_valid, 1))
    local_cont_f = float(max(n_content_total, 1))
    local_ce_cont_f = float(max(n_ce_content_total, 1))

    if total_valid_tokens_in_step is not None:
        if torch.is_tensor(total_valid_tokens_in_step):
            denom_valid_t = total_valid_tokens_in_step.to(device=s_shift.device, dtype=torch.float32).clamp_min(1.0)
        else:
            denom_valid_t = torch.tensor(max(float(total_valid_tokens_in_step), 1.0), dtype=torch.float32, device=s_shift.device)
    else:
        denom_valid_t = torch.tensor(local_valid_f, dtype=torch.float32, device=s_shift.device)

    if total_content_tokens_in_step is not None:
        if torch.is_tensor(total_content_tokens_in_step):
            denom_cont_t = total_content_tokens_in_step.to(device=s_shift.device, dtype=torch.float32).clamp_min(1.0)
        else:
            denom_cont_t = torch.tensor(max(float(total_content_tokens_in_step), 1.0), dtype=torch.float32, device=s_shift.device)
    else:
        denom_cont_t = torch.tensor(local_cont_f, dtype=torch.float32, device=s_shift.device)

    content_mean = (content_sum / denom_cont_t) if n_content_total > 0 else _zero_loss_like(student_logits)
    stop_mean = stop_sum / denom_valid_t

    if arm_mode == "hcd":
        ce_denom_t = (
            denom_cont_t
            if total_content_tokens_in_step is not None
            else torch.tensor(local_ce_cont_f, dtype=torch.float32, device=s_shift.device)
        )
        ce_mean = (ce_sum / ce_denom_t) if n_ce_content_total > 0 else _zero_loss_like(student_logits)
        if kd_ratio >= 1.0:
            total_unscaled = content_mean + stop_mean
        elif kd_ratio <= 0.0:
            total_unscaled = ce_mean + stop_mean + _zero_loss_like(student_logits)
        else:
            total_unscaled = ((1.0 - kd_ratio) * ce_mean + kd_ratio * content_mean) + stop_mean
    else:
        kd_combined = content_mean + stop_mean
        ce_mean = ce_sum / denom_valid_t
        if kd_ratio >= 1.0:
            total_unscaled = kd_combined
        elif kd_ratio <= 0.0:
            total_unscaled = ce_mean + _zero_loss_like(student_logits)
        else:
            total_unscaled = (1.0 - kd_ratio) * ce_mean + kd_ratio * kd_combined

    total_loss = float(loss_scale) * total_unscaled

    return HcdLossOutput(
        loss=total_loss,
        content_loss=(content_sum / local_cont_f).detach() if n_content_total > 0 else _zero_loss_like(student_logits).detach(),
        stop_loss=(stop_sum / local_valid_f).detach(),
        ce_loss=(ce_sum / (local_ce_cont_f if arm_mode == "hcd" else local_valid_f)).detach(),
        valid_tokens=n_valid,
        content_tokens=n_content_total,
        mean_student_stop_hazard=sum_h_s / local_valid_f,
        mean_teacher_stop_hazard=sum_h_t / local_valid_f,
        mean_orig_stop_hazard=(sum_h_0 / local_valid_f) if orig_student_logits is not None else 0.0,
        ce_sum=ce_sum.detach(),
        kd_sum=(content_sum + stop_sum).detach(),
        content_sum=content_sum.detach(),
        stop_sum=stop_sum.detach(),
    )


def _enforce_cpd_diag_invariants(diag: Dict[str, float], max_allowed_err: float) -> None:
    """Shared fail-closed invariant gate executed by BOTH self-swap and cross-swap CPD paths (`Astra R2 #5`)."""
    for k_d, v_d in diag.items():
        if not math.isfinite(v_d):
            raise RuntimeError(f"CPD produced non-finite diagnostic {k_d}={v_d!r}!")
    if (
        diag["cpd_max_kl_content"] > max_allowed_err
        or diag["cpd_max_prob_norm_error"] > max_allowed_err
        or diag["cpd_max_hazard_adoption_error"] > max_allowed_err
    ):
        raise RuntimeError(f"CPD mathematical invariant threshold ({max_allowed_err}) violated: {diag}")


@torch.no_grad()
def cpd_hazard_swap_logprobs(
    content_logits: torch.Tensor,
    hazard_logits: torch.Tensor,
    stop_token_ids: Sequence[int],
    *,
    max_allowed_err: float = CPD_MAX_ALLOWED_INVARIANT_ERR,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Zero-training Contract-Preserving Decoding (`CPD`) hazard-swap surgery:
      - Evaluates `norm_err` in FP64 (`out_log_q.double().exp().sum(dim=-1) - 1.0`) so `V = 151,936` summation
        doesn't suffer FP32 accumulator drift, and runs `_enforce_cpd_diag_invariants` on BOTH self-swap and
        cross-swap branches (`Astra R2 #5` fix!).
    """
    if content_logits.shape != hazard_logits.shape:
        raise ValueError(f"CPD shape mismatch: content={content_logits.shape} vs hazard={hazard_logits.shape}")
    if not (bool(torch.isfinite(content_logits).all().item()) and bool(torch.isfinite(hazard_logits).all().item())):
        raise ValueError("CPD received non-finite (NaN/Inf) content_logits or hazard_logits!")

    vocab_n = content_logits.size(-1)
    partition = build_vocab_stop_partition(vocab_n, stop_token_ids, device=content_logits.device)

    zc = content_logits.float()
    zh = hazard_logits.float()
    zc_centered = zc - zc.amax(dim=-1, keepdim=True)

    if (content_logits is hazard_logits) or bool(torch.equal(zc, zh)):
        # Compute log_softmax in FP64 then cast to FP32, nudging true argmax by +1 FP32 ULP if sub-ULP logit
        # differences (e.g., `[0.0, 1e-9, 0.0]`) rounded to a tie at `-ln(V)` (`Astra v1.3 P1-06` fix!).
        out_self64 = F.log_softmax(zc_centered.double(), dim=-1)
        out_self = out_self64.to(torch.float32)
        true_argmax = torch.argmax(zc, dim=-1, keepdim=True)
        got_argmax = torch.argmax(out_self, dim=-1, keepdim=True)
        if not bool(torch.equal(true_argmax, got_argmax)):
            row_max = out_self.amax(dim=-1, keepdim=True)
            nudged = torch.nextafter(row_max, torch.full_like(row_max, float("inf")))
            cur_at_true = out_self.gather(-1, true_argmax)
            replacement_val = torch.where(true_argmax != got_argmax, nudged, cur_at_true)
            out_self = out_self.scatter(-1, true_argmax, replacement_val)
        log_h_self, _, _, _ = compute_exact_stop_continue_logprobs(zc_centered, partition)
        h_mean = float(log_h_self.exp().mean().item())
        norm_err_self = float((out_self.double().exp().sum(dim=-1) - 1.0).abs().max().item())
        diag_self = {
            "cpd_max_kl_content": 0.0,
            "cpd_mean_kl_content": 0.0,
            "cpd_max_prob_norm_error": norm_err_self,
            "cpd_max_hazard_adoption_error": 0.0,
            "mean_content_donor_stop_hazard": h_mean,
            "mean_hazard_donor_stop_hazard": h_mean,
            "mean_cpd_stop_hazard": h_mean,
        }
        _enforce_cpd_diag_invariants(diag_self, max_allowed_err)
        return out_self, diag_self

    zh_centered = zh - zh.amax(dim=-1, keepdim=True)
    # Compute 2-channel & conditional logprobs in FP64 then cast to FP32 so V=151,936 cross-swap also stays < 1e-6 (`Opus Note #26`)
    zc64 = zc_centered.double()
    zh64 = zh_centered.double()
    stop_idx = partition.stop_idx.to(content_logits.device)
    content_idx = partition.content_idx.to(content_logits.device)

    zc_stop64 = torch.index_select(zc64, dim=-1, index=stop_idx)
    zc_cont64 = torch.index_select(zc64, dim=-1, index=content_idx)
    zh_stop64 = torch.index_select(zh64, dim=-1, index=stop_idx)
    zh_cont64 = torch.index_select(zh64, dim=-1, index=content_idx)

    two_c64 = F.log_softmax(torch.stack([torch.logsumexp(zc_stop64, dim=-1), torch.logsumexp(zc_cont64, dim=-1)], dim=-1), dim=-1)
    two_h64 = F.log_softmax(torch.stack([torch.logsumexp(zh_stop64, dim=-1), torch.logsumexp(zh_cont64, dim=-1)], dim=-1), dim=-1)
    log_h_c64 = two_c64[..., 0]
    log_h_h64, log_1m_h_h64 = two_h64[..., 0], two_h64[..., 1]

    log_qc_cont64 = F.log_softmax(zc_cont64, dim=-1)
    log_qh_stop64 = F.log_softmax(zh_stop64, dim=-1)

    out_log_q64 = torch.empty_like(zc64, dtype=torch.float64)
    out_log_q64.index_copy_(-1, stop_idx, log_h_h64.unsqueeze(-1) + log_qh_stop64)
    out_log_q64.index_copy_(-1, content_idx, log_1m_h_h64.unsqueeze(-1) + log_qc_cont64)
    out_log_q = out_log_q64.to(torch.float32)

    out_stop64 = torch.index_select(out_log_q.double(), dim=-1, index=stop_idx)
    out_cont64 = torch.index_select(out_log_q.double(), dim=-1, index=content_idx)
    two_out64 = F.log_softmax(torch.stack([torch.logsumexp(out_stop64, dim=-1), torch.logsumexp(out_cont64, dim=-1)], dim=-1), dim=-1)
    log_h_out64 = two_out64[..., 0]
    log_qout_cont64 = F.log_softmax(out_cont64, dim=-1)

    kl_c = _safe_p_log_ratio(log_qc_cont64.exp(), log_qc_cont64, log_qout_cont64).clamp_min(0.0)
    norm_err = (out_log_q.double().exp().sum(dim=-1) - 1.0).abs()
    hazard_err = (log_h_out64.exp() - log_h_h64.exp()).abs()

    diag = {
        "cpd_max_kl_content": float(kl_c.max().item()),
        "cpd_mean_kl_content": float(kl_c.mean().item()),
        "cpd_max_prob_norm_error": float(norm_err.max().item()),
        "cpd_max_hazard_adoption_error": float(hazard_err.max().item()),
        "mean_content_donor_stop_hazard": float(log_h_c64.exp().mean().item()),
        "mean_hazard_donor_stop_hazard": float(log_h_h64.exp().mean().item()),
        "mean_cpd_stop_hazard": float(log_h_out64.exp().mean().item()),
    }
    _enforce_cpd_diag_invariants(diag, max_allowed_err)
    return out_log_q, diag


def summarize_2x2_cpd_factorial(
    *,
    y_00_orig: float,
    y_10_distilled_content_orig_hazard: float,
    y_01_orig_content_distilled_hazard: float,
    y_11_distilled: float,
) -> Dict[str, float]:
    """Exact 2x2 CPD decomposition across `(content in {0, 1}) x (hazard in {0, 1})`."""
    d_cont_path1 = float(y_10_distilled_content_orig_hazard - y_00_orig)
    d_haz_path1 = float(y_11_distilled - y_10_distilled_content_orig_hazard)
    d_haz_path2 = float(y_01_orig_content_distilled_hazard - y_00_orig)
    d_cont_path2 = float(y_11_distilled - y_01_orig_content_distilled_hazard)
    interaction = float(
        y_11_distilled
        - y_10_distilled_content_orig_hazard
        - y_01_orig_content_distilled_hazard
        + y_00_orig
    )
    return {
        "y_00_orig": float(y_00_orig),
        "y_10_content1_hazard0": float(y_10_distilled_content_orig_hazard),
        "y_01_content0_hazard1": float(y_01_orig_content_distilled_hazard),
        "y_11_distilled": float(y_11_distilled),
        "total_change_y11_minus_y00": float(y_11_distilled - y_00_orig),
        "path1_content_first_delta_content": d_cont_path1,
        "path1_content_first_delta_hazard": d_haz_path1,
        "path2_hazard_first_delta_hazard": d_haz_path2,
        "path2_hazard_first_delta_content": d_cont_path2,
        "shapley_content_effect": 0.5 * (d_cont_path1 + d_cont_path2),
        "shapley_hazard_effect": 0.5 * (d_haz_path1 + d_haz_path2),
        "interaction_I": interaction,
    }


def verify_teacher_stop_logit_perturbation_invariance(
    *,
    vocab_size: int = 128,
    stop_token_ids: Sequence[int] = (2, 3),
    delta_nats: float = 4.0,
    kd_ratio: float = 0.5,
    max_hcd_rel_diff: float = 1.0e-5,
    min_baseline_rel_diff: float = 1.0e-2,
    seed: int = 20261219,
) -> Dict[str, Any]:
    """
    Execute `Addendum 4C §2 Gate G2` / `Wave-5 §2 Demo-3 GO` invariance test:
      - Perturb teacher stop logits `z_{T, S} <- z_{T, S} +/- delta_nats` (`+/- 4.0 nats`).
      - Assert HCD (`stop_mode='keep'`, `kd_ratio=0.5`) student logit gradient relative L2 change `<= 1e-5`.
      - Assert standard full-vocab `SKL` and `RKL` (`kd_ratio=0.5`) exhibit substantial gradient drift (`>= 1e-2`).
    """
    g = torch.Generator().manual_seed(int(seed))
    bsz, seqlen = 2, 10
    z_s_base = torch.randn((bsz, seqlen, int(vocab_size)), generator=g, dtype=torch.float32) * 1.2
    z_t_base = torch.randn((bsz, seqlen, int(vocab_size)), generator=g, dtype=torch.float32) * 1.2
    z_0_base = torch.randn((bsz, seqlen, int(vocab_size)), generator=g, dtype=torch.float32) * 1.2

    stop_set = set(int(x) for x in stop_token_ids)
    # Place baseline teacher stop logits in an active boundary regime so BOTH `+delta_nats` and `-delta_nats`
    # produce non-trivial `> 1e-2` gradient shifts on standard SKL/RKL (`Astra v1.3 P1-03` bidirectional check!).
    for sid in stop_set:
        z_t_base[..., sid] = 2.2
        z_s_base[..., sid] = 2.0
    content_candidates = [i for i in range(int(vocab_size)) if i not in stop_set]
    labels = torch.full((bsz, seqlen), -100, dtype=torch.long)
    for b in range(bsz):
        for t in range(2, seqlen - 1):
            labels[b, t] = content_candidates[(b * seqlen + t) % len(content_candidates)]
        labels[b, seqlen - 1] = min(stop_set)

    def _grad_for(arm_mode: HcdArmObjective, obj: DistillationObjective, shift_val: float) -> torch.Tensor:
        zs = z_s_base.clone().detach().requires_grad_(True)
        zt = z_t_base.clone().detach()
        if shift_val != 0.0:
            for sid in stop_set:
                zt[..., sid] = zt[..., sid] + float(shift_val)
        out = compute_hcd_or_control_loss(
            zs,
            labels,
            zt,
            stop_token_ids=tuple(sorted(stop_set)),
            orig_student_logits=z_0_base,
            arm_mode=arm_mode,
            content_objective=obj,
            stop_mode="keep" if arm_mode == "hcd" else "free",
            mu_stop=1.0 if arm_mode == "hcd" else 0.0,
            kd_ratio=float(kd_ratio),
        )
        out.loss.backward()
        assert zs.grad is not None
        return zs.grad.detach().clone()

    def _rel_l2(g_ref: torch.Tensor, g_pert: torch.Tensor) -> float:
        denom = max(float(torch.linalg.vector_norm(g_ref).item()), 1e-12)
        return float(torch.linalg.vector_norm(g_pert - g_ref).item()) / denom

    g_hcd_0 = _grad_for("hcd", "skl", 0.0)
    hcd_plus = _rel_l2(g_hcd_0, _grad_for("hcd", "skl", +abs(float(delta_nats))))
    hcd_minus = _rel_l2(g_hcd_0, _grad_for("hcd", "skl", -abs(float(delta_nats))))

    g_skl_0 = _grad_for("standard_kd", "skl", 0.0)
    skl_plus = _rel_l2(g_skl_0, _grad_for("standard_kd", "skl", +abs(float(delta_nats))))
    skl_minus = _rel_l2(g_skl_0, _grad_for("standard_kd", "skl", -abs(float(delta_nats))))

    g_rkl_0 = _grad_for("standard_kd", "rkl", 0.0)
    rkl_plus = _rel_l2(g_rkl_0, _grad_for("standard_kd", "rkl", +abs(float(delta_nats))))
    rkl_minus = _rel_l2(g_rkl_0, _grad_for("standard_kd", "rkl", -abs(float(delta_nats))))

    for val_chk in (hcd_plus, hcd_minus, skl_plus, skl_minus, rkl_plus, rkl_minus):
        if not math.isfinite(val_chk):
            raise RuntimeError(f"Non-finite gradient perturbation ratio detected: {val_chk!r}")

    hcd_max_rel = max(hcd_plus, hcd_minus)
    skl_min_rel = min(skl_plus, skl_minus)
    rkl_min_rel = min(rkl_plus, rkl_minus)
    skl_max_rel = max(skl_plus, skl_minus)
    rkl_max_rel = max(rkl_plus, rkl_minus)
    if hcd_max_rel > float(max_hcd_rel_diff):
        raise RuntimeError(
            f"HCD +/-{delta_nats} nat teacher stop-logit gradient invariance FAILED: "
            f"rel_diff={hcd_max_rel:.3e} > {max_hcd_rel_diff:.1e}"
        )
    if skl_min_rel <= float(min_baseline_rel_diff) or rkl_min_rel <= float(min_baseline_rel_diff):
        raise RuntimeError(
            f"Baseline SKL/RKL unexpectedly insensitive in at least one +/-{delta_nats} nat direction: "
            f"skl=({skl_plus:.3e}, {skl_minus:.3e}), rkl=({rkl_plus:.3e}, {rkl_minus:.3e})"
        )
    return {
        "delta_nats": float(delta_nats),
        "kd_ratio": float(kd_ratio),
        "hcd_rel_grad_diff_plus": hcd_plus,
        "hcd_rel_grad_diff_minus": hcd_minus,
        "hcd_max_rel_grad_diff": hcd_max_rel,
        "skl_min_rel_grad_diff": skl_min_rel,
        "rkl_min_rel_grad_diff": rkl_min_rel,
        "skl_max_rel_grad_diff": skl_max_rel,
        "rkl_max_rel_grad_diff": rkl_max_rel,
        "invariance_gate_passed": True,
    }


REQUIRED_FIVE_LORA_DOSES: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
REQUIRED_SIX_LORA_DOSES: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
CANONICAL_STEP2_SIX_DOSE_KCHAT_PARETO_PCT: Tuple[Tuple[float, float, float], ...] = (
    (0.00, 44.875, 42.750),
    (0.25, 46.875, 43.625),
    (0.50, 50.5625, 35.625),
    (0.75, 58.750, 23.3125),
    (1.00, 62.8125, 27.875),
    (1.25, 62.500, 29.500),
)


def ensure_transformers_pretrained_config_dtype_property() -> None:
    """
    Install `PretrainedConfig.dtype` alias to `torch_dtype` ONLY on legacy `transformers < 4.56`
    (no-op on `transformers >= 4.56` where `PretrainedConfig.dtype` is native) so locked `scaling.py`
    WiSE-FT merge serializes identically across both stacks (`Astra R2 §四`).
    """
    try:
        from transformers import PretrainedConfig

        if not hasattr(PretrainedConfig, "dtype"):
            PretrainedConfig.dtype = property(  # type: ignore[assignment]
                lambda self: getattr(self, "torch_dtype", None),
                lambda self, v: setattr(self, "torch_dtype", v),
            )
    except Exception:
        pass


def build_nondominated_upper_pareto_frontier(
    raw_points: Sequence[Tuple[float, ...]],
) -> Tuple[List[Tuple[float, float]], List[float]]:
    """
    Validate `[0, 100]` finite coordinates, merge duplicate `x` by `max(y)`, and extract the strictly
    non-dominated upper Pareto frontier (`x` strictly increasing, `y` strictly decreasing; `Astra v1.3 P1-04` fix!).
    Accepts either `(first_ans_pct, self_term_pct)` 2-tuples or `(dose_lambda, first_ans_pct, self_term_pct)` 3-tuples.
    """
    if len(raw_points) < 2:
        raise ValueError("Pareto curve requires at least 2 baseline points.")
    by_x: Dict[float, float] = {}
    observed_doses: List[float] = []
    for entry in raw_points:
        if len(entry) == 3:
            lam_v, xv, yv = float(entry[0]), float(entry[1]), float(entry[2])
            if not math.isfinite(lam_v):
                raise ValueError(f"Non-finite LoRA scaling dose {lam_v!r}")
            observed_doses.append(round(lam_v, 6))
        elif len(entry) == 2:
            xv, yv = float(entry[0]), float(entry[1])
        else:
            raise ValueError(f"Expected 2-tuple or 3-tuple Pareto point, got {entry!r}")
        if not (math.isfinite(xv) and math.isfinite(yv) and 0.0 <= xv <= 100.0 and 0.0 <= yv <= 100.0):
            raise ValueError(f"Out-of-bounds or non-finite accuracy point ({xv!r}, {yv!r}); expected [0, 100]!")
        xr = round(xv, 8)
        by_x[xr] = max(by_x.get(xr, -1.0), yv)

    # Sweep from largest x (`first_answer_pct`) to smallest x, keeping only points strictly improving y (`self_term_pct`)
    desc_x = sorted(by_x.items(), key=lambda kv: -kv[0])
    frontier_rev: List[Tuple[float, float]] = []
    best_y_so_far = -1.0
    for x_cur, y_cur in desc_x:
        if y_cur > best_y_so_far + 1e-12:
            frontier_rev.append((x_cur, y_cur))
            best_y_so_far = y_cur
    frontier = list(reversed(frontier_rev))
    return frontier, sorted(set(observed_doses))


def evaluate_above_lora_scaling_pareto_curve(
    *,
    hcd_first_answer_pct: float,
    hcd_self_terminated_pct: float,
    lora_scaling_points: Sequence[Tuple[float, ...]],
    min_self_terminated_pct: float = 32.9,
    min_first_answer_pct: float = 60.5,
    restores_stopping_pct: float = 40.4,
    require_five_lambda_grid: bool = False,
    require_canonical_six_doses: bool = False,
) -> Dict[str, Any]:
    """
    Compare `(hcd_first_answer_pct, hcd_self_terminated_pct)` against the non-dominated upper Pareto envelope
    of the zero-training `K_chat` LoRA-scaling curve (`Addendum 4C §2 Gate G2` + `Addendum 4C.1/4C.2`).
    """
    x_h = float(hcd_first_answer_pct)
    y_h = float(hcd_self_terminated_pct)
    if not (math.isfinite(x_h) and math.isfinite(y_h) and 0.0 <= x_h <= 100.0 and 0.0 <= y_h <= 100.0):
        raise ValueError(f"Invalid HCD accuracy coordinates ({x_h!r}, {y_h!r}); expected finite [0, 100]!")

    pts, doses = build_nondominated_upper_pareto_frontier(lora_scaling_points)
    has_req_five = all(any(abs(d - req_d) <= 1e-5 for d in doses) for req_d in REQUIRED_FIVE_LORA_DOSES)
    if require_five_lambda_grid and not has_req_five:
        raise ValueError(
            f"Gate G2 requires all 5 pre-registered LoRA scaling doses {REQUIRED_FIVE_LORA_DOSES}, got {doses}!"
        )
    canonical_six_ok = len(lora_scaling_points) == len(CANONICAL_STEP2_SIX_DOSE_KCHAT_PARETO_PCT) and all(
        len(p_got) == 3
        and all(math.isclose(float(p_got[j]), float(p_exp[j]), abs_tol=1e-6) for j in range(3))
        for p_got, p_exp in zip(
            sorted((tuple(float(v) for v in x) for x in lora_scaling_points), key=lambda t: t[0]),
            CANONICAL_STEP2_SIX_DOSE_KCHAT_PARETO_PCT,
        )
    )
    if require_canonical_six_doses and not canonical_six_ok:
        raise ValueError(
            f"Formal Gate G2 requires exact 6 pre-registered Step-2 K_chat LoRA-scaling points "
            f"{CANONICAL_STEP2_SIX_DOSE_KCHAT_PARETO_PCT}, got {list(lora_scaling_points)} (`Astra R2 §四`)!"
        )

    if len(pts) == 1:
        interp_y = pts[0][1]
    elif x_h <= pts[0][0]:
        interp_y = pts[0][1]
    elif x_h >= pts[-1][0]:
        interp_y = pts[-1][1]
    else:
        interp_y = pts[-1][1]
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            if x0 <= x_h <= x1:
                alpha = (x_h - x0) / max(x1 - x0, 1e-12)
                interp_y = (1.0 - alpha) * y0 + alpha * y1
                break

    strictly_dominating_curve_pts = [p for p in pts if p[0] >= x_h + 1e-9 and p[1] >= y_h + 1e-9]
    above_curve = (y_h > interp_y + 1e-9) and (len(strictly_dominating_curve_pts) == 0)
    meets_st = y_h >= float(min_self_terminated_pct) - 1e-9
    meets_fa = x_h >= float(min_first_answer_pct) - 1e-9
    dose_gate_ok = ((not require_five_lambda_grid) or has_req_five) and (
        (not require_canonical_six_doses) or canonical_six_ok
    )
    return {
        "hcd_first_answer_pct": x_h,
        "hcd_self_terminated_pct": y_h,
        "nondominated_upper_pareto_vertices": [list(p) for p in pts],
        "observed_lora_doses": doses,
        "five_lambda_grid_verified": bool(has_req_five),
        "canonical_six_dose_curve_verified": bool(canonical_six_ok),
        "lora_curve_self_terminated_at_matched_first_answer_pct": float(interp_y),
        "margin_above_lora_curve_pp": float(y_h - interp_y),
        "strictly_above_lora_scaling_curve": bool(above_curve),
        "meets_min_self_terminated_32p9": bool(meets_st),
        "meets_min_first_answer_60p5": bool(meets_fa),
        "qualifies_restores_stopping_40p4": bool(y_h >= float(restores_stopping_pct) - 1e-9),
        "method_paper_go": bool(above_curve and meets_st and meets_fa and dose_gate_ok),
    }


def _collect_eos_ids_from_local_or_hub(model_path: str) -> Tuple[int, ...]:
    """Resolve union of config, generation_config, and tokenizer EOS IDs without path-suffix assumptions."""
    import json
    from pathlib import Path

    ids = set()
    p = Path(str(model_path).rstrip("/\\"))

    def _add_raw(v: Any) -> None:
        if isinstance(v, int) and v >= 0:
            ids.add(int(v))
        elif isinstance(v, (list, tuple, set)):
            ids.update(int(x) for x in v if isinstance(x, int) and x >= 0)

    if p.is_dir():
        for fn in ("config.json", "generation_config.json"):
            fp = p / fn
            if fp.is_file():
                try:
                    _add_raw(json.loads(fp.read_text(encoding="utf-8")).get("eos_token_id"))
                except Exception:
                    pass
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=p.exists())
        _add_raw(getattr(tok, "eos_token_id", None))
    except Exception:
        pass
    if not ids:
        raise ValueError(f"Unable to resolve EOS token IDs for {model_path!r}")
    return tuple(sorted(ids))


HCD_DRIVER_VERSION: str = "addendum4c_v1.3.7"


def compute_tokenizer_files_sha256(model_dir_or_id: "Any") -> str:
    """Deterministic SHA-256 over local tokenizer artifacts (`tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `tokenizer.model`, `special_tokens_map.json`)."""
    import hashlib
    from pathlib import Path

    p = Path(str(model_dir_or_id))
    h = hashlib.sha256()
    if p.is_dir():
        tok_names = (
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "tokenizer.model",
            "special_tokens_map.json",
            "added_tokens.json",
        )
        found = 0
        for fn in tok_names:
            fp = p / fn
            if fp.is_file():
                found += 1
                raw = fp.read_bytes()
                h.update(f"{fn}\0{len(raw)}\0".encode("utf-8"))
                h.update(raw)
        if found > 0:
            return h.hexdigest()
    h.update(f"hub_tok:{model_dir_or_id}".encode("utf-8"))
    return h.hexdigest()


def _train_kd_config_from_argv(tkd: Any, argv: Sequence[str]) -> Any:
    """
    Construct `tkd.TrainKDConfig` directly from `tkd.build_arg_parser().parse_args(list(argv))`,
    matching locked `train_kd.py:3208-3274` field-for-field (`Opus v1.3 P0-1` & `Astra v1.3 P0-01` fix!).
    """
    args = tkd.build_arg_parser().parse_args(list(argv))
    kw = dict(vars(args))
    for neg_k, pos_k in (
        ("no_bf16", "bf16"),
        ("no_fp32_master_weights", "fp32_master_weights"),
        ("no_gradient_checkpointing", "gradient_checkpointing"),
        ("no_remap_teacher_eos", "remap_teacher_eos"),
    ):
        kw[pos_k] = not bool(kw.pop(neg_k))
    tm = kw.get("target_modules")
    kw["target_modules"] = [x.strip() for x in str(tm).split(",") if x.strip()] if tm else None
    return tkd.TrainKDConfig(**kw)


def _strict_json_equal(a: Any, b: Any) -> bool:
    """Recursive JSON value equality enforcing exact Python type parity (`True != 1`, `10 != 10.0`; `Astra R7 §四`)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_strict_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_strict_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        if math.isnan(a) or math.isnan(b):
            return False
        return a == b
    return bool(a == b)


def canonicalize_strict_target_modules_or_none(raw: Any, *, allow_comma_string: bool = False) -> Optional[Tuple[str, ...]]:
    """
    Validate persisted `target_modules` metadata (`None` or `list[str]` ONLY by default, matching locked
    `contract_audit_eval.py:381` which wraps non-list values as a single string and rejecting comma-joined
    strings like `'q_proj,k_proj'` AND whitespace-padded elements like `'q_proj '`; `Astra R7 P0-03 & R8 P0-01` / `Opus R8 §四.1`!).
    """
    import re as _re

    if raw is None:
        return None
    if isinstance(raw, str):
        if not allow_comma_string:
            raise ValueError(
                f"Persisted `target_modules` metadata must be `None` or `list[str]` (string {raw!r} prohibited; `Astra R8 P0-01`)!"
            )
        if not raw or raw != raw.strip():
            raise ValueError(f"Non-canonical whitespace or empty target_modules string: {raw!r}")
        parts = raw.split(",")
    elif isinstance(raw, list):
        if not raw:
            raise ValueError("Empty target_modules list prohibited!")
        parts = raw
    else:
        raise ValueError(f"Unsupported target_modules type: {type(raw).__name__}")
    out: list[str] = []
    seen: set[str] = set()
    for elem in parts:
        if not isinstance(elem, str) or not elem or elem != elem.strip() or _re.fullmatch(r"[A-Za-z0-9_]+", elem) is None:
            raise ValueError(f"Non-canonical or whitespace-padded target_module token {elem!r} (`Astra R7 P0-03`)!")
        if elem in seen:
            raise ValueError(f"Duplicate target_module token {elem!r}!")
        seen.add(elem)
        out.append(elem)
    return tuple(out)


def verify_hcd_arm_config_file(
    cfg_path: "Any",
    *,
    expected_run_id: str,
    expected_spec_hash: str,
    expected_weights_sha256: str,
    expected_arm_mode: str,
    expected_content_objective: str,
    expected_stop_mode: str,
    expected_mu_stop: float,
    expected_kl_orig_coef: float,
    expected_kd_ratio: float,
    expected_prefix_align: bool,
    expected_union_stop_ids: Optional[Sequence[int]] = None,
    expected_max_steps: Optional[int] = None,
    expected_per_device_batch_size: Optional[int] = None,
    expected_grad_accum_steps: Optional[int] = None,
    expected_effective_batch_size: Optional[int] = None,
    expected_min_samples_consumed: Optional[int] = None,
    expected_lora_rank: Optional[int] = None,
    expected_learning_rate: Optional[float] = None,
    expected_seed: Optional[int] = None,
    expected_student_weights_sha256: Optional[str] = None,
    expected_teacher_weights_sha256: Optional[str] = None,
    expected_student_tokenizer_sha256: Optional[str] = None,
    expected_teacher_tokenizer_sha256: Optional[str] = None,
    expected_dataset_sha256: Optional[str] = None,
    expected_probe_sha256: Optional[str] = None,
) -> bool:
    """
    Cryptographically authenticate `hcd_arm_config.json` AND enforce strict cross-file consistency across
    `TRAIN_DONE.json`, `train_manifest.json`, and `adapter_meta.json` (`Opus R3 P0-A` & `Astra R3 P0-01`).
    """
    import json
    from pathlib import Path

    def _is_64hex(val: Any) -> bool:
        s = str(val or "")
        return len(s) == 64 and all(c in "0123456789abcdef" for c in s)

    p = Path(cfg_path)
    if not p.is_file() or p.stat().st_size == 0:
        return False
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return False
        raw_stops = doc.get("union_stop_ids")
        if not (
            isinstance(raw_stops, list)
            and len(raw_stops) >= 1
            and all(isinstance(x, int) and (not isinstance(x, bool)) and x >= 0 for x in raw_stops)
            and raw_stops == sorted(set(raw_stops))
        ):
            return False
        if expected_union_stop_ids is not None:
            exp_stops_sorted = sorted(set(int(x) for x in expected_union_stop_ids))
            if raw_stops != exp_stops_sorted:
                return False

        base_ok = (
            doc.get("hcd_driver_version") == HCD_DRIVER_VERSION
            and doc.get("run_id") == expected_run_id
            and str(doc.get("spec_hash") or "") == str(expected_spec_hash or "")
            and str(doc.get("weights_sha256") or "") == str(expected_weights_sha256)
            and doc.get("arm_mode") == expected_arm_mode
            and doc.get("content_objective") == expected_content_objective
            and doc.get("stop_mode") == expected_stop_mode
            and math.isclose(float(doc.get("mu_stop", -999.0)), float(expected_mu_stop), abs_tol=1e-9)
            and math.isclose(float(doc.get("kl_orig_coef", -999.0)), float(expected_kl_orig_coef), abs_tol=1e-9)
            and math.isclose(float(doc.get("kd_ratio", -999.0)), float(expected_kd_ratio), abs_tol=1e-9)
            and bool(doc.get("teacher_chat_prefix_align")) is bool(expected_prefix_align)
            and _is_64hex(doc.get("student_weights_sha256"))
            and _is_64hex(doc.get("student_tokenizer_sha256"))
        )
        if not base_ok:
            return False

        rdir = p.parent
        td_p = rdir / "TRAIN_DONE.json"
        am_p = rdir / "adapter_meta.json"
        tm_p = rdir / "train_manifest.json"
        if not (td_p.is_file() and am_p.is_file() and tm_p.is_file()):
            return False
        td_doc = json.loads(td_p.read_text(encoding="utf-8"))
        am_doc = json.loads(am_p.read_text(encoding="utf-8"))
        tm_doc = json.loads(tm_p.read_text(encoding="utf-8"))
        prov = td_doc.get("provenance")
        pcfg = prov.get("config") if isinstance(prov, dict) else None
        mcfg = tm_doc.get("config") if isinstance(tm_doc, dict) else None
        if not (isinstance(prov, dict) and isinstance(pcfg, dict) and isinstance(mcfg, dict) and isinstance(am_doc, dict)):
            return False

        if (
            td_doc.get("run_id") != expected_run_id
            or prov.get("run_id") != expected_run_id
            or pcfg.get("run_id") != expected_run_id
            or mcfg.get("run_id") != expected_run_id
            or am_doc.get("run_id") != expected_run_id
            or tm_doc.get("run_id") != expected_run_id
            or str(prov.get("spec_hash") or "") != str(expected_spec_hash or "")
            or str(pcfg.get("spec_hash") or "") != str(expected_spec_hash or "")
            or str(mcfg.get("spec_hash") or "") != str(expected_spec_hash or "")
            or str(am_doc.get("spec_hash") or "") != str(expected_spec_hash or "")
            or str(tm_doc.get("spec_hash") or "") != str(expected_spec_hash or "")
            or td_doc.get("status") != "train_completed"
            or str(td_doc.get("weights_sha256") or "") != str(expected_weights_sha256)
            or str(prov.get("weights_sha256") or "") != str(expected_weights_sha256)
            or str(am_doc.get("weights_sha256") or "") != str(expected_weights_sha256)
            or str(tm_doc.get("weights_sha256") or "") != str(expected_weights_sha256)
        ):
            return False

        # Enforce strict cross-file equality across `hcd_arm_config`, `TRAIN_DONE.provenance` (`== train_manifest`),
        # and `adapter_meta` (`Astra R3 P0-01`, `R4 P1-01`, `R5 P1-03` fix!)
        if am_doc.get("weights_file") != "adapter_weights.safetensors":
            return False
        w_disk = rdir / "adapter_weights.safetensors"
        if not w_disk.is_file():
            return False
        from .eval_harness import compute_model_dir_weights_sha256

        if compute_model_dir_weights_sha256(w_disk) != str(expected_weights_sha256):
            return False

        # Locked `train_kd.py:3067,3120` writes the EXACT same `final_provenance` dict to `train_manifest.json`
        # and `TRAIN_DONE.provenance` (`Astra R6 P1-03` & `R7 §四`: enforce type-strict `_strict_json_equal(prov, tm_doc)`!)
        if not _strict_json_equal(prov, tm_doc) or not _strict_json_equal(pcfg, mcfg):
            return False
        if (
            not _is_64hex(td_doc.get("dataset_sha256"))
            or td_doc.get("dataset_sha256") != prov.get("dataset_sha256")
            or not isinstance(td_doc.get("training_hash"), str)
            or not td_doc["training_hash"]
            or td_doc.get("training_hash") != prov.get("training_hash")
        ):
            return False
        if expected_dataset_sha256 and td_doc.get("dataset_sha256") != str(expected_dataset_sha256):
            return False
        if "student_eos_token_id" not in prov or "teacher_eos_token_id" not in prov or type(prov.get("remap_teacher_eos")) is not bool:
            return False
        has_probe_cfg = bool(pcfg.get("probe_jsonl")) or bool(pcfg.get("require_probe")) or bool(expected_probe_sha256)
        if has_probe_cfg:
            if not (
                _is_64hex(prov.get("probe_sha256"))
                and _is_64hex(prov.get("probe_trace_sha256"))
                and td_doc.get("probe_sha256") == prov.get("probe_sha256")
                and am_doc.get("probe_sha256") == prov.get("probe_sha256")
                and td_doc.get("probe_trace_sha256") == prov.get("probe_trace_sha256")
                and am_doc.get("probe_trace_sha256") == prov.get("probe_trace_sha256")
            ):
                return False
            if expected_probe_sha256 and prov.get("probe_sha256") != str(expected_probe_sha256):
                return False

        # Cross-check `adapter_meta.json` merge/scaling/PiSSA/target_modules configuration against `pcfg` (`Astra R6 P1-02` & `R7 P1-01`)
        if (
            am_doc.get("is_lora") is not True
            or str(am_doc.get("parameterization") or "") != str(pcfg.get("parameterization") or "")
            or am_doc.get("scaling_rule") != pcfg.get("scaling_rule")
            or not _strict_json_equal(am_doc.get("init_lora_weights"), pcfg.get("init_lora_weights"))
            or canonicalize_strict_target_modules_or_none(am_doc.get("target_modules"))
            != canonicalize_strict_target_modules_or_none(pcfg.get("target_modules"))
            or type(am_doc.get("ref_rank")) is not int
            or type(pcfg.get("ref_rank")) is not int
            or int(am_doc["ref_rank"]) != int(pcfg["ref_rank"])
            or not isinstance(am_doc.get("ref_scaling"), (int, float))
            or isinstance(am_doc.get("ref_scaling"), bool)
            or not isinstance(pcfg.get("ref_scaling"), (int, float))
            or isinstance(pcfg.get("ref_scaling"), bool)
            or not math.isclose(float(am_doc["ref_scaling"]), float(pcfg["ref_scaling"]), rel_tol=0.0, abs_tol=1e-12)
        ):
            return False

        if str(am_doc.get("student_model") or "") != str(pcfg.get("student_model") or ""):
            return False
        if str(mcfg.get("student_model") or "") != str(pcfg.get("student_model") or ""):
            return False
        if str(doc.get("student_model") or "") != str(pcfg.get("student_model") or ""):
            return False
        tea_str = str(pcfg.get("teacher_model") or "")
        if str(mcfg.get("teacher_model") or "") != tea_str or str(doc.get("teacher_model") or "") != tea_str:
            return False
        if tea_str and not (_is_64hex(doc.get("teacher_weights_sha256")) and _is_64hex(doc.get("teacher_tokenizer_sha256"))):
            return False

        pd_bsz = int(pcfg.get("per_device_batch_size", -1))
        g_acc = int(pcfg.get("grad_accum_steps", -1))
        w_sz = int(prov.get("world_size", -1))
        if (
            pd_bsz <= 0
            or g_acc <= 0
            or w_sz <= 0
            or int(mcfg.get("per_device_batch_size", -2)) != pd_bsz
            or int(doc.get("per_device_batch_size", -2)) != pd_bsz
            or int(mcfg.get("grad_accum_steps", -2)) != g_acc
            or int(doc.get("grad_accum_steps", -2)) != g_acc
            or int(tm_doc.get("world_size", -2)) != w_sz
            or int(doc.get("world_size", -2)) != w_sz
        ):
            return False
        eff_bsz = pd_bsz * g_acc * w_sz
        if int(doc.get("effective_batch_size", -2)) != eff_bsz:
            return False

        if (
            type(td_doc.get("completed_steps")) is not int
            or type(td_doc.get("target_steps")) is not int
            or type(td_doc.get("steps")) is not int
            or type(td_doc.get("effective_supervised_tokens")) is not int
            or type(prov.get("effective_supervised_tokens")) is not int
            or type(prov.get("completed_steps")) is not int
            or type(tm_doc.get("completed_steps")) is not int
            or type(prov.get("target_steps")) is not int
            or type(tm_doc.get("target_steps")) is not int
            or type(pcfg.get("max_steps")) is not int
            or type(mcfg.get("max_steps")) is not int
        ):
            return False
        comp_steps = int(td_doc["completed_steps"])
        if (
            comp_steps <= 0
            or int(td_doc["target_steps"]) != comp_steps
            or int(td_doc["steps"]) != comp_steps
            or int(td_doc["effective_supervised_tokens"]) < 0
            or int(td_doc["effective_supervised_tokens"]) != int(prov["effective_supervised_tokens"])
            or int(prov["target_steps"]) != comp_steps
            or int(tm_doc["target_steps"]) != comp_steps
            or int(prov["completed_steps"]) != comp_steps
            or int(tm_doc["completed_steps"]) != comp_steps
            or int(pcfg["max_steps"]) != comp_steps
            or int(mcfg["max_steps"]) != comp_steps
            or int(doc.get("max_steps", -2)) != comp_steps
        ):
            return False

        if type(tm_doc.get("samples_consumed")) is not int or type(prov.get("samples_consumed")) is not int:
            return False
        samples_cons = int(tm_doc["samples_consumed"])
        if samples_cons <= 0 or int(prov["samples_consumed"]) != samples_cons or int(doc.get("samples_consumed", -2)) != samples_cons:
            return False

        if not math.isclose(float(pcfg.get("kd_ratio", -1.0)), float(doc.get("kd_ratio", -2.0)), abs_tol=1e-9):
            return False
        if bool(pcfg.get("teacher_chat_prefix_align")) != bool(doc.get("teacher_chat_prefix_align")):
            return False

        rank_v = int(pcfg.get("lora_rank", -1))
        if (
            rank_v <= 0
            or int(mcfg.get("lora_rank", -2)) != rank_v
            or int(am_doc.get("lora_rank", -2)) != rank_v
            or int(doc.get("lora_rank", -2)) != rank_v
        ):
            return False

        lr_v = float(pcfg.get("learning_rate", -1.0))
        if (
            lr_v <= 0.0
            or not math.isclose(float(mcfg.get("learning_rate", -2.0)), lr_v, rel_tol=1e-9, abs_tol=1e-12)
            or not math.isclose(float(doc.get("learning_rate", -2.0)), lr_v, rel_tol=1e-9, abs_tol=1e-12)
        ):
            return False

        seed_v = int(pcfg.get("seed", -1))
        if int(mcfg.get("seed", -2)) != seed_v or int(doc.get("seed", -2)) != seed_v:
            return False

        eos_mode = str(pcfg.get("eos_kd_mode") or "")
        if str(mcfg.get("eos_kd_mode") or "") != eos_mode or str(doc.get("eos_kd_mode") or "") != eos_mode:
            return False

        if expected_arm_mode == "hcd" and eos_mode != "masked":
            return False
        if expected_max_steps is not None and comp_steps != int(expected_max_steps):
            return False
        if expected_per_device_batch_size is not None and pd_bsz != int(expected_per_device_batch_size):
            return False
        if expected_grad_accum_steps is not None and g_acc != int(expected_grad_accum_steps):
            return False
        if expected_effective_batch_size is not None and eff_bsz != int(expected_effective_batch_size):
            return False
        if expected_min_samples_consumed is not None and samples_cons < int(expected_min_samples_consumed):
            return False
        if expected_lora_rank is not None and rank_v != int(expected_lora_rank):
            return False
        if expected_learning_rate is not None and not math.isclose(lr_v, float(expected_learning_rate), rel_tol=1e-6, abs_tol=1e-12):
            return False
        if expected_seed is not None and seed_v != int(expected_seed):
            return False
        if expected_student_weights_sha256 and str(doc.get("student_weights_sha256") or "") != str(expected_student_weights_sha256):
            return False
        if expected_teacher_weights_sha256 and str(doc.get("teacher_weights_sha256") or "") != str(expected_teacher_weights_sha256):
            return False
        if expected_student_tokenizer_sha256 and str(doc.get("student_tokenizer_sha256") or "") != str(expected_student_tokenizer_sha256):
            return False
        if expected_teacher_tokenizer_sha256 and str(doc.get("teacher_tokenizer_sha256") or "") != str(expected_teacher_tokenizer_sha256):
            return False
        return True
    except Exception:
        return False


def verify_bundle_adapter_meta_for_merge(
    bundle_dir: "Any",
    *,
    expected_run_id: str,
    expected_student_model: str,
    expected_lora_rank: int,
    expected_base_student_weights_sha256: Optional[str] = None,
    expected_spec_hash: Optional[str] = None,
    expected_parameterization: str = "lora",
    expected_scaling_rule: Optional[str] = "alpha_2r",
    expected_ref_rank: int = 64,
    expected_ref_scaling: float = 2.0,
    expected_init_lora_weights: Any = None,
    expected_target_modules: Any = None,
    require_train_done: bool = True,
) -> bool:
    """
    Authenticate `adapter_meta.json` merge configuration (`student_model`, actual base weights SHA-256,
    `parameterization`, `scaling_rule`, `lora_rank`, `ref_rank`, `ref_scaling`, `init_lora_weights`,
    `target_modules`, `lora_alpha`, `scaling_s`, `weights_file`, and mandatory `TRAIN_DONE.provenance.config`
    parity) BEFORE calling `merge_saved_bundle_to_export_dir` or trusting cached `*_bundle_digests.json`
    (`Astra R6 P1-02` & `Astra R7 P1-01` & `Opus R7 §三.1` fix!).
    """
    import json
    from pathlib import Path

    from .eval_harness import compute_model_dir_weights_sha256
    from .train_kd import resolve_scaling_spec

    bdir = Path(bundle_dir)
    am_p = bdir / "adapter_meta.json"
    w_p = bdir / "adapter_weights.safetensors"
    td_p = bdir / "TRAIN_DONE.json"
    if not (am_p.is_file() and w_p.is_file()):
        return False
    if require_train_done and not td_p.is_file():
        return False
    try:
        am_doc = json.loads(am_p.read_text(encoding="utf-8"))
        if not isinstance(am_doc, dict):
            return False
        act_fw = compute_model_dir_weights_sha256(w_p)
        exp_tmods_canon = canonicalize_strict_target_modules_or_none(expected_target_modules)
        am_tmods_canon = canonicalize_strict_target_modules_or_none(am_doc.get("target_modules"))
        if (
            am_doc.get("run_id") != expected_run_id
            or am_doc.get("weights_file") != "adapter_weights.safetensors"
            or str(am_doc.get("weights_sha256") or "") != act_fw
            or am_doc.get("is_lora") is not True
            or str(am_doc.get("parameterization") or "") != str(expected_parameterization)
            or str(am_doc.get("student_model") or "") != str(expected_student_model)
            or type(am_doc.get("lora_rank")) is not int
            or int(am_doc["lora_rank"]) != int(expected_lora_rank)
            or type(am_doc.get("ref_rank")) is not int
            or int(am_doc["ref_rank"]) != int(expected_ref_rank)
            or not isinstance(am_doc.get("ref_scaling"), (int, float))
            or isinstance(am_doc.get("ref_scaling"), bool)
            or not math.isclose(float(am_doc["ref_scaling"]), float(expected_ref_scaling), rel_tol=0.0, abs_tol=1e-12)
            or not _strict_json_equal(am_doc.get("init_lora_weights"), expected_init_lora_weights)
            or am_tmods_canon != exp_tmods_canon
        ):
            return False
        if expected_spec_hash is not None and str(am_doc.get("spec_hash") or "") != str(expected_spec_hash):
            return False

        am_sc = resolve_scaling_spec(
            am_doc["parameterization"],
            am_doc.get("scaling_rule"),
            lora_rank=int(am_doc["lora_rank"]),
            ref_rank=int(am_doc["ref_rank"]),
            ref_scaling=float(am_doc["ref_scaling"]),
            init_lora_weights=am_doc.get("init_lora_weights"),
            target_modules=list(am_tmods_canon) if am_tmods_canon is not None else None,
        )
        sc_spec = resolve_scaling_spec(
            expected_parameterization,
            expected_scaling_rule,
            lora_rank=int(expected_lora_rank),
            ref_rank=int(expected_ref_rank),
            ref_scaling=float(expected_ref_scaling),
            init_lora_weights=expected_init_lora_weights,
            target_modules=list(exp_tmods_canon) if exp_tmods_canon is not None else None,
        )
        if am_sc is None or sc_spec is None or am_sc.rule != sc_spec.rule or am_sc.use_dora != sc_spec.use_dora:
            return False
        if (
            not isinstance(am_doc.get("lora_alpha"), (int, float))
            or isinstance(am_doc.get("lora_alpha"), bool)
            or not isinstance(am_doc.get("scaling_s"), (int, float))
            or isinstance(am_doc.get("scaling_s"), bool)
            or not math.isclose(float(am_doc["lora_alpha"]), float(sc_spec.lora_alpha), rel_tol=0.0, abs_tol=1e-9)
            or not math.isclose(float(am_doc["scaling_s"]), float(sc_spec.expected_scaling), rel_tol=0.0, abs_tol=1e-9)
        ):
            return False

        if expected_base_student_weights_sha256 is not None:
            stu_p = Path(str(am_doc["student_model"]))
            if not stu_p.exists() or compute_model_dir_weights_sha256(stu_p) != str(expected_base_student_weights_sha256):
                return False

        if td_p.is_file():
            td_doc = json.loads(td_p.read_text(encoding="utf-8"))
            prov = td_doc.get("provenance") if isinstance(td_doc, dict) else None
            pcfg = prov.get("config") if isinstance(prov, dict) else None
            if not (isinstance(td_doc, dict) and isinstance(prov, dict) and isinstance(pcfg, dict)):
                return False
            pcfg_tmods_canon = canonicalize_strict_target_modules_or_none(pcfg.get("target_modules"))
            if (
                td_doc.get("run_id") != expected_run_id
                or str(td_doc.get("weights_sha256") or "") != act_fw
                or str(pcfg.get("student_model") or "") != str(expected_student_model)
                or str(pcfg.get("parameterization") or "") != str(expected_parameterization)
                or am_doc.get("scaling_rule") != pcfg.get("scaling_rule")
                or not _strict_json_equal(pcfg.get("init_lora_weights"), expected_init_lora_weights)
                or pcfg_tmods_canon != exp_tmods_canon
                or type(pcfg.get("lora_rank")) is not int
                or int(pcfg["lora_rank"]) != int(expected_lora_rank)
                or type(pcfg.get("ref_rank")) is not int
                or int(pcfg["ref_rank"]) != int(expected_ref_rank)
                or not isinstance(pcfg.get("ref_scaling"), (int, float))
                or isinstance(pcfg.get("ref_scaling"), bool)
                or not math.isclose(float(pcfg["ref_scaling"]), float(expected_ref_scaling), rel_tol=0.0, abs_tol=1e-12)
                or str(am_doc.get("wise_ft_lambdas") or "1.0") != str(pcfg.get("wise_ft_lambdas") or "1.0")
            ):
                return False
        return True
    except Exception:
        return False


def compute_stepwide_logged_ce_and_kd_sums(
    hcd_out: HcdLossOutput,
    *,
    arm_mode: HcdArmObjective,
    kd_ratio: float,
    total_valid_tokens_in_step: Optional[float | int | torch.Tensor],
    step_cont_denom: Optional[float | int | torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert unnormalized micro-batch `HcdLossOutput.{ce_sum, content_sum, stop_sum}` into the exact
    `(logged_ce_sum, logged_kd_sum)` numerators expected by locked `train_kd.py` (`train/ce = step_ce / V`,
    `train/kd = step_kd / (C if arm_mode=='hcd' else V)`) (`Opus R3 P1-D` & `Astra R3 P1-01`).
    """
    step_v_f = (
        max(float(total_valid_tokens_in_step.item() if torch.is_tensor(total_valid_tokens_in_step) else total_valid_tokens_in_step), 1.0)
        if total_valid_tokens_in_step is not None
        else max(float(hcd_out.valid_tokens), 1.0)
    )
    step_kd_f = (
        max(float(step_cont_denom.item() if torch.is_tensor(step_cont_denom) else step_cont_denom), 1.0)
        if step_cont_denom is not None
        else max(float(hcd_out.content_tokens if arm_mode == "hcd" else hcd_out.valid_tokens), 1.0)
    )
    raw_ce = hcd_out.ce_sum if hcd_out.ce_sum is not None else (
        hcd_out.ce_loss * float(max(hcd_out.content_tokens if arm_mode == "hcd" else hcd_out.valid_tokens, 1))
    )
    raw_cont = (
        (hcd_out.content_sum if hcd_out.content_sum is not None else (hcd_out.content_loss * float(max(hcd_out.content_tokens, 1))))
        if float(kd_ratio) > 0.0
        else torch.zeros_like(raw_ce)
    )
    raw_stop = hcd_out.stop_sum if hcd_out.stop_sum is not None else (hcd_out.stop_loss * float(max(hcd_out.valid_tokens, 1)))
    if arm_mode == "hcd":
        logged_ce_sum = (raw_ce * (step_v_f / step_kd_f)).detach()
        logged_kd_sum = (raw_cont + raw_stop * (step_kd_f / step_v_f)).detach()
    else:
        logged_ce_sum = raw_ce.detach()
        logged_kd_sum = (raw_cont + raw_stop).detach()
    return logged_ce_sum, logged_kd_sum


def run_train_kd_with_hcd_loss_override(
    train_kd_argv: Sequence[str],
    *,
    arm_mode: HcdArmObjective = "hcd",
    content_objective: DistillationObjective = "skl",
    stop_mode: HcdStopMode = "keep",
    mu_stop: float = 1.0,
    kl_orig_coef: float = 0.5,
    explicit_stop_token_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Execute locked `neo_modern.train_kd` (`625` steps, `eff_bsz=16`, cosine warmup, probe milestones,
    bundle export, and `TRAIN_DONE.json`) while substituting `compute_hcd_or_control_loss` ONLY on
    gradient-enabled training micro-batches (leaving `@torch.no_grad()` probe evaluation 100% standard
    so `orchestrator.py` post-export probe CE parity passes unchanged!).
    """
    import json
    import os
    from pathlib import Path

    from . import train_kd as tkd
    from .eval_harness import compute_model_dir_weights_sha256

    cfg = _train_kd_config_from_argv(tkd, train_kd_argv)
    if arm_mode == "hcd" and cfg.eos_kd_mode != "masked":
        raise ValueError(
            f"HCD requires cfg.eos_kd_mode == 'masked' so train_kd computes step-wide content-token denominators "
            f"(got {cfg.eos_kd_mode!r}; `Opus P2-1`)"
        )
    if explicit_stop_token_ids is not None:
        union_stops = resolve_union_stop_ids(explicit_stop_token_ids)
    else:
        stu_stops = _collect_eos_ids_from_local_or_hub(cfg.student_model)
        tea_stops = _collect_eos_ids_from_local_or_hub(cfg.teacher_model) if cfg.teacher_model else stu_stops
        union_stops = resolve_union_stop_ids(stu_stops, tea_stops)

    needs_orig = (arm_mode == "hcd" and stop_mode in ("keep", "mix")) or (
        arm_mode in ("simpleopd_mask_kl", "c2_top10_stop_anchor")
    )
    stop_set_py = set(int(x) for x in union_stops)

    orig_apply_param = tkd.apply_parameterization
    orig_compute_kd = tkd.compute_chunked_kd_loss
    orig_compute_topk = tkd.compute_offline_topk_kd_loss
    orig_count_kd_toks = tkd._count_step_kd_tokens
    prev_disable_topk_env = os.environ.get("NEO_DISABLE_OFFLINE_TOPK")

    state_holder: Dict[str, Any] = {
        "cached_orig_logits": None,
        "in_orig_forward": False,
    }

    def _forbid_offline_topk(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("Offline top-K KD cache bypass is prohibited inside HCD/control loss override (`Astra P1-02`)!")

    def _patched_apply_parameterization(model: Any, *args: Any, **kwargs: Any) -> Any:
        peft_m = orig_apply_param(model, *args, **kwargs)
        if needs_orig and hasattr(peft_m, "disable_adapter"):
            raw_fwd = peft_m.forward

            def _wrapped_forward(*f_args: Any, **f_kwargs: Any) -> Any:
                if (
                    torch.is_grad_enabled()
                    and not state_holder["in_orig_forward"]
                    and state_holder["cached_orig_logits"] is None
                ):
                    state_holder["in_orig_forward"] = True
                    was_tr = bool(peft_m.training)
                    try:
                        peft_m.eval()
                        with torch.no_grad(), peft_m.disable_adapter():
                            o_out = raw_fwd(*f_args, **f_kwargs)
                            o_log = o_out.logits if hasattr(o_out, "logits") else o_out[0]
                            state_holder["cached_orig_logits"] = o_log.detach()
                    finally:
                        if was_tr:
                            peft_m.train()
                        state_holder["in_orig_forward"] = False
                return raw_fwd(*f_args, **f_kwargs)

            peft_m.forward = _wrapped_forward  # type: ignore[method-assign]
        return peft_m

    def _patched_count_step_kd_tokens(
        micro_batches: Sequence[Dict[str, torch.Tensor]],
        device: torch.device,
        eos_token_id: Optional[int],
        ignore_index: int = -100,
    ) -> torch.Tensor:
        local_count = 0
        for mb in micro_batches:
            lbl = mb["labels"]
            if lbl.size(1) >= 2:
                shifted = lbl[:, 1:]
                valid_m = shifted.ne(ignore_index)
                if bool(valid_m.any().item()):
                    if arm_mode == "hcd":
                        y_v = shifted[valid_m]
                        not_stop_m = torch.ones_like(y_v, dtype=torch.bool)
                        for sid in stop_set_py:
                            not_stop_m = not_stop_m & y_v.ne(sid)
                        local_count += int(not_stop_m.sum().item())
                    else:
                        # Non-HCD controls normalize KD over ALL valid tokens (`Astra R2 P1-05` fix!)
                        local_count += int(valid_m.sum().item())
        t = torch.tensor(float(local_count), dtype=torch.float32, device=device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
        return t

    def _patched_compute_chunked_kd_loss(
        student_logits: torch.Tensor,
        labels: torch.Tensor,
        teacher_logits: Optional[torch.Tensor] = None,
        *,
        teacher_labels: Optional[torch.Tensor] = None,
        objective: DistillationObjective = "skl",
        kd_ratio: float = 0.5,
        temperature: float = 1.0,
        skew_beta: float = 0.1,
        chunk_size: int = 128,
        ignore_index: int = -100,
        total_valid_tokens_in_step: Optional[float | torch.Tensor] = None,
        total_kd_tokens_in_step: Optional[float | torch.Tensor] = None,
        loss_scale: float = 1.0,
        vocab_policy: str = "strict",
        student_eos_token_id: Optional[int] = None,
        teacher_eos_token_id: Optional[int] = None,
        **extra_kw: Any,
    ) -> DistillationLossOutput:
        if (not torch.is_grad_enabled()) or (not student_logits.requires_grad):
            state_holder["cached_orig_logits"] = None
            return orig_compute_kd(
                student_logits,
                labels,
                teacher_logits=teacher_logits,
                teacher_labels=teacher_labels,
                objective=objective,
                kd_ratio=kd_ratio,
                temperature=temperature,
                skew_beta=skew_beta,
                chunk_size=chunk_size,
                ignore_index=ignore_index,
                total_valid_tokens_in_step=total_valid_tokens_in_step,
                total_kd_tokens_in_step=total_kd_tokens_in_step,
                loss_scale=loss_scale,
                vocab_policy=vocab_policy,  # type: ignore[arg-type]
                student_eos_token_id=student_eos_token_id,
                teacher_eos_token_id=teacher_eos_token_id,
                **extra_kw,
            )

        o_logits = state_holder["cached_orig_logits"]
        state_holder["cached_orig_logits"] = None
        if needs_orig and o_logits is None:
            raise RuntimeError(f"Missing cached orig_student_logits for HCD arm_mode={arm_mode!r} stop_mode={stop_mode!r}!")

        if teacher_logits is None:
            # Handle `kd_ratio == 0.0` two-channel HCD (`CE_C + L_stop`) without falling back to full-vocab CE (`Astra P1-02`)!
            if float(kd_ratio) > 0.0:
                raise RuntimeError(f"Missing teacher_logits during gradient step with kd_ratio={kd_ratio} > 0!")
            t_use = torch.zeros_like(student_logits).detach()
            eff_t_labels = None
        else:
            t_use = teacher_logits
            eff_t_labels = teacher_labels

        s_use = student_logits
        o_use = o_logits
        if s_use.size(-1) != t_use.size(-1):
            if vocab_policy != "truncate_shared":
                raise ValueError(f"Vocab mismatch student={s_use.size(-1)} vs teacher={t_use.size(-1)} under vocab_policy={vocab_policy!r}")
            v_min = min(int(s_use.size(-1)), int(t_use.size(-1)))
            s_use = s_use[..., :v_min]
            t_use = t_use[..., :v_min]
            if o_use is not None:
                o_use = o_use[..., :v_min]

        if (
            teacher_logits is not None
            and cfg.remap_teacher_eos
            and student_eos_token_id is not None
            and teacher_eos_token_id is not None
            and int(student_eos_token_id) != int(teacher_eos_token_id)
            and int(teacher_eos_token_id) < t_use.size(-1)
            and int(student_eos_token_id) < t_use.size(-1)
        ):
            t_use = remap_teacher_eos_logits(t_use, int(student_eos_token_id), int(teacher_eos_token_id))

        active_stops = tuple(sid for sid in union_stops if sid < s_use.size(-1))
        # Non-HCD controls (`standard_kd`, `jsd_0p1`, `simpleopd_mask_kl`, `c2_top10_stop_anchor`) sum KD over ALL
        # valid tokens, so their step-wide content denominator MUST be `total_valid_tokens_in_step` (`Astra v1.3 P1-01` fix!).
        step_cont_denom = total_kd_tokens_in_step if arm_mode == "hcd" else total_valid_tokens_in_step

        hcd_out = compute_hcd_or_control_loss(
            s_use,
            labels,
            t_use,
            stop_token_ids=active_stops,
            teacher_labels=eff_t_labels,
            orig_student_logits=o_use,
            arm_mode=arm_mode,
            content_objective=content_objective,
            stop_mode=stop_mode,
            mu_stop=float(mu_stop),
            skew_beta=float(skew_beta),
            kd_ratio=float(kd_ratio),
            temperature=float(temperature),
            kl_orig_coef=float(kl_orig_coef),
            chunk_size=int(chunk_size),
            ignore_index=int(ignore_index),
            shift_inputs=True,
            total_valid_tokens_in_step=total_valid_tokens_in_step,
            total_content_tokens_in_step=step_cont_denom,
            loss_scale=float(loss_scale),
        )
        logged_ce_sum, logged_kd_sum = compute_stepwide_logged_ce_and_kd_sums(
            hcd_out,
            arm_mode=arm_mode,
            kd_ratio=float(kd_ratio),
            total_valid_tokens_in_step=total_valid_tokens_in_step,
            step_cont_denom=step_cont_denom,
        )
        eff_content_loss = hcd_out.content_loss if float(kd_ratio) > 0.0 else torch.zeros_like(hcd_out.content_loss)
        return DistillationLossOutput(
            loss=hcd_out.loss,
            ce_loss=hcd_out.ce_loss,
            kd_loss=(eff_content_loss + hcd_out.stop_loss).detach(),
            valid_tokens=hcd_out.valid_tokens,
            ce_sum=logged_ce_sum,
            kd_sum=logged_kd_sum,
            kd_tokens=(hcd_out.content_tokens if arm_mode == "hcd" else hcd_out.valid_tokens),
        )

    os.environ["NEO_DISABLE_OFFLINE_TOPK"] = "1"
    tkd.apply_parameterization = _patched_apply_parameterization  # type: ignore[assignment]
    tkd.compute_chunked_kd_loss = _patched_compute_chunked_kd_loss  # type: ignore[assignment]
    tkd.compute_offline_topk_kd_loss = _forbid_offline_topk  # type: ignore[assignment]
    tkd._count_step_kd_tokens = _patched_count_step_kd_tokens  # type: ignore[assignment]
    try:
        res = tkd.run_training(cfg)
    finally:
        tkd.apply_parameterization = orig_apply_param  # type: ignore[assignment]
        tkd.compute_chunked_kd_loss = orig_compute_kd  # type: ignore[assignment]
        tkd.compute_offline_topk_kd_loss = orig_compute_topk  # type: ignore[assignment]
        tkd._count_step_kd_tokens = orig_count_kd_toks  # type: ignore[assignment]
        if prev_disable_topk_env is None:
            os.environ.pop("NEO_DISABLE_OFFLINE_TOPK", None)
        else:
            os.environ["NEO_DISABLE_OFFLINE_TOPK"] = prev_disable_topk_env

    is_main_rank = (not torch.distributed.is_available()) or (not torch.distributed.is_initialized()) or (torch.distributed.get_rank() == 0)
    if is_main_rank:
        out_d = Path(cfg.output_dir)
        w_file = out_d / "adapter_weights.safetensors"
        w_sha = compute_model_dir_weights_sha256(w_file) if w_file.is_file() else ""
        prov_out = res.get("provenance") if isinstance(res, dict) else {}
        if not isinstance(prov_out, dict):
            prov_out = {}
        w_sz_out = int(prov_out.get("world_size", 1) or 1)
        stu_w_sha_direct = compute_model_dir_weights_sha256(cfg.student_model)
        tea_w_sha_direct = compute_model_dir_weights_sha256(cfg.teacher_model) if cfg.teacher_model else ""
        stu_tok_sha_direct = compute_tokenizer_files_sha256(cfg.student_model)
        tea_tok_sha_direct = compute_tokenizer_files_sha256(cfg.teacher_model) if cfg.teacher_model else ""
        hcd_meta = {
            "run_id": cfg.run_id,
            "spec_hash": cfg.spec_hash or "",
            "weights_sha256": w_sha,
            "hcd_driver_version": HCD_DRIVER_VERSION,
            "student_model": str(cfg.student_model),
            "teacher_model": str(cfg.teacher_model or ""),
            "arm_mode": arm_mode,
            "content_objective": content_objective,
            "stop_mode": stop_mode,
            "mu_stop": float(mu_stop),
            "kl_orig_coef": float(kl_orig_coef),
            "kd_ratio": float(cfg.kd_ratio),
            "teacher_chat_prefix_align": bool(cfg.teacher_chat_prefix_align),
            "union_stop_ids": list(union_stops),
            "eos_kd_mode": str(cfg.eos_kd_mode),
            "lora_rank": int(cfg.lora_rank),
            "learning_rate": float(cfg.learning_rate),
            "seed": int(cfg.seed),
            "per_device_batch_size": int(cfg.per_device_batch_size),
            "grad_accum_steps": int(cfg.grad_accum_steps),
            "world_size": w_sz_out,
            "effective_batch_size": int(cfg.per_device_batch_size) * int(cfg.grad_accum_steps) * w_sz_out,
            "max_steps": int(res.get("completed_steps", cfg.max_steps or 0)) if isinstance(res, dict) else int(cfg.max_steps or 0),
            "samples_consumed": int(res.get("samples_consumed", 0)) if isinstance(res, dict) else 0,
            "student_weights_sha256": stu_w_sha_direct,
            "teacher_weights_sha256": tea_w_sha_direct,
            "student_tokenizer_sha256": stu_tok_sha_direct,
            "teacher_tokenizer_sha256": tea_tok_sha_direct,
        }
        cfg_dst = out_d / "hcd_arm_config.json"
        cfg_tmp = out_d / f".hcd_arm_config.json.tmp_{os.getpid()}"
        cfg_tmp.write_text(json.dumps(hcd_meta, indent=2) + "\n", encoding="utf-8")
        os.replace(str(cfg_tmp), str(cfg_dst))
    return res


def _cli_main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import sys

    from .step3_scale_crossfamily_fleet import verify_step3_preregistration_binding

    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" not in raw:
        raise ValueError("Usage: python -m neo_modern.hcd [--arm_mode hcd ...] -- <train_kd args>")
    sep = raw.index("--")
    own_argv, tkd_argv = raw[:sep], raw[sep + 1 :]

    p = argparse.ArgumentParser(description="HCD & Stop-Shift Control Wrapper over Locked train_kd.py")
    p.add_argument("--arm_mode", default="hcd", choices=["hcd", "standard_kd", "jsd_0p1", "simpleopd_mask_kl", "c2_top10_stop_anchor"])
    p.add_argument("--content_objective", default="skl", choices=["fkl", "rkl", "skl", "jsd"])
    p.add_argument("--stop_mode", default="keep", choices=["keep", "label", "mix", "free"])
    p.add_argument("--mu_stop", type=float, default=1.0)
    p.add_argument("--kl_orig_coef", type=float, default=0.5)
    args = p.parse_args(own_argv)

    verify_step3_preregistration_binding()
    run_train_kd_with_hcd_loss_override(
        tkd_argv,
        arm_mode=args.arm_mode,  # type: ignore[arg-type]
        content_objective=args.content_objective,  # type: ignore[arg-type]
        stop_mode=args.stop_mode,  # type: ignore[arg-type]
        mu_stop=args.mu_stop,
        kl_orig_coef=args.kl_orig_coef,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
