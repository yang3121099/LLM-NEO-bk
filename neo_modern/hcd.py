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

from .losses import DistillationObjective, _compute_token_divergence, _safe_p_log_ratio, _zero_loss_like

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

    # Per-sample (`row b`) supervised token equality verification (`Astra R2 #7`: blocks cross-sample shift masking bugs!)
    if teacher_labels is not None:
        for b_idx in range(lbl_shift.size(0)):
            ys_b = lbl_shift[b_idx][lbl_shift[b_idx].ne(ignore_index)]
            yt_b = tlbl_shift[b_idx][tlbl_shift[b_idx].ne(ignore_index)]
            if ys_b.numel() != yt_b.numel() or not bool(torch.equal(ys_b, yt_b)):
                raise ValueError(
                    f"Per-sample supervised response mismatch on batch row {b_idx}: "
                    f"student_len={ys_b.numel()} vs teacher_len={yt_b.numel()}!"
                )

    vocab_n = s_shift.size(-1)
    partition = build_vocab_stop_partition(vocab_n, stop_token_ids, device=s_shift.device)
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
        )

    temp = float(temperature)
    t2 = temp * temp

    content_sum = torch.zeros((), dtype=torch.float32, device=s_shift.device)
    stop_sum = torch.zeros((), dtype=torch.float32, device=s_shift.device)
    ce_sum = torch.zeros((), dtype=torch.float32, device=s_shift.device)
    n_content_total = 0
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

        if kd_ratio < 1.0:
            ce_sum = ce_sum + F.cross_entropy(s_chunk, y_chunk, reduction="sum")

        s_scaled = s_chunk / temp
        t_scaled = t_chunk / temp
        o_scaled = (o_chunk / temp) if o_chunk is not None else None

        log_h_s, log_1m_h_s, log_qs_stop, log_qs_cont = compute_exact_stop_continue_logprobs(s_scaled, partition)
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

    denom_valid = float(max(n_valid, 1))
    denom_cont = float(max(n_content_total, 1))
    content_mean = content_sum / denom_cont if n_content_total > 0 else _zero_loss_like(student_logits)
    stop_mean = stop_sum / denom_valid
    kd_combined = content_mean + stop_mean
    ce_mean = ce_sum / denom_valid

    if kd_ratio >= 1.0:
        total_loss = kd_combined
    elif kd_ratio <= 0.0:
        total_loss = ce_mean + _zero_loss_like(student_logits)
    else:
        total_loss = (1.0 - kd_ratio) * ce_mean + kd_ratio * kd_combined

    return HcdLossOutput(
        loss=total_loss,
        content_loss=content_mean.detach(),
        stop_loss=stop_mean.detach(),
        ce_loss=ce_mean.detach(),
        valid_tokens=n_valid,
        content_tokens=n_content_total,
        mean_student_stop_hazard=sum_h_s / denom_valid,
        mean_teacher_stop_hazard=sum_h_t / denom_valid,
        mean_orig_stop_hazard=(sum_h_0 / denom_valid) if orig_student_logits is not None else 0.0,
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
        # Compute log_softmax in FP64 then cast to FP32 so V=151,936 normalization stays within <1e-5
        out_self64 = F.log_softmax(zc_centered.double(), dim=-1)
        out_self = out_self64.to(torch.float32)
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
