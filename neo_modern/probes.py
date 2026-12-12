"""Unbiased geometric, spectral, and generation-health diagnostic probes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


@torch.no_grad()
def map_relative_layers(
    n_student_blocks: int,
    n_teacher_blocks: int,
    fractions: Sequence[float] = (0.25, 0.50, 0.75, 1.00),
) -> List[Tuple[int, int]]:
    """
    Map relative transformer block depths (excluding layer 0 embeddings) between student and teacher.

    Hidden state tuples from HF models have length `L + 1`, where index 0 is token embeddings
    and indices `1..L` are transformer block outputs. Returns `[(s_idx, t_idx), ...]`.
    """
    if n_student_blocks <= 0 or n_teacher_blocks <= 0:
        raise ValueError("n_student_blocks and n_teacher_blocks must be positive.")
    pairs: List[Tuple[int, int]] = []
    seen = set()
    for frac in fractions:
        f = min(max(float(frac), 1e-6), 1.0)
        s_idx = min(max(int(round(f * n_student_blocks)), 1), n_student_blocks)
        t_idx = min(max(int(round((s_idx / n_student_blocks) * n_teacher_blocks)), 1), n_teacher_blocks)
        if (s_idx, t_idx) not in seen:
            pairs.append((s_idx, t_idx))
            seen.add((s_idx, t_idx))
    return pairs


@torch.no_grad()
def extract_valid_token_hidden_states(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    shift_inputs: bool = True,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """
    Extract paired valid-token representations `[N_valid, D]` plus per-sequence blocks for bootstrap.

    Aligns with CausalLM next-token prediction (`hidden[:, :-1, :]` vs `labels[:, 1:]`) when `shift_inputs=True`.
    """
    if shift_inputs:
        h = hidden[:, :-1, :]
        lbl = labels[:, 1:]
    else:
        h = hidden
        lbl = labels
    mask = lbl.ne(ignore_index)
    per_seq: List[torch.Tensor] = []
    for b in range(h.size(0)):
        if mask[b].any():
            per_seq.append(h[b][mask[b]].detach())
    if not per_seq:
        return h.new_zeros((0, h.size(-1))), []
    return torch.cat(per_seq, dim=0), per_seq


@torch.no_grad()
def debiased_linear_cka_feature(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Feature-space Song et al. / Kornblith et al. debiased linear CKA: O(n * (d_S^2 + d_T^2 + d_S*d_T)).

    Computed strictly in float64 with autocast disabled. Returns NaN when n < 4 or self-HSIC <= eps.
    Negative unbiased estimates near zero are preserved (never clamped) to retain unbiasedness.
    """
    if X.ndim != 2 or Y.ndim != 2 or X.size(0) != Y.size(0):
        raise ValueError(f"Expected matching 2D matrices [N, dS] and [N, dT], got {X.shape} and {Y.shape}.")
    n = X.size(0)
    if n < 4:
        return torch.tensor(float("nan"), dtype=torch.float64, device=X.device)

    with torch.amp.autocast(device_type=X.device.type, enabled=False):
        X64 = X.detach().to(torch.float64)
        Y64 = Y.detach().to(torch.float64)
        Xc = X64 - X64.mean(dim=0, keepdim=True)
        Yc = Y64 - Y64.mean(dim=0, keepdim=True)

        a = (Xc * Xc).sum(dim=1)
        b = (Yc * Yc).sum(dim=1)
        sum_a = a.sum()
        sum_b = b.sum()

        def u_hsic(A: torch.Tensor, B: torch.Tensor, na: torch.Tensor, nb: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor) -> torch.Tensor:
            frob_sq = ((A.T @ B) ** 2).sum()
            return frob_sq - (float(n) / float(n - 2)) * torch.dot(na, nb) + (sa * sb) / float((n - 1) * (n - 2))

        u_xy = u_hsic(Xc, Yc, a, b, sum_a, sum_b)
        u_xx = u_hsic(Xc, Xc, a, a, sum_a, sum_a)
        u_yy = u_hsic(Yc, Yc, b, b, sum_b, sum_b)

        if not torch.isfinite(u_xx) or not torch.isfinite(u_yy) or u_xx <= eps or u_yy <= eps:
            return torch.tensor(float("nan"), dtype=torch.float64, device=X.device)
        return u_xy / torch.sqrt(u_xx * u_yy)


@torch.no_grad()
def _u_center_gram(gram: torch.Tensor) -> torch.Tensor:
    """Apply U-centering to a symmetric Gram matrix [N, N] with zeroed diagonal."""
    n = gram.size(0)
    K = gram.clone()
    K.fill_diagonal_(0.0)
    row_sum = K.sum(dim=1, keepdim=True)
    total = row_sum.sum()
    K_hat = K - row_sum / float(n - 2) - row_sum.T / float(n - 2) + total / float((n - 1) * (n - 2))
    K_hat.fill_diagonal_(0.0)
    return K_hat


@torch.no_grad()
def debiased_linear_cka_gram(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Gram-space U-centered debiased linear CKA: O(n^2 * (d_S + d_T)).

    Algebraically identical to `debiased_linear_cka_feature` and faster whenever n <= max(d_S, d_T).
    """
    if X.ndim != 2 or Y.ndim != 2 or X.size(0) != Y.size(0):
        raise ValueError(f"Expected matching 2D matrices [N, dS] and [N, dT], got {X.shape} and {Y.shape}.")
    n = X.size(0)
    if n < 4:
        return torch.tensor(float("nan"), dtype=torch.float64, device=X.device)

    with torch.amp.autocast(device_type=X.device.type, enabled=False):
        X64 = X.detach().to(torch.float64)
        Y64 = Y.detach().to(torch.float64)
        K_hat = _u_center_gram(X64 @ X64.T)
        L_hat = _u_center_gram(Y64 @ Y64.T)
        u_xy = (K_hat * L_hat).sum()
        u_xx = (K_hat * K_hat).sum()
        u_yy = (L_hat * L_hat).sum()

        if not torch.isfinite(u_xx) or not torch.isfinite(u_yy) or u_xx <= eps or u_yy <= eps:
            return torch.tensor(float("nan"), dtype=torch.float64, device=X.device)
        return u_xy / torch.sqrt(u_xx * u_yy)


@torch.no_grad()
def debiased_linear_cka(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute exact debiased linear CKA, automatically choosing Gram vs feature space by N vs max(d_S, d_T)."""
    if X.size(0) <= max(X.size(1), Y.size(1)):
        return debiased_linear_cka_gram(X, Y, eps=eps)
    return debiased_linear_cka_feature(X, Y, eps=eps)


@torch.no_grad()
def block_bootstrap_cka(
    seq_blocks_x: Sequence[torch.Tensor],
    seq_blocks_y: Sequence[torch.Tensor],
    *,
    num_resamples: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """
    Sequence-level block bootstrap for debiased linear CKA to account for within-sequence token autocorrelation.
    """
    if len(seq_blocks_x) != len(seq_blocks_y):
        raise ValueError("seq_blocks_x and seq_blocks_y must have the same number of sequences.")
    num_seqs = len(seq_blocks_x)
    if num_seqs == 0:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan")}

    X_all = torch.cat(list(seq_blocks_x), dim=0)
    Y_all = torch.cat(list(seq_blocks_y), dim=0)
    point = float(debiased_linear_cka(X_all, Y_all).item())
    if num_seqs < 2 or num_resamples <= 0:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan")}

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    boot_vals: List[float] = []
    for _ in range(num_resamples):
        idx = torch.randint(0, num_seqs, (num_seqs,), generator=gen).tolist()
        xb = torch.cat([seq_blocks_x[i] for i in idx], dim=0)
        yb = torch.cat([seq_blocks_y[i] for i in idx], dim=0)
        val = float(debiased_linear_cka(xb, yb).item())
        if math.isfinite(val):
            boot_vals.append(val)

    if len(boot_vals) < 2:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan")}

    t = torch.tensor(boot_vals, dtype=torch.float64)
    q_low = float(torch.quantile(t, alpha / 2.0).item())
    q_high = float(torch.quantile(t, 1.0 - alpha / 2.0).item())
    return {
        "point": point,
        "ci_low": q_low,
        "ci_high": q_high,
        "std": float(t.std(unbiased=True).item()),
    }


@dataclass
class SpectralDeltaStats:
    """Singular-spectrum and intruder-dimension summary for a weight update Delta_W."""

    frobenius_norm: float
    spectral_norm: float
    stable_rank: float
    effective_rank: float
    energy_effective_rank: float
    top_base_subspace_energy_ratio: Optional[float] = None
    intruder_min_max_cos: Optional[float] = None
    intruder_mean_max_cos: Optional[float] = None
    intruder_count: Optional[int] = None


@torch.no_grad()
def compute_weight_delta_spectrum(
    delta_w: torch.Tensor,
    base_w: Optional[torch.Tensor] = None,
    *,
    top_k: int = 16,
    intruder_cos_threshold: float = 0.5,
    eps: float = 1e-12,
) -> SpectralDeltaStats:
    """
    Analyze the singular spectrum of Delta_W in fp32, plus optional base-subspace & intruder alignment.

    `effective_rank` implements Roy & Vetterli (2007): exp(-sum(p_i * ln(p_i))), where p_i = sigma_i / sum(sigma).
    """
    with torch.amp.autocast(device_type=delta_w.device.type, enabled=False):
        dw = delta_w.detach().to(torch.float32)
        s = torch.linalg.svdvals(dw)
        frob_sq = float((s * s).sum().item())
        frob = math.sqrt(frob_sq)
        spec = float(s[0].item()) if s.numel() > 0 else 0.0
        stable_rank = frob_sq / (spec * spec + eps) if spec > 0.0 else 0.0

        s_sum = float(s.sum().item())
        if s_sum > eps:
            p = (s / s_sum).clamp_min(1e-30)
            valid = s > (eps * spec)
            ent = -float((p[valid] * torch.log(p[valid])).sum().item())
            erank = math.exp(ent)

            p2 = ((s * s) / (frob_sq + eps)).clamp_min(1e-30)
            ent2 = -float((p2[valid] * torch.log(p2[valid])).sum().item())
            erank_energy = math.exp(ent2)
        else:
            erank = 0.0
            erank_energy = 0.0

        subspace_energy_ratio: Optional[float] = None
        intruder_min: Optional[float] = None
        intruder_mean: Optional[float] = None
        intruder_count: Optional[int] = None

        if base_w is not None:
            w0 = base_w.detach().to(torch.float32)
            u0, _, _ = torch.linalg.svd(w0, full_matrices=False)
            k_eff = min(top_k, u0.size(1))
            u0_k = u0[:, :k_eff]
            proj_energy = float(((u0_k.T @ dw) ** 2).sum().item())
            subspace_energy_ratio = proj_energy / (frob_sq + eps) if frob_sq > eps else 0.0

            w1 = w0 + dw
            u1, _, _ = torch.linalg.svd(w1, full_matrices=False)
            u1_k = u1[:, :k_eff]
            cos_mat = torch.abs(u1_k.T @ u0_k)
            max_cos = cos_mat.max(dim=1).values
            intruder_min = float(max_cos.min().item())
            intruder_mean = float(max_cos.mean().item())
            intruder_count = int((max_cos < intruder_cos_threshold).sum().item())

        return SpectralDeltaStats(
            frobenius_norm=frob,
            spectral_norm=spec,
            stable_rank=stable_rank,
            effective_rank=erank,
            energy_effective_rank=erank_energy,
            top_base_subspace_energy_ratio=subspace_energy_ratio,
            intruder_min_max_cos=intruder_min,
            intruder_mean_max_cos=intruder_mean,
            intruder_count=intruder_count,
        )


@dataclass
class HorizonHealthStats:
    """Generation horizon, EOS termination, repetition, and format-parsing health metrics."""

    count: int
    length_mean: float
    length_median: float
    length_p90: float
    length_max: int
    eos_stop_rate: float
    max_tokens_truncation_rate: float
    empty_rate: float
    repetition_loop_rate: float
    parse_failure_rate: float


def _has_repetition_loop(text: str, ngram_chars: int = 32, min_repeats: int = 3) -> bool:
    """Detect degenerate tail repetition loops where a character block repeats >= min_repeats times."""
    stripped = text.strip()
    if len(stripped) < ngram_chars * min_repeats:
        return False
    tail = stripped[-(ngram_chars * min_repeats) :]
    unit = tail[-ngram_chars:]
    return tail.count(unit) >= min_repeats


def compute_horizon_and_format_health(records: Sequence[Dict[str, Any]]) -> HorizonHealthStats:
    """
    Summarize generation horizon and format health without conflating formatting collapse with knowledge loss.

    Expected optional keys per record:
      - `num_tokens` (int)
      - `text` (str)
      - `finish_reason` ("stop" | "length") or `ended_with_eos` (bool)
      - `parsed_answer` (Any; None counts as parse failure)
    """
    n = len(records)
    if n == 0:
        return HorizonHealthStats(0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)

    lengths: List[int] = []
    eos_hits = 0
    trunc_hits = 0
    empty_hits = 0
    rep_hits = 0
    parse_fails = 0

    for rec in records:
        text = str(rec.get("text", ""))
        tok_len = int(rec.get("num_tokens", len(text.split())))
        lengths.append(tok_len)

        finish_reason = rec.get("finish_reason")
        ended_eos = rec.get("ended_with_eos")
        if ended_eos is True or finish_reason == "stop":
            eos_hits += 1
        if finish_reason == "length" or ended_eos is False:
            trunc_hits += 1

        if not text.strip():
            empty_hits += 1
        elif _has_repetition_loop(text):
            rep_hits += 1

        if rec.get("parsed_answer") is None:
            parse_fails += 1

    sorted_lens = sorted(lengths)
    mid = n // 2
    median = float(sorted_lens[mid]) if n % 2 == 1 else 0.5 * (sorted_lens[mid - 1] + sorted_lens[mid])
    p90_idx = min(n - 1, int(math.floor(0.90 * (n - 1))))

    return HorizonHealthStats(
        count=n,
        length_mean=sum(lengths) / float(n),
        length_median=median,
        length_p90=float(sorted_lens[p90_idx]),
        length_max=max(lengths),
        eos_stop_rate=eos_hits / float(n),
        max_tokens_truncation_rate=trunc_hits / float(n),
        empty_rate=empty_hits / float(n),
        repetition_loop_rate=rep_hits / float(n),
        parse_failure_rate=parse_fails / float(n),
    )
