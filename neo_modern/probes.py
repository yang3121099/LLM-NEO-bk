"""Unbiased geometric, spectral, and generation-health diagnostic probes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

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
    Extract paired valid-token representations `[N_valid, D]` plus per-sequence blocks for bootstrap/jackknife.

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


def _relative_hsic_floor(centered_sq_sum: torch.Tensor, n: int, eps: float) -> float:
    """Scale-aware floor for self-HSIC to handle small activation magnitudes without false NaN."""
    mean_var_sq = float((centered_sq_sum / float(max(n, 1))).item()) ** 2
    return max(eps * mean_var_sq, 1e-30)


def _fast_fp64_device(preferred: torch.device) -> torch.device:
    """Keep batched float64 CKA Gram on CUDA (1.6 TFLOPs = <0.9s even at 1/64 FP64 rate, avoiding multi-worker CPU OpenMP spinlock thrashing and 0% GPU SM stalls)."""
    return preferred


@torch.no_grad()
def debiased_linear_cka_feature(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Feature-space Song et al. / Kornblith et al. debiased linear CKA: O(n * (d_S^2 + d_T^2 + d_S*d_T)).

    Computed strictly in float64 with autocast disabled. Returns NaN when n < 4 or self-HSIC <= relative floor.
    Negative unbiased estimates near zero are preserved (never clamped) to retain unbiasedness.
    """
    if X.ndim != 2 or Y.ndim != 2 or X.size(0) != Y.size(0):
        raise ValueError(f"Expected matching 2D matrices [N, dS] and [N, dT], got {X.shape} and {Y.shape}.")
    n = X.size(0)
    if n < 4:
        return torch.tensor(float("nan"), dtype=torch.float64, device=X.device)

    c_dev = _fast_fp64_device(X.device)
    with torch.amp.autocast(device_type=c_dev.type, enabled=False):
        X64 = X.detach().to(device=c_dev, dtype=torch.float64)
        Y64 = Y.detach().to(device=c_dev, dtype=torch.float64)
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

        floor_x = _relative_hsic_floor(sum_a, n, eps)
        floor_y = _relative_hsic_floor(sum_b, n, eps)
        if not torch.isfinite(u_xx) or not torch.isfinite(u_yy) or u_xx <= floor_x or u_yy <= floor_y:
            return torch.tensor(float("nan"), dtype=torch.float64, device=X.device)
        return (u_xy / torch.sqrt(u_xx * u_yy)).to(device=X.device)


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

    c_dev = _fast_fp64_device(X.device)
    with torch.amp.autocast(device_type=c_dev.type, enabled=False):
        X64 = X.detach().to(device=c_dev, dtype=torch.float64)
        Y64 = Y.detach().to(device=c_dev, dtype=torch.float64)
        Xc = X64 - X64.mean(dim=0, keepdim=True)
        Yc = Y64 - Y64.mean(dim=0, keepdim=True)
        K_hat = _u_center_gram(Xc @ Xc.T)
        L_hat = _u_center_gram(Yc @ Yc.T)
        u_xy = (K_hat * L_hat).sum()
        u_xx = (K_hat * K_hat).sum()
        u_yy = (L_hat * L_hat).sum()

        floor_x = _relative_hsic_floor((Xc * Xc).sum(), n, eps)
        floor_y = _relative_hsic_floor((Yc * Yc).sum(), n, eps)
        if not torch.isfinite(u_xx) or not torch.isfinite(u_yy) or u_xx <= floor_x or u_yy <= floor_y:
            return torch.tensor(float("nan"), dtype=torch.float64, device=X.device)
        return (u_xy / torch.sqrt(u_xx * u_yy)).to(device=X.device)


@torch.no_grad()
def debiased_linear_cka(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute exact debiased linear CKA, automatically choosing Gram vs feature space by N vs max(d_S, d_T)."""
    if X.size(0) <= max(X.size(1), Y.size(1)):
        return debiased_linear_cka_gram(X, Y, eps=eps)
    return debiased_linear_cka_feature(X, Y, eps=eps)


@torch.no_grad()
def _jackknife_cka_sufficient_stats(
    seq_blocks_x: Sequence[torch.Tensor],
    seq_blocks_y: Sequence[torch.Tensor],
    *,
    eps: float = 1e-12,
    alpha: float = 0.05,
    compute_device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """
    Exact algebraic delete-1 sequence jackknife for debiased linear CKA via block sufficient statistics.

    Computes global Gram/moment matrices once and evaluates every leave-one-out fold in O(L_k * d^2)
    without concatenating or recomputing full [N, d] matrices, preserving bit-level equivalence (< 1e-11).
    """
    num_seqs = len(seq_blocks_x)
    if num_seqs == 0:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan")}

    dev = compute_device
    if dev is None:
        dev = _fast_fp64_device(torch.device("cuda")) if torch.cuda.is_available() else torch.device("cpu")

    def _run_on_device(d: torch.device) -> Dict[str, float]:
        d_s = seq_blocks_x[0].size(1)
        d_t = seq_blocks_y[0].size(1)

        with torch.amp.autocast(device_type=d.type, enabled=False):
            S_x_tot = torch.zeros(d_s, dtype=torch.float64, device=d)
            S_y_tot = torch.zeros(d_t, dtype=torch.float64, device=d)
            u_x3_tot = torch.zeros(d_s, dtype=torch.float64, device=d)
            u_y3_tot = torch.zeros(d_t, dtype=torch.float64, device=d)
            u_x2y_tot = torch.zeros(d_t, dtype=torch.float64, device=d)
            u_y2x_tot = torch.zeros(d_s, dtype=torch.float64, device=d)

            n_tot = 0
            tau_x_tot = 0.0
            tau_y_tot = 0.0
            c_xx_tot = 0.0
            c_yy_tot = 0.0
            c_xy_tot = 0.0

            b_stats: List[Dict[str, Any]] = []
            non_empty_x: List[torch.Tensor] = []
            non_empty_y: List[torch.Tensor] = []
            max_dim = max(d_s, d_t)

            # Pass 1: accumulate per-block vector sufficient stats; cache float64 blocks on `d`
            for xb_raw, yb_raw in zip(seq_blocks_x, seq_blocks_y):
                nb = xb_raw.size(0)
                if nb != yb_raw.size(0):
                    raise ValueError("Mismatched block lengths in seq_blocks_x and seq_blocks_y.")
                if nb == 0:
                    b_stats.append({"n": 0})
                    continue

                xb = xb_raw.detach().to(device=d, dtype=torch.float64)
                yb = yb_raw.detach().to(device=d, dtype=torch.float64)
                non_empty_x.append(xb)
                non_empty_y.append(yb)

                rx = (xb * xb).sum(dim=1)
                ry = (yb * yb).sum(dim=1)

                sx_b = xb.sum(dim=0)
                sy_b = yb.sum(dim=0)
                ux3_b = rx @ xb
                uy3_b = ry @ yb
                ux2y_b = rx @ yb
                uy2x_b = ry @ xb

                tx_b = float(rx.sum().item())
                ty_b = float(ry.sum().item())
                cxx_b = float((rx * rx).sum().item())
                cyy_b = float((ry * ry).sum().item())
                cxy_b = float((rx * ry).sum().item())

                if nb <= max_dim:
                    kx = xb @ xb.T
                    ky = yb @ yb.T
                    n2_xx_b = float((kx * kx).sum().item())
                    n2_yy_b = float((ky * ky).sum().item())
                    n2_xy_b = float((kx * ky).sum().item())
                else:
                    n2_xx_b = float(((xb.T @ xb) ** 2).sum().item())
                    n2_yy_b = float(((yb.T @ yb) ** 2).sum().item())
                    n2_xy_b = float(((xb.T @ yb) ** 2).sum().item())

                S_x_tot.add_(sx_b)
                S_y_tot.add_(sy_b)
                u_x3_tot.add_(ux3_b)
                u_y3_tot.add_(uy3_b)
                u_x2y_tot.add_(ux2y_b)
                u_y2x_tot.add_(uy2x_b)

                n_tot += nb
                tau_x_tot += tx_b
                tau_y_tot += ty_b
                c_xx_tot += cxx_b
                c_yy_tot += cyy_b
                c_xy_tot += cxy_b

                b_stats.append(
                    {
                        "n": nb,
                        "xb": xb,
                        "yb": yb,
                        "sx": sx_b,
                        "sy": sy_b,
                        "ux3": ux3_b,
                        "uy3": uy3_b,
                        "ux2y": ux2y_b,
                        "uy2x": uy2x_b,
                        "tx": tx_b,
                        "ty": ty_b,
                        "cxx": cxx_b,
                        "cyy": cyy_b,
                        "cxy": cxy_b,
                        "n2_xx": n2_xx_b,
                        "n2_yy": n2_yy_b,
                        "n2_xy": n2_xy_b,
                    }
                )

            if non_empty_x:
                X_cat = torch.cat(non_empty_x, dim=0)
                Y_cat = torch.cat(non_empty_y, dim=0)
                G_xx_tot = X_cat.T @ X_cat
                G_yy_tot = Y_cat.T @ Y_cat
                G_xy_tot = X_cat.T @ Y_cat
            else:
                G_xx_tot = torch.zeros((d_s, d_s), dtype=torch.float64, device=d)
                G_yy_tot = torch.zeros((d_t, d_t), dtype=torch.float64, device=d)
                G_xy_tot = torch.zeros((d_s, d_t), dtype=torch.float64, device=d)

            norm2_Gxx = float((G_xx_tot * G_xx_tot).sum().item())
            norm2_Gyy = float((G_yy_tot * G_yy_tot).sum().item())
            norm2_Gxy = float((G_xy_tot * G_xy_tot).sum().item())

            def _eval_fold(k_idx: Optional[int]) -> float:
                if k_idx is None or b_stats[k_idx]["n"] == 0:
                    n = n_tot
                    if n < 4:
                        return float("nan")
                    sx, sy = S_x_tot, S_y_tot
                    ux3, uy3 = u_x3_tot, u_y3_tot
                    ux2y, uy2x = u_x2y_tot, u_y2x_tot
                    tx, ty = tau_x_tot, tau_y_tot
                    cxx, cyy, cxy = c_xx_tot, c_yy_tot, c_xy_tot
                    n2_xx_b = n2_yy_b = n2_xy_b = 0.0
                    d_xx_b = d_yy_b = d_xy_b = 0.0
                    xb = yb = None
                else:
                    bs = b_stats[k_idx]
                    n = n_tot - bs["n"]
                    if n < 4:
                        return float("nan")
                    sx = S_x_tot - bs["sx"]
                    sy = S_y_tot - bs["sy"]
                    ux3 = u_x3_tot - bs["ux3"]
                    uy3 = u_y3_tot - bs["uy3"]
                    ux2y = u_x2y_tot - bs["ux2y"]
                    uy2x = u_y2x_tot - bs["uy2x"]
                    tx = tau_x_tot - bs["tx"]
                    ty = tau_y_tot - bs["ty"]
                    cxx = c_xx_tot - bs["cxx"]
                    cyy = c_yy_tot - bs["cyy"]
                    cxy = c_xy_tot - bs["cxy"]
                    n2_xx_b = bs["n2_xx"]
                    n2_yy_b = bs["n2_yy"]
                    n2_xy_b = bs["n2_xy"]
                    xb = bs["xb"]
                    yb = bs["yb"]
                    d_xx_b = float(((xb @ G_xx_tot) * xb).sum().item())
                    d_yy_b = float(((yb @ G_yy_tot) * yb).sum().item())
                    d_xy_b = float(((xb @ G_xy_tot) * yb).sum().item())

                n_f = float(n)
                mu_x = sx / n_f
                mu_y = sy / n_f
                m2_x = float((mu_x * mu_x).sum().item())
                m2_y = float((mu_y * mu_y).sum().item())

                sum_a = tx - n_f * m2_x
                sum_b = ty - n_f * m2_y

                mx_Gxx_mx = float((mu_x @ (G_xx_tot @ mu_x)).item())
                my_Gyy_my = float((mu_y @ (G_yy_tot @ mu_y)).item())
                mx_Gxy_my = float((mu_x @ (G_xy_tot @ mu_y)).item())

                if xb is not None and yb is not None:
                    xk_mx = xb @ mu_x
                    yk_my = yb @ mu_y
                    blk_mx2 = float((xk_mx * xk_mx).sum().item())
                    blk_my2 = float((yk_my * yk_my).sum().item())
                    blk_mxmy = float((xk_mx * yk_my).sum().item())
                else:
                    blk_mx2 = blk_my2 = blk_mxmy = 0.0

                mx_Gxx_fold_mx = mx_Gxx_mx - blk_mx2
                my_Gyy_fold_my = my_Gyy_my - blk_my2
                mx_Gxy_fold_my = mx_Gxy_my - blk_mxmy

                frob_xy = (
                    norm2_Gxy
                    + n2_xy_b
                    + (n_f * n_f) * m2_x * m2_y
                    - 2.0 * d_xy_b
                    - 2.0 * n_f * mx_Gxy_my
                    + 2.0 * n_f * blk_mxmy
                )
                frob_xx = (
                    norm2_Gxx
                    + n2_xx_b
                    + (n_f * n_f) * m2_x * m2_x
                    - 2.0 * d_xx_b
                    - 2.0 * n_f * mx_Gxx_mx
                    + 2.0 * n_f * blk_mx2
                )
                frob_yy = (
                    norm2_Gyy
                    + n2_yy_b
                    + (n_f * n_f) * m2_y * m2_y
                    - 2.0 * d_yy_b
                    - 2.0 * n_f * my_Gyy_my
                    + 2.0 * n_f * blk_my2
                )

                dot_ab = (
                    cxy
                    - 2.0 * float((mu_y * ux2y).sum().item())
                    + m2_y * tx
                    - 2.0 * float((mu_x * uy2x).sum().item())
                    + 4.0 * mx_Gxy_fold_my
                    + m2_x * ty
                    - 3.0 * n_f * m2_x * m2_y
                )
                dot_aa = (
                    cxx
                    - 4.0 * float((mu_x * ux3).sum().item())
                    + 2.0 * m2_x * tx
                    + 4.0 * mx_Gxx_fold_mx
                    - 3.0 * n_f * m2_x * m2_x
                )
                dot_bb = (
                    cyy
                    - 4.0 * float((mu_y * uy3).sum().item())
                    + 2.0 * m2_y * ty
                    + 4.0 * my_Gyy_fold_my
                    - 3.0 * n_f * m2_y * m2_y
                )

                u_xy = frob_xy - (n_f / (n_f - 2.0)) * dot_ab + (sum_a * sum_b) / ((n_f - 1.0) * (n_f - 2.0))
                u_xx = frob_xx - (n_f / (n_f - 2.0)) * dot_aa + (sum_a * sum_a) / ((n_f - 1.0) * (n_f - 2.0))
                u_yy = frob_yy - (n_f / (n_f - 2.0)) * dot_bb + (sum_b * sum_b) / ((n_f - 1.0) * (n_f - 2.0))

                mean_var_x = max(sum_a, 0.0) / max(n, 1)
                mean_var_y = max(sum_b, 0.0) / max(n, 1)
                floor_x = max(eps * (mean_var_x * mean_var_x), 1e-30)
                floor_y = max(eps * (mean_var_y * mean_var_y), 1e-30)
                if not math.isfinite(u_xx) or not math.isfinite(u_yy) or u_xx <= floor_x or u_yy <= floor_y:
                    return float("nan")
                return u_xy / math.sqrt(u_xx * u_yy)

            point = _eval_fold(None)
            if num_seqs < 2 or not math.isfinite(point):
                return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan")}

            loo_vals: List[float] = []
            for leave_out in range(num_seqs):
                val = _eval_fold(leave_out)
                if math.isfinite(val):
                    loo_vals.append(val)
            if len(loo_vals) < 2:
                return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan")}
            t = torch.tensor(loo_vals, dtype=torch.float64)
            mean_loo = t.mean()
            se = float(torch.sqrt(((len(loo_vals) - 1.0) / float(len(loo_vals))) * ((t - mean_loo) ** 2).sum()).item())
            z = 1.959963984540054 if abs(alpha - 0.05) < 1e-6 else 1.96
            return {
                "point": point,
                "ci_low": point - z * se,
                "ci_high": point + z * se,
                "std": se,
            }

    if dev.type == "cuda":
        try:
            return _run_on_device(dev)
        except torch.OutOfMemoryError:
            return _run_on_device(torch.device("cpu"))
        finally:
            torch.cuda.empty_cache()
    return _run_on_device(torch.device("cpu"))


@torch.no_grad()
def block_bootstrap_cka(
    seq_blocks_x: Sequence[torch.Tensor],
    seq_blocks_y: Sequence[torch.Tensor],
    *,
    num_resamples: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
    method: Literal["jackknife", "subsample"] = "jackknife",
) -> Dict[str, float]:
    """
    Sequence-level uncertainty quantification for debiased linear CKA.

    Uses delete-1 sequence jackknife (default, accelerated via exact additive sufficient statistics)
    or without-replacement m-out-of-n subsampling rather than with-replacement bootstrap, because
    duplicate sequences artificially inflate U-statistic cross-terms.
    """
    if len(seq_blocks_x) != len(seq_blocks_y):
        raise ValueError("seq_blocks_x and seq_blocks_y must have the same number of sequences.")
    num_seqs = len(seq_blocks_x)
    if num_seqs == 0:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan")}

    if method == "jackknife":
        return _jackknife_cka_sufficient_stats(seq_blocks_x, seq_blocks_y, alpha=alpha)

    X_all = torch.cat(list(seq_blocks_x), dim=0)
    Y_all = torch.cat(list(seq_blocks_y), dim=0)
    point = float(debiased_linear_cka(X_all, Y_all).item())
    if num_seqs < 2 or not math.isfinite(point):
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan")}

    # Without-replacement subsampling (m = max(2, floor(0.8 * S)))
    m_sub = max(2, int(math.floor(0.8 * num_seqs)))
    if m_sub >= num_seqs:
        m_sub = max(2, num_seqs - 1)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    sub_vals: List[float] = []
    for _ in range(max(1, num_resamples)):
        perm = torch.randperm(num_seqs, generator=gen)[:m_sub].tolist()
        xb = torch.cat([seq_blocks_x[i] for i in perm], dim=0)
        yb = torch.cat([seq_blocks_y[i] for i in perm], dim=0)
        val = float(debiased_linear_cka(xb, yb).item())
        if math.isfinite(val):
            sub_vals.append(val)

    if len(sub_vals) < 2:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan")}
    t = torch.tensor(sub_vals, dtype=torch.float64)
    return {
        "point": point,
        "ci_low": float(torch.quantile(t, alpha / 2.0).item()),
        "ci_high": float(torch.quantile(t, 1.0 - alpha / 2.0).item()),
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
    base_compare_k: Optional[int] = None,
    intruder_cos_threshold: float = 0.5,
    eps: float = 1e-12,
) -> SpectralDeltaStats:
    """
    Analyze the singular spectrum of Delta_W in fp32, plus base-subspace & intruder alignment.

    By default (`base_compare_k=None`), compares top-k singular vectors of `W_0 + Delta_W` against ALL
    pre-trained singular vectors of `W_0` (per Shuttleworth et al. / Xie 2026) to avoid false intruder positives.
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
            u0_cmp = u0[:, : min(base_compare_k, u0.size(1))] if base_compare_k is not None else u0
            cos_mat = torch.abs(u1_k.T @ u0_cmp)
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
    """Generation horizon, mutually exclusive termination split, repetition, and format-parsing metrics."""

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
    natural_eos_rate: float = 0.0
    stop_string_rate: float = 0.0
    length_trunc_rate: float = 0.0


def _has_repetition_loop(
    text: str, min_repeats: int = 3, max_period: int = 64, min_loop_chars: int = 12
) -> bool:
    """Detect degenerate tail repetition loops across periods 1..max_period (ignoring short punctuation like '...')."""
    stripped = text.strip()
    if len(stripped) < min_loop_chars:
        return False
    tail = stripped[-(max_period * min_repeats) :]
    tlen = len(tail)
    for period in range(1, min(max_period, tlen // min_repeats) + 1):
        reps = max(min_repeats, math.ceil(min_loop_chars / period))
        if tlen < period * reps:
            continue
        unit = tail[-period:]
        if not unit.strip():
            continue
        if tail.endswith(unit * reps):
            return True
    return False


def compute_horizon_and_format_health(records: Sequence[Dict[str, Any]]) -> HorizonHealthStats:
    """
    Summarize generation horizon and format health with mutually exclusive EOS vs truncation accounting.

    Expected optional keys per record:
      - `num_tokens` (int)
      - `text` (str)
      - `finish_reason` ("stop" | "length")
      - `stop_reason` (optional; non-None external stop string/token is NOT counted as natural EOS)
      - `ended_with_eos` (optional bool; overrides finish_reason inference when present)
      - `parsed_answer` (Any; None counts as parse failure)
    """
    n = len(records)
    if n == 0:
        return HorizonHealthStats(0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)

    lengths: List[int] = []
    nat_eos_hits = 0
    stop_str_hits = 0
    trunc_hits = 0
    empty_hits = 0
    rep_hits = 0
    parse_fails = 0

    for rec in records:
        text = str(rec.get("text", ""))
        tok_len = int(rec.get("num_tokens", len(text.split())))
        lengths.append(tok_len)

        finish_reason = rec.get("finish_reason")
        stop_reason = rec.get("stop_reason")
        ended_eos = rec.get("ended_with_eos")
        if ended_eos is True:
            nat_eos_hits += 1
        elif ended_eos is False:
            if stop_reason is not None and finish_reason == "stop":
                stop_str_hits += 1
            else:
                trunc_hits += 1
        elif finish_reason == "stop":
            if stop_reason is None:
                nat_eos_hits += 1
            else:
                stop_str_hits += 1
        elif finish_reason == "length":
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

    nat_rate = nat_eos_hits / float(n)
    stop_str_rate = stop_str_hits / float(n)
    trunc_rate = trunc_hits / float(n)

    return HorizonHealthStats(
        count=n,
        length_mean=sum(lengths) / float(n),
        length_median=median,
        length_p90=float(sorted_lens[p90_idx]),
        length_max=max(lengths),
        eos_stop_rate=nat_rate,
        max_tokens_truncation_rate=trunc_rate,
        empty_rate=empty_hits / float(n),
        repetition_loop_rate=rep_hits / float(n),
        parse_failure_rate=parse_fails / float(n),
        natural_eos_rate=nat_rate,
        stop_string_rate=stop_str_rate,
        length_trunc_rate=trunc_rate,
    )


@torch.no_grad()
def estimate_top_singular_value_power_iter(
    mat: torch.Tensor,
    num_iters: int = 8,
    seed: int = 0,
    eps: float = 1e-12,
) -> float:
    """
    Power-iteration estimate of largest singular value sigma_1(mat) in fp32 using a seeded Gaussian probe.
    """
    if mat.ndim != 2 or mat.numel() == 0:
        return 0.0
    m = mat.detach().to(torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(m.size(1), dtype=torch.float32, generator=gen).to(m.device)
    v = v / v.norm().clamp_min(eps)
    u = m @ v
    for _ in range(max(1, num_iters)):
        u = m @ v
        u_norm = u.norm()
        if u_norm <= eps:
            return 0.0
        u = u / u_norm
        v = m.T @ u
        v_norm = v.norm()
        if v_norm <= eps:
            return 0.0
        v = v / v_norm
    return float((u @ (m @ v)).abs().item())


@torch.no_grad()
def compute_lora_top_singular_value_exact(lora_b: torch.Tensor, lora_a: torch.Tensor) -> float:
    """
    Exact largest singular value of B @ A via tiny r x r matrix eigendecomposition:
      sigma_1(BA) = sqrt(lambda_max((B^T B) (A A^T))).
    Notice Tr/eigenvalues of symmetric M = C^{1/2} (A A^T) C^{1/2} or direct SVD of QR factors avoids r^2 asymmetry;
    computing SVD of R_B @ R_A (both r x r) is exact, numerically rock-solid, and O((m+n)r^2 + r^3).
    """
    b = lora_b.detach().to(torch.float32)
    a = lora_a.detach().to(torch.float32)
    if b.numel() == 0 or a.numel() == 0:
        return 0.0
    _, r_b = torch.linalg.qr(b, mode="r")
    _, r_a = torch.linalg.qr(a.T, mode="r")
    core = r_b @ r_a.T
    s = torch.linalg.svdvals(core)
    return float(s[0].item()) if s.numel() > 0 else 0.0


def compute_intruder_threshold_damping(
    sigma1_ba: float,
    scaling: float,
    bulk_edge_theta: float,
    *,
    sharpness: float = 4.0,
    min_scale: float = 0.1,
) -> float:
    """
    C^inf-smooth continuous layerwise damping factor based on The Intruder Threshold (arXiv:2607.23711):
      ratio = (|gamma| * sigma_1(BA)) / theta_bar.
    Normalized so `damping(0) == 1.0`, decreasing smoothly toward `min_scale` as ratio >= 1.0 without OverflowError.
    """
    if bulk_edge_theta <= 0.0:
        return 1.0
    ratio = (abs(float(scaling)) * max(float(sigma1_ba), 0.0)) / float(bulk_edge_theta)
    s_f = float(sharpness)
    z0 = -s_f
    raw0 = 1.0 / (1.0 + math.exp(min(max(z0, -60.0), 60.0)))
    zr = min(max(s_f * (ratio - 1.0), -60.0), 60.0)
    raw = 1.0 / (1.0 + math.exp(zr))
    gate = min(max(raw / raw0, 0.0), 1.0)
    return float(min_scale + (1.0 - min_scale) * gate)


def build_seven_zone_token_weights(
    labels: torch.Tensor,
    token_texts_batch: Optional[Sequence[Sequence[str]]] = None,
    *,
    eos_token_id: Optional[int] = None,
    format_weight: float = 0.5,
    content_weight: float = 1.0,
    ignore_index: int = -100,
    normalize_mean: bool = True,
) -> torch.Tensor:
    """
    Build position-aware format-vs-content weights aligned strictly with shifted CausalLM loss `labels[:, 1:]`.

    - Requires `len(texts) == labels.size(1)` when `token_texts_batch` is provided (raises ValueError otherwise).
    - Position 0 (never supervised under CausalLM shift) is excluded from both `opening_3` and normalization.
    - Normalizes over active shifted positions `labels[:, 1:] != ignore_index` so mean weight == 1.0.
    """
    bsz, seq_len = labels.shape
    weights = torch.zeros((bsz, seq_len), dtype=torch.float32, device=labels.device)
    if seq_len < 2:
        return weights
    if token_texts_batch is not None:
        if len(token_texts_batch) != bsz:
            raise ValueError(f"token_texts_batch length {len(token_texts_batch)} != batch size {bsz}")
        for b in range(bsz):
            if len(token_texts_batch[b]) != seq_len:
                raise ValueError(
                    f"token_texts_batch[{b}] length {len(token_texts_batch[b])} != labels seq_len {seq_len}"
                )

    format_markers = ("\\boxed", "####", "<think>", "</think>", "```", "\n\n", "**", "ĊĊ")
    labels_cpu = labels.detach().cpu().tolist()

    for b in range(bsz):
        row_lbls = labels_cpu[b]
        shifted_valid = [pos for pos in range(1, seq_len) if row_lbls[pos] != ignore_index]
        if not shifted_valid:
            continue
        texts = token_texts_batch[b] if token_texts_batch is not None else None
        row_w: List[float] = []
        for rank_idx, pos_t in enumerate(shifted_valid):
            tok_id = row_lbls[pos_t]
            is_fmt = False
            if rank_idx < 3:
                is_fmt = True  # Zone 1: opening_3
            elif eos_token_id is not None and tok_id == eos_token_id:
                is_fmt = True  # Zone 7: eos_stop
            elif texts is not None:
                t_str = texts[pos_t].replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n")
                if not t_str.strip() or any(mk in texts[pos_t] or mk in t_str for mk in format_markers):
                    is_fmt = True  # Zones 5/6: delimiters & answer triggers
            row_w.append(format_weight if is_fmt else content_weight)

        w_t = torch.tensor(row_w, dtype=torch.float32, device=labels.device)
        if normalize_mean:
            mean_w = w_t.mean().clamp_min(1e-8)
            w_t = w_t / mean_w
        pos_tensor = torch.tensor(shifted_valid, dtype=torch.long, device=labels.device)
        weights[b, pos_tensor] = w_t

    return weights


def compute_competing_risks_cif(
    records: Sequence[Dict[str, Any]],
    budgets: Sequence[int],
    *,
    max_observed_budget: Optional[int] = None,
    count_stop_string_as_terminal: bool = True,
) -> List[Dict[str, float]]:
    """
    Compute Competing-Risks Cumulative Incidence Functions at virtual budgets <= max_observed_budget:
      F_correct(b) + F_wrong(b) + S_open(b) == 1.0 (with mutually exclusive event definitions).

    By default (`count_stop_string_as_terminal=True`), both natural EOS and external stop-string
    completions (`finish_reason == "stop"`) count as terminal absorption events so valid stop-bounded
    code answers are not falsely categorized as `S_open`.
    """
    n = len(records)
    if n == 0:
        return [{"budget": float(b), "F_correct": 0.0, "F_wrong": 0.0, "S_open": 0.0} for b in budgets]

    if max_observed_budget is not None:
        bad = [b for b in budgets if b > max_observed_budget]
        if bad:
            raise ValueError(f"Virtual budgets {bad} exceed max_observed_budget={max_observed_budget}.")

    out: List[Dict[str, float]] = []
    for b in budgets:
        f_ok = 0
        f_err = 0
        s_open = 0
        for rec in records:
            tok_len = int(rec.get("num_tokens", 0))
            ended_eos = rec.get("ended_with_eos")
            if ended_eos is None:
                if count_stop_string_as_terminal:
                    is_terminal = rec.get("finish_reason") == "stop"
                else:
                    is_terminal = (rec.get("finish_reason") == "stop") and (rec.get("stop_reason") is None)
            else:
                is_terminal = bool(ended_eos) or (
                    count_stop_string_as_terminal and rec.get("finish_reason") == "stop"
                )
            if is_terminal and tok_len <= b:
                if bool(rec.get("correct", False)):
                    f_ok += 1
                else:
                    f_err += 1
            else:
                s_open += 1
        out.append(
            {
                "budget": float(b),
                "F_correct": f_ok / float(n),
                "F_wrong": f_err / float(n),
                "S_open": s_open / float(n),
            }
        )
    return out


@torch.no_grad()
def capture_base_weight_snapshot(
    model: torch.nn.Module,
    *,
    adapter_name: str = "default",
) -> Dict[str, Any]:
    """
    Capture initial student parameter norms (plus CPU snapshot for dense/full models and non-zero
    PiSSA/OLoRA initial LoRA adapters) at step 0 for zero-overhead `probe/weight_rel_frob`
    and `probe/delta_stable_rank` tracking.
    """
    base_stu = model.module if hasattr(model, "module") else model
    base_frob_sq: Dict[str, float] = {}
    dense_orig_weights: Dict[str, torch.Tensor] = {}
    lora_a0: Dict[str, torch.Tensor] = {}
    lora_b0: Dict[str, torch.Tensor] = {}
    lora_a0_init: Dict[str, torch.Tensor] = {}
    dora_mag0: Dict[str, torch.Tensor] = {}
    is_lora = any(hasattr(m, "lora_A") and hasattr(m, "lora_B") for m in base_stu.modules())

    for name, mod in base_stu.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "base_layer"):
            bw = getattr(mod.base_layer, "weight", None)
            if bw is None:
                continue
            w32 = bw.detach().to(torch.float32)
            la = getattr(mod, "lora_A", None)
            lb = getattr(mod, "lora_B", None)
            sc = getattr(mod, "scaling", None)
            if la and lb and sc and adapter_name in la:
                wa0 = la[adapter_name].weight.detach().to(torch.float32)
                wb0 = lb[adapter_name].weight.detach().to(torch.float32)
                s_val = float(sc[adapter_name])
                lora_a0_init[name] = la[adapter_name].weight.detach().cpu().clone()
                if float(wb0.abs().max().item()) > 0.0 and float(wa0.abs().max().item()) > 0.0:
                    # PiSSA / non-zero LoRA init: effective W_0 = W_res + s * B_0 A_0
                    lora_a0[name] = wa0.cpu().clone()
                    lora_b0[name] = wb0.cpu().clone()
                    w_eff0 = w32 + s_val * (wb0 @ wa0)
                    base_frob_sq[name] = float((w_eff0 * w_eff0).sum().item())
                else:
                    base_frob_sq[name] = float((w32 * w32).sum().item())
            else:
                base_frob_sq[name] = float((w32 * w32).sum().item())

            mag_vec = getattr(mod, "lora_magnitude_vector", None)
            if isinstance(mag_vec, torch.nn.ParameterDict) and adapter_name in mag_vec:
                dora_mag0[name] = mag_vec[adapter_name].detach().cpu().clone()
            elif isinstance(mag_vec, dict) and adapter_name in mag_vec and torch.is_tensor(mag_vec[adapter_name]):
                dora_mag0[name] = mag_vec[adapter_name].detach().cpu().clone()

    if not is_lora:
        for pname, p in base_stu.named_parameters():
            if p.requires_grad and p.ndim >= 2:
                w32 = p.detach().to(torch.float32)
                base_frob_sq[pname] = float((w32 * w32).sum().item())
                dense_orig_weights[pname] = p.detach().cpu().clone()

    return {
        "is_lora": is_lora,
        "base_frob_sq": base_frob_sq,
        "dense_orig_weights": dense_orig_weights,
        "lora_a0": lora_a0,
        "lora_b0": lora_b0,
        "lora_a0_init": lora_a0_init,
        "dora_mag0": dora_mag0,
    }


@torch.no_grad()
def compute_model_weight_drift_metrics(
    model: torch.nn.Module,
    base_snapshot: Dict[str, Any],
    *,
    adapter_name: str = "default",
    eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Compute `probe/weight_rel_frob` = ||Delta_W||_F / ||W_0||_F and mean `probe/delta_stable_rank`.
    Handles both zero-init LoRA (`s * B A`) and non-zero PiSSA (`s * (B_t A_t - B_0 A_0)`) via exact 2r x 2r Gram.
    """
    base_stu = model.module if hasattr(model, "module") else model
    base_frob_sq_map: Dict[str, float] = base_snapshot.get("base_frob_sq", {})
    dense_orig: Dict[str, torch.Tensor] = base_snapshot.get("dense_orig_weights", {})
    lora_a0_map: Dict[str, torch.Tensor] = base_snapshot.get("lora_a0", {})
    lora_b0_map: Dict[str, torch.Tensor] = base_snapshot.get("lora_b0", {})
    lora_a0_init_map: Dict[str, torch.Tensor] = base_snapshot.get("lora_a0_init", {})

    total_dw_sq = 0.0
    total_w0_sq = 0.0
    total_init_sq = 0.0
    total_bilin_sq = 0.0
    total_cross = 0.0
    kappas: List[float] = []
    has_lora_gram_decomp = False
    stable_ranks: List[float] = []

    if base_snapshot.get("is_lora", False):
        for name, mod in base_stu.named_modules():
            if name not in base_frob_sq_map:
                continue
            la = getattr(mod, "lora_A", None)
            lb = getattr(mod, "lora_B", None)
            sc = getattr(mod, "scaling", None)
            if la and lb and sc and adapter_name in la:
                wa = la[adapter_name].weight.detach().to(torch.float32)
                wb = lb[adapter_name].weight.detach().to(torch.float32)
                s_val = float(sc[adapter_name])
                if name in lora_a0_map and name in lora_b0_map:
                    wa0 = lora_a0_map[name].to(device=wa.device, dtype=torch.float32)
                    wb0 = lora_b0_map[name].to(device=wb.device, dtype=torch.float32)
                    b_eff = torch.cat([wb, wb0], dim=1)
                    a_eff = torch.cat([wa, -wa0], dim=0)
                else:
                    b_eff, a_eff = wb, wa
                    if name in lora_a0_init_map:
                        has_lora_gram_decomp = True
                        wa0_i = lora_a0_init_map[name].to(device=wa.device, dtype=torch.float32)
                        da_i = wa - wa0_i
                        gb_i = wb.T @ wb
                        ga0_i = wa0_i @ wa0_i.T
                        gda_i = da_i @ da_i.T
                        ga0_da_i = wa0_i @ da_i.T
                        s2_i = s_val * s_val
                        f_init_sq = max(float(s2_i * torch.sum(gb_i * ga0_i).item()), 0.0)
                        f_bilin_sq = max(float(s2_i * torch.sum(gb_i * gda_i).item()), 0.0)
                        c_cross = float(s2_i * torch.sum(gb_i * ga0_da_i).item())
                        total_init_sq += f_init_sq
                        total_bilin_sq += f_bilin_sq
                        total_cross += c_cross
                        tr_b = float(torch.trace(gb_i).item())
                        tr_da = float(torch.trace(gda_i).item())
                        if tr_b > eps and tr_da > eps:
                            kap_sq = max(float(torch.sum(gb_i * gda_i).item()), 0.0) / (tr_b * tr_da)
                            kappas.append(math.sqrt(min(max(kap_sq, 0.0), 1.0)))
                gram_b = b_eff.T @ b_eff
                gram_a = a_eff @ a_eff.T
                dw_sq = max(float((s_val * s_val) * torch.sum(gram_b * gram_a).item()), 0.0)
                sig1 = compute_lora_top_singular_value_exact(b_eff, a_eff) * abs(s_val)
                total_dw_sq += dw_sq
                total_w0_sq += base_frob_sq_map[name]
                if sig1 > eps:
                    stable_ranks.append(dw_sq / (sig1 * sig1 + eps))
    else:
        for pname, p in base_stu.named_parameters():
            if pname not in dense_orig:
                continue
            w0 = dense_orig[pname].to(device=p.device, dtype=torch.float32)
            dw = p.detach().to(torch.float32) - w0
            dw_sq = float((dw * dw).sum().item())
            total_dw_sq += dw_sq
            total_w0_sq += base_frob_sq_map.get(pname, 0.0)
            if dw_sq > eps:
                sig1 = estimate_top_singular_value_power_iter(dw, num_iters=6)
                if sig1 > eps:
                    stable_ranks.append(dw_sq / (sig1 * sig1 + eps))

    rel_frob = math.sqrt(total_dw_sq) / math.sqrt(max(total_w0_sq, eps)) if total_w0_sq > 0.0 else 0.0
    mean_srank = sum(stable_ranks) / float(len(stable_ranks)) if stable_ranks else 0.0
    out_m: Dict[str, float] = {
        "probe/weight_rel_frob": rel_frob,
        "probe/delta_stable_rank": mean_srank,
    }
    if has_lora_gram_decomp and total_w0_sq > 0.0:
        w0_norm = math.sqrt(max(total_w0_sq, eps))
        out_m["probe/lora_rel_frob_init"] = math.sqrt(max(total_init_sq, 0.0)) / w0_norm
        out_m["probe/lora_rel_frob_bilin"] = math.sqrt(max(total_bilin_sq, 0.0)) / w0_norm
        out_m["probe/lora_frob_cross_ratio"] = (2.0 * total_cross) / max(total_dw_sq, eps) if total_dw_sq > eps else 0.0
        out_m["probe/lora_bilin_kappa_mean"] = sum(kappas) / float(len(kappas)) if kappas else 0.0
    return out_m


@torch.no_grad()
def cache_orig_probe_topk(
    model: torch.nn.Module,
    probe_batches: Sequence[Dict[str, torch.Tensor]],
    *,
    top_k: int = 64,
    ignore_index: int = -100,
    token_chunk_size: int = 128,
) -> List[Dict[str, Any]]:
    """
    Cache step-0 initial student top-K logprobs + tail bucket strictly in valid shifted positions
    using `micro_batch_size=1` + `token_chunk_size=128` FP32 chunks (`<0.3 GiB` extra VRAM) stored
    in FP32 on CPU for `probe/func_drift_kl_orig_top64_tail`.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    cached: List[Dict[str, Any]] = []
    allowed = {"input_ids", "attention_mask", "position_ids"}
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda"))

    for batch in probe_batches:
        bsz = batch["input_ids"].size(0)
        idx_chunks: List[torch.Tensor] = []
        val_chunks: List[torch.Tensor] = []
        tail_chunks: List[torch.Tensor] = []

        for r in range(bsz):
            row_in = {k: v[r : r + 1].to(device) for k, v in batch.items() if k in allowed and torch.is_tensor(v)}
            with amp_ctx:
                out = model(**row_in, output_hidden_states=False, return_dict=True)
            row_logits = out.logits.detach()
            if row_logits.size(1) < 2:
                continue
            if "labels" in batch:
                valid_mask = batch["labels"][r, 1:].ne(ignore_index).to(device)
            elif "attention_mask" in batch:
                valid_mask = batch["attention_mask"][r, 1:].ne(0).to(device)
            else:
                valid_mask = torch.ones(row_logits.size(1) - 1, dtype=torch.bool, device=device)

            valid_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            n_val = int(valid_pos.numel())
            vocab_n = row_logits.size(-1)
            k_eff = min(top_k, vocab_n)

            for start in range(0, n_val, token_chunk_size):
                end = min(start + token_chunk_size, n_val)
                idx = valid_pos[start:end]
                # Gather only <=128 positions per chunk (zero full-row valid copy!)
                chunk_f32 = row_logits[0, idx, :].float()
                log_p = torch.log_softmax(chunk_f32, dim=-1)
                top_v, top_i = torch.topk(log_p, k=k_eff, dim=-1)
                if k_eff < vocab_n:
                    p_sum = top_v.to(torch.float64).exp().sum(dim=-1)
                    tail_lp = torch.log((1.0 - p_sum).clamp(min=1e-15)).to(torch.float32)
                else:
                    tail_lp = torch.full((end - start,), -45.0, dtype=torch.float32, device=device)
                idx_chunks.append(top_i.cpu())
                val_chunks.append(top_v.to(torch.float32).cpu())
                tail_chunks.append(tail_lp.cpu())
            del row_logits, out

        if idx_chunks:
            cached.append(
                {
                    "valid_topk_indices": torch.cat(idx_chunks, dim=0),
                    "valid_topk_logprobs": torch.cat(val_chunks, dim=0),
                    "valid_tail_logprob": torch.cat(tail_chunks, dim=0),
                    "num_valid": int(sum(c.size(0) for c in idx_chunks)),
                }
            )
        else:
            cached.append(
                {
                    "valid_topk_indices": torch.zeros((0, 0), dtype=torch.long),
                    "valid_topk_logprobs": torch.zeros((0, 0), dtype=torch.float32),
                    "valid_tail_logprob": torch.zeros((0,), dtype=torch.float32),
                    "num_valid": 0,
                }
            )

    if was_training:
        model.train()
    return cached


@torch.no_grad()
def compute_chunked_orig_drift_kl(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    cached_entry: Dict[str, Any],
    *,
    ignore_index: int = -100,
    token_chunk_size: int = 128,
) -> Tuple[float, int]:
    """
    Compute sum of FKL(p_orig || p_theta) against cached valid-token top-64+tail entry in
    `token_chunk_size=128` FP32 chunks (`<0.3 GiB` VRAM). Returns `(kl_sum, n_valid)`.
    """
    if student_logits.size(1) < 2 or labels.size(1) < 2:
        return 0.0, 0
    valid_coords = torch.nonzero(labels[:, 1:].ne(ignore_index), as_tuple=False)
    n_val = int(valid_coords.size(0))
    if n_val == 0:
        return 0.0, 0
    exp_n = int(cached_entry.get("num_valid", -1))
    if exp_n != n_val:
        raise ValueError(f"Orig probe cache token count mismatch: cached={exp_n} vs batch={n_val}")

    idx_cpu: torch.Tensor = cached_entry["valid_topk_indices"]
    val_cpu: torch.Tensor = cached_entry["valid_topk_logprobs"]
    tail_cpu: torch.Tensor = cached_entry["valid_tail_logprob"]
    vocab_size = student_logits.size(-1)
    top_k = idx_cpu.size(-1)
    include_tail = top_k < vocab_size
    device = student_logits.device

    kl_sum = 0.0
    for start in range(0, n_val, token_chunk_size):
        end = min(start + token_chunk_size, n_val)
        rc = valid_coords[start:end]
        # Gather only <=128 positions per chunk (zero full-batch boolean copy!)
        s_chunk = student_logits[rc[:, 0], rc[:, 1], :].float()
        log_q_full = torch.log_softmax(s_chunk, dim=-1)
        idx_c = idx_cpu[start:end].to(device=device, dtype=torch.long)
        log_q_top = torch.gather(log_q_full, dim=-1, index=idx_c)
        log_p_top = val_cpu[start:end].to(device=device, dtype=torch.float32)

        if include_tail:
            masked_q = log_q_full.scatter(-1, idx_c, float("-inf"))
            log_q_tail = torch.logsumexp(masked_q, dim=-1, keepdim=True).clamp(min=-45.0)
            log_p_tail = tail_cpu[start:end].to(device=device, dtype=torch.float32).unsqueeze(-1)
            log_q_cat = torch.cat([log_q_top, log_q_tail], dim=-1)
            log_p_cat = torch.cat([log_p_top, log_p_tail], dim=-1)
        else:
            log_q_cat = log_q_top
            log_p_cat = log_p_top

        p_cat = log_p_cat.exp()
        diff = torch.where(p_cat > 0.0, p_cat * (log_p_cat - log_q_cat), torch.zeros_like(p_cat))
        kl_sum += max(0.0, float(diff.sum().item()))

    return kl_sum, n_val

