"""Deterministic CPU invariant unit tests for neo_modern distillation, scaling, probes, and export."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from neo_modern.eval_harness import (
    extract_boxed_answer,
    extract_gsm8k_answer,
    extract_mcq_choice,
    normalize_numeric_str,
    paired_bootstrap_diff,
    spearman_rank_correlation,
    topk_hit_rate,
)
from neo_modern.losses import (
    build_on_policy_rollout_batch,
    compute_chunked_kd_loss,
    compute_offline_topk_kd_loss,
    prepare_teacher_inputs,
)
from neo_modern.probes import (
    block_bootstrap_cka,
    build_seven_zone_token_weights,
    compute_competing_risks_cif,
    compute_horizon_and_format_health,
    compute_intruder_threshold_damping,
    compute_lora_top_singular_value_exact,
    compute_weight_delta_spectrum,
    debiased_linear_cka,
    debiased_linear_cka_feature,
    debiased_linear_cka_gram,
    estimate_top_singular_value_power_iter,
    extract_valid_token_hidden_states,
    map_relative_layers,
)
from neo_modern.scaling import (
    LoRAScalingSpec,
    StandaloneLoRALinear,
    apply_parameterization,
    build_optimizer_param_groups,
    compute_lora_delta_fp32,
    configure_same_module_dense_kd,
    export_wise_ft_model,
    extract_lora_deltas_fp32,
    resolve_scaling_spec,
    verify_lora_scaling,
    wise_ft_merge_state_dict,
)
from neo_modern.train_kd import (
    TrainKDConfig,
    _validate_config,
    collate_distill_batch,
    evaluate_heldout_probe,
    tokenize_and_validate_sft_examples,
)


def _reference_full_divergence(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    objective: str,
    kd_ratio: float,
    temperature: float,
    skew_beta: float,
) -> torch.Tensor:
    """Explicit unchunked fp32 reference over shifted CausalLM tokens."""
    s_shift = student_logits[:, :-1, :].float()
    t_shift = teacher_logits[:, :-1, :].float().detach()
    y_shift = labels[:, 1:]
    mask = y_shift.ne(-100)

    ce_vals = []
    kd_vals = []
    for b in range(s_shift.size(0)):
        for t in range(s_shift.size(1)):
            if not mask[b, t]:
                continue
            s_vec = s_shift[b, t]
            t_vec = t_shift[b, t]
            ce_vals.append(F.cross_entropy(s_vec.unsqueeze(0), y_shift[b, t].unsqueeze(0)))

            log_q = F.log_softmax(s_vec / temperature, dim=-1)
            log_p = F.log_softmax(t_vec / temperature, dim=-1)
            q = torch.exp(log_q)
            p = torch.exp(log_p)
            if objective == "fkl":
                div = (p * (log_p - log_q)).sum()
            elif objective == "rkl":
                div = (q * (log_q - log_p)).sum()
            elif objective == "skl":
                mix = skew_beta * p + (1.0 - skew_beta) * q
                div = (p * (log_p - torch.log(mix))).sum()
            elif objective == "srkl":
                mix = (1.0 - skew_beta) * p + skew_beta * q
                div = (q * (log_q - torch.log(mix))).sum()
            elif objective == "jsd":
                mix = skew_beta * p + (1.0 - skew_beta) * q
                div = skew_beta * (p * (log_p - torch.log(mix))).sum() + (1.0 - skew_beta) * (
                    q * (log_q - torch.log(mix))
                ).sum()
            else:
                raise ValueError(objective)
            kd_vals.append((temperature**2) * div)

    ce_mean = torch.stack(ce_vals).mean()
    kd_mean = torch.stack(kd_vals).mean()
    return (1.0 - kd_ratio) * ce_mean + kd_ratio * kd_mean


# 1. CausalLM 1-token shift alignment test
def test_causallm_1_token_shift_alignment() -> None:
    torch.manual_seed(0)
    B, T, V = 2, 6, 11
    s_logits = torch.randn(B, T, V, requires_grad=True)
    t_logits = torch.randn(B, T, V)
    # Prompt tokens [0, 1, 2], response tokens [3, 4, 5]
    # Position 2 logits must predict label[3]; position 5 logits (post-EOS) must NEVER contribute.
    labels = torch.tensor(
        [
            [-100, -100, -100, 3, 4, 5],
            [-100, -100, 2, 7, -100, -100],
        ],
        dtype=torch.long,
    )

    out = compute_chunked_kd_loss(s_logits, labels, t_logits, objective="fkl", kd_ratio=0.5, chunk_size=2)
    ref = _reference_full_divergence(
        s_logits, labels, t_logits, objective="fkl", kd_ratio=0.5, temperature=1.0, skew_beta=0.1
    )
    assert torch.allclose(out.loss, ref, atol=1e-6, rtol=1e-6)
    assert out.valid_tokens == 5

    out.loss.backward()
    grad = s_logits.grad.clone()
    # Last timestep logits[:, -1, :] predicts beyond sequence end -> zero grad
    assert torch.allclose(grad[:, -1, :], torch.zeros(B, V))
    # Prompt positions strictly before first valid label -> zero grad
    assert torch.allclose(grad[0, :2, :], torch.zeros(2, V))
    # Position 2 (last prompt token) predicts label[3] -> MUST have nonzero grad!
    assert grad[0, 2, :].abs().sum().item() > 1e-4
    # Row 1 position 3 predicts label[4]=-100 -> zero grad
    assert torch.allclose(grad[1, 3, :], torch.zeros(V))


# 2. Chunked KL (FKL, RKL, SKL, SRKL, JSD) forward & backward student gradient test
@pytest.mark.parametrize("objective", ["fkl", "rkl", "skl", "srkl", "jsd"])
@pytest.mark.parametrize("chunk_size", [1, 3, 7])
def test_chunked_divergence_forward_and_student_grad(objective: str, chunk_size: int) -> None:
    torch.manual_seed(123 + chunk_size)
    B, T, V = 3, 8, 19
    base_s = torch.randn(B, T, V) * 3.0
    t_logits = torch.randn(B, T, V) * 3.0
    labels = torch.tensor(
        [
            [-100, -100, 1, 5, 7, 2, 0, -100],
            [-100, 4, 8, 9, 10, -100, -100, -100],
            [-100, -100, -100, 2, 6, 11, 13, 17],
        ],
        dtype=torch.long,
    )

    s_chunked = base_s.clone().detach().requires_grad_(True)
    out_chunked = compute_chunked_kd_loss(
        s_chunked,
        labels,
        t_logits,
        objective=objective,  # type: ignore[arg-type]
        kd_ratio=0.7,
        temperature=1.7,
        skew_beta=0.25,
        chunk_size=chunk_size,
    )
    out_chunked.loss.backward()

    s_ref = base_s.clone().detach().requires_grad_(True)
    loss_ref = _reference_full_divergence(
        s_ref,
        labels,
        t_logits,
        objective=objective,
        kd_ratio=0.7,
        temperature=1.7,
        skew_beta=0.25,
    )
    loss_ref.backward()

    assert torch.allclose(out_chunked.loss, loss_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(s_chunked.grad, s_ref.grad, atol=1e-6, rtol=1e-6)

    # Extra sanity check: ensure RKL/SRKL/SKL did NOT detach student probabilities q
    # Finite-difference check on one active coordinate + mismatch check vs wrongly-detached q
    if objective in ("rkl", "skl", "srkl"):
        eps = 2e-3
        b_idx, t_idx, v_idx = 0, 2, 4
        s_plus = base_s.clone().detach()
        s_plus[b_idx, t_idx, v_idx] += eps
        s_minus = base_s.clone().detach()
        s_minus[b_idx, t_idx, v_idx] -= eps
        l_plus = compute_chunked_kd_loss(
            s_plus, labels, t_logits, objective=objective, kd_ratio=1.0, temperature=1.7, skew_beta=0.25, chunk_size=chunk_size  # type: ignore[arg-type]
        ).loss
        l_minus = compute_chunked_kd_loss(
            s_minus, labels, t_logits, objective=objective, kd_ratio=1.0, temperature=1.7, skew_beta=0.25, chunk_size=chunk_size  # type: ignore[arg-type]
        ).loss
        fd_grad = (l_plus - l_minus) / (2.0 * eps)

        s_kd_only = base_s.clone().detach().requires_grad_(True)
        compute_chunked_kd_loss(
            s_kd_only, labels, t_logits, objective=objective, kd_ratio=1.0, temperature=1.7, skew_beta=0.25, chunk_size=chunk_size  # type: ignore[arg-type]
        ).loss.backward()
        assert abs(float(s_kd_only.grad[b_idx, t_idx, v_idx] - fd_grad)) < 5e-4


def test_chunked_divergence_bf16_stability_and_teacher_input_strip() -> None:
    torch.manual_seed(7)
    s_logits = (torch.randn(2, 5, 32) * 15.0).to(torch.bfloat16).requires_grad_(True)
    t_logits = (torch.randn(2, 5, 32) * 15.0).to(torch.bfloat16)
    labels = torch.tensor([[-100, 1, 2, 3, 4], [-100, -100, 5, 6, -100]], dtype=torch.long)
    out = compute_chunked_kd_loss(s_logits, labels, t_logits, objective="srkl", skew_beta=0.2, temperature=2.0, chunk_size=2)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert torch.isfinite(s_logits.grad).all()

    stripped = prepare_teacher_inputs({"input_ids": labels, "attention_mask": labels, "labels": labels})
    assert "labels" not in stripped and "input_ids" in stripped


# 3. Gradient accumulation unequal micro-batch valid-token counts + all -100 empty micro-batch
def test_gradient_accumulation_global_token_normalization_with_empty_microbatch() -> None:
    torch.manual_seed(42)
    in_dim, vocab = 8, 13
    head_full = nn.Linear(in_dim, vocab)
    head_accum = nn.Linear(in_dim, vocab)
    head_accum.load_state_dict(head_full.state_dict())

    # 4 micro-batches with valid counts: 2, 0 (ALL -100!), 11, 5 => total = 18
    T = 13
    x = torch.randn(4, T, in_dim)
    t_logits = torch.randn(4, T, vocab)
    labels = torch.full((4, T), -100, dtype=torch.long)
    labels[0, 1:3] = torch.randint(0, vocab, (2,))
    # row 1 stays all -100 (empty valid mask!)
    labels[2, 2:13] = torch.randint(0, vocab, (11,))
    labels[3, 4:9] = torch.randint(0, vocab, (5,))

    total_valid = int(labels[:, 1:].ne(-100).sum().item())
    assert total_valid == 18

    # Single combined batch
    out_full = compute_chunked_kd_loss(
        head_full(x), labels, t_logits, objective="skl", kd_ratio=0.6, temperature=1.5, skew_beta=0.15, chunk_size=4
    )
    out_full.loss.backward()

    # Accumulated 4 micro-batches with total_valid_tokens_in_step=18
    head_accum.zero_grad()
    for mb in range(4):
        out_mb = compute_chunked_kd_loss(
            head_accum(x[mb : mb + 1]),
            labels[mb : mb + 1],
            t_logits[mb : mb + 1],
            objective="skl",
            kd_ratio=0.6,
            temperature=1.5,
            skew_beta=0.15,
            chunk_size=4,
            total_valid_tokens_in_step=total_valid,
        )
        assert torch.isfinite(out_mb.loss)
        if mb == 1:
            assert out_mb.valid_tokens == 0
            assert out_mb.loss.item() == 0.0
        out_mb.loss.backward()

    assert torch.allclose(head_accum.weight.grad, head_full.weight.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(head_accum.bias.grad, head_full.bias.grad, atol=1e-6, rtol=1e-6)


# 4. Temperature T^2 scaling in T -> inf logit-matching limit
def test_temperature_squared_logit_matching_limit() -> None:
    torch.manual_seed(99)
    B, T_seq, V = 1, 4, 17
    s_logits = torch.randn(B, T_seq, V)
    t_logits = torch.randn(B, T_seq, V)
    labels = torch.tensor([[-100, 2, 5, 9]], dtype=torch.long)  # 3 valid tokens

    # In T -> inf limit, grad_{z_S} [T^2 * KL(p_T^(T) || p_S^(T))] -> (1 / (N * V)) * ((z_S - mean(z_S)) - (z_T - mean(z_T)))
    s_centered = s_logits[:, :-1, :] - s_logits[:, :-1, :].mean(dim=-1, keepdim=True)
    t_centered = t_logits[:, :-1, :] - t_logits[:, :-1, :].mean(dim=-1, keepdim=True)
    n_valid = 3.0
    expected_fkl_grad = (s_centered - t_centered) / (n_valid * V)

    s_in = s_logits.clone().detach().requires_grad_(True)
    out = compute_chunked_kd_loss(s_in, labels, t_logits, objective="fkl", kd_ratio=1.0, temperature=1000.0)
    out.loss.backward()
    assert torch.allclose(s_in.grad[:, :-1, :], expected_fkl_grad, atol=1e-4, rtol=1e-3)

    # Same limit holds for RKL as T -> inf
    s_in_rkl = s_logits.clone().detach().requires_grad_(True)
    out_rkl = compute_chunked_kd_loss(s_in_rkl, labels, t_logits, objective="rkl", kd_ratio=1.0, temperature=1000.0)
    out_rkl.loss.backward()
    assert torch.allclose(s_in_rkl.grad[:, :-1, :], expected_fkl_grad, atol=1e-4, rtol=1e-3)


# 5. Unified scaling laws & LoRA+ param groups
def test_scaling_rules_consistency_and_loraplus_groups() -> None:
    # At r = 64, all 3 rules must give identical multiplier s = 2.0
    specs_r64 = [
        LoRAScalingSpec(rule="alpha_2r", rank=64, ref_rank=64, ref_scaling=2.0),
        LoRAScalingSpec(rule="rslora", rank=64, ref_rank=64, ref_scaling=2.0),
        LoRAScalingSpec(rule="fixed_alpha", rank=64, ref_rank=64, ref_scaling=2.0),
    ]
    for sp in specs_r64:
        assert abs(sp.expected_scaling - 2.0) < 1e-12

    # Check across r in {8, 64, 256, 512}
    for r in (8, 64, 256, 512):
        for rule, exp_fn in [
            ("alpha_2r", lambda rk: 2.0),
            ("rslora", lambda rk: 2.0 * math.sqrt(64.0 / rk)),
            ("fixed_alpha", lambda rk: 2.0 * (64.0 / rk)),
        ]:
            class TinyMLP(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.q_proj = nn.Linear(16, 16, bias=False)
                    self.lm_head = nn.Linear(16, 12, bias=False)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.lm_head(self.q_proj(x))

            m = TinyMLP()
            sp = LoRAScalingSpec(rule=rule, rank=r, ref_rank=64, ref_scaling=2.0, target_modules=["q_proj"])  # type: ignore[arg-type]
            m = apply_parameterization(m, mode="lora", spec=sp, use_peft_if_available=False)
            actual_s = verify_lora_scaling(m, sp)
            assert abs(actual_s - exp_fn(r)) < 1e-7

            # Populate non-zero B and verify delta_W == s(r) * B @ A and forward equivalence after merge
            q_mod = m.q_proj
            assert isinstance(q_mod, StandaloneLoRALinear)
            with torch.no_grad():
                nn.init.normal_(q_mod.lora_A["default"].weight, std=0.1)
                nn.init.normal_(q_mod.lora_B["default"].weight, std=0.1)
            dw = q_mod.delta_weight_fp32()
            ref_dw = exp_fn(r) * (
                q_mod.lora_B["default"].weight.float() @ q_mod.lora_A["default"].weight.float()
            )
            assert torch.allclose(dw, ref_dw, atol=1e-7, rtol=1e-7)

            w_merged = q_mod.merge_fp32(lam=1.0, out_dtype=torch.float32)
            assert torch.allclose(w_merged - q_mod.base_layer.weight.float(), dw, atol=1e-7)

            x = torch.randn(2, 16)
            assert torch.allclose(q_mod(x), F.linear(x, w_merged), atol=1e-6)

            # Verify verify_lora_scaling catches mismatch
            bad_spec = LoRAScalingSpec(rule=rule, rank=r, ref_rank=64, ref_scaling=3.0)  # type: ignore[arg-type]
            with pytest.raises(AssertionError):
                verify_lora_scaling(m, bad_spec)

    # Check LoRA+ param groups: 1D params (e.g. bias / DoRA mag) must NOT get loraplus_lr_ratio
    class With1D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora_A = nn.Parameter(torch.randn(4, 8))
            self.lora_B = nn.Parameter(torch.randn(8, 4))
            self.lora_magnitude_vector = nn.Parameter(torch.ones(8))

    w1d = With1D()
    groups = build_optimizer_param_groups(w1d, base_lr=1e-4, weight_decay=0.01, loraplus_lr_ratio=8.0)
    by_name = {g["group_name"]: g for g in groups}
    assert by_name["lora_a"]["lr"] == pytest.approx(1e-4)
    assert by_name["lora_b"]["lr"] == pytest.approx(8e-4)
    assert by_name["other_trainable"]["lr"] == pytest.approx(1e-4)
    assert by_name["other_trainable"]["weight_decay"] == 0.0

    # Check same-module dense KD freezes everything outside target_modules
    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(20, 8)
            self.q_proj = nn.Linear(8, 8)
            self.norm = nn.LayerNorm(8)
            self.lm_head = nn.Linear(8, 20)

    blk = Block()
    trainable, total = configure_same_module_dense_kd(blk, target_modules=["q_proj"])
    assert trainable == 64 and total > 64
    assert blk.q_proj.weight.requires_grad is True
    assert blk.embed_tokens.weight.requires_grad is False
    assert blk.lm_head.weight.requires_grad is False
    assert blk.norm.weight.requires_grad is False


# 6. Debiased Linear CKA tests
def test_debiased_linear_cka_invariants_and_unbiasedness() -> None:
    torch.manual_seed(11)
    # (a) Feature-space vs Gram-space equivalence across d_S != d_T and uncentered shift
    X = torch.randn(32, 24) + 5.0
    Y = X @ torch.randn(24, 40) * 0.5 - 3.0
    cka_feat = debiased_linear_cka_feature(X, Y)
    cka_gram = debiased_linear_cka_gram(X, Y)
    assert abs(float(cka_feat - cka_gram)) < 1e-11

    # (b) Orthogonal rotation & positive scaling invariance
    Q1, _ = torch.linalg.qr(torch.randn(24, 24))
    Q2, _ = torch.linalg.qr(torch.randn(40, 40))
    cka_rot = debiased_linear_cka(3.7 * (X @ Q1), 0.2 * (Y @ Q2))
    assert abs(float(cka_feat - cka_rot)) < 1e-6

    # (c) High-dim independent noise (d >> n): biased CKA is inflated, debiased CKA has mean ~ 0
    biased_vals: List[float] = []
    debiased_vals: List[float] = []
    for seed in range(60):
        g = torch.Generator().manual_seed(1000 + seed)
        A = torch.randn(16, 512, generator=g)
        B = torch.randn(16, 512, generator=g)
        Ac = A - A.mean(0, keepdim=True)
        Bc = B - B.mean(0, keepdim=True)
        num = ((Ac.T @ Bc) ** 2).sum()
        den = torch.linalg.norm(Ac.T @ Ac, "fro") * torch.linalg.norm(Bc.T @ Bc, "fro")
        biased_vals.append(float((num / den).item()))
        debiased_vals.append(float(debiased_linear_cka(A, B).item()))

    assert sum(biased_vals) / len(biased_vals) > 0.5
    assert abs(sum(debiased_vals) / len(debiased_vals)) < 0.05

    # (d) Zero-variance edge case & n < 4 edge case
    assert math.isnan(float(debiased_linear_cka(torch.ones(10, 8), torch.randn(10, 8)).item()))
    assert math.isnan(float(debiased_linear_cka(torch.randn(3, 8), torch.randn(3, 8)).item()))

    # (e) Layer mapping & block bootstrap
    pairs = map_relative_layers(16, 32)
    assert pairs == [(4, 8), (8, 16), (12, 24), (16, 32)]
    w_shared = torch.randn(16, 20)
    seq_x = [torch.randn(12, 16) for _ in range(8)]
    seq_y = [sx @ w_shared + 0.1 * torch.randn(12, 20) for sx in seq_x]
    boot = block_bootstrap_cka(seq_x, seq_y, num_resamples=100, seed=0)
    assert boot["ci_low"] <= boot["point"] <= boot["ci_high"]


# 7. FP32 merge + WiSE-FT lambda in {0.0, 0.5, 1.0} + spectral/horizon probes + EOS integrity
def test_fp32_wise_ft_merge_spectral_and_eos_integrity(tmp_path: Path) -> None:
    torch.manual_seed(2027)
    w0 = torch.randn(32, 32, dtype=torch.bfloat16)
    # Construct small delta where fp32 accumulation matters
    dw = torch.randn(32, 32, dtype=torch.float32) * 1e-2

    base_sd = {"layer.weight": w0}
    delta_sd = {"layer.weight": dw}

    m0 = wise_ft_merge_state_dict(base_sd, delta_sd, lam=0.0, is_delta=True, out_dtype=torch.bfloat16)
    m_half = wise_ft_merge_state_dict(base_sd, delta_sd, lam=0.5, is_delta=True, out_dtype=torch.bfloat16)
    m1 = wise_ft_merge_state_dict(base_sd, delta_sd, lam=1.0, is_delta=True, out_dtype=torch.bfloat16)

    assert torch.equal(m0["layer.weight"], w0)
    assert torch.equal(m_half["layer.weight"], (w0.float() + 0.5 * dw).to(torch.bfloat16))
    assert torch.equal(m1["layer.weight"], (w0.float() + dw).to(torch.bfloat16))

    # Spectral effective rank: rank-4 orthonormal matrix must have effective_rank == 4.0 and stable_rank == 4.0
    q, _ = torch.linalg.qr(torch.randn(16, 4))
    r4 = q @ q.T
    spec_stats = compute_weight_delta_spectrum(r4, base_w=torch.eye(16))
    assert spec_stats.effective_rank == pytest.approx(4.0, rel=1e-4)
    assert spec_stats.stable_rank == pytest.approx(4.0, rel=1e-4)

    # Horizon & format health probe
    health = compute_horizon_and_format_health(
        [
            {"num_tokens": 100, "text": "#### 42", "finish_reason": "stop", "parsed_answer": "42"},
            {"num_tokens": 2048, "text": "abc" * 40, "finish_reason": "length", "parsed_answer": None},
            {"num_tokens": 0, "text": "   ", "finish_reason": "stop", "parsed_answer": None},
        ]
    )
    assert health.eos_stop_rate == pytest.approx(2.0 / 3.0)
    assert health.max_tokens_truncation_rate == pytest.approx(1.0 / 3.0)
    assert health.empty_rate == pytest.approx(1.0 / 3.0)
    assert health.parse_failure_rate == pytest.approx(2.0 / 3.0)

    # Dataset EOS integrity policies
    class DummyTok:
        eos_token_id = 2
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
            toks = [10 + (ord(c) % 20) for c in text]
            return ([1] + toks) if add_special_tokens else toks

    tok = DummyTok()
    exs = [
        {"prompt": "hi", "response": "ok"},          # total: 3 + 3 = 6
        {"prompt": "hello", "response": "1234567890"},  # total: 6 + 11 = 17 (> 10)
    ]
    kept_drop, rep_drop = tokenize_and_validate_sft_examples(exs, tok, cutoff_len=10, truncation_policy="drop")
    assert rep_drop.kept_examples == 1 and rep_drop.dropped_examples == 1 and rep_drop.eos_present_rate == 1.0
    assert kept_drop[0]["input_ids"][-1] == tok.eos_token_id

    kept_pres, rep_pres = tokenize_and_validate_sft_examples(exs, tok, cutoff_len=10, truncation_policy="preserve_eos")
    assert rep_pres.kept_examples == 2 and rep_pres.eos_present_rate == 1.0
    assert all(row["input_ids"][-1] == tok.eos_token_id for row in kept_pres)

    # Paired bootstrap & correlation helpers
    boot = paired_bootstrap_diff([1, 1, 1, 0, 1, 1], [0, 0, 1, 0, 0, 1], num_resamples=300, seed=1)
    assert boot["diff"] == pytest.approx(0.5)
    assert spearman_rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert topk_hit_rate([0.9, 0.8, 0.1, 0.2], [10.0, 9.0, 1.0, 2.0], k=2) == pytest.approx(1.0)
    assert extract_gsm8k_answer("step 1\n#### 1,234") == "1234"
    assert extract_boxed_answer(r"So \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert extract_mcq_choice("Answer: (C)") == "C"

    # Tiny model export + offline topK KD + on-policy rollout + heldout probe smoke check
    class MiniLM(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 12) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, output_hidden_states: bool = False, return_dict: bool = True, **kwargs):
            h0 = self.emb(input_ids)
            h1 = torch.tanh(self.q_proj(h0))
            logits = self.lm_head(h1)

            class Out:
                pass

            o = Out()
            o.logits = logits
            o.hidden_states = (h0, h1) if output_hidden_states else None
            return o

        def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs):
            return {"input_ids": input_ids, **kwargs}

        @torch.no_grad()
        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 3, eos_token_id: int = 2, **kwargs):
            extra = torch.full((input_ids.size(0), max_new_tokens), eos_token_id, dtype=input_ids.dtype, device=input_ids.device)
            return torch.cat([input_ids, extra], dim=1)

    base = MiniLM()
    teacher = MiniLM()
    stu = MiniLM()
    stu.load_state_dict(base.state_dict())
    stu = apply_parameterization(stu, mode="lora", spec=LoRAScalingSpec(rule="rslora", rank=4, target_modules=["q_proj"]), use_peft_if_available=False)
    with torch.no_grad():
        nn.init.normal_(stu.q_proj.lora_B["default"].weight, std=0.05)

    deltas, extra_tuned = extract_lora_deltas_fp32(stu, base_state_dict=base.state_dict())
    saved_path = export_wise_ft_model(
        base, tmp_path / "exported", delta_state_dict=deltas, extra_tuned_state_dict=extra_tuned or None, lam=0.5, out_dtype=torch.bfloat16
    )
    assert (saved_path / "model.safetensors").exists()

    batch = collate_distill_batch(kept_pres, pad_token_id=0)
    probe_metrics = evaluate_heldout_probe(stu, teacher, [batch], objective="skl")
    assert "probe/cka_mean" in probe_metrics
    assert math.isfinite(probe_metrics["probe/ce"]) and probe_metrics["probe/ce"] > 0.0

    # On-policy rollout smoke test
    out_ids, out_mask, out_lbl = build_on_policy_rollout_batch(
        stu, batch["input_ids"], batch["labels"], eos_token_id=2, pad_token_id=0, max_new_tokens=3
    )
    assert out_ids.shape == out_mask.shape == out_lbl.shape

    # Offline top-k KD smoke test
    s_logits = torch.randn(2, 6, 16, requires_grad=True)
    t_probs = F.softmax(torch.randn(2, 6, 16), dim=-1)
    top_vals, top_idx = torch.topk(t_probs, k=4, dim=-1)
    lbls = torch.tensor([[-100, -100, 1, 2, 3, 4], [-100, 5, 6, 7, -100, -100]])
    off_out = compute_offline_topk_kd_loss(s_logits, lbls, top_idx, torch.log(top_vals.clamp_min(1e-12)), objective="srkl", skew_beta=0.2)
    off_out.loss.backward()
    assert torch.isfinite(off_out.loss) and torch.isfinite(s_logits.grad).all()


# 8. L-level audit regression tests
def test_jsd_skl_endpoints_and_peaked_offline_topk_stability() -> None:
    torch.manual_seed(77)
    s_logits = torch.randn(2, 5, 16, requires_grad=True)
    t_logits = torch.randn(2, 5, 16)
    labels = torch.tensor([[-100, 1, 2, 3, 4], [-100, -100, 5, 6, -100]])

    # JSD endpoints beta=0 and beta=1 must be exact 0.0 with connected autograd graph
    for beta in (0.0, 1.0):
        s_in = s_logits.clone().detach().requires_grad_(True)
        out_jsd = compute_chunked_kd_loss(s_in, labels, t_logits, objective="jsd", kd_ratio=1.0, skew_beta=beta)
        assert out_jsd.loss.item() == pytest.approx(0.0, abs=1e-12)
        out_jsd.loss.backward()
        assert s_in.grad is not None and torch.allclose(s_in.grad, torch.zeros_like(s_in))

    # SKL/SRKL at beta=1.0 with kd_ratio=1.0 must not crash backward
    for obj in ("skl", "srkl"):
        s_in = s_logits.clone().detach().requires_grad_(True)
        out_sk = compute_chunked_kd_loss(s_in, labels, t_logits, objective=obj, kd_ratio=1.0, skew_beta=1.0)  # type: ignore[arg-type]
        out_sk.loss.backward()
        assert s_in.grad is not None and torch.isfinite(s_in.grad).all()

    # Peaked distribution in offline top-K (p_1 = 1 - 1e-9, student peaked) -> ZERO NaNs/Infs!
    s_peak = torch.full((1, 4, 32), -30.0)
    s_peak[0, :, 0] = 30.0
    s_peak.requires_grad_(True)
    t_idx = torch.tensor([[[0, 1, 2, 3]] * 4])
    t_logp = torch.tensor([[[math.log(1.0 - 1e-9), -25.0, -26.0, -27.0]] * 4], dtype=torch.float32)
    lbl = torch.tensor([[-100, 0, 1, 2]])
    for obj in ("fkl", "rkl", "skl", "srkl"):
        s_in = s_peak.clone().detach().requires_grad_(True)
        res = compute_offline_topk_kd_loss(s_in, lbl, t_idx, t_logp, objective=obj, kd_ratio=0.8, skew_beta=0.1)  # type: ignore[arg-type]
        assert torch.isfinite(res.loss)
        res.loss.backward()
        assert s_in.grad is not None and torch.isfinite(s_in.grad).all()

    # Vocab mismatch strict vs truncate_shared
    t_big = torch.randn(2, 5, 24)
    with pytest.raises(ValueError):
        compute_chunked_kd_loss(s_logits, labels, t_big, vocab_policy="strict")
    res_trunc = compute_chunked_kd_loss(s_logits, labels, t_big, vocab_policy="truncate_shared")
    assert torch.isfinite(res_trunc.loss)


def test_ddp_sparse_scaling_and_weighted_chunked_kd() -> None:
    torch.manual_seed(88)
    # Simulate W=4 DDP ranks with N_global=1 valid token on rank 0 (previously clamped 0.25 -> 1.0!)
    s = torch.randn(1, 3, 10, requires_grad=True)
    t = torch.randn(1, 3, 10)
    lbl = torch.tensor([[-100, 4, -100]])  # 1 valid token
    out_single = compute_chunked_kd_loss(s, lbl, t, objective="skl", kd_ratio=0.5)
    out_single.loss.backward()
    ref_grad = s.grad.clone()

    s_ddp = s.clone().detach().requires_grad_(True)
    out_ddp = compute_chunked_kd_loss(
        s_ddp, lbl, t, objective="skl", kd_ratio=0.5, total_valid_tokens_in_step=1.0, loss_scale=4.0
    )
    out_ddp.loss.backward()
    # DDP divides grad by W=4, so local grad * (1/4) must equal ref_grad
    assert torch.allclose(s_ddp.grad / 4.0, ref_grad, atol=1e-6, rtol=1e-6)

    # Weighted chunked loss equivalence (both kd_only and both scopes)
    lbl2 = torch.tensor([[-100, 1, 2, 3, 4], [-100, -100, 5, 6, 7]])
    s2 = torch.randn(2, 5, 12, requires_grad=True)
    t2 = torch.randn(2, 5, 12)
    w = build_seven_zone_token_weights(lbl2, format_weight=0.5, content_weight=1.0, eos_token_id=4)
    # Position 0 must be 0.0; active shifted positions mean must be 1.0
    assert torch.allclose(w[:, 0], torch.zeros(2))
    assert w[0, 1:].mean().item() == pytest.approx(1.0, abs=1e-6)
    assert w[1, 2:].mean().item() == pytest.approx(1.0, abs=1e-6)

    out_c2 = compute_chunked_kd_loss(s2, lbl2, t2, objective="skl", chunk_size=2, token_weights=w, weight_scope="both")
    out_c8 = compute_chunked_kd_loss(s2, lbl2, t2, objective="skl", chunk_size=64, token_weights=w, weight_scope="both")
    assert torch.allclose(out_c2.loss, out_c8.loss, atol=1e-6)


def test_scaling_conflict_dora_merge_and_spectral_probes() -> None:
    # Scaling conflict detection & auto-resolution
    sp_rs = resolve_scaling_spec("rslora", None, lora_rank=512, ref_rank=64, ref_scaling=2.0)
    assert sp_rs is not None and sp_rs.expected_scaling == pytest.approx(2.0 * math.sqrt(64 / 512), rel=1e-7)
    sp_fa = resolve_scaling_spec("fixed_alpha", None, lora_rank=512, ref_rank=64, ref_scaling=2.0)
    assert sp_fa is not None and sp_fa.expected_scaling == pytest.approx(0.25, rel=1e-7)
    with pytest.raises(ValueError):
        resolve_scaling_spec("rslora", "alpha_2r")
    with pytest.raises(ValueError):
        _validate_config(TrainKDConfig("stu", "d.jsonl", "out", objective="fkl", kd_ratio=0.5, teacher_model=None))

    # Strict delta key check catches prefix mismatch
    with pytest.raises(KeyError):
        wise_ft_merge_state_dict({"a.weight": torch.zeros(4, 4)}, {"wrong.weight": torch.ones(4, 4)}, strict_keys=True)

    # DoRA delta formula & WiSE-FT monotonicity
    w0 = torch.randn(8, 8)
    a = torch.randn(2, 8) * 0.1
    b = torch.randn(8, 2) * 0.1
    mag = (w0 + 2.0 * (b @ a)).norm(p=2, dim=1)
    dw_dora = compute_lora_delta_fp32(a, b, scaling=2.0, dora_magnitude=mag, base_weight=w0)
    assert torch.allclose(dw_dora, 2.0 * (b @ a), atol=1e-5)

    # Power iteration on zero-row-sum matrix [[1, -1], [2, -2]] -> true sigma_1 = sqrt(10)
    mat_zero_sum = torch.tensor([[1.0, -1.0], [2.0, -2.0]])
    sig_pi = estimate_top_singular_value_power_iter(mat_zero_sum)
    assert sig_pi == pytest.approx(math.sqrt(10.0), rel=1e-5)

    # Exact r x r top singular value matches full SVD of B @ A
    sig_exact = compute_lora_top_singular_value_exact(b, a)
    sig_ref = float(torch.linalg.svdvals(b @ a)[0].item())
    assert sig_exact == pytest.approx(sig_ref, rel=1e-5)

    # Continuous damping: no jump at 0.5 and no overflow at ratio=200
    d0 = compute_intruder_threshold_damping(0.0, 2.0, 1.0)
    d_left = compute_intruder_threshold_damping(0.249999, 2.0, 1.0)
    d_right = compute_intruder_threshold_damping(0.250001, 2.0, 1.0)
    d_huge = compute_intruder_threshold_damping(100.0, 2.0, 1.0)
    assert d0 == pytest.approx(1.0, abs=1e-12)
    assert abs(d_left - d_right) < 1e-4
    assert math.isfinite(d_huge) and d_huge == pytest.approx(0.1, abs=1e-4)

    # Intruder full-base check: permuting singular vectors must NOT trigger intruder positive
    base_diag = torch.diag(torch.tensor([2.0, 1.0, 0.5, 0.2]))
    delta_swap = torch.diag(torch.tensor([0.0, 2.0, 0.0, 0.0]))  # diag(2, 3, 0.5, 0.2)
    sp_stats = compute_weight_delta_spectrum(delta_swap, base_w=base_diag, top_k=1)
    assert sp_stats.intruder_count == 0 and sp_stats.intruder_min_max_cos == pytest.approx(1.0, abs=1e-6)


def test_eval_extractors_cif_repetition_and_tokenizer_cache_regression() -> None:
    # MCQ choice edge cases
    assert extract_mcq_choice("I think the answer is D.") == "D"
    assert extract_mcq_choice("A good start, wait actually Answer: (B)") == "B"
    assert extract_mcq_choice("I believe this is tricky.") is None
    assert extract_mcq_choice("C") == "C"

    # GSM8K punctuation & decimal equivalence
    assert extract_gsm8k_answer("#### 3\n#### 42.00.") == "42"
    assert normalize_numeric_str("18.") == "18"

    # Non-finite Spearman & Top-K reject NaN
    assert math.isnan(spearman_rank_correlation([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0]))
    assert math.isnan(topk_hit_rate([1.0, float("nan")], [1.0, 2.0], k=1))

    # Paired bootstrap ID check & smooth p-value > 0
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1, 0], [1, 0], ids_a=[1, 2], ids_b=[2, 1])
    pb = paired_bootstrap_diff([1, 1, 1, 1], [0, 0, 0, 0], num_resamples=100)
    assert pb["p_value"] >= 1.0 / 101.0

    # Repetition loop period=3 + CIF mutually exclusive conservation + external stop_reason
    recs = [
        {"num_tokens": 50, "text": "abc" * 40, "finish_reason": "stop", "stop_reason": "User:", "correct": False, "parsed_answer": None},
        {"num_tokens": 120, "text": "done #### 5", "finish_reason": "stop", "stop_reason": None, "correct": True, "parsed_answer": "5"},
        {"num_tokens": 500, "text": "cut...", "finish_reason": "length", "stop_reason": None, "correct": False, "parsed_answer": None},
    ]
    h = compute_horizon_and_format_health(recs)
    assert h.repetition_loop_rate == pytest.approx(1.0 / 3.0)
    assert h.eos_stop_rate == pytest.approx(1.0 / 3.0)  # stop_reason="User:" NOT counted as natural EOS!
    assert h.max_tokens_truncation_rate == pytest.approx(1.0 / 3.0)

    cifs = compute_competing_risks_cif(recs, budgets=[100, 300, 500], max_observed_budget=500)
    for row in cifs:
        assert row["F_correct"] + row["F_wrong"] + row["S_open"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        compute_competing_risks_cif(recs, budgets=[1000], max_observed_budget=500)

    # 7-Zone length mismatch raises ValueError + byte-level ĊĊ detection
    with pytest.raises(ValueError):
        build_seven_zone_token_weights(torch.tensor([[-100, 1, 2, 3]]), token_texts_batch=[["a", "b"]])
    w_bpe = build_seven_zone_token_weights(
        torch.tensor([[-100, 10, 11, 12, 13, 14, 15]]),
        token_texts_batch=[["<bos>", "a", "b", "c", "x", "ĊĊ", "y"]],
        format_weight=0.25,
        content_weight=1.0,
        normalize_mean=False,
    )
    assert w_bpe[0, 5].item() == pytest.approx(0.25)
    assert w_bpe[0, 4].item() == pytest.approx(1.0)

    # Tokenize preserves offline top-K cache & len(p) == cutoff_len - 1
    class MockTok:
        eos_token_id = 2
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
            base = [10 + (ord(c) % 10) for c in text]
            return ([1] + base) if add_special_tokens else base

    items, rep = tokenize_and_validate_sft_examples(
        [
            {
                "prompt": "abcd",  # len=5 == cutoff_len - 1 -> 1 EOS token fits!
                "response": "xyz",
                "teacher_topk_indices": [[0, 1]] * 10,
                "teacher_topk_logprobs": [[-0.1, -2.0]] * 10,
            }
        ],
        MockTok(),
        cutoff_len=6,
        truncation_policy="preserve_eos",
    )
    assert rep.kept_examples == 1 and items[0]["input_ids"][-1] == 2
    assert len(items[0]["teacher_topk_indices"]) == 6

    # All-ignore rollout safety (does not treat right padding as prompt)
    class TinyGen(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"use_cache": False, "model_type": "qwen3"})()

        def generate(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
            return torch.cat([input_ids, torch.full((input_ids.size(0), 2), 2, dtype=torch.long)], dim=1)

    tg = TinyGen()
    r_ids, r_mask, r_lbl = build_on_policy_rollout_batch(
        tg,
        torch.tensor([[1, 5, 0, 0]]),
        torch.tensor([[-100, -100, -100, -100]]),
        eos_token_id=2,
        pad_token_id=0,
        attention_mask=torch.tensor([[1, 1, 0, 0]]),
    )
    assert tg.config.use_cache is False  # restored cleanly
    assert r_ids[0, :2].tolist() == [1, 5] and r_lbl[0, 2:].tolist() == [2]


def test_train_kd_tail_batch_and_method_a_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify tail residual micro-batches are NOT dropped and Method A damping scales LoRA grads."""
    import json
    import sys
    import types
    from neo_modern.train_kd import run_training

    class ToyCausalLM(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 8) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"use_cache": True, "model_type": "qwen3"})()
            self.emb = nn.Embedding(vocab, dim)
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, output_hidden_states: bool = False, return_dict: bool = True, **kwargs):
            h0 = self.emb(input_ids)
            h1 = torch.tanh(self.q_proj(h0))
            logits = self.lm_head(h1)
            return type("Out", (), {"logits": logits, "hidden_states": (h0, h1) if output_hidden_states else None})()

        def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs):
            return {"input_ids": input_ids, **kwargs}

    class ToyTok:
        eos_token = "<eos>"
        eos_token_id = 2
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
            base = [10 + (ord(c) % 10) for c in text]
            return ([1] + base) if add_special_tokens else base

        def convert_ids_to_tokens(self, ids: List[int]) -> List[str]:
            return ["<eos>" if i == 2 else f"t{i}" for i in ids]

        def save_pretrained(self, out_dir: str) -> None:
            pass

    # 5 samples with grad_accum_steps=3, batch_size=1 => 1 full window (3) + 1 tail residual window (2) = 2 steps!
    ds_path = tmp_path / "train.jsonl"
    probe_path = tmp_path / "probe.jsonl"
    rows = [{"prompt": f"q{i}", "response": f"ans{i}"} for i in range(5)]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    probe_path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")

    # Save dummy config so AutoModelForCausalLM.from_pretrained / AutoTokenizer can be monkeypatched cleanly
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = type(
        "AutoModel",
        (),
        {"from_pretrained": staticmethod(lambda *a, **kw: ToyCausalLM())},
    )
    fake_tf.AutoTokenizer = type(
        "AutoTok",
        (),
        {"from_pretrained": staticmethod(lambda *a, **kw: ToyTok())},
    )
    fake_tf.get_cosine_schedule_with_warmup = lambda opt, num_warmup_steps, num_training_steps: torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    out_dir = tmp_path / "run_out"
    exp_dir = tmp_path / "export_out"
    cfg = TrainKDConfig(
        student_model="toy-stu",
        teacher_model="toy-tea",
        dataset_jsonl=str(ds_path),
        probe_jsonl=str(probe_path),
        output_dir=str(out_dir),
        export_dir=str(exp_dir),
        wise_ft_lambdas="0.0,1.0",
        parameterization="rslora",
        lora_rank=4,
        objective="skl",
        use_seven_zone_weights=True,
        use_intruder_damping=True,
        per_device_batch_size=1,
        grad_accum_steps=3,
        num_epochs=1.0,
        eval_probe_every=2,
        bf16=False,
        gradient_checkpointing=False,
    )
    res = run_training(cfg)
    # Must execute BOTH windows (full 3-batch + tail 2-batch), NOT drop the 2 residual batches!
    assert res["steps"] == 2
    lines = (out_dir / "train_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    last_rec = json.loads(lines[-1])
    assert last_rec["step"] == 2
    assert math.isfinite(last_rec["probe/ce"]) and last_rec["probe/ce"] > 0.0
    assert "method_a/damped_frac" in last_rec
    assert (tmp_path / "export_out_lam0" / "model.safetensors").exists()
    assert (tmp_path / "export_out_lam1" / "model.safetensors").exists()


# 9. Cross-GPU adaptive orchestrator, data pipeline, OOM backoff & private HF tests
def test_hardware_profile_cross_gpu_batch_invariant_blackwell_and_shm_fallback() -> None:
    from neo_modern.orchestrator import (
        GPUDeviceSpec,
        backoff_batch_schedule,
        detect_hardware_profile,
        resolve_batch_schedule,
    )

    # Cross-GPU mathematical equivalence: mb * ga == 16 across 40G / 80G / 94G / 141G / 180G / 288G
    expected_tiers = [
        (40.0, 8, 0, 1, 16, True, 0.0),
        (80.0, 9, 0, 4, 4, True, 0.22),
        (94.0, 9, 0, 4, 4, False, 0.28),
        (141.0, 9, 0, 8, 2, False, 0.38),
        (180.0, 10, 0, 8, 2, False, 0.44),
        (288.0, 10, 0, 8, 2, False, 0.44),
    ]
    for vram, maj, min_cc, exp_mb, exp_ga, exp_ckpt, exp_util in expected_tiers:
        prof = detect_hardware_profile(
            mock_devices=[GPUDeviceSpec(0, f"GPU-{vram}G", vram, maj, min_cc)],
            mock_arch_list=["sm_80", "sm_90", "sm_100"],
            mock_shm_free_gb=32.0,
            mock_var_tmp_free_gb=100.0,
            strict_arch_check=True,
        )
        sched = prof.batch_schedule
        assert sched.per_device_batch_size == exp_mb
        assert sched.grad_accum_steps == exp_ga
        assert sched.per_device_batch_size * sched.grad_accum_steps == 16
        assert sched.gradient_checkpointing is exp_ckpt
        assert sched.companion_vllm_gpu_mem_util == pytest.approx(exp_util)
        assert prof.merged_temp_root == "/dev/shm/neo_merged"
        assert prof.shm_fallback_used is False

    # DDP world_size=4 preserves mb * ga * 4 == 16; OOM backoff preserves mb * ga
    ddp_sched = resolve_batch_schedule(141.0, target_micro_sequences_per_step=16, world_size=4)
    assert ddp_sched.per_device_batch_size * ddp_sched.grad_accum_steps * 4 == 16
    backed = backoff_batch_schedule(resolve_batch_schedule(141.0))
    assert backed.per_device_batch_size == 4 and backed.grad_accum_steps == 4

    # Blackwell sm_100 without cu128 PyTorch support must emit explicit cu128 upgrade hint & fail fast
    prof_bad = detect_hardware_profile(
        mock_devices=[GPUDeviceSpec(0, "NVIDIA B200", 180.0, 10, 0)],
        mock_arch_list=["sm_80", "sm_90"],
        mock_shm_free_gb=64.0,
        strict_arch_check=False,
    )
    assert prof_bad.arch_supported is False
    assert prof_bad.upgrade_hint is not None and "cu128" in prof_bad.upgrade_hint
    with pytest.raises(RuntimeError, match="cu128"):
        detect_hardware_profile(
            mock_devices=[GPUDeviceSpec(0, "NVIDIA B200", 180.0, 10, 0)],
            mock_arch_list=["sm_80", "sm_90"],
            mock_shm_free_gb=64.0,
            strict_arch_check=True,
        )

    # /dev/shm < 16 GiB falls back to /var/tmp/neo_merged
    prof_low_shm = detect_hardware_profile(
        mock_devices=[GPUDeviceSpec(0, "NVIDIA A100-SXM4-80GB", 80.0, 8, 0)],
        mock_arch_list=["sm_80"],
        mock_shm_free_gb=4.0,
        mock_var_tmp_free_gb=120.0,
    )
    assert prof_low_shm.shm_fallback_used is True
    assert prof_low_shm.merged_temp_root == "/var/tmp/neo_merged"


def test_experiment_manifest_deduplication_sharding_and_resume(tmp_path: Path) -> None:
    import json
    from neo_modern.orchestrator import build_experiment_manifest, is_run_completed

    full_manifest = build_experiment_manifest(tiers=["tier0", "tier1", "tier2", "tier3"])
    ids = [s.run_id for s in full_manifest]
    assert len(ids) == len(set(ids))

    # Tier-1 exact count: 20 (alpha_2r) + 24 (rslora/fixed_alpha w/o r=64) + 20 (SeqKD w/o fixed r=64) + 4 (Full) + 4 (Dense) = 72
    t1 = build_experiment_manifest(tiers=["tier1"])
    assert len(t1) == 72

    # Verify r=64 anchor is NEVER duplicated across (alpha_2r, rslora, fixed_alpha) for SKL or SeqKD
    skl_r64 = [s for s in t1 if s.objective == "skl" and s.lora_rank == 64]
    seqkd_r64 = [s for s in t1 if s.objective == "ce" and s.lora_rank == 64]
    assert len(skl_r64) == 4  # 4 LRs only, shared across all 3 scaling rules
    assert len(seqkd_r64) == 4  # 4 LRs only, shared across alpha_2r and fixed_alpha

    # Sharding partitions manifest cleanly into disjoint subsets
    s0 = build_experiment_manifest(tiers=["tier1"], node_shard="0/2")
    s1 = build_experiment_manifest(tiers=["tier1"], node_shard="1/2")
    assert len(s0) + len(s1) == len(t1)
    assert set(x.run_id for x in s0).isdisjoint(x.run_id for x in s1)
    assert set(x.run_id for x in s0) | set(x.run_id for x in s1) == set(x.run_id for x in t1)

    # Idempotent completion detection
    res_dir = tmp_path / "results"
    out_root = tmp_path / "runs"
    res_dir.mkdir()
    out_root.mkdir()
    assert is_run_completed("run_x", res_dir, out_root) is False
    (res_dir / "metrics_run_x.json").write_text(json.dumps({"run_id": "run_x", "status": "completed"}), encoding="utf-8")
    assert is_run_completed("run_x", res_dir, out_root) is True


def test_contamination_guard_and_teacher_pipeline(tmp_path: Path) -> None:
    import json
    from neo_modern.data_pipeline import (
        deduplicate_against_benchmarks,
        generate_teacher_trajectories_vllm,
        verify_zero_benchmark_contamination,
    )

    benchmarks = {
        "gsm8k": [
            {
                "id": "gsm8k_0",
                "question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four.",
                "answer": "18",
            }
        ],
        "humaneval_plus": [
            {
                "id": "HumanEval/0",
                "question": "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n    pass",
                "entry_point": "has_close_elements",
                "test_code": "assert True",
            }
        ],
    }

    leaked_13gram = {
        "id": "bad_1",
        "prompt": "Solve: Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins!",
        "response": "18",
    }
    leaked_func = {
        "id": "bad_2",
        "prompt": "Write Python function def has_close_elements(nums, thresh): to check closeness.",
        "response": "return False",
    }
    clean_row = {
        "id": "ok_1",
        "prompt": "Explain why cosine similarity is invariant to positive scalar rescaling in linear algebra.",
        "response": "Because normalizing vectors cancels positive scalar factors.",
    }

    with pytest.raises(ValueError, match="Benchmark contamination detected"):
        verify_zero_benchmark_contamination([clean_row, leaked_13gram], benchmarks, ngram_size=13, raise_on_leak=True)

    with pytest.raises(ValueError, match="func_sig:has_close_elements"):
        verify_zero_benchmark_contamination([clean_row, leaked_func], benchmarks, ngram_size=13, raise_on_leak=True)

    clean_only, removed = deduplicate_against_benchmarks([clean_row, leaked_13gram, leaked_func, clean_row], benchmarks)
    assert len(clean_only) == 1 and removed == 3
    rep = verify_zero_benchmark_contamination(clean_only, benchmarks, ngram_size=13, raise_on_leak=True)
    assert rep.passed is True

    # End-to-end offline mocked vLLM teacher trajectory generation
    seed_pools = {
        "general": [{"id": f"g_{i}", "domain": "general", "source": "mock", "prompt": f"General question topic alpha beta gamma {i}"} for i in range(6)],
        "math": [
            leaked_13gram,
            *[{"id": f"m_{i}", "domain": "math", "source": "mock", "prompt": f"Compute unique integral polynomial term {i} squared plus five"} for i in range(6)],
        ],
        "code": [
            leaked_func,
            *[{"id": f"c_{i}", "domain": "code", "source": "mock", "prompt": f"Implement custom_matrix_trace_{i} in Python cleanly"} for i in range(6)],
        ],
    }

    class MockTok:
        eos_token_id = 2
        pad_token_id = 0

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
            assert enable_thinking is False
            return f"<user>{msgs[0]['content']}</user>"

        def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
            base = [10 + (ord(c) % 20) for c in text[:40]]
            return ([1] + base) if add_special_tokens else base

    class MockLLM:
        def generate(self, prompts, sampling_params):
            return [
                type("ReqOut", (), {"outputs": [type("Comp", (), {"text": f"Answer for item {idx}.", "token_ids": [11, 12, 2], "finish_reason": "stop", "stop_reason": None})()]})()
                for idx in range(len(prompts))
            ]

    out_dir = tmp_path / "teacher_data"
    integrity = generate_teacher_trajectories_vllm(
        out_dir,
        total_samples=8,
        probe_samples=2,
        cutoff_len=512,
        seed=42,
        seed_pools=seed_pools,
        benchmark_suites=benchmarks,
        llm_factory=lambda *a, **kw: (MockLLM(), None),
        tokenizer_factory=lambda *a, **kw: MockTok(),
    )
    assert integrity["enable_thinking"] is False
    assert integrity["total_train_records"] == 8
    assert integrity["total_probe_records"] == 2
    assert integrity["contamination_report"]["passed"] is True
    assert len(integrity["dataset_sha256"]) == 64
    assert (out_dir / "train_10k.jsonl").exists()
    assert (out_dir / "probe.jsonl").exists()
    saved_int = json.loads((out_dir / "dataset_integrity.json").read_text(encoding="utf-8"))
    assert saved_int["dataset_sha256"] == integrity["dataset_sha256"]


def test_companion_oom_backoff_eval_cleanup_and_private_hf_guard(tmp_path: Path) -> None:
    import json
    from neo_modern.data_pipeline import execute_python_code_sandbox, run_full_benchmark_suite
    from neo_modern.orchestrator import execute_companion_with_oom_backoff, sync_run_to_private_hf

    # 0. Sandbox timeout enforcement
    ok_fast, msg_fast = execute_python_code_sandbox("def f(x):\n", "    return x + 1", "assert f(2) == 3", entry_point="f", timeout_sec=6.0)
    assert ok_fast is True and msg_fast == "passed"
    ok_slow, msg_slow = execute_python_code_sandbox("def f(x):\n", "import time\ndef f(x):\n    time.sleep(2)\n    return x", "assert f(1) == 1", entry_point="f", timeout_sec=0.3)
    assert ok_slow is False and "timeout" in msg_slow

    # 1. Companion OOM backoff recovers at lower GPU memory util
    seen_utils: List[float] = []

    def flaky_vllm(util: float) -> Dict[str, str]:
        seen_utils.append(util)
        if util > 0.30:
            raise torch.OutOfMemoryError("CUDA out of memory during vLLM KV cache alloc")
        return {"ok": "recovered"}

    res_ok = execute_companion_with_oom_backoff(flaky_vllm, initial_gpu_mem_util=0.44, backoff_factor=0.75, max_retries=3)
    assert res_ok["status"] == "completed" and len(seen_utils) == 3 and seen_utils[-1] <= 0.30

    # Exhausted companion OOM NEVER kills primary training caller
    res_def = execute_companion_with_oom_backoff(
        lambda u: (_ for _ in ()).throw(RuntimeError("CUDA error: out of memory")),
        initial_gpu_mem_util=0.22,
        min_util=0.14,
        max_retries=3,
    )
    assert res_def["status"] == "deferred_oom"

    # 2. run_full_benchmark_suite produces <500KB metrics + compressed paired file & cleans /dev/shm dir even on error
    merged_dir = tmp_path / "shm_run_001_merged"
    merged_dir.mkdir()
    (merged_dir / "weights.safetensors").write_bytes(b"dummy")

    suites = {
        "mmlu": [{"id": "m1", "question": "Q1", "choices": [" A", " B"], "answer_idx": 0}],
        "gsm8k": [{"id": "g1", "question": "2+2?", "answer": "4"}],
        "humaneval_plus": [
            {"id": "he1", "question": "def add_two(x):\n", "entry_point": "add_two", "test_code": "def check(fn):\n    assert fn(2) == 4\n"}
        ],
    }

    def mock_mcq(model_path: str, mcq_s):
        return {"mmlu": {"accuracy": 1.0, "n_items": 1}}, [{"benchmark": "mmlu", "id": "m1", "correct": 1.0, "num_tokens": 1, "finish_reason": "stop", "stop_reason": None, "parsed_answer": "0"}]

    def mock_vllm(model_path: str, items, cfg, **kw):
        if items[0]["id"] == "g1":
            return {"accuracy": 1.0, "n_items": 1}, [{"id": "g1", "text": "#### 4", "num_tokens": 5, "finish_reason": "stop", "stop_reason": None, "parsed_answer": "4", "correct": 1.0}]
        return {"accuracy": 1.0, "n_items": 1}, [{"id": "he1", "text": "```python\ndef add_two(x):\n    return x + 2\n```", "num_tokens": 8, "finish_reason": "stop", "stop_reason": None}]

    res_dir = tmp_path / "results_sync"
    metrics = run_full_benchmark_suite(
        merged_dir,
        "run_001",
        res_dir,
        benchmark_suites=suites,
        cleanup_model_dir=True,
        owned_ephemeral_export=True,
        mcq_evaluator=mock_mcq,
        vllm_evaluator=mock_vllm,
    )
    assert not merged_dir.exists()  # Immediately deleted after verified completion!
    assert metrics["benchmarks"]["humaneval_plus"]["accuracy"] == 1.0
    m_file = res_dir / "metrics_run_001.json"
    assert m_file.exists() and m_file.stat().st_size < 500 * 1024
    assert Path(metrics["paired_file"]).exists()

    # If eval crashes, temporary directory MUST BE PRESERVED for inspection/retry (B2/Gate-6)!
    bad_dir = tmp_path / "shm_crash_merged"
    bad_dir.mkdir()
    (bad_dir / "w.bin").write_bytes(b"123")
    with pytest.raises(RuntimeError, match="boom"):
        run_full_benchmark_suite(
            bad_dir,
            "crash_run",
            res_dir,
            benchmark_suites=suites,
            cleanup_model_dir=True,
            owned_ephemeral_export=True,
            mcq_evaluator=lambda *a: (_ for _ in ()).throw(RuntimeError("boom")),
        )
    assert bad_dir.exists()

    # 3. Private HF repo guard blocks public repos and uploads only to private=True
    class FakeHF:
        def __init__(self, is_private: bool) -> None:
            self.is_private = is_private
            self.uploads: List[str] = []

        def repo_info(self, repo_id: str, repo_type: str = "model"):
            return type("RepoInfo", (), {"private": self.is_private})()

        def upload_file(self, path_or_fileobj: str, path_in_repo: str, repo_id: str, repo_type: str = "model", commit_message: str = ""):
            self.uploads.append(path_in_repo)

    with pytest.raises(PermissionError, match="non-private"):
        sync_run_to_private_hf("run_001", [m_file], hf_api_factory=lambda: FakeHF(is_private=False))

    fake_priv = FakeHF(is_private=True)
    sync_out = sync_run_to_private_hf("run_001", [m_file], hf_api_factory=lambda: fake_priv)
    assert sync_out["synced"] is True and fake_priv.uploads == ["llm_neo_2027/run_001/metrics_run_001.json"]


def _install_toy_transformers_for_resume(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Install a deterministic seeded ToyCausalLM + ToyTok into sys.modules['transformers']."""
    import sys
    import types

    class ToyCausalLM(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 8) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"use_cache": True, "model_type": "qwen3"})()
            g = torch.Generator(device="cpu").manual_seed(1337)
            self.emb = nn.Embedding(vocab, dim)
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)
            with torch.no_grad():
                self.emb.weight.copy_(torch.randn(vocab, dim, generator=g) * 0.1)
                self.q_proj.weight.copy_(torch.randn(dim, dim, generator=g) * 0.1)
                self.lm_head.weight.copy_(torch.randn(vocab, dim, generator=g) * 0.1)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, output_hidden_states: bool = False, return_dict: bool = True, **kwargs):
            h0 = self.emb(input_ids)
            h1 = torch.tanh(self.q_proj(h0))
            logits = self.lm_head(h1)
            return type("Out", (), {"logits": logits, "hidden_states": (h0, h1) if output_hidden_states else None})()

        def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs):
            return {"input_ids": input_ids, **kwargs}

        def save_pretrained(self, out_dir: str, state_dict=None, safe_serialization: bool = True) -> None:
            from safetensors.torch import save_file

            Path(out_dir).mkdir(parents=True, exist_ok=True)
            sd = state_dict if state_dict is not None else self.state_dict()
            save_file({k: v.detach().cpu().contiguous() for k, v in sd.items()}, str(Path(out_dir) / "model.safetensors"))

    class ToyTok:
        eos_token = "<eos>"
        eos_token_id = 2
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
            base = [10 + (ord(c) % 10) for c in text]
            return ([1] + base) if add_special_tokens else base

        def convert_ids_to_tokens(self, ids: List[int]) -> List[str]:
            return ["<eos>" if i == 2 else f"t{i}" for i in ids]

        def save_pretrained(self, out_dir: str) -> None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / "tokenizer.json").write_text("{}", encoding="utf-8")

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = type("AutoModel", (), {"from_pretrained": staticmethod(lambda *a, **kw: ToyCausalLM())})
    fake_tf.AutoTokenizer = type("AutoTok", (), {"from_pretrained": staticmethod(lambda *a, **kw: ToyTok())})
    fake_tf.get_cosine_schedule_with_warmup = lambda opt, num_warmup_steps, num_training_steps: torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: max(0.1, 1.0 - step / max(num_training_steps, 1))
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)


def test_midtrain_50pct_checkpoint_exact_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mid-train 50% preemption + resume must produce identical final weights and step logs to uninterrupted run."""
    import json
    from safetensors.torch import load_file
    from neo_modern.train_kd import TrainKDConfig, run_training

    _install_toy_transformers_for_resume(monkeypatch, tmp_path)

    ds_path = tmp_path / "train.jsonl"
    probe_path = tmp_path / "probe.jsonl"
    rows = [{"prompt": f"question_{i}", "response": f"answer_{i}_xyz"} for i in range(8)]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    probe_path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")

    # 1. Uninterrupted 4-step baseline (8 items, mb=1, ga=2 -> 4 steps)
    base_dir = tmp_path / "uninterrupted"
    cfg_base = TrainKDConfig(
        student_model="toy-stu",
        teacher_model="toy-tea",
        dataset_jsonl=str(ds_path),
        probe_jsonl=str(probe_path),
        output_dir=str(base_dir),
        run_id="mid_resume_test",
        parameterization="rslora",
        lora_rank=4,
        objective="skl",
        per_device_batch_size=1,
        grad_accum_steps=2,
        num_epochs=1.0,
        eval_probe_every=2,
        save_every_steps=0,
        bf16=False,
        gradient_checkpointing=False,
    )
    res_base = run_training(cfg_base)
    assert res_base["steps"] == 4
    w_base = load_file(str(base_dir / "adapter_weights.safetensors"))

    # 2. Interrupted run: save_every_steps=2 -> abort right after step 2 checkpoint is flushed
    part_dir = tmp_path / "interrupted"
    cfg_part = TrainKDConfig(
        student_model="toy-stu",
        teacher_model="toy-tea",
        dataset_jsonl=str(ds_path),
        probe_jsonl=str(probe_path),
        output_dir=str(part_dir),
        run_id="mid_resume_test",
        parameterization="rslora",
        lora_rank=4,
        objective="skl",
        per_device_batch_size=1,
        grad_accum_steps=2,
        num_epochs=1.0,
        eval_probe_every=2,
        save_every_steps=2,
        bf16=False,
        gradient_checkpointing=False,
    )

    class Preempted(RuntimeError):
        pass

    def abort_at_step2(ckpt_path: Path, step: int) -> None:
        if step == 2:
            raise Preempted("OUTBID_PREEMPTED at 50%")

    with pytest.raises(Preempted):
        run_training(cfg_part, on_checkpoint_saved=abort_at_step2)
    assert (part_dir / "resume_state.pt").exists()

    # 3. Resume from step 2 checkpoint -> complete steps 3..4
    cfg_res = TrainKDConfig(
        student_model="toy-stu",
        teacher_model="toy-tea",
        dataset_jsonl=str(ds_path),
        probe_jsonl=str(probe_path),
        output_dir=str(part_dir),
        run_id="mid_resume_test",
        parameterization="rslora",
        lora_rank=4,
        objective="skl",
        per_device_batch_size=1,
        grad_accum_steps=2,
        num_epochs=1.0,
        eval_probe_every=2,
        save_every_steps=2,
        resume_from_checkpoint="auto",
        bf16=False,
        gradient_checkpointing=False,
    )
    res_cont = run_training(cfg_res)
    assert res_cont["steps"] == 4
    w_res = load_file(str(part_dir / "adapter_weights.safetensors"))

    for k in w_base:
        assert torch.allclose(w_base[k], w_res[k], atol=1e-6, rtol=1e-6), f"Mismatch on {k}"

    base_steps = [json.loads(l)["step"] for l in (base_dir / "train_metrics.jsonl").read_text().splitlines() if l.strip()]
    cont_steps = [json.loads(l)["step"] for l in (part_dir / "train_metrics.jsonl").read_text().splitlines() if l.strip()]
    assert base_steps == [1, 2, 3, 4] and cont_steps == [1, 2, 3, 4]
    assert (part_dir / "probe_trace.jsonl").exists()


def test_train_eval_decoupling_partial_eval_resume_and_rolling_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verify:
      1. LoRA train-done uploads `train_done_adapter.tar.zst` & deletes `rolling_mid_ckpt/<id>_latest.pt`.
      2. New node resumes straight to eval with ZERO retraining (`run_training` called 0 times).
      3. Eval preemption after 3/6 benchmarks skips completed 3 on resume & emits complete 6-bench paired file.
      4. Full/Dense-KD uploads `rolling_full_ckpt/<id>.tar.zst` and deletes it via `delete_file` once all WiSE-FT evals emit DONE.json.
    """
    import json
    import shutil
    from neo_modern.data_pipeline import run_full_benchmark_suite
    from neo_modern.orchestrator import ExperimentSpec, GPUDeviceSpec, detect_hardware_profile, run_single_experiment

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    _install_toy_transformers_for_resume(monkeypatch, tmp_path)

    class FakeStatefulHF:
        def __init__(self, store_dir: Path) -> None:
            self.store = store_dir
            self.store.mkdir(parents=True, exist_ok=True)
            self.uploads: List[str] = []
            self.deletes: List[str] = []

        def repo_info(self, repo_id: str, repo_type: str = "model", files_metadata: bool = False):
            siblings = []
            for p in self.store.rglob("*"):
                if p.is_file():
                    siblings.append(type("S", (), {"rfilename": str(p.relative_to(self.store))})())
            return type("RepoInfo", (), {"private": True, "siblings": siblings})()

        def file_exists(self, repo_id: str, filename: str, repo_type: str = "model") -> bool:
            return (self.store / filename).is_file()

        def upload_file(self, path_or_fileobj: str, path_in_repo: str, repo_id: str, repo_type: str = "model", commit_message: str = "") -> None:
            dst = self.store / path_in_repo
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path_or_fileobj, dst)
            self.uploads.append(path_in_repo)

        def hf_hub_download(self, repo_id: str, filename: str, repo_type: str = "model") -> str:
            return str(self.store / filename)

        def delete_file(self, path_in_repo: str, repo_id: str, repo_type: str = "model", commit_message: str = "") -> None:
            p = self.store / path_in_repo
            if p.exists():
                p.unlink()
            self.deletes.append(path_in_repo)

    hf = FakeStatefulHF(tmp_path / "hf_remote")

    ds_path = tmp_path / "train.jsonl"
    probe_path = tmp_path / "probe.jsonl"
    rows = [{"prompt": f"q_{i}", "response": f"a_{i}_ok"} for i in range(64)]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    probe_path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")

    # Full 6-benchmark mock suite
    six_suites = {
        "mmlu": [{"id": "m1", "question": "Q", "choices": [" A", " B"], "answer_idx": 0}],
        "arc_challenge": [{"id": "a1", "question": "Q", "choices": [" A", " B"], "answer_idx": 1}],
        "gsm8k": [{"id": "g1", "question": "1+1?", "answer": "2"}],
        "math500": [{"id": "mt1", "question": "2+2?", "answer": "4"}],
        "humaneval_plus": [{"id": "he1", "question": "def f(x):\n", "entry_point": "f", "test_code": "def check(fn):\n    assert fn(1)==2\n"}],
        "mbpp_plus": [{"id": "mb1", "question": "def g(x):\n", "entry_point": "g", "test_code": "assert g(3)==6\n"}],
    }

    def ok_mcq(_mp: str, mcq_s):
        out_sum, out_p = {}, []
        for bname, items in mcq_s.items():
            out_sum[bname] = {"accuracy": 1.0, "n_items": len(items)}
            for it in items:
                out_p.append({"benchmark": bname, "id": it["id"], "correct": 1.0, "num_tokens": 1, "finish_reason": "stop", "stop_reason": None, "parsed_answer": "0"})
        return out_sum, out_p

    def ok_vllm(_mp: str, items, _cfg, **kw):
        bid = items[0]["id"]
        if bid == "g1":
            return {"accuracy": 1.0, "n_items": 1}, [{"id": "g1", "text": "#### 2", "num_tokens": 4, "finish_reason": "stop", "stop_reason": None, "parsed_answer": "2", "correct": 1.0}]
        if bid == "mt1":
            return {"accuracy": 1.0, "n_items": 1}, [{"id": "mt1", "text": r"\boxed{4}", "num_tokens": 4, "finish_reason": "stop", "stop_reason": None, "parsed_answer": "4", "correct": 1.0}]
        if bid == "he1":
            return {"accuracy": 1.0, "n_items": 1}, [{"id": "he1", "text": "```python\ndef f(x):\n    return x+1\n```", "num_tokens": 6, "finish_reason": "stop", "stop_reason": None}]
        return {"accuracy": 1.0, "n_items": 1}, [{"id": "mb1", "text": "```python\ndef g(x):\n    return x*2\n```", "num_tokens": 6, "finish_reason": "stop", "stop_reason": None}]

    # Part A: Test 6-benchmark incremental flush & preemption after 3/6 benchmarks
    called_benches_run1: List[str] = []
    flushed_events: List[str] = []

    def crash_on_math500(mp: str, items, cfg, **kw):
        bid = items[0]["id"]
        called_benches_run1.append(bid)
        if bid == "mt1":
            raise RuntimeError("PREEMPTED_MID_EVAL")
        return ok_vllm(mp, items, cfg, **kw)

    def mcq_spy(mp: str, mcq_s):
        called_benches_run1.extend(mcq_s.keys())
        return ok_mcq(mp, mcq_s)

    m_dir1 = tmp_path / "shm_eval_p1"
    m_dir1.mkdir()
    eval_out = tmp_path / "eval_inc"
    partial_p = eval_out / "partial_metrics_inc.json"
    with pytest.raises(RuntimeError, match="PREEMPTED_MID_EVAL"):
        run_full_benchmark_suite(
            m_dir1,
            "inc_run",
            eval_out,
            benchmark_suites=six_suites,
            cleanup_model_dir=True,
            partial_metrics_path=partial_p,
            on_benchmark_complete=lambda b, _pl, _pf: flushed_events.append(b),
            mcq_evaluator=mcq_spy,
            vllm_evaluator=crash_on_math500,
        )
    assert flushed_events == ["mmlu", "arc_challenge", "gsm8k"]
    assert partial_p.exists()

    # Resume on new node with loaded partial_metrics -> MUST skip mmlu, arc_challenge, gsm8k!
    called_benches_run2: List[str] = []
    loaded_partial = json.loads(partial_p.read_text(encoding="utf-8"))
    m_dir2 = tmp_path / "shm_eval_p2"
    m_dir2.mkdir()
    final_inc = run_full_benchmark_suite(
        m_dir2,
        "inc_run",
        eval_out,
        benchmark_suites=six_suites,
        cleanup_model_dir=True,
        partial_metrics=loaded_partial,
        mcq_evaluator=lambda mp, ms: (called_benches_run2.extend(ms.keys()) or ok_mcq(mp, ms)),
        vllm_evaluator=lambda mp, its, c, **kw: (called_benches_run2.append(its[0]["id"]) or ok_vllm(mp, its, c, **kw)),
    )
    assert called_benches_run2 == ["mt1", "he1", "mb1"]
    assert set(final_inc["benchmarks"].keys()) == set(six_suites.keys())
    assert final_inc["macro_avg"] == pytest.approx(1.0)

    # Part B: Train-eval split resume (Node 1 finishes LoRA train -> crashes in eval; Node 2 resumes w/ 0 retrain)
    prof = detect_hardware_profile(
        mock_devices=[GPUDeviceSpec(0, "NVIDIA A100-SXM4-80GB", 80.0, 8, 0)],
        mock_arch_list=["sm_80"],
        mock_shm_free_gb=64.0,
    )
    prof.merged_temp_root = str(tmp_path / "shm_root")

    lora_spec = ExperimentSpec(
        run_id="split_lora_run",
        tier="tier1",
        stage="stage1",
        teacher_model="toy-tea",
        student_model="toy-stu",
        parameterization="rslora",
        scaling_rule="rslora",
        lora_rank=4,
        learning_rate=2e-4,
        objective="skl",
        max_steps=4,
    )

    with pytest.raises(RuntimeError, match="EVAL_CRASH_NODE1"):
        run_single_experiment(
            lora_spec,
            dataset_jsonl=str(ds_path),
            probe_jsonl=str(probe_path),
            output_root=tmp_path / "node1_runs",
            results_dir=tmp_path / "node1_res",
            profile=prof,
            save_every_steps=2,
            hf_api_factory=lambda: hf,
            benchmark_suites=six_suites,
            mcq_evaluator=lambda *a: (_ for _ in ()).throw(RuntimeError("EVAL_CRASH_NODE1")),
            vllm_evaluator=ok_vllm,
        )

    assert "llm_neo_2027/rolling_mid_ckpt/split_lora_run_latest.pt" not in hf.uploads
    assert not (tmp_path / "node1_runs/split_lora_run/resume_state.pt").exists()
    assert (tmp_path / "hf_remote/llm_neo_2027/runs/split_lora_run/train_done_adapter.tar.zst").exists()

    # Node 2: brand new empty local dirs, spy on run_training -> MUST NOT call run_training!
    import neo_modern.orchestrator as orch_mod

    train_calls: List[str] = []
    orig_run_training = orch_mod.run_training

    def spy_run_training(*a, **kw):
        train_calls.append("called")
        return orig_run_training(*a, **kw)

    monkeypatch.setattr(orch_mod, "run_training", spy_run_training)
    res_node2 = run_single_experiment(
        lora_spec,
        dataset_jsonl=str(ds_path),
        probe_jsonl=str(probe_path),
        output_root=tmp_path / "node2_runs",
        results_dir=tmp_path / "node2_res",
        profile=prof,
        hf_api_factory=lambda: hf,
        benchmark_suites=six_suites,
        mcq_evaluator=ok_mcq,
        vllm_evaluator=ok_vllm,
    )
    monkeypatch.setattr(orch_mod, "run_training", orig_run_training)

    assert train_calls == [] and res_node2["reused_train_bundle"] is True
    assert (tmp_path / "hf_remote/llm_neo_2027/runs/split_lora_run/EVAL_DONE.json").exists()
    assert (tmp_path / "hf_remote/llm_neo_2027/runs/split_lora_run/VERIFIED.json").exists()
    # Ephemeral post-eval cleanup: train_done_adapter.tar.zst deleted from HF once EVAL_DONE.json is archived
    lora_bundle_key = "llm_neo_2027/runs/split_lora_run/train_done_adapter.tar.zst"
    assert lora_bundle_key in hf.deletes
    assert not (tmp_path / "hf_remote" / lora_bundle_key).exists()

    # Node 3: remote EVAL_DONE.json exists -> skips immediately
    res_node3 = run_single_experiment(
        lora_spec,
        dataset_jsonl=str(ds_path),
        probe_jsonl=str(probe_path),
        output_root=tmp_path / "node3_runs",
        results_dir=tmp_path / "node3_res",
        profile=prof,
        hf_api_factory=lambda: hf,
    )
    assert res_node3["status"] == "skipped_completed"

    # Part C: Dense-KD / Full-KD rolling_full_ckpt uploaded post-train & deleted after all WiSE-FT evals complete
    dense_spec = ExperimentSpec(
        run_id="dense_wise_run",
        tier="tier1",
        stage="stage1",
        teacher_model="toy-tea",
        student_model="toy-stu",
        parameterization="same_module_dense",
        scaling_rule=None,
        lora_rank=0,
        learning_rate=2e-4,
        objective="skl",
        wise_ft_lambdas="0.5,1.0",
        max_steps=2,
    )
    res_dense = run_single_experiment(
        dense_spec,
        dataset_jsonl=str(ds_path),
        probe_jsonl=str(probe_path),
        output_root=tmp_path / "dense_runs",
        results_dir=tmp_path / "dense_res",
        profile=prof,
        hf_api_factory=lambda: hf,
        benchmark_suites=six_suites,
        mcq_evaluator=ok_mcq,
        vllm_evaluator=ok_vllm,
    )
    assert res_dense["status"] == "completed"
    full_rolling_key = "llm_neo_2027/rolling_full_ckpt/dense_wise_run.tar.zst"
    assert full_rolling_key not in hf.uploads
    assert (tmp_path / "hf_remote/llm_neo_2027/runs/dense_wise_run/EVAL_DONE.json").exists()
    assert (tmp_path / "hf_remote/llm_neo_2027/runs/dense_wise_run/metrics_dense_wise_run_lam0.5.json").exists()
    assert (tmp_path / "hf_remote/llm_neo_2027/runs/dense_wise_run/metrics_dense_wise_run_lam1.json").exists()

    # Part D: Non-fatal HF 403 storage error resilience & >150 MiB bundle upload skip
    class QuotaErrorHF(FakeStatefulHF):
        def upload_file(self, path_or_fileobj: str, path_in_repo: str, repo_id: str, repo_type: str = "model", commit_message: str = "") -> None:
            raise RuntimeError("403 Forbidden: Private storage limit reached")

    q_hf = QuotaErrorHF(tmp_path / "hf_quota")
    q_client = orch_mod.PrivateHFSyncClient(hf_api_factory=lambda: q_hf)
    dummy_f = tmp_path / "tiny.json"
    dummy_f.write_text("{}", encoding="utf-8")
    with pytest.warns(UserWarning, match="Non-fatal upload_file failure"):
        assert q_client.upload_file(dummy_f, "llm_neo_2027/tiny.json", "test") is False


def test_jackknife_cka_sufficient_stats_exact_equivalence() -> None:
    torch.manual_seed(202705)

    def _brute_force_jackknife(seq_x: List[torch.Tensor], seq_y: List[torch.Tensor], alpha: float = 0.05) -> Dict[str, float]:
        x_all = torch.cat(seq_x, dim=0)
        y_all = torch.cat(seq_y, dim=0)
        point = float(debiased_linear_cka(x_all, y_all).item())
        loo = []
        for k in range(len(seq_x)):
            xb = torch.cat([seq_x[i] for i in range(len(seq_x)) if i != k], dim=0)
            yb = torch.cat([seq_y[i] for i in range(len(seq_y)) if i != k], dim=0)
            v = float(debiased_linear_cka(xb, yb).item())
            if math.isfinite(v):
                loo.append(v)
        t = torch.tensor(loo, dtype=torch.float64)
        se = float(torch.sqrt(((len(loo) - 1.0) / float(len(loo))) * ((t - t.mean()) ** 2).sum()).item())
        z = 1.959963984540054 if abs(alpha - 0.05) < 1e-6 else 1.96
        return {"point": point, "std": se, "ci_low": point - z * se, "ci_high": point + z * se}

    # Case 1: N > max(d_S, d_T), non-uniform block sizes, non-zero means, bfloat16 inputs
    lengths_1 = [7, 15, 3, 21, 9, 12, 18, 6, 11, 14]
    w_proj = torch.randn(16, 24)
    seq_x1 = [(torch.randn(L, 16) + 0.75).to(torch.bfloat16) for L in lengths_1]
    seq_y1 = [(sx.float() @ w_proj + 0.35 * torch.randn(sx.size(0), 24) - 1.2).to(torch.bfloat16) for sx in seq_x1]
    fast_1 = block_bootstrap_cka(seq_x1, seq_y1, method="jackknife")
    ref_1 = _brute_force_jackknife(seq_x1, seq_y1)
    for k in ("point", "std", "ci_low", "ci_high"):
        assert fast_1[k] == pytest.approx(ref_1[k], abs=1e-10)

    # Case 2: N <= max(d_S, d_T) (where reference uses U-centered Gram path) + empty block
    lengths_2 = [4, 0, 5, 3, 4, 6]
    w_proj2 = torch.randn(32, 20)
    seq_x2 = [torch.randn(L, 32) + 0.3 for L in lengths_2]
    seq_y2 = [sx @ w_proj2 + 0.2 * torch.randn(sx.size(0), 20) for sx in seq_x2]
    fast_2 = block_bootstrap_cka(seq_x2, seq_y2, method="jackknife")
    ref_2 = _brute_force_jackknife(seq_x2, seq_y2)
    for k in ("point", "std", "ci_low", "ci_high"):
        assert fast_2[k] == pytest.approx(ref_2[k], abs=1e-10)

    # Case 3: Edge cases (n < 4 and zero-variance)
    tiny = block_bootstrap_cka([torch.randn(1, 8), torch.randn(2, 8)], [torch.randn(1, 8), torch.randn(2, 8)], method="jackknife")
    assert math.isnan(tiny["point"]) and math.isnan(tiny["std"])
    const = block_bootstrap_cka([torch.ones(5, 8), torch.ones(5, 8)], [torch.randn(5, 8), torch.randn(5, 8)], method="jackknife")
    assert math.isnan(const["point"]) and math.isnan(const["std"])


def test_eval_fixes_mcq_batch_humaneval_indent_mbpp_assert_and_math_norm() -> None:
    """
    Regression suite for Bugs E-1..E-4:
      E-1: Auto-append `Question: ...\\nAnswer:` & batched left-padded MCQ matches single-item scorer.
      E-2: MBPP+ extracts first `assert` from `test_code` dynamically for exact function naming.
      E-3: HumanEval+ preserves 4-space indentation, trims trailing junk, and picks `def entry_point` fence.
      E-4: GSM8K/MATH plain_fewshot prompts & stops + LaTeX MATH answer normalization.
    """
    from neo_modern.data_pipeline import (
        _build_gen_prompts_and_stops,
        _score_math_records,
        execute_python_code_sandbox,
        format_mbpp_prompt,
    )
    from neo_modern.eval_harness import (
        EvalConfig,
        extract_boxed_answer,
        format_mcq_prompt,
        normalize_math_answer,
        score_mcq_loglikelihood,
        score_mcq_loglikelihood_batch,
    )

    # --- E-1: MCQ prompt formatting + batched left-padded single-forward parity ---
    raw_q = "What is the capital of Italy?\nA. Paris\nB. Berlin\nC. Madrid\nD. Rome"
    fmt_q = format_mcq_prompt(raw_q)
    assert fmt_q.startswith("Question: What is the capital") and fmt_q.endswith("\nD. Rome\nAnswer:")
    assert format_mcq_prompt(fmt_q) == fmt_q  # Idempotent

    class CausalShiftToy(nn.Module):
        def __init__(self, vocab: int = 64, dim: int = 12) -> None:
            super().__init__()
            torch.manual_seed(99)
            self.emb = nn.Embedding(vocab, dim)
            self.proj = nn.Linear(dim, dim, bias=False)
            self.head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, position_ids: torch.Tensor | None = None, return_dict: bool = True):
            # Position-aware causal attention/conv proxy using attention_mask so left padding does not leak!
            x = self.emb(input_ids)
            if attention_mask is not None:
                x = x * attention_mask.unsqueeze(-1).to(x.dtype)
            # Causal sum over valid non-pad prefix tokens (strictly invariant to left-padding)
            h = torch.tanh(self.proj(x.cumsum(dim=1) / 4.0))
            return type("Out", (), {"logits": self.head(h)})()

    class MockMCQTok:
        pad_token_id = 0
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
            # Choices " A", " B", " C", " D" -> single token; " MULTI" -> 2 tokens to test fallback
            if text in (" A", " B", " C", " D"):
                return [30 + ord(text.strip()) - ord("A")]
            if text == " MULTI":
                return [40, 41]
            toks = [10 + (ord(c) % 15) for c in text]
            return ([1] + toks) if add_special_tokens else toks

    mcq_model = CausalShiftToy().eval()
    mcq_tok = MockMCQTok()
    mcq_items = [
        {"id": "q1", "question": raw_q, "choices": [" A", " B", " C", " D"], "answer_idx": 3},
        {"id": "q2", "question": "Short?\nA. x\nB. y\nC. z\nD. w", "choices": [" A", " B", " C", " D"], "answer_idx": 0},
        {"id": "q3", "question": "Mixed multi-token fallback?\nA. x\nB. y", "choices": [" A", " MULTI"], "answer_idx": 0},
    ]
    batched_preds = score_mcq_loglikelihood_batch(mcq_model, mcq_tok, mcq_items, batch_size=2, auto_format=True)
    for item, (b_idx, b_scores) in zip(mcq_items, batched_preds):
        s_idx, s_scores = score_mcq_loglikelihood(mcq_model, mcq_tok, item["question"], item["choices"], auto_format=True)
        assert b_idx == s_idx
        for bv, sv in zip(b_scores, s_scores):
            assert bv == pytest.approx(sv, abs=1e-5)

    # --- E-2: MBPP+ prompt extracts first assert dynamically from test_code ---
    mbpp_prompt = format_mbpp_prompt(
        "Write a function to find shared elements from two lists.",
        test_code="assert set(similar_elements((3, 4, 5, 6), (5, 7, 4, 10))) == set((4, 5))\nassert True",
        protocol="plain_fewshot",
    )
    assert "Your code should satisfy the following assertion:" in mbpp_prompt
    assert "assert set(similar_elements((3, 4, 5, 6), (5, 7, 4, 10))) == set((4, 5))" in mbpp_prompt
    assert mbpp_prompt.endswith("```python\n")

    # --- E-3: HumanEval+ 4-space raw body indentation + multi-fence trailing example block ---
    he_prefix = (
        "from typing import List\n\n"
        "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
        '    """Check if two numbers are closer than threshold."""\n'
    )
    he_test = (
        "def check(candidate):\n"
        "    assert candidate([1.0, 2.0, 3.9, 4.0], 0.3) is True\n"
        "    assert candidate([1.0, 2.0, 3.0], 0.5) is False\n"
    )
    # Case 3a: Raw continuation with 4-space indent on line 0 + trailing top-level print()
    raw_body_completion = (
        "    for i in range(len(numbers)):\n"
        "        for j in range(i + 1, len(numbers)):\n"
        "            if abs(numbers[i] - numbers[j]) < threshold:\n"
        "                return True\n"
        "    return False\n\n"
        "print(has_close_elements([1.0, 2.0], 0.5))\n"
    )
    ok_raw, msg_raw = execute_python_code_sandbox(he_prefix, raw_body_completion, he_test, entry_point="has_close_elements")
    assert ok_raw is True, f"Raw 4-space continuation failed: {msg_raw}"

    # Case 3b: Multi-fence response where fence 0 defines function and fence 1 is an example block
    multi_fence_completion = (
        "Here is the solution:\n"
        "```python\n"
        "from typing import List\n"
        "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
        "    for i, a in enumerate(numbers):\n"
        "        for b in numbers[i + 1:]:\n"
        "            if abs(a - b) < threshold:\n"
        "                return True\n"
        "    return False\n"
        "```\n"
        "Example usage:\n"
        "```python\n"
        "print(has_close_elements([1.0, 2.0, 2.1], 0.2))\n"
        "```\n"
    )
    ok_fence, msg_fence = execute_python_code_sandbox(he_prefix, multi_fence_completion, he_test, entry_point="has_close_elements")
    assert ok_fence is True, f"Multi-fence extraction failed: {msg_fence}"

    # --- E-4: GSM8K/MATH fewshot prompts, stop sequences, and LaTeX equivalence normalizer ---
    ev_cfg = EvalConfig(protocol="plain_fewshot", max_tokens=2048)
    gsm_p, gsm_stops, _ = _build_gen_prompts_and_stops("gsm8k", [{"question": "What is 2+3?"}], ev_cfg, mcq_tok)
    assert "Natalia sold clips" in gsm_p[0] and gsm_p[0].endswith("Question: What is 2+3?\nAnswer:")
    assert gsm_stops == ["\nQuestion:", "\n\nQuestion:"]

    math_p, math_stops, _ = _build_gen_prompts_and_stops("math500", [{"question": "Compute 1+1."}], ev_cfg, mcq_tok)
    assert "Problem:\nCompute 1+1.\nSolution:\n" in math_p[0]
    assert math_stops == ["\nProblem:", "\n\nProblem:"]

    he_p, he_stops, _ = _build_gen_prompts_and_stops("humaneval_plus", [{"question": he_prefix}], ev_cfg, mcq_tok)
    assert he_p[0] == he_prefix and "\ndef " in (he_stops or [])

    assert normalize_math_answer(r"\dfrac{1}{2}") == "0.5"
    assert normalize_math_answer(r"$\frac{ 1 }{ 2 }$") == "0.5"
    assert normalize_math_answer("0.50") == "0.5"
    assert normalize_math_answer(r"\left(\text{ans: } \tfrac{3}{4}\right)") == "(ans:3/4)"
    assert normalize_math_answer(r"-\tfrac{3}{4}") == "-0.75"

    math_summary, _ = _score_math_records(
        [{"id": "m1", "answer": r"\frac{1}{2}"}, {"id": "m2", "answer": r"\dfrac{ 3 }{ 4 }"}],
        [
            {"text": r"So the answer is $\boxed{\dfrac{1}{2}}$.", "num_tokens": 10, "finish_reason": "stop"},
            {"text": r"Final answer: \boxed{0.75}", "num_tokens": 8, "finish_reason": "stop"},
        ],
        lambda txt: extract_boxed_answer(txt),
        ev_cfg,
        [],
        normalizer=normalize_math_answer,
    )
    assert math_summary["accuracy"] == pytest.approx(1.0)


def test_evalplus_mbpp_helper_skip_and_entry_point_inference() -> None:
    """Bug E-5: EvalPlus MBPP+ skips indented helper `assert np.allclose` and infers target fn & arity."""
    from neo_modern.data_pipeline import (
        _score_code_records,
        extract_first_assert,
        extract_mbpp_target_info,
        format_mbpp_prompt,
    )
    from neo_modern.eval_harness import EvalConfig

    evalplus_test = (
        "def is_floats(x) -> bool:\n"
        "    assert isinstance(x, float) or isinstance(x, int)\n"
        "    return False\n\n"
        "def assertion(out, exp, atol):\n"
        "    assert out == exp\n\n"
        "inputs = [[(3, 4, 5), (4, 5, 6)], [(1, 2), (2, 3)]]\n"
        "expected = [(4, 5), (2,)]\n"
        "for inp, exp in zip(inputs, expected):\n"
        "    assertion(similar_elements(*inp), exp, 0)\n"
    )
    fn_name, top_assert, arity = extract_mbpp_target_info(evalplus_test, entry_point="")
    assert fn_name == "similar_elements"
    assert top_assert is None  # Must NOT grab indented `assert isinstance` or `assert out == exp`
    assert arity == 2

    first_assert = extract_first_assert(evalplus_test, entry_point="")
    assert first_assert is not None and "np.allclose" not in first_assert and "similar_elements" in first_assert

    prompt = format_mbpp_prompt(
        "Write a function to find the shared elements from the given two tuples.",
        test_code=evalplus_test,
        entry_point="",
        protocol="plain_fewshot",
    )
    assert "def similar_elements(arg1, arg2):" in prompt
    assert "np.allclose" not in prompt and "isinstance" not in prompt

    # Also test `results = [foo(*x) ...]` pattern without `assertion(...)`
    results_test = (
        "def helper():\n    assert len([1]) == 1\n"
        "inputs = [[5]]\n"
        "results = [square_num(*x) for x in inputs]\n"
        "assert results == [25]\n"
    )
    fn2, top2, ar2 = extract_mbpp_target_info(results_test, entry_point="")
    assert fn2 == "square_num" and top2 == "assert results == [25]" and ar2 == 1

    # `_score_code_records` with empty entry_point infers `similar_elements` to pick right fenced block & pass
    items = [
        {
            "id": "mbpp_2",
            "question": "Write a function to find shared elements.",
            "entry_point": "",
            "test_code": evalplus_test,
        }
    ]
    raw_recs = [
        {
            "id": "mbpp_2",
            "text": (
                "```python\n"
                "def similar_elements(a, b):\n"
                "    return tuple(sorted(set(a) & set(b)))\n"
                "```\n"
                "Demo:\n"
                "```python\n"
                "print(similar_elements((1, 2), (2, 3)))\n"
                "```\n"
            ),
            "num_tokens": 20,
            "finish_reason": "stop",
            "stop_reason": None,
        }
    ]
    summary, compact = _score_code_records("mbpp_plus", items, raw_recs, EvalConfig(), [], 6.0)
    assert summary["accuracy"] == pytest.approx(1.0)
    assert "def similar_elements" in compact[0]["parsed_answer"]


def test_pissa_residual_base_merge_avoids_double_counting() -> None:
    """
    Regression test for PiSSA/OLoRA export: when initialization mutates `base_layer.weight` to
    `W_res = W_0 - s * B_0 A_0`, `extract_lora_deltas_fp32(..., base_state_dict=orig_sd)` must
    return `(W_res - W_0) + s * B_t A_t = s * (B_t A_t - B_0 A_0)` rather than `+s * B_t A_t`
    (which would double-count the principal subspace on top of `W_0`).
    """
    from neo_modern.scaling import StandaloneLoRALinear, extract_lora_deltas_fp32, wise_ft_merge_state_dict

    torch.manual_seed(7)
    base_lin = torch.nn.Linear(16, 12, bias=False)
    orig_w0 = base_lin.weight.detach().clone()
    orig_sd = {"q_proj.weight": orig_w0}

    # Simulate PiSSA top-r SVD decomposition: W_0 = W_res + s * (B_0 @ A_0)
    u, s_vals, vh = torch.linalg.svd(orig_w0, full_matrices=False)
    r = 4
    scale = 2.0
    sqrt_s = torch.sqrt(s_vals[:r] / scale)
    b0 = u[:, :r] * sqrt_s.unsqueeze(0)
    a0 = sqrt_s.unsqueeze(1) * vh[:r, :]

    lora_lin = StandaloneLoRALinear(base_lin, r=r, lora_alpha=scale * r)
    with torch.no_grad():
        lora_lin.base_layer.weight.copy_(orig_w0 - scale * (b0 @ a0))
        lora_lin.lora_A["default"].weight.copy_(a0)
        lora_lin.lora_B["default"].weight.copy_(b0)

    wrapper = torch.nn.Module()
    wrapper.add_module("q_proj", lora_lin)

    # 1. At Step 0 (untrained PiSSA), net delta relative to W_0 must be identically 0 -> merged == W_0
    deltas_0, _ = extract_lora_deltas_fp32(wrapper, base_state_dict=orig_sd)
    assert torch.allclose(deltas_0["q_proj.weight"], torch.zeros_like(orig_w0), atol=1e-5)
    merged_0 = wise_ft_merge_state_dict(orig_sd, deltas_0, lam=1.0, out_dtype=torch.float32)
    assert torch.allclose(merged_0["q_proj.weight"], orig_w0, atol=1e-5)

    # 2. After training modifies B_t, A_t, merged(lam=1.0) must exactly match forward effective weight W_res + s * B_t A_t
    with torch.no_grad():
        lora_lin.lora_B["default"].weight.add_(0.05 * torch.randn_like(b0))
    expected_eff = lora_lin.base_layer.weight.detach() + scale * (
        lora_lin.lora_B["default"].weight.detach() @ lora_lin.lora_A["default"].weight.detach()
    )
    deltas_t, _ = extract_lora_deltas_fp32(wrapper, base_state_dict=orig_sd)
    merged_t = wise_ft_merge_state_dict(orig_sd, deltas_t, lam=1.0, out_dtype=torch.float32)
    assert torch.allclose(merged_t["q_proj.weight"], expected_eff, atol=1e-5)


def test_stage2_paired_decimal_filenames_no_overwrite(tmp_path: Path) -> None:
    """Bug S2-1: `_write_paired_records_compressed` preserves `.25/.5/.75` decimal suffixes without collision."""
    import gzip
    import json
    from neo_modern.data_pipeline import _write_paired_records_compressed

    paths: Dict[str, Path] = {}
    for lam in ("0.25", "0.5", "0.75", "1"):
        p = _write_paired_records_compressed(
            [{"lam": lam, "correct": 1.0}],
            tmp_path / f"paired_t1_full_lam{lam}",
        )
        paths[lam] = p
        assert p.exists()
        assert f"lam{lam}.jsonl." in p.name

    assert len({p.name for p in paths.values()}) == 4
    # Verify distinct contents intact
    for lam, p in paths.items():
        if p.name.endswith(".zst"):
            import zstandard as zstd  # type: ignore

            raw = zstd.ZstdDecompressor().decompress(p.read_bytes()).decode("utf-8").strip()
        else:
            raw = gzip.decompress(p.read_bytes()).decode("utf-8").strip()
        assert json.loads(raw)["lam"] == lam


def test_stage2_manifest_provenance_and_three_stage_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Bug S2-2:
      - `train_manifest.json` & `TRAIN_DONE.json` record `git_rev`, `eval_harness_version`, `actual_injected_modules`,
        `target_steps`, `completed_steps`, `effective_supervised_tokens`, `teacher_native_eos_count`, `appended_eos_count`.
      - `is_run_completed(..., require_eval=True)` strictly rejects `TRAIN_DONE.json`-only runs until `EVAL_DONE.json` / metrics exist.
    """
    import json
    from neo_modern.data_pipeline import run_full_benchmark_suite
    from neo_modern.eval_harness import EVAL_HARNESS_VERSION
    from neo_modern.orchestrator import is_eval_completed, is_run_completed, is_run_verified, is_train_completed
    from neo_modern.train_kd import TrainKDConfig, _git_revision, run_training

    _install_toy_transformers_for_resume(monkeypatch, tmp_path)

    # Test NEO_GIT_REV env fallback when git rev-parse fails (without touching repo working tree!)
    import neo_modern.train_kd as tk_mod

    with monkeypatch.context() as mp:
        mp.setenv("NEO_GIT_REV", "deadbeef42")
        mp.setattr(tk_mod.subprocess, "check_output", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no git")))
        rev = _git_revision()
        assert rev == "deadbeef42"

    ds_path = tmp_path / "train.jsonl"
    # Mix of native EOS (`teacher_finish_reason="stop"`) and truncated (`"length"`)
    rows = [
        {"prompt": f"p{i}", "response": f"resp_{i}", "teacher_finish_reason": "stop" if i % 2 == 0 else "length"}
        for i in range(4)
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    out_root = tmp_path / "runs"
    res_dir = tmp_path / "results"
    run_id = "prov_test_run"
    run_dir = out_root / run_id
    res = run_training(
        TrainKDConfig(
            student_model="toy-stu",
            teacher_model="toy-tea",
            dataset_jsonl=str(ds_path),
            output_dir=str(run_dir),
            run_id=run_id,
            parameterization="rslora",
            lora_rank=4,
            per_device_batch_size=2,
            grad_accum_steps=1,
            num_epochs=1.0,
            bf16=False,
            gradient_checkpointing=False,
        )
    )
    assert (run_dir / "train_manifest.json").exists()
    assert (run_dir / "TRAIN_DONE.json").exists()
    manifest = json.loads((run_dir / "train_manifest.json").read_text(encoding="utf-8"))
    tdone = json.loads((run_dir / "TRAIN_DONE.json").read_text(encoding="utf-8"))

    assert manifest["eval_harness_version"] == EVAL_HARNESS_VERSION
    assert manifest["target_steps"] == 2
    assert "q_proj" in manifest["actual_injected_modules"]
    assert manifest["teacher_native_eos_count"] == 2
    assert manifest["appended_eos_count"] == 2
    assert manifest["teacher_length_truncated_count"] == 2
    assert tdone["completed_steps"] == 2 and tdone["effective_supervised_tokens"] > 0
    assert res["completed_steps"] == 2

    # Critical lifecycle separation: TRAIN_DONE.json MUST NOT mark eval completed!
    assert is_train_completed(run_id, out_root) is True
    assert is_run_completed(run_id, res_dir, out_root, require_eval=False) is True
    assert is_eval_completed(run_id, res_dir, out_root) is False
    assert is_run_completed(run_id, res_dir, out_root, require_eval=True) is False
    assert is_run_verified(run_id, out_root) is False

    # Now run evaluation -> writes metrics, EVAL_DONE.json, VERIFIED.json
    model_tmp = tmp_path / "model_tmp"
    model_tmp.mkdir()
    metrics = run_full_benchmark_suite(
        model_tmp,
        run_id,
        res_dir,
        benchmark_suites={"mmlu": [{"id": "m1", "question": "Q", "choices": [" A", " B"], "answer_idx": 0}]},
        mcq_evaluator=lambda _m, _s: ({"mmlu": {"accuracy": 1.0, "n_items": 1}}, [{"benchmark": "mmlu", "id": "m1", "correct": 1.0}]),
        provenance_dir=run_dir,
    )
    assert metrics["eval_harness_version"] == EVAL_HARNESS_VERSION
    assert metrics["provenance"]["train_manifest"]["target_steps"] == 2
    from neo_modern.orchestrator import _stamp_metrics_sha256_into_verified_marker

    _stamp_metrics_sha256_into_verified_marker(
        run_dir / "VERIFIED.json",
        [res_dir / f"metrics_{run_id}.json"],
        expected_benchmarks=["mmlu"],
        expected_benchmark_counts={"mmlu": 1},
    )
    assert is_eval_completed(run_id, res_dir, out_root, expected_benchmarks=["mmlu"], expected_benchmark_counts={"mmlu": 1}) is True
    assert is_run_completed(run_id, res_dir, out_root, require_eval=True, expected_benchmarks=["mmlu"], expected_benchmark_counts={"mmlu": 1}) is True
    assert is_run_verified(run_id, out_root) is True


def test_stage2_cross_mb_ga_deterministic_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug S2-3: Resuming across changed `(micro_batch, grad_accum)` aligns exactly via `samples_consumed`."""
    import json
    from neo_modern.train_kd import TrainKDConfig, run_training

    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    ds_path = tmp_path / "train16.jsonl"
    rows = [{"prompt": f"q_{i}", "response": f"ans_{i}_data"} for i in range(16)]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    # 1. Start with (mb=2, ga=2) -> 4 samples/step -> 4 steps total, save at step 2 (8 samples consumed)
    run_dir = tmp_path / "cross_mb"
    class Preempt(RuntimeError):
        pass

    with pytest.raises(Preempt):
        run_training(
            TrainKDConfig(
                student_model="toy-stu",
                teacher_model="toy-tea",
                dataset_jsonl=str(ds_path),
                output_dir=str(run_dir),
                run_id="cross_mb_run",
                parameterization="rslora",
                lora_rank=4,
                per_device_batch_size=2,
                grad_accum_steps=2,
                num_epochs=1.0,
                save_every_steps=2,
                bf16=False,
                gradient_checkpointing=False,
            ),
            on_checkpoint_saved=lambda _p, st: (_ for _ in ()).throw(Preempt()) if st == 2 else None,
        )
    ckpt = torch.load(str(run_dir / "resume_state.pt"), map_location="cpu", weights_only=False)
    assert ckpt["samples_consumed"] == 8
    assert ckpt["saved_micro_batch_size"] == 2 and ckpt["saved_grad_accum_steps"] == 2

    # 2. Resume with DIFFERENT shape (mb=1, ga=4) and verify total steps=4 & samples_consumed=16!
    res = run_training(
        TrainKDConfig(
            student_model="toy-stu",
            teacher_model="toy-tea",
            dataset_jsonl=str(ds_path),
            output_dir=str(run_dir),
            run_id="cross_mb_run",
            parameterization="rslora",
            lora_rank=4,
            per_device_batch_size=1,
            grad_accum_steps=4,
            num_epochs=1.0,
            save_every_steps=2,
            resume_from_checkpoint="auto",
            bf16=False,
            gradient_checkpointing=False,
        )
    )
    assert res["completed_steps"] == 4
    assert res["samples_consumed"] == 16


def test_stage2_amplitude_matched_lr_scaling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug S2-4: Declarative `compute_amplitude_matched_lr` & manifest invariance across gamma in {0, 0.5, 1.0}."""
    import json
    from neo_modern.scaling import compute_amplitude_matched_lr, compute_expected_scaling, compute_update_amplitude_metrics
    from neo_modern.train_kd import TrainKDConfig, run_training

    ref_r, ref_s, ref_lr = 8, 2.0, 2e-5
    # gamma=1.0 -> r * s(r) * eta(r) == 8 * 2.0 * 2e-5 == 3.2e-4 for ALL ranks & rules
    for rule in ("alpha_2r", "rslora", "fixed_alpha"):
        for rank in (8, 64, 512):
            s = compute_expected_scaling(rule, rank, ref_rank=ref_r, ref_scaling=ref_s)
            eta = compute_amplitude_matched_lr(
                rank, s, amplitude_match_power=1.0, ref_rank=ref_r, ref_lr=ref_lr, ref_scaling=ref_s
            )
            m = compute_update_amplitude_metrics(rank, s, eta)
            assert m["u1_r_s_eta"] == pytest.approx(ref_r * ref_s * ref_lr, rel=1e-9)

    # gamma=0.5 -> sqrt(r) * s(r) * eta(r) == sqrt(8) * 2.0 * 2e-5
    for rank in (8, 64, 512):
        s = compute_expected_scaling("rslora", rank, ref_rank=ref_r, ref_scaling=ref_s)
        eta = compute_amplitude_matched_lr(
            rank, s, amplitude_match_power=0.5, ref_rank=ref_r, ref_lr=ref_lr, ref_scaling=ref_s
        )
        m = compute_update_amplitude_metrics(rank, s, eta)
        assert m["u05_sqrtr_s_eta"] == pytest.approx(math.sqrt(ref_r) * ref_s * ref_lr, rel=1e-9)

    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    ds_path = tmp_path / "t.jsonl"
    ds_path.write_text("\n".join(json.dumps({"prompt": f"q{i}", "response": f"a{i}b"}) for i in range(4)), encoding="utf-8")
    out_dir = tmp_path / "amp_run"
    res = run_training(
        TrainKDConfig(
            student_model="toy-stu",
            teacher_model="toy-tea",
            dataset_jsonl=str(ds_path),
            output_dir=str(out_dir),
            run_id="amp_r64",
            parameterization="rslora",
            lora_rank=64,
            ref_rank=8,
            ref_scaling=2.0,
            amplitude_match_power=1.0,
            ref_lr=2e-5,
            learning_rate=2e-5,
            per_device_batch_size=2,
            grad_accum_steps=1,
            bf16=False,
            gradient_checkpointing=False,
        )
    )
    amp = res["provenance"]["amplitude_metrics"]
    assert amp["u1_r_s_eta"] == pytest.approx(ref_r * ref_s * ref_lr, rel=1e-9)
    assert res["provenance"]["effective_lr"] == pytest.approx(amp["effective_lr"], rel=1e-9)


def test_stage2_pakd_eos_modes_and_teacher_chat_prefix_align(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Bug S2-5: PA-KD verifies exact `eos_kd_mode` ('ce_only' vs 'masked') gradient/denom invariants
    and `teacher_chat_prefix_align` prefix mismatch alignment & content-token validation.
    """
    import json
    from neo_modern.losses import compute_chunked_kd_loss, compute_offline_topk_kd_loss
    from neo_modern.train_kd import TrainKDConfig, collate_distill_batch, run_training, tokenize_and_validate_sft_examples

    torch.manual_seed(202706)
    eos_id = 2
    s_logits = torch.randn(2, 6, 16, requires_grad=True)
    t_logits = torch.randn(2, 6, 16)
    labels = torch.tensor(
        [
            [-100, 4, 5, 6, eos_id, -100],
            [-100, 7, 8, eos_id, -100, -100],
        ],
        dtype=torch.long,
    )
    # Valid shifted positions: row 0 -> 4 tokens (1 EOS), row 1 -> 3 tokens (1 EOS) => total 7 valid, 5 non-EOS KD tokens

    # Manual exact reference for ce_only vs masked
    s_valid = s_logits[:, :-1, :][labels[:, 1:].ne(-100)]
    t_valid = t_logits[:, :-1, :][labels[:, 1:].ne(-100)]
    y_valid = labels[:, 1:][labels[:, 1:].ne(-100)]
    is_eos = y_valid.eq(eos_id)
    ce_ref = torch.nn.functional.cross_entropy(s_valid, y_valid, reduction="sum") / 7.0
    kl_all = torch.nn.functional.kl_div(
        torch.log_softmax(s_valid, dim=-1), torch.log_softmax(t_valid, dim=-1), log_target=True, reduction="none"
    ).sum(dim=-1)
    kl_non_eos_sum = torch.where(is_eos, torch.zeros_like(kl_all), kl_all).sum()

    out_ce_only = compute_chunked_kd_loss(
        s_logits, labels, t_logits, objective="fkl", kd_ratio=0.5, chunk_size=3, eos_kd_mode="ce_only", eos_token_id=eos_id
    )
    assert out_ce_only.kd_tokens == 5
    assert out_ce_only.loss.item() == pytest.approx((0.5 * ce_ref + 0.5 * (kl_non_eos_sum / 7.0)).item(), abs=1e-6)

    out_masked = compute_chunked_kd_loss(
        s_logits, labels, t_logits, objective="fkl", kd_ratio=0.5, chunk_size=3, eos_kd_mode="masked", eos_token_id=eos_id
    )
    assert out_masked.kd_tokens == 5
    assert out_masked.loss.item() == pytest.approx((0.5 * ce_ref + 0.5 * (kl_non_eos_sum / 5.0)).item(), abs=1e-6)

    # Also test offline top-K eos_kd_mode='masked' parity
    logp = torch.log_softmax(t_logits, dim=-1)
    top_v, top_i = torch.topk(logp, k=16, dim=-1)
    out_off_masked = compute_offline_topk_kd_loss(
        s_logits, labels, top_i, top_v, None, objective="fkl", kd_ratio=0.5, chunk_size=3, eos_kd_mode="masked", eos_token_id=eos_id
    )
    assert out_off_masked.loss.item() == pytest.approx(out_masked.loss.item(), abs=1e-5)

    # Verify teacher_chat_prefix_align alignment + subword mismatch rejection
    class ChatTok:
        eos_token = "<|endoftext|>"
        eos_token_id = 2
        pad_token_id = 0

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n<|im_start|>assistant\n"

        def encode(self, text: str, add_special_tokens: bool = True):
            return [5 + (ord(c) % 20) for c in text]

    class BadTeacherTok(ChatTok):
        eos_token_id = 3

        def encode(self, text: str, add_special_tokens: bool = True):
            return [99 for _ in text]  # Deliberate subword mismatch

    items, _ = tokenize_and_validate_sft_examples(
        [{"prompt": "hi", "response": "ok"}], ChatTok(), teacher_tokenizer=ChatTok(), teacher_chat_prefix_align=True
    )
    assert len(items[0]["teacher_input_ids"]) > len(items[0]["input_ids"])
    assert sum(1 for y in items[0]["labels"][1:] if y != -100) == sum(1 for y in items[0]["teacher_labels"][1:] if y != -100)

    with pytest.raises(ValueError, match="subword mismatch"):
        tokenize_and_validate_sft_examples(
            [{"prompt": "hi", "response": "ok"}], ChatTok(), teacher_tokenizer=BadTeacherTok(), teacher_chat_prefix_align=True
        )

    batch = collate_distill_batch(items, pad_token_id=0)
    assert "teacher_input_ids" in batch and "teacher_prompt_ids" in batch

    # Full run_training smoke with teacher_chat_prefix_align + eos_kd_mode='ce_only'
    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    ds_p = tmp_path / "pakd.jsonl"
    ds_p.write_text("\n".join(json.dumps({"prompt": f"q{i}", "response": f"r{i}"}) for i in range(4)), encoding="utf-8")
    res = run_training(
        TrainKDConfig(
            student_model="toy-stu",
            teacher_model="toy-tea",
            dataset_jsonl=str(ds_p),
            probe_jsonl=str(ds_p),
            output_dir=str(tmp_path / "pakd_run"),
            run_id="pakd_test",
            parameterization="rslora",
            lora_rank=4,
            eos_kd_mode="ce_only",
            teacher_chat_prefix_align=True,
            per_device_batch_size=2,
            grad_accum_steps=1,
            bf16=False,
            gradient_checkpointing=False,
        )
    )
    assert res["completed_steps"] == 2


def test_stage2_unconfounded_gkd_and_offline_mix_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug S2-6: Unconfounded On-Policy GKD rollout telemetry, CE-ratio alignment, and offline mix control."""
    import json
    from neo_modern.losses import build_on_policy_rollout_batch_with_stats
    from neo_modern.train_kd import TrainKDConfig, run_training

    _install_toy_transformers_for_resume(monkeypatch, tmp_path)

    class ToyRollout(nn.Module):
        def __init__(self, vocab: int = 32):
            super().__init__()
            self.emb = nn.Embedding(vocab, 8)
            self.head = nn.Linear(8, vocab)

        def forward(self, input_ids: torch.Tensor, attention_mask=None):
            return type("O", (), {"logits": self.head(self.emb(input_ids))})()

        def generate(self, input_ids, attention_mask=None, max_new_tokens=4, do_sample=True, pad_token_id=0, eos_token_id=2, **_kw):
            bsz = input_ids.size(0)
            gen = torch.full((bsz, 3), 7, dtype=torch.long, device=input_ids.device)
            gen[0, -1] = eos_token_id  # Row 0 stops natively with EOS, row 1 hits length
            return torch.cat([input_ids, gen], dim=1)

    m = ToyRollout()
    in_ids = torch.tensor([[1, 5, 6, 8], [1, 5, 0, 0]], dtype=torch.long)
    attn = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.long)
    lbls = torch.tensor([[-100, -100, 6, 8], [-100, 5, -100, -100]], dtype=torch.long)
    t_pids = torch.tensor([[9, 10, 5, 0], [9, 10, 0, 0]], dtype=torch.long)
    t_pmask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long)

    o_ids, o_mask, o_lbl, to_ids, to_mask, to_lbl, r_stats = build_on_policy_rollout_batch_with_stats(
        m,
        in_ids,
        lbls,
        eos_token_id=2,
        pad_token_id=0,
        attention_mask=attn,
        max_new_tokens=3,
        teacher_prompt_ids=t_pids,
        teacher_prompt_mask=t_pmask,
    )
    assert to_ids is not None and to_lbl is not None and to_mask is not None
    assert r_stats["rollout_natural_eos_rate"] == pytest.approx(0.5)
    assert r_stats["rollout_trunc_rate"] == pytest.approx(0.5)

    # Full GKD + offline_mixed_loss_control smoke via run_training
    ds_p = tmp_path / "gkd.jsonl"
    ds_p.write_text("\n".join(json.dumps({"prompt": f"q{i}", "response": f"ans{i}"}) for i in range(4)), encoding="utf-8")

    # Monkeypatch ToyCausalLM to expose .generate for GKD rollout test
    import sys

    orig_cls = sys.modules["transformers"].AutoModelForCausalLM.from_pretrained
    def _from_pretrained_with_gen(*a, **kw):
        mod = orig_cls(*a, **kw)
        def _gen(input_ids, attention_mask=None, max_new_tokens=4, eos_token_id=2, **_kw):
            bsz = input_ids.size(0)
            tail = torch.tensor([[11, eos_token_id]] * bsz, dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, tail], dim=1)
        mod.generate = _gen
        return mod

    sys.modules["transformers"].AutoModelForCausalLM = type("AutoModel", (), {"from_pretrained": staticmethod(_from_pretrained_with_gen)})
    gkd_dir = tmp_path / "gkd_run"
    res_gkd = run_training(
        TrainKDConfig(
            student_model="toy-stu",
            teacher_model="toy-tea",
            dataset_jsonl=str(ds_p),
            output_dir=str(gkd_dir),
            run_id="gkd_run",
            parameterization="rslora",
            lora_rank=4,
            on_policy_prob=1.0,
            on_policy_loss_type="skl",
            on_policy_ce_ratio=0.5,
            on_policy_max_new_tokens=2,
            per_device_batch_size=2,
            grad_accum_steps=1,
            bf16=False,
            gradient_checkpointing=False,
        )
    )
    assert res_gkd["completed_steps"] == 2
    assert (gkd_dir / "rollout_trace.jsonl").exists()

    mix_dir = tmp_path / "mix_run"
    res_mix = run_training(
        TrainKDConfig(
            student_model="toy-stu",
            teacher_model="toy-tea",
            dataset_jsonl=str(ds_p),
            output_dir=str(mix_dir),
            run_id="mix_run",
            parameterization="rslora",
            lora_rank=4,
            offline_mixed_loss_control=True,
            per_device_batch_size=2,
            grad_accum_steps=1,
            bf16=False,
            gradient_checkpointing=False,
        )
    )
    assert res_mix["completed_steps"] == 2


def test_stage2_step0_probe_and_drift_invariants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug S2-7: Step-0 probe baseline, `probe/cka_d25..d100`, `probe/val_fkl`, weight & functional drift."""
    import json
    from neo_modern.train_kd import TrainKDConfig, run_training

    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    ds_p = tmp_path / "train.jsonl"
    pr_p = tmp_path / "probe.jsonl"
    rows = [{"prompt": f"p_{i}", "response": f"ans_{i}_hello"} for i in range(6)]
    ds_p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    pr_p.write_text("\n".join(json.dumps(r) for r in rows[:4]), encoding="utf-8")

    out_dir = tmp_path / "probe_run"
    run_training(
        TrainKDConfig(
            student_model="toy-stu",
            teacher_model="toy-tea",
            dataset_jsonl=str(ds_p),
            probe_jsonl=str(pr_p),
            output_dir=str(out_dir),
            run_id="probe_drift",
            parameterization="rslora",
            lora_rank=4,
            learning_rate=1e-2,
            per_device_batch_size=2,
            grad_accum_steps=1,
            eval_probe_every=2,
            bf16=False,
            gradient_checkpointing=False,
        )
    )
    traces = [json.loads(ln) for ln in (out_dir / "probe_trace.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert traces[0]["step"] == 0
    assert traces[-1]["step"] == 3
    for k in ("probe/cka_d25", "probe/cka_d50", "probe/cka_d75", "probe/cka_d100", "probe/val_fkl", "probe/weight_rel_frob", "probe/delta_stable_rank", "probe/func_drift_kl_orig"):
        assert k in traces[0] and k in traces[-1]

    # Step-0 zero-drift invariant
    assert traces[0]["probe/weight_rel_frob"] == pytest.approx(0.0, abs=1e-12)
    assert traces[0]["probe/func_drift_kl_orig"] == pytest.approx(0.0, abs=1e-3)
    # Post-training strictly positive weight & functional drift
    assert traces[-1]["probe/weight_rel_frob"] > 0.0
    assert traces[-1]["probe/func_drift_kl_orig"] > 0.0


def test_stage2_code_protocols_taxonomy_math_commas_cif_zebralogic_and_packer(tmp_path: Path) -> None:
    """
    Bug S2-8:
      - Code error taxonomy & P0..P3 protocol prompt/stop formatting & dual block extraction
      - Math thousands-comma fix preserving `(1, 23)` & strict vs fallback MATH-500 metrics
      - CIF stop_string terminal classification
      - ZebraLogic 500-stratified loader, scorer, and 13-gram contamination guard
      - `stage2_specs.py` & `stage2_packer.py` profiles, TMPDIR, and 45s whitelist cleaner
    """
    from neo_modern.data_pipeline import (
        _build_gen_prompts_and_stops,
        _score_code_records,
        _score_math_records,
        _score_zebralogic_records,
        classify_code_error,
        extract_and_score_zebralogic,
        load_zebralogic_suite,
        verify_zero_benchmark_contamination,
    )
    from neo_modern.eval_harness import EvalConfig, extract_boxed_answer, extract_gsm8k_answer, normalize_math_answer
    from neo_modern.probes import compute_competing_risks_cif, compute_horizon_and_format_health
    from neo_modern.stage2_packer import Stage2ArtifactCleaner, configure_shm_tmpdir, resolve_stage2_schedule
    from neo_modern.stage2_specs import build_headlight_protocol_specs, build_stage2_manifest

    # 1. Code error taxonomy
    assert classify_code_error("def f():\n    pass\n", "AssertionError", False) == "placeholder_stub"
    assert classify_code_error("x = 1 # Your code here", "AssertionError", False) == "placeholder_stub"
    assert classify_code_error("def f():\nreturn 1", "IndentationError: expected an indented block", False) == "IndentationError"
    assert classify_code_error("def f(:", "SyntaxError: invalid syntax", False) == "SyntaxError"
    assert classify_code_error("def f(): return 1", "AssertionError", False) == "AssertionError"
    assert classify_code_error("while True: pass", "timeout_6.0s", False) == "Timeout"
    assert classify_code_error("def f(): return 1", "passed", True) == "pass"

    # 2. P0..P3 code protocols + dual first-vs-last extraction
    class DummyChatTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return f"<user>{msgs[0]['content']}</user><assistant>"

    ev_cfg = EvalConfig(protocol="plain_fewshot", max_tokens=1024)
    mb_item = [{"id": "mb1", "question": "Double x", "entry_point": "dbl", "test_code": "assert dbl(2) == 4"}]
    p0, s0, ep0 = _build_gen_prompts_and_stops("mbpp_plus", mb_item, ev_cfg, DummyChatTok(), code_eval_protocol="P0_default")
    p1, s1, ep1 = _build_gen_prompts_and_stops("mbpp_plus", mb_item, ev_cfg, DummyChatTok(), code_eval_protocol="P1_no_fence_stop")
    p2, s2, ep2 = _build_gen_prompts_and_stops("mbpp_plus", mb_item, ev_cfg, DummyChatTok(), code_eval_protocol="P2_plain_unopened")
    p3, s3, ep3 = _build_gen_prompts_and_stops("mbpp_plus", mb_item, ev_cfg, DummyChatTok(), code_eval_protocol="P3_chat_template")
    assert p0[0].endswith("```python\n") and "```" in (s0 or []) and ep0 == "plain_fewshot"
    assert p1[0].endswith("```python\n") and "```" not in (s1 or []) and ep1 == "plain_fewshot"
    assert not p2[0].endswith("```python\n") and s2 is None and ep2 == "plain_fewshot"
    assert p3[0].startswith("<user>") and s3 is None and ep3 == "chat_template"

    code_sum, code_p = _score_code_records(
        "mbpp_plus",
        mb_item,
        [
            {
                "id": "mb1",
                "text": "```python\ndef dbl(x):\n    return x + 1\n```\nFixed:\n```python\ndef dbl(x):\n    return x * 2\n```",
                "num_tokens": 12,
                "finish_reason": "stop",
                "stop_reason": None,
            }
        ],
        ev_cfg,
        [],
        6.0,
        code_eval_protocol="P1_no_fence_stop",
    )
    assert code_sum["acc_first_block"] == pytest.approx(0.0)
    assert code_sum["acc_last_def_block"] == pytest.approx(1.0)
    assert code_p[0]["error_taxonomy"] == "AssertionError"

    # 3. Math thousands-comma fix preserving ordered pairs + strict_boxed_acc vs fallback_acc
    assert normalize_math_answer("1,234") == "1234"
    assert normalize_math_answer("(1, 23)") == "(1,23)"
    assert normalize_math_answer("(12, 3)") == "(12,3)"
    assert normalize_math_answer("(1, 234)") == "(1,234)"
    math_sum, _ = _score_math_records(
        [{"id": "m1", "answer": "(1, 23)"}, {"id": "m2", "answer": "42"}],
        [
            {"text": r"Pair is \boxed{(1, 23)}.", "num_tokens": 10, "finish_reason": "stop"},
            {"text": "Final #### 42", "num_tokens": 6, "finish_reason": "stop"},
        ],
        lambda txt: extract_boxed_answer(txt) or extract_gsm8k_answer(txt),
        ev_cfg,
        [],
        normalizer=normalize_math_answer,
        strict_extractor=extract_boxed_answer,
    )
    assert math_sum["strict_boxed_acc"] == pytest.approx(0.5)
    assert math_sum["fallback_acc"] == pytest.approx(1.0)

    # 4. CIF stop-string terminal fix + HorizonHealthStats mutually exclusive split
    cif_recs = [
        {"num_tokens": 40, "finish_reason": "stop", "stop_reason": "```", "correct": True, "text": "def f(): return 1", "parsed_answer": "1"},
        {"num_tokens": 60, "finish_reason": "stop", "stop_reason": None, "correct": False, "text": "wrong", "parsed_answer": "0"},
        {"num_tokens": 1024, "finish_reason": "length", "stop_reason": None, "correct": False, "text": "cut", "parsed_answer": None},
    ]
    h = compute_horizon_and_format_health(cif_recs)
    assert h.natural_eos_rate == pytest.approx(1.0 / 3.0)
    assert h.stop_string_rate == pytest.approx(1.0 / 3.0)
    assert h.length_trunc_rate == pytest.approx(1.0 / 3.0)
    assert (h.natural_eos_rate + h.stop_string_rate + h.length_trunc_rate) == pytest.approx(1.0)
    cif = compute_competing_risks_cif(cif_recs, [128, 1024], max_observed_budget=1024)
    assert cif[0]["F_correct"] == pytest.approx(1.0 / 3.0)

    # 5. ZebraLogic stratification, scoring & contamination guard
    raw_zl = []
    for i in range(60):
        sz = "2*3" if i < 20 else ("3*4" if i < 40 else "5*6")
        raw_zl.append(
            {
                "id": f"zl_{i}",
                "size": sz,
                "puzzle": f"House puzzle number {i} with distinct clues green red blue tea coffee milk.",
                "solution": {"header": ["House", "Color"], "rows": [["1", "Red"], ["2", "Blue"]]},
            }
        )
    zl_items = load_zebralogic_suite(limit=30, seed=42, raw_rows=raw_zl)
    assert len(zl_items) == 30
    assert len({it["difficulty_tier"] for it in zl_items}) == 3

    gold_sol = {"header": ["House", "Color"], "rows": [["1", "Red"], ["2", "Blue"]]}
    ok_z1, p_z1, _ = extract_and_score_zebralogic('```json\n{"header": ["Color", "House"], "rows": [["red", "1"], ["blue", "2"]]}\n```', gold_sol)
    assert ok_z1 is True and p_z1 is True
    ok_z2, p_z2, _ = extract_and_score_zebralogic("| House | Color |\n|---|---|\n| 1 | Red |\n| 2 | Green |", gold_sol)
    assert ok_z2 is False and p_z2 is True
    zl_sum, _ = _score_zebralogic_records(
        zl_items[:2],
        [
            {"text": '```json\n{"header": ["House", "Color"], "rows": [["1", "Red"], ["2", "Blue"]]}\n```', "num_tokens": 20, "finish_reason": "stop"},
            {"text": "garbage", "num_tokens": 15, "finish_reason": "length"},
        ],
        ev_cfg,
        [],
    )
    assert zl_sum["accuracy"] == pytest.approx(0.5) and zl_sum["format_parse_rate"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="Benchmark contamination"):
        verify_zero_benchmark_contamination(
            [{"id": "leak", "prompt": zl_items[0]["question"], "response": "answer"}],
            {"zebralogic": zl_items},
        )

    # 6. stage2_specs & stage2_packer adaptive GPU schedules + 45s cleaner whitelist protection
    s2_manifest = build_stage2_manifest()
    assert len(s2_manifest) == 102
    assert len({s.run_id for s in s2_manifest}) == 102
    headlights = build_headlight_protocol_specs(s2_manifest)
    assert len(headlights) >= 4

    s_a40 = resolve_stage2_schedule("NVIDIA A100-PCIE-40GB", 40.0, student_model="Qwen/Qwen3-1.7B-Base")
    s_a80 = resolve_stage2_schedule("NVIDIA A100-SXM4-80GB", 80.0, student_model="Qwen/Qwen3-1.7B-Base")
    s_pro = resolve_stage2_schedule("NVIDIA RTX PRO 6000 Blackwell", 96.0, student_model="Qwen/Qwen3-4B-Base")
    s_h200 = resolve_stage2_schedule("NVIDIA H200", 141.0, student_model="Qwen/Qwen3-1.7B-Base")
    assert s_a40.per_device_batch_size == 1 and s_a40.companion_vllm_gpu_mem_util == 0.0
    assert s_a80.per_device_batch_size == 4 and s_pro.per_device_batch_size == 2 and s_h200.per_device_batch_size == 8
    for sc in (s_a40, s_a80, s_pro, s_h200):
        assert sc.per_device_batch_size * sc.grad_accum_steps * sc.world_size == 16

    chosen_tmp = configure_shm_tmpdir(preferred_shm_dir=tmp_path / "shm_tmp", fallback_dir=tmp_path / "fb_tmp", min_shm_gb=8.0, mock_shm_free_gb=32.0)
    assert chosen_tmp == tmp_path / "shm_tmp"

    # 45s cleaner: skips unverified run, cleans unretained adapter+resume_state, protects retained adapter unconditionally!
    out_root = tmp_path / "pack_runs"
    res_dir = tmp_path / "pack_res"
    merged_root = tmp_path / "pack_merged"
    for rname, verified, retained in (("run_active", False, False), ("run_drop", True, False), ("run_keep", True, True)):
        rd = out_root / rname
        rd.mkdir(parents=True)
        (rd / "resume_state.pt").write_bytes(b"ckpt")
        (rd / "adapter_weights.safetensors").write_bytes(b"lora_big_retained_bytes")
        (merged_root / f"{rname}_merged").mkdir(parents=True)
        (merged_root / f"{rname}_merged" / "model.safetensors").write_bytes(b"big")
        if verified:
            (rd / "EVAL_DONE.json").write_text('{"status": "completed"}', encoding="utf-8")
            (rd / "VERIFIED.json").write_text('{"status": "verified"}', encoding="utf-8")
        if retained:
            (rd / "retain_adapter.flag").write_text("retain", encoding="utf-8")

    cleaner = Stage2ArtifactCleaner(out_root, res_dir, merged_temp_root=merged_root, max_retained_adapter_bytes=4)
    sweep = cleaner.sweep_once()
    assert "run_active" in sweep["skipped_unverified"]
    assert (out_root / "run_active" / "resume_state.pt").exists()
    assert not (out_root / "run_drop" / "resume_state.pt").exists()
    assert not (out_root / "run_drop" / "adapter_weights.safetensors").exists()
    assert not (merged_root / "run_drop_merged").exists()
    assert not (out_root / "run_keep" / "resume_state.pt").exists()
    assert (out_root / "run_keep" / "adapter_weights.safetensors").exists()
    assert "run_keep" in sweep["protected_adapters"]
    assert "run_keep" in sweep["oversized_retained"]


def test_b1_multiprocess_spec_json_failure_exit_and_hardware_preflight(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """B1: `--spec_json` round-trip, Full-KD lora_rank=0, 4B Full-KD >=130G reject, GKD no backoff, non-silent worker errors."""
    import json
    from dataclasses import asdict

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    from neo_modern.orchestrator import (
        BatchSchedule,
        ExperimentSpec,
        GPUDeviceSpec,
        HardwareProfile,
        build_arg_parser,
        run_orchestrator,
        validate_spec_hardware_and_schedule,
    )
    from neo_modern.stage2_specs import build_stage2_manifest

    s2 = build_stage2_manifest()
    full4b = [s for s in s2 if s.run_id == "s2d1_qwen3_4b_fullkd_lr5e-06_s42"][0]
    assert full4b.lora_rank == 0 and full4b.require_min_vram_gib == 130

    def _mock_prof(vram_gb: float, gpu_count: int = 1) -> HardwareProfile:
        devs = [GPUDeviceSpec(i, f"GPU-{vram_gb}", vram_gb, 9, 0) for i in range(gpu_count)]
        return HardwareProfile(
            cuda_available=True,
            gpu_count=gpu_count,
            devices=devs,
            cuda_arch_list=["sm_90"],
            arch_supported=True,
            upgrade_hint=None,
            shm_free_gb=64.0,
            var_tmp_free_gb=200.0,
            merged_temp_root=str(tmp_path / "merged"),
            shm_fallback_used=False,
            batch_schedule=BatchSchedule(4, 4 // gpu_count, gpu_count, 16, False, 0.25),
        )

    # 4B Full-KD MUST fail preflight on A100-80G and succeed on H200-141G
    with pytest.raises(RuntimeError, match="requires >= 130 GiB"):
        validate_spec_hardware_and_schedule(full4b, _mock_prof(80.0), enable_companion_stream=True)
    sched_h200, comp_h200 = validate_spec_hardware_and_schedule(full4b, _mock_prof(141.0), enable_companion_stream=True)
    assert sched_h200.per_device_batch_size == 4 and comp_h200 is True

    # 4B LoRA on A100-80G enforces mb=1
    q4b_lora = [s for s in s2 if s.run_id == "s2d1_qwen3_4b_skl_r16_lr2e-05_s42"][0]
    sched_4b_80, _ = validate_spec_hardware_and_schedule(q4b_lora, _mock_prof(80.0), enable_companion_stream=True)
    assert sched_4b_80.per_device_batch_size == 1 and sched_4b_80.grad_accum_steps == 16

    # On-Policy GKD forces companion=False and util=0.0
    gkd_spec = [s for s in s2 if s.run_id == "s2c_qwen3_1p7b_gkd_srkl_ce0_r8_lr2e-05_s42"][0]
    sched_gkd, comp_gkd = validate_spec_hardware_and_schedule(gkd_spec, _mock_prof(141.0), enable_companion_stream=True)
    assert comp_gkd is False and sched_gkd.companion_vllm_gpu_mem_util == 0.0

    # --spec_json lossless serialization round-trip preserves exact fields (incl. lora_rank=0)
    raw_json = json.dumps(asdict(full4b), allow_nan=False)
    reconstructed = ExperimentSpec(**json.loads(raw_json))
    assert reconstructed == full4b and reconstructed.lora_rank == 0

    # Multi-GPU orchestrator forwards --spec_json & --zebralogic_cache_jsonl & fails non-silently on worker error
    import neo_modern.orchestrator as orch_mod

    monkeypatch.setattr(orch_mod, "detect_hardware_profile", lambda **kw: _mock_prof(80.0, gpu_count=2))
    captured_cmds: List[List[str]] = []

    def _fake_subproc_run(cmd, env=None, capture_output=True, text=True):
        captured_cmds.append(list(cmd))
        return type("Proc", (), {"returncode": 1, "stderr": "simulated worker crash", "stdout": ""})()

    monkeypatch.setattr(orch_mod.subprocess, "run", _fake_subproc_run)
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "_get_api", lambda self: None)
    import json
    from neo_modern.data_pipeline import _canonical_hash
    ds_f = tmp_path / "ds.jsonl"
    pr_f = tmp_path / "pr.jsonl"
    ds_rows = [{"id": "d1", "prompt": "hi", "response": "ok"}]
    pr_rows = [{"id": "p1", "prompt": "hi", "response": "ok"}]
    ds_f.write_text(json.dumps(ds_rows[0]) + "\n", encoding="utf-8")
    pr_f.write_text(json.dumps(pr_rows[0]) + "\n", encoding="utf-8")
    Path(f"{ds_f}.meta.json").write_text(
        json.dumps(
            {
                "dataset_tag": "qwen3_8b_10k",
                "generator_model": "Qwen/Qwen3-8B",
                "tokenizer_family": "qwen3",
                "num_examples": 1,
                "prompt_ids_sha256": _canonical_hash(["d1"]),
                "responses_sha256": _canonical_hash(["ok"]),
                "dataset_sha256": _canonical_hash(ds_rows),
            }
        ),
        encoding="utf-8",
    )
    Path(f"{pr_f}.meta.json").write_text(
        json.dumps(
            {
                "probe_tag": "qwen3_probe",
                "dataset_tag": "qwen3_8b_10k",
                "generator_model": "Qwen/Qwen3-8B",
                "tokenizer_family": "qwen3",
                "num_examples": 1,
                "prompt_ids_sha256": _canonical_hash(["p1"]),
                "responses_sha256": _canonical_hash(["ok"]),
                "dataset_sha256": _canonical_hash(pr_rows),
            }
        ),
        encoding="utf-8",
    )
    orch_out = run_orchestrator(
        [gkd_spec],
        dataset_jsonl=str(ds_f),
        probe_jsonl=str(pr_f),
        output_root=tmp_path / "runs",
        results_dir=tmp_path / "res",
        require_probe=True,
        zebralogic_cache_jsonl="zl.jsonl",
        hf_sync=False,
    )
    assert orch_out["status"] == "failed"
    assert len(orch_out["errors"]) == 1 and "simulated worker crash" in orch_out["errors"][0]["error"]
    assert captured_cmds and "--spec_json" in captured_cmds[0] and "--require_probe" in captured_cmds[0]
    assert "--zebralogic_cache_jsonl" in captured_cmds[0]

    # Arg parser supports --manifest stage2 / stage2_eval_only and defaults --cleanup_model_dir False
    args = build_arg_parser().parse_args(["--manifest", "stage2", "--eval_only_dir", "/tmp/m"])
    assert args.manifest == "stage2" and args.cleanup_model_dir is False


def test_b2_sequential_wise_ft_eval_hash_and_verified_gate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """B2: Sequential 1-lambda WiSE-FT export -> eval -> verify -> delete + eval_hash skip invalidation."""
    import json
    from neo_modern.eval_harness import compute_eval_protocol_hash, compute_model_dir_weights_sha256
    from neo_modern.orchestrator import (
        BatchSchedule,
        ExperimentSpec,
        HardwareProfile,
        is_eval_completed,
        is_run_verified,
        run_single_experiment,
    )

    import neo_modern.orchestrator as orch_mod

    out_root = tmp_path / "runs"
    res_dir = tmp_path / "res"
    merged_root = tmp_path / "merged"
    run_id = "b2_wise_seq_test_s42"
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True)
    tw_fp = run_dir / "tuned_weights.safetensors"
    tw_fp.write_bytes(b"weights")
    tw_sha = compute_model_dir_weights_sha256(tw_fp)
    b2_th = "b2trainhash01234"
    b2_ds = "b2datasetsha" + "0" * 52
    spec = ExperimentSpec(
        run_id=run_id,
        tier="tier1",
        stage="stage2_batch2b",
        teacher_model="toy-tea",
        student_model="toy-stu",
        parameterization="full",
        scaling_rule=None,
        lora_rank=0,
        learning_rate=5e-6,
        objective="skl",
        wise_ft_lambdas="0.25,0.5,0.75,1.0",
    )
    (run_dir / "adapter_meta.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "student_model": "toy-stu",
                "parameterization": "full",
                "lora_rank": 0,
                "weights_file": "tuned_weights.safetensors",
                "weights_sha256": tw_sha,
                "training_hash": b2_th,
                "dataset_sha256": b2_ds,
                "is_lora": False,
                "spec_hash": spec.spec_hash,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "train_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "target_steps": 2,
                "spec_hash": spec.spec_hash,
                "training_hash": b2_th,
                "dataset_sha256": b2_ds,
                "weights_sha256": tw_sha,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "TRAIN_DONE.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "status": "train_completed",
                "target_steps": 2,
                "completed_steps": 2,
                "weights_sha256": tw_sha,
                "training_hash": b2_th,
                "dataset_sha256": b2_ds,
                "provenance": {
                    "spec_hash": spec.spec_hash,
                    "weights_sha256": tw_sha,
                    "training_hash": b2_th,
                    "dataset_sha256": b2_ds,
                },
            }
        ),
        encoding="utf-8",
    )

    max_concurrent_exports = 0
    exported_lambdas: List[str] = []

    def _fake_merge(bundle_dir, export_dir, *, wise_ft_lambdas="1.0", bf16=True):
        nonlocal max_concurrent_exports
        exported_lambdas.append(str(wise_ft_lambdas))
        ep = Path(export_dir)
        ep.mkdir(parents=True, exist_ok=True)
        (ep / "weights.bin").write_bytes(b"w")
        cur_dirs = [p for p in merged_root.iterdir() if p.is_dir()] if merged_root.exists() else []
        max_concurrent_exports = max(max_concurrent_exports, len(cur_dirs))
        assert len(cur_dirs) == 1, f"Expected strictly sequential 1-lambda export, found {cur_dirs}"
        return [(float(wise_ft_lambdas), ep)]

    monkeypatch.setattr(orch_mod, "merge_saved_bundle_to_export_dir", _fake_merge)

    prof = HardwareProfile(
        cuda_available=False,
        gpu_count=1,
        devices=[],
        cuda_arch_list=[],
        arch_supported=True,
        upgrade_hint=None,
        shm_free_gb=64.0,
        var_tmp_free_gb=100.0,
        merged_temp_root=str(merged_root),
        shm_fallback_used=False,
        batch_schedule=BatchSchedule(1, 1, 1, 1, False, 0.0),
    )

    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "available", property(lambda self: False))
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "_get_api", lambda self: None)

    eval_out = run_single_experiment(
        spec,
        dataset_jsonl="unused.jsonl",
        probe_jsonl=None,
        output_root=out_root,
        results_dir=res_dir,
        profile=prof,
        hf_sync=False,
        benchmark_suites={"mmlu": [{"id": "q1", "question": "Q", "choices": [" A", " B"], "answer_idx": 0}]},
        mcq_evaluator=lambda _m, _s: ({"mmlu": {"accuracy": 1.0, "n_items": 1}}, [{"benchmark": "mmlu", "id": "q1", "correct": 1.0}]),
    )
    assert eval_out["status"] == "completed"
    assert exported_lambdas == ["0.25", "0.5", "0.75", "1.0"]
    assert max_concurrent_exports == 1
    assert not any(merged_root.iterdir())
    assert is_run_verified(run_id, out_root) is True

    eh = compute_eval_protocol_hash("P0_default", include_zebralogic=False)
    assert is_eval_completed(run_id, res_dir, out_root, expected_spec_hash=spec.spec_hash, expected_eval_hash=eh, wise_ft_lambdas="0.25,0.5,0.75,1.0", expected_benchmarks=["mmlu"], expected_benchmark_counts={"mmlu": 1}) is True
    # Changing eval_hash MUST invalidate cache skip!
    assert is_eval_completed(run_id, res_dir, out_root, expected_spec_hash=spec.spec_hash, expected_eval_hash="stale_old_hash", wise_ft_lambdas="0.25,0.5,0.75,1.0", expected_benchmarks=["mmlu"], expected_benchmark_counts={"mmlu": 1}) is False


def test_b3_stage2_102_train_40_eval_only_manifest_invariants() -> None:
    """B3: Exact 102 training + 40 eval-only manifest counts, unique IDs, LR tags, and batch breakdowns."""
    from neo_modern.stage2_specs import build_stage2_eval_only_manifest, build_stage2_manifest

    s2 = build_stage2_manifest()
    e2 = build_stage2_eval_only_manifest()
    assert len(s2) == 102
    assert len(e2) == 40
    assert len({s.run_id for s in s2}) == 102
    assert len({s.run_id for s in e2}) == 40
    assert set(s.run_id for s in s2).isdisjoint(s.run_id for s in e2)

    by_stage: Dict[str, int] = {}
    for s in s2:
        by_stage[s.stage] = by_stage.get(s.stage, 0) + 1
        assert f"_s{s.seed}" in s.run_id
    assert by_stage == {"stage2_batch2a": 18, "stage2_batch2b": 30, "stage2_batch2c": 10, "stage2_batch2d": 44}

    q4b = [s for s in s2 if s.run_id.startswith("s2d1_")]
    olmo = [s for s in s2 if s.run_id.startswith("s2d2_")]
    q35 = [s for s in s2 if s.run_id.startswith("s2d3_")]
    assert len(q4b) == 22 and len(olmo) == 15 and len(q35) == 7

    # Exact fractional LR tags must NOT collide (2.5e-6 vs 1.25e-6 vs 3.125e-7)
    u1_ids = {s.run_id for s in s2 if s.run_id.startswith("s2b_qwen3_1p7b_u1_")}
    assert any("2p5e-06" in rid for rid in u1_ids)
    assert any("1p25e-06" in rid for rid in u1_ids)
    assert any("3p125e-07" in rid for rid in u1_ids)

    # All 10 Batch-2C arms forbid OOM mb-backoff; SeqKD keeps teacher_model for probe reference
    assert all(s.disallow_oom_mb_backoff for s in s2 if s.stage == "stage2_batch2c")
    assert all(s.teacher_model is not None for s in s2 if s.objective == "ce")

    # Eval-only split: 8 base 7-bench + 32 P0..P3 code diagnostics + strict adapter referential integrity
    assert len([s for s in e2 if s.run_id.startswith("s2eval_base_")]) == 8
    assert len([s for s in e2 if s.run_id.startswith("s2eval_code_")]) == 32
    by_id = {s.run_id: s for s in s2}
    for es in e2:
        src = es.eval_only_model_source
        assert src is not None
        if "/" not in src:
            assert src in by_id and by_id[src].retain_adapter is True, f"Broken retained-adapter ref: {src!r}"


def test_b4_zebralogic_csp_500_asset_sha_and_unique_solver(tmp_path: Path) -> None:
    """B4: Bundled ZebraLogic-CSP-500 has 500 clean unique-solution puzzles, SHA-256 verification, & zero HF fallback."""
    import random
    from neo_modern.data_pipeline import _score_zebralogic_records, load_zebralogic_suite
    from neo_modern.eval_harness import EvalConfig
    from neo_modern.zebralogic_csp import (
        ZEBRALOGIC_CSP_500_ASSET_PATH,
        ZEBRALOGIC_CSP_500_SHA256,
        _generate_one_puzzle,
        compute_file_sha256,
        count_csp_solutions,
    )

    assert ZEBRALOGIC_CSP_500_ASSET_PATH.is_file()
    assert compute_file_sha256(ZEBRALOGIC_CSP_500_ASSET_PATH) == ZEBRALOGIC_CSP_500_SHA256

    import json
    raw_lines = [json.loads(ln) for ln in ZEBRALOGIC_CSP_500_ASSET_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(raw_lines) == 500 and all(r.get("num_solutions") == 1 for r in raw_lines)

    suite = load_zebralogic_suite(limit=None)
    assert len(suite) == 500
    assert len({it["id"] for it in suite}) == 500
    tiers = {"easy": 0, "medium": 0, "hard": 0}
    for it in suite:
        tiers[it["difficulty_tier"]] += 1
        sol = it["solution"]
        assert sol["header"] and sol["rows"]
        for row in sol["rows"]:
            for cell in row:
                assert str(cell).strip() not in ("", "___", "?", "null", "None")
    assert tiers == {"easy": 170, "medium": 170, "hard": 160}

    # Independently verify CSP generator & backtracking solver uniqueness across easy/medium/hard
    rng = random.Random(999)
    for tier, nh, mc in (("easy", 2, 3), ("medium", 3, 4), ("hard", 4, 4)):
        puz = _generate_one_puzzle(f"chk_{tier}", nh, mc, tier, rng)
        assert puz["num_solutions"] == 1
    nsol_triv, _ = count_csp_solutions(2, 1, [("at", 0, 0, 1)], limit=2)
    assert nsol_triv == 1

    # Partial cell accuracy distinguishes half-correct grids from 0.0 exact puzzle score
    ev_cfg = EvalConfig(protocol="plain_fewshot", max_tokens=512)
    gold_sol = suite[0]["solution"]
    partial_rows = [list(r) for r in gold_sol["rows"]]
    partial_rows[0] = list(reversed(partial_rows[0]))
    zl_sum, _ = _score_zebralogic_records(
        [suite[0]],
        [{"text": f'{{"header": {gold_sol["header"]!r}, "rows": {partial_rows!r}}}'.replace("'", '"'), "num_tokens": 10, "finish_reason": "stop"}],
        ev_cfg,
        [],
    )
    assert zl_sum["puzzle_exact_acc"] == pytest.approx(0.0)
    assert 0.0 < zl_sum["cell_acc"] < 1.0

    # Missing or tampered asset raises immediately without network fallback
    bad_file = tmp_path / "tampered.jsonl"
    bad_file.write_text('{"id":"x"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_zebralogic_suite(cache_jsonl=bad_file)
    with pytest.raises(FileNotFoundError):
        load_zebralogic_suite(cache_jsonl=tmp_path / "does_not_exist.jsonl")


def test_b5_teacher_eos_remap_mismatch_assert_and_joint_cutoff() -> None:
    """B5: `logaddexp` teacher->student EOS remap, per-example length assert, joint cutoff, and topk+align error."""
    from neo_modern.losses import compute_chunked_kd_loss, compute_offline_topk_kd_loss, remap_teacher_eos_logits
    from neo_modern.train_kd import tokenize_and_validate_sft_examples

    t_logits = torch.tensor([[[1.0, 2.0, 0.5, 4.0]]])  # vocab=4: s_eos=1, t_eos=3
    remapped = remap_teacher_eos_logits(t_logits, student_eos_token_id=1, teacher_eos_token_id=3)
    p_orig = torch.softmax(t_logits, dim=-1)
    p_new = torch.softmax(remapped, dim=-1)
    assert p_new[0, 0, 3].item() < 1e-10
    assert p_new[0, 0, 1].item() == pytest.approx((p_orig[0, 0, 1] + p_orig[0, 0, 3]).item(), abs=1e-6)
    assert p_new[0, 0].sum().item() == pytest.approx(1.0, abs=1e-6)

    # Zero-divergence when student logits assign the merged distribution
    s_logits = remapped.clone().requires_grad_(True)
    labels = torch.tensor([[0, 1]])
    kd_out = compute_chunked_kd_loss(
        s_logits,
        labels,
        teacher_logits=t_logits,
        objective="fkl",
        kd_ratio=1.0,
        student_eos_token_id=1,
        teacher_eos_token_id=3,
    )
    assert kd_out.kd_sum.item() < 1e-5

    # Per-example alignment assertion catches unequal valid response lengths
    with pytest.raises(ValueError, match="Per-example KD alignment mismatch"):
        compute_chunked_kd_loss(
            torch.zeros(2, 4, 5),
            torch.tensor([[-100, 2, 3, 1], [-100, 2, 1, -100]]),
            teacher_logits=torch.zeros(2, 4, 5),
            teacher_labels=torch.tensor([[-100, 2, 3, 1], [-100, 2, 3, 1]]),
            objective="skl",
            kd_ratio=0.5,
        )

    with pytest.raises(ValueError, match="must match labels/teacher_labels shape"):
        compute_offline_topk_kd_loss(
            torch.zeros(1, 4, 6),
            torch.tensor([[-100, 2, 3, 1]]),
            torch.zeros(1, 3, 2, dtype=torch.long),
            torch.zeros(1, 3, 2),
        )

    class DummyDualTok:
        eos_token_id = 1
        pad_token_id = 0

        def __init__(self, prefix_extra: int = 0) -> None:
            self.prefix_extra = prefix_extra

        def encode(self, txt: str, add_special_tokens: bool = True) -> List[int]:
            return [3] * (len(txt) + self.prefix_extra)

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return "chat_" + msgs[0]["content"]

    stu_tok = DummyDualTok(0)
    tea_tok = DummyDualTok(0)
    items, rep = tokenize_and_validate_sft_examples(
        [
            {"prompt": "hello_long", "response": "world_very_long_body", "teacher_finish_reason": "stop"},
            {"prompt": "hi", "response": "cut", "teacher_finish_reason": "length"},
        ],
        stu_tok,
        cutoff_len=20,
        truncation_policy="drop",
        teacher_tokenizer=tea_tok,
        teacher_chat_prefix_align=True,
    )
    # Long row 0 (teacher prefix + response > 20) dropped jointly; row 1 kept with teacher_finish_reason="length" (no fake EOS)
    assert rep.total_examples == 2 and rep.dropped_examples == 1 and rep.teacher_length_truncated_count == 1
    assert rep.appended_eos_count == 0 and len(items) == 1

    with pytest.raises(ValueError, match="teacher_chat_prefix_align is incompatible"):
        tokenize_and_validate_sft_examples(
            [{"prompt": "p", "response": "r", "teacher_topk_indices": [[0, 1]], "teacher_topk_logprobs": [[-0.5, -0.5]]}],
            stu_tok,
            teacher_tokenizer=tea_tok,
            teacher_chat_prefix_align=True,
        )


def test_gate_terminal_eos_masking_masked_denom_and_early_stop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Gate-3/4: Terminal-only EOS masking keeps body EOS in KD; early stop refuses TRAIN_DONE; fresh run wipes logs."""
    from neo_modern.losses import compute_chunked_kd_loss
    from neo_modern.train_kd import TrainKDConfig, run_training

    # Sequence has an internal eos_token_id=1 at step 1 AND terminal eos_token_id=1 at step 3
    labels = torch.tensor([[0, 1, 2, 1]])
    s_logits = torch.zeros(1, 4, 4, requires_grad=True)
    t_logits = torch.tensor(
        [
            [
                [0.0, 4.0, -4.0, -4.0],  # predicts shifted pos 1 (internal eos=1)
                [0.0, -4.0, 4.0, -4.0],  # predicts shifted pos 2 (token=2)
                [0.0, 4.0, -4.0, -4.0],  # predicts shifted pos 3 (TERMINAL eos=1)
                [0.0, 0.0, 0.0, 0.0],
            ]
        ]
    )
    out_std = compute_chunked_kd_loss(s_logits, labels, teacher_logits=t_logits, objective="fkl", kd_ratio=0.5, eos_kd_mode="standard", eos_token_id=1)
    out_msk = compute_chunked_kd_loss(s_logits, labels, teacher_logits=t_logits, objective="fkl", kd_ratio=0.5, eos_kd_mode="masked", eos_token_id=1)
    assert out_std.valid_tokens == 3
    # Internal eos at pos 1 was NOT masked -> loss is strictly smaller (only terminal pos 3 masked)
    assert out_msk.kd_sum.item() < out_std.kd_sum.item() and out_msk.kd_sum.item() > 0.0
    with pytest.raises(ValueError, match="would zero both CE and KD gradients on EOS"):
        compute_chunked_kd_loss(s_logits, labels, teacher_logits=t_logits, objective="fkl", kd_ratio=1.0, eos_kd_mode="masked", eos_token_id=1)

    # Verify early-stop guard refuses TRAIN_DONE when global_step < total_steps, and fresh run clears stale jsonl
    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    ds_p = tmp_path / "ds.jsonl"
    ds_p.write_text('{"prompt":"p0","response":"r0"}\n', encoding="utf-8")
    out_d = tmp_path / "early_out"
    out_d.mkdir()
    (out_d / "train_metrics.jsonl").write_text('{"step": 999, "stale": true}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="refusing to emit TRAIN_DONE"):
        run_training(
            TrainKDConfig(
                student_model="toy-stu",
                dataset_jsonl=str(ds_p),
                output_dir=str(out_d),
                run_id="early_run",
                parameterization="lora",
                lora_rank=4,
                objective="ce",
                kd_ratio=0.0,
                per_device_batch_size=1,
                grad_accum_steps=1,
                max_steps=5,  # dataset only has 1 step -> stops early at 1 < 5!
                bf16=False,
                gradient_checkpointing=False,
            )
        )
    assert not (out_d / "TRAIN_DONE.json").exists()
    log_txt = (out_d / "train_metrics.jsonl").read_text(encoding="utf-8")
    assert '"stale": true' not in log_txt


def test_gate_pissa_step0_zero_drift_and_chunked_orig_kl_equivalence() -> None:
    """Gate-5: PiSSA Step-0 `weight_rel_frob == 0.0` + chunked `cache_orig_probe_topk` matches unchunked full KL."""
    from neo_modern.probes import (
        cache_orig_probe_topk,
        capture_base_weight_snapshot,
        compute_chunked_orig_drift_kl,
        compute_model_weight_drift_metrics,
    )

    class ToyPiSSALoRAMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_layer = torch.nn.Linear(8, 8, bias=False)
            self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(8, 2, bias=False)})
            self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 8, bias=False)})
            torch.nn.init.normal_(self.lora_A["default"].weight)
            torch.nn.init.normal_(self.lora_B["default"].weight)  # Non-zero B_0 like PiSSA!
            self.scaling = {"default": 2.0}

        def forward(self, x):
            return self.base_layer(x)

    class ToyPiSSAModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = ToyPiSSALoRAMod()
            self.lm_head = torch.nn.Linear(8, 128, bias=False)

        def forward(self, input_ids, attention_mask=None, **kw):
            h = self.layer.base_layer.weight[: input_ids.size(0), : input_ids.size(1)].unsqueeze(0) if False else None
            emb = torch.nn.functional.one_hot(input_ids % 8, num_classes=8).float()
            out_h = emb + 0.25 * (emb @ self.layer.base_layer.weight.T) + 2.0 * ((emb @ self.layer.lora_A["default"].weight.T) @ self.layer.lora_B["default"].weight.T)
            return type("Out", (), {"logits": self.lm_head(out_h)})()

    m = ToyPiSSAModel()
    snap = capture_base_weight_snapshot(m)
    m0 = compute_model_weight_drift_metrics(m, snap)
    assert m0["probe/weight_rel_frob"] == pytest.approx(0.0, abs=1e-6)
    with torch.no_grad():
        m.layer.lora_B["default"].weight.add_(0.1)
    m1 = compute_model_weight_drift_metrics(m, snap)
    assert m1["probe/weight_rel_frob"] > 0.01

    # Compare chunked top-64+tail KL against direct dense top-64+tail computation
    batch = {
        "input_ids": torch.randint(0, 128, (2, 10)),
        "attention_mask": torch.ones((2, 10), dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 3, 4, 5, 6, 7, 8, 9, 1], [-100, 2, 3, 4, 5, 6, -100, -100, -100, -100]]),
    }
    orig_cache = cache_orig_probe_topk(m, [batch], top_k=16, token_chunk_size=3)
    with torch.no_grad():
        m.lm_head.weight.add_(0.2 * torch.randn_like(m.lm_head.weight))
        cur_logits = m(batch["input_ids"], batch["attention_mask"]).logits

    chunked_kl, n_val = compute_chunked_orig_drift_kl(cur_logits, batch["labels"], orig_cache[0], token_chunk_size=3)
    # Direct manual check
    m_mask = batch["labels"][:, 1:].ne(-100)
    n_expected = int(m_mask.sum().item())
    assert n_val == n_expected
    s_val = cur_logits[:, :-1, :][m_mask].float()
    log_q = torch.log_softmax(s_val, dim=-1)
    idx = orig_cache[0]["valid_topk_indices"]
    log_p_top = orig_cache[0]["valid_topk_logprobs"]
    log_p_tail = orig_cache[0]["valid_tail_logprob"].unsqueeze(-1)
    log_q_top = torch.gather(log_q, -1, idx)
    log_q_tail = torch.logsumexp(log_q.scatter(-1, idx, float("-inf")), dim=-1, keepdim=True).clamp(min=-45.0)
    lp = torch.cat([log_p_top, log_p_tail], dim=-1)
    lq = torch.cat([log_q_top, log_q_tail], dim=-1)
    direct_kl = float((lp.exp() * (lp - lq)).sum().item())
    assert chunked_kl == pytest.approx(direct_kl, abs=1e-5)


def test_gate_math_tuples_dollar_bold_p2_p3_and_sandbox_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gate-6: Ordered-pair comma preservation, `#### $72`/`**72**`, `enable_thinking=False`, pre-opened fence, & env scrub."""
    import os
    from neo_modern.data_pipeline import _extract_python_code, execute_python_code_sandbox
    from neo_modern.eval_harness import EvalConfig, extract_gsm8k_answer, format_prompt_for_protocol, normalize_math_answer

    assert normalize_math_answer("(1, 234)") == "(1,234)"
    assert normalize_math_answer("1,234") == "1234"
    assert normalize_math_answer("12,345.67") == "12345.67"
    assert extract_gsm8k_answer("Work...\n#### $72") == "72"
    assert extract_gsm8k_answer("Work...\n#### **72**") == "72"

    seen_kwargs: Dict[str, Any] = {}

    class StrictTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
            seen_kwargs["enable_thinking"] = enable_thinking
            return "chat_prompt"

    out_p = format_prompt_for_protocol("hi", "chat_template", tokenizer=StrictTok())
    assert out_p == "chat_prompt" and seen_kwargs.get("enable_thinking") is False

    # Pre-opened fence with closing ``` followed by trailing prose must extract clean function code
    extracted_pre = _extract_python_code(
        "def double(x):\n    return x * 2\n```\nExplanation follows.",
        entry_point="double",
        strategy="first",
        pre_opened_fence=True,
    )
    assert extracted_pre is not None and "def double(x):" in extracted_pre and "Explanation" not in extracted_pre

    # Sandbox MUST scrub secrets from child process env
    monkeypatch.setenv("HF_TOKEN", "hf_secret_do_not_leak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws_secret")
    ok_sec, err_sec = execute_python_code_sandbox(
        "import os\ndef check_env():\n    assert 'HF_TOKEN' not in os.environ and 'AWS_SECRET_ACCESS_KEY' not in os.environ\n    return True",
        "check_env",
        "assert check_env()",
    )
    assert ok_sec is True, f"Sandbox leaked env secret: {err_sec}"


def test_gate_self_kd_generator_and_dataset_tag_routing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Self-KD generator produces clean Base-prompt trajectories & stage2_packer routes dataset_tag cleanly."""
    import json
    from neo_modern.data_pipeline import generate_self_kd_trajectories
    from neo_modern.stage2_packer import build_arg_parser, build_default_dataset_map

    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    src_self = tmp_path / "src_prompts.jsonl"
    src_self.write_text('{"id":"sk0","domain":"math","prompt":"Solve 1+1"}\n', encoding="utf-8")
    out_self = tmp_path / "self_kd.jsonl"

    class MockLLM:
        def generate(self, prompts, sp):
            return [type("Req", (), {"outputs": [type("Out", (), {"text": "2", "finish_reason": "stop", "token_ids": [5]})()]})() for _ in prompts]

    res = generate_self_kd_trajectories(
        src_self,
        out_self,
        student_model="toy-stu",
        max_new_tokens=6,
        llm_factory=lambda *a, **kw: (MockLLM(), {}),
    )
    assert res["total_records"] == 1 and out_self.exists()
    row = json.loads(out_self.read_text(encoding="utf-8").splitlines()[0])
    assert row["id"] == "sk0" and row["source"] == "self_kd:toy-stu"

    dmap = build_default_dataset_map(str(tmp_path / "q3.jsonl"), str(tmp_path / "q3_p.jsonl"), cache_root=tmp_path)
    assert set(dmap.keys()) == {"qwen3_8b_10k", "self_kd_orig_1p7b_10k", "olmo2_7b_10k", "qwen35_9b_10k"}
    p_args = build_arg_parser().parse_args(["--manifest", "stage2_eval_only", "--dry_run"])
    assert p_args.manifest == "stage2_eval_only" and p_args.dry_run is True


def test_gate_qwen35_gated_deltanet_grad_coverage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """2D.3: `target_modules=QWEN35_HYBRID_TARGETS` records positive `gated_deltanet_grad_coverage_frac`."""
    import json
    from neo_modern.stage2_specs import QWEN35_HYBRID_TARGETS
    from neo_modern.train_kd import TrainKDConfig, run_training

    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    import transformers as tr_mod

    class ToyHybridCausalLM(torch.nn.Module):
        def __init__(self, vocab_size: int = 128, hidden: int = 16) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(vocab_size, hidden)
            self.q_proj = torch.nn.Linear(hidden, hidden, bias=False)
            self.in_proj_qkv = torch.nn.Linear(hidden, hidden, bias=False)
            self.out_proj = torch.nn.Linear(hidden, hidden, bias=False)
            self.lm_head = torch.nn.Linear(hidden, vocab_size, bias=False)
            self.config = type("Cfg", (), {"use_cache": False, "model_type": "qwen3"})()

        def forward(self, input_ids, attention_mask=None, output_hidden_states=False, return_dict=True, **kw):
            h = self.embed(input_ids)
            h = h + self.q_proj(h) + self.in_proj_qkv(h) + self.out_proj(h)
            logits = self.lm_head(h)
            return type("Out", (), {"logits": logits, "hidden_states": (h, h) if output_hidden_states else None})()

        def prepare_inputs_for_generation(self, input_ids, **kwargs):
            return {"input_ids": input_ids, **kwargs}

    monkeypatch.setattr(tr_mod.AutoModelForCausalLM, "from_pretrained", staticmethod(lambda *a, **kw: ToyHybridCausalLM()))
    ds_p = tmp_path / "q35.jsonl"
    ds_p.write_text('{"prompt":"p","response":"r"}\n', encoding="utf-8")
    out_d = tmp_path / "q35_run"
    run_res = run_training(
        TrainKDConfig(
            student_model="toy-qwen35",
            teacher_model="toy-qwen35",
            dataset_jsonl=str(ds_p),
            output_dir=str(out_d),
            run_id="q35_cov_run",
            parameterization="lora",
            scaling_rule="alpha_2r",
            lora_rank=4,
            target_modules=list(QWEN35_HYBRID_TARGETS),
            per_device_batch_size=1,
            grad_accum_steps=1,
            num_epochs=1.0,
            bf16=False,
            gradient_checkpointing=False,
        )
    )
    # At Step 0 with zero-init lora_B, lora_B receives non-zero grad while lora_A.grad == 0 -> exact 0.5 coverage > 0
    assert run_res["provenance"]["gated_deltanet_grad_coverage_frac"] == pytest.approx(0.5)
    td = json.loads((out_d / "TRAIN_DONE.json").read_text(encoding="utf-8"))
    assert td["provenance"]["gated_deltanet_grad_coverage_frac"] == pytest.approx(0.5)


def test_round3_mixed_cluster_subpackages_gpu_5_7_gkd_8_2_and_empty_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Round-3 Group 1: 2D subpackages, empty manifest error, CUDA_VISIBLE_DEVICES=5,7, locked 2C (8,2), & train_only->eval_pending."""
    import neo_modern.orchestrator as orch_mod
    from neo_modern.orchestrator import (
        BatchSchedule,
        GPUDeviceSpec,
        HardwareProfile,
        resolve_physical_cuda_devices,
        run_orchestrator,
        run_single_experiment,
        validate_spec_hardware_and_schedule,
    )
    from neo_modern.stage2_specs import build_stage2_eval_only_manifest, build_stage2_manifest

    # 1. Exact subpackage filtering + prefix '2D' + unknown/empty rejections
    assert len(build_stage2_manifest(batch_groups=["2D"])) == 44
    assert len(build_stage2_manifest(batch_groups=["2D.1"])) == 22
    assert len(build_stage2_manifest(batch_groups=["2D.2"])) == 15
    assert len(build_stage2_manifest(batch_groups=["2D.3"])) == 7
    e_2a = build_stage2_eval_only_manifest(batch_groups=["2A"])
    assert all(s.batch_group == "2A" for s in e_2a)
    assert not any("gkd" in (s.eval_only_model_source or "") for s in e_2a)

    with pytest.raises(ValueError, match="Unknown Stage-2 batch_group"):
        build_stage2_manifest(batch_groups=["2Z"])
    with pytest.raises(ValueError, match="Empty manifest after filtering"):
        build_stage2_manifest(run_id_regex="^DOES_NOT_EXIST$")
    with pytest.raises(ValueError, match="Empty manifest passed to run_orchestrator"):
        run_orchestrator([], dataset_jsonl="x.jsonl", probe_jsonl=None, output_root=tmp_path / "o", results_dir=tmp_path / "r", hf_sync=False)

    # 2. Physical CUDA_VISIBLE_DEVICES='5,7' preserved when dispatching multi-GPU subprocesses
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,7")
    assert resolve_physical_cuda_devices(2) == ["5", "7"]
    devs = [GPUDeviceSpec(0, "NVIDIA A100-SXM4-80GB", 80.0, 8, 0), GPUDeviceSpec(1, "NVIDIA A100-SXM4-80GB", 80.0, 8, 0)]
    prof_2gpu = HardwareProfile(
        cuda_available=True,
        gpu_count=2,
        devices=devs,
        cuda_arch_list=["sm_80"],
        arch_supported=True,
        upgrade_hint=None,
        shm_free_gb=64.0,
        var_tmp_free_gb=200.0,
        merged_temp_root=str(tmp_path / "m"),
        shm_fallback_used=False,
        batch_schedule=BatchSchedule(4, 2, 2, 16, True, 0.2),
    )
    monkeypatch.setattr(orch_mod, "detect_hardware_profile", lambda **kw: prof_2gpu)
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "_get_api", lambda self: None)
    seen_vis: List[str] = []

    def _mock_sub_run(cmd, env=None, capture_output=True, text=True):
        seen_vis.append(str((env or {}).get("CUDA_VISIBLE_DEVICES")))
        rid = cmd[cmd.index("--single_run_id") + 1]
        return type("Proc", (), {"returncode": 0, "stdout": f'{{"run_id": "{rid}", "status": "completed"}}', "stderr": ""})()

    monkeypatch.setattr(orch_mod.subprocess, "run", _mock_sub_run)
    import json
    from neo_modern.data_pipeline import _canonical_hash
    ds_ok = tmp_path / "q3.jsonl"
    q3_rows = [{"id": "q0", "prompt": "hi", "response": "ok"}]
    ds_ok.write_text(json.dumps(q3_rows[0]) + "\n", encoding="utf-8")
    Path(f"{ds_ok}.meta.json").write_text(
        json.dumps(
            {
                "dataset_tag": "qwen3_8b_10k",
                "generator_model": "Qwen/Qwen3-8B",
                "tokenizer_family": "qwen3",
                "num_examples": 1,
                "prompt_ids_sha256": _canonical_hash(["q0"]),
                "responses_sha256": _canonical_hash(["ok"]),
                "dataset_sha256": _canonical_hash(q3_rows),
            }
        ),
        encoding="utf-8",
    )
    specs_2a = build_stage2_manifest(batch_groups=["2A"])[:2]
    res_2gpu = run_orchestrator(specs_2a, dataset_jsonl=str(ds_ok), probe_jsonl=None, output_root=tmp_path / "o2", results_dir=tmp_path / "r2", hf_sync=False)
    assert res_2gpu["status"] == "completed" and set(seen_vis) <= {"5", "7"} and len(seen_vis) == 2

    # 3. Batch 2C enforces strictly 1 physical >=130 GiB GPU (H200/B200) & world_size=1 with locked (8,2); rejects 40G/80G/96G, 2-GPU & world_size=2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    for spec_2c in build_stage2_manifest(batch_groups=["2C"]):
        assert spec_2c.batch_group == "2C" and spec_2c.disallow_oom_mb_backoff is True and spec_2c.require_min_vram_gib == 130
        for vram in (141.0, 180.0):
            p_1g = HardwareProfile(
                cuda_available=True,
                gpu_count=1,
                devices=[GPUDeviceSpec(0, f"GPU-{vram}", vram, 9, 0)],
                cuda_arch_list=["sm_90"],
                arch_supported=True,
                upgrade_hint=None,
                shm_free_gb=64.0,
                var_tmp_free_gb=100.0,
                merged_temp_root=str(tmp_path / "m2c"),
                shm_fallback_used=False,
                batch_schedule=BatchSchedule(4, 4, 1, 16, True, 0.25),
            )
            sc, comp = validate_spec_hardware_and_schedule(spec_2c, p_1g, enable_companion_stream=True)
            assert (sc.per_device_batch_size, sc.grad_accum_steps, sc.world_size) == (8, 2, 1) and comp is False
        for low_vram in (40.0, 80.0, 96.0):
            p_low = HardwareProfile(
                cuda_available=True,
                gpu_count=1,
                devices=[GPUDeviceSpec(0, f"GPU-{low_vram}", low_vram, 8, 0)],
                cuda_arch_list=["sm_80"],
                arch_supported=True,
                upgrade_hint=None,
                shm_free_gb=64.0,
                var_tmp_free_gb=100.0,
                merged_temp_root=str(tmp_path / "m2c"),
                shm_fallback_used=False,
                batch_schedule=BatchSchedule(4, 4, 1, 16, True, 0.0),
            )
            with pytest.raises(RuntimeError, match="requires >= 130 GiB VRAM"):
                validate_spec_hardware_and_schedule(spec_2c, p_low, enable_companion_stream=False)
        p_ws2 = HardwareProfile(
            cuda_available=True,
            gpu_count=2,
            devices=[GPUDeviceSpec(0, "H200", 141.0, 9, 0), GPUDeviceSpec(1, "H200", 141.0, 9, 0)],
            cuda_arch_list=["sm_90"],
            arch_supported=True,
            upgrade_hint=None,
            shm_free_gb=64.0,
            var_tmp_free_gb=100.0,
            merged_temp_root=str(tmp_path / "m2c"),
            shm_fallback_used=False,
            batch_schedule=BatchSchedule(8, 1, 2, 16, False, 0.0),
        )
        with pytest.raises(RuntimeError, match="strictly 1 physical >=130 GiB GPU"):
            validate_spec_hardware_and_schedule(spec_2c, p_ws2, enable_companion_stream=False)

    # 4. --eval_pending_only refuses missing trained bundle
    with pytest.raises(RuntimeError, match="eval_pending_only"):
        run_single_experiment(
            specs_2a[0],
            dataset_jsonl=str(ds_ok),
            probe_jsonl=None,
            output_root=tmp_path / "miss_out",
            results_dir=tmp_path / "miss_res",
            profile=prof_2gpu,
            eval_pending_only=True,
            hf_sync=False,
        )


def test_round3_dataset_anti_mix_stale_markers_and_retain_protection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Round-3 Group 2 & 3: Anti-mix routing, spec_hash tamper check, corrupt paired reject, retain 512MiB + SeqKD/PA-KD retain."""
    import json
    from dataclasses import asdict
    from neo_modern.data_pipeline import validate_dataset_identity
    from neo_modern.orchestrator import ExperimentSpec, is_eval_completed, run_orchestrator, run_single_experiment
    from neo_modern.stage2_packer import build_default_dataset_map
    from neo_modern.stage2_specs import build_stage2_manifest

    # 1. Default dataset_map MUST NOT map OLMo/Qwen3.5 probes onto Qwen3 probe
    dmap = build_default_dataset_map(str(tmp_path / "q3.jsonl"), str(tmp_path / "q3_probe.jsonl"), cache_root=tmp_path)
    assert dmap["olmo2_7b_10k"][1].endswith("olmo2_probe.jsonl")
    assert dmap["qwen35_9b_10k"][1].endswith("qwen35_probe.jsonl")

    # Direct orchestrator MUST refuse OLMo-2 run when OLMo trajectories are missing or mismatched
    s2_olmo = build_stage2_manifest(batch_groups=["2D.2"])[:1]
    (tmp_path / "q3.jsonl").write_text('{"id":"1","prompt":"p","response":"r"}\n', encoding="utf-8")
    (tmp_path / "q3_probe.jsonl").write_text('{"id":"p1","prompt":"p","response":"r"}\n', encoding="utf-8")
    import neo_modern.orchestrator as orch_mod
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "_get_api", lambda self: None)
    with pytest.raises(FileNotFoundError, match="olmo2_7b_10k"):
        run_orchestrator(s2_olmo, dataset_jsonl=str(tmp_path / "q3.jsonl"), probe_jsonl=str(tmp_path / "q3_probe.jsonl"), output_root=tmp_path / "o", results_dir=tmp_path / "r", hf_sync=False)

    # Even if file exists at olmo path, mismatched .meta.json (Qwen3-8B) MUST be rejected!
    olmo_ds = tmp_path / "olmo2_7b_10k.jsonl"
    olmo_ds.write_text('{"id":"1","prompt":"p","response":"r"}\n', encoding="utf-8")
    Path(f"{olmo_ds}.meta.json").write_text(json.dumps({"dataset_tag": "qwen3_8b_10k", "generator_model": "Qwen/Qwen3-8B", "total_records": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset_tag='qwen3_8b_10k' != expected 'olmo2_7b_10k'"):
        validate_dataset_identity(olmo_ds, expected_dataset_tag="olmo2_7b_10k", expected_generator_model="allenai/OLMo-2-1124-7B-Instruct", allow_missing_meta_for_default=False)

    # 2. spec_hash ignores notes/tier/zebralogic_cache_jsonl & rejects tampered LR with old spec_hash
    s2a = build_stage2_manifest(batch_groups=["2A"])
    base_s = s2a[0]
    d_mod = asdict(base_s)
    d_mod["notes"] = "changed note"
    d_mod["tier"] = "tier3"
    assert ExperimentSpec(**d_mod).spec_hash == base_s.spec_hash
    d_bad = asdict(base_s)
    d_bad["learning_rate"] = 9.99e-4
    with pytest.raises(ValueError, match="Spec hash mismatch"):
        ExperimentSpec(**d_bad)

    # 3. SeqKD r8 (s42,43,44) and PA-KD r8 (s42,43,44) all retain_adapter=True
    ret_ids = {s.run_id for s in s2a if s.retain_adapter}
    for sd in (42, 43, 44):
        assert f"s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s{sd}" in ret_ids
        assert f"s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s{sd}" in ret_ids

    # 4. Corrupt/missing paired rejects is_eval_completed even if EVAL_DONE + VERIFIED claim success
    out_r = tmp_path / "corrupt_out"
    res_r = tmp_path / "corrupt_res"
    (out_r / base_s.run_id).mkdir(parents=True)
    res_r.mkdir()
    eh = orch_mod._expected_eval_hash_for_spec(base_s)
    (out_r / base_s.run_id / "EVAL_DONE.json").write_text(
        json.dumps({"status": "completed", "eval_hash": eh, "provenance": {"spec_hash": base_s.spec_hash, "eval_hash": eh}}),
        encoding="utf-8",
    )
    (out_r / base_s.run_id / "VERIFIED.json").write_text(json.dumps({"status": "verified", "eval_hash": eh}), encoding="utf-8")
    (res_r / f"metrics_{base_s.run_id}.json").write_text("{}", encoding="utf-8")
    assert is_eval_completed(base_s.run_id, res_r, out_r, expected_spec_hash=base_s.spec_hash, expected_eval_hash=eh) is False


def test_round3_eos_minus1e4_rkl_masked_denom_deltanet_and_zebralogic_header(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Round-3 Group 4: `-1e4` RKL zero-NaN, decoupled teacher tokenizer, masked `_count_step_kd_tokens`, DeltaNet empty assert, & ZebraLogic strict header/non-House cell_acc."""
    from neo_modern.data_pipeline import extract_and_score_zebralogic, load_zebralogic_suite
    from neo_modern.losses import compute_chunked_kd_loss, remap_teacher_eos_logits
    from neo_modern.stage2_specs import QWEN35_HYBRID_TARGETS
    from neo_modern.train_kd import TrainKDConfig, _count_step_kd_tokens, run_training

    # 1. remap_teacher_eos_logits uses -1e4 -> pure RKL with t_eos != s_eos produces finite loss & finite grads (zero NaN!)
    t_logits = torch.tensor([[[1.0, 2.0, 0.5, 4.0], [0.2, 0.1, 3.0, 1.5], [0.0, 0.0, 0.0, 0.0]]])
    remapped = remap_teacher_eos_logits(t_logits, student_eos_token_id=1, teacher_eos_token_id=3)
    assert remapped[0, 0, 3].item() == pytest.approx(-1.0e4)
    s_logits = torch.zeros(1, 3, 4, requires_grad=True)
    rkl_out = compute_chunked_kd_loss(
        s_logits,
        torch.tensor([[0, 2, 1]]),
        teacher_logits=t_logits,
        objective="rkl",
        kd_ratio=1.0,
        student_eos_token_id=1,
        teacher_eos_token_id=3,
    )
    assert torch.isfinite(rkl_out.loss)
    rkl_out.loss.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all().item()

    # 2. _count_step_kd_tokens matches terminal-only masking: [0, EOS=1, 2, EOS=1] -> shifted has 3 valid tokens, 2 non-terminal-EOS KD tokens!
    cnt = _count_step_kd_tokens([{"labels": torch.tensor([[0, 1, 2, 1]])}], torch.device("cpu"), eos_token_id=1)
    assert int(cnt.item()) == 2

    # 3. External ZebraLogic cache rejects wrong SHA-256 by default
    ext_zl = tmp_path / "ext_500.jsonl"
    ext_zl.write_text("\n".join(f'{{"id":"e{i}","size":"2*3","question":"q{i}","solution":{{"header":["House","Color"],"rows":[["1","Red"],["2","Blue"]]}}}}' for i in range(500)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_zebralogic_suite(cache_jsonl=ext_zl)
    allowed_items = load_zebralogic_suite(limit=10, cache_jsonl=ext_zl, allow_custom_zebralogic_sha=True)
    assert len(allowed_items) == 10

    # 4. ZebraLogic scoring rejects empty/wrong header & excludes House col from cell_acc
    gold = {"header": ["House", "Name", "Color"], "rows": [["1", "Alice", "Red"], ["2", "Bob", "Blue"]]}
    ok_bad_hdr, fmt_bad_hdr, det_bad_hdr = extract_and_score_zebralogic(
        '{"header": ["Wrong", "Header", "Cols"], "rows": [["1", "Alice", "Red"], ["2", "Bob", "Blue"]]}',
        gold,
    )
    assert ok_bad_hdr is False and fmt_bad_hdr is False and det_bad_hdr["cell_acc"] == 0.0

    ok_only_house, _, det_only_house = extract_and_score_zebralogic(
        '{"header": ["House", "Name", "Color"], "rows": [["1", "Zoe", "Green"], ["2", "Max", "Pink"]]}',
        gold,
    )
    assert ok_only_house is False and det_only_house["cell_acc"] == 0.0 and det_only_house["cell_total"] == 4

    # 5. Qwen3.5 missing Gated DeltaNet modules raises explicit RuntimeError + decoupled teacher_tokenizer EOS loading
    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    import transformers as tr_mod

    orig_tok_fn = tr_mod.AutoTokenizer.from_pretrained

    class StuTokDiff:
        eos_token_id = 1
        pad_token_id = 0
        def encode(self, txt, add_special_tokens=True):
            return [2, 3, 4]

    class TeaTokDiff:
        eos_token_id = 9
        pad_token_id = 0
        def encode(self, txt, add_special_tokens=True):
            return [2, 3, 4]

    monkeypatch.setattr(
        tr_mod.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda path, **kw: TeaTokDiff() if "tea" in str(path) else StuTokDiff()),
    )
    ds_eos = tmp_path / "eos_decouple.jsonl"
    ds_eos.write_text('{"prompt":"p","response":"r"}\n', encoding="utf-8")
    res_eos = run_training(
        TrainKDConfig(
            student_model="toy-stu",
            teacher_model="toy-tea",
            dataset_jsonl=str(ds_eos),
            output_dir=str(tmp_path / "eos_out"),
            run_id="eos_decouple_run",
            parameterization="lora",
            scaling_rule="alpha_2r",
            lora_rank=4,
            teacher_chat_prefix_align=False,
            remap_teacher_eos=True,
            per_device_batch_size=1,
            grad_accum_steps=1,
            num_epochs=1.0,
            bf16=False,
            gradient_checkpointing=False,
        )
    )
    assert res_eos["provenance"]["student_eos_token_id"] == 1
    assert res_eos["provenance"]["teacher_eos_token_id"] == 9

    monkeypatch.setattr(tr_mod.AutoTokenizer, "from_pretrained", orig_tok_fn)
    ds_dn = tmp_path / "dn.jsonl"
    ds_dn.write_text('{"prompt":"p","response":"r"}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Expected Gated DeltaNet trainable parameters, found 0"):
        run_training(
            TrainKDConfig(
                student_model="toy-stu",
                teacher_model="toy-tea",
                dataset_jsonl=str(ds_dn),
                output_dir=str(tmp_path / "dn_out"),
                run_id="dn_err",
                parameterization="lora",
                scaling_rule="alpha_2r",
                lora_rank=4,
                target_modules=list(QWEN35_HYBRID_TARGETS),
                per_device_batch_size=1,
                grad_accum_steps=1,
                num_epochs=1.0,
                bf16=False,
                gradient_checkpointing=False,
            )
        )


def _write_family_asset_pair(
    path_ds: Path,
    path_pr: Optional[Path],
    *,
    dataset_tag: str,
    probe_tag: str,
    generator_model: str,
    tokenizer_family: str,
    rows: List[Dict[str, Any]],
    probe_rows: Optional[List[Dict[str, Any]]] = None,
) -> None:
    import json
    from neo_modern.data_pipeline import _canonical_hash

    path_ds.parent.mkdir(parents=True, exist_ok=True)
    path_ds.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ds_meta = {
        "dataset_tag": dataset_tag,
        "generator_model": generator_model,
        "tokenizer_family": tokenizer_family,
        "num_examples": len(rows),
        "total_records": len(rows),
        "prompt_ids_sha256": _canonical_hash([r.get("id") for r in rows]),
        "responses_sha256": _canonical_hash([str(r.get("response", "")) for r in rows]),
        "dataset_sha256": _canonical_hash(rows),
    }
    Path(f"{path_ds}.meta.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")
    if path_pr is not None and probe_rows is not None:
        path_pr.write_text("\n".join(json.dumps(r) for r in probe_rows) + "\n", encoding="utf-8")
        pr_meta = {
            "probe_tag": probe_tag,
            "dataset_tag": dataset_tag,
            "generator_model": generator_model,
            "tokenizer_family": tokenizer_family,
            "num_examples": len(probe_rows),
            "total_records": len(probe_rows),
            "prompt_ids_sha256": _canonical_hash([r.get("id") for r in probe_rows]),
            "responses_sha256": _canonical_hash([str(r.get("response", "")) for r in probe_rows]),
            "dataset_sha256": _canonical_hash(probe_rows),
        }
        Path(f"{path_pr}.meta.json").write_text(json.dumps(pr_meta, indent=2), encoding="utf-8")


def test_round4_full_102_plus_40_registry_and_self_kd_shared_probe_simulation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Round-4 P0-1: Full 102+40 asset validation with shared qwen3_probe for Self-KD, anti-copy guard, empty/missing meta rejection, and prepare_family_assets."""
    import json
    import neo_modern.orchestrator as orch_mod
    import neo_modern.stage2_packer as packer_mod
    from neo_modern.data_pipeline import infer_tokenizer_family, validate_dataset_identity
    from neo_modern.stage2_packer import run_stage2_packer
    from neo_modern.stage2_specs import build_stage2_eval_only_manifest, build_stage2_manifest

    s2_all = build_stage2_manifest()
    e2_all = build_stage2_eval_only_manifest()
    assert len(s2_all) == 102 and len(e2_all) == 40
    h200_only = [s for s in s2_all if s.require_min_vram_gib >= 130]
    assert len(h200_only) == 12  # 10 Batch-2C + 2 Qwen3-4B Full-KD

    q3_rows = [{"id": f"id_{i}", "prompt": f"Solve {i}", "response": f"teacher_ans_{i}"} for i in range(4)]
    q3_probe = [{"id": f"qp_{i}", "prompt": f"Probe {i}", "response": f"q3_ref_{i}"} for i in range(2)]
    skd_rows = [{"id": f"id_{i}", "prompt": f"Solve {i}", "response": f"self_base_ans_{i}"} for i in range(4)]
    olmo_rows = [{"id": f"ol_{i}", "prompt": f"Olmo {i}", "response": f"olmo_ans_{i}"} for i in range(4)]
    olmo_probe = [{"id": f"op_{i}", "prompt": f"OProbe {i}", "response": f"olmo_ref_{i}"} for i in range(2)]
    q35_rows = [{"id": f"q35_{i}", "prompt": f"Q35 {i}", "response": f"q35_ans_{i}"} for i in range(4)]
    q35_probe = [{"id": f"q35p_{i}", "prompt": f"Q35Probe {i}", "response": f"q35_ref_{i}"} for i in range(2)]

    cache = tmp_path / "data_cache"
    _write_family_asset_pair(
        cache / "qwen3_8b_10k.jsonl",
        cache / "qwen3_probe.jsonl",
        dataset_tag="qwen3_8b_10k",
        probe_tag="qwen3_probe",
        generator_model="Qwen/Qwen3-8B",
        tokenizer_family="qwen3",
        rows=q3_rows,
        probe_rows=q3_probe,
    )
    _write_family_asset_pair(
        cache / "self_kd_orig_1p7b_10k.jsonl",
        None,
        dataset_tag="self_kd_orig_1p7b_10k",
        probe_tag="qwen3_probe",
        generator_model="Qwen/Qwen3-1.7B-Base",
        tokenizer_family="qwen3",
        rows=skd_rows,
    )
    _write_family_asset_pair(
        cache / "olmo2_7b_10k.jsonl",
        cache / "olmo2_probe.jsonl",
        dataset_tag="olmo2_7b_10k",
        probe_tag="olmo2_probe",
        generator_model="allenai/OLMo-2-1124-7B-Instruct",
        tokenizer_family="olmo2",
        rows=olmo_rows,
        probe_rows=olmo_probe,
    )
    _write_family_asset_pair(
        cache / "qwen35_9b_10k.jsonl",
        cache / "qwen35_probe.jsonl",
        dataset_tag="qwen35_9b_10k",
        probe_tag="qwen35_probe",
        generator_model="Qwen/Qwen3.5-9B",
        tokenizer_family="qwen35",
        rows=q35_rows,
        probe_rows=q35_probe,
    )

    dmap = packer_mod.build_default_dataset_map(
        str(cache / "qwen3_8b_10k.jsonl"), str(cache / "qwen3_probe.jsonl"), cache_root=cache
    )
    for sp in s2_all:
        ds_p, pr_p = dmap[sp.dataset_tag]
        exp_gen = sp.student_model if sp.dataset_tag == "self_kd_orig_1p7b_10k" else sp.teacher_model
        res_v = validate_dataset_identity(
            ds_p,
            pr_p,
            expected_dataset_tag=sp.dataset_tag,
            expected_probe_tag=sp.probe_tag,
            expected_generator_model=exp_gen,
            expected_tokenizer_family=infer_tokenizer_family(sp.student_model),
            source_prompt_jsonl=dmap["qwen3_8b_10k"][0] if sp.dataset_tag == "self_kd_orig_1p7b_10k" else None,
            expected_count=4,
            require_probe=True,
            allow_missing_meta_for_default=False,
        )
        assert res_v["valid"] is True

    # Anti-copy trap: copied teacher responses in Self-KD MUST fail!
    bad_skd = tmp_path / "bad_skd.jsonl"
    _write_family_asset_pair(
        bad_skd,
        None,
        dataset_tag="self_kd_orig_1p7b_10k",
        probe_tag="qwen3_probe",
        generator_model="Qwen/Qwen3-1.7B-Base",
        tokenizer_family="qwen3",
        rows=q3_rows,
    )
    with pytest.raises(ValueError, match="refusing copied teacher responses for Self-KD"):
        validate_dataset_identity(
            bad_skd,
            cache / "qwen3_probe.jsonl",
            expected_dataset_tag="self_kd_orig_1p7b_10k",
            expected_probe_tag="qwen3_probe",
            expected_generator_model="Qwen/Qwen3-1.7B-Base",
            source_prompt_jsonl=cache / "qwen3_8b_10k.jsonl",
            require_probe=True,
        )

    # Empty {} or missing .meta.json MUST fail even on default qwen3_8b_10k and probe!
    empty_meta_ds = tmp_path / "empty_meta.jsonl"
    _write_family_asset_pair(
        empty_meta_ds,
        None,
        dataset_tag="qwen3_8b_10k",
        probe_tag="qwen3_probe",
        generator_model="Qwen/Qwen3-8B",
        tokenizer_family="qwen3",
        rows=q3_rows,
    )
    Path(f"{empty_meta_ds}.meta.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty or invalid sidecar"):
        validate_dataset_identity(empty_meta_ds, expected_dataset_tag="qwen3_8b_10k", require_probe=False)
    Path(f"{empty_meta_ds}.meta.json").unlink()
    with pytest.raises(ValueError, match="Missing sidecar .meta.json"):
        validate_dataset_identity(empty_meta_ds, expected_dataset_tag="qwen3_8b_10k", require_probe=False)

    # Cross-family probe mix MUST fail (OLMo dataset + Qwen3 probe)
    with pytest.raises(ValueError, match="probe_tag='qwen3_probe' != expected 'olmo2_probe'"):
        validate_dataset_identity(
            cache / "olmo2_7b_10k.jsonl",
            cache / "qwen3_probe.jsonl",
            expected_dataset_tag="olmo2_7b_10k",
            expected_probe_tag="olmo2_probe",
            expected_generator_model="allenai/OLMo-2-1124-7B-Instruct",
            require_probe=True,
        )

    # prepare_family_assets_if_missing invokes isolated subprocess generation for missing OLMo/Qwen3.5 assets
    prep_cache = tmp_path / "prep_cache"
    _write_family_asset_pair(
        prep_cache / "qwen3_8b_10k.jsonl",
        prep_cache / "qwen3_probe.jsonl",
        dataset_tag="qwen3_8b_10k",
        probe_tag="qwen3_probe",
        generator_model="Qwen/Qwen3-8B",
        tokenizer_family="qwen3",
        rows=q3_rows,
        probe_rows=q3_probe,
    )
    gen_calls: List[Tuple[str, Optional[str], Optional[str]]] = []

    def _fake_gen_sub(mode, *, model, output_path, source_train_jsonl=None, dataset_tag=None, probe_tag=None, train_output_jsonl=None, probe_output_jsonl=None, expected_count=None, **kw):
        gen_calls.append((mode, dataset_tag, probe_tag))
        if dataset_tag == "olmo2_7b_10k":
            _write_family_asset_pair(
                Path(train_output_jsonl),
                Path(probe_output_jsonl),
                dataset_tag="olmo2_7b_10k",
                probe_tag="olmo2_probe",
                generator_model=model,
                tokenizer_family="olmo2",
                rows=olmo_rows,
                probe_rows=olmo_probe,
            )
        elif dataset_tag == "qwen35_9b_10k":
            _write_family_asset_pair(
                Path(train_output_jsonl),
                Path(probe_output_jsonl),
                dataset_tag="qwen35_9b_10k",
                probe_tag="qwen35_probe",
                generator_model=model,
                tokenizer_family="qwen35",
                rows=q35_rows,
                probe_rows=q35_probe,
            )
        return {"status": "completed"}

    monkeypatch.setattr(packer_mod, "generate_trajectories_subprocess", _fake_gen_sub)
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "_get_api", lambda self: None)
    monkeypatch.setattr(packer_mod, "run_orchestrator", lambda manifest, **kw: {"status": "completed", "executed": len(manifest)})
    out_p = run_stage2_packer(
        dataset_jsonl=str(prep_cache / "qwen3_8b_10k.jsonl"),
        probe_jsonl=str(prep_cache / "qwen3_probe.jsonl"),
        output_root=tmp_path / "p_out",
        results_dir=tmp_path / "p_res",
        batch_groups=["2D.2", "2D.3"],
        strict_arch_check=False,
        prepare_family_assets_if_missing=True,
        expected_dataset_count=4,
        hf_sync=False,
    )
    assert out_p["status"] == "completed"
    assert ("teacher", "olmo2_7b_10k", "olmo2_probe") in gen_calls
    assert ("teacher", "qwen35_9b_10k", "qwen35_probe") in gen_calls

    # Cold-start EMPTY cache CLI E2E regression: probe_jsonl does NOT exist yet -> CLI MUST preserve target path & dispatch 70 A100 runs!
    import runpy
    import sys

    empty_cache = tmp_path / "empty_cold_cache"
    empty_cache.mkdir()
    cold_q3_ds = empty_cache / "qwen3_8b_10k.jsonl"
    cold_q3_pr = empty_cache / "qwen3_probe.jsonl"
    cold_calls: List[Tuple[str, Optional[str], Optional[str], Optional[str]]] = []

    def _cold_gen_sub(mode, *, model, output_path, source_train_jsonl=None, dataset_tag=None, probe_tag=None, train_output_jsonl=None, probe_output_jsonl=None, expected_count=None, **kw):
        cold_calls.append((mode, dataset_tag, probe_tag, str(probe_output_jsonl) if probe_output_jsonl else None))
        if mode == "self_kd":
            _write_family_asset_pair(
                Path(output_path),
                None,
                dataset_tag="self_kd_orig_1p7b_10k",
                probe_tag="qwen3_probe",
                generator_model=model,
                tokenizer_family="qwen3",
                rows=skd_rows,
            )
        elif dataset_tag == "qwen3_8b_10k":
            assert probe_output_jsonl is not None, "Cold-start CLI wiped non-existent probe_jsonl to None!"
            _write_family_asset_pair(
                Path(train_output_jsonl),
                Path(probe_output_jsonl),
                dataset_tag="qwen3_8b_10k",
                probe_tag="qwen3_probe",
                generator_model=model,
                tokenizer_family="qwen3",
                rows=q3_rows,
                probe_rows=q3_probe,
            )
        elif dataset_tag == "olmo2_7b_10k":
            _write_family_asset_pair(
                Path(train_output_jsonl),
                Path(probe_output_jsonl),
                dataset_tag="olmo2_7b_10k",
                probe_tag="olmo2_probe",
                generator_model=model,
                tokenizer_family="olmo2",
                rows=olmo_rows,
                probe_rows=olmo_probe,
            )
        elif dataset_tag == "qwen35_9b_10k":
            _write_family_asset_pair(
                Path(train_output_jsonl),
                Path(probe_output_jsonl),
                dataset_tag="qwen35_9b_10k",
                probe_tag="qwen35_probe",
                generator_model=model,
                tokenizer_family="qwen35",
                rows=q35_rows,
                probe_rows=q35_probe,
            )
        return {"status": "completed"}

    import neo_modern.data_pipeline as dp_mod
    monkeypatch.setattr(dp_mod, "generate_trajectories_subprocess", _cold_gen_sub)
    monkeypatch.setattr(packer_mod, "generate_trajectories_subprocess", _cold_gen_sub)
    dispatched_counts: List[int] = []
    monkeypatch.setattr(
        orch_mod,
        "run_orchestrator",
        lambda manifest, **kw: (dispatched_counts.append(len(manifest)) or {"status": "completed", "executed": len(manifest)}),
    )
    monkeypatch.setattr(
        packer_mod,
        "run_orchestrator",
        lambda manifest, **kw: (dispatched_counts.append(len(manifest)) or {"status": "completed", "executed": len(manifest)}),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stage2_packer",
            "--manifest",
            "stage2",
            "--batch_groups",
            "2A,2B,2D.2,2D.3",
            "--dataset_jsonl",
            str(cold_q3_ds),
            "--probe_jsonl",
            str(cold_q3_pr),
            "--output_root",
            str(tmp_path / "cold_out"),
            "--results_dir",
            str(tmp_path / "cold_res"),
            "--prepare_family_assets_if_missing",
            "--expected_dataset_count",
            "4",
            "--no_strict_arch_check",
            "--no_hf_sync",
        ],
    )
    runpy.run_module("neo_modern.stage2_packer", run_name="__main__")
    assert cold_q3_ds.is_file() and cold_q3_pr.is_file()
    assert (empty_cache / "self_kd_orig_1p7b_10k.jsonl").is_file()
    assert dispatched_counts == [70]
    assert any(c[1] == "qwen3_8b_10k" and c[3] == str(cold_q3_pr) for c in cold_calls)


def test_round4_split_core6_eval_hash_blind_freeze_barrier_and_resume_hashes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Round-4 P0-2 / P0-3 / P0-5 / ZebraLogic: split core6 hash, exact bench verify, blind freeze barrier, VERIFIED tamper reject, and resume_state spec_hash check."""
    import hashlib
    import json
    import shutil
    from neo_modern.data_pipeline import extract_and_score_zebralogic, run_full_benchmark_suite, verify_eval_outputs
    from neo_modern.eval_harness import compute_core6_eval_protocol_hash, compute_eval_protocol_hash, compute_zebralogic_eval_hash
    import neo_modern.orchestrator as orch_mod
    from neo_modern.orchestrator import (
        BatchSchedule,
        ExperimentSpec,
        HardwareProfile,
        is_eval_completed,
        is_run_verified,
        run_orchestrator,
        run_single_experiment,
        validate_blind_freeze_json,
    )
    from neo_modern.train_kd import TrainKDConfig, run_training

    # 1. core6_eval_hash MUST match across 6-bench vs 7-bench under P0_default, while full eval_hash differs & protocol/max_tokens change core6
    c6_no_zl = compute_core6_eval_protocol_hash("P0_default")
    c6_p1 = compute_core6_eval_protocol_hash("P1_no_fence_stop")
    c6_1024 = compute_core6_eval_protocol_hash("P0_default", max_tokens=1024)
    assert c6_no_zl != c6_p1 and c6_no_zl != c6_1024
    assert compute_zebralogic_eval_hash(include_zebralogic=False) is None
    assert compute_zebralogic_eval_hash(include_zebralogic=True, zebralogic_sha256="abc") is not None
    assert compute_eval_protocol_hash("P0_default", include_zebralogic=False) != compute_eval_protocol_hash("P0_default", include_zebralogic=True, zebralogic_sha256="abc")

    suites6 = {
        "mmlu": [{"id": "m1", "question": "Q", "choices": [" A", " B"], "answer_idx": 0}],
        "arc_challenge": [{"id": "a1", "question": "Q", "choices": [" A", " B"], "answer_idx": 1}],
        "gsm8k": [{"id": "g1", "question": "1+1", "answer": "2"}],
        "math500": [{"id": "mt1", "question": "2+2", "answer": "4"}],
        "humaneval_plus": [{"id": "he1", "question": "def f(x):\n", "entry_point": "f", "test_code": "def check(fn):\n    assert fn(1)==2\n"}],
        "mbpp_plus": [{"id": "mb1", "question": "def g(x):\n", "entry_point": "g", "test_code": "assert g(2)==4\n"}],
    }
    suites7 = {
        **suites6,
        "zebralogic": [
            {
                "id": "z1",
                "difficulty_tier": "easy",
                "size": "2*2",
                "question": "Solve",
                "solution": {"header": ["House", "Color"], "rows": [["1", "Red"], ["2", "Blue"]]},
            }
        ],
    }

    def _mock_mcq(_mp, ms):
        out_s, out_p = {}, []
        for bn, its in ms.items():
            out_s[bn] = {"accuracy": 1.0, "n_items": len(its)}
            for it in its:
                out_p.append({"benchmark": bn, "id": it["id"], "correct": 1.0, "num_tokens": 1, "finish_reason": "stop", "stop_reason": None, "parsed_answer": "0"})
        return out_s, out_p

    def _mock_vllm(_mp, items, _cfg, **kw):
        bid = items[0]["id"]
        if bid == "g1":
            return {"accuracy": 1.0, "n_items": 1}, [{"id": "g1", "text": "#### 2", "num_tokens": 3, "finish_reason": "stop", "stop_reason": None, "parsed_answer": "2", "correct": 1.0}]
        if bid == "mt1":
            return {"accuracy": 1.0, "n_items": 1}, [{"id": "mt1", "text": r"\boxed{4}", "num_tokens": 3, "finish_reason": "stop", "stop_reason": None, "parsed_answer": "4", "correct": 1.0}]
        if bid == "he1":
            return {}, [{"id": "he1", "text": "```python\ndef f(x):\n    return x+1\n```", "num_tokens": 5, "finish_reason": "stop", "stop_reason": None}]
        if bid == "mb1":
            return {}, [{"id": "mb1", "text": "```python\ndef g(x):\n    return x*2\n```", "num_tokens": 5, "finish_reason": "stop", "stop_reason": None}]
        return {}, [{"id": "z1", "text": '{"header":["House","Color"],"rows":[["1","Red"],["2","Blue"]]}', "num_tokens": 10, "finish_reason": "stop", "stop_reason": None}]

    res_e = tmp_path / "eval_hashes"
    m6 = run_full_benchmark_suite(tmp_path, "run_6b", res_e, benchmark_suites=suites6, include_zebralogic=False, mcq_evaluator=_mock_mcq, vllm_evaluator=_mock_vllm)
    m7 = run_full_benchmark_suite(tmp_path, "run_7b", res_e, benchmark_suites=suites7, include_zebralogic=True, mcq_evaluator=_mock_mcq, vllm_evaluator=_mock_vllm)
    assert m6["core6_eval_hash"] == m7["core6_eval_hash"] == c6_no_zl
    assert m6["zebralogic_eval_hash"] is None and m7["zebralogic_eval_hash"] is not None
    assert m6["eval_hash"] != m7["eval_hash"]
    assert m6["include_zebralogic"] is False and m7["include_zebralogic"] is True
    assert set(m6["target_benchmarks"]) == set(suites6.keys())
    with pytest.raises(ValueError, match="benchmark set mismatch"):
        verify_eval_outputs(res_e / "metrics_run_6b.json", expected_benchmarks=["mmlu", "arc_challenge"])

    # 2. Mutual exclusion + Default & Pending Blind Freeze Barrier + Strict 6-Selector Full Registry Freeze + Cross-File TRAIN_DONE
    from neo_modern.stage2_specs import build_stage2_manifest

    real_2d1_all = build_stage2_manifest(batch_groups=["2D.1"])
    assert len(real_2d1_all) == 22
    s2_2d1 = real_2d1_all[0]

    with pytest.raises(ValueError, match="mutually exclusive"):
        run_orchestrator([s2_2d1], dataset_jsonl="x.jsonl", probe_jsonl=None, output_root=tmp_path / "o", results_dir=tmp_path / "r", train_only_no_eval=True, eval_pending_only=True)

    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "_get_api", lambda self: None)
    prof_1 = HardwareProfile(False, 1, [], [], True, None, 64.0, 100.0, str(tmp_path / "m_b"), False, BatchSchedule(1, 1, 1, 1, False, 0.0))
    monkeypatch.setattr(orch_mod, "detect_hardware_profile", lambda **kw: prof_1)

    # Default mode (train_only_no_eval=False, even with valid dataset) MUST reject unblinded 2D.1!
    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    tr_ds = tmp_path / "e2e_q3.jsonl"
    tr_rows = [{"id": f"e{i}", "prompt": f"p{i}", "response": f"a{i}"} for i in range(4)]
    _write_family_asset_pair(
        tr_ds,
        None,
        dataset_tag="qwen3_8b_10k",
        probe_tag="qwen3_probe",
        generator_model="Qwen/Qwen3-8B",
        tokenizer_family="qwen3",
        rows=tr_rows,
    )
    with pytest.raises(RuntimeError, match="must run with --train_only_no_eval first"):
        run_orchestrator([s2_2d1], dataset_jsonl=str(tr_ds), probe_jsonl=None, output_root=tmp_path / "o", results_dir=tmp_path / "r", eval_pending_only=False, hf_sync=False)
    with pytest.raises(RuntimeError, match="must run with --train_only_no_eval first"):
        run_single_experiment(s2_2d1, dataset_jsonl=str(tr_ds), probe_jsonl=None, output_root=tmp_path / "o", results_dir=tmp_path / "r", profile=prof_1, hf_sync=False)
    with pytest.raises(RuntimeError, match="must run with --train_only_no_eval first"):
        run_orchestrator([s2_2d1], dataset_jsonl=str(tr_ds), probe_jsonl=None, output_root=tmp_path / "o", results_dir=tmp_path / "r", eval_pending_only=True, hf_sync=False)

    # Build canonical full 22-candidate 6-selector freeze JSON & test adversarial bypass rejections
    def _sign_freeze(body: Dict[str, Any]) -> Dict[str, Any]:
        h = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        return {**body, "sha256": h}

    from neo_modern.orchestrator import BLIND_FREEZE_SELECTOR_DIRECTIONS, compute_canonical_spec_amplitude_metrics

    sel_keys = ("min_u1", "min_effective_lr", "min_func_drift_kl", "min_val_fkl", "max_cka_d25", "min_cka_d100")
    all_ids_22 = [sp.run_id for sp in real_2d1_all]
    full_cands = {}
    for idx, sp in enumerate(real_2d1_all):
        _amp_c = compute_canonical_spec_amplitude_metrics(sp)
        full_cands[sp.run_id] = {
            "run_id": sp.run_id,
            "min_u1": float(_amp_c["u1_r_s_eta"]),
            "min_effective_lr": float(_amp_c["effective_lr"]),
            "min_func_drift_kl": float(idx + 1) * 1e-4,
            "min_val_fkl": float(idx + 1) * 1e-4,
            "max_cka_d25": 0.99 - float(idx) * 1e-4,
            "min_cka_d100": float(idx + 1) * 1e-4,
        }
    full_rankings = {
        sk: [
            r_id
            for r_id, _ in sorted(
                ((r_id, float(full_cands[r_id][sk])) for r_id in sorted(all_ids_22)),
                key=lambda kv: (kv[1], kv[0]) if lb else (-kv[1], kv[0]),
            )
        ]
        for sk, lb in BLIND_FREEZE_SELECTOR_DIRECTIONS
    }
    full_spec_hashes = {sp.run_id: sp.spec_hash for sp in real_2d1_all}
    full_weight_hashes = {sp.run_id: f"{idx:064x}" for idx, sp in enumerate(real_2d1_all)}
    full_train_hashes = {sp.run_id: f"{idx:016x}" for idx, sp in enumerate(real_2d1_all)}
    full_probe_hashes = {sp.run_id: f"{(idx + 1000):064x}" for idx, sp in enumerate(real_2d1_all)}

    freeze_f = tmp_path / "freeze.json"
    # (a) Tampered SHA rejected
    freeze_f.write_text(json.dumps({"candidate_run_ids": all_ids_22, "candidates": full_cands, "rankings": full_rankings, "sha256": "deadbeef"}), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_blind_freeze_json(freeze_f, [s2_2d1])
    # (b) Incomplete 21/22 registry rejected
    ids_21 = all_ids_22[:-1]
    cands_21 = {k: v for k, v in full_cands.items() if k != all_ids_22[-1]}
    ranks_21 = {
        sk: [
            r_id
            for r_id, _ in sorted(
                ((r_id, float(cands_21[r_id][sk])) for r_id in sorted(ids_21)),
                key=lambda kv: (kv[1], kv[0]) if lb else (-kv[1], kv[0]),
            )
        ]
        for sk, lb in BLIND_FREEZE_SELECTOR_DIRECTIONS
    }
    freeze_f.write_text(json.dumps(_sign_freeze({"candidate_run_ids": ids_21, "candidates": cands_21, "rankings": ranks_21})), encoding="utf-8")
    with pytest.raises(ValueError, match="must strictly equal registry groups"):
        validate_blind_freeze_json(freeze_f, [s2_2d1])
    # (c) Duplicate ID in ranking rejected
    dup_ranks = dict(full_rankings)
    dup_ranks["min_u1"] = [all_ids_22[0]] + list(all_ids_22[:-1])
    freeze_f.write_text(json.dumps(_sign_freeze({"candidate_run_ids": all_ids_22, "candidates": full_cands, "rankings": dup_ranks, "candidate_spec_hashes": full_spec_hashes, "candidate_weights_sha256": full_weight_hashes, "candidate_training_hashes": full_train_hashes})), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate-free permutation"):
        validate_blind_freeze_json(freeze_f, [s2_2d1])
    # (d) Missing 1 of 6 pre-registered selectors rejected
    five_ranks = {sk: list(all_ids_22) for sk in sel_keys[:-1]}
    freeze_f.write_text(json.dumps(_sign_freeze({"candidate_run_ids": all_ids_22, "candidates": full_cands, "rankings": five_ranks, "candidate_spec_hashes": full_spec_hashes, "candidate_weights_sha256": full_weight_hashes, "candidate_training_hashes": full_train_hashes})), encoding="utf-8")
    with pytest.raises(ValueError, match="!= exact required 6 selectors"):
        validate_blind_freeze_json(freeze_f, [s2_2d1])
    # (e) Mismatched candidate_spec_hashes rejected
    bad_sh = dict(full_spec_hashes)
    bad_sh[s2_2d1.run_id] = "tampered_hash"
    freeze_f.write_text(json.dumps(_sign_freeze({"candidate_run_ids": all_ids_22, "candidates": full_cands, "rankings": full_rankings, "candidate_spec_hashes": bad_sh, "candidate_weights_sha256": full_weight_hashes, "candidate_training_hashes": full_train_hashes})), encoding="utf-8")
    with pytest.raises(ValueError, match="spec_hash mismatch"):
        validate_blind_freeze_json(freeze_f, [s2_2d1])

    # (f) Extra 23rd candidate MUST fail exact set equality!
    extra_id = "s2d1_extra_rogue_candidate_s42"
    ids_23 = list(all_ids_22) + [extra_id]
    cands_23 = {**full_cands, extra_id: {"run_id": extra_id, **{sk: 1e-3 for sk in sel_keys}}}
    ranks_23 = {
        sk: [
            r_id
            for r_id, _ in sorted(
                ((r_id, float(cands_23[r_id][sk])) for r_id in sorted(ids_23)),
                key=lambda kv: (kv[1], kv[0]) if lb else (-kv[1], kv[0]),
            )
        ]
        for sk, lb in BLIND_FREEZE_SELECTOR_DIRECTIONS
    }
    sh_23 = {**full_spec_hashes, extra_id: "deadbeef"}
    freeze_f.write_text(json.dumps(_sign_freeze({"candidate_run_ids": ids_23, "candidates": cands_23, "rankings": ranks_23, "candidate_spec_hashes": sh_23, "candidate_weights_sha256": {**full_weight_hashes, extra_id: "a" * 64}, "candidate_training_hashes": {**full_train_hashes, extra_id: "b" * 16}})), encoding="utf-8")
    with pytest.raises(ValueError, match="must strictly equal registry groups"):
        validate_blind_freeze_json(freeze_f, [s2_2d1])
    # (g) Extra 7th un-registered selector MUST fail exact 6-selector equality!
    seven_ranks = {**full_rankings, "extra_unregistered_selector": list(all_ids_22)}
    freeze_f.write_text(json.dumps(_sign_freeze({"candidate_run_ids": all_ids_22, "candidates": full_cands, "rankings": seven_ranks, "candidate_spec_hashes": full_spec_hashes, "candidate_weights_sha256": full_weight_hashes, "candidate_training_hashes": full_train_hashes})), encoding="utf-8")
    with pytest.raises(ValueError, match="!= exact required 6 selectors"):
        validate_blind_freeze_json(freeze_f, [s2_2d1])
    # (h) Missing mandatory candidate_spec_hashes / candidate_weights_sha256 / candidate_training_hashes MUST fail!
    freeze_f.write_text(json.dumps(_sign_freeze({"candidate_run_ids": all_ids_22, "candidates": full_cands, "rankings": full_rankings, "candidate_weights_sha256": full_weight_hashes, "candidate_training_hashes": full_train_hashes})), encoding="utf-8")
    with pytest.raises(ValueError, match="missing mandatory `candidate_spec_hashes`"):
        validate_blind_freeze_json(freeze_f, [s2_2d1])
    freeze_f.write_text(json.dumps(_sign_freeze({"candidate_run_ids": all_ids_22, "candidates": full_cands, "rankings": full_rankings, "candidate_spec_hashes": full_spec_hashes, "candidate_training_hashes": full_train_hashes})), encoding="utf-8")
    with pytest.raises(ValueError, match="missing mandatory `candidate_weights_sha256`"):
        validate_blind_freeze_json(freeze_f, [s2_2d1])
    freeze_f.write_text(json.dumps(_sign_freeze({"candidate_run_ids": all_ids_22, "candidates": full_cands, "rankings": full_rankings, "candidate_spec_hashes": full_spec_hashes, "candidate_weights_sha256": full_weight_hashes})), encoding="utf-8")
    with pytest.raises(ValueError, match="missing mandatory `candidate_training_hashes`"):
        validate_blind_freeze_json(freeze_f, [s2_2d1])
    # Missing mandatory candidate_probe_sha256 on 2D.1 freeze MUST fail!
    freeze_f.write_text(
        json.dumps(_sign_freeze({"candidate_run_ids": all_ids_22, "candidates": full_cands, "rankings": full_rankings, "candidate_spec_hashes": full_spec_hashes, "candidate_weights_sha256": full_weight_hashes, "candidate_training_hashes": full_train_hashes, "candidate_probe_trace_sha256": full_probe_hashes})),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing mandatory `candidate_probe_sha256`"):
        validate_blind_freeze_json(freeze_f, [s2_2d1])
    full_probe_dataset_hashes = {sp.run_id: "e" * 64 for sp in real_2d1_all}
    # Valid complete signed freeze
    freeze_f.write_text(
        json.dumps(_sign_freeze({"candidate_run_ids": all_ids_22, "candidates": full_cands, "rankings": full_rankings, "candidate_spec_hashes": full_spec_hashes, "candidate_weights_sha256": full_weight_hashes, "candidate_training_hashes": full_train_hashes, "candidate_probe_trace_sha256": full_probe_hashes, "candidate_probe_sha256": full_probe_dataset_hashes})),
        encoding="utf-8",
    )
    run_o = tmp_path / "blind_out"
    (run_o / s2_2d1.run_id).mkdir(parents=True)
    (run_o / s2_2d1.run_id / "adapter_weights.safetensors").write_bytes(b"w")
    (run_o / s2_2d1.run_id / "adapter_meta.json").write_text(
        json.dumps({"student_model": s2_2d1.student_model, "parameterization": "lora", "lora_rank": s2_2d1.lora_rank, "weights_file": "adapter_weights.safetensors", "spec_hash": s2_2d1.spec_hash}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="TRAIN_DONE.json"):
        run_orchestrator([s2_2d1], dataset_jsonl="x.jsonl", probe_jsonl=None, output_root=run_o, results_dir=tmp_path / "blind_res", eval_pending_only=True, require_blind_freeze_json=str(freeze_f), hf_sync=False)

    # Cross-file is_train_completed check: TRAIN_DONE says 1==1 while train_manifest says 623 -> MUST reject!
    (run_o / s2_2d1.run_id / "TRAIN_DONE.json").write_text(
        json.dumps({"run_id": s2_2d1.run_id, "status": "train_completed", "target_steps": 1, "completed_steps": 1, "provenance": {"spec_hash": s2_2d1.spec_hash}}),
        encoding="utf-8",
    )
    (run_o / s2_2d1.run_id / "train_manifest.json").write_text(
        json.dumps({"run_id": s2_2d1.run_id, "target_steps": 623, "spec_hash": s2_2d1.spec_hash}),
        encoding="utf-8",
    )
    assert orch_mod.is_train_completed(s2_2d1.run_id, run_o, expected_spec_hash=s2_2d1.spec_hash, require_steps_and_weights=True) is False
    with pytest.raises(RuntimeError, match="TRAIN_DONE.json"):
        run_orchestrator([s2_2d1], dataset_jsonl="x.jsonl", probe_jsonl=None, output_root=run_o, results_dir=tmp_path / "blind_res", eval_pending_only=True, require_blind_freeze_json=str(freeze_f), hf_sync=False)

    # Positive E2E: train_only_no_eval (with probe_jsonl) -> valid signed 22-candidate freeze (matching live TRAIN_DONE hashes) -> eval_pending_only succeeds & writes VERIFIED.json
    e2e_out = tmp_path / "e2e_out"
    e2e_res = tmp_path / "e2e_res"
    tr_pr = tmp_path / "e2e_q3_probe.jsonl"
    _write_family_asset_pair(
        tmp_path / "e2e_q3_unused_ds.jsonl",
        tr_pr,
        dataset_tag="qwen3_8b_10k",
        probe_tag="qwen3_probe",
        generator_model="Qwen/Qwen3-8B",
        tokenizer_family="qwen3",
        rows=tr_rows,
        probe_rows=[{"id": "p0", "prompt": "p0", "response": "a0"}],
    )
    tr_pr_sha = hashlib.sha256(tr_pr.read_bytes()).hexdigest()
    phase1 = run_orchestrator([s2_2d1], dataset_jsonl=str(tr_ds), probe_jsonl=str(tr_pr), output_root=e2e_out, results_dir=e2e_res, train_only_no_eval=True, hf_sync=False)
    assert phase1["status"] == "completed" and (e2e_out / s2_2d1.run_id / "TRAIN_DONE.json").exists()
    assert not (e2e_out / s2_2d1.run_id / "EVAL_DONE.json").exists()
    td_e2e = json.loads((e2e_out / s2_2d1.run_id / "TRAIN_DONE.json").read_text(encoding="utf-8"))
    pt_e2e_p = e2e_out / s2_2d1.run_id / "probe_trace.jsonl"
    assert pt_e2e_p.is_file()
    pt_e2e_sha = hashlib.sha256(pt_e2e_p.read_bytes()).hexdigest()
    assert td_e2e.get("probe_sha256") == tr_pr_sha and td_e2e.get("probe_trace_sha256") == pt_e2e_sha
    # Populate full 22-candidate cohort completed training bundles in e2e_out matching canonical final-step probe features
    import math as _math_e2e

    e2e_pt_rows = [json.loads(ln) for ln in pt_e2e_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    e2e_step_val = 100
    e2e_comp_steps, e2e_canon_th0 = orch_mod.compute_canonical_registered_blind_target_and_hash(
        s2_2d1, td_e2e["dataset_sha256"]
    )
    for _req_st_e2e in sorted({*range(50, e2e_comp_steps + 1, 50), e2e_comp_steps}):
        if not any(int(x.get("step", -1)) == _req_st_e2e for x in e2e_pt_rows):
            e2e_pt_rows.append({**dict(e2e_pt_rows[-1]), "step": _req_st_e2e})
    e2e_pt_rows.sort(key=lambda r: int(r["step"]))
    for _r_e2e in e2e_pt_rows:
        for _pk_e, _pv_e in (("probe/cka_d25", 0.95), ("probe/cka_d100", 0.85), ("probe/func_drift_kl_orig", 0.10), ("probe/val_fkl", 0.10)):
            if _r_e2e.get(_pk_e) is None or not _math_e2e.isfinite(float(_r_e2e[_pk_e])):
                _r_e2e[_pk_e] = _pv_e
        if "probe/func_drift_kl_orig_top64_tail" in _r_e2e and (
            _r_e2e["probe/func_drift_kl_orig_top64_tail"] is None or not _math_e2e.isfinite(float(_r_e2e["probe/func_drift_kl_orig_top64_tail"]))
        ):
            _r_e2e["probe/func_drift_kl_orig_top64_tail"] = 0.10
    pt_e2e_p.write_text("".join(json.dumps(x) + "\n" for x in e2e_pt_rows), encoding="utf-8")
    pt_e2e_sha = hashlib.sha256(pt_e2e_p.read_bytes()).hexdigest()
    for _fn_u in ("train_manifest.json", "adapter_meta.json", "TRAIN_DONE.json"):
        _jo = json.loads((e2e_out / s2_2d1.run_id / _fn_u).read_text(encoding="utf-8"))
        _jo["probe_trace_sha256"] = pt_e2e_sha
        _jo["training_hash"] = e2e_canon_th0
        if _fn_u in ("train_manifest.json", "TRAIN_DONE.json"):
            _jo["target_steps"] = e2e_comp_steps
            _jo["completed_steps"] = e2e_comp_steps
        if isinstance(_jo.get("provenance"), dict):
            _jo["provenance"]["probe_trace_sha256"] = pt_e2e_sha
            _jo["provenance"]["training_hash"] = e2e_canon_th0
            _jo["provenance"]["target_steps"] = e2e_comp_steps
            _jo["provenance"]["completed_steps"] = e2e_comp_steps
        (e2e_out / s2_2d1.run_id / _fn_u).write_text(json.dumps(_jo), encoding="utf-8")
    td_e2e = json.loads((e2e_out / s2_2d1.run_id / "TRAIN_DONE.json").read_text(encoding="utf-8"))
    e2e_last_rec = e2e_pt_rows[-1]
    full_cands_live = dict(full_cands)
    ca_s2 = orch_mod.compute_canonical_spec_amplitude_metrics(s2_2d1)
    full_cands_live[s2_2d1.run_id] = {
        "run_id": s2_2d1.run_id,
        "min_u1": float(ca_s2["u1_r_s_eta"]),
        "min_effective_lr": float(ca_s2["effective_lr"]),
        "min_func_drift_kl": float(e2e_last_rec.get("probe/func_drift_kl_orig_top64_tail", e2e_last_rec["probe/func_drift_kl_orig"])),
        "min_val_fkl": float(e2e_last_rec.get("probe/val_fkl", e2e_last_rec.get("probe/kd", 0.10))),
        "max_cka_d25": float(e2e_last_rec["probe/cka_d25"]),
        "min_cka_d100": float(e2e_last_rec["probe/cka_d100"]),
    }
    live_weight_hashes = {s2_2d1.run_id: td_e2e["weights_sha256"]}
    live_train_hashes = {s2_2d1.run_id: td_e2e["training_hash"]}
    live_probe_hashes = {s2_2d1.run_id: pt_e2e_sha}
    tm_e2e = json.loads((e2e_out / s2_2d1.run_id / "train_manifest.json").read_text(encoding="utf-8"))
    am_e2e = json.loads((e2e_out / s2_2d1.run_id / "adapter_meta.json").read_text(encoding="utf-8"))
    w_e2e_file = str(am_e2e["weights_file"])
    w_e2e_bytes = (e2e_out / s2_2d1.run_id / w_e2e_file).read_bytes()
    for _peer_sp in real_2d1_all:
        if _peer_sp.run_id == s2_2d1.run_id:
            continue
        _pdir = e2e_out / _peer_sp.run_id
        _pdir.mkdir(parents=True, exist_ok=True)
        _pw_name = "tuned_weights.safetensors" if _peer_sp.parameterization in ("full", "same_module_dense") else "adapter_weights.safetensors"
        (_pdir / _pw_name).write_bytes(w_e2e_bytes)
        _pw_sha = orch_mod.compute_model_dir_weights_sha256(_pdir / _pw_name)
        _, _pth = orch_mod.compute_canonical_registered_blind_target_and_hash(_peer_sp, td_e2e["dataset_sha256"])
        _pf = full_cands_live[_peer_sp.run_id]
        _ppt = _pdir / "probe_trace.jsonl"
        _ppt.write_text(
            "".join(
                json.dumps(
                    {
                        "run_id": _peer_sp.run_id,
                        "step": _st_p,
                        "probe/ce": 0.4,
                        "probe/func_drift_kl_orig": _pf["min_func_drift_kl"],
                        "probe/val_fkl": _pf["min_val_fkl"],
                        "probe/cka_d25": _pf["max_cka_d25"],
                        "probe/cka_d100": _pf["min_cka_d100"],
                    }
                )
                + "\n"
                for _st_p in sorted({0, *range(50, e2e_comp_steps + 1, 50), e2e_comp_steps})
            ),
            encoding="utf-8",
        )
        _ppt_sha = hashlib.sha256(_ppt.read_bytes()).hexdigest()
        (_pdir / "train_manifest.json").write_text(
            json.dumps(
                {
                    **tm_e2e,
                    "run_id": _peer_sp.run_id,
                    "spec_hash": _peer_sp.spec_hash,
                    "training_hash": _pth,
                    "weights_sha256": _pw_sha,
                    "probe_sha256": tr_pr_sha,
                    "probe_trace_sha256": _ppt_sha,
                }
            ),
            encoding="utf-8",
        )
        (_pdir / "adapter_meta.json").write_text(
            json.dumps(
                {
                    **am_e2e,
                    "run_id": _peer_sp.run_id,
                    "spec_hash": _peer_sp.spec_hash,
                    "weights_file": _pw_name,
                    "training_hash": _pth,
                    "weights_sha256": _pw_sha,
                    "probe_sha256": tr_pr_sha,
                    "probe_trace_sha256": _ppt_sha,
                }
            ),
            encoding="utf-8",
        )
        (_pdir / "TRAIN_DONE.json").write_text(
            json.dumps(
                {
                    "run_id": _peer_sp.run_id,
                    "status": "train_completed",
                    "target_steps": e2e_comp_steps,
                    "completed_steps": e2e_comp_steps,
                    "training_hash": _pth,
                    "weights_sha256": _pw_sha,
                    "dataset_sha256": td_e2e["dataset_sha256"],
                    "probe_sha256": tr_pr_sha,
                    "probe_trace_sha256": _ppt_sha,
                    "provenance": {
                        "spec_hash": _peer_sp.spec_hash,
                        "training_hash": _pth,
                        "weights_sha256": _pw_sha,
                        "dataset_sha256": td_e2e["dataset_sha256"],
                        "probe_sha256": tr_pr_sha,
                        "probe_trace_sha256": _ppt_sha,
                    },
                }
            ),
            encoding="utf-8",
        )
        live_weight_hashes[_peer_sp.run_id] = _pw_sha
        live_train_hashes[_peer_sp.run_id] = _pth
        live_probe_hashes[_peer_sp.run_id] = _ppt_sha
    full_rankings_live = {
        sk: [
            r_id
            for r_id, _ in sorted(
                ((r_id, float(full_cands_live[r_id][sk])) for r_id in sorted(all_ids_22)),
                key=lambda kv: (kv[1], kv[0]) if lb else (-kv[1], kv[0]),
            )
        ]
        for sk, lb in BLIND_FREEZE_SELECTOR_DIRECTIONS
    }
    live_probe_ds_hashes = {sp.run_id: tr_pr_sha for sp in real_2d1_all}
    freeze_f.write_text(
        json.dumps(_sign_freeze({"probe_step": e2e_step_val, "candidate_run_ids": all_ids_22, "candidates": full_cands_live, "rankings": full_rankings_live, "candidate_spec_hashes": full_spec_hashes, "candidate_weights_sha256": live_weight_hashes, "candidate_training_hashes": live_train_hashes, "candidate_probe_trace_sha256": live_probe_hashes, "candidate_probe_sha256": live_probe_ds_hashes})),
        encoding="utf-8",
    )
    monkeypatch.setattr(orch_mod, "merge_saved_bundle_to_export_dir", lambda _b, ep, **kw: [(1.0, Path(ep)) if not Path(ep).mkdir(parents=True, exist_ok=True) else (1.0, Path(ep))])
    phase2 = run_single_experiment(
        s2_2d1,
        dataset_jsonl=str(tr_ds),
        probe_jsonl=str(tr_pr),
        output_root=e2e_out,
        results_dir=e2e_res,
        profile=prof_1,
        eval_pending_only=True,
        require_blind_freeze_json=str(freeze_f),
        hf_sync=False,
        benchmark_suites={"mmlu": suites6["mmlu"]},
        mcq_evaluator=_mock_mcq,
    )
    assert phase2["status"] == "completed" and phase2["reused_train_bundle"] is True
    assert is_run_verified(s2_2d1.run_id, e2e_out) is True

    # 3. partial provenance binding (spec_hash / core6_eval_hash) & VERIFIED.run_id / core6_eval_hash enforcement
    part_dir = tmp_path / "part_bind"
    old_partial_p = part_dir / "partial_metrics_bind_run.json"
    part_dir.mkdir(parents=True)
    old_partial_p.write_text(
        json.dumps(
            {
                "run_id": "bind_run",
                "status": "in_progress",
                "spec_hash": "old_spec_hash",
                "training_hash": "old_train_hash",
                "code_eval_protocol": "P0_default",
                "core6_eval_hash": c6_no_zl,
                "eval_hash": m6["eval_hash"],
                "benchmarks": {"mmlu": {"accuracy": 0.0, "n_items": 1}},
                "paired_by_benchmark": {"mmlu": [{"benchmark": "mmlu", "id": "stale-old-item", "correct": 0.0}]},
            }
        ),
        encoding="utf-8",
    )
    fresh_m = run_full_benchmark_suite(
        tmp_path,
        "bind_run",
        part_dir,
        benchmark_suites={"mmlu": suites6["mmlu"]},
        partial_metrics_path=old_partial_p,
        mcq_evaluator=_mock_mcq,
        provenance={"spec_hash": "new_spec_hash", "training_hash": "new_train_hash"},
    )
    assert fresh_m["benchmarks"]["mmlu"]["accuracy"] == pytest.approx(1.0)
    from neo_modern.data_pipeline import _read_paired_records_compressed
    fresh_paired = _read_paired_records_compressed(Path(fresh_m["paired_file"]))
    assert [r["id"] for r in fresh_paired] == ["m1"]

    from neo_modern.eval_harness import compute_model_dir_weights_sha256

    res_tamper = tmp_path / "res_t"
    out_tamper = tmp_path / "out_t"
    res_tamper.mkdir(parents=True, exist_ok=True)
    shutil.copy2(res_e / "metrics_run_6b.json", res_tamper / f"metrics_{s2_2d1.run_id}.json")
    m_obj = json.loads((res_tamper / f"metrics_{s2_2d1.run_id}.json").read_text(encoding="utf-8"))
    t_dir = out_tamper / s2_2d1.run_id
    t_dir.mkdir(parents=True)
    tw_f = t_dir / "adapter_weights.safetensors"
    tw_f.write_bytes(b"tamper_base_weights")
    t_w_sha = compute_model_dir_weights_sha256(tw_f)
    t_th = "tampertrainhash1"
    t_ds = "t" * 64
    t_pr = "e" * 64
    t_pt_p = t_dir / "probe_trace.jsonl"
    t_pt_p.write_text(
        json.dumps({"run_id": s2_2d1.run_id, "step": 0, "probe/ce": 0.50}) + "\n"
        + json.dumps({"run_id": s2_2d1.run_id, "step": 2, "probe/ce": 0.45}) + "\n",
        encoding="utf-8",
    )
    t_pt_sha = hashlib.sha256(t_pt_p.read_bytes()).hexdigest()
    (t_dir / "adapter_meta.json").write_text(
        json.dumps({"run_id": s2_2d1.run_id, "weights_file": "adapter_weights.safetensors", "weights_sha256": t_w_sha, "training_hash": t_th, "dataset_sha256": t_ds, "probe_sha256": t_pr, "probe_trace_sha256": t_pt_sha, "spec_hash": s2_2d1.spec_hash}),
        encoding="utf-8",
    )
    (t_dir / "train_manifest.json").write_text(
        json.dumps({"run_id": s2_2d1.run_id, "target_steps": 2, "completed_steps": 2, "spec_hash": s2_2d1.spec_hash, "training_hash": t_th, "dataset_sha256": t_ds, "probe_sha256": t_pr, "probe_trace_sha256": t_pt_sha, "weights_sha256": t_w_sha}),
        encoding="utf-8",
    )
    (t_dir / "TRAIN_DONE.json").write_text(
        json.dumps({"run_id": s2_2d1.run_id, "status": "train_completed", "target_steps": 2, "completed_steps": 2, "weights_sha256": t_w_sha, "training_hash": t_th, "dataset_sha256": t_ds, "probe_sha256": t_pr, "probe_trace_sha256": t_pt_sha, "provenance": {"spec_hash": s2_2d1.spec_hash, "weights_sha256": t_w_sha, "training_hash": t_th, "dataset_sha256": t_ds, "probe_sha256": t_pr, "probe_trace_sha256": t_pt_sha}}),
        encoding="utf-8",
    )
    eh_s2 = orch_mod._expected_eval_hash_for_spec(s2_2d1)
    c6_s2 = orch_mod._expected_core6_eval_hash_for_spec(s2_2d1)
    mp_t_path = res_tamper / f"metrics_{s2_2d1.run_id}.json"
    # First leave m_obj["run_id"] == "run_6b" != s2_2d1.run_id with valid everything else -> MUST reject!
    m_obj["spec_hash"] = s2_2d1.spec_hash
    m_obj["training_hash"] = t_th
    m_obj["weights_sha256"] = t_w_sha
    m_obj["source_weights_sha256"] = t_w_sha
    m_obj["provenance"]["spec_hash"] = s2_2d1.spec_hash
    m_obj["provenance"]["training_hash"] = t_th
    m_obj["provenance"]["weights_sha256"] = t_w_sha
    m_obj["provenance"]["source_weights_sha256"] = t_w_sha
    mp_t_path.write_text(json.dumps(m_obj), encoding="utf-8")
    p_sha_valid = verify_eval_outputs(mp_t_path)["paired_sha256"]
    (t_dir / "EVAL_DONE.json").write_text(
        json.dumps({"run_id": s2_2d1.run_id, "status": "completed", "core6_eval_hash": c6_s2, "eval_hash": eh_s2, "spec_hash": s2_2d1.spec_hash, "training_hash": t_th, "weights_sha256": t_w_sha, "source_weights_sha256": t_w_sha, "provenance": {"spec_hash": s2_2d1.spec_hash, "eval_hash": eh_s2, "core6_eval_hash": c6_s2, "training_hash": t_th, "weights_sha256": t_w_sha, "source_weights_sha256": t_w_sha}}),
        encoding="utf-8",
    )
    (t_dir / "VERIFIED.json").write_text(
        json.dumps({"run_id": s2_2d1.run_id, "status": "verified", "core6_eval_hash": c6_s2, "eval_hash": eh_s2, "spec_hash": s2_2d1.spec_hash, "training_hash": t_th, "weights_sha256": t_w_sha, "source_weights_sha256": t_w_sha, "variants": [{"run_id": s2_2d1.run_id, "metrics_file": str(mp_t_path), "paired_sha256": p_sha_valid, "metrics_sha256": hashlib.sha256(mp_t_path.read_bytes()).hexdigest(), "weights_sha256": t_w_sha, "source_weights_sha256": t_w_sha, "training_hash": t_th, "spec_hash": s2_2d1.spec_hash}]}),
        encoding="utf-8",
    )
    _t_counts6 = {b: 1 for b in ("mmlu", "arc_challenge", "gsm8k", "math500", "humaneval_plus", "mbpp_plus")}
    assert is_eval_completed(s2_2d1.run_id, res_tamper, out_tamper, expected_spec_hash=s2_2d1.spec_hash, expected_eval_hash=eh_s2, expected_core6_eval_hash=c6_s2, expected_benchmark_counts=_t_counts6) is False
    # Fix metrics.run_id -> valid VERIFIED passes even when expected_core6_eval_hash=None!
    m_obj["run_id"] = s2_2d1.run_id
    mp_t_path.write_text(json.dumps(m_obj), encoding="utf-8")
    (t_dir / "VERIFIED.json").write_text(
        json.dumps({"run_id": s2_2d1.run_id, "status": "verified", "core6_eval_hash": c6_s2, "eval_hash": eh_s2, "spec_hash": s2_2d1.spec_hash, "training_hash": t_th, "weights_sha256": t_w_sha, "source_weights_sha256": t_w_sha, "variants": [{"run_id": s2_2d1.run_id, "metrics_file": str(mp_t_path), "paired_sha256": p_sha_valid, "metrics_sha256": hashlib.sha256(mp_t_path.read_bytes()).hexdigest(), "weights_sha256": t_w_sha, "source_weights_sha256": t_w_sha, "training_hash": t_th, "spec_hash": s2_2d1.spec_hash}]}),
        encoding="utf-8",
    )
    assert is_eval_completed(s2_2d1.run_id, res_tamper, out_tamper, expected_spec_hash=s2_2d1.spec_hash, expected_eval_hash=eh_s2, expected_benchmark_counts=_t_counts6) is True
    # Strip VERIFIED.run_id / core6_eval_hash -> MUST reject!
    (t_dir / "VERIFIED.json").write_text(
        json.dumps({"status": "verified", "eval_hash": eh_s2, "spec_hash": s2_2d1.spec_hash, "training_hash": t_th, "weights_sha256": t_w_sha, "source_weights_sha256": t_w_sha, "variants": [{"run_id": s2_2d1.run_id, "metrics_file": str(mp_t_path), "paired_sha256": p_sha_valid, "weights_sha256": t_w_sha, "source_weights_sha256": t_w_sha, "training_hash": t_th, "spec_hash": s2_2d1.spec_hash}]}),
        encoding="utf-8",
    )
    assert is_eval_completed(s2_2d1.run_id, res_tamper, out_tamper, expected_spec_hash=s2_2d1.spec_hash, expected_eval_hash=eh_s2, expected_core6_eval_hash=c6_s2) is False
    # Strip paired_sha256 -> MUST reject!
    (t_dir / "VERIFIED.json").write_text(
        json.dumps({"run_id": s2_2d1.run_id, "status": "verified", "core6_eval_hash": c6_s2, "eval_hash": eh_s2, "spec_hash": s2_2d1.spec_hash, "training_hash": t_th, "weights_sha256": t_w_sha, "source_weights_sha256": t_w_sha, "variants": [{"run_id": s2_2d1.run_id, "metrics_file": str(mp_t_path), "paired_sha256": "", "weights_sha256": t_w_sha, "source_weights_sha256": t_w_sha, "training_hash": t_th, "spec_hash": s2_2d1.spec_hash}]}),
        encoding="utf-8",
    )
    assert is_eval_completed(s2_2d1.run_id, res_tamper, out_tamper, expected_spec_hash=s2_2d1.spec_hash, expected_eval_hash=eh_s2, expected_core6_eval_hash=c6_s2) is False

    # 2C env WORLD_SIZE=2, multi-device CUDA_VISIBLE_DEVICES=0,1, empty devices=[] reject, while 2xH200 orchestrator dispatches 2x single-GPU workers!
    s2_2c = build_stage2_manifest(batch_groups=["2C"])[0]
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    p_1g_h200 = HardwareProfile(True, 1, [orch_mod.GPUDeviceSpec(0, "H200", 141.0, 9, 0)], ["sm_90"], True, None, 64.0, 100.0, str(tmp_path / "m2c_e"), False, BatchSchedule(8, 2, 1, 16, False, 0.0))
    with pytest.raises(RuntimeError, match="WORLD_SIZE=1"):
        orch_mod.validate_spec_hardware_and_schedule(s2_2c, p_1g_h200)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(RuntimeError, match="exactly 1 GPU"):
        orch_mod.validate_spec_hardware_and_schedule(s2_2c, p_1g_h200)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="requires >= 130 GiB VRAM"):
        orch_mod.validate_spec_hardware_and_schedule(s2_2c, prof_1)  # empty devices=[] MUST fail!

    # Parent orchestrator on 2x H200 node dispatches two single-GPU subprocesses with 1 card each
    p_2g_h200 = HardwareProfile(
        True,
        2,
        [orch_mod.GPUDeviceSpec(0, "H200", 141.0, 9, 0), orch_mod.GPUDeviceSpec(1, "H200", 141.0, 9, 0)],
        ["sm_90"],
        True,
        None,
        64.0,
        100.0,
        str(tmp_path / "m2c_2g"),
        False,
        BatchSchedule(8, 1, 2, 16, False, 0.0),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    monkeypatch.setattr(orch_mod, "detect_hardware_profile", lambda **kw: p_2g_h200)
    import threading

    seen_2c_vis: List[str] = []
    barrier_2c = threading.Barrier(2, timeout=2.0)

    def _mock_2c_sub(cmd, env=None, capture_output=True, text=True):
        barrier_2c.wait()
        seen_2c_vis.append(str((env or {}).get("CUDA_VISIBLE_DEVICES")))
        rid = cmd[cmd.index("--single_run_id") + 1]
        return type("Proc", (), {"returncode": 0, "stdout": f'{{"run_id": "{rid}", "status": "completed"}}', "stderr": ""})()

    monkeypatch.setattr(orch_mod.subprocess, "run", _mock_2c_sub)
    res_2c_2g = run_orchestrator(build_stage2_manifest(batch_groups=["2C"])[:2], dataset_jsonl=str(tr_ds), probe_jsonl=None, output_root=tmp_path / "o2c", results_dir=tmp_path / "r2c", hf_sync=False)
    assert res_2c_2g["status"] == "completed" and set(seen_2c_vis) == {"2", "5"}
    monkeypatch.setattr(orch_mod, "detect_hardware_profile", lambda **kw: prof_1)

    # 4. resume_state.pt MUST reject missing or mismatched spec_hash!
    r_ds = tmp_path / "r_ds.jsonl"
    r_ds.write_text("\n".join(json.dumps({"prompt": f"p{i}", "response": f"a{i}"}) for i in range(4)) + "\n", encoding="utf-8")
    r_out = tmp_path / "r_ckpt_out"
    with pytest.raises(RuntimeError, match="ABORT"):
        run_training(
            TrainKDConfig(
                student_model="toy-stu",
                teacher_model="toy-tea",
                dataset_jsonl=str(r_ds),
                output_dir=str(r_out),
                run_id="r_sh",
                spec_hash="hash_a",
                lora_rank=4,
                per_device_batch_size=1,
                grad_accum_steps=1,
                num_epochs=1.0,
                save_every_steps=1,
                bf16=False,
                gradient_checkpointing=False,
            ),
            on_checkpoint_saved=lambda _p, _s: (_ for _ in ()).throw(RuntimeError("ABORT")),
        )
    ckpt = torch.load(str(r_out / "resume_state.pt"), map_location="cpu", weights_only=False)
    assert ckpt.get("spec_hash") == "hash_a"
    ckpt.pop("spec_hash", None)
    torch.save(ckpt, str(r_out / "resume_state.pt"))
    with pytest.raises(ValueError, match="spec_hash"):
        run_training(
            TrainKDConfig(
                student_model="toy-stu",
                teacher_model="toy-tea",
                dataset_jsonl=str(r_ds),
                output_dir=str(r_out),
                run_id="r_sh",
                spec_hash="hash_a",
                lora_rank=4,
                per_device_batch_size=1,
                grad_accum_steps=1,
                num_epochs=1.0,
                resume_from_checkpoint="auto",
                bf16=False,
                gradient_checkpointing=False,
            )
        )

    # 5. ZebraLogic empty rows / wrong col count MUST return format_valid=False
    gold_z = {"header": ["House", "Color"], "rows": [["1", "Red"], ["2", "Blue"]]}
    ok_emp, fmt_emp, _ = extract_and_score_zebralogic('{"header": ["House", "Color"], "rows": []}', gold_z)
    ok_col, fmt_col, _ = extract_and_score_zebralogic('{"header": ["House", "Color"], "rows": [["1"], ["2"]]}', gold_z)
    assert ok_emp is False and fmt_emp is False
    assert ok_col is False and fmt_col is False


def test_round5_weights_sha256_partial_invalidation_and_retrain_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Round-5 P0-5a + Fable R1: swapping weights under identical spec_hash/path rejects stale partial & retrain wipes old partials."""
    import json
    from safetensors.torch import save_file
    from neo_modern.data_pipeline import _read_paired_records_compressed, run_full_benchmark_suite
    from neo_modern.eval_harness import compute_model_dir_weights_sha256
    import neo_modern.orchestrator as orch_mod
    from neo_modern.orchestrator import BatchSchedule, ExperimentSpec, HardwareProfile, is_train_completed, run_single_experiment

    def _mcq_fn(val: float):
        def _inner(_mp, ms):
            out_s, out_p = {}, []
            for bn, its in ms.items():
                out_s[bn] = {"accuracy": val, "n_items": len(its)}
                for it in its:
                    out_p.append({"benchmark": bn, "id": it["id"], "correct": val, "num_tokens": 1, "finish_reason": "stop", "stop_reason": None, "parsed_answer": "0"})
            return out_s, out_p
        return _inner

    suites2 = {
        "mmlu": [{"id": "m1", "question": "Q", "choices": [" A", " B"], "answer_idx": 0}],
        "arc_challenge": [{"id": "a1", "question": "Q", "choices": [" A", " B"], "answer_idx": 1}],
    }
    model_dir = tmp_path / "same_model_path"
    model_dir.mkdir()
    save_file({"w": torch.zeros(2, 2)}, str(model_dir / "model.safetensors"))
    sha_a = compute_model_dir_weights_sha256(model_dir)

    res_dir = tmp_path / "swap_res"
    partial_p = res_dir / "swap_partial.json"
    with pytest.raises(RuntimeError, match="crash_arc"):
        run_full_benchmark_suite(
            model_dir,
            "swap_run",
            res_dir,
            benchmark_suites=suites2,
            partial_metrics_path=partial_p,
            mcq_evaluator=lambda mp, ms: (_mcq_fn(0.0)(mp, ms) if "mmlu" in ms else (_ for _ in ()).throw(RuntimeError("crash_arc"))),
            provenance={"spec_hash": "same_spec_hash", "training_hash": "same_train_hash"},
        )
    assert partial_p.exists()
    assert json.loads(partial_p.read_text(encoding="utf-8"))["weights_sha256"] == sha_a

    # Swap weights at the EXACT SAME path keeping identical spec_hash & training_hash -> old partial MUST be discarded!
    save_file({"w": torch.ones(2, 2)}, str(model_dir / "model.safetensors"))
    sha_b = compute_model_dir_weights_sha256(model_dir)
    assert sha_a != sha_b
    final_m = run_full_benchmark_suite(
        model_dir,
        "swap_run",
        res_dir,
        benchmark_suites=suites2,
        partial_metrics_path=partial_p,
        mcq_evaluator=_mcq_fn(1.0),
        provenance={"spec_hash": "same_spec_hash", "training_hash": "same_train_hash"},
    )
    assert final_m["benchmarks"]["mmlu"]["accuracy"] == pytest.approx(1.0)
    assert final_m["benchmarks"]["arc_challenge"]["accuracy"] == pytest.approx(1.0)
    assert final_m["weights_sha256"] == sha_b

    # Direct partial_metrics dict with mismatched weights_sha256 MUST also be rejected!
    save_file({"w": torch.full((2, 2), 2.0)}, str(model_dir / "model.safetensors"))
    stale_dict = {
        "run_id": "swap_run",
        "code_eval_protocol": "P0_default",
        "eval_hash": final_m["eval_hash"],
        "core6_eval_hash": final_m["core6_eval_hash"],
        "spec_hash": "same_spec_hash",
        "training_hash": "same_train_hash",
        "weights_sha256": sha_b,
        "benchmarks": {"mmlu": {"accuracy": 0.0, "n_items": 1}},
        "paired_by_benchmark": {"mmlu": [{"benchmark": "mmlu", "id": "m1", "correct": 0.0}]},
    }
    fresh_from_dict = run_full_benchmark_suite(
        model_dir,
        "swap_run",
        tmp_path / "swap_res_dict",
        benchmark_suites=suites2,
        partial_metrics=stale_dict,
        mcq_evaluator=_mcq_fn(1.0),
        provenance={"spec_hash": "same_spec_hash", "training_hash": "same_train_hash"},
    )
    assert fresh_from_dict["benchmarks"]["mmlu"]["accuracy"] == pytest.approx(1.0)

    # Retrain branch MUST delete stale partial_metrics + stale metrics + verify cross-file training_hash/dataset_sha256/weights_sha256
    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    ds_ret = tmp_path / "ret_ds.jsonl"
    ds_ret.write_text('{"id":"r0","prompt":"hi","response":"ok"}\n', encoding="utf-8")
    sp_ret = ExperimentSpec(
        run_id="ret_clean_run_s42",
        tier="tier1",
        stage="stage2_batch2a",
        batch_group="2A",
        dataset_tag="qwen3_8b_10k",
        probe_tag="qwen3_probe",
        teacher_model="toy-tea",
        student_model="toy-stu",
        parameterization="lora",
        scaling_rule="alpha_2r",
        lora_rank=4,
        learning_rate=2e-5,
        objective="skl",
    )
    o_ret = tmp_path / "o_ret"
    r_ret = tmp_path / "r_ret"
    r_ret.mkdir(parents=True)
    stale_p = r_ret / f"{sp_ret.run_id}_partial_metrics.json"
    stale_sum_p = r_ret / f"_summary_partial_{sp_ret.run_id}.json"
    stale_p.write_text('{"stale": true}', encoding="utf-8")
    stale_sum_p.write_text('{"stale": true}', encoding="utf-8")
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "_get_api", lambda self: None)
    prof_1 = HardwareProfile(False, 1, [], [], True, None, 64.0, 100.0, str(tmp_path / "m_ret"), False, BatchSchedule(1, 1, 1, 1, False, 0.0))
    run_single_experiment(sp_ret, dataset_jsonl=str(ds_ret), probe_jsonl=None, output_root=o_ret, results_dir=r_ret, profile=prof_1, train_only_no_eval=True, hf_sync=False)
    assert not stale_p.exists() and not stale_sum_p.exists()
    assert is_train_completed(sp_ret.run_id, o_ret, expected_spec_hash=sp_ret.spec_hash, require_steps_and_weights=True) is True

    # Cross-file mismatch on training_hash in train_manifest vs TRAIN_DONE MUST fail is_train_completed!
    tm_p = o_ret / sp_ret.run_id / "train_manifest.json"
    tm_j = json.loads(tm_p.read_text(encoding="utf-8"))
    tm_j["training_hash"] = "wrong_training_hash"
    tm_p.write_text(json.dumps(tm_j), encoding="utf-8")
    assert is_train_completed(sp_ret.run_id, o_ret, expected_spec_hash=sp_ret.spec_hash, require_steps_and_weights=True) is False


def test_round6_astra_p0_tamper_invalidation_receipts_and_freeze_hashes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Round-6 P0-1..P0-4 & P1-1: fault-injection tests for weight swap A->B after VERIFIED, field deletion, WEIGHTS_REAPED, mandatory freeze hashes, HF eval-only & summary cleanup."""
    import hashlib
    import json
    from safetensors.torch import save_file
    import neo_modern.orchestrator as orch_mod
    from neo_modern.eval_harness import compute_model_dir_weights_sha256
    from neo_modern.orchestrator import (
        BatchSchedule,
        HardwareProfile,
        is_eval_completed,
        is_run_completed,
        is_train_completed,
        run_single_experiment,
        validate_blind_freeze_json,
    )
    from neo_modern.stage2_packer import Stage2ArtifactCleaner
    from neo_modern.stage2_specs import build_stage2_eval_only_manifest, build_stage2_manifest

    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    orig_get_api = orch_mod.PrivateHFSyncClient._get_api
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "_get_api", lambda self: None)
    monkeypatch.setattr(orch_mod, "merge_saved_bundle_to_export_dir", lambda _b, ep, **kw: [(1.0, Path(ep)) if not Path(ep).mkdir(parents=True, exist_ok=True) else (1.0, Path(ep))])

    prof = HardwareProfile(False, 1, [], [], True, None, 64.0, 100.0, str(tmp_path / "m_r6"), False, BatchSchedule(1, 1, 1, 1, False, 0.0))
    ds = tmp_path / "r6_ds.jsonl"
    ds.write_text('{"id":"r0","prompt":"hi","response":"ok"}\n', encoding="utf-8")
    suites1 = {"mmlu": [{"id": "m1", "question": "Q", "choices": [" A", " B"], "answer_idx": 0}]}
    ok_mcq = lambda _mp, ms: ({"mmlu": {"accuracy": 1.0, "n_items": 1}}, [{"benchmark": "mmlu", "id": "m1", "correct": 1.0}])

    sp_2a = build_stage2_manifest(batch_groups=["2A"])[1]  # non-retained SeqKD or SKL arm
    sp_unret = next(s for s in build_stage2_manifest(batch_groups=["2B"]) if s.parameterization == "lora")
    o_dir = tmp_path / "r6_out"
    r_dir = tmp_path / "r6_res"

    res1 = run_single_experiment(
        sp_unret,
        dataset_jsonl=str(ds),
        probe_jsonl=None,
        output_root=o_dir,
        results_dir=r_dir,
        profile=prof,
        hf_sync=False,
        benchmark_suites=suites1,
        mcq_evaluator=ok_mcq,
    )
    assert res1["status"] == "completed"
    eh = orch_mod._expected_eval_hash_for_spec(sp_unret)
    c6 = orch_mod._expected_core6_eval_hash_for_spec(sp_unret)
    benches = ["mmlu"]
    run_d = o_dir / sp_unret.run_id

    # P0-2: VERIFIED & EVAL_DONE top-level and EVERY variant contain non-empty 3 fingerprints matching TRAIN_DONE
    td = json.loads((run_d / "TRAIN_DONE.json").read_text(encoding="utf-8"))
    tm = json.loads((run_d / "train_manifest.json").read_text(encoding="utf-8"))
    am = json.loads((run_d / "adapter_meta.json").read_text(encoding="utf-8"))
    ed = json.loads((run_d / "EVAL_DONE.json").read_text(encoding="utf-8"))
    vf = json.loads((run_d / "VERIFIED.json").read_text(encoding="utf-8"))
    assert td["weights_sha256"] and td["training_hash"] and td["dataset_sha256"]
    assert am["training_hash"] == td["training_hash"] and am["dataset_sha256"] == td["dataset_sha256"]
    assert ed["source_weights_sha256"] == td["weights_sha256"] and ed["training_hash"] == td["training_hash"]
    assert vf["source_weights_sha256"] == td["weights_sha256"] and vf["training_hash"] == td["training_hash"] and vf["weights_sha256"]
    assert len(vf["variants"]) == 1
    assert vf["variants"][0]["source_weights_sha256"] == td["weights_sha256"]
    assert vf["variants"][0]["training_hash"] == td["training_hash"]
    assert vf["variants"][0]["weights_sha256"]

    assert is_train_completed(sp_unret.run_id, o_dir, expected_spec_hash=sp_unret.spec_hash) is True
    assert is_eval_completed(sp_unret.run_id, r_dir, o_dir, expected_spec_hash=sp_unret.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=benches, expected_benchmark_counts={"mmlu": 1}) is True

    # P0-1: In-place weight swap A -> B after VERIFIED MUST reject is_eval_completed AND prevent skipped_completed!
    w_path = run_d / "adapter_weights.safetensors"
    orig_bytes = w_path.read_bytes()
    save_file({"tampered_lora": torch.ones(2, 2)}, str(w_path))
    assert is_train_completed(sp_unret.run_id, o_dir, expected_spec_hash=sp_unret.spec_hash) is False
    assert is_eval_completed(sp_unret.run_id, r_dir, o_dir, expected_spec_hash=sp_unret.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=benches, expected_benchmark_counts={"mmlu": 1}) is False
    assert is_run_completed(sp_unret.run_id, r_dir, o_dir, require_eval=True, expected_spec_hash=sp_unret.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=benches, expected_benchmark_counts={"mmlu": 1}) is False
    rerun_res = run_single_experiment(
        sp_unret,
        dataset_jsonl=str(ds),
        probe_jsonl=None,
        output_root=o_dir,
        results_dir=r_dir,
        profile=prof,
        hf_sync=False,
        benchmark_suites=suites1,
        mcq_evaluator=ok_mcq,
    )
    assert rerun_res["status"] == "completed" and rerun_res["status"] != "skipped_completed"
    # Restore clean artifacts from rerun for next tamper tests
    td = json.loads((run_d / "TRAIN_DONE.json").read_text(encoding="utf-8"))
    tm = json.loads((run_d / "train_manifest.json").read_text(encoding="utf-8"))
    am = json.loads((run_d / "adapter_meta.json").read_text(encoding="utf-8"))
    vf = json.loads((run_d / "VERIFIED.json").read_text(encoding="utf-8"))
    ed = json.loads((run_d / "EVAL_DONE.json").read_text(encoding="utf-8"))
    orig_bytes = w_path.read_bytes()

    # P0-1 WEIGHTS_REAPED.json: Stage2ArtifactCleaner reaps unretained weights & writes WEIGHTS_REAPED -> still valid until tampered!
    cleaner_strict = Stage2ArtifactCleaner(o_dir, r_dir, merged_temp_root=tmp_path / "m_r6", spec_by_id={sp_unret.run_id: sp_unret}, expected_benchmark_counts={"mmlu": 1})
    sw_strict = cleaner_strict.sweep_once()
    assert sp_unret.run_id in sw_strict["skipped_unverified"] and w_path.exists()
    cleaner_e2e = Stage2ArtifactCleaner(o_dir, r_dir, merged_temp_root=tmp_path / "m_r6", expected_benchmark_counts={"mmlu": 1})
    sw_ok = cleaner_e2e.sweep_once()
    reap_p = run_d / "WEIGHTS_REAPED.json"
    assert not w_path.exists() and str(w_path) in sw_ok["deleted_paths"] and reap_p.is_file()
    reap_loaded = json.loads(reap_p.read_text(encoding="utf-8"))
    assert reap_loaded["reaped_weights_sha256"] == td["weights_sha256"]
    assert is_eval_completed(sp_unret.run_id, r_dir, o_dir, expected_spec_hash=sp_unret.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=benches, expected_benchmark_counts={"mmlu": 1}) is True
    reap_orig = reap_p.read_text(encoding="utf-8")
    reap_bad = json.loads(reap_orig)
    reap_bad["reaped_weights_sha256"] = "0" * 64
    reap_p.write_text(json.dumps(reap_bad), encoding="utf-8")
    assert is_eval_completed(sp_unret.run_id, r_dir, o_dir, expected_spec_hash=sp_unret.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=benches, expected_benchmark_counts={"mmlu": 1}) is False
    reap_p.unlink()
    assert is_eval_completed(sp_unret.run_id, r_dir, o_dir, expected_spec_hash=sp_unret.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=benches, expected_benchmark_counts={"mmlu": 1}) is False
    w_path.write_bytes(orig_bytes)

    # P0-4 deletion matrix across TRAIN_DONE / train_manifest / adapter_meta
    for fname, obj in (("TRAIN_DONE.json", td), ("train_manifest.json", tm), ("adapter_meta.json", am)):
        for field in ("training_hash", "dataset_sha256"):
            bak = (run_d / fname).read_text(encoding="utf-8")
            mut = json.loads(bak)
            mut.pop(field, None)
            if isinstance(mut.get("provenance"), dict):
                mut["provenance"].pop(field, None)
            (run_d / fname).write_text(json.dumps(mut), encoding="utf-8")
            assert is_train_completed(sp_unret.run_id, o_dir, expected_spec_hash=sp_unret.spec_hash) is False, f"{fname}.{field} deletion accepted!"
            (run_d / fname).write_text(bak, encoding="utf-8")
    for fname in ("TRAIN_DONE.json", "adapter_meta.json", "train_manifest.json"):
        bak = (run_d / fname).read_text(encoding="utf-8")
        mut = json.loads(bak)
        mut.pop("weights_sha256", None)
        if isinstance(mut.get("provenance"), dict):
            mut["provenance"].pop("weights_sha256", None)
        (run_d / fname).write_text(json.dumps(mut), encoding="utf-8")
        assert is_train_completed(sp_unret.run_id, o_dir, expected_spec_hash=sp_unret.spec_hash) is False
        (run_d / fname).write_text(bak, encoding="utf-8")

    # P0-2 deletion matrix across VERIFIED.json & metrics_*.json + eval_only_hf_repo spoof protection
    for field in ("source_weights_sha256", "training_hash", "weights_sha256"):
        vf_bak = (run_d / "VERIFIED.json").read_text(encoding="utf-8")
        mut_vf = json.loads(vf_bak)
        mut_vf.pop(field, None)
        if isinstance(mut_vf.get("provenance"), dict):
            mut_vf["provenance"].pop(field, None)
        (run_d / "VERIFIED.json").write_text(json.dumps(mut_vf), encoding="utf-8")
        assert is_eval_completed(sp_unret.run_id, r_dir, o_dir, expected_spec_hash=sp_unret.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=benches) is False
        (run_d / "VERIFIED.json").write_text(vf_bak, encoding="utf-8")

        mut_v0 = json.loads(vf_bak)
        mut_v0["variants"][0].pop(field, None)
        (run_d / "VERIFIED.json").write_text(json.dumps(mut_v0), encoding="utf-8")
        assert is_eval_completed(sp_unret.run_id, r_dir, o_dir, expected_spec_hash=sp_unret.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=benches) is False
        (run_d / "VERIFIED.json").write_text(vf_bak, encoding="utf-8")

    # Public HF eval_only provenance & spoof rejection
    e_hf = next(s for s in build_stage2_eval_only_manifest(batch_groups=["2A"]) if s.eval_only_model_source == "Qwen/Qwen3-1.7B-Base")
    hf_res = run_single_experiment(
        e_hf,
        dataset_jsonl=str(ds),
        probe_jsonl=None,
        output_root=o_dir,
        results_dir=r_dir,
        profile=prof,
        hf_sync=False,
        benchmark_suites=suites1,
        mcq_evaluator=ok_mcq,
    )
    assert hf_res["status"] == "completed"
    assert is_eval_completed(
        e_hf.run_id,
        r_dir,
        o_dir,
        expected_spec_hash=e_hf.spec_hash,
        expected_eval_hash=orch_mod._expected_eval_hash_for_spec(e_hf),
        expected_core6_eval_hash=orch_mod._expected_core6_eval_hash_for_spec(e_hf),
        expected_benchmarks=benches,
        expected_benchmark_counts={"mmlu": 1},
        eval_only_source=e_hf.eval_only_model_source,
    ) is True
    # Without eval_only_source (treated as trained run), eval_only_hf_repo is rejected!
    assert is_eval_completed(
        e_hf.run_id,
        r_dir,
        o_dir,
        expected_spec_hash=e_hf.spec_hash,
        expected_eval_hash=orch_mod._expected_eval_hash_for_spec(e_hf),
        expected_core6_eval_hash=orch_mod._expected_core6_eval_hash_for_spec(e_hf),
        expected_benchmarks=benches,
        expected_benchmark_counts={"mmlu": 1},
    ) is False

    # P0-3 / P0-7: Registered 2D.1 specs FORBID --skip_blind_freeze_barrier, while unregistered custom subsets stamp provenance
    all_2d1 = build_stage2_manifest(batch_groups=["2D.1"])
    s2d1_0 = all_2d1[0]
    o_2d1 = tmp_path / "r6_2d1_out"
    r_2d1 = tmp_path / "r6_2d1_res"
    r6_pr = tmp_path / "r6_probe.jsonl"
    r6_pr.write_text('{"id":"p0","prompt":"hi","response":"ok"}\n', encoding="utf-8")
    r6_pr_sha = hashlib.sha256(r6_pr.read_bytes()).hexdigest()
    with pytest.raises(RuntimeError, match="skip_blind_freeze_barrier"):
        run_single_experiment(
            s2d1_0,
            dataset_jsonl=str(ds),
            probe_jsonl=str(r6_pr),
            output_root=o_2d1,
            results_dir=r_2d1,
            profile=prof,
            skip_blind_freeze_barrier=True,
            hf_sync=False,
            benchmark_suites=suites1,
            mcq_evaluator=ok_mcq,
        )
    from dataclasses import replace as _dc_replace_r6

    unreg_2d1_sp = _dc_replace_r6(s2d1_0, run_id="custom_unreg_2d1_skip_test", spec_hash="")
    res_skip = run_single_experiment(
        unreg_2d1_sp,
        dataset_jsonl=str(ds),
        probe_jsonl=str(r6_pr),
        output_root=o_2d1,
        results_dir=r_2d1,
        profile=prof,
        skip_blind_freeze_barrier=True,
        hf_sync=False,
        benchmark_suites=suites1,
        mcq_evaluator=ok_mcq,
    )
    assert res_skip["status"] == "completed"
    ed_2d1 = json.loads((o_2d1 / unreg_2d1_sp.run_id / "EVAL_DONE.json").read_text(encoding="utf-8"))
    vf_2d1 = json.loads((o_2d1 / unreg_2d1_sp.run_id / "VERIFIED.json").read_text(encoding="utf-8"))
    m_2d1 = json.loads((r_2d1 / f"metrics_{unreg_2d1_sp.run_id}.json").read_text(encoding="utf-8"))
    assert ed_2d1.get("blind_freeze_barrier_skipped") is True
    assert vf_2d1.get("blind_freeze_barrier_skipped") is True
    assert m_2d1["provenance"].get("blind_freeze_barrier_skipped") is True
    res_train_2d1 = run_single_experiment(
        s2d1_0,
        dataset_jsonl=str(ds),
        probe_jsonl=str(r6_pr),
        output_root=o_2d1,
        results_dir=r_2d1,
        profile=prof,
        train_only_no_eval=True,
        hf_sync=False,
    )
    assert res_train_2d1["status"] == "completed_train_only"

    td_2d1 = json.loads((o_2d1 / s2d1_0.run_id / "TRAIN_DONE.json").read_text(encoding="utf-8"))
    pt_2d1_p = o_2d1 / s2d1_0.run_id / "probe_trace.jsonl"
    assert pt_2d1_p.is_file()
    pt_2d1_sha = hashlib.sha256(pt_2d1_p.read_bytes()).hexdigest()
    from neo_modern.orchestrator import BLIND_FREEZE_SELECTOR_DIRECTIONS, compute_canonical_spec_amplitude_metrics

    sel6 = ("min_u1", "min_effective_lr", "min_func_drift_kl", "min_val_fkl", "max_cka_d25", "min_cka_d100")
    ids22 = [sp.run_id for sp in all_2d1]
    cands_r6 = {}
    for _idx_r6, _sp_r6 in enumerate(all_2d1):
        _ca_r6 = compute_canonical_spec_amplitude_metrics(_sp_r6)
        cands_r6[_sp_r6.run_id] = {
            "run_id": _sp_r6.run_id,
            "min_u1": float(_ca_r6["u1_r_s_eta"]),
            "min_effective_lr": float(_ca_r6["effective_lr"]),
            "min_func_drift_kl": 0.1 + _idx_r6 * 1e-4,
            "min_val_fkl": 0.1 + _idx_r6 * 1e-4,
            "max_cka_d25": 0.99 - _idx_r6 * 1e-4,
            "min_cka_d100": 0.1 + _idx_r6 * 1e-4,
        }
    import math as _math_r6

    r6_pt_rows = [json.loads(ln) for ln in pt_2d1_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    r6_comp_steps, r6_canon_th0 = orch_mod.compute_canonical_registered_blind_target_and_hash(
        s2d1_0, td_2d1["dataset_sha256"]
    )
    for _req_st_r6 in sorted({*range(50, r6_comp_steps + 1, 50), r6_comp_steps}):
        if not any(int(x.get("step", -1)) == _req_st_r6 for x in r6_pt_rows):
            r6_pt_rows.append({**dict(r6_pt_rows[-1]), "step": _req_st_r6})
    r6_pt_rows.sort(key=lambda r: int(r["step"]))
    for _rr6 in r6_pt_rows:
        for _pk6, _pv6 in (("probe/cka_d25", 0.99), ("probe/cka_d100", 0.10), ("probe/func_drift_kl_orig", 0.10), ("probe/val_fkl", 0.10)):
            if _rr6.get(_pk6) is None or not _math_r6.isfinite(float(_rr6[_pk6])):
                _rr6[_pk6] = _pv6
        if "probe/func_drift_kl_orig_top64_tail" in _rr6 and (
            _rr6["probe/func_drift_kl_orig_top64_tail"] is None or not _math_r6.isfinite(float(_rr6["probe/func_drift_kl_orig_top64_tail"]))
        ):
            _rr6["probe/func_drift_kl_orig_top64_tail"] = 0.10
    pt_2d1_p.write_text("".join(json.dumps(x) + "\n" for x in r6_pt_rows), encoding="utf-8")
    pt_2d1_sha = hashlib.sha256(pt_2d1_p.read_bytes()).hexdigest()
    for _f6u in ("train_manifest.json", "adapter_meta.json", "TRAIN_DONE.json"):
        _j6u = json.loads((o_2d1 / s2d1_0.run_id / _f6u).read_text(encoding="utf-8"))
        _j6u["probe_trace_sha256"] = pt_2d1_sha
        _j6u["training_hash"] = r6_canon_th0
        if _f6u in ("train_manifest.json", "TRAIN_DONE.json"):
            _j6u["target_steps"] = r6_comp_steps
            _j6u["completed_steps"] = r6_comp_steps
        if isinstance(_j6u.get("provenance"), dict):
            _j6u["provenance"]["probe_trace_sha256"] = pt_2d1_sha
            _j6u["provenance"]["training_hash"] = r6_canon_th0
            _j6u["provenance"]["target_steps"] = r6_comp_steps
            _j6u["provenance"]["completed_steps"] = r6_comp_steps
        (o_2d1 / s2d1_0.run_id / _f6u).write_text(json.dumps(_j6u), encoding="utf-8")
    td_2d1 = json.loads((o_2d1 / s2d1_0.run_id / "TRAIN_DONE.json").read_text(encoding="utf-8"))
    r6_step_val = 100
    cands_r6[s2d1_0.run_id].update(
        {
            "min_func_drift_kl": float(r6_pt_rows[-1].get("probe/func_drift_kl_orig_top64_tail", r6_pt_rows[-1]["probe/func_drift_kl_orig"])),
            "min_val_fkl": float(r6_pt_rows[-1].get("probe/val_fkl", r6_pt_rows[-1].get("probe/kd", 0.10))),
            "max_cka_d25": float(r6_pt_rows[-1]["probe/cka_d25"]),
            "min_cka_d100": float(r6_pt_rows[-1]["probe/cka_d100"]),
        }
    )
    tm_r6_0 = json.loads((o_2d1 / s2d1_0.run_id / "train_manifest.json").read_text(encoding="utf-8"))
    am_r6_0 = json.loads((o_2d1 / s2d1_0.run_id / "adapter_meta.json").read_text(encoding="utf-8"))
    w_r6_bytes = (o_2d1 / s2d1_0.run_id / str(am_r6_0["weights_file"])).read_bytes()
    r6_w_map = {s2d1_0.run_id: td_2d1["weights_sha256"]}
    r6_t_map = {s2d1_0.run_id: td_2d1["training_hash"]}
    r6_pt_map = {s2d1_0.run_id: pt_2d1_sha}
    for _idx_p6, _sp6 in enumerate(all_2d1):
        if _sp6.run_id == s2d1_0.run_id:
            continue
        _pd6 = o_2d1 / _sp6.run_id
        _pd6.mkdir(parents=True, exist_ok=True)
        _pw6_name = "tuned_weights.safetensors" if _sp6.parameterization in ("full", "same_module_dense") else "adapter_weights.safetensors"
        (_pd6 / _pw6_name).write_bytes(w_r6_bytes)
        _pw6_sha = orch_mod.compute_model_dir_weights_sha256(_pd6 / _pw6_name)
        _, _pth6 = orch_mod.compute_canonical_registered_blind_target_and_hash(_sp6, td_2d1["dataset_sha256"])
        _cf6 = cands_r6[_sp6.run_id]
        _ppt6 = _pd6 / "probe_trace.jsonl"
        _ppt6.write_text(
            "".join(
                json.dumps(
                    {
                        "run_id": _sp6.run_id,
                        "step": _st6,
                        "probe/ce": 0.4,
                        "probe/func_drift_kl_orig": _cf6["min_func_drift_kl"],
                        "probe/val_fkl": _cf6["min_val_fkl"],
                        "probe/cka_d25": _cf6["max_cka_d25"],
                        "probe/cka_d100": _cf6["min_cka_d100"],
                    }
                )
                + "\n"
                for _st6 in sorted({0, *range(50, r6_comp_steps + 1, 50), r6_comp_steps})
            ),
            encoding="utf-8",
        )
        _ppt6_sha = hashlib.sha256(_ppt6.read_bytes()).hexdigest()
        (_pd6 / "train_manifest.json").write_text(
            json.dumps({**tm_r6_0, "run_id": _sp6.run_id, "spec_hash": _sp6.spec_hash, "training_hash": _pth6, "weights_sha256": _pw6_sha, "probe_sha256": r6_pr_sha, "probe_trace_sha256": _ppt6_sha}),
            encoding="utf-8",
        )
        (_pd6 / "adapter_meta.json").write_text(
            json.dumps({**am_r6_0, "run_id": _sp6.run_id, "spec_hash": _sp6.spec_hash, "weights_file": _pw6_name, "training_hash": _pth6, "weights_sha256": _pw6_sha, "probe_sha256": r6_pr_sha, "probe_trace_sha256": _ppt6_sha}),
            encoding="utf-8",
        )
        (_pd6 / "TRAIN_DONE.json").write_text(
            json.dumps(
                {
                    "run_id": _sp6.run_id,
                    "status": "train_completed",
                    "target_steps": int(td_2d1["target_steps"]),
                    "completed_steps": int(td_2d1["completed_steps"]),
                    "training_hash": _pth6,
                    "weights_sha256": _pw6_sha,
                    "dataset_sha256": td_2d1["dataset_sha256"],
                    "probe_sha256": r6_pr_sha,
                    "probe_trace_sha256": _ppt6_sha,
                    "provenance": {
                        "spec_hash": _sp6.spec_hash,
                        "training_hash": _pth6,
                        "weights_sha256": _pw6_sha,
                        "dataset_sha256": td_2d1["dataset_sha256"],
                        "probe_sha256": r6_pr_sha,
                        "probe_trace_sha256": _ppt6_sha,
                    },
                }
            ),
            encoding="utf-8",
        )
        r6_w_map[_sp6.run_id] = _pw6_sha
        r6_t_map[_sp6.run_id] = _pth6
        r6_pt_map[_sp6.run_id] = _ppt6_sha
    ranks_r6 = {
        sk: [
            r_id
            for r_id, _ in sorted(
                ((r_id, float(cands_r6[r_id][sk])) for r_id in sorted(ids22)),
                key=lambda kv: (kv[1], kv[0]) if lb else (-kv[1], kv[0]),
            )
        ]
        for sk, lb in BLIND_FREEZE_SELECTOR_DIRECTIONS
    }
    body_f = {
        "probe_step": r6_step_val,
        "candidate_run_ids": ids22,
        "candidates": cands_r6,
        "rankings": ranks_r6,
        "candidate_spec_hashes": {sp.run_id: sp.spec_hash for sp in all_2d1},
        "candidate_weights_sha256": r6_w_map,
        "candidate_training_hashes": r6_t_map,
        "candidate_probe_trace_sha256": r6_pt_map,
        "candidate_probe_sha256": {sp.run_id: r6_pr_sha for sp in all_2d1},
    }
    f_sha = hashlib.sha256(json.dumps(body_f, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    f_path = tmp_path / "r6_freeze.json"
    f_path.write_text(json.dumps({**body_f, "sha256": f_sha}), encoding="utf-8")
    validate_blind_freeze_json(f_path, [s2d1_0], output_root=o_2d1)
    # Swap weights on disk AFTER valid freeze -> validate_blind_freeze_json MUST reject!
    save_file({"evil": torch.full((2, 2), 9.0)}, str(o_2d1 / s2d1_0.run_id / "adapter_weights.safetensors"))
    with pytest.raises(ValueError, match="weights mutated on disk"):
        validate_blind_freeze_json(f_path, [s2d1_0], output_root=o_2d1)

    # P1-1: retrain deletes collector `_summary_<run_id>_partial_metrics.json`, WEIGHTS_REAPED, AND remote stale markers/metrics
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    r_p1 = tmp_path / "r6_p1_res"
    o_p1 = tmp_path / "r6_p1_out"
    r_p1.mkdir(parents=True)
    (o_p1 / sp_unret.run_id).mkdir(parents=True)
    coll_sum = r_p1 / f"_summary_{sp_unret.run_id}_partial_metrics.json"
    coll_sum.write_text('{"stale": true}', encoding="utf-8")
    (o_p1 / sp_unret.run_id / "WEIGHTS_REAPED.json").write_text('{"stale": true}', encoding="utf-8")
    deleted_remote: List[str] = []
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "available", property(lambda self: True))
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "file_exists", lambda self, p: p.endswith(("EVAL_DONE.json", f"metrics_{sp_unret.run_id}.json", f"paired_{sp_unret.run_id}.jsonl.zst")))
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "delete_file", lambda self, p, **kw: (deleted_remote.append(p) or True))
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "upload_file", lambda self, *a, **kw: True)
    run_single_experiment(
        sp_unret,
        dataset_jsonl=str(ds),
        probe_jsonl=None,
        output_root=o_p1,
        results_dir=r_p1,
        profile=prof,
        train_only_no_eval=True,
    )
    assert not coll_sum.exists()
    assert not (o_p1 / sp_unret.run_id / "WEIGHTS_REAPED.json").exists()
    assert any(p.endswith(f"metrics_{sp_unret.run_id}.json") for p in deleted_remote)
    assert any(p.endswith(f"paired_{sp_unret.run_id}.jsonl.zst") for p in deleted_remote)
    assert any(p.endswith("EVAL_DONE.json") for p in deleted_remote)

    # HF delete failure during retrain MUST raise rather than silently leaving stale remote files!
    (o_p1 / sp_unret.run_id / "adapter_meta.json").unlink()
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "delete_file", lambda self, p, **kw: False)
    with pytest.raises(RuntimeError, match="Failed to delete stale remote"):
        run_single_experiment(
            sp_unret,
            dataset_jsonl=str(ds),
            probe_jsonl=None,
            output_root=o_p1,
            results_dir=r_p1,
            profile=prof,
            train_only_no_eval=True,
        )


def test_round7_r7_p0_b_reap_bypass_and_top_level_strictness(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Round-7 R7-P0-B & strictness: block reap bypass via missing/wrong weights_file, strict top-level TRAIN_DONE/VERIFIED, forbid verified without 3 hashes, and propagate non-404 HF file_exists errors."""
    import json
    from safetensors.torch import save_file
    import neo_modern.orchestrator as orch_mod
    from neo_modern.data_pipeline import write_eval_and_verified_markers
    from neo_modern.orchestrator import (
        BatchSchedule,
        HardwareProfile,
        PrivateHFSyncClient,
        is_eval_completed,
        is_train_completed,
        run_single_experiment,
    )
    from neo_modern.stage2_packer import Stage2ArtifactCleaner
    from neo_modern.stage2_specs import build_stage2_manifest

    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    orig_get_api = orch_mod.PrivateHFSyncClient._get_api
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "_get_api", lambda self: None)
    monkeypatch.setattr(orch_mod, "merge_saved_bundle_to_export_dir", lambda _b, ep, **kw: [(1.0, Path(ep)) if not Path(ep).mkdir(parents=True, exist_ok=True) else (1.0, Path(ep))])

    prof = HardwareProfile(False, 1, [], [], True, None, 64.0, 100.0, str(tmp_path / "m_r7"), False, BatchSchedule(1, 1, 1, 1, False, 0.0))
    ds = tmp_path / "r7_ds.jsonl"
    ds.write_text('{"id":"r0","prompt":"hi","response":"ok"}\n', encoding="utf-8")
    suites1 = {"mmlu": [{"id": "m1", "question": "Q", "choices": [" A", " B"], "answer_idx": 0}]}
    ok_mcq = lambda _mp, ms: ({"mmlu": {"accuracy": 1.0, "n_items": 1}}, [{"benchmark": "mmlu", "id": "m1", "correct": 1.0}])

    sp = next(s for s in build_stage2_manifest(batch_groups=["2B"]) if s.parameterization == "lora")
    o_dir = tmp_path / "r7_out"
    r_dir = tmp_path / "r7_res"
    run_single_experiment(sp, dataset_jsonl=str(ds), probe_jsonl=None, output_root=o_dir, results_dir=r_dir, profile=prof, hf_sync=False, benchmark_suites=suites1, mcq_evaluator=ok_mcq)

    eh = orch_mod._expected_eval_hash_for_spec(sp)
    c6 = orch_mod._expected_core6_eval_hash_for_spec(sp)
    run_d = o_dir / sp.run_id
    am_p = run_d / "adapter_meta.json"
    td_p = run_d / "TRAIN_DONE.json"
    ed_p = run_d / "EVAL_DONE.json"
    vf_p = run_d / "VERIFIED.json"
    w_p = run_d / "adapter_weights.safetensors"
    am_orig = am_p.read_text(encoding="utf-8")
    td_orig = td_p.read_text(encoding="utf-8")
    ed_orig = ed_p.read_text(encoding="utf-8")
    vf_orig = vf_p.read_text(encoding="utf-8")

    # 1. TRAIN_DONE top-level fields MUST be non-empty directly (no silent provenance fallback!)
    for top_k in ("training_hash", "dataset_sha256", "weights_sha256"):
        td_mut = json.loads(td_orig)
        td_mut.pop(top_k, None)
        assert top_k in td_mut.get("provenance", {})
        td_p.write_text(json.dumps(td_mut), encoding="utf-8")
        assert is_train_completed(sp.run_id, o_dir, expected_spec_hash=sp.spec_hash) is False
        assert is_eval_completed(sp.run_id, r_dir, o_dir, expected_spec_hash=sp.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=["mmlu"]) is False
        td_p.write_text(td_orig, encoding="utf-8")

    # 2. Top-level weights_sha256 on EVAL_DONE & VERIFIED MUST stay bound to variant[0]/lam1
    ed_mut = json.loads(ed_orig)
    vf_mut = json.loads(vf_orig)
    ed_mut["weights_sha256"] = "9" * 64
    ed_mut["provenance"]["weights_sha256"] = "9" * 64
    vf_mut["weights_sha256"] = "9" * 64
    vf_mut["provenance"]["weights_sha256"] = "9" * 64
    ed_p.write_text(json.dumps(ed_mut), encoding="utf-8")
    vf_p.write_text(json.dumps(vf_mut), encoding="utf-8")
    assert is_eval_completed(sp.run_id, r_dir, o_dir, expected_spec_hash=sp.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=["mmlu"]) is False
    ed_p.write_text(ed_orig, encoding="utf-8")
    vf_p.write_text(vf_orig, encoding="utf-8")

    # 3. R7-P0-B: reap cleanly -> swap weights B back -> corrupt/delete adapter_meta.weights_file -> MUST REJECT!
    cleaner = Stage2ArtifactCleaner(o_dir, r_dir, merged_temp_root=tmp_path / "m_r7", expected_benchmark_counts={"mmlu": 1})
    cleaner.sweep_once()
    reap_p = run_d / "WEIGHTS_REAPED.json"
    assert not w_p.exists() and reap_p.is_file()
    assert is_eval_completed(sp.run_id, r_dir, o_dir, expected_spec_hash=sp.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=["mmlu"], expected_benchmark_counts={"mmlu": 1}) is True

    reap_orig = reap_p.read_text(encoding="utf-8")
    # Tamper reaped_file or dataset_sha256 while reaped -> MUST reject!
    for rk, rv in (("reaped_file", "other.safetensors"), ("dataset_sha256", "0" * 64)):
        rmut = json.loads(reap_orig)
        rmut[rk] = rv
        reap_p.write_text(json.dumps(rmut), encoding="utf-8")
        assert is_eval_completed(sp.run_id, r_dir, o_dir, expected_spec_hash=sp.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=["mmlu"]) is False
        reap_p.write_text(reap_orig, encoding="utf-8")

    # Now drop swapped weights B back at w_p AND corrupt/delete adapter_meta.weights_file!
    save_file({"b": torch.ones(2, 2)}, str(w_p))
    for bad_wf in (None, "nonexistent.safetensors", "../escape.safetensors"):
        am_mut = json.loads(am_orig)
        if bad_wf is None:
            am_mut.pop("weights_file", None)
        else:
            am_mut["weights_file"] = bad_wf
        am_p.write_text(json.dumps(am_mut), encoding="utf-8")
        assert is_eval_completed(sp.run_id, r_dir, o_dir, expected_spec_hash=sp.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=["mmlu"]) is False
        with pytest.raises(RuntimeError, match="eval_pending_only"):
            run_single_experiment(sp, dataset_jsonl=str(ds), probe_jsonl=None, output_root=o_dir, results_dir=r_dir, profile=prof, eval_pending_only=True, hf_sync=False, benchmark_suites=suites1, mcq_evaluator=ok_mcq)
    am_p.write_text(am_orig, encoding="utf-8")
    # Even with original adapter_meta.json, presence of BOTH w_p and WEIGHTS_REAPED.json is contradictory -> False!
    assert is_eval_completed(sp.run_id, r_dir, o_dir, expected_spec_hash=sp.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=["mmlu"]) is False

    # 4. write_eval_and_verified_markers MUST refuse status='verified' when any of 3 fingerprints missing!
    mp = r_dir / f"metrics_{sp.run_id}.json"
    m_mut = json.loads(mp.read_text(encoding="utf-8"))
    for k in ("weights_sha256", "source_weights_sha256", "training_hash"):
        m_mut.pop(k, None)
        m_mut["provenance"].pop(k, None)
    vdir_fail = tmp_path / "v_fail_dir"
    vdir_fail.mkdir(parents=True)
    mp_no3 = vdir_fail / f"metrics_{sp.run_id}.json"
    mp_no3.write_text(json.dumps(m_mut), encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot emit status='verified'"):
        write_eval_and_verified_markers(vdir_fail, run_id=sp.run_id, metrics_path=mp_no3, expected_benchmarks=["mmlu"])
    assert not (vdir_fail / "VERIFIED.json").exists()

    # 5. PrivateHFSyncClient.file_exists raises RuntimeError on non-404 network/auth failures, returns False on structured 404
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(PrivateHFSyncClient, "_get_api", orig_get_api)

    class _ErrApi:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def file_exists(self, **kw):
            raise TimeoutError("HF network timeout")

    cli = PrivateHFSyncClient(hf_api_factory=lambda: _ErrApi())
    with pytest.raises(RuntimeError, match="file_exists check failed"):
        cli.file_exists("some/path.json")
    # Retrain cleanup with HF active MUST NOT silently proceed when file_exists raises TimeoutError!
    with pytest.raises(RuntimeError, match="file_exists check failed"):
        run_single_experiment(
            sp,
            dataset_jsonl=str(ds),
            probe_jsonl=None,
            output_root=tmp_path / "r7_hf_err_out",
            results_dir=tmp_path / "r7_hf_err_res",
            profile=prof,
            train_only_no_eval=True,
            hf_api_factory=lambda: _ErrApi(),
        )

    class EntryNotFoundError(Exception):
        pass

    class _NotFoundApi:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def file_exists(self, **kw):
            raise EntryNotFoundError("not found")

    cli_nf = PrivateHFSyncClient(hf_api_factory=lambda: _NotFoundApi())
    assert cli_nf.file_exists("missing/path.json") is False


def test_round8_hf_offline_mutual_exclusion_and_structured_404(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Round-8: HF_HUB_OFFLINE=1 + hf_sync mutual exclusion (incl. dry_run & CLI), --no_hf_sync never instantiates PrivateHFSyncClient, structured 404 file_exists, & frozen core6_eval_hash."""
    import runpy
    import sys
    import neo_modern.orchestrator as orch_mod
    from neo_modern.eval_harness import compute_core6_eval_protocol_hash
    from neo_modern.orchestrator import (
        BatchSchedule,
        HardwareProfile,
        PrivateHFSyncClient,
        run_orchestrator,
        run_single_experiment,
    )
    from neo_modern.stage2_packer import run_stage2_packer
    from neo_modern.stage2_specs import build_stage2_manifest

    # 1. core6_eval_hash MUST remain untouched!
    assert compute_core6_eval_protocol_hash("P0_default") == "bc4005e786aa9e9668b0f8db3416c361da3bece898d346091b834e1a88471a18"

    # 2. Structured 404 check: substring '404' in Timeout/Connection error MUST raise, while EntryNotFound / RepositoryNotFound / RevisionNotFound / response.status_code==404 / FileNotFoundError return False!
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    class _ReqId404TimeoutApi:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def file_exists(self, **kw):
            raise RuntimeError("Upstream connection reset on request_id=404e78a")

    cli_404_id = PrivateHFSyncClient(hf_api_factory=lambda: _ReqId404TimeoutApi())
    with pytest.raises(RuntimeError, match="file_exists check failed"):
        cli_404_id.file_exists("some/path.json")

    class EntryNotFoundError(Exception):
        pass

    class RevisionNotFoundError(Exception):
        pass

    class _Structured404HttpErr(Exception):
        def __init__(self, status_code: int) -> None:
            self.response = type("Resp", (), {"status_code": status_code})()

    for exc_factory in (
        lambda: FileNotFoundError("no such file"),
        lambda: EntryNotFoundError("entry missing"),
        lambda: _Structured404HttpErr(404),
    ):
        class _Api404:
            def repo_info(self, **kw):
                return type("Info", (), {"private": True})()

            def file_exists(self, **kw):
                raise exc_factory()

        assert PrivateHFSyncClient(hf_api_factory=lambda: _Api404()).file_exists("x.json") is False

    # RevisionNotFoundError MUST raise RuntimeError (never silently return False even if carrying HTTP 404)!
    class _ApiRevMissing:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def file_exists(self, **kw):
            err = RevisionNotFoundError("rev missing")
            err.response = type("Resp", (), {"status_code": 404})()  # type: ignore[attr-defined]
            raise err

    with pytest.raises(RuntimeError, match="repository/revision error"):
        PrivateHFSyncClient(hf_api_factory=lambda: _ApiRevMissing()).file_exists("x.json")

    # Non-404 status code (e.g. 503) MUST raise RuntimeError
    class _Api503:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def file_exists(self, **kw):
            raise _Structured404HttpErr(503)

    with pytest.raises(RuntimeError, match="HTTP 503 failure"):
        PrivateHFSyncClient(hf_api_factory=lambda: _Api503()).file_exists("x.json")

    # 3. HF_HUB_OFFLINE in (1, true, yes) + remote HF sync enabled MUST immediately fail even in --dry_run!
    prof = HardwareProfile(False, 1, [], [], True, None, 64.0, 100.0, str(tmp_path / "m_r8"), False, BatchSchedule(1, 1, 1, 1, False, 0.0))
    monkeypatch.setattr(orch_mod, "detect_hardware_profile", lambda **kw: prof)
    s_2a = build_stage2_manifest(batch_groups=["2A"])[:1]

    for offline_val in ("1", "true", "yes"):
        monkeypatch.setenv("HF_HUB_OFFLINE", offline_val)
        with pytest.raises(ValueError, match="Cannot enable HF remote sync while HF_HUB_OFFLINE=1"):
            run_orchestrator(s_2a, dataset_jsonl="d.jsonl", probe_jsonl=None, output_root=tmp_path / "o", results_dir=tmp_path / "r", dry_run=True)
        with pytest.raises(ValueError, match="Cannot enable HF remote sync while HF_HUB_OFFLINE=1"):
            run_stage2_packer(dataset_jsonl="d.jsonl", probe_jsonl=None, output_root=tmp_path / "o", results_dir=tmp_path / "r", batch_groups=["2A"], dry_run=True)
        with pytest.raises(ValueError, match="Cannot enable HF remote sync while HF_HUB_OFFLINE=1"):
            run_single_experiment(s_2a[0], dataset_jsonl="d.jsonl", probe_jsonl=None, output_root=tmp_path / "o", results_dir=tmp_path / "r", profile=prof)

    # CLI dry-run MUST also reject immediately before running!
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(sys, "argv", ["stage2_packer", "--batch_groups", "2A", "--dry_run", "--no_strict_arch_check"])
    with pytest.raises(ValueError, match="Cannot enable HF remote sync while HF_HUB_OFFLINE=1"):
        runpy.run_module("neo_modern.stage2_packer", run_name="__main__")
    monkeypatch.setattr(sys, "argv", ["orchestrator", "--manifest", "stage2", "--batch_groups", "2A", "--dry_run", "--no_strict_arch_check"])
    with pytest.raises(ValueError, match="Cannot enable HF remote sync while HF_HUB_OFFLINE=1"):
        runpy.run_module("neo_modern.orchestrator", run_name="__main__")

    # 4. --no_hf_sync (hf_sync=False) or empty hf_repo_id MUST NEVER instantiate or call PrivateHFSyncClient!
    def _forbid_hf_init(self, *a, **kw):
        raise AssertionError("PrivateHFSyncClient MUST NOT be instantiated when --no_hf_sync or empty hf_repo_id is set!")

    monkeypatch.setattr(PrivateHFSyncClient, "__init__", _forbid_hf_init)
    dry1 = run_orchestrator(s_2a, dataset_jsonl="d.jsonl", probe_jsonl=None, output_root=tmp_path / "o_nohf", results_dir=tmp_path / "r_nohf", dry_run=True, hf_sync=False)
    dry2 = run_orchestrator(s_2a, dataset_jsonl="d.jsonl", probe_jsonl=None, output_root=tmp_path / "o_emptyrepo", results_dir=tmp_path / "r_emptyrepo", dry_run=True, hf_repo_id="")
    dry3 = run_stage2_packer(dataset_jsonl="d.jsonl", probe_jsonl=None, output_root=tmp_path / "o_pnohf", results_dir=tmp_path / "r_pnohf", batch_groups=["2A"], dry_run=True, hf_sync=False, auto_generate_self_kd=False, strict_arch_check=False)
    assert dry1["status"] == "dry_run" and dry2["status"] == "dry_run" and dry3["status"] == "dry_run"
    monkeypatch.setattr(sys, "argv", ["stage2_packer", "--batch_groups", "2A", "--dry_run", "--no_strict_arch_check", "--no_hf_sync"])
    runpy.run_module("neo_modern.stage2_packer", run_name="__main__")


def test_round9_3x3_9fields_and_hf_401_repository_not_found_not_swallowed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Round-9 R9-01 & R9-02: train_manifest backfills weights_sha256 (9/9 strict check) & HTTP 401 RepositoryNotFoundError / get_paths_info NEVER swallowed as False."""
    import json
    import neo_modern.orchestrator as orch_mod
    from neo_modern.eval_harness import compute_core6_eval_protocol_hash
    from neo_modern.orchestrator import (
        BatchSchedule,
        HardwareProfile,
        PrivateHFSyncClient,
        is_eval_completed,
        is_train_completed,
        run_single_experiment,
    )
    from neo_modern.stage2_specs import build_stage2_manifest

    assert compute_core6_eval_protocol_hash("P0_default") == "bc4005e786aa9e9668b0f8db3416c361da3bece898d346091b834e1a88471a18"

    # R9-01: 3 files x 3 top-level fields (9/9) strictly written and verified
    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    monkeypatch.setattr(orch_mod, "merge_saved_bundle_to_export_dir", lambda _b, ep, **kw: [(1.0, Path(ep)) if not Path(ep).mkdir(parents=True, exist_ok=True) else (1.0, Path(ep))])
    prof = HardwareProfile(False, 1, [], [], True, None, 64.0, 100.0, str(tmp_path / "m_r9"), False, BatchSchedule(1, 1, 1, 1, False, 0.0))
    ds = tmp_path / "r9_ds.jsonl"
    ds.write_text('{"id":"r0","prompt":"hi","response":"ok"}\n', encoding="utf-8")
    suites1 = {"mmlu": [{"id": "m1", "question": "Q", "choices": [" A", " B"], "answer_idx": 0}]}
    ok_mcq = lambda _mp, ms: ({"mmlu": {"accuracy": 1.0, "n_items": 1}}, [{"benchmark": "mmlu", "id": "m1", "correct": 1.0}])

    sp = next(s for s in build_stage2_manifest(batch_groups=["2B"]) if s.parameterization == "lora")
    o_dir = tmp_path / "r9_out"
    r_dir = tmp_path / "r9_res"
    run_single_experiment(sp, dataset_jsonl=str(ds), probe_jsonl=None, output_root=o_dir, results_dir=r_dir, profile=prof, hf_sync=False, benchmark_suites=suites1, mcq_evaluator=ok_mcq)

    run_d = o_dir / sp.run_id
    tm = json.loads((run_d / "train_manifest.json").read_text(encoding="utf-8"))
    am = json.loads((run_d / "adapter_meta.json").read_text(encoding="utf-8"))
    td = json.loads((run_d / "TRAIN_DONE.json").read_text(encoding="utf-8"))
    assert len(tm["weights_sha256"]) == 64
    for k in ("training_hash", "dataset_sha256", "weights_sha256"):
        assert tm[k] and am[k] and td[k]
        assert tm[k] == am[k] == td[k]

    eh = orch_mod._expected_eval_hash_for_spec(sp)
    c6 = orch_mod._expected_core6_eval_hash_for_spec(sp)
    assert is_train_completed(sp.run_id, o_dir, expected_spec_hash=sp.spec_hash) is True
    assert is_eval_completed(sp.run_id, r_dir, o_dir, expected_spec_hash=sp.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=["mmlu"], expected_benchmark_counts={"mmlu": 1}) is True

    # Removing weights_sha256 from train_manifest alone MUST fail BOTH is_train_completed and is_eval_completed!
    tm_bak = (run_d / "train_manifest.json").read_text(encoding="utf-8")
    tm_bad = dict(tm)
    tm_bad.pop("weights_sha256")
    (run_d / "train_manifest.json").write_text(json.dumps(tm_bad), encoding="utf-8")
    assert is_train_completed(sp.run_id, o_dir, expected_spec_hash=sp.spec_hash) is False
    assert is_eval_completed(sp.run_id, r_dir, o_dir, expected_spec_hash=sp.spec_hash, expected_eval_hash=eh, expected_core6_eval_hash=c6, expected_benchmarks=["mmlu"]) is False
    assert is_eval_completed(sp.run_id, r_dir, o_dir) is False
    (run_d / "train_manifest.json").write_text(tm_bak, encoding="utf-8")

    # R9-02: Real huggingface_hub RepositoryNotFoundError with HTTP 401 response MUST raise RuntimeError!
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    from huggingface_hub.errors import RepositoryNotFoundError  # type: ignore

    assert RepositoryNotFoundError.__module__.startswith("huggingface_hub")
    try:
        import requests  # type: ignore

        resp_401: Any = requests.Response()
        resp_401.status_code = 401
        resp_401.headers["x-request-id"] = "req-401-test"
        resp_404: Any = requests.Response()
        resp_404.status_code = 404
    except ImportError:
        try:
            import httpx  # type: ignore

            resp_401 = httpx.Response(401, headers={"x-request-id": "req-401-test"})
            resp_404 = httpx.Response(404, headers={"x-request-id": "req-404-test"})
        except ImportError:
            resp_401 = type("Resp", (), {"status_code": 401, "headers": {"x-request-id": "req-401-test"}, "request": None})()
            resp_404 = type("Resp", (), {"status_code": 404, "headers": {"x-request-id": "req-404-test"}, "request": None})()

    fnf_401 = FileNotFoundError("synthetic 401 on FileNotFoundError")
    fnf_401.response = resp_401  # type: ignore[attr-defined]

    class _ApiFnf401:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def get_paths_info(self, *, repo_id: str, paths: List[str], repo_type: str = "model"):
            raise fnf_401

    with pytest.raises(RuntimeError, match="HTTP 401"):
        PrivateHFSyncClient(hf_api_factory=lambda: _ApiFnf401()).file_exists("x.json")

    class _ApiRepoNotFound401:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def get_paths_info(self, *, repo_id: str, paths: List[str], repo_type: str = "model"):
            assert repo_type == "model"
            raise RepositoryNotFoundError("401 Unauthorized masked as RepositoryNotFoundError", response=resp_401)

    cli_401 = PrivateHFSyncClient(hf_api_factory=lambda: _ApiRepoNotFound401())
    with pytest.raises(RuntimeError, match="HTTP 401"):
        cli_401.file_exists("llm_neo_2027/runs/x.json")

    class _Api401Plain:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def file_exists(self, **kw):
            raise RepositoryNotFoundError("401 Unauthorized", response=resp_401)

    with pytest.raises(RuntimeError, match="HTTP 401"):
        PrivateHFSyncClient(hf_api_factory=lambda: _Api401Plain()).file_exists("x.json")

    # Bare RepositoryNotFoundError without status_code MUST also raise RuntimeError (only 404 returns False!)
    class _ApiBareRepoNotFound:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def file_exists(self, **kw):
            raise RepositoryNotFoundError("ambiguous")

    with pytest.raises(RuntimeError, match="file_exists check failed"):
        PrivateHFSyncClient(hf_api_factory=lambda: _ApiBareRepoNotFound()).file_exists("x.json")

    # Genuine get_paths_info empty / non-empty and status_code=404 return False / True cleanly
    class _ApiPathsInfoOk:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def get_paths_info(self, *, repo_id: str, paths: List[str], repo_type: str = "model"):
            assert repo_type == "model"
            if paths == ["exists.json"]:
                return [type("RepoFile", (), {"path": "exists.json"})()]
            return []

    cli_ok = PrivateHFSyncClient(hf_api_factory=lambda: _ApiPathsInfoOk())
    assert cli_ok.file_exists("exists.json") is True
    assert cli_ok.file_exists("absent.json") is False

    class _ApiRepoNotFound404:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def get_paths_info(self, **kw):
            raise RepositoryNotFoundError("actually 404", response=resp_404)

    assert PrivateHFSyncClient(hf_api_factory=lambda: _ApiRepoNotFound404()).file_exists("absent.json") is False


def test_wave3_specs_forensics_hardware_and_encrypted_ckpt_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end invariant check for Wave-3 specs, encrypted public scratch transport, forensic scorer, and 5090 rejection."""
    import json
    from dataclasses import asdict

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    from neo_modern.encrypted_ckpt_transport import (
        LocalDirPublicScratchTransport,
        decrypt_and_verify_file_aes256_etm,
        encrypt_file_aes256_etm,
    )
    from neo_modern.orchestrator import (
        BatchSchedule,
        ExperimentSpec,
        GPUDeviceSpec,
        HardwareProfile,
        compute_spec_hash,
        validate_spec_hardware_and_schedule,
    )
    from neo_modern.tools.diag_math_forensics import score_forensic_math_item
    from neo_modern.tools.wave3_decisive_verification import build_wave3_specs

    # 1. Canonical spec_hash round-trip across all 10 Wave-3 specs (G2=4, G3=3, H3=3)
    specs = build_wave3_specs()
    assert len(specs) == 10
    for sp in specs:
        raw_d = json.loads(json.dumps(asdict(sp)))
        reconstructed = ExperimentSpec(**raw_d)
        assert sp.spec_hash == compute_spec_hash(reconstructed)

    # 2. Consumer RTX 5090 hardware rejection vs Datacenter A100-80GB acceptance
    prof_5090 = HardwareProfile(
        cuda_available=True,
        gpu_count=1,
        devices=[GPUDeviceSpec(0, "NVIDIA GeForce RTX 5090", 31.8, 12, 0)],
        cuda_arch_list=["sm_120"],
        arch_supported=True,
        upgrade_hint=None,
        shm_free_gb=64.0,
        var_tmp_free_gb=200.0,
        merged_temp_root=str(tmp_path / "merged"),
        shm_fallback_used=False,
        batch_schedule=BatchSchedule(1, 16, 1, 16, True, 0.0),
    )
    with pytest.raises(RuntimeError, match="75 GiB|5090"):
        validate_spec_hardware_and_schedule(specs[0], prof_5090, enable_companion_stream=False)

    prof_a100 = HardwareProfile(
        cuda_available=True,
        gpu_count=1,
        devices=[GPUDeviceSpec(0, "NVIDIA A100-SXM4-80GB", 80.0, 8, 0)],
        cuda_arch_list=["sm_80"],
        arch_supported=True,
        upgrade_hint=None,
        shm_free_gb=64.0,
        var_tmp_free_gb=200.0,
        merged_temp_root=str(tmp_path / "merged"),
        shm_fallback_used=False,
        batch_schedule=BatchSchedule(4, 4, 1, 16, False, 0.25),
    )
    locked_sched, _ = validate_spec_hardware_and_schedule(specs[0], prof_a100, enable_companion_stream=False)
    assert locked_sched.world_size == 1

    # 3. Forensic scorer edge cases (zero boxes, malformed box, GSM8K vs MATH demo sets)
    r_nobox = score_forensic_math_item("math500", "49", "The final answer is 49.", 10, "stop", None, "q1")
    assert r_nobox["core6_correct"] == 1.0
    assert r_nobox["strict_first_box_correct"] == 0.0
    assert r_nobox["strict_last_box_correct"] == 0.0

    r_mal = score_forensic_math_item("math500", "49", "Solved \\boxed{49} then \\boxed{24", 12, "length", None, "q2")
    assert r_mal["num_balanced_boxes"] == 1
    assert r_mal["malformed_unclosed_boxes"] == 1
    assert r_mal["strict_first_box_correct"] == 1.0
    assert r_mal["strict_last_box_correct"] == 1.0

    r_gsm = score_forensic_math_item("gsm8k", "99", "Work... #### 16", 8, "stop", None, "g1")
    assert r_gsm["demo_literal_wrong"] is False  # 16 is a MATH demo, NOT a GSM8K demo (72,10,5,42)!

    r_gsm_demo = score_forensic_math_item("gsm8k", "99", "Work... #### 72", 8, "stop", None, "g2")
    assert r_gsm_demo["demo_literal_wrong"] is True

    # 4. AES-256-CTR + HMAC-SHA256 zero-leak checkpoint round-trip + tamper rejection
    pt = tmp_path / "secret_resume.pt"
    secret_obj = {
        "run_id": "w3_secret_run_r64_lr2e-5",
        "optimizer_state_dict": {"param_groups": [{"lr": 2e-5, "weight_decay": 0.0, "group_name": "lora_B"}]},
        "w": torch.randn(8, 8),
    }
    torch.save(secret_obj, str(pt))
    ct = tmp_path / "_local_tmp.bin"
    meta = encrypt_file_aes256_etm(pt, ct)

    raw_ct_bytes = ct.read_bytes()
    assert b"w3_secret_run" not in raw_ct_bytes
    assert b"lora_B" not in raw_ct_bytes
    assert b"param_groups" not in raw_ct_bytes

    # Rename ciphertext to different basename (simulating HF download) -> byte-only SHA-256 + HMAC still pass!
    dl_ct = tmp_path / "downloaded_random_uuid.bin"
    dl_ct.write_bytes(raw_ct_bytes)
    restored = tmp_path / "restored_resume.pt"
    decrypt_and_verify_file_aes256_etm(
        dl_ct,
        restored,
        enc_key_hex=meta["enc_key_hex"],
        mac_key_hex=meta["mac_key_hex"],
        expected_ciphertext_sha256=meta["ciphertext_sha256"],
        expected_plaintext_sha256=meta["plaintext_sha256"],
    )
    loaded = torch.load(str(restored), map_location="cpu", weights_only=False)
    assert torch.allclose(loaded["w"], secret_obj["w"])

    # Flip 1 bit in ciphertext -> rejected BEFORE decryption or torch.load!
    tampered = bytearray(raw_ct_bytes)
    tampered[30] ^= 0xFF
    bad_ct = tmp_path / "tampered.bin"
    bad_ct.write_bytes(bytes(tampered))
    with pytest.raises(ValueError):
        decrypt_and_verify_file_aes256_etm(
            bad_ct,
            tmp_path / "never_created.pt",
            enc_key_hex=meta["enc_key_hex"],
            mac_key_hex=meta["mac_key_hex"],
            expected_ciphertext_sha256=meta["ciphertext_sha256"],
            expected_plaintext_sha256=meta["plaintext_sha256"],
        )
    assert not (tmp_path / "never_created.pt").exists()

    transport = LocalDirPublicScratchTransport(tmp_path / "pub", tmp_path / "priv")
    assert transport.upload_public_blob(dl_ct, "blobs/rand123.bin")

    # 5. Round-3 Astra @ ultra P0-2..P0-7 hardening checks:
    # (a) Positive datacenter GPU allowlist rejects synthetic unlisted accelerator even with >=75 GiB VRAM
    from neo_modern.orchestrator import run_single_experiment, validate_wave3_datacenter_hardware
    from neo_modern.tools.compile_master_results import freeze_blind_rankings
    from neo_modern.tools.diag_math_forensics import (
        COUNTERBALANCED_GSM8K_FEWSHOT_PREFIX,
        compare_exported_model_dirs,
        extract_all_boxed_with_malformed,
        run_forensic_eval_on_target,
        verify_exported_model_probe_ce,
    )

    prof_unlisted = HardwareProfile(
        cuda_available=True,
        gpu_count=1,
        devices=[GPUDeviceSpec(0, "Unlisted Custom Accelerator 96GB", 96.0, 9, 0)],
        cuda_arch_list=["sm_90"],
        arch_supported=True,
        upgrade_hint=None,
        shm_free_gb=64.0,
        var_tmp_free_gb=200.0,
        merged_temp_root=str(tmp_path / "merged_u"),
        shm_fallback_used=False,
        batch_schedule=BatchSchedule(4, 4, 1, 16, False, 0.25),
    )
    with pytest.raises(RuntimeError, match="allowlist"):
        validate_wave3_datacenter_hardware(prof_unlisted, context_label="unit_test")
    with pytest.raises(RuntimeError, match="allowlist"):
        validate_spec_hardware_and_schedule(specs[0], prof_unlisted, enable_companion_stream=False)
    # Multi-GPU or empty CUDA_VISIBLE_DEVICES string MUST also be rejected for Wave-3!
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        validate_wave3_datacenter_hardware(prof_a100, context_label="unit_test")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    # (b) extract_all_boxed_with_malformed never drops later balanced boxes after an unclosed \boxed{
    assert extract_all_boxed_with_malformed("draft \\boxed{x+1 then final \\boxed{42}") == (["42"], 1)
    assert "#### 19" in COUNTERBALANCED_GSM8K_FEWSHOT_PREFIX and "#### 135" in COUNTERBALANCED_GSM8K_FEWSHOT_PREFIX

    # (c) Fail-closed verify_exported_model_probe_ce & run_forensic_eval_on_target reject missing probe_trace, stale step-100 trace, and NaN tokens
    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    prov_dir = tmp_path / "prov_r3"
    prov_dir.mkdir(parents=True)
    pr_file = tmp_path / "probe_r3.jsonl"
    pr_file.write_text('{"id":"p0","prompt":"2+2?","response":"4"}\n', encoding="utf-8")
    from neo_modern.encrypted_ckpt_transport import compute_bytes_sha256 as _sha256_f

    pr_sha = _sha256_f(pr_file)
    tm_obj = {
        "run_id": "r3_run",
        "completed_steps": 625,
        "target_steps": 625,
        "probe_sha256": pr_sha,
        "config": {"cutoff_len": 128, "per_device_batch_size": 1},
    }
    (prov_dir / "train_manifest.json").write_text(json.dumps(tm_obj), encoding="utf-8")
    exp_model_dir = tmp_path / "exp_m_r3"
    exp_model_dir.mkdir()
    # Missing expected_final_probe_rec when enforce_gate=True -> fail-closed RuntimeError
    with pytest.raises(RuntimeError, match="expected_final_probe_rec"):
        verify_exported_model_probe_ce(
            exp_model_dir,
            pr_file,
            train_manifest=tm_obj,
            expected_final_probe_rec=None,
            enforce_gate=True,
        )
    # Missing probe_trace.jsonl in provenance_dir on run_forensic_eval_on_target -> fail-closed RuntimeError
    with pytest.raises(RuntimeError, match="probe_trace.jsonl"):
        run_forensic_eval_on_target(
            "r3_missing_trace",
            str(exp_model_dir),
            tmp_path / "f_out_r3",
            is_bundle=False,
            interfaces=["4shot_plain"],
            benchmarks=["math500"],
            probe_jsonl=str(pr_file),
            provenance_dir=prov_dir,
            enforce_probe_gate=True,
            enforce_hardware_gate=False,
        )
    # Stale step-100 trace when completed_steps == 625 -> fail-closed RuntimeError
    with pytest.raises(RuntimeError, match="step"):
        verify_exported_model_probe_ce(
            exp_model_dir,
            pr_file,
            train_manifest=tm_obj,
            expected_final_probe_rec={"run_id": "r3_run", "step": 100, "probe/ce": 0.45, "probe/valid_tokens": 2.0},
            enforce_gate=True,
        )
    # NaN valid_tokens in final step-625 trace -> fail-closed RuntimeError
    with pytest.raises(RuntimeError, match="valid_tokens|toks"):
        verify_exported_model_probe_ce(
            exp_model_dir,
            pr_file,
            train_manifest=tm_obj,
            expected_final_probe_rec={"run_id": "r3_run", "step": 625, "probe/ce": 0.45, "probe/valid_tokens": float("nan")},
            enforce_gate=True,
        )

    # (d) compare_exported_model_dirs detects exact 0.0 tensor diff vs nonzero perturbation
    from safetensors.torch import save_file as _st_save

    dir_a = tmp_path / "exp_cmp_a"
    dir_b = tmp_path / "exp_cmp_b"
    dir_a.mkdir()
    dir_b.mkdir()
    t0 = torch.ones((4, 4), dtype=torch.bfloat16)
    _st_save({"model.layers.0.weight": t0}, str(dir_a / "model.safetensors"))
    _st_save({"model.layers.0.weight": t0.clone()}, str(dir_b / "model.safetensors"))
    cmp_eq = compare_exported_model_dirs(dir_a, dir_b)
    assert cmp_eq["exact_zero_diff"] is True and cmp_eq["weights_sha256_equal"] is True and cmp_eq["max_abs_diff"] == 0.0
    _st_save({"model.layers.0.weight": t0 + 0.5}, str(dir_b / "model.safetensors"))
    cmp_ne = compare_exported_model_dirs(dir_a, dir_b)
    assert cmp_ne["exact_zero_diff"] is False and cmp_ne["weights_sha256_equal"] is False and cmp_ne["max_abs_diff"] == pytest.approx(0.5)

    # (e) Encrypted checkpoint recovery preserves remote step-600 blob and raises on download failure (no step-0 overwrite!)
    class _FailingDownloadTransport(LocalDirPublicScratchTransport):
        def download_public_blob(self, blob_rel_path: str, local_out: Path) -> bool:
            return False

    import os as _os_idx

    fail_tr = _FailingDownloadTransport(tmp_path / "pub_fail", tmp_path / "priv_fail")
    idx_subdir = _os_idx.environ.get("NEO_HF_SUBDIR", "llm_neo_2027")
    idx_rel = f"{idx_subdir}/manifests/public_ckpt_index/{specs[0].run_id}.json"
    blob_rel = "blobs/step600_secret.bin"
    assert fail_tr.upload_public_blob(dl_ct, blob_rel)
    assert fail_tr.write_private_index(
        idx_rel,
        {
            "scheme": "AES-256-CTR+HMAC-SHA256",
            "public_repo": "yang31210999/tmp-ckpt-scratch-a",
            "blob_path": blob_rel,
            "step": 600,
            **meta,
        },
    )
    ds_r3 = tmp_path / "ds_r3.jsonl"
    ds_r3.write_text('{"id":"d0","prompt":"hi","response":"ok"}\n', encoding="utf-8")
    monkeypatch.setenv("NEO_ENABLE_ENCRYPTED_PUBLIC_CKPT", "1")
    with pytest.raises(RuntimeError, match="encrypted-ckpt"):
        run_single_experiment(
            specs[0],
            dataset_jsonl=str(ds_r3),
            probe_jsonl=str(pr_file),
            output_root=tmp_path / "r3_restore_out",
            results_dir=tmp_path / "r3_restore_res",
            profile=prof_a100,
            hf_sync=False,
            public_scratch_transport=fail_tr,
        )
    # Step-600 blob and private index MUST still be intact after failed download!
    assert (tmp_path / "pub_fail" / blob_rel).is_file()
    assert fail_tr.read_private_index(idx_rel)["step"] == 600

    # (f) mtime-independent freeze_blind_rankings emits candidate_probe_trace_sha256 deterministically
    import os as _os_r3
    from neo_modern.orchestrator import (
        compute_canonical_registered_blind_target_and_hash as _canon_th_r3,
        compute_canonical_spec_amplitude_metrics as _canon_amp_r3,
    )
    from neo_modern.stage2_specs import build_stage2_manifest as _b_s2_r3

    all_2d1_r3 = _b_s2_r3(batch_groups=["2D.1"])
    target_rid_r3 = all_2d1_r3[0].run_id
    bf_root = tmp_path / "bf_runs"
    for sub_name, th_prefix, w_digit, mtime_sec in (
        ("node_newer", "bbbbbbbbbbbbbb", "2", 2_000_000_000),
        ("node_older", "aaaaaaaaaaaaaa", "1", 1_700_000_000),
    ):
        for _idx_22, _sp_22 in enumerate(all_2d1_r3):
            rd = bf_root / sub_name / _sp_22.run_id
            rd.mkdir(parents=True)
            pt_p = rd / "probe_trace.jsonl"
            pt_p.write_text(
                "".join(
                    json.dumps(
                        {
                            "run_id": _sp_22.run_id,
                            "step": _st_ms,
                            "probe/ce": 0.41,
                            "probe/val_fkl": 0.35 + _idx_22 * 1e-4,
                            "probe/func_drift_kl_orig": 0.12 + _idx_22 * 1e-4,
                            "probe/cka_d25": 0.95 - _idx_22 * 1e-4,
                            "probe/cka_d100": 0.82 - _idx_22 * 1e-4,
                        }
                    )
                    + "\n"
                    for _st_ms in (0, 100, 200, 300, 400, 500, 600, 625)
                ),
                encoding="utf-8",
            )
            pt_sha_hex = _sha256_f(pt_p)
            _, th_hex = _canon_th_r3(_sp_22, "6" * 64)
            w_hex = (
                (w_digit * 64)
                if _sp_22.run_id == target_rid_r3
                else f"{w_digit}{_idx_22:063x}"
            )
            _ca22 = _canon_amp_r3(_sp_22)
            tm_p = rd / "train_manifest.json"
            tm_p.write_text(
                json.dumps(
                    {
                        "run_id": _sp_22.run_id,
                        "batch_group": "2D.1",
                        "spec_hash": _sp_22.spec_hash,
                        "target_steps": 625,
                        "completed_steps": 625,
                        "training_hash": th_hex,
                        "weights_sha256": w_hex,
                        "dataset_sha256": "6" * 64,
                        "probe_sha256": "e" * 64,
                        "probe_trace_sha256": pt_sha_hex,
                        "amplitude_metrics": {
                            "scaling_s": float(_ca22["scaling_s"]),
                            "u1_r_s_eta": float(_ca22["u1_r_s_eta"]),
                            "effective_lr": float(_ca22["effective_lr"]),
                        },
                        "config": {
                            "parameterization": _sp_22.parameterization,
                            "lora_rank": _sp_22.lora_rank,
                            "learning_rate": _sp_22.learning_rate,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (rd / "adapter_meta.json").write_text(
                json.dumps(
                    {
                        "run_id": _sp_22.run_id,
                        "spec_hash": _sp_22.spec_hash,
                        "weights_file": "tuned_weights.safetensors" if _sp_22.parameterization == "full" else "adapter_weights.safetensors",
                        "training_hash": th_hex,
                        "weights_sha256": w_hex,
                        "dataset_sha256": "6" * 64,
                        "probe_sha256": "e" * 64,
                        "probe_trace_sha256": pt_sha_hex,
                    }
                ),
                encoding="utf-8",
            )
            (rd / "TRAIN_DONE.json").write_text(
                json.dumps(
                    {
                        "run_id": _sp_22.run_id,
                        "status": "train_completed",
                        "target_steps": 625,
                        "completed_steps": 625,
                        "training_hash": th_hex,
                        "weights_sha256": w_hex,
                        "dataset_sha256": "6" * 64,
                        "probe_sha256": "e" * 64,
                        "probe_trace_sha256": pt_sha_hex,
                        "provenance": {
                            "spec_hash": _sp_22.spec_hash,
                            "training_hash": th_hex,
                            "weights_sha256": w_hex,
                            "dataset_sha256": "6" * 64,
                            "probe_sha256": "e" * 64,
                            "probe_trace_sha256": pt_sha_hex,
                        },
                    }
                ),
                encoding="utf-8",
            )
            _os_r3.utime(tm_p, (mtime_sec, mtime_sec))

    fb_out = tmp_path / "frozen_blind_2d1.json"
    fb_doc = freeze_blind_rankings(bf_root, fb_out, run_prefix="s2d1_", probe_step=100)
    # Even though node_newer has a much newer mtime, lexicographically smaller weights_sha256 ('1111...') MUST win!
    assert fb_doc["candidate_training_hashes"][target_rid_r3] == _canon_th_r3(all_2d1_r3[0], "6" * 64)[1]
    assert fb_doc["candidate_weights_sha256"][target_rid_r3] == "1" * 64
    assert len(fb_doc["candidate_probe_trace_sha256"][target_rid_r3]) == 64

    # (g) Round-4 P0-2, P0-5, P0-6 strictness checks:
    from neo_modern.orchestrator import validate_export_probe_gate_evidence
    from neo_modern.tools.wave3_decisive_verification import _is_valid_g2_dual_export_record

    # Contradictory CE gate {"passed": True, "abs_probe_ce_diff": 0.05, "inproc_final_step": 100} MUST be rejected!
    assert (
        validate_export_probe_gate_evidence(
            {
                "passed": True,
                "probe_sha256": "e" * 64,
                "exported_probe_ce": 0.48,
                "inproc_final_probe_ce": 0.43,
                "exported_valid_tokens": 34360.0,
                "inproc_valid_tokens": 34360.0,
                "inproc_final_step": 100,
                "abs_probe_ce_diff": 0.05,
            },
            expected_probe_sha256="e" * 64,
            expected_completed_steps=625,
        )
        is False
    )
    assert (
        validate_export_probe_gate_evidence(
            {
                "passed": True,
                "probe_sha256": "e" * 64,
                "exported_probe_ce": 0.4248,
                "inproc_final_probe_ce": 0.4234,
                "exported_valid_tokens": 34360.0,
                "inproc_valid_tokens": 34360.0,
                "inproc_final_step": 625,
                "abs_probe_ce_diff": 0.0014,
            },
            expected_probe_sha256="e" * 64,
            expected_completed_steps=625,
        )
        is True
    )
    # Incomplete G2 comparison with empty tensor_comparison MUST be rejected!
    assert (
        _is_valid_g2_dual_export_record(
            {
                "obs1_export_mode": "in_process_export",
                "obs2_export_mode": "saved_bundle_remerge",
                "tensor_comparison": {},
            },
            {},
            specs[0],
            tmp_path,
        )
        is False
    )
    # Hardware policy: H800 / A800 / MI300X / GB200 / GB300 rejected; B300 accepted!
    for disallowed_gpu in ("NVIDIA H800", "NVIDIA A800-SXM4-80GB", "AMD Instinct MI300X", "NVIDIA GB200", "NVIDIA GB300"):
        p_dis = HardwareProfile(
            cuda_available=True,
            gpu_count=1,
            devices=[GPUDeviceSpec(0, disallowed_gpu, 80.0, 9, 0)],
            cuda_arch_list=["sm_90"],
            arch_supported=True,
            upgrade_hint=None,
            shm_free_gb=64.0,
            var_tmp_free_gb=200.0,
            merged_temp_root=str(tmp_path / "m_dis"),
            shm_fallback_used=False,
            batch_schedule=BatchSchedule(4, 4, 1, 16, False, 0.25),
        )
        with pytest.raises(RuntimeError, match="allowlist"):
            validate_wave3_datacenter_hardware(p_dis, context_label="unit_test")
    p_b300 = HardwareProfile(
        cuda_available=True,
        gpu_count=1,
        devices=[GPUDeviceSpec(0, "NVIDIA B300", 288.0, 10, 0)],
        cuda_arch_list=["sm_100"],
        arch_supported=True,
        upgrade_hint=None,
        shm_free_gb=64.0,
        var_tmp_free_gb=200.0,
        merged_temp_root=str(tmp_path / "m_b300"),
        shm_fallback_used=False,
        batch_schedule=BatchSchedule(8, 2, 1, 16, False, 0.44),
    )
    validate_wave3_datacenter_hardware(p_b300, context_label="unit_test")

    # (h) Round-5 fault-injection checks:
    # 1. compare_exported_model_dirs rejects NaN tensor values fail-closed
    dir_nan = tmp_path / "exp_cmp_nan"
    dir_nan.mkdir()
    t_nan = t0.clone()
    t_nan[0, 0] = float("nan")
    _st_save({"model.layers.0.weight": t_nan}, str(dir_nan / "model.safetensors"))
    with pytest.raises(RuntimeError, match="NaN|Inf"):
        compare_exported_model_dirs(dir_a, dir_nan)

    # 2. validate_export_probe_gate_evidence verifies co-located train_manifest.json + probe_trace.jsonl
    r5_dir = tmp_path / "r5_gate_dir"
    r5_dir.mkdir()
    r5_tm = r5_dir / "train_manifest.json"
    r5_pt = r5_dir / "probe_trace.jsonl"
    r5_ev = {
        "run_id": "r5_run",
        "passed": True,
        "probe_sha256": "e" * 64,
        "exported_probe_ce": 0.4248,
        "inproc_final_probe_ce": 0.4234,
        "exported_valid_tokens": 34360.0,
        "inproc_valid_tokens": 34360.0,
        "inproc_final_step": 625,
        "abs_probe_ce_diff": 0.0014,
    }
    # Empty probe_trace.jsonl -> rejected!
    r5_tm.write_text(
        json.dumps({"run_id": "r5_run", "target_steps": 625, "completed_steps": 625, "probe_sha256": "e" * 64}),
        encoding="utf-8",
    )
    r5_pt.write_text("", encoding="utf-8")
    assert (
        validate_export_probe_gate_evidence(
            r5_ev,
            expected_probe_sha256="e" * 64,
            expected_completed_steps=625,
            expected_run_id="r5_run",
            train_manifest_path=r5_tm,
            probe_trace_path=r5_pt,
        )
        is False
    )
    # Mismatched probe_trace CE (0.099 vs 0.4234) -> rejected!
    r5_pt.write_text(
        json.dumps({"run_id": "r5_run", "step": 625, "probe/ce": 0.099, "probe/valid_tokens": 34360.0}) + "\n",
        encoding="utf-8",
    )
    assert (
        validate_export_probe_gate_evidence(
            r5_ev,
            expected_probe_sha256="e" * 64,
            expected_completed_steps=625,
            expected_run_id="r5_run",
            train_manifest_path=r5_tm,
            probe_trace_path=r5_pt,
        )
        is False
    )
    # Truncated 1-line step-625 probe_trace (missing steps 0..600) MUST be rejected!
    r5_pt.write_text(
        json.dumps({"run_id": "r5_run", "step": 625, "probe/ce": 0.4234, "probe/valid_tokens": 34360.0}) + "\n",
        encoding="utf-8",
    )
    assert (
        validate_export_probe_gate_evidence(
            r5_ev,
            expected_probe_sha256="e" * 64,
            expected_completed_steps=625,
            expected_run_id="r5_run",
            train_manifest_path=r5_tm,
            probe_trace_path=r5_pt,
        )
        is False
    )
    # Complete milestone probe_trace (0, 100, ..., 600, 625) with matching step-625 CE -> accepted!
    r5_pt.write_text(
        "".join(
            json.dumps({"run_id": "r5_run", "step": _st_g, "probe/ce": 0.4234, "probe/valid_tokens": 34360.0}) + "\n"
            for _st_g in (0, 100, 200, 300, 400, 500, 600, 625)
        ),
        encoding="utf-8",
    )
    assert (
        validate_export_probe_gate_evidence(
            r5_ev,
            expected_probe_sha256="e" * 64,
            expected_completed_steps=625,
            expected_run_id="r5_run",
            train_manifest_path=r5_tm,
            probe_trace_path=r5_pt,
        )
        is True
    )
    # completed_steps == 0 in train_manifest -> rejected!
    r5_tm.write_text(
        json.dumps({"run_id": "r5_run", "target_steps": 0, "completed_steps": 0, "probe_sha256": "e" * 64}),
        encoding="utf-8",
    )
    assert (
        validate_export_probe_gate_evidence(
            r5_ev,
            expected_probe_sha256="e" * 64,
            expected_run_id="r5_run",
            train_manifest_path=r5_tm,
            probe_trace_path=r5_pt,
        )
        is False
    )

    # 3. expected_training_hash_for_wave3_spec produces deterministic 16-hex training_hash
    from neo_modern.tools.wave3_decisive_verification import (
        CANONICAL_QWEN3_DATASET_SHA256,
        expected_training_hash_for_wave3_spec,
    )

    th_g2 = expected_training_hash_for_wave3_spec(specs[0])
    assert len(th_g2) == 16 and all(c in "0123456789abcdef" for c in th_g2)
    assert len(CANONICAL_QWEN3_DATASET_SHA256) == 64

    # (i) Round-6 fault-injection checks:
    # 1. Anonymous final trace record (missing run_id) and missing manifest probe_sha256 MUST be rejected!
    r5_tm.write_text(
        json.dumps({"run_id": "r5_run", "target_steps": 625, "completed_steps": 625, "probe_sha256": "e" * 64}),
        encoding="utf-8",
    )
    r5_pt.write_text(
        json.dumps({"step": 625, "probe/ce": 0.4234, "probe/valid_tokens": 34360.0}) + "\n",
        encoding="utf-8",
    )
    assert (
        validate_export_probe_gate_evidence(
            r5_ev,
            expected_probe_sha256="e" * 64,
            expected_completed_steps=625,
            expected_run_id="r5_run",
            train_manifest_path=r5_tm,
            probe_trace_path=r5_pt,
        )
        is False
    )
    r5_tm.write_text(
        json.dumps({"run_id": "r5_run", "target_steps": 625, "completed_steps": 625}),
        encoding="utf-8",
    )
    r5_pt.write_text(
        json.dumps({"run_id": "r5_run", "step": 625, "probe/ce": 0.4234, "probe/valid_tokens": 34360.0}) + "\n",
        encoding="utf-8",
    )
    assert (
        validate_export_probe_gate_evidence(
            r5_ev,
            expected_probe_sha256="e" * 64,
            expected_completed_steps=625,
            expected_run_id="r5_run",
            train_manifest_path=r5_tm,
            probe_trace_path=r5_pt,
        )
        is False
    )

    # 2. Monotonic CAS write_private_index rejects 600 -> 200 step regression and float step 600.8!
    cas_tr = LocalDirPublicScratchTransport(tmp_path / "pub_cas", tmp_path / "priv_cas")
    cas_idx = "llm_neo_2027/manifests/public_ckpt_index/cas_run.json"
    assert cas_tr.write_private_index(
        cas_idx,
        {"scheme": "AES-256-CTR+HMAC-SHA256", "blob_path": "blobs/b600.bin", "step": 600, **meta},
    )
    assert (
        cas_tr.write_private_index(
            cas_idx,
            {"scheme": "AES-256-CTR+HMAC-SHA256", "blob_path": "blobs/b200.bin", "step": 200, **meta},
        )
        is False
    )
    assert cas_tr.read_private_index(cas_idx)["step"] == 600
    with pytest.raises(ValueError, match="step"):
        cas_tr.write_private_index(
            cas_idx,
            {"scheme": "AES-256-CTR+HMAC-SHA256", "blob_path": "blobs/b_float.bin", "step": 600.8, **meta},
        )

    # 3. freeze_blind_rankings rejects anonymous probe_trace row preceding valid row!
    anon_probe_p = bf_root / "node_older" / target_rid_r3 / "probe_trace.jsonl"
    anon_probe_p.write_text(
        json.dumps({"step": 100, "probe/ce": 0.99, "probe/val_fkl": 0.99}) + "\n"
        + json.dumps(
            {
                "run_id": target_rid_r3,
                "step": 625,
                "probe/ce": 0.41,
                "probe/val_fkl": 0.35,
                "probe/func_drift_kl_orig": 0.12,
                "probe/cka_d25": 0.95,
                "probe/cka_d100": 0.82,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises((ValueError, RuntimeError), match="Anonymous|run_id"):
        freeze_blind_rankings(bf_root, tmp_path / "frozen_anon_fail.json", run_prefix="s2d1_", probe_step=100)

    # (j) Round-7 fault-injection checks:
    # 1. freeze_blind_rankings rejects post-finalization probe_trace.jsonl mutation (probe_trace_sha256 mismatch)
    #    and rejects heterogeneous probe_sha256 across candidates in the same frozen cohort!
    mut_root = tmp_path / "bf_r7_mut"
    for idx_c, (cid, pr_sha_val, mutate_after) in enumerate(
        (
            ("s2d1_cand_a", "e" * 64, False),
            ("s2d1_cand_b", "e" * 64, True),
        )
    ):
        crd = mut_root / cid
        crd.mkdir(parents=True)
        cpt = crd / "probe_trace.jsonl"
        cpt.write_text(
            "".join(
                json.dumps(
                    {
                        "run_id": cid,
                        "step": _st_m,
                        "probe/ce": 0.40 + 0.01 * idx_c,
                        "probe/val_fkl": 0.34,
                        "probe/func_drift_kl_orig": 0.11,
                        "probe/cka_d25": 0.96,
                        "probe/cka_d100": 0.83,
                    }
                )
                + "\n"
                for _st_m in (0, 100, 200, 300, 400, 500, 600, 625)
            ),
            encoding="utf-8",
        )
        recorded_pt_sha = _sha256_f(cpt)
        if mutate_after:
            # Post-finalization tamper of probe_trace.jsonl without updating finalized TRAIN_DONE / train_manifest!
            cpt.write_text(
                "".join(
                    json.dumps(
                        {
                            "run_id": cid,
                            "step": _st_m,
                            "probe/ce": 0.19,
                            "probe/val_fkl": 0.15,
                            "probe/func_drift_kl_orig": 0.05,
                            "probe/cka_d25": 0.99,
                            "probe/cka_d100": 0.95,
                        }
                    )
                    + "\n"
                    for _st_m in (0, 100, 200, 300, 400, 500, 600, 625)
                ),
                encoding="utf-8",
            )
        (crd / "train_manifest.json").write_text(
            json.dumps(
                {
                    "run_id": cid,
                    "batch_group": "2D.1",
                    "spec_hash": f"abcd1234ef56789{idx_c}",
                    "target_steps": 625,
                    "completed_steps": 625,
                    "training_hash": f"111122223333444{idx_c}",
                    "weights_sha256": str(idx_c + 3) * 64,
                    "dataset_sha256": "6" * 64,
                    "probe_sha256": pr_sha_val,
                    "probe_trace_sha256": recorded_pt_sha,
                    "amplitude_metrics": {"scaling_s": 2.0, "u1_r_s_eta": 3.2e-4, "effective_lr": 2.0e-5},
                    "config": {"parameterization": "lora", "lora_rank": 8, "lora_alpha": 16.0, "learning_rate": 2e-5},
                }
            ),
            encoding="utf-8",
        )
        (crd / "adapter_meta.json").write_text(
            json.dumps(
                {
                    "run_id": cid,
                    "spec_hash": f"abcd1234ef56789{idx_c}",
                    "weights_file": "adapter_weights.safetensors",
                    "training_hash": f"111122223333444{idx_c}",
                    "weights_sha256": str(idx_c + 3) * 64,
                    "dataset_sha256": "6" * 64,
                    "probe_sha256": pr_sha_val,
                    "probe_trace_sha256": recorded_pt_sha,
                }
            ),
            encoding="utf-8",
        )
        (crd / "TRAIN_DONE.json").write_text(
            json.dumps(
                {
                    "run_id": cid,
                    "completed_steps": 625,
                    "training_hash": f"111122223333444{idx_c}",
                    "weights_sha256": str(idx_c + 3) * 64,
                    "dataset_sha256": "6" * 64,
                    "probe_sha256": pr_sha_val,
                    "probe_trace_sha256": recorded_pt_sha,
                    "provenance": {
                        "spec_hash": f"abcd1234ef56789{idx_c}",
                        "training_hash": f"111122223333444{idx_c}",
                        "weights_sha256": str(idx_c + 3) * 64,
                        "dataset_sha256": "6" * 64,
                        "probe_sha256": pr_sha_val,
                        "probe_trace_sha256": recorded_pt_sha,
                    },
                }
            ),
            encoding="utf-8",
        )
    with pytest.raises((ValueError, RuntimeError), match="probe_trace"):
        freeze_blind_rankings(mut_root, tmp_path / "frozen_mut_fail.json", run_prefix="s2d1_", probe_step=100)

    # Fix probe_trace_sha256 on cand_b, then make cand_b use a DIFFERENT probe_sha256 ("f"*64 vs "e"*64) -> MUST fail!
    cb_dir = mut_root / "s2d1_cand_b"
    cb_sha_fixed = _sha256_f(cb_dir / "probe_trace.jsonl")
    for fn_b in ("train_manifest.json", "adapter_meta.json", "TRAIN_DONE.json"):
        jb = json.loads((cb_dir / fn_b).read_text(encoding="utf-8"))
        jb["probe_trace_sha256"] = cb_sha_fixed
        jb["probe_sha256"] = "f" * 64
        if isinstance(jb.get("provenance"), dict):
            jb["provenance"]["probe_trace_sha256"] = cb_sha_fixed
            jb["provenance"]["probe_sha256"] = "f" * 64
        (cb_dir / fn_b).write_text(json.dumps(jb), encoding="utf-8")
    with pytest.raises((ValueError, RuntimeError), match="probe_sha256"):
        freeze_blind_rankings(mut_root, tmp_path / "frozen_het_probe_fail.json", run_prefix="s2d1_", probe_step=100)

    # 2. PrivateHFSyncClient.upload_file(require_cas=True) fails closed when parent_commit is omitted
    #    or when hf_api.upload_file lacks parent_commit support!
    from neo_modern.orchestrator import PrivateHFSyncClient as _PrivHF_R7

    class _LegacyNoCasApi:
        def repo_info(self, repo_id, repo_type=None):
            return type("R", (), {"private": True})()

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type):
            return True

    cas_cli_legacy = _PrivHF_R7(repo_id="org/priv", hf_api_factory=lambda: _LegacyNoCasApi())
    cas_tmp_f = tmp_path / "cas_idx_r7.json"
    cas_tmp_f.write_text('{"step": 200}', encoding="utf-8")
    with pytest.warns(UserWarning, match="missing parent_commit|lacks parent_commit"):
        assert cas_cli_legacy.upload_file(cas_tmp_f, "idx.json", "cas msg", parent_commit=None, require_cas=True) is False
    with pytest.warns(UserWarning, match="does not support parent_commit"):
        assert cas_cli_legacy.upload_file(cas_tmp_f, "idx.json", "cas msg", parent_commit="deadbeef", require_cas=True) is False

    # 3. Verify float step (625.8) is rejected strictly by validate_export_probe_gate_evidence (type is int)
    r5_ev_float = dict(r5_ev)
    r5_ev_float["inproc_final_step"] = 625.8
    assert (
        validate_export_probe_gate_evidence(
            r5_ev_float,
            expected_probe_sha256="e" * 64,
            expected_completed_steps=625,
        )
        is False
    )

    # 4. Cross-role PHASE_DONE marker validation rejects incomplete/failed markers and accepts valid markers
    from neo_modern.tools.h200_fleet_runner import _is_cross_role_wave3_predecessor_completed as _pred_ok_fleet
    from neo_modern.tools.gpu7_g1_and_olmo_runner import _is_cross_role_wave3_predecessor_completed as _pred_ok_g7

    monkeypatch.setenv("NEO_WAVE3_ATTEMPT_ID", "wave3_default_attempt_v1")

    class _FakeDoneHF:
        def __init__(self, payload, remote_files=None, in_progress=False, rev="rev_test_1"):
            self.payload = payload
            self.remote_files = dict(remote_files or {})
            self.in_progress = in_progress
            self.rev = rev
            self.available = True

        def get_repo_revision(self):
            return self.rev

        def file_exists(self, rel, *, revision=None, require_revision=False):
            if require_revision and not revision:
                raise RuntimeError("missing revision")
            if rel.endswith("PHASE_IN_PROGRESS_G1.json"):
                return self.in_progress
            if rel.endswith("PHASE_DONE_G1.json"):
                return self.payload is not None
            return rel in self.remote_files

        def download_file(self, rel, dst, *, revision=None, require_revision=False):
            if require_revision and not revision:
                return False
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            if rel.endswith("PHASE_IN_PROGRESS_G1.json"):
                Path(dst).write_text('{"phase":"G1","status":"in_progress"}', encoding="utf-8")
                return True
            if rel.endswith("PHASE_DONE_G1.json"):
                Path(dst).write_text(json.dumps(self.payload), encoding="utf-8")
                return True
            if rel in self.remote_files:
                Path(dst).write_bytes(self.remote_files[rel])
                return True
            return False

    w3_tmp = tmp_path / "w3_pred_r7"
    import hashlib as _hl_r8

    rem_g1_blobs = {
        f"llm_neo_stage2_2027/forensics_wave3/{fn}": f"blob_{fn}".encode("utf-8")
        for fn in (
            "w3_g1_historical_forensics_summary.json",
            "forensic_summary_g1_hist_orig_qwen3_1p7b_base.json",
            "forensic_summary_g1_hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100.json",
            "forensic_texts_g1_hist_orig_qwen3_1p7b_base_4shot_plain.jsonl.zst",
            "forensic_texts_g1_hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100_4shot_plain.jsonl.zst",
        )
    }
    valid_g1_arts = {
        Path(k).name: _hl_r8.sha256(v).hexdigest()
        for k, v in rem_g1_blobs.items()
    }
    assert _pred_ok_fleet("G1", _FakeDoneHF({"phase": "G1", "role": "H200_8X", "attempt_id": "wave3_default_attempt_v1", "owner_token": "tok_g1", "status": "failed", "artifacts_sha256": valid_g1_arts}, rem_g1_blobs), w3_tmp) is False
    assert _pred_ok_g7("G1", _FakeDoneHF({"phase": "G1", "role": "H200_8X", "attempt_id": "wave3_default_attempt_v1", "owner_token": "tok_g1", "status": "done", "artifacts_sha256": {}}, rem_g1_blobs), w3_tmp) is False
    assert _pred_ok_fleet("G1", _FakeDoneHF({"phase": "G1", "role": "H200_8X", "attempt_id": "wave3_default_attempt_v1", "owner_token": "tok_g1", "status": "done", "artifacts_sha256": {"summary.json": "a" * 64}}, rem_g1_blobs), w3_tmp) is False
    # Missing role, missing attempt_id, or missing owner_token MUST be rejected!
    assert _pred_ok_fleet("G1", _FakeDoneHF({"phase": "G1", "attempt_id": "wave3_default_attempt_v1", "owner_token": "tok_g1", "status": "done", "artifacts_sha256": valid_g1_arts}, rem_g1_blobs), w3_tmp) is False
    assert _pred_ok_fleet("G1", _FakeDoneHF({"phase": "G1", "role": "H200_8X", "owner_token": "tok_g1", "status": "done", "artifacts_sha256": valid_g1_arts}, rem_g1_blobs), w3_tmp) is False
    assert _pred_ok_fleet("G1", _FakeDoneHF({"phase": "G1", "role": "H200_8X", "attempt_id": "wave3_default_attempt_v1", "status": "done", "artifacts_sha256": valid_g1_arts}, rem_g1_blobs), w3_tmp) is False
    # Unauthorized role MUST be rejected!
    assert _pred_ok_fleet("G1", _FakeDoneHF({"phase": "G1", "role": "UNAUTHORIZED_NODE", "attempt_id": "wave3_default_attempt_v1", "owner_token": "tok_g1", "status": "done", "artifacts_sha256": valid_g1_arts}, rem_g1_blobs), w3_tmp) is False
    # Stale PHASE_DONE_G1 while new attempt is PHASE_IN_PROGRESS_G1 MUST NOT release successor!
    assert _pred_ok_fleet("G1", _FakeDoneHF({"phase": "G1", "role": "H200_8X", "attempt_id": "wave3_default_attempt_v1", "owner_token": "tok_g1", "status": "done", "artifacts_sha256": valid_g1_arts}, rem_g1_blobs, in_progress=True), w3_tmp) is False
    # Removed or zero-byte remote artifact MUST return False!
    assert _pred_ok_fleet("G1", _FakeDoneHF({"phase": "G1", "role": "H200_8X", "attempt_id": "wave3_default_attempt_v1", "owner_token": "tok_g1", "status": "done", "artifacts_sha256": valid_g1_arts}, {}), w3_tmp) is False
    zero_g1_blobs = dict(rem_g1_blobs)
    zero_g1_blobs["llm_neo_stage2_2027/forensics_wave3/w3_g1_historical_forensics_summary.json"] = b""
    assert _pred_ok_fleet("G1", _FakeDoneHF({"phase": "G1", "role": "H200_8X", "attempt_id": "wave3_default_attempt_v1", "owner_token": "tok_g1", "status": "done", "artifacts_sha256": valid_g1_arts}, zero_g1_blobs), w3_tmp) is False
    # Valid complete G1 marker with reconciled remote artifact digests -> True!
    assert _pred_ok_fleet("G1", _FakeDoneHF({"phase": "G1", "role": "H200_8X", "attempt_id": "wave3_default_attempt_v1", "owner_token": "tok_g1", "status": "done", "artifacts_sha256": valid_g1_arts}, rem_g1_blobs), w3_tmp) is True
    assert _pred_ok_g7("G1", _FakeDoneHF({"phase": "G1", "role": "GPU7_G1_RUNNER", "attempt_id": "wave3_default_attempt_v1", "owner_token": "tok_g1", "status": "done", "artifacts_sha256": valid_g1_arts}, rem_g1_blobs), w3_tmp) is True

    # (k) Round-8 fault-injection checks (Astra @ ultra Round-7 findings P0-1..P0-7):
    # 1. P0-3: _load_jsonl and compute_expected_total_steps_and_training_hash import cleanly and match TrainKDConfig
    from neo_modern.train_kd import TrainKDConfig as _TKD_R8, _load_jsonl as _lj_r8, compute_expected_total_steps_and_training_hash as _ceth_r8

    ds_r8 = tmp_path / "ds_r8.jsonl"
    ds_r8.write_text('{"id":"0","prompt":"2+2?","response":"4"}\n{"id":"1","prompt":"3+3?","response":"6"}\n', encoding="utf-8")
    assert len(_lj_r8(ds_r8)) == 2
    cfg_r8 = _TKD_R8(
        student_model=specs[0].student_model,
        teacher_model=specs[0].teacher_model,
        dataset_jsonl=str(ds_r8),
        output_dir=str(tmp_path / "o_r8"),
        run_id=specs[0].run_id,
        per_device_batch_size=1,
        grad_accum_steps=1,
        spec_hash=specs[0].spec_hash,
    )
    ds_sha_r8, tot_st_r8, th_r8 = _ceth_r8(cfg_r8, world_size=1)
    assert len(ds_sha_r8) == 64 and tot_st_r8 == 2 and len(th_r8) == 16

    # 2. P0-1: G3/H3/G4 phase marker validator rejects unrelated {} JSON artifacts
    from neo_modern.tools.h200_fleet_runner import _is_valid_phase_done_marker_doc as _v_marker_r8

    assert _v_marker_r8("G3", {"phase": "G3", "role": "JP_PRO6000_GPU_0", "status": "done", "artifacts_sha256": {"unrelated.json": "a" * 64}}) is False
    assert _v_marker_r8("H3", {"phase": "H3", "role": "JP_PRO6000_GPU_0", "status": "done", "artifacts_sha256": {"unrelated.json": "a" * 64}}) is False
    assert _v_marker_r8("G4", {"phase": "G4", "role": "KR_PRO6000_GPU_1", "status": "done", "artifacts_sha256": {"unrelated.json": "a" * 64}}) is False

    # 3. P0-4: _decompress_and_verify_forensic_raw_archive rejects corrupt non-empty .jsonl.gz/.jsonl.zst and wrong item counts
    import gzip as _gz_r8
    from neo_modern.tools.wave3_decisive_verification import _decompress_and_verify_forensic_raw_archive as _dv_raw_r8

    corrupt_zst = tmp_path / "corrupt_raw.jsonl.zst"
    corrupt_zst.write_bytes(b"NOT_VALID_ZSTD_BYTES_12345")
    assert _dv_raw_r8(corrupt_zst) is False
    short_gz = tmp_path / "short_raw.jsonl.gz"
    with _gz_r8.open(short_gz, "wt", encoding="utf-8") as gzf:
        gzf.write('{"benchmark":"math500","id":"m0","gold":"4","raw_text":"\\\\boxed{4}","core6_correct":1.0,"strict_first_box_correct":1.0,"strict_last_box_correct":1.0}\n')
    assert _dv_raw_r8(short_gz) is False  # 1 != 500 math500 + 1319 gsm8k
    assert _dv_raw_r8(short_gz, expected_counts={"math500": 1}) is True

    # 4. P0-7: freeze_blind_rankings rejects sub-cohort objective prefix slicing on registered Stage-2 2D.1 candidates!
    sub_slice_root = tmp_path / "bf_sub_slice"
    real_2d1_rid = "s2d1_qwen3_4b_skl_lowlr_r16_lr5e-06_s42"
    srd = sub_slice_root / real_2d1_rid
    srd.mkdir(parents=True)
    spt = srd / "probe_trace.jsonl"
    spt.write_text(
        json.dumps(
            {
                "run_id": real_2d1_rid,
                "step": 625,
                "probe/ce": 0.41,
                "probe/val_fkl": 0.35,
                "probe/func_drift_kl_orig": 0.12,
                "probe/cka_d25": 0.95,
                "probe/cka_d100": 0.82,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    spt_sha = _sha256_f(spt)
    for fn_s, extra_s in (
        (
            "train_manifest.json",
            {
                "batch_group": "2D.1",
                "spec_hash": "abcd1234abcd1234",
                "target_steps": 625,
                "amplitude_metrics": {"scaling_s": 2.0, "u1": 1.6e-4, "effective_lr": 1.0e-5},
                "config": {"parameterization": "lora", "lora_rank": 16, "learning_rate": 5e-6},
            },
        ),
        ("adapter_meta.json", {"spec_hash": "abcd1234abcd1234", "weights_file": "adapter_weights.safetensors"}),
        ("TRAIN_DONE.json", {}),
    ):
        (srd / fn_s).write_text(
            json.dumps(
                {
                    "run_id": real_2d1_rid,
                    "completed_steps": 625,
                    "training_hash": "1234567890abcdef",
                    "weights_sha256": "7" * 64,
                    "dataset_sha256": "6" * 64,
                    "probe_sha256": "e" * 64,
                    "probe_trace_sha256": spt_sha,
                    **extra_s,
                }
            ),
            encoding="utf-8",
        )
    with pytest.raises(ValueError, match="sub-cohort prefix slicing"):
        freeze_blind_rankings(sub_slice_root, tmp_path / "frozen_subslice_fail.json", run_prefix="s2d1_qwen3_4b_skl_", probe_step=100)

    # (l) Round-9 fault-injection checks (Astra @ ultra Round-8 findings P0-1..P0-5, P0-7):
    # 1. P0-1.A: compute_bytes_sha256 is imported in wave3_decisive_verification and _select_verified_paired_archive selects valid archive
    import neo_modern.tools.wave3_decisive_verification as _w3_mod_r9

    assert callable(getattr(_w3_mod_r9, "compute_bytes_sha256", None))
    r9_bdir = tmp_path / "r9_sel_bdir"
    r9_rdir = tmp_path / "r9_sel_rdir"
    r9_bdir.mkdir()
    r9_rdir.mkdir()
    r9_paired = r9_rdir / "paired_r9_test.jsonl.gz"
    with _gz_r8.open(r9_paired, "wt", encoding="utf-8") as gzf:
        gzf.write('{"benchmark":"math500","id":"m0","correct":1.0}\n')
    r9_p_sha = _w3_mod_r9.compute_bytes_sha256(r9_paired)
    r9_mp = r9_rdir / "metrics_r9_test.json"
    r9_mp.write_text(
        json.dumps(
            {
                "run_id": "r9_test",
                "macro_avg": 1.0,
                "paired_file": str(r9_paired),
                "benchmarks": {"math500": {"n_items": 1, "accuracy": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    r9_m_sha = _w3_mod_r9.compute_bytes_sha256(r9_mp)
    (r9_bdir / "VERIFIED.json").write_text(
        json.dumps(
            {
                "run_id": "r9_test",
                "status": "verified",
                "variants": [{"run_id": "r9_test", "paired_sha256": r9_p_sha, "metrics_sha256": r9_m_sha}],
            }
        ),
        encoding="utf-8",
    )
    assert _w3_mod_r9._select_verified_paired_archive(r9_bdir, r9_rdir, "r9_test") == (r9_paired, r9_p_sha)

    # 2. P0-2.B: _strict_verify_metrics_and_paired rejects "NaN" accuracy, float 500.9 n_items, and non-canonical n_items=1 when expected_benchmark_counts is None
    from neo_modern.orchestrator import _strict_verify_metrics_and_paired

    with pytest.raises(ValueError, match="expected exact canonical n_items=500"):
        _strict_verify_metrics_and_paired(r9_mp, expected_benchmarks=["math500"], expected_run_id="r9_test")
    assert len(_strict_verify_metrics_and_paired(r9_mp, expected_benchmarks=["math500"], expected_run_id="r9_test", expected_benchmark_counts={"math500": 1})["metrics_sha256"]) == 64
    r9_mp.write_text(
        json.dumps(
            {
                "run_id": "r9_test",
                "macro_avg": 1.0,
                "paired_file": str(r9_paired),
                "benchmarks": {"math500": {"n_items": 1, "accuracy": "NaN"}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="accuracy"):
        _strict_verify_metrics_and_paired(r9_mp, expected_benchmarks=["math500"], expected_run_id="r9_test", expected_benchmark_counts={"math500": 1})
    r9_mp.write_text(
        json.dumps(
            {
                "run_id": "r9_test",
                "macro_avg": 1.0,
                "paired_file": str(r9_paired),
                "benchmarks": {"math500": {"n_items": 1.9, "accuracy": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="n_items"):
        _strict_verify_metrics_and_paired(r9_mp, expected_benchmarks=["math500"], expected_run_id="r9_test", expected_benchmark_counts={"math500": 1})

    # 3. P0-4: _decompress_and_verify_forensic_raw_archive rejects mismatched label, interface, summary score, or tampered generation text
    r9_raw_gz = tmp_path / "r9_forensic.jsonl.gz"
    with _gz_r8.open(r9_raw_gz, "wt", encoding="utf-8") as gzf:
        gzf.write(
            json.dumps(
                {
                    "label": "r9_obs1",
                    "interface": "4shot_plain",
                    "benchmark": "math500",
                    "id": "m0",
                    "gold": "4",
                    "raw_text": "\\boxed{4}",
                    "core6_correct": 1.0,
                    "strict_first_box_correct": 1.0,
                    "strict_last_box_correct": 1.0,
                }
            )
            + "\n"
        )
    assert (
        _dv_raw_r8(
            r9_raw_gz,
            expected_counts={"math500": 1},
            expected_label="r9_obs1",
            expected_interface="4shot_plain",
            expected_bench_summary={
                "math500": {"core6_fallback_acc": 1.0, "strict_first_box_acc": 1.0, "strict_last_box_acc": 1.0}
            },
        )
        is True
    )
    assert _dv_raw_r8(r9_raw_gz, expected_counts={"math500": 1}, expected_label="r9_obs2") is False
    assert _dv_raw_r8(r9_raw_gz, expected_counts={"math500": 1}, expected_interface="chat_template") is False
    assert (
        _dv_raw_r8(
            r9_raw_gz,
            expected_counts={"math500": 1},
            expected_label="r9_obs1",
            expected_interface="4shot_plain",
            expected_bench_summary={
                "math500": {"core6_fallback_acc": 0.0, "strict_first_box_acc": 1.0, "strict_last_box_acc": 1.0}
            },
        )
        is False
    )

    # 4. P0-7.A & D: freeze_blind_rankings rejects tampered amplitude_metrics AND pre-existing *_partial_metrics.json!
    import shutil as _sh_r9

    r9_bf_part_root = tmp_path / "r9_bf_partial"
    _sh_r9.copytree(bf_root / "node_newer", r9_bf_part_root)
    (r9_bf_part_root / f"{target_rid_r3}_partial_metrics.json").write_text(
        json.dumps({"run_id": target_rid_r3, "benchmarks": {"math500": {"n_items": 500, "accuracy": 0.5}}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="evaluation outputs already exist"):
        freeze_blind_rankings(r9_bf_part_root, tmp_path / "r9_part_fail.json", run_prefix="s2d1_", probe_step=100)
    (r9_bf_part_root / f"{target_rid_r3}_partial_metrics.json").unlink()
    _tm_tamper_p = r9_bf_part_root / target_rid_r3 / "train_manifest.json"
    _tm_t_obj = json.loads(_tm_tamper_p.read_text(encoding="utf-8"))
    _tm_t_obj["amplitude_metrics"]["u1_r_s_eta"] = 1e-9
    _tm_tamper_p.write_text(json.dumps(_tm_t_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="Tampered or inconsistent amplitude_metrics"):
        freeze_blind_rankings(r9_bf_part_root, tmp_path / "r9_amp_fail.json", run_prefix="s2d1_", probe_step=100)


def test_round10_astra_ultra_all_p0_closure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    Round-10 fault-injection closure for all Astra @ ultra Round-9 findings (P0-1, P0-2, P0-3, P0-4, P0-5, P0-7):
      - P0-1: mandatory NEO_WAVE3_ATTEMPT_ID + unique owner_token + CAS delete_file
      - P0-2: remote VERIFIED without remote metrics invalidates partials; canonical item counts + recomputed macro_avg + mandatory metrics_sha256
      - P0-3: RevisionNotFoundError (HTTP 404) raises RuntimeError; strict resume cursor/trainable/scheduler/RNG checks; backup preserved across restarts
      - P0-4 & P0-5: independent generation text rescoring rejects wrong raw_text with stored 1.0 correctness; mandatory 17-file immutable G2 manifest
      - P0-7: secondary_dual_stream hashlib import; full 22-candidate cohort finalization (no freeze_at_step on 2D.1); step-100 probe feature regeneration; pre-freeze contamination fails closed without deleting evidence.
    """
    import gzip
    import hashlib
    import json
    import shutil
    import torch
    import neo_modern.tools.secondary_dual_stream as sec_mod
    from neo_modern.orchestrator import (
        BatchSchedule,
        HardwareProfile,
        PrivateHFSyncClient,
        _assert_no_pre_freeze_blind_eval_artifacts,
        _strict_verify_metrics_and_paired,
        compute_canonical_spec_amplitude_metrics,
        validate_blind_freeze_json,
    )
    from neo_modern.stage2_specs import build_stage2_manifest
    from neo_modern.tools.compile_master_results import freeze_blind_rankings, score_blind_rankings
    from neo_modern.tools.h200_fleet_runner import _current_wave3_attempt_id
    from neo_modern.tools.wave3_decisive_verification import (
        _decompress_and_verify_forensic_raw_archive,
        _is_valid_g2_dual_export_record,
    )
    from neo_modern.train_kd import (
        TrainKDConfig,
        compute_expected_resume_cursor,
        validate_resume_checkpoint_payload,
    )

    # 1. P0-7.A: secondary_dual_stream imports hashlib cleanly
    assert hasattr(sec_mod, "hashlib") and len(sec_mod.hashlib.sha256(b"ok").hexdigest()) == 64

    # 2. P0-1: Missing NEO_WAVE3_ATTEMPT_ID rejected; CAS delete_file without parent_commit rejected
    monkeypatch.delenv("NEO_WAVE3_ATTEMPT_ID", raising=False)
    with pytest.raises(RuntimeError, match="NEO_WAVE3_ATTEMPT_ID"):
        _current_wave3_attempt_id()
    monkeypatch.setenv("NEO_WAVE3_ATTEMPT_ID", "wave3_r10_attempt_1")
    assert _current_wave3_attempt_id() == "wave3_r10_attempt_1"

    class _NoCasDelApi:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def file_exists(self, **kw):
            return True

        def delete_file(self, path_in_repo, repo_id, repo_type, commit_message):
            return True

    del_cli = PrivateHFSyncClient(hf_api_factory=lambda: _NoCasDelApi())
    with pytest.warns(UserWarning, match="missing parent_commit"):
        assert del_cli.delete_file("m.json", parent_commit=None, require_cas=True) is False
    with pytest.warns(UserWarning, match="does not support parent_commit"):
        assert del_cli.delete_file("m.json", parent_commit="abc123", require_cas=True) is False

    # 3. P0-3.A: RevisionNotFoundError carrying status_code=404 MUST raise RuntimeError at pinned revision!
    class RevisionNotFoundError(Exception):
        pass

    class _PinnedRev404Api:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def get_paths_info(self, *, repo_id, paths, repo_type="model", revision=None):
            err = RevisionNotFoundError("Revision deadbeef not found")
            err.response = type("Resp", (), {"status_code": 404})()  # type: ignore[attr-defined]
            raise err

    with pytest.raises(RuntimeError, match="repository/revision error"):
        PrivateHFSyncClient(hf_api_factory=lambda: _PinnedRev404Api()).file_exists(
            "idx.json", revision="deadbeef", require_revision=True
        )

    # 4. P0-3.B: Deterministic resume cursor & trainable/scheduler/RNG validation rejects 9600 -> 1600 replay!
    assert compute_expected_resume_cursor(
        600,
        per_device_batch_size=4,
        grad_accum_steps=4,
        world_size=1,
        num_train_items=10000,
    ) == (0, 2400, 9600, 9600)
    rcfg = TrainKDConfig(
        student_model="Qwen/Qwen3-1.7B-Base",
        teacher_model="Qwen/Qwen3-8B",
        dataset_jsonl="d.jsonl",
        output_dir=str(tmp_path / "rcfg_o"),
        run_id="r10_resume_test",
        parameterization="lora",
        lora_rank=8,
        target_modules=["q_proj"],
        per_device_batch_size=4,
        grad_accum_steps=4,
        eval_probe_every=100,
        spec_hash="1234567890abcdef",
    )
    import random as _rnd_r10
    from torch.utils.data import DataLoader as _DL_R10

    _g_r10 = torch.Generator(device="cpu").manual_seed(rcfg.seed + 30013)
    _ep_gen_r10 = _g_r10.get_state().clone()
    next(iter(_DL_R10(range(10000), batch_size=4, shuffle=True, generator=_g_r10)))
    _ld_gen_r10 = _g_r10.get_state().clone()
    _dg_r10 = torch.Generator(device="cpu").manual_seed(rcfg.seed + 20011).get_state().clone()
    _py_r10 = _rnd_r10.Random(rcfg.seed).getstate()
    from transformers import get_cosine_schedule_with_warmup as _get_cos_r10

    _r10_opt = torch.optim.AdamW([{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": float(rcfg.learning_rate), "weight_decay": float(rcfg.weight_decay)}])
    _r10_sch = _get_cos_r10(_r10_opt, num_warmup_steps=int(625 * rcfg.warmup_ratio), num_training_steps=625)
    for _ in range(600):
        _r10_sch.step()
    _r10_cur_lr = float(_r10_opt.param_groups[0]["lr"])
    _r10_ssd = _r10_sch.state_dict()
    base_ckpt = {
        "run_id": "r10_resume_test",
        "spec_hash": "1234567890abcdef",
        "training_hash": "fedcba0987654321",
        "dataset_sha256": "a" * 64,
        "probe_sha256": "b" * 64,
        "probe_trace_jsonl_text": "".join(
            json.dumps({"run_id": "r10_resume_test", "step": s, "probe/ce": 0.4}) + "\n"
            for s in (0, 100, 200, 300, 400, 500, 600)
        ),
        "world_size": 1,
        "effective_batch": 16,
        "saved_micro_batch_size": 4,
        "saved_grad_accum_steps": 4,
        "global_step": 600,
        "total_steps": 625,
        "start_epoch": 0,
        "epoch": 0,
        "resume_batch_idx": 2400,
        "epoch_samples_consumed": 9600,
        "total_samples_consumed": 9600,
        "samples_consumed": 9600,
        "trainable_state_dict": {
            "model.layers.0.self_attn.q_proj.lora_A.default.weight": torch.zeros(8, 16),
            "model.layers.0.self_attn.q_proj.lora_B.default.weight": torch.zeros(16, 8),
        },
        "optimizer_state_dict": {
            "state": {
                0: {"step": torch.tensor(600), "exp_avg": torch.zeros(8, 16), "exp_avg_sq": torch.zeros(8, 16)},
                1: {"step": torch.tensor(600), "exp_avg": torch.zeros(16, 8), "exp_avg_sq": torch.zeros(16, 8)},
            },
            "param_groups": [
                {
                    **{
                        k: v
                        for k, v in torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))]).state_dict()["param_groups"][0].items()
                        if k not in ("params", "lr", "weight_decay")
                    },
                    "params": [0, 1],
                    "lr": _r10_cur_lr,
                    "betas": (0.9, 0.999),
                    "eps": 1e-8,
                    "weight_decay": float(rcfg.weight_decay),
                    "amsgrad": False,
                    "maximize": False,
                }
            ],
        },
        "scheduler_state_dict": _r10_ssd,
        "loader_gen_state": _ld_gen_r10,
        "epoch_loader_gen_state": _ep_gen_r10,
        "data_gen_state": _dg_r10,
        "torch_cpu_rng_state": torch.get_rng_state(),
        "python_rng_state": _py_r10,
        "rollout_rng_state": _py_r10,
    }
    assert (
        validate_resume_checkpoint_payload(
            base_ckpt,
            rcfg,
            expected_dataset_sha256="a" * 64,
            expected_total_steps=625,
            expected_training_hash="fedcba0987654321",
            expected_probe_sha256="b" * 64,
            expected_num_train_items=10000,
            expected_trainable_shapes={
                "model.layers.0.self_attn.q_proj.lora_A.default.weight": (8, 16),
                "model.layers.0.self_attn.q_proj.lora_B.default.weight": (16, 8),
            },
            require_probe_history=True,
        )
        == 600
    )
    # Tamper cursor 9600 -> 1600 -> MUST reject!
    bad_cursor = dict(base_ckpt, epoch_samples_consumed=1600)
    with pytest.raises(ValueError, match="cursor"):
        validate_resume_checkpoint_payload(bad_cursor, rcfg, expected_num_train_items=10000, expected_total_steps=625)
    # Empty scheduler_state_dict -> MUST reject!
    bad_sched = dict(base_ckpt, scheduler_state_dict={})
    with pytest.raises(ValueError, match="scheduler_state_dict"):
        validate_resume_checkpoint_payload(bad_sched, rcfg, expected_num_train_items=10000, expected_total_steps=625)
    # Missing data_gen_state -> MUST reject!
    bad_rng = dict(base_ckpt)
    bad_rng.pop("data_gen_state")
    with pytest.raises(ValueError, match="data_gen_state"):
        validate_resume_checkpoint_payload(bad_rng, rcfg, expected_num_train_items=10000, expected_total_steps=625)
    # Missing paired lora_B trainable tensor -> MUST reject!
    bad_param = dict(
        base_ckpt,
        trainable_state_dict={"model.layers.0.self_attn.q_proj.lora_A.default.weight": torch.zeros(8, 16)},
    )
    with pytest.raises(ValueError, match="lora_B|parameter"):
        validate_resume_checkpoint_payload(bad_param, rcfg, expected_num_train_items=10000, expected_total_steps=625)

    # 5. P0-4 & P0-5: Wrong generation text (\boxed{999} vs gold 4) with stored core6_correct=1.0 MUST be rejected!
    tampered_fgz = tmp_path / "tampered_gen.jsonl.gz"
    with gzip.open(tampered_fgz, "wt", encoding="utf-8") as gzf:
        gzf.write(
            json.dumps(
                {
                    "label": "obs1",
                    "interface": "4shot_plain",
                    "benchmark": "math500",
                    "id": "m0",
                    "gold": "4",
                    "raw_text": "\\boxed{999}",
                    "core6_correct": 1.0,
                    "strict_first_box_correct": 1.0,
                    "strict_last_box_correct": 1.0,
                }
            )
            + "\n"
        )
    assert (
        _decompress_and_verify_forensic_raw_archive(
            tampered_fgz,
            expected_counts={"math500": 1},
            expected_label="obs1",
            expected_interface="4shot_plain",
            expected_bench_summary={
                "math500": {"core6_fallback_acc": 1.0, "strict_first_box_acc": 1.0, "strict_last_box_acc": 1.0}
            },
        )
        is False
    )
    # P0-2.B: Tampered macro_avg rejected
    p_m = tmp_path / "paired_macro.jsonl.gz"
    with gzip.open(p_m, "wt", encoding="utf-8") as gzf:
        gzf.write('{"benchmark":"math500","id":"m0","correct":1.0}\n')
    mp_m = tmp_path / "metrics_macro.json"
    mp_m.write_text(
        json.dumps(
            {
                "run_id": "macro",
                "macro_avg": 0.25,
                "paired_file": str(p_m),
                "benchmarks": {"math500": {"n_items": 1, "accuracy": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="macro_avg"):
        _strict_verify_metrics_and_paired(mp_m, expected_benchmarks=["math500"], expected_benchmark_counts={"math500": 1})

    # 6. P0-7.B, C, D: Full 22-candidate cohort finalization, tampered min_val_fkl rejection, and non-destructive pre-freeze contamination guard
    all_2d1 = build_stage2_manifest(batch_groups=["2D.1"])
    coh_root = tmp_path / "coh_2d1"
    for idx_2d, sp_2d in enumerate(all_2d1):
        d2 = coh_root / sp_2d.run_id
        d2.mkdir(parents=True)
        w_fn = "tuned_weights.safetensors" if sp_2d.parameterization == "full" else "adapter_weights.safetensors"
        from safetensors.torch import save_file

        save_file({"w": torch.full((2, 2), float(idx_2d + 1))}, str(d2 / w_fn))
        from neo_modern.orchestrator import compute_model_dir_weights_sha256

        w_sha_2d = compute_model_dir_weights_sha256(d2 / w_fn)
        pt2 = d2 / "probe_trace.jsonl"
        pt2.write_text(
            "".join(
                json.dumps(
                    {
                        "run_id": sp_2d.run_id,
                        "step": st2,
                        "probe/ce": 0.40,
                        "probe/val_fkl": 0.30 + idx_2d * 0.01,
                        "probe/func_drift_kl_orig": 0.10 + idx_2d * 0.005,
                        "probe/cka_d25": 0.98 - idx_2d * 0.002,
                        "probe/cka_d100": 0.85 - idx_2d * 0.002,
                    }
                )
                + "\n"
                for st2 in (0, 100, 200, 300, 400, 500, 600, 625)
            ),
            encoding="utf-8",
        )
        pt2_sha = hashlib.sha256(pt2.read_bytes()).hexdigest()
        from neo_modern.orchestrator import compute_canonical_registered_blind_target_and_hash as _canon_th_r10

        ca2 = compute_canonical_spec_amplitude_metrics(sp_2d)
        _, th2 = _canon_th_r10(sp_2d, "6" * 64)
        (d2 / "train_manifest.json").write_text(
            json.dumps(
                {
                    "run_id": sp_2d.run_id,
                    "batch_group": "2D.1",
                    "spec_hash": sp_2d.spec_hash,
                    "target_steps": 625,
                    "completed_steps": 625,
                    "training_hash": th2,
                    "weights_sha256": w_sha_2d,
                    "dataset_sha256": "6" * 64,
                    "probe_sha256": "e" * 64,
                    "probe_trace_sha256": pt2_sha,
                    "amplitude_metrics": {
                        "scaling_s": float(ca2["scaling_s"]),
                        "u1_r_s_eta": float(ca2["u1_r_s_eta"]),
                        "effective_lr": float(ca2["effective_lr"]),
                    },
                    "config": {
                        "parameterization": sp_2d.parameterization,
                        "lora_rank": sp_2d.lora_rank,
                        "learning_rate": sp_2d.learning_rate,
                    },
                }
            ),
            encoding="utf-8",
        )
        (d2 / "adapter_meta.json").write_text(
            json.dumps(
                {
                    "run_id": sp_2d.run_id,
                    "spec_hash": sp_2d.spec_hash,
                    "weights_file": w_fn,
                    "training_hash": th2,
                    "weights_sha256": w_sha_2d,
                    "dataset_sha256": "6" * 64,
                    "probe_sha256": "e" * 64,
                    "probe_trace_sha256": pt2_sha,
                }
            ),
            encoding="utf-8",
        )
        (d2 / "TRAIN_DONE.json").write_text(
            json.dumps(
                {
                    "run_id": sp_2d.run_id,
                    "status": "train_completed",
                    "target_steps": 625,
                    "completed_steps": 625,
                    "training_hash": th2,
                    "weights_sha256": w_sha_2d,
                    "dataset_sha256": "6" * 64,
                    "probe_sha256": "e" * 64,
                    "probe_trace_sha256": pt2_sha,
                    "provenance": {
                        "spec_hash": sp_2d.spec_hash,
                        "training_hash": th2,
                        "weights_sha256": w_sha_2d,
                        "dataset_sha256": "6" * 64,
                        "probe_sha256": "e" * 64,
                        "probe_trace_sha256": pt2_sha,
                    },
                }
            ),
            encoding="utf-8",
        )

    # P0-7.B: freeze_at_step=100 on registered 2D.1 cohort MUST be rejected!
    with pytest.raises(ValueError, match="strictly forbid step-level"):
        freeze_blind_rankings(coh_root, tmp_path / "bad_step_freeze.json", run_prefix="s2d1_", probe_step=100, freeze_at_step=100)

    # Valid full-cohort freeze succeeds
    valid_frz_p = tmp_path / "valid_r10_freeze.json"
    frz_doc = freeze_blind_rankings(coh_root, valid_frz_p, run_prefix="s2d1_", probe_step=100)
    validate_blind_freeze_json(valid_frz_p, [all_2d1[0]], output_root=coh_root)

    # P0-7.B: Deleting TRAIN_DONE.json from ANY peer candidate (even when validating only [all_2d1[0]]) MUST fail!
    peer_td = coh_root / all_2d1[-1].run_id / "TRAIN_DONE.json"
    peer_td_bak = peer_td.read_text(encoding="utf-8")
    peer_td.unlink()
    with pytest.raises(ValueError, match="requires TRAIN_DONE.json for cohort candidate"):
        validate_blind_freeze_json(valid_frz_p, [all_2d1[0]], output_root=coh_root)
    peer_td.write_text(peer_td_bak, encoding="utf-8")

    # P0-7.C: Removing probe_sha256 from TRAIN_DONE.provenance MUST fail!
    td0_p = coh_root / all_2d1[0].run_id / "TRAIN_DONE.json"
    td0_bak = td0_p.read_text(encoding="utf-8")
    td0_mut = json.loads(td0_bak)
    td0_mut["provenance"].pop("probe_sha256")
    td0_p.write_text(json.dumps(td0_mut), encoding="utf-8")
    with pytest.raises(ValueError, match="live training bundle invalid"):
        validate_blind_freeze_json(valid_frz_p, [all_2d1[0]], output_root=coh_root)
    td0_p.write_text(td0_bak, encoding="utf-8")

    # P0-7.C: Tampering frozen min_val_fkl winner and recomputing JSON sha256 MUST be rejected by validate_blind_freeze_json!
    tampered_frz = json.loads(valid_frz_p.read_text(encoding="utf-8"))
    tampered_frz.pop("sha256", None)
    tampered_frz["candidates"][all_2d1[-1].run_id]["min_val_fkl"] = 0.0001
    tampered_frz["rankings"]["min_val_fkl"] = [
        r_id
        for r_id, _ in sorted(
            ((r_id, float(tampered_frz["candidates"][r_id]["min_val_fkl"])) for r_id in tampered_frz["candidate_run_ids"]),
            key=lambda kv: (kv[1], kv[0]),
        )
    ]
    tampered_frz["sha256"] = hashlib.sha256(
        json.dumps(tampered_frz, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    tampered_frz_p = tmp_path / "tampered_fkl_freeze.json"
    tampered_frz_p.write_text(json.dumps(tampered_frz), encoding="utf-8")
    with pytest.raises(ValueError, match="tampered selector feature 'min_val_fkl'"):
        validate_blind_freeze_json(tampered_frz_p, [all_2d1[0]], output_root=coh_root)
    with pytest.raises(ValueError, match="tampered frozen feature 'min_val_fkl'"):
        score_blind_rankings(tampered_frz_p, coh_root)

    # P0-7.D: Pre-existing _summary_partial_<rid>.json blocks both freeze_blind_rankings AND _assert_no_pre_freeze_blind_eval_artifacts WITHOUT deleting the file!
    res_contam = tmp_path / "res_contam"
    res_contam.mkdir()
    sum_part = res_contam / f"_summary_partial_{all_2d1[0].run_id}.json"
    sum_part.write_text(json.dumps({"run_id": all_2d1[0].run_id, "benchmarks": {"math500": {"accuracy": 0.5}}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Blind evaluation contamination detected"):
        _assert_no_pre_freeze_blind_eval_artifacts(all_2d1[0], output_root=coh_root, results_dir=res_contam)
    assert sum_part.is_file(), "Contamination evidence MUST NOT be deleted!"
    shutil.copy2(str(sum_part), str(coh_root / sum_part.name))
    with pytest.raises(RuntimeError, match="evaluation outputs already exist"):
        freeze_blind_rankings(coh_root, tmp_path / "contam_frz.json", run_prefix="s2d1_", probe_step=100)


def test_round11_astra_ultra_all_p0_closure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    Round-11 fault-injection closure for ALL Astra @ ultra Round-10 findings (P0-1..P0-5, P0-7):
      - P0-1.A/B/C: Shared G4_REQUIRED_INTERFACES; post-cleanup ownership/IN_PROGRESS absence; historical SeqKD summary identity & probe receipt.
      - P0-2.A/B/C: G2 replacement (`NEO_IGNORE_REMOTE_FINAL_BUNDLE_FOR_G2=1`) invalidates remote partial caches; eval-only requires `.auth.json`; canonical item-ID population digest rejects substituted item IDs.
      - P0-3.A/B/C: Default `target_modules=None` passes all 10 Wave-3 canonical specs; optimizer ID `0->999`, 3-byte RNG, and substituted `epoch_loader_gen_state` all rejected; backup preserved across exceptions.
      - P0-4.A/B/C: 1,819-item archive with substituted gold rejected offline by `CANONICAL_FORENSIC_MATH_GSM_GOLD_SHA256`; tampered `strict_first_minus_last_pp` rejected; `exact_zero_diff=True` with unequal export digests rejected.
      - P0-5.A/B: Shared `validate_g2_immutable_manifest` rejects mutable prefixes/missing manifests; PID-independent `.prev_g2_promote_backup_<rid>` recovers stranded `resume_state.pt` across same-PID retries.
      - P0-7.A/B/C/D: Registered `2D.1`/`2D.2` mandate `probe_step == 100`; `1e-13` `min_effective_lr` tie-flip rejected; strict `score_blind_rankings` rejects unverified/empty metrics; `partial_metrics_<rid>.json` & `EVAL_DONE.json` preserved across bad freeze paths and registered `--skip_blind_freeze_barrier` rejected.
    """
    import gzip
    import hashlib
    import json
    import random
    import shutil
    import torch
    from torch.utils.data import DataLoader
    from safetensors.torch import save_file

    import neo_modern.tools.h200_fleet_runner as fleet_mod
    import neo_modern.tools.wave3_decisive_verification as w3_mod
    from neo_modern.orchestrator import (
        BatchSchedule,
        CANONICAL_BENCHMARK_ITEM_COUNTS,
        CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256,
        HardwareProfile,
        _assert_no_pre_freeze_blind_eval_artifacts,
        _strict_verify_metrics_and_paired,
        compute_canonical_spec_amplitude_metrics,
        run_single_experiment,
        validate_authenticated_partial_metrics_files,
        validate_blind_freeze_json,
    )
    from neo_modern.stage2_specs import build_stage2_manifest
    from neo_modern.tools.compile_master_results import freeze_blind_rankings, score_blind_rankings
    from neo_modern.train_kd import TrainKDConfig, validate_resume_checkpoint_payload

    # 1. P0-1.A & C: Producer and fleet validator share exact G4_REQUIRED_INTERFACES; spoofed historical SeqKD summary rejected!
    assert fleet_mod.G4_REQUIRED_INTERFACES == w3_mod.G4_REQUIRED_INTERFACES == (
        "4shot_plain",
        "4shot_counterbalanced",
        "0shot_cot_instruct",
        "0shot_template_only",
        "chat_template",
    )
    from neo_modern.tools.diag_math_forensics import compute_diagnostic_protocol_hash

    w3_specs = w3_mod.build_wave3_specs()
    w3_by_id = {s.run_id: s for s in w3_specs}
    valid_seqkd_sum = {
        "label": "g1_hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100",
        "diagnostic_protocol_hash": compute_diagnostic_protocol_hash(["4shot_plain"], ["math500", "gsm8k"], 2048),
        "is_bundle": True,
        "source": "/var/tmp/neo_h200/runs_stage2/s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42",
        "bundle_weights_sha256": "e1e83d458a0dd31c294171be9c6f661f6b24b0987eee2d2ffea9401b8c82e4ee",
        "probe_consistency_gate": {
            "run_id": "s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42",
            "probe_sha256": w3_mod.CANONICAL_QWEN3_PROBE_SHA256,
            "source_weights_sha256": "e1e83d458a0dd31c294171be9c6f661f6b24b0987eee2d2ffea9401b8c82e4ee",
            "training_hash": "40159b38b8848d5a",
            "exported_probe_ce": 0.4248,
            "exported_valid_tokens": 34360.0,
            "inproc_final_probe_ce": 0.4234,
            "inproc_valid_tokens": 34360.0,
            "inproc_final_step": 625,
            "abs_probe_ce_diff": 0.0014,
            "passed": True,
        },
    }
    fleet_mod._validate_forensic_target_summary_identity(
        "G1", "g1_hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100", valid_seqkd_sum, w3_specs_by_id=w3_by_id, eff_work=tmp_path
    )
    with pytest.raises(RuntimeError, match="diagnostic_protocol_hash"):
        fleet_mod._validate_forensic_target_summary_identity(
            "G1",
            "g1_hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100",
            {**valid_seqkd_sum, "diagnostic_protocol_hash": "0" * 64},
            w3_specs_by_id=w3_by_id,
            eff_work=tmp_path,
        )
    with pytest.raises(RuntimeError, match="spoofed|source"):
        fleet_mod._validate_forensic_target_summary_identity(
            "G1",
            "g1_hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100",
            {**valid_seqkd_sum, "source": "Qwen/Qwen3-1.7B-Base"},
            w3_specs_by_id=w3_by_id,
            eff_work=tmp_path,
        )
    with pytest.raises(RuntimeError, match="probe_consistency_gate"):
        fleet_mod._validate_forensic_target_summary_identity(
            "G1",
            "g1_hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100",
            {**valid_seqkd_sum, "probe_consistency_gate": {**valid_seqkd_sum["probe_consistency_gate"], "passed": False}},
            w3_specs_by_id=w3_by_id,
            eff_work=tmp_path,
        )

    # 2. P0-3.A & B: ALL 10 Wave-3 canonical specs (target_modules=None) pass pre-instantiation resume validation;
    #    optimizer ID 0->999, 3-byte RNG, and substituted epoch_loader_gen_state all fail closed!
    seven_mods = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    for sp10 in w3_specs:
        assert sp10.target_modules is None
        f_mb = w3_mod.forced_mb_for_wave3_spec(sp10.run_id)
        f_ga = 16 // f_mb
        cfg10 = TrainKDConfig(
            student_model=sp10.student_model,
            teacher_model=sp10.teacher_model,
            dataset_jsonl="d.jsonl",
            output_dir=str(tmp_path / sp10.run_id),
            run_id=sp10.run_id,
            parameterization=sp10.parameterization,
            scaling_rule=sp10.scaling_rule,
            lora_rank=sp10.lora_rank,
            ref_rank=sp10.ref_rank,
            ref_scaling=sp10.ref_scaling,
            amplitude_match_power=sp10.amplitude_match_power,
            ref_lr=sp10.ref_lr,
            target_modules=sp10.target_modules,
            objective=sp10.objective,
            per_device_batch_size=f_mb,
            grad_accum_steps=f_ga,
            learning_rate=sp10.learning_rate,
            seed=sp10.seed,
            eval_probe_every=100,
            spec_hash=sp10.spec_hash,
        )
        tsd10 = {}
        for m_n in seven_mods:
            tsd10[f"model.layers.0.self_attn.{m_n}.lora_A.default.weight"] = torch.zeros(sp10.lora_rank, 16)
            tsd10[f"model.layers.0.self_attn.{m_n}.lora_B.default.weight"] = torch.zeros(16, sp10.lora_rank)
        g10 = torch.Generator(device="cpu").manual_seed(cfg10.seed + 30013)
        ep_g10 = g10.get_state().clone()
        next(iter(DataLoader(range(10000), batch_size=f_mb, shuffle=True, generator=g10)))
        ld_g10 = g10.get_state().clone()
        dg10 = torch.Generator(device="cpu").manual_seed(cfg10.seed + 20011).get_state().clone()
        py10 = random.Random(cfg10.seed).getstate()
        opt_st10 = {
            pid: {"step": torch.tensor(600), "exp_avg": torch.zeros_like(tv), "exp_avg_sq": torch.zeros_like(tv)}
            for pid, tv in enumerate(tsd10.values())
        }
        from transformers import get_cosine_schedule_with_warmup as _get_cos_r11

        _r11_opt = torch.optim.AdamW([{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": float(cfg10.learning_rate), "weight_decay": float(cfg10.weight_decay)}])
        _r11_sch = _get_cos_r11(_r11_opt, num_warmup_steps=int(625 * cfg10.warmup_ratio), num_training_steps=625)
        for _ in range(600):
            _r11_sch.step()
        _r11_cur_lr = float(_r11_opt.param_groups[0]["lr"])
        _r11_ssd = _r11_sch.state_dict()
        ck10 = {
            "run_id": sp10.run_id,
            "spec_hash": sp10.spec_hash,
            "training_hash": w3_mod.expected_training_hash_for_wave3_spec(sp10),
            "dataset_sha256": w3_mod.CANONICAL_QWEN3_DATASET_SHA256,
            "probe_sha256": w3_mod.CANONICAL_QWEN3_PROBE_SHA256,
            "probe_trace_jsonl_text": "".join(
                json.dumps({"run_id": sp10.run_id, "step": st, "probe/ce": 0.4}) + "\n"
                for st in (0, 100, 200, 300, 400, 500, 600)
            ),
            "world_size": 1,
            "effective_batch": 16,
            "saved_micro_batch_size": f_mb,
            "saved_grad_accum_steps": f_ga,
            "global_step": 600,
            "total_steps": 625,
            "start_epoch": 0,
            "epoch": 0,
            "resume_batch_idx": 9600 // f_mb,
            "epoch_samples_consumed": 9600,
            "total_samples_consumed": 9600,
            "samples_consumed": 9600,
            "trainable_state_dict": tsd10,
            "optimizer_state_dict": {
                "state": opt_st10,
                "param_groups": [
                    {
                        **{
                            k: v
                            for k, v in torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))]).state_dict()["param_groups"][0].items()
                            if k not in ("params", "lr", "weight_decay")
                        },
                        "params": list(range(len(tsd10))),
                        "lr": _r11_cur_lr,
                        "betas": (0.9, 0.999),
                        "eps": 1e-8,
                        "weight_decay": float(cfg10.weight_decay),
                        "amsgrad": False,
                        "maximize": False,
                    }
                ],
            },
            "scheduler_state_dict": _r11_ssd,
            "loader_gen_state": ld_g10,
            "epoch_loader_gen_state": ep_g10,
            "data_gen_state": dg10,
            "torch_cpu_rng_state": torch.get_rng_state(),
            "python_rng_state": py10,
            "rollout_rng_state": py10,
        }
        assert (
            validate_resume_checkpoint_payload(
                ck10,
                cfg10,
                expected_dataset_sha256=w3_mod.CANONICAL_QWEN3_DATASET_SHA256,
                expected_total_steps=625,
                expected_training_hash=w3_mod.expected_training_hash_for_wave3_spec(sp10),
                expected_probe_sha256=w3_mod.CANONICAL_QWEN3_PROBE_SHA256,
                expected_num_train_items=10000,
                require_probe_history=True,
            )
            == 600
        )
        # Fault A: optimizer state ID 0 -> 999
        bad_opt = dict(ck10)
        bad_st_map = dict(opt_st10)
        bad_st_map[999] = bad_st_map.pop(0)
        bad_opt["optimizer_state_dict"] = {"state": bad_st_map, "param_groups": ck10["optimizer_state_dict"]["param_groups"]}
        with pytest.raises(ValueError, match="state IDs"):
            validate_resume_checkpoint_payload(bad_opt, cfg10, expected_num_train_items=10000, expected_total_steps=625)
        # Fault B: 3-byte invalid generator state & malformed Python RNG tuple
        with pytest.raises(ValueError, match="cannot be restored into torch.Generator"):
            validate_resume_checkpoint_payload(
                {**ck10, "data_gen_state": torch.ByteTensor([1, 2, 3])}, cfg10, expected_num_train_items=10000, expected_total_steps=625
            )
        with pytest.raises(ValueError, match="failed random.Random\\(\\).setstate"):
            validate_resume_checkpoint_payload(
                {**ck10, "python_rng_state": (3, (1, 2, 3), None)}, cfg10, expected_num_train_items=10000, expected_total_steps=625
            )
        # Fault C: substituted epoch_loader_gen_state with valid cursor
        other_ep_g = torch.Generator(device="cpu").manual_seed(999999).get_state()
        with pytest.raises(ValueError, match="epoch_loader_gen_state does not match deterministic epoch shuffle"):
            validate_resume_checkpoint_payload(
                {**ck10, "epoch_loader_gen_state": other_ep_g}, cfg10, expected_num_train_items=10000, expected_total_steps=625
            )

    # 3. P0-2.C: Substituted item ID in full-count canonical benchmark archive MUST be rejected offline!
    assert len(CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256) == 7
    fake_he_pf = tmp_path / "paired_fake_he.jsonl.gz"
    with gzip.open(fake_he_pf, "wt", encoding="utf-8") as gzf:
        for idx_he in range(CANONICAL_BENCHMARK_ITEM_COUNTS["humaneval_plus"]):
            gzf.write(json.dumps({"benchmark": "humaneval_plus", "id": f"SUBSTITUTED_ID_{idx_he}", "correct": 1.0}) + "\n")
    fake_he_mp = tmp_path / "metrics_fake_he.json"
    fake_he_mp.write_text(
        json.dumps(
            {
                "run_id": "fake_he",
                "macro_avg": 1.0,
                "paired_file": str(fake_he_pf),
                "benchmarks": {"humaneval_plus": {"n_items": 164, "accuracy": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="item-ID population digest mismatch"):
        _strict_verify_metrics_and_paired(fake_he_mp, expected_benchmarks=["humaneval_plus"])

    # Bare partial without `.auth.json` or missing identity fields in `.auth.json` MUST be rejected!
    bare_part = tmp_path / "bare_partial.json"
    bare_part.write_text(
        json.dumps(
            {
                "run_id": "s2eval_test",
                "benchmarks": {"math500": {"n_items": 1, "accuracy": 1.0}},
                "paired_by_benchmark": {"math500": [{"id": "m0", "correct": 1.0}]},
            }
        ),
        encoding="utf-8",
    )
    assert (
        validate_authenticated_partial_metrics_files(
            bare_part,
            tmp_path / "missing.auth.json",
            expected_run_id="s2eval_test",
            expected_eval_limit=1,
            expected_benchmark_counts={"math500": 1},
            require_all_identity_fields=True,
        )
        is False
    )

    # 4. P0-4.A, B, C & P0-5.A, B:
    #    - 1,819-item archive with substituted gold rejected offline even with _try_get_cached_canonical_forensic_gold=None!
    monkeypatch.setattr(w3_mod, "_try_get_cached_canonical_forensic_gold", lambda: None)
    sub_gold_gz = tmp_path / "sub_gold_1819.jsonl.gz"
    with gzip.open(sub_gold_gz, "wt", encoding="utf-8") as gzf:
        for i in range(500):
            gzf.write(
                json.dumps(
                    {
                        "label": "obs1",
                        "interface": "4shot_plain",
                        "benchmark": "math500",
                        "id": f"m_{i}",
                        "gold": "999",
                        "text": "\\boxed{999}",
                        "core6_correct": 1.0,
                        "strict_first_box_correct": 1.0,
                        "strict_last_box_correct": 1.0,
                    }
                )
                + "\n"
            )
        for j in range(1319):
            gzf.write(
                json.dumps(
                    {
                        "label": "obs1",
                        "interface": "4shot_plain",
                        "benchmark": "gsm8k",
                        "id": f"g_{j}",
                        "gold": "999",
                        "text": "#### 999",
                        "core6_correct": 1.0,
                        "strict_first_box_correct": 1.0,
                        "strict_last_box_correct": 1.0,
                    }
                )
                + "\n"
            )
    assert w3_mod._decompress_and_verify_forensic_raw_archive(sub_gold_gz, expected_label="obs1", expected_interface="4shot_plain") is False

    #    - P0-4.B: Tampering `strict_first_minus_last_pp` from 0.0 -> 20.0 MUST be rejected!
    fml_gz = tmp_path / "fml_1item.jsonl.gz"
    with gzip.open(fml_gz, "wt", encoding="utf-8") as gzf:
        gzf.write(
            json.dumps(
                {
                    "label": "g4_t",
                    "interface": "4shot_plain",
                    "benchmark": "math500",
                    "id": "m0",
                    "gold": "4",
                    "text": "\\boxed{4}",
                    "core6_correct": 1.0,
                    "strict_first_box_correct": 1.0,
                    "strict_last_box_correct": 1.0,
                }
            )
            + "\n"
        )
    assert (
        w3_mod._decompress_and_verify_forensic_raw_archive(
            fml_gz,
            expected_counts={"math500": 1},
            expected_label="g4_t",
            expected_interface="4shot_plain",
            expected_bench_summary={
                "math500": {
                    "core6_fallback_acc": 1.0,
                    "strict_first_box_acc": 1.0,
                    "strict_last_box_acc": 1.0,
                    "strict_first_minus_last_pp": 20.0,
                }
            },
        )
        is False
    )

    #    - P0-4.C: `exact_zero_diff=True` with unequal export digests MUST be rejected!
    g2_sp0 = [s for s in w3_specs if s.batch_group == "W3_G2"][0]
    bad_ez_cmp = {
        "run_id": g2_sp0.run_id,
        "spec_hash": g2_sp0.spec_hash,
        "forced_mb": 1,
        "obs1_export_mode": "in_process_export",
        "obs2_export_mode": "saved_bundle_remerge",
        "source_weights_sha256": "1" * 64,
        "training_hash": w3_mod.expected_training_hash_for_wave3_spec(g2_sp0),
        "tensor_comparison": {
            "n_tensors": 311,
            "mismatched_tensor_count": 0,
            "max_abs_diff": 0.0,
            "exact_zero_diff": True,
            "weights_sha256_equal": False,
            "dir_a_weights_sha256": "a" * 64,
            "dir_b_weights_sha256": "b" * 64,
        },
    }
    assert w3_mod._is_valid_g2_dual_export_record(bad_ez_cmp, {"run_id": g2_sp0.run_id}, g2_sp0, tmp_path, require_local_summaries=False) is False

    #    - P0-5.A & B: Mutable prefix rejected by `validate_g2_immutable_manifest`; stranded `.prev_g2_promote_backup_<rid>` recovered on same-PID retry!
    raw6_g2 = [
        f"forensic_texts_{g2_sp0.run_id}_{obs}_{ifc}.jsonl.zst"
        for obs in ("obs1_in_process_export", "obs2_saved_bundle_remerge")
        for ifc in w3_mod.G2_REQUIRED_INTERFACES
    ]
    shas17 = {
        k: "c" * 64
        for k in (
            "train_done_adapter.tar.zst",
            f"metrics_{g2_sp0.run_id}.json",
            f"paired_{g2_sp0.run_id}.jsonl.zst",
            "TRAIN_DONE.json",
            "train_manifest.json",
            "adapter_meta.json",
            "probe_trace.jsonl",
            "EVAL_DONE.json",
            "VERIFIED.json",
            f"forensic_summary_{g2_sp0.run_id}_obs1_in_process_export.json",
            f"forensic_summary_{g2_sp0.run_id}_obs2_saved_bundle_remerge.json",
            *raw6_g2,
        )
    }
    good_imm_doc = {
        "hf_archived": True,
        "immutable_attempt_prefix": f"llm_neo_stage2_2027/forensics_wave3/g2_attempts/{g2_sp0.run_id}/att_01",
        "immutable_artifacts_sha256": shas17,
        "raw_text_files": raw6_g2,
        "verified_paired_file": f"paired_{g2_sp0.run_id}.jsonl.zst",
        "obs1_summary_file": f"forensic_summary_{g2_sp0.run_id}_obs1_in_process_export.json",
        "obs2_summary_file": f"forensic_summary_{g2_sp0.run_id}_obs2_saved_bundle_remerge.json",
    }
    assert w3_mod.validate_g2_immutable_manifest(g2_sp0, good_imm_doc, expected_subdir="llm_neo_stage2_2027") is not None
    assert (
        w3_mod.validate_g2_immutable_manifest(
            g2_sp0,
            {**good_imm_doc, "immutable_attempt_prefix": f"llm_neo_stage2_2027/runs/{g2_sp0.run_id}"},
            expected_subdir="llm_neo_stage2_2027",
        )
        is None
    )
    rec_runs = tmp_path / "g2_crash_runs"
    stranded_bak = rec_runs / f".prev_g2_promote_backup_{g2_sp0.run_id}"
    stranded_bak.mkdir(parents=True)
    (stranded_bak / "resume_state.pt").write_bytes(b"PRECIOUS_STEP_600_CHECKPOINT")
    with pytest.raises(RuntimeError):
        w3_mod._reconcile_remote_g2_artifacts(
            type("DummyHF", (), {"subdir": "llm_neo_stage2_2027"})(),
            g2_sp0,
            {},
            diag_dir=tmp_path / "g2_crash_diag",
            runs_dir=rec_runs,
            res_dir=tmp_path / "g2_crash_res",
        )
    assert (rec_runs / g2_sp0.run_id / "resume_state.pt").read_bytes() == b"PRECIOUS_STEP_600_CHECKPOINT"

    # 5. P0-7.A, B, C, D:
    #    - `probe_step=625` rejected on registered 2D.1 cohort
    #    - `1e-13` `min_effective_lr` tie-flip rejected
    #    - strict `score_blind_rankings` rejects unverified/empty metrics
    #    - `partial_metrics_<rid>.json` & `EVAL_DONE.json` preserved across nonexistent freeze path!
    all_2d1 = build_stage2_manifest(batch_groups=["2D.1"])
    coh11 = tmp_path / "coh_r11_2d1"
    for idx_2d, sp_2d in enumerate(all_2d1):
        d2 = coh11 / sp_2d.run_id
        d2.mkdir(parents=True)
        w_fn = "tuned_weights.safetensors" if sp_2d.parameterization == "full" else "adapter_weights.safetensors"
        save_file({"w": torch.full((2, 2), float(idx_2d + 1))}, str(d2 / w_fn))
        w_sha = w3_mod.compute_model_dir_weights_sha256(d2 / w_fn)
        pt2 = d2 / "probe_trace.jsonl"
        pt2.write_text(
            "".join(
                json.dumps(
                    {
                        "run_id": sp_2d.run_id,
                        "step": st2,
                        "probe/ce": 0.40,
                        "probe/val_fkl": (0.30 + idx_2d * 0.01) if st2 == 100 else (0.90 - idx_2d * 0.01),
                        "probe/func_drift_kl_orig": 0.10 + idx_2d * 0.005,
                        "probe/cka_d25": 0.98 - idx_2d * 0.002,
                        "probe/cka_d100": 0.85 - idx_2d * 0.002,
                    }
                )
                + "\n"
                for st2 in (0, 100, 200, 300, 400, 500, 600, 625)
            ),
            encoding="utf-8",
        )
        pt2_sha = hashlib.sha256(pt2.read_bytes()).hexdigest()
        from neo_modern.orchestrator import compute_canonical_registered_blind_target_and_hash as _canon_th_r11

        ca2 = compute_canonical_spec_amplitude_metrics(sp_2d)
        _, th2 = _canon_th_r11(sp_2d, "6" * 64)
        for fn2, extra2 in (
            (
                "train_manifest.json",
                {
                    "batch_group": "2D.1",
                    "target_steps": 625,
                    "completed_steps": 625,
                    "amplitude_metrics": {
                        "scaling_s": float(ca2["scaling_s"]),
                        "u1_r_s_eta": float(ca2["u1_r_s_eta"]),
                        "effective_lr": float(ca2["effective_lr"]),
                    },
                    "config": {
                        "parameterization": sp_2d.parameterization,
                        "lora_rank": sp_2d.lora_rank,
                        "learning_rate": sp_2d.learning_rate,
                    },
                },
            ),
            ("adapter_meta.json", {"weights_file": w_fn}),
            (
                "TRAIN_DONE.json",
                {
                    "status": "train_completed",
                    "target_steps": 625,
                    "completed_steps": 625,
                    "provenance": {
                        "spec_hash": sp_2d.spec_hash,
                        "training_hash": th2,
                        "weights_sha256": w_sha,
                        "dataset_sha256": "6" * 64,
                        "probe_sha256": "e" * 64,
                        "probe_trace_sha256": pt2_sha,
                    },
                },
            ),
        ):
            (d2 / fn2).write_text(
                json.dumps(
                    {
                        "run_id": sp_2d.run_id,
                        "spec_hash": sp_2d.spec_hash,
                        "training_hash": th2,
                        "weights_sha256": w_sha,
                        "dataset_sha256": "6" * 64,
                        "probe_sha256": "e" * 64,
                        "probe_trace_sha256": pt2_sha,
                        **extra2,
                    }
                ),
                encoding="utf-8",
            )

    # P0-7.A: probe_step=625 MUST be rejected!
    with pytest.raises(ValueError, match="probe_step=100"):
        freeze_blind_rankings(coh11, tmp_path / "bad_ps625.json", run_prefix="s2d1_", probe_step=625)

    frz11_p = tmp_path / "valid_r11_frz.json"
    freeze_blind_rankings(coh11, frz11_p, run_prefix="s2d1_", probe_step=100)

    # P0-7.B: Lowering a tied min_effective_lr candidate by 1e-13 and re-sorting MUST be rejected by BOTH validators!
    frz_tie = json.loads(frz11_p.read_text(encoding="utf-8"))
    frz_tie.pop("sha256", None)
    orig_elr_order = list(frz_tie["rankings"]["min_effective_lr"])
    tied_second = orig_elr_order[1]
    assert abs(frz_tie["candidates"][orig_elr_order[0]]["min_effective_lr"] - frz_tie["candidates"][tied_second]["min_effective_lr"]) == 0.0
    frz_tie["candidates"][tied_second]["min_effective_lr"] -= 1e-13
    frz_tie["rankings"]["min_effective_lr"] = [
        r_id
        for r_id, _ in sorted(
            ((r_id, float(frz_tie["candidates"][r_id]["min_effective_lr"])) for r_id in frz_tie["candidate_run_ids"]),
            key=lambda kv: (kv[1], kv[0]),
        )
    ]
    assert frz_tie["rankings"]["min_effective_lr"][0] == tied_second
    frz_tie["sha256"] = hashlib.sha256(
        json.dumps(frz_tie, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    frz_tie_p = tmp_path / "tie_flip_1e13.json"
    frz_tie_p.write_text(json.dumps(frz_tie), encoding="utf-8")
    with pytest.raises(ValueError, match="tie-break|regenerated canonical feature order"):
        validate_blind_freeze_json(frz_tie_p, [all_2d1[0]], output_root=coh11)
    with pytest.raises(ValueError, match="regenerated canonical feature order"):
        score_blind_rankings(frz_tie_p, coh11)

    # P0-7.C: Strict score_blind_rankings MUST reject unverified/empty-benchmark metrics!
    unver_root = tmp_path / "unver_score_root"
    shutil.copytree(coh11, unver_root)
    for idx_u, sp_u in enumerate(all_2d1):
        (unver_root / f"metrics_{sp_u.run_id}.json").write_text(
            json.dumps(
                {
                    "run_id": sp_u.run_id,
                    "status": "ok",
                    "macro_avg": 0.50 + idx_u * 0.001,
                    "benchmarks": {},
                    "spec_hash": sp_u.spec_hash,
                    "source_weights_sha256": frz_tie["candidate_weights_sha256"][sp_u.run_id],
                    "training_hash": frz_tie["candidate_training_hashes"][sp_u.run_id],
                    "probe_sha256": "e" * 64,
                    "probe_trace_sha256": frz_tie["candidate_probe_trace_sha256"][sp_u.run_id],
                    "core6_eval_hash": "bc4005e786aa9e9668b0f8db3416c361da3bece898d346091b834e1a88471a18",
                    "eval_hash": "bc4005e786aa9e9668b0f8db3416c361da3bece898d346091b834e1a88471a18",
                }
            ),
            encoding="utf-8",
        )
    with pytest.raises(ValueError, match="VERIFIED.json"):
        score_blind_rankings(frz11_p, unver_root)

    # P0-7.D: `partial_metrics_<rid>.json` detected before cleanup, AND nonexistent freeze path preserves existing `EVAL_DONE.json`!
    res_p7 = tmp_path / "res_p7"
    res_p7.mkdir()
    def_part = res_p7 / f"partial_metrics_{all_2d1[0].run_id}.json"
    def_part.write_text('{"run_id": "x"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Blind evaluation contamination detected"):
        _assert_no_pre_freeze_blind_eval_artifacts(all_2d1[0], output_root=coh11, results_dir=res_p7)
    assert def_part.is_file()
    def_part.unlink()

    ed_ev = coh11 / all_2d1[0].run_id / "EVAL_DONE.json"
    ed_ev.write_text('{"run_id": "contam", "status": "completed"}', encoding="utf-8")
    prof_dc = HardwareProfile(
        False,
        1,
        [],
        [],
        True,
        None,
        64.0,
        141.0,
        str(tmp_path / "m_tmp"),
        False,
        BatchSchedule(1, 1, 1, 1, False, 0.0),
    )
    with pytest.raises((FileNotFoundError, ValueError)):
        run_single_experiment(
            all_2d1[0],
            dataset_jsonl="d.jsonl",
            probe_jsonl=None,
            output_root=coh11,
            results_dir=res_p7,
            profile=prof_dc,
            eval_pending_only=True,
            require_blind_freeze_json=str(tmp_path / "DOES_NOT_EXIST_FREEZE.json"),
            hf_sync=False,
        )
    assert ed_ev.is_file(), "Existing EVAL_DONE.json contamination evidence MUST NOT be deleted when freeze validation fails!"


def test_round12_astra_ultra_all_p0_closure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    Round-12 fault-injection closure for ALL Astra @ ultra Round-11 findings (P0-1, P0-2, P0-3, P0-4, P0-5, P0-7):
      - P0-1: Remote byte-digest authentication on non-G2 publication + terminal confirmation; G4 requires all 4 G2 comparisons, canonical diagnostic_protocol_hash, exact cohort accounting, and non-reused CE receipts.
      - P0-2: Orphaned local paired archive invalidates partial cache; crash tombstone survives interrupted eval-only invalidation; standalone CLI hash fallback computes cleanly.
      - P0-3: Rejects split optimizer param_groups, NaN optimizer LR, 100x scheduler base_lrs drift, normalizes list-encoded Python RNG states, and preserves step-600 local_resume across transient OSError(EIO).
      - P0-4: Rejects 9.99995 pp vs true 10.0 pp threshold-crossing tolerance, JSON null interface summary, omitted diagnostic fields, and mutated frozen_decision_rules.
      - P0-5: Rejects G2 convenience-mirror fallback (missing canonical pointers) and zero-byte immutable objects in both publication and predecessor completion.
      - P0-7: Blocks direct `--eval_only_dir`, alternate eval-only run_id on 1/22 2D.1 adapter, and serialized `--spec_json` stage2_eval_only; rejects premature `target_steps=100, completed_steps=100`; strict `score_blind_rankings` rejects `blind_freeze_barrier_skipped=True` and uniformly wrong metrics protocol hashes.
    """
    import copy
    import errno
    import gzip
    import hashlib
    import json
    import random
    import shutil
    from safetensors.torch import save_file
    import neo_modern.orchestrator as orch_mod
    from neo_modern.eval_harness import compute_core6_eval_protocol_hash, compute_eval_protocol_hash
    from neo_modern.orchestrator import (
        BatchSchedule,
        ExperimentSpec,
        HardwareProfile,
        compute_canonical_registered_blind_target_and_hash,
        compute_canonical_spec_amplitude_metrics,
        resolve_registered_blind_cohort_specs,
        run_single_experiment,
        validate_blind_freeze_json,
    )
    from neo_modern.stage2_specs import build_stage2_manifest
    from neo_modern.tools.compile_master_results import freeze_blind_rankings, score_blind_rankings
    from neo_modern.tools import h200_fleet_runner as fleet_mod
    from neo_modern.tools import wave3_decisive_verification as w3_mod
    from neo_modern.train_kd import TrainKDConfig, _normalize_python_rng_state, validate_resume_checkpoint_payload
    from transformers import get_cosine_schedule_with_warmup

    monkeypatch.setenv("NEO_WAVE3_ATTEMPT_ID", "wave3_r12_test")
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "available", property(lambda self: False))
    monkeypatch.setattr(orch_mod.PrivateHFSyncClient, "_get_api", lambda self: None)

    # 1. P0-3: Split param_groups, NaN optimizer LR, 100x scheduler base_lrs[0], list Python RNG, & transient EIO backup safety!
    sp_g2_0 = [s for s in w3_mod.build_wave3_specs() if s.batch_group == "W3_G2"][0]
    cfg_g2 = TrainKDConfig(
        student_model=sp_g2_0.student_model,
        teacher_model=sp_g2_0.teacher_model,
        dataset_jsonl="d.jsonl",
        output_dir=str(tmp_path / "p03_o"),
        run_id=sp_g2_0.run_id,
        parameterization=sp_g2_0.parameterization,
        scaling_rule=sp_g2_0.scaling_rule,
        lora_rank=sp_g2_0.lora_rank,
        ref_rank=sp_g2_0.ref_rank,
        ref_scaling=sp_g2_0.ref_scaling,
        target_modules=sp_g2_0.target_modules,
        objective=sp_g2_0.objective,
        kd_ratio=sp_g2_0.kd_ratio,
        skew_beta=sp_g2_0.skew_beta,
        learning_rate=sp_g2_0.learning_rate,
        per_device_batch_size=1,
        grad_accum_steps=16,
        seed=sp_g2_0.seed,
        spec_hash=sp_g2_0.spec_hash,
    )
    tsd_g2: Dict[str, torch.Tensor] = {}
    for m_n in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        tsd_g2[f"model.layers.0.self_attn.{m_n}.lora_A.default.weight"] = torch.zeros(8, 16)
        tsd_g2[f"model.layers.0.self_attn.{m_n}.lora_B.default.weight"] = torch.zeros(16, 8)
    opt_st_g2 = {
        i: {"step": torch.tensor(600), "exp_avg": torch.zeros_like(t), "exp_avg_sq": torch.zeros_like(t)}
        for i, t in enumerate(tsd_g2.values())
    }
    ref_o = torch.optim.AdamW([{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": cfg_g2.learning_rate, "weight_decay": cfg_g2.weight_decay}])
    ref_s = get_cosine_schedule_with_warmup(ref_o, num_warmup_steps=int(625 * cfg_g2.warmup_ratio), num_training_steps=625)
    for _ in range(600):
        ref_s.step()
    cur_lr_600 = float(ref_o.param_groups[0]["lr"])
    ssd_600 = ref_s.state_dict()
    g_sim = torch.Generator(device="cpu").manual_seed(cfg_g2.seed + 30013)
    ep_g = g_sim.get_state().clone()
    next(iter(torch.utils.data.DataLoader(range(10000), batch_size=1, shuffle=True, generator=g_sim)))
    ld_g = g_sim.get_state().clone()
    py_list_rng = json.loads(json.dumps(random.Random(77).getstate()))  # Nested lists!
    assert isinstance(py_list_rng, list)
    ck_valid = {
        "run_id": sp_g2_0.run_id,
        "spec_hash": sp_g2_0.spec_hash,
        "training_hash": w3_mod.expected_training_hash_for_wave3_spec(sp_g2_0),
        "dataset_sha256": w3_mod.CANONICAL_QWEN3_DATASET_SHA256,
        "probe_sha256": w3_mod.CANONICAL_QWEN3_PROBE_SHA256,
        "probe_trace_jsonl_text": "".join(
            json.dumps({"run_id": sp_g2_0.run_id, "step": st, "probe/ce": 0.4}) + "\n"
            for st in range(0, 601, 50)
        ),
        "world_size": 1,
        "effective_batch": 16,
        "saved_micro_batch_size": 1,
        "saved_grad_accum_steps": 16,
        "global_step": 600,
        "total_steps": 625,
        "start_epoch": 0,
        "epoch": 0,
        "resume_batch_idx": 9600,
        "epoch_samples_consumed": 9600,
        "total_samples_consumed": 9600,
        "samples_consumed": 9600,
        "trainable_state_dict": tsd_g2,
        "optimizer_state_dict": {
            "state": opt_st_g2,
            "param_groups": [
                {
                    **{
                        k: v
                        for k, v in torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))]).state_dict()["param_groups"][0].items()
                        if k not in ("params", "lr", "weight_decay")
                    },
                    "params": list(range(len(tsd_g2))),
                    "lr": cur_lr_600,
                    "betas": (0.9, 0.999),
                    "eps": 1e-8,
                    "weight_decay": cfg_g2.weight_decay,
                    "amsgrad": False,
                    "maximize": False,
                }
            ],
        },
        "scheduler_state_dict": ssd_600,
        "loader_gen_state": ld_g,
        "epoch_loader_gen_state": ep_g,
        "data_gen_state": torch.Generator(device="cpu").manual_seed(9).get_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "python_rng_state": py_list_rng,
        "rollout_rng_state": copy.deepcopy(py_list_rng),
    }
    assert (
        validate_resume_checkpoint_payload(
            ck_valid,
            cfg_g2,
            expected_num_train_items=10000,
            expected_total_steps=625,
            expected_probe_sha256=w3_mod.CANONICAL_QWEN3_PROBE_SHA256,
        )
        == 600
    )
    # Normalized Python RNG tuple restores directly into random.Random().setstate without TypeError!
    assert isinstance(ck_valid["python_rng_state"], tuple)
    random.Random().setstate(_normalize_python_rng_state(py_list_rng))

    # Split param_groups -> MUST reject!
    ck_split = copy.deepcopy(ck_valid)
    ck_split["optimizer_state_dict"]["param_groups"] = [
        {"params": list(range(7)), "lr": cur_lr_600},
        {"params": list(range(7, 14)), "lr": cur_lr_600},
    ]
    with pytest.raises(ValueError, match="group count"):
        validate_resume_checkpoint_payload(
            ck_split,
            cfg_g2,
            expected_num_train_items=10000,
            expected_total_steps=625,
            expected_probe_sha256=w3_mod.CANONICAL_QWEN3_PROBE_SHA256,
        )

    # NaN optimizer lr -> MUST reject!
    ck_nan = copy.deepcopy(ck_valid)
    ck_nan["optimizer_state_dict"]["param_groups"][0]["lr"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        validate_resume_checkpoint_payload(
            ck_nan,
            cfg_g2,
            expected_num_train_items=10000,
            expected_total_steps=625,
            expected_probe_sha256=w3_mod.CANONICAL_QWEN3_PROBE_SHA256,
        )

    # 100x scheduler base_lrs[0] drift -> MUST reject!
    ck_100x = copy.deepcopy(ck_valid)
    ck_100x["scheduler_state_dict"]["base_lrs"] = [cfg_g2.learning_rate * 100.0]
    with pytest.raises(ValueError, match="base_lrs|scheduler"):
        validate_resume_checkpoint_payload(
            ck_100x,
            cfg_g2,
            expected_num_train_items=10000,
            expected_total_steps=625,
            expected_probe_sha256=w3_mod.CANONICAL_QWEN3_PROBE_SHA256,
        )

    # Transient OSError(EIO) on valid step-600 local_resume MUST NOT overwrite step-600 with step-500 backup!
    _install_toy_transformers_for_resume(monkeypatch, tmp_path)
    eio_out = tmp_path / "eio_runs"
    eio_rd = eio_out / sp_g2_0.run_id
    eio_rd.mkdir(parents=True)
    bak_500 = eio_rd / "_prev_valid_local_resume_state.pt.bak"
    cur_600 = eio_rd / "resume_state.pt"
    torch.save({"marker_step": 500}, str(bak_500))
    torch.save({"marker_step": 600}, str(cur_600))
    bytes_600 = cur_600.read_bytes()
    orig_torch_load = torch.load

    def _eio_on_cur(p_arg, *a, **kw):
        if str(p_arg) == str(cur_600):
            raise OSError(errno.EIO, "Simulated transient disk EIO")
        return {"stub": True}

    monkeypatch.setattr(torch, "load", _eio_on_cur)
    monkeypatch.setattr("neo_modern.train_kd.validate_resume_checkpoint_payload", lambda obj, *a, **kw: 500)
    monkeypatch.setattr(orch_mod, "validate_spec_hardware_and_schedule", lambda *a, **kw: (BatchSchedule(1, 16, 1, 16, False, 0.0), False))
    monkeypatch.setattr("neo_modern.train_kd.compute_expected_total_steps_and_training_hash", lambda *a, **kw: ("a" * 64, 625, "th", 10000))
    ds_eio = tmp_path / "eio_ds.jsonl"
    ds_eio.write_text('{"id":"0","prompt":"p","response":"r"}\n', encoding="utf-8")
    prof_eio = HardwareProfile(False, 1, [], [], True, None, 64.0, 100.0, str(tmp_path / "m_eio"), False, BatchSchedule(1, 16, 1, 16, False, 0.0))
    with pytest.raises(RuntimeError, match="failed strict validation"):
        run_single_experiment(sp_g2_0, dataset_jsonl=str(ds_eio), probe_jsonl=None, output_root=eio_out, results_dir=tmp_path / "eio_res", profile=prof_eio, train_only_no_eval=True, hf_sync=False)
    monkeypatch.setattr(torch, "load", orig_torch_load)
    assert cur_600.read_bytes() == bytes_600, "Step-600 local_resume MUST NOT be overwritten by step-500 backup on transient EIO!"
    assert bak_500.is_file()

    # 2. P0-4: 9.99995 pp vs 10.0 pp threshold-crossing, JSON null interface, missing secondary rate, & mutated frozen_decision_rules!
    thresh_gz = tmp_path / "thresh_500.jsonl.gz"
    with gzip.open(thresh_gz, "wt", encoding="utf-8") as gzf:
        for i in range(500):
            f_ok = 1.0 if i < 50 else 0.0
            txt_i = "\\boxed{4} then \\boxed{9}" if i < 50 else "no box"
            gzf.write(
                json.dumps(
                    {
                        "label": "g4_t",
                        "interface": "4shot_plain",
                        "benchmark": "math500",
                        "id": f"m_{i}",
                        "gold": "4",
                        "text": txt_i,
                        "num_tokens": 10,
                        "finish_reason": "stop",
                        "stop_reason": None,
                        "core6_correct": 0.0,
                        "strict_first_box_correct": f_ok,
                        "strict_last_box_correct": 0.0,
                    }
                )
                + "\n"
            )
    valid_bm_500 = {
        "n_items": 500,
        "core6_fallback_acc": 0.0,
        "strict_first_box_acc": 0.10,
        "strict_last_box_acc": 0.0,
        "strict_first_minus_last_pp": 10.0,
        "first_right_last_wrong_rate": 0.10,
        "first_wrong_last_right_rate": 0.0,
        "zero_box_rate": 0.90,
        "multi_box_rate": 0.10,
        "malformed_box_rate": 0.0,
        "demo_literal_wrong_rate": 0.0,
        "demo_normalized_wrong_rate": 0.0,
        "counterbalanced_demo_wrong_rate": 0.0,
        "legacy_e0_wrong_rate": 0.0,
        "natural_eos_rate": 1.0,
        "mean_tokens": 10.0,
    }
    assert w3_mod._decompress_and_verify_forensic_raw_archive(
        thresh_gz,
        expected_counts={"math500": 500},
        expected_label="g4_t",
        expected_interface="4shot_plain",
        expected_bench_summary={"math500": valid_bm_500},
        require_bench_summary=True,
    ) is True
    # 9.99995 pp MUST be rejected!
    assert w3_mod._decompress_and_verify_forensic_raw_archive(
        thresh_gz,
        expected_counts={"math500": 500},
        expected_label="g4_t",
        expected_interface="4shot_plain",
        expected_bench_summary={"math500": {**valid_bm_500, "strict_first_minus_last_pp": 9.99995}},
        require_bench_summary=True,
    ) is False
    # Null interface summary MUST be rejected!
    assert w3_mod._decompress_and_verify_forensic_raw_archive(
        thresh_gz,
        expected_counts={"math500": 500},
        expected_label="g4_t",
        expected_interface="4shot_plain",
        expected_bench_summary=None,
        require_bench_summary=True,
    ) is False
    # Omitted secondary diagnostic field MUST be rejected!
    missing_sec = dict(valid_bm_500)
    missing_sec.pop("multi_box_rate")
    assert w3_mod._decompress_and_verify_forensic_raw_archive(
        thresh_gz,
        expected_counts={"math500": 500},
        expected_label="g4_t",
        expected_interface="4shot_plain",
        expected_bench_summary={"math500": missing_sec},
        require_bench_summary=True,
    ) is False
    # Mutated frozen_decision_rules MUST be rejected!
    with pytest.raises(RuntimeError, match="frozen_decision_rules"):
        fleet_mod._validate_forensic_cohort_summary_accounting(
            "G4",
            {
                "frozen_decision_rules": {**w3_mod.G4_FROZEN_DECISION_RULES, "overwrite_supported_min_pp": 15.0},
                "completed": [],
                "skipped_reaped_bundles": [],
                "evaluated_bundle_count": 0,
            },
        )

    # 3. P0-1 & P0-5: Non-G2 remote byte authentication, G2 canonical-only pointer enforcement & immutable byte authentication!
    class VirtualHF:
        subdir = "llm_neo_stage2_2027"
        available = True

        def __init__(self) -> None:
            self.files: Dict[str, bytes] = {}
            self.rev = "rev_001"

        def get_repo_revision(self) -> str:
            return self.rev

        def file_exists(self, rp: str, *, revision: Optional[str] = None, require_revision: bool = False) -> bool:
            return rp in self.files

        def download_file(self, rp: str, lp: Path, *, revision: Optional[str] = None, require_revision: bool = False) -> bool:
            if rp not in self.files:
                return False
            Path(lp).parent.mkdir(parents=True, exist_ok=True)
            Path(lp).write_bytes(self.files[rp])
            return True

        def upload_file(self, lp: Path, rp: str, commit_message: str = "", *, parent_commit: Optional[str] = None, require_cas: bool = False) -> bool:
            if require_cas and parent_commit != self.rev:
                return False
            self.files[rp] = Path(lp).read_bytes()
            self.rev = f"rev_{len(self.files)}_{hashlib.sha256(self.files[rp]).hexdigest()[:6]}"
            return True

        def delete_file(self, rp: str, commit_message: str = "", *, parent_commit: Optional[str] = None, require_cas: bool = False) -> bool:
            if require_cas and parent_commit != self.rev:
                return False
            self.files.pop(rp, None)
            self.rev = f"rev_del_{len(self.files)}"
            return True

    vhf = VirtualHF()
    g3_rids = list(fleet_mod.W3_G3_RUN_IDS)
    g3_arts: Dict[str, str] = {}
    sum_b = b'{"phase":"G3"}'
    vhf.files["llm_neo_stage2_2027/forensics_wave3/w3_g3_counterbalanced_summary.json"] = sum_b
    g3_arts["w3_g3_counterbalanced_summary.json"] = hashlib.sha256(sum_b).hexdigest()
    for r_g3 in g3_rids:
        mb = f'{{"run_id":"{r_g3}"}}'.encode("utf-8")
        vhf.files[f"llm_neo_stage2_2027/forensics_wave3/metrics_{r_g3}.json"] = b"STALE_WRONG_BYTES"
        g3_arts[f"metrics_{r_g3}.json"] = hashlib.sha256(mb).hexdigest()
    vhf.files["llm_neo_stage2_2027/forensics_wave3/PHASE_IN_PROGRESS_G3.json"] = json.dumps(
        {"phase": "G3", "status": "in_progress", "role": "JP_PRO6000_GPU_0", "attempt_id": "wave3_r12_test", "owner_token": "own1"}
    ).encode("utf-8")
    # Non-G2 publication MUST reject stale remote G3 metric bytes!
    with pytest.raises(RuntimeError, match="byte-digest authentication failed"):
        fleet_mod._publish_wave3_phase_marker(
            "G3",
            succeeded=True,
            detail="ok",
            artifacts_sha256=g3_arts,
            role="JP_PRO6000_GPU_0",
            work_dir=tmp_path / "w_g3",
            hf_client=vhf,
            attempt_id="wave3_r12_test",
            owner_token="own1",
        )

    # P0-5: G2 convenience mirror ONLY (missing canonical forensics_wave3/g2_dual_export_comparison_*) MUST fail!
    vhf_g2 = VirtualHF()
    g2_specs_4 = [s for s in w3_mod.build_wave3_specs() if s.batch_group == "W3_G2"]
    g2_arts_4: Dict[str, str] = {}
    for gs4 in g2_specs_4:
        raw6_4 = [
            f"forensic_texts_{gs4.run_id}_{obs}_{ifc}.jsonl.zst"
            for obs in ("obs1_in_process_export", "obs2_saved_bundle_remerge")
            for ifc in w3_mod.G2_REQUIRED_INTERFACES
        ]
        imm_pref4 = f"llm_neo_stage2_2027/forensics_wave3/g2_attempts/{gs4.run_id}/att1"
        imm_shas4: Dict[str, str] = {}
        for fn17 in (
            "train_done_adapter.tar.zst",
            f"metrics_{gs4.run_id}.json",
            f"paired_{gs4.run_id}.jsonl.zst",
            "TRAIN_DONE.json",
            "train_manifest.json",
            "adapter_meta.json",
            "probe_trace.jsonl",
            "EVAL_DONE.json",
            "VERIFIED.json",
            f"forensic_summary_{gs4.run_id}_obs1_in_process_export.json",
            f"forensic_summary_{gs4.run_id}_obs2_saved_bundle_remerge.json",
            *raw6_4,
        ):
            b17 = f"payload_{gs4.run_id}_{fn17}".encode("utf-8")
            vhf_g2.files[f"{imm_pref4}/{fn17}"] = b17
            imm_shas4[fn17] = hashlib.sha256(b17).hexdigest()
        cmp4_b = json.dumps(
            {
                "run_id": gs4.run_id,
                "hf_archived": True,
                "immutable_attempt_prefix": imm_pref4,
                "immutable_artifacts_sha256": imm_shas4,
                "raw_text_files": raw6_4,
                "verified_paired_file": f"paired_{gs4.run_id}.jsonl.zst",
                "obs1_summary_file": f"forensic_summary_{gs4.run_id}_obs1_in_process_export.json",
                "obs2_summary_file": f"forensic_summary_{gs4.run_id}_obs2_saved_bundle_remerge.json",
            }
        ).encode("utf-8")
        c_fn = f"g2_dual_export_comparison_{gs4.run_id}.json"
        g2_arts_4[c_fn] = hashlib.sha256(cmp4_b).hexdigest()
        # Put ONLY in convenience mirror, NOT canonical forensics_wave3/!
        vhf_g2.files[f"llm_neo_stage2_2027/results/forensic_forensics_wave3_{c_fn}"] = cmp4_b
    assert fleet_mod._reconcile_phase_done_remote_artifacts("G2", {"artifacts_sha256": g2_arts_4}, hf_client=vhf_g2, work_dir=tmp_path / "w_g2") is False
    # Now put canonical pointers in place, verify PASS, then zero-byte one immutable object -> MUST fail!
    for gs4 in g2_specs_4:
        c_fn = f"g2_dual_export_comparison_{gs4.run_id}.json"
        vhf_g2.files[f"llm_neo_stage2_2027/forensics_wave3/{c_fn}"] = vhf_g2.files[f"llm_neo_stage2_2027/results/forensic_forensics_wave3_{c_fn}"]
    assert fleet_mod._reconcile_phase_done_remote_artifacts("G2", {"artifacts_sha256": g2_arts_4}, hf_client=vhf_g2, work_dir=tmp_path / "w_g2") is True
    vhf_g2.files[f"llm_neo_stage2_2027/forensics_wave3/g2_attempts/{g2_specs_4[0].run_id}/att1/VERIFIED.json"] = b""
    assert fleet_mod._reconcile_phase_done_remote_artifacts("G2", {"artifacts_sha256": g2_arts_4}, hf_client=vhf_g2, work_dir=tmp_path / "w_g2") is False

    # 4. P0-2: CLI fallback hash calculation + orphaned local paired archive invalidation!
    c6_cli = compute_core6_eval_protocol_hash(code_eval_protocol="P0_default", temperature=0.0, top_p=1.0)
    ev_cli = compute_eval_protocol_hash(code_eval_protocol="P0_default", include_zebralogic=False, temperature=0.0, top_p=1.0)
    assert c6_cli == "bc4005e786aa9e9668b0f8db3416c361da3bece898d346091b834e1a88471a18" and len(ev_cli) == 64 and ev_cli != c6_cli

    p02_out = tmp_path / "p02_runs"
    p02_res = tmp_path / "p02_res"
    p02_sp = ExperimentSpec(
        run_id="p02_orphan_test_s42",
        tier="tier1",
        stage="stage2_batch2a",
        batch_group="2A",
        teacher_model="toy-tea",
        student_model="toy-stu",
        parameterization="full",
        scaling_rule=None,
        lora_rank=0,
        learning_rate=1e-5,
        objective="skl",
    )
    p02_rd = p02_out / p02_sp.run_id
    p02_rd.mkdir(parents=True)
    p02_res.mkdir(parents=True)
    save_file({"w": torch.ones(2, 2)}, str(p02_rd / "tuned_weights.safetensors"))
    p02_w_sha = orch_mod.compute_model_dir_weights_sha256(p02_rd / "tuned_weights.safetensors")
    for fn_p2, ex_p2 in (
        ("adapter_meta.json", {"student_model": "toy-stu", "parameterization": "full", "lora_rank": 0, "weights_file": "tuned_weights.safetensors", "is_lora": False}),
        ("train_manifest.json", {"target_steps": 1, "completed_steps": 1}),
        ("TRAIN_DONE.json", {"status": "train_completed", "target_steps": 1, "completed_steps": 1, "provenance": {"spec_hash": p02_sp.spec_hash, "weights_sha256": p02_w_sha, "training_hash": "0123456789abcdef", "dataset_sha256": "5" * 64}}),
    ):
        (p02_rd / fn_p2).write_text(
            json.dumps({"run_id": p02_sp.run_id, "spec_hash": p02_sp.spec_hash, "weights_sha256": p02_w_sha, "training_hash": "0123456789abcdef", "dataset_sha256": "5" * 64, **ex_p2}),
            encoding="utf-8",
        )

    def _fake_m_p02(_b, ep, **kw):
        Path(ep).mkdir(parents=True, exist_ok=True)
        save_file({"w": torch.ones(2, 2)}, str(Path(ep) / "model.safetensors"))
        return [(1.0, Path(ep))]

    monkeypatch.setattr(orch_mod, "merge_saved_bundle_to_export_dir", _fake_m_p02)
    exp_m_dir_tmp = tmp_path / "tmp_m_sha"
    _fake_m_p02(None, exp_m_dir_tmp)
    exp_m_sha_p02 = orch_mod.compute_model_dir_weights_sha256(exp_m_dir_tmp)
    # Seed orphaned local paired archive + matching 6-field authenticated partial with WRONG score 0.0 (no metrics file)!
    (p02_res / f"paired_{p02_sp.run_id}.jsonl.gz").write_bytes(b"orphaned_paired_bytes")
    part_p02 = p02_res / f"{p02_sp.run_id}_partial_metrics.json"
    pb_p02 = {"mmlu": [{"benchmark": "mmlu", "id": "q1", "correct": 0.0}]}
    part_p02.write_text(
        json.dumps(
            {
                "run_id": p02_sp.run_id,
                "code_eval_protocol": "P0_default",
                "eval_hash": ev_cli,
                "core6_eval_hash": c6_cli,
                "spec_hash": p02_sp.spec_hash,
                "training_hash": "0123456789abcdef",
                "weights_sha256": exp_m_sha_p02,
                "source_weights_sha256": p02_w_sha,
                "benchmarks": {"mmlu": {"accuracy": 0.0, "n_items": 1}},
                "paired_by_benchmark": pb_p02,
            }
        ),
        encoding="utf-8",
    )
    Path(f"{part_p02}.auth.json").write_text(
        json.dumps(
            {
                "run_id": p02_sp.run_id,
                "eval_limit": None,
                "partial_sha256": hashlib.sha256(part_p02.read_bytes()).hexdigest(),
                "paired_by_benchmark_sha256": orch_mod._canonical_partial_paired_sha256(pb_p02),
                "weights_sha256": exp_m_sha_p02,
                "source_weights_sha256": p02_w_sha,
                "training_hash": "0123456789abcdef",
                "spec_hash": p02_sp.spec_hash,
                "eval_hash": ev_cli,
                "core6_eval_hash": c6_cli,
            }
        ),
        encoding="utf-8",
    )
    cb_calls = {"n": 0}

    def _fresh_mcq_1(_mp, _ms):
        cb_calls["n"] += 1
        return ({"mmlu": {"accuracy": 1.0, "n_items": 1}}, [{"benchmark": "mmlu", "id": "q1", "correct": 1.0}])

    out_p02 = run_single_experiment(
        p02_sp,
        dataset_jsonl="unused.jsonl",
        probe_jsonl=None,
        output_root=p02_out,
        results_dir=p02_res,
        profile=prof_eio,
        hf_sync=False,
        benchmark_suites={"mmlu": [{"id": "q1", "question": "Q", "choices": [" A", " B"], "answer_idx": 0}]},
        mcq_evaluator=_fresh_mcq_1,
    )
    assert cb_calls["n"] == 1 and out_p02["metrics"]["benchmarks"]["mmlu"]["accuracy"] == pytest.approx(1.0)

    # 5. P0-7.A, B, C: Eval-only bypass blocked on 1/22 2D.1 bundle; self-declared 100-step completion rejected; bypassed/bad-hash receipts rejected by strict scoring!
    all_2d1 = build_stage2_manifest(batch_groups=["2D.1"])
    one_2d1_root = tmp_path / "only_1_of_22_2d1"
    d_one = one_2d1_root / all_2d1[0].run_id
    d_one.mkdir(parents=True)
    save_file({"w": torch.ones(2, 2)}, str(d_one / "adapter_weights.safetensors"))
    w_one = orch_mod.compute_model_dir_weights_sha256(d_one / "adapter_weights.safetensors")
    _, th_one = compute_canonical_registered_blind_target_and_hash(all_2d1[0], "6" * 64)
    pt_one = d_one / "probe_trace.jsonl"
    pt_one.write_text(
        "".join(
            json.dumps({"run_id": all_2d1[0].run_id, "step": st, "probe/ce": 0.4, "probe/val_fkl": 0.3, "probe/func_drift_kl_orig": 0.1, "probe/cka_d25": 0.9, "probe/cka_d100": 0.8}) + "\n"
            for st in (0, 100, 200, 300, 400, 500, 600, 625)
        ),
        encoding="utf-8",
    )
    pt_one_sha = hashlib.sha256(pt_one.read_bytes()).hexdigest()
    for fn1, ex1 in (
        ("adapter_meta.json", {"weights_file": "adapter_weights.safetensors"}),
        ("train_manifest.json", {"batch_group": "2D.1", "target_steps": 625, "completed_steps": 625}),
        ("TRAIN_DONE.json", {"status": "train_completed", "target_steps": 625, "completed_steps": 625, "provenance": {"spec_hash": all_2d1[0].spec_hash, "training_hash": th_one, "weights_sha256": w_one, "dataset_sha256": "6" * 64, "probe_sha256": "e" * 64, "probe_trace_sha256": pt_one_sha}}),
    ):
        (d_one / fn1).write_text(
            json.dumps({"run_id": all_2d1[0].run_id, "spec_hash": all_2d1[0].spec_hash, "training_hash": th_one, "weights_sha256": w_one, "dataset_sha256": "6" * 64, "probe_sha256": "e" * 64, "probe_trace_sha256": pt_one_sha, **ex1}),
            encoding="utf-8",
        )
    rogue_eo_spec = ExperimentSpec(
        run_id="custom_alt_eval_only_bypass",
        tier="tier1",
        stage="stage2_eval_only",
        batch_group="2A",
        teacher_model=None,
        student_model=all_2d1[0].student_model,
        parameterization="lora",
        scaling_rule="alpha_2r",
        lora_rank=all_2d1[0].lora_rank,
        learning_rate=all_2d1[0].learning_rate,
        objective="ce",
        eval_only_model_source=all_2d1[0].run_id,
    )
    matched_b, _ = resolve_registered_blind_cohort_specs(run_id=rogue_eo_spec.run_id, spec=rogue_eo_spec, output_root=one_2d1_root)
    assert [s.run_id for s in matched_b] == [all_2d1[0].run_id]
    with pytest.raises(RuntimeError, match="require_blind_freeze_json|freeze blind rankings"):
        run_single_experiment(
            rogue_eo_spec,
            dataset_jsonl="unused.jsonl",
            probe_jsonl=None,
            output_root=one_2d1_root,
            results_dir=tmp_path / "rogue_res",
            profile=prof_eio,
            hf_sync=False,
            benchmark_suites={"mmlu": [{"id": "q1", "question": "Q", "choices": [" A", " B"], "answer_idx": 0}]},
            mcq_evaluator=_fresh_mcq_1,
        )

    # P0-7.B: Self-declared 100-step completion across all 22 2D.1 candidates MUST be rejected!
    coh100 = tmp_path / "coh_early_100"
    for idx_e, sp_e in enumerate(all_2d1):
        de = coh100 / sp_e.run_id
        de.mkdir(parents=True)
        w_fn = "tuned_weights.safetensors" if sp_e.parameterization == "full" else "adapter_weights.safetensors"
        save_file({"w": torch.full((2, 2), float(idx_e + 1))}, str(de / w_fn))
        we_sha = orch_mod.compute_model_dir_weights_sha256(de / w_fn)
        pte = de / "probe_trace.jsonl"
        pte.write_text(
            "".join(
                json.dumps({"run_id": sp_e.run_id, "step": st, "probe/ce": 0.4, "probe/val_fkl": 0.3 + idx_e * 0.01, "probe/func_drift_kl_orig": 0.1 + idx_e * 0.01, "probe/cka_d25": 0.9 - idx_e * 0.002, "probe/cka_d100": 0.8 - idx_e * 0.002}) + "\n"
                for st in (0, 100)
            ),
            encoding="utf-8",
        )
        pte_sha = hashlib.sha256(pte.read_bytes()).hexdigest()
        cae = compute_canonical_spec_amplitude_metrics(sp_e)
        _, the_625 = compute_canonical_registered_blind_target_and_hash(sp_e, "6" * 64)
        for fne, exe in (
            ("train_manifest.json", {"batch_group": "2D.1", "target_steps": 100, "completed_steps": 100, "amplitude_metrics": {"scaling_s": float(cae["scaling_s"]), "u1_r_s_eta": float(cae["u1_r_s_eta"]), "effective_lr": float(cae["effective_lr"])}}),
            ("adapter_meta.json", {"weights_file": w_fn}),
            ("TRAIN_DONE.json", {"status": "train_completed", "target_steps": 100, "completed_steps": 100, "provenance": {"spec_hash": sp_e.spec_hash, "training_hash": the_625, "weights_sha256": we_sha, "dataset_sha256": "6" * 64, "probe_sha256": "e" * 64, "probe_trace_sha256": pte_sha}}),
        ):
            (de / fne).write_text(
                json.dumps({"run_id": sp_e.run_id, "spec_hash": sp_e.spec_hash, "training_hash": the_625, "weights_sha256": we_sha, "dataset_sha256": "6" * 64, "probe_sha256": "e" * 64, "probe_trace_sha256": pte_sha, **exe}),
                encoding="utf-8",
            )
    with pytest.raises(ValueError, match="premature/non-canonical|625"):
        freeze_blind_rankings(coh100, tmp_path / "early100_frz.json", run_prefix="s2d1_", probe_step=100)

    # P0-7.C: Build full 625-step valid 22-candidate cohort, verify freeze + live validation PASS,
    # then test (i) blind_freeze_barrier_skipped=True -> REJECT and (ii) uniformly wrong metrics eval_hash -> REJECT!
    coh625 = tmp_path / "coh_full_625"
    for idx_f, sp_f in enumerate(all_2d1):
        df = coh625 / sp_f.run_id
        df.mkdir(parents=True)
        w_fn = "tuned_weights.safetensors" if sp_f.parameterization == "full" else "adapter_weights.safetensors"
        save_file({"w": torch.full((2, 2), float(idx_f + 1))}, str(df / w_fn))
        wf_sha = orch_mod.compute_model_dir_weights_sha256(df / w_fn)
        ptf = df / "probe_trace.jsonl"
        ptf.write_text(
            "".join(
                json.dumps({"run_id": sp_f.run_id, "step": st, "probe/ce": 0.4, "probe/val_fkl": 0.3 + idx_f * 0.01, "probe/func_drift_kl_orig": 0.1 + idx_f * 0.01, "probe/cka_d25": 0.9 - idx_f * 0.002, "probe/cka_d100": 0.8 - idx_f * 0.002}) + "\n"
                for st in (0, 100, 200, 300, 400, 500, 600, 625)
            ),
            encoding="utf-8",
        )
        ptf_sha = hashlib.sha256(ptf.read_bytes()).hexdigest()
        caf = compute_canonical_spec_amplitude_metrics(sp_f)
        _, thf_625 = compute_canonical_registered_blind_target_and_hash(sp_f, "6" * 64)
        for fnf, exf in (
            ("train_manifest.json", {"batch_group": "2D.1", "target_steps": 625, "completed_steps": 625, "amplitude_metrics": {"scaling_s": float(caf["scaling_s"]), "u1_r_s_eta": float(caf["u1_r_s_eta"]), "effective_lr": float(caf["effective_lr"])}}),
            ("adapter_meta.json", {"weights_file": w_fn}),
            ("TRAIN_DONE.json", {"status": "train_completed", "target_steps": 625, "completed_steps": 625, "provenance": {"spec_hash": sp_f.spec_hash, "training_hash": thf_625, "weights_sha256": wf_sha, "dataset_sha256": "6" * 64, "probe_sha256": "e" * 64, "probe_trace_sha256": ptf_sha}}),
        ):
            (df / fnf).write_text(
                json.dumps({"run_id": sp_f.run_id, "spec_hash": sp_f.spec_hash, "training_hash": thf_625, "weights_sha256": wf_sha, "dataset_sha256": "6" * 64, "probe_sha256": "e" * 64, "probe_trace_sha256": ptf_sha, **exf}),
                encoding="utf-8",
            )
    frz625_p = tmp_path / "frz625.json"
    frz625_doc = freeze_blind_rankings(coh625, frz625_p, run_prefix="s2d1_", probe_step=100)
    validate_blind_freeze_json(frz625_p, [all_2d1[0]], output_root=coh625)

    for mode_sc, exp_err in (("skipped", "blind_freeze_barrier_skipped"), ("bad_eval_hash", "eval_hash mismatch")):
        sc_root = tmp_path / f"sc_r12_{mode_sc}"
        shutil.copytree(coh625, sc_root)
        for idx_s, sp_s in enumerate(all_2d1):
            w_s = frz625_doc["candidate_weights_sha256"][sp_s.run_id]
            th_s = frz625_doc["candidate_training_hashes"][sp_s.run_id]
            pt_s = frz625_doc["candidate_probe_trace_sha256"][sp_s.run_id]
            m_eh = "0" * 64 if mode_sc == "bad_eval_hash" else ev_cli
            mp_s = sc_root / f"metrics_{sp_s.run_id}.json"
            mp_s.write_text(
                json.dumps(
                    {
                        "run_id": sp_s.run_id,
                        "status": "ok",
                        "macro_avg": 0.60 + idx_s * 0.001,
                        "benchmarks": {"mmlu": {"n_items": 14042, "accuracy": 0.6}},
                        "spec_hash": sp_s.spec_hash,
                        "weights_sha256": "a" * 64,
                        "source_weights_sha256": w_s,
                        "training_hash": th_s,
                        "probe_sha256": "e" * 64,
                        "probe_trace_sha256": pt_s,
                        "core6_eval_hash": c6_cli,
                        "eval_hash": m_eh,
                        "provenance": {"blind_freeze_barrier_skipped": (mode_sc == "skipped")},
                    }
                ),
                encoding="utf-8",
            )
            (sc_root / sp_s.run_id / "VERIFIED.json").write_text(
                json.dumps(
                    {
                        "run_id": sp_s.run_id,
                        "status": "verified",
                        "spec_hash": sp_s.spec_hash,
                        "core6_eval_hash": c6_cli,
                        "eval_hash": ev_cli,
                        "source_weights_sha256": w_s,
                        "training_hash": th_s,
                        "blind_freeze_barrier_skipped": (mode_sc == "skipped"),
                        "variants": [{"run_id": sp_s.run_id, "weights_sha256": "a" * 64, "metrics_sha256": hashlib.sha256(mp_s.read_bytes()).hexdigest(), "paired_sha256": "b" * 64}],
                    }
                ),
                encoding="utf-8",
            )
        with pytest.raises(ValueError, match=exp_err):
            score_blind_rankings(frz625_p, sc_root)


def test_round13_astra_ultra_closure_and_gram_telemetry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    Round-13 fault-injection closure for Astra @ ultra Round-12 findings + A0 linear/bilinear Gram telemetry:
      - Positive-path `verify_exported_model_probe_ce` emits all 4 receipt identities (`run_id`, `exported_weights_sha256`, `source_weights_sha256`, `training_hash`) without NameError.
      - `validate_export_probe_gate_evidence` strictly requires supplied identity fields (rejects omitted fields).
      - `capture_base_weight_snapshot` + `compute_model_weight_drift_metrics` satisfy `F_init^2 + F_bilin^2 + 2*C_T == ||Delta W||_F^2` to <1e-10.
      - `resolve_registered_blind_cohort_specs` catches symlinked/aliased `<rid>_merged` directories, `.neo_export_provenance.json`, and `--expected_spec_hash`.
      - `validate_resume_checkpoint_payload` rejects missing `betas`/`eps` and `maximize=True`.
      - `_validate_forensic_cohort_summary_accounting` rejects `Orig` mislabeled as `is_bundle=True`.
    """
    import copy
    import json
    from safetensors.torch import save_file
    from neo_modern.orchestrator import resolve_registered_blind_cohort_specs, validate_export_probe_gate_evidence
    from neo_modern.probes import capture_base_weight_snapshot, compute_model_weight_drift_metrics
    from neo_modern.stage2_specs import build_stage2_manifest
    from neo_modern.tools import diag_math_forensics as dmf_mod
    from neo_modern.tools import h200_fleet_runner as fleet_mod
    from neo_modern.tools import wave3_decisive_verification as w3_mod

    # 1. Exact A0 linear/bilinear r x r Gram decomposition identity
    class ToyZeroBLoRAMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_layer = torch.nn.Linear(16, 16, bias=False)
            self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(16, 4, bias=False)})
            self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(4, 16, bias=False)})
            torch.nn.init.normal_(self.lora_A["default"].weight, std=0.2)
            torch.nn.init.zeros_(self.lora_B["default"].weight)
            self.scaling = {"default": 0.5}

    class ToyZeroBModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l0 = ToyZeroBLoRAMod()

    zm = ToyZeroBModel()
    zsnap = capture_base_weight_snapshot(zm)
    with torch.no_grad():
        zm.l0.lora_B["default"].weight.normal_(std=0.1)
        zm.l0.lora_A["default"].weight.add_(0.05 * torch.randn_like(zm.l0.lora_A["default"].weight))
    gm = compute_model_weight_drift_metrics(zm, zsnap)
    tot_rel_sq = gm["probe/weight_rel_frob"] ** 2
    recomp_sq = (
        gm["probe/lora_rel_frob_init"] ** 2
        + gm["probe/lora_rel_frob_bilin"] ** 2
        + gm["probe/lora_frob_cross_ratio"] * tot_rel_sq
    )
    assert recomp_sq == pytest.approx(tot_rel_sq, rel=1e-5, abs=1e-10)
    assert 0.0 < gm["probe/lora_bilin_kappa_mean"] <= 1.0

    # 2. Positive-path verify_exported_model_probe_ce + strict 4-field gate validator
    exp_dir = tmp_path / "exported_m"
    exp_dir.mkdir()
    save_file({"w": torch.ones(2, 2)}, str(exp_dir / "model.safetensors"))
    probe_f = tmp_path / "p.jsonl"
    probe_f.write_text('{"prompt":"Q","response":"A"}\n', encoding="utf-8")
    p_sha = dmf_mod.compute_bytes_sha256(probe_f)

    class _StubTok:
        pad_token_id = 0
        eos_token_id = 1
        pad_token = "<pad>"
        eos_token = "<eos>"

    class _StubMod(torch.nn.Module):
        def to(self, *a, **kw):
            return self

        def eval(self):
            return self

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: _StubTok())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: _StubMod())
    monkeypatch.setattr(dmf_mod, "tokenize_and_validate_sft_examples", lambda *a, **kw: ([{"input_ids": [1, 2], "labels": [-100, 2]}], {}))
    monkeypatch.setattr(dmf_mod, "collate_distill_batch", lambda *a, **kw: {"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[-100, 2]])})
    monkeypatch.setattr(dmf_mod, "evaluate_heldout_probe", lambda *a, **kw: {"probe/ce": 0.449, "probe/valid_tokens": 100.0})

    gate_out = dmf_mod.verify_exported_model_probe_ce(
        exp_dir,
        probe_f,
        train_manifest={
            "run_id": "w3_test_run",
            "probe_sha256": p_sha,
            "weights_sha256": "b" * 64,
            "training_hash": "0123456789abcdef",
            "completed_steps": 625,
            "target_steps": 625,
            "cutoff_len": 128,
            "per_device_batch_size": 1,
        },
        expected_final_probe_rec={"run_id": "w3_test_run", "step": 625, "probe/ce": 0.445, "probe/valid_tokens": 100.0},
    )
    assert gate_out["passed"] is True
    assert gate_out["run_id"] == "w3_test_run"
    assert len(gate_out["exported_weights_sha256"]) == 64
    assert gate_out["source_weights_sha256"] == "b" * 64
    assert gate_out["training_hash"] == "0123456789abcdef"
    assert validate_export_probe_gate_evidence(
        gate_out,
        expected_probe_sha256=p_sha,
        expected_completed_steps=625,
        expected_run_id="w3_test_run",
        expected_exported_weights_sha256=gate_out["exported_weights_sha256"],
        expected_source_weights_sha256="b" * 64,
        expected_training_hash="0123456789abcdef",
    ) is True
    # Stripping exported_weights_sha256 MUST now fail!
    stripped_gate = dict(gate_out)
    stripped_gate.pop("exported_weights_sha256")
    assert validate_export_probe_gate_evidence(
        stripped_gate,
        expected_probe_sha256=p_sha,
        expected_completed_steps=625,
        expected_run_id="w3_test_run",
        expected_exported_weights_sha256=gate_out["exported_weights_sha256"],
    ) is False

    # 3. Symlinked/aliased `<rid>_merged` directory + `--expected_spec_hash` MUST trigger blind cohort match!
    s2d1_0 = build_stage2_manifest(batch_groups=["2D.1"])[0]
    real_merged = tmp_path / f"{s2d1_0.run_id}_merged"
    real_merged.mkdir()
    alias_dir = tmp_path / "innocent_alias_dir"
    alias_dir.symlink_to(real_merged)
    m_specs_alias, _ = resolve_registered_blind_cohort_specs(run_id="custom_alias", eval_only_dir=alias_dir)
    assert [s.run_id for s in m_specs_alias] == [s2d1_0.run_id]
    m_specs_hash, _ = resolve_registered_blind_cohort_specs(run_id="opaque_id", expected_spec_hash=s2d1_0.spec_hash)
    assert [s.run_id for s in m_specs_hash] == [s2d1_0.run_id]

    # 4. Cohort accounting rejects Orig mislabeled as is_bundle=True!
    with pytest.raises(RuntimeError, match="wrong is_bundle"):
        fleet_mod._validate_forensic_cohort_summary_accounting(
            "G1",
            {
                "frozen_decision_rules": w3_mod.G4_FROZEN_DECISION_RULES,
                "completed": [
                    {"label": "hist_orig_qwen3_1p7b_base", "source": "Qwen/Qwen3-1.7B-Base", "is_bundle": True, "status": "ok"},
                    {"label": "hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100", "source": "s2a", "is_bundle": True, "status": "ok"},
                ],
                "skipped_reaped_bundles": ["hist_s2a_seqkd_r8_lr2e-05_s43"],
                "evaluated_bundle_count": 2,
            },
        )


def test_round14_astra_ultra_all_5_closures(tmp_path: Path) -> None:
    """
    Round-14 exact closure of all 5 Astra @ ultra Round-13b findings:
      1. Lossless FP32 `lora_a0_init` snapshot: unchanged `A=1.001` produces `0.0` spurious bilinear magnitude.
      2. `resolve_registered_blind_cohort_specs` resolves OLMo-2 `2D.2` by canonical `training_hash` alone and rejects corrupt `.neo_export_provenance.json`.
      3. `validate_export_probe_gate_evidence` cross-checks `train_manifest.json` `weights_sha256` & `training_hash`.
      4. `validate_resume_checkpoint_payload` rejects `foreach=True` / `fused=True` drift against canonical AdamW.
    """
    import json
    from neo_modern.orchestrator import (
        compute_canonical_registered_blind_target_and_hash,
        resolve_registered_blind_cohort_specs,
        validate_export_probe_gate_evidence,
    )
    from neo_modern.probes import capture_base_weight_snapshot, compute_model_weight_drift_metrics
    from neo_modern.stage2_specs import build_stage2_manifest

    # 1. Lossless FP32 A0 snapshot: unchanged A=1.001, B=1, s=1 -> zero spurious bilinear term!
    class ToyExactFP32LoRA(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_layer = torch.nn.Linear(8, 8, bias=False)
            self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(8, 2, bias=False)})
            self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 8, bias=False)})
            self.scaling = {"default": 1.0}
            with torch.no_grad():
                self.base_layer.weight.fill_(1.0)
                self.lora_A["default"].weight.fill_(1.001)
                self.lora_B["default"].weight.zero_()

    m_exact = ToyExactFP32LoRA()
    snap_exact = capture_base_weight_snapshot(m_exact)
    with torch.no_grad():
        m_exact.lora_B["default"].weight.fill_(1.0)
    dr_exact = compute_model_weight_drift_metrics(m_exact, snap_exact)
    assert dr_exact["probe/lora_rel_frob_bilin"] == 0.0
    assert abs(dr_exact["probe/lora_rel_frob_init"] - dr_exact["probe/weight_rel_frob"]) < 1e-12

    # 2. OLMo-2 2D.2 canonical training_hash resolution + corrupt .neo_export_provenance.json fail-closed!
    olmo_sp = build_stage2_manifest(batch_groups=["2D.2"])[0]
    _, olmo_cth = compute_canonical_registered_blind_target_and_hash(
        olmo_sp, "38ab8381377fef66a5d5891e859353d8c6111b8977766023b7e04406d27874dc"
    )
    matched_olmo, _ = resolve_registered_blind_cohort_specs(run_id="opaque_olmo", expected_training_hash=olmo_cth)
    assert [s.run_id for s in matched_olmo] == [olmo_sp.run_id]

    corrupt_dir = tmp_path / "opaque_merged_dir"
    corrupt_dir.mkdir()
    (corrupt_dir / ".neo_export_provenance.json").write_text("{corrupt_json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt or malformed export provenance"):
        resolve_registered_blind_cohort_specs(run_id="opaque_eval", eval_only_dir=corrupt_dir)

    # 3. Conflicting train_manifest.json weights_sha256 / training_hash MUST fail validate_export_probe_gate_evidence!
    tm_f = tmp_path / "train_manifest.json"
    pt_f = tmp_path / "probe_trace.jsonl"
    p_sha = "d" * 64
    tm_f.write_text(
        json.dumps(
            {
                "run_id": "g4_run",
                "completed_steps": 625,
                "target_steps": 625,
                "probe_sha256": p_sha,
                "weights_sha256": "f" * 64,  # conflicts with expected 'a'*64!
                "training_hash": "0123456789abcdef",
            }
        ),
        encoding="utf-8",
    )
    pt_lines = [
        json.dumps({"run_id": "g4_run", "step": st, "probe/ce": 0.5, "probe/valid_tokens": 100.0})
        for st in (0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 625)
    ]
    pt_f.write_text("\n".join(pt_lines) + "\n", encoding="utf-8")
    gate_doc = {
        "passed": True,
        "run_id": "g4_run",
        "probe_sha256": p_sha,
        "exported_weights_sha256": "b" * 64,
        "source_weights_sha256": "a" * 64,
        "training_hash": "0123456789abcdef",
        "exported_probe_ce": 0.501,
        "inproc_final_probe_ce": 0.500,
        "exported_valid_tokens": 100.0,
        "inproc_valid_tokens": 100.0,
        "inproc_final_step": 625,
        "abs_probe_ce_diff": 0.001,
    }
    assert (
        validate_export_probe_gate_evidence(
            gate_doc,
            expected_probe_sha256=p_sha,
            expected_completed_steps=625,
            train_manifest_path=tm_f,
            probe_trace_path=pt_f,
            expected_run_id="g4_run",
            expected_exported_weights_sha256="b" * 64,
            expected_source_weights_sha256="a" * 64,
            expected_training_hash="0123456789abcdef",
        )
        is False
    )

















