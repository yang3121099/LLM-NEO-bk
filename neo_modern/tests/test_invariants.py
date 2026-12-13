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

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, output_hidden_states: bool = False, return_dict: bool = True):
            h0 = self.emb(input_ids)
            h1 = torch.tanh(self.q_proj(h0))
            logits = self.lm_head(h1)

            class Out:
                pass

            o = Out()
            o.logits = logits
            o.hidden_states = (h0, h1) if output_hidden_states else None
            return o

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
            self.config = type("Cfg", (), {"use_cache": False})()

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
            self.config = type("Cfg", (), {"use_cache": True})()
            self.emb = nn.Embedding(vocab, dim)
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, output_hidden_states: bool = False, return_dict: bool = True):
            h0 = self.emb(input_ids)
            h1 = torch.tanh(self.q_proj(h0))
            logits = self.lm_head(h1)
            return type("Out", (), {"logits": logits, "hidden_states": (h0, h1) if output_hidden_states else None})()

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
        mcq_evaluator=mock_mcq,
        vllm_evaluator=mock_vllm,
    )
    assert not merged_dir.exists()  # Immediately deleted!
    assert metrics["benchmarks"]["humaneval_plus"]["accuracy"] == 1.0
    m_file = res_dir / "metrics_run_001.json"
    assert m_file.exists() and m_file.stat().st_size < 500 * 1024
    assert Path(metrics["paired_file"]).exists()

    # Even if eval crashes, temporary merged directory MUST still be cleaned up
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
            mcq_evaluator=lambda *a: (_ for _ in ()).throw(RuntimeError("boom")),
        )
    assert not bad_dir.exists()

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
            self.config = type("Cfg", (), {"use_cache": True})()
            g = torch.Generator(device="cpu").manual_seed(1337)
            self.emb = nn.Embedding(vocab, dim)
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)
            with torch.no_grad():
                self.emb.weight.copy_(torch.randn(vocab, dim, generator=g) * 0.1)
                self.q_proj.weight.copy_(torch.randn(dim, dim, generator=g) * 0.1)
                self.lm_head.weight.copy_(torch.randn(vocab, dim, generator=g) * 0.1)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, output_hidden_states: bool = False, return_dict: bool = True):
            h0 = self.emb(input_ids)
            h1 = torch.tanh(self.q_proj(h0))
            logits = self.lm_head(h1)
            return type("Out", (), {"logits": logits, "hidden_states": (h0, h1) if output_hidden_states else None})()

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

    # Test GIT_REV fallback when git rev-parse fails
    import neo_modern.train_kd as tk_mod

    fake_rev_file = Path(tk_mod.__file__).resolve().parent / "GIT_REV"
    existed_before = fake_rev_file.exists()
    old_git_rev_fn = tk_mod.subprocess.check_output
    try:
        if not existed_before:
            fake_rev_file.write_text("deadbeef42\n", encoding="utf-8")
        monkeypatch.setattr(tk_mod.subprocess, "check_output", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no git")))
        rev = _git_revision()
        assert rev != "unknown"
    finally:
        monkeypatch.setattr(tk_mod.subprocess, "check_output", old_git_rev_fn)
        if not existed_before and fake_rev_file.exists():
            fake_rev_file.unlink()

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
    assert manifest["appended_eos_count"] == 4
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
    assert is_eval_completed(run_id, res_dir, out_root) is True
    assert is_run_completed(run_id, res_dir, out_root, require_eval=True) is True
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
    assert not p2[0].endswith("```python\n") and "```" not in (s2 or []) and ep2 == "plain_fewshot"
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
        sz = "2*3" if i < 20 else ("4*4" if i < 40 else "5*6")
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
    assert len(s2_manifest) >= 50
    assert len({s.run_id for s in s2_manifest}) == len(s2_manifest)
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

    # 45s cleaner: skips unverified run, cleans unretained adapter+resume_state, protects <150MB retained adapter!
    out_root = tmp_path / "pack_runs"
    res_dir = tmp_path / "pack_res"
    merged_root = tmp_path / "pack_merged"
    for rname, verified, retained in (("run_active", False, False), ("run_drop", True, False), ("run_keep", True, True)):
        rd = out_root / rname
        rd.mkdir(parents=True)
        (rd / "resume_state.pt").write_bytes(b"ckpt")
        (rd / "adapter_weights.safetensors").write_bytes(b"lora")
        (merged_root / f"{rname}_merged").mkdir(parents=True)
        (merged_root / f"{rname}_merged" / "model.safetensors").write_bytes(b"big")
        if verified:
            (rd / "EVAL_DONE.json").write_text('{"status": "completed"}', encoding="utf-8")
            (rd / "VERIFIED.json").write_text('{"status": "verified"}', encoding="utf-8")
        if retained:
            (rd / "retain_adapter.flag").write_text("retain", encoding="utf-8")

    cleaner = Stage2ArtifactCleaner(out_root, res_dir, merged_temp_root=merged_root)
    sweep = cleaner.sweep_once()
    assert "run_active" in sweep["skipped_unverified"]
    assert (out_root / "run_active" / "resume_state.pt").exists()
    assert not (out_root / "run_drop" / "resume_state.pt").exists()
    assert not (out_root / "run_drop" / "adapter_weights.safetensors").exists()
    assert not (merged_root / "run_drop_merged").exists()
    assert not (out_root / "run_keep" / "resume_state.pt").exists()
    assert (out_root / "run_keep" / "adapter_weights.safetensors").exists()
    assert "run_keep" in sweep["protected_adapters"]


