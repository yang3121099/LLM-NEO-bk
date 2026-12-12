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
    compute_horizon_and_format_health,
    compute_weight_delta_spectrum,
    debiased_linear_cka,
    debiased_linear_cka_feature,
    debiased_linear_cka_gram,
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
    verify_lora_scaling,
    wise_ft_merge_state_dict,
)
from neo_modern.train_kd import (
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

    deltas = extract_lora_deltas_fp32(stu)
    saved_path = export_wise_ft_model(base, tmp_path / "exported", delta_state_dict=deltas, lam=0.5, out_dtype=torch.bfloat16)
    assert (saved_path / "model.safetensors").exists()

    batch = collate_distill_batch(kept_pres, pad_token_id=0)
    probe_metrics = evaluate_heldout_probe(stu, teacher, [batch], objective="skl")
    assert "probe/cka_mean" in probe_metrics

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
