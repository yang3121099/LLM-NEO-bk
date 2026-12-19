"""Comprehensive Unit, Edge-Case & Round-2 Regression Tests for HCD, CPD, SCOPE-10, BFCL, Dual-vLLM, and Batch-04."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import py_compile
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest
import torch

from neo_modern.batch04_8xh200_lane_runner import (
    LINUX_AF_UNIX_MAX_SAFE_RPC_BASE_LEN,
    PILLARS_BY_ID,
    build_whitelisted_offline_worker_env,
    check_prestaged_pillar_models_and_corpora,
    compute_terminal_llama31_stop_mass_from_logits,
    export_verified_json_copy,
    plan_2gpu_lane_for_pillar,
    resolve_selected_pillars,
    run_batch04_pillar_lane,
    strip_llama31_trailing_stop_ids,
    write_strict_acceptance_json,
)
from neo_modern.bfcl_agentic_audit import (
    build_embedded_canonical_bfcl_slice,
    check_bfcl_ast_match,
    format_bfcl_prompt,
    score_bfcl_three_score_generations,
)
from neo_modern.colab_demos_and_dual_vllm import (
    build_demo3_hcd_11arm_specs,
    collect_model_eos_ids_permissive,
    generate_cpd_hazard_swap_completions,
    run_demo0_stop_margin_carryover,
    run_dual_vllm_worker_pool,
)
from neo_modern.contract_audit_eval import verify_frozen_stage2_files_untouched
from neo_modern.hcd import (
    compute_hcd_or_control_loss,
    cpd_hazard_swap_logprobs,
    resolve_union_stop_ids,
    summarize_2x2_cpd_factorial,
)
from neo_modern.orchestrator import ExperimentSpec, compute_spec_hash
from neo_modern.probes import compute_weight_delta_spectrum
from neo_modern.step3_scale_crossfamily_fleet import (
    EXPECTED_STEP3_VERSION,
    REPO_ROOT,
    build_step3_specs,
    resolve_fleet_v42_gpu_slots,
    verify_step3_preregistration_binding,
)
from neo_modern.tools.scope10 import (
    SCOPE10_DIVERGENCES,
    analyze_lora_state_dict_spectrum,
    compute_addendum4_schedule_invariants,
    compute_gate_closed_mass,
    compute_logit_gradient_matrix_for_divergence,
    compute_lora_intruder_count_against_base,
    compute_lora_pair_singular_values_exact,
    compute_singular_invariants_from_sv,
    predict_scope10_gamma_star,
    summarize_scope10_gradient_accumulators,
)


def test_all_new_modules_compile_and_locked_13_files_untouched() -> None:
    """Verify byte-for-byte immutability of all 13 locked files and `py_compile` of all new modules."""
    verify_frozen_stage2_files_untouched(log_banner=False)
    verified = verify_step3_preregistration_binding()
    assert len(verified) == 13
    for rel in (
        "neo_modern/hcd.py",
        "neo_modern/tools/scope10.py",
        "neo_modern/bfcl_agentic_audit.py",
        "neo_modern/colab_demos_and_dual_vllm.py",
        "neo_modern/batch04_8xh200_lane_runner.py",
    ):
        py_compile.compile(str(REPO_ROOT / rel), doraise=True)


def test_hcd_invariance_per_row_teacher_labels_and_continue_weighting() -> None:
    """
    Verify:
      1. Teacher stop-logit shifts (+-4 / +-25 nats) change HCD loss and student gradients by exact 0.0.
      2. Per-row cross-sample label shift misalignment is rejected even when flattened batch concatenation matches (`Astra R2 #7`).
    """
    torch.manual_seed(7)
    bsz, seq_len, vocab = 2, 10, 48
    stop_ids = resolve_union_stop_ids([2], [17, 47])

    s_base = torch.randn(bsz, seq_len, vocab)
    t_base = torch.randn(bsz, seq_len, vocab)
    o_base = torch.randn(bsz, seq_len, vocab)
    labels = torch.tensor(
        [
            [-100, -100, -100, 5, 6, 7, 8, 9, 10, 2],
            [-100, -100, 11, 12, 13, 14, 15, 16, 17, -100],
        ]
    )

    t_shifted = t_base.clone()
    t_shifted[..., list(stop_ids)] += torch.tensor([4.0, -4.0, 25.0])

    for smode in ("keep", "label", "free"):
        s1 = s_base.clone().requires_grad_(True)
        s2 = s_base.clone().requires_grad_(True)
        o1 = compute_hcd_or_control_loss(
            s1, labels, t_base, stop_token_ids=stop_ids, orig_student_logits=o_base, arm_mode="hcd", stop_mode=smode
        )
        o2 = compute_hcd_or_control_loss(
            s2, labels, t_shifted, stop_token_ids=stop_ids, orig_student_logits=o_base, arm_mode="hcd", stop_mode=smode
        )
        assert torch.equal(o1.loss, o2.loss)
        o1.loss.backward()
        o2.loss.backward()
        assert s1.grad is not None and s2.grad is not None
        assert torch.equal(s1.grad, s2.grad)
        if smode == "free":
            assert float(s1.grad[..., list(stop_ids)].abs().max().item()) == 0.0

    # Cross-sample flattened match (row 0 loses token `2`, row 1 prepends token `2` -> same flat vector!) MUST fail!
    bad_t_labels = torch.tensor(
        [
            [-100, -100, -100, 5, 6, 7, 8, 9, 10, -100],
            [-100, 2, 11, 12, 13, 14, 15, 16, 17, -100],
        ]
    )
    with pytest.raises(ValueError, match="Per-sample supervised response mismatch"):
        compute_hcd_or_control_loss(
            s_base, labels, t_base, teacher_labels=bad_t_labels, stop_token_ids=stop_ids, orig_student_logits=o_base
        )


def test_simpleopd_exact_extreme_tail_leakage_vs_hcd_zero_grad() -> None:
    """Verify SimpleOPD matches closed-form `h_S(1-h_S)ln[(1-h_T)/(1-h_S)]` at extreme `-60` teacher logits."""
    vocab = 8
    stop_ids = [0]
    content_logits = torch.zeros(vocab - 1)
    z_stu = torch.cat([torch.tensor([1.5]), content_logits]).view(1, 1, vocab).repeat(1, 2, 1)
    z_orig = z_stu.clone()
    z_tea = torch.cat([torch.tensor([-60.0]), content_logits]).view(1, 1, vocab).repeat(1, 2, 1)
    labels = torch.tensor([[-100, 3]])

    s_sopd = z_stu.clone().requires_grad_(True)
    out_sopd = compute_hcd_or_control_loss(
        s_sopd, labels, z_tea, stop_token_ids=stop_ids, orig_student_logits=z_orig, arm_mode="simpleopd_mask_kl"
    )
    out_sopd.loss.backward()
    assert s_sopd.grad is not None
    grad_stop = float(s_sopd.grad[0, 0, 0].item())
    h_s = float(torch.softmax(z_stu[0, 0].double(), dim=-1)[0].item())
    h_t = float(torch.softmax(z_tea[0, 0].double(), dim=-1)[0].item())
    expected = h_s * (1.0 - h_s) * math.log((1.0 - h_t) / (1.0 - h_s))
    assert pytest.approx(grad_stop, rel=1e-5, abs=1e-6) == expected


def test_cpd_large_vocab_151936_self_swap_tie_argmax_and_kvless_decoder() -> None:
    """Verify `V=151,936` `[16.5, 0, ..., 0]` self-swap passes `1e-4` gate (`Astra R2 #5`) & `[32,32,32]` keeps argmax=0."""
    z_tie = torch.tensor([[32.0, 32.0, 32.0]])
    lq_self, diag = cpd_hazard_swap_logprobs(z_tie, z_tie, stop_token_ids=[2])
    assert int(torch.argmax(lq_self, dim=-1).item()) == 0
    assert diag["cpd_max_prob_norm_error"] < 1e-6

    z_qwen = torch.zeros((1, 151936), dtype=torch.float32)
    z_qwen[0, 0] = 16.5
    _, diag_qwen = cpd_hazard_swap_logprobs(z_qwen, z_qwen, stop_token_ids=[151643, 151645])
    assert diag_qwen["cpd_max_prob_norm_error"] < 1e-5

    class _KvLessDummyModel(torch.nn.Module):
        def __init__(self, emit_stop_at_len: int) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.emit_stop_at_len = emit_stop_at_len

        def forward(self, input_ids: torch.Tensor, attention_mask: Any = None, **kwargs: Any) -> Any:
            bsz, seq_l = input_ids.shape
            logits = torch.full((bsz, seq_l, 6), -5.0)
            logits[:, -1, 5 if seq_l >= self.emit_stop_at_len else 2] = 8.0
            return SimpleNamespace(logits=logits, past_key_values=None)

    class _DummyTok:
        def __init__(self) -> None:
            self.padding_side = "right"
            self.pad_token_id = None

        def __call__(self, prompts: List[str], **kwargs: Any) -> Dict[str, torch.Tensor]:
            n = len(prompts)
            return {"input_ids": torch.ones((n, 2), dtype=torch.long), "attention_mask": torch.ones((n, 2), dtype=torch.long)}

        def decode(self, ids: List[int], **kwargs: Any) -> str:
            return ",".join(str(x) for x in ids)

    tok = _DummyTok()
    outs, cpd_diag = generate_cpd_hazard_swap_completions(
        content_model=_KvLessDummyModel(99),
        hazard_model=_KvLessDummyModel(4),
        tokenizer=tok,
        prompts=["p1", "p2"],
        stop_token_ids=[5],
        max_new_tokens=8,
    )
    assert all(o["ended_with_eos"] for o in outs)
    assert cpd_diag["cpd_max_kl_content"] < 1e-9
    assert tok.padding_side == "right" and tok.pad_token_id is None


def test_scope10_exact_probes_intruder_parity_and_tensor_dict_lookup() -> None:
    """Verify `scope10` matches locked `probes.compute_weight_delta_spectrum` (`Opus R2 #3` & `Astra R2 #2, #4`)."""
    inv_tiny = compute_singular_invariants_from_sv(torch.tensor([1e-8]), nominal_rank=16)
    assert pytest.approx(inv_tiny.k_1_stable_rank, abs=1e-12) == 1.0
    inv_huge = compute_singular_invariants_from_sv(torch.tensor([1e200, 1e200], dtype=torch.float64), nominal_rank=16)
    assert pytest.approx(inv_huge.k_1_stable_rank, abs=1e-12) == 2.0

    # Rectangular 12 x 8 base matrix with rank-8 row space leaving 4 orthogonal left singular directions in R^12
    torch.manual_seed(123)
    w0 = torch.randn(12, 8, dtype=torch.float32) * 0.5
    b = torch.randn(12, 4, dtype=torch.float32) * 5.0
    a = torch.randn(4, 8, dtype=torch.float32) * 5.0
    expected_stats = compute_weight_delta_spectrum(2.0 * (b @ a), w0, top_k=16, base_compare_k=None, intruder_cos_threshold=0.5)
    got_intr = compute_lora_intruder_count_against_base(b, a, w0, scaling=2.0, top_k=16, cosine_threshold=0.5)
    assert got_intr["intruder_count"] == int(expected_stats.intruder_count or 0)

    # Test analyze_lora_state_dict_spectrum when base_weights_by_module holds multi-element Tensors (`Astra R2-P0 #2`!)
    sd = {
        "base_model.model.layers.0.self_attn.o_proj.lora_A.weight": a,
        "base_model.model.layers.0.self_attn.o_proj.lora_B.weight": b,
    }
    base_map = {"layers.0.self_attn.o_proj.weight": w0, "base_model.model.layers.0.self_attn.o_proj": w0}
    rep = analyze_lora_state_dict_spectrum(sd, lora_alpha=8.0, learning_rate=2e-5, base_weights_by_module=base_map)
    assert rep["audited_intruder_layers"] == 1
    assert rep["total_intruder_count"] == got_intr["intruder_count"]


def test_bfcl_strict_score_b_rejects_fences_and_unclosed_eos() -> None:
    """Verify `Score B` rejects bare natural EOS without `</tool_call>` AND markdown fences inside `<tool_call>` (`Astra R2 #6`)."""
    it0 = build_embedded_canonical_bfcl_slice()[0]
    correct_json = json.dumps({"name": it0.expected_func_name, "arguments": it0.expected_args})

    # Case 1: unclosed tag with ended_with_eos=True -> Score B MUST be 0%!
    # Case 2: markdown ```json fence inside closed </tool_call> -> Score B MUST be 0%!
    rep = score_bfcl_three_score_generations(
        [it0, it0],
        raw_generations=[
            {"text": "Let us call (1) first: " + correct_json, "ended_with_eos": True, "num_tokens": 30},
            {"text": correct_json, "ended_with_eos": True, "num_tokens": 20},
        ],
        wrapped_generations=[
            {"text": correct_json, "ended_with_eos": True, "stop_reason": "", "num_tokens": 20},
            {"text": f"```json\n{correct_json}\n```</tool_call>", "ended_with_eos": True, "stop_reason": "</tool_call>", "num_tokens": 25},
        ],
        dataset_sha256="c" * 64,
        run_id="strict_r2_test",
    )
    # Notice raw[0] had prose "call (1)" before JSON, and known_tool_names prevented false shadow -> Score A = 100%!
    assert rep["score_a_first_call_extracted_ast_pct"] == 100.0
    assert rep["score_b_contract_wrapped_ast_pct"] == 0.0


def test_demo0_real_locked_schema_and_demo4_permissive_olmo3_eos(tmp_path: Path) -> None:
    """Verify `Demo-0` accepts real locked `final_natural_eos` (`Opus R2-P0 #2`) & `Demo-4` resolves `Olmo-3` (`Opus R2-P1 #5`)."""
    orig_real = [{"id": f"gsm_{i}", "final_natural_eos": True, "num_tokens": 140} for i in range(40)]
    kbare_real = [{"id": f"gsm_{i}", "final_natural_eos": ((i // 2) % 10 == 0), "num_tokens": 2048} for i in range(40)]
    d0 = run_demo0_stop_margin_carryover({"orig": orig_real, "kbare": kbare_real}, orig_arm_id="orig")
    assert d0["max_new_tokens_budget"] == 2048
    assert d0["all_arms_within_5pp"]

    olmo3_dir = tmp_path / "allenai__Olmo-3-1025-7B-Instruct"
    olmo3_dir.mkdir()
    (olmo3_dir / "config.json").write_text('{"model_type": "olmo3", "eos_token_id": [100257, 100278]}', encoding="utf-8")
    assert collect_model_eos_ids_permissive(olmo3_dir) == {100257, 100278}


def test_batch04_short_vllm_rpc_orphan_shard_llama_strip_and_2slot_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `VLLM_RPC_BASE_PATH <= 66` (`Opus R2-P0 #1`), orphan shard rejection (`Astra R2 #12`), byte-exact copy, & 2-slot rule."""
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-aws")
    slots_2 = resolve_fleet_v42_gpu_slots(execution_mode="node_pool", env={"CUDA_VISIBLE_DEVICES": "GPU-1111,GPU-2222"})
    deep_work = tmp_path / ("very_long_cluster_work_root_dir_" + "x" * 40) / "lane_P2_QWEN3_14B_FROM_32B" / "smoke_isolated"
    w_env = build_whitelisted_offline_worker_env(work_dir=deep_work, slot=slots_2[0], rpc_root_dir=Path("/var/tmp"))
    assert len(w_env["VLLM_RPC_BASE_PATH"]) <= LINUX_AF_UNIX_MAX_SAFE_RPC_BASE_LEN
    assert "AWS_SECRET_ACCESS_KEY" not in w_env

    # Byte-exact export_verified_json_copy preserves exact SHA-256 (`Astra R2 #14`)
    src_j = tmp_path / "src_metrics.json"
    src_j.write_bytes(b'{"macro_avg":0.7125,"run_id":"r1"}')  # no trailing newline!
    dst_j = tmp_path / "dst_metrics.json"
    export_verified_json_copy(src_j, dst_j)
    assert hashlib.sha256(src_j.read_bytes()).hexdigest() == hashlib.sha256(dst_j.read_bytes()).hexdigest()

    # Orphan `model-00001-of-00004.safetensors` WITHOUT `index.json`:
    # - In formal (`is_smoke=False`) mode: MUST fail closed (`FileNotFoundError`) and forbid `allow_skip_missing_gated_llama=True` (`Addendum 4C Gate G4`)!
    # - In smoke (`is_smoke=True, allow_skip_missing_gated_llama=True`) mode: emits `SKIPPED_NO_GATED_TOKEN` (`Astra R2 #12`)
    pre = tmp_path / "pre"
    p3_dir = pre / "models" / "meta-llama__Llama-3.1-8B-Base"
    p3_dir.mkdir(parents=True)
    (p3_dir / "config.json").write_text('{"model_type": "llama", "eos_token_id": 128001}', encoding="utf-8")
    (p3_dir / "model-00001-of-00004.safetensors").write_bytes(b"orphan_shard")
    p3 = resolve_selected_pillars("P3")[0]
    with pytest.raises(FileNotFoundError):
        run_batch04_pillar_lane(
            pillar=p3, work_dir=tmp_path / "w_formal", prestage_assets_dir=pre, output_root=tmp_path / "out_formal", slots=slots_2, is_smoke=False
        )
    with pytest.raises(ValueError, match="strictly prohibited outside `is_smoke=True`"):
        run_batch04_pillar_lane(
            pillar=p3,
            work_dir=tmp_path / "w_formal2",
            prestage_assets_dir=pre,
            output_root=tmp_path / "out_formal2",
            slots=slots_2,
            is_smoke=False,
            allow_skip_missing_gated_llama=True,
        )
    rep = run_batch04_pillar_lane(
        pillar=p3,
        work_dir=tmp_path / "w",
        prestage_assets_dir=pre,
        output_root=tmp_path / "out",
        slots=slots_2,
        is_smoke=True,
        allow_skip_missing_gated_llama=True,
    )
    assert rep["status"] == "SKIPPED_NO_GATED_TOKEN"
    assert w_env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"

    # Reject accidental 1-GPU or 8-GPU lane binding unless explicitly overridden (`Astra R2 #15`)
    slots_1 = resolve_fleet_v42_gpu_slots(execution_mode="node_pool", env={"CUDA_VISIBLE_DEVICES": "GPU-1111"})
    with pytest.raises(ValueError, match="requires exactly 2 GPU slots"):
        run_batch04_pillar_lane(
            pillar=p3, work_dir=tmp_path / "w1", prestage_assets_dir=pre, output_root=tmp_path / "out1", slots=slots_1
        )

    # Strip all 3 Llama-3.1 stop tokens (`128008` / `128009`) and reject empty responses (`Astra R2 #13`)
    class _MockLlamaTok:
        def encode(self, txt: str, add_special_tokens: bool = True) -> List[int]:
            base = [128000] if add_special_tokens else []
            if txt == "Q:":
                return base + [10, 11]
            if txt == "Q:Ans":
                return base + [10, 11, 42, 43, 128009]
            return base

    mtok = _MockLlamaTok()
    assert strip_llama31_trailing_stop_ids("Q:", "   ", mtok, {128001}) is None
    assert strip_llama31_trailing_stop_ids("Q:", "Ans", mtok, {128001}) == [128000, 10, 11, 42, 43]


def test_round3_dual_vllm_util_patch_permissive_eos_bfcl_cache_and_single_gpu_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Round-3 fixes: `invoke_three_score_with_patched_vllm_util`, path-invariant EOS, V=151936 cross-CPD, & BFCL cache."""
    import inspect
    from neo_modern import contract_audit_eval as cae
    from neo_modern.batch04_8xh200_lane_runner import _is_valid_cached_bfcl_json
    from neo_modern.colab_demos_and_dual_vllm import invoke_three_score_with_patched_vllm_util

    # 1. Verify `invoke_three_score_with_patched_vllm_util` binds exact locked signature AND forwards 0.42 / 0.36 / 0.72!
    orig_sig = inspect.signature(cae.run_three_score_model_audit)
    observed_utils: List[float] = []

    def _fake_audit(model_path: str, **kwargs: Any) -> Dict[str, Any]:
        orig_sig.bind(model_path, **kwargs)  # proves zero unexpected kwargs!
        # Invoke currently patched `_vllm_generate_multi_batches` to observe injected `gpu_memory_utilization`
        cae._vllm_generate_multi_batches(model_path, [])
        return {"ok": True}

    def _fake_vllm_gen(model_path: str, batch_requests: Any, *, gpu_memory_utilization: float = 0.85, **kw: Any) -> Dict[str, Any]:
        observed_utils.append(gpu_memory_utilization)
        return {}

    monkeypatch.setattr(cae, "run_three_score_model_audit", _fake_audit)
    monkeypatch.setattr(cae, "_vllm_generate_multi_batches", _fake_vllm_gen)
    for u_test in (0.42, 0.36, 0.72):
        invoke_three_score_with_patched_vllm_util(vllm_util=u_test, model_path="/tmp/m", run_id="r", out_dir=tmp_path)
    assert observed_utils == [0.42, 0.36, 0.72]

    # 2. Path-invariant `collect_model_eos_ids_permissive` (HF snapshot hash dir + trailing slash + chat_template)
    snap_dir = tmp_path / "snapshots" / "0123456789abcdef"
    snap_dir.mkdir(parents=True)
    (snap_dir / "config.json").write_text('{"eos_token_id": 151643}', encoding="utf-8")
    (snap_dir / "generation_config.json").write_text('{"eos_token_id": 151643}', encoding="utf-8")

    class _ChatTemplateTok:
        eos_token_id = 151643
        unk_token_id = None
        chat_template = "{% for m in messages %}{{ m.content }}<|im_end|>{% endfor %}"

        def get_vocab(self) -> Dict[str, int]:
            return {"<|endoftext|>": 151643, "<|im_end|>": 151645}

        def convert_tokens_to_ids(self, s: str) -> int:
            return self.get_vocab()[s]

    # Even with chat_template containing <|im_end|> and snapshot path + trailing slash, Base stays {151643}!
    assert collect_model_eos_ids_permissive(str(snap_dir) + "/", _ChatTemplateTok()) == {151643}

    # 3. V=151,936 cross-swap CPD normalization error < 1e-5 (`Opus Note #26`)
    zc_big = torch.zeros((1, 151936), dtype=torch.float32)
    zh_big = torch.zeros((1, 151936), dtype=torch.float32)
    zc_big[0, 0] = 16.5
    zh_big[0, 151643] = 4.0
    _, diag_cross = cpd_hazard_swap_logprobs(zc_big, zh_big, stop_token_ids=[151643, 151645])
    assert diag_cross["cpd_max_prob_norm_error"] < 1e-5
    assert diag_cross["cpd_max_kl_content"] < 1e-6

    # 4. `_is_valid_cached_bfcl_json`: positive valid case + negative counterexamples (`Astra R4 #1` & `Opus Note #18`)
    from neo_modern.batch04_8xh200_lane_runner import main as batch04_main
    from neo_modern.colab_demos_and_dual_vllm import _compute_model_metadata_files_sha256

    prov = {"k": "v"}
    exp_ids = ["bfcl_00", "bfcl_01"]
    valid_bfcl = tmp_path / "valid_bfcl.json"
    base_bfcl_doc = {
        "run_id": "r1",
        "dataset_sha256": "d" * 64,
        "eval_gpu_uuid": "GPU-1",
        "cache_provenance": prov,
        "num_items": 2,
        "paired_items": [
            {
                "item_id": "bfcl_00",
                "ended_with_eos": True,
                "score_c_self_terminated_ast": True,
                "score_a_first_call_ast": True,
                "score_b_wrapped_contract_ast": True,
            },
            {
                "item_id": "bfcl_01",
                "ended_with_eos": False,
                "score_c_self_terminated_ast": False,
                "score_a_first_call_ast": True,
                "score_b_wrapped_contract_ast": False,
            },
        ],
        "score_c_raw_self_terminated_ast_pct": 50.0,
        "score_a_first_call_extracted_ast_pct": 100.0,
        "score_b_contract_wrapped_ast_pct": 50.0,
        "natural_eos_rate_pct": 50.0,
        "llama31_terminal_stop_mass": {
            "end_of_text_128001": 0.10,
            "eom_id_128008": 0.25,
            "eot_id_128009": 0.55,
            "sum_all_3_stops": 0.90,
            "num_evaluated_probe_sequences": 32,
        },
    }
    valid_bfcl.write_text(json.dumps(base_bfcl_doc), encoding="utf-8")
    assert _is_valid_cached_bfcl_json(
        valid_bfcl,
        run_id="r1",
        slot_gpu_uuid="GPU-1",
        bfcl_dataset_sha256="d" * 64,
        expected_item_ids=exp_ids,
        expected_prov=prov,
        require_llama_stop_mass=True,
        max_llama_probe_rows=32,
    )
    # Wrong item_id order / subset -> rejected!
    assert not _is_valid_cached_bfcl_json(
        valid_bfcl,
        run_id="r1",
        slot_gpu_uuid="GPU-1",
        bfcl_dataset_sha256="d" * 64,
        expected_item_ids=["bfcl_00", "bfcl_01", "bfcl_02"],
        expected_prov=prov,
        require_llama_stop_mass=True,
        max_llama_probe_rows=32,
    )
    # Score C=True with ended_with_eos=False -> rejected!
    impossible_c_doc = json.loads(json.dumps(base_bfcl_doc))
    impossible_c_doc["paired_items"][1]["score_c_self_terminated_ast"] = True
    impossible_c_doc["score_c_raw_self_terminated_ast_pct"] = 100.0
    bad_c_p = tmp_path / "bad_c.json"
    bad_c_p.write_text(json.dumps(impossible_c_doc), encoding="utf-8")
    assert not _is_valid_cached_bfcl_json(
        bad_c_p,
        run_id="r1",
        slot_gpu_uuid="GPU-1",
        bfcl_dataset_sha256="d" * 64,
        expected_item_ids=exp_ids,
        expected_prov=prov,
        require_llama_stop_mass=True,
        max_llama_probe_rows=32,
    )
    # Probe sequence count 65 > max 64 -> rejected!
    bad_pr_doc = json.loads(json.dumps(base_bfcl_doc))
    bad_pr_doc["llama31_terminal_stop_mass"]["num_evaluated_probe_sequences"] = 65
    bad_pr_p = tmp_path / "bad_pr.json"
    bad_pr_p.write_text(json.dumps(bad_pr_doc), encoding="utf-8")
    assert not _is_valid_cached_bfcl_json(
        bad_pr_p,
        run_id="r1",
        slot_gpu_uuid="GPU-1",
        bfcl_dataset_sha256="d" * 64,
        expected_item_ids=exp_ids,
        expected_prov=prov,
        require_llama_stop_mass=True,
        max_llama_probe_rows=64,
    )

    # Demo-3 metadata SHA changes when generation_config.json OR tokenizer.4.40.0.json changes (`Astra R4 #2, R5 #2`)
    sha_before = _compute_model_metadata_files_sha256(snap_dir)
    (snap_dir / "generation_config.json").write_text('{"eos_token_id": [151643, 151645]}', encoding="utf-8")
    sha_after = _compute_model_metadata_files_sha256(snap_dir)
    assert sha_before != sha_after
    (snap_dir / "tokenizer.4.40.0.json").write_text('{"version": "4.40.0"}', encoding="utf-8")
    sha_tok = _compute_model_metadata_files_sha256(snap_dir)
    assert sha_tok != sha_after
    (snap_dir / "chat_template.jinja").write_text("{{ messages[0]['content'] }}", encoding="utf-8")
    sha_jinja = _compute_model_metadata_files_sha256(snap_dir)
    assert sha_jinja != sha_tok
    (snap_dir / "chat_template.jinja").write_text("{{ messages[0]['content'] }}<|im_end|>", encoding="utf-8")
    assert _compute_model_metadata_files_sha256(snap_dir) != sha_jinja

    # Empty probe file (`max_llama_probe_rows=0`) and padded `item_id` (`"bfcl_00 "`) rejected (`Astra R5 #1`)
    assert not _is_valid_cached_bfcl_json(
        valid_bfcl,
        run_id="r1",
        slot_gpu_uuid="GPU-1",
        bfcl_dataset_sha256="d" * 64,
        expected_item_ids=exp_ids,
        expected_prov=prov,
        require_llama_stop_mass=True,
        max_llama_probe_rows=0,
    )
    padded_id_doc = json.loads(json.dumps(base_bfcl_doc))
    padded_id_doc["paired_items"][0]["item_id"] = "bfcl_00 "
    pad_p = tmp_path / "pad_id.json"
    pad_p.write_text(json.dumps(padded_id_doc), encoding="utf-8")
    assert not _is_valid_cached_bfcl_json(
        pad_p,
        run_id="r1",
        slot_gpu_uuid="GPU-1",
        bfcl_dataset_sha256="d" * 64,
        expected_item_ids=exp_ids,
        expected_prov=prov,
        require_llama_stop_mass=True,
        max_llama_probe_rows=32,
    )

    # 5. `allow_single_gpu_lane=True`: rejected when `is_smoke=False`, and single-GPU smoke P3 skip emits
    #    `SMOKE_SINGLE_GPU_DEBUG_ONLY` (NEVER `ACCEPTANCE_OK`) at both lane and master level (`Astra R4 #3`)!
    slots_1 = resolve_fleet_v42_gpu_slots(execution_mode="node_pool", env={"CUDA_VISIBLE_DEVICES": "GPU-1111"})
    p3 = resolve_selected_pillars("P3")[0]
    with pytest.raises(ValueError, match="restricted strictly to `is_smoke=True`"):
        run_batch04_pillar_lane(
            pillar=p3,
            work_dir=tmp_path / "w_prod",
            prestage_assets_dir=tmp_path / "pre_prod",
            output_root=tmp_path / "out_prod",
            slots=slots_1,
            is_smoke=False,
            allow_single_gpu_lane=True,
        )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1111")
    rc = batch04_main(
        [
            "--task",
            "llmneo_smoke_step3",
            "--local_only",
            "--pillar_filter",
            "P3",
            "--allow_single_gpu_lane",
            "--work_dir",
            str(tmp_path / "w_sm1"),
            "--prestage_assets_dir",
            str(tmp_path / "pre_sm1"),
            "--output_root",
            str(tmp_path / "out_sm1"),
        ]
    )
    assert rc == 0
    master_sm1 = json.loads(
        (tmp_path / "out_sm1" / "smoke_isolated" / "llmneo_smoke_step3_master" / "acceptance_summary.json").read_text()
    )
    assert master_sm1["status"] == "SMOKE_SINGLE_GPU_DEBUG_ONLY"


def test_addendum4c_wave5_hcd_k0p5_invariance_pareto_gorilla_bfcl_and_batch04_31specs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify all `Addendum 4C` / Wave-5 AC upgrades across `hcd.py`, `bfcl_agentic_audit.py`, Colab gates, and `Batch-04 v1.3`."""
    from neo_modern.batch04_8xh200_lane_runner import (
        _build_batch04_train_cli_for_spec,
        _is_valid_cached_bfcl_json,
        build_batch04_extended_step3_specs,
        is_hcd_batch04_spec,
        main as batch04_main,
    )
    from neo_modern.bfcl_agentic_audit import load_bfcl_slice
    from neo_modern.colab_demos_and_dual_vllm import (
        DEFAULT_STEP2_KCHAT_LORA_SCALING_PARETO_PCT,
        build_hcd_625_full_protocol_specs,
        verify_cpd_self_swap_exact_greedy_parity,
    )
    from neo_modern.hcd import (
        evaluate_above_lora_scaling_pareto_curve,
        verify_teacher_stop_logit_perturbation_invariance,
    )
    from neo_modern.orchestrator import _canonical_dedup_key

    # 1. +/- 4.0 nat teacher stop-logit perturbation invariance at kd_ratio=0.5 (`Wave-5 §2 Demo-3 GO`)
    inv = verify_teacher_stop_logit_perturbation_invariance(delta_nats=4.0, kd_ratio=0.5)
    assert inv["invariance_gate_passed"] is True
    assert inv["hcd_max_rel_grad_diff"] == 0.0
    assert inv["skl_max_rel_grad_diff"] > 0.01
    assert inv["rkl_max_rel_grad_diff"] > 0.01

    # Also verify `kd_ratio=0.5` HCD content-conditioned CE_C puts ZERO gradient on stop logits when `stop_mode='free'`!
    z_s = torch.randn((2, 6, 16), requires_grad=True)
    z_t = torch.randn((2, 6, 16))
    lbl = torch.tensor([[-100, 4, 5, 6, 7, 1], [-100, 8, 9, 10, 11, 1]])
    out_free = compute_hcd_or_control_loss(
        z_s, lbl, z_t, stop_token_ids=(1, 2), arm_mode="hcd", stop_mode="free", mu_stop=0.0, kd_ratio=0.5
    )
    out_free.loss.backward()
    assert z_s.grad is not None
    assert float(z_s.grad[..., [1, 2]].abs().max().item()) == 0.0

    # 2. Zero-training `K_chat` LoRA-scaling Pareto curve evaluation (`Wave-5 §1.6, §2`)
    go_res = evaluate_above_lora_scaling_pareto_curve(
        hcd_first_answer_pct=61.5,
        hcd_self_terminated_pct=36.0,
        lora_scaling_points=DEFAULT_STEP2_KCHAT_LORA_SCALING_PARETO_PCT,
    )
    assert go_res["method_paper_go"] is True
    assert go_res["strictly_above_lora_scaling_curve"] is True

    nogo_below_curve = evaluate_above_lora_scaling_pareto_curve(
        hcd_first_answer_pct=50.5625,
        hcd_self_terminated_pct=34.0,  # >= 32.9%, >= 50.5%, but BELOW K_chat lambda=0.5 (35.625%) and < 60.5% 1st-ans!
        lora_scaling_points=DEFAULT_STEP2_KCHAT_LORA_SCALING_PARETO_PCT,
    )
    assert nogo_below_curve["strictly_above_lora_scaling_curve"] is False
    assert nogo_below_curve["method_paper_go"] is False

    # 3. Demo-3 rename (`A10_GKD_JSD0p1`) & 625-step Gate G2 plan (`6` core 3-seed runs, `14` with SimpleOPD sweep)
    d3_codes = [a.arm_code for a in build_demo3_hcd_11arm_specs()]
    assert "A10_GKD_JSD0p1" in d3_codes and "A10_TOPD_JSD0p1" not in d3_codes
    assert len(build_hcd_625_full_protocol_specs()) == 6
    full_g2 = build_hcd_625_full_protocol_specs(include_competitors_and_simpleopd_sweep=True)
    assert len(full_g2) == 14
    assert sum(1 for a in full_g2 if a.arm_code.startswith("SimpleOPD_Reimpl_KL")) == 4

    # 4. CPD self-swap word-for-word greedy parity (`0` token mismatches)
    class _TinyToyLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(12, 8)
            self.head = torch.nn.Linear(8, 12, bias=False)

        def forward(self, input_ids: torch.Tensor, attention_mask: Any = None, **kw: Any) -> Any:
            h = self.emb(input_ids)
            return SimpleNamespace(logits=self.head(h), past_key_values=None)

    class _TinyTok:
        padding_side = "right"
        pad_token_id = 0

        def __call__(self, prompts: List[str], **kw: Any) -> Dict[str, torch.Tensor]:
            rows = [[1, (i % 5) + 2] for i, _ in enumerate(prompts)]
            return {"input_ids": torch.tensor(rows, dtype=torch.long), "attention_mask": torch.ones_like(torch.tensor(rows))}

        def decode(self, ids: List[int], **kw: Any) -> str:
            return " ".join(f"w{x}" for x in ids)

    torch.manual_seed(42)
    parity_rep = verify_cpd_self_swap_exact_greedy_parity(
        model=_TinyToyLM(),
        tokenizer=_TinyTok(),
        prompts=["p0", "p1", "p2", "p3"],
        stop_token_ids=[11],
        max_new_tokens=10,
    )
    assert parity_rep["word_for_word_exact_match"] is True
    assert parity_rep["token_sequence_mismatches"] == 0

    # 5. Official Gorilla BFCL file requirement & candidate-list AST matching (`Wave-5 §2`)
    with pytest.raises(FileNotFoundError, match="mandatory for formal non-smoke evaluation"):
        load_bfcl_slice(tmp_path / "missing_bfcl.jsonl", require_official_file=True)

    gorilla_p = tmp_path / "bfcl_simple.jsonl"
    gorilla_row = {
        "id": "simple_0",
        "question": [[{"role": "user", "content": "Get weather for San Francisco in celsius."}]],
        "function": [
            {
                "name": "get_weather",
                "description": "Fetch weather",
                "parameters": {
                    "type": "dict",
                    "properties": {"city": {"type": "string"}, "unit": {"type": "string"}, "notes": {"type": "string"}},
                    "required": ["city", "unit"],
                },
            }
        ],
        "ground_truth": [{"get_weather": {"city": ["San Francisco, CA", "San Francisco"], "unit": ["celsius", "C"], "notes": [""]}}],
    }
    gorilla_p.write_text(json.dumps(gorilla_row) + "\n", encoding="utf-8")
    g_items, _, g_src = load_bfcl_slice(gorilla_p, require_official_file=True)
    assert g_src == "official_gorilla_bfcl_simple_jsonl"
    assert check_bfcl_ast_match(g_items[0], ("get_weather", {"city": "San Francisco", "unit": "C"}))
    assert not check_bfcl_ast_match(g_items[0], ("get_weather", {"city": "Boston", "unit": "C"}))

    # Reject synthetic BFCL cache in formal mode (`require_official_bfcl_source=True`)
    syn_cache = tmp_path / "syn_bfcl.json"
    syn_cache.write_text(
        json.dumps(
            {
                "run_id": "r_syn",
                "benchmark_source": "embedded_synthetic_tool_ast_60",
                "dataset_sha256": "a" * 64,
                "eval_gpu_uuid": "GPU-1",
                "cache_provenance": {"k": 1},
                "num_items": 1,
                "paired_items": [
                    {
                        "item_id": "i0",
                        "ended_with_eos": True,
                        "score_c_self_terminated_ast": True,
                        "score_a_first_call_ast": True,
                        "score_b_wrapped_contract_ast": True,
                    }
                ],
                "score_c_raw_self_terminated_ast_pct": 100.0,
                "score_a_first_call_extracted_ast_pct": 100.0,
                "score_b_contract_wrapped_ast_pct": 100.0,
                "natural_eos_rate_pct": 100.0,
            }
        ),
        encoding="utf-8",
    )
    assert not _is_valid_cached_bfcl_json(
        syn_cache,
        run_id="r_syn",
        slot_gpu_uuid="GPU-1",
        bfcl_dataset_sha256="a" * 64,
        expected_item_ids=["i0"],
        expected_prov={"k": 1},
        require_llama_stop_mass=False,
        require_official_bfcl_source=True,
    )

    # 6. Batch-04 v1.3 31-spec registry (`21 + 10`) uniqueness, HCD CLI routing, and no `ACCEPTANCE_OK` on skipped Llama!
    ext_specs = build_batch04_extended_step3_specs()
    assert len(ext_specs) == 31
    assert len({sp.run_id for sp in ext_specs}) == 31
    assert len({sp.spec_hash for sp in ext_specs}) == 31
    assert len({_canonical_dedup_key(sp) for sp in ext_specs}) == 31
    hcd_specs = [sp for sp in ext_specs if is_hcd_batch04_spec(sp)]
    assert len(hcd_specs) == 4
    hcd_cmd = _build_batch04_train_cli_for_spec(
        hcd_specs[0],
        pillar=PILLARS_BY_ID[hcd_specs[0].batch_group],
        dataset_jsonl=tmp_path / "ds.jsonl",
        probe_jsonl=tmp_path / "pr.jsonl",
        run_out_dir=tmp_path / "run_out",
    )
    assert hcd_cmd[2:4] == ["-m", "neo_modern.hcd"] and "--" in hcd_cmd

    # Even on 2 GPUs in smoke mode, skipping P3 Llama emits `INCOMPLETE_SKIPPED_NO_GATED_LLAMA`, NEVER `ACCEPTANCE_OK`!
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1111,GPU-2222")
    rc2 = batch04_main(
        [
            "--task",
            "llmneo_smoke_step3",
            "--local_only",
            "--pillar_filter",
            "P3",
            "--work_dir",
            str(tmp_path / "w_sm2"),
            "--prestage_assets_dir",
            str(tmp_path / "pre_sm2"),
            "--output_root",
            str(tmp_path / "out_sm2"),
        ]
    )
    assert rc2 == 0
    master_sm2 = json.loads(
        (tmp_path / "out_sm2" / "smoke_isolated" / "llmneo_smoke_step3_master" / "acceptance_summary.json").read_text()
    )
    assert master_sm2["status"] == "INCOMPLETE_SKIPPED_NO_GATED_LLAMA"
