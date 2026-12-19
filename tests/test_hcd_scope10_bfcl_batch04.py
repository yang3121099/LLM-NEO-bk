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
        "neo_modern/prepare_step3_assets_spot.py",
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
    # Default require_official_file=True enforces 400 items (rejecting 1-row slice unless expected_official_num_items=1)
    with pytest.raises(ValueError, match="item count mismatch"):
        load_bfcl_slice(gorilla_p, require_official_file=True)
    g_items, _, g_src = load_bfcl_slice(gorilla_p, require_official_file=True, expected_official_num_items=1)
    assert g_src == "official_gorilla_bfcl_simple_jsonl"
    assert check_bfcl_ast_match(g_items[0], ("get_weather", {"city": "San Francisco", "unit": "C"}))
    assert not check_bfcl_ast_match(g_items[0], ("get_weather", {"city": "Boston", "unit": "C"}))

    # Reject serialized synthetic dump & mixed Gorilla/non-Gorilla files (`Opus P1-6` & `Astra P0-05`)
    dumped_syn_p = tmp_path / "dumped_syn.jsonl"
    syn_item = build_embedded_canonical_bfcl_slice()[0]
    from dataclasses import asdict as _dc_asdict
    dumped_syn_p.write_text(json.dumps(_dc_asdict(syn_item)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="official_gorilla_bfcl_simple_jsonl"):
        load_bfcl_slice(dumped_syn_p, require_official_file=True, expected_official_num_items=1)

    mixed_p = tmp_path / "mixed_bfcl.jsonl"
    mixed_p.write_text(json.dumps(gorilla_row) + "\n" + json.dumps(_dc_asdict(syn_item)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Mixed Gorilla and non-Gorilla rows prohibited"):
        load_bfcl_slice(mixed_p, require_official_file=False)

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
    assert rc2 == 2
    master_sm2 = json.loads(
        (tmp_path / "out_sm2" / "smoke_isolated" / "llmneo_smoke_step3_master" / "acceptance_summary.json").read_text()
    )
    assert master_sm2["status"] == "INCOMPLETE_SKIPPED_NO_GATED_LLAMA"

    # Reject empty pillar_filter (`,`) and 2-GPU `llmneo_step3_all_8gpu --pillar_filter P1` (`Opus P1-7` & `Astra P0-04`)
    with pytest.raises(ValueError, match="Empty pillar selection"):
        resolve_selected_pillars(",")
    with pytest.raises(ValueError, match="requires all 4 pillars"):
        batch04_main(
            [
                "--task",
                "llmneo_step3_all_8gpu",
                "--local_only",
                "--pillar_filter",
                "P1",
                "--work_dir",
                str(tmp_path / "w_bad8"),
                "--prestage_assets_dir",
                str(tmp_path / "pre_bad8"),
                "--output_root",
                str(tmp_path / "out_bad8"),
            ]
        )


def test_r2_end_to_end_tiny_hcd_trainer_hetero_eos_subulp_cpd_and_g4_verdict(tmp_path: Path) -> None:
    """
    End-to-end Round-2 verification (`Opus P0-1` & `Astra P0-01, P0-02, P0-06, P1-01, P1-03, P1-04, P1-06, P1-08, P1-10`):
      1. Real 2-step + probe + bundle merge execution of `run_train_kd_with_hcd_loss_override` on tiny local
         Llama models with heterogeneous student EOS (`2`) vs chat-template teacher EOS (`3`) under
         `--teacher_chat_prefix_align` and `kd_ratio=0.5`, plus non-HCD control `simpleopd_mask_kl` denominator check.
      2. Sub-ULP `[0.0, 1e-9, 0.0]` CPD self-swap preserving exact `argmax == 1`.
      3. 6-dose upper Pareto envelope removing dominated `lambda=0.75` (`58.75, 23.3125`) and enforcing 5-dose grid.
      4. `compute_batch04_gate_g4_method_verdict` paired 2-pillar x 2-seed evaluation.
    """
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from neo_modern.batch04_8xh200_lane_runner import compute_batch04_gate_g4_method_verdict
    from neo_modern.colab_demos_and_dual_vllm import DEFAULT_STEP2_KCHAT_LORA_SCALING_PARETO_PCT
    from neo_modern.eval_harness import compute_model_dir_weights_sha256
    from neo_modern.hcd import (
        build_nondominated_upper_pareto_frontier,
        ensure_transformers_pretrained_config_dtype_property,
        evaluate_above_lora_scaling_pareto_curve,
        run_train_kd_with_hcd_loss_override,
        verify_hcd_arm_config_file,
    )

    ensure_transformers_pretrained_config_dtype_property()
    from neo_modern.train_kd import merge_saved_bundle_to_export_dir

    # 1. Sub-ULP `[0.0, 1e-9, 0.0]` self-swap preserves argmax == 1 (`Astra P1-06`)!
    z_sub = torch.tensor([[0.0, 1.0e-9, 0.0]], dtype=torch.float32)
    assert int(torch.argmax(z_sub, dim=-1).item()) == 1
    lq_sub, diag_sub = cpd_hazard_swap_logprobs(z_sub, z_sub, stop_token_ids=[2])
    assert int(torch.argmax(lq_sub, dim=-1).item()) == 1
    assert diag_sub["cpd_max_prob_norm_error"] < 1e-5

    # 2. Non-dominated upper Pareto envelope removes dominated `lambda=0.75` `(58.75, 23.3125)` (`Astra P1-04` & `Opus P1-3`)
    frontier, doses = build_nondominated_upper_pareto_frontier(DEFAULT_STEP2_KCHAT_LORA_SCALING_PARETO_PCT)
    assert doses == [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    assert all(abs(vx - 58.75) > 1e-4 for vx, _ in frontier)  # dominated lambda=0.75 removed!
    ev5 = evaluate_above_lora_scaling_pareto_curve(
        hcd_first_answer_pct=61.0,
        hcd_self_terminated_pct=34.5,
        lora_scaling_points=DEFAULT_STEP2_KCHAT_LORA_SCALING_PARETO_PCT,
        require_five_lambda_grid=True,
    )
    assert ev5["five_lambda_grid_verified"] is True
    assert ev5["method_paper_go"] is True

    # 3. Real end-to-end 2-step + probe + merge tiny-Llama `run_train_kd_with_hcd_loss_override` with hetero EOS (`2` vs `3`)!
    vocab_map = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos_stu>": 2,
        "<eos_tea>": 3,
        "<unk>": 4,
        "user": 5,
        "assistant": 6,
        "solve": 7,
        "math": 8,
        "x": 9,
        "equals": 10,
        "five": 11,
        "seven": 12,
        "boxed": 13,
    }
    for extra_i in range(14, 32):
        vocab_map[f"tok{extra_i}"] = extra_i

    def _save_tiny_model_and_tok(target_dir: Path, eos_tok: str, eos_id: int, with_chat_tmpl: bool) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        tk_core = Tokenizer(WordLevel(vocab=vocab_map, unk_token="<unk>"))
        tk_core.pre_tokenizer = Whitespace()
        fast_tok = PreTrainedTokenizerFast(
            tokenizer_object=tk_core,
            bos_token="<bos>",
            eos_token=eos_tok,
            pad_token="<pad>",
            unk_token="<unk>",
        )
        if with_chat_tmpl:
            fast_tok.chat_template = (
                "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
            )
        fast_tok.save_pretrained(str(target_dir))
        cfg_m = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            bos_token_id=1,
            eos_token_id=eos_id,
            pad_token_id=0,
        )
        mdl = LlamaForCausalLM(cfg_m)
        mdl.save_pretrained(str(target_dir))

    stu_dir = tmp_path / "tiny_stu_base"
    tea_dir = tmp_path / "tiny_tea_chat"
    _save_tiny_model_and_tok(stu_dir, "<eos_stu>", 2, with_chat_tmpl=False)
    _save_tiny_model_and_tok(tea_dir, "<eos_tea>", 3, with_chat_tmpl=True)

    ds_p = tmp_path / "train_ds.jsonl"
    pr_p = tmp_path / "probe_ds.jsonl"
    ds_rows = [
        {"id": f"tr_{i}", "prompt": "solve math x", "response": "x equals five boxed five" if i % 2 == 0 else "x equals seven boxed seven"}
        for i in range(12)
    ]
    ds_p.write_text("\n".join(json.dumps(r) for r in ds_rows) + "\n", encoding="utf-8")
    pr_p.write_text("\n".join(json.dumps(r) for r in ds_rows[:4]) + "\n", encoding="utf-8")

    out_hcd = tmp_path / "out_hcd_e2e"
    base_argv = [
        "--student_model",
        str(stu_dir),
        "--teacher_model",
        str(tea_dir),
        "--dataset_jsonl",
        str(ds_p),
        "--probe_jsonl",
        str(pr_p),
        "--require_probe",
        "--output_dir",
        str(out_hcd),
        "--run_id",
        "e2e_hcd_hetero_eos_r4",
        "--spec_hash",
        "0123456789abcdef",
        "--parameterization",
        "lora",
        "--scaling_rule",
        "alpha_2r",
        "--lora_rank",
        "4",
        "--ref_rank",
        "4",
        "--ref_scaling",
        "2.0",
        "--learning_rate",
        "1e-3",
        "--objective",
        "skl",
        "--kd_ratio",
        "0.5",
        "--eos_kd_mode",
        "masked",
        "--teacher_chat_prefix_align",
        "--cutoff_len",
        "64",
        "--per_device_batch_size",
        "2",
        "--grad_accum_steps",
        "2",
        "--max_steps",
        "2",
        "--eval_probe_every",
        "1",
        "--save_every_steps",
        "2",
        "--no_bf16",
        "--no_gradient_checkpointing",
    ]
    res_hcd = run_train_kd_with_hcd_loss_override(
        base_argv,
        arm_mode="hcd",
        content_objective="skl",
        stop_mode="keep",
        mu_stop=1.0,
    )
    assert res_hcd["completed_steps"] == 2
    assert (out_hcd / "TRAIN_DONE.json").is_file()
    assert (out_hcd / "probe_trace.jsonl").is_file()
    w_sha = compute_model_dir_weights_sha256(out_hcd / "adapter_weights.safetensors")
    assert verify_hcd_arm_config_file(
        out_hcd / "hcd_arm_config.json",
        expected_run_id="e2e_hcd_hetero_eos_r4",
        expected_spec_hash="0123456789abcdef",
        expected_weights_sha256=w_sha,
        expected_arm_mode="hcd",
        expected_content_objective="skl",
        expected_stop_mode="keep",
        expected_mu_stop=1.0,
        expected_kl_orig_coef=0.5,
        expected_kd_ratio=0.5,
        expected_prefix_align=True,
    )
    merged_out = tmp_path / "merged_hcd_e2e"
    merged_list = merge_saved_bundle_to_export_dir(out_hcd, merged_out, wise_ft_lambdas="1.0", bf16=False)
    assert Path(merged_list[0][1]).is_dir()

    # Also verify non-HCD competitor `simpleopd_mask_kl` runs cleanly through the same locked trainer entrypoint (`Astra P1-01`)
    out_sopd = tmp_path / "out_sopd_e2e"
    sopd_argv = [out_sopd.as_posix() if x == str(out_hcd) else ("e2e_sopd_r4" if x == "e2e_hcd_hetero_eos_r4" else x) for x in base_argv]
    res_sopd = run_train_kd_with_hcd_loss_override(
        sopd_argv,
        arm_mode="simpleopd_mask_kl",
        content_objective="rkl",
        stop_mode="free",
        mu_stop=0.0,
        kl_orig_coef=0.25,
    )
    assert res_sopd["completed_steps"] == 2

    # 4. `compute_batch04_gate_g4_method_verdict` positive & negative checks (`Astra P1-10`)
    mock_lanes_go = {
        "P1_QWEN3_8B_FROM_32B": {
            "heldout1600_plain_by_run": {
                "s3_qwen3_8b_base_from32b_armHCD_r8_lr2e-05_s31001": {"first_answer_pct": 71.0, "self_terminated_pct": 46.0},
                "s3_qwen3_8b_base_from32b_armP_r8_lr2e-05_s31001": {"first_answer_pct": 71.5, "self_terminated_pct": 39.0},
                "s3_qwen3_8b_base_from32b_armKchat_r8_lr2e-05_s31001": {"first_answer_pct": 71.2, "self_terminated_pct": 38.5},
                "s3_qwen3_8b_base_from32b_armHCD_r8_lr2e-05_s31002": {"first_answer_pct": 70.8, "self_terminated_pct": 45.5},
                "s3_qwen3_8b_base_from32b_armP_r8_lr2e-05_s31002": {"first_answer_pct": 71.0, "self_terminated_pct": 39.5},
                "s3_qwen3_8b_base_from32b_armKchat_r8_lr2e-05_s31002": {"first_answer_pct": 71.4, "self_terminated_pct": 40.0},
            }
        },
        "P3_LLAMA31_8B": {
            "heldout1600_plain_by_run": {
                "s3_llama31_8b_base_armHCD_r8_lr2e-05_s31001": {"first_answer_pct": 52.0, "self_terminated_pct": 44.0},
                "s3_llama31_8b_base_armP_r8_lr2e-05_s31001": {"first_answer_pct": 52.5, "self_terminated_pct": 37.0},
                "s3_llama31_8b_base_armKchat_r8_lr2e-05_s31001": {"first_answer_pct": 52.2, "self_terminated_pct": 38.0},
                "s3_llama31_8b_base_armHCD_r8_lr2e-05_s31002": {"first_answer_pct": 51.8, "self_terminated_pct": 43.5},
                "s3_llama31_8b_base_armP_r8_lr2e-05_s31002": {"first_answer_pct": 52.0, "self_terminated_pct": 37.5},
                "s3_llama31_8b_base_armKchat_r8_lr2e-05_s31002": {"first_answer_pct": 51.9, "self_terminated_pct": 38.0},
            }
        },
    }
    v_go = compute_batch04_gate_g4_method_verdict(mock_lanes_go, require_formal_1600=False)
    assert v_go["evaluated"] is True and v_go["gate_g4_method_go"] is True

    # Verify geometry, stop-ID, AND real student/teacher weights + tokenizer SHA-256 authentication (`Opus R3 #1` & `Astra R3 P0-01`)
    from neo_modern.hcd import compute_tokenizer_files_sha256

    stu_w_sha_real = compute_model_dir_weights_sha256(stu_dir)
    tea_w_sha_real = compute_model_dir_weights_sha256(tea_dir)
    stu_tok_sha_real = compute_tokenizer_files_sha256(stu_dir)
    tea_tok_sha_real = compute_tokenizer_files_sha256(tea_dir)
    assert verify_hcd_arm_config_file(
        out_hcd / "hcd_arm_config.json",
        expected_run_id="e2e_hcd_hetero_eos_r4",
        expected_spec_hash="0123456789abcdef",
        expected_weights_sha256=w_sha,
        expected_arm_mode="hcd",
        expected_content_objective="skl",
        expected_stop_mode="keep",
        expected_mu_stop=1.0,
        expected_kl_orig_coef=0.5,
        expected_kd_ratio=0.5,
        expected_prefix_align=True,
        expected_union_stop_ids=[2, 3],
        expected_max_steps=2,
        expected_per_device_batch_size=2,
        expected_grad_accum_steps=2,
        expected_effective_batch_size=4,
        expected_min_samples_consumed=8,
        expected_lora_rank=4,
        expected_learning_rate=1e-3,
        expected_student_weights_sha256=stu_w_sha_real,
        expected_teacher_weights_sha256=tea_w_sha_real,
        expected_student_tokenizer_sha256=stu_tok_sha_real,
        expected_teacher_tokenizer_sha256=tea_tok_sha_real,
    )
    # Wrong student weights SHA, wrong batch geometry, or cross-file tamper (`adapter_meta.lora_rank=64`) MUST be rejected!
    assert not verify_hcd_arm_config_file(
        out_hcd / "hcd_arm_config.json",
        expected_run_id="e2e_hcd_hetero_eos_r4",
        expected_spec_hash="0123456789abcdef",
        expected_weights_sha256=w_sha,
        expected_arm_mode="hcd",
        expected_content_objective="skl",
        expected_stop_mode="keep",
        expected_mu_stop=1.0,
        expected_kl_orig_coef=0.5,
        expected_kd_ratio=0.5,
        expected_prefix_align=True,
        expected_student_weights_sha256=tea_w_sha_real,
    )
    am_orig_txt = (out_hcd / "adapter_meta.json").read_text(encoding="utf-8")
    try:
        am_tampered = json.loads(am_orig_txt)
        am_tampered["lora_rank"] = 64
        (out_hcd / "adapter_meta.json").write_text(json.dumps(am_tampered), encoding="utf-8")
        assert not verify_hcd_arm_config_file(
            out_hcd / "hcd_arm_config.json",
            expected_run_id="e2e_hcd_hetero_eos_r4",
            expected_spec_hash="0123456789abcdef",
            expected_weights_sha256=w_sha,
            expected_arm_mode="hcd",
            expected_content_objective="skl",
            expected_stop_mode="keep",
            expected_mu_stop=1.0,
            expected_kl_orig_coef=0.5,
            expected_kd_ratio=0.5,
            expected_prefix_align=True,
            expected_lora_rank=4,
        )
    finally:
        (out_hcd / "adapter_meta.json").write_text(am_orig_txt, encoding="utf-8")

    # End-to-end `train_metrics.jsonl` step-1 `grad_accum=2 (2x2)` vs `grad_accum=1 (1x4)` exact parity (`Opus R3 #4` & `Astra R3 P1-01`)!
    def _build_1step_ga1_argv(out_dir_1s: Path, rid_1s: str) -> list[str]:
        av = list(base_argv)
        for idx_k, flag_k in enumerate(av[:-1]):
            if flag_k == "--output_dir":
                av[idx_k + 1] = str(out_dir_1s)
            elif flag_k == "--run_id":
                av[idx_k + 1] = rid_1s
            elif flag_k == "--per_device_batch_size":
                av[idx_k + 1] = "4"
            elif flag_k == "--grad_accum_steps":
                av[idx_k + 1] = "1"
            elif flag_k == "--max_steps":
                av[idx_k + 1] = "1"
        return av

    out_hcd_ga1 = tmp_path / "out_hcd_ga1"
    run_train_kd_with_hcd_loss_override(
        _build_1step_ga1_argv(out_hcd_ga1, "e2e_hcd_ga1"),
        arm_mode="hcd",
        content_objective="skl",
        stop_mode="keep",
        mu_stop=1.0,
    )
    m_hcd_ga2 = json.loads((out_hcd / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    m_hcd_ga1 = json.loads((out_hcd_ga1 / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert abs(float(m_hcd_ga2["train/ce"]) - float(m_hcd_ga1["train/ce"])) < 1e-5
    assert abs(float(m_hcd_ga2["train/kd"]) - float(m_hcd_ga1["train/kd"])) < 1e-5

    out_sopd_ga1 = tmp_path / "out_sopd_ga1"
    run_train_kd_with_hcd_loss_override(
        _build_1step_ga1_argv(out_sopd_ga1, "e2e_sopd_ga1"),
        arm_mode="simpleopd_mask_kl",
        content_objective="rkl",
        stop_mode="free",
        mu_stop=0.0,
        kl_orig_coef=0.25,
    )
    m_sopd_ga2 = json.loads((out_sopd / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    m_sopd_ga1 = json.loads((out_sopd_ga1 / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert abs(float(m_sopd_ga2["train/ce"]) - float(m_sopd_ga1["train/ce"])) < 1e-5
    assert abs(float(m_sopd_ga2["train/kd"]) - float(m_sopd_ga1["train/kd"])) < 1e-5


def test_r3_cache_tamper_counterexamples_integer_boundaries_log_denoms_and_bfcl_400(tmp_path: Path) -> None:
    """
    Round-3 regression covering every `Astra R2` P0/P1 counterexample and `Opus R2` test gap:
      1. Exact integer threshold boundaries (`1038-1022 = 16/1600 = 1.0 pp`, `1122/1072/1022 = 50%`,
         G4 `803-723 = +80` hits = `+5.0 pp`, plus G4 componentwise `max(P, K_chat)` negative counterexample).
      2. CPD-6x2 anti-tamper: remote paths rejected, duplicate pure weight tensors rejected across dirs,
         incomplete 3-field cached cell rejected, duplicate item IDs rejected.
      3. Canonical 6-dose G2 curve enforcement (5-dose missing `lambda=1.25` rejected when `require_canonical_six_doses=True`).
      4. BFCL strict Gorilla schema: empty SHA bypass rejected, empty question/tools/missing target fn rejected,
         dotted Python calls & Gorilla nested-dict candidates accepted, `llmneo_bfcl_selftest` emits `BFCL_SELFTEST_OK`.
      5. Exact step-wide CE/KD logging formulas on variable-length + pure-EOS micro-batches (`V=6, C=4`).
    """
    from neo_modern.batch04_8xh200_lane_runner import compute_batch04_gate_g4_method_verdict, main as batch04_main
    from neo_modern.bfcl_agentic_audit import (
        BfclSimpleItem,
        OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256,
        check_bfcl_ast_match,
        load_bfcl_slice,
        parse_tool_call_candidate,
    )
    from neo_modern.colab_demos_and_dual_vllm import (
        DEFAULT_STEP2_KCHAT_LORA_SCALING_PARETO_PCT,
        _validate_and_recompute_cpd_cell,
        compute_pure_weight_tensors_sha256,
        run_cpd_6x2_existing_adapters,
    )
    from neo_modern.hcd import compute_hcd_or_control_loss, evaluate_above_lora_scaling_pareto_curve

    # 1. Exact integer boundaries (`Astra R2 P1-02`)
    prov = {"adapter_id": "a1", "dataset_key": "math_heldout_1600"}
    valid_cell = {
        "cell_provenance": prov,
        "n_items": 1600,
        "self_swap_exact_parity": {
            "orig": {"word_for_word_exact_match": True, "token_sequence_mismatches": 0, "num_checked_prompts": 8},
            "distilled": {"word_for_word_exact_match": True, "token_sequence_mismatches": 0, "num_checked_prompts": 8},
        },
        "orig_00": {"natural_stop_count": 1038, "first_answer_count": 720, "self_terminated_count": 678, "total_generated_tokens": 3200},
        "cpd_distilled_content_orig_hazard_10": {"natural_stop_count": 1030, "first_answer_count": 990, "self_terminated_count": 780, "total_generated_tokens": 3200},
        "reverse_orig_content_distilled_hazard_01": {"natural_stop_count": 900, "first_answer_count": 710, "self_terminated_count": 600, "total_generated_tokens": 3200},
        "distilled_11": {"natural_stop_count": 1022, "first_answer_count": 1005, "self_terminated_count": 446, "total_generated_tokens": 3200},
        "invariants": {
            k: (
                {
                    "cpd_max_kl_content": 0.0,
                    "cpd_max_prob_norm_error": 1e-7,
                    "cpd_max_hazard_adoption_error": 1e-7,
                    "decode_steps": 200,
                    "total_generated_tokens": 3200,
                    "inline_self_swap_checked_prompts": 1600,
                    "inline_self_swap_checked_tokens": 3200,
                    "inline_self_swap_mismatches": 0,
                }
                if k in ("orig_00", "dist_11")
                else {
                    "cpd_max_kl_content": 0.0,
                    "cpd_max_prob_norm_error": 1e-7,
                    "cpd_max_hazard_adoption_error": 1e-7,
                    "decode_steps": 200,
                    "total_generated_tokens": 3200,
                }
            )
            for k in ("orig_00", "dist_11", "c1_h0", "c0_h1")
        },
    }
    rec_1pp_50pct = _validate_and_recompute_cpd_cell(
        valid_cell, expected_prov=prov, expected_n_items=1600, require_reverse_swap=True, min_evaluable_stopping_loss_pp=1.0
    )
    assert rec_1pp_50pct is not None
    assert rec_1pp_50pct["cell_status"] == "EVALUABLE"
    assert rec_1pp_50pct["recovers_at_least_50pct"] is True

    # Missing full-trajectory `inline_self_swap_checked_prompts == 1600` or missing `decode_steps` MUST fail (`Astra R4 P1-03`)!
    cell_partial_parity = json.loads(json.dumps(valid_cell))
    cell_partial_parity["invariants"]["dist_11"]["inline_self_swap_checked_prompts"] = 8.0
    assert (
        _validate_and_recompute_cpd_cell(
            cell_partial_parity, expected_prov=prov, expected_n_items=1600, require_reverse_swap=True, min_evaluable_stopping_loss_pp=1.0
        )
        is None
    )
    cell_no_steps = json.loads(json.dumps(valid_cell))
    cell_no_steps["invariants"]["c1_h0"].pop("decode_steps", None)
    assert (
        _validate_and_recompute_cpd_cell(
            cell_no_steps, expected_prov=prov, expected_n_items=1600, require_reverse_swap=True, min_evaluable_stopping_loss_pp=1.0
        )
        is None
    )

    # 3-field incomplete cached cell MUST be rejected (`Astra R2 P0-03`)
    bad_3field = {"cell_provenance": prov, "cell_status": "EVALUABLE", "recovers_at_least_50pct": True}
    assert (
        _validate_and_recompute_cpd_cell(
            bad_3field, expected_prov=prov, expected_n_items=1600, require_reverse_swap=True, min_evaluable_stopping_loss_pp=1.0
        )
        is None
    )

    # Exact `803 - 723 = +80` hits (`+5.0000 pp`) G4 boundary + componentwise `max(P, K_chat)` negative counterexample!
    lanes_exact_5pp = {}
    for pid, slug in (("P1_QWEN3_8B_FROM_32B", "qwen3_8b_base_from32b"), ("P3_LLAMA31_8B", "llama31_8b_base")):
        lanes_exact_5pp[pid] = {
            "heldout1600_plain_by_run": {
                f"s3_{slug}_armHCD_r8_lr2e-05_s{sd}": {
                    "n_items": 1600,
                    "first_answer_hits": 1000,
                    "self_terminated_hits": 803,
                    "first_answer_pct": 100.0 * 1000 / 1600.0,
                    "self_terminated_pct": 100.0 * 803 / 1600.0,
                }
                for sd in (31001, 31002)
            }
            | {
                f"s3_{slug}_armP_r8_lr2e-05_s{sd}": {
                    "n_items": 1600,
                    "first_answer_hits": 1032,
                    "self_terminated_hits": 723,
                    "first_answer_pct": 100.0 * 1032 / 1600.0,
                    "self_terminated_pct": 100.0 * 723 / 1600.0,
                }
                for sd in (31001, 31002)
            }
            | {
                f"s3_{slug}_armKchat_r8_lr2e-05_s{sd}": {
                    "n_items": 1600,
                    "first_answer_hits": 1020,
                    "self_terminated_hits": 710,
                    "first_answer_pct": 100.0 * 1020 / 1600.0,
                    "self_terminated_pct": 100.0 * 710 / 1600.0,
                }
                for sd in (31001, 31002)
            }
        }
    v_exact = compute_batch04_gate_g4_method_verdict(lanes_exact_5pp)
    assert v_exact["gate_g4_method_go"] is True

    # Negative counterexample (`Astra R2 §四`): `P=(60, 39)`, `K_chat=(75, 38)`, `HCD=(60, 45)` -> FA drops 15 pp vs K_chat -> MUST FAIL!
    lanes_neg = {}
    for pid, slug in (("P1_QWEN3_8B_FROM_32B", "qwen3_8b_base_from32b"), ("P3_LLAMA31_8B", "llama31_8b_base")):
        lanes_neg[pid] = {
            "heldout1600_plain_by_run": {
                f"s3_{slug}_armHCD_r8_lr2e-05_s{sd}": {"first_answer_pct": 60.0, "self_terminated_pct": 45.0}
                for sd in (31001, 31002)
            }
            | {
                f"s3_{slug}_armP_r8_lr2e-05_s{sd}": {"first_answer_pct": 60.0, "self_terminated_pct": 39.0}
                for sd in (31001, 31002)
            }
            | {
                f"s3_{slug}_armKchat_r8_lr2e-05_s{sd}": {"first_answer_pct": 75.0, "self_terminated_pct": 38.0}
                for sd in (31001, 31002)
            }
        }
    v_neg = compute_batch04_gate_g4_method_verdict(lanes_neg, require_formal_1600=False)
    assert v_neg["evaluated"] is True and v_neg["gate_g4_method_go"] is False
    # Also verify formal 1600-item requirement rejects non-1600 synthetic counts (`Astra R3 P2-01`)
    lanes_bad_1200 = json.loads(json.dumps(lanes_exact_5pp))
    for p_v in lanes_bad_1200.values():
        for r_v in p_v["heldout1600_plain_by_run"].values():
            r_v["n_items"] = 1200
    assert compute_batch04_gate_g4_method_verdict(lanes_bad_1200)["gate_g4_method_go"] is False

    # 2. CPD-6x2 metadata-invariant canonical tensor-payload SHA anti-duplication & decoy-file protection (`Astra R3 P0-04`)
    from safetensors.torch import save_file

    with pytest.raises(FileNotFoundError, match="remote or missing path prohibited"):
        compute_pure_weight_tensors_sha256("hf://remote/nonexistent_adapter")
    d_a = tmp_path / "ad_dir_1"
    d_b = tmp_path / "ad_dir_2"
    d_a.mkdir()
    d_b.mkdir()
    shared_tensors = {"lora_A": torch.tensor([[1.0, -2.5], [3.0, 0.25]], dtype=torch.bfloat16)}
    save_file(shared_tensors, str(d_a / "adapter_model.safetensors"), metadata={"run": "one"})
    save_file(shared_tensors, str(d_b / "adapter_model.safetensors"), metadata={"run": "two_long_header_padding_999999"})
    (d_a / "adapter_config.json").write_text('{"peft_type": "LORA"}', encoding="utf-8")
    (d_b / "adapter_config.json").write_text('{"peft_type": "LORA"}', encoding="utf-8")
    # Decoy `adapter_weights.safetensors` inside PEFT dir `d_b` MUST NOT change its loaded PEFT tensor SHA!
    save_file({"decoy": torch.randn(4, 4)}, str(d_b / "adapter_weights.safetensors"))
    assert (d_a / "adapter_model.safetensors").read_bytes() != (d_b / "adapter_model.safetensors").read_bytes()
    assert compute_pure_weight_tensors_sha256(d_a) == compute_pure_weight_tensors_sha256(d_b)
    with pytest.raises(ValueError, match="Duplicate pure adapter weight tensors SHA-256"):
        run_cpd_6x2_existing_adapters(
            work_dir=tmp_path / "cpd_dup_w",
            adapter_specs=[
                {"adapter_id": "id1", "adapter_path": str(d_a)},
                {"adapter_id": "id2", "adapter_path": str(d_b)},
            ],
            default_base_model_path=d_a,
            gsm8k_items=[{"id": "g1", "question": "q", "answer": "1"}],
            heldout_math_items=[{"id": "m1", "question": "q", "answer": "1"}],
        )

    # Impossible joint counts (`FA=0, ST=500`) & negative KL (`-1e-6`) MUST be rejected, while `KL=5e-5 <= 1e-4` passes (`Astra R3 P1-03`)!
    cell_kl_5e5 = json.loads(json.dumps(valid_cell))
    cell_kl_5e5["invariants"]["c1_h0"]["cpd_max_kl_content"] = 5.0e-5
    assert (
        _validate_and_recompute_cpd_cell(
            cell_kl_5e5, expected_prov=prov, expected_n_items=1600, require_reverse_swap=True, min_evaluable_stopping_loss_pp=1.0
        )
        is not None
    )
    cell_bad_joint = json.loads(json.dumps(valid_cell))
    cell_bad_joint["orig_00"]["first_answer_count"] = 0
    cell_bad_joint["orig_00"]["self_terminated_count"] = 500
    assert (
        _validate_and_recompute_cpd_cell(
            cell_bad_joint, expected_prov=prov, expected_n_items=1600, require_reverse_swap=True, min_evaluable_stopping_loss_pp=1.0
        )
        is None
    )
    cell_neg_kl = json.loads(json.dumps(valid_cell))
    cell_neg_kl["invariants"]["c1_h0"]["cpd_max_kl_content"] = -1.0e-6
    assert (
        _validate_and_recompute_cpd_cell(
            cell_neg_kl, expected_prov=prov, expected_n_items=1600, require_reverse_swap=True, min_evaluable_stopping_loss_pp=1.0
        )
        is None
    )

    # 3. Canonical 6-dose G2 curve enforcement (`Astra R2 §四`)
    with pytest.raises(ValueError, match="exact 6 pre-registered Step-2 K_chat LoRA-scaling points"):
        evaluate_above_lora_scaling_pareto_curve(
            hcd_first_answer_pct=61.5,
            hcd_self_terminated_pct=35.0,
            lora_scaling_points=DEFAULT_STEP2_KCHAT_LORA_SCALING_PARETO_PCT[:5],
            require_five_lambda_grid=True,
            require_canonical_six_doses=True,
        )

    # 4. BFCL strict schema BEFORE SHA check + 400-row trailing-newline default rejection (`Astra R3 P2-03, P2-05`)
    bad_bfcl = tmp_path / "bad_empty_q.jsonl"
    bad_bfcl.write_text(
        json.dumps({"id": "simple_0", "question": "", "function": [], "ground_truth": [{"fn": {}}]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Empty Gorilla BFCL `question`"):
        load_bfcl_slice(bad_bfcl, require_official_file=True, expected_official_num_items=1)

    valid_400_rows = [
        json.dumps(
            {
                "id": f"simple_{i}",
                "question": [[{"role": "user", "content": f"Compute value {i}"}]],
                "function": [{"name": "math.calc", "parameters": {"type": "dict", "properties": {"x": {"type": "integer"}}}}],
                "ground_truth": [{"math.calc": {"x": [i]}}],
            }
        )
        for i in range(400)
    ]
    tampered_400_p = tmp_path / "tampered_400.jsonl"
    tampered_400_p.write_text("\n".join(valid_400_rows) + "\n\n", encoding="utf-8")
    # Default `load_bfcl_slice(p, require_official_file=True)` on 400 rows MUST reject non-canonical SHA!
    with pytest.raises(ValueError, match="Official BFCL SHA-256"):
        load_bfcl_slice(tampered_400_p, require_official_file=True)

    real_400_asset = Path("/Users/yangrunming/Documents/work_space/Gemini/llm_neo_workspace/bfcl_simple.jsonl")
    if real_400_asset.is_file():
        r_items, r_sha, r_src = load_bfcl_slice(real_400_asset, require_official_file=True)
        assert len(r_items) == 400 and r_sha == OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256 and r_src == "official_gorilla_bfcl_simple_jsonl"

    nested_it = BfclSimpleItem(
        item_id="simple_89",
        domain="simple",
        user_query="fetch records",
        tools_schema=({"name": "db.fetch_records", "parameters": {"properties": {"conditions": {}}}},),
        expected_func_name="fetch_records",
        expected_args={"conditions": {"department": ["Science"], "school": ["Bluebird High School", "Bluebird HS"]}},
        required_keys=("conditions",),
        expected_arg_candidates={"conditions": ({"department": ["Science"], "school": ["Bluebird High School", "Bluebird HS"]},)},
    )
    p_dot, _ = parse_tool_call_candidate(
        'db.fetch_records(conditions={"department": "Science", "school": "Bluebird HS"})',
        strict_raw_only=False,
        known_tool_names=["db.fetch_records"],
    )
    assert check_bfcl_ast_match(nested_it, p_dot) is True

    rc_st = batch04_main(["--task", "llmneo_bfcl_selftest", "--output_root", str(tmp_path / "out_st")])
    assert rc_st == 0
    st_doc = json.loads((tmp_path / "out_st" / "bfcl_selftest" / "acceptance_summary.json").read_text())
    assert st_doc["status"] == "BFCL_SELFTEST_OK" and st_doc["integrity_acceptance_ok"] is False

    # 5. Exact unnormalized numerator -> step-wide CE/KD logging across multi-micro-batch + pure-EOS (`V=6, C=4`; `Opus R3 #4` & `Astra R3 P1-01`)
    torch.manual_seed(7)
    s_mb1 = torch.randn(1, 5, 8)
    t_mb1 = torch.randn(1, 5, 8)
    o_mb1 = torch.randn(1, 5, 8)
    lbl_mb1 = torch.tensor([[1, 4, 5, 6, 2]])  # shifted -> [4, 5, 6, 2] (3 content + 1 stop = 4 valid)
    s_mb2 = torch.randn(1, 3, 8)
    t_mb2 = torch.randn(1, 3, 8)
    o_mb2 = torch.randn(1, 3, 8)
    lbl_mb2 = torch.tensor([[1, 5, 2]])  # shifted -> [5, 2] (1 content + 1 stop = 2 valid) -> total V=6, C=4!
    s_mb3 = torch.randn(1, 2, 8)
    t_mb3 = torch.randn(1, 2, 8)
    o_mb3 = torch.randn(1, 2, 8)
    lbl_mb3 = torch.tensor([[1, 2]])  # shifted -> [2] (0 content + 1 stop = 1 valid -> pure EOS micro-batch!) -> total V=7, C=4!
    V_step, C_step = 7.0, 4.0
    for mode_chk in ("hcd", "standard_kd", "simpleopd_mask_kl"):
        denom_kd = C_step if mode_chk == "hcd" else V_step
        outs = [
            compute_hcd_or_control_loss(
                sb, lb, tb, stop_token_ids=[2], orig_student_logits=ob,
                arm_mode=mode_chk, content_objective="skl", stop_mode="keep", kd_ratio=0.5, kl_orig_coef=0.25,
                total_valid_tokens_in_step=V_step, total_content_tokens_in_step=denom_kd,
            )
            for sb, lb, tb, ob in ((s_mb1, lbl_mb1, t_mb1, o_mb1), (s_mb2, lbl_mb2, t_mb2, o_mb2), (s_mb3, lbl_mb3, t_mb3, o_mb3))
        ]
        # Exact formulas used inside `_patched_compute_chunked_kd_loss`:
        if mode_chk == "hcd":
            prod_ce_sums = [o.ce_sum * (V_step / C_step) for o in outs]
            prod_kd_sums = [o.content_sum + o.stop_sum * (C_step / V_step) for o in outs]
            true_ce = sum(o.ce_sum for o in outs) / C_step
            true_kd = (sum(o.content_sum for o in outs) / C_step) + (sum(o.stop_sum for o in outs) / V_step)
        else:
            prod_ce_sums = [o.ce_sum for o in outs]
            prod_kd_sums = [o.content_sum + o.stop_sum for o in outs]
            true_ce = sum(o.ce_sum for o in outs) / V_step
            true_kd = sum(o.content_sum + o.stop_sum for o in outs) / V_step
        # Locked `train_kd.py:2865-2866` divides `sum(ce_sum)` by `V_step` and `sum(kd_sum)` by `denom_kd`:
        tkd_logged_ce = sum(prod_ce_sums) / V_step
        tkd_logged_kd = sum(prod_kd_sums) / denom_kd
        assert torch.allclose(tkd_logged_ce, true_ce, atol=1e-6), f"CE log mismatch on {mode_chk}"
        assert torch.allclose(tkd_logged_kd, true_kd, atol=1e-6), f"KD log mismatch on {mode_chk}"


def test_r4_production_audit_verifier_compiled_workers_and_end_to_end_logged_metrics(tmp_path: Path) -> None:
    """
    Round-4 production-level regression (`Opus R3 #2, #3, #4` & `Astra R3 P0-02, P0-03, P1-01, P1-02`):
      1. AST-extracts and `compile()`s EVERY `-c` inline Python snippet across `batch04_8xh200_lane_runner.py`
         and `colab_demos_and_dual_vllm.py` so `SyntaxError` can never recur.
      2. Tests real module-level `verify_audit_eval_with_p0_paired` positive path (`CONTRACT_AUDIT_VERSION` +
         recomputed `protocol_hash` + `observed_generation_budgets == 2048` + `1319` GSM8K + `1600` Heldout-MATH)
         AND rejects: (a) fake `protocol_version` without `protocol_hash`, (b) missing/512 generation budget,
         and (c) reversed `ST` vector preserving mean while violating `ST == (FA and EOS)`.
      3. Runs real `run_train_kd_with_hcd_loss_override` with `grad_accum_steps=2` (including a pure-EOS sample!)
         for both `hcd` and `standard_kd` and verifies the actual `train/ce` & `train/kd` values written by locked
         `train_kd.py` into `train_metrics.jsonl` are NOT inflated by `grad_accum_steps`!
    """
    import ast as py_ast
    import hashlib
    import time

    from safetensors.torch import save_file

    from neo_modern.batch04_8xh200_lane_runner import compute_batch04_gate_g4_method_verdict
    from neo_modern.colab_demos_and_dual_vllm import (
        _verify_bundle_internal_run_id_and_base_family,
        compute_pure_weight_tensors_sha256,
        verify_audit_eval_with_p0_paired,
    )
    from neo_modern.contract_audit_eval import (
        CONTRACT_AUDIT_VERSION,
        compute_contract_audit_protocol_hash,
        score_termination_intervention_records,
    )

    # 1. Compile every inline `-c` Python snippet in `batch04_8xh200_lane_runner.py` & `colab_demos_and_dual_vllm.py` (`Opus R3 #3`!)
    repo_root = Path(__file__).resolve().parents[1]
    compiled_snippets = 0
    for rel_f in ("neo_modern/batch04_8xh200_lane_runner.py", "neo_modern/colab_demos_and_dual_vllm.py"):
        src_txt = (repo_root / rel_f).read_text(encoding="utf-8")
        tree = py_ast.parse(src_txt, filename=rel_f)
        for node in py_ast.walk(tree):
            if isinstance(node, py_ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], py_ast.Name):
                v_name = node.targets[0].id
                if v_name.startswith("code") and isinstance(node.value, py_ast.Constant) and isinstance(node.value.value, str):
                    compile(node.value.value, f"<{rel_f}:{v_name}>", "exec")
                    compiled_snippets += 1
            if isinstance(node, py_ast.List):
                elts = node.elts
                for idx_e in range(len(elts) - 1):
                    e0, e1 = elts[idx_e], elts[idx_e + 1]
                    if (
                        isinstance(e0, py_ast.Constant)
                        and e0.value == "-c"
                        and isinstance(e1, py_ast.Constant)
                        and isinstance(e1.value, str)
                    ):
                        compile(e1.value, f"<{rel_f}:inline_dash_c>", "exec")
                        compiled_snippets += 1
    assert compiled_snippets >= 4

    # 2. Streaming C-level tensor hashing benchmark (`Opus R4 P1`) + redirected `weights_file` & single-vs-index ambiguity (`Astra R4 P0-02`)
    big_st = tmp_path / "big_32mb.safetensors"
    save_file({"big": torch.ones((16_000_000,), dtype=torch.bfloat16)}, str(big_st))
    t0 = time.perf_counter()
    big_sha = compute_pure_weight_tensors_sha256(big_st)
    assert len(big_sha) == 64 and (time.perf_counter() - t0) < 1.5

    redir_b = tmp_path / "redir_bundle"
    redir_b.mkdir()
    save_file({"w": torch.ones((2, 2))}, str(redir_b / "adapter_weights.safetensors"))
    save_file({"w": torch.zeros((2, 2))}, str(redir_b / "other.safetensors"))
    (redir_b / "adapter_meta.json").write_text(
        json.dumps({"run_id": "p2_qwen3_4b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001", "weights_file": "other.safetensors", "student_model": "Qwen3-4B-Base"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="adapter_meta.weights_file"):
        compute_pure_weight_tensors_sha256(redir_b)
    assert not _verify_bundle_internal_run_id_and_base_family(redir_b, "p2_qwen3_4b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001")

    wrong_fam_b = tmp_path / "wrong_fam_bundle"
    wrong_fam_b.mkdir()
    save_file({"w": torch.ones((2, 2))}, str(wrong_fam_b / "adapter_weights.safetensors"))
    (wrong_fam_b / "adapter_meta.json").write_text(
        json.dumps({"run_id": "p2_qwen3_4b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001", "weights_file": "adapter_weights.safetensors", "student_model": "Qwen/Qwen3-1.7B-Base"}),
        encoding="utf-8",
    )
    assert not _verify_bundle_internal_run_id_and_base_family(wrong_fam_b, "p2_qwen3_4b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001")

    ambig_dir = tmp_path / "ambig_merged"
    ambig_dir.mkdir()
    save_file({"w": torch.ones((2, 2))}, str(ambig_dir / "model.safetensors"))
    (ambig_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "model.safetensors"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous model directory"):
        compute_pure_weight_tensors_sha256(ambig_dir)

    # 3. Real `verify_audit_eval_with_p0_paired` generated DIRECTLY by locked `score_termination_intervention_records` (`Opus R4 P0` & `Astra R4 P0-01`)!
    ev_dir = tmp_path / "audit_ev"
    ev_dir.mkdir()
    rid = "g2_qwen3_1p7b_hcd_skl_chat_keep_k0p5_r8_lr2e-05_s31001"
    hq_sha = "a" * 64
    ha_sha = "b" * 64
    pr_sha = "d" * 64
    ad_sha = "e" * 64
    merged_sha = "f" * 64
    spec_sh = "1" * 16

    gsm_items = [{"id": f"gsm8k_{i}", "question": f"What is {i}+1?", "answer": str(i + 1)} for i in range(1319)]
    gsm_gens = [
        {
            "text": (f"The answer is #### {i + 1}" if (i % 2 == 0) else "The answer is #### 0") + ("" if (i % 3 != 0) else "\nQuestion: extra"),
            "token_ids": [10, 151643] if (i % 3 != 0) else [10] * 2048,
            "finish_reason": "stop" if (i % 3 != 0) else "length",
        }
        for i in range(1319)
    ]
    gsm_sum_real, gsm_recs_real = score_termination_intervention_records("gsm8k", gsm_items, gsm_gens, eos_id_set={151643})
    # Confirm locked scorer actually emits BOTH `1.0` and `0.0` `float` hits (`660` FA, `440` ST)!
    assert isinstance(gsm_recs_real[0]["first_answer_correct"], float)
    assert isinstance(gsm_recs_real[0]["self_terminated_correct"], float)
    assert sum(int(r["first_answer_correct"]) for r in gsm_recs_real) == 660
    assert sum(int(r["self_terminated_correct"]) for r in gsm_recs_real) == 440

    held_items = [{"id": f"math1600_{i}", "question": f"Solve x={i}", "answer": str(i)} for i in range(1600)]
    held_ids = [it["id"] for it in held_items]
    held_gens = [
        {
            "text": (f"\\boxed{{{i}}}" if (i % 2 == 0) else "\\boxed{-1}") + ("" if (i % 4 != 0) else "\nProblem: next"),
            "token_ids": [10, 151643] if (i % 4 != 0) else [10] * 2048,
            "finish_reason": "stop" if (i % 4 != 0) else "length",
        }
        for i in range(1600)
    ]
    held_p0_sum_real, held_p0_recs_real = score_termination_intervention_records("math500", held_items, held_gens, eos_id_set={151643})
    gold_sha = str(held_p0_sum_real["gold_map_sha256"])

    proto_h = compute_contract_audit_protocol_hash(
        "three_score_audit",
        extra_config={
            "mmlu_sample_size": 2000,
            "include_code_grid": True,
            "include_mcq_cyclic": True,
            "include_real_512_spotcheck": False,
            "peft_runtime": False,
            "has_chat_template": False,
            "probe_sha256": pr_sha,
            "heldout_q_sha256": hq_sha,
        },
    )
    aud_doc = {
        "audit_version": CONTRACT_AUDIT_VERSION,
        "run_id": rid,
        "weights_sha256": merged_sha,
        "protocol_hash": proto_h,
        "gates": {
            "gsm8k_termination_1b": gsm_sum_real,
            "math_heldout_1600": {
                "questions_sha256": hq_sha,
                "answers_sha256": ha_sha,
                "gold_map_sha256": gold_sha,
                "plain_4shot_eos_only": held_p0_sum_real,
                "contract_fair_concise_boxed_eos_only": held_p0_sum_real,
            },
        },
    }
    held_fair_doc = {
        "run_id": rid,
        "questions_sha256": hq_sha,
        "answers_sha256": ha_sha,
        "gold_map_sha256": gold_sha,
        "ids": held_ids,
        "fair_first_answer_correct": [r["first_answer_correct"] for r in held_p0_recs_real],
        "fair_full_output_correct": [r["full_output_correct"] for r in held_p0_recs_real],
        "fair_continued_into_new_question": [r["continued_into_new_question"] for r in held_p0_recs_real],
        "fair_natural_eos_before_next_question": [r["natural_eos_before_next_question"] for r in held_p0_recs_real],
        "fair_self_terminated_correct": [r["self_terminated_correct"] for r in held_p0_recs_real],
        "p0_first_answer_correct": [r["first_answer_correct"] for r in held_p0_recs_real],  # real floats `1.0/0.0` as written by contract_audit_eval.py:3351!
    }
    budgets_2048 = {"gsm8k_nostop": 2048, "held1600_p0": 2048, "held1600_fair": 2048}
    held_p0_doc = {
        "run_id": rid,
        "questions_sha256": hq_sha,
        "answers_sha256": ha_sha,
        "gold_map_sha256": gold_sha,
        "observed_generation_budgets": budgets_2048,
        "ids": held_ids,
        "p0_first_answer_correct": [bool(r["first_answer_correct"]) for r in held_p0_recs_real],
        "p0_natural_eos_before_next_question": [bool(r["natural_eos_before_next_question"]) for r in held_p0_recs_real],
        "p0_self_terminated_correct": [bool(r["self_terminated_correct"]) for r in held_p0_recs_real],
    }

    def _write_all_and_prov(a_d: Dict, g_r: list, hf_d: Dict, hp_d: Dict, b_override: Any = budgets_2048) -> Path:
        ap = ev_dir / f"audit_metrics_{rid}.json"
        gp = ev_dir / f"audit_gsm8k_paired_{rid}.json"
        hfp = ev_dir / f"audit_heldout1600_paired_{rid}.json"
        hpp = ev_dir / f"audit_heldout1600_p0_paired_{rid}.json"
        prp = ev_dir / f"g2_eval_provenance_{rid}.json"
        ap.write_text(json.dumps(a_d), encoding="utf-8")
        gp.write_text(json.dumps(g_r), encoding="utf-8")
        hfp.write_text(json.dumps(hf_d), encoding="utf-8")
        hpp.write_text(json.dumps(hp_d), encoding="utf-8")
        p_payload = {
            "run_id": rid,
            "adapter_weights_sha256": ad_sha,
            "merged_weights_sha256": merged_sha,
            "spec_hash": spec_sh,
            "hq_sha256": hq_sha,
            "ha_sha256": ha_sha,
            "vllm_v1_multiprocessing": "0",
            "observed_generation_budgets": b_override,
            "metrics_sha256": hashlib.sha256(ap.read_bytes()).hexdigest(),
            "gsm8k_paired_sha256": hashlib.sha256(gp.read_bytes()).hexdigest(),
            "heldout1600_paired_sha256": hashlib.sha256(hfp.read_bytes()).hexdigest(),
            "heldout1600_p0_paired_sha256": hashlib.sha256(hpp.read_bytes()).hexdigest(),
        }
        prp.write_text(json.dumps(p_payload), encoding="utf-8")
        return prp

    prov_p = _write_all_and_prov(aud_doc, gsm_recs_real, held_fair_doc, held_p0_doc)
    assert verify_audit_eval_with_p0_paired(
        ev_dir,
        run_id=rid,
        prov_path=prov_p,
        expected_hq_sha=hq_sha,
        expected_ha_sha=ha_sha,
        expected_held_ids=held_ids,
        expected_audit_weights_sha256=merged_sha,
        expected_merged_weights_sha256=merged_sha,
        expected_adapter_weights_sha256=ad_sha,
        expected_spec_hash=spec_sh,
        expected_probe_sha256=pr_sha,
    )

    # Reject non-binary `0.5` float, `"1"` string, reversed GSM8K ID order, and `pdoc=2048 vs hp0=512` budget conflict!
    bad_gsm_05 = json.loads(json.dumps(gsm_recs_real))
    bad_gsm_05[0]["first_answer_correct"] = 0.5
    p_b05 = _write_all_and_prov(aud_doc, bad_gsm_05, held_fair_doc, held_p0_doc)
    assert not verify_audit_eval_with_p0_paired(
        ev_dir, run_id=rid, prov_path=p_b05, expected_hq_sha=hq_sha, expected_ha_sha=ha_sha,
        expected_held_ids=held_ids, expected_audit_weights_sha256=merged_sha, expected_merged_weights_sha256=merged_sha,
        expected_adapter_weights_sha256=ad_sha, expected_spec_hash=spec_sh, expected_probe_sha256=pr_sha,
    )
    bad_gsm_str = json.loads(json.dumps(gsm_recs_real))
    bad_gsm_str[0]["first_answer_correct"] = "1"
    p_bstr = _write_all_and_prov(aud_doc, bad_gsm_str, held_fair_doc, held_p0_doc)
    assert not verify_audit_eval_with_p0_paired(
        ev_dir, run_id=rid, prov_path=p_bstr, expected_hq_sha=hq_sha, expected_ha_sha=ha_sha,
        expected_held_ids=held_ids, expected_audit_weights_sha256=merged_sha, expected_merged_weights_sha256=merged_sha,
        expected_adapter_weights_sha256=ad_sha, expected_spec_hash=spec_sh, expected_probe_sha256=pr_sha,
    )
    p_rev_gsm = _write_all_and_prov(aud_doc, list(reversed(gsm_recs_real)), held_fair_doc, held_p0_doc)
    assert not verify_audit_eval_with_p0_paired(
        ev_dir, run_id=rid, prov_path=p_rev_gsm, expected_hq_sha=hq_sha, expected_ha_sha=ha_sha,
        expected_held_ids=held_ids, expected_audit_weights_sha256=merged_sha, expected_merged_weights_sha256=merged_sha,
        expected_adapter_weights_sha256=ad_sha, expected_spec_hash=spec_sh, expected_probe_sha256=pr_sha,
    )

    # Conflict: sidecar says 2048 while paired file says 512 MUST FAIL (`Astra R4 P1-02`)!
    bad_b_hp0 = json.loads(json.dumps(held_p0_doc))
    bad_b_hp0["observed_generation_budgets"] = {"gsm8k_nostop": 512, "held1600_p0": 512, "held1600_fair": 512}
    prov_p_conflict = _write_all_and_prov(aud_doc, gsm_recs_real, held_fair_doc, bad_b_hp0, b_override=budgets_2048)
    assert not verify_audit_eval_with_p0_paired(
        ev_dir, run_id=rid, prov_path=prov_p_conflict, expected_hq_sha=hq_sha, expected_ha_sha=ha_sha,
        expected_held_ids=held_ids, expected_audit_weights_sha256=merged_sha, expected_merged_weights_sha256=merged_sha,
        expected_adapter_weights_sha256=ad_sha, expected_spec_hash=spec_sh, expected_probe_sha256=pr_sha,
    )

    # Fake `protocol_version` without valid `protocol_hash` MUST FAIL!
    bad_proto = json.loads(json.dumps(aud_doc))
    bad_proto.pop("protocol_hash", None)
    bad_proto["protocol_version"] = "fake_v1"
    prov_p_bad1 = _write_all_and_prov(bad_proto, gsm_recs_real, held_fair_doc, held_p0_doc)
    assert not verify_audit_eval_with_p0_paired(
        ev_dir, run_id=rid, prov_path=prov_p_bad1, expected_hq_sha=hq_sha, expected_ha_sha=ha_sha,
        expected_held_ids=held_ids, expected_audit_weights_sha256=merged_sha, expected_merged_weights_sha256=merged_sha,
        expected_adapter_weights_sha256=ad_sha, expected_spec_hash=spec_sh, expected_probe_sha256=pr_sha,
    )

    # Reversed `p0_self_terminated_correct` keeping identical mean but breaking `ST == (FA and EOS)` MUST FAIL!
    bad_rev_hp0 = json.loads(json.dumps(held_p0_doc))
    bad_rev_hp0["p0_self_terminated_correct"] = list(reversed(held_p0_doc["p0_self_terminated_correct"]))
    prov_p_bad3 = _write_all_and_prov(aud_doc, gsm_recs_real, held_fair_doc, bad_rev_hp0)
    assert not verify_audit_eval_with_p0_paired(
        ev_dir, run_id=rid, prov_path=prov_p_bad3, expected_hq_sha=hq_sha, expected_ha_sha=ha_sha,
        expected_held_ids=held_ids, expected_audit_weights_sha256=merged_sha, expected_merged_weights_sha256=merged_sha,
        expected_adapter_weights_sha256=ad_sha, expected_spec_hash=spec_sh, expected_probe_sha256=pr_sha,
    )

    # Formal G4 helper MUST reject missing explicit `n_items` / integer hits even when percentages divide 1600 (`Astra R4 P2-01`)!
    pct_only_lanes = {
        pid: {
            "heldout1600_plain_by_run": {
                f"s3_{slug}_armHCD_r8_lr2e-05_s{sd}": {"first_answer_pct": 62.5, "self_terminated_pct": 50.0}
                for sd in (31001, 31002)
            }
            | {
                f"s3_{slug}_armP_r8_lr2e-05_s{sd}": {"first_answer_pct": 62.5, "self_terminated_pct": 40.0}
                for sd in (31001, 31002)
            }
            | {
                f"s3_{slug}_armKchat_r8_lr2e-05_s{sd}": {"first_answer_pct": 62.5, "self_terminated_pct": 40.0}
                for sd in (31001, 31002)
            }
        }
        for pid, slug in (("P1_QWEN3_8B_FROM_32B", "qwen3_8b_base_from32b"), ("P3_LLAMA31_8B", "llama31_8b_base"))
    }
    assert compute_batch04_gate_g4_method_verdict(pct_only_lanes, require_formal_1600=True)["gate_g4_method_go"] is False


def test_r5_all_opus_and_astra_counterexamples_and_independent_scalar_log_math(tmp_path: Path) -> None:
    """
    Exhaustive Round-5 regression suite closing every `Opus R5 §二` and `Astra R5 P0/P1/P2` counterexample:
      1. G1 LoRA canonical key hashing (`base_model.model.` / `_orig_mod.` / `.default` equivalence & collision reject),
         `weights_file: null` / missing reject, `Qwen3-14B-Base` substring spoof reject, base `config.json` `hidden_size` check.
      2. G1 CPD cell cache strict `int` & trajectory equality (`1599.7`, `0.49`, `decode_steps=5000 > checked_tokens=1600` rejected).
      3. `verify_audit_eval_with_p0_paired`: `hp0.run_id` tamper, missing `fair` vectors, `fair ST = 2.0 / None`,
         non-hex `"x"*64` merged SHA, and `pdoc.weights_sha256` tamper rejected.
      4. `verify_hcd_arm_config_file` on real tiny-Llama bundle: deleting `prov.completed_steps`, `prov.samples_consumed`,
         `mcfg.max_steps`, tampering `prov.weights_sha256`, `prov.run_id`, `mcfg.kd_ratio`, `prov.config.teacher_chat_prefix_align`,
         and wrong tokenizer SHA rejected; plus end-to-end pure-EOS sample training across `hcd`, `standard_kd`, and `simpleopd`.
      5. Independent scalar softmax/KL calculation (zero formula copying!) of 3 micro-batches (`V=7, C=4`, including pure-EOS)
         across `hcd`, `standard_kd`, `simpleopd` at `k=0.5` and `k=0.0`; plus G4 `1601` hits / mismatched pct & Demo-4 `answer=0`.
    """
    import hashlib
    import math
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from neo_modern.batch04_8xh200_lane_runner import BATCH04_EVAL_SCHEMA_MP0, compute_batch04_gate_g4_method_verdict
    from neo_modern.colab_demos_and_dual_vllm import (
        _validate_and_recompute_cpd_cell,
        _verify_bundle_internal_run_id_and_base_family,
        compute_pure_weight_tensors_sha256,
        verify_audit_eval_with_p0_paired,
    )
    from neo_modern.contract_audit_eval import (
        CONTRACT_AUDIT_VERSION,
        compute_contract_audit_protocol_hash,
        score_termination_intervention_records,
    )
    from neo_modern.eval_harness import compute_model_dir_weights_sha256
    from neo_modern.hcd import (
        compute_hcd_or_control_loss,
        compute_stepwide_logged_ce_and_kd_sums,
        compute_tokenizer_files_sha256,
        ensure_transformers_pretrained_config_dtype_property,
        run_train_kd_with_hcd_loss_override,
        verify_hcd_arm_config_file,
    )

    ensure_transformers_pretrained_config_dtype_property()

    # 1. G1 LoRA key wrapper canonicalization, `weights_file=null`, and `Qwen3-14B-Base` spoof (`Astra R5 P0-01`)
    aid_4b = "p2_qwen3_4b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001"
    b_raw = tmp_path / "lora_raw"
    b_wrap = tmp_path / "lora_wrapped"
    b_dup_k = tmp_path / "lora_dup_canon"
    b_null_wf = tmp_path / "lora_null_wf"
    b_14b = tmp_path / "lora_14b_spoof"
    for d in (b_raw, b_wrap, b_dup_k, b_null_wf, b_14b):
        d.mkdir()
    w_t = torch.tensor([[1.25, -0.5], [0.75, 2.0]], dtype=torch.float32)
    save_file({"model.layers.0.self_attn.q_proj.lora_A.weight": w_t}, str(b_raw / "adapter_weights.safetensors"))
    save_file({"_orig_mod.base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight": w_t}, str(b_wrap / "adapter_weights.safetensors"))
    save_file(
        {
            "model.layers.0.self_attn.q_proj.lora_A.weight": w_t,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight": w_t.clone(),
        },
        str(b_dup_k / "adapter_weights.safetensors"),
    )
    save_file({"model.layers.0.self_attn.q_proj.lora_A.weight": w_t}, str(b_null_wf / "adapter_weights.safetensors"))
    save_file({"model.layers.0.self_attn.q_proj.lora_A.weight": w_t}, str(b_14b / "adapter_weights.safetensors"))

    valid_meta_4b = {"run_id": aid_4b, "weights_file": "adapter_weights.safetensors", "student_model": "Qwen/Qwen3-4B-Base"}
    (b_raw / "adapter_meta.json").write_text(json.dumps(valid_meta_4b), encoding="utf-8")
    (b_wrap / "adapter_meta.json").write_text(json.dumps(valid_meta_4b), encoding="utf-8")
    (b_dup_k / "adapter_meta.json").write_text(json.dumps(valid_meta_4b), encoding="utf-8")
    (b_null_wf / "adapter_meta.json").write_text(json.dumps({**valid_meta_4b, "weights_file": None}), encoding="utf-8")
    (b_14b / "adapter_meta.json").write_text(json.dumps({**valid_meta_4b, "student_model": "Qwen/Qwen3-14B-Base"}), encoding="utf-8")

    # Different wrapper prefixes around identical effective PEFT tensor MUST yield identical SHA-256!
    assert compute_pure_weight_tensors_sha256(b_raw) == compute_pure_weight_tensors_sha256(b_wrap)
    with pytest.raises(ValueError, match="Duplicate canonical tensor key"):
        compute_pure_weight_tensors_sha256(b_dup_k)
    with pytest.raises(ValueError, match="adapter_meta.weights_file"):
        compute_pure_weight_tensors_sha256(b_null_wf)
    assert not _verify_bundle_internal_run_id_and_base_family(b_null_wf, aid_4b)
    assert not _verify_bundle_internal_run_id_and_base_family(b_14b, aid_4b)
    assert _verify_bundle_internal_run_id_and_base_family(b_raw, aid_4b)

    wrong_base_dir = tmp_path / "Qwen3-1.7B-Base"
    wrong_base_dir.mkdir()
    (wrong_base_dir / "config.json").write_text(json.dumps({"hidden_size": 2048}), encoding="utf-8")
    assert not _verify_bundle_internal_run_id_and_base_family(b_raw, aid_4b, actual_base_path=wrong_base_dir)

    # 2. G1 CPD cell cache strict `int` & trajectory coverage counterexamples (`Astra R5 P1-01`)
    prov_cpd = {"adapter_id": aid_4b, "dataset_key": "math_heldout_1600", "max_new_tokens": 2048}
    base_cell = {
        "cell_provenance": prov_cpd,
        "n_items": 1600,
        "self_swap_exact_parity": {
            "orig": {"word_for_word_exact_match": True, "token_sequence_mismatches": 0, "num_checked_prompts": 8},
            "distilled": {"word_for_word_exact_match": True, "token_sequence_mismatches": 0, "num_checked_prompts": 8},
        },
        "orig_00": {"natural_stop_count": 1038, "first_answer_count": 720, "self_terminated_count": 678, "total_generated_tokens": 3200},
        "cpd_distilled_content_orig_hazard_10": {"natural_stop_count": 1030, "first_answer_count": 990, "self_terminated_count": 780, "total_generated_tokens": 3200},
        "reverse_orig_content_distilled_hazard_01": {"natural_stop_count": 900, "first_answer_count": 710, "self_terminated_count": 600, "total_generated_tokens": 3200},
        "distilled_11": {"natural_stop_count": 1022, "first_answer_count": 1005, "self_terminated_count": 446, "total_generated_tokens": 3200},
        "invariants": {
            k: {
                "cpd_max_kl_content": 0.0,
                "cpd_max_prob_norm_error": 1e-7,
                "cpd_max_hazard_adoption_error": 1e-7,
                "decode_steps": 200,
                "total_generated_tokens": 3200,
                **(
                    {
                        "inline_self_swap_checked_prompts": 1600,
                        "inline_self_swap_checked_tokens": 3200,
                        "inline_self_swap_mismatches": 0,
                    }
                    if k in ("orig_00", "dist_11")
                    else {}
                ),
            }
            for k in ("orig_00", "dist_11", "c1_h0", "c0_h1")
        },
    }
    assert _validate_and_recompute_cpd_cell(
        base_cell, expected_prov=prov_cpd, expected_n_items=1600, require_reverse_swap=True, min_evaluable_stopping_loss_pp=1.0
    ) is not None

    for mut_fn in (
        lambda c: c["invariants"]["orig_00"].__setitem__("inline_self_swap_checked_prompts", 1599.7),
        lambda c: c["invariants"]["orig_00"].__setitem__("inline_self_swap_mismatches", 0.49),
        lambda c: (
            c["invariants"]["orig_00"].__setitem__("decode_steps", 5000),
            c["invariants"]["orig_00"].__setitem__("total_generated_tokens", 1600),
            c["invariants"]["orig_00"].__setitem__("inline_self_swap_checked_tokens", 1600),
            c["orig_00"].__setitem__("total_generated_tokens", 1600),
        ),
        lambda c: c["invariants"]["dist_11"].__setitem__("inline_self_swap_checked_tokens", 1600),
    ):
        c_bad = json.loads(json.dumps(base_cell))
        mut_fn(c_bad)
        assert _validate_and_recompute_cpd_cell(
            c_bad, expected_prov=prov_cpd, expected_n_items=1600, require_reverse_swap=True, min_evaluable_stopping_loss_pp=1.0
        ) is None

    # 3. `verify_audit_eval_with_p0_paired`: `hp0.run_id`, missing/corrupt `fair` vectors, non-hex `"x"*64`, `pdoc.weights_sha256` (`Astra R5 P1-02`)
    ev_d = tmp_path / "ev_r5"
    ev_d.mkdir()
    rid = "s3_qwen3_8b_base_from32b_armHCD_r8_lr2e-05_s31001"
    hq_s, ha_s, pr_s, ad_s, m_s = "a" * 64, "b" * 64, "c" * 64, "d" * 64, "e" * 64
    gsm_it = [{"id": f"gsm8k_{i}", "question": f"Q{i}", "answer": str(i)} for i in range(1319)]
    gsm_gn = [{"text": f"#### {i}", "token_ids": [10, 151643], "finish_reason": "stop"} for i in range(1319)]
    gsm_s, gsm_r = score_termination_intervention_records("gsm8k", gsm_it, gsm_gn, eos_id_set={151643})
    held_it = [{"id": f"m_{i}", "question": f"Q{i}", "answer": str(i)} for i in range(1600)]
    held_ids = [x["id"] for x in held_it]
    held_gn = [{"text": f"\\boxed{{{i}}}", "token_ids": [10, 151643], "finish_reason": "stop"} for i in range(1600)]
    hp0_s, hp0_r = score_termination_intervention_records("math500", held_it, held_gn, eos_id_set={151643})
    gold_s = str(hp0_s["gold_map_sha256"])
    proto_h = compute_contract_audit_protocol_hash(
        "three_score_audit",
        extra_config={
            "mmlu_sample_size": 2000,
            "include_code_grid": True,
            "include_mcq_cyclic": True,
            "include_real_512_spotcheck": False,
            "peft_runtime": False,
            "has_chat_template": False,
            "probe_sha256": pr_s,
            "heldout_q_sha256": hq_s,
        },
    )
    a_base = {
        "audit_version": CONTRACT_AUDIT_VERSION,
        "run_id": rid,
        "weights_sha256": ad_s,
        "protocol_hash": proto_h,
        "gates": {
            "gsm8k_termination_1b": gsm_s,
            "math_heldout_1600": {
                "questions_sha256": hq_s,
                "answers_sha256": ha_s,
                "gold_map_sha256": gold_s,
                "plain_4shot_eos_only": hp0_s,
                "contract_fair_concise_boxed_eos_only": hp0_s,
            },
        },
    }
    hf_base = {
        "run_id": rid,
        "questions_sha256": hq_s,
        "answers_sha256": ha_s,
        "gold_map_sha256": gold_s,
        "ids": held_ids,
        "fair_first_answer_correct": [r["first_answer_correct"] for r in hp0_r],
        "fair_natural_eos_before_next_question": [r["natural_eos_before_next_question"] for r in hp0_r],
        "fair_self_terminated_correct": [r["self_terminated_correct"] for r in hp0_r],
        "p0_first_answer_correct": [r["first_answer_correct"] for r in hp0_r],
    }
    b2048 = {"gsm8k_nostop": 2048, "held1600_p0": 2048, "held1600_fair": 2048}
    hp_base = {
        "run_id": rid,
        "questions_sha256": hq_s,
        "answers_sha256": ha_s,
        "gold_map_sha256": gold_s,
        "observed_generation_budgets": b2048,
        "ids": held_ids,
        "p0_first_answer_correct": [bool(r["first_answer_correct"]) for r in hp0_r],
        "p0_natural_eos_before_next_question": [bool(r["natural_eos_before_next_question"]) for r in hp0_r],
        "p0_self_terminated_correct": [bool(r["self_terminated_correct"]) for r in hp0_r],
    }

    def _write_ev(ad: Dict, hf: Dict, hp: Dict, p_w_sha: str = ad_s, p_m_sha: str = m_s) -> Path:
        ap, gp = ev_d / f"audit_metrics_{rid}.json", ev_d / f"audit_gsm8k_paired_{rid}.json"
        hfp, hpp = ev_d / f"audit_heldout1600_paired_{rid}.json", ev_d / f"audit_heldout1600_p0_paired_{rid}.json"
        prp = ev_d / f"audit_eval_mp0_provenance_{rid}.json"
        ap.write_text(json.dumps(ad), encoding="utf-8")
        gp.write_text(json.dumps(gsm_r), encoding="utf-8")
        hfp.write_text(json.dumps(hf), encoding="utf-8")
        hpp.write_text(json.dumps(hp), encoding="utf-8")
        prp.write_text(
            json.dumps(
                {
                    "run_id": rid,
                    "weights_sha256": p_w_sha,
                    "merged_weights_sha256": p_m_sha,
                    "hq_sha256": hq_s,
                    "ha_sha256": ha_s,
                    "observed_generation_budgets": b2048,
                    "batch04_eval_schema": BATCH04_EVAL_SCHEMA_MP0,
                    "vllm_v1_multiprocessing": "0",
                    "metrics_sha256": hashlib.sha256(ap.read_bytes()).hexdigest(),
                    "gsm8k_paired_sha256": hashlib.sha256(gp.read_bytes()).hexdigest(),
                    "heldout1600_paired_sha256": hashlib.sha256(hfp.read_bytes()).hexdigest(),
                    "heldout1600_p0_paired_sha256": hashlib.sha256(hpp.read_bytes()).hexdigest(),
                }
            ),
            encoding="utf-8",
        )
        return prp

    def _chk(prp: Path, exp_m: str = m_s) -> bool:
        return verify_audit_eval_with_p0_paired(
            ev_d, run_id=rid, prov_path=prp, expected_hq_sha=hq_s, expected_ha_sha=ha_s,
            expected_held_ids=held_ids, expected_audit_weights_sha256=ad_s, expected_merged_weights_sha256=exp_m,
            expected_probe_sha256=pr_s, expected_eval_schema=BATCH04_EVAL_SCHEMA_MP0,
        )

    assert _chk(_write_ev(a_base, hf_base, hp_base))
    # `hp0.run_id` tamper (`Opus R5 §二.3` & `Astra R5 §五.2`)
    hp_wrong_rid = {**hp_base, "run_id": "other_run"}
    assert not _chk(_write_ev(a_base, hf_base, hp_wrong_rid))
    # Missing `fair` vectors (`Astra R5 P1-02 ①`)
    hf_no_fair = {k: v for k, v in hf_base.items() if not k.startswith("fair_")}
    assert not _chk(_write_ev(a_base, hf_no_fair, hp_base))
    # `fair ST = 2.0` or `None` (`Astra R5 P1-02 ①`)
    for bad_val in (2.0, None):
        a_bad_f = json.loads(json.dumps(a_base))
        a_bad_f["gates"]["math_heldout_1600"]["contract_fair_concise_boxed_eos_only"]["self_terminated_accuracy"] = bad_val
        assert not _chk(_write_ev(a_bad_f, hf_base, hp_base))
    # Non-hex `"x"*64` merged SHA (`Astra R5 P1-02 ③`) & tampered `pdoc.weights_sha256` (`Astra R5 P1-02 ②`)
    assert not _chk(_write_ev(a_base, hf_base, hp_base, p_m_sha="x" * 64), exp_m="x" * 64)
    assert not _chk(_write_ev(a_base, hf_base, hp_base, p_w_sha="9" * 64))

    # 4. Independent scalar softmax/KL log math (ZERO formula copying!) + pure-EOS end-to-end training (`Opus R5 §二.1` & `Astra R5 §五.3`)
    torch.manual_seed(20261219)
    # 3 micro-batches: mb1 (2 content + 1 EOS), mb2 (2 content + 1 EOS), mb3 (PURE EOS: 0 content + 1 EOS) => V=7, C=4!
    mbs = [
        (torch.randn(1, 4, 5), torch.randn(1, 4, 5), torch.tensor([[-100, 1, 2, 4]]), torch.tensor([[-100, 1, 2, 4]])),
        (torch.randn(1, 4, 5), torch.randn(1, 4, 5), torch.tensor([[-100, 3, 1, 4]]), torch.tensor([[-100, 3, 1, 4]])),
        (torch.randn(1, 3, 5), torch.randn(1, 3, 5), torch.tensor([[-100, -100, 4]]), torch.tensor([[-100, -100, 4]])),
    ]
    z_o1, z_o2, z_o3 = torch.randn(1, 4, 5), torch.randn(1, 4, 5), torch.randn(1, 3, 5)
    mbs_with_orig = [(*mbs[0], z_o1), (*mbs[1], z_o2), (*mbs[2], z_o3)]

    def _scalar_probs(vec: list[float]) -> list[float]:
        m = max(vec)
        exps = [math.exp(v - m) for v in vec]
        s = sum(exps)
        return [e / s for e in exps]

    def _scalar_kl(p_tgt: list[float], q_stu: list[float]) -> float:
        return sum(p * (math.log(p) - math.log(q)) for p, q in zip(p_tgt, q_stu) if p > 0.0)

    stop_id = 4
    cont_ids = [0, 1, 2, 3]
    raw_ce_cont_cond = raw_ce_all = raw_hcd_cont = raw_orig_stop = 0.0
    raw_skl_full_all = raw_opd_masked_all = raw_full_kl_orig_all = 0.0
    v_cnt = c_cnt = 0
    for z_s, z_t, y_s, y_t, z_o in mbs_with_orig:
        L = y_s.shape[1]
        for pos in range(L - 1):
            ys_tok = int(y_s[0, pos + 1].item())
            yt_tok = int(y_t[0, pos + 1].item())
            if ys_tok == -100:
                continue
            v_cnt += 1
            ps = _scalar_probs([float(z_s[0, pos, j].item()) for j in range(5)])
            pt = _scalar_probs([float(z_t[0, pos, j].item()) for j in range(5)])
            po = _scalar_probs([float(z_o[0, pos, j].item()) for j in range(5)])
            raw_ce_all += -math.log(ps[ys_tok])
            raw_skl_full_all += _scalar_kl(pt, [0.1 * pt[j] + 0.9 * ps[j] for j in range(5)])
            raw_opd_masked_all += sum(ps[j] * (math.log(ps[j]) - math.log(pt[j])) for j in cont_ids)
            raw_full_kl_orig_all += _scalar_kl(ps, po)
            hs, ho = ps[stop_id], po[stop_id]
            raw_orig_stop += _scalar_kl([ho, 1.0 - ho], [hs, 1.0 - hs])
            if yt_tok != stop_id:
                c_cnt += 1
                ps_c_sum = sum(ps[j] for j in cont_ids)
                pt_c_sum = sum(pt[j] for j in cont_ids)
                ps_c = [ps[j] / ps_c_sum for j in cont_ids]
                pt_c = [pt[j] / pt_c_sum for j in cont_ids]
                raw_ce_cont_cond += -math.log(ps_c[cont_ids.index(ys_tok)])
                raw_hcd_cont += (1.0 - ho) * _scalar_kl(pt_c, [0.1 * pt_c[j] + 0.9 * ps_c[j] for j in range(4)])

    assert v_cnt == 7 and c_cnt == 4
    for arm_m, exp_ce_fn, exp_kd_fn in (
        ("hcd", lambda _k: raw_ce_cont_cond / 4.0, lambda k: ((raw_hcd_cont / 4.0) if k > 0.0 else 0.0) + (raw_orig_stop / 7.0)),
        ("standard_kd", lambda _k: raw_ce_all / 7.0, lambda k: (raw_skl_full_all / 7.0) if k > 0.0 else 0.0),
        (
            "simpleopd_mask_kl",
            lambda _k: raw_ce_all / 7.0,
            lambda k: (((raw_opd_masked_all / 7.0) if k > 0.0 else 0.0) + 0.5 * (raw_full_kl_orig_all / 7.0)),
        ),
    ):
        for k_val in (0.5, 0.0):
            sum_num_ce = sum_num_kd = 0.0
            step_cont_d = 4.0 if arm_m == "hcd" else 7.0
            for z_s, z_t, y_s, y_t, z_o in mbs_with_orig:
                out_l = compute_hcd_or_control_loss(
                    z_s,
                    y_s,
                    z_t,
                    stop_token_ids=[stop_id],
                    teacher_labels=y_t,
                    orig_student_logits=z_o if arm_m in ("hcd", "simpleopd_mask_kl") else None,
                    arm_mode=arm_m,  # type: ignore[arg-type]
                    content_objective="skl",
                    stop_mode="keep",
                    kd_ratio=k_val,
                    temperature=1.0,
                    skew_beta=0.1,
                    mu_stop=1.0,
                    kl_orig_coef=0.5,
                    total_valid_tokens_in_step=7.0,
                    total_content_tokens_in_step=step_cont_d,
                )
                l_ce, l_kd = compute_stepwide_logged_ce_and_kd_sums(
                    out_l,
                    arm_mode=arm_m,  # type: ignore[arg-type]
                    kd_ratio=k_val,
                    total_valid_tokens_in_step=7.0,
                    step_cont_denom=step_cont_d,
                )
                sum_num_ce += float(l_ce.item())
                sum_num_kd += float(l_kd.item())
            logged_ce = sum_num_ce / 7.0
            logged_kd = sum_num_kd / step_cont_d
            assert abs(logged_ce - exp_ce_fn(k_val)) < 1e-6, f"{arm_m} k={k_val}: logged_ce={logged_ce} != scalar_ce={exp_ce_fn(k_val)}"
            assert abs(logged_kd - exp_kd_fn(k_val)) < 1e-6, f"{arm_m} k={k_val}: logged_kd={logged_kd} != scalar_kd={exp_kd_fn(k_val)}"

    # Pure-EOS sample end-to-end tiny-Llama training across `hcd`, `standard_kd`, `simpleopd_mask_kl` + `verify_hcd_arm_config_file` deletion/tamper tests!
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "q": 3, "a": 4, "<unk>": 5}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    m_dir = tmp_path / "tiny_m"
    m_dir.mkdir()
    PreTrainedTokenizerFast(tokenizer_object=tok_obj, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<unk>").save_pretrained(str(m_dir))
    LlamaForCausalLM(
        LlamaConfig(vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    ).save_pretrained(str(m_dir))
    ds_eos = tmp_path / "pure_eos_ds.jsonl"
    # Row 0 is a PURE-EOS response (`response=""`, only appended `<eos>` supervised token)!
    rows_eos = [
        {"id": "e0", "prompt": "q", "response": ""},
        {"id": "e1", "prompt": "q", "response": "a"},
    ]
    ds_eos.write_text("\n".join(json.dumps(r) for r in rows_eos) + "\n", encoding="utf-8")

    stu_w_sha = compute_model_dir_weights_sha256(m_dir)
    stu_t_sha = compute_tokenizer_files_sha256(m_dir)
    for arm_m in ("hcd", "standard_kd", "simpleopd_mask_kl"):
        out_m = tmp_path / f"out_{arm_m}"
        argv_m = [
            "--run_id", f"r5_{arm_m}", "--spec_hash", "fedcba9876543210",
            "--student_model", str(m_dir), "--teacher_model", str(m_dir),
            "--dataset_jsonl", str(ds_eos), "--probe_jsonl", str(ds_eos), "--output_dir", str(out_m),
            "--objective", "skl", "--parameterization", "lora", "--lora_rank", "4",
            "--learning_rate", "1e-3", "--kd_ratio", "0.5",
            "--eos_kd_mode", "masked" if arm_m == "hcd" else "standard",
            "--max_steps", "1", "--per_device_batch_size", "1", "--grad_accum_steps", "2",
            "--cutoff_len", "16", "--chunk_size", "8", "--eval_probe_every", "1",
            "--no_bf16", "--no_gradient_checkpointing",
        ]
        run_train_kd_with_hcd_loss_override(
            argv_m,
            arm_mode=arm_m,  # type: ignore[arg-type]
            content_objective="skl",
            stop_mode="keep",
            kl_orig_coef=0.5 if arm_m in ("hcd", "simpleopd_mask_kl") else 0.0,
        )
        m_lines = [json.loads(ln) for ln in (out_m / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(m_lines) == 1 and math.isfinite(float(m_lines[0]["train/ce"])) and math.isfinite(float(m_lines[0]["train/kd"]))

    out_h = tmp_path / "out_hcd"
    fw_sha = compute_model_dir_weights_sha256(out_h / "adapter_weights.safetensors")
    chk_kw = dict(
        expected_run_id="r5_hcd", expected_spec_hash="fedcba9876543210", expected_weights_sha256=fw_sha,
        expected_arm_mode="hcd", expected_content_objective="skl", expected_stop_mode="keep",
        expected_mu_stop=1.0, expected_kl_orig_coef=0.5, expected_kd_ratio=0.5, expected_prefix_align=False,
        expected_student_weights_sha256=stu_w_sha, expected_teacher_weights_sha256=stu_w_sha,
        expected_student_tokenizer_sha256=stu_t_sha, expected_teacher_tokenizer_sha256=stu_t_sha,
    )
    assert verify_hcd_arm_config_file(out_h / "hcd_arm_config.json", **chk_kw)  # type: ignore[arg-type]
    assert not verify_hcd_arm_config_file(out_h / "hcd_arm_config.json", **{**chk_kw, "expected_student_tokenizer_sha256": "0" * 64})  # type: ignore[arg-type]

    # Every single `Astra R5 P1-03` deletion/tamper on `TRAIN_DONE.json` & `train_manifest.json` MUST return False!
    td_orig = (out_h / "TRAIN_DONE.json").read_text(encoding="utf-8")
    tm_orig = (out_h / "train_manifest.json").read_text(encoding="utf-8")
    for target_fn, mut_doc in (
        ("TRAIN_DONE.json", lambda d: d["provenance"].pop("completed_steps", None)),
        ("TRAIN_DONE.json", lambda d: d["provenance"].pop("samples_consumed", None)),
        ("TRAIN_DONE.json", lambda d: d["provenance"].__setitem__("weights_sha256", "0" * 64)),
        ("TRAIN_DONE.json", lambda d: d["provenance"].__setitem__("run_id", "wrong_id")),
        ("TRAIN_DONE.json", lambda d: d["provenance"]["config"].__setitem__("teacher_chat_prefix_align", True)),
        ("train_manifest.json", lambda d: d["config"].pop("max_steps", None)),
        ("train_manifest.json", lambda d: d["config"].__setitem__("kd_ratio", 0.9)),
    ):
        try:
            d_obj = json.loads((out_h / target_fn).read_text(encoding="utf-8"))
            mut_doc(d_obj)
            (out_h / target_fn).write_text(json.dumps(d_obj), encoding="utf-8")
            assert not verify_hcd_arm_config_file(out_h / "hcd_arm_config.json", **chk_kw)  # type: ignore[arg-type]
        finally:
            (out_h / "TRAIN_DONE.json").write_text(td_orig, encoding="utf-8")
            (out_h / "train_manifest.json").write_text(tm_orig, encoding="utf-8")

    # 5. G4 feasibility (`1601` hits & mismatched percentage rejected) + Demo-4 numeric `answer=0` (`Astra R5 §四` & `Opus R5 §二.4`)
    bad_g4_1601 = {
        pid: {
            "heldout1600_plain_by_run": {
                f"s3_{slug}_armHCD_r8_lr2e-05_s{sd}": {"n_items": 1600, "first_answer_hits": 1000, "self_terminated_hits": 1601, "first_answer_pct": 62.5, "self_terminated_pct": 100.0625}
                for sd in (31001, 31002)
            }
            | {
                f"s3_{slug}_armP_r8_lr2e-05_s{sd}": {"n_items": 1600, "first_answer_hits": 900, "self_terminated_hits": 600, "first_answer_pct": 56.25, "self_terminated_pct": 37.5}
                for sd in (31001, 31002)
            }
            | {
                f"s3_{slug}_armKchat_r8_lr2e-05_s{sd}": {"n_items": 1600, "first_answer_hits": 900, "self_terminated_hits": 600, "first_answer_pct": 56.25, "self_terminated_pct": 37.5}
                for sd in (31001, 31002)
            }
        }
        for pid, slug in (("P1_QWEN3_8B_FROM_32B", "qwen3_8b_base_from32b"), ("P3_LLAMA31_8B", "llama31_8b_base"))
    }
    assert compute_batch04_gate_g4_method_verdict(bad_g4_1601, require_formal_1600=True)["gate_g4_method_go"] is False
    bad_g4_pct_mismatch = json.loads(json.dumps(bad_g4_1601))
    for pid, slug in (("P1_QWEN3_8B_FROM_32B", "qwen3_8b_base_from32b"), ("P3_LLAMA31_8B", "llama31_8b_base")):
        for sd in (31001, 31002):
            d_hcd = bad_g4_pct_mismatch[pid]["heldout1600_plain_by_run"][f"s3_{slug}_armHCD_r8_lr2e-05_s{sd}"]
            d_hcd["self_terminated_hits"] = 800
            d_hcd["self_terminated_pct"] = 10.0  # contradicts 800 / 1600 = 50.0%!
    assert compute_batch04_gate_g4_method_verdict(bad_g4_pct_mismatch, require_formal_1600=True)["gate_g4_method_go"] is False

    # Direct `run_demo4_3class_eos_and_crisp8b_cpd` test with numeric integer `answer: 0` (`Astra R4 P2-02` & `Opus R5 §二.4`)
    from neo_modern.colab_demos_and_dual_vllm import run_demo4_3class_eos_and_crisp8b_cpd

    d4_probe = tmp_path / "d4_zero_ans.jsonl"
    d4_probe.write_text(
        "\n".join(
            [
                json.dumps({"id": "z0", "prompt": "q", "response": "a a", "answer": 0, "difficulty": "hard"}),
                json.dumps({"id": "z1", "prompt": "q", "response": "a a", "difficulty": "easy"}),  # no trusted gold -> unscored!
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    d4_res = run_demo4_3class_eos_and_crisp8b_cpd(
        base_or_orig_model_path=m_dir,
        partner_or_crisp_model_path=m_dir,
        probe_jsonl=d4_probe,
        run_2x2_cpd=True,
        max_probe_items=2,
        max_new_tokens=4,
    )
    assert d4_res["by_difficulty_tier"]["tier3_hard"]["orig_00"]["n_scored_gold"] == 1
    assert d4_res["by_difficulty_tier"]["tier1_easy"]["orig_00"]["n_scored_gold"] == 0

    # 6. Round-6 exhaustive regression (`Astra R6 P0-01, P1-01, P1-02, P1-03` & `Opus R6 §二`):
    from neo_modern.colab_demos_and_dual_vllm import (
        _verify_base_model_dir_matches_aid_scale,
        verify_lora_adapter_bijection_against_base,
    )
    from neo_modern.hcd import verify_bundle_adapter_meta_for_merge

    # (a) Real tiny-Llama bundle passes `verify_lora_adapter_bijection_against_base(out_h, m_dir)` AND `verify_bundle_adapter_meta_for_merge`!
    verify_lora_adapter_bijection_against_base(out_h, m_dir)
    assert verify_bundle_adapter_meta_for_merge(
        out_h,
        expected_run_id="r5_hcd",
        expected_student_model=str(m_dir),
        expected_lora_rank=4,
        expected_base_student_weights_sha256=stu_w_sha,
        expected_spec_hash="fedcba9876543210",
        expected_parameterization="lora",
        expected_scaling_rule="alpha_2r",
        expected_ref_rank=64,
        expected_ref_scaling=2.0,
    )

    # Extra `unexpected_keys` (`model.layers.99...` ignored by PEFT) MUST fail bijection (`Astra R6 P0-01`)!
    from safetensors.torch import load_file

    b_extra99 = tmp_path / "lora_extra99"
    b_extra99.mkdir()
    sd_real = load_file(str(out_h / "adapter_weights.safetensors"))
    any_a = next(v for k, v in sd_real.items() if "lora_A" in k)
    any_b = next(v for k, v in sd_real.items() if "lora_B" in k)
    save_file(
        {
            **{k: v.clone() for k, v in sd_real.items()},
            "model.layers.99.self_attn.q_proj.lora_A.weight": any_a.clone(),
            "model.layers.99.self_attn.q_proj.lora_B.weight": any_b.clone(),
        },
        str(b_extra99 / "adapter_weights.safetensors"),
    )
    (b_extra99 / "adapter_meta.json").write_text((out_h / "adapter_meta.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="LoRA module bijection failure"):
        verify_lora_adapter_bijection_against_base(b_extra99, m_dir)

    # Missing `weights_file` key (`Opus R6 §二.2`) and `hidden_size=512` synthetic 4B base (`Astra R6 P0-01`) MUST fail!
    b_missing_wf = tmp_path / "lora_missing_wf"
    b_missing_wf.mkdir()
    save_file({"model.layers.0.self_attn.q_proj.lora_A.weight": w_t}, str(b_missing_wf / "adapter_weights.safetensors"))
    (b_missing_wf / "adapter_meta.json").write_text(json.dumps({"run_id": aid_4b, "student_model": "Qwen/Qwen3-4B-Base"}), encoding="utf-8")
    with pytest.raises(ValueError, match="adapter_meta.weights_file"):
        compute_pure_weight_tensors_sha256(b_missing_wf)

    fake_512_base = tmp_path / "anon_base"
    fake_512_base.mkdir()
    (fake_512_base / "config.json").write_text(json.dumps({"hidden_size": 512, "num_hidden_layers": 2}), encoding="utf-8")
    assert not _verify_base_model_dir_matches_aid_scale(fake_512_base, aid_4b)
    assert not _verify_base_model_dir_matches_aid_scale(tmp_path / "empty_no_cfg_base", aid_4b, require_formal_qwen3_config=True)

    # (b) Exact batch-loop bounds `J <= D <= J*L` and `N + D - J <= T <= min(B*D, N*L)` (`Astra R6 P1-01`)!
    prov_b16 = {**prov_cpd, "batch_size": 16}
    cell_b16 = {**json.loads(json.dumps(base_cell)), "cell_provenance": prov_b16}
    assert _validate_and_recompute_cpd_cell(
        cell_b16, expected_prov=prov_b16, expected_n_items=1600, require_reverse_swap=True, min_evaluable_stopping_loss_pp=1.0
    ) is not None
    for mut_r6 in (
        # 1600 items, batch=16 (J=100), D=200 => min T is 1600 + 200 - 100 = 1700 > 1600!
        lambda c: (
            c["invariants"]["orig_00"].__setitem__("decode_steps", 200),
            c["invariants"]["orig_00"].__setitem__("total_generated_tokens", 1600),
            c["invariants"]["orig_00"].__setitem__("inline_self_swap_checked_tokens", 1600),
            c["orig_00"].__setitem__("total_generated_tokens", 1600),
        ),
        # 1600 items, batch=16, D=200 => max T is 16 * 200 = 3200 < 12800!
        lambda c: (
            c["invariants"]["orig_00"].__setitem__("decode_steps", 200),
            c["invariants"]["orig_00"].__setitem__("total_generated_tokens", 12800),
            c["invariants"]["orig_00"].__setitem__("inline_self_swap_checked_tokens", 12800),
            c["orig_00"].__setitem__("total_generated_tokens", 12800),
        ),
        # Missing arm-side `total_generated_tokens` MUST fail!
        lambda c: c["orig_00"].pop("total_generated_tokens", None),
        # Standalone parity float `token_sequence_mismatches=0.49` MUST fail!
        lambda c: c["self_swap_exact_parity"]["orig"].__setitem__("token_sequence_mismatches", 0.49),
    ):
        c_r6 = json.loads(json.dumps(cell_b16))
        mut_r6(c_r6)
        assert _validate_and_recompute_cpd_cell(
            c_r6, expected_prov=prov_b16, expected_n_items=1600, require_reverse_swap=True, min_evaluable_stopping_loss_pp=1.0
        ) is None

    # (c) Pre-merge `adapter_meta.json` tampering (`ref_scaling=3.0`, swapped `student_model`, tampered base weights) (`Astra R6 P1-02`)!
    am_orig = (out_h / "adapter_meta.json").read_text(encoding="utf-8")
    for mut_am in (
        lambda d: d.__setitem__("ref_scaling", 3.0),
        lambda d: d.__setitem__("scaling_rule", "fixed_alpha"),
        lambda d: d.__setitem__("student_model", str(tmp_path / "other_stu")),
    ):
        try:
            d_am = json.loads(am_orig)
            mut_am(d_am)
            (out_h / "adapter_meta.json").write_text(json.dumps(d_am), encoding="utf-8")
            assert not verify_bundle_adapter_meta_for_merge(
                out_h, expected_run_id="r5_hcd", expected_student_model=str(m_dir), expected_lora_rank=4,
                expected_base_student_weights_sha256=stu_w_sha, expected_spec_hash="fedcba9876543210",
            )
            assert not verify_hcd_arm_config_file(out_h / "hcd_arm_config.json", **chk_kw)  # type: ignore[arg-type]
        finally:
            (out_h / "adapter_meta.json").write_text(am_orig, encoding="utf-8")
    # Different base weights SHA MUST also fail pre-merge check!
    assert not verify_bundle_adapter_meta_for_merge(
        out_h, expected_run_id="r5_hcd", expected_student_model=str(m_dir), expected_lora_rank=4,
        expected_base_student_weights_sha256="f" * 64, expected_spec_hash="fedcba9876543210",
    )

    # (d) Full `prov == tm_doc` & top-level `TRAIN_DONE.json` parity (`Astra R6 P1-03`)!
    for mut_both_or_td in (
        lambda td, tm: (td["provenance"].pop("probe_sha256", None), tm.pop("probe_sha256", None)),
        lambda td, tm: (td["provenance"].pop("probe_trace_sha256", None), tm.pop("probe_trace_sha256", None)),
        lambda td, tm: (td["provenance"].pop("teacher_eos_token_id", None), tm.pop("teacher_eos_token_id", None)),
        lambda td, tm: (td["provenance"].pop("remap_teacher_eos", None), tm.pop("remap_teacher_eos", None)),
        lambda td, tm: td.__setitem__("effective_supervised_tokens", int(td["effective_supervised_tokens"]) + 5),
        lambda td, tm: td.__setitem__("target_steps", 1.7),
    ):
        try:
            td_d = json.loads(td_orig)
            tm_d = json.loads(tm_orig)
            mut_both_or_td(td_d, tm_d)
            (out_h / "TRAIN_DONE.json").write_text(json.dumps(td_d), encoding="utf-8")
            (out_h / "train_manifest.json").write_text(json.dumps(tm_d), encoding="utf-8")
            assert not verify_hcd_arm_config_file(out_h / "hcd_arm_config.json", **chk_kw)  # type: ignore[arg-type]
        finally:
            (out_h / "TRAIN_DONE.json").write_text(td_orig, encoding="utf-8")
            (out_h / "train_manifest.json").write_text(tm_orig, encoding="utf-8")



def test_r7_all_31_batch04_specs_train_worker_flow_and_r7_counterexamples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Round-7 exhaustive regression closing `Opus R7 P0-A, P0-B, §三` and `Astra R7 P0-01..03, P1-01..03, §四`:
      1. Builds ALL 31/31 Batch-04 `ExperimentSpec`s across all 4 pillars (including the 4 `armKchat_r64_gamma05`
         specs with `ref_rank=8`), exports real LoRA bundles via locked `save_trainable_bundle` + `TRAIN_DONE.json`,
         and asserts 31/31 pass `verify_bundle_adapter_meta_for_merge` with `sp.ref_rank` / `sp.ref_scaling`.
      2. Exercises actual `run_batch04_pillar_lane` through `_train_worker` (both fresh training AND cached resume!)
         via mocked subprocesses so `orig_w_sha` closure scoping is verified end-to-end with zero `NameError`.
      3. Verifies `"q_proj "` whitespace `target_modules` rejection (`P0-03`), `init_lora_weights: null -> "pissa"`
         & missing `TRAIN_DONE.json` rejection (`P1-01`), G1 `compute_authenticated_cpd_adapter_config_sha256`
         `ref_scaling=3` rejection (`P1-02`), GSM8K tail-batch bound `1319` items `D=200 => T_max=3191` (`P1-03`),
         and strict Python type parity (`True != 1`, `345678 != 345678.0`, `(2048.9, 28.9)` float config rejected).
    """
    from dataclasses import asdict
    import hashlib

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    import neo_modern.batch04_8xh200_lane_runner as b04
    from neo_modern.colab_demos_and_dual_vllm import (
        _validate_and_recompute_cpd_cell,
        _verify_base_model_dir_matches_aid_scale,
        compute_authenticated_cpd_adapter_config_sha256,
        verify_lora_adapter_bijection_against_base,
    )
    from neo_modern.eval_harness import compute_model_dir_weights_sha256
    from neo_modern.hcd import (
        HCD_DRIVER_VERSION,
        _train_kd_config_from_argv,
        compute_tokenizer_files_sha256,
        ensure_transformers_pretrained_config_dtype_property,
        verify_bundle_adapter_meta_for_merge,
        verify_hcd_arm_config_file,
    )
    from neo_modern.step3_scale_crossfamily_fleet import PILLARS_BY_ID
    import neo_modern.train_kd as tkd

    ensure_transformers_pretrained_config_dtype_property()

    models_root = tmp_path / "models"
    corp_dir = tmp_path / "corpora"
    models_root.mkdir()
    corp_dir.mkdir()

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "q": 3, "a": 4, "<unk>": 5}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    base_tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<unk>")

    aliases = set()
    for pil in PILLARS_BY_ID.values():
        aliases.add(pil.student_local_alias)
        aliases.add(pil.teacher_local_alias)
    for idx_a, alias in enumerate(sorted(aliases)):
        mdir = models_root / alias
        mdir.mkdir(parents=True, exist_ok=True)
        base_tok.save_pretrained(str(mdir))
        torch.manual_seed(100 + idx_a)
        m = LlamaForCausalLM(
            LlamaConfig(vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, bos_token_id=1, eos_token_id=2, pad_token_id=0)
        )
        m.save_pretrained(str(mdir))

    # 1. All 31/31 Batch-04 specs (including the 4 `r64_gamma05` specs with `ref_rank=8`) MUST pass!
    all_31_specs = b04.build_batch04_extended_step3_specs(local_models_root=models_root, include_method_extension=True)
    assert len(all_31_specs) == 31
    total_checked = 0
    r64_checked = 0
    for pid, pil in PILLARS_BY_ID.items():
        specs = [sp for sp in all_31_specs if sp.batch_group == pid]
        stu_p = models_root / pil.student_local_alias
        stu_sha = compute_model_dir_weights_sha256(stu_p)
        for sp in specs:
            total_checked += 1
            if "r64_gamma05" in sp.run_id:
                assert int(sp.ref_rank) == 8
                r64_checked += 1
            bdir = tmp_path / "specs_31" / sp.run_id
            bdir.mkdir(parents=True, exist_ok=True)
            cmd_cli = b04._build_batch04_train_cli_for_spec(
                sp, pillar=pil, dataset_jsonl=corp_dir / "ds.jsonl", probe_jsonl=corp_dir / "pr.jsonl", run_out_dir=bdir
            )
            argv_tkd = cmd_cli[cmd_cli.index("--") + 1 :] if "--" in cmd_cli else cmd_cli[cmd_cli.index("neo_modern.train_kd") + 1 :]
            cfg = _train_kd_config_from_argv(tkd, argv_tkd)
            base_m = LlamaForCausalLM.from_pretrained(str(stu_p))
            sc_sp = tkd.resolve_scaling_spec(
                cfg.parameterization, cfg.scaling_rule, lora_rank=cfg.lora_rank,
                ref_rank=cfg.ref_rank, ref_scaling=cfg.ref_scaling,
                init_lora_weights=cfg.init_lora_weights, target_modules=cfg.target_modules,
            )
            peft_m = tkd.apply_parameterization(base_m, cfg.parameterization, sc_sp)
            w_p = tkd.save_trainable_bundle(peft_m, bdir, cfg)
            fw_sha = compute_model_dir_weights_sha256(w_p)
            (bdir / "TRAIN_DONE.json").write_text(
                json.dumps(
                    {
                        "run_id": sp.run_id,
                        "status": "train_completed",
                        "weights_sha256": fw_sha,
                        "provenance": {"run_id": sp.run_id, "weights_sha256": fw_sha, "config": asdict(cfg)},
                    }
                ),
                encoding="utf-8",
            )
            assert verify_bundle_adapter_meta_for_merge(
                bdir,
                expected_run_id=sp.run_id,
                expected_student_model=str(stu_p),
                expected_lora_rank=int(sp.lora_rank or 8),
                expected_base_student_weights_sha256=stu_sha,
                expected_spec_hash=sp.spec_hash,
                expected_parameterization=str(sp.parameterization or "lora"),
                expected_scaling_rule=str(sp.scaling_rule or "alpha_2r"),
                expected_ref_rank=int(sp.ref_rank),
                expected_ref_scaling=float(sp.ref_scaling),
                expected_init_lora_weights=sp.init_lora_weights,
                expected_target_modules=sp.target_modules,
                require_train_done=True,
            ), f"Failed 31-spec pre-merge verification on {sp.run_id}!"
    assert total_checked == 31 and r64_checked == 4

    # 2. Exercise `run_batch04_pillar_lane` through `_train_worker` (fresh + cached resume) to prove `orig_w_sha` has zero NameError!
    pil_p3 = PILLARS_BY_ID["P3_LLAMA31_8B"]
    for fn in {f"{sp.dataset_tag}.jsonl" for sp in all_31_specs if sp.batch_group == "P3_LLAMA31_8B"} | {
        f"{pil_p3.probe_tag}.jsonl"
    }:
        (corp_dir / fn).write_text(json.dumps({"id": "0", "prompt": "q", "response": "a"}) + "\n", encoding="utf-8")
    hq = corp_dir / "math_heldout_1600_questions.jsonl"
    ha = corp_dir / "math_heldout_1600_answers.jsonl"
    hq.write_text("\n".join(json.dumps({"id": f"m_{i}", "question": f"Q{i}"}) for i in range(1600)) + "\n", encoding="utf-8")
    ha.write_text("\n".join(json.dumps({"id": f"m_{i}", "answer": str(i)}) for i in range(1600)) + "\n", encoding="utf-8")
    bfcl_f = corp_dir / "bfcl_simple.jsonl"
    bfcl_f.write_text(
        json.dumps(
            {
                "id": "simple_0",
                "question": "Add 1 and 2",
                "function": [{"name": "add", "description": "add", "parameters": {"type": "dict", "properties": {"a": {"type": "integer"}}}}],
                "ground_truth": [{"add": {"a": [1]}}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(b04, "_probe_offline_slot_gpu_uuid", lambda w_dir, slot: f"GPU-FAKE-UUID-000{slot.slot_index}")
    monkeypatch.setattr(b04, "bind_and_verify_prestaged_hf_cache", lambda *a, **kw: None)
    monkeypatch.setattr(
        b04,
        "check_prestaged_pillar_models_and_corpora",
        lambda pil, m_root, c_dir, **kw: (
            True,
            [],
            {pil.student_local_alias: {2}, pil.teacher_local_alias: {2}},
            {
                pil.student_local_alias: compute_model_dir_weights_sha256(m_root / pil.student_local_alias),
                pil.teacher_local_alias: compute_model_dir_weights_sha256(m_root / pil.teacher_local_alias),
            },
            {fp.name: hashlib.sha256(fp.read_bytes()).hexdigest() for fp in c_dir.glob("*.jsonl")},
        ),
    )
    monkeypatch.setattr(b04, "merge_saved_bundle_to_export_dir", lambda bdir, dst, wise_ft_lambdas="1.0", bf16=True: [(1.0, str(models_root / pil_p3.student_local_alias))])

    train_subproc_calls = {"n": 0}

    def _fake_subproc(cmd, *, env, cwd=None, log_path=None):
        s_cmd = " ".join(str(x) for x in cmd)
        if "train_kd" in s_cmd or "neo_modern.hcd" in s_cmd:
            train_subproc_calls["n"] += 1
            is_h = "neo_modern.hcd" in s_cmd
            argv_t = list(cmd[cmd.index("--") + 1 :]) if is_h else list(cmd[cmd.index("neo_modern.train_kd") + 1 :])
            cfg_t = _train_kd_config_from_argv(tkd, argv_t)
            r_out = Path(cfg_t.output_dir)
            r_out.mkdir(parents=True, exist_ok=True)
            bm = LlamaForCausalLM.from_pretrained(str(cfg_t.student_model))
            sc_t = tkd.resolve_scaling_spec(
                cfg_t.parameterization, cfg_t.scaling_rule, lora_rank=cfg_t.lora_rank,
                ref_rank=cfg_t.ref_rank, ref_scaling=cfg_t.ref_scaling,
                init_lora_weights=cfg_t.init_lora_weights, target_modules=cfg_t.target_modules,
            )
            pm = tkd.apply_parameterization(bm, cfg_t.parameterization, sc_t)
            wp = tkd.save_trainable_bundle(pm, r_out, cfg_t)
            fsha = compute_model_dir_weights_sha256(wp)
            ds_sha_t = hashlib.sha256(Path(cfg_t.dataset_jsonl).read_bytes()).hexdigest()
            pr_sha_t = hashlib.sha256(Path(cfg_t.probe_jsonl).read_bytes()).hexdigest()
            pt_p = r_out / "probe_trace.jsonl"
            pt_p.write_text(json.dumps({"run_id": cfg_t.run_id, "step": 0}) + "\n", encoding="utf-8")
            pt_sha = hashlib.sha256(pt_p.read_bytes()).hexdigest()
            am_d = json.loads((r_out / "adapter_meta.json").read_text(encoding="utf-8"))
            am_d["probe_sha256"] = pr_sha_t
            am_d["probe_trace_sha256"] = pt_sha
            (r_out / "adapter_meta.json").write_text(json.dumps(am_d), encoding="utf-8")
            prov_t = {
                "run_id": cfg_t.run_id,
                "spec_hash": cfg_t.spec_hash,
                "weights_sha256": fsha,
                "dataset_sha256": ds_sha_t,
                "probe_sha256": pr_sha_t,
                "probe_trace_sha256": pt_sha,
                "training_hash": "th_123",
                "world_size": 1,
                "target_steps": int(cfg_t.max_steps),
                "completed_steps": int(cfg_t.max_steps),
                "samples_consumed": 16,
                "effective_supervised_tokens": 64,
                "student_eos_token_id": 2,
                "teacher_eos_token_id": 2,
                "remap_teacher_eos": True,
                "config": asdict(cfg_t),
            }
            (r_out / "train_manifest.json").write_text(json.dumps(prov_t), encoding="utf-8")
            (r_out / "TRAIN_DONE.json").write_text(
                json.dumps(
                    {
                        "run_id": cfg_t.run_id,
                        "status": "train_completed",
                        "target_steps": int(cfg_t.max_steps),
                        "completed_steps": int(cfg_t.max_steps),
                        "steps": int(cfg_t.max_steps),
                        "effective_supervised_tokens": 64,
                        "weights_sha256": fsha,
                        "training_hash": "th_123",
                        "dataset_sha256": ds_sha_t,
                        "probe_sha256": pr_sha_t,
                        "probe_trace_sha256": pt_sha,
                        "provenance": prov_t,
                    }
                ),
                encoding="utf-8",
            )
            if is_h:
                (r_out / "hcd_arm_config.json").write_text(
                    json.dumps(
                        {
                            "hcd_driver_version": HCD_DRIVER_VERSION,
                            "run_id": cfg_t.run_id,
                            "spec_hash": cfg_t.spec_hash,
                            "weights_sha256": fsha,
                            "arm_mode": "hcd",
                            "content_objective": "skl",
                            "stop_mode": "keep",
                            "mu_stop": 1.0,
                            "kl_orig_coef": 0.5,
                            "kd_ratio": float(cfg_t.kd_ratio),
                            "teacher_chat_prefix_align": bool(cfg_t.teacher_chat_prefix_align),
                            "union_stop_ids": [2],
                            "student_model": str(cfg_t.student_model),
                            "teacher_model": str(cfg_t.teacher_model),
                            "student_weights_sha256": compute_model_dir_weights_sha256(Path(cfg_t.student_model)),
                            "teacher_weights_sha256": compute_model_dir_weights_sha256(Path(cfg_t.teacher_model)),
                            "student_tokenizer_sha256": compute_tokenizer_files_sha256(Path(cfg_t.student_model)),
                            "teacher_tokenizer_sha256": compute_tokenizer_files_sha256(Path(cfg_t.teacher_model)),
                            "per_device_batch_size": int(cfg_t.per_device_batch_size),
                            "grad_accum_steps": int(cfg_t.grad_accum_steps),
                            "world_size": 1,
                            "effective_batch_size": int(cfg_t.per_device_batch_size) * int(cfg_t.grad_accum_steps),
                            "max_steps": int(cfg_t.max_steps),
                            "samples_consumed": 16,
                            "lora_rank": int(cfg_t.lora_rank),
                            "learning_rate": float(cfg_t.learning_rate),
                            "seed": int(cfg_t.seed),
                            "eos_kd_mode": str(cfg_t.eos_kd_mode),
                        }
                    ),
                    encoding="utf-8",
                )
            return
        raise RuntimeError("STOP_AFTER_TRAIN_WORKER_SUCCEEDED")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(b04, "_run_local_offline_subprocess", _fake_subproc)
    lane_w = tmp_path / "lane_flow"
    lane_out = tmp_path / "lane_out"
    slots_2 = [b04.LogicalGpuSlot(0, 2, "0", False, "0,1"), b04.LogicalGpuSlot(1, 2, "1", False, "0,1")]
    with pytest.raises(RuntimeError, match="STOP_AFTER_TRAIN_WORKER_SUCCEEDED"):
        b04.run_batch04_pillar_lane(
            pillar=pil_p3, work_dir=lane_w, prestage_assets_dir=tmp_path, output_root=lane_out,
            slots=slots_2, is_smoke=True, verify_offline_datasets_preflight=False,
        )
    assert train_subproc_calls["n"] == 2
    with pytest.raises(RuntimeError, match="STOP_AFTER_TRAIN_WORKER_SUCCEEDED"):
        b04.run_batch04_pillar_lane(
            pillar=pil_p3, work_dir=lane_w, prestage_assets_dir=tmp_path, output_root=lane_out,
            slots=slots_2, is_smoke=True, verify_offline_datasets_preflight=False,
        )
    assert train_subproc_calls["n"] == 2

    # 3. `Astra R7` counterexamples: `"q_proj "` whitespace, `init_lora_weights="pissa"`, missing `TRAIN_DONE`, G1 `ref_scaling=3`, GSM8K tail `3191`, strict JSON types!
    hcd_run_d = next(p for p in lane_w.rglob("*armHCD*") if p.is_dir())
    stu_p3 = models_root / pil_p3.student_local_alias
    verify_lora_adapter_bijection_against_base(hcd_run_d, stu_p3)

    am_txt_orig = (hcd_run_d / "adapter_meta.json").read_text(encoding="utf-8")
    try:
        d_ws = json.loads(am_txt_orig)
        d_ws["target_modules"] = ["q_proj ", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        (hcd_run_d / "adapter_meta.json").write_text(json.dumps(d_ws), encoding="utf-8")
        with pytest.raises(ValueError, match="Non-canonical or whitespace-padded target_module"):
            verify_lora_adapter_bijection_against_base(hcd_run_d, stu_p3)
    finally:
        (hcd_run_d / "adapter_meta.json").write_text(am_txt_orig, encoding="utf-8")

    stu_p3_sha = compute_model_dir_weights_sha256(stu_p3)
    am_hcd = json.loads(am_txt_orig)
    assert verify_bundle_adapter_meta_for_merge(
        hcd_run_d, expected_run_id=am_hcd["run_id"], expected_student_model=str(stu_p3),
        expected_lora_rank=int(am_hcd["lora_rank"]), expected_base_student_weights_sha256=stu_p3_sha,
    )
    try:
        d_pissa = json.loads(am_txt_orig)
        d_pissa["init_lora_weights"] = "pissa"
        (hcd_run_d / "adapter_meta.json").write_text(json.dumps(d_pissa), encoding="utf-8")
        assert not verify_bundle_adapter_meta_for_merge(
            hcd_run_d, expected_run_id=am_hcd["run_id"], expected_student_model=str(stu_p3),
            expected_lora_rank=int(am_hcd["lora_rank"]), expected_base_student_weights_sha256=stu_p3_sha,
        )
    finally:
        (hcd_run_d / "adapter_meta.json").write_text(am_txt_orig, encoding="utf-8")

    td_txt_orig = (hcd_run_d / "TRAIN_DONE.json").read_text(encoding="utf-8")
    try:
        (hcd_run_d / "TRAIN_DONE.json").unlink()
        assert not verify_bundle_adapter_meta_for_merge(
            hcd_run_d, expected_run_id=am_hcd["run_id"], expected_student_model=str(stu_p3),
            expected_lora_rank=int(am_hcd["lora_rank"]), expected_base_student_weights_sha256=stu_p3_sha,
        )
    finally:
        (hcd_run_d / "TRAIN_DONE.json").write_text(td_txt_orig, encoding="utf-8")

    sha_cfg_ok = compute_authenticated_cpd_adapter_config_sha256(hcd_run_d, am_hcd["run_id"])
    assert len(sha_cfg_ok) == 64
    try:
        d_rs3 = json.loads(am_txt_orig)
        d_rs3["ref_scaling"] = 3.0
        (hcd_run_d / "adapter_meta.json").write_text(json.dumps(d_rs3), encoding="utf-8")
        with pytest.raises(ValueError):
            compute_authenticated_cpd_adapter_config_sha256(hcd_run_d, am_hcd["run_id"])
    finally:
        (hcd_run_d / "adapter_meta.json").write_text(am_txt_orig, encoding="utf-8")

    prov_gsm = {"adapter_id": "a1", "dataset_key": "gsm8k", "batch_size": 16, "max_new_tokens": 2048}

    def _mk_gsm_cell(tot_t: int) -> dict:
        return {
            "cell_provenance": prov_gsm,
            "n_items": 1319,
            "self_swap_exact_parity": {
                "orig": {"word_for_word_exact_match": True, "token_sequence_mismatches": 0, "num_checked_prompts": 8},
                "distilled": {"word_for_word_exact_match": True, "token_sequence_mismatches": 0, "num_checked_prompts": 8},
            },
            "orig_00": {"natural_stop_count": 1000, "first_answer_count": 900, "self_terminated_count": 850, "total_generated_tokens": tot_t},
            "cpd_distilled_content_orig_hazard_10": {"natural_stop_count": 990, "first_answer_count": 910, "self_terminated_count": 840, "total_generated_tokens": tot_t},
            "reverse_orig_content_distilled_hazard_01": {"natural_stop_count": 950, "first_answer_count": 890, "self_terminated_count": 800, "total_generated_tokens": tot_t},
            "distilled_11": {"natural_stop_count": 900, "first_answer_count": 920, "self_terminated_count": 780, "total_generated_tokens": tot_t},
            "invariants": {
                k: {
                    "cpd_max_kl_content": 0.0,
                    "cpd_max_prob_norm_error": 0.0,
                    "cpd_max_hazard_adoption_error": 0.0,
                    "decode_steps": 200,
                    "total_generated_tokens": tot_t,
                    **(
                        {
                            "inline_self_swap_checked_prompts": 1319,
                            "inline_self_swap_checked_tokens": tot_t,
                            "inline_self_swap_mismatches": 0,
                        }
                        if k in ("orig_00", "dist_11")
                        else {}
                    ),
                }
                for k in ("orig_00", "dist_11", "c1_h0", "c0_h1")
            },
        }

    assert _validate_and_recompute_cpd_cell(
        _mk_gsm_cell(3191), expected_prov=prov_gsm, expected_n_items=1319, require_reverse_swap=True, min_evaluable_stopping_loss_pp=1.0
    ) is not None
    assert _validate_and_recompute_cpd_cell(
        _mk_gsm_cell(3200), expected_prov=prov_gsm, expected_n_items=1319, require_reverse_swap=True, min_evaluable_stopping_loss_pp=1.0
    ) is None

    tm_orig_hcd = (hcd_run_d / "train_manifest.json").read_text(encoding="utf-8")
    fw_hcd = compute_model_dir_weights_sha256(hcd_run_d / "adapter_weights.safetensors")
    kw_hcd_chk = dict(
        expected_run_id=am_hcd["run_id"], expected_spec_hash=am_hcd["spec_hash"], expected_weights_sha256=fw_hcd,
        expected_arm_mode="hcd", expected_content_objective="skl", expected_stop_mode="keep",
        expected_mu_stop=1.0, expected_kl_orig_coef=0.5, expected_kd_ratio=0.5, expected_prefix_align=True,
    )
    assert verify_hcd_arm_config_file(hcd_run_d / "hcd_arm_config.json", **kw_hcd_chk)  # type: ignore[arg-type]
    for mut_tm_type in (
        lambda d: d.__setitem__("remap_teacher_eos", 1),
        lambda d: d.__setitem__("effective_supervised_tokens", 64.0),
    ):
        try:
            d_tm = json.loads(tm_orig_hcd)
            mut_tm_type(d_tm)
            (hcd_run_d / "train_manifest.json").write_text(json.dumps(d_tm), encoding="utf-8")
            assert not verify_hcd_arm_config_file(hcd_run_d / "hcd_arm_config.json", **kw_hcd_chk)  # type: ignore[arg-type]
        finally:
            (hcd_run_d / "train_manifest.json").write_text(tm_orig_hcd, encoding="utf-8")

    float_cfg_base = tmp_path / "float_cfg_base"
    float_cfg_base.mkdir()
    (float_cfg_base / "config.json").write_text(json.dumps({"hidden_size": 2048.9, "num_hidden_layers": 28.9}), encoding="utf-8")
    assert not _verify_base_model_dir_matches_aid_scale(
        float_cfg_base, "p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s31001", require_formal_qwen3_config=True
    )

    # 4. `Astra R8 P0-01 & §四` + `Opus R8 §四.1`: comma-string `target_modules` in persisted JSON & non-int/str `pcfg` numbers MUST fail!
    try:
        d_csv = json.loads(am_txt_orig)
        d_csv["target_modules"] = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
        (hcd_run_d / "adapter_meta.json").write_text(json.dumps(d_csv), encoding="utf-8")
        with pytest.raises(ValueError, match="Persisted `target_modules` metadata must be `None` or `list"):
            verify_lora_adapter_bijection_against_base(hcd_run_d, stu_p3)
        with pytest.raises(ValueError, match="Persisted `target_modules` metadata must be `None` or `list"):
            compute_authenticated_cpd_adapter_config_sha256(hcd_run_d, am_hcd["run_id"])
        assert not verify_bundle_adapter_meta_for_merge(
            hcd_run_d, expected_run_id=am_hcd["run_id"], expected_student_model=str(stu_p3),
            expected_lora_rank=int(am_hcd["lora_rank"]), expected_base_student_weights_sha256=stu_p3_sha,
        )
        (hcd_run_d / "TRAIN_DONE.json").unlink()
        with pytest.raises(ValueError, match="Persisted `target_modules` metadata must be `None` or `list"):
            compute_authenticated_cpd_adapter_config_sha256(hcd_run_d, am_hcd["run_id"])
    finally:
        (hcd_run_d / "adapter_meta.json").write_text(am_txt_orig, encoding="utf-8")
        (hcd_run_d / "TRAIN_DONE.json").write_text(td_txt_orig, encoding="utf-8")

    for mut_pcfg in (
        lambda cfg_d: cfg_d.__setitem__("ref_rank", 64.9),
        lambda cfg_d: cfg_d.__setitem__("lora_rank", 8.0),
        lambda cfg_d: cfg_d.__setitem__("ref_scaling", "2.0"),
    ):
        try:
            td_mut = json.loads(td_txt_orig)
            mut_pcfg(td_mut["provenance"]["config"])
            (hcd_run_d / "TRAIN_DONE.json").write_text(json.dumps(td_mut), encoding="utf-8")
            with pytest.raises(ValueError, match="contradicts TRAIN_DONE.provenance.config"):
                compute_authenticated_cpd_adapter_config_sha256(hcd_run_d, am_hcd["run_id"])
        finally:
            (hcd_run_d / "TRAIN_DONE.json").write_text(td_txt_orig, encoding="utf-8")


def test_r10_spot_resumable_prepare_step3_assets_and_olmo2_kodcode_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify OLMo-2 `kodcode_4916` contract, Qwen R `align=True` pre-screen, envelope binding, fail-closed upload, and mid-Llama resume."""
    import sys
    import types
    import transformers
    import neo_modern.prepare_step3_assets_spot as p_spot
    from neo_modern.bfcl_agentic_audit import OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256
    from neo_modern.step2_supervision_matrix import FROZEN_TEACHER_DECODING_CONFIG

    def _fake_tokenize(rows: List[Dict[str, Any]], _s_tok: Any, *, teacher_chat_prefix_align: bool = False, **_kw: Any) -> Tuple[List[Dict[str, Any]], Any]:
        kept = []
        is_q14 = getattr(_s_tok, "name", "") == "q14"
        for r in rows:
            if teacher_chat_prefix_align and r.get("_overflow_align_true"):
                continue
            if (not teacher_chat_prefix_align) and r.get("_overflow_align_false"):
                continue
            ids = [1, 99] if (is_q14 and r.get("_q14_token_drift")) else [1, 2]
            kept.append({"id": r["id"], "sample_id": r["id"], "input_ids": ids, "labels": [-100, ids[-1]]})
        return kept, None

    monkeypatch.setattr(p_spot, "tokenize_and_validate_sft_examples", _fake_tokenize)

    r_rows = [
        {"id": "kodcode_4916" if i == 2 else f"row_{i}", "prompt": f"Prompt {i}?", "response": f"Ans {i}", "_overflow_align_true": (i == 2)}
        for i in range(6)
    ]
    t_rows = [{"id": "kodcode_4916" if i == 2 else f"row_{i}", "prompt": f"Prompt {i}?", "response": f"Teacher {i}"} for i in range(6)]
    p_rows = [{"id": f"pr_{i}", "prompt": f"Probe {i}?", "response": f"P {i}"} for i in range(4)]

    rep = p_spot.verify_olmo2_7b_paired_corpora_arm_contract(
        r_rows, t_rows, p_rows, student_tokenizer=object(), teacher_tokenizer=object(), required_count=6, expected_probe_count=4
    )
    assert rep["source_r_align_false_kept"] == 6
    assert rep["source_r_align_true_kept"] == 5
    assert rep["source_r_align_true_whitelisted_overflow_ids"] == ["kodcode_4916"]

    bad_r = [dict(x) for x in r_rows]
    bad_r[2]["_overflow_align_true"] = False
    bad_r[3]["_overflow_align_true"] = True
    with pytest.raises(RuntimeError, match="unexpected dropped row IDs at align=True"):
        p_spot.verify_olmo2_7b_paired_corpora_arm_contract(
            bad_r, t_rows, p_rows, student_tokenizer=object(), teacher_tokenizer=object(), required_count=6, expected_probe_count=4
        )

    bad_r_false = [dict(x) for x in r_rows]
    bad_r_false[2]["_overflow_align_false"] = True
    with pytest.raises(RuntimeError, match="failed OLMo-2-1124-7B Arm-R tokenization"):
        p_spot.verify_olmo2_7b_paired_corpora_arm_contract(
            bad_r_false, t_rows, p_rows, student_tokenizer=object(), teacher_tokenizer=object(), required_count=6, expected_probe_count=4
        )

    bad_t = [dict(x) for x in t_rows]
    bad_t[2]["_overflow_align_true"] = True
    with pytest.raises(RuntimeError, match="olmo2_step2_teacher_t failed OLMo-2-1124-7B joint tokenization"):
        p_spot.verify_olmo2_7b_paired_corpora_arm_contract(
            r_rows, bad_t, p_rows, student_tokenizer=object(), teacher_tokenizer=object(), required_count=6, expected_probe_count=4
        )

    # Unicode line-separator safe JSONL serialization (`Opus R10 P2-5`)
    u_txt = p_spot.serialize_jsonl_rows_splitlines_safe(
        [{"id": "u1", "response": "lineA\u2028lineB\u2029lineC\u0085lineD\rend"}], expected_count=1
    )
    assert len([ln for ln in u_txt.splitlines() if ln.strip()]) == 1

    # Stage-0 chunk cryptographic envelope + per-record teacher binding (`Astra R10 P1-01`)
    dec = dict(FROZEN_TEACHER_DECODING_CONFIG)
    w_sha = "a" * 64
    prompts = [{"id": "q1", "prompt": "What is 2+2?"}, {"id": "q2", "prompt": "What is 3+3?"}]
    recs_in = [
        {"id": "q1", "prompt": "What is 2+2?", "response": "4", "teacher_finish_reason": "stop", "teacher_stop_reason": None, "teacher_raw_text_sha256": "b" * 64},
        {"id": "q2", "prompt": "What is 3+3?", "response": "6", "teacher_finish_reason": "length", "teacher_stop_reason": None, "teacher_raw_text_sha256": "c" * 64},
    ]
    payload = p_spot.build_stage0_chunk_payload(
        teacher_alias="Qwen__Qwen3-32B-Instruct",
        teacher_weights_sha256=w_sha,
        decoding_config=dec,
        chunk_index=1,
        input_prompts=prompts,
        records=recs_in,
    )
    val_out = p_spot.validate_stage0_chunk_payload(
        payload,
        expected_teacher_alias="Qwen__Qwen3-32B-Instruct",
        expected_teacher_weights_sha256=w_sha,
        expected_decoding_config=dec,
        expected_input_prompts=prompts,
        expected_chunk_index=1,
    )
    assert val_out is not None and len(val_out) == 2

    # Cross-teacher record transplantation (`Astra R10 P1-01` & `Astra R11 P1-03` repackaging counterexample) MUST fail!
    transplanted = dict(
        payload,
        teacher_alias="meta-llama__Llama-3.1-8B-Instruct",
        teacher_weights_sha256="d" * 64,
    )
    assert p_spot.validate_stage0_chunk_payload(
        transplanted,
        expected_teacher_alias="meta-llama__Llama-3.1-8B-Instruct",
        expected_teacher_weights_sha256="d" * 64,
        expected_decoding_config=dec,
        expected_input_prompts=prompts,
        expected_chunk_index=1,
    ) is None
    with pytest.raises(ValueError, match="Refusing to repackage record"):
        p_spot.build_stage0_chunk_payload(
            teacher_alias="meta-llama__Llama-3.1-8B-Instruct",
            teacher_weights_sha256="d" * 64,
            decoding_config=dec,
            chunk_index=1,
            input_prompts=prompts,
            records=payload["records"],
        )

    # Equal-count 8B vs 14B token drift (`Astra R11 P1-02` & `Opus R11 P2-4`) MUST be caught by `filter_qwen3_r_pairs_surviving_align_true`!
    drift_r = [
        {"id": "d0", "prompt": "P0", "response": "A0"},
        {"id": "d1_drift", "prompt": "P1", "response": "A1", "_q14_token_drift": True},
    ]
    drift_t = [{"id": "d0", "prompt": "P0", "response": "T0"}, {"id": "d1_drift", "prompt": "P1", "response": "T1"}]
    kr_d, kt_d, dropped_d = p_spot.filter_qwen3_r_pairs_surviving_align_true(
        drift_r,
        drift_t,
        qwen8b_tokenizer=SimpleNamespace(name="q8"),
        qwen14b_tokenizer=SimpleNamespace(name="q14"),
        qwen32b_tokenizer=SimpleNamespace(name="q32"),
    )
    assert [x["id"] for x in kr_d] == ["d0"] and [x["id"] for x in kt_d] == ["d0"] and dropped_d == ["d1_drift"]

    # Duplicate record ID MUST fail (`Opus R10 P2-6`)
    dup_payload = p_spot.build_stage0_chunk_payload(
        teacher_alias="Qwen__Qwen3-32B-Instruct",
        teacher_weights_sha256=w_sha,
        decoding_config=dec,
        chunk_index=1,
        input_prompts=prompts,
        records=[dict(recs_in[0]), dict(recs_in[0])],
    )
    assert p_spot.validate_stage0_chunk_payload(
        dup_payload,
        expected_teacher_alias="Qwen__Qwen3-32B-Instruct",
        expected_teacher_weights_sha256=w_sha,
        expected_decoding_config=dec,
        expected_input_prompts=prompts,
        expected_chunk_index=1,
    ) is None

    # Reject bool `chunk_index=True`, float `decoding_config`, and cross-chunk ID injection
    assert p_spot.validate_stage0_chunk_payload(
        dict(payload, chunk_index=True),
        expected_teacher_alias="Qwen__Qwen3-32B-Instruct",
        expected_teacher_weights_sha256=w_sha,
        expected_decoding_config=dec,
        expected_input_prompts=prompts,
        expected_chunk_index=1,
    ) is None
    assert p_spot.validate_stage0_chunk_payload(
        dict(payload, decoding_config=dict(dec, max_new_tokens=float(dec["max_new_tokens"]))),
        expected_teacher_alias="Qwen__Qwen3-32B-Instruct",
        expected_teacher_weights_sha256=w_sha,
        expected_decoding_config=dec,
        expected_input_prompts=prompts,
        expected_chunk_index=1,
    ) is None
    p_inj = p_spot.build_stage0_chunk_payload(
        teacher_alias="Qwen__Qwen3-32B-Instruct",
        teacher_weights_sha256=w_sha,
        decoding_config=dec,
        chunk_index=1,
        input_prompts=prompts,
        records=[dict(recs_in[0], id="q999")],
    )
    assert p_spot.validate_stage0_chunk_payload(
        p_inj,
        expected_teacher_alias="Qwen__Qwen3-32B-Instruct",
        expected_teacher_weights_sha256=w_sha,
        expected_decoding_config=dec,
        expected_input_prompts=prompts,
        expected_chunk_index=1,
    ) is None

    # End-to-end `run_spot_resumable_prepare_step3_assets` test covering:
    #   (a) Qwen `R` `align=True` overflow pre-screening + reserve replacement (`Opus R10 P1`)
    #   (b) Fail-closed error when HF chunk commits fail (`Astra R10 P1-02`)
    #   (c) Mid-Llama preemption resume skipping 65GB `Qwen3-32B` re-download (`Astra R10 P1-03`)
    #   (d) 28-file dual-path atomic commit (`Opus R10 P2-6`)
    monkeypatch.setattr(p_spot, "STEP2_REQUIRED_EXAMPLES", 4)
    monkeypatch.setattr(p_spot, "verify_step3_preregistration_binding", lambda: {})
    monkeypatch.setattr(p_spot, "verify_staged_local_model_eos_contracts", lambda *_a, **_kw: {})
    monkeypatch.setattr(p_spot, "verify_step2_pinned_assets_against_heldout_manifest", lambda *_a, **_kw: {})
    monkeypatch.setattr(p_spot, "load_benchmark_suites_from_hf", lambda **_kw: {})
    monkeypatch.setattr(p_spot, "filter_benchmark_contaminated_rows", lambda rows, _b: (list(rows), {}))
    monkeypatch.setattr(p_spot, "stratify_reserve_prompts_by_domain", lambda rows, **_kw: list(rows))
    monkeypatch.setattr(p_spot, "filter_benchmark_contaminated_pairs", lambda r, t, _b: (list(r), list(t), {"dropped": 0}))
    monkeypatch.setattr(
        p_spot,
        "load_bfcl_slice",
        lambda *_a, **_kw: ([], OFFICIAL_GORILLA_BFCL_SIMPLE_SHA256, "official_gorilla_bfcl_simple_jsonl"),
    )
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_kw: object())

    def _fake_enforce_joint(clean_r: Any, clean_t: Any, _s: Any, _t: Any, *, reserve_r: Any, reserve_t: Any, required_count: int, **_kw: Any) -> Any:
        comb_r = (list(clean_r) + list(reserve_r))[:required_count]
        comb_t = (list(clean_t) + list(reserve_t))[:required_count]
        assert len(comb_r) == required_count
        return comb_r, comb_t, {"kept": required_count}

    def _fake_qwen_parity(final_r: Any, final_t: Any, **_kw: Any) -> None:
        # Simulates locked `verify_qwen3_8b_14b_joint_token_parity` failing if ANY selected `R` row has `_overflow_align_true`!
        assert len(final_r) == 4 and len(final_t) == 4
        for rr in final_r:
            if rr.get("_overflow_align_true"):
                raise RuntimeError(f"Qwen3 8B/14B joint count mismatch on R (align=True): {rr['id']} overflowed!")

    monkeypatch.setattr(p_spot, "enforce_exact_joint_valid_pair_count", _fake_enforce_joint)
    monkeypatch.setattr(p_spot, "verify_qwen3_8b_14b_joint_token_parity", _fake_qwen_parity)
    monkeypatch.setattr(
        p_spot,
        "snapshot_lightweight_tokenizer_and_config_alias",
        lambda _b, *, model_repo_id, hf_cache_dir, alias_dir: (
            alias_dir.mkdir(parents=True, exist_ok=True) or (alias_dir / "config.json").write_text("{}") or alias_dir
        ),
    )

    fake_ds_mod = types.ModuleType("datasets")
    fake_ds_mod.load_dataset = lambda *_a, **_kw: [  # type: ignore[attr-defined]
        {"instruction": "Res Q1?", "output": "Res A1", "question": "Res Q1?", "answer": "Res A1"},
        {"instruction": "Res Q2?", "output": "Res A2", "question": "Res Q2?", "answer": "Res A2"},
    ]
    monkeypatch.setitem(sys.modules, "datasets", fake_ds_mod)
    monkeypatch.setattr(p_spot, "_extract_prompt_from_hf_row", lambda row, _s: row["question"])
    monkeypatch.setattr(p_spot, "extract_ground_truth_response_from_hf_row", lambda row, **_kw: row["answer"])

    remote_store: Dict[str, bytes] = {}
    base_4_r = [
        {"id": "kodcode_4916" if i == 1 else f"c_{i}", "prompt": f"Common Q{i}?", "response": f"Common A{i}", "_overflow_align_true": (i == 1)}
        for i in range(4)
    ]
    base_4_t = [{"id": r["id"], "prompt": r["prompt"], "response": f"Olmo T{i}"} for i, r in enumerate(base_4_r)]
    probe_2 = [{"id": f"p_{i}", "prompt": f"Probe {i}?", "response": f"PA {i}"} for i in range(2)]
    monkeypatch.setattr(
        p_spot,
        "verify_olmo2_7b_paired_corpora_arm_contract",
        lambda or_r, ot_r, op_r, **kw: p_spot.verify_olmo2_7b_paired_corpora_arm_contract.__wrapped__(or_r, ot_r, op_r, **kw)  # type: ignore[attr-defined]
        if hasattr(p_spot.verify_olmo2_7b_paired_corpora_arm_contract, "__wrapped__")
        else {"ok": True},
    )

    for rel_hf, loc_fn in p_spot.STEP3_PINNED_STEP2_ASSET_MAP.items():
        if loc_fn in ("base_common_r.jsonl", "olmo2_step2_source_r.jsonl"):
            remote_store[rel_hf] = ("\n".join(json.dumps(x) for x in base_4_r) + "\n").encode("utf-8")
        elif loc_fn == "olmo2_step2_teacher_t.jsonl":
            remote_store[rel_hf] = ("\n".join(json.dumps(x) for x in base_4_t) + "\n").encode("utf-8")
        elif "probe" in loc_fn:
            remote_store[rel_hf] = ("\n".join(json.dumps(x) for x in probe_2) + "\n").encode("utf-8")
        else:
            remote_store[rel_hf] = b"{}\n"
    remote_store[f"{p_spot.H20D_STEP3_CORPORA_HF_DIR}/bfcl_simple.jsonl"] = b'{"id":"simple_0"}\n'

    teacher_downloads: List[str] = []
    fail_commits = {"enabled": False}
    fail_on_llama = {"enabled": False}

    class _FakeBroker:
        _secret_token = "hf_fake_secret_token_value"

        def __init__(self) -> None:
            self._commit_seq = 0
            self._rev = hashlib.sha1(b"rev_0").hexdigest()

        def verify_private_repo_and_get_revision(self) -> str:
            return self._rev

        def list_repo_files(self, *, revision: str) -> set[str]:
            assert revision == self._rev
            return set(remote_store.keys())

        def download_private_file(self, *, filename: str, revision: str, cache_dir: Path) -> Path:
            assert revision == self._rev
            cache_dir.mkdir(parents=True, exist_ok=True)
            out = cache_dir / Path(filename).name
            out.write_bytes(remote_store[filename])
            return out

        def snapshot_model_to_local_alias(self, *, model_repo_id: str, hf_cache_dir: Path, alias_dir: Path) -> Path:
            teacher_downloads.append(model_repo_id)
            hf_cache_dir.mkdir(parents=True, exist_ok=True)
            snap = hf_cache_dir / model_repo_id.replace("/", "__")
            snap.mkdir(parents=True, exist_ok=True)
            (snap / "config.json").write_text("{}")
            (snap / "model.safetensors").write_bytes(model_repo_id.encode("utf-8"))
            if alias_dir.is_symlink() or alias_dir.exists():
                if alias_dir.is_symlink():
                    alias_dir.unlink()
                else:
                    import shutil as _sh
                    _sh.rmtree(alias_dir)
            alias_dir.symlink_to(snap, target_is_directory=True)
            return alias_dir

        def commit_files_atomic(self, *, operations: Any, commit_message: str) -> str:
            if fail_commits["enabled"]:
                raise RuntimeError("Simulated HF network outage")
            for rel_p, loc_p in operations:
                remote_store[str(rel_p)] = Path(loc_p).read_bytes()
            # Advance HEAD revision on EVERY commit (`Opus R11 P1-1` & `Astra R11 P1-01` realistic HF Git behavior)!
            self._commit_seq += 1
            self._rev = hashlib.sha1(f"rev_{self._commit_seq}".encode("utf-8")).hexdigest()
            return f"https://hf.co/commit/{self._rev}"

    def _mock_worker(req_json: Path) -> None:
        req = json.loads(req_json.read_text(encoding="utf-8"))
        if fail_on_llama["enabled"] and "Llama-3.1" in req["teacher_alias"]:
            raise RuntimeError("Simulated Spot preemption during Llama-3.1 generation")
        for ch in req["pending_chunks"]:
            recs_w = [
                {
                    **row,
                    "response": f"Resp from {req['teacher_alias']} for {row['id']}\u2028ok",
                    "teacher_finish_reason": "stop",
                    "teacher_stop_reason": None,
                    "teacher_raw_text_sha256": "e" * 64,
                }
                for row in ch["prompts"]
            ]
            pl = p_spot.build_stage0_chunk_payload(
                teacher_alias=req["teacher_alias"],
                teacher_weights_sha256=req["teacher_weights_sha256"],
                decoding_config=dict(FROZEN_TEACHER_DECODING_CONFIG),
                chunk_index=int(ch["chunk_index"]),
                input_prompts=ch["prompts"],
                records=recs_w,
            )
            Path(ch["chunk_out_json"]).write_text(json.dumps(pl, ensure_ascii=False), encoding="utf-8")

    slots = resolve_fleet_v42_gpu_slots(execution_mode="node_pool", env={"CUDA_VISIBLE_DEVICES": "0"})
    broker = _FakeBroker()

    # Test REAL `commit_files_atomic_with_retry` exponential backoff (`Opus R11 P2-3`) before faster e2e override
    flaky_calls = {"n": 0}

    class _FlakyBroker:
        def commit_files_atomic(self, *, operations: Any, commit_message: str) -> str:
            flaky_calls["n"] += 1
            if flaky_calls["n"] < 3:
                raise RuntimeError("transient 503")
            return "https://hf.co/commit/recovered"

    assert (
        p_spot.commit_files_atomic_with_retry(
            _FlakyBroker(),  # type: ignore[arg-type]
            operations=[],
            commit_message="test retry",
            max_attempts=3,
            initial_backoff_sec=0.001,
        )
        == "https://hf.co/commit/recovered"
    )
    assert flaky_calls["n"] == 3

    # (b) Upload failure MUST fail closed rather than silently continuing (`Astra R10 P1-02`)
    orig_retry_fn = p_spot.commit_files_atomic_with_retry
    monkeypatch.setattr(
        p_spot,
        "commit_files_atomic_with_retry",
        lambda b, *, operations, commit_message, **_kw: orig_retry_fn(
            b, operations=operations, commit_message=commit_message, max_attempts=2, initial_backoff_sec=0.001
        ),
    )
    fail_commits["enabled"] = True
    with pytest.raises(RuntimeError, match="Failed to commit Stage-0 artifacts"):
        p_spot.run_spot_resumable_prepare_step3_assets(
            work_dir=tmp_path / "w_fail_upload",
            broker=broker,  # type: ignore[arg-type]
            slots=slots,
            chunk_size=2,
            worker_runner_override=_mock_worker,
        )
    fail_commits["enabled"] = False
    teacher_downloads.clear()

    # (c) Run Qwen3-32B to completion (filtering `kodcode_4916` via reserve!), then preempt on Llama-3.1
    fail_on_llama["enabled"] = True
    w_res = tmp_path / "w_spot_resume"
    with pytest.raises(RuntimeError, match="Simulated Spot preemption during Llama-3.1"):
        p_spot.run_spot_resumable_prepare_step3_assets(
            work_dir=w_res,
            broker=broker,  # type: ignore[arg-type]
            slots=slots,
            chunk_size=2,
            worker_runner_override=_mock_worker,
        )
    assert teacher_downloads == ["Qwen/Qwen3-32B", "meta-llama/Llama-3.1-8B-Instruct"]
    assert not (w_res / "teacher_cache_qwen3_32b_step3").exists(), "Qwen3-32B weights must be reclaimed before Llama!"
    rev_after_preempt = broker.verify_private_repo_and_get_revision()

    # Resume on fresh disk (`w_spot_resume_card2`) WITH ADVANCING HF HEAD REVISIONS:
    # MUST NOT re-download `Qwen/Qwen3-32B` (`Opus R11 P1-1` & `Astra R11 P1-01`)!
    teacher_downloads.clear()
    fail_on_llama["enabled"] = False
    summary = p_spot.run_spot_resumable_prepare_step3_assets(
        work_dir=tmp_path / "w_spot_resume_card2",
        broker=broker,  # type: ignore[arg-type]
        slots=slots,
        chunk_size=2,
        worker_runner_override=_mock_worker,
    )
    assert broker.verify_private_repo_and_get_revision() != rev_after_preempt
    assert teacher_downloads == ["meta-llama/Llama-3.1-8B-Instruct"]
    assert "kodcode_4916" in summary["qwen3_32b_report"]["r_align_true_filtered_ids"]

    # (`Astra R12 P1-1` & `Opus R12 P2-5`): corrupting a remote chunk to `{}` MUST NOT bypass fast-path chunk validation!
    remote_store[f"{p_spot.STAGE0_CKPT_HF_DIR}/qwen3_32b_step3_chunk_000.json"] = b"{}\n"
    teacher_downloads.clear()
    _ = p_spot.run_spot_resumable_prepare_step3_assets(
        work_dir=tmp_path / "w_spot_corrupt_chunk",
        broker=broker,  # type: ignore[arg-type]
        slots=slots,
        chunk_size=2,
        worker_runner_override=_mock_worker,
    )
    assert "Qwen/Qwen3-32B" in teacher_downloads
    restored_c0 = json.loads(remote_store[f"{p_spot.STAGE0_CKPT_HF_DIR}/qwen3_32b_step3_chunk_000.json"].decode("utf-8"))
    assert restored_c0.get("schema") == "stage0_vllm_chunk_v137"

    # (d) Verify all 28 files (14 x 2 HF paths) exist in `remote_store`
    for hf_d in (p_spot.STEP3_CORPORA_HF_DIR, p_spot.H20D_STEP3_CORPORA_HF_DIR):
        for fn in (*p_spot.MANDATORY_STEP3_CORPORA_FILES, "step3_corpora_manifest.json", "bfcl_simple.jsonl"):
            assert f"{hf_d}/{fn}" in remote_store
