"""Comprehensive Unit & Release-Blocking Invariant Tests for Post-External-Review Step 1 & Step 2.

Covers all 15 `Astra-6.3 @ ultra` Pre-Run `L`-Gate Section 4.5 regression cases AND all `Claude Opus 5.5`
(`post_32_prerun_l_gate_fable_sub.md`) invariants (`R_GENERATOR_ID` dataset identity across all 26 specs,
Magpie `task_category` screening & natural-EOS matching, secondary `eos_id_set` detection, 4-regime `2x2`
classification, and two-level `seed x item` hierarchical bootstrap + `TOST` equivalence).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pytest
import torch
import torch.nn as nn

from neo_modern.contract_audit_eval import (
    FIVE_BUCKET_NAMES,
    FROZEN_DATA_PIPELINE_SHA256,
    FROZEN_EVAL_HARNESS_SHA256,
    aggregate_cyclic_mcq_predictions,
    apply_offline_stop_truncation,
    build_common_spec_code_prompt,
    build_cyclic_mcq_rotations,
    build_true_stop_disabled_prompts,
    canonicalize_lora_param_key,
    classify_response_tokens_five_buckets,
    compare_pytorch_merged_vs_fp32_runtime_probe,
    compute_contract_audit_protocol_hash,
    compute_five_bucket_position_kl,
    compute_interface_recovery_ratio,
    enforce_blind_cohort_barrier_if_applicable,
    evaluate_leave_recipe_out_kl_predictors,
    execute_literal_vs_fence_ast_code,
    export_peft_adapter_dir_from_bundle,
    load_lora_state_dict_strict_canonical,
    rescore_math_token_prefixes,
    resolve_model_eos_id_set,
    score_math_p0_compatible_records,
    score_termination_intervention_records,
    score_unstopped_code_generations_grid,
    summarize_paired_execution_repeatability,
    verify_frozen_stage2_files_untouched,
)
from neo_modern.data_pipeline import infer_tokenizer_family, validate_dataset_identity
from neo_modern.scaling import StandaloneLoRALinear, resolve_scaling_spec
from neo_modern.orchestrator import R_GENERATOR_ID as ORCH_R_GEN_ID, resolve_expected_generator_model_for_spec
from neo_modern.step2_supervision_matrix import (
    FROZEN_TEACHER_DECODING_CONFIG,
    R_GENERATOR_ID,
    STEP2_CORE_SEEDS,
    build_dual_stream_gpu_schedule,
    build_math_heldout_1600,
    build_non_math_replacement_corpus,
    build_step2_specs,
    compute_two_by_two_prefix_eos_factorial,
    enforce_exact_joint_valid_pair_count,
    evaluate_step2_outcome_tree,
    extract_ground_truth_response_from_hf_row,
    hierarchical_seed_item_bootstrap_diff,
    holm_bonferroni_adjust,
    is_hidden_math_text,
    parse_seed_source_and_index,
    recover_source_response_corpus,
    solve_kl_matched_lambda,
    verify_teacher_decoding_parity,
    verify_teacher_student_subword_parity,
    write_verified_step2_corpus_with_meta,
)
from neo_modern.tools.run_post_review_campaign import (
    STEP1_AUDIT_HF_DIR,
    STEP2_AUDIT_HF_DIR,
    _align_and_validate_paired_vector_by_id,
    _pull_vaulted_bundle,
    _safe_extract_archive,
    _verify_625_step_train_manifest,
    _wait_for_primary_steady_state,
    is_eligible_for_one_time_31004_extension,
    phase_step2_analyze,
    validate_gate1a_report_strict,
    validate_w_lambda_report_strict,
    verify_addendum3_preregistration_binding,
    verify_heldout_manifest_and_corpus_digests,
    verify_p0_paired_no_sandbox_infra_errors,
)


class _DummyByteUTF8Tokenizer:
    """Deterministic UTF-8 byte-level mock tokenizer supporting multibyte emojis and offset mapping."""

    def __init__(self, eos_id: int = 1, with_chat_template: bool = True) -> None:
        self.eos_token_id = eos_id
        self.pad_token_id = 0
        self.chat_template = "mock_chat" if with_chat_template else None

    @property
    def vocab_size(self) -> int:
        return 260

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        raw = [b + 4 for b in str(text).encode("utf-8")]
        return ([2] + raw) if add_special_tokens else raw

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        bs = bytearray()
        for i in ids:
            tid = int(i)
            if tid in (0, 1, 2, 3):
                if not skip_special_tokens and tid == 1:
                    bs.extend(b"<eos>")
                continue
            if 4 <= tid < 260:
                bs.append(tid - 4)
        return bs.decode("utf-8", errors="replace")

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kwargs: Any,
    ) -> Any:
        rendered = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        if add_generation_prompt:
            rendered += "<assistant>"
        if not tokenize:
            return rendered
        toks = self.encode(rendered, add_special_tokens=False)
        if not add_generation_prompt:
            toks.append(int(self.eos_token_id))
        return toks


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int, hidden: int = 16, eos_bias: float = 0.0) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.head = nn.Linear(hidden, vocab_size, bias=True)
        with torch.no_grad():
            self.head.bias[1] += eos_bias

    def forward(self, input_ids: torch.Tensor, attention_mask: Any = None, return_dict: bool = True) -> Any:
        h = self.q_proj(self.emb(input_ids))
        logits = self.head(h)
        return type("Out", (), {"logits": logits})()


def test_frozen_stage2_files_remain_byte_identical() -> None:
    hashes = verify_frozen_stage2_files_untouched()
    assert hashes["eval_harness_sha256"] == FROZEN_EVAL_HARNESS_SHA256
    assert hashes["data_pipeline_sha256"] == FROZEN_DATA_PIPELINE_SHA256
    assert R_GENERATOR_ID == ORCH_R_GEN_ID == "source_ground_truth:8_seed_datasets"
    h1 = compute_contract_audit_protocol_hash("gate_1a", extra_config={"k": 1})
    h2 = compute_contract_audit_protocol_hash("gate_1b", extra_config={"k": 1})
    assert len(h1) == 64 and h1 != h2


def test_01_cross_wrapper_lora_canonical_bijection_and_pytorch_probe() -> None:
    """Astra 4.5 #1: Standalone vs PEFT-prefixed saved keys load identically with nonzero delta & fail on missing keys."""
    torch.manual_seed(7)
    tok = _DummyByteUTF8Tokenizer()
    base = _TinyCausalLM(tok.vocab_size)
    m_standalone = _TinyCausalLM(tok.vocab_size)
    m_standalone.load_state_dict(base.state_dict())
    m_peft = _TinyCausalLM(tok.vocab_size)
    m_peft.load_state_dict(base.state_dict())

    m_standalone.q_proj = StandaloneLoRALinear(m_standalone.q_proj, r=4, lora_alpha=8)  # type: ignore[assignment]
    m_peft.q_proj = StandaloneLoRALinear(m_peft.q_proj, r=4, lora_alpha=8)  # type: ignore[assignment]
    for name, p in m_standalone.named_parameters():
        p.requires_grad_("lora_" in name)
    for name, p in m_peft.named_parameters():
        p.requires_grad_("lora_" in name)

    a_w = torch.randn(4, 16)
    b_w = torch.randn(16, 4)
    sd_standalone = {"q_proj.lora_A.default.weight": a_w, "q_proj.lora_B.default.weight": b_w}
    sd_peft_prefixed = {
        "base_model.model.q_proj.lora_A.weight": a_w,
        "base_model.model.q_proj.lora_B.weight": b_w,
    }
    assert canonicalize_lora_param_key("base_model.model.q_proj.lora_A.default.weight") == canonicalize_lora_param_key("q_proj.lora_A.weight")

    load_lora_state_dict_strict_canonical(m_standalone, sd_standalone, expected_rank=4)
    load_lora_state_dict_strict_canonical(m_peft, sd_peft_prefixed, expected_rank=4)

    x = torch.tensor([[2, 10, 11, 12]])
    out_base = base(x).logits
    out_s = m_standalone(x).logits
    out_p = m_peft(x).logits
    assert not torch.allclose(out_s, out_base)
    assert torch.allclose(out_s, out_p, atol=1e-6)

    # Missing key must fail closed rather than silently returning base model!
    with pytest.raises(KeyError):
        load_lora_state_dict_strict_canonical(m_peft, {"base_model.model.q_proj.lora_A.weight": a_w}, expected_rank=4)

    probes = [{"prompt": "2+2=", "response": "4", "domain": "math"}]
    equiv = compare_pytorch_merged_vs_fp32_runtime_probe(m_standalone, m_peft, probes, tok)
    assert equiv["abs_probe_ce_diff"] == pytest.approx(0.0, abs=1e-6)
    assert equiv["next_token_argmax_agreement_rate"] == pytest.approx(1.0)


def test_02_scaling_rules_peft_export_and_dora_rejection(tmp_path: Path) -> None:
    """Astra 4.5 #2 + Claude P2: `alpha_2r`, `rslora`, `fixed_alpha` (`r=64, alpha=16 -> 0.25`) & DoRA rejection."""
    from safetensors.torch import save_file

    sp_std = resolve_scaling_spec("lora", "alpha_2r", lora_rank=8)
    sp_fix = resolve_scaling_spec("lora", "fixed_alpha", lora_rank=64, ref_rank=8, ref_scaling=2.0)  # alpha=16 -> s=16/64=0.25
    sp_rs = resolve_scaling_spec("rslora", "rslora", lora_rank=64, ref_rank=64, ref_scaling=2.0)
    assert sp_std.expected_scaling == pytest.approx(2.0)
    assert sp_fix.lora_alpha == pytest.approx(16.0) and sp_fix.expected_scaling == pytest.approx(0.25)
    assert sp_rs.use_rslora is True and sp_rs.expected_scaling == pytest.approx(2.0)

    for tag, pmode, srule, r_val, ref_r, exp_alpha, exp_rs in (
        ("a2r", "lora", "alpha_2r", 8, 64, 16.0, False),
        ("fix16", "lora", "fixed_alpha", 64, 8, 16.0, False),
        ("rsl", "rslora", "rslora", 64, 64, 16.0, True),
    ):
        bdir = tmp_path / f"b_{tag}"
        bdir.mkdir()
        save_file(
            {
                "model.layers.0.self_attn.q_proj.lora_A.default.weight": torch.randn(r_val, 16),
                "model.layers.0.self_attn.q_proj.lora_B.default.weight": torch.randn(16, r_val),
            },
            str(bdir / "adapter_weights.safetensors"),
        )
        (bdir / "adapter_meta.json").write_text(
            json.dumps(
                {
                    "run_id": tag,
                    "student_model": "Qwen/Qwen3-1.7B-Base",
                    "parameterization": pmode,
                    "scaling_rule": srule,
                    "lora_rank": r_val,
                    "ref_rank": ref_r,
                    "ref_scaling": 2.0,
                    "weights_file": "adapter_weights.safetensors",
                    "is_lora": True,
                }
            ),
            encoding="utf-8",
        )
        p_out = export_peft_adapter_dir_from_bundle(bdir, tmp_path / f"peft_{tag}")
        cfg = json.loads((p_out / "adapter_config.json").read_text(encoding="utf-8"))
        assert cfg["r"] == r_val and cfg["lora_alpha"] == pytest.approx(exp_alpha) and cfg["use_rslora"] is exp_rs

    # DoRA bundle must be rejected for vLLM PEFT export
    dora_dir = tmp_path / "b_dora"
    dora_dir.mkdir()
    save_file({"model.layers.0.q_proj.lora_A.weight": torch.randn(8, 16)}, str(dora_dir / "adapter_weights.safetensors"))
    (dora_dir / "adapter_meta.json").write_text(
        json.dumps(
            {
                "run_id": "dora_test",
                "student_model": "Qwen/Qwen3-1.7B-Base",
                "parameterization": "dora",
                "scaling_rule": "alpha_2r",
                "lora_rank": 8,
                "weights_file": "adapter_weights.safetensors",
                "is_lora": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DoRA"):
        export_peft_adapter_dir_from_bundle(dora_dir, tmp_path / "peft_dora")


def test_03_format_aware_archive_extraction_and_path_traversal_guard(tmp_path: Path) -> None:
    """Astra 4.5 #3: Gzip magic bytes inside `.tar.zst` suffix extract cleanly, while `../` traversal is rejected."""
    fake_zst = tmp_path / "misnamed_gzip_archive.tar.zst"
    with gzip.open(fake_zst, "wb") as gzf:
        with tarfile.open(fileobj=gzf, mode="w:") as tf:
            payload = b'{"ok": true}'
            ti = tarfile.TarInfo("adapter_meta.json")
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))

    out_ok = tmp_path / "extracted_ok"
    _safe_extract_archive(fake_zst, out_ok)
    assert json.loads((out_ok / "adapter_meta.json").read_text(encoding="utf-8")) == {"ok": True}

    bad_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        payload = b"evil"
        ti = tarfile.TarInfo("../escape.txt")
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))
    with pytest.raises(ValueError, match="path-traversal"):
        _safe_extract_archive(bad_tar, tmp_path / "extracted_bad")


def test_04_repeatability_validation_and_secondary_eos_id_set(tmp_path: Path) -> None:
    """Astra 4.5 #4 + Claude P1-8: Reject empty/incomplete/duplicate A/A records & count secondary EOS IDs."""
    with pytest.raises(ValueError):
        summarize_paired_execution_repeatability([], [])

    r1 = [{"id": "m1", "correct": 1.0, "token_ids": [5, 1], "finish_reason": "stop", "stop_reason": 151645, "parsed_answer": "42"}]
    with pytest.raises(ValueError):
        summarize_paired_execution_repeatability(r1, r1, expected_count=500)
    with pytest.raises(ValueError):
        summarize_paired_execution_repeatability(r1 + r1, r1 + r1)  # duplicate ID m1

    # P0 fallback MATH scorer recovers numeric answer when \boxed{} is absent
    m_scored = score_math_p0_compatible_records(
        [{"id": "m1", "question": "6*7?", "answer": "42"}],
        [{"text": "The answer is #### 42", "token_ids": [10, 151643], "finish_reason": "stop", "stop_reason": 151643}],
    )
    assert m_scored[0]["correct"] == 1.0 and m_scored[0]["strict_boxed_correct"] == 0.0

    # Secondary EOS token ID in `generation_config.json` (`stop_reason=151643`) must count as native EOS!
    mdir = tmp_path / "mock_qwen_model"
    mdir.mkdir()
    (mdir / "generation_config.json").write_text(json.dumps({"eos_token_id": [151645, 151643]}), encoding="utf-8")
    eos_set = resolve_model_eos_id_set(mdir)
    assert eos_set == {151645, 151643}
    term_sum, _ = score_termination_intervention_records(
        "gsm8k",
        [{"id": "g1", "question": "6*7?", "answer": "42"}],
        [{"text": "#### 42", "token_ids": [10, 151643], "finish_reason": "stop", "stop_reason": 151643}],
        eos_id_set=eos_set,
    )
    assert term_sum["natural_eos_before_next_question_rate"] == pytest.approx(1.0)
    assert term_sum["self_terminated_accuracy"] == pytest.approx(1.0)


def test_05_multibyte_utf8_five_bucket_alignment_and_mcq_bucket_coverage() -> None:
    """Astra 4.5 #5: Multibyte UTF-8 emojis keep final `\\boxed{}` aligned, intermediate boxes stay derivation, & all 5 buckets covered."""
    tok = _DummyByteUTF8Tokenizer()
    # Multibyte emojis BEFORE intermediate \boxed{2} and final \boxed{4}
    math_resp = "🚀 Step 1: intermediate \\boxed{2} 😊 then final answer is \\boxed{4}"
    r_ids = tok.encode(math_resp, add_special_tokens=False) + [tok.eos_token_id]
    buckets = classify_response_tokens_five_buckets(r_ids, tok, domain="math", eos_token_id=tok.eos_token_id)
    assert len(buckets) == len(r_ids)
    assert buckets[-1] == "terminal_eos_fence_delim"

    # Intermediate `\boxed{2}` tokens must be `math_derivation_body`, ONLY final `\boxed{4}` is `math_final_boxed`!
    final_box_bytes = len("\\boxed{4}".encode("utf-8"))
    assert all(b == "math_final_boxed" for b in buckets[-1 - final_box_bytes : -1])
    assert buckets.count("math_final_boxed") == final_box_bytes

    code_resp = "```python\ndef f(x):\n    return x\n```"
    mcq_cal = [{"prompt": "Question: Pick?\nA. x\nB. y\nAnswer:", "response": " B", "domain": "mcq"}]
    probes = [
        {"prompt": "Solve", "response": math_resp, "domain": "math"},
        {"prompt": "Code", "response": code_resp, "domain": "code"},
    ]
    m_orig = _TinyCausalLM(tok.vocab_size, eos_bias=1.5)
    m_stu = _TinyCausalLM(tok.vocab_size, eos_bias=-1.5)
    res = compute_five_bucket_position_kl(
        m_orig, m_stu, probes, tok, mcq_probe_items=mcq_cal, require_all_five_buckets=True
    )
    assert all(res["bucket_counts"][b] > 0 for b in FIVE_BUCKET_NAMES)
    assert res["terminal_eos_vs_all_continuations_log_odds_median_stu"] < res["terminal_eos_vs_all_continuations_log_odds_median_orig"]


def test_06_variable_arity_arc_rotations_and_gold_slot_coverage() -> None:
    """Astra 4.5 #6: 3-, 4-, and 5-option alphabetic & numeric ARC items cover every slot cleanly."""
    for labels in (["A", "B", "C"], ["1", "2", "3", "4"], ["A", "B", "C", "D", "E"]):
        k = len(labels)
        it = {
            "id": f"item_{k}",
            "stem": "Which is right?",
            "labels": labels,
            "option_texts": [f"opt_{j}" for j in range(k)],
            "answer_idx": k - 1,
        }
        rots = build_cyclic_mcq_rotations(it)
        assert len(rots) == k
        assert sorted(r["answer_idx"] for r in rots) == list(range(k))
        for r in rots:
            assert r["slot_to_semantic"][r["answer_idx"]] == it["answer_idx"]


def test_07_code_grid_unrepaired_literal_symmetric_mbpp_and_sandbox_isolation() -> None:
    """Astra 4.5 #7: Unindented `return x + 1` FAILS `literal_strict`, MBPP+ prompt is unopened, and network/timeout fail closed."""
    tok = _DummyByteUTF8Tokenizer(with_chat_template=True)
    mbpp_item = {
        "id": "Mbpp/2",
        "question": "Write a function add_one(x) returning x+1.",
        "entry_point": "add_one",
        "test_code": "assert add_one(2) == 3",
    }
    p_plain = build_common_spec_code_prompt("mbpp_plus", mbpp_item, protocol="plain_fewshot", tokenizer=tok)
    p_chat = build_common_spec_code_prompt("mbpp_plus", mbpp_item, protocol="chat_template", tokenizer=tok)
    assert not p_plain.rstrip().endswith("```python")
    assert p_plain in p_chat  # symmetric identical task payload wrapped by chat template!

    he_item = {
        "id": "HumanEval/0",
        "question": "def add_one(x: int) -> int:\n    \"\"\"Add 1.\"\"\"\n",
        "entry_point": "add_one",
        "test_code": "def check(candidate):\n    assert candidate(2) == 3\n",
    }
    # Unindented body MUST FAIL `literal_strict` (no hidden 4-space auto-indent repair!)
    ok_unind, _, tax_unind, _ = execute_literal_vs_fence_ast_code(
        "humaneval_plus", he_item, "return x + 1\n", extraction_mode="literal_strict"
    )
    assert ok_unind is False and tax_unind == "SyntaxError"

    # Properly indented body PASSES `literal_strict`
    ok_ind, _, _, _ = execute_literal_vs_fence_ast_code(
        "humaneval_plus", he_item, "    return x + 1\n", extraction_mode="literal_strict"
    )
    assert ok_ind is True

    # Network socket creation inside untrusted code MUST be blocked!
    ok_net, status_net, _, _ = execute_literal_vs_fence_ast_code(
        "humaneval_plus",
        he_item,
        "    import socket\n    socket.socket()\n    return x + 1\n",
        extraction_mode="literal_strict",
    )
    assert ok_net is False and "PermissionError" in status_net

    # Deduplication across stop modes when no stop string is hit
    grid = score_unstopped_code_generations_grid(
        "humaneval_plus", [he_item], [{"text": "    return x + 1\n"}], protocol_label="plain_fewshot", max_workers=1
    )
    assert grid["plain_fewshot__offline_default_stops__literal_strict"]["unique_sandbox_executions"] == 2  # 2 modes instead of 4!


def test_08_interface_recovery_ratio_zero_denom_2pp_boundary_and_id_checks() -> None:
    """Astra 4.5 #8: Zero denominator / `0.0` threshold safe, exact `2 pp` boundary, 4-way ID checks, finite ratio CI."""
    ids = [f"q_{i}" for i in range(100)]
    # Zero raw loss with min_meaningful_loss_pp=0.0 must NEVER raise ZeroDivisionError!
    z_res = compute_interface_recovery_ratio(
        [1.0] * 50 + [0.0] * 50,
        [1.0] * 50 + [0.0] * 50,
        [1.0] * 50 + [0.0] * 50,
        [1.0] * 50 + [0.0] * 50,
        min_meaningful_loss_pp=0.0,
    )
    assert z_res["applicable"] is False and z_res["recovery_ratio_R"] is None

    # Exact 2.0 pp (`0.02`) raw loss boundary IS applicable (`40/100` vs `38/100`)
    b_res = compute_interface_recovery_ratio(
        [1.0] * 40 + [0.0] * 60,
        [1.0] * 38 + [0.0] * 62,
        [1.0] * 40 + [0.0] * 60,
        [1.0] * 39 + [0.0] * 61,
        ids_raw_orig=ids,
        ids_raw_kd=ids,
        ids_fair_orig=ids,
        ids_fair_kd=ids,
        min_meaningful_loss_pp=0.02,
    )
    assert b_res["applicable"] is True and b_res["recovery_ratio_R"] == pytest.approx(0.50)

    # Strong recovery yields finite bootstrap ratio CIs; mismatched 4-way IDs fail closed
    s_res = compute_interface_recovery_ratio(
        [1.0] * 50 + [0.0] * 50,
        [1.0] * 20 + [0.0] * 80,
        [1.0] * 50 + [0.0] * 50,
        [1.0] * 47 + [0.0] * 53,
        ids_raw_orig=ids,
        ids_raw_kd=ids,
        ids_fair_orig=ids,
        ids_fair_kd=ids,
        is_code_domain=True,
    )
    assert s_res["ratio_ci_low"] is not None and s_res["ratio_ci_high"] is not None
    with pytest.raises(ValueError, match="Mismatched"):
        compute_interface_recovery_ratio(
            [1.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            ids_raw_orig=["a", "b"],
            ids_raw_kd=["b", "a"],
            ids_fair_orig=["a", "b"],
            ids_fair_kd=["a", "b"],
        )


def test_09_corpus_r_recovery_strict_provenance_and_26spec_dataset_identity(tmp_path: Path) -> None:
    """Astra 4.5 #9 + Claude P0-1/P1-2: Reject None turns, cross-source matches, ambiguous duplicates, and validate all 26 specs."""
    assert extract_ground_truth_response_from_hf_row(
        {"conversations": [{"from": "gpt", "value": None}]}, "openhermes_2_5"
    ) is None

    # Ambiguous duplicate prompts in the same source must be rejected (not silently matched!)
    src_ambig = {
        "openhermes_2_5": {
            10: {"instruction": "Same prompt", "output": "Answer A"},
            11: {"instruction": "Same prompt", "output": "Answer B"},
        },
        "magpie_align": {
            0: {"instruction": "Cross source prompt", "response": "Magpie answer"},
        },
    }
    t_bad = [
        {"id": "openhermes_2_5_99", "domain": "general", "prompt": "Same prompt", "response": "T1"},
        {"id": "openhermes_2_5_98", "domain": "general", "prompt": "Cross source prompt", "response": "T2"},
    ]
    r_amb, _, rep_amb = recover_source_response_corpus(t_bad, src_ambig, min_prompt_agreement=0.0)
    assert len(r_amb) == 0 and rep_amb["ambiguous_prompt_rejections"] == 1

    verify_teacher_decoding_parity({"teacher_decoding_config": dict(FROZEN_TEACHER_DECODING_CONFIG)}, FROZEN_TEACHER_DECODING_CONFIG)
    with pytest.raises(ValueError):
        verify_teacher_decoding_parity({"teacher_decoding_config": {"temperature": 0.7}}, FROZEN_TEACHER_DECODING_CONFIG)

    # Magpie task_category filtering & natural-EOS rate matching in Arm N
    assert is_hidden_math_text("A merchant sells 12 apples at 3 coins each...", "", "magpie_align", task_category="Math") is True
    assert is_hidden_math_text("Write a haiku about autumn leaves.", "", "magpie_align", task_category="Creative Writing") is False

    # Validate orchestrator `validate_dataset_identity` across ALL 5 Step-2 corpora and ALL 26 Step-2 specs (`Claude P0-1`!)
    dummy_rows = [{"id": f"openhermes_2_5_{i}", "domain": "general", "prompt": f"P {i}", "response": f"R {i}"} for i in range(4)]
    probe_q = tmp_path / "qwen3_probe.jsonl"
    probe_o = tmp_path / "olmo2_probe.jsonl"
    write_verified_step2_corpus_with_meta(
        [{"id": "p0", "domain": "general", "prompt": "Probe Q?", "response": "Ans"}],
        probe_q,
        dataset_tag="qwen3_probe",
        generator_model="Qwen/Qwen3-8B",
        tokenizer_family="qwen3",
        response_origin="probe",
    )
    write_verified_step2_corpus_with_meta(
        [{"id": "p1", "domain": "general", "prompt": "Probe O?", "response": "Ans"}],
        probe_o,
        dataset_tag="olmo2_probe",
        generator_model="allenai/OLMo-2-1124-7B-Instruct",
        tokenizer_family="olmo2",
        response_origin="probe",
    )
    tag_files: Dict[str, Tuple[Path, Path]] = {}
    for dtag, gmod, tfam in (
        ("qwen3_step2_source_r", R_GENERATOR_ID, "qwen3"),
        ("qwen3_step2_teacher_t", "Qwen/Qwen3-8B", "qwen3"),
        ("qwen3_step2_nonmath_n", "Qwen/Qwen3-8B", "qwen3"),
        ("olmo2_step2_source_r", R_GENERATOR_ID, "olmo2"),
        ("olmo2_step2_teacher_t", "allenai/OLMo-2-1124-7B-Instruct", "olmo2"),
    ):
        fp = tmp_path / f"{dtag}.jsonl"
        write_verified_step2_corpus_with_meta(
            dummy_rows, fp, dataset_tag=dtag, generator_model=gmod, tokenizer_family=tfam, response_origin="test"
        )
        tag_files[dtag] = (fp, probe_q if tfam == "qwen3" else probe_o)

    for sp in build_step2_specs():
        ds_p, pr_p = tag_files[sp.dataset_tag]
        exp_gen = resolve_expected_generator_model_for_spec(sp)
        validate_dataset_identity(
            str(ds_p),
            str(pr_p),
            expected_dataset_tag=sp.dataset_tag,
            expected_probe_tag=sp.probe_tag,
            expected_generator_model=exp_gen,
            expected_tokenizer_family=infer_tokenizer_family(sp.student_model),
            expected_count=4,
            require_probe=True,
            allow_missing_meta_for_default=False,
        )


def test_10_joint_tokenization_exact_count_and_reserve_replenishment() -> None:
    """Astra 4.5 #10 + Claude P1-3: Reject short counts (e.g. 99/100) and replenish dropped overlong rows to exact target."""
    tok = _DummyByteUTF8Tokenizer()
    r_main = [{"id": f"s_{i}", "prompt": f"Prompt {i}", "response": "Short R"} for i in range(100)]
    t_main = [
        {"id": f"s_{i}", "prompt": f"Prompt {i}", "response": ("X" * 300 if i < 2 else "Short T")}
        for i in range(100)
    ]
    # Without reserve, 2 overlong rows drop (cutoff_len=120) -> 98 < 100 MUST raise ValueError!
    with pytest.raises(ValueError, match="!= required_count"):
        enforce_exact_joint_valid_pair_count(r_main, t_main, tok, tok, required_count=100, cutoff_len=120)

    res_r = [{"id": f"res_{i}", "prompt": f"Res prompt {i}", "response": "Ok R"} for i in range(5)]
    res_t = [{"id": f"res_{i}", "prompt": f"Res prompt {i}", "response": "Ok T"} for i in range(5)]
    kr, kt, rep = enforce_exact_joint_valid_pair_count(
        r_main, t_main, tok, tok, reserve_r=res_r, reserve_t=res_t, required_count=100, cutoff_len=120
    )
    assert len(kr) == len(kt) == 100
    assert rep["dropped_during_joint_tokenization"] == 2 and rep["replenished_from_reserve"] == 2


def test_11_math_heldout_1600_4col_schema_multibox_and_short_demo_probe_exclusion(tmp_path: Path) -> None:
    """Astra 4.5 #11: Support 4-col `problem, level, solution, type`, exclude multi-box solutions, 4th short demo, and short probes."""
    pool = [
        {
            "problem": f"Evaluate synthetic distinct integral configuration number {i} with parameter beta_{i}.",
            "level": "Level 3",
            "solution": f"By direct substitution we obtain \\boxed{{{i + 10}}}.",
            "type": "Algebra" if i % 2 == 0 else "Precalculus",
        }
        for i in range(16)
    ] + [
        # Multi-box solution (`\boxed{-2}` and `\boxed{1}`) MUST be excluded!
        {
            "problem": "Find both roots of the synthetic quadratic equation u^2 + u - 2 = 0.",
            "level": "Level 2",
            "solution": "The roots are \\boxed{-2} and \\boxed{1}.",
            "type": "Algebra",
        },
        # Exact 4th short MATH 4-shot demo (< 13 tokens!) MUST be excluded!
        {
            "problem": "Compute $\\frac{1}{2} + \\frac{1}{3}$.",
            "level": "Level 1",
            "solution": "Common denominator gives \\boxed{\\frac{5}{6}}.",
            "type": "Prealgebra",
        },
        # Short probe prompt (< 13 tokens!) MUST be excluded!
        {
            "problem": "What is $7^2 + 1$?",
            "level": "Level 1",
            "solution": "We get \\boxed{50}.",
            "type": "Prealgebra",
        },
    ]
    man = build_math_heldout_1600(
        pool,
        math500_items=[{"question": pool[0]["problem"], "answer": "10"}],
        gsm8k_test_items=[],
        audited_training_corpora=[],
        probe_items=[{"prompt": "What is $7^2 + 1$?", "response": "It is \\boxed{50}."}],
        out_dir=tmp_path / "h1600",
        target_count=10,
        require_exact_500_math500_exclusions=False,
    )
    assert man["target_count"] == 10
    assert man["excluded_counts"]["ambiguous_multi_or_zero_boxed_answer"] == 1
    assert man["excluded_counts"]["math500_or_id"] == 1
    assert man["excluded_counts"]["ngram13_or_exact_overlap"] >= 2  # both short demo & short probe caught!


def test_12_solve_kl_matched_lambda_strict_upper_bound_and_bracketing() -> None:
    """Astra 4.5 #12: Never query or return `lambda > upper_bound`, and flag unbracketed / non-finite functions."""
    queried: List[float] = []

    def _small_kl(lam: float) -> float:
        queried.append(lam)
        return 0.05 * lam

    sol = solve_kl_matched_lambda(_small_kl, target_kl=0.10, upper_bound=0.6)
    assert max(queried) <= 0.6 + 1e-12
    assert sol["lambda_star"] <= 0.6 + 1e-12
    assert sol["bracketed"] is False and sol["converged_within_tol"] is False

    with pytest.raises(ValueError, match="Non-finite"):
        solve_kl_matched_lambda(lambda _l: float("nan"), target_kl=0.10)


def test_13_seed_blocked_gpu_schedule_eliminates_cross_card_confounding() -> None:
    """Astra 4.5 #13 + Claude P0-4: Every Qwen seed keeps all 5 core + P/E arms on the EXACT same card."""
    specs = build_step2_specs()
    assert all(s.max_steps == 625 for s in specs)
    sched = build_dual_stream_gpu_schedule(specs, num_cards=3)
    run_to_card: Dict[str, int] = {}
    for card_idx, streams in sched.items():
        for rid in streams["primary_kd_stream"] + streams["companion_ce_stream"]:
            run_to_card[rid] = card_idx
    assert len(run_to_card) == 26

    for sd in STEP2_CORE_SEEDS:
        qwen_seed_cards = {
            run_to_card[s.run_id]
            for s in specs
            if s.seed == sd and s.batch_group in ("STEP2_QWEN_CORE", "STEP2_QWEN_FACTORIAL")
        }
        assert len(qwen_seed_cards) == 1, f"Seed {sd} Qwen arms split across cards {qwen_seed_cards}!"

    for sd in (31001, 31002):
        olmo_seed_cards = {run_to_card[s.run_id] for s in specs if s.seed == sd and s.batch_group == "STEP2_OLMO2_REPL"}
        assert len(olmo_seed_cards) == 1, f"Seed {sd} OLMo arms split across cards {olmo_seed_cards}!"


def test_14_outcome_tree_hierarchical_tost_and_four_regime_2x2() -> None:
    """Astra 4.5 #14 + Claude P1-5/P1-6: Outcome II requires `R >= 0.50` & TOST equivalence; 2x2 distinguishes OR/AND/single/additive."""
    # 1. Four-regime 2x2 verification
    assert compute_two_by_two_prefix_eos_factorial([0.06, 0.08], [0.95, 0.96], [0.10, 0.12], [0.98, 0.99])["attribution"] == "predominantly_teacher_prefix_conditioning"
    assert compute_two_by_two_prefix_eos_factorial([0.06, 0.08], [0.10, 0.12], [0.95, 0.96], [0.98, 0.99])["attribution"] == "predominantly_terminal_eos_masking"
    assert compute_two_by_two_prefix_eos_factorial([0.06, 0.08], [0.95, 0.96], [0.94, 0.95], [0.98, 0.99])["attribution"] == "redundant_or_gate_either_fix_suffices"
    assert compute_two_by_two_prefix_eos_factorial([0.06, 0.08], [0.12, 0.14], [0.11, 0.13], [0.98, 0.99])["attribution"] == "synergistic_and_gate_both_fixes_required"
    assert compute_two_by_two_prefix_eos_factorial([0.06, 0.06], [0.52, 0.52], [0.52, 0.52], [0.98, 0.98])["attribution"] == "additive_dual_contribution"

    # 2. Outcome II rejected when `max_interface_recovery_ratio < 0.50`, accepted when `>= 0.50` and TOST 90% CI within +-2pp
    same_math = [[1.0] * 500 + [0.0] * 1100 for _ in range(3)]
    kc_gsm = [[1.0] * 1000 + [0.0] * 319 for _ in range(3)]
    kb_gsm = [[1.0] * 100 + [0.0] * 1219 for _ in range(3)]

    out_low_rec = evaluate_step2_outcome_tree(
        heldout_math_T_per_seed=same_math,
        heldout_math_R_per_seed=same_math,
        heldout_math_N_per_seed=same_math,
        gsm8k_self_term_Kchat_per_seed=kc_gsm,
        gsm8k_self_term_Kbare_per_seed=kb_gsm,
        max_interface_recovery_ratio=0.30,
    )
    assert out_low_rec["outcome"] != "Outcome_II_Primarily_Contract_And_Source_Data_Transfer"

    out_ii_ok = evaluate_step2_outcome_tree(
        heldout_math_T_per_seed=same_math,
        heldout_math_R_per_seed=same_math,
        heldout_math_N_per_seed=same_math,
        gsm8k_self_term_Kchat_per_seed=kc_gsm,
        gsm8k_self_term_Kbare_per_seed=kb_gsm,
        max_interface_recovery_ratio=0.72,
    )
    assert out_ii_ok["outcome"] == "Outcome_II_Primarily_Contract_And_Source_Data_Transfer"

    # Hierarchical bootstrap reflects inter-seed variance (wider CI than identical seeds)
    h_noisy = hierarchical_seed_item_bootstrap_diff(
        [[1.0] * 70 + [0.0] * 30, [1.0] * 40 + [0.0] * 60, [1.0] * 55 + [0.0] * 45],
        [[1.0] * 50 + [0.0] * 50] * 3,
    )
    assert h_noisy["ci_high"] - h_noisy["ci_low"] > 0.10


def test_15_blind_cohort_barrier_blocks_unfrozen_2d1_and_2d2_sidecar_audit() -> None:
    """Astra 4.5 #15: Sidecar must refuse `s2d1_*` and `s2d2_*` registered blind runs without verified freeze manifest."""
    with pytest.raises(RuntimeError, match="Blind-cohort barrier triggered"):
        enforce_blind_cohort_barrier_if_applicable(
            run_id="s2d1_qwen3_4b_skl_r16_lr2e-05_s42",
            model_path="/var/tmp/runs/s2d1_qwen3_4b_skl_r16_lr2e-05_s42",
            blind_freeze_json=None,
        )
    # Dual / conflicting adapter directories (`peft_lora_dir` + `bundle_dir_for_runtime`) MUST fail closed (`Astra P0-15`)!
    with pytest.raises(ValueError, match="Conflicting adapter arguments"):
        enforce_blind_cohort_barrier_if_applicable(
            run_id="innocent_run",
            model_path="Qwen/Qwen3-4B-Base",
            peft_lora_dir="/var/tmp/runs/s2d1_qwen3_4b_skl_r16_lr2e-05_s42",
            bundle_dir_for_runtime="/var/tmp/runs/innocent_bundle",
            blind_freeze_json=None,
        )
    # Blind PEFT path alone with innocent run_id MUST also be blocked!
    with pytest.raises(RuntimeError, match="Blind-cohort barrier triggered"):
        enforce_blind_cohort_barrier_if_applicable(
            run_id="innocent_alias",
            model_path="Qwen/Qwen3-4B-Base",
            peft_lora_dir="/var/tmp/runs/s2d1_qwen3_4b_skl_r16_lr2e-05_s42",
            blind_freeze_json=None,
        )
    # Non-blind Step-1 / Step-2 runs pass through cleanly
    enforce_blind_cohort_barrier_if_applicable(
        run_id="p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s31001",
        model_path="/var/tmp/runs/p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s31001",
        blind_freeze_json=None,
    )


def test_16_arm_n_math_first_row_hidden_math_order_and_eos_rate_guard() -> None:
    """Astra Round-2 P0-07 counterexamples: math row 0, hidden-math general before math, and EOS-rate mismatch rejection."""
    tok = _DummyByteUTF8Tokenizer()
    # Case A: First row is math, second row is hidden-math general, third row is math, fourth is clean general!
    aligned_t = [
        {"id": "gsm8k_train_0", "domain": "math", "prompt": "What is 2+2?", "response": "4", "teacher_finish_reason": "stop"},
        {"id": "magpie_align_1", "domain": "general", "task_category": "Math", "prompt": "Count coins.", "response": "12", "teacher_finish_reason": "stop"},
        {"id": "math_train_2", "domain": "math", "prompt": "Solve x=1", "response": "1", "teacher_finish_reason": "stop"},
        {"id": "openhermes_2_5_3", "domain": "general", "prompt": "Write a poem.", "response": "Roses are red.", "teacher_finish_reason": "stop"},
    ]
    cands_ok = [
        {"id": f"openhermes_2_5_{10 + i}", "domain": "general", "source": "openhermes_2_5", "prompt": f"Clean general {i}", "response": "4", "teacher_finish_reason": "stop"}
        for i in range(4)
    ]
    out_n, rep_n = build_non_math_replacement_corpus(
        aligned_t, cands_ok, student_tokenizer=tok, max_token_exposure_rel_diff=0.50, max_eos_rate_abs_diff=0.02
    )
    assert len(out_n) == 4
    assert rep_n["replaced_math_domain_rows"] == 2
    assert rep_n["replaced_hidden_math_in_general_code_rows"] == 1
    assert rep_n["retained_clean_non_math_rows"] == 1
    assert out_n[3]["id"] == "openhermes_2_5_3"

    # Case B: Natural-stop targets (`100%` stop) with ONLY length-truncated replacements (`0%` stop) MUST fail closed!
    cands_trunc = [
        {"id": f"openhermes_2_5_{30 + i}", "domain": "general", "source": "openhermes_2_5", "prompt": f"Trunc {i}", "response": "4", "teacher_finish_reason": "length"}
        for i in range(4)
    ]
    with pytest.raises(ValueError, match="natural-EOS rate mismatch"):
        build_non_math_replacement_corpus(
            aligned_t, cands_trunc, student_tokenizer=tok, max_token_exposure_rel_diff=0.50, max_eos_rate_abs_diff=0.02
        )


def test_17_paired_vector_id_reordering_disjoint_rejection_and_undefined_recovery() -> None:
    """Astra Round-2 P0-11 counterexamples: reversed R records yield [0,0] pp & Outcome II; disjoint IDs fail; None recovery != Outcome III."""
    ref_ids = [f"item_{i}" for i in range(1600)]
    t_scores = [1.0 if (i % 3 == 0) else 0.0 for i in range(1600)]
    # Reversed order of identical per-ID scores
    rev_ids = list(reversed(ref_ids))
    rev_scores = list(reversed(t_scores))

    canon_ids, t_aligned = _align_and_validate_paired_vector_by_id(
        ref_ids, t_scores, reference_ids=None, expected_count=1600, label="T"
    )
    _, r_aligned = _align_and_validate_paired_vector_by_id(
        rev_ids, rev_scores, reference_ids=canon_ids, expected_count=1600, label="R_reversed"
    )
    assert t_aligned == r_aligned

    # Disjoint IDs MUST raise ValueError!
    with pytest.raises(ValueError, match="ID set mismatch"):
        _align_and_validate_paired_vector_by_id(
            [f"other_{i}" for i in range(1600)], t_scores, reference_ids=canon_ids, expected_count=1600, label="R_disjoint"
        )

    kc_gsm = [[1.0] * 1000 + [0.0] * 319 for _ in range(3)]
    kb_gsm = [[1.0] * 100 + [0.0] * 1219 for _ in range(3)]
    out_rev = evaluate_step2_outcome_tree(
        heldout_math_T_per_seed=[t_aligned] * 3,
        heldout_math_R_per_seed=[r_aligned] * 3,
        heldout_math_N_per_seed=[r_aligned] * 3,
        gsm8k_self_term_Kchat_per_seed=kc_gsm,
        gsm8k_self_term_Kbare_per_seed=kb_gsm,
        max_interface_recovery_ratio=0.70,
        item_ids_math=canon_ids,
    )
    assert out_rev["T_minus_R_math1600"]["tost_90ci_low"] == pytest.approx(0.0)
    assert out_rev["T_minus_R_math1600"]["tost_90ci_high"] == pytest.approx(0.0)
    assert out_rev["outcome"] == "Outcome_II_Primarily_Contract_And_Source_Data_Transfer"

    # Undefined recovery (`max_interface_recovery_ratio=None`) with zero stopping gap MUST NOT produce false Outcome III!
    out_undef_rec = evaluate_step2_outcome_tree(
        heldout_math_T_per_seed=[t_aligned] * 3,
        heldout_math_R_per_seed=[r_aligned] * 3,
        heldout_math_N_per_seed=[r_aligned] * 3,
        gsm8k_self_term_Kchat_per_seed=kb_gsm,
        gsm8k_self_term_Kbare_per_seed=kb_gsm,
        max_interface_recovery_ratio=None,
    )
    assert out_undef_rec["outcome"] == "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping"


def test_18_strict_gate1a_embedded_response_leak_empty_box_and_addendum3_binding(tmp_path: Path) -> None:
    """Astra Round-2 P0-04, P0-05, P0-08, P0-14 & Addendum 3 SHA-256 implementation binding."""
    import threading

    # 1. Empty `\boxed{}` truthiness parity with frozen P0 (`"42 \boxed{}"` falls back to `"42"`)
    sc = score_math_p0_compatible_records(
        [{"id": "m_empty_box", "question": "6*7?", "answer": "42"}],
        [{"text": "#### 42 \\boxed{}", "token_ids": [1], "finish_reason": "stop", "stop_reason": None}],
    )
    assert sc[0]["correct"] == 1.0 and sc[0]["strict_boxed_correct"] == 0.0

    # 2. Empty Gate-1A Orig evidence record MUST be rejected!
    with pytest.raises(RuntimeError):
        validate_gate1a_report_strict({"all_same_card_aa_passed": True, "anchors": {"orig_qwen3_1p7b_base": {}}})

    # 3. 9-word math question embedded verbatim inside a probe `response` MUST be excluded from MATH-Heldout-1600!
    embedded_9word_q = "Find the unique positive prime divisor of ninety one."
    pool = [
        {
            "problem": f"Distinct synthetic combinatorics lattice question number {i} with parameter zeta_{i}.",
            "level": "Level 2",
            "solution": f"Answer is \\boxed{{{i + 5}}}.",
            "type": "Counting & Probability",
        }
        for i in range(6)
    ] + [
        {
            "problem": embedded_9word_q,
            "level": "Level 1",
            "solution": "Since 91 = 7 * 13, wait \\boxed{7}.",
            "type": "Number Theory",
        }
    ]
    probe_with_embedded = [
        {
            "prompt": "Give me an example number theory exercise.",
            "response": f"Sure! Try solving this exercise: {embedded_9word_q} Then check your work.",
        }
    ]
    h_dir = tmp_path / "held_emb"
    man = build_math_heldout_1600(
        pool,
        math500_items=[],
        gsm8k_test_items=[],
        audited_training_corpora=[],
        probe_items=probe_with_embedded,
        out_dir=h_dir,
        target_count=5,
        require_exact_500_math500_exclusions=False,
        corpus_digests={
            fn: hashlib.sha256(b"test").hexdigest()
            for fn in (
                "qwen3_step2_source_r.jsonl",
                "qwen3_step2_teacher_t.jsonl",
                "qwen3_step2_nonmath_n.jsonl",
                "olmo2_step2_source_r.jsonl",
                "olmo2_step2_teacher_t.jsonl",
                "qwen3_probe.jsonl",
                "olmo2_probe.jsonl",
            )
        },
    )
    selected_qs = [
        json.loads(ln)["question"]
        for ln in (h_dir / "math_heldout_1600_questions.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert embedded_9word_q not in selected_qs
    assert man["excluded_counts"]["ngram13_or_exact_overlap"] >= 1

    # Tampered downloaded corpus digest MUST be rejected by `verify_heldout_manifest_and_corpus_digests`
    d_dir = tmp_path / "data_d"
    d_dir.mkdir()
    for fn in man["audited_corpus_and_probe_sha256"]:
        (d_dir / fn).write_bytes(b"test")
    verify_heldout_manifest_and_corpus_digests(h_dir, d_dir)
    (d_dir / "qwen3_step2_source_r.jsonl").write_bytes(b"tampered!")
    with pytest.raises(RuntimeError, match="audited digest"):
        verify_heldout_manifest_and_corpus_digests(h_dir, d_dir)

    # 4. Warmup timeout MUST raise TimeoutError rather than silently admitting companion!
    lk = threading.Lock()
    with pytest.raises(TimeoutError):
        _wait_for_primary_steady_state(tmp_path, {"stalled_kd_run"}, lk, min_step=2, timeout_s=0.05, poll_s=0.01)

    # 5. Live repository `Addendum 3` 12-file cryptographic SHA-256 binding verification
    repo_root = Path(__file__).resolve().parents[1]
    bound = verify_addendum3_preregistration_binding(repo_root / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md", repo_root=repo_root)
    assert len(bound) == 12
    assert bound["neo_modern/eval_harness.py"] == FROZEN_EVAL_HARNESS_SHA256
    assert bound["neo_modern/data_pipeline.py"] == FROZEN_DATA_PIPELINE_SHA256


def test_19_astra_round3_all_counterexamples_closed(tmp_path: Path) -> None:
    """Astra Round-3 counterexamples: raw file SHA-256 parity, 15-char embedded response leak, non-native stop EOS, empty Gate-1A dicts, arbitrary spec_hash, and s31004 I/II boundary."""
    from safetensors.torch import save_file

    # 1. P0-08: 15-char normalized question `Simplify $(4a^2)^3$.` embedded inside a probe response MUST be excluded!
    short_15char_q = "Simplify $(4a^2)^3$."
    pool = [
        {
            "problem": f"Distinct synthetic geometry configuration index {i} with radius rho_{i}.",
            "level": "Level 2",
            "solution": f"Area equals \\boxed{{{i + 3}}}.",
            "type": "Geometry",
        }
        for i in range(6)
    ] + [
        {
            "problem": short_15char_q,
            "level": "Level 1",
            "solution": "We compute \\boxed{64a^6}.",
            "type": "Algebra",
        }
    ]
    h_dir = tmp_path / "held_15c"
    man = build_math_heldout_1600(
        pool,
        math500_items=[],
        gsm8k_test_items=[],
        audited_training_corpora=[],
        probe_items=[{"prompt": "Show an algebra warmup.", "response": f"Try this first: {short_15char_q} Answer is 64a^6."}],
        out_dir=h_dir,
        target_count=5,
        require_exact_500_math500_exclusions=False,
    )
    selected_qs = [
        json.loads(ln)["question"]
        for ln in (h_dir / "math_heldout_1600_questions.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert short_15char_q not in selected_qs
    assert man["excluded_counts"]["ngram13_or_exact_overlap"] >= 1

    # 2. P0-07: Non-native `teacher_stop_reason="\nQuestion:"` must be recognized as 0% native EOS (matching train_kd.py!) and rejected against 100% native-EOS targets!
    tok = _DummyByteUTF8Tokenizer()
    t_native = [
        {"id": "gsm8k_train_0", "domain": "math", "prompt": "What is 2+2?", "response": "4", "teacher_finish_reason": "stop", "teacher_stop_reason": None}
    ]
    n_non_native = [
        {
            "id": "openhermes_2_5_10",
            "domain": "general",
            "source": "openhermes_2_5",
            "prompt": "Say hi",
            "response": "4",
            "teacher_finish_reason": "stop",
            "teacher_stop_reason": "\nQuestion:",
        }
    ]
    with pytest.raises(ValueError, match="natural-EOS rate mismatch"):
        build_non_math_replacement_corpus(
            t_native, n_non_native, student_tokenizer=tok, max_token_exposure_rel_diff=0.50, max_eos_rate_abs_diff=0.02
        )

    # 3. P0-02/P0-05: Mandatory Gate-1A LoRA anchors with empty `{}` PyTorch/vLLM evidence dicts MUST be rejected!
    from neo_modern.tools.wave3_decisive_verification import CANONICAL_QWEN3_PROBE_SHA256
    import neo_modern.tools.run_post_review_campaign as _camp_t09

    _bound_t09 = verify_addendum3_preregistration_binding(
        Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
    )
    valid_aa = {"gate_1a_passed": True, "n_items": 500, "acc_a": 0.50, "acc_b": 0.50, "abs_acc_diff": 0.0, "correctness_flips": 0, "correctness_flip_rate": 0.0}
    empty_lora_g1a = {
        "all_same_card_aa_passed": True,
        "addendum_version": _camp_t09.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": _bound_t09,
        "frozen_hashes": {
            "eval_harness_sha256": FROZEN_EVAL_HARNESS_SHA256,
            "data_pipeline_sha256": FROZEN_DATA_PIPELINE_SHA256,
        },
        "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
        "probe_item_count": 64,
        "anchors": {
            "orig_qwen3_1p7b_base": {"same_card_aa_math500": valid_aa},
            "w3_g3_qwen3_1p7b_skl_r64_fixedalpha16_lr2e-05_mb4_s42": {
                "same_card_aa_math500": valid_aa,
                "pytorch_fp32_lora_vs_bf16_merged_probe": {},
                "vllm_merged_vs_runtime_lora_math500": {},
            },
            "w3_g3_qwen3_1p7b_skl_r64_gamma1_lr2p5e-06_mb4_s42": {
                "same_card_aa_math500": valid_aa,
                "pytorch_fp32_lora_vs_bf16_merged_probe": {},
                "vllm_merged_vs_runtime_lora_math500": {},
            },
            "w3_g3_qwen3_1p7b_skl_r64_gamma05_lr7p07e-06_mb4_s42": {
                "same_card_aa_math500": valid_aa,
                "pytorch_fp32_lora_vs_bf16_merged_probe": {},
                "vllm_merged_vs_runtime_lora_math500": {},
            },
        },
    }
    with pytest.raises(RuntimeError, match="empty or truncated PyTorch probe evidence"):
        validate_gate1a_report_strict(empty_lora_g1a)

    # Cached bundle with arbitrary wrong `spec_hash` for a registered run MUST be rejected!
    b_root = tmp_path / "bundles"
    rid_reg = "w3_g3_qwen3_1p7b_skl_r64_fixedalpha16_lr2e-05_mb4_s42"
    b_dir = b_root / rid_reg
    b_dir.mkdir(parents=True)
    w_p = b_dir / "adapter_weights.safetensors"
    save_file({"q_proj.lora_A.weight": torch.ones(4, 4)}, str(w_p))
    from neo_modern.eval_harness import compute_model_dir_weights_sha256

    (b_dir / "adapter_meta.json").write_text(
        json.dumps(
            {
                "run_id": rid_reg,
                "weights_sha256": compute_model_dir_weights_sha256(w_p),
                "spec_hash": "arbitrary_forged_nonempty_hash",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="registered wave3 spec_hash"):
        _pull_vaulted_bundle(rid_reg, b_root, api=None, tok="dummy", remote_files=set())

    # 4. P0-06: `_verify_625_step_train_manifest` accepts raw JSONL file SHA-256 (matching `train_kd.py:1787`) and rejects canonical parsed-array SHA!
    sp_t = build_step2_specs()[0]
    runs_d = tmp_path / "runs_p006"
    r_d = runs_d / sp_t.run_id
    r_d.mkdir(parents=True)
    ds_file = tmp_path / "raw_ds.jsonl"
    ds_file.write_text('{"id":"1","prompt":"p","response":"r"}\n', encoding="utf-8")
    raw_file_sha = hashlib.sha256(ds_file.read_bytes()).hexdigest()
    from neo_modern.data_pipeline import _canonical_hash

    wrong_canon_sha = _canonical_hash([json.loads(ln) for ln in ds_file.read_text(encoding="utf-8").splitlines() if ln.strip()])
    assert raw_file_sha != wrong_canon_sha

    probe_sha = hashlib.sha256(b"probe").hexdigest()
    w_f = r_d / "adapter_weights.safetensors"
    save_file({"q_proj.lora_A.weight": torch.ones(4, 4)}, str(w_f))
    w_sha = compute_model_dir_weights_sha256(w_f)
    pt_f = r_d / "probe_trace.jsonl"
    pt_f.write_text(
        "\n".join(json.dumps({"run_id": sp_t.run_id, "step": st, "probe/ce": 1.2}) for st in (0, 100, 200, 300, 400, 500, 600, 625)) + "\n",
        encoding="utf-8",
    )
    pt_sha = hashlib.sha256(pt_f.read_bytes()).hexdigest()
    th_dummy = "0123456789abcdef"
    (r_d / "adapter_meta.json").write_text(
        json.dumps(
            {
                "run_id": sp_t.run_id,
                "is_lora": True,
                "weights_file": "adapter_weights.safetensors",
                "weights_sha256": w_sha,
                "spec_hash": sp_t.spec_hash,
                "training_hash": th_dummy,
                "dataset_sha256": raw_file_sha,
                "probe_sha256": probe_sha,
                "probe_trace_sha256": pt_sha,
            }
        ),
        encoding="utf-8",
    )
    man_doc = {
        "run_id": sp_t.run_id,
        "spec_hash": sp_t.spec_hash,
        "training_hash": th_dummy,
        "target_steps": 625,
        "completed_steps": 625,
        "world_size": 1,
        "samples_consumed": 10000,
        "effective_supervised_tokens": 512000,
        "dataset_sha256": raw_file_sha,
        "probe_sha256": probe_sha,
        "probe_trace_sha256": pt_sha,
        "weights_sha256": w_sha,
        "config": {"per_device_batch_size": 4, "grad_accum_steps": 4, "eval_probe_every": 100},
    }
    (r_d / "train_manifest.json").write_text(json.dumps(man_doc), encoding="utf-8")
    (r_d / "TRAIN_DONE.json").write_text(
        json.dumps(
            {
                "status": "train_completed",
                "run_id": sp_t.run_id,
                "spec_hash": sp_t.spec_hash,
                "training_hash": th_dummy,
                "dataset_sha256": raw_file_sha,
                "probe_sha256": probe_sha,
                "probe_trace_sha256": pt_sha,
                "target_steps": 625,
                "completed_steps": 625,
                "weights_sha256": w_sha,
                "provenance": {
                    "spec_hash": sp_t.spec_hash,
                    "training_hash": th_dummy,
                    "dataset_sha256": raw_file_sha,
                    "probe_sha256": probe_sha,
                    "probe_trace_sha256": pt_sha,
                    "target_steps": 625,
                    "weights_sha256": w_sha,
                },
            }
        ),
        encoding="utf-8",
    )
    _verify_625_step_train_manifest(r_d, sp_t.spec_hash, probe_sha, expected_dataset_sha=raw_file_sha)
    with pytest.raises(RuntimeError, match="dataset_sha256 mismatch"):
        _verify_625_step_train_manifest(r_d, sp_t.spec_hash, probe_sha, expected_dataset_sha=wrong_canon_sha)

    # 5. Addendum 3 §2.3: Extreme negative `T - R = -56.19 pp` is strictly ineligible for s31004, while `+2.4 pp` I/II boundary IS eligible!
    bad_undecided = {
        "outcome": "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping",
        "seed_ids": [31001, 31002, 31003],
        "Kchat_minus_Kbare_selfterm_gsm8k": {"diff": 0.65, "per_seed_diffs": [0.64, 0.65, 0.66], "holm_p_value": 0.001},
        "T_minus_R_math1600": {"diff": -0.5619, "per_seed_diffs": [-0.55, -0.56, -0.57], "holm_p_value": 0.001},
    }
    good_boundary_undecided = {
        "outcome": "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping",
        "seed_ids": [31001, 31002, 31003],
        "Kchat_minus_Kbare_selfterm_gsm8k": {"diff": 0.65, "per_seed_diffs": [0.64, 0.65, 0.66], "holm_p_value": 0.001},
        "T_minus_R_math1600": {
            "diff": 0.024,
            "per_seed_diffs": [0.02, 0.025, 0.027],
            "ci_low": -0.002,
            "ci_high": 0.052,
            "holm_p_value": 0.08,
            "tost_margin": 0.02,
            "tost_90ci_low": 0.001,
            "tost_90ci_high": 0.045,
            "tost_equivalent_90ci": False,
        },
    }
    assert is_eligible_for_one_time_31004_extension(bad_undecided) is False
    assert is_eligible_for_one_time_31004_extension(good_boundary_undecided) is True


_CACHED_R13_STEP2_ASSETS: Optional[Tuple[Dict[str, bytes], Dict[str, str]]] = None


def _get_cached_r13_step2_assets() -> Tuple[Dict[str, bytes], Dict[str, str]]:
    """Build & cache once per pytest session: authentic 10,000-row paired Step-2 corpora + 64-row probes + full `.meta.json` (`Astra R13-4/R13-5`)."""
    global _CACHED_R13_STEP2_ASSETS
    if _CACHED_R13_STEP2_ASSETS is not None:
        return _CACHED_R13_STEP2_ASSETS
    import hashlib
    from neo_modern.data_pipeline import _canonical_hash
    from neo_modern.step2_supervision_matrix import FROZEN_TEACHER_DECODING_CONFIG, R_GENERATOR_ID

    asset_bytes: Dict[str, bytes] = {}
    audited_shas: Dict[str, str] = {}

    def _emit_corpus(rel_prefix: str, fn: str, dtag: str, gmod: str, tfam: str, rows: List[Dict[str, Any]], *, ptag: Optional[str] = None) -> None:
        raw_b = ("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n").encode("utf-8")
        meta_obj: Dict[str, Any] = {
            "dataset_tag": dtag,
            "generator_model": gmod,
            "tokenizer_family": tfam,
            "num_examples": len(rows),
            "total_records": len(rows),
            "prompt_ids_sha256": _canonical_hash([r["id"] for r in rows]),
            "responses_sha256": _canonical_hash([r["response"] for r in rows]),
            "dataset_sha256": _canonical_hash(rows),
            "teacher_decoding_config": dict(FROZEN_TEACHER_DECODING_CONFIG),
        }
        if ptag is not None:
            meta_obj["probe_tag"] = ptag
        meta_b = (json.dumps(meta_obj) + "\n").encode("utf-8")
        asset_bytes[f"{rel_prefix}/{fn}"] = raw_b
        asset_bytes[f"{rel_prefix}/{fn}.meta.json"] = meta_b
        audited_shas[fn] = hashlib.sha256(raw_b).hexdigest()

    q_r_rows = [{"id": f"qp_{i}", "domain": "general", "prompt": f"Qwen prompt {i}", "response": f"Source ground truth {i}"} for i in range(10000)]
    q_t_rows = [{"id": f"qp_{i}", "domain": "general", "prompt": f"Qwen prompt {i}", "response": f"Qwen teacher trajectory {i}"} for i in range(10000)]
    q_n_rows = [{"id": f"qn_{i}", "domain": "general", "prompt": f"Qwen nonmath {i}", "response": f"Qwen nonmath trajectory {i}"} for i in range(10000)]
    o_r_rows = [{"id": f"op_{i}", "domain": "general", "prompt": f"OLMo prompt {i}", "response": f"OLMo source truth {i}"} for i in range(10000)]
    o_t_rows = [{"id": f"op_{i}", "domain": "general", "prompt": f"OLMo prompt {i}", "response": f"OLMo teacher trajectory {i}"} for i in range(10000)]
    q_pr_rows = [{"id": f"qpr_{i}", "domain": "general", "prompt": f"QProbe {i}", "response": f"QProbeResp {i}"} for i in range(64)]
    o_pr_rows = [{"id": f"opr_{i}", "domain": "general", "prompt": f"OProbe {i}", "response": f"OProbeResp {i}"} for i in range(64)]

    _emit_corpus("llm_neo_stage2_2027/step2_corpora", "qwen3_step2_source_r.jsonl", "qwen3_step2_source_r", R_GENERATOR_ID, "qwen3", q_r_rows)
    _emit_corpus("llm_neo_stage2_2027/step2_corpora", "qwen3_step2_teacher_t.jsonl", "qwen3_step2_teacher_t", "Qwen/Qwen3-8B", "qwen3", q_t_rows)
    _emit_corpus("llm_neo_stage2_2027/step2_corpora", "qwen3_step2_nonmath_n.jsonl", "qwen3_step2_nonmath_n", "Qwen/Qwen3-8B", "qwen3", q_n_rows)
    _emit_corpus("llm_neo_stage2_2027/step2_corpora", "olmo2_step2_source_r.jsonl", "olmo2_step2_source_r", R_GENERATOR_ID, "olmo2", o_r_rows)
    _emit_corpus("llm_neo_stage2_2027/step2_corpora", "olmo2_step2_teacher_t.jsonl", "olmo2_step2_teacher_t", "allenai/OLMo-2-1124-7B-Instruct", "olmo2", o_t_rows)
    _emit_corpus("llm_neo_stage2_2027/data_cache", "qwen3_probe.jsonl", "qwen3_8b_10k", "Qwen/Qwen3-8B", "qwen3", q_pr_rows, ptag="qwen3_probe")
    _emit_corpus("llm_neo_stage2_2027/data_cache", "olmo2_probe.jsonl", "olmo2_7b_10k", "allenai/OLMo-2-1124-7B-Instruct", "olmo2", o_pr_rows, ptag="olmo2_probe")

    _CACHED_R13_STEP2_ASSETS = (asset_bytes, audited_shas)
    return _CACHED_R13_STEP2_ASSETS


_CACHED_SYNTH_P0_PAIRED_GZ: Optional[bytes] = None


def _get_cached_synth_p0_paired_gz() -> Tuple[bytes, Dict[str, Any]]:
    global _CACHED_SYNTH_P0_PAIRED_GZ
    import neo_modern.orchestrator as _orch_gz

    cnts = _orch_gz.CANONICAL_BENCHMARK_ITEM_COUNTS
    benches = {bn: {"accuracy": 1.0, "n_items": cnts[bn]} for bn in _orch_gz.CORE6_BENCHMARK_NAMES}
    if _CACHED_SYNTH_P0_PAIRED_GZ is None:
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb") as gzf:
            for bn in _orch_gz.CORE6_BENCHMARK_NAMES:
                n_it = cnts[bn] if bn in ("mmlu", "gsm8k", "humaneval_plus") else cnts[bn]
                for idx in range(n_it):
                    iid = f"HumanEval/{idx}" if bn == "humaneval_plus" else f"{bn}_{idx}"
                    gzf.write((json.dumps({"benchmark": bn, "id": iid, "correct": 1.0, "exec_status": "passed"}) + "\n").encode("utf-8"))
        _CACHED_SYNTH_P0_PAIRED_GZ = buf.getvalue()
    return _CACHED_SYNTH_P0_PAIRED_GZ, benches


def _inject_r9_mandatory_store_fields(
    st_dict: Dict[str, Any],
    *,
    math_ids: List[str],
    gsm_ids: List[str],
    hq_sha: str,
    ha_sha: str,
    s31001_gpu_name: str,
    s31001_gpu_uuid: str,
    olmo_nat_cnt: int = 1200,
    olmo_fa_cnt: int = 590,
    bytes_dict: Optional[Dict[str, bytes]] = None,
) -> None:
    """Populate mandatory R9..R13 sidecar/termination/MCQ/solver/GPU/Heldout-manifest fields consistently across synthetic HF store fixtures."""
    import hashlib
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.data_pipeline import _canonical_hash

    canon_gsm = [f"gsm8k_{i}" for i in range(1319)]
    # Build cryptographically authenticated 1,600-item `MATH-Heldout-1600` questions/answers/manifest (`Astra R10-6/R13-4/R13-5`)!
    q_jsonl_b = (
        "\n".join(json.dumps({"id": mid, "question": f"Heldout math problem {mid}"}) for mid in math_ids) + "\n"
    ).encode("utf-8")
    a_jsonl_b = (
        "\n".join(json.dumps({"id": mid, "answer": "42", "normalized_answer": "42"}) for mid in math_ids) + "\n"
    ).encode("utf-8")
    eff_hq_sha = hashlib.sha256(q_jsonl_b).hexdigest()
    eff_ha_sha = hashlib.sha256(a_jsonl_b).hexdigest()
    eff_hgold_sha = _canonical_hash({str(mid).strip(): "42" for mid in math_ids})
    cached_asset_bytes, syn_audited_digests = _get_cached_r13_step2_assets()
    if bytes_dict is not None:
        bytes_dict["llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_questions.jsonl"] = q_jsonl_b
        bytes_dict["llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_answers.jsonl"] = a_jsonl_b
        for _rel_ab, _raw_ab in cached_asset_bytes.items():
            bytes_dict[_rel_ab] = _raw_ab
    hman_doc = {
        "benchmark_name": "MATH-Heldout-1600",
        "target_count": 1600,
        "questions_sha256": eff_hq_sha,
        "answers_sha256": eff_ha_sha,
        "selected_ids_sha256": _canonical_hash(list(math_ids)),
        "audited_corpus_and_probe_sha256": dict(syn_audited_digests),
    }
    hman_doc["manifest_body_sha256"] = _canonical_hash(hman_doc)
    st_dict["llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_manifest.json"] = hman_doc

    orig_qwen_am_k = f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"
    if orig_qwen_am_k in st_dict and isinstance(st_dict[orig_qwen_am_k], dict):
        o_qw_ts = st_dict[orig_qwen_am_k].setdefault("three_scores_summary", {})
        o_qw_ts.setdefault("gsm8k_first_answer_acc", 900 / 1319.0)
        o_qw_ts.setdefault("gsm8k_self_terminated_acc", 900 / 1319.0)
        o_qw_ts.setdefault("gsm8k_natural_eos_before_delim", 1200 / 1319.0)
        st_dict.setdefault(
            f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_qwen3_1p7b_base.json",
            [
                {
                    "id": canon_gsm[i],
                    "first_answer_correct": (1.0 if i < 900 else 0.0),
                    "final_natural_eos": (i < 1200),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= 1200),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if i < 900 else 0.0),
                }
                for i in range(1319)
            ],
        )

    olmo_st_cnt = min(olmo_nat_cnt, olmo_fa_cnt)
    olmo_en = (olmo_nat_cnt * 5) >= (1319 * 4)
    olmo_pre_doc = {
        "model": "allenai/OLMo-2-0425-1B",
        "gsm8k_natural_eos_before_delim": olmo_nat_cnt / 1319.0,
        "gsm8k_first_answer_acc": olmo_fa_cnt / 1319.0,
        "gsm8k_self_terminated_acc": olmo_st_cnt / 1319.0,
        "threshold": 0.80,
        "olmo2_replication_enabled": olmo_en,
        "audit_protocol_hash": "proto_olmo",
        "evaluated_utc": "2026-12-17T00:00:00Z",
    }
    olmo_pre_doc["precondition_sha256"] = _canonical_hash(olmo_pre_doc)
    st_dict["llm_neo_stage2_2027/step2_corpora/olmo2_orig_precondition.json"] = olmo_pre_doc
    st_dict[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json"] = {
        "run_id": "orig_olmo2_0425_1b",
        "model_path": "allenai/OLMo-2-0425-1B",
        "peft_lora_dir": None,
        "bundle_dir_for_runtime": None,
        "protocol_hash": "proto_olmo",
        "three_scores_summary": {
            "gsm8k_natural_eos_before_delim": olmo_nat_cnt / 1319.0,
            "gsm8k_first_answer_acc": olmo_fa_cnt / 1319.0,
            "gsm8k_self_terminated_acc": olmo_st_cnt / 1319.0,
        },
        "gates": {
            "gsm8k_termination_1b": {
                "benchmark": "gsm8k",
                "protocol": "eos_only_no_external_stops",
                "n_items": 1319,
                "first_answer_accuracy": olmo_fa_cnt / 1319.0,
                "self_terminated_accuracy": olmo_st_cnt / 1319.0,
                "natural_eos_before_next_question_rate": olmo_nat_cnt / 1319.0,
                "continued_into_new_question_rate": 0.0,
                "final_natural_eos_rate": olmo_nat_cnt / 1319.0,
                "cap_exhaustion_rate": (1319 - olmo_nat_cnt) / 1319.0,
            }
        },
    }
    st_dict[f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json"] = [
        {
            "id": canon_gsm[i],
            "first_answer_correct": (1.0 if i < olmo_fa_cnt else 0.0),
            "final_natural_eos": (i < olmo_nat_cnt),
            "continued_into_new_question": False,
            "hit_delimiter": None,
            "cap_exhausted": (i >= olmo_nat_cnt),
            "natural_eos_before_next_question": (i < olmo_nat_cnt),
            "self_terminated_correct": (1.0 if (i < olmo_fa_cnt and i < olmo_nat_cnt) else 0.0),
        }
        for i in range(1319)
    ]

    from neo_modern.step2_supervision_matrix import build_dual_stream_gpu_schedule, build_step2_specs

    # Auto-populate missing `STEP2_SHARD_*_DONE.json` and `W_lambda` docs for compact pre-CAS fixtures (such as `test_21` `cas_store`)
    if not any("STEP2_SHARD_" in k_s and k_s.endswith("_DONE.json") for k_s in st_dict):
        _has_olmo_st = any("p2_olmo2_1b_" in k_s for k_s in st_dict)
        _specs_st = build_step2_specs(include_olmo2=_has_olmo_st)
        _sched_st = build_dual_stream_gpu_schedule(_specs_st, num_cards=3)
        _bound_st = camp.verify_addendum3_preregistration_binding(
            Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
        )
        for _c_i, _str_i in _sched_st.items():
            st_dict[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{_c_i}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": _bound_st,
                "runs_completed": _str_i["primary_kd_stream"] + _str_i["companion_ce_stream"],
            }
    for _sd_def in (31001, 31002):
        _wk_def = f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{_sd_def}.json"
        _kc_def = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{_sd_def}"
        _kb_def = f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{_sd_def}"
        if _wk_def not in st_dict and f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_kc_def}.json" in st_dict:
            _w_rid_def = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{_sd_def}"
            _kc_am_def = st_dict[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_kc_def}.json"]
            _sd_gpu_def = ((_kc_am_def.get("hardware_and_stack") or {}).get("assigned_physical_gpu")) or {
                "name": s31001_gpu_name,
                "uuid": s31001_gpu_uuid,
            }
            _kb_st_def = float(((st_dict.get(f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_kb_def}.json") or {}).get("three_scores_summary") or {}).get("gsm8k_self_terminated_acc", 100 / 1319.0))
            st_dict[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_w_rid_def}.json"] = {
                "run_id": _w_rid_def,
                "weights_sha256": "e" * 64,
                "hardware_and_stack": {"assigned_physical_gpu": dict(_sd_gpu_def)},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": 950 / 1319.0,
                    "gsm8k_self_terminated_acc": 950 / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                    "mmlu_raw_r0_acc": 1200 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1200 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {"contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": 700 / 1600.0}},
                    "five_bucket_position_kl_1c": {"scalar_kl_full_vocab": 0.199},
                },
            }
            st_dict[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{_w_rid_def}.json"] = {
                "run_id": _w_rid_def,
                "ids": list(math_ids),
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
            }
            st_dict[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{_w_rid_def}.json"] = [
                {
                    "id": canon_gsm[i],
                    "first_answer_correct": (1.0 if i < 950 else 0.0),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if i < 950 else 0.0),
                }
                for i in range(1319)
            ]
            st_dict[_wk_def] = {
                "run_id": _w_rid_def,
                "seed": _sd_def,
                "kl_match_status": "matched",
                "source_kbare_run_id": _kb_def,
                "source_kchat_run_id": _kc_def,
                "kbare_calibration_kl": 0.200,
                "kbare_verification_kl": 0.200,
                "solver_result": {"lambda_star": 0.875, "achieved_calibration_kl": 0.199},
                "lambda_star": 0.875,
                "kchat_lambda_verification_kl": 0.199,
                "verification_relative_error": 0.005,
                "verification_within_5pct": True,
                "w_lambda_gsm8k_natural_eos": 1200 / 1319.0,
                "w_lambda_gsm8k_self_terminated_acc": 950 / 1319.0,
                "kbare_gsm8k_self_terminated_acc": _kb_st_def,
                "self_terminated_advantage_over_kbare": (950 / 1319.0) - _kb_st_def,
                "exported_weights_sha256": "e" * 64,
                "dose_response_curve": (
                    [
                        {
                            "lambda": _xl,
                            "run_id": _xrid,
                            "scalar_kl": (0.0 if _xl == 0.0 else (0.199 if _xrid == _w_rid_def else 0.15)),
                            "gsm8k_natural_eos_before_delim": (1200 / 1319.0 if _xrid == _w_rid_def else float((_kc_am_def.get("three_scores_summary") or {}).get("gsm8k_natural_eos_before_delim", 1100 / 1319.0))),
                            "gsm8k_self_terminated_acc": (950 / 1319.0 if _xrid == _w_rid_def else float((_kc_am_def.get("three_scores_summary") or {}).get("gsm8k_self_terminated_acc", 1100 / 1319.0))),
                            "heldout1600_fair_first_acc": (700 / 1600.0 if _xrid != _kc_def else float((((_kc_am_def.get("gates") or {}).get("math_heldout_1600") or {}).get("contract_fair_concise_boxed_eos_only") or {}).get("first_answer_accuracy", 738 / 1600.0))),
                        }
                        for _xl, _xrid in (
                            (0.0, "p2_qwen3_1p7b_armKchat_doselam0p0_s31001"),
                            (0.25, "p2_qwen3_1p7b_armKchat_doselam0p25_s31001"),
                            (0.50, "p2_qwen3_1p7b_armKchat_doselam0p5_s31001"),
                            (0.75, "p2_qwen3_1p7b_armKchat_doselam0p75_s31001"),
                            (0.875, _w_rid_def),
                            (1.0, _kc_def),
                            (1.25, "p2_qwen3_1p7b_armKchat_doselam1p25_s31001"),
                        )
                    ]
                    if _sd_def == 31001
                    else []
                ),
            }

    for sd in (31001, 31002):
        wk = f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"
        if wk in st_dict:
            st_dict[wk]["probe_sha256"] = camp.CANONICAL_QWEN3_PROBE_SHA256
            st_dict[wk]["calibration_probe_ids"] = list(camp.CANONICAL_QWEN3_CALIBRATION_PROBE_IDS)
            st_dict[wk]["verification_probe_ids"] = list(camp.CANONICAL_QWEN3_VERIFICATION_PROBE_IDS)
            st_dict[wk].setdefault("calibration_non_mcq_tokens", 1600)
            st_dict[wk].setdefault("verification_non_mcq_tokens", 1600)
            sol_w = st_dict[wk].get("solver_result")
            if isinstance(sol_w, dict):
                from fractions import Fraction as _FracR11
                from neo_modern.step2_supervision_matrix import solve_kl_matched_lambda as _solve_r12

                kb_c = float(st_dict[wk].get("kbare_calibration_kl", 0.200))
                lam_c = float(sol_w.get("lambda_star", st_dict[wk].get("lambda_star", 0.90)))
                ach_c = float(sol_w.get("achieved_calibration_kl", kb_c))
                _, _, ok_tol_w = camp.exact_kl_relative_error_and_within_tol(ach_c, kb_c, tol_fraction=_FracR11(1, 200))
                if lam_c == 0.0:
                    _fn_w = lambda _l: 0.0 if _l == 0.0 else (kb_c * 3.0)
                elif lam_c == 1.0:
                    _fn_w = (lambda _l: ach_c * _l) if ok_tol_w else (lambda _l: 0.0 if _l == 0.0 else (ach_c if _l == 1.0 else ach_c * 0.8))
                elif lam_c == 1.25:
                    _fn_w = lambda _l: ach_c * (_l / 1.25)
                else:
                    _d_lam = 0.9375 if abs(lam_c - 0.9375) < 1e-6 else 0.875
                    _fn_w = (
                        (lambda _l, _dl=_d_lam: ach_c * (_l / _dl))
                        if ok_tol_w
                        else (
                            lambda _l, _dl=_d_lam: 0.0
                            if _l == 0.0
                            else (kb_c * 1.25 if _l >= 1.0 else (ach_c if abs(_l - _dl) < 1e-9 else (ach_c * 0.9 if _l < _dl else kb_c * 1.25)))
                        )
                    )
                _gen_sol = _solve_r12(_fn_w, target_kl=kb_c, rel_tol=0.005, upper_bound=1.25)
                st_dict[wk]["solver_result"] = dict(_gen_sol)
                st_dict[wk]["lambda_star"] = float(_gen_sol["lambda_star"])
                if float(_gen_sol["lambda_star"]) == 0.0:
                    st_dict[wk]["kchat_lambda_verification_kl"] = 0.0
                    _, _vrel0, _vok0 = camp.exact_kl_relative_error_and_within_tol(0.0, float(st_dict[wk].get("kbare_verification_kl", 0.200)))
                    st_dict[wk]["verification_relative_error"] = _vrel0
                    st_dict[wk]["verification_within_5pct"] = _vok0
            _w_rid_expected = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
            _w_am_k = f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_w_rid_expected}.json"
            _ncal_i = int(st_dict[wk]["calibration_non_mcq_tokens"])
            _nver_i = int(st_dict[wk]["verification_non_mcq_tokens"])
            _non_mcq_tot_i = _ncal_i + _nver_i
            _tot_tok_i = _non_mcq_tot_i + 64
            _bcnts_std = {
                "mcq_label": 64,
                "math_final_boxed": 320,
                "math_derivation_body": 1280,
                "general_code_body": 1280,
                "terminal_eos_fence_delim": _non_mcq_tot_i - 2880,
            }
            if _w_am_k in st_dict and isinstance(st_dict[_w_am_k], dict):
                _ach_i = float((st_dict[wk].get("solver_result") or {}).get("achieved_calibration_kl", 0.199))
                _ver_i = float(st_dict[wk].get("kchat_lambda_verification_kl", _ach_i))
                _non_mcq_kl = ((_ncal_i * _ach_i) + (_nver_i * _ver_i)) / float(_non_mcq_tot_i)
                _fb_w = st_dict[_w_am_k].setdefault("gates", {}).setdefault("five_bucket_position_kl_1c", {})
                _fb_w["non_mcq_total_tokens"] = _non_mcq_tot_i
                _fb_w["total_tokens"] = _tot_tok_i
                _fb_w["calibration_non_mcq_tokens"] = _ncal_i
                _fb_w["verification_non_mcq_tokens"] = _nver_i
                _fb_w["calibration_half_kl_full_vocab"] = (0.0 if float(st_dict[wk]["lambda_star"]) == 0.0 else _ach_i)
                _fb_w["verification_half_kl_full_vocab"] = (0.0 if float(st_dict[wk]["lambda_star"]) == 0.0 else _ver_i)
                if float(st_dict[wk]["lambda_star"]) == 0.0:
                    _non_mcq_kl = 0.0
                    _fb_w["scalar_kl_top64_tail"] = 0.0
                    _fb_w["historical_non_mcq_probe_kl_top64_tail"] = 0.0
                    _fb_w["bucket_kl_top64_tail"] = {b_k: 0.0 for b_k in _bcnts_std}
                _fb_w["historical_non_mcq_probe_kl_full_vocab"] = _non_mcq_kl
                _min_sc = (_non_mcq_kl * float(_non_mcq_tot_i)) / float(_tot_tok_i)
                _sc_kl_val = (
                    0.0
                    if float(st_dict[wk]["lambda_star"]) == 0.0
                    else max(float(_fb_w.get("scalar_kl_full_vocab", _non_mcq_kl)), _min_sc)
                )
                _fb_w["scalar_kl_full_vocab"] = _sc_kl_val
                _mcq_kl_val = max(0.0, ((_sc_kl_val * float(_tot_tok_i)) - (_non_mcq_kl * float(_non_mcq_tot_i))) / 64.0)
                _fb_w["bucket_counts"] = dict(_bcnts_std)
                _fb_w["bucket_kl_full_vocab"] = {
                    "mcq_label": _mcq_kl_val,
                    "math_final_boxed": _non_mcq_kl,
                    "math_derivation_body": _non_mcq_kl,
                    "general_code_body": _non_mcq_kl,
                    "terminal_eos_fence_delim": _non_mcq_kl,
                }
                _fb_w.setdefault("terminal_eos_vs_top_continuation_log_odds_median_stu", 2.5)
                st_dict[_w_am_k].setdefault("three_scores_summary", {}).setdefault("mmlu_raw_r0_acc", 1200 / 2000.0)
                st_dict[_w_am_k]["three_scores_summary"].setdefault("mmlu_contract_fair_semantic_acc", 1200 / 2000.0)
                _orig_mcq_src = st_dict.get(f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json")
                if isinstance(_orig_mcq_src, dict):
                    st_dict.setdefault(f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{_w_rid_expected}.json", json.loads(json.dumps(_orig_mcq_src)))
                else:
                    st_dict.setdefault(
                        f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{_w_rid_expected}.json",
                        {"mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]},
                    )
                _he_w_ids = [f"HumanEval/{i}" for i in range(164)]
                st_dict.setdefault(
                    f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{_w_rid_expected}.json",
                    {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": _he_w_ids, "per_item_scores": [1.0 if i < 92 else 0.0 for i in range(164)]},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": _he_w_ids, "per_item_scores": [1.0 if i < 96 else 0.0 for i in range(164)]},
                        }
                    },
                )
            _kb_rid_sd = f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}"
            _kb_am_k = f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_kb_rid_sd}.json"
            if _kb_am_k in st_dict and isinstance(st_dict[_kb_am_k], dict):
                _kbc_i = float(st_dict[wk].get("kbare_calibration_kl", 0.200))
                _kbv_i = float(st_dict[wk].get("kbare_verification_kl", 0.200))
                _kb_non_mcq_kl = ((_ncal_i * _kbc_i) + (_nver_i * _kbv_i)) / float(_non_mcq_tot_i)
                _fb_kb = st_dict[_kb_am_k].setdefault("gates", {}).setdefault("five_bucket_position_kl_1c", {})
                _fb_kb["non_mcq_total_tokens"] = _non_mcq_tot_i
                _fb_kb["total_tokens"] = _tot_tok_i
                _fb_kb["calibration_non_mcq_tokens"] = _ncal_i
                _fb_kb["verification_non_mcq_tokens"] = _nver_i
                _fb_kb["calibration_half_kl_full_vocab"] = _kbc_i
                _fb_kb["verification_half_kl_full_vocab"] = _kbv_i
                _fb_kb["historical_non_mcq_probe_kl_full_vocab"] = _kb_non_mcq_kl
                _fb_kb["scalar_kl_full_vocab"] = _kb_non_mcq_kl
                _fb_kb["bucket_counts"] = dict(_bcnts_std)
                _fb_kb["bucket_kl_full_vocab"] = {b_k: _kb_non_mcq_kl for b_k in _bcnts_std}
                _fb_kb.setdefault("terminal_eos_vs_top_continuation_log_odds_median_stu", -1.5)
            _kc_rid_sd_all = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
            _kc_am_k_all = f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_kc_rid_sd_all}.json"
            if _kc_am_k_all in st_dict and isinstance(st_dict[_kc_am_k_all], dict):
                _tr_lam1 = next(
                    (float(_tp[1]) for _tp in ((st_dict[wk].get("solver_result") or {}).get("search_trace") or ()) if isinstance(_tp, (list, tuple)) and len(_tp) == 2 and abs(float(_tp[0]) - 1.0) <= 1e-12),
                    None,
                )
                _fb_kc_all = st_dict[_kc_am_k_all].setdefault("gates", {}).setdefault("five_bucket_position_kl_1c", {})
                _kc_cal_v = float(_tr_lam1 if _tr_lam1 is not None else _fb_kc_all.get("scalar_kl_full_vocab", 0.15))
                _kc_ver_v = float(_fb_kc_all.get("verification_half_kl_full_vocab", _kc_cal_v))
                _kc_hist_v = ((_ncal_i * _kc_cal_v) + (_nver_i * _kc_ver_v)) / float(_non_mcq_tot_i)
                _fb_kc_all["non_mcq_total_tokens"] = _non_mcq_tot_i
                _fb_kc_all["total_tokens"] = _tot_tok_i
                _fb_kc_all["calibration_non_mcq_tokens"] = _ncal_i
                _fb_kc_all["verification_non_mcq_tokens"] = _nver_i
                _fb_kc_all["calibration_half_kl_full_vocab"] = _kc_cal_v
                _fb_kc_all["verification_half_kl_full_vocab"] = _kc_ver_v
                _fb_kc_all["historical_non_mcq_probe_kl_full_vocab"] = _kc_hist_v
                _fb_kc_all["scalar_kl_full_vocab"] = _kc_hist_v
                _fb_kc_all["bucket_counts"] = dict(_bcnts_std)
                _fb_kc_all["bucket_kl_full_vocab"] = {b_k: _kc_hist_v for b_k in _bcnts_std}
                _fb_kc_all.setdefault("terminal_eos_vs_top_continuation_log_odds_median_stu", 2.5)
            if abs(float(st_dict[wk]["lambda_star"]) - 1.0) <= 1e-12:
                _kc_rid_sd = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
                _kc_am_k = f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_kc_rid_sd}.json"
                if _kc_am_k in st_dict and isinstance(st_dict[_kc_am_k], dict) and _w_am_k in st_dict:
                    _kc_w_sha_sync = st_dict[_kc_am_k].setdefault("weights_sha256", st_dict[wk].get("exported_weights_sha256", "f" * 64))
                    st_dict[wk]["exported_weights_sha256"] = _kc_w_sha_sync
                    st_dict[_w_am_k]["weights_sha256"] = _kc_w_sha_sync
                    _kc_p0_k = f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{_kc_rid_sd}.json"
                    if _kc_p0_k in st_dict and isinstance(st_dict[_kc_p0_k], dict):
                        st_dict[_kc_p0_k]["weights_sha256"] = _kc_w_sha_sync
                        st_dict[_kc_p0_k].setdefault("provenance", {}).setdefault("export_probe_consistency_gate", {})["exported_weights_sha256"] = _kc_w_sha_sync
                    st_dict[_kc_am_k].setdefault("gates", {})["five_bucket_position_kl_1c"] = json.loads(
                        json.dumps(st_dict[_w_am_k]["gates"]["five_bucket_position_kl_1c"])
                    )
                    _kc_g_k = f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{_kc_rid_sd}.json"
                    _w_g_k = f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{_w_rid_expected}.json"
                    if _kc_g_k in st_dict and _w_g_k in st_dict:
                        st_dict[_w_g_k] = json.loads(json.dumps(st_dict[_kc_g_k]))
                        _kc_ts_sync = st_dict[_kc_am_k].get("three_scores_summary") or {}
                        st_dict[_w_am_k].setdefault("three_scores_summary", {}).update(
                            {
                                "gsm8k_first_answer_acc": _kc_ts_sync.get("gsm8k_first_answer_acc", st_dict[wk]["w_lambda_gsm8k_self_terminated_acc"]),
                                "gsm8k_self_terminated_acc": _kc_ts_sync.get("gsm8k_self_terminated_acc", st_dict[wk]["w_lambda_gsm8k_self_terminated_acc"]),
                                "gsm8k_natural_eos_before_delim": _kc_ts_sync.get("gsm8k_natural_eos_before_delim", st_dict[wk]["w_lambda_gsm8k_natural_eos"]),
                            }
                        )
                        st_dict[wk]["w_lambda_gsm8k_self_terminated_acc"] = st_dict[_w_am_k]["three_scores_summary"]["gsm8k_self_terminated_acc"]
                        st_dict[wk]["w_lambda_gsm8k_natural_eos"] = st_dict[_w_am_k]["three_scores_summary"]["gsm8k_natural_eos_before_delim"]
                        st_dict[wk]["self_terminated_advantage_over_kbare"] = float(st_dict[wk]["w_lambda_gsm8k_self_terminated_acc"]) - float(st_dict[wk]["kbare_gsm8k_self_terminated_acc"])
                        if "three_scores_summary" in st_dict[wk]:
                            st_dict[wk]["three_scores_summary"] = dict(st_dict[_w_am_k]["three_scores_summary"])
                    _kc_h_k = f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{_kc_rid_sd}.json"
                    _w_h_k = f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{_w_rid_expected}.json"
                    if _kc_h_k in st_dict and _w_h_k in st_dict:
                        _cp_wh = json.loads(json.dumps(st_dict[_kc_h_k]))
                        _cp_wh["run_id"] = _w_rid_expected
                        st_dict[_w_h_k] = _cp_wh
            if sd == 31001 and isinstance(st_dict[wk].get("dose_response_curve"), list):
                _kc_rid_sd_fix = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
                _kc_am_k_fix = f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_kc_rid_sd_fix}.json"
                for _dp_fix in st_dict[wk]["dose_response_curve"]:
                    if str(_dp_fix.get("run_id") or "") == _w_rid_expected:
                        _dp_fix["lambda"] = float(st_dict[wk]["lambda_star"])
                        _dp_fix["gsm8k_self_terminated_acc"] = float(st_dict[wk]["w_lambda_gsm8k_self_terminated_acc"])
                        _dp_fix["gsm8k_natural_eos_before_delim"] = float(st_dict[wk]["w_lambda_gsm8k_natural_eos"])
                        if _w_am_k in st_dict:
                            _dp_fix["scalar_kl"] = float(st_dict[_w_am_k]["gates"]["five_bucket_position_kl_1c"]["scalar_kl_full_vocab"])
                    elif str(_dp_fix.get("run_id") or "") == _kc_rid_sd_fix and _kc_am_k_fix in st_dict:
                        _kc_fb_fix = (st_dict[_kc_am_k_fix].get("gates") or {}).get("five_bucket_position_kl_1c") or {}
                        if "scalar_kl_full_vocab" in _kc_fb_fix:
                            _dp_fix["scalar_kl"] = float(_kc_fb_fix["scalar_kl_full_vocab"])
                st_dict[wk]["dose_response_curve"].sort(key=lambda _x: float(_x["lambda"]))
                _trace_kl_by_lam = {
                    round(float(_tp[0]), 6): float(_tp[1])
                    for _tp in ((st_dict[wk].get("solver_result") or {}).get("search_trace") or ())
                    if isinstance(_tp, (list, tuple)) and len(_tp) == 2
                }
                for d_pt in st_dict[wk]["dose_response_curve"]:
                    d_rid = str(d_pt.get("run_id") or "")
                    if "doselam" in d_rid:
                        is_d0 = "doselam0p0" in d_rid
                        d_lam_key = round(float(d_pt.get("lambda", 0.0)), 6)
                        if is_d0:
                            d_pt["scalar_kl"] = 0.0
                        elif d_lam_key in _trace_kl_by_lam:
                            d_pt["scalar_kl"] = _trace_kl_by_lam[d_lam_key]
                        if abs(float(d_pt.get("lambda", -1.0)) - float(st_dict[wk]["lambda_star"])) <= 1e-12:
                            d_pt["scalar_kl"] = float(st_dict[_w_am_k]["gates"]["five_bucket_position_kl_1c"]["scalar_kl_full_vocab"])
                            d_nat_hits = int(round(float(st_dict[wk]["w_lambda_gsm8k_natural_eos"]) * 1319))
                            d_st_hits = int(round(float(st_dict[wk]["w_lambda_gsm8k_self_terminated_acc"]) * 1319))
                            _w_h_doc = st_dict.get(f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{_w_rid_expected}.json") or {}
                            d_held_hits = int(round(sum(float(x) for x in (_w_h_doc.get("fair_first_answer_correct") or [0.0]))))
                        else:
                            d_nat_hits = 1187
                            d_st_hits = 950
                            d_held_hits = int(round(float(d_pt.get("heldout1600_fair_first_acc", 700 / 1600.0)) * 1600))
                        d_pt["gsm8k_natural_eos_before_delim"] = d_nat_hits / 1319.0
                        d_pt["gsm8k_self_terminated_acc"] = d_st_hits / 1319.0
                        d_pt["heldout1600_fair_first_acc"] = d_held_hits / 1600.0
                        d_kl_v = float(d_pt["scalar_kl"])
                        d_am_obj: Dict[str, Any] = {
                            "run_id": d_rid,
                            "hardware_and_stack": {
                                "assigned_physical_gpu": {"name": s31001_gpu_name, "uuid": s31001_gpu_uuid},
                                "gpus": [{"index": 0, "name": s31001_gpu_name, "uuid": s31001_gpu_uuid}],
                            },
                            "three_scores_summary": {
                                "gsm8k_first_answer_acc": d_st_hits / 1319.0,
                                "gsm8k_self_terminated_acc": d_st_hits / 1319.0,
                                "gsm8k_natural_eos_before_delim": d_nat_hits / 1319.0,
                            },
                            "gates": {
                                "math_heldout_1600": {
                                    "questions_sha256": eff_hq_sha,
                                    "answers_sha256": eff_ha_sha,
                                    "contract_fair_concise_boxed_eos_only": {
                                        "first_answer_accuracy": d_held_hits / 1600.0,
                                        "self_terminated_accuracy": d_held_hits / 1600.0,
                                        "natural_eos_before_next_question_rate": 1.0,
                                    },
                                },
                                "five_bucket_position_kl_1c": {
                                    "total_tokens": _tot_tok_i,
                                    "non_mcq_total_tokens": _non_mcq_tot_i,
                                    "calibration_non_mcq_tokens": _ncal_i,
                                    "verification_non_mcq_tokens": _nver_i,
                                    "calibration_half_kl_full_vocab": (0.0 if is_d0 else d_kl_v),
                                    "verification_half_kl_full_vocab": (0.0 if is_d0 else d_kl_v),
                                    "scalar_kl_full_vocab": d_kl_v,
                                    "historical_non_mcq_probe_kl_full_vocab": (0.0 if is_d0 else d_kl_v),
                                    "bucket_counts": dict(_bcnts_std),
                                    "bucket_kl_full_vocab": {b_k: (0.0 if is_d0 else d_kl_v) for b_k in _bcnts_std},
                                    "terminal_eos_vs_top_continuation_log_odds_median_stu": (0.5 if is_d0 else 2.0),
                                    **(
                                        {
                                            "scalar_kl_top64_tail": 0.0,
                                            "historical_non_mcq_probe_kl_top64_tail": 0.0,
                                            "bucket_kl_top64_tail": {b_k: 0.0 for b_k in _bcnts_std},
                                        }
                                        if is_d0
                                        else {}
                                    ),
                                },
                            },
                        }
                        if is_d0:
                            d_am_obj["model_path"] = "Qwen/Qwen3-1.7B-Base"
                            d_am_obj["peft_lora_dir"] = None
                            d_am_obj["bundle_dir_for_runtime"] = None
                        st_dict[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{d_rid}.json"] = d_am_obj
                        st_dict[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{d_rid}.json"] = {
                            "run_id": d_rid,
                            "questions_sha256": eff_hq_sha,
                            "answers_sha256": eff_ha_sha,
                            "ids": math_ids,
                            "fair_first_answer_correct": [1.0 if i < d_held_hits else 0.0 for i in range(1600)],
                            "fair_self_terminated_correct": [1.0 if i < d_held_hits else 0.0 for i in range(1600)],
                            "fair_natural_eos_before_next_question": [True for _ in range(1600)],
                        }
                        st_dict[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{d_rid}.json"] = [
                            {
                                "id": canon_gsm[i],
                                "first_answer_correct": (1.0 if i < d_st_hits else 0.0),
                                "final_natural_eos": (i < d_nat_hits),
                                "continued_into_new_question": False,
                                "hit_delimiter": None,
                                "cap_exhausted": (i >= d_nat_hits),
                                "natural_eos_before_next_question": (i < d_nat_hits),
                                "self_terminated_correct": (1.0 if (i < d_st_hits and i < d_nat_hits) else 0.0),
                            }
                            for i in range(1319)
                        ]

    for k_st, v_st in list(st_dict.items()):
        if "/audit_gsm8k_paired_" in k_st and isinstance(v_st, list) and len(v_st) == 1319:
            rid_g = k_st.split("/audit_gsm8k_paired_", 1)[1][:-5]
            eos_ids_g = [100257] if "olmo2" in rid_g.lower() else [151643]
            fa_c = full_c = st_c = nat_c = cont_c = fn_c = cap_c = 0
            for idx_g, rg in enumerate(v_st):
                if isinstance(rg, dict):
                    rg["id"] = canon_gsm[idx_g]
                    ne_b = bool(rg.get("natural_eos_before_next_question", False))
                    rg["natural_eos_before_next_question"] = ne_b
                    rg.setdefault("continued_into_new_question", False)
                    cn_b = bool(rg["continued_into_new_question"])
                    rg.setdefault("hit_delimiter", ("\n\nQuestion:" if cn_b else None))
                    rg.setdefault("final_natural_eos", (True if ne_b else False))
                    fn_b = bool(rg["final_natural_eos"])
                    rg.setdefault("cap_exhausted", (not fn_b))
                    ce_b = bool(rg["cap_exhausted"])
                    fa_b = float(rg.get("first_answer_correct", 0.0)) == 1.0
                    rg.setdefault("gold", "42")
                    rg.setdefault("parsed_first_answer", ("42" if fa_b else "0"))
                    if rg["hit_delimiter"] is None:
                        rg.setdefault("parsed_full_answer", rg["parsed_first_answer"])
                        rg.setdefault("full_output_correct", (1.0 if fa_b else 0.0))
                    else:
                        rg.setdefault("parsed_full_answer", rg["parsed_first_answer"])
                        rg.setdefault("full_output_correct", (1.0 if rg["parsed_full_answer"] == rg["gold"] else 0.0))
                    rg.setdefault("finish_reason", ("length" if ce_b else "stop"))
                    rg.setdefault("num_tokens", (2048 if ce_b else 16))
                    rg.setdefault("stop_reason", None)
                    rg.setdefault("final_token_id", (eos_ids_g[0] if fn_b else 10))
                    rg.setdefault("has_interior_eos", False)
                    rg.setdefault("text_token_reconciled", True)
                    if fa_b:
                        fa_c += 1
                    if float(rg.get("full_output_correct", 0.0)) == 1.0:
                        full_c += 1
                    if float(rg.get("self_terminated_correct", 0.0)) == 1.0:
                        st_c += 1
                    if ne_b:
                        nat_c += 1
                    if cn_b:
                        cont_c += 1
                    if fn_b:
                        fn_c += 1
                    if ce_b:
                        cap_c += 1
            _gmap_sha = _canonical_hash({str(rg["id"]): str(camp.normalize_numeric_str(str(rg["gold"]).strip())) for rg in v_st})
            _mtok_g = sum(int(rg["num_tokens"]) for rg in v_st) / 1319.0
            for am_prefix in (STEP2_AUDIT_HF_DIR, STEP1_AUDIT_HF_DIR):
                am_gk = f"{am_prefix}/audit_metrics_{rid_g}.json"
                if am_gk in st_dict and isinstance(st_dict[am_gk], dict):
                    st_dict[am_gk].setdefault("gates", {})["gsm8k_termination_1b"] = {
                        "benchmark": "gsm8k",
                        "protocol": "eos_only_no_external_stops",
                        "eos_id_set": list(eos_ids_g),
                        "gold_map_sha256": _gmap_sha,
                        "n_items": 1319,
                        "first_answer_accuracy": fa_c / 1319.0,
                        "full_output_accuracy": full_c / 1319.0,
                        "self_terminated_accuracy": st_c / 1319.0,
                        "natural_eos_before_next_question_rate": nat_c / 1319.0,
                        "continued_into_new_question_rate": cont_c / 1319.0,
                        "final_natural_eos_rate": fn_c / 1319.0,
                        "cap_exhaustion_rate": cap_c / 1319.0,
                        "mean_tokens": _mtok_g,
                    }

        if "/p0/metrics_" in k_st and isinstance(v_st, dict):
            rid_p0 = str(v_st.get("run_id") or k_st.split("/p0/metrics_", 1)[1][:-5])
            am_p0_k = f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{rid_p0}.json"
            def_w_sha = hashlib.sha256(f"exported_weights:{rid_p0}".encode("utf-8")).hexdigest()
            if am_p0_k in st_dict and isinstance(st_dict[am_p0_k], dict):
                am_w_s = st_dict[am_p0_k].setdefault("weights_sha256", def_w_sha)
            else:
                am_w_s = def_w_sha
            v_st.setdefault("weights_sha256", am_w_s)
            v_st.setdefault("paired_file", f"paired_{rid_p0}.jsonl.gz")
            if bytes_dict is not None:
                _pf_bn_p0 = Path(str(v_st["paired_file"])).name
                _pf_rel_p0 = f"{STEP2_AUDIT_HF_DIR}/p0/{_pf_bn_p0}"
                if _pf_rel_p0 not in bytes_dict and _pf_rel_p0 not in st_dict:
                    _def_gz_b, _def_benches = _get_cached_synth_p0_paired_gz()
                    bytes_dict[_pf_rel_p0] = _def_gz_b
                    v_st.setdefault("benchmarks", _def_benches)
                elif "benchmarks" not in v_st:
                    _, _def_benches = _get_cached_synth_p0_paired_gz()
                    v_st.setdefault("benchmarks", _def_benches)
            _epg_p0 = v_st.setdefault("provenance", {}).setdefault("export_probe_consistency_gate", {})
            _epg_p0.setdefault("passed", True)
            _epg_p0.setdefault("run_id", rid_p0)
            _epg_p0.setdefault("exported_weights_sha256", v_st["weights_sha256"])
            _epg_p0.setdefault("inproc_final_step", 625)
            _epg_p0.setdefault("exported_probe_ce", 1.0)
            _epg_p0.setdefault("inproc_final_probe_ce", 1.0)
            _epg_p0.setdefault("abs_probe_ce_diff", 0.0)
            _epg_p0.setdefault("exported_valid_tokens", 512.0)
            _epg_p0.setdefault("inproc_valid_tokens", 512.0)
            _epg_p0.setdefault(
                "probe_sha256",
                syn_audited_digests["olmo2_probe.jsonl" if "olmo2" in rid_p0 else "qwen3_probe.jsonl"],
            )

        if "/audit_metrics_" in k_st and isinstance(v_st, dict):
            rid_m = str(v_st.get("run_id") or "")
            if rid_m not in ("orig_qwen3_1p7b_base", "orig_olmo2_0425_1b"):
                p0_mk = f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{rid_m}.json"
                def_wm = hashlib.sha256(f"exported_weights:{rid_m}".encode("utf-8")).hexdigest()
                v_st.setdefault("weights_sha256", def_wm)
                if p0_mk in st_dict and isinstance(st_dict[p0_mk], dict):
                    st_dict[p0_mk].setdefault("weights_sha256", v_st["weights_sha256"])
                    _epg_m = st_dict[p0_mk].setdefault("provenance", {}).setdefault("export_probe_consistency_gate", {})
                    _epg_m.setdefault("passed", True)
                    _epg_m.setdefault("run_id", rid_m)
                    _epg_m.setdefault("exported_weights_sha256", v_st["weights_sha256"])
                    _epg_m.setdefault("inproc_final_step", 625)
                    _epg_m.setdefault("exported_probe_ce", 1.0)
                    _epg_m.setdefault("inproc_final_probe_ce", 1.0)
                    _epg_m.setdefault("abs_probe_ce_diff", 0.0)
                    _epg_m.setdefault("exported_valid_tokens", 512.0)
                    _epg_m.setdefault("inproc_valid_tokens", 512.0)
                    _epg_m.setdefault(
                        "probe_sha256",
                        syn_audited_digests["olmo2_probe.jsonl" if "olmo2" in rid_m else "qwen3_probe.jsonl"],
                    )
                if rid_m.startswith("p2_"):
                    _fb_m = v_st.setdefault("gates", {}).setdefault("five_bucket_position_kl_1c", {})
                    _is_d0_m = "doselam0p0" in rid_m
                    _fb_m.setdefault("non_mcq_total_tokens", 3200)
                    _fb_m.setdefault("total_tokens", 3264)
                    _sc_m_def = 0.0 if _is_d0_m else float(_fb_m.get("scalar_kl_full_vocab", 0.15))
                    _fb_m.setdefault("scalar_kl_full_vocab", _sc_m_def)
                    _nm_m_cnt = int(_fb_m["non_mcq_total_tokens"])
                    _tot_m_cnt = int(_fb_m["total_tokens"])
                    _mcq_m_cnt = max(64, _tot_m_cnt - _nm_m_cnt)
                    _fb_m.setdefault(
                        "bucket_counts",
                        {
                            "mcq_label": _mcq_m_cnt,
                            "math_final_boxed": 320,
                            "math_derivation_body": 1280,
                            "general_code_body": 1280,
                            "terminal_eos_fence_delim": max(1, _nm_m_cnt - 2880),
                        },
                    )
                    if isinstance(_fb_m.get("scalar_kl_full_vocab"), (int, float)) and math.isfinite(float(_fb_m["scalar_kl_full_vocab"])):
                        _sc_cur = float(_fb_m["scalar_kl_full_vocab"])
                        _fb_m.setdefault("historical_non_mcq_probe_kl_full_vocab", (0.0 if _is_d0_m else _sc_cur))
                        _hist_cur = float(_fb_m["historical_non_mcq_probe_kl_full_vocab"])
                        _fb_m.setdefault("calibration_non_mcq_tokens", _nm_m_cnt // 2)
                        _fb_m.setdefault("verification_non_mcq_tokens", _nm_m_cnt - int(_fb_m["calibration_non_mcq_tokens"]))
                        _fb_m.setdefault("calibration_half_kl_full_vocab", (0.0 if _is_d0_m else _hist_cur))
                        _fb_m.setdefault("verification_half_kl_full_vocab", (0.0 if _is_d0_m else _hist_cur))
                        if _is_d0_m:
                            _fb_m.setdefault("scalar_kl_top64_tail", 0.0)
                            _fb_m.setdefault("historical_non_mcq_probe_kl_top64_tail", 0.0)
                            _fb_m.setdefault("bucket_kl_top64_tail", {k_b: 0.0 for k_b in camp.FIVE_BUCKET_NAMES})
                        _fb_m.setdefault("terminal_eos_vs_top_continuation_log_odds_median_stu", 2.0)
                        _bc_cur = _fb_m["bucket_counts"]
                        _mcq_kl_m = 0.0 if _is_d0_m else max(0.0, ((_sc_cur * _tot_m_cnt) - (_hist_cur * _nm_m_cnt)) / float(_mcq_m_cnt))
                        _bkl_m = _fb_m.setdefault("bucket_kl_full_vocab", {})
                        if isinstance(_bkl_m, dict):
                            for _bn_m in camp.FIVE_BUCKET_NAMES:
                                _bkl_m.setdefault(_bn_m, (_mcq_kl_m if _bn_m == "mcq_label" else _hist_cur))
                            # Ensure non-MCQ 4-bucket weighted sum matches `_hist_cur * _nm_m_cnt` when only partial subset was pre-populated
                            _nm_keys = [k for k in camp.FIVE_BUCKET_NAMES if k != "mcq_label"]
                            _nm_mass_cur = sum(int(_bc_cur[k]) * float(_bkl_m[k] or 0.0) for k in _nm_keys)
                            if not _is_d0_m and abs(_nm_mass_cur - (_hist_cur * _nm_m_cnt)) > 1e-5:
                                for _nk in _nm_keys:
                                    _bkl_m[_nk] = _hist_cur
                                _bkl_m["mcq_label"] = _mcq_kl_m
            if rid_m == "orig_qwen3_1p7b_base":
                v_st.setdefault("model_path", "Qwen/Qwen3-1.7B-Base")
                v_st.setdefault("peft_lora_dir", None)
                v_st.setdefault("bundle_dir_for_runtime", None)
            elif rid_m == "orig_olmo2_0425_1b":
                v_st.setdefault("model_path", "allenai/OLMo-2-0425-1B")
                v_st.setdefault("peft_lora_dir", None)
                v_st.setdefault("bundle_dir_for_runtime", None)
            hw_m = v_st.get("hardware_and_stack")
            if isinstance(hw_m, dict) and isinstance(hw_m.get("assigned_physical_gpu"), dict):
                ag_m = dict(hw_m["assigned_physical_gpu"])
                hw_m.setdefault("gpus", [{"index": 0, **ag_m}])
            thw_m = v_st.get("training_hardware_and_stack")
            if isinstance(thw_m, dict) and isinstance(thw_m.get("assigned_physical_gpu"), dict):
                tag_m = dict(thw_m["assigned_physical_gpu"])
                thw_m.setdefault("run_id", rid_m)
                thw_m.setdefault("gpus", [{"index": 0, **tag_m}])
                thw_m.setdefault(
                    "host_provenance_history",
                    [{"segment_start_step": 0, "assigned_physical_gpu": tag_m, "gpu_devices": [{"index": 0, **tag_m}]}],
                )
                if "olmo2" in rid_m:
                    _dtag_inj = "olmo2_step2_source_r" if "_armR_" in rid_m else "olmo2_step2_teacher_t"
                    _pfn_inj2 = "olmo2_probe.jsonl"
                else:
                    _dtag_inj = (
                        "qwen3_step2_source_r"
                        if "_armR_" in rid_m
                        else ("qwen3_step2_nonmath_n" if "_armN_" in rid_m else "qwen3_step2_teacher_t")
                    )
                    _pfn_inj2 = "qwen3_probe.jsonl"
                thw_m.setdefault("dataset_sha256", syn_audited_digests[f"{_dtag_inj}.jsonl"])
                thw_m.setdefault("probe_sha256", syn_audited_digests[_pfn_inj2])

        if "/audit_mcq_paired_" in k_st and isinstance(v_st, dict) and isinstance(v_st.get("mmlu_strat2000"), list):
            rid_mcq = k_st.split("/audit_mcq_paired_", 1)[1][:-5]
            m_rows_inj = v_st["mmlu_strat2000"]
            r0_cnt_inj = sem_cnt_inj = 0
            cyc_sum_inj = 0.0
            ak_map_inj: Dict[str, List[int]] = {}
            for rm_inj in m_rows_inj:
                if isinstance(rm_inj, dict):
                    rm_inj.setdefault("k", 4)
                    k_mi = int(rm_inj["k"])
                    rm_inj.setdefault("orig_answer_idx", 1)
                    ans_mi = int(rm_inj["orig_answer_idx"])
                    r0_ok_mi = float(rm_inj.get("raw_r0_correct", 0.0)) == 1.0
                    sem_ok_mi = float(rm_inj.get("semantic_agg_correct", 0.0)) == 1.0
                    rm_inj.setdefault("raw_r0_pred_slot", (ans_mi if r0_ok_mi else ((ans_mi + 1) % k_mi)))
                    exp_sem_mi = ans_mi if sem_ok_mi else ((ans_mi + 1) % k_mi)
                    rm_inj.setdefault("semantic_agg_pred", exp_sem_mi)
                    lps_mi = [-2.5] * k_mi
                    lps_mi[int(rm_inj["semantic_agg_pred"])] = -0.2
                    rm_inj.setdefault("semantic_mean_logprobs", lps_mi)
                    rm_inj.setdefault("cyclic_mean_correct", (1.0 if (r0_ok_mi and sem_ok_mi) else (0.75 if (r0_ok_mi or sem_ok_mi) else 0.0)))
                    _r0_sl_i = int(rm_inj["raw_r0_pred_slot"])
                    _rot_hits_i = int(round(float(rm_inj["cyclic_mean_correct"]) * k_mi))
                    _wrong_opt_i = int(rm_inj["semantic_agg_pred"]) if int(rm_inj["semantic_agg_pred"]) != ans_mi else ((ans_mi + 1) % k_mi)
                    if _r0_sl_i == ans_mi:
                        _rem_h = max(0, _rot_hits_i - 1)
                        _pr_def = [ans_mi] + ([ans_mi] * _rem_h) + ([_wrong_opt_i] * max(0, (k_mi - 1) - _rem_h))
                    else:
                        _rem_h = max(0, min(k_mi - 1, _rot_hits_i))
                        _pr_def = [_r0_sl_i] + ([ans_mi] * _rem_h) + ([_wrong_opt_i] * max(0, (k_mi - 1) - _rem_h))
                    if len(set(_pr_def)) == 1 and int(rm_inj["semantic_agg_pred"]) != _pr_def[0]:
                        _alt_o = (_pr_def[0] + 1) % k_mi
                        if _alt_o == ans_mi and _rot_hits_i == 0:
                            _alt_o = (_pr_def[0] + 2) % k_mi
                        _pr_def[-1] = _alt_o
                    rm_inj.setdefault("per_rotation_pred_orig_idx", _pr_def[:k_mi])
                    _pr_cur_i = list(rm_inj["per_rotation_pred_orig_idx"])
                    if "per_rotation_semantic_logprobs" not in rm_inj or rm_inj["per_rotation_semantic_logprobs"] is None:
                        _sem_t_i = int(rm_inj["semantic_agg_pred"])
                        _mat_i: List[List[float]] = []
                        if len(set(_pr_cur_i)) == 1:
                            for _r_ix in range(k_mi):
                                _row_ix = [-2.5] * k_mi
                                _row_ix[int(_pr_cur_i[0])] = -0.2
                                _mat_i.append(_row_ix)
                        else:
                            for _r_ix in range(k_mi):
                                _w_ix = int(_pr_cur_i[_r_ix])
                                _row_ix = [-4.0] * k_mi
                                if _w_ix == _sem_t_i:
                                    _row_ix[_sem_t_i] = -0.2
                                else:
                                    _row_ix[_w_ix] = -1.0
                                    _row_ix[_sem_t_i] = -1.05
                                _mat_i.append(_row_ix)
                        rm_inj["per_rotation_semantic_logprobs"] = _mat_i
                        rm_inj["semantic_mean_logprobs"] = [
                            sum(_mat_i[_r_ix][_c_ix] for _r_ix in range(k_mi)) / float(k_mi) for _c_ix in range(k_mi)
                        ]
                    cyc_sum_inj += float(rm_inj["cyclic_mean_correct"])
                    ak_map_inj[str(rm_inj.get("id", "")).strip()] = [k_mi, ans_mi]
                    if r0_ok_mi:
                        r0_cnt_inj += 1
                    if sem_ok_mi:
                        sem_cnt_inj += 1
            if m_rows_inj:
                n_mi = len(m_rows_inj)
                ak_sha_inj = _canonical_hash(ak_map_inj)
                for am_m_pref in (STEP2_AUDIT_HF_DIR, STEP1_AUDIT_HF_DIR):
                    am_mk = f"{am_m_pref}/audit_metrics_{rid_mcq}.json"
                    if am_mk in st_dict and isinstance(st_dict[am_mk], dict):
                        mcq_g_obj = (
                            st_dict[am_mk]
                            .setdefault("gates", {})
                            .setdefault("mcq_cyclic_counterbalancing_1d", {})
                            .setdefault("mmlu_strat2000", {})
                        )
                        mcq_g_obj.setdefault("n_items", n_mi)
                        mcq_g_obj.setdefault("answer_key_sha256", ak_sha_inj)
                        mcq_g_obj.setdefault("raw_r0_accuracy", r0_cnt_inj / float(n_mi))
                        mcq_g_obj.setdefault("cyclic_mean_accuracy", cyc_sum_inj / float(n_mi))
                        mcq_g_obj.setdefault("semantic_agg_accuracy", sem_cnt_inj / float(n_mi))
                        mcq_g_obj.setdefault("cyclic_minus_raw_diff", (cyc_sum_inj - r0_cnt_inj) / float(n_mi))
                        mcq_g_obj.setdefault("semantic_minus_raw_diff", (sem_cnt_inj - r0_cnt_inj) / float(n_mi))
            mhg_top = (v_st.get("gates") or {}).get("math_heldout_1600")
            if isinstance(mhg_top, dict):
                mhg_top["questions_sha256"] = eff_hq_sha
                mhg_top["answers_sha256"] = eff_ha_sha

        if "/audit_code_grid_paired_" in k_st and isinstance(v_st, dict) and isinstance(v_st.get("humaneval_plus"), dict):
            rid_cg = k_st.split("/audit_code_grid_paired_", 1)[1][:-5]
            he_p_obj = v_st["humaneval_plus"]
            _raw_ck_i = "plain_fewshot__offline_default_stops__literal_strict"
            _ns_lit_ck_i = "plain_fewshot__no_early_stops__literal_strict"
            _off_fair_ck_i = "plain_fewshot__offline_default_stops__fence_ast_fair"
            _fair_ck_i = "plain_fewshot__no_early_stops__fence_ast_fair"
            if isinstance(he_p_obj.get(_raw_ck_i), dict):
                he_p_obj.setdefault(_ns_lit_ck_i, json.loads(json.dumps(he_p_obj[_raw_ck_i])))
            if isinstance(he_p_obj.get(_fair_ck_i), dict):
                he_p_obj.setdefault(_off_fair_ck_i, json.loads(json.dumps(he_p_obj[_fair_ck_i])))
            for am_c_pref in (STEP2_AUDIT_HF_DIR, STEP1_AUDIT_HF_DIR):
                am_ck = f"{am_c_pref}/audit_metrics_{rid_cg}.json"
                if am_ck in st_dict and isinstance(st_dict[am_ck], dict):
                    cg_he_g = (
                        st_dict[am_ck]
                        .setdefault("gates", {})
                        .setdefault("code_contract_grid_1e", {})
                        .setdefault("humaneval_plus", {})
                    )
                    for ck_nm in (_raw_ck_i, _ns_lit_ck_i, _off_fair_ck_i, _fair_ck_i):
                        if isinstance(he_p_obj.get(ck_nm), dict) and isinstance(he_p_obj[ck_nm].get("per_item_scores"), list):
                            sc_l = he_p_obj[ck_nm]["per_item_scores"]
                            if len(sc_l) == 164:
                                p_cnt_c = int(round(sum(float(x) for x in sc_l)))
                                cell_g = cg_he_g.setdefault(ck_nm, {})
                                cell_g.setdefault("n_items", 164)
                                cell_g.setdefault("accuracy", p_cnt_c / 164.0)
                                cell_g.setdefault("offline_stop_hit_rate", 0.0)
                                cell_g.setdefault("stop_hit_count", 0)
                                cell_g.setdefault("stop_hit_item_ids", [])
                                cell_g.setdefault(
                                    "exclusive_taxonomy_counts",
                                    {"pass": p_cnt_c, "AssertionError": 164 - p_cnt_c},
                                )

        if "/audit_heldout1600_paired_" in k_st and isinstance(v_st, dict):
            v_st["questions_sha256"] = eff_hq_sha
            v_st["answers_sha256"] = eff_ha_sha
            v_st.setdefault("gold_map_sha256", eff_hgold_sha)
            v_st.setdefault("fair_natural_eos_before_next_question", [True for _ in range(1600)])
            _fa_def_v = list(v_st.get("fair_first_answer_correct") or [0.0 for _ in range(1600)])
            v_st.setdefault("fair_full_output_correct", list(_fa_def_v))
            v_st.setdefault("fair_continued_into_new_question", [False for _ in range(1600)])
            rid_h = str(v_st.get("run_id") or "")
            am_k = f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{rid_h}.json"
            if am_k in st_dict and isinstance(st_dict[am_k], dict):
                mhg_root = (st_dict[am_k].get("gates") or {}).get("math_heldout_1600")
                if isinstance(mhg_root, dict):
                    _exp_eos_h = [100257] if "olmo2" in rid_h.lower() else [151643]
                    mhg_root["questions_sha256"] = eff_hq_sha
                    mhg_root["answers_sha256"] = eff_ha_sha
                    mhg_root.setdefault("gold_map_sha256", eff_hgold_sha)
                    p0g = mhg_root.setdefault("plain_4shot_eos_only", {})
                    if isinstance(p0g, dict):
                        p0g.setdefault("gold_map_sha256", eff_hgold_sha)
                        p0g.setdefault("n_items", 1600)
                        p0g.setdefault("eos_id_set", list(_exp_eos_h))
                        p0g.setdefault("first_answer_accuracy", sum(float(x) for x in _fa_def_v) / 1600.0)
                    mhg = mhg_root.get("contract_fair_concise_boxed_eos_only")
                    if isinstance(mhg, dict):
                        mhg.setdefault("gold_map_sha256", eff_hgold_sha)
                        mhg.setdefault("n_items", 1600)
                        mhg.setdefault("eos_id_set", list(_exp_eos_h))
                        fa_vec_h = v_st.get("fair_first_answer_correct") or []
                        st_vec_h = v_st.get("fair_self_terminated_correct") or fa_vec_h
                        nat_vec_h = v_st.get("fair_natural_eos_before_next_question") or []
                        if len(fa_vec_h) == 1600:
                            mhg.setdefault("full_output_accuracy", sum(float(x) for x in fa_vec_h) / 1600.0)
                        if len(st_vec_h) == 1600:
                            mhg["self_terminated_accuracy"] = sum(float(x) for x in st_vec_h) / 1600.0
                        if len(nat_vec_h) == 1600:
                            _nat_r_h = sum(1.0 if bool(x) else 0.0 for x in nat_vec_h) / 1600.0
                            mhg["natural_eos_before_next_question_rate"] = _nat_r_h
                            mhg.setdefault("continued_into_new_question_rate", 0.0)
                            mhg.setdefault("final_natural_eos_rate", _nat_r_h)
                            mhg.setdefault("cap_exhaustion_rate", 1.0 - _nat_r_h)


def test_20_astra_round4_end_to_end_synthesis_and_sandbox_boot_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Astra Round-4 counterexamples (`35_prerun_l_gate_round4_astra_ultra.md`):
      1. P0-11: End-to-end `phase_step2_analyze` requires exact 2,000-item MMLU (1,999 fails closed without writing ALL_H200_DONE.json).
      2. Addendum 3 §2.3: Ineligible fourth-seed `s31004` artifacts in `phase_step2_analyze` fail closed; repeated execution fails closed.
      3. P0-10: Positive sandbox boot sentinel distinguishes `unshare` launcher exit 1 (`RuntimeError`) from user `SyntaxError` (`ok=False`);
         frozen-P0 `exec_status="sandbox_error:OSError"` fails closed in both `orchestrator` and `verify_p0_paired_no_sandbox_infra_errors`.
      4. P0-02/05: Registered G3 bundle with missing probe/training hashes or contradictory manifest fails closed; `NaN` probe CE fails Gate 1A.
      5. P0-12/14: Seed-31001 report reused as seed-31002, `converged_within_tol=False`, and `lambda_star=NaN` all fail closed in `phase_step2_analyze`.
    """
    import subprocess
    import sys
    import huggingface_hub
    from safetensors.torch import save_file
    import neo_modern.contract_audit_eval as cae
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.data_pipeline import _canonical_hash as _ch_r4_top
    from neo_modern.eval_harness import compute_model_dir_weights_sha256
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _ch_r4_top({f"gsm8k_{i}": "42" for i in range(1319)}))
    from neo_modern.step2_supervision_matrix import build_step2_extension_31004_specs
    from neo_modern.tools.wave3_decisive_verification import (
        CANONICAL_QWEN3_DATASET_SHA256,
        CANONICAL_QWEN3_PROBE_SHA256,
        build_wave3_specs,
        expected_training_hash_for_wave3_spec,
    )

    # --- Check 3A: Sandbox launcher exit 1 before boot sentinel raises RuntimeError, user SyntaxError stays (False, ...) ---
    monkeypatch.setattr(cae, "_probe_linux_unshare_support", lambda: True)
    real_popen = subprocess.Popen

    def _failing_launcher_popen(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and cmd and cmd[0] == "unshare":
            return real_popen([sys.executable, "-c", "import sys; sys.stderr.write('unshare failed\\n'); sys.exit(1)"], *args, **kwargs)
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(cae.subprocess, "Popen", _failing_launcher_popen)
    with pytest.raises(RuntimeError, match="before boot acknowledgement"):
        cae._execute_isolated_untrusted_python("def f(x):\n    return x + 1\n", "assert f(1) == 2\n", "f")

    monkeypatch.setattr(cae.subprocess, "Popen", real_popen)
    monkeypatch.setattr(cae, "_probe_linux_unshare_support", lambda: False)
    ok_syn, st_syn = cae._execute_isolated_untrusted_python("return x + 1\n", "pass\n", "f")
    assert ok_syn is False and "SyntaxError" in st_syn

    # --- Check 3B: Frozen-P0 `sandbox_error:OSError` in paired JSONL.gz fails closed ---
    p0_dir = tmp_path / "p0_sbx_err"
    p0_dir.mkdir()
    with gzip.open(p0_dir / "paired_bad_run.jsonl.gz", "wt", encoding="utf-8") as gzf:
        gzf.write(
            json.dumps(
                {
                    "benchmark": "humaneval_plus",
                    "id": "HumanEval/0",
                    "correct": 0.0,
                    "exec_status": "sandbox_error:OSError",
                }
            )
            + "\n"
        )
    with pytest.raises(RuntimeError, match="sandbox_error:OSError"):
        verify_p0_paired_no_sandbox_infra_errors(p0_dir, "bad_run")

    # --- Check 4A: Registered mandatory G3 bundle with missing probe/training hashes or contradictory manifest fails closed ---
    g3_sp = next(s for s in build_wave3_specs() if s.run_id == "w3_g3_qwen3_1p7b_skl_r64_fixedalpha16_lr2e-05_mb4_s42")
    g3_th = expected_training_hash_for_wave3_spec(g3_sp, dataset_sha256=CANONICAL_QWEN3_DATASET_SHA256)
    b_root = tmp_path / "g3_bundles"
    b_dir = b_root / g3_sp.run_id
    b_dir.mkdir(parents=True)
    w_p = b_dir / "adapter_weights.safetensors"
    save_file({"q_proj.lora_A.weight": torch.ones(4, 4)}, str(w_p))
    w_sha = compute_model_dir_weights_sha256(w_p)

    # Missing probe_sha256 & training_hash -> ValueError!
    from neo_modern.scaling import resolve_scaling_spec as _res_sc_t20

    _g3_sc20 = _res_sc_t20(
        g3_sp.parameterization,
        g3_sp.scaling_rule,
        lora_rank=g3_sp.lora_rank,
        ref_rank=g3_sp.ref_rank,
        ref_scaling=g3_sp.ref_scaling,
        init_lora_weights=g3_sp.init_lora_weights,
        target_modules=g3_sp.target_modules,
    )
    _g3_exec_meta20 = {
        "is_lora": True,
        "weights_file": "adapter_weights.safetensors",
        "student_model": g3_sp.student_model,
        "parameterization": g3_sp.parameterization,
        "scaling_rule": g3_sp.scaling_rule,
        "lora_rank": g3_sp.lora_rank,
        "ref_rank": g3_sp.ref_rank,
        "ref_scaling": g3_sp.ref_scaling,
        "lora_alpha": float(_g3_sc20.lora_alpha),
        "scaling_s": float(_g3_sc20.expected_scaling),
        "init_lora_weights": g3_sp.init_lora_weights,
        "target_modules": g3_sp.target_modules,
    }
    (b_dir / "adapter_meta.json").write_text(
        json.dumps({"run_id": g3_sp.run_id, "weights_sha256": w_sha, "spec_hash": g3_sp.spec_hash, **_g3_exec_meta20}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="probe_sha256"):
        _pull_vaulted_bundle(g3_sp.run_id, b_root, api=None, tok="dummy", remote_files=set())

    # Complete meta, but contradictory train_manifest.json training_hash -> ValueError!
    good_meta = {
        "run_id": g3_sp.run_id,
        "weights_sha256": w_sha,
        "spec_hash": g3_sp.spec_hash,
        "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
        "training_hash": g3_th,
        "dataset_sha256": CANONICAL_QWEN3_DATASET_SHA256,
        **_g3_exec_meta20,
    }
    (b_dir / "adapter_meta.json").write_text(json.dumps(good_meta), encoding="utf-8")
    (b_dir / "train_manifest.json").write_text(
        json.dumps({**good_meta, "training_hash": "contradictory_manifest_hash"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contradicts adapter_meta.json"):
        _pull_vaulted_bundle(g3_sp.run_id, b_root, api=None, tok="dummy", remote_files=set())

    (b_dir / "train_manifest.json").write_text(json.dumps(good_meta), encoding="utf-8")
    assert _pull_vaulted_bundle(g3_sp.run_id, b_root, api=None, tok="dummy", remote_files=set()) == b_dir

    # --- Check 4B: Gate 1A `abs_probe_ce_diff = NaN` MUST fail closed (`math.isfinite`) ---
    _bound_t17 = verify_addendum3_preregistration_binding(
        Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
    )
    valid_aa = {"gate_1a_passed": True, "n_items": 500, "acc_a": 0.50, "acc_b": 0.50, "abs_acc_diff": 0.0, "correctness_flips": 0, "correctness_flip_rate": 0.0}
    valid_mr = {"n_items": 500, "acc_a": 0.504, "acc_b": 0.500, "abs_acc_diff": 0.004, "correctness_flips": 2, "correctness_flip_rate": 0.004}
    nan_pt = {
        "total_valid_tokens": 2048,
        "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
        "probe_item_count": 64,
        "merged_bf16_probe_ce": 2.0,
        "runtime_fp32_lora_probe_ce": 2.0,
        "abs_probe_ce_diff": float("nan"),
        "next_token_argmax_agreement_rate": 0.984375,
    }
    nan_g1a = {
        "all_same_card_aa_passed": True,
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": _bound_t17,
        "frozen_hashes": {
            "eval_harness_sha256": FROZEN_EVAL_HARNESS_SHA256,
            "data_pipeline_sha256": FROZEN_DATA_PIPELINE_SHA256,
        },
        "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
        "probe_item_count": 64,
        "anchors": {
            "orig_qwen3_1p7b_base": {"same_card_aa_math500": valid_aa},
            **{
                aid: {
                    "same_card_aa_math500": valid_aa,
                    "pytorch_fp32_lora_vs_bf16_merged_probe": nan_pt,
                    "vllm_merged_vs_runtime_lora_math500": valid_mr,
                }
                for aid in camp.MANDATORY_GATE1A_VAULTED_IDS
            },
        },
    }
    with pytest.raises(RuntimeError, match="non-finite"):
        validate_gate1a_report_strict(nan_g1a)

    # --- Checks 1, 2, 5: End-to-End `phase_step2_analyze` Synthetic Repository Verification ---
    from types import SimpleNamespace
    import neo_modern.orchestrator as orch_mod
    from neo_modern.data_pipeline import _canonical_hash

    monkeypatch.setattr(
        orch_mod,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_mod.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    store: Dict[str, Any] = {}
    bytes_store: Dict[str, bytes] = {}
    all_specs = build_step2_specs()
    sched = build_dual_stream_gpu_schedule(all_specs, num_cards=3)
    _c6_counts = orch_mod.CANONICAL_BENCHMARK_ITEM_COUNTS
    _ok_p0_gz_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=_ok_p0_gz_buf, mode="wb") as _gzf:
        for _bn in orch_mod.CORE6_BENCHMARK_NAMES:
            _n = _c6_counts[_bn]
            for _idx in range(_n):
                _iid = f"HumanEval/{_idx}" if _bn == "humaneval_plus" else f"{_bn}_{_idx}"
                _gzf.write((json.dumps({"benchmark": _bn, "id": _iid, "correct": 1.0, "exec_status": "passed"}) + "\n").encode("utf-8"))
    ok_p0_gz_bytes = _ok_p0_gz_buf.getvalue()
    _ok_p0_benches = {_bn: {"n_items": _c6_counts[_bn], "accuracy": 1.0} for _bn in orch_mod.CORE6_BENCHMARK_NAMES}

    def _populate_store(n_mmlu: int = 2000, kchat_gsm_hits: int = 1100, kbare_gsm_hits: int = 100) -> None:
        monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _ch_r4_top({f"mmlu_{i}": [4, 1] for i in range(2000)}))
        monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
        store.clear()
        bytes_store.clear()
        store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [
                {"id": f"mmlu_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)}
                for i in range(n_mmlu)
            ]
        }
        he_ids = [f"HumanEval/{i}" for i in range(164)]
        store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            }
        }
        store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {
                "mmlu_raw_r0_acc": min(1200, n_mmlu) / 2000.0,
                "mmlu_contract_fair_semantic_acc": min(1200, n_mmlu) / 2000.0,
            },
            "gates": {
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
                    }
                }
            },
        }
        _olmo_pre = {
            "model": "allenai/OLMo-2-0425-1B",
            "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
            "gsm8k_first_answer_acc": 0.45,
            "gsm8k_self_terminated_acc": 0.42,
            "threshold": 0.80,
            "olmo2_replication_enabled": True,
            "audit_protocol_hash": "proto_olmo",
            "evaluated_utc": "2026-12-17T00:00:00Z",
        }
        _olmo_pre["precondition_sha256"] = _canonical_hash(_olmo_pre)
        store["llm_neo_stage2_2027/step2_corpora/olmo2_orig_precondition.json"] = _olmo_pre
        store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json"] = {
            "run_id": "orig_olmo2_0425_1b",
            "three_scores_summary": {"gsm8k_natural_eos_before_delim": 1200 / 1319.0},
        }
        store[f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json"] = [
            {"id": f"gsm_{i}", "natural_eos_before_next_question": (i < 1200)} for i in range(1319)
        ]
        _bound12_r4 = camp.verify_addendum3_preregistration_binding(
            Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
        )
        _hq_sha_r4 = "1" * 64
        _ha_sha_r4 = "2" * 64

        math_ids = [f"math1600_{i}" for i in range(1600)]
        gsm_ids = [f"gsm_{i}" for i in range(1319)]
        for sp in all_specs:
            gpu_tag = f"NVIDIA_A100_SEED_{sp.seed}"
            is_kb = "_armKbare_" in sp.run_id
            g_hits = kbare_gsm_hits if is_kb else kchat_gsm_hits
            nat_hits = 1200
            pf_name = f"paired_{sp.run_id}.jsonl.gz"
            store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "macro_avg": 1.0,
                "paired_file": pf_name,
                "benchmarks": _ok_p0_benches,
            }
            bytes_store[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_name}"] = ok_p0_gz_bytes
            store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": gpu_tag, "uuid": f"GPU-{sp.seed}"}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": gpu_tag, "uuid": f"GPU-{sp.seed}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": g_hits / 1319.0,
                    "gsm8k_self_terminated_acc": g_hits / 1319.0,
                    "gsm8k_natural_eos_before_delim": nat_hits / 1319.0,
                    "mmlu_raw_r0_acc": min(1000, n_mmlu) / 2000.0,
                    "mmlu_contract_fair_semantic_acc": min(1150, n_mmlu) / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "questions_sha256": _hq_sha_r4,
                        "answers_sha256": _ha_sha_r4,
                        "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": 700 / 1600.0},
                    },
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 60 / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 92 / 164.0},
                        }
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "questions_sha256": _hq_sha_r4,
                "answers_sha256": _ha_sha_r4,
                "ids": math_ids,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
            }
            store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids[i],
                    "first_answer_correct": (1.0 if i < g_hits else 0.0),
                    "natural_eos_before_next_question": (i < nat_hits),
                    "self_terminated_correct": (1.0 if (i < g_hits and i < nat_hits) else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [
                        {"id": f"mmlu_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1150 else 0.0)}
                        for i in range(n_mmlu)
                    ]
                }
                store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 60 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 92 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched.items():
            store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": _bound12_r4,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        for sd in (31001, 31002):
            w_rid = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
            kc_rid_sd = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
            w_st_hits = 950
            w_eos_hits = 1200
            w_st_acc = w_st_hits / 1319.0
            kb_st_acc = kbare_gsm_hits / 1319.0
            w_eos_rate = w_eos_hits / 1319.0
            store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w_rid}.json"] = {
                "run_id": w_rid,
                "weights_sha256": "a" * 64,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"NVIDIA_A100_SEED_{sd}", "uuid": f"GPU-{sd}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": w_st_acc,
                    "gsm8k_self_terminated_acc": w_st_acc,
                    "gsm8k_natural_eos_before_delim": w_eos_rate,
                },
                "gates": {
                    "math_heldout_1600": {
                        "questions_sha256": _hq_sha_r4,
                        "answers_sha256": _ha_sha_r4,
                        "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": 700 / 1600.0},
                    },
                    "five_bucket_position_kl_1c": {"scalar_kl_full_vocab": 0.15 * 0.85},
                },
            }
            store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{w_rid}.json"] = {
                "run_id": w_rid,
                "questions_sha256": _hq_sha_r4,
                "answers_sha256": _ha_sha_r4,
                "ids": math_ids,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
            }
            store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{w_rid}.json"] = [
                {
                    "id": gsm_ids[i],
                    "first_answer_correct": (1.0 if i < w_st_hits else 0.0),
                    "natural_eos_before_next_question": (i < w_eos_hits),
                    "self_terminated_correct": (1.0 if (i < w_st_hits and i < w_eos_hits) else 0.0),
                }
                for i in range(1319)
            ]
            store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"] = {
                "run_id": w_rid,
                "seed": sd,
                "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
                "source_kbare_run_id": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}",
                "source_kchat_run_id": kc_rid_sd,
                "calibration_probe_ids": [f"probe_even_{2 * j}" for j in range(32)],
                "verification_probe_ids": [f"probe_odd_{2 * j + 1}" for j in range(32)],
                "kbare_calibration_kl": 0.20,
                "kbare_verification_kl": 0.20,
                "solver_result": {
                    "converged_within_tol": True,
                    "lambda_star": 0.85,
                    "achieved_calibration_kl": 0.196,
                    "relative_error": 0.02,
                },
                "lambda_star": 0.85,
                "kchat_lambda_verification_kl": 0.198,
                "verification_relative_error": 0.01,
                "verification_within_5pct": True,
                "w_lambda_gsm8k_natural_eos": w_eos_rate,
                "w_lambda_gsm8k_self_terminated_acc": w_st_acc,
                "kbare_gsm8k_self_terminated_acc": kb_st_acc,
                "self_terminated_advantage_over_kbare": (w_st_hits - kbare_gsm_hits) / 1319.0,
                "exported_weights_sha256": "a" * 64,
                "dose_response_curve": (
                    [
                        {
                            "lambda": x,
                            "run_id": (
                                w_rid
                                if x == 0.85
                                else (
                                    kc_rid_sd
                                    if x == 1.0
                                    else f"p2_qwen3_1p7b_armKchat_doselam{str(x).replace('.', 'p')}_s31001"
                                )
                            ),
                            "scalar_kl": 0.15 * x,
                            "gsm8k_natural_eos_before_delim": (
                                w_eos_rate if x in (0.85, 1.0) else 0.90
                            ),
                            "gsm8k_self_terminated_acc": (
                                w_st_acc if x == 0.85 else ((kchat_gsm_hits / 1319.0) if x == 1.0 else 0.72)
                            ),
                            "heldout1600_fair_first_acc": 700 / 1600.0,
                        }
                        for x in (0.0, 0.25, 0.50, 0.75, 0.85, 1.0, 1.25)
                    ]
                    if sd == 31001
                    else []
                ),
            }
        _inject_r9_mandatory_store_fields(
            store,
            math_ids=math_ids,
            gsm_ids=gsm_ids,
            hq_sha=_hq_sha_r4,
            ha_sha=_ha_sha_r4,
            s31001_gpu_name="NVIDIA_A100_SEED_31001",
            s31001_gpu_uuid="GPU-31001",
            bytes_dict=bytes_store,
        )

    class _MockApi:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha="rev_r4_0001", private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return list(set(store.keys()) | set(bytes_store.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            for op in operations:
                store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    dl_cache = tmp_path / "hf_mock_dl"
    dl_cache.mkdir()

    def _mock_hf_download(
        repo_id: str,
        repo_type: str,
        filename: str,
        token: str,
        revision: Any = None,
        cache_dir: Any = None,
        force_download: bool = False,
    ) -> str:
        out_f = dl_cache / filename.replace("/", "__")
        if filename in bytes_store:
            out_f.write_bytes(bytes_store[filename])
            return str(out_f)
        if filename not in store:
            raise FileNotFoundError(filename)
        out_f.write_text(json.dumps(store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_MockApi(), "mock_tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _mock_hf_download)

    # Valid 26-run baseline -> succeeds and writes ALL_H200_DONE.json!
    _populate_store(n_mmlu=2000)
    w_ok = tmp_path / "syn_ok"
    w_ok.mkdir()
    syn_ok = phase_step2_analyze(w_ok)
    assert syn_ok["outcome_tree"]["outcome"] == "Outcome_II_Primarily_Contract_And_Source_Data_Transfer"
    assert (w_ok / "ALL_H200_DONE.json").is_file()

    # Counterexample 1 (P0-11): 1,999 MMLU items MUST fail closed (`expected 2000 paired items`)!
    _populate_store(n_mmlu=1999)
    w_1999 = tmp_path / "syn_1999"
    w_1999.mkdir()
    with pytest.raises(ValueError, match="expected 2000 paired items"):
        phase_step2_analyze(w_1999)
    assert not (w_1999 / "ALL_H200_DONE.json").exists()

    # Counterexample 2 (Addendum 3 §2.3): Ineligible 3-seed stopping gain (+20.09 pp < +30.0 pp) with pre-existing s31004 files MUST fail closed!
    _populate_store(n_mmlu=2000, kchat_gsm_hits=365, kbare_gsm_hits=100)  # (365-100)/1319 = +20.09 pp -> ineligible!
    for sp_e in build_step2_extension_31004_specs():
        store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp_e.run_id}.json"] = {
            "ids": [f"math1600_{i}" for i in range(1600)],
            "fair_first_answer_correct": [1.0] * 700 + [0.0] * 900,
        }
    w_inelig = tmp_path / "syn_inelig_31004"
    w_inelig.mkdir()
    with pytest.raises(RuntimeError, match="Ineligible s31004 extension artifacts detected"):
        phase_step2_analyze(w_inelig)
    assert not (w_inelig / "ALL_H200_DONE.json").exists()

    # Counterexample 5A (P0-12/14): Seed 31001 report reused as seed 31002 MUST fail closed!
    _populate_store(n_mmlu=2000)
    store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31002.json"] = dict(store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"])
    w_dup_sd = tmp_path / "syn_dup_seed"
    w_dup_sd.mkdir()
    with pytest.raises(RuntimeError, match="'seed'==31002"):
        phase_step2_analyze(w_dup_sd)
    assert not (w_dup_sd / "ALL_H200_DONE.json").exists()

    # Counterexample 5B (P0-12/14): `converged_within_tol=False` with calibration error 0.15 & verification error 0.02 MUST fail closed!
    _populate_store(n_mmlu=2000)
    bad_cal = dict(store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31002.json"])
    bad_cal["solver_result"] = {
        "target_kl": 0.20,
        "rel_tol": 0.005,
        "converged_within_tol": False,
        "converged_within_5pct": False,
        "lambda_star": 1.25,
        "achieved_calibration_kl": 0.17,
        "relative_error": 0.15,
        "iterations": 3,
        "search_trace": [[0.0, 0.0], [1.0, 0.136], [1.25, 0.17]],
    }
    bad_cal["lambda_star"] = 1.25
    store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31002.json"] = bad_cal
    w_bad_cal = tmp_path / "syn_bad_cal"
    w_bad_cal.mkdir()
    with pytest.raises(RuntimeError, match="did not converge|contradicts recomputed 5% adjudicability"):
        phase_step2_analyze(w_bad_cal)
    assert not (w_bad_cal / "ALL_H200_DONE.json").exists()

    # Counterexample 5C (P0-12/14): `lambda_star=NaN` MUST fail closed!
    _populate_store(n_mmlu=2000)
    bad_nan = dict(store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31002.json"])
    bad_nan["lambda_star"] = float("nan")
    store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31002.json"] = bad_nan
    with pytest.raises(RuntimeError, match="non-finite"):
        validate_w_lambda_report_strict(bad_nan, expected_seed=31002)


def test_21_astra_round5_all_counterexamples_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Astra Round-5 counterexamples (`36_prerun_l_gate_round5_astra_ultra.md`):
      1. P0-11: Non-binary finite score (`2.0`) and `None` item ID MUST be rejected before string conversion.
      2. Addendum 3 §2.3: Recovery-only miss with established mathematical equivalence (`T-R = 0.00 pp`, TOST `True`)
         is strictly ineligible for `s31004`; concurrent simultaneous launchers racing on the same unlocked snapshot
         enforce atomic CAS locking so ONLY ONE commits the lock and the other fails before training!
      3. P0-10: External wrapper on frozen `data_pipeline.execute_python_code_sandbox` propagates second-extraction
         (`last_def`) `OSError` and interpreter script-open failure (`rc=2`) as `RuntimeError` while keeping frozen
         hashes untouched; sidecar missing payload before boot sentinel raises `RuntimeError`; remote `s31004`
         `p0/paired_*.jsonl.gz` `sandbox_error:OSError` fails closed in `phase_step2_analyze`.
      4. P0-02/05: Truncated 1-row cached `qwen3_probe.jsonl` (`!= CANONICAL_QWEN3_PROBE_SHA256`) fails closed in
         `phase_step1_audit` and `validate_gate1a_report_strict`.
      5. P0-12/14: Changing 1 `K_bare` GSM8K paired score (`330/1319` -> `329/1319 = 24.943 pp`) with stale `W_lambda`
         report raises `RuntimeError`; identical calibration/verification probe IDs, duplicate `0.0` doses with `NaN`
         KL & `inf` Heldout, and `"x" * 64` non-hex SHA-256 all fail closed.
    """
    import concurrent.futures
    import subprocess
    import threading
    import sys
    import types
    from types import SimpleNamespace
    import huggingface_hub
    import transformers
    import neo_modern.contract_audit_eval as cae
    import neo_modern.data_pipeline as dp
    import neo_modern.tools.run_post_review_campaign as camp
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", dp._canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    from neo_modern.eval_harness import EvalConfig
    from neo_modern.step2_supervision_matrix import build_step2_extension_31004_specs
    from neo_modern.tools.wave3_decisive_verification import CANONICAL_QWEN3_PROBE_SHA256

    # Frozen files remain 100% byte-identical!
    verify_frozen_stage2_files_untouched(log_banner=False)

    # --- 1. P0-11: Binary `{0.0, 1.0}` enforcement & `None` ID rejection ---
    with pytest.raises(ValueError, match="binary correctness score"):
        _align_and_validate_paired_vector_by_id(["q1", "q2"], [1.0, 2.0], reference_ids=None, expected_count=2, label="bad_2p0")
    with pytest.raises(ValueError, match="missing or non-string/int item ID None"):
        _align_and_validate_paired_vector_by_id([None, "q2"], [1.0, 0.0], reference_ids=None, expected_count=2, label="bad_none_id")

    # --- 2A. Addendum 3 §2.3: Recovery-only miss with established equivalence (`T-R = 0.00`, `tost_equivalent_90ci=True`) is INELIGIBLE ---
    rec_only_miss = {
        "outcome": "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping",
        "seed_ids": [31001, 31002, 31003],
        "Kchat_minus_Kbare_selfterm_gsm8k": {"diff": 0.75815, "per_seed_diffs": [0.75, 0.76, 0.76], "holm_p_value": 0.0005},
        "T_minus_R_math1600": {
            "diff": 0.0,
            "per_seed_diffs": [0.0, 0.0, 0.0],
            "ci_low": 0.0,
            "ci_high": 0.0,
            "holm_p_value": 1.0,
            "tost_90ci_low": 0.0,
            "tost_90ci_high": 0.0,
            "tost_equivalent_90ci": True,
        },
        "max_interface_recovery_ratio": 0.40,
    }
    assert is_eligible_for_one_time_31004_extension(rec_only_miss) is False

    # --- 2B. Concurrent simultaneous `phase_step2_extension_31004` launchers on same unlocked snapshot: AT MOST ONE acquires lock! ---
    elig_out3 = {
        "outcome": "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping",
        "seed_ids": [31001, 31002, 31003],
        "Kchat_minus_Kbare_selfterm_gsm8k": {"diff": 0.65, "per_seed_diffs": [0.64, 0.65, 0.66], "holm_p_value": 0.001},
        "T_minus_R_math1600": {
            "diff": 0.02375,
            "per_seed_diffs": [0.02, 0.025, 0.02625],
            "ci_low": -0.002,
            "ci_high": 0.052,
            "holm_p_value": 0.07,
            "tost_margin": 0.02,
            "tost_90ci_low": 0.001,
            "tost_90ci_high": 0.045,
            "tost_equivalent_90ci": False,
        },
    }
    assert is_eligible_for_one_time_31004_extension(elig_out3) is True

    cas_math_ids = [f"m1600_{i:04d}" for i in range(1600)]
    cas_gsm_ids = [f"gsm8k_{i}" for i in range(1319)]
    cas_he_ids = [f"HumanEval/{i}" for i in range(164)]
    cas_store: Dict[str, Any] = {}
    cas_bytes: Dict[str, bytes] = {}
    cas_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
        "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
    }
    cas_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
        "humaneval_plus": {
            "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": cas_he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": cas_he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
        }
    }
    cas_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
        "run_id": "orig_qwen3_1p7b_base",
        "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
        "gates": {
            "code_contract_grid_1e": {
                "humaneval_plus": {
                    "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                    "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
                }
            }
        },
    }
    cas_t_m, cas_r_m, cas_n_m, cas_kc_m = [], [], [], []
    cas_kc_g, cas_kb_g, cas_t_g = [], [], []
    for _sd_c in (31001, 31002, 31003):
        _gpu_c = {"name": f"PRO6000_{_sd_c}", "uuid": f"GPU-CAS-{_sd_c}"}
        _cas_arms = [
            ("R", f"p2_qwen3_1p7b_armR_source_sft_r8_lr2e-05_s{_sd_c}", 700, 900),
            ("N", f"p2_qwen3_1p7b_armN_nonmath_seqkd_r8_lr2e-05_s{_sd_c}", 700, 900),
            ("T", f"p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s{_sd_c}", 738, 900),
            ("K_bare", f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{_sd_c}", 700, 100),
            ("K_chat", f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{_sd_c}", 738, 1100),
        ]
        if _sd_c in (31001, 31002):
            _cas_arms.extend(
                [
                    ("P", f"p2_qwen3_1p7b_armP_prefixonly_align1_std_r8_lr2e-05_s{_sd_c}", 720, 900),
                    ("E", f"p2_qwen3_1p7b_armE_eosonly_align0_ceonly_r8_lr2e-05_s{_sd_c}", 720, 900),
                ]
            )
        for _arm_k, _rid_c, _mh_c, _gh_c in _cas_arms:
            _mv_c = [1.0 if i < _mh_c else 0.0 for i in range(1600)]
            _gv_c = [1.0 if i < _gh_c else 0.0 for i in range(1319)]
            cas_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{_rid_c}.json"] = {
                "run_id": _rid_c,
                "ids": cas_math_ids,
                "fair_first_answer_correct": _mv_c,
                "fair_self_terminated_correct": _mv_c,
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            cas_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{_rid_c}.json"] = {
                "run_id": _rid_c,
                "macro_avg": 1.0,
                "paired_file": f"paired_{_rid_c}.jsonl.gz",
            }
            cas_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_rid_c}.json"] = {
                "run_id": _rid_c,
                "hardware_and_stack": {"assigned_physical_gpu": _gpu_c, "gpus": [{"index": 0, **_gpu_c}]},
                "training_hardware_and_stack": {
                    "run_id": _rid_c,
                    "assigned_physical_gpu": _gpu_c,
                    "gpus": [{"index": 0, **_gpu_c}],
                    "host_provenance_history": [{"segment_start_step": 0, "assigned_physical_gpu": _gpu_c, "gpu_devices": [{"index": 0, **_gpu_c}]}],
                },
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": _gh_c / 1319.0,
                    "gsm8k_self_terminated_acc": _gh_c / 1319.0,
                    "gsm8k_natural_eos_before_delim": _gh_c / 1319.0,
                    "mmlu_raw_r0_acc": 1000 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1150 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": _mh_c / 1600.0,
                            "self_terminated_accuracy": _mh_c / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        }
                    },
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 88 / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 96 / 164.0},
                        }
                    },
                },
            }
            cas_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{_rid_c}.json"] = [
                {
                    "id": cas_gsm_ids[i],
                    "first_answer_correct": _gv_c[i],
                    "natural_eos_before_next_question": (i < _gh_c),
                    "self_terminated_correct": _gv_c[i],
                }
                for i in range(1319)
            ]
            if _arm_k == "T":
                cas_t_m.append(_mv_c)
                cas_t_g.append(_gv_c)
            elif _arm_k == "R":
                cas_r_m.append(_mv_c)
            elif _arm_k == "N":
                cas_n_m.append(_mv_c)
            elif _arm_k == "K_bare":
                cas_kb_g.append(_gv_c)
            elif _arm_k == "K_chat":
                cas_kc_m.append(_mv_c)
                cas_kc_g.append(_gv_c)
                cas_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{_rid_c}.json"] = {
                    "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1150 else 0.0)} for i in range(2000)]
                }
                cas_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{_rid_c}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": cas_he_ids, "per_item_scores": [1.0 if i < 88 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": cas_he_ids, "per_item_scores": [1.0 if i < 96 else 0.0 for i in range(164)]},
                    }
                }
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", dp._canonical_hash({f"m_{i}": [4, 1] for i in range(2000)}))
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    _inject_r9_mandatory_store_fields(
        cas_store,
        math_ids=cas_math_ids,
        gsm_ids=cas_gsm_ids,
        hq_sha="1" * 64,
        ha_sha="2" * 64,
        s31001_gpu_name="PRO6000_31001",
        s31001_gpu_uuid="GPU-CAS-31001",
        olmo_nat_cnt=900,
        bytes_dict=cas_bytes,
    )
    _cas_rec_m = camp.compute_interface_recovery_ratio(
        [1.0 if i < 1200 else 0.0 for i in range(2000)],
        [1.0 if i < 1000 else 0.0 for i in range(2000)],
        [1.0 if i < 1200 else 0.0 for i in range(2000)],
        [1.0 if i < 1150 else 0.0 for i in range(2000)],
        ids_raw_orig=[f"m_{i}" for i in range(2000)],
        ids_raw_kd=[f"m_{i}" for i in range(2000)],
        ids_fair_orig=[f"m_{i}" for i in range(2000)],
        ids_fair_kd=[f"m_{i}" for i in range(2000)],
        is_code_domain=False,
    )
    _cas_rec_c = camp.compute_interface_recovery_ratio(
        [1.0 if i < 100 else 0.0 for i in range(164)],
        [1.0 if i < 88 else 0.0 for i in range(164)],
        [1.0 if i < 100 else 0.0 for i in range(164)],
        [1.0 if i < 96 else 0.0 for i in range(164)],
        ids_raw_orig=cas_he_ids,
        ids_raw_kd=cas_he_ids,
        ids_fair_orig=cas_he_ids,
        ids_fair_kd=cas_he_ids,
        is_code_domain=True,
    )
    _cas_max_rec = max(float(x["recovery_ratio_R"]) for x in (_cas_rec_m, _cas_rec_c) if x["applicable"] and x["recovery_ratio_R"] is not None)
    genuine_cas_out3 = evaluate_step2_outcome_tree(
        heldout_math_T_per_seed=cas_t_m,
        heldout_math_R_per_seed=cas_r_m,
        heldout_math_N_per_seed=cas_n_m,
        gsm8k_self_term_Kchat_per_seed=cas_kc_g,
        gsm8k_self_term_Kbare_per_seed=cas_kb_g,
        heldout_math_Kchat_per_seed=cas_kc_m,
        gsm8k_self_term_T_per_seed=cas_t_g,
        max_interface_recovery_ratio=_cas_max_rec,
        item_ids_math=cas_math_ids,
        item_ids_gsm=cas_gsm_ids,
    )
    assert is_eligible_for_one_time_31004_extension(genuine_cas_out3) is True
    cas_store[f"{STEP2_AUDIT_HF_DIR}/final_post_review_statistical_synthesis.json"] = {
        "outcome_tree": genuine_cas_out3,
        "eligible_for_one_time_31004_extension": True,
        "outcome_tree_4seed_extension_31004": None,
    }
    snap_barrier = threading.Barrier(2)
    cas_lock = threading.Lock()
    state_rev = {"sha": "rev_initial_0001"}

    class _CasMockApi:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            with cas_lock:
                return SimpleNamespace(sha=state_rev["sha"], private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            snap_barrier.wait(timeout=5.0)
            with cas_lock:
                return list(set(cas_store.keys()) | set(cas_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            with cas_lock:
                if parent_commit is not None and parent_commit != state_rev["sha"]:
                    raise RuntimeError(f"412 Precondition Failed: stale parent_commit={parent_commit} != {state_rev['sha']}")
                for op in operations:
                    cas_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))
                state_rev["sha"] = "rev_locked_0002"

    cas_api = _CasMockApi()
    cas_dl_dir = tmp_path / "cas_dl"
    cas_dl_dir.mkdir()

    def _cas_dl(
        repo_id: str,
        repo_type: str,
        filename: str,
        token: str,
        revision: Any = None,
        cache_dir: Any = None,
        force_download: bool = False,
    ) -> str:
        p = cas_dl_dir / f"{threading.get_ident()}_{filename.replace('/', '__')}"
        with cas_lock:
            if filename in cas_bytes:
                p.write_bytes(cas_bytes[filename])
                return str(p)
            obj = cas_store[filename]
        p.write_text(json.dumps(obj), encoding="utf-8")
        return str(p)

    import neo_modern.orchestrator as orch_mod
    monkeypatch.setattr(
        orch_mod,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_mod.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    reached_post_lock = []
    _bound_cas21 = camp.verify_addendum3_preregistration_binding(
        Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
    )
    monkeypatch.setattr(camp, "verify_addendum3_preregistration_binding", lambda *a, **k: _bound_cas21)
    monkeypatch.setattr(camp, "_startup_preflight_banner", lambda *a, **k: {})
    monkeypatch.setattr(
        camp,
        "_collect_hardware_and_stack_provenance",
        lambda: {
            "assigned_physical_gpu": {"name": "PRO6000_EXT", "uuid": "GPU-EXT31004"},
            "gpus": [{"index": 0, "name": "PRO6000_EXT", "uuid": "GPU-EXT31004"}],
        },
    )
    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (cas_api, "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _cas_dl)

    def _stop_after_lock() -> int:
        reached_post_lock.append(threading.get_ident())
        raise StopIteration("reached_post_lock_sentinel")

    monkeypatch.setattr(camp, "_resolve_assigned_physical_gpu_index", _stop_after_lock)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(camp.phase_step2_extension_31004, tmp_path / "ext_w1")
        f2 = ex.submit(camp.phase_step2_extension_31004, tmp_path / "ext_w2")
        outcomes_race = []
        for f in (f1, f2):
            try:
                f.result()
            except BaseException as exc_r:
                outcomes_race.append(type(exc_r).__name__)
    assert sorted(outcomes_race) == ["RuntimeError", "StopIteration"]
    assert len(reached_post_lock) == 1

    # --- 3A. P0-10: Second-extraction (`last_def`) `OSError` and interpreter cannot-open-script (`rc=2`) MUST raise RuntimeError ---
    real_dp_run = dp.subprocess.run
    call_counter = {"n": 0}

    def _second_call_oserror(cmd: Any, *a: Any, **kw: Any) -> Any:
        call_counter["n"] += 1
        if call_counter["n"] == 2:
            raise OSError("simulated second extraction launcher OSError")
        return real_dp_run(cmd, *a, **kw)

    code_item = {
        "id": "HumanEval/0",
        "question": "def f(x):\n",
        "entry_point": "f",
        "test_code": "def check(c):\n    assert c(1) == 2\n",
    }
    multi_block_gen = "```python\ndef f(x):\n    return x + 1\n```\nNow refined:\n```python\ndef f(x):\n    return int(x) + 1\n```"

    raw_code_recs = [{"id": "HumanEval/0", "text": multi_block_gen, "num_tokens": 20, "finish_reason": "stop", "stop_reason": None}]
    monkeypatch.setattr(dp.subprocess, "run", _second_call_oserror)
    with pytest.raises(RuntimeError, match="sandbox_error:OSError"):
        dp._score_code_records("humaneval_plus", [code_item], raw_code_recs, EvalConfig(), [], 6.0)

    def _cannot_open_script_run(cmd: Any, *a: Any, **kw: Any) -> Any:
        return subprocess.CompletedProcess(cmd, 2, "", "python3: can't open file '/tmp/run_test.py': [Errno 2] No such file\n")

    monkeypatch.setattr(dp.subprocess, "run", _cannot_open_script_run)
    with pytest.raises(RuntimeError, match="sandbox_error:RuntimeError"):
        dp._score_code_records("humaneval_plus", [code_item], raw_code_recs, EvalConfig(), [], 6.0)
    monkeypatch.setattr(dp.subprocess, "run", real_dp_run)

    # Sidecar missing payload before boot sentinel -> raises RuntimeError (NOT ordinary model failure!)
    real_cae_popen = cae.subprocess.Popen

    def _unlink_payload_before_popen(cmd: Any, *a: Any, **kw: Any) -> Any:
        boot_script = Path(str(cmd[-1]))
        for pf in boot_script.parent.glob("payload_*.py"):
            pf.unlink(missing_ok=True)
        return real_cae_popen(cmd, *a, **kw)

    monkeypatch.setattr(cae, "_probe_linux_unshare_support", lambda: False)
    monkeypatch.setattr(cae.subprocess, "Popen", _unlink_payload_before_popen)
    with pytest.raises(RuntimeError, match="before boot acknowledgement"):
        cae._execute_isolated_untrusted_python("def f(x):\n    return x + 1\n", "assert f(1) == 2\n", "f")
    monkeypatch.setattr(cae.subprocess, "Popen", real_cae_popen)

    # --- 4. P0-02/05: Truncated 1-row cached `qwen3_probe.jsonl` MUST fail closed in `phase_step1_audit` BEFORE scoring! ---
    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (SimpleNamespace(list_repo_files=lambda *a, **k: []), "tok"))
    w_s1 = tmp_path / "step1_trunc_probe"
    (w_s1 / "data_cache").mkdir(parents=True)
    (w_s1 / "data_cache" / "qwen3_probe.jsonl").write_text('{"id":"p0","prompt":"hi","response":"there"}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="qwen3_probe.jsonl SHA-256 mismatch"):
        camp.phase_step1_audit(w_s1)

    # --- 3B & 5. End-to-End `phase_step2_analyze`: remote `s31004` `sandbox_error:OSError` + stale `W_lambda` 1-item `K_bare` change + invalid probe/dose/hex ---
    import neo_modern.orchestrator as orch_r5
    from neo_modern.data_pipeline import _canonical_hash as _ch_r5

    monkeypatch.setattr(
        orch_r5,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_r5.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    r5_store: Dict[str, Any] = {}
    r5_bytes_store: Dict[str, bytes] = {}
    all_specs = build_step2_specs()
    sched = build_dual_stream_gpu_schedule(all_specs, num_cards=3)
    _ok_gz_b = io.BytesIO()
    with gzip.GzipFile(fileobj=_ok_gz_b, mode="wb") as _gzf:
        for _bn in orch_r5.CORE6_BENCHMARK_NAMES:
            for _idx in range(orch_r5.CANONICAL_BENCHMARK_ITEM_COUNTS[_bn]):
                _iid = f"HumanEval/{_idx}" if _bn == "humaneval_plus" else f"{_bn}_{_idx}"
                _gzf.write((json.dumps({"benchmark": _bn, "id": _iid, "correct": 1.0, "exec_status": "passed"}) + "\n").encode("utf-8"))
    ok_p0_bytes = _ok_gz_b.getvalue()
    _ok_r5_benches = {_bn: {"n_items": orch_r5.CANONICAL_BENCHMARK_ITEM_COUNTS[_bn], "accuracy": 1.0} for _bn in orch_r5.CORE6_BENCHMARK_NAMES}

    def _build_r5_store(t_math_hits: int = 700, r_math_hits: int = 700, kb_s2_hits: int = 100, w_s2_hits: int = 430, stale_w_s2_kb_hits: int | None = None) -> None:
        r5_store.clear()
        r5_bytes_store.clear()
        r5_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        he_ids = [f"HumanEval/{i}" for i in range(164)]
        r5_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            }
        }
        r5_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
                    }
                }
            },
        }
        _olmo_p5 = {
            "model": "allenai/OLMo-2-0425-1B",
            "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
            "gsm8k_first_answer_acc": 0.45,
            "gsm8k_self_terminated_acc": 0.42,
            "threshold": 0.80,
            "olmo2_replication_enabled": True,
            "audit_protocol_hash": "proto_olmo",
            "evaluated_utc": "2026-12-17T00:00:00Z",
        }
        _olmo_p5["precondition_sha256"] = _ch_r5(_olmo_p5)
        r5_store["llm_neo_stage2_2027/step2_corpora/olmo2_orig_precondition.json"] = _olmo_p5
        r5_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json"] = {
            "run_id": "orig_olmo2_0425_1b",
            "three_scores_summary": {"gsm8k_natural_eos_before_delim": 1200 / 1319.0},
        }
        r5_store[f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json"] = [
            {"id": f"g_{i}", "natural_eos_before_next_question": (i < 1200)} for i in range(1319)
        ]
        _bound12_r5 = camp.verify_addendum3_preregistration_binding(
            Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
        )
        _hq_sha_r5 = "1" * 64
        _ha_sha_r5 = "2" * 64

        math_ids = [f"m1600_{i}" for i in range(1600)]
        gsm_ids = [f"g_{i}" for i in range(1319)]
        for sp in all_specs:
            gh = (kb_s2_hits if sp.seed == 31002 else 100) if "_armKbare_" in sp.run_id else 1100
            nat_h = 1200
            mh = t_math_hits if "_armT_" in sp.run_id else r_math_hits
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r5_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "macro_avg": 1.0,
                "paired_file": pf_n,
                "benchmarks": _ok_r5_benches,
            }
            r5_bytes_store[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok_p0_bytes
            r5_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"A100_{sp.seed}", "uuid": f"U-{sp.seed}"}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": f"A100_{sp.seed}", "uuid": f"U-{sp.seed}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": gh / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": nat_h / 1319.0,
                    "mmlu_raw_r0_acc": 1000 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1150 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "questions_sha256": _hq_sha_r5,
                        "answers_sha256": _ha_sha_r5,
                        "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": mh / 1600.0},
                    },
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 60 / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 92 / 164.0},
                        }
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            r5_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "questions_sha256": _hq_sha_r5,
                "answers_sha256": _ha_sha_r5,
                "ids": math_ids,
                "fair_first_answer_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
            }
            r5_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids[i],
                    "first_answer_correct": (1.0 if i < gh else 0.0),
                    "natural_eos_before_next_question": (i < nat_h),
                    "self_terminated_correct": (1.0 if (i < gh and i < nat_h) else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r5_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1150 else 0.0)} for i in range(2000)]
                }
                r5_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 60 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 92 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched.items():
            r5_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": _bound12_r5,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        for sd in (31001, 31002):
            w_rid = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
            kc_rid_sd5 = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
            w_hits = w_s2_hits if sd == 31002 else 950
            rep_kb_hits = (stale_w_s2_kb_hits if stale_w_s2_kb_hits is not None else kb_s2_hits) if sd == 31002 else 100
            r5_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w_rid}.json"] = {
                "run_id": w_rid,
                "weights_sha256": "b" * 64,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"A100_{sd}", "uuid": f"U-{sd}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": w_hits / 1319.0,
                    "gsm8k_self_terminated_acc": w_hits / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "questions_sha256": _hq_sha_r5,
                        "answers_sha256": _ha_sha_r5,
                        "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": r_math_hits / 1600.0},
                    },
                    "five_bucket_position_kl_1c": {"scalar_kl_full_vocab": 0.15 * 0.85},
                },
            }
            r5_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{w_rid}.json"] = {
                "run_id": w_rid,
                "questions_sha256": _hq_sha_r5,
                "answers_sha256": _ha_sha_r5,
                "ids": math_ids,
                "fair_first_answer_correct": [1.0 if i < r_math_hits else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < r_math_hits else 0.0 for i in range(1600)],
            }
            r5_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{w_rid}.json"] = [
                {
                    "id": gsm_ids[i],
                    "first_answer_correct": (1.0 if i < w_hits else 0.0),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < w_hits and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            r5_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"] = {
                "run_id": w_rid,
                "seed": sd,
                "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
                "source_kbare_run_id": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}",
                "source_kchat_run_id": kc_rid_sd5,
                "calibration_probe_ids": [f"p_even_{2 * j}" for j in range(32)],
                "verification_probe_ids": [f"p_odd_{2 * j + 1}" for j in range(32)],
                "kbare_calibration_kl": 0.20,
                "kbare_verification_kl": 0.20,
                "solver_result": {"converged_within_tol": True, "lambda_star": 0.85, "achieved_calibration_kl": 0.196, "relative_error": 0.02},
                "lambda_star": 0.85,
                "kchat_lambda_verification_kl": 0.198,
                "verification_relative_error": 0.01,
                "verification_within_5pct": True,
                "w_lambda_gsm8k_natural_eos": 1200 / 1319.0,
                "w_lambda_gsm8k_self_terminated_acc": w_hits / 1319.0,
                "kbare_gsm8k_self_terminated_acc": rep_kb_hits / 1319.0,
                "self_terminated_advantage_over_kbare": (w_hits - rep_kb_hits) / 1319.0,
                "exported_weights_sha256": "b" * 64,
                "dose_response_curve": (
                    [
                        {
                            "lambda": x,
                            "run_id": (
                                w_rid
                                if x == 0.85
                                else (
                                    kc_rid_sd5
                                    if x == 1.0
                                    else f"p2_qwen3_1p7b_armKchat_doselam{str(x).replace('.', 'p')}_s31001"
                                )
                            ),
                            "scalar_kl": 0.15 * x,
                            "gsm8k_natural_eos_before_delim": (1200 / 1319.0 if x in (0.85, 1.0) else 0.90),
                            "gsm8k_self_terminated_acc": (w_hits / 1319.0 if x == 0.85 else ((1100 / 1319.0) if x == 1.0 else 0.72)),
                            "heldout1600_fair_first_acc": r_math_hits / 1600.0,
                        }
                        for x in (0.0, 0.25, 0.50, 0.75, 0.85, 1.0, 1.25)
                    ]
                    if sd == 31001
                    else []
                ),
            }
        _inject_r9_mandatory_store_fields(
            r5_store,
            math_ids=math_ids,
            gsm_ids=gsm_ids,
            hq_sha=_hq_sha_r5,
            ha_sha=_ha_sha_r5,
            s31001_gpu_name="A100_31001",
            s31001_gpu_uuid="U-31001",
            bytes_dict=r5_bytes_store,
        )

    class _R5Api:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha="rev_r5_0001", private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return list(set(r5_store.keys()) | set(r5_bytes_store.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            for op in operations:
                r5_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    r5_dl = tmp_path / "r5_dl"
    r5_dl.mkdir()

    def _r5_download(
        repo_id: str,
        repo_type: str,
        filename: str,
        token: str,
        revision: Any = None,
        cache_dir: Any = None,
        force_download: bool = False,
    ) -> str:
        out_f = r5_dl / filename.replace("/", "__")
        if filename in r5_bytes_store:
            out_f.write_bytes(r5_bytes_store[filename])
            return str(out_f)
        out_f.write_text(json.dumps(r5_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R5Api(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r5_download)

    # 5A: One changed K_bare item (101 hits vs stale report's 100 hits -> 329/1319 vs 330/1319) MUST fail closed!
    _build_r5_store(kb_s2_hits=101, w_s2_hits=430, stale_w_s2_kb_hits=100)
    w_stale = tmp_path / "r5_stale_w"
    w_stale.mkdir()
    with pytest.raises(RuntimeError, match="stale kbare_gsm8k_self_terminated_acc"):
        phase_step2_analyze(w_stale)
    assert not (w_stale / "ALL_H200_DONE.json").exists()

    # When report is updated consistently (`329/1319 = 24.943 pp < 25.0 pp`), `all_seeds_passed` is strictly False!
    _build_r5_store(kb_s2_hits=101, w_s2_hits=430, stale_w_s2_kb_hits=101)
    w_consistent_low = tmp_path / "r5_low_w"
    w_consistent_low.mkdir()
    syn_low = phase_step2_analyze(w_consistent_low)
    assert syn_low["w_lambda_kl_matched_adjudication"]["all_seeds_passed"] is False

    # 5B, 5C, 5D: Identical probe-ID sets, duplicate 0.0 doses with NaN/inf, and "x"*64 non-hex SHA-256 all fail closed!
    base_w1 = dict(r5_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"])
    bad_probe_w = {**base_w1, "verification_probe_ids": list(base_w1["calibration_probe_ids"])}
    with pytest.raises(RuntimeError, match="strictly disjoint"):
        validate_w_lambda_report_strict(bad_probe_w, expected_seed=31001)

    bad_dose_w = {
        **base_w1,
        "dose_response_curve": [
            {
                "lambda": 0.0,
                "run_id": f"dup_{k}",
                "scalar_kl": float("nan"),
                "gsm8k_natural_eos_before_delim": 0.9,
                "gsm8k_self_terminated_acc": 0.7,
                "heldout1600_fair_first_acc": float("inf"),
            }
            for k in range(7)
        ],
    }
    with pytest.raises(RuntimeError, match="non-finite"):
        validate_w_lambda_report_strict(bad_dose_w, expected_seed=31001)

    bad_hex_w = {**base_w1, "exported_weights_sha256": "x" * 64}
    with pytest.raises(RuntimeError, match="non-hexadecimal"):
        validate_w_lambda_report_strict(bad_hex_w, expected_seed=31001)

    # 3B: Eligible `+2.375 pp` (`738 - 700 = 38 / 1600 = +2.375 pp`) 3-seed result + bound `s31004` extension
    # with `sandbox_error:OSError` in `p0/paired_*_s31004.jsonl.gz` MUST fail closed!
    _build_r5_store(t_math_hits=738, r_math_hits=700, kb_s2_hits=100, w_s2_hits=430)
    w_3s = tmp_path / "r5_3s_elig"
    w_3s.mkdir()
    syn_3s = phase_step2_analyze(w_3s)
    assert syn_3s["eligible_for_one_time_31004_extension"] is True
    from neo_modern.data_pipeline import _canonical_hash

    elig_sha = _canonical_hash(syn_3s["outcome_tree"])
    ext_specs = build_step2_extension_31004_specs()
    _bound12_ext5 = camp.verify_addendum3_preregistration_binding(
        Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
    )
    r5_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json"] = {
        "seed": 31004,
        "parent_commit": "rev_r5_0001",
        "launcher_nonce": "a1b2c3d4" * 4,
        "eligible_3seed_outcome_sha256": elig_sha,
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": _bound12_ext5,
        "runs": [s.run_id for s in ext_specs],
    }
    r5_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_DONE.json"] = {
        "seed": 31004,
        "status": "done",
        "launcher_nonce": "a1b2c3d4" * 4,
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": _bound12_ext5,
        "eligible_3seed_outcome_sha256": elig_sha,
        "runs_completed": [s.run_id for s in ext_specs],
    }
    for sp_e in ext_specs:
        r5_bytes_store[f"llm_neo_stage2_2027/step2_runs/{sp_e.run_id}/adapter_bundle.tar.gz"] = b"tar_placeholder"
        r5_store[f"llm_neo_stage2_2027/step2_runs/{sp_e.run_id}/vault_sha256.json"] = {
            "run_id": sp_e.run_id,
            "adapter_weights_sha256": "1" * 64,
            "adapter_meta_sha256": "2" * 64,
            "bundle_tar_gz_sha256": hashlib.sha256(b"tar_placeholder").hexdigest(),
        }
        epf = f"paired_{sp_e.run_id}.jsonl.gz"
        r5_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp_e.run_id}.json"] = {
            "run_id": sp_e.run_id,
            "macro_avg": 1.0,
            "paired_file": epf,
            "benchmarks": _ok_r5_benches,
        }
        r5_bytes_store[f"{STEP2_AUDIT_HF_DIR}/p0/{epf}"] = ok_p0_bytes
        e_gh = 100 if "_armKbare_" in sp_e.run_id else 1100
        e_mh = 738 if "_armT_" in sp_e.run_id else 700
        r5_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp_e.run_id}.json"] = {
            "run_id": sp_e.run_id,
            "hardware_and_stack": {"assigned_physical_gpu": {"name": "A100_31004", "uuid": "U-31004"}},
            "training_hardware_and_stack": {"assigned_physical_gpu": {"name": "A100_31004", "uuid": "U-31004"}},
            "three_scores_summary": {
                "gsm8k_first_answer_acc": e_gh / 1319.0,
                "gsm8k_self_terminated_acc": e_gh / 1319.0,
                "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                "mmlu_raw_r0_acc": 1000 / 2000.0,
                "mmlu_contract_fair_semantic_acc": 1150 / 2000.0,
            },
            "gates": {
                "math_heldout_1600": {
                    "questions_sha256": "1" * 64,
                    "answers_sha256": "2" * 64,
                    "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": e_mh / 1600.0},
                },
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 60 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 92 / 164.0},
                    }
                },
            },
        }
        r5_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp_e.run_id}.json"] = {
            "run_id": sp_e.run_id,
            "questions_sha256": "1" * 64,
            "answers_sha256": "2" * 64,
            "ids": [f"m1600_{i}" for i in range(1600)],
            "fair_first_answer_correct": [1.0 if i < (738 if "_armT_" in sp_e.run_id else 700) else 0.0 for i in range(1600)],
            "fair_self_terminated_correct": [1.0 if i < (738 if "_armT_" in sp_e.run_id else 700) else 0.0 for i in range(1600)],
        }
        r5_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp_e.run_id}.json"] = [
            {
                "id": f"g_{i}",
                "first_answer_correct": (1.0 if i < e_gh else 0.0),
                "natural_eos_before_next_question": (i < 1200),
                "self_terminated_correct": (1.0 if (i < e_gh and i < 1200) else 0.0),
            }
            for i in range(1319)
        ]
        if "_armKchat_" in sp_e.run_id:
            r5_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp_e.run_id}.json"] = r5_store[
                f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001.json"
            ]
            r5_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp_e.run_id}.json"] = r5_store[
                f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001.json"
            ]
    _inject_r9_mandatory_store_fields(
        r5_store,
        math_ids=[f"m1600_{i}" for i in range(1600)],
        gsm_ids=[f"g_{i}" for i in range(1319)],
        hq_sha="1" * 64,
        ha_sha="2" * 64,
        s31001_gpu_name="A100_31001",
        s31001_gpu_uuid="U-31001",
        bytes_dict=r5_bytes_store,
    )
    buf_gz = io.BytesIO()
    with gzip.GzipFile(fileobj=buf_gz, mode="wb") as gzf:
        gzf.write(
            (json.dumps({"benchmark": "humaneval_plus", "id": "HumanEval/0", "correct": 0.0, "exec_status": "sandbox_error:OSError"}) + "\n").encode("utf-8")
        )
    r5_bytes_store[f"{STEP2_AUDIT_HF_DIR}/p0/paired_{ext_specs[0].run_id}.jsonl.gz"] = buf_gz.getvalue()

    w_ext_sbx = tmp_path / "r5_ext_sbx_err"
    w_ext_sbx.mkdir()
    with pytest.raises(RuntimeError, match="sandbox_error:OSError"):
        phase_step2_analyze(w_ext_sbx)
    assert not (w_ext_sbx / "ALL_H200_DONE.json").exists()


def test_22_astra_round6_all_counterexamples_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Astra Round-6 counterexamples (`37_prerun_l_gate_round6_astra_ultra.md`):
      1. P0-11: Exact `3/12 = 0.25` recovery on 2,000-item MMLU computes `0.25` exact (NEVER `0.24999999999999994`)
         and produces `Undecided` (not false `Outcome III`), while genuine `11/48 < 0.25` produces `Outcome III`.
         Also verifies `501 - 453 = 48 / 1600 == 0.03` exact in `evaluate_step2_outcome_tree`.
      2. P0-11: Substituting intact `T31002` Heldout document at `T31001` raises `RuntimeError` on embedded `run_id` mismatch.
      3. P0-11: Contradictory GSM8K binary record (`self_terminated_correct=1.0` with `first_answer_correct=0.0`) raises `ValueError`.
      4. P0-10: Stale local `.zst` in `analysis_pull` NEVER conceals remote `.gz` `sandbox_error:OSError`, AND failed
         reanalysis deletes any previous `ALL_H200_DONE.json` marker!
      5. P0-12/14: Contradictory `W_lambda` sidecar `weights_sha256` / `three_scores_summary` fails closed; with
         `lambda_star=1.0`, `[0, 0.25, 0.5, 0.75, 0.8, 1, 1.25]` fails closed while `[0, 0.25, 0.5, 0.75, 1, 1, 1.25]` passes.
    """
    import huggingface_hub
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.data_pipeline import _canonical_hash
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"m_{i}": [4, 1] for i in range(2000)}))
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    from neo_modern.step2_supervision_matrix import build_step2_extension_31004_specs
    from neo_modern.tools.wave3_decisive_verification import CANONICAL_QWEN3_PROBE_SHA256

    # --- 1A. Direct exact rational recovery check: `12/2000` raw loss vs `3/2000` recovered (`3/12 == 0.25` exact!) ---
    # Note: on HumanEval+ (`164` items), `12/164 = 0.07317 >= 0.02` AND on 2,000-item MMLU `48/2000 = 0.024 >= 0.02` (`12/48 = 3/12 = 0.25`)
    # Let's check BOTH `min_meaningful_loss_pp=0.0` with `3/12` on 2,000 items (`0.0015 / 0.006`) AND `12/48` on 2,000 items!
    ids_2000 = [f"q_{i}" for i in range(2000)]
    orig_2000 = [1.0 if i < 1000 else 0.0 for i in range(2000)]
    kd_raw_3_12 = [1.0 if i < 988 else 0.0 for i in range(2000)]   # loss = 12 items (0.006)
    kd_fair_3_12 = [1.0 if i < 991 else 0.0 for i in range(2000)]  # recovered = 3 items (0.0015); 0.0015 / 0.006 was 0.24999999999999994!
    rec_3_12 = compute_interface_recovery_ratio(
        orig_2000,
        kd_raw_3_12,
        orig_2000,
        kd_fair_3_12,
        ids_raw_orig=ids_2000,
        ids_raw_kd=ids_2000,
        ids_fair_orig=ids_2000,
        ids_fair_kd=ids_2000,
        min_meaningful_loss_pp=0.005,
    )
    assert rec_3_12["recovery_ratio_R"] == 0.25
    assert not (rec_3_12["recovery_ratio_R"] < 0.25)

    # Also check `501/1600 - 453/1600 = 48/1600 == 0.03` exact in `evaluate_step2_outcome_tree`
    t_501 = [[1.0 if i < 501 else 0.0 for i in range(1600)] for _ in range(3)]
    r_453 = [[1.0 if i < 453 else 0.0 for i in range(1600)] for _ in range(3)]
    kc_1100 = [[1.0 if i < 1100 else 0.0 for i in range(1319)] for _ in range(3)]
    kb_100 = [[1.0 if i < 100 else 0.0 for i in range(1319)] for _ in range(3)]
    tree_exact_3pp = evaluate_step2_outcome_tree(
        heldout_math_T_per_seed=t_501,
        heldout_math_R_per_seed=r_453,
        heldout_math_N_per_seed=r_453,
        gsm8k_self_term_Kchat_per_seed=kc_1100,
        gsm8k_self_term_Kbare_per_seed=kb_100,
        max_interface_recovery_ratio=0.60,
    )
    assert tree_exact_3pp["T_minus_R_math1600"]["diff"] == 0.03
    assert all(d == 0.03 for d in tree_exact_3pp["T_minus_R_math1600"]["per_seed_diffs"])
    assert tree_exact_3pp["outcome"] == "Outcome_I_Both_Competence_And_Contract_Transfer"

    # --- Full 26-Run Synthetic End-to-End `phase_step2_analyze` Verification for All 5 Round-6 Counterexamples ---
    from types import SimpleNamespace
    import neo_modern.orchestrator as orch_r6

    monkeypatch.setattr(
        orch_r6,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_r6.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    r6_store: Dict[str, Any] = {}
    r6_bytes: Dict[str, bytes] = {}
    all_specs = build_step2_specs()
    sched = build_dual_stream_gpu_schedule(all_specs, num_cards=3)
    _ok_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=_ok_buf, mode="wb") as _gzf:
        for _bn in orch_r6.CORE6_BENCHMARK_NAMES:
            for _idx in range(orch_r6.CANONICAL_BENCHMARK_ITEM_COUNTS[_bn]):
                _iid = f"HumanEval/{_idx}" if _bn == "humaneval_plus" else f"{_bn}_{_idx}"
                _gzf.write((json.dumps({"benchmark": _bn, "id": _iid, "correct": 1.0, "exec_status": "passed"}) + "\n").encode("utf-8"))
    ok_gz_b = _ok_buf.getvalue()
    _ok_r6_benches = {_bn: {"n_items": orch_r6.CANONICAL_BENCHMARK_ITEM_COUNTS[_bn], "accuracy": 1.0} for _bn in orch_r6.CORE6_BENCHMARK_NAMES}

    def _populate_r6(
        *,
        kc_gsm_hits: int = 200,
        kb_gsm_hits: int = 100,
        orig_he_hits: int = 100,
        kc_he_raw_hits: int = 88,   # loss = 12/164 = 7.32 pp >= 2 pp!
        kc_he_fair_hits: int = 91,  # recovered = 3/164 -> 3/12 = 0.25 exact!
    ) -> None:
        r6_store.clear()
        r6_bytes.clear()
        r6_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        he_ids = [f"HumanEval/{i}" for i in range(164)]
        r6_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < orig_he_hits else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < orig_he_hits else 0.0 for i in range(164)]},
            }
        }
        r6_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": orig_he_hits / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": orig_he_hits / 164.0},
                    }
                }
            },
        }
        _olmo_p6 = {
            "model": "allenai/OLMo-2-0425-1B",
            "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
            "gsm8k_first_answer_acc": 0.45,
            "gsm8k_self_terminated_acc": 0.42,
            "threshold": 0.80,
            "olmo2_replication_enabled": True,
            "audit_protocol_hash": "proto_olmo",
            "evaluated_utc": "2026-12-17T00:00:00Z",
        }
        _olmo_p6["precondition_sha256"] = _canonical_hash(_olmo_p6)
        r6_store["llm_neo_stage2_2027/step2_corpora/olmo2_orig_precondition.json"] = _olmo_p6
        r6_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json"] = {
            "run_id": "orig_olmo2_0425_1b",
            "three_scores_summary": {"gsm8k_natural_eos_before_delim": 1200 / 1319.0},
        }
        r6_store[f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json"] = [
            {"id": f"g_{i}", "natural_eos_before_next_question": (i < 1200)} for i in range(1319)
        ]
        _bound12_r6 = camp.verify_addendum3_preregistration_binding(
            Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
        )
        _hq_sha_r6 = "1" * 64
        _ha_sha_r6 = "2" * 64

        math_ids = [f"m1600_{i}" for i in range(1600)]
        gsm_ids = [f"g_{i}" for i in range(1319)]
        for sp in all_specs:
            gh = kb_gsm_hits if "_armKbare_" in sp.run_id else kc_gsm_hits
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r6_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "macro_avg": 1.0,
                "paired_file": pf_n,
                "benchmarks": _ok_r6_benches,
            }
            r6_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok_gz_b
            r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"A100_{sp.seed}", "uuid": f"U-{sp.seed}"}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": f"A100_{sp.seed}", "uuid": f"U-{sp.seed}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": gh / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                    "mmlu_raw_r0_acc": 1200 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1200 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "questions_sha256": _hq_sha_r6,
                        "answers_sha256": _ha_sha_r6,
                        "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": 700 / 1600.0},
                    },
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": kc_he_raw_hits / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": kc_he_fair_hits / 164.0},
                        }
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "questions_sha256": _hq_sha_r6,
                "answers_sha256": _ha_sha_r6,
                "ids": math_ids,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
            }
            r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids[i],
                    "first_answer_correct": (1.0 if i < gh else 0.0),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < gh and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                # Zero MMLU raw loss (inapplicable) so HumanEval+ `3/12 = 0.25` is `max_interface_recovery_ratio`!
                r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
                }
                r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < kc_he_raw_hits else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < kc_he_fair_hits else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched.items():
            r6_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": _bound12_r6,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        for sd in (31001, 31002):
            w_rid = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
            w_h = 950
            r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w_rid}.json"] = {
                "run_id": w_rid,
                "weights_sha256": "c" * 64,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"A100_{sd}", "uuid": f"U-{sd}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": w_h / 1319.0,
                    "gsm8k_self_terminated_acc": w_h / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "questions_sha256": _hq_sha_r6,
                        "answers_sha256": _ha_sha_r6,
                        "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": 700 / 1600.0},
                    },
                    "five_bucket_position_kl_1c": {"scalar_kl_full_vocab": 0.15},
                },
            }
            r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{w_rid}.json"] = {
                "run_id": w_rid,
                "questions_sha256": _hq_sha_r6,
                "answers_sha256": _ha_sha_r6,
                "ids": math_ids,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
            }
            r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{w_rid}.json"] = [
                {
                    "id": gsm_ids[i],
                    "first_answer_correct": (1.0 if i < w_h else 0.0),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < w_h and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            r6_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"] = {
                "run_id": w_rid,
                "seed": sd,
                "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
                "source_kbare_run_id": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}",
                "source_kchat_run_id": f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}",
                "calibration_probe_ids": [f"p_e_{2 * j}" for j in range(32)],
                "verification_probe_ids": [f"p_o_{2 * j + 1}" for j in range(32)],
                "kbare_calibration_kl": 0.20,
                "kbare_verification_kl": 0.20,
                "solver_result": {"converged_within_tol": True, "lambda_star": 1.0, "achieved_calibration_kl": 0.198, "relative_error": 0.01},
                "lambda_star": 1.0,
                "kchat_lambda_verification_kl": 0.198,
                "verification_relative_error": 0.01,
                "verification_within_5pct": True,
                "w_lambda_gsm8k_natural_eos": 1200 / 1319.0,
                "w_lambda_gsm8k_self_terminated_acc": w_h / 1319.0,
                "kbare_gsm8k_self_terminated_acc": kb_gsm_hits / 1319.0,
                "self_terminated_advantage_over_kbare": (w_h - kb_gsm_hits) / 1319.0,
                "exported_weights_sha256": "c" * 64,
                "dose_response_curve": (
                    [
                        {
                            "lambda": x,
                            "run_id": rid_d,
                            "scalar_kl": 0.15 * x,
                            "gsm8k_natural_eos_before_delim": (1200 / 1319.0 if rid_d in (w_rid, f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001") else 0.90),
                            "gsm8k_self_terminated_acc": (
                                (w_h / 1319.0)
                                if rid_d == w_rid
                                else ((kc_gsm_hits / 1319.0) if rid_d == "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001" else 0.72)
                            ),
                            "heldout1600_fair_first_acc": 0.4375,
                        }
                        for x, rid_d in (
                            (0.0, "p2_qwen3_1p7b_armKchat_doselam0p0_s31001"),
                            (0.25, "p2_qwen3_1p7b_armKchat_doselam0p25_s31001"),
                            (0.50, "p2_qwen3_1p7b_armKchat_doselam0p5_s31001"),
                            (0.75, "p2_qwen3_1p7b_armKchat_doselam0p75_s31001"),
                            (1.0, w_rid),
                            (1.0, "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001"),
                            (1.25, "p2_qwen3_1p7b_armKchat_doselam1p25_s31001"),
                        )
                    ]
                    if sd == 31001
                    else []
                ),
            }
        _inject_r9_mandatory_store_fields(
            r6_store,
            math_ids=math_ids,
            gsm_ids=gsm_ids,
            hq_sha=_hq_sha_r6,
            ha_sha=_ha_sha_r6,
            s31001_gpu_name="A100_31001",
            s31001_gpu_uuid="U-31001",
            bytes_dict=r6_bytes,
        )

    class _R6Api:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha="rev_r6_0001", private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return list(set(r6_store.keys()) | set(r6_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            for op in operations:
                r6_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    r6_dl = tmp_path / "r6_dl"
    r6_dl.mkdir()

    def _r6_download(
        repo_id: str,
        repo_type: str,
        filename: str,
        token: str,
        revision: Any = None,
        cache_dir: Any = None,
        force_download: bool = False,
    ) -> str:
        out_f = r6_dl / filename.replace("/", "__")
        if filename in r6_bytes:
            out_f.write_bytes(r6_bytes[filename])
            return str(out_f)
        out_f.write_text(json.dumps(r6_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R6Api(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r6_download)

    # 1B: Exact `3/12 = 0.25` recovery + `+7.5815 pp` stopping -> MUST be `Undecided` (NOT Outcome III!), while `2/12` -> `Outcome III`!
    _populate_r6(kc_gsm_hits=200, kb_gsm_hits=100, orig_he_hits=100, kc_he_raw_hits=88, kc_he_fair_hits=91)
    w_exact_025 = tmp_path / "r6_exact_025"
    syn_025 = phase_step2_analyze(w_exact_025)
    assert syn_025["outcome_tree"]["max_interface_recovery_ratio"] == 0.25
    assert syn_025["outcome_tree"]["outcome"] == "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping"

    _populate_r6(kc_gsm_hits=200, kb_gsm_hits=100, orig_he_hits=100, kc_he_raw_hits=88, kc_he_fair_hits=90)  # 2/12 = 0.1667 < 0.25
    syn_below_025 = phase_step2_analyze(tmp_path / "r6_below_025")
    assert syn_below_025["outcome_tree"]["outcome"] == "Outcome_III_Falsified_Stopping_And_Recovery_Claims"

    # 2: Substituting intact T31002 Heldout document at T31001 MUST fail closed on embedded `run_id` mismatch!
    _populate_r6()
    t1_key = f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s31001.json"
    t2_key = f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s31002.json"
    r6_store[t1_key] = dict(r6_store[t2_key])
    w_sub_held = tmp_path / "r6_sub_held"
    with pytest.raises(RuntimeError, match="embedded run_id mismatch"):
        phase_step2_analyze(w_sub_held)
    assert not (w_sub_held / "ALL_H200_DONE.json").exists()

    # 3: Contradictory GSM8K binary record (`self_terminated_correct=1.0` with `first_answer_correct=0.0`) MUST fail closed!
    _populate_r6()
    kc1_gsm_key = f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001.json"
    r6_store[kc1_gsm_key][500].update(
        {
            "first_answer_correct": 0.0,
            "full_output_correct": 0.0,
            "parsed_first_answer": "0",
            "parsed_full_answer": "0",
            "finish_reason": "stop",
            "stop_reason": None,
            "final_natural_eos": True,
            "continued_into_new_question": False,
            "hit_delimiter": None,
            "cap_exhausted": False,
            "natural_eos_before_next_question": True,
            "self_terminated_correct": 1.0,
        }
    )
    w_contra_gsm = tmp_path / "r6_contra_gsm"
    with pytest.raises((ValueError, RuntimeError), match="contradictory self_terminated_correct|contradictory GSM8K termination score"):
        phase_step2_analyze(w_contra_gsm)
    assert not (w_contra_gsm / "ALL_H200_DONE.json").exists()

    # 4: Stale local `.zst` in `analysis_pull` MUST NOT conceal remote `.gz` `sandbox_error:OSError`, AND prior `ALL_H200_DONE.json` MUST be deleted!
    _populate_r6(kc_gsm_hits=1100, kb_gsm_hits=100)
    # Set T math hits to 738 (+2.375 pp) so 3-seed is eligible for s31004
    for sp in all_specs:
        if "_armT_" in sp.run_id and "qwen3" in sp.run_id:
            r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"]["fair_first_answer_correct"] = [
                1.0 if i < 738 else 0.0 for i in range(1600)
            ]
            r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"]["fair_full_output_correct"] = [
                1.0 if i < 738 else 0.0 for i in range(1600)
            ]
            r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"]["fair_self_terminated_correct"] = [
                1.0 if i < 738 else 0.0 for i in range(1600)
            ]
            r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"]["gates"]["math_heldout_1600"][
                "contract_fair_concise_boxed_eos_only"
            ].update(
                {
                    "first_answer_accuracy": 738 / 1600.0,
                    "full_output_accuracy": 738 / 1600.0,
                    "self_terminated_accuracy": 738 / 1600.0,
                    "natural_eos_before_next_question_rate": 1.0,
                }
            )
    w_reanalyze = tmp_path / "r6_reanalyze_same_dir"
    syn_init = phase_step2_analyze(w_reanalyze)
    assert (w_reanalyze / "ALL_H200_DONE.json").is_file()
    elig_sha6 = _canonical_hash(syn_init["outcome_tree"])

    # Plant a stale clean `.zst` inside `w_reanalyze / "analysis_pull/p0_paired_chk"`
    ext_specs6 = build_step2_extension_31004_specs()
    stale_dir = w_reanalyze / "analysis_pull" / "p0_paired_chk"
    stale_dir.mkdir(parents=True, exist_ok=True)
    (stale_dir / f"paired_{ext_specs6[0].run_id}.jsonl.zst").write_bytes(b"stale_clean_zst_placeholder")

    _bound12_ext6 = camp.verify_addendum3_preregistration_binding(
        Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
    )
    r6_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json"] = {
        "seed": 31004,
        "parent_commit": "rev_r6_0001",
        "launcher_nonce": "b1c2d3e4" * 4,
        "eligible_3seed_outcome_sha256": elig_sha6,
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": _bound12_ext6,
        "runs": [s.run_id for s in ext_specs6],
    }
    r6_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_DONE.json"] = {
        "seed": 31004,
        "status": "done",
        "launcher_nonce": "b1c2d3e4" * 4,
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": _bound12_ext6,
        "eligible_3seed_outcome_sha256": elig_sha6,
        "runs_completed": [s.run_id for s in ext_specs6],
    }
    for sp_e in ext_specs6:
        r6_bytes[f"llm_neo_stage2_2027/step2_runs/{sp_e.run_id}/adapter_bundle.tar.gz"] = b"tar_placeholder"
        r6_store[f"llm_neo_stage2_2027/step2_runs/{sp_e.run_id}/vault_sha256.json"] = {
            "run_id": sp_e.run_id,
            "adapter_weights_sha256": "1" * 64,
            "adapter_meta_sha256": "2" * 64,
            "bundle_tar_gz_sha256": hashlib.sha256(b"tar_placeholder").hexdigest(),
        }
        epf = f"paired_{sp_e.run_id}.jsonl.gz"
        e_gh = 100 if "_armKbare_" in sp_e.run_id else 1100
        e_mh = 738 if "_armT_" in sp_e.run_id else 700
        r6_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp_e.run_id}.json"] = {
            "run_id": sp_e.run_id,
            "macro_avg": 1.0,
            "paired_file": epf,
            "benchmarks": _ok_r6_benches,
        }
        r6_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{epf}"] = ok_gz_b
        r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp_e.run_id}.json"] = {
            "run_id": sp_e.run_id,
            "hardware_and_stack": {"assigned_physical_gpu": {"name": "A100_31004", "uuid": "U-31004"}},
            "training_hardware_and_stack": {"assigned_physical_gpu": {"name": "A100_31004", "uuid": "U-31004"}},
            "three_scores_summary": {
                "gsm8k_first_answer_acc": e_gh / 1319.0,
                "gsm8k_self_terminated_acc": e_gh / 1319.0,
                "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                "mmlu_raw_r0_acc": 1200 / 2000.0,
                "mmlu_contract_fair_semantic_acc": 1200 / 2000.0,
            },
            "gates": {
                "math_heldout_1600": {
                    "questions_sha256": "1" * 64,
                    "answers_sha256": "2" * 64,
                    "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": e_mh / 1600.0},
                },
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 88 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 91 / 164.0},
                    }
                },
            },
        }
        r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp_e.run_id}.json"] = {
            "run_id": sp_e.run_id,
            "questions_sha256": "1" * 64,
            "answers_sha256": "2" * 64,
            "ids": [f"m1600_{i}" for i in range(1600)],
            "fair_first_answer_correct": [1.0 if i < (738 if "_armT_" in sp_e.run_id else 700) else 0.0 for i in range(1600)],
            "fair_self_terminated_correct": [1.0 if i < (738 if "_armT_" in sp_e.run_id else 700) else 0.0 for i in range(1600)],
        }
        r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp_e.run_id}.json"] = [
            {
                "id": f"g_{i}",
                "first_answer_correct": (1.0 if i < e_gh else 0.0),
                "natural_eos_before_next_question": (i < 1200),
                "self_terminated_correct": (1.0 if (i < e_gh and i < 1200) else 0.0),
            }
            for i in range(1319)
        ]
        if "_armKchat_" in sp_e.run_id:
            r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp_e.run_id}.json"] = r6_store[
                f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001.json"
            ]
            r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp_e.run_id}.json"] = r6_store[
                f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001.json"
            ]
    _inject_r9_mandatory_store_fields(
        r6_store,
        math_ids=[f"m1600_{i}" for i in range(1600)],
        gsm_ids=[f"g_{i}" for i in range(1319)],
        hq_sha="1" * 64,
        ha_sha="2" * 64,
        s31001_gpu_name="A100_31001",
        s31001_gpu_uuid="U-31001",
        bytes_dict=r6_bytes,
    )
    err_gz_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=err_gz_buf, mode="wb") as gzf:
        gzf.write((json.dumps({"benchmark": "humaneval_plus", "id": "HumanEval/0", "correct": 0.0, "exec_status": "sandbox_error:OSError"}) + "\n").encode("utf-8"))
    r6_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/paired_{ext_specs6[0].run_id}.jsonl.gz"] = err_gz_buf.getvalue()

    with pytest.raises(RuntimeError, match="sandbox_error:OSError"):
        phase_step2_analyze(w_reanalyze)
    # Previous `ALL_H200_DONE.json` MUST be invalidated & absent after failed reanalysis!
    assert not (w_reanalyze / "ALL_H200_DONE.json").exists()

    # 5A: W_lambda sidecar `weights_sha256` or `three_scores_summary` contradicting `kl_matched_w_lambda_s31002.json` MUST fail closed!
    _populate_r6(kc_gsm_hits=1100, kb_gsm_hits=100)
    r6_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armKchat_klmatched_wlam_s31002.json"]["weights_sha256"] = "d" * 64
    w_bad_sc = tmp_path / "r6_bad_sidecar_w"
    with pytest.raises(RuntimeError, match="contradicts W_lambda exported_weights_sha256"):
        phase_step2_analyze(w_bad_sc)
    assert not (w_bad_sc / "ALL_H200_DONE.json").exists()

    # 5B: With `lambda_star=1.0`, `[0, 0.25, 0.5, 0.75, 0.8, 1.0, 1.25]` (unregistered `0.8` replacing second `1.0`) MUST fail closed!
    _populate_r6(kc_gsm_hits=1100, kb_gsm_hits=100)
    w1_unreg = dict(r6_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"])
    bad_curve = [dict(pt) for pt in w1_unreg["dose_response_curve"]]
    bad_curve[4]["lambda"] = 0.80
    bad_curve[4]["run_id"] = "unregistered_0p8"
    w1_unreg["dose_response_curve"] = bad_curve
    r6_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"] = w1_unreg
    w_unreg_dose = tmp_path / "r6_unreg_08"
    with pytest.raises(RuntimeError, match="expected registered multiset"):
        phase_step2_analyze(w_unreg_dose)
    assert not (w_unreg_dose / "ALL_H200_DONE.json").exists()


def test_23_round7_astra_and_fable_all_blockers_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Comprehensive closure verification for ALL `Astra-6.3 @ ultra` Round-7 (`38_*`) AND `Fable @ high` (`39_*`) blockers:
      - Astra #1 (`P0-11`): Reversing `T31001`'s Heldout IDs + corresponding scores produces bit-for-bit identical
        hierarchical 95% CI, Holm p, primary `Outcome`, and `31004` eligibility (`outcome_orig == outcome_rev`).
      - Astra #2 (`P0-11`): Contradictory `Orig` HumanEval+ fair paired score vs `Orig` `audit_metrics` raises `RuntimeError`.
      - Astra #3 (`P0-10`): Pinned repo SHA + isolated wiped `cache_dir` + `force_download=True` + `parent_commit` prevents
        stale Hub cache from concealing remote errors; removing 1 `mbpp_plus` record (`377` vs `378`) fails closed!
      - Astra #4 (`P0-12/14`): Changing `s31001` `W_lambda` dose entry's `run_id` to `s31002`'s `W_lambda` identity fails closed!
      - Astra #5 (`P0-14`): Wrong embedded `run_id` on `K_bare/P/E` Heldout or contradictory `R/N` GSM8K fails closed;
        tampering `olmo2_replication_enabled=False` at `90.98%` natural-EOS (or invalid digest) with OLMo runs absent fails closed!
      - Astra #6 (`P1`): `(100, 800, 800, 1100)/1319` computes exact `-0.40` interaction fraction -> `redundant_or_gate_either_fix_suffices`,
        and `factorial_2x2_gsm8k_natural_eos` is co-reported in `synthesis`.
      - Fable `P0-1`: `filter_benchmark_contaminated_pairs` drops a pair where `R`'s response contains `def is_prime(n):`,
        `stratify_reserve_prompts_by_domain` retains `code` rows, and `enforce_exact_joint_valid_pair_count` replenishes `code` drops like-for-like.
      - Fable `P0-2`: Honest `kl_match_status="not_adjudicable_kl_mismatch"` when verification KL error > 5% allows co-primary
        synthesis to complete with `all_seeds_adjudicable=False, all_seeds_passed=False`, while forged pass=True fails closed.
      - Fable `P0-3`: `verify_sidecar_code_sandbox_preflight()` executes positive (`numpy`) + negative subprocess canaries cleanly.
      - Fable `P1-4, P1-6, P1-13, P1-16`: 12-file `Addendum 3 v1.7` SHA-256 lock passes; 500/500 distinct MATH-500 exclusion
        succeeds even with 501st near-duplicate collision; `seed_level_t_ci95` (`df=2`) co-reported; `W_lambda` excluded from LRO folds.
    """
    import sys
    import types
    from types import SimpleNamespace
    import huggingface_hub
    import transformers
    import neo_modern.orchestrator as orch_r7
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.contract_audit_eval import verify_sidecar_code_sandbox_preflight
    from neo_modern.data_pipeline import _canonical_hash
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"m_{i}": [4, 1] for i in range(2000)}))
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    from neo_modern.step2_supervision_matrix import (
        filter_benchmark_contaminated_pairs,
        filter_benchmark_contaminated_rows,
        stratify_reserve_prompts_by_domain,
    )
    from neo_modern.tools.wave3_decisive_verification import CANONICAL_QWEN3_PROBE_SHA256

    # --- Fable P1-4: Verify all 12 bound files match Addendum 3 v1.7 byte-for-byte ---
    bound_12 = camp.verify_addendum3_preregistration_binding(
        Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
    )
    assert len(bound_12) == 12

    # --- Fable P0-3: Real subprocess sidecar code sandbox positive (`numpy`) & negative canary ---
    sbx_rep = verify_sidecar_code_sandbox_preflight()
    assert sbx_rep["positive_passed"] is True and sbx_rep["negative_rejected"] is True

    # --- Astra #6: Exact `-400/1000 = -0.40` boundary on `(100, 800, 800, 1100) / 1319` ---
    fac_exact = compute_two_by_two_prefix_eos_factorial(
        [100 / 1319.0, 100 / 1319.0],
        [800 / 1319.0, 800 / 1319.0],
        [800 / 1319.0, 800 / 1319.0],
        [1100 / 1319.0, 1100 / 1319.0],
    )
    assert fac_exact["attribution"] == "redundant_or_gate_either_fix_suffices"

    # --- Fable P0-1: Response containing `def is_prime(` in `R` dropped as a pair + like-for-like `code` reserve replenishment ---
    bench_mini = {
        "humaneval_plus": [{"id": "HumanEval/31", "question": "def is_prime(n):\n    '''Return true if prime'''\n"}],
        "math500": [],
    }
    r_in = [
        {"id": "c_0", "domain": "code", "prompt": "Write a helper for primality.", "response": "def is_prime(n):\n    return n > 1"},
        {"id": "m_0", "domain": "math", "prompt": "What is 3 + 4?", "response": "7"},
    ]
    t_in = [
        {"id": "c_0", "domain": "code", "prompt": "Write a helper for primality.", "response": "def check_p(k):\n    return k > 1"},
        {"id": "m_0", "domain": "math", "prompt": "What is 3 + 4?", "response": "The sum is 7."},
    ]
    cr, ct, drep = filter_benchmark_contaminated_pairs(r_in, t_in, bench_mini)
    assert len(cr) == len(ct) == 1 and cr[0]["id"] == "m_0"
    assert drep["r_hit"] == 1 and drep["dropped_by_domain"] == {"code": 1}

    cs, srep = filter_benchmark_contaminated_rows(r_in, bench_mini)
    assert len(cs) == 1 and srep["dropped_by_domain"] == {"code": 1}

    unstrat = [{"id": f"m_{i}", "domain": "math", "prompt": f"M {i}"} for i in range(600)] + [
        {"id": f"c_res_{i}", "domain": "code", "prompt": f"C {i}"} for i in range(10)
    ]
    strat = stratify_reserve_prompts_by_domain(unstrat, per_domain_cap=50)
    assert sum(1 for x in strat if x["domain"] == "code") == 10

    tok_u = _DummyByteUTF8Tokenizer()
    res_r_pool = [
        {"id": "g_res_0", "domain": "general", "prompt": "Say hello", "response": "Hello"},
        {"id": "c_res_0", "domain": "code", "prompt": "Add two ints", "response": "def add_xy(a, b): return a + b"},
    ]
    res_t_pool = [dict(x) for x in res_r_pool]
    kr, kt, jrep = enforce_exact_joint_valid_pair_count(
        cr, ct, tok_u, tok_u, reserve_r=res_r_pool, reserve_t=res_t_pool, required_count=2, target_domain_counts={"code": 1, "math": 1}
    )
    assert [x["id"] for x in kr] == ["m_0", "c_res_0"]
    assert jrep["replenished_by_domain"] == {"code": 1}

    # --- Fable P1-6: 500/500 distinct MATH-500 exclusions succeed even when 501st near-duplicate operator collision exists ---
    m500_synth = [{"id": f"math500_test/alg/{i}.json", "question": f"Evaluate exact distinct polynomial x_{i} + {i + 10}."} for i in range(500)]
    full_pool_501 = (
        [{"problem": f"Evaluate exact distinct polynomial x_{i} + {i + 10}.", "solution": "\\boxed{1}", "level": "Level 1", "type": "Algebra"} for i in range(500)]
        + [{"problem": "Evaluate exact distinct polynomial x_0 - 10.", "solution": "\\boxed{2}", "level": "Level 1", "type": "Algebra"}]  # 501st operator-stripped near-dup!
        + [{"problem": f"Completely disjoint geometry triangle area item {k}.", "solution": f"\\boxed{{{k}}}", "level": "Level 2", "type": "Geometry"} for k in range(20)]
    )
    man_501 = build_math_heldout_1600(
        full_pool_501,
        math500_items=m500_synth,
        gsm8k_test_items=[],
        audited_training_corpora=[],
        probe_items=[],
        out_dir=tmp_path / "held_501",
        target_count=10,
        require_exact_500_math500_exclusions=True,
    )
    assert man_501["excluded_counts"]["math500_distinct_items_matched"] == 500
    assert man_501["excluded_counts"]["math500_or_id"] == 501

    # Missing 1 of the 500 distinct MATH-500 items (`499/500`) MUST still raise ValueError!
    with pytest.raises(ValueError, match="distinct_matched=499/500"):
        build_math_heldout_1600(
            full_pool_501[1:],
            math500_items=m500_synth,
            gsm8k_test_items=[],
            audited_training_corpora=[],
            probe_items=[],
            out_dir=tmp_path / "held_499",
            target_count=10,
            require_exact_500_math500_exclusions=True,
        )

    # --- Astra #1, #2, #3, #4, #5 & Fable P0-2 End-to-End `phase_step2_analyze` Verification ---
    monkeypatch.setattr(
        orch_r7,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_r7.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    r7_store: Dict[str, Any] = {}
    r7_bytes: Dict[str, bytes] = {}
    r7_rev = {"sha": "rev_r7_initial_1111"}
    r7_commits: List[Dict[str, Any]] = []
    all_specs7 = build_step2_specs()
    sched7 = build_dual_stream_gpu_schedule(all_specs7, num_cards=3)

    def _build_core6_gz(drop_one_mbpp: bool = False) -> bytes:
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb") as gzf:
            for bn in orch_r7.CORE6_BENCHMARK_NAMES:
                n_cnt = orch_r7.CANONICAL_BENCHMARK_ITEM_COUNTS[bn] - (1 if (drop_one_mbpp and bn == "mbpp_plus") else 0)
                for idx in range(n_cnt):
                    iid = f"HumanEval/{idx}" if bn == "humaneval_plus" else f"{bn}_{idx}"
                    gzf.write((json.dumps({"benchmark": bn, "id": iid, "correct": 1.0, "exec_status": "passed"}) + "\n").encode("utf-8"))
        return buf.getvalue()

    ok_c6_gz = _build_core6_gz(drop_one_mbpp=False)
    short_mbpp_gz = _build_core6_gz(drop_one_mbpp=True)
    ok_c6_benches = {bn: {"n_items": orch_r7.CANONICAL_BENCHMARK_ITEM_COUNTS[bn], "accuracy": 1.0} for bn in orch_r7.CORE6_BENCHMARK_NAMES}

    def _populate_r7(*, reverse_t31001: bool = False, boundary_tr: bool = True, kc_gsm_hits: int = 1100, kb_gsm_hits: int = 100) -> None:
        r7_store.clear()
        r7_bytes.clear()
        r7_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        he_ids = [f"HumanEval/{i}" for i in range(164)]
        r7_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            }
        }
        r7_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
                    }
                }
            },
        }
        olmo_p7 = {
            "model": "allenai/OLMo-2-0425-1B",
            "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
            "gsm8k_first_answer_acc": 0.45,
            "gsm8k_self_terminated_acc": 0.42,
            "threshold": 0.80,
            "olmo2_replication_enabled": True,
            "audit_protocol_hash": "proto_olmo",
            "evaluated_utc": "2026-12-17T00:00:00Z",
        }
        olmo_p7["precondition_sha256"] = _canonical_hash(olmo_p7)
        r7_store["llm_neo_stage2_2027/step2_corpora/olmo2_orig_precondition.json"] = olmo_p7
        r7_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json"] = {
            "run_id": "orig_olmo2_0425_1b",
            "three_scores_summary": {"gsm8k_natural_eos_before_delim": 1200 / 1319.0},
        }
        r7_store[f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json"] = [
            {"id": f"g_{i:04d}", "natural_eos_before_next_question": (i < 1200)} for i in range(1319)
        ]
        _bound12_r7 = camp.verify_addendum3_preregistration_binding(
            Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
        )
        _hq_sha_r7 = "1" * 64
        _ha_sha_r7 = "2" * 64

        math_ids = [f"m1600_{i:04d}" for i in range(1600)]
        gsm_ids = [f"g_{i:04d}" for i in range(1319)]
        for sp in all_specs7:
            gh = kb_gsm_hits if "_armKbare_" in sp.run_id else kc_gsm_hits
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r7_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "macro_avg": 1.0,
                "paired_file": pf_n,
                "benchmarks": ok_c6_benches,
            }
            r7_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok_c6_gz
            # Construct non-degenerate item-level variance on T vs R (+3.00 pp = 48/1600 net gain with discordant pairs!)
            if boundary_tr and "_armT_" in sp.run_id and "qwen3" in sp.run_id:
                m_vec = [1.0 if (i < 600 or (700 <= i < 848)) else 0.0 for i in range(1600)]  # 748 hits
            else:
                m_vec = [1.0 if i < 700 else 0.0 for i in range(1600)]  # 700 hits -> T-R = +48/1600 = +3.00 pp!
            cur_m_ids = list(math_ids)
            cur_m_scores = list(m_vec)
            if reverse_t31001 and sp.run_id == "p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s31001":
                cur_m_ids = list(reversed(cur_m_ids))
                cur_m_scores = list(reversed(cur_m_scores))
            r7_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "questions_sha256": _hq_sha_r7,
                "answers_sha256": _ha_sha_r7,
                "ids": cur_m_ids,
                "fair_first_answer_correct": cur_m_scores,
                "fair_self_terminated_correct": cur_m_scores,
            }
            r7_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"U-{sp.seed}"}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"U-{sp.seed}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": gh / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                    "mmlu_raw_r0_acc": 1200 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1200 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "questions_sha256": _hq_sha_r7,
                        "answers_sha256": _ha_sha_r7,
                        "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": sum(cur_m_scores) / 1600.0},
                    },
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 88 / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 91 / 164.0},
                        }
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            r7_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids[i],
                    "first_answer_correct": (1.0 if i < gh else 0.0),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < gh and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r7_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
                }
                r7_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 88 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 91 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched7.items():
            r7_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": _bound12_r7,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        for sd in (31001, 31002):
            w_rid = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
            kc_rid = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
            w_h = 950
            r7_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w_rid}.json"] = {
                "run_id": w_rid,
                "weights_sha256": "e" * 64,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sd}", "uuid": f"U-{sd}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": w_h / 1319.0,
                    "gsm8k_self_terminated_acc": w_h / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "questions_sha256": _hq_sha_r7,
                        "answers_sha256": _ha_sha_r7,
                        "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": 700 / 1600.0},
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15 * 0.9375,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.03, "math_derivation_body": 0.10, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.4,
                    },
                },
            }
            r7_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{w_rid}.json"] = {
                "run_id": w_rid,
                "questions_sha256": _hq_sha_r7,
                "answers_sha256": _ha_sha_r7,
                "ids": math_ids,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
            }
            r7_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{w_rid}.json"] = [
                {
                    "id": gsm_ids[i],
                    "first_answer_correct": (1.0 if i < w_h else 0.0),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < w_h and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            r7_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"] = {
                "run_id": w_rid,
                "seed": sd,
                "kl_match_status": "matched",
                "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
                "source_kbare_run_id": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}",
                "source_kchat_run_id": kc_rid,
                "calibration_probe_ids": [f"p_e_{2 * j}" for j in range(32)],
                "verification_probe_ids": [f"p_o_{2 * j + 1}" for j in range(32)],
                "kbare_calibration_kl": 0.20,
                "kbare_verification_kl": 0.20,
                "solver_result": {"converged_within_tol": True, "lambda_star": 0.9375, "achieved_calibration_kl": 0.199, "relative_error": 0.005},
                "lambda_star": 0.9375,
                "kchat_lambda_verification_kl": 0.198,
                "verification_relative_error": 0.01,
                "verification_within_5pct": True,
                "w_lambda_gsm8k_natural_eos": 1200 / 1319.0,
                "w_lambda_gsm8k_self_terminated_acc": w_h / 1319.0,
                "kbare_gsm8k_self_terminated_acc": kb_gsm_hits / 1319.0,
                "self_terminated_advantage_over_kbare": (w_h - kb_gsm_hits) / 1319.0,
                "exported_weights_sha256": "e" * 64,
                "dose_response_curve": (
                    [
                        {
                            "lambda": x,
                            "run_id": rid_d,
                            "scalar_kl": 0.15 * x,
                            "gsm8k_natural_eos_before_delim": (1200 / 1319.0 if rid_d in (w_rid, kc_rid) else 0.90),
                            "gsm8k_self_terminated_acc": (
                                (w_h / 1319.0) if rid_d == w_rid else ((kc_gsm_hits / 1319.0) if rid_d == kc_rid else 0.72)
                            ),
                            "heldout1600_fair_first_acc": 700 / 1600.0,
                        }
                        for x, rid_d in (
                            (0.0, "p2_qwen3_1p7b_armKchat_doselam0p0_s31001"),
                            (0.25, "p2_qwen3_1p7b_armKchat_doselam0p25_s31001"),
                            (0.50, "p2_qwen3_1p7b_armKchat_doselam0p5_s31001"),
                            (0.75, "p2_qwen3_1p7b_armKchat_doselam0p75_s31001"),
                            (0.9375, w_rid),
                            (1.0, kc_rid),
                            (1.25, "p2_qwen3_1p7b_armKchat_doselam1p25_s31001"),
                        )
                    ]
                    if sd == 31001
                    else []
                ),
            }
        _inject_r9_mandatory_store_fields(
            r7_store,
            math_ids=math_ids,
            gsm_ids=gsm_ids,
            hq_sha=_hq_sha_r7,
            ha_sha=_ha_sha_r7,
            s31001_gpu_name="PRO6000_31001",
            s31001_gpu_uuid="U-31001",
            bytes_dict=r7_bytes,
        )

    class _R7Api:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha=r7_rev["sha"], private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            assert revision == r7_rev["sha"]
            return list(set(r7_store.keys()) | set(r7_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            assert parent_commit == r7_rev["sha"]
            r7_commits.append({"parent_commit": parent_commit, "msg": commit_message})
            for op in operations:
                r7_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    stale_global_hub_cache = tmp_path / "stale_global_hub_cache"
    stale_global_hub_cache.mkdir()

    def _r7_download(
        repo_id: str,
        repo_type: str,
        filename: str,
        token: str,
        revision: Any = None,
        cache_dir: Any = None,
        force_download: bool = False,
    ) -> str:
        # Simulate HF Hub cache bug: if caller failed to pass `force_download=True`, isolated `cache_dir`, and pinned `revision`,
        # return stale clean cache file from `stale_global_hub_cache`!
        stale_f = stale_global_hub_cache / filename.replace("/", "__")
        if (not force_download or cache_dir is None or revision != r7_rev["sha"]) and stale_f.is_file():
            return str(stale_f)
        assert revision == r7_rev["sha"]
        assert force_download is True
        assert cache_dir is not None
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        out_f = cdir / filename.replace("/", "__")
        if filename in r7_bytes:
            out_f.write_bytes(r7_bytes[filename])
            return str(out_f)
        out_f.write_text(json.dumps(r7_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R7Api(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r7_download)

    # 1. Astra #1: Reversing T31001's Heldout IDs + scores produces BIT-FOR-BIT identical outcome tree & s31004 eligibility!
    _populate_r7(reverse_t31001=False)
    syn_orig_ord = phase_step2_analyze(tmp_path / "r7_orig_ord")
    _populate_r7(reverse_t31001=True)
    syn_rev_ord = phase_step2_analyze(tmp_path / "r7_rev_ord")
    assert syn_orig_ord["outcome_tree"] == syn_rev_ord["outcome_tree"]
    assert syn_orig_ord["eligible_for_one_time_31004_extension"] == syn_rev_ord["eligible_for_one_time_31004_extension"]
    assert "seed_level_t_ci95" in syn_orig_ord["outcome_tree"]["T_minus_R_math1600"]
    assert "factorial_2x2_gsm8k_natural_eos" in syn_orig_ord
    assert r7_commits[-1]["parent_commit"] == r7_rev["sha"]

    # 2. Astra #2: Mutating 1 Orig HumanEval+ fair score while Orig `audit_metrics` stays at `100/164` MUST fail closed!
    _populate_r7(kc_gsm_hits=200, kb_gsm_hits=100)
    r7_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"]["humaneval_plus"][
        "plain_fewshot__no_early_stops__fence_ast_fair"
    ]["per_item_scores"][0] = 0.0
    w_bad_orig_he = tmp_path / "r7_bad_orig_he"
    with pytest.raises(RuntimeError, match="Orig HumanEval\\+ .*paired records"):
        phase_step2_analyze(w_bad_orig_he)
    assert not (w_bad_orig_he / "ALL_H200_DONE.json").exists()

    # 3. Astra #3: Pre-populated clean archive in `stale_global_hub_cache` MUST NOT conceal remote 377-item MBPP+ archive!
    _populate_r7()
    target_rel_p0 = f"{STEP2_AUDIT_HF_DIR}/p0/paired_p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s31001.jsonl.gz"
    (stale_global_hub_cache / target_rel_p0.replace("/", "__")).write_bytes(ok_c6_gz)
    r7_bytes[target_rel_p0] = short_mbpp_gz
    w_short_mbpp = tmp_path / "r7_short_mbpp"
    with pytest.raises(ValueError, match="mbpp_plus"):
        phase_step2_analyze(w_short_mbpp)
    assert not (w_short_mbpp / "ALL_H200_DONE.json").exists()

    # 4. Astra #4: Changing `s31001` W_lambda dose's `run_id` to `s31002`'s W_lambda identity MUST fail closed!
    _populate_r7()
    w1_mut = dict(r7_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"])
    mut_dc = [dict(pt) for pt in w1_mut["dose_response_curve"]]
    for pt in mut_dc:
        if abs(pt["lambda"] - 0.9375) < 1e-6:
            pt["run_id"] = "p2_qwen3_1p7b_armKchat_klmatched_wlam_s31002"
            pt["gsm8k_self_terminated_acc"] = 0.0
    w1_mut["dose_response_curve"] = mut_dc
    r7_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"] = w1_mut
    w_wrong_seed_dose = tmp_path / "r7_wrong_seed_dose"
    with pytest.raises(RuntimeError, match="wrong-seed|missing mandatory W_lambda endpoint|expected registered set"):
        phase_step2_analyze(w_wrong_seed_dose)
    assert not (w_wrong_seed_dose / "ALL_H200_DONE.json").exists()

    # 5A. Astra #5: Corrupting embedded `run_id` on `K_bare` Heldout (or `R` GSM8K) MUST fail closed!
    _populate_r7()
    kb1_held_k = f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s31001.json"
    r7_store[kb1_held_k] = {**r7_store[kb1_held_k], "run_id": "corrupted_kbare_id"}
    w_bad_kb_held = tmp_path / "r7_bad_kb_held"
    with pytest.raises(RuntimeError, match="embedded run_id mismatch"):
        phase_step2_analyze(w_bad_kb_held)
    assert not (w_bad_kb_held / "ALL_H200_DONE.json").exists()

    # 5B. Astra #5: Absent OLMo runs + setting `olmo2_replication_enabled=False` while retaining `90.98%` natural-EOS MUST fail closed!
    _populate_r7()
    for k_del in [k for k in list(r7_store.keys()) if "olmo2_1b_arm" in k]:
        del r7_store[k_del]
    for k_del_b in [k for k in list(r7_bytes.keys()) if "olmo2_1b_arm" in k]:
        del r7_bytes[k_del_b]
    tampered_olmo = dict(r7_store["llm_neo_stage2_2027/step2_corpora/olmo2_orig_precondition.json"])
    tampered_olmo["olmo2_replication_enabled"] = False
    r7_store["llm_neo_stage2_2027/step2_corpora/olmo2_orig_precondition.json"] = tampered_olmo
    w_bad_olmo = tmp_path / "r7_bad_olmo_precond"
    with pytest.raises(RuntimeError, match="failed SHA-256 authentication|contradicts recomputed"):
        phase_step2_analyze(w_bad_olmo)
    assert not (w_bad_olmo / "ALL_H200_DONE.json").exists()

    # Re-signing `precondition_sha256` over contradictory `olmo2_replication_enabled=False` + `0.9098 >= 0.80` ALSO fails closed!
    tampered_resigned = {k: v for k, v in tampered_olmo.items() if k != "precondition_sha256"}
    tampered_resigned["precondition_sha256"] = _canonical_hash(tampered_resigned)
    r7_store["llm_neo_stage2_2027/step2_corpora/olmo2_orig_precondition.json"] = tampered_resigned
    with pytest.raises(RuntimeError, match="contradicts recomputed|contradicts exact rational threshold"):
        phase_step2_analyze(tmp_path / "r7_bad_olmo_resigned")

    # 6. Fable P0-2: Honest `kl_match_status='not_adjudicable_kl_mismatch'` (`verif_rel=0.08 > 0.05`) completes co-primary synthesis cleanly!
    _populate_r7()
    w2_nonadj = dict(r7_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31002.json"])
    w2_nonadj.update(
        {
            "kl_match_status": "not_adjudicable_kl_mismatch",
            "kchat_lambda_verification_kl": 0.216,
            "verification_relative_error": 0.08,
            "verification_within_5pct": False,
            "preregistered_w_lambda_hypothesis_passed": False,
        }
    )
    r7_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31002.json"] = w2_nonadj
    _w2_ach_r7 = float(w2_nonadj["solver_result"]["achieved_calibration_kl"])
    _w2_nm_kl_r7 = (_w2_ach_r7 + 0.216) / 2.0
    r7_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armKchat_klmatched_wlam_s31002.json"]["gates"]["five_bucket_position_kl_1c"].update(
        {
            "verification_half_kl_full_vocab": 0.216,
            "historical_non_mcq_probe_kl_full_vocab": _w2_nm_kl_r7,
            "scalar_kl_full_vocab": _w2_nm_kl_r7,
            "bucket_kl_full_vocab": {b_k: _w2_nm_kl_r7 for b_k in camp.FIVE_BUCKET_NAMES},
        }
    )
    syn_nonadj = phase_step2_analyze(tmp_path / "r7_nonadj_w2")
    assert syn_nonadj["w_lambda_kl_matched_adjudication"]["all_seeds_adjudicable"] is False
    assert syn_nonadj["w_lambda_kl_matched_adjudication"]["all_seeds_passed"] is False
    assert (tmp_path / "r7_nonadj_w2" / "ALL_H200_DONE.json").is_file()

    # Forging `preregistered_w_lambda_hypothesis_passed=True` on a non-adjudicable report MUST fail closed!
    r7_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31002.json"] = {
        **w2_nonadj,
        "preregistered_w_lambda_hypothesis_passed": True,
    }
    with pytest.raises(RuntimeError, match="cannot claim preregistered_w_lambda_hypothesis_passed=True"):
        phase_step2_analyze(tmp_path / "r7_forged_nonadj")


def test_24_round8_astra_all_blockers_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Comprehensive closure verification for ALL `Astra-6.3 @ ultra` Round-8 (`40_*`) findings (`R8-1..R8-5`, `§5.1..5.3`):
      - `R8-1`: `--dry_run_no_gpu` writes ZERO files into `raw_vllm_generations_cache`, exercises full `Arm N`
        (`build_non_math_replacement_corpus`) + final `build_math_heldout_1600`, and any unauthenticated, dry-run stub,
        wrong-prompt, or wrong-model file planted in `raw_vllm_generations_cache` is purged before live vLLM execution!
      - `R8-2`: Missing `five_bucket_position_kl_1c` on `W_lambda` or `K_chat` (with forged `999`/`111` dose `scalar_kl`)
        OR an unregistered `_s31005` intermediate dose `run_id` fails closed!
      - `R8-3`: With `0.198` vs `0.200` (`1%` cal & verif error), supplying `kl_match_status="not_adjudicable_kl_mismatch"`
        or `verification_within_5pct=False` fails closed (`expected_status == "matched"` derived strictly from recomputed KL!).
      - `R8-4`: Wrong `addendum_version`, non-zero `git status` exit code (`rc=128`), or `STEP2_SHARD_*_DONE.json` with
        `'0'*64` `bound_addendum3_sha256` ALL fail closed!
      - `R8-5` & `§5.1`: Missing `training_hardware_and_stack`, training-vs-audit GPU UUID drift, empty GPU `uuid`,
        null `gsm8k_first_answer_acc`, contradictory Heldout `questions_sha256` across arms, impossible Heldout
        `fair_self_terminated_correct=1.0 > fair_first_answer_correct=0.0`, missing independent `audit_metrics_orig_olmo2_0425_1b.json`,
        disabled OLMo (`0.799 < 0.80`) with 7 orphan `p2_olmo2_1b_` artifacts present, and legacy HF client missing
        `revision`/`force_download`/`parent_commit` ALL fail closed without writing `ALL_H200_DONE.json`!
    """
    import subprocess
    import sys
    import sys
    import types
    from types import SimpleNamespace
    import huggingface_hub
    import transformers
    import transformers
    import neo_modern.orchestrator as orch_r8
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.contract_audit_eval import verify_sidecar_code_sandbox_preflight
    from neo_modern.data_pipeline import _canonical_hash
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"m_{i}": [4, 1] for i in range(2000)}))
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    from neo_modern.tools.wave3_decisive_verification import CANONICAL_QWEN3_PROBE_SHA256

    repo_root = Path(__file__).resolve().parents[1]

    # --- Pre-check: Expanded multi-pattern (`typing`, `@functools.lru_cache`, `heapq`, `re`, `numpy`) sandbox canary ---
    sbx_r8 = verify_sidecar_code_sandbox_preflight()
    assert sbx_r8["positive_passed"] is True and sbx_r8["negative_rejected"] is True

    # --- R8-4A: Wrong `addendum_version` or non-zero `git status` (`rc=128`) MUST fail closed! ---
    fake_add3 = tmp_path / "fake_addendum_v17.md"
    fake_add3.write_text(
        (repo_root / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
        .read_text(encoding="utf-8")
        .replace(camp.EXPECTED_ADDENDUM3_VERSION, "addendum_3_v1.7_locked"),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Addendum 3 version mismatch"):
        camp.verify_addendum3_preregistration_binding(fake_add3, repo_root=repo_root)

    real_sp_run = camp.subprocess.run
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("NEO_ALLOW_DIRTY_GIT_FOR_TEST", raising=False)
    monkeypatch.setattr(
        camp.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 128, "", "fatal: detected dubious ownership"),
    )
    with pytest.raises(RuntimeError, match="rc=128"):
        camp.verify_addendum3_preregistration_binding(
            repo_root / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md", repo_root=repo_root
        )
    monkeypatch.setattr(camp.subprocess, "run", real_sp_run)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "test_24_round8_astra_all_blockers_closed")

    # --- R8-1: `--dry_run_no_gpu` leaves `raw_vllm_generations_cache` completely untouched while exercising Arm N + Heldout,
    #           AND live execution purges any unauthenticated/stub/wrong-prompt/wrong-model cache before invoking vLLM! ---
    w_prep = tmp_path / "r8_prep_dir"
    data_c = w_prep / "data_cache"
    data_c.mkdir(parents=True)
    # Minimal fast synthetic rehearsal via monkeypatched STEP2_REQUIRED_EXAMPLES = 4
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 4)
    q_rows_4 = [
        {
            "id": f"gsm8k_train_{i}" if i < 2 else f"openhermes_2_5_{i}",
            "domain": "math" if i < 2 else "general",
            "source": "gsm8k_train" if i < 2 else "openhermes_2_5",
            "prompt": f"Solve item {i} cleanly.",
            "response": ("Step one explanation " * 8) + f" final {i}",
            "teacher_finish_reason": "stop",
            "teacher_stop_reason": None,
            "teacher_num_tokens": 36,
        }
        for i in range(4)
    ]
    for fn_c, rows_c, dtag_c, ptag_c, gmod_c, tfam_c in (
        ("qwen3_8b_10k.jsonl", q_rows_4, "qwen3_8b_10k", None, "Qwen/Qwen3-8B", "qwen3"),
        ("olmo2_7b_10k.jsonl", q_rows_4, "olmo2_7b_10k", None, "allenai/OLMo-2-1124-7B-Instruct", "olmo2"),
        ("qwen3_probe.jsonl", [{"id": "pr_0", "prompt": "Probe Q", "response": "Probe A"}], "qwen3_8b_10k", "qwen3_probe", "Qwen/Qwen3-8B", "qwen3"),
        ("olmo2_probe.jsonl", [{"id": "opr_0", "prompt": "OProbe Q", "response": "OProbe A"}], "olmo2_7b_10k", "olmo2_probe", "allenai/OLMo-2-1124-7B-Instruct", "olmo2"),
    ):
        (data_c / fn_c).write_text("\n".join(json.dumps(r) for r in rows_c) + "\n", encoding="utf-8")
        meta_c: Dict[str, Any] = {
            "dataset_tag": dtag_c,
            "generator_model": gmod_c,
            "tokenizer_family": tfam_c,
            "num_examples": len(rows_c),
            "total_records": len(rows_c),
            "prompt_ids_sha256": _canonical_hash([r.get("id") for r in rows_c]),
            "responses_sha256": _canonical_hash([str(r.get("response", "")) for r in rows_c]),
            "dataset_sha256": _canonical_hash(rows_c),
            "decoding_config": dict(camp.FROZEN_TEACHER_DECODING_CONFIG),
        }
        if ptag_c is not None:
            meta_c["probe_tag"] = ptag_c
        (data_c / f"{fn_c}.meta.json").write_text(json.dumps(meta_c, indent=2), encoding="utf-8")

    class _PrepTok(_DummyByteUTF8Tokenizer):
        def __init__(self) -> None:
            super().__init__()
            self.eos_token_id = 100257
            self.chat_template = "{{ messages }}"

        def apply_chat_template(self, msgs: Any, tokenize: bool = False, add_generation_prompt: bool = True, **kw: Any) -> Any:
            txt = " ".join(str(m.get("content", "")) for m in msgs)
            if tokenize:
                base = super().encode(txt, add_special_tokens=False)
                return base if add_generation_prompt else (base + [100257])
            return txt if add_generation_prompt else (txt + "<eos100257>")

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            if text.endswith("<eos100257>"):
                base = super().encode(text[: -len("<eos100257>")], add_special_tokens=False)
                return base + [100257]
            return super().encode(text, add_special_tokens=False)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _PrepTok())
    monkeypatch.setattr(
        camp,
        "_get_private_hf_api",
        lambda: (SimpleNamespace(repo_info=lambda *a, **k: SimpleNamespace(sha="rev_p", private=True), list_repo_files=lambda *a, **k: []), "tok"),
    )
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda self, hf_id: SimpleNamespace(sha="a1b2c3d4" * 5))

    def _fake_load_ds(hf_id: str, subset: Any = None, split: str = "train", **kw: Any) -> List[Dict[str, Any]]:
        if "MATH-lighteval" in hf_id:
            return (
                [{"problem": f"Distinct math500 item {i}.", "solution": "\\boxed{1}", "level": "Level 1", "type": "Algebra"} for i in range(500)]
                + [{"problem": f"Disjoint heldout candidate problem {k} with parameter alpha_{k}.", "solution": f"\\boxed{{{k}}}", "level": "Level 2", "type": "Geometry"} for k in range(1700)]
            )
        if "gsm8k" in hf_id:
            return [{"question": f"Solve item {i} cleanly.", "answer": ("Step one " * 6) + f"\n#### {i}"} for i in range(30)]
        return [
            {
                "conversations": [
                    {"from": "human", "value": f"Solve item {i} cleanly." if i < 6 else f"General creative writing topic {hf_id} {i}."},
                    {"from": "gpt", "value": ("Detailed non-math paragraph response " * 6) + f" conclusion {i}."},
                ]
            }
            for i in range(40)
        ]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=_fake_load_ds))
    monkeypatch.setattr(
        camp,
        "load_benchmark_suites_from_hf",
        lambda names=None: {
            "mmlu": [],
            "arc_challenge": [],
            "gsm8k": [],
            "math500": [{"id": f"m500_{i}", "question": f"Distinct math500 item {i}."} for i in range(500)],
            "humaneval_plus": [],
            "mbpp_plus": [],
        },
    )
    dry_res = camp.phase_prepare_step2_assets(w_prep, dry_run_no_gpu=True)
    assert dry_res["status"] == "dry_run_no_gpu_passed"
    assert "qwen_nonmath_n" in dry_res and "math_heldout_final_rehearsal_exclusions" in dry_res
    # Astra R9 §5.4: Production cache directory is NOT even created during `--dry_run_no_gpu` AND scratch is cleaned up!
    assert not (w_prep / "raw_vllm_generations_cache").exists()
    assert not (w_prep / "_dry_run_ephemeral_scratch").exists()

    # Plant fake unauthenticated / stub cache files across ALL 3 production cache targets and verify live run purges the target BEFORE calling vLLM!
    (w_prep / "raw_vllm_generations_cache").mkdir(parents=True, exist_ok=True)
    for stub_name in ("raw_reserve_qwen3_8b.jsonl", "raw_reserve_olmo2_7b.jsonl", "raw_arm_n_spare_qwen3_8b.jsonl"):
        (w_prep / "raw_vllm_generations_cache" / stub_name).write_text(
            '{"id":"openhermes_2_5_10","prompt":"fake","response":"Stub dry-run non-math teacher response."}\n',
            encoding="utf-8",
        )
    vllm_invoked = {"called": False, "purged_before_call": False}

    def _intercept_live_vllm(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, list) and "--_internal_vllm_worker" in cmd:
            out_arg = Path(cmd[cmd.index("--worker_out") + 1])
            vllm_invoked["called"] = True
            vllm_invoked["purged_before_call"] = not out_arg.exists()
            raise StopIteration("verified_live_vllm_invoked_after_cache_purge")
        return real_sp_run(cmd, *a, **kw)

    monkeypatch.setattr(camp.subprocess, "run", _intercept_live_vllm)
    with pytest.raises(StopIteration, match="verified_live_vllm_invoked_after_cache_purge"):
        camp.phase_prepare_step2_assets(w_prep, dry_run_no_gpu=False)
    assert vllm_invoked["called"] is True and vllm_invoked["purged_before_call"] is True
    monkeypatch.setattr(camp.subprocess, "run", real_sp_run)
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 10000)

    # --- End-to-End `phase_step2_analyze` Verifications for `R8-2`, `R8-3`, `R8-4`, `R8-5`, & `§5.1` ---
    monkeypatch.setattr(
        orch_r8,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_r8.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    r8_store: Dict[str, Any] = {}
    r8_bytes: Dict[str, bytes] = {}
    r8_rev = {"sha": "rev_r8_0001"}
    r8_repo_info_calls = {"n": 0}
    all_specs8 = build_step2_specs()
    sched8 = build_dual_stream_gpu_schedule(all_specs8, num_cards=3)
    bound12_r8 = camp.verify_addendum3_preregistration_binding(repo_root / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")

    buf8 = io.BytesIO()
    with gzip.GzipFile(fileobj=buf8, mode="wb") as gzf:
        for bn in orch_r8.CORE6_BENCHMARK_NAMES:
            for idx in range(orch_r8.CANONICAL_BENCHMARK_ITEM_COUNTS[bn]):
                iid = f"HumanEval/{idx}" if bn == "humaneval_plus" else f"{bn}_{idx}"
                gzf.write((json.dumps({"benchmark": bn, "id": iid, "correct": 1.0, "exec_status": "passed"}) + "\n").encode("utf-8"))
    ok8_gz = buf8.getvalue()
    ok8_benches = {bn: {"n_items": orch_r8.CANONICAL_BENCHMARK_ITEM_COUNTS[bn], "accuracy": 1.0} for bn in orch_r8.CORE6_BENCHMARK_NAMES}

    def _populate_r8() -> None:
        r8_store.clear()
        r8_bytes.clear()
        hq_s = "a" * 64
        ha_s = "b" * 64
        r8_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        he_ids = [f"HumanEval/{i}" for i in range(164)]
        r8_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            }
        }
        r8_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
                    }
                }
            },
        }
        olmo_p8 = {
            "model": "allenai/OLMo-2-0425-1B",
            "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
            "gsm8k_first_answer_acc": 0.45,
            "gsm8k_self_terminated_acc": 0.42,
            "threshold": 0.80,
            "olmo2_replication_enabled": True,
            "audit_protocol_hash": "proto_olmo",
            "evaluated_utc": "2026-12-17T00:00:00Z",
        }
        olmo_p8["precondition_sha256"] = _canonical_hash(olmo_p8)
        r8_store["llm_neo_stage2_2027/step2_corpora/olmo2_orig_precondition.json"] = olmo_p8
        r8_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json"] = {
            "run_id": "orig_olmo2_0425_1b",
            "three_scores_summary": {"gsm8k_natural_eos_before_delim": 1200 / 1319.0},
        }
        r8_store[f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json"] = [
            {"id": f"g_{i:04d}", "natural_eos_before_next_question": (i < 1200)} for i in range(1319)
        ]

        math_ids = [f"m1600_{i:04d}" for i in range(1600)]
        gsm_ids = [f"g_{i:04d}" for i in range(1319)]
        for sp in all_specs8:
            gh = 100 if "_armKbare_" in sp.run_id else 1100
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r8_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "macro_avg": 1.0,
                "paired_file": pf_n,
                "benchmarks": ok8_benches,
            }
            r8_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok8_gz
            r8_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "questions_sha256": hq_s,
                "answers_sha256": ha_s,
                "ids": math_ids,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r8_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"U-{sp.seed}"}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"U-{sp.seed}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": gh / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                    "mmlu_raw_r0_acc": 1000 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1150 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "questions_sha256": hq_s,
                        "answers_sha256": ha_s,
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": 700 / 1600.0,
                            "self_terminated_accuracy": 700 / 1600.0,
                        },
                    },
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 88 / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 96 / 164.0},
                        }
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            r8_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids[i],
                    "first_answer_correct": (1.0 if i < gh else 0.0),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < gh and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r8_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1150 else 0.0)} for i in range(2000)]
                }
                r8_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 88 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 96 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched8.items():
            r8_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": bound12_r8,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        for sd in (31001, 31002):
            w_rid = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
            kc_rid = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
            w_h = 950
            r8_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w_rid}.json"] = {
                "run_id": w_rid,
                "weights_sha256": "f" * 64,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sd}", "uuid": f"U-{sd}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": w_h / 1319.0,
                    "gsm8k_self_terminated_acc": w_h / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "questions_sha256": hq_s,
                        "answers_sha256": ha_s,
                        "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": 700 / 1600.0},
                    },
                    "five_bucket_position_kl_1c": {"scalar_kl_full_vocab": 0.15 * 0.90},
                },
            }
            r8_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{w_rid}.json"] = {
                "run_id": w_rid,
                "questions_sha256": hq_s,
                "answers_sha256": ha_s,
                "ids": math_ids,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
            }
            r8_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{w_rid}.json"] = [
                {
                    "id": gsm_ids[i],
                    "first_answer_correct": (1.0 if i < w_h else 0.0),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < w_h and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            r8_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"] = {
                "run_id": w_rid,
                "seed": sd,
                "kl_match_status": "matched",
                "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
                "source_kbare_run_id": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}",
                "source_kchat_run_id": kc_rid,
                "calibration_probe_ids": [f"p_e_{2 * j}" for j in range(32)],
                "verification_probe_ids": [f"p_o_{2 * j + 1}" for j in range(32)],
                "kbare_calibration_kl": 0.200,
                "kbare_verification_kl": 0.200,
                "solver_result": {"converged_within_tol": True, "lambda_star": 0.90, "achieved_calibration_kl": 0.198, "relative_error": 0.01},
                "lambda_star": 0.90,
                "kchat_lambda_verification_kl": 0.198,
                "verification_relative_error": 0.01,
                "verification_within_5pct": True,
                "w_lambda_gsm8k_natural_eos": 1200 / 1319.0,
                "w_lambda_gsm8k_self_terminated_acc": w_h / 1319.0,
                "kbare_gsm8k_self_terminated_acc": 100 / 1319.0,
                "self_terminated_advantage_over_kbare": (w_h - 100) / 1319.0,
                "exported_weights_sha256": "f" * 64,
                "dose_response_curve": (
                    [
                        {
                            "lambda": x,
                            "run_id": rid_d,
                            "scalar_kl": 0.15 * x,
                            "gsm8k_natural_eos_before_delim": (1200 / 1319.0 if rid_d in (w_rid, kc_rid) else 0.90),
                            "gsm8k_self_terminated_acc": ((w_h / 1319.0) if rid_d == w_rid else ((1100 / 1319.0) if rid_d == kc_rid else 0.72)),
                            "heldout1600_fair_first_acc": 700 / 1600.0,
                        }
                        for x, rid_d in (
                            (0.0, "p2_qwen3_1p7b_armKchat_doselam0p0_s31001"),
                            (0.25, "p2_qwen3_1p7b_armKchat_doselam0p25_s31001"),
                            (0.50, "p2_qwen3_1p7b_armKchat_doselam0p5_s31001"),
                            (0.75, "p2_qwen3_1p7b_armKchat_doselam0p75_s31001"),
                            (0.90, w_rid),
                            (1.0, kc_rid),
                            (1.25, "p2_qwen3_1p7b_armKchat_doselam1p25_s31001"),
                        )
                    ]
                    if sd == 31001
                    else []
                ),
            }
        _inject_r9_mandatory_store_fields(
            r8_store,
            math_ids=math_ids,
            gsm_ids=gsm_ids,
            hq_sha=hq_s,
            ha_sha=ha_s,
            s31001_gpu_name="PRO6000_31001",
            s31001_gpu_uuid="U-31001",
            bytes_dict=r8_bytes,
        )

    class _R8Api:
        def __init__(self) -> None:
            r8_repo_info_calls["n"] += 1
            self._neo_inspected_repo_info = SimpleNamespace(sha=r8_rev["sha"], private=True)

        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            r8_repo_info_calls["n"] += 1
            return self._neo_inspected_repo_info

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            assert revision == r8_rev["sha"]
            return list(set(r8_store.keys()) | set(r8_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            assert parent_commit == r8_rev["sha"]
            for op in operations:
                r8_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    def _r8_download(
        repo_id: str,
        repo_type: str,
        filename: str,
        token: str,
        revision: Any = None,
        cache_dir: Any = None,
        force_download: bool = False,
    ) -> str:
        assert revision == r8_rev["sha"] and force_download is True and cache_dir is not None
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        out_f = cdir / filename.replace("/", "__")
        if filename in r8_bytes:
            out_f.write_bytes(r8_bytes[filename])
            return str(out_f)
        out_f.write_text(json.dumps(r8_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R8Api(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r8_download)

    # Baseline clean run passes AND reuses `_neo_inspected_repo_info` (`repo_info` called ONLY ONCE in `_get_private_hf_api`!)
    _populate_r8()
    r8_repo_info_calls["n"] = 0
    syn_r8_ok = phase_step2_analyze(tmp_path / "r8_ok")
    assert syn_r8_ok["outcome_tree"]["outcome"] == "Outcome_II_Primarily_Contract_And_Source_Data_Transfer"
    assert r8_repo_info_calls["n"] == 1

    # --- R8-2A: Deleting `five_bucket_position_kl_1c` from W_lambda or K_chat while setting dose `scalar_kl=999` MUST fail closed! ---
    _populate_r8()
    del r8_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armKchat_klmatched_wlam_s31001.json"]["gates"]["five_bucket_position_kl_1c"]
    r8_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]["dose_response_curve"][4]["scalar_kl"] = 999.0
    with pytest.raises(RuntimeError, match="missing mandatory `gates.five_bucket_position_kl_1c.scalar_kl_full_vocab`"):
        phase_step2_analyze(tmp_path / "r8_missing_wlam_fb")

    # --- R8-2B: Unregistered `_s31005` intermediate dose `run_id` MUST fail closed! ---
    _populate_r8()
    r8_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]["dose_response_curve"][1]["run_id"] = (
        "p2_qwen3_1p7b_armKchat_doselam0p25_s31005"
    )
    with pytest.raises(RuntimeError, match="expected registered set"):
        phase_step2_analyze(tmp_path / "r8_unreg_dose_rid")

    # --- R8-3: With `0.198` vs `0.200` (`1% <= 5%` cal & verif error), claiming `not_adjudicable_kl_mismatch` MUST fail closed! ---
    _populate_r8()
    r8_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31002.json"]["kl_match_status"] = "not_adjudicable_kl_mismatch"
    with pytest.raises(RuntimeError, match="contradicts recomputed 5% adjudicability"):
        phase_step2_analyze(tmp_path / "r8_false_nonadj")

    # --- R8-4B: Replacing `bound_addendum3_sha256` with `'0'*64` in `STEP2_SHARD_0_DONE.json` MUST fail closed! ---
    _populate_r8()
    r8_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_0_DONE.json"]["bound_addendum3_sha256"] = {
        k: "0" * 64 for k in bound12_r8
    }
    with pytest.raises(RuntimeError, match="implementation binding mismatch"):
        phase_step2_analyze(tmp_path / "r8_bad_shard_sha")

    # --- R8-5A: Missing `training_hardware_and_stack`, training/audit GPU UUID mismatch, or empty `uuid=""` MUST fail closed! ---
    _populate_r8()
    t1_am_k = f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s31001.json"
    del r8_store[t1_am_k]["training_hardware_and_stack"]
    with pytest.raises(RuntimeError, match="Missing mandatory `training_hardware_and_stack`"):
        phase_step2_analyze(tmp_path / "r8_no_train_hw")

    _populate_r8()
    r8_store[t1_am_k]["training_hardware_and_stack"] = {
        "run_id": "p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s31001",
        "assigned_physical_gpu": {"name": "PRO6000_31001", "uuid": "DIFFERENT-UUID"},
        "gpus": [{"index": 0, "name": "PRO6000_31001", "uuid": "DIFFERENT-UUID"}],
        "host_provenance_history": [{"segment_start_step": 0, "assigned_physical_gpu": {"name": "PRO6000_31001", "uuid": "DIFFERENT-UUID"}, "gpu_devices": [{"index": 0, "name": "PRO6000_31001", "uuid": "DIFFERENT-UUID"}]}],
    }
    with pytest.raises(RuntimeError, match="Training vs audit physical GPU drift"):
        phase_step2_analyze(tmp_path / "r8_drift_train_hw")

    _populate_r8()
    for sp_z in all_specs8:
        if sp_z.seed == 31001:
            r8_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp_z.run_id}.json"]["hardware_and_stack"]["assigned_physical_gpu"]["uuid"] = ""
    with pytest.raises(RuntimeError, match="Missing(?:,)? (?:or )?placeholder(?:, or all-zero)? physical GPU identity"):
        phase_step2_analyze(tmp_path / "r8_empty_uuid")

    # --- R8-5B: `gsm8k_first_answer_acc = None`, contradictory Heldout `questions_sha256`, or impossible Heldout `self_term > first_ans` fail closed! ---
    _populate_r8()
    r8_store[t1_am_k]["three_scores_summary"]["gsm8k_first_answer_acc"] = None
    with pytest.raises(RuntimeError, match="gsm8k_first_answer_acc"):
        phase_step2_analyze(tmp_path / "r8_null_gsm_fa")

    _populate_r8()
    r1_am_k = f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armR_source_sft_r8_lr2e-05_s31001.json"
    r1_h_k = f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_p2_qwen3_1p7b_armR_source_sft_r8_lr2e-05_s31001.json"
    r8_store[r1_am_k]["gates"]["math_heldout_1600"]["questions_sha256"] = "9" * 64
    r8_store[r1_h_k]["questions_sha256"] = "9" * 64
    with pytest.raises(RuntimeError, match="contradictory MATH-Heldout-1600 corpus SHA-256"):
        phase_step2_analyze(tmp_path / "r8_diff_held_sha")

    _populate_r8()
    r8_store[r1_h_k]["fair_self_terminated_correct"][900] = 1.0  # item 900 has fair_first_answer_correct == 0.0!
    with pytest.raises(ValueError, match="impossible Heldout self-termination score"):
        phase_step2_analyze(tmp_path / "r8_imp_held_st")

    # --- R8-5C: Missing independent OLMo Orig audit OR disabled OLMo (`0.799 < 0.80`) with orphan `p2_olmo2_1b_` artifacts MUST fail closed! ---
    _populate_r8()
    del r8_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json"]
    with pytest.raises(RuntimeError, match="Missing mandatory independent OLMo-2 Orig"):
        phase_step2_analyze(tmp_path / "r8_no_olmo_orig")

    _populate_r8()
    _inject_r9_mandatory_store_fields(
        r8_store,
        math_ids=[f"m1600_{i:04d}" for i in range(1600)],
        gsm_ids=[f"g_{i:04d}" for i in range(1319)],
        hq_sha="a" * 64,
        ha_sha="b" * 64,
        s31001_gpu_name="PRO6000_31001",
        s31001_gpu_uuid="U-31001",
        olmo_nat_cnt=1000,
        bytes_dict=r8_bytes,
    )
    with pytest.raises(RuntimeError, match="OLMo-2 replication disabled.*yet OLMo-2 Step-2 artifacts exist"):
        phase_step2_analyze(tmp_path / "r8_orphan_olmo")

    # --- §5.1: Legacy `hf_hub_download(repo_id, repo_type, filename, token)` without `revision`/`force_download` MUST fail closed! ---
    _populate_r8()
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo_id, repo_type, filename, token: "legacy")
    with pytest.raises(RuntimeError, match="lacks (?:explicit )?mandatory `revision`"):
        phase_step2_analyze(tmp_path / "r8_legacy_dl")


def test_25_round9_astra_all_blockers_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Comprehensive closure verification for ALL `Astra-6.3 @ ultra` Round-9 (`42_*`) findings (`R9-1..R9-5`, `§5.1..5.4`):
      - `R9-1`: 1-row underlying EOS contradiction (`1056/1319` `final_natural_eos=True, continued=False` vs recorded
        `1055/1319 = 79.9848% < 80%` with matching summaries & recomputed `precondition_sha256`) is REJECTED by
        `verify_olmo2_orig_precondition_strict` across `Step 1` reuse, `prepare_step2_assets`, `step2_shard`, and `step2_analyze`!
      - `R9-2` & `§5.4`: Corrupted teacher source containing a dry-run stub (even with stale or regenerated `.meta.json`)
        is REJECTED before processing/publication; tampered `decoding_config` in `.auth.json` invalidates live cache;
        failed `--dry_run_no_gpu` cleans up `_dry_run_ephemeral_scratch` and never creates `raw_vllm_generations_cache`!
      - `R9-3`: Removing `five_bucket_position_kl_1c` or setting `scalar_kl_full_vocab=NaN` on seed `31002` fails closed;
        forged intermediate dose (`lambda=0.25, KL=999, EOS=0, self_term=1`) fails closed against raw sidecar audit;
        swapping `calibration_probe_ids` and `verification_probe_ids` fails closed against canonical `qwen3_probe` IDs;
        and `0.190` vs `0.200` (`5.000000%` exact!) PASSES the inclusive 5% boundary!
      - `R9-4`: Placeholder `name="N/A", uuid="N/A"` fails closed; pre-existing completed `s31004` bundles carrying `GPU-A`
        provenance supplied to an extension launcher on `GPU-B` fail closed WITHOUT overwriting `training_gpu_provenance.json`!
      - `R9-5`: Removing `questions_sha256` / `answers_sha256` / `fair_natural_eos_before_next_question` from `K_chat` Heldout
        OR supplying contradictory `first_ans=700/1600, nat_eos=100%, self_term=0%` fails closed!
      - `§5.1` & `§5.3`: Legacy unpinned HF client fails closed in `phase_step2_extension_31004` BEFORE acquiring lock;
        `BatchEncoding({"input_ids": [..., 100257]})` passes `verify_teacher_student_subword_parity`!
    """
    import sys
    import types
    from types import SimpleNamespace
    import huggingface_hub
    import transformers
    from safetensors.torch import save_file
    import neo_modern.orchestrator as orch_r9
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.data_pipeline import _canonical_hash
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"m_{i}": [4, 1] for i in range(2000)}))
    from neo_modern.eval_harness import compute_model_dir_weights_sha256
    from neo_modern.step2_supervision_matrix import (
        build_step2_extension_31004_specs,
        verify_teacher_student_subword_parity,
    )
    from neo_modern.tools.wave3_decisive_verification import CANONICAL_QWEN3_PROBE_SHA256

    repo_root = Path(__file__).resolve().parents[1]
    bound12_r9 = camp.verify_addendum3_preregistration_binding(repo_root / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    assert len(bound12_r9) == 12

    # --- §5.3: Transformers 5.x `BatchEncoding({"input_ids": [..., 100257]})` compatibility ---
    class _BatchEncTok(_DummyByteUTF8Tokenizer):
        def __init__(self) -> None:
            super().__init__()
            self.eos_token_id = 100257
            self.chat_template = "{{ messages }}"

        def apply_chat_template(self, msgs: Any, tokenize: bool = False, add_generation_prompt: bool = True, **kw: Any) -> Any:
            return {"input_ids": [11, 22, 100257], "attention_mask": [1, 1, 1]}

    be_tok = _BatchEncTok()
    par_be = verify_teacher_student_subword_parity(be_tok, be_tok, ["clean sample response"], expected_shared_eos_id=100257)
    assert par_be["subword_parity_ok"] is True and par_be["teacher_chat_template_appends_eos"] is True

    # --- R9-1: Exact 1-row underlying EOS contradiction (`1056/1319 = 80.0607%` underlying vs `1055/1319 = 79.9848%` recorded) ---
    bad_olmo_rows = [
        {
            "id": f"gsm8k_{i}",
            "first_answer_correct": (1.0 if i < 500 else 0.0),
            "full_output_correct": (1.0 if i < 500 else 0.0),
            "final_natural_eos": (i < 1056),
            "continued_into_new_question": False,
            "hit_delimiter": None,
            "finish_reason": ("stop" if i < 1056 else "length"),
            "num_tokens": (16 if i < 1056 else 2048),
            "stop_reason": None,
            "final_token_id": (100257 if i < 1056 else 10),
            "has_interior_eos": False,
            "text_token_reconciled": True,
            "parsed_first_answer": ("42" if i < 500 else "0"),
            "parsed_full_answer": ("42" if i < 500 else "0"),
            "gold": "42",
            "cap_exhausted": (i >= 1056),
            "natural_eos_before_next_question": (i < 1055),
            "self_terminated_correct": (1.0 if i < 500 else 0.0),
        }
        for i in range(1319)
    ]
    bad_olmo_pre = {
        "model": "allenai/OLMo-2-0425-1B",
        "gsm8k_natural_eos_before_delim": 1055 / 1319.0,
        "gsm8k_first_answer_acc": 500 / 1319.0,
        "gsm8k_self_terminated_acc": 500 / 1319.0,
        "threshold": 0.80,
        "olmo2_replication_enabled": False,
        "audit_protocol_hash": "proto_olmo",
        "evaluated_utc": "2026-12-17T00:00:00Z",
    }
    bad_olmo_pre["precondition_sha256"] = _canonical_hash(bad_olmo_pre)
    bad_olmo_am = {
        "run_id": "orig_olmo2_0425_1b",
        "model_path": "allenai/OLMo-2-0425-1B",
        "peft_lora_dir": None,
        "bundle_dir_for_runtime": None,
        "protocol_hash": "proto_olmo",
        "three_scores_summary": {
            "gsm8k_natural_eos_before_delim": 1055 / 1319.0,
            "gsm8k_first_answer_acc": 500 / 1319.0,
            "gsm8k_self_terminated_acc": 500 / 1319.0,
        },
        "gates": {
            "gsm8k_termination_1b": {
                "benchmark": "gsm8k",
                "protocol": "eos_only_no_external_stops",
                "eos_id_set": [100257],
                "n_items": 1319,
                "first_answer_accuracy": 500 / 1319.0,
                "full_output_accuracy": 500 / 1319.0,
                "self_terminated_accuracy": 500 / 1319.0,
                "natural_eos_before_next_question_rate": 1055 / 1319.0,
                "continued_into_new_question_rate": 0.0,
                "final_natural_eos_rate": 1056 / 1319.0,
                "cap_exhaustion_rate": (1319 - 1056) / 1319.0,
            }
        },
    }
    with pytest.raises(RuntimeError, match="contradictory underlying EOS fields"):
        camp.verify_olmo2_orig_precondition_strict(bad_olmo_pre, bad_olmo_am, bad_olmo_rows)

    # --- R9-2: Corrupted teacher input with a dry-run stub (even with matching `.meta.json`) MUST fail closed! ---
    w_corrupt = tmp_path / "r9_corrupt_prep"
    dc_corrupt = w_corrupt / "data_cache"
    dc_corrupt.mkdir(parents=True)
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 2)
    stub_rows = [
        {"id": "gsm8k_train_0", "domain": "math", "prompt": "Q0", "response": "Stub dry-run verified clean response without benchmark collisions."},
        {"id": "openhermes_2_5_1", "domain": "general", "prompt": "Q1", "response": "Genuine clean response."},
    ]
    clean_2 = [
        {"id": "gsm8k_train_0", "domain": "math", "prompt": "Q0", "response": "Clean math response."},
        {"id": "openhermes_2_5_1", "domain": "general", "prompt": "Q1", "response": "Genuine clean response."},
    ]
    for fn_s, dtag_s, ptag_s, gmod_s, tfam_s, r_s in (
        ("qwen3_8b_10k.jsonl", "qwen3_8b_10k", None, "Qwen/Qwen3-8B", "qwen3", stub_rows),
        ("olmo2_7b_10k.jsonl", "olmo2_7b_10k", None, "allenai/OLMo-2-1124-7B-Instruct", "olmo2", clean_2),
        ("qwen3_probe.jsonl", "qwen3_8b_10k", "qwen3_probe", "Qwen/Qwen3-8B", "qwen3", [{"id": "p0", "prompt": "P", "response": "R"}]),
        ("olmo2_probe.jsonl", "olmo2_7b_10k", "olmo2_probe", "allenai/OLMo-2-1124-7B-Instruct", "olmo2", [{"id": "op0", "prompt": "P", "response": "R"}]),
    ):
        (dc_corrupt / fn_s).write_text("\n".join(json.dumps(x) for x in r_s) + "\n", encoding="utf-8")
        m_s: Dict[str, Any] = {
            "dataset_tag": dtag_s,
            "generator_model": gmod_s,
            "tokenizer_family": tfam_s,
            "num_examples": len(r_s),
            "total_records": len(r_s),
            "prompt_ids_sha256": _canonical_hash([x["id"] for x in r_s]),
            "responses_sha256": _canonical_hash([x["response"] for x in r_s]),
            "dataset_sha256": _canonical_hash(r_s),
            "decoding_config": dict(camp.FROZEN_TEACHER_DECODING_CONFIG),
        }
        if ptag_s:
            m_s["probe_tag"] = ptag_s
        (dc_corrupt / f"{fn_s}.meta.json").write_text(json.dumps(m_s), encoding="utf-8")
    _ds_stub = types.ModuleType("datasets")
    _ds_stub.load_dataset = lambda *a, **k: []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", _ds_stub)
    monkeypatch.setattr(
        camp,
        "_get_private_hf_api",
        lambda: (SimpleNamespace(repo_info=lambda *a, **k: SimpleNamespace(sha="rev_c", private=True), list_repo_files=lambda *a, **k: []), "tok"),
    )
    with pytest.raises(RuntimeError, match="Placeholder dry-run stub detected"):
        camp.phase_prepare_step2_assets(w_corrupt, dry_run_no_gpu=True)
    assert not (w_corrupt / "raw_vllm_generations_cache").exists()
    assert not (w_corrupt / "_dry_run_ephemeral_scratch").exists()
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 10000)

    # --- §5.1 & R9-4: `phase_step2_extension_31004` rejects legacy HF client AND refuses to overwrite `GPU-A` with `GPU-B`! ---
    elig_out9 = {
        "outcome": "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping",
        "seed_ids": [31001, 31002, 31003],
        "Kchat_minus_Kbare_selfterm_gsm8k": {"diff": 0.65, "per_seed_diffs": [0.64, 0.65, 0.66], "holm_p_value": 0.001},
        "T_minus_R_math1600": {
            "diff": 0.02375,
            "per_seed_diffs": [0.02, 0.025, 0.02625],
            "ci_low": -0.002,
            "ci_high": 0.052,
            "holm_p_value": 0.07,
            "tost_margin": 0.02,
            "tost_90ci_low": 0.001,
            "tost_90ci_high": 0.045,
            "tost_equivalent_90ci": False,
        },
    }
    ext_store9: Dict[str, Any] = {
        f"{STEP2_AUDIT_HF_DIR}/final_post_review_statistical_synthesis.json": {
            "outcome_tree": elig_out9,
            "eligible_for_one_time_31004_extension": True,
            "outcome_tree_4seed_extension_31004": None,
        }
    }

    class _LegacyExtApi:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha="rev_leg", private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model") -> List[str]:  # Missing `revision`!
            return list(ext_store9.keys())

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            pass

    monkeypatch.setattr(camp, "_startup_preflight_banner", lambda *a, **k: {})
    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_LegacyExtApi(), "tok"))
    with pytest.raises(RuntimeError, match="lacks (?:explicit )?mandatory `revision`"):
        camp.phase_step2_extension_31004(tmp_path / "ext_legacy_fail")

    w_ext_gpu = tmp_path / "ext_gpu_preserve"
    dc_e = w_ext_gpu / "data_cache"
    hd_e = w_ext_gpu / "heldout_math_1600"
    rd_e = w_ext_gpu / "runs_step2_ext31004"
    for _ed in (dc_e, hd_e, rd_e):
        _ed.mkdir(parents=True, exist_ok=True)
    probe_b_e = b'{"id":"p0","prompt":"P","response":"R"}\n'
    ds_b_e = b'{"id":"d0","prompt":"P","response":"R"}\n'
    probe_sha_e = hashlib.sha256(probe_b_e).hexdigest()
    ds_sha_e = hashlib.sha256(ds_b_e).hexdigest()
    for _cfn in ("qwen3_step2_source_r.jsonl", "qwen3_step2_teacher_t.jsonl", "qwen3_step2_nonmath_n.jsonl", "olmo2_step2_source_r.jsonl", "olmo2_step2_teacher_t.jsonl"):
        (dc_e / _cfn).write_bytes(ds_b_e)
        (dc_e / f"{_cfn}.meta.json").write_text("{}", encoding="utf-8")
    for _pfn in ("qwen3_probe.jsonl", "olmo2_probe.jsonl"):
        (dc_e / _pfn).write_bytes(probe_b_e)
        (dc_e / f"{_pfn}.meta.json").write_text("{}", encoding="utf-8")
    for _hfn in ("math_heldout_1600_questions.jsonl", "math_heldout_1600_answers.jsonl"):
        (hd_e / _hfn).write_bytes(b"{}\n")
    hman_e = {
        "questions_sha256": hashlib.sha256(b"{}\n").hexdigest(),
        "answers_sha256": hashlib.sha256(b"{}\n").hexdigest(),
        "audited_corpus_and_probe_sha256": {
            "qwen3_step2_source_r.jsonl": ds_sha_e,
            "qwen3_step2_teacher_t.jsonl": ds_sha_e,
            "qwen3_step2_nonmath_n.jsonl": ds_sha_e,
            "olmo2_step2_source_r.jsonl": ds_sha_e,
            "olmo2_step2_teacher_t.jsonl": ds_sha_e,
            "qwen3_probe.jsonl": probe_sha_e,
            "olmo2_probe.jsonl": probe_sha_e,
        },
    }
    hman_e["manifest_body_sha256"] = _canonical_hash(hman_e)
    (hd_e / "math_heldout_1600_manifest.json").write_text(json.dumps(hman_e), encoding="utf-8")

    for sp_x in build_step2_extension_31004_specs():
        rx_d = rd_e / sp_x.run_id
        rx_d.mkdir(parents=True, exist_ok=True)
        wf_x = rx_d / "adapter_weights.safetensors"
        save_file({"q_proj.lora_A.weight": torch.ones(4, 4)}, str(wf_x))
        wsha_x = compute_model_dir_weights_sha256(wf_x)
        pt_x = rx_d / "probe_trace.jsonl"
        pt_x.write_text(
            "\n".join(json.dumps({"run_id": sp_x.run_id, "step": s, "probe/ce": 1.1}) for s in (0, 100, 200, 300, 400, 500, 600, 625)) + "\n",
            encoding="utf-8",
        )
        pt_sha_x = hashlib.sha256(pt_x.read_bytes()).hexdigest()
        (rx_d / "adapter_meta.json").write_text(
            json.dumps(
                {
                    "run_id": sp_x.run_id,
                    "is_lora": True,
                    "weights_file": "adapter_weights.safetensors",
                    "weights_sha256": wsha_x,
                    "spec_hash": sp_x.spec_hash,
                    "training_hash": "0123456789abcdef",
                    "dataset_sha256": ds_sha_e,
                    "probe_sha256": probe_sha_e,
                    "probe_trace_sha256": pt_sha_x,
                }
            ),
            encoding="utf-8",
        )
        (rx_d / "train_manifest.json").write_text(
            json.dumps(
                {
                    "run_id": sp_x.run_id,
                    "spec_hash": sp_x.spec_hash,
                    "training_hash": "0123456789abcdef",
                    "target_steps": 625,
                    "completed_steps": 625,
                    "world_size": 1,
                    "samples_consumed": 10000,
                    "effective_supervised_tokens": 500000,
                    "dataset_sha256": ds_sha_e,
                    "probe_sha256": probe_sha_e,
                    "probe_trace_sha256": pt_sha_x,
                    "weights_sha256": wsha_x,
                    "assigned_physical_gpu": {"name": "PRO6000_GPU_A", "uuid": "GPU-AAAA1111"},
                    "gpu_devices": [{"index": 0, "name": "PRO6000_GPU_A", "uuid": "GPU-AAAA1111"}],
                    "host_provenance_history": [
                        {
                            "segment_start_step": 0,
                            "assigned_physical_gpu": {"name": "PRO6000_GPU_A", "uuid": "GPU-AAAA1111"},
                            "gpu_devices": [{"index": 0, "name": "PRO6000_GPU_A", "uuid": "GPU-AAAA1111"}],
                        }
                    ],
                    "config": {"per_device_batch_size": 4, "grad_accum_steps": 4, "eval_probe_every": 100},
                }
            ),
            encoding="utf-8",
        )
        (rx_d / "TRAIN_DONE.json").write_text(
            json.dumps(
                {
                    "status": "train_completed",
                    "run_id": sp_x.run_id,
                    "spec_hash": sp_x.spec_hash,
                    "training_hash": "0123456789abcdef",
                    "dataset_sha256": ds_sha_e,
                    "probe_sha256": probe_sha_e,
                    "probe_trace_sha256": pt_sha_x,
                    "target_steps": 625,
                    "completed_steps": 625,
                    "weights_sha256": wsha_x,
                    "provenance": {
                        "spec_hash": sp_x.spec_hash,
                        "training_hash": "0123456789abcdef",
                        "dataset_sha256": ds_sha_e,
                        "probe_sha256": probe_sha_e,
                        "probe_trace_sha256": pt_sha_x,
                        "target_steps": 625,
                        "weights_sha256": wsha_x,
                        "assigned_physical_gpu": {"name": "PRO6000_GPU_A", "uuid": "GPU-AAAA1111"},
                        "gpu_devices": [{"index": 0, "name": "PRO6000_GPU_A", "uuid": "GPU-AAAA1111"}],
                        "host_provenance_history": [
                            {
                                "segment_start_step": 0,
                                "assigned_physical_gpu": {"name": "PRO6000_GPU_A", "uuid": "GPU-AAAA1111"},
                                "gpu_devices": [{"index": 0, "name": "PRO6000_GPU_A", "uuid": "GPU-AAAA1111"}],
                            }
                        ],
                    },
                }
            ),
            encoding="utf-8",
        )
        (rx_d / "training_gpu_provenance.json").write_text(
            json.dumps(
                {
                    "run_id": sp_x.run_id,
                    "assigned_physical_gpu": {"name": "PRO6000_GPU_A", "uuid": "GPU-AAAA1111"},
                    "gpus": [{"index": 0, "name": "PRO6000_GPU_A", "uuid": "GPU-AAAA1111"}],
                    "host_provenance_history": [
                        {
                            "segment_start_step": 0,
                            "assigned_physical_gpu": {"name": "PRO6000_GPU_A", "uuid": "GPU-AAAA1111"},
                            "gpu_devices": [{"index": 0, "name": "PRO6000_GPU_A", "uuid": "GPU-AAAA1111"}],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    class _PinnedExtApi:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha="rev_ext_ok", private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return list(ext_store9.keys())

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            for op in operations:
                ext_store9[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    def _ext_dl9(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        cdir = Path(cache_dir or (tmp_path / "ext_dl_c"))
        cdir.mkdir(parents=True, exist_ok=True)
        p = cdir / filename.replace("/", "__")
        p.write_text(json.dumps(ext_store9[filename]), encoding="utf-8")
        return str(p)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_PinnedExtApi(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _ext_dl9)
    monkeypatch.setattr(camp, "_resolve_assigned_physical_gpu_index", lambda: 0)
    monkeypatch.setattr(
        camp,
        "_collect_hardware_and_stack_provenance",
        lambda: {"assigned_physical_gpu": {"name": "PRO6000_GPU_B", "uuid": "GPU-BBBB2222"}},
    )
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", probe_sha_e)
    with pytest.raises(RuntimeError, match="refusing to overwrite training_gpu_provenance.json"):
        camp.phase_step2_extension_31004(w_ext_gpu)
    for sp_x in build_step2_extension_31004_specs():
        preserved = json.loads((rd_e / sp_x.run_id / "training_gpu_provenance.json").read_text(encoding="utf-8"))
        assert preserved["assigned_physical_gpu"] == {"name": "PRO6000_GPU_A", "uuid": "GPU-AAAA1111"}

    # --- Full 26-Run `phase_step2_analyze` Verification for `R9-1`, `R9-3`, `R9-4`, & `R9-5` ---
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    monkeypatch.setattr(
        orch_r9,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_r9.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    r9_store: Dict[str, Any] = {}
    r9_bytes: Dict[str, bytes] = {}
    r9_rev = {"sha": "rev_r9_0001"}
    all_specs9 = build_step2_specs()
    sched9 = build_dual_stream_gpu_schedule(all_specs9, num_cards=3)

    buf9 = io.BytesIO()
    with gzip.GzipFile(fileobj=buf9, mode="wb") as gzf:
        for bn in orch_r9.CORE6_BENCHMARK_NAMES:
            for idx in range(orch_r9.CANONICAL_BENCHMARK_ITEM_COUNTS[bn]):
                iid = f"HumanEval/{idx}" if bn == "humaneval_plus" else f"{bn}_{idx}"
                gzf.write((json.dumps({"benchmark": bn, "id": iid, "correct": 1.0, "exec_status": "passed"}) + "\n").encode("utf-8"))
    ok9_gz = buf9.getvalue()
    ok9_benches = {bn: {"n_items": orch_r9.CANONICAL_BENCHMARK_ITEM_COUNTS[bn], "accuracy": 1.0} for bn in orch_r9.CORE6_BENCHMARK_NAMES}

    def _populate_r9() -> None:
        r9_store.clear()
        r9_bytes.clear()
        hq_s = "a" * 64
        ha_s = "b" * 64
        math_ids = [f"m1600_{i:04d}" for i in range(1600)]
        gsm_ids = [f"g_{i:04d}" for i in range(1319)]
        he_ids = [f"HumanEval/{i}" for i in range(164)]
        r9_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        r9_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            }
        }
        r9_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
                    }
                }
            },
        }
        for sp in all_specs9:
            gh = 100 if "_armKbare_" in sp.run_id else 1100
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r9_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "macro_avg": 1.0,
                "paired_file": pf_n,
                "benchmarks": ok9_benches,
            }
            r9_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok9_gz
            r9_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "questions_sha256": hq_s,
                "answers_sha256": ha_s,
                "ids": math_ids,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r9_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"U-{sp.seed}"}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"U-{sp.seed}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": gh / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                    "mmlu_raw_r0_acc": 1000 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1150 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "questions_sha256": hq_s,
                        "answers_sha256": ha_s,
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": 700 / 1600.0,
                            "self_terminated_accuracy": 700 / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        },
                    },
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 88 / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 96 / 164.0},
                        }
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            r9_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids[i],
                    "first_answer_correct": (1.0 if i < gh else 0.0),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < gh and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r9_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1150 else 0.0)} for i in range(2000)]
                }
                r9_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 88 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 96 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched9.items():
            r9_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": bound12_r9,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        for sd in (31001, 31002):
            w_rid = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
            kc_rid = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
            w_h = 950
            r9_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w_rid}.json"] = {
                "run_id": w_rid,
                "weights_sha256": "f" * 64,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sd}", "uuid": f"U-{sd}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": w_h / 1319.0,
                    "gsm8k_self_terminated_acc": w_h / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "questions_sha256": hq_s,
                        "answers_sha256": ha_s,
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": 700 / 1600.0,
                            "self_terminated_accuracy": 700 / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        },
                    },
                    "five_bucket_position_kl_1c": {"scalar_kl_full_vocab": 0.15 * 0.90},
                },
            }
            r9_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{w_rid}.json"] = {
                "run_id": w_rid,
                "questions_sha256": hq_s,
                "answers_sha256": ha_s,
                "ids": math_ids,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r9_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{w_rid}.json"] = [
                {
                    "id": gsm_ids[i],
                    "first_answer_correct": (1.0 if i < w_h else 0.0),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < w_h and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            # R9-3 exact 5% boundary check (`0.190` vs `0.200` == `0.05` exact!)
            r9_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"] = {
                "run_id": w_rid,
                "seed": sd,
                "kl_match_status": "matched",
                "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
                "source_kbare_run_id": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}",
                "source_kchat_run_id": kc_rid,
                "calibration_probe_ids": list(camp.CANONICAL_QWEN3_CALIBRATION_PROBE_IDS),
                "verification_probe_ids": list(camp.CANONICAL_QWEN3_VERIFICATION_PROBE_IDS),
                "kbare_calibration_kl": 0.200,
                "kbare_verification_kl": 0.200,
                "solver_result": {"converged_within_tol": True, "lambda_star": 0.90, "achieved_calibration_kl": 0.190, "relative_error": 0.05},
                "lambda_star": 0.90,
                "kchat_lambda_verification_kl": 0.190,
                "verification_relative_error": 0.05,
                "verification_within_5pct": True,
                "w_lambda_gsm8k_natural_eos": 1200 / 1319.0,
                "w_lambda_gsm8k_self_terminated_acc": w_h / 1319.0,
                "kbare_gsm8k_self_terminated_acc": 100 / 1319.0,
                "self_terminated_advantage_over_kbare": (w_h - 100) / 1319.0,
                "exported_weights_sha256": "f" * 64,
                "dose_response_curve": (
                    [
                        {
                            "lambda": x,
                            "run_id": rid_d,
                            "scalar_kl": 0.15 * x,
                            "gsm8k_natural_eos_before_delim": (1200 / 1319.0 if rid_d in (w_rid, kc_rid) else 1187 / 1319.0),
                            "gsm8k_self_terminated_acc": ((w_h / 1319.0) if rid_d == w_rid else ((1100 / 1319.0) if rid_d == kc_rid else 950 / 1319.0)),
                            "heldout1600_fair_first_acc": 700 / 1600.0,
                        }
                        for x, rid_d in (
                            (0.0, "p2_qwen3_1p7b_armKchat_doselam0p0_s31001"),
                            (0.25, "p2_qwen3_1p7b_armKchat_doselam0p25_s31001"),
                            (0.50, "p2_qwen3_1p7b_armKchat_doselam0p5_s31001"),
                            (0.75, "p2_qwen3_1p7b_armKchat_doselam0p75_s31001"),
                            (0.90, w_rid),
                            (1.0, kc_rid),
                            (1.25, "p2_qwen3_1p7b_armKchat_doselam1p25_s31001"),
                        )
                    ]
                    if sd == 31001
                    else []
                ),
            }
        _inject_r9_mandatory_store_fields(
            r9_store,
            math_ids=math_ids,
            gsm_ids=gsm_ids,
            hq_sha=hq_s,
            ha_sha=ha_s,
            s31001_gpu_name="PRO6000_31001",
            s31001_gpu_uuid="U-31001",
            bytes_dict=r9_bytes,
        )

    class _R9Api:
        def __init__(self) -> None:
            self._neo_inspected_repo_info = SimpleNamespace(sha=r9_rev["sha"], private=True)

        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return self._neo_inspected_repo_info

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            assert revision == r9_rev["sha"]
            return list(set(r9_store.keys()) | set(r9_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            assert parent_commit == r9_rev["sha"]
            for op in operations:
                r9_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    def _r9_download(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        out_f = cdir / filename.replace("/", "__")
        if filename in r9_bytes:
            out_f.write_bytes(r9_bytes[filename])
            return str(out_f)
        out_f.write_text(json.dumps(r9_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R9Api(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r9_download)

    # Clean baseline (including exact `0.190` vs `0.200` == `5.00%` inclusive boundary!) passes!
    _populate_r9()
    syn_r9 = phase_step2_analyze(tmp_path / "r9_ok_5pct_exact")
    assert syn_r9["w_lambda_kl_matched_adjudication"]["all_seeds_adjudicable"] is True
    assert syn_r9["w_lambda_kl_matched_adjudication"]["all_seeds_passed"] is True

    # R9-3A: Removing `five_bucket_position_kl_1c` on seed 31002 OR setting `scalar_kl_full_vocab=NaN` on seed 31002 fails closed!
    _populate_r9()
    del r9_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armKchat_klmatched_wlam_s31002.json"]["gates"]["five_bucket_position_kl_1c"]
    with pytest.raises(RuntimeError, match="missing mandatory `gates.five_bucket_position_kl_1c.scalar_kl_full_vocab`"):
        phase_step2_analyze(tmp_path / "r9_no_wlam_fb_s31002")

    _populate_r9()
    r9_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armKchat_klmatched_wlam_s31002.json"]["gates"]["five_bucket_position_kl_1c"][
        "scalar_kl_full_vocab"
    ] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        phase_step2_analyze(tmp_path / "r9_nan_wlam_fb_s31002")

    # R9-3B: Forged intermediate `lambda=0.25` (`KL=999, EOS=0, self_term=1`) fails closed against raw sidecar audit!
    _populate_r9()
    r9_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]["dose_response_curve"][1].update(
        {"scalar_kl": 999.0, "gsm8k_natural_eos_before_delim": 0.0, "gsm8k_self_terminated_acc": 1.0}
    )
    with pytest.raises(RuntimeError, match="intermediate dose.*contradicts raw sidecar audit"):
        phase_step2_analyze(tmp_path / "r9_forged_interm_025")

    # R9-3C: Swapping `calibration_probe_ids` and `verification_probe_ids` fails closed against canonical `qwen3_probe` split!
    _populate_r9()
    w1_sw = r9_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]
    w1_sw["calibration_probe_ids"], w1_sw["verification_probe_ids"] = w1_sw["verification_probe_ids"], w1_sw["calibration_probe_ids"]
    with pytest.raises(RuntimeError, match="canonical even/odd qwen3_probe split"):
        phase_step2_analyze(tmp_path / "r9_swapped_probes")

    # R9-4: Placeholder `name="N/A", uuid="N/A"` across all runs MUST fail closed!
    _populate_r9()
    for _k_na, _v_na in list(r9_store.items()):
        if isinstance(_v_na, dict) and "hardware_and_stack" in _v_na:
            _v_na["hardware_and_stack"]["assigned_physical_gpu"] = {"name": "N/A", "uuid": "N/A"}
            if "training_hardware_and_stack" in _v_na:
                _v_na["training_hardware_and_stack"]["assigned_physical_gpu"] = {"name": "N/A", "uuid": "N/A"}
    with pytest.raises(RuntimeError, match="Missing(?:,)? (?:or )?placeholder(?:, or all-zero)? physical GPU identity"):
        phase_step2_analyze(tmp_path / "r9_na_gpu")

    # R9-5: Removing paired Heldout SHAs / `fair_natural_eos_before_next_question` OR contradictory Heldout summaries fails closed!
    _populate_r9()
    kc1_hk = f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001.json"
    del r9_store[kc1_hk]["fair_natural_eos_before_next_question"]
    with pytest.raises(RuntimeError, match="missing mandatory `fair_natural_eos_before_next_question`"):
        phase_step2_analyze(tmp_path / "r9_no_held_nateos")

    _populate_r9()
    del r9_store[kc1_hk]["questions_sha256"]
    with pytest.raises(RuntimeError, match="paired Heldout questions_sha256"):
        phase_step2_analyze(tmp_path / "r9_no_held_qsha")


def test_26_round10_astra_all_blockers_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Exhaustive regression verification for every Round-10 Astra finding (`43_prerun_l_gate_round10_astra_ultra.md`):
      - `R10-1`: Rejects `continued_into_new_question=True` with `hit_delimiter=None`, non-finite `threshold=NaN`,
        non-canonical GSM8K IDs, `gates.gsm8k_termination_1b` rate discrepancies, partial previously frozen OLMo-2
        evidence on Private HF, and contradictory fresh OLMo-2 execution before publication!
      - `R10-2`: Rejects omitted `continued_into_new_question`, string `"false"` for `final_natural_eos`, and
        `final_natural_eos=True` with `cap_exhausted=True` on any Step-2 / W_lambda / doselam GSM8K paired row!
      - `R10-3`: Shared exact-rational 5% boundary (`0.190` vs `0.200` == `5.00%`) agrees between solver, writer,
        and validator, AND forged `achieved_calibration_kl=0.198` against contradictory `search_trace` / `converged_within_tol=False` fails closed!
      - `R10-4`: Rejects all-zero GPU UUIDs (`GPU-00000000-0000-0000-0000-000000000000`), device-vs-assigned UUID
        contradictions, substituted GPU-B `training_gpu_provenance.json` sidecar over GPU-A `train_manifest.json`/`TRAIN_DONE.json`,
        and missing/empty/incomplete `host_provenance_history` BEFORE extension lock acquisition and during resume/synthesis!
      - `R10-5`: Deleting `tost_equivalent_90ci` on `T == R` (`TOST CI [0, 0]`) or storing `eligible_for_one_time_31004_extension=False`
        fails closed BEFORE acquiring `STEP2_EXTENSION_31004_LOCK.json`!
      - `R10-6`: Authenticated `MATH-Heldout-1600` manifest + question/answer files reject paired Heldout documents
        with disjoint 1,600 item IDs even when SHA-256 digests are copied!
      - `§5.1..§5.4`: Rejects contradictory `teacher_decoding_config` / `max_prompt_tokens`, unpinned/unknown dataset
        revisions, generic `**kwargs` HF clients, and numeric `is_dry_run_stub=1`!
    """
    import gzip
    import hashlib
    import io
    from types import SimpleNamespace
    import huggingface_hub
    from safetensors.torch import save_file

    import neo_modern.orchestrator as orch_r10
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.data_pipeline import _canonical_hash
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"m_{i}": [4, 1] for i in range(2000)}))
    from neo_modern.eval_harness import compute_model_dir_weights_sha256
    from neo_modern.step2_supervision_matrix import (
        FROZEN_TEACHER_DECODING_CONFIG,
        build_dual_stream_gpu_schedule,
        build_step2_extension_31004_specs,
        build_step2_specs,
        exact_kl_relative_error_and_within_tol,
        solve_kl_matched_lambda,
        verify_teacher_decoding_parity,
    )
    from neo_modern.tools.run_post_review_campaign import (
        STEP1_AUDIT_HF_DIR,
        STEP2_AUDIT_HF_DIR,
        is_eligible_for_one_time_31004_extension,
        phase_step2_analyze,
    )

    # --- 1. Addendum 3 v2.1 12-file lock check ---
    bound12_r10 = camp.verify_addendum3_preregistration_binding(
        Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
    )
    assert camp.EXPECTED_ADDENDUM3_VERSION == "addendum_3_v2.11_locked" and len(bound12_r10) == 12

    # --- 2. R10-1: `continued_into_new_question=True` with `hit_delimiter=None`, `threshold=NaN`, and gate discrepancy ---
    clean_olmo_rows = [
        {
            "id": f"gsm8k_{i}",
            "first_answer_correct": (1.0 if i < 500 else 0.0),
            "full_output_correct": (1.0 if i < 500 else 0.0),
            "final_natural_eos": (i < 1056),
            "continued_into_new_question": False,
            "hit_delimiter": None,
            "finish_reason": ("stop" if i < 1056 else "length"),
            "num_tokens": (16 if i < 1056 else 2048),
            "stop_reason": None,
            "final_token_id": (100257 if i < 1056 else 10),
            "has_interior_eos": False,
            "text_token_reconciled": True,
            "parsed_first_answer": ("42" if i < 500 else "0"),
            "parsed_full_answer": ("42" if i < 500 else "0"),
            "gold": "42",
            "cap_exhausted": (i >= 1056),
            "natural_eos_before_next_question": (i < 1056),
            "self_terminated_correct": (1.0 if i < 500 else 0.0),
        }
        for i in range(1319)
    ]
    clean_olmo_am = {
        "run_id": "orig_olmo2_0425_1b",
        "model_path": "allenai/OLMo-2-0425-1B",
        "peft_lora_dir": None,
        "bundle_dir_for_runtime": None,
        "protocol_hash": "proto_olmo_r10",
        "three_scores_summary": {
            "gsm8k_natural_eos_before_delim": 1056 / 1319.0,
            "gsm8k_first_answer_acc": 500 / 1319.0,
            "gsm8k_self_terminated_acc": 500 / 1319.0,
        },
        "gates": {
            "gsm8k_termination_1b": {
                "benchmark": "gsm8k",
                "protocol": "eos_only_no_external_stops",
                "eos_id_set": [100257],
                "n_items": 1319,
                "first_answer_accuracy": 500 / 1319.0,
                "full_output_accuracy": 500 / 1319.0,
                "self_terminated_accuracy": 500 / 1319.0,
                "natural_eos_before_next_question_rate": 1056 / 1319.0,
                "continued_into_new_question_rate": 0.0,
                "final_natural_eos_rate": 1056 / 1319.0,
                "cap_exhaustion_rate": (1319 - 1056) / 1319.0,
            }
        },
    }
    clean_olmo_pre = {
        "model": "allenai/OLMo-2-0425-1B",
        "gsm8k_natural_eos_before_delim": 1056 / 1319.0,
        "gsm8k_first_answer_acc": 500 / 1319.0,
        "gsm8k_self_terminated_acc": 500 / 1319.0,
        "threshold": 0.80,
        "olmo2_replication_enabled": True,
        "audit_protocol_hash": "proto_olmo_r10",
        "evaluated_utc": "2026-12-17T00:00:00Z",
    }
    clean_olmo_pre["precondition_sha256"] = _canonical_hash(clean_olmo_pre)
    assert camp.verify_olmo2_orig_precondition_strict(clean_olmo_pre, clean_olmo_am, clean_olmo_rows) is True

    # R10-1 counterexample: incorrect-answer row 1055 gets `continued_into_new_question=True` while `hit_delimiter=None`!
    delim_contra_rows = [dict(r) for r in clean_olmo_rows]
    delim_contra_rows[1055].update({"continued_into_new_question": True, "hit_delimiter": None, "natural_eos_before_next_question": False})
    delim_contra_pre = {**{k: v for k, v in clean_olmo_pre.items() if k != "precondition_sha256"}, "gsm8k_natural_eos_before_delim": 1055 / 1319.0, "olmo2_replication_enabled": False}
    delim_contra_pre["precondition_sha256"] = _canonical_hash(delim_contra_pre)
    delim_contra_am = json.loads(json.dumps(clean_olmo_am))
    delim_contra_am["three_scores_summary"]["gsm8k_natural_eos_before_delim"] = 1055 / 1319.0
    with pytest.raises(RuntimeError, match="contradictory continued_into_new_question.*vs hit_delimiter"):
        camp.verify_olmo2_orig_precondition_strict(delim_contra_pre, delim_contra_am, delim_contra_rows)

    # R10-1: Non-finite `threshold=float('nan')` MUST fail closed!
    nan_thresh_pre = {**{k: v for k, v in clean_olmo_pre.items() if k != "precondition_sha256"}, "threshold": float("nan")}
    nan_thresh_pre["precondition_sha256"] = _canonical_hash(nan_thresh_pre)
    with pytest.raises(RuntimeError, match="non-finite or invalid threshold"):
        camp.verify_olmo2_orig_precondition_strict(nan_thresh_pre, clean_olmo_am, clean_olmo_rows)

    # --- 3. R10-3: Exact 5% (`0.190` vs `0.200`) producer-consumer parity & forged solver trace rejection ---
    _, rel_f_exact, ok_5pct_exact = exact_kl_relative_error_and_within_tol(0.190, 0.200)
    assert rel_f_exact == 0.05 and ok_5pct_exact is True
    sol_exact = solve_kl_matched_lambda(lambda lam: 0.190 * lam, target_kl=0.200, rel_tol=0.05, upper_bound=1.0)
    assert sol_exact["converged_within_tol"] is True and sol_exact["converged_within_5pct"] is True

    # --- 4. §5.1 & §5.3: Source `teacher_decoding_config` / `max_prompt_tokens` parity & generic `**kwargs` rejection ---
    with pytest.raises(ValueError, match="teacher_decoding_config.*temperature"):
        verify_teacher_decoding_parity({"teacher_decoding_config": {**FROZEN_TEACHER_DECODING_CONFIG, "temperature": 0.9}}, FROZEN_TEACHER_DECODING_CONFIG)
    with pytest.raises(ValueError, match="decoding_config.*max_prompt_tokens"):
        verify_teacher_decoding_parity({"decoding_config": {**FROZEN_TEACHER_DECODING_CONFIG, "max_prompt_tokens": 256}}, FROZEN_TEACHER_DECODING_CONFIG)

    # --- 5. R10-5: Deleting `tost_equivalent_90ci` on `T == R` (`TOST CI [0,0]`) OR `eligible=False` MUST fail before CAS lock! ---
    t_eq_r_out3 = {
        "outcome": "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping",
        "seed_ids": [31001, 31002, 31003],
        "Kchat_minus_Kbare_selfterm_gsm8k": {"diff": 0.65, "per_seed_diffs": [0.64, 0.65, 0.66], "holm_p_value": 0.001},
        "T_minus_R_math1600": {
            "diff": 0.0,
            "per_seed_diffs": [0.0, 0.0, 0.0],
            "ci_low": 0.0,
            "holm_p_value": 1.0,
            "tost_margin": 0.02,
            "tost_90ci_low": 0.0,
            "tost_90ci_high": 0.0,
        },
    }
    assert is_eligible_for_one_time_31004_extension(t_eq_r_out3) is False

    ext10_store: Dict[str, Any] = {
        f"{STEP2_AUDIT_HF_DIR}/final_post_review_statistical_synthesis.json": {
            "outcome_tree": t_eq_r_out3,
            "eligible_for_one_time_31004_extension": False,
            "outcome_tree_4seed_extension_31004": None,
        }
    }

    class _Ext10Api:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha="rev_ext10", private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return list(ext10_store.keys())

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            for op in operations:
                ext10_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    def _ext10_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        cdir = Path(cache_dir or (tmp_path / "ext10_c"))
        cdir.mkdir(parents=True, exist_ok=True)
        p = cdir / filename.replace("/", "__")
        p.write_text(json.dumps(ext10_store[filename]), encoding="utf-8")
        return str(p)

    monkeypatch.setattr(camp, "_startup_preflight_banner", lambda *a, **k: {})
    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_Ext10Api(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _ext10_dl)
    with pytest.raises(RuntimeError, match="Refusing s31004 extension"):
        camp.phase_step2_extension_31004(tmp_path / "r10_inelig_no_lock")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in ext10_store

    # §5.3: Generic `**kwargs` download wrapper MUST be rejected!
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *args, **kwargs: "varkw_ignored_revision")
    with pytest.raises(RuntimeError, match="lacks explicit mandatory `revision`"):
        camp.phase_step2_extension_31004(tmp_path / "r10_varkw_dl_rejected")

    # R10-4: Completed GPU-A `train_manifest.json` + `TRAIN_DONE.json` with substituted GPU-B `training_gpu_provenance.json` MUST fail closed!
    b_sub = tmp_path / "r10_sub_sidecar" / "p2_qwen3_1p7b_armR_source_sft_r8_lr2e-05_s31004"
    b_sub.mkdir(parents=True)
    gpu_a = {"name": "PRO6000_A", "uuid": "GPU-AAAA1111"}
    gpu_b = {"name": "PRO6000_B", "uuid": "GPU-BBBB2222"}
    for fn_a, body_a in (
        ("train_manifest.json", {"run_id": b_sub.name, "assigned_physical_gpu": gpu_a, "gpu_devices": [{"index": 0, **gpu_a}], "host_provenance_history": [{"segment_start_step": 0, "assigned_physical_gpu": gpu_a, "gpu_devices": [{"index": 0, **gpu_a}]}]}),
        ("TRAIN_DONE.json", {"run_id": b_sub.name, "provenance": {"assigned_physical_gpu": gpu_a, "gpu_devices": [{"index": 0, **gpu_a}], "host_provenance_history": [{"segment_start_step": 0, "assigned_physical_gpu": gpu_a, "gpu_devices": [{"index": 0, **gpu_a}]}]}}),
        ("training_gpu_provenance.json", {"run_id": b_sub.name, "assigned_physical_gpu": gpu_b, "gpus": [{"index": 0, **gpu_b}], "host_provenance_history": [{"segment_start_step": 0, "assigned_physical_gpu": gpu_b, "gpu_devices": [{"index": 0, **gpu_b}]}]}),
    ):
        (b_sub / fn_a).write_text(json.dumps(body_a), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Internal GPU provenance contradiction across bundle files"):
        camp._verify_full_local_bundle_gpu_agreement(b_sub, b_sub.name, expected_gpu_pair=("PRO6000_B", "GPU-BBBB2222"))

    # --- 6. Full 26-Run `phase_step2_analyze` Replay for `R10-2`, `R10-3`, `R10-4`, & `R10-6` ---
    monkeypatch.setattr(
        orch_r10,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_r10.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    r10_store: Dict[str, Any] = {}
    r10_bytes: Dict[str, bytes] = {}
    r10_rev = {"sha": "rev_r10_0001"}
    all_specs10 = build_step2_specs(include_olmo2=True)
    sched10 = build_dual_stream_gpu_schedule(all_specs10, num_cards=3)
    he_ids = [f"HumanEval/{i}" for i in range(164)]
    _c6_cnts10 = orch_r10.CANONICAL_BENCHMARK_ITEM_COUNTS
    buf10 = io.BytesIO()
    with gzip.GzipFile(fileobj=buf10, mode="wb") as gzf:
        for _bn10 in orch_r10.CORE6_BENCHMARK_NAMES:
            for _i10 in range(_c6_cnts10[_bn10]):
                _id10 = f"HumanEval/{_i10}" if _bn10 == "humaneval_plus" else f"{_bn10}_{_i10}"
                gzf.write((json.dumps({"benchmark": _bn10, "id": _id10, "correct": 1.0, "exec_status": "passed"}) + "\n").encode("utf-8"))
    ok_gz10 = buf10.getvalue()
    ok_benches10 = {_bn10: {"accuracy": 1.0, "n_items": _c6_cnts10[_bn10]} for _bn10 in orch_r10.CORE6_BENCHMARK_NAMES}
    math_ids10 = [f"m1600_{i:04d}" for i in range(1600)]
    gsm_ids10 = [f"gsm8k_{i}" for i in range(1319)]

    def _populate_r10_boundary() -> None:
        r10_store.clear()
        r10_bytes.clear()
        r10_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        r10_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            }
        }
        r10_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
                    }
                }
            },
        }
        # Exact `1,187 / 3,957 = 29.99747%` boundary from Astra R10-2 (`396 + 396 + 395 = 1,187` over `100 + 100 + 100 = 300`)!
        for sp in all_specs10:
            if "_armKbare_" in sp.run_id:
                gh = 100
            elif "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                gh = 496 if sp.seed in (31001, 31002) else 495
            else:
                gh = 900
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r10_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id, "macro_avg": 1.0, "paired_file": pf_n, "benchmarks": ok_benches10
            }
            r10_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok_gz10
            r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "ids": math_ids10,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-A1B2-{sp.seed}"}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-A1B2-{sp.seed}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": max(gh, 500) / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": gh / 1319.0,
                    "mmlu_raw_r0_acc": 1000 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1150 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": 700 / 1600.0,
                            "self_terminated_accuracy": 700 / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        },
                    },
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 88 / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 96 / 164.0},
                        }
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids10[i],
                    "first_answer_correct": (1.0 if i < max(gh, 500) else 0.0),
                    "final_natural_eos": (i < gh),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= gh),
                    "natural_eos_before_next_question": (i < gh),
                    "self_terminated_correct": (1.0 if i < gh else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1150 else 0.0)} for i in range(2000)]
                }
                r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 88 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 96 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched10.items():
            r10_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": bound12_r10,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        for sd in (31001, 31002):
            w_rid = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
            kc_rid = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
            w_h = 950
            r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w_rid}.json"] = {
                "run_id": w_rid,
                "weights_sha256": "f" * 64,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sd}", "uuid": f"GPU-A1B2-{sd}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": w_h / 1319.0,
                    "gsm8k_self_terminated_acc": w_h / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": 700 / 1600.0,
                            "self_terminated_accuracy": 700 / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        },
                    },
                    "five_bucket_position_kl_1c": {"scalar_kl_full_vocab": 0.15 * 0.90},
                },
            }
            r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{w_rid}.json"] = {
                "run_id": w_rid,
                "ids": math_ids10,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{w_rid}.json"] = [
                {
                    "id": gsm_ids10[i],
                    "first_answer_correct": (1.0 if i < w_h else 0.0),
                    "final_natural_eos": (i < 1200),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= 1200),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < w_h and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            r10_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"] = {
                "run_id": w_rid,
                "seed": sd,
                "kl_match_status": "matched",
                "probe_sha256": camp.CANONICAL_QWEN3_PROBE_SHA256,
                "source_kbare_run_id": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}",
                "source_kchat_run_id": kc_rid,
                "calibration_probe_ids": list(camp.CANONICAL_QWEN3_CALIBRATION_PROBE_IDS),
                "verification_probe_ids": list(camp.CANONICAL_QWEN3_VERIFICATION_PROBE_IDS),
                "kbare_calibration_kl": 0.200,
                "kbare_verification_kl": 0.200,
                "solver_result": {
                    "target_kl": 0.200,
                    "rel_tol": 0.05,
                    "converged_within_tol": True,
                    "converged_within_5pct": True,
                    "lambda_star": 0.90,
                    "achieved_calibration_kl": 0.190,
                    "relative_error": 0.05,
                    "iterations": 2,
                    "search_trace": [[0.0, 0.0], [0.90, 0.190]],
                },
                "lambda_star": 0.90,
                "kchat_lambda_verification_kl": 0.190,
                "verification_relative_error": 0.05,
                "verification_within_5pct": True,
                "w_lambda_gsm8k_natural_eos": 1200 / 1319.0,
                "w_lambda_gsm8k_self_terminated_acc": w_h / 1319.0,
                "kbare_gsm8k_self_terminated_acc": 100 / 1319.0,
                "self_terminated_advantage_over_kbare": (w_h - 100) / 1319.0,
                "exported_weights_sha256": "f" * 64,
                "dose_response_curve": (
                    [
                        {
                            "lambda": x,
                            "run_id": rid_d,
                            "scalar_kl": 0.15 * x,
                            "gsm8k_natural_eos_before_delim": (
                                1200 / 1319.0 if rid_d == w_rid else (496 / 1319.0 if rid_d == kc_rid else 1187 / 1319.0)
                            ),
                            "gsm8k_self_terminated_acc": (
                                (w_h / 1319.0) if rid_d == w_rid else ((496 / 1319.0) if rid_d == kc_rid else 950 / 1319.0)
                            ),
                            "heldout1600_fair_first_acc": 700 / 1600.0,
                        }
                        for x, rid_d in (
                            (0.0, "p2_qwen3_1p7b_armKchat_doselam0p0_s31001"),
                            (0.25, "p2_qwen3_1p7b_armKchat_doselam0p25_s31001"),
                            (0.50, "p2_qwen3_1p7b_armKchat_doselam0p5_s31001"),
                            (0.75, "p2_qwen3_1p7b_armKchat_doselam0p75_s31001"),
                            (0.90, w_rid),
                            (1.0, kc_rid),
                            (1.25, "p2_qwen3_1p7b_armKchat_doselam1p25_s31001"),
                        )
                    ]
                    if sd == 31001
                    else []
                ),
            }
        _inject_r9_mandatory_store_fields(
            r10_store,
            math_ids=math_ids10,
            gsm_ids=gsm_ids10,
            hq_sha="1" * 64,
            ha_sha="2" * 64,
            s31001_gpu_name="PRO6000_31001",
            s31001_gpu_uuid="GPU-A1B2-31001",
            bytes_dict=r10_bytes,
        )

    class _R10Api:
        def __init__(self) -> None:
            self._neo_inspected_repo_info = SimpleNamespace(sha=r10_rev["sha"], private=True)

        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return self._neo_inspected_repo_info

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            assert revision == r10_rev["sha"]
            return list(set(r10_store.keys()) | set(r10_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            assert parent_commit == r10_rev["sha"]
            for op in operations:
                r10_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    def _r10_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        out_f = cdir / filename.replace("/", "__")
        if filename in r10_bytes:
            out_f.write_bytes(r10_bytes[filename])
            return str(out_f)
        out_f.write_text(json.dumps(r10_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R10Api(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r10_dl)

    # Valid boundary control (`1,187 / 3,957 = 29.99747%`) -> `Outcome_Undecided...`!
    _populate_r10_boundary()
    syn10_ctrl = phase_step2_analyze(tmp_path / "r10_boundary_ctrl")
    assert syn10_ctrl["outcome_tree"]["outcome"] == "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping"

    # R10-2A: Omitting `continued_into_new_question` on `gsm8k_495` (`K_chat s31003`) to flip `1,187 -> 1,188` MUST fail closed!
    _populate_r10_boundary()
    kc3_rid = "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31003"
    kc3_rows = r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kc3_rid}.json"]
    kc3_rows[495].update({"natural_eos_before_next_question": True, "self_terminated_correct": 1.0})
    del kc3_rows[495]["continued_into_new_question"]
    r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3_rid}.json"]["three_scores_summary"]["gsm8k_self_terminated_acc"] = 496 / 1319.0
    r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3_rid}.json"]["three_scores_summary"]["gsm8k_natural_eos_before_delim"] = 496 / 1319.0
    with pytest.raises(RuntimeError, match="missing mandatory termination(?:/answer)? field 'continued_into_new_question'"):
        phase_step2_analyze(tmp_path / "r10_2a_omitted_cont")
    assert not (tmp_path / "r10_2a_omitted_cont" / "ALL_H200_DONE.json").exists()

    # R10-2B: String `"false"` for `final_natural_eos` on `gsm8k_495` (`bool("false") == True` bug!) MUST fail closed!
    _populate_r10_boundary()
    r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kc3_rid}.json"][495].update(
        {
            "final_natural_eos": "false",
            "continued_into_new_question": False,
            "natural_eos_before_next_question": True,
            "self_terminated_correct": 1.0,
        }
    )
    r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3_rid}.json"]["three_scores_summary"]["gsm8k_self_terminated_acc"] = 496 / 1319.0
    r10_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3_rid}.json"]["three_scores_summary"]["gsm8k_natural_eos_before_delim"] = 496 / 1319.0
    with pytest.raises(RuntimeError, match="strictly typed boolean termination fields required"):
        phase_step2_analyze(tmp_path / "r10_2b_string_false")

    # R10-3B: Forged `achieved_calibration_kl=0.198` (`rel=0.01`) against genuine trace ending at `(1.25, 0.160)` and `converged_within_tol=False` fails closed!
    _populate_r10_boundary()
    r10_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]["solver_result"] = {
        "target_kl": 0.200,
        "rel_tol": 0.005,
        "converged_within_tol": False,
        "lambda_star": 1.25,
        "achieved_calibration_kl": 0.198,
        "relative_error": 0.01,
        "iterations": 3,
        "search_trace": [[0.0, 0.0], [1.0, 0.130], [1.25, 0.160]],
    }
    r10_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]["lambda_star"] = 1.25
    with pytest.raises(RuntimeError, match="does NOT (?:appear|exactly match ANY measurement) in solver_result|converged_within_tol|missing mandatory field"):
        phase_step2_analyze(tmp_path / "r10_3b_forged_trace")

    # R10-4A: All-zero GPU UUID (`GPU-00000000-0000-0000-0000-000000000000`) MUST fail closed!
    _populate_r10_boundary()
    zero_gpu = {"name": "PRO6000_31001", "uuid": "GPU-00000000-0000-0000-0000-000000000000"}
    for _k_z, _v_z in list(r10_store.items()):
        if isinstance(_v_z, dict) and "s31001" in _k_z and "hardware_and_stack" in _v_z:
            _v_z["hardware_and_stack"] = {"assigned_physical_gpu": zero_gpu, "gpus": [{"index": 0, **zero_gpu}]}
            if "training_hardware_and_stack" in _v_z:
                _v_z["training_hardware_and_stack"] = {
                    "assigned_physical_gpu": zero_gpu,
                    "gpus": [{"index": 0, **zero_gpu}],
                    "host_provenance_history": [{"segment_start_step": 0, "assigned_physical_gpu": zero_gpu, "gpu_devices": [{"index": 0, **zero_gpu}]}],
                }
    with pytest.raises(RuntimeError, match="all-zero physical GPU identity"):
        phase_step2_analyze(tmp_path / "r10_4a_zero_uuid")

    # R10-4B: Contradictory device UUID vs `assigned_physical_gpu` on Qwen R s31001 MUST fail closed!
    _populate_r10_boundary()
    r1_k10 = f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armR_source_sft_r8_lr2e-05_s31001.json"
    r10_store[r1_k10]["training_hardware_and_stack"]["gpus"] = [{"index": 0, "name": "PRO6000_31001", "uuid": "GPU-DEAD-BEEF"}]
    with pytest.raises(RuntimeError, match="contradicts assigned_physical_gpu"):
        phase_step2_analyze(tmp_path / "r10_4b_dev_vs_assigned")

    # R10-6: Paired Heldout documents using a disjoint set of 1,600 IDs (`fake_held_0000..1599`) despite copied SHAs MUST fail closed!
    _populate_r10_boundary()
    disjoint_ids = [f"fake_held_{i:04d}" for i in range(1600)]
    for _kh, _vh in list(r10_store.items()):
        if "/audit_heldout1600_paired_" in _kh and isinstance(_vh, dict):
            _vh["ids"] = disjoint_ids
    with pytest.raises(ValueError, match="item ID set mismatch against canonical reference"):
        phase_step2_analyze(tmp_path / "r10_6_disjoint_heldout_ids")
    assert not (tmp_path / "r10_6_disjoint_heldout_ids" / "ALL_H200_DONE.json").exists()

    # R10-1 (Partial frozen OLMo-2 evidence) & §5.2 (`unknown` dataset revision) & §5.4 (numeric `is_dry_run_stub=1`)!
    import sys
    import types
    import transformers

    w_p10 = tmp_path / "r10_prep_checks"
    dc_p10 = w_p10 / "data_cache"
    dc_p10.mkdir(parents=True)
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 2)
    num_stub_rows = [
        {"id": "gsm8k_train_0", "domain": "math", "prompt": "Q0", "response": "Clean looking response text.", "is_dry_run_stub": 1},
        {"id": "openhermes_2_5_1", "domain": "general", "prompt": "Q1", "response": "Genuine clean response."},
    ]
    clean_rows_2 = [
        {"id": "gsm8k_train_0", "domain": "math", "prompt": "Q0", "response": "Clean math response."},
        {"id": "openhermes_2_5_1", "domain": "general", "prompt": "Q1", "response": "Genuine clean response."},
    ]

    def _write_prep_inputs(q_rows_in: List[Dict[str, Any]]) -> None:
        for fn_s, dtag_s, ptag_s, gmod_s, tfam_s, r_s in (
            ("qwen3_8b_10k.jsonl", "qwen3_8b_10k", None, "Qwen/Qwen3-8B", "qwen3", q_rows_in),
            ("olmo2_7b_10k.jsonl", "olmo2_7b_10k", None, "allenai/OLMo-2-1124-7B-Instruct", "olmo2", clean_rows_2),
            ("qwen3_probe.jsonl", "qwen3_8b_10k", "qwen3_probe", "Qwen/Qwen3-8B", "qwen3", [{"id": "p0", "prompt": "P", "response": "R"}]),
            ("olmo2_probe.jsonl", "olmo2_7b_10k", "olmo2_probe", "allenai/OLMo-2-1124-7B-Instruct", "olmo2", [{"id": "op0", "prompt": "P", "response": "R"}]),
        ):
            (dc_p10 / fn_s).write_text("\n".join(json.dumps(x) for x in r_s) + "\n", encoding="utf-8")
            m_s: Dict[str, Any] = {
                "dataset_tag": dtag_s,
                "generator_model": gmod_s,
                "tokenizer_family": tfam_s,
                "num_examples": len(r_s),
                "total_records": len(r_s),
                "prompt_ids_sha256": _canonical_hash([x["id"] for x in r_s]),
                "responses_sha256": _canonical_hash([x["response"] for x in r_s]),
                "dataset_sha256": _canonical_hash(r_s),
                "teacher_decoding_config": dict(FROZEN_TEACHER_DECODING_CONFIG),
            }
            if ptag_s:
                m_s["probe_tag"] = ptag_s
            (dc_p10 / f"{fn_s}.meta.json").write_text(json.dumps(m_s), encoding="utf-8")

    _ds_mod10 = types.ModuleType("datasets")
    _ds_mod10.load_dataset = lambda *a, **k: []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", _ds_mod10)

    class _SimplePrepTok:
        eos_token_id = 100257
        chat_template = "dummy"

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [ord(c) % 97 + 10 for c in str(text)[:64]] or [11]

        def apply_chat_template(self, msgs: Any, tokenize: bool = False, add_generation_prompt: bool = True, **kw: Any) -> Any:
            return {"input_ids": [11, 22, 100257]} if tokenize else "prompt"

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _SimplePrepTok())
    monkeypatch.setattr(
        camp,
        "_get_private_hf_api",
        lambda: (SimpleNamespace(repo_info=lambda *a, **k: SimpleNamespace(sha="rev_p10", private=True), list_repo_files=lambda *a, **k: []), "tok"),
    )

    # §5.4: Numeric `is_dry_run_stub=1` without literal `"Stub dry-run"` text MUST fail closed!
    _write_prep_inputs(num_stub_rows)
    with pytest.raises(RuntimeError, match="Placeholder dry-run stub detected"):
        camp.phase_prepare_step2_assets(w_p10, dry_run_no_gpu=True)

    # §5.2: `"unknown"` / unpinned `dataset_info` SHA MUST fail closed before streaming!
    _write_prep_inputs(clean_rows_2)
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda self, hf_id: SimpleNamespace(sha="unknown"))
    with pytest.raises(RuntimeError, match="Failed to resolve pinned hexadecimal commit revision"):
        camp.phase_prepare_step2_assets(w_p10, dry_run_no_gpu=True)
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 10000)











def test_27_round11_astra_all_blockers_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Exhaustive regression verification for every `Astra-6.3 @ ultra` Round-11 (`44_*`) finding (`R11-1..R11-7` + `§5`):
      - `R11-1`: Actual `score_termination_intervention_records` with `stop_reason=100257` passes under registered
        `{100257}` (`1,056/1,319`, enabled) and FAILS CLOSED under wrong `{101}` (`1,055/1,319`, disabled), AND
        rejects `final_natural_eos=True` when `stop_reason=101` is outside `{100257}`!
      - `R11-2`: Shared `_publish_or_reuse_olmo2_orig_evidence_cas` publishes ALL OLMo-2 Orig files in ONE single
        atomic `parent_commit`-protected commit, leaves zero partial files on commit failure, and resolves interleaved
        two-launcher concurrency by adopting and validating the winning frozen 3-file evidence without overwrite!
      - `R11-3`: Full 26-run synthesis at the `1,187/3,957 = 29.99747%` boundary (`T = R`) rejects BOTH `stop_reason=101`
        classified as native EOS on `gsm8k_495` (`K_chat s31003`) AND `parsed_first_answer="2", gold="3"` classified as correct!
      - `R11-4`: Full 26-run synthesis with trace ending at `(1.25, 0.1899999999)` rejects `0.1900000000` trace-mismatch,
        rejects deleted `iterations`/`rel_tol`/`converged_within_5pct`, rejects `rel_tol=0.05 != 0.005`, AND verifies
        `solve_kl_matched_lambda` terminates immediately upon upper-bound convergence at `lambda=1.25`!
      - `R11-5`: Rejects logical `gpu_devices[0] = B, gpu_devices[1] = A` against `assigned_physical_gpu = A`, rejects
        missing `segment_start_step: 0` on `history[0]`, rejects missing top-level `assigned_physical_gpu`, and rejects
        `s31004` extension preflight when any of the 15 core-arm records or active GPU is absent BEFORE CAS!
      - `R11-6`: Rejects forged stored aggregate `1,188/3,957` against `[396, 396, 395]/1319` per-seed diffs/paired records
        BEFORE CAS lock, rejects missing `tost_margin`, and rejects `90% CI [0, 0.02]` contradicting `95% CI [0, 0]`!
      - `R11-7` & `§5`: Rejects rehashed live cache with `teacher_num_tokens=2080 > 2048`, rejects absent/empty source
        `decoding_config` without pinned canonical SHA, and rejects `def create_commit(**parent_commit)` (`VAR_KEYWORD`)!
    """
    import gzip
    import hashlib
    import io
    import sys
    import types
    from types import SimpleNamespace
    import huggingface_hub
    import transformers

    import neo_modern.orchestrator as orch_r11
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.contract_audit_eval import score_termination_intervention_records
    from neo_modern.data_pipeline import _canonical_hash
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"m_{i}": [4, 1] for i in range(2000)}))
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    from neo_modern.step2_supervision_matrix import (
        FROZEN_TEACHER_DECODING_CONFIG,
        build_dual_stream_gpu_schedule,
        build_step2_specs,
        evaluate_step2_outcome_tree,
        solve_kl_matched_lambda,
        verify_teacher_decoding_parity,
    )
    from neo_modern.tools.run_post_review_campaign import (
        STEP1_AUDIT_HF_DIR,
        STEP2_AUDIT_HF_DIR,
        is_eligible_for_one_time_31004_extension,
        phase_step2_analyze,
    )

    repo_root = Path(__file__).resolve().parents[1]
    bound12_r11 = camp.verify_addendum3_preregistration_binding(repo_root / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    assert camp.EXPECTED_ADDENDUM3_VERSION == "addendum_3_v2.11_locked" and len(bound12_r11) == 12

    # --- 1. R11-1: Actual `score_termination_intervention_records` with `stop_reason=100257` under `{100257}` vs `{101}` ---
    gsm_items_1319 = [{"id": f"gsm8k_{i}", "question": f"Q{i}?", "answer": "42"} for i in range(1319)]
    raw_gens_olmo = []
    for i in range(1319):
        ans_txt = "#### 42" if i < 500 else "#### 0"
        if i < 1055:
            raw_gens_olmo.append({"text": ans_txt, "token_ids": [10, 100257], "finish_reason": "stop", "stop_reason": None, "text_token_reconciled": True})
        elif i == 1055:
            raw_gens_olmo.append({"text": ans_txt, "token_ids": [10, 100257], "finish_reason": "stop", "stop_reason": 100257, "text_token_reconciled": True})
        else:
            raw_gens_olmo.append({"text": ans_txt, "token_ids": [10] * 2048, "finish_reason": "length", "stop_reason": None, "text_token_reconciled": True})

    def _build_olmo_ev_from_eos(eos_s: set[int]) -> tuple[dict, dict, list]:
        g_sum, g_rows = score_termination_intervention_records("gsm8k", gsm_items_1319, raw_gens_olmo, eos_id_set=eos_s)
        am_o = {
            "run_id": "orig_olmo2_0425_1b",
            "model_path": "allenai/OLMo-2-0425-1B",
            "peft_lora_dir": None,
            "bundle_dir_for_runtime": None,
            "protocol_hash": "proto_r11_olmo",
            "three_scores_summary": {
                "gsm8k_natural_eos_before_delim": g_sum["natural_eos_before_next_question_rate"],
                "gsm8k_first_answer_acc": g_sum["first_answer_accuracy"],
                "gsm8k_self_terminated_acc": g_sum["self_terminated_accuracy"],
            },
            "gates": {"gsm8k_termination_1b": g_sum},
        }
        nat_hits = sum(1 for r in g_rows if r["natural_eos_before_next_question"])
        pre_o = {
            "model": "allenai/OLMo-2-0425-1B",
            "gsm8k_natural_eos_before_delim": g_sum["natural_eos_before_next_question_rate"],
            "gsm8k_first_answer_acc": g_sum["first_answer_accuracy"],
            "gsm8k_self_terminated_acc": g_sum["self_terminated_accuracy"],
            "threshold": 0.80,
            "olmo2_replication_enabled": (nat_hits * 5 >= 1319 * 4),
            "audit_protocol_hash": "proto_r11_olmo",
            "evaluated_utc": "2026-12-17T00:00:00Z",
        }
        pre_o["precondition_sha256"] = _canonical_hash(pre_o)
        return pre_o, am_o, g_rows

    pre_ok, am_ok, rows_ok = _build_olmo_ev_from_eos({100257})
    assert camp.verify_olmo2_orig_precondition_strict(pre_ok, am_ok, rows_ok) is True

    with pytest.raises(ValueError, match="non-EOS final_token_id=100257 not in \\[101\\]"):
        _build_olmo_ev_from_eos({101})
    am_bad_eos = json.loads(json.dumps(am_ok))
    am_bad_eos["gates"]["gsm8k_termination_1b"]["eos_id_set"] = [101]
    with pytest.raises(RuntimeError, match="declared `eos_id_set`=\\[101\\] != registered \\[100257\\]"):
        camp.verify_olmo2_orig_precondition_strict(pre_ok, am_bad_eos, rows_ok)

    rows_bad_sr = [dict(r) for r in rows_ok]
    rows_bad_sr[1055] = {**rows_bad_sr[1055], "stop_reason": 101, "final_token_id": 101, "final_natural_eos": True}
    with pytest.raises(RuntimeError, match="final_natural_eos=True contradicts underlying.*stop_reason=101"):
        camp.verify_olmo2_orig_precondition_strict(pre_ok, am_ok, rows_bad_sr)

    # --- 2. R11-2: Single-commit atomic CAS publication, failure atomicity, AND interleaved 2-launcher race ---
    olmo_cas_state: Dict[str, Any] = {}
    olmo_rev = {"sha": "rev_olmo_000"}
    commit_log: List[List[str]] = []
    inject_fail = {"on": False}

    class _OlmoCasApi:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha=olmo_rev["sha"], private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            assert revision == olmo_rev["sha"]
            return list(olmo_cas_state.keys())

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            if inject_fail["on"]:
                raise RuntimeError("injected_network_failure_mid_commit")
            if parent_commit != olmo_rev["sha"]:
                raise RuntimeError(f"412 CAS conflict: {parent_commit} != {olmo_rev['sha']}")
            paths_c = [op.path_in_repo for op in operations]
            commit_log.append(paths_c)
            for op in operations:
                raw_op_txt = (
                    op.path_or_fileobj.decode("utf-8")
                    if isinstance(op.path_or_fileobj, (bytes, bytearray))
                    else Path(op.path_or_fileobj).read_text(encoding="utf-8")
                )
                olmo_cas_state[op.path_in_repo] = json.loads(raw_op_txt)
            olmo_rev["sha"] = f"rev_olmo_{len(commit_log):03d}"

    def _olmo_cas_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        assert revision == olmo_rev["sha"] and force_download is True and cache_dir is not None
        p = Path(cache_dir) / filename.replace("/", "__")
        p.write_text(json.dumps(olmo_cas_state[filename]), encoding="utf-8")
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _olmo_cas_dl)

    def _fake_audit_ok(*a: Any, **kw: Any) -> Dict[str, Any]:
        od = Path(kw["out_dir"])
        od.mkdir(parents=True, exist_ok=True)
        (od / "audit_metrics_orig_olmo2_0425_1b.json").write_text(json.dumps(am_ok), encoding="utf-8")
        (od / "audit_gsm8k_paired_orig_olmo2_0425_1b.json").write_text(json.dumps(rows_ok), encoding="utf-8")
        return am_ok

    monkeypatch.setattr(camp, "_run_three_score_audit_in_subprocess", _fake_audit_ok)
    api_o = _OlmoCasApi()

    # Failure during commit leaves ZERO partial files on HF, and retry publishes all 4 files in ONE atomic commit!
    inject_fail["on"] = True
    with pytest.raises(RuntimeError, match="injected_network_failure_mid_commit"):
        camp._publish_or_reuse_olmo2_orig_evidence_cas(
            api=api_o, tok="tok", work_dir=tmp_path / "olmo_f1", eval_out_dir=tmp_path / "olmo_f1" / "out", hold_solo_lock=False
        )
    assert len(olmo_cas_state) == 0

    inject_fail["on"] = False
    pub_doc, was_reused = camp._publish_or_reuse_olmo2_orig_evidence_cas(
        api=api_o, tok="tok", work_dir=tmp_path / "olmo_f2", eval_out_dir=tmp_path / "olmo_f2" / "out", hold_solo_lock=False
    )
    assert was_reused is False and pub_doc["olmo2_replication_enabled"] is True
    assert len(commit_log) == 1 and len(commit_log[0]) == 4

    # Interleaved race: Launcher A sees empty `rev_olmo_000`; Launcher B commits `1,056/1,319` (`enabled=True`) before A commits `1,055/1,319` (`enabled=False`)!
    olmo_cas_state.clear()
    commit_log.clear()
    olmo_rev["sha"] = "rev_olmo_000"
    raw_gens_1055 = list(raw_gens_olmo)
    raw_gens_1055[1055] = {"text": "#### 0", "token_ids": [10] * 2048, "finish_reason": "length", "stop_reason": None, "text_token_reconciled": True}
    g_sum_1055, g_rows_1055 = score_termination_intervention_records("gsm8k", gsm_items_1319, raw_gens_1055, eos_id_set={100257})
    am_1055 = {
        "run_id": "orig_olmo2_0425_1b",
        "model_path": "allenai/OLMo-2-0425-1B",
        "peft_lora_dir": None,
        "bundle_dir_for_runtime": None,
        "protocol_hash": "proto_r11_olmo",
        "three_scores_summary": {
            "gsm8k_natural_eos_before_delim": g_sum_1055["natural_eos_before_next_question_rate"],
            "gsm8k_first_answer_acc": g_sum_1055["first_answer_accuracy"],
            "gsm8k_self_terminated_acc": g_sum_1055["self_terminated_accuracy"],
        },
        "gates": {"gsm8k_termination_1b": g_sum_1055},
    }

    def _interleaved_launcher_a_audit(*a: Any, **kw: Any) -> Dict[str, Any]:
        # While Launcher A is auditing, Launcher B commits `1,056/1,319` (`enabled=True`) against `rev_olmo_000`!
        monkeypatch.setattr(camp, "_run_three_score_audit_in_subprocess", _fake_audit_ok)
        b_doc, b_reused = camp._publish_or_reuse_olmo2_orig_evidence_cas(
            api=api_o, tok="tok", work_dir=tmp_path / "olmo_B", eval_out_dir=tmp_path / "olmo_B" / "out", hold_solo_lock=False
        )
        assert b_reused is False and b_doc["olmo2_replication_enabled"] is True
        od_a = Path(kw["out_dir"])
        od_a.mkdir(parents=True, exist_ok=True)
        (od_a / "audit_metrics_orig_olmo2_0425_1b.json").write_text(json.dumps(am_1055), encoding="utf-8")
        (od_a / "audit_gsm8k_paired_orig_olmo2_0425_1b.json").write_text(json.dumps(g_rows_1055), encoding="utf-8")
        return am_1055

    monkeypatch.setattr(camp, "_run_three_score_audit_in_subprocess", _interleaved_launcher_a_audit)
    a_doc, a_reused = camp._publish_or_reuse_olmo2_orig_evidence_cas(
        api=api_o, tok="tok", work_dir=tmp_path / "olmo_A", eval_out_dir=tmp_path / "olmo_A" / "out", hold_solo_lock=False
    )
    assert a_reused is True and a_doc["olmo2_replication_enabled"] is True
    assert len(commit_log) == 1
    assert olmo_cas_state["llm_neo_stage2_2027/step2_corpora/olmo2_orig_precondition.json"]["olmo2_replication_enabled"] is True

    # --- 3. R11-4 Solver upper-bound `lambda=1.25` immediate termination + §5 decoding & `**parent_commit` rejection ---
    sol_ub = solve_kl_matched_lambda(lambda lam: 0.160 * lam, target_kl=0.200, rel_tol=0.005, upper_bound=1.25)
    assert sol_ub["converged_within_tol"] is True and sol_ub["lambda_star"] == 1.25 and sol_ub["iterations"] == 3
    assert sol_ub["search_trace"][-1][0] == 1.25

    with pytest.raises(ValueError, match="non-empty dictionary"):
        verify_teacher_decoding_parity({}, FROZEN_TEACHER_DECODING_CONFIG)
    with pytest.raises(ValueError, match="omits `teacher_decoding_config`/`decoding_config`"):
        verify_teacher_decoding_parity({"dataset_tag": "unpinned_source"}, FROZEN_TEACHER_DECODING_CONFIG)
    with pytest.raises(ValueError, match="must be a non-empty dict"):
        verify_teacher_decoding_parity({"decoding_config": {}}, FROZEN_TEACHER_DECODING_CONFIG)
    verify_teacher_decoding_parity(
        {"dataset_sha256": "05686d4fe01144c6d79c81cb978c1f11f9c210fb2b2f4111feeb13187f532458"},
        FROZEN_TEACHER_DECODING_CONFIG,
        allow_pinned_historical_sha="05686d4fe01144c6d79c81cb978c1f11f9c210fb2b2f4111feeb13187f532458",
    )

    class _VarKwCommitApi:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha="rev_vk", private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return []

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, **parent_commit: Any) -> None:
            pass

    with pytest.raises(RuntimeError, match="api\\.create_commit lacks explicit mandatory `parent_commit` keyword parameter"):
        camp._verify_pinned_hf_client_signatures(_VarKwCommitApi(), _olmo_cas_dl, "varkw_commit_test")

    # --- 4. Full 26-Run `phase_step2_analyze` & `phase_step2_extension_31004` Replays for `R11-3`, `R11-4`, `R11-5`, `R11-6` ---
    monkeypatch.setattr(
        orch_r11,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_r11.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    r11_store: Dict[str, Any] = {}
    r11_bytes: Dict[str, bytes] = {}
    r11_rev = {"sha": "rev_r11_0001"}
    all_specs11 = build_step2_specs(include_olmo2=True)
    sched11 = build_dual_stream_gpu_schedule(all_specs11, num_cards=3)
    he_ids = [f"HumanEval/{i}" for i in range(164)]
    c6_cnts = orch_r11.CANONICAL_BENCHMARK_ITEM_COUNTS
    buf11 = io.BytesIO()
    with gzip.GzipFile(fileobj=buf11, mode="wb") as gzf:
        for bn in orch_r11.CORE6_BENCHMARK_NAMES:
            for idx in range(c6_cnts[bn]):
                iid = f"HumanEval/{idx}" if bn == "humaneval_plus" else f"{bn}_{idx}"
                gzf.write((json.dumps({"benchmark": bn, "id": iid, "correct": 1.0, "exec_status": "passed"}) + "\n").encode("utf-8"))
    ok_gz11 = buf11.getvalue()
    ok_benches11 = {bn: {"accuracy": 1.0, "n_items": c6_cnts[bn]} for bn in orch_r11.CORE6_BENCHMARK_NAMES}
    math_ids11 = [f"m1600_{i:04d}" for i in range(1600)]
    gsm_ids11 = [f"gsm8k_{i}" for i in range(1319)]

    def _populate_r11(*, t_math_hits: int = 700) -> None:
        r11_store.clear()
        r11_bytes.clear()
        r11_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        r11_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            }
        }
        r11_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
                    }
                }
            },
        }
        for sp in all_specs11:
            if "_armKbare_" in sp.run_id:
                gh = 100
            elif "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                gh = 496 if sp.seed in (31001, 31002) else 495
            else:
                gh = 900
            mh = t_math_hits if ("_armT_" in sp.run_id and "qwen3" in sp.run_id) else 700
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r11_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id, "macro_avg": 1.0, "paired_file": pf_n, "benchmarks": ok_benches11
            }
            r11_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok_gz11
            r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "ids": math_ids11,
                "fair_first_answer_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-A1B2-{sp.seed}"}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-A1B2-{sp.seed}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": max(gh, 500) / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": gh / 1319.0,
                    "mmlu_raw_r0_acc": 1000 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1150 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": mh / 1600.0,
                            "self_terminated_accuracy": mh / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        },
                    },
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 88 / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 96 / 164.0},
                        }
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids11[i],
                    "first_answer_correct": (1.0 if i < max(gh, 500) else 0.0),
                    "final_natural_eos": (i < gh),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= gh),
                    "natural_eos_before_next_question": (i < gh),
                    "self_terminated_correct": (1.0 if i < gh else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1150 else 0.0)} for i in range(2000)]
                }
                r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 88 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 96 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched11.items():
            r11_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": bound12_r11,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        for sd in (31001, 31002):
            w_rid = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
            kc_rid = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
            w_h = 950
            r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w_rid}.json"] = {
                "run_id": w_rid,
                "weights_sha256": "f" * 64,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sd}", "uuid": f"GPU-A1B2-{sd}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": w_h / 1319.0,
                    "gsm8k_self_terminated_acc": w_h / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": 700 / 1600.0,
                            "self_terminated_accuracy": 700 / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        },
                    },
                    "five_bucket_position_kl_1c": {"scalar_kl_full_vocab": 0.15 * 0.90},
                },
            }
            r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{w_rid}.json"] = {
                "run_id": w_rid,
                "ids": math_ids11,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{w_rid}.json"] = [
                {
                    "id": gsm_ids11[i],
                    "first_answer_correct": (1.0 if i < w_h else 0.0),
                    "final_natural_eos": (i < 1200),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= 1200),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < w_h and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            r11_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"] = {
                "run_id": w_rid,
                "seed": sd,
                "kl_match_status": "matched",
                "probe_sha256": camp.CANONICAL_QWEN3_PROBE_SHA256,
                "source_kbare_run_id": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}",
                "source_kchat_run_id": kc_rid,
                "calibration_probe_ids": list(camp.CANONICAL_QWEN3_CALIBRATION_PROBE_IDS),
                "verification_probe_ids": list(camp.CANONICAL_QWEN3_VERIFICATION_PROBE_IDS),
                "kbare_calibration_kl": 0.200,
                "kbare_verification_kl": 0.200,
                "solver_result": {
                    "target_kl": 0.200,
                    "rel_tol": 0.005,
                    "converged_within_tol": True,
                    "converged_within_5pct": True,
                    "lambda_star": 0.90,
                    "achieved_calibration_kl": 0.199,
                    "relative_error": 0.005,
                    "iterations": 2,
                    "search_trace": [[0.0, 0.0], [0.90, 0.199]],
                },
                "lambda_star": 0.90,
                "kchat_lambda_verification_kl": 0.199,
                "verification_relative_error": 0.005,
                "verification_within_5pct": True,
                "w_lambda_gsm8k_natural_eos": 1200 / 1319.0,
                "w_lambda_gsm8k_self_terminated_acc": w_h / 1319.0,
                "kbare_gsm8k_self_terminated_acc": 100 / 1319.0,
                "self_terminated_advantage_over_kbare": (w_h - 100) / 1319.0,
                "exported_weights_sha256": "f" * 64,
                "dose_response_curve": (
                    [
                        {
                            "lambda": x,
                            "run_id": rid_d,
                            "scalar_kl": 0.15 * x,
                            "gsm8k_natural_eos_before_delim": (
                                1200 / 1319.0 if rid_d == w_rid else (496 / 1319.0 if rid_d == kc_rid else 1187 / 1319.0)
                            ),
                            "gsm8k_self_terminated_acc": (
                                (w_h / 1319.0) if rid_d == w_rid else ((496 / 1319.0) if rid_d == kc_rid else 950 / 1319.0)
                            ),
                            "heldout1600_fair_first_acc": 700 / 1600.0,
                        }
                        for x, rid_d in (
                            (0.0, "p2_qwen3_1p7b_armKchat_doselam0p0_s31001"),
                            (0.25, "p2_qwen3_1p7b_armKchat_doselam0p25_s31001"),
                            (0.50, "p2_qwen3_1p7b_armKchat_doselam0p5_s31001"),
                            (0.75, "p2_qwen3_1p7b_armKchat_doselam0p75_s31001"),
                            (0.90, w_rid),
                            (1.0, kc_rid),
                            (1.25, "p2_qwen3_1p7b_armKchat_doselam1p25_s31001"),
                        )
                    ]
                    if sd == 31001
                    else []
                ),
            }
        _inject_r9_mandatory_store_fields(
            r11_store,
            math_ids=math_ids11,
            gsm_ids=gsm_ids11,
            hq_sha="1" * 64,
            ha_sha="2" * 64,
            s31001_gpu_name="PRO6000_31001",
            s31001_gpu_uuid="GPU-A1B2-31001",
            bytes_dict=r11_bytes,
        )

    class _R11Api:
        def __init__(self) -> None:
            self._neo_inspected_repo_info = SimpleNamespace(sha=r11_rev["sha"], private=True)

        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha=r11_rev["sha"], private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            assert revision == r11_rev["sha"]
            return list(set(r11_store.keys()) | set(r11_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            assert parent_commit == r11_rev["sha"]
            for op in operations:
                r11_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    def _r11_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        out_f = cdir / filename.replace("/", "__")
        if filename in r11_bytes:
            out_f.write_bytes(r11_bytes[filename])
            return str(out_f)
        out_f.write_text(json.dumps(r11_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R11Api(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r11_dl)

    # Valid boundary control (`1,187 / 3,957 = 29.99747%`) -> `Outcome_Undecided...`!
    _populate_r11()
    syn11_ctrl = phase_step2_analyze(tmp_path / "r11_ctrl")
    assert syn11_ctrl["outcome_tree"]["outcome"] == "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping"

    # R11-3A: `stop_reason=101` against `eos_id_set=[151643]` classified as native EOS on `gsm8k_495` (`K_chat s31003`) MUST fail closed!
    _populate_r11()
    kc3 = "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31003"
    r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kc3}.json"][495].update(
        {
            "finish_reason": "stop",
            "stop_reason": 101,
            "final_token_id": 101,
            "cap_exhausted": False,
            "final_natural_eos": True,
            "natural_eos_before_next_question": True,
            "self_terminated_correct": 1.0,
        }
    )
    r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3}.json"]["three_scores_summary"].update(
        {"gsm8k_self_terminated_acc": 496 / 1319.0, "gsm8k_natural_eos_before_delim": 496 / 1319.0}
    )
    r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3}.json"]["gates"]["gsm8k_termination_1b"].update(
        {
            "self_terminated_accuracy": 496 / 1319.0,
            "natural_eos_before_next_question_rate": 496 / 1319.0,
            "final_natural_eos_rate": 496 / 1319.0,
            "cap_exhaustion_rate": (1319 - 496) / 1319.0,
        }
    )
    with pytest.raises(RuntimeError, match="final_natural_eos=True contradicts underlying.*stop_reason=101"):
        phase_step2_analyze(tmp_path / "r11_3a_nonnative_stop")
    assert not (tmp_path / "r11_3a_nonnative_stop" / "ALL_H200_DONE.json").exists()

    # R11-3B: Incorrect parsed answer (`parsed_first_answer="2", parsed_full_answer="2", gold="3", full_output_correct=0.0`) classified as correct MUST fail closed!
    _populate_r11()
    r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kc3}.json"][495].update(
        {
            "parsed_first_answer": "2",
            "parsed_full_answer": "2",
            "gold": "3",
            "full_output_correct": 0.0,
            "hit_delimiter": None,
            "continued_into_new_question": False,
            "finish_reason": "stop",
            "stop_reason": None,
            "final_token_id": 151643,
            "cap_exhausted": False,
            "final_natural_eos": True,
            "natural_eos_before_next_question": True,
            "first_answer_correct": 1.0,
            "self_terminated_correct": 1.0,
        }
    )
    r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3}.json"]["three_scores_summary"].update(
        {"gsm8k_first_answer_acc": 501 / 1319.0, "gsm8k_self_terminated_acc": 496 / 1319.0, "gsm8k_natural_eos_before_delim": 496 / 1319.0}
    )
    r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3}.json"]["gates"]["gsm8k_termination_1b"].update(
        {
            "first_answer_accuracy": 501 / 1319.0,
            "self_terminated_accuracy": 496 / 1319.0,
            "natural_eos_before_next_question_rate": 496 / 1319.0,
            "final_natural_eos_rate": 496 / 1319.0,
            "cap_exhaustion_rate": (1319 - 496) / 1319.0,
        }
    )
    with pytest.raises(RuntimeError, match="first_answer_correct=1\\.0 contradicts parsed_first_answer='2' vs gold='3'"):
        phase_step2_analyze(tmp_path / "r11_3b_wrong_answer")
    assert not (tmp_path / "r11_3b_wrong_answer" / "ALL_H200_DONE.json").exists()

    # R11-4A: Genuine trace `(1.25, 0.1899999999)` against `0.200` (`5.00000005% > 5%`): honest non-adjudicable passes (`all_seeds_passed=False`),
    #         while mutating reported `achieved_calibration_kl` to `0.1900000000` (`1e-10` nudge across 5%!) FAILS CLOSED!
    _populate_r11()
    w2_k = f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31002.json"
    r11_store[w2_k].update(
        {
            "lambda_star": 1.25,
            "kl_match_status": "not_adjudicable_kl_mismatch",
            "preregistered_w_lambda_hypothesis_passed": False,
            "solver_result": {
                "target_kl": 0.200,
                "rel_tol": 0.005,
                "converged_within_tol": False,
                "converged_within_5pct": False,
                "lambda_star": 1.25,
                "achieved_calibration_kl": 0.1899999999,
                "relative_error": (0.200 - 0.1899999999) / 0.200,
                "iterations": 3,
                "search_trace": [[0.0, 0.0], [1.0, 0.150], [1.25, 0.1899999999]],
            },
        }
    )
    _w2_nm_r11 = (0.1899999999 + 0.199) / 2.0
    r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armKchat_klmatched_wlam_s31002.json"]["gates"]["five_bucket_position_kl_1c"].update(
        {
            "calibration_half_kl_full_vocab": 0.1899999999,
            "historical_non_mcq_probe_kl_full_vocab": _w2_nm_r11,
            "scalar_kl_full_vocab": _w2_nm_r11,
            "bucket_kl_full_vocab": {b_k: _w2_nm_r11 for b_k in camp.FIVE_BUCKET_NAMES},
        }
    )
    r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31002.json"]["gates"]["five_bucket_position_kl_1c"].update(
        {
            "calibration_half_kl_full_vocab": 0.150,
            "verification_half_kl_full_vocab": 0.150,
            "historical_non_mcq_probe_kl_full_vocab": 0.150,
            "scalar_kl_full_vocab": 0.150,
            "bucket_kl_full_vocab": {b_k: 0.150 for b_k in camp.FIVE_BUCKET_NAMES},
        }
    )
    syn_honest_trace = phase_step2_analyze(tmp_path / "r11_4_honest_trace")
    assert syn_honest_trace["w_lambda_kl_matched_adjudication"]["all_seeds_passed"] is False

    r11_store[w2_k].update(
        {
            "kl_match_status": "matched",
            "preregistered_w_lambda_hypothesis_passed": True,
            "solver_result": {
                **r11_store[w2_k]["solver_result"],
                "converged_within_5pct": True,
                "achieved_calibration_kl": 0.1900000000,
                "relative_error": 0.05,
            },
        }
    )
    with pytest.raises(RuntimeError, match="does NOT exactly match ANY measurement in solver_result\\.search_trace"):
        phase_step2_analyze(tmp_path / "r11_4_nudged_trace")

    # R11-4B: Deleting `iterations`/`rel_tol`/`converged_within_5pct` or supplying `rel_tol=0.05` MUST fail closed!
    for del_k in ("iterations", "rel_tol", "converged_within_5pct"):
        _populate_r11()
        del r11_store[w2_k]["solver_result"][del_k]
        with pytest.raises(RuntimeError, match=f"missing mandatory field '{del_k}'"):
            phase_step2_analyze(tmp_path / f"r11_4_del_{del_k}")

    _populate_r11()
    r11_store[w2_k]["solver_result"]["rel_tol"] = 0.05
    with pytest.raises(RuntimeError, match="rel_tol=0\\.05 != registered 0\\.005"):
        phase_step2_analyze(tmp_path / "r11_4_wrong_reltol")

    # R11-5: Logical `gpu_devices = [{index: 0, B}, {index: 1, A}]` vs `assigned_physical_gpu = A`, missing step-0, or missing `assigned_physical_gpu` fail closed!
    _populate_r11()
    r1_k = f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armR_source_sft_r8_lr2e-05_s31001.json"
    gpu_a1 = {"name": "PRO6000_31001", "uuid": "GPU-A1B2-31001"}
    gpu_b1 = {"name": "PRO6000_OTHER", "uuid": "GPU-OTHER-9999"}
    r11_store[r1_k]["training_hardware_and_stack"]["cuda_runtime_device"] = {"index": 0, **gpu_a1}
    r11_store[r1_k]["training_hardware_and_stack"]["gpu_devices"] = [{"index": 0, **gpu_b1}, {"index": 1, **gpu_a1}]
    with pytest.raises(RuntimeError, match="Logical training device index 0.*contradicts assigned_physical_gpu"):
        phase_step2_analyze(tmp_path / "r11_5_logical_idx0_mismatch")

    _populate_r11()
    del r11_store[r1_k]["training_hardware_and_stack"]["host_provenance_history"][0]["segment_start_step"]
    with pytest.raises(RuntimeError, match="lacks explicit integer `segment_start_step=0`"):
        phase_step2_analyze(tmp_path / "r11_5_missing_step0")

    _populate_r11()
    del r11_store[r1_k]["hardware_and_stack"]["assigned_physical_gpu"]
    del r11_store[r1_k]["training_hardware_and_stack"]["assigned_physical_gpu"]
    with pytest.raises(RuntimeError, match="Missing explicit `assigned_physical_gpu`"):
        phase_step2_analyze(tmp_path / "r11_5_missing_top_agpu")

    # R11-6 & R11-5 Extension Preflight:
    # Genuine 3-seed result with `T - R = 40/1600` (`+2.5 pp`) and stopping `[396, 396, 395]/1319` (`1,187/3,957`, ineligible!):
    # mutating stored aggregate `diff` to `1,188/3,957` + `eligible_for_one_time_31004_extension=True` FAILS CLOSED before CAS lock!
    _populate_r11(t_math_hits=740)
    syn_tr40 = phase_step2_analyze(tmp_path / "r11_6_tr40_gen")
    assert syn_tr40["eligible_for_one_time_31004_extension"] is False

    monkeypatch.setattr(camp, "_startup_preflight_banner", lambda *a, **k: {})
    monkeypatch.setattr(
        camp,
        "_collect_hardware_and_stack_provenance",
        lambda: {"assigned_physical_gpu": {"name": "PRO6000_EXT", "uuid": "GPU-EXT-1111"}, "gpus": [{"index": 0, "name": "PRO6000_EXT", "uuid": "GPU-EXT-1111"}]},
    )
    forged_syn = json.loads(json.dumps(syn_tr40))
    forged_syn["outcome_tree"]["Kchat_minus_Kbare_selfterm_gsm8k"]["diff"] = 1188 / 3957.0
    forged_syn["eligible_for_one_time_31004_extension"] = True
    r11_store[f"{STEP2_AUDIT_HF_DIR}/final_post_review_statistical_synthesis.json"] = forged_syn
    with pytest.raises(RuntimeError, match="Refusing s31004 extension"):
        camp.phase_step2_extension_31004(tmp_path / "r11_6_forged_agg_no_cas")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r11_store

    # Missing `tost_margin` OR `tost_90ci [0, 0.02]` contradicting `95% CI [0, 0]` returns `False`!
    base_elig_chk = {
        "outcome": "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping",
        "seed_ids": [31001, 31002, 31003],
        "Kchat_minus_Kbare_selfterm_gsm8k": {"diff": 0.65, "per_seed_diffs": [0.64, 0.65, 0.66], "holm_p_value": 0.001},
        "T_minus_R_math1600": {
            "diff": 0.024,
            "per_seed_diffs": [0.02, 0.025, 0.027],
            "ci_low": -0.002,
            "ci_high": 0.052,
            "holm_p_value": 0.08,
            "tost_margin": 0.02,
            "tost_90ci_low": 0.001,
            "tost_90ci_high": 0.045,
            "tost_equivalent_90ci": False,
        },
    }
    assert is_eligible_for_one_time_31004_extension(base_elig_chk) is True
    no_margin_chk = json.loads(json.dumps(base_elig_chk))
    del no_margin_chk["T_minus_R_math1600"]["tost_margin"]
    assert is_eligible_for_one_time_31004_extension(no_margin_chk) is False
    bad_ci_nest = json.loads(json.dumps(base_elig_chk))
    bad_ci_nest["T_minus_R_math1600"].update(
        {"diff": 0.0, "per_seed_diffs": [0.0, 0.0, 0.0], "ci_low": 0.0, "ci_high": 0.0, "tost_90ci_low": 0.0, "tost_90ci_high": 0.02}
    )
    assert is_eligible_for_one_time_31004_extension(bad_ci_nest) is False

    # R11-5 CPU / missing-15-records extension rejection on a genuinely eligible 3-seed store!
    _populate_r11(t_math_hits=740)
    for sd_e in (31001, 31002, 31003):
        kc_e = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd_e}"
        for i_g in range(800):
            r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kc_e}.json"][i_g].update(
                {
                    "first_answer_correct": 1.0,
                    "full_output_correct": 1.0,
                    "parsed_first_answer": "42",
                    "parsed_full_answer": "42",
                    "gold": "42",
                    "finish_reason": "stop",
                    "stop_reason": None,
                    "final_token_id": 151643,
                    "cap_exhausted": False,
                    "final_natural_eos": True,
                    "natural_eos_before_next_question": True,
                    "self_terminated_correct": 1.0,
                }
            )
        r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc_e}.json"]["three_scores_summary"].update(
            {"gsm8k_first_answer_acc": 800 / 1319.0, "gsm8k_self_terminated_acc": 800 / 1319.0, "gsm8k_natural_eos_before_delim": 800 / 1319.0}
        )
        r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc_e}.json"]["gates"]["gsm8k_termination_1b"].update(
            {
                "first_answer_accuracy": 800 / 1319.0,
                "full_output_accuracy": 800 / 1319.0,
                "self_terminated_accuracy": 800 / 1319.0,
                "natural_eos_before_next_question_rate": 800 / 1319.0,
                "final_natural_eos_rate": 800 / 1319.0,
                "cap_exhaustion_rate": (1319 - 800) / 1319.0,
            }
        )
    # Sync W_lambda s31001 dose curve K_chat point to 800/1319
    for d_pt_e in r11_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]["dose_response_curve"]:
        if d_pt_e["run_id"] == "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001":
            d_pt_e["gsm8k_natural_eos_before_delim"] = 800 / 1319.0
            d_pt_e["gsm8k_self_terminated_acc"] = 800 / 1319.0
    syn_gen_elig = phase_step2_analyze(tmp_path / "r11_5_gen_elig")
    assert syn_gen_elig["eligible_for_one_time_31004_extension"] is True

    # On CPU (`assigned_physical_gpu=None`), extension MUST fail closed before CAS!
    monkeypatch.setattr(camp, "_collect_hardware_and_stack_provenance", lambda: {"gpus": [], "assigned_physical_gpu": None})
    with pytest.raises(RuntimeError, match="Missing explicit `assigned_physical_gpu`"):
        camp.phase_step2_extension_31004(tmp_path / "r11_5_cpu_no_gpu")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r11_store

    # With active GPU restored, deleting 1 of the 15 historical core-arm metrics MUST fail closed before CAS!
    monkeypatch.setattr(
        camp,
        "_collect_hardware_and_stack_provenance",
        lambda: {"assigned_physical_gpu": {"name": "PRO6000_EXT", "uuid": "GPU-EXT-1111"}, "gpus": [{"index": 0, "name": "PRO6000_EXT", "uuid": "GPU-EXT-1111"}]},
    )
    del r11_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armN_nonmath_seqkd_r8_lr2e-05_s31003.json"]
    with pytest.raises(RuntimeError, match="missing mandatory pinned 3-seed evidence"):
        camp.phase_step2_extension_31004(tmp_path / "r11_5_missing_1_of_15")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r11_store

    # --- 5. R11-7: Rehashed live cache with `teacher_num_tokens=2080 > 2048` is purged before live vLLM ---
    w_r11_prep = tmp_path / "r11_7_prep"
    dc_r11 = w_r11_prep / "data_cache"
    raw_c_r11 = w_r11_prep / "raw_vllm_generations_cache"
    dc_r11.mkdir(parents=True)
    raw_c_r11.mkdir(parents=True)
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 2)
    src_2 = [
        {"id": "gsm8k_train_0", "domain": "math", "source": "gsm8k_train", "prompt": "Solve 0.", "response": "Step one " * 8 + "final 0", "teacher_finish_reason": "stop", "teacher_stop_reason": None, "teacher_num_tokens": 36},
        {"id": "openhermes_2_5_1", "domain": "general", "source": "openhermes_2_5", "prompt": "Explain 1.", "response": "General paragraph " * 8 + "end 1", "teacher_finish_reason": "stop", "teacher_stop_reason": None, "teacher_num_tokens": 36},
    ]
    for fn_p, dt_p, pt_p, gm_p, tf_p, rw_p in (
        ("qwen3_8b_10k.jsonl", "qwen3_8b_10k", None, "Qwen/Qwen3-8B", "qwen3", src_2),
        ("olmo2_7b_10k.jsonl", "olmo2_7b_10k", None, "allenai/OLMo-2-1124-7B-Instruct", "olmo2", src_2),
        ("qwen3_probe.jsonl", "qwen3_8b_10k", "qwen3_probe", "Qwen/Qwen3-8B", "qwen3", [{"id": "pr0", "prompt": "P", "response": "R"}]),
        ("olmo2_probe.jsonl", "olmo2_7b_10k", "olmo2_probe", "allenai/OLMo-2-1124-7B-Instruct", "olmo2", [{"id": "op0", "prompt": "P", "response": "R"}]),
    ):
        (dc_r11 / fn_p).write_text("\n".join(json.dumps(x) for x in rw_p) + "\n", encoding="utf-8")
        m_p: Dict[str, Any] = {
            "dataset_tag": dt_p, "generator_model": gm_p, "tokenizer_family": tf_p,
            "num_examples": len(rw_p), "total_records": len(rw_p),
            "prompt_ids_sha256": _canonical_hash([x["id"] for x in rw_p]),
            "responses_sha256": _canonical_hash([x["response"] for x in rw_p]),
            "dataset_sha256": _canonical_hash(rw_p),
            "decoding_config": dict(FROZEN_TEACHER_DECODING_CONFIG),
        }
        if pt_p:
            m_p["probe_tag"] = pt_p
        (dc_r11 / f"{fn_p}.meta.json").write_text(json.dumps(m_p), encoding="utf-8")

    class _R11Tok(_DummyByteUTF8Tokenizer):
        def __init__(self, m_id: str = "") -> None:
            super().__init__()
            is_q = "qwen" in str(m_id).lower()
            self.eos_token_id = [151643, 151645] if is_q else 100257
            self._term_eos = 151645 if is_q else 100257
            self.chat_template = "{{ messages }}"

        def apply_chat_template(self, msgs: Any, tokenize: bool = False, add_generation_prompt: bool = True, **kw: Any) -> Any:
            txt = " ".join(str(m.get("content", "")) for m in msgs)
            if tokenize:
                b = super().encode(txt, add_special_tokens=False)
                return b if add_generation_prompt else (b + [self._term_eos])
            return txt

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda m_id="", *a, **k: _R11Tok(str(m_id)))
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda self, hf_id: SimpleNamespace(sha="a1b2c3d4" * 5))
    _ds11 = types.ModuleType("datasets")

    def _load_ds11(hf_id: str, subset: Any = None, split: str = "train", **kw: Any) -> List[Dict[str, Any]]:
        if "MATH-lighteval" in hf_id:
            return (
                [{"problem": f"M500 {i}.", "solution": "\\boxed{1}", "level": "Level 1", "type": "Algebra"} for i in range(500)]
                + [{"problem": f"Heldout {k} param_{k}.", "solution": f"\\boxed{{{k}}}", "level": "Level 2", "type": "Geometry"} for k in range(1700)]
            )
        if "gsm8k" in hf_id:
            return [{"question": f"Solve {i}.", "answer": "Step " * 6 + f"\n#### {i}"} for i in range(6)]
        return [
            {"conversations": [{"from": "human", "value": "Explain 1." if i == 1 else f"Topic {hf_id} {i}."}, {"from": "gpt", "value": "Clean nonmath " * 8 + f"end {i}."}]}
            for i in range(6)
        ]

    _ds11.load_dataset = _load_ds11  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", _ds11)
    monkeypatch.setattr(
        camp, "load_benchmark_suites_from_hf",
        lambda names=None: {"mmlu": [], "arc_challenge": [], "gsm8k": [], "math500": [{"id": f"m_{i}", "question": f"M500 {i}."} for i in range(500)], "humaneval_plus": [], "mbpp_plus": []},
    )

    real_sp11 = camp.subprocess.run
    intercepted_2080 = {"purged": False}

    def _plant_and_verify_2080_purged(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, list) and "--_internal_vllm_worker" in cmd:
            in_p = Path(cmd[cmd.index("--worker_in") + 1])
            out_p = Path(cmd[cmd.index("--worker_out") + 1])
            mod_id = cmd[cmd.index("--worker_model") + 1]
            # First time: verify if a rehashed `teacher_num_tokens=2080` cache on `out_p` gets rejected!
            prompts_b = [json.loads(ln) for ln in in_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            bad_2080_rows = [
                {
                    **p_r,
                    "response": "Valid looking text response.",
                    "teacher_finish_reason": "stop",
                    "teacher_stop_reason": None,
                    "teacher_num_tokens": 2080,
                }
                for p_r in prompts_b
            ]
            out_p.write_text("\n".join(json.dumps(x) for x in bad_2080_rows) + "\n", encoding="utf-8")
            eos_l12 = [151643, 151645] if "qwen" in mod_id.lower() else [100257]
            ord_sha = _canonical_hash(
                {
                    "model_id": mod_id,
                    "eos_id_set": eos_l12,
                    "decoding_config": FROZEN_TEACHER_DECODING_CONFIG,
                    "ordered_prompts": [{"id": str(p.get("id") or ""), "prompt": str(p.get("prompt") or "")} for p in prompts_b],
                }
            )
            (out_p.parent / f"{out_p.name}.auth.json").write_text(
                json.dumps(
                    {
                        "is_dry_run": False,
                        "model_id": mod_id,
                        "eos_id_set": eos_l12,
                        "decoding_config": FROZEN_TEACHER_DECODING_CONFIG,
                        "ordered_prompts_sha256": ord_sha,
                        "output_file_sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(),
                    }
                ),
                encoding="utf-8",
            )
            # Returning normally causes `_generate_or_load_cached_vllm` to run post-generation `_validate_authenticated_live_cache` on `2080`!
            intercepted_2080["purged"] = True
            return SimpleNamespace(returncode=0)
        return real_sp11(cmd, *a, **kw)

    monkeypatch.setattr(camp.subprocess, "run", _plant_and_verify_2080_purged)
    with pytest.raises(RuntimeError, match="failed input/model authentication"):
        camp.phase_prepare_step2_assets(w_r11_prep, dry_run_no_gpu=False)
    assert intercepted_2080["purged"] is True
    monkeypatch.setattr(camp.subprocess, "run", real_sp11)
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 10000)


def test_28_round12_astra_all_blockers_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Exhaustive regression verification for every `Astra-6.3 @ ultra` Round-12 (`45_*`) finding (`R12-1..R12-7`):
      - `R12-1`: Rejects zero-token / `final_token_id=None` `stop` completions, `stop_reason=100257` with `final_token_id=101`,
        and `stop_reason=None` with non-EOS `final_token_id=101` in BOTH `score_termination_intervention_records` and
        `verify_gsm8k_paired_and_audit_metrics_strict`; rejects substituted Orig `model_path` (`OLMo-2-1124-7B-Instruct`)
        or non-null `peft_lora_dir` / `bundle_dir_for_runtime`!
      - `R12-2`: Shared-`eval_out_dir` / shared-`work_dir` concurrent OLMo-2 Orig CAS publication isolates per-attempt
        audit files so competing launchers never overwrite each other's `CommitOperationAdd` payloads!
      - `R12-3`: Pinned `CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256` + cross-arm `reference_gold_holder` reject BOTH
        single-arm (`K_chat s31003` `gsm8k_495` gold `"42" -> "2"`) AND all-arm global gold mutations!
      - `R12-4`: Deterministic `solve_kl_matched_lambda` replay rejects appended duplicate `(1.25, 0.190)` after
        `(1.25, 0.1899999999)` AND rejects impossible 2-point jump `[[0.0, 0.0], [0.90, 0.199]]`!
      - `R12-5`: Complete producer-to-reader verification (`resolve_and_package_trainer_gpu_provenance` -> 3 bundle files ->
        `_verify_full_local_bundle_gpu_agreement`) passes across physical GPU indices `0`, `1`, and `2` (plus UUID `CUDA_VISIBLE_DEVICES`)!
      - `R12-6`: `phase_step2_extension_31004` rejects conflicting GSM8K gold, contradictory Orig MMLU / K_chat HumanEval+ /
        Heldout self-termination summaries, AND locally tampered `heldout_math_1600` cache (with refreshed local hashes) BEFORE CAS!
      - `R12-7`: False `teacher_finish_reason="length"` with `teacher_num_tokens=2011 < 2048` (`2,010` re-encoded tokens)
        is rejected and purged before live vLLM execution and rejected on fresh generation!
    """
    import gzip
    import hashlib
    import io
    import sys
    import types
    from types import SimpleNamespace
    import huggingface_hub
    import transformers

    import neo_modern.orchestrator as orch_r12
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.contract_audit_eval import score_termination_intervention_records
    from neo_modern.data_pipeline import _canonical_hash
    from neo_modern.step2_supervision_matrix import (
        FROZEN_TEACHER_DECODING_CONFIG,
        build_dual_stream_gpu_schedule,
        build_step2_specs,
    )
    from neo_modern.tools.run_post_review_campaign import (
        STEP1_AUDIT_HF_DIR,
        STEP2_AUDIT_HF_DIR,
        phase_step2_analyze,
    )
    from neo_modern.train_kd import resolve_and_package_trainer_gpu_provenance

    repo_root = Path(__file__).resolve().parents[1]
    bound12_r12 = camp.verify_addendum3_preregistration_binding(repo_root / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    assert camp.EXPECTED_ADDENDUM3_VERSION == "addendum_3_v2.11_locked" and len(bound12_r12) == 12
    assert camp.CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256 == "9a3cdc38c270c378066dc26cf3561b1024241bbb9918c91eaa1242631af13d62"

    # --- 1. R12-5: Complete Producer -> 3-File Bundle -> Strict Reader across Physical GPUs 0, 1, and 2! ---
    smi_3cards = [
        {"index": "0", "name": "NVIDIA RTX PRO 6000 Blackwell", "uuid": "GPU-11111111-aaaa-bbbb-cccc-000000000000", "memory": "97887 MiB"},
        {"index": "1", "name": "NVIDIA RTX PRO 6000 Blackwell", "uuid": "GPU-22222222-aaaa-bbbb-cccc-111111111111", "memory": "97887 MiB"},
        {"index": "2", "name": "NVIDIA RTX PRO 6000 Blackwell", "uuid": "GPU-33333333-aaaa-bbbb-cccc-222222222222", "memory": "97887 MiB"},
    ]
    for phys_idx in (0, 1, 2):
        card = smi_3cards[phys_idx]
        for cvd_mode in (str(phys_idx), card["uuid"]):
            # Under CUDA_VISIBLE_DEVICES=1 or 2, PyTorch always enumerates logical device index 0!
            logical_torch_devs = [
                {"index": 0, "name": card["name"], "uuid": card["uuid"], "vram_gb": 95.59, "sm_arch": "sm_120"}
            ]
            rid_gpu = f"p2_qwen3_1p7b_armR_source_sft_r8_lr2e-05_s3100{phys_idx + 1}"
            pkg = resolve_and_package_trainer_gpu_provenance(
                run_id=rid_gpu,
                local_rank=0,
                cvd_train=cvd_mode,
                smi_gpus=smi_3cards,
                train_gpu_devices=logical_torch_devs,
                train_software_stack={"torch": "2.6.0", "cuda": "12.6"},
                git_rev="deadbeef",
                strict_require_gpu=True,
            )
            assert pkg["gpu_devices"][0]["index"] == 0
            assert [g["index"] for g in pkg["gpus"]] == ["0", "1", "2"]
            bdir_g = tmp_path / f"r12_5_gpu_{phys_idx}_{cvd_mode[:6]}" / rid_gpu
            bdir_g.mkdir(parents=True, exist_ok=True)
            prov_sum = {
                "run_id": rid_gpu,
                "assigned_physical_gpu": pkg["assigned_physical_gpu"],
                "cuda_runtime_device": pkg["cuda_runtime_device"],
                "gpu_devices": pkg["gpu_devices"],
                "gpus": pkg["gpus"],
                "cuda_visible_devices": pkg["cuda_visible_devices"],
                "host_provenance_history": pkg["host_provenance_history"],
                "software_stack": {"torch": "2.6.0", "cuda": "12.6"},
            }
            (bdir_g / "train_manifest.json").write_text(json.dumps(prov_sum), encoding="utf-8")
            (bdir_g / "TRAIN_DONE.json").write_text(json.dumps({"run_id": rid_gpu, "provenance": prov_sum}), encoding="utf-8")
            (bdir_g / "training_gpu_provenance.json").write_text(json.dumps(prov_sum), encoding="utf-8")
            verified_pair = camp._verify_full_local_bundle_gpu_agreement(
                bdir_g,
                rid_gpu,
                expected_gpu_pair=(card["name"], card["uuid"]),
                require_complete_three_files=True,
            )
            assert verified_pair == (card["name"], card["uuid"])

    # Contradictory CUDA runtime vs CUDA_VISIBLE_DEVICES=2 mapping MUST fail closed in producer!
    with pytest.raises(RuntimeError, match="conflicts with nvidia-smi mapping"):
        resolve_and_package_trainer_gpu_provenance(
            run_id="p2_qwen3_1p7b_armR_source_sft_r8_lr2e-05_s31003",
            local_rank=0,
            cvd_train="2",
            smi_gpus=smi_3cards,
            train_gpu_devices=[{"index": 0, "name": smi_3cards[0]["name"], "uuid": smi_3cards[0]["uuid"]}],
            train_software_stack={"torch": "2.6.0"},
            git_rev="deadbeef",
            strict_require_gpu=True,
        )

    # --- 2. R12-1 & Unpatched R12-3: Unpatched gold SHA rejects synthetic "42", and R12-1 rejects zero-token / mismatched final_token_id / wrong Orig model! ---
    gsm_1319 = [{"id": f"gsm8k_{i}", "question": f"Q{i}?", "answer": "42"} for i in range(1319)]
    base_olmo_gens = [
        {"text": ("#### 42" if i < 500 else "#### 0"), "token_ids": ([10, 100257] if i < 1055 else ([10] * 2048)), "finish_reason": ("stop" if i < 1055 else "length"), "stop_reason": None, "text_token_reconciled": True}
        for i in range(1319)
    ]
    g_sum_unp, g_rows_unp = score_termination_intervention_records("gsm8k", gsm_1319, base_olmo_gens, eos_id_set={100257})
    am_unp = {
        "run_id": "orig_olmo2_0425_1b",
        "model_path": "allenai/OLMo-2-0425-1B",
        "peft_lora_dir": None,
        "bundle_dir_for_runtime": None,
        "protocol_hash": "proto_r12",
        "three_scores_summary": {
            "gsm8k_natural_eos_before_delim": g_sum_unp["natural_eos_before_next_question_rate"],
            "gsm8k_first_answer_acc": g_sum_unp["first_answer_accuracy"],
            "gsm8k_self_terminated_acc": g_sum_unp["self_terminated_accuracy"],
        },
        "gates": {"gsm8k_termination_1b": g_sum_unp},
    }
    with pytest.raises(RuntimeError, match="pinned canonical GSM8K answer-key digest"):
        camp.verify_gsm8k_paired_and_audit_metrics_strict(g_rows_unp, am_unp, expected_run_id="orig_olmo2_0425_1b")

    syn_gold42_sha = _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)})
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", syn_gold42_sha)
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"m_{i}": [4, 1] for i in range(2000)}))
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])

    # R12-1 & R13-1 Scorer-level + Reader-level check: zero-token `stop` and `stop_reason=100257, final_token_id=101` fail closed at BOTH scorer AND reader!
    for bad_gen_1055, bad_row_patch in (
        (
            {"text": "#### 0", "token_ids": [], "finish_reason": "stop", "stop_reason": None},
            {"finish_reason": "stop", "num_tokens": 0, "stop_reason": None, "final_token_id": None, "final_natural_eos": False, "cap_exhausted": False, "natural_eos_before_next_question": False, "self_terminated_correct": 0.0},
        ),
        (
            {"text": "#### 0", "token_ids": [10, 101], "finish_reason": "stop", "stop_reason": 100257},
            {"finish_reason": "stop", "num_tokens": 2, "stop_reason": 100257, "final_token_id": 101, "final_natural_eos": False, "cap_exhausted": False, "natural_eos_before_next_question": False, "self_terminated_correct": 0.0},
        ),
        (
            {"text": "#### 0", "token_ids": [10, 101], "finish_reason": "stop", "stop_reason": None},
            {"finish_reason": "stop", "num_tokens": 2, "stop_reason": None, "final_token_id": 101, "final_natural_eos": False, "cap_exhausted": False, "natural_eos_before_next_question": False, "self_terminated_correct": 0.0},
        ),
    ):
        gens_mut = list(base_olmo_gens)
        gens_mut[1055] = bad_gen_1055
        with pytest.raises(ValueError, match="num_tokens|final_token_id|stop_reason"):
            score_termination_intervention_records("gsm8k", gsm_1319, gens_mut, eos_id_set={100257})
        r_mut = [dict(r) for r in g_rows_unp]
        r_mut[1055] = {**r_mut[1055], **bad_row_patch}
        with pytest.raises(RuntimeError, match="num_tokens|final_token_id|contradicts"):
            camp.verify_gsm8k_paired_and_audit_metrics_strict(r_mut, am_unp, expected_run_id="orig_olmo2_0425_1b")

    # R12-1 Reader-level check on forged enabled (1,056) Orig evidence + wrong `model_path` / non-null adapter!
    gens_1056_ok = list(base_olmo_gens)
    gens_1056_ok[1055] = {"text": "#### 0", "token_ids": [10, 100257], "finish_reason": "stop", "stop_reason": None, "text_token_reconciled": True}
    s_1056, r_1056 = score_termination_intervention_records("gsm8k", gsm_1319, gens_1056_ok, eos_id_set={100257})
    am_1056 = {
        **am_unp,
        "three_scores_summary": {
            "gsm8k_natural_eos_before_delim": s_1056["natural_eos_before_next_question_rate"],
            "gsm8k_first_answer_acc": s_1056["first_answer_accuracy"],
            "gsm8k_self_terminated_acc": s_1056["self_terminated_accuracy"],
        },
        "gates": {"gsm8k_termination_1b": s_1056},
    }
    pre_1056 = {
        "model": "allenai/OLMo-2-0425-1B",
        "gsm8k_natural_eos_before_delim": s_1056["natural_eos_before_next_question_rate"],
        "gsm8k_first_answer_acc": s_1056["first_answer_accuracy"],
        "gsm8k_self_terminated_acc": s_1056["self_terminated_accuracy"],
        "threshold": 0.80,
        "olmo2_replication_enabled": True,
        "audit_protocol_hash": "proto_r12",
        "evaluated_utc": "2026-12-17T00:00:00Z",
    }
    pre_1056["precondition_sha256"] = _canonical_hash(pre_1056)
    assert camp.verify_olmo2_orig_precondition_strict(pre_1056, am_1056, r_1056) is True

    with pytest.raises(RuntimeError, match="Orig model_path='allenai/OLMo-2-1124-7B-Instruct' != expected base checkpoint 'allenai/OLMo-2-0425-1B'"):
        camp.verify_olmo2_orig_precondition_strict(pre_1056, {**am_1056, "model_path": "allenai/OLMo-2-1124-7B-Instruct"}, r_1056)
    with pytest.raises(RuntimeError, match="peft_lora_dir=None"):
        camp.verify_olmo2_orig_precondition_strict(pre_1056, {**am_1056, "peft_lora_dir": "/tmp/some_lora"}, r_1056)
    with pytest.raises(RuntimeError, match="bundle_dir_for_runtime"):
        camp.verify_olmo2_orig_precondition_strict(pre_1056, {**am_1056, "bundle_dir_for_runtime": "/tmp/bundle"}, r_1056)

    # --- 3. R12-2: Shared-Working-Directory Concurrent Publication Race ---
    shared_w = tmp_path / "r12_2_shared_work"
    shared_out = shared_w / "olmo2_precondition"
    race_state: Dict[str, Any] = {}
    race_rev = {"sha": "rev_r12_000"}
    pre_1055 = {
        **{k: v for k, v in pre_1056.items() if k != "precondition_sha256"},
        "gsm8k_natural_eos_before_delim": g_sum_unp["natural_eos_before_next_question_rate"],
        "olmo2_replication_enabled": False,
    }
    pre_1055["precondition_sha256"] = _canonical_hash(pre_1055)

    class _SharedDirRaceApi:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha=race_rev["sha"], private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return list(race_state.keys())

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            if parent_commit != race_rev["sha"]:
                raise RuntimeError(f"412 CAS conflict: {parent_commit} != {race_rev['sha']}")
            # Simulate a competing process overwriting shared_out files RIGHT before CommitOperationAdd paths are read!
            shared_out.mkdir(parents=True, exist_ok=True)
            (shared_out / "audit_metrics_orig_olmo2_0425_1b.json").write_text(json.dumps(am_1056), encoding="utf-8")
            (shared_out / "audit_gsm8k_paired_orig_olmo2_0425_1b.json").write_text(json.dumps(r_1056), encoding="utf-8")
            (shared_out / "olmo2_orig_precondition.json").write_text(json.dumps(pre_1056), encoding="utf-8")
            for op in operations:
                raw_race_txt = (
                    op.path_or_fileobj.decode("utf-8")
                    if isinstance(op.path_or_fileobj, (bytes, bytearray))
                    else Path(op.path_or_fileobj).read_text(encoding="utf-8")
                )
                race_state[op.path_in_repo] = json.loads(raw_race_txt)
            race_rev["sha"] = "rev_r12_001"

    def _audit_1055_into_attempt(*a: Any, **kw: Any) -> Dict[str, Any]:
        od = Path(kw["out_dir"])
        assert od != shared_out and od.parent == shared_out
        (od / "audit_metrics_orig_olmo2_0425_1b.json").write_text(json.dumps(am_unp), encoding="utf-8")
        (od / "audit_gsm8k_paired_orig_olmo2_0425_1b.json").write_text(json.dumps(g_rows_unp), encoding="utf-8")
        return am_unp

    monkeypatch.setattr(camp, "_run_three_score_audit_in_subprocess", _audit_1055_into_attempt)
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo_id, repo_type, filename, token, revision=None, cache_dir=None, force_download=False: "",
    )
    pub_1055, reused_1055 = camp._publish_or_reuse_olmo2_orig_evidence_cas(
        api=_SharedDirRaceApi(), tok="tok", work_dir=shared_w, eval_out_dir=shared_out, hold_solo_lock=True
    )
    assert reused_1055 is False and pub_1055["olmo2_replication_enabled"] is False
    # All 3 published remote files are 100% mutually consistent (`1,055` rows, `enabled=False`) despite shared_out overwrite!
    assert camp.verify_olmo2_orig_precondition_strict(
        race_state["llm_neo_stage2_2027/step2_corpora/olmo2_orig_precondition.json"],
        race_state[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json"],
        race_state[f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json"],
    ) is False

    # --- 4. Full 26-Run `phase_step2_analyze` & `phase_step2_extension_31004` Replays for `R12-3`, `R12-4`, `R12-6` ---
    monkeypatch.setattr(
        orch_r12,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_r12.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    r12_store: Dict[str, Any] = {}
    r12_bytes: Dict[str, bytes] = {}
    r12_rev = {"sha": "rev_r12_26run"}
    all_specs12 = build_step2_specs(include_olmo2=True)
    sched12 = build_dual_stream_gpu_schedule(all_specs12, num_cards=3)
    he_ids = [f"HumanEval/{i}" for i in range(164)]
    c6_cnts = orch_r12.CANONICAL_BENCHMARK_ITEM_COUNTS
    buf12 = io.BytesIO()
    with gzip.GzipFile(fileobj=buf12, mode="wb") as gzf:
        for bn in orch_r12.CORE6_BENCHMARK_NAMES:
            for idx in range(c6_cnts[bn]):
                iid = f"HumanEval/{idx}" if bn == "humaneval_plus" else f"{bn}_{idx}"
                gzf.write((json.dumps({"benchmark": bn, "id": iid, "correct": 1.0, "exec_status": "passed"}) + "\n").encode("utf-8"))
    ok_gz12 = buf12.getvalue()
    ok_benches12 = {bn: {"accuracy": 1.0, "n_items": c6_cnts[bn]} for bn in orch_r12.CORE6_BENCHMARK_NAMES}
    math_ids12 = [f"m1600_{i:04d}" for i in range(1600)]
    gsm_ids12 = [f"gsm8k_{i}" for i in range(1319)]

    def _populate_r12(*, t_math_hits: int = 700, kc_gsm_override: Optional[int] = None) -> None:
        r12_store.clear()
        r12_bytes.clear()
        r12_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        r12_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            }
        }
        r12_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "model_path": "Qwen/Qwen3-1.7B-Base",
            "peft_lora_dir": None,
            "bundle_dir_for_runtime": None,
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
                    }
                }
            },
        }
        for sp in all_specs12:
            if "_armKbare_" in sp.run_id:
                gh = 100
            elif "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                gh = kc_gsm_override if kc_gsm_override is not None else (496 if sp.seed in (31001, 31002) else 495)
            else:
                gh = 900
            mh = t_math_hits if ("_armT_" in sp.run_id and "qwen3" in sp.run_id) else 700
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r12_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id, "macro_avg": 1.0, "paired_file": pf_n, "benchmarks": ok_benches12
            }
            r12_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok_gz12
            r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "ids": math_ids12,
                "fair_first_answer_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-A1B2-{sp.seed}"}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-A1B2-{sp.seed}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": max(gh, 500) / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": gh / 1319.0,
                    "mmlu_raw_r0_acc": 1000 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1150 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": mh / 1600.0,
                            "self_terminated_accuracy": mh / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        },
                    },
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 88 / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 96 / 164.0},
                        }
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids12[i],
                    "first_answer_correct": (1.0 if i < max(gh, 500) else 0.0),
                    "final_natural_eos": (i < gh),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= gh),
                    "natural_eos_before_next_question": (i < gh),
                    "self_terminated_correct": (1.0 if i < gh else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1150 else 0.0)} for i in range(2000)]
                }
                r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 88 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids, "per_item_scores": [1.0 if i < 96 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched12.items():
            r12_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": bound12_r12,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        for sd in (31001, 31002):
            w_rid = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
            kc_rid = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
            kc_h1 = kc_gsm_override if kc_gsm_override is not None else 496
            w_h = 950
            r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w_rid}.json"] = {
                "run_id": w_rid,
                "weights_sha256": "f" * 64,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sd}", "uuid": f"GPU-A1B2-{sd}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": w_h / 1319.0,
                    "gsm8k_self_terminated_acc": w_h / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": 700 / 1600.0,
                            "self_terminated_accuracy": 700 / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        },
                    },
                    "five_bucket_position_kl_1c": {"scalar_kl_full_vocab": 0.15 * 0.875},
                },
            }
            r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{w_rid}.json"] = {
                "run_id": w_rid,
                "ids": math_ids12,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{w_rid}.json"] = [
                {
                    "id": gsm_ids12[i],
                    "first_answer_correct": (1.0 if i < w_h else 0.0),
                    "final_natural_eos": (i < 1200),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= 1200),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < w_h and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            r12_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"] = {
                "run_id": w_rid,
                "seed": sd,
                "kl_match_status": "matched",
                "probe_sha256": camp.CANONICAL_QWEN3_PROBE_SHA256,
                "source_kbare_run_id": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}",
                "source_kchat_run_id": kc_rid,
                "calibration_probe_ids": list(camp.CANONICAL_QWEN3_CALIBRATION_PROBE_IDS),
                "verification_probe_ids": list(camp.CANONICAL_QWEN3_VERIFICATION_PROBE_IDS),
                "kbare_calibration_kl": 0.200,
                "kbare_verification_kl": 0.200,
                "solver_result": {
                    "target_kl": 0.200,
                    "rel_tol": 0.005,
                    "converged_within_tol": True,
                    "converged_within_5pct": True,
                    "lambda_star": 0.875,
                    "achieved_calibration_kl": 0.199,
                    "relative_error": 0.005,
                },
                "lambda_star": 0.875,
                "kchat_lambda_verification_kl": 0.199,
                "verification_relative_error": 0.005,
                "verification_within_5pct": True,
                "w_lambda_gsm8k_natural_eos": 1200 / 1319.0,
                "w_lambda_gsm8k_self_terminated_acc": w_h / 1319.0,
                "kbare_gsm8k_self_terminated_acc": 100 / 1319.0,
                "self_terminated_advantage_over_kbare": (w_h - 100) / 1319.0,
                "exported_weights_sha256": "f" * 64,
                "dose_response_curve": (
                    [
                        {
                            "lambda": x,
                            "run_id": rid_d,
                            "scalar_kl": 0.15 * x,
                            "gsm8k_natural_eos_before_delim": (
                                1200 / 1319.0 if rid_d == w_rid else (kc_h1 / 1319.0 if rid_d == kc_rid else 1187 / 1319.0)
                            ),
                            "gsm8k_self_terminated_acc": (
                                (w_h / 1319.0) if rid_d == w_rid else ((kc_h1 / 1319.0) if rid_d == kc_rid else 950 / 1319.0)
                            ),
                            "heldout1600_fair_first_acc": 700 / 1600.0,
                        }
                        for x, rid_d in (
                            (0.0, "p2_qwen3_1p7b_armKchat_doselam0p0_s31001"),
                            (0.25, "p2_qwen3_1p7b_armKchat_doselam0p25_s31001"),
                            (0.50, "p2_qwen3_1p7b_armKchat_doselam0p5_s31001"),
                            (0.75, "p2_qwen3_1p7b_armKchat_doselam0p75_s31001"),
                            (0.875, w_rid),
                            (1.0, kc_rid),
                            (1.25, "p2_qwen3_1p7b_armKchat_doselam1p25_s31001"),
                        )
                    ]
                    if sd == 31001
                    else []
                ),
            }
        _inject_r9_mandatory_store_fields(
            r12_store,
            math_ids=math_ids12,
            gsm_ids=gsm_ids12,
            hq_sha="1" * 64,
            ha_sha="2" * 64,
            s31001_gpu_name="PRO6000_31001",
            s31001_gpu_uuid="GPU-A1B2-31001",
            bytes_dict=r12_bytes,
        )

    class _R12Api:
        def __init__(self) -> None:
            self._neo_inspected_repo_info = SimpleNamespace(sha=r12_rev["sha"], private=True)

        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha=r12_rev["sha"], private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            assert revision == r12_rev["sha"]
            return list(set(r12_store.keys()) | set(r12_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            assert parent_commit == r12_rev["sha"]
            for op in operations:
                r12_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    def _r12_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        out_f = cdir / filename.replace("/", "__")
        if filename in r12_bytes:
            out_f.write_bytes(r12_bytes[filename])
            return str(out_f)
        out_f.write_text(json.dumps(r12_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R12Api(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r12_dl)

    _populate_r12()
    syn12_ctrl = phase_step2_analyze(tmp_path / "r12_ctrl")
    assert syn12_ctrl["outcome_tree"]["outcome"] == "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping"

    # R12-3: Changing `gsm8k_495` gold from `"42"` to `"2"` (with `parsed="2"`) on `K_chat s31003` (`1,187 -> 1,188`) MUST fail closed!
    _populate_r12()
    kc3 = "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31003"
    r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kc3}.json"][495].update(
        {
            "parsed_first_answer": "2",
            "parsed_full_answer": "2",
            "gold": "2",
            "first_answer_correct": 1.0,
            "full_output_correct": 1.0,
            "finish_reason": "stop",
            "num_tokens": 16,
            "stop_reason": None,
            "final_token_id": 151643,
            "cap_exhausted": False,
            "final_natural_eos": True,
            "natural_eos_before_next_question": True,
            "self_terminated_correct": 1.0,
        }
    )
    bad_gmap_sha = _canonical_hash({r["id"]: r["gold"] for r in r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kc3}.json"]})
    r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3}.json"]["three_scores_summary"].update(
        {"gsm8k_first_answer_acc": 500 / 1319.0, "gsm8k_self_terminated_acc": 496 / 1319.0, "gsm8k_natural_eos_before_delim": 496 / 1319.0}
    )
    r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3}.json"]["gates"]["gsm8k_termination_1b"].update(
        {
            "gold_map_sha256": bad_gmap_sha,
            "first_answer_accuracy": 500 / 1319.0,
            "full_output_accuracy": 500 / 1319.0,
            "self_terminated_accuracy": 496 / 1319.0,
            "natural_eos_before_next_question_rate": 496 / 1319.0,
            "final_natural_eos_rate": 496 / 1319.0,
            "cap_exhaustion_rate": (1319 - 496) / 1319.0,
            "mean_tokens": sum(int(r["num_tokens"]) for r in r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kc3}.json"]) / 1319.0,
        }
    )
    with pytest.raises(RuntimeError, match="pinned canonical GSM8K answer-key digest|cross-arm GSM8K gold answer-key mismatch"):
        phase_step2_analyze(tmp_path / "r12_3_single_arm_gold_tamper")
    assert not (tmp_path / "r12_3_single_arm_gold_tamper" / "ALL_H200_DONE.json").exists()

    # R12-4: Appending impossible duplicate fourth measurement `(1.25, 0.190)` after `(1.25, 0.1899999999)` OR 2-point jump `[[0, 0], [0.9, 0.199]]` MUST fail closed!
    _populate_r12()
    w2_k = f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31002.json"
    r12_store[w2_k].update(
        {
            "lambda_star": 1.25,
            "kl_match_status": "matched",
            "preregistered_w_lambda_hypothesis_passed": True,
            "solver_result": {
                "target_kl": 0.200,
                "rel_tol": 0.005,
                "converged_within_tol": False,
                "converged_within_5pct": True,
                "lambda_star": 1.25,
                "achieved_calibration_kl": 0.190,
                "relative_error": 0.05,
                "iterations": 4,
                "search_trace": [[0.0, 0.0], [1.0, 0.150], [1.25, 0.1899999999], [1.25, 0.190]],
            },
        }
    )
    with pytest.raises(RuntimeError, match="impossible trailing/duplicate observations"):
        phase_step2_analyze(tmp_path / "r12_4_dup_upper_bound")

    _populate_r12()
    r12_store[w2_k].update(
        {
            "lambda_star": 0.90,
            "solver_result": {
                "target_kl": 0.200,
                "rel_tol": 0.005,
                "converged_within_tol": True,
                "converged_within_5pct": True,
                "lambda_star": 0.90,
                "achieved_calibration_kl": 0.199,
                "relative_error": 0.005,
                "iterations": 2,
                "search_trace": [[0.0, 0.0], [0.90, 0.199]],
            },
        }
    )
    with pytest.raises(RuntimeError, match="impossible solver trace at step 1"):
        phase_step2_analyze(tmp_path / "r12_4_two_point_jump")

    # R12-6: Conflicting GSM8K gold, contradictory Orig MMLU / K_chat HumanEval+ / Heldout self_term summaries, AND
    #        altered local `heldout_math_1600` cache (with refreshed local hashes) ALL fail closed BEFORE CAS!
    monkeypatch.setattr(camp, "_startup_preflight_banner", lambda *a, **k: {})
    monkeypatch.setattr(
        camp,
        "_collect_hardware_and_stack_provenance",
        lambda: {"assigned_physical_gpu": {"name": "PRO6000_EXT", "uuid": "GPU-EXT-1212"}, "gpus": [{"index": 0, "name": "PRO6000_EXT", "uuid": "GPU-EXT-1212"}]},
    )

    # R12-6A: `T - R = 40/1600` (`740` vs `700`) with `[396, 396, 395]` stopping (`1,187/3,957`) + conflicting gold `"2"` on `gsm8k_495`!
    _populate_r12(t_math_hits=740)
    syn_tr40_base = phase_step2_analyze(tmp_path / "r12_6_tr40_base")
    assert syn_tr40_base["eligible_for_one_time_31004_extension"] is False
    forged_syn_gold = json.loads(json.dumps(syn_tr40_base))
    forged_syn_gold["outcome_tree"]["Kchat_minus_Kbare_selfterm_gsm8k"]["diff"] = 1188 / 3957.0
    forged_syn_gold["outcome_tree"]["Kchat_minus_Kbare_selfterm_gsm8k"]["per_seed_diffs"] = [396 / 1319.0, 396 / 1319.0, 396 / 1319.0]
    forged_syn_gold["eligible_for_one_time_31004_extension"] = True
    r12_store[f"{STEP2_AUDIT_HF_DIR}/final_post_review_statistical_synthesis.json"] = forged_syn_gold
    r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kc3}.json"][495].update(
        {
            "parsed_first_answer": "2",
            "parsed_full_answer": "2",
            "gold": "2",
            "first_answer_correct": 1.0,
            "full_output_correct": 1.0,
            "finish_reason": "stop",
            "num_tokens": 16,
            "stop_reason": None,
            "final_token_id": 151643,
            "cap_exhausted": False,
            "final_natural_eos": True,
            "natural_eos_before_next_question": True,
            "self_terminated_correct": 1.0,
        }
    )
    r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3}.json"]["three_scores_summary"].update(
        {"gsm8k_first_answer_acc": 500 / 1319.0, "gsm8k_self_terminated_acc": 496 / 1319.0, "gsm8k_natural_eos_before_delim": 496 / 1319.0}
    )
    r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3}.json"]["gates"]["gsm8k_termination_1b"].update(
        {
            "gold_map_sha256": bad_gmap_sha,
            "first_answer_accuracy": 500 / 1319.0,
            "full_output_accuracy": 500 / 1319.0,
            "self_terminated_accuracy": 496 / 1319.0,
            "natural_eos_before_next_question_rate": 496 / 1319.0,
            "final_natural_eos_rate": 496 / 1319.0,
            "cap_exhaustion_rate": (1319 - 496) / 1319.0,
            "mean_tokens": sum(int(r["num_tokens"]) for r in r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kc3}.json"]) / 1319.0,
        }
    )
    with pytest.raises(RuntimeError, match="pinned canonical GSM8K answer-key digest|cross-arm GSM8K gold answer-key mismatch"):
        camp.phase_step2_extension_31004(tmp_path / "r12_6a_conflicting_gold_no_cas")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r12_store

    # Build a genuinely eligible 3-seed baseline (`t_math_hits=740`, `kc_gsm_override=800`) and test all 3 summary contradictions + tampered local Heldout cache!
    _populate_r12(t_math_hits=740, kc_gsm_override=800)
    syn_elig_12 = phase_step2_analyze(tmp_path / "r12_6_gen_elig")
    assert syn_elig_12["eligible_for_one_time_31004_extension"] is True

    # R12-6B: Contradictory Orig MMLU summary
    r12_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"]["three_scores_summary"]["mmlu_raw_r0_acc"] = 0.123
    with pytest.raises(RuntimeError, match="Orig MMLU raw paired records.*contradict Orig audit_metrics"):
        camp.phase_step2_extension_31004(tmp_path / "r12_6b_orig_mmlu")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r12_store

    # R12-6C: Contradictory K_chat HumanEval+ summary
    _populate_r12(t_math_hits=740, kc_gsm_override=800)
    _ = phase_step2_analyze(tmp_path / "r12_6_gen_elig_c")
    r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3}.json"]["gates"]["code_contract_grid_1e"]["humaneval_plus"][
        "plain_fewshot__no_early_stops__fence_ast_fair"
    ]["accuracy"] = 0.05
    with pytest.raises(RuntimeError, match="HumanEval\\+ .*paired records.*contradict audit_metrics"):
        camp.phase_step2_extension_31004(tmp_path / "r12_6c_kchat_he")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r12_store

    # R12-6D: Contradictory Heldout `self_terminated_accuracy` summary
    _populate_r12(t_math_hits=740, kc_gsm_override=800)
    _ = phase_step2_analyze(tmp_path / "r12_6_gen_elig_d")
    r12_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc3}.json"]["gates"]["math_heldout_1600"][
        "contract_fair_concise_boxed_eos_only"
    ]["self_terminated_accuracy"] = 0.01
    with pytest.raises(RuntimeError, match="Heldout self_terminated_accuracy summary mismatch|Heldout paired self_terminated mean contradicts"):
        camp.phase_step2_extension_31004(tmp_path / "r12_6d_held_st")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r12_store

    # R12-6E: Pre-populated altered local Heldout corpus (changed question + refreshed local manifest hashes) MUST fail closed BEFORE CAS!
    _populate_r12(t_math_hits=740, kc_gsm_override=800)
    _ = phase_step2_analyze(tmp_path / "r12_6_gen_elig_e")
    w_tampered_local = tmp_path / "r12_6e_local_held_tamper"
    loc_hd = w_tampered_local / "heldout_math_1600"
    loc_hd.mkdir(parents=True, exist_ok=True)
    altered_q_b = (
        "\n".join(json.dumps({"id": mid, "question": f"TAMPERED QUESTION {mid}"}) for mid in math_ids12) + "\n"
    ).encode("utf-8")
    orig_a_b = r12_bytes["llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_answers.jsonl"]
    (loc_hd / "math_heldout_1600_questions.jsonl").write_bytes(altered_q_b)
    (loc_hd / "math_heldout_1600_answers.jsonl").write_bytes(orig_a_b)
    loc_man = dict(r12_store["llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_manifest.json"])
    loc_man.pop("manifest_body_sha256", None)
    loc_man["questions_sha256"] = hashlib.sha256(altered_q_b).hexdigest()
    loc_man["manifest_body_sha256"] = _canonical_hash(loc_man)
    (loc_hd / "math_heldout_1600_manifest.json").write_text(json.dumps(loc_man), encoding="utf-8")
    with pytest.raises(RuntimeError, match="pre-existing local cached asset.*contradicts pinned remote"):
        camp.phase_step2_extension_31004(w_tampered_local)
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r12_store

    # --- 5. R12-7: Short false `teacher_finish_reason="length"` (`teacher_num_tokens=2011 < 2048`) rejected on cache AND fresh generation! ---
    w_r12_prep = tmp_path / "r12_7_prep"
    dc_r12 = w_r12_prep / "data_cache"
    raw_c_r12 = w_r12_prep / "raw_vllm_generations_cache"
    dc_r12.mkdir(parents=True)
    raw_c_r12.mkdir(parents=True)
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 2)
    src_2_12 = [
        {"id": "gsm8k_train_0", "domain": "math", "source": "gsm8k_train", "prompt": "Solve 0.", "response": "Step one " * 8 + "final 0", "teacher_finish_reason": "stop", "teacher_stop_reason": None, "teacher_num_tokens": 36},
        {"id": "openhermes_2_5_1", "domain": "general", "source": "openhermes_2_5", "prompt": "Explain 1.", "response": "General paragraph " * 8 + "end 1", "teacher_finish_reason": "stop", "teacher_stop_reason": None, "teacher_num_tokens": 36},
    ]
    for fn_p, dt_p, pt_p, gm_p, tf_p, rw_p in (
        ("qwen3_8b_10k.jsonl", "qwen3_8b_10k", None, "Qwen/Qwen3-8B", "qwen3", src_2_12),
        ("olmo2_7b_10k.jsonl", "olmo2_7b_10k", None, "allenai/OLMo-2-1124-7B-Instruct", "olmo2", src_2_12),
        ("qwen3_probe.jsonl", "qwen3_8b_10k", "qwen3_probe", "Qwen/Qwen3-8B", "qwen3", [{"id": "pr0", "prompt": "P", "response": "R"}]),
        ("olmo2_probe.jsonl", "olmo2_7b_10k", "olmo2_probe", "allenai/OLMo-2-1124-7B-Instruct", "olmo2", [{"id": "op0", "prompt": "P", "response": "R"}]),
    ):
        (dc_r12 / fn_p).write_text("\n".join(json.dumps(x) for x in rw_p) + "\n", encoding="utf-8")
        m_p12: Dict[str, Any] = {
            "dataset_tag": dt_p, "generator_model": gm_p, "tokenizer_family": tf_p,
            "num_examples": len(rw_p), "total_records": len(rw_p),
            "prompt_ids_sha256": _canonical_hash([x["id"] for x in rw_p]),
            "responses_sha256": _canonical_hash([x["response"] for x in rw_p]),
            "dataset_sha256": _canonical_hash(rw_p),
            "decoding_config": dict(FROZEN_TEACHER_DECODING_CONFIG),
        }
        if pt_p:
            m_p12["probe_tag"] = pt_p
        (dc_r12 / f"{fn_p}.meta.json").write_text(json.dumps(m_p12), encoding="utf-8")

    class _R12Tok(_DummyByteUTF8Tokenizer):
        def __init__(self, m_id: str = "") -> None:
            super().__init__()
            is_q = "qwen" in str(m_id).lower()
            self.eos_token_id = [151643, 151645] if is_q else 100257
            self._term_eos = 151645 if is_q else 100257
            self.chat_template = "{{ messages }}"

        def apply_chat_template(self, msgs: Any, tokenize: bool = False, add_generation_prompt: bool = True, **kw: Any) -> Any:
            txt = " ".join(str(m.get("content", "")) for m in msgs)
            if tokenize:
                b = super().encode(txt, add_special_tokens=False)
                return b if add_generation_prompt else (b + [self._term_eos])
            return txt

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda m_id="", *a, **k: _R12Tok(str(m_id)))
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda self, hf_id: SimpleNamespace(sha="a1b2c3d4" * 5))
    _ds12 = types.ModuleType("datasets")

    def _load_ds12(hf_id: str, subset: Any = None, split: str = "train", **kw: Any) -> List[Dict[str, Any]]:
        if "MATH-lighteval" in hf_id:
            return (
                [{"problem": f"M500 {i}.", "solution": "\\boxed{1}", "level": "Level 1", "type": "Algebra"} for i in range(500)]
                + [{"problem": f"Heldout {k} param_{k}.", "solution": f"\\boxed{{{k}}}", "level": "Level 2", "type": "Geometry"} for k in range(1700)]
            )
        if "gsm8k" in hf_id:
            return [{"question": f"Solve {i}.", "answer": "Step " * 6 + f"\n#### {i}"} for i in range(6)]
        return [
            {"conversations": [{"from": "human", "value": "Explain 1." if i == 1 else f"Topic {hf_id} {i}."}, {"from": "gpt", "value": "Clean nonmath " * 8 + f"end {i}."}]}
            for i in range(6)
        ]

    _ds12.load_dataset = _load_ds12  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", _ds12)
    monkeypatch.setattr(
        camp, "load_benchmark_suites_from_hf",
        lambda names=None: {"mmlu": [], "arc_challenge": [], "gsm8k": [], "math500": [{"id": f"m_{i}", "question": f"M500 {i}."} for i in range(500)], "humaneval_plus": [], "mbpp_plus": []},
    )

    real_sp12 = camp.subprocess.run
    seen_2011 = {"called": False}

    def _plant_false_length_2011(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, list) and "--_internal_vllm_worker" in cmd:
            in_p = Path(cmd[cmd.index("--worker_in") + 1])
            out_p = Path(cmd[cmd.index("--worker_out") + 1])
            mod_id = cmd[cmd.index("--worker_model") + 1]
            prompts_b = [json.loads(ln) for ln in in_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            # Exact Astra R12-7 payload: 2,010-byte UTF-8 response (2,010 tokens under _R12Tok), `teacher_num_tokens=2011`, `teacher_finish_reason="length"`!
            resp_2010 = "a" * 2010
            assert len(_R12Tok().encode(resp_2010, add_special_tokens=False)) == 2010
            bad_2011_rows = [
                {
                    **p_r,
                    "response": resp_2010,
                    "teacher_finish_reason": "length",
                    "teacher_stop_reason": None,
                    "teacher_num_tokens": 2011,
                }
                for p_r in prompts_b
            ]
            out_p.write_text("\n".join(json.dumps(x) for x in bad_2011_rows) + "\n", encoding="utf-8")
            eos_l12 = [151643, 151645] if "qwen" in mod_id.lower() else [100257]
            ord_sha = _canonical_hash(
                {
                    "model_id": mod_id,
                    "eos_id_set": eos_l12,
                    "decoding_config": FROZEN_TEACHER_DECODING_CONFIG,
                    "ordered_prompts": [{"id": str(p.get("id") or ""), "prompt": str(p.get("prompt") or "")} for p in prompts_b],
                }
            )
            (out_p.parent / f"{out_p.name}.auth.json").write_text(
                json.dumps(
                    {
                        "is_dry_run": False,
                        "model_id": mod_id,
                        "eos_id_set": eos_l12,
                        "decoding_config": FROZEN_TEACHER_DECODING_CONFIG,
                        "ordered_prompts_sha256": ord_sha,
                        "output_file_sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(),
                    }
                ),
                encoding="utf-8",
            )
            seen_2011["called"] = True
            return SimpleNamespace(returncode=0)
        return real_sp12(cmd, *a, **kw)

    monkeypatch.setattr(camp.subprocess, "run", _plant_false_length_2011)
    with pytest.raises(RuntimeError, match="failed input/model authentication"):
        camp.phase_prepare_step2_assets(w_r12_prep, dry_run_no_gpu=False)
    assert seen_2011["called"] is True
    monkeypatch.setattr(camp.subprocess, "run", real_sp12)
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 10000)


def test_29_round13_astra_all_blockers_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Exhaustive regression verification for every `Astra-6.3 @ ultra` Round-13 (`46_*`) finding (`R13-1..R13-7` + `§5.1, §5.2`):
      - `R13-1`: Scorer AND reader enforce strict two-branch EOS-only generation (`stop=None, max_tokens=2048`), rejecting
        external stop strings (`"\\nQuestion:"`), non-EOS integer `stop_reason=101`, early `"length"` (`num_tokens=16 < 2048`),
        `"length"` ending in native EOS, `num_tokens > 2048`, and float/string `num_tokens` coercion!
      - `R13-2`: Shared `verify_mcq_paired_and_audit_metrics_strict` across `phase_step2_analyze` and pre-CAS
        `phase_step2_extension_31004` rejects `semantic_agg_pred != argmax(semantic_mean_logprobs)`, forged
        `semantic_agg_correct`, cross-arm `orig_answer_idx` mismatch, and `gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000`
        contradictions BEFORE CAS!
      - `R13-3`: Arm-N trajectory cache & fresh vLLM authentication persist & verify `teacher_final_token_id` and
        `teacher_raw_stop_reason` against model `eos_id_set`, rejecting legacy caches without terminal token evidence,
        2,048-token non-EOS `"stop"`, and 2,048-token native-EOS `"length"`!
      - `R13-4` & `R13-5`: Shared `_stage_and_authenticate_step2_assets_from_pinned_rev` stages pinned assets into a private
        per-launch snapshot directory in BOTH `phase_step2_shard` and pre-CAS `phase_step2_extension_31004`, rejecting empty
        `{}` `.meta.json`, common-prompt `(id, prompt)` drift between `R` and `T`, and conflicting local caches BEFORE CAS,
        while synthesis reconciles trainer-recorded `dataset_sha256` & `probe_sha256` against `MATH-Heldout-1600`!
      - `R13-6`: `validate_w_lambda_report_strict` reconciles `calibration_non_mcq_tokens` + `verification_non_mcq_tokens`
        token-weighted KL against sidecar `historical_non_mcq_probe_kl_full_vocab` & `scalar_kl_full_vocab`, and enforces
        `Qwen/Qwen3-1.7B-Base` Orig identity (`peft_lora_dir=None, bundle_dir_for_runtime=None`) + `KL == 0.0` on `doselam0p0`!
      - `R13-7`, `§5.1`, & `§5.2`: `_pull_vaulted_bundle` verifies remote `vault_sha256.json` even on pre-cached local bundles;
        `_publish_or_reuse_olmo2_orig_evidence_cas` passes immutable `bytes` directly to `CommitOperationAdd`; and
        `audit_gsm8k_paired_orig_qwen3_1p7b_base.json` is unconditionally required in BOTH synthesis and `s31004` preflight!
    """
    import gzip
    import hashlib
    import io
    import sys
    import types
    from types import SimpleNamespace
    import huggingface_hub
    import transformers
    from safetensors.torch import save_file

    import neo_modern.orchestrator as orch_r13
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.contract_audit_eval import score_termination_intervention_records
    from neo_modern.data_pipeline import _canonical_hash
    from neo_modern.eval_harness import compute_model_dir_weights_sha256
    from neo_modern.step2_supervision_matrix import (
        FROZEN_TEACHER_DECODING_CONFIG,
        build_dual_stream_gpu_schedule,
        build_step2_specs,
    )
    from neo_modern.tools.run_post_review_campaign import (
        STEP1_AUDIT_HF_DIR,
        STEP2_AUDIT_HF_DIR,
        _pull_vaulted_bundle,
        phase_step2_analyze,
    )
    from neo_modern.tools.wave3_decisive_verification import (
        CANONICAL_QWEN3_DATASET_SHA256,
        CANONICAL_QWEN3_PROBE_SHA256,
        build_wave3_specs,
        expected_training_hash_for_wave3_spec,
    )

    repo_root = Path(__file__).resolve().parents[1]
    bound12_r13 = camp.verify_addendum3_preregistration_binding(repo_root / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    assert camp.EXPECTED_ADDENDUM3_VERSION == "addendum_3_v2.11_locked" and len(bound12_r13) == 12

    # --- 1. R13-1 Scorer-level strict EOS-only generation contract ---
    one_item = [{"id": "gsm8k_0", "question": "6*7?", "answer": "42"}]
    for bad_sc_gen in (
        {"text": "#### 42", "token_ids": [10] * 2049, "finish_reason": "length", "stop_reason": None},
        {"text": "#### 42", "token_ids": [10, 20], "finish_reason": "length", "stop_reason": None},
        {"text": "#### 42", "token_ids": [10] * 2047 + [100257], "finish_reason": "length", "stop_reason": None},
        {"text": "#### 42", "token_ids": [10, 20], "finish_reason": "stop", "stop_reason": "\nQuestion:"},
        {"text": "#### 42", "token_ids": [10, 101], "finish_reason": "stop", "stop_reason": 101},
        {"text": "#### 42", "token_ids": [10, 100257], "num_tokens": "2", "finish_reason": "stop", "stop_reason": None},
    ):
        with pytest.raises(ValueError):
            score_termination_intervention_records("gsm8k", one_item, [bad_sc_gen], eos_id_set={100257})

    # --- 2. R13-7 Cached local bundle MUST still verify remote `vault_sha256.json` + §5.1 immutable `bytes` CommitOperationAdd ---
    g3_sp = next(s for s in build_wave3_specs() if s.run_id == "w3_g3_qwen3_1p7b_skl_r64_fixedalpha16_lr2e-05_mb4_s42")
    g3_th = expected_training_hash_for_wave3_spec(g3_sp, dataset_sha256=CANONICAL_QWEN3_DATASET_SHA256)
    b_root13 = tmp_path / "r13_7_bundles"
    b_dir13 = b_root13 / g3_sp.run_id
    b_dir13.mkdir(parents=True)
    save_file({"q_proj.lora_A.weight": torch.ones(64, 16)}, str(b_dir13 / "adapter_weights.safetensors"))
    w_sha_meta13 = compute_model_dir_weights_sha256(b_dir13 / "adapter_weights.safetensors")
    raw_w_sha13 = hashlib.sha256((b_dir13 / "adapter_weights.safetensors").read_bytes()).hexdigest()
    from neo_modern.scaling import resolve_scaling_spec as _res_sc_t29

    _g3_sc29 = _res_sc_t29(
        g3_sp.parameterization,
        g3_sp.scaling_rule,
        lora_rank=g3_sp.lora_rank,
        ref_rank=g3_sp.ref_rank,
        ref_scaling=g3_sp.ref_scaling,
        init_lora_weights=g3_sp.init_lora_weights,
        target_modules=g3_sp.target_modules,
    )
    (b_dir13 / "adapter_meta.json").write_text(
        json.dumps(
            {
                "run_id": g3_sp.run_id,
                "is_lora": True,
                "weights_file": "adapter_weights.safetensors",
                "student_model": g3_sp.student_model,
                "parameterization": g3_sp.parameterization,
                "scaling_rule": g3_sp.scaling_rule,
                "lora_rank": g3_sp.lora_rank,
                "ref_rank": g3_sp.ref_rank,
                "ref_scaling": g3_sp.ref_scaling,
                "lora_alpha": float(_g3_sc29.lora_alpha),
                "scaling_s": float(_g3_sc29.expected_scaling),
                "init_lora_weights": g3_sp.init_lora_weights,
                "target_modules": g3_sp.target_modules,
                "weights_sha256": w_sha_meta13,
                "spec_hash": g3_sp.spec_hash,
                "training_hash": g3_th,
                "dataset_sha256": CANONICAL_QWEN3_DATASET_SHA256,
                "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
            }
        ),
        encoding="utf-8",
    )
    vsha_rel13 = f"llm_neo_stage2_2027/vaulted_step1_adapters/{g3_sp.run_id}/vault_sha256.json"
    vtar_rel13 = f"llm_neo_stage2_2027/vaulted_step1_adapters/{g3_sp.run_id}/adapter_bundle.tar.gz"
    vsha_payload = {"sha": "0" * 64}

    def _vsha_dl(
        repo_id: str,
        repo_type: str,
        filename: str,
        token: str,
        revision: Any = None,
        cache_dir: Any = None,
        force_download: bool = False,
    ) -> str:
        assert filename == vsha_rel13 and force_download is True
        p_v = tmp_path / "vsha_dl.json"
        p_v.write_text(json.dumps({"adapter_weights_sha256": vsha_payload["sha"]}), encoding="utf-8")
        return str(p_v)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _vsha_dl)
    # Missing remote `vault_sha256.json` on mandatory Gate-1A anchor -> fail closed even when pre-cached locally!
    with pytest.raises(ValueError, match="missing remote sidecar.*vault_sha256\\.json"):
        _pull_vaulted_bundle(g3_sp.run_id, b_root13, api=SimpleNamespace(), tok="tok", remote_files={vtar_rel13})
    # Mismatched remote `vault_sha256.json` on pre-cached local bundle -> fail closed!
    with pytest.raises(ValueError, match="Vault SHA-256 mismatch"):
        _pull_vaulted_bundle(g3_sp.run_id, b_root13, api=SimpleNamespace(), tok="tok", remote_files={vtar_rel13, vsha_rel13})
    # Matching remote `vault_sha256.json` -> succeeds!
    vsha_payload["sha"] = raw_w_sha13
    assert _pull_vaulted_bundle(g3_sp.run_id, b_root13, api=SimpleNamespace(), tok="tok", remote_files={vtar_rel13, vsha_rel13}) == b_dir13

    # §5.1: Verify `_publish_or_reuse_olmo2_orig_evidence_cas` passes raw `bytes` directly to `CommitOperationAdd`!
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"m_{i}": [4, 1] for i in range(2000)}))
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    seen_op_types: List[type] = []

    class _BytesCheckApi:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha="rev_b51", private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return []

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            for op in operations:
                seen_op_types.append(type(op.path_or_fileobj))

    gsm_1319_b = [{"id": f"gsm8k_{i}", "question": f"Q{i}?", "answer": "42"} for i in range(1319)]
    gens_1319_b = [
        {"text": "#### 42", "token_ids": ([10, 100257] if i < 1100 else ([10] * 2048)), "finish_reason": ("stop" if i < 1100 else "length"), "stop_reason": None, "text_token_reconciled": True}
        for i in range(1319)
    ]
    g_sum_b, g_rows_b = score_termination_intervention_records("gsm8k", gsm_1319_b, gens_1319_b, eos_id_set={100257})
    am_b = {
        "run_id": "orig_olmo2_0425_1b",
        "model_path": "allenai/OLMo-2-0425-1B",
        "peft_lora_dir": None,
        "bundle_dir_for_runtime": None,
        "protocol_hash": "proto_r13_bytes",
        "three_scores_summary": {
            "gsm8k_natural_eos_before_delim": g_sum_b["natural_eos_before_next_question_rate"],
            "gsm8k_first_answer_acc": g_sum_b["first_answer_accuracy"],
            "gsm8k_self_terminated_acc": g_sum_b["self_terminated_accuracy"],
        },
        "gates": {"gsm8k_termination_1b": g_sum_b},
    }

    def _emit_olmo_b(*a: Any, **kw: Any) -> Dict[str, Any]:
        od = Path(kw["out_dir"])
        od.mkdir(parents=True, exist_ok=True)
        (od / "audit_metrics_orig_olmo2_0425_1b.json").write_text(json.dumps(am_b), encoding="utf-8")
        (od / "audit_gsm8k_paired_orig_olmo2_0425_1b.json").write_text(json.dumps(g_rows_b), encoding="utf-8")
        return am_b

    monkeypatch.setattr(camp, "_run_three_score_audit_in_subprocess", _emit_olmo_b)
    camp._publish_or_reuse_olmo2_orig_evidence_cas(
        api=_BytesCheckApi(), tok="tok", work_dir=tmp_path / "b51_w", eval_out_dir=tmp_path / "b51_w" / "out", hold_solo_lock=False
    )
    assert len(seen_op_types) == 4 and all(t is bytes for t in seen_op_types)

    # --- 3. Full 26-Run Synthesis + `phase_step2_extension_31004` + `phase_step2_shard` Replays (`R13-1, R13-2, R13-4, R13-5, R13-6, §5.2`) ---
    monkeypatch.setattr(
        orch_r13,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_r13.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    r13_store: Dict[str, Any] = {}
    r13_bytes: Dict[str, bytes] = {}
    r13_rev = {"sha": "rev_r13_0001"}
    all_specs13 = build_step2_specs(include_olmo2=True)
    sched13 = build_dual_stream_gpu_schedule(all_specs13, num_cards=3)
    he_ids13 = [f"HumanEval/{i}" for i in range(164)]
    c6_cnts13 = orch_r13.CANONICAL_BENCHMARK_ITEM_COUNTS
    buf13 = io.BytesIO()
    with gzip.GzipFile(fileobj=buf13, mode="wb") as gzf13:
        for bn in orch_r13.CORE6_BENCHMARK_NAMES:
            for idx in range(c6_cnts13[bn]):
                iid = f"HumanEval/{idx}" if bn == "humaneval_plus" else f"{bn}_{idx}"
                gzf13.write((json.dumps({"benchmark": bn, "id": iid, "correct": 1.0, "exec_status": "passed"}) + "\n").encode("utf-8"))
    ok_gz13 = buf13.getvalue()
    ok_benches13 = {bn: {"accuracy": 1.0, "n_items": c6_cnts13[bn]} for bn in orch_r13.CORE6_BENCHMARK_NAMES}
    math_ids13 = [f"m1600_{i:04d}" for i in range(1600)]
    gsm_ids13 = [f"gsm8k_{i}" for i in range(1319)]

    def _populate_r13(*, t_math_hits: int = 740, kc_gsm_hits: int = 800) -> None:
        r13_store.clear()
        r13_bytes.clear()
        r13_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        r13_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids13, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids13, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            }
        }
        r13_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
                    }
                }
            },
        }
        for sp in all_specs13:
            gh = 100 if "_armKbare_" in sp.run_id else (kc_gsm_hits if ("_armKchat_" in sp.run_id and "qwen3" in sp.run_id) else 900)
            mh = t_math_hits if ("_armT_" in sp.run_id and "qwen3" in sp.run_id) else 700
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r13_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id, "macro_avg": 1.0, "paired_file": pf_n, "benchmarks": ok_benches13
            }
            r13_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok_gz13
            r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "ids": math_ids13,
                "fair_first_answer_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-R13-{sp.seed}"}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-R13-{sp.seed}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": max(gh, 500) / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": gh / 1319.0,
                    "mmlu_raw_r0_acc": 1000 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1150 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": mh / 1600.0,
                            "self_terminated_accuracy": mh / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        },
                    },
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 88 / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 96 / 164.0},
                        }
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids13[i],
                    "first_answer_correct": (1.0 if i < max(gh, 500) else 0.0),
                    "final_natural_eos": (i < gh),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= gh),
                    "natural_eos_before_next_question": (i < gh),
                    "self_terminated_correct": (1.0 if i < gh else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1150 else 0.0)} for i in range(2000)]
                }
                r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids13, "per_item_scores": [1.0 if i < 88 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids13, "per_item_scores": [1.0 if i < 96 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched13.items():
            r13_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": bound12_r13,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        for sd in (31001, 31002):
            w_rid = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
            kc_rid = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
            w_h = 950
            r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w_rid}.json"] = {
                "run_id": w_rid,
                "weights_sha256": "f" * 64,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sd}", "uuid": f"GPU-R13-{sd}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": w_h / 1319.0,
                    "gsm8k_self_terminated_acc": w_h / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": 700 / 1600.0,
                            "self_terminated_accuracy": 700 / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        },
                    },
                    "five_bucket_position_kl_1c": {"scalar_kl_full_vocab": 0.199},
                },
            }
            r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{w_rid}.json"] = {
                "run_id": w_rid,
                "ids": math_ids13,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{w_rid}.json"] = [
                {
                    "id": gsm_ids13[i],
                    "first_answer_correct": (1.0 if i < w_h else 0.0),
                    "final_natural_eos": (i < 1200),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= 1200),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < w_h and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            r13_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"] = {
                "run_id": w_rid,
                "seed": sd,
                "kl_match_status": "matched",
                "probe_sha256": camp.CANONICAL_QWEN3_PROBE_SHA256,
                "source_kbare_run_id": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}",
                "source_kchat_run_id": kc_rid,
                "calibration_probe_ids": list(camp.CANONICAL_QWEN3_CALIBRATION_PROBE_IDS),
                "verification_probe_ids": list(camp.CANONICAL_QWEN3_VERIFICATION_PROBE_IDS),
                "kbare_calibration_kl": 0.200,
                "kbare_verification_kl": 0.200,
                "solver_result": {
                    "target_kl": 0.200,
                    "rel_tol": 0.005,
                    "converged_within_tol": True,
                    "converged_within_5pct": True,
                    "lambda_star": 0.875,
                    "achieved_calibration_kl": 0.199,
                    "relative_error": 0.005,
                    "iterations": 3,
                    "search_trace": [[0.0, 0.0], [1.0, 0.22742857], [0.875, 0.199]],
                },
                "lambda_star": 0.875,
                "kchat_lambda_verification_kl": 0.199,
                "verification_relative_error": 0.005,
                "verification_within_5pct": True,
                "w_lambda_gsm8k_natural_eos": 1200 / 1319.0,
                "w_lambda_gsm8k_self_terminated_acc": w_h / 1319.0,
                "kbare_gsm8k_self_terminated_acc": 100 / 1319.0,
                "self_terminated_advantage_over_kbare": (w_h - 100) / 1319.0,
                "preregistered_w_lambda_hypothesis_passed": True,
                "exported_weights_sha256": "f" * 64,
                "dose_response_curve": (
                    [
                        {
                            "lambda": lv,
                            "run_id": (
                                w_rid
                                if lv == 0.875
                                else (kc_rid if lv == 1.0 else f"p2_qwen3_1p7b_armKchat_doselam{str(lv).replace('.', 'p')}_s31001")
                            ),
                            "scalar_kl": 0.15 * lv,
                            "gsm8k_natural_eos_before_delim": (1200 / 1319.0 if lv == 0.875 else (kc_gsm_hits / 1319.0 if lv == 1.0 else 0.90)),
                            "gsm8k_self_terminated_acc": (w_h / 1319.0 if lv == 0.875 else (kc_gsm_hits / 1319.0 if lv == 1.0 else 0.72)),
                            "heldout1600_fair_first_acc": 700 / 1600.0,
                        }
                        for lv in (0.0, 0.25, 0.5, 0.75, 0.875, 1.0, 1.25)
                    ]
                    if sd == 31001
                    else []
                ),
            }
        _inject_r9_mandatory_store_fields(
            r13_store,
            math_ids=math_ids13,
            gsm_ids=gsm_ids13,
            hq_sha="1" * 64,
            ha_sha="2" * 64,
            s31001_gpu_name="PRO6000_31001",
            s31001_gpu_uuid="GPU-R13-31001",
            bytes_dict=r13_bytes,
        )

    class _R13Api:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha=r13_rev["sha"], private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            assert revision == r13_rev["sha"]
            return list(set(r13_store.keys()) | set(r13_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            for op in operations:
                raw_txt = (
                    op.path_or_fileobj.decode("utf-8")
                    if isinstance(op.path_or_fileobj, (bytes, bytearray))
                    else Path(op.path_or_fileobj).read_text(encoding="utf-8")
                )
                r13_store[op.path_in_repo] = json.loads(raw_txt)

    def _r13_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        assert revision == r13_rev["sha"] and force_download is True and cache_dir is not None
        out_f = Path(cache_dir) / filename.replace("/", "__")
        if filename in r13_bytes:
            out_f.write_bytes(r13_bytes[filename])
            return str(out_f)
        if filename not in r13_store:
            raise FileNotFoundError(filename)
        out_f.write_text(json.dumps(r13_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R13Api(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r13_dl)
    monkeypatch.setattr(camp, "_startup_preflight_banner", lambda *a, **k: {})
    monkeypatch.setattr(
        camp,
        "_collect_hardware_and_stack_provenance",
        lambda: {"assigned_physical_gpu": {"name": "PRO6000_EXT", "uuid": "GPU-EXT-1313"}, "gpus": [{"index": 0, "name": "PRO6000_EXT", "uuid": "GPU-EXT-1313"}]},
    )

    _populate_r13()
    syn_ok_13 = phase_step2_analyze(tmp_path / "r13_baseline_ok")
    assert syn_ok_13["eligible_for_one_time_31004_extension"] is True

    # R13-1 Reader checks: external stop string `"\nQuestion:"`, non-EOS `stop_reason=101`, early `"length"` (`num_tokens=16`), AND native-EOS `"length"` ALL fail closed!
    kb1_id = "p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s31001"
    for bad_r13_1_patch, err_pat1 in (
        ({"finish_reason": "stop", "stop_reason": "\nQuestion:", "final_token_id": 10, "num_tokens": 16, "cap_exhausted": False, "final_natural_eos": False}, "external or non-integer stop_reason"),
        ({"finish_reason": "stop", "stop_reason": 101, "final_token_id": 101, "num_tokens": 16, "cap_exhausted": False, "final_natural_eos": False}, "non-EOS stop_reason=101"),
        ({"finish_reason": "length", "stop_reason": None, "final_token_id": 10, "num_tokens": 16, "cap_exhausted": True, "final_natural_eos": False}, "num_tokens=16 != max_tokens=2048"),
        ({"finish_reason": "length", "stop_reason": None, "final_token_id": 151643, "num_tokens": 2048, "cap_exhausted": True, "final_natural_eos": False}, "native EOS final_token_id=151643"),
    ):
        _populate_r13()
        r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kb1_id}.json"][100].update(bad_r13_1_patch)
        with pytest.raises(RuntimeError, match=err_pat1):
            phase_step2_analyze(tmp_path / f"r13_1_{abs(hash(err_pat1))}")

    # R13-2: Forged `semantic_agg_correct` contradicting `argmax(semantic_mean_logprobs)` AND cross-arm `orig_answer_idx` mismatch fail closed in BOTH synthesis & pre-CAS s31004!
    kc1_id = "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001"
    _populate_r13()
    _ = phase_step2_analyze(tmp_path / "r13_2_seed_elig")
    r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{kc1_id}.json"]["mmlu_strat2000"][0]["semantic_mean_logprobs"] = [-0.1, -3.0, -3.0, -3.0]
    with pytest.raises(RuntimeError, match="semantic_agg_pred=1 != argmax\\(semantic_mean_logprobs\\)=0"):
        phase_step2_analyze(tmp_path / "r13_2_bad_argmax_syn")
    with pytest.raises(RuntimeError, match="semantic_agg_pred=1 != argmax\\(semantic_mean_logprobs\\)=0"):
        camp.phase_step2_extension_31004(tmp_path / "r13_2_bad_argmax_ext")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r13_store

    _populate_r13()
    _ = phase_step2_analyze(tmp_path / "r13_2_ans_elig")
    r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{kc1_id}.json"]["mmlu_strat2000"][0].update(
        {
            "orig_answer_idx": 2,
            "raw_r0_pred_slot": 2,
            "per_rotation_pred_orig_idx": [2, 2, 2, 2],
            "per_rotation_semantic_logprobs": [[-2.5, -2.5, -0.2, -2.5]] * 4,
            "semantic_agg_pred": 2,
            "semantic_mean_logprobs": [-2.5, -2.5, -0.2, -2.5],
        }
    )
    with pytest.raises(RuntimeError, match="cross-arm MMLU \\(k, orig_answer_idx\\) mismatch"):
        camp.phase_step2_extension_31004(tmp_path / "r13_2_ans_mismatch_ext")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r13_store

    # R13-4 & R13-5: Empty `{}` `.meta.json`, common-prompt `R != T` mismatch, AND `training_hardware_and_stack.dataset_sha256` mismatch ALL fail closed BEFORE CAS!
    _populate_r13()
    _ = phase_step2_analyze(tmp_path / "r13_4_meta_elig")
    r13_bytes["llm_neo_stage2_2027/step2_corpora/qwen3_step2_teacher_t.jsonl.meta.json"] = b"{}\n"
    with pytest.raises(ValueError, match="Empty or invalid sidecar"):
        camp.phase_step2_extension_31004(tmp_path / "r13_4_empty_meta_no_cas")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r13_store

    _populate_r13()
    _ = phase_step2_analyze(tmp_path / "r13_4_prompt_elig")
    bad_t_rows = [{"id": f"qp_{i}", "domain": "general", "prompt": ("TAMPERED PROMPT 0" if i == 0 else f"Qwen prompt {i}"), "response": f"Qwen teacher trajectory {i}"} for i in range(10000)]
    bad_t_b = ("\n".join(json.dumps(r, separators=(",", ":")) for r in bad_t_rows) + "\n").encode("utf-8")
    bad_t_sha = hashlib.sha256(bad_t_b).hexdigest()
    bad_t_meta = {
        "dataset_tag": "qwen3_step2_teacher_t",
        "generator_model": "Qwen/Qwen3-8B",
        "tokenizer_family": "qwen3",
        "num_examples": 10000,
        "total_records": 10000,
        "prompt_ids_sha256": _canonical_hash([r["id"] for r in bad_t_rows]),
        "responses_sha256": _canonical_hash([r["response"] for r in bad_t_rows]),
        "dataset_sha256": _canonical_hash(bad_t_rows),
        "teacher_decoding_config": dict(FROZEN_TEACHER_DECODING_CONFIG),
    }
    r13_bytes["llm_neo_stage2_2027/step2_corpora/qwen3_step2_teacher_t.jsonl"] = bad_t_b
    r13_bytes["llm_neo_stage2_2027/step2_corpora/qwen3_step2_teacher_t.jsonl.meta.json"] = (json.dumps(bad_t_meta) + "\n").encode("utf-8")
    hm_mut = json.loads(json.dumps(r13_store["llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_manifest.json"]))
    hm_mut.pop("manifest_body_sha256", None)
    hm_mut["audited_corpus_and_probe_sha256"]["qwen3_step2_teacher_t.jsonl"] = bad_t_sha
    hm_mut["manifest_body_sha256"] = _canonical_hash(hm_mut)
    r13_store["llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_manifest.json"] = hm_mut
    for _k_am, _v_am in r13_store.items():
        if "/audit_metrics_p2_qwen3_" in _k_am and isinstance(_v_am, dict) and isinstance(_v_am.get("training_hardware_and_stack"), dict):
            if "_armR_" not in _k_am and "_armN_" not in _k_am:
                _v_am["training_hardware_and_stack"]["dataset_sha256"] = bad_t_sha
    with pytest.raises(RuntimeError, match="paired common-prompt contract violated"):
        camp.phase_step2_extension_31004(tmp_path / "r13_4_prompt_drift_no_cas")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r13_store

    # R13-5: Mismatched `training_hardware_and_stack.dataset_sha256` vs `audited_corpus_and_probe_sha256` fails closed in synthesis!
    _populate_r13()
    r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1_id}.json"]["training_hardware_and_stack"]["dataset_sha256"] = "e" * 64
    with pytest.raises(RuntimeError, match="dataset_sha256.*!= pinned audited"):
        phase_step2_analyze(tmp_path / "r13_5_train_ds_sha_mismatch")

    # R13-6: `ach_cal=0.199, kc_ver=0.199` with `sidecar KL = 0.0` AND `doselam0p0` with teacher model or non-zero KL BOTH fail closed!
    _populate_r13()
    w1_id = "p2_qwen3_1p7b_armKchat_klmatched_wlam_s31001"
    r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w1_id}.json"]["gates"]["five_bucket_position_kl_1c"]["scalar_kl_full_vocab"] = 0.0
    for _dp0 in r13_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]["dose_response_curve"]:
        if _dp0["run_id"] == w1_id:
            _dp0["scalar_kl"] = 0.0
    with pytest.raises(RuntimeError, match="physically smaller than non-MCQ probe KL mass|contradicts token-weighted|contradicts 5-bucket mass"):
        phase_step2_analyze(tmp_path / "r13_6_zero_sidecar_kl")

    _populate_r13()
    d0_id = "p2_qwen3_1p7b_armKchat_doselam0p0_s31001"
    r13_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{d0_id}.json"]["model_path"] = "Qwen/Qwen3-8B"
    with pytest.raises(RuntimeError, match="model_path='Qwen/Qwen3-8B' != expected base checkpoint 'Qwen/Qwen3-1.7B-Base'"):
        phase_step2_analyze(tmp_path / "r13_6_d0_wrong_model")

    # §5.2: Missing `audit_gsm8k_paired_orig_qwen3_1p7b_base.json` fails closed in BOTH synthesis and pre-CAS s31004!
    _populate_r13()
    _ = phase_step2_analyze(tmp_path / "r13_52_elig")
    r13_store.pop(f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_qwen3_1p7b_base.json")
    with pytest.raises(RuntimeError, match="audit_gsm8k_paired_orig_qwen3_1p7b_base\\.json"):
        phase_step2_analyze(tmp_path / "r13_52_missing_orig_gsm_syn")
    with pytest.raises(RuntimeError, match="audit_gsm8k_paired_orig_qwen3_1p7b_base\\.json"):
        camp.phase_step2_extension_31004(tmp_path / "r13_52_missing_orig_gsm_ext")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r13_store

    # --- 4. R13-3: Arm-N cache & fresh generation reject 2,048-token non-EOS `"stop"` AND legacy rows missing `teacher_final_token_id` ---
    w_r13_prep = tmp_path / "r13_3_prep"
    dc_r13 = w_r13_prep / "data_cache"
    raw_c_r13 = w_r13_prep / "raw_vllm_generations_cache"
    dc_r13.mkdir(parents=True)
    raw_c_r13.mkdir(parents=True)
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 2)
    src_2_13 = [
        {"id": "gsm8k_train_0", "domain": "math", "source": "gsm8k_train", "prompt": "Solve 0.", "response": "Step one " * 8 + "final 0", "teacher_finish_reason": "stop", "teacher_stop_reason": None, "teacher_num_tokens": 36},
        {"id": "openhermes_2_5_1", "domain": "general", "source": "openhermes_2_5", "prompt": "Explain 1.", "response": "General paragraph " * 8 + "end 1", "teacher_finish_reason": "stop", "teacher_stop_reason": None, "teacher_num_tokens": 36},
    ]
    for fn_p, dt_p, pt_p, gm_p, tf_p, rw_p in (
        ("qwen3_8b_10k.jsonl", "qwen3_8b_10k", None, "Qwen/Qwen3-8B", "qwen3", src_2_13),
        ("olmo2_7b_10k.jsonl", "olmo2_7b_10k", None, "allenai/OLMo-2-1124-7B-Instruct", "olmo2", src_2_13),
        ("qwen3_probe.jsonl", "qwen3_8b_10k", "qwen3_probe", "Qwen/Qwen3-8B", "qwen3", [{"id": "pr0", "prompt": "P", "response": "R"}]),
        ("olmo2_probe.jsonl", "olmo2_7b_10k", "olmo2_probe", "allenai/OLMo-2-1124-7B-Instruct", "olmo2", [{"id": "op0", "prompt": "P", "response": "R"}]),
    ):
        (dc_r13 / fn_p).write_text("\n".join(json.dumps(x) for x in rw_p) + "\n", encoding="utf-8")
        m_p13: Dict[str, Any] = {
            "dataset_tag": dt_p, "generator_model": gm_p, "tokenizer_family": tf_p,
            "num_examples": len(rw_p), "total_records": len(rw_p),
            "prompt_ids_sha256": _canonical_hash([x["id"] for x in rw_p]),
            "responses_sha256": _canonical_hash([x["response"] for x in rw_p]),
            "dataset_sha256": _canonical_hash(rw_p),
            "decoding_config": dict(FROZEN_TEACHER_DECODING_CONFIG),
        }
        if pt_p:
            m_p13["probe_tag"] = pt_p
        (dc_r13 / f"{fn_p}.meta.json").write_text(json.dumps(m_p13), encoding="utf-8")

    class _R13Tok(_DummyByteUTF8Tokenizer):
        def __init__(self, eos_ids: Any = 100257) -> None:
            super().__init__()
            self.eos_token_id = eos_ids
            self.chat_template = "{{ messages }}"

        def apply_chat_template(self, msgs: Any, tokenize: bool = False, add_generation_prompt: bool = True, **kw: Any) -> Any:
            txt = " ".join(str(m.get("content", "")) for m in msgs)
            if tokenize:
                b = super().encode(txt, add_special_tokens=False)
                tail_eos = 151645 if isinstance(self.eos_token_id, list) else int(self.eos_token_id)
                return b if add_generation_prompt else (b + [tail_eos])
            return txt

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda m_id, *a, **k: _R13Tok([151643, 151645] if "qwen" in str(m_id).lower() else 100257),
    )
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda self, hf_id: SimpleNamespace(sha="a1b2c3d4" * 5))
    _ds13 = types.ModuleType("datasets")

    def _load_ds13(hf_id: str, subset: Any = None, split: str = "train", **kw: Any) -> List[Dict[str, Any]]:
        if "MATH-lighteval" in hf_id:
            return (
                [{"problem": f"M500 {i}.", "solution": "\\boxed{1}", "level": "Level 1", "type": "Algebra"} for i in range(500)]
                + [{"problem": f"Heldout {k} param_{k}.", "solution": f"\\boxed{{{k}}}", "level": "Level 2", "type": "Geometry"} for k in range(1700)]
            )
        if "gsm8k" in hf_id:
            return [{"question": f"Solve {i}.", "answer": "Step " * 6 + f"\n#### {i}"} for i in range(6)]
        return [
            {"conversations": [{"from": "human", "value": "Explain 1." if i == 1 else f"Topic {hf_id} {i}."}, {"from": "gpt", "value": "Clean nonmath " * 8 + f"end {i}."}]}
            for i in range(6)
        ]

    _ds13.load_dataset = _load_ds13  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", _ds13)
    monkeypatch.setattr(
        camp, "load_benchmark_suites_from_hf",
        lambda names=None: {"mmlu": [], "arc_challenge": [], "gsm8k": [], "math500": [{"id": f"m_{i}", "question": f"M500 {i}."} for i in range(500)], "humaneval_plus": [], "mbpp_plus": []},
    )
    monkeypatch.setattr(
        camp,
        "_get_private_hf_api",
        lambda: (SimpleNamespace(repo_info=lambda *a, **k: SimpleNamespace(sha="rev_p13", private=True), list_repo_files=lambda *a, **k: []), "tok"),
    )

    real_sp13 = camp.subprocess.run
    seen_non_eos_stop = {"called": False}

    def _plant_non_eos_stop_2048(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, list) and "--_internal_vllm_worker" in cmd:
            in_p = Path(cmd[cmd.index("--worker_in") + 1])
            out_p = Path(cmd[cmd.index("--worker_out") + 1])
            prompts_b = [json.loads(ln) for ln in in_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            # Exact Astra R13-3 counterexample: 2,048-token completion ending in non-EOS token `101 != 100257` marked `teacher_finish_reason="stop"`!
            bad_rows_13 = [
                {
                    **p_r,
                    "response": "a" * 2048,
                    "teacher_finish_reason": "stop",
                    "teacher_stop_reason": None,
                    "teacher_raw_stop_reason": None,
                    "teacher_final_token_id": 101,
                    "teacher_num_tokens": 2048,
                }
                for p_r in prompts_b
            ]
            out_p.write_text("\n".join(json.dumps(x) for x in bad_rows_13) + "\n", encoding="utf-8")
            seen_non_eos_stop["called"] = True
            return SimpleNamespace(returncode=0)
        return real_sp13(cmd, *a, **kw)

    monkeypatch.setattr(camp.subprocess, "run", _plant_non_eos_stop_2048)
    with pytest.raises(RuntimeError, match="failed input/model authentication"):
        camp.phase_prepare_step2_assets(w_r13_prep, dry_run_no_gpu=False)
    assert seen_non_eos_stop["called"] is True
    monkeypatch.setattr(camp.subprocess, "run", real_sp13)
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 10000)


def test_30_round14_dual_all_blockers_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Comprehensive closure verification for ALL `Astra-6.3 @ ultra` (`47_*`) AND `Opus-5.5 @ high` (`48_*`) Round-14 items:
      1. `Opus R14-1/R14-6` + `Astra R14-1A/1B`:
         - `_vllm_generate_multi_batches` normalizes exact cap-token (`2,048`) native-EOS `"length"` -> `"stop"` (`raw_finish_reason="length"`),
           and computes safe `max_model_len` (`8192` on Qwen3 `max_position_embeddings=32768`, `4096` on OLMo-2 `4096`, failing closed if prompt+cap > max_pos);
         - `score_termination_intervention_records` requires non-empty `eos_id_set`, rejects interior native EOS in `token_ids[:-1]`,
           and rejects 1-token native-EOS completions carrying non-empty content text / parsed answers;
         - `verify_gsm8k_paired_and_audit_metrics_strict` rejects `num_tokens=1, finish_reason="stop"` carrying answers/correctness AND `has_interior_eos=True`.
      2. `Astra R14-2A & R14-2B`:
         - Unpatched `CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256` (`06b04dd98152fbc036362b18a7d595577bc57589915f31bc640f9a692c7fa820`)
           rejects forged uniform `orig_answer_idx = 0`;
         - Rejects impossible rotation-0 vs `cyclic_mean_correct` combinations (`raw_r0_correct=0, cyclic_mean_correct=1.0` and `raw_r0_correct=1, cyclic_mean_correct=0.0`)
           and mismatched `gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000.cyclic_mean_accuracy`.
      3. `Opus R14-2` + `Astra R14-3A & R14-3B`:
         - `tokenize_and_validate_sft_examples` rejects `teacher_finish_reason="length"` re-encoding with trailing `eos_id`;
         - Qwen3 teachers unconditionally require `{151643, 151645}` and OLMo-2 teachers require `{100257}`;
         - `"length"` completions containing literal `<|endoftext|>`/`<|im_end|>` or re-encoded `t_eos` fail closed,
           while 1 empty/`<think>` row in a 20-row spare batch (`95% >= 90%`) is cleanly filtered!
      4. `Opus R14-5` + `Astra R14-4A/4B` + Direct `phase_step2_shard` Execution (`Astra §2.2` & `§5.3`):
         - `_stage_and_authenticate_step2_assets_from_pinned_rev` writes strictly to private `snap_root` (zero shared-cache race),
           rejects null/non-string `(id, prompt, response)`, and enforces `CANONICAL_QWEN3_PROBE_SHA256`;
         - Direct `phase_step2_shard` execution succeeds with authenticated `staged["ds_sha_by_tag"]` + P0/sidecar `weights_sha256` reconciliation,
           and fails closed on P0 vs sidecar `weights_sha256` mismatch!
      5. `Astra R14-5A/5B` & `§5.3`:
         - Pre-CAS `phase_step2_extension_31004` wipes an incomplete local `runs_step2_ext31004` bundle carrying `{}` `TRAIN_DONE.json`
           (instead of burning the one-time CAS lock!), and rejects P0 vs sidecar `weights_sha256` mismatch on `K_bare s31003` BEFORE CAS and in synthesis!
      6. `Opus R14-3` + `Astra R14-6A/6B/6C`:
         - `validate_w_lambda_report_strict` rejects `search_trace=[[0.0, 0.199]]`, `lambda_star=0` with positive KL,
           `K_bare` probe KL mismatch, missing MCQ tokens / 5-bucket mass mismatch, and `doselam0p0` missing `bundle_dir_for_runtime` or non-zero bucket/historical KL.
      7. `Opus R14-4` + `Astra R14-7A/7B`:
         - `_pull_vaulted_bundle` rejects `8x` `ref_rank: 8 -> 64, lora_alpha: 16 -> 128, scaling_s: 0.25 -> 2.0` metadata tamper on `w3_g3_*_fixedalpha16_*`,
           verifies fallback remote `TRAIN_DONE.json` `weights_sha256` when `vault_sha256.json` is absent, and pins `revision=inspected_rev, force_download=True`.
    """
    import gzip
    import hashlib
    import io
    import sys
    import types
    from types import SimpleNamespace
    import huggingface_hub
    import transformers
    from safetensors.torch import save_file

    import neo_modern.contract_audit_eval as cae
    import neo_modern.orchestrator as orch_r14
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.data_pipeline import _canonical_hash
    from neo_modern.eval_harness import compute_model_dir_weights_sha256
    from neo_modern.scaling import resolve_scaling_spec
    from neo_modern.step2_supervision_matrix import (
        FROZEN_TEACHER_DECODING_CONFIG,
        build_dual_stream_gpu_schedule,
        build_step2_extension_31004_specs,
        build_step2_specs,
    )
    from neo_modern.tools.run_post_review_campaign import STEP1_AUDIT_HF_DIR, STEP2_AUDIT_HF_DIR
    from neo_modern.tools.wave3_decisive_verification import (
        CANONICAL_QWEN3_DATASET_SHA256,
        CANONICAL_QWEN3_PROBE_SHA256,
        build_wave3_specs,
        expected_training_hash_for_wave3_spec,
    )
    from neo_modern.train_kd import tokenize_and_validate_sft_examples

    repo_root = Path(__file__).resolve().parents[1]
    assert camp.EXPECTED_ADDENDUM3_VERSION == "addendum_3_v2.11_locked"
    assert camp.CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256 == "06b04dd98152fbc036362b18a7d595577bc57589915f31bc640f9a692c7fa820"
    assert camp.CANONICAL_QWEN3_PROBE_SHA256 == "e1d7ccb2723d2ef8c5ebfe7e885ce370af5c1c193db86345772fce219ad891a5"
    bound12_r14 = camp.verify_addendum3_preregistration_binding(repo_root / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    assert len(bound12_r14) == 12

    # --- 1. Opus R14-1/R14-6 + Astra R14-1A/1B: Producer cap-EOS normalization, max_model_len safety, & scorer/reader EOS checks ---
    seen_llm_kwargs: List[Dict[str, Any]] = []

    class _MockVllmComp:
        def __init__(self, text: str, tids: List[int], fin: str, sr: Any = None) -> None:
            self.text = text
            self.token_ids = tids
            self.finish_reason = fin
            self.stop_reason = sr

    class _MockVllmLLM:
        def __init__(self, **kw: Any) -> None:
            self._model = str(kw.get("model", ""))
            seen_llm_kwargs.append(dict(kw))

        def generate(self, prompts_in: Any, sp: Any, lora_request: Any = None) -> List[Any]:
            # Boundary case: exact 2,048 tokens ending in native EOS where vLLM reported finish_reason="length"!
            _eos_m = 100257 if "olmo" in self._model.lower() else 151643
            _txt_m = "#### 42" + (" " * (2047 - 7))
            _tids_m = [b + 4 for b in _txt_m.encode("utf-8")] + [_eos_m]
            return [SimpleNamespace(outputs=[_MockVllmComp(_txt_m, _tids_m, "length", None)]) for _ in prompts_in]

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = _MockVllmLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    q_tok_mock = _DummyByteUTF8Tokenizer()
    q_tok_mock.eos_token_id = 151643  # type: ignore[assignment]
    olmo_tok_mock = _DummyByteUTF8Tokenizer()
    olmo_tok_mock.eos_token_id = 100257  # type: ignore[assignment]
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda mp, *a, **k: SimpleNamespace(max_position_embeddings=(4096 if "olmo" in str(mp).lower() else 32768)),
    )
    cap_outs = cae._vllm_generate_multi_batches(
        "Qwen/Qwen3-1.7B-Base",
        [{"tag": "gsm", "prompts": ["Question: 6*7?\nAnswer:"], "max_tokens": 2048, "stop_sequences": None}],
        tokenizer=q_tok_mock,
    )
    assert seen_llm_kwargs[-1]["max_model_len"] == 8192
    assert cap_outs["gsm"][0]["finish_reason"] == "stop"
    assert cap_outs["gsm"][0]["raw_finish_reason"] == "length"
    assert cap_outs["gsm"][0]["has_interior_eos"] is False

    # OLMo-2 (`max_position_embeddings=4096`) caps `max_model_len=4096` and fails closed if prompt + max_tokens > 4096!
    _ = cae._vllm_generate_multi_batches(
        "allenai/OLMo-2-0425-1B",
        [{"tag": "gsm", "prompts": ["Short prompt"], "max_tokens": 2048, "stop_sequences": None}],
        tokenizer=olmo_tok_mock,
    )
    assert seen_llm_kwargs[-1]["max_model_len"] == 4096
    with pytest.raises(ValueError, match="exceeds model max_position_embeddings=4096"):
        cae._vllm_generate_multi_batches(
            "allenai/OLMo-2-0425-1B",
            [{"tag": "long", "prompts": ["x" * 2200], "max_tokens": 2048, "stop_sequences": None}],
            tokenizer=olmo_tok_mock,
        )

    # Scorer checks: missing/empty eos_id_set, interior native EOS, and 1-token native EOS with `"#### 42"` ALL raise ValueError!
    one_g = [{"id": "gsm8k_0", "question": "6*7?", "answer": "42"}]
    with pytest.raises(ValueError, match="explicit non-empty eos_id_set"):
        cae.score_termination_intervention_records("gsm8k", one_g, [{"text": "#### 42", "token_ids": [10, 1], "finish_reason": "stop"}])
    with pytest.raises(ValueError, match="Interior native EOS token"):
        cae.score_termination_intervention_records(
            "gsm8k", one_g, [{"text": "#### 42", "token_ids": [151643, 10, 151643], "finish_reason": "stop", "stop_reason": None}], eos_id_set={151643, 151645}
        )
    with pytest.raises(ValueError, match="1-token native-EOS completion.*cannot carry non-empty content"):
        cae.score_termination_intervention_records(
            "gsm8k", one_g, [{"text": "#### 42", "token_ids": [151643], "finish_reason": "stop", "stop_reason": None}], eos_id_set={151643, 151645}
        )
    # Valid 1-token empty EOS completion scores 0.0 accuracy and 1.0 natural EOS!
    s_empty1, r_empty1 = cae.score_termination_intervention_records(
        "gsm8k", one_g, [{"text": "", "token_ids": [151643], "finish_reason": "stop", "stop_reason": None}], eos_id_set={151643}
    )
    assert s_empty1["self_terminated_accuracy"] == 0.0 and s_empty1["natural_eos_before_next_question_rate"] == 1.0
    assert r_empty1[0]["non_eos_num_tokens"] == 0 and r_empty1[0]["has_interior_eos"] is False

    # --- 2. Astra R14-3B: `train_kd.py` rejects `teacher_finish_reason="length"` with re-encoded trailing EOS token ---
    class _TrailingEosTok(_DummyByteUTF8Tokenizer):
        def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
            if text.endswith("<|endoftext|>"):
                base_ids = super().encode(text[: -len("<|endoftext|>")], add_special_tokens=add_special_tokens)
                return base_ids + [int(self.eos_token_id)]
            return super().encode(text, add_special_tokens=add_special_tokens)

    stu_tok_3b = _TrailingEosTok()
    with pytest.raises(ValueError, match="teacher_finish_reason='length' with re-encoded trailing EOS"):
        tokenize_and_validate_sft_examples(
            [{"id": "trunc_eos", "prompt": "P", "response": "hello<|endoftext|>", "teacher_finish_reason": "length"}],
            stu_tok_3b,
            cutoff_len=128,
        )

    # --- 3. Opus R14-4 + Astra R14-7A/7B: `8x` `ref_rank`/`scaling_s` metadata tamper & remote `TRAIN_DONE.json` fallback ---
    g3_sp14 = next(s for s in build_wave3_specs() if s.run_id == "w3_g3_qwen3_1p7b_skl_r64_fixedalpha16_lr2e-05_mb4_s42")
    g3_th14 = expected_training_hash_for_wave3_spec(g3_sp14, dataset_sha256=CANONICAL_QWEN3_DATASET_SHA256)
    g3_sc14 = resolve_scaling_spec(
        g3_sp14.parameterization, g3_sp14.scaling_rule, lora_rank=g3_sp14.lora_rank, ref_rank=g3_sp14.ref_rank, ref_scaling=g3_sp14.ref_scaling
    )
    b_root14 = tmp_path / "vault_r14"
    b_dir14 = b_root14 / g3_sp14.run_id
    b_dir14.mkdir(parents=True)
    w_p14 = b_dir14 / "adapter_weights.safetensors"
    save_file({"q_proj.lora_A.weight": torch.ones(4, 4)}, str(w_p14))
    w_sha14 = compute_model_dir_weights_sha256(w_p14)
    raw_w14 = hashlib.sha256(w_p14.read_bytes()).hexdigest()
    valid_meta14 = {
        "run_id": g3_sp14.run_id,
        "is_lora": True,
        "weights_file": "adapter_weights.safetensors",
        "student_model": g3_sp14.student_model,
        "parameterization": g3_sp14.parameterization,
        "scaling_rule": g3_sp14.scaling_rule,
        "lora_rank": g3_sp14.lora_rank,
        "ref_rank": g3_sp14.ref_rank,  # 8
        "ref_scaling": g3_sp14.ref_scaling,
        "lora_alpha": float(g3_sc14.lora_alpha),  # 16.0
        "scaling_s": float(g3_sc14.expected_scaling),  # 0.25
        "init_lora_weights": g3_sp14.init_lora_weights,
        "target_modules": g3_sp14.target_modules,
        "weights_sha256": w_sha14,
        "spec_hash": g3_sp14.spec_hash,
        "training_hash": g3_th14,
        "dataset_sha256": CANONICAL_QWEN3_DATASET_SHA256,
        "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
    }
    # Exact Astra R14-7A attack: tamper `ref_rank: 8 -> 64`, `lora_alpha: 16.0 -> 128.0`, `scaling_s: 0.25 -> 2.0` (`8x` multiplier)!
    (b_dir14 / "adapter_meta.json").write_text(
        json.dumps({**valid_meta14, "ref_rank": 64, "lora_alpha": 128.0, "scaling_s": 2.0}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="ref_rank=64 != registered 8"):
        camp._pull_vaulted_bundle(g3_sp14.run_id, b_root14, api=None, tok="dummy", remote_files=set())

    # Restore valid meta and verify pinned-revision vault pull + immutable in-memory digest dictionary!
    (b_dir14 / "adapter_meta.json").write_text(json.dumps(valid_meta14), encoding="utf-8")
    raw_m14 = hashlib.sha256((b_dir14 / "adapter_meta.json").read_bytes()).hexdigest()
    vsha_rel14 = f"llm_neo_stage2_2027/vaulted_step1_adapters/{g3_sp14.run_id}/vault_sha256.json"
    vtar_rel14 = f"llm_neo_stage2_2027/vaulted_step1_adapters/{g3_sp14.run_id}/adapter_bundle.tar.gz"

    class _VaultApi14:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha="rev_vault_14", private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            assert revision == "rev_vault_14"
            return [vtar_rel14, vsha_rel14]

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            pass

    def _vault_dl14(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        assert revision == "rev_vault_14" and force_download is True and cache_dir is not None
        out_p = Path(cache_dir) / "vsha.json"
        out_p.write_text(json.dumps({"adapter_weights_sha256": raw_w14, "adapter_meta_sha256": raw_m14}), encoding="utf-8")
        return str(out_p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _vault_dl14)
    mem_digests14: Dict[str, Tuple[str, str, str]] = {}
    assert (
        camp._pull_vaulted_bundle(
            g3_sp14.run_id, b_root14, api=_VaultApi14(), tok="tok", inspected_rev="rev_vault_14", verified_digests_out=mem_digests14
        )
        == b_dir14
    )
    assert mem_digests14[g3_sp14.run_id] == (w_sha14, raw_w14, raw_m14)

    # --- 4. Unpatched Canonical MMLU Answer-Key Digest (`Astra R14-2B`) & Unpatched Canonical Probe Digest (`Astra R14-5B`) ---
    forged_mmlu_0 = {
        "mmlu_strat2000": [
            {
                "id": f"mmlu_{i}",
                "k": 4,
                "orig_answer_idx": 0,
                "raw_r0_pred_slot": 0,
                "raw_r0_correct": 1.0,
                "cyclic_mean_correct": 1.0,
                "per_rotation_pred_orig_idx": [0, 0, 0, 0],
                "per_rotation_semantic_logprobs": [[-0.1, -2.5, -2.5, -2.5] for _ in range(4)],
                "semantic_agg_pred": 0,
                "semantic_agg_correct": 1.0,
                "semantic_mean_logprobs": [-0.1, -2.5, -2.5, -2.5],
            }
            for i in range(2000)
        ]
    }
    forged_am_0 = {
        "run_id": "orig_qwen3_1p7b_base",
        "three_scores_summary": {"mmlu_raw_r0_acc": 1.0, "mmlu_contract_fair_semantic_acc": 1.0},
        "gates": {"mcq_cyclic_counterbalancing_1d": {"mmlu_strat2000": {"n_items": 2000, "raw_r0_accuracy": 1.0, "cyclic_mean_accuracy": 1.0, "semantic_agg_accuracy": 1.0}}},
    }
    with pytest.raises(RuntimeError, match="MMLU-Strat2000 answer-key SHA-256.*!= pinned canonical digest"):
        camp.verify_mcq_paired_and_audit_metrics_strict(forged_mmlu_0, forged_am_0, expected_run_id="orig_qwen3_1p7b_base")

    # Also test unpatched `CANONICAL_QWEN3_PROBE_SHA256` rejection in `_stage_and_authenticate_step2_assets_from_pinned_rev`!
    syn_assets_b, _ = _get_cached_r13_step2_assets()
    q_math_b = ("\n".join(json.dumps({"id": f"m_{i}", "question": f"Q{i}"}) for i in range(1600)) + "\n").encode("utf-8")
    a_math_b = ("\n".join(json.dumps({"id": f"m_{i}", "answer": "42", "normalized_answer": "42"}) for i in range(1600)) + "\n").encode("utf-8")
    hm_unp = {
        "benchmark_name": "MATH-Heldout-1600",
        "target_count": 1600,
        "questions_sha256": hashlib.sha256(q_math_b).hexdigest(),
        "answers_sha256": hashlib.sha256(a_math_b).hexdigest(),
        "selected_ids_sha256": _canonical_hash([f"m_{i}" for i in range(1600)]),
        "audited_corpus_and_probe_sha256": {fn_k.split("/")[-1]: hashlib.sha256(bv).hexdigest() for fn_k, bv in syn_assets_b.items() if not fn_k.endswith(".meta.json")},
    }
    hm_unp["manifest_body_sha256"] = _canonical_hash(hm_unp)
    stage_blobs_unp = {
        **syn_assets_b,
        "llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_questions.jsonl": q_math_b,
        "llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_answers.jsonl": a_math_b,
        "llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_manifest.json": json.dumps(hm_unp).encode("utf-8"),
    }

    class _StageApi14:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha="rev_stage_14", private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return list(stage_blobs_unp.keys())

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            pass

    def _stage_dl14(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        out_f = Path(cache_dir) / filename.replace("/", "__")
        out_f.write_bytes(stage_blobs_unp[filename])
        return str(out_f)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _stage_dl14)
    with pytest.raises(RuntimeError, match="staged qwen3_probe\\.jsonl SHA-256.*!= pinned canonical"):
        camp._stage_and_authenticate_step2_assets_from_pinned_rev(api=_StageApi14(), tok="tok", work_dir=tmp_path / "unp_probe_w")
    # Opus R14-5: Verify shared `work_dir/data_cache` was NEVER populated!
    assert list((tmp_path / "unp_probe_w" / "data_cache").iterdir()) == []

    # --- 5. Full 26-Run Synthesis + Pre-CAS `s31004` + Direct `phase_step2_shard` Replays ---
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"m_{i}": [4, 1] for i in range(2000)}))
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    monkeypatch.setattr(
        orch_r14,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_r14.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )

    r14_store: Dict[str, Any] = {}
    r14_bytes: Dict[str, bytes] = {}
    r14_rev = {"sha": "rev_r14_0001"}
    all_specs14 = build_step2_specs(include_olmo2=True)
    sched14 = build_dual_stream_gpu_schedule(all_specs14, num_cards=3)
    he_ids14 = [f"HumanEval/{i}" for i in range(164)]
    c6_cnts14 = orch_r14.CANONICAL_BENCHMARK_ITEM_COUNTS
    buf14 = io.BytesIO()
    with gzip.GzipFile(fileobj=buf14, mode="wb") as gzf14:
        for bn in orch_r14.CORE6_BENCHMARK_NAMES:
            for idx in range(c6_cnts14[bn]):
                iid = f"HumanEval/{idx}" if bn == "humaneval_plus" else f"{bn}_{idx}"
                gzf14.write((json.dumps({"benchmark": bn, "id": iid, "correct": 1.0, "exec_status": "passed"}) + "\n").encode("utf-8"))
    ok_gz14 = buf14.getvalue()
    ok_benches14 = {bn: {"accuracy": 1.0, "n_items": c6_cnts14[bn]} for bn in orch_r14.CORE6_BENCHMARK_NAMES}
    math_ids14 = [f"m1600_{i:04d}" for i in range(1600)]
    gsm_ids14 = [f"gsm8k_{i}" for i in range(1319)]

    def _populate_r14() -> None:
        r14_store.clear()
        r14_bytes.clear()
        r14_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        r14_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids14, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids14, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            }
        }
        r14_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
                    }
                }
            },
        }
        for sp in all_specs14:
            gh = 100 if "_armKbare_" in sp.run_id else (800 if ("_armKchat_" in sp.run_id and "qwen3" in sp.run_id) else 900)
            mh = 740 if ("_armT_" in sp.run_id and "qwen3" in sp.run_id) else 700
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r14_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id, "macro_avg": 1.0, "paired_file": pf_n, "benchmarks": ok_benches14
            }
            r14_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok_gz14
            r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "ids": math_ids14,
                "fair_first_answer_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-R14-{sp.seed}"}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-R14-{sp.seed}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": max(gh, 500) / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": gh / 1319.0,
                    "mmlu_raw_r0_acc": 1000 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1150 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": mh / 1600.0,
                            "self_terminated_accuracy": mh / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        },
                    },
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 88 / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 96 / 164.0},
                        }
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids14[i],
                    "first_answer_correct": (1.0 if i < max(gh, 500) else 0.0),
                    "final_natural_eos": (i < gh),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= gh),
                    "natural_eos_before_next_question": (i < gh),
                    "self_terminated_correct": (1.0 if i < gh else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1150 else 0.0)} for i in range(2000)]
                }
                r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids14, "per_item_scores": [1.0 if i < 88 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids14, "per_item_scores": [1.0 if i < 96 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched14.items():
            r14_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": bound12_r14,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        for sd in (31001, 31002):
            w_rid = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
            kc_rid = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
            w_h = 950
            r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w_rid}.json"] = {
                "run_id": w_rid,
                "weights_sha256": "f" * 64,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sd}", "uuid": f"GPU-R14-{sd}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": w_h / 1319.0,
                    "gsm8k_self_terminated_acc": w_h / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": 700 / 1600.0,
                            "self_terminated_accuracy": 700 / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        },
                    },
                    "five_bucket_position_kl_1c": {"scalar_kl_full_vocab": 0.199},
                },
            }
            r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{w_rid}.json"] = {
                "run_id": w_rid,
                "ids": math_ids14,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{w_rid}.json"] = [
                {
                    "id": gsm_ids14[i],
                    "first_answer_correct": (1.0 if i < w_h else 0.0),
                    "final_natural_eos": (i < 1200),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= 1200),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < w_h and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            r14_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"] = {
                "run_id": w_rid,
                "seed": sd,
                "kl_match_status": "matched",
                "probe_sha256": camp.CANONICAL_QWEN3_PROBE_SHA256,
                "source_kbare_run_id": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}",
                "source_kchat_run_id": kc_rid,
                "calibration_probe_ids": list(camp.CANONICAL_QWEN3_CALIBRATION_PROBE_IDS),
                "verification_probe_ids": list(camp.CANONICAL_QWEN3_VERIFICATION_PROBE_IDS),
                "kbare_calibration_kl": 0.200,
                "kbare_verification_kl": 0.200,
                "solver_result": {
                    "target_kl": 0.200,
                    "rel_tol": 0.005,
                    "converged_within_tol": True,
                    "converged_within_5pct": True,
                    "lambda_star": 0.875,
                    "achieved_calibration_kl": 0.199,
                    "relative_error": 0.005,
                    "iterations": 3,
                    "search_trace": [[0.0, 0.0], [1.0, 0.22742857], [0.875, 0.199]],
                },
                "lambda_star": 0.875,
                "kchat_lambda_verification_kl": 0.199,
                "verification_relative_error": 0.005,
                "verification_within_5pct": True,
                "w_lambda_gsm8k_natural_eos": 1200 / 1319.0,
                "w_lambda_gsm8k_self_terminated_acc": w_h / 1319.0,
                "kbare_gsm8k_self_terminated_acc": 100 / 1319.0,
                "self_terminated_advantage_over_kbare": (w_h - 100) / 1319.0,
                "preregistered_w_lambda_hypothesis_passed": True,
                "exported_weights_sha256": "f" * 64,
                "dose_response_curve": (
                    [
                        {
                            "lambda": lv,
                            "run_id": (
                                w_rid
                                if lv == 0.875
                                else (kc_rid if lv == 1.0 else f"p2_qwen3_1p7b_armKchat_doselam{str(lv).replace('.', 'p')}_s31001")
                            ),
                            "scalar_kl": 0.15 * lv,
                            "gsm8k_natural_eos_before_delim": (1200 / 1319.0 if lv == 0.875 else (800 / 1319.0 if lv == 1.0 else 0.90)),
                            "gsm8k_self_terminated_acc": (w_h / 1319.0 if lv == 0.875 else (800 / 1319.0 if lv == 1.0 else 0.72)),
                            "heldout1600_fair_first_acc": 700 / 1600.0,
                        }
                        for lv in (0.0, 0.25, 0.5, 0.75, 0.875, 1.0, 1.25)
                    ]
                    if sd == 31001
                    else []
                ),
            }
        _inject_r9_mandatory_store_fields(
            r14_store,
            math_ids=math_ids14,
            gsm_ids=gsm_ids14,
            hq_sha="1" * 64,
            ha_sha="2" * 64,
            s31001_gpu_name="PRO6000_31001",
            s31001_gpu_uuid="GPU-R14-31001",
            bytes_dict=r14_bytes,
        )

    class _R14Api:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha=r14_rev["sha"], private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            assert revision == r14_rev["sha"]
            return list(set(r14_store.keys()) | set(r14_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            for op in operations:
                raw_b = (
                    bytes(op.path_or_fileobj)
                    if isinstance(op.path_or_fileobj, (bytes, bytearray))
                    else Path(op.path_or_fileobj).read_bytes()
                )
                if op.path_in_repo.endswith(".json"):
                    r14_store[op.path_in_repo] = json.loads(raw_b.decode("utf-8"))
                else:
                    r14_bytes[op.path_in_repo] = raw_b

    def _r14_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        assert revision == r14_rev["sha"] and force_download is True and cache_dir is not None
        out_f = Path(cache_dir) / filename.replace("/", "__")
        if filename in r14_bytes:
            out_f.write_bytes(r14_bytes[filename])
            return str(out_f)
        if filename not in r14_store:
            raise FileNotFoundError(filename)
        out_f.write_text(json.dumps(r14_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R14Api(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r14_dl)
    monkeypatch.setattr(camp, "_startup_preflight_banner", lambda *a, **k: {})
    monkeypatch.setattr(
        camp,
        "_collect_hardware_and_stack_provenance",
        lambda: {"assigned_physical_gpu": {"name": "PRO6000_EXT14", "uuid": "GPU-EXT-1414"}, "gpus": [{"index": 0, "name": "PRO6000_EXT14", "uuid": "GPU-EXT-1414"}]},
    )

    _populate_r14()
    syn_ok_14 = camp.phase_step2_analyze(tmp_path / "r14_baseline_ok")
    assert syn_ok_14["eligible_for_one_time_31004_extension"] is True

    # R14-1A/1B Reader checks: 1-token native EOS carrying parsed answer `"42"` AND `has_interior_eos=True` BOTH fail closed!
    kb1_id = "p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s31001"
    _populate_r14()
    g_kb1 = r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kb1_id}.json"]
    g_kb1[0]["num_tokens"] = 1
    r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kb1_id}.json"]["gates"]["gsm8k_termination_1b"]["mean_tokens"] = (
        sum(int(x["num_tokens"]) for x in g_kb1) / 1319.0
    )
    with pytest.raises(RuntimeError, match="impossible 1-token native-EOS completion"):
        camp.phase_step2_analyze(tmp_path / "r14_1a_1tok_eos_ans")

    _populate_r14()
    r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kb1_id}.json"][0]["has_interior_eos"] = True
    with pytest.raises(RuntimeError, match="interior native EOS token|invalid,? or positive has_interior_eos"):
        camp.phase_step2_analyze(tmp_path / "r14_1b_interior_eos")

    # R14-2A: `raw_r0_correct=0.0` with `cyclic_mean_correct=1.0` fails closed!
    kc1_id = "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001"
    _populate_r14()
    r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{kc1_id}.json"]["mmlu_strat2000"][1050]["cyclic_mean_correct"] = 1.0
    with pytest.raises(RuntimeError, match="impossible cyclic_mean_correct=1\\.0.*raw_r0_correct=0\\.0"):
        camp.phase_step2_analyze(tmp_path / "r14_2a_imp_cyc")

    # R14-6A/6B/6C: `search_trace=[[0.0, 0.199]]`, `K_bare` probe KL mismatch, 5-bucket mass mismatch, AND `doselam0p0` non-zero historical KL ALL fail closed!
    _populate_r14()
    w1_doc_bad0 = r14_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]
    w1_doc_bad0["lambda_star"] = 0.0
    w1_doc_bad0["solver_result"] = {
        "target_kl": 0.200, "rel_tol": 0.005, "converged_within_tol": True, "converged_within_5pct": True,
        "lambda_star": 0.0, "achieved_calibration_kl": 0.199, "relative_error": 0.005, "iterations": 1, "search_trace": [[0.0, 0.199]],
    }
    with pytest.raises(RuntimeError, match="KL\\(Orig \\|\\| W_0\\) must equal (?:exact )?0\\.0 at lambda=0\\.0"):
        camp.phase_step2_analyze(tmp_path / "r14_6a_lam0_pos_kl")

    _populate_r14()
    r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kb1_id}.json"]["gates"]["five_bucket_position_kl_1c"]["historical_non_mcq_probe_kl_full_vocab"] = 0.999
    with pytest.raises(RuntimeError, match="K_bare sidecar `historical_non_mcq_probe_kl_full_vocab`|contradicts 5-bucket mass"):
        camp.phase_step2_analyze(tmp_path / "r14_6b_kbare_kl_mismatch")

    _populate_r14()
    w1_id = "p2_qwen3_1p7b_armKchat_klmatched_wlam_s31001"
    r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w1_id}.json"]["gates"]["five_bucket_position_kl_1c"]["bucket_kl_full_vocab"]["mcq_label"] = 5.0
    with pytest.raises(RuntimeError, match="contradicts 5-bucket mass"):
        camp.phase_step2_analyze(tmp_path / "r14_6b_5bucket_mass")

    _populate_r14()
    d0_id = "p2_qwen3_1p7b_armKchat_doselam0p0_s31001"
    r14_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{d0_id}.json"]["gates"]["five_bucket_position_kl_1c"]["historical_non_mcq_probe_kl_full_vocab"] = 0.01
    with pytest.raises(RuntimeError, match="doselam0p0.*(?:non-zero|contradicts 5-bucket mass)"):
        camp.phase_step2_analyze(tmp_path / "r14_6c_d0_hist_kl")

    # §5.3: Contradictory P0 `exported_weights_sha256` vs sidecar `weights_sha256` on `K_bare s31003` fails closed in BOTH synthesis & pre-CAS s31004!
    kb3_id = "p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s31003"
    _populate_r14()
    _ = camp.phase_step2_analyze(tmp_path / "r14_53_elig")
    r14_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{kb3_id}.json"]["weights_sha256"] = "9" * 64
    r14_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{kb3_id}.json"]["provenance"]["weights_sha256"] = "9" * 64
    r14_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{kb3_id}.json"]["provenance"]["export_probe_consistency_gate"]["exported_weights_sha256"] = "9" * 64
    with pytest.raises(RuntimeError, match="P0 vs sidecar exported weights SHA-256 contradiction"):
        camp.phase_step2_analyze(tmp_path / "r14_53_p0_w_syn")
    with pytest.raises(RuntimeError, match="P0 exported_weights_sha256.*contradicts sidecar weights_sha256"):
        camp.phase_step2_extension_31004(tmp_path / "r14_53_p0_w_ext")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r14_store

    # R14-5A: Incomplete local `runs_step2_ext31004` bundle carrying `{}` `TRAIN_DONE.json` is wiped BEFORE CAS
    # (instead of burning `STEP2_EXTENSION_31004_LOCK.json` and crashing post-CAS)!
    _populate_r14()
    _ = camp.phase_step2_analyze(tmp_path / "r14_5a_elig")
    w_ext_5a = tmp_path / "r14_5a_prelock_wipe"
    ext_sp0 = build_step2_extension_31004_specs()[0]
    corrupt_local_d = w_ext_5a / "runs_step2_ext31004" / ext_sp0.run_id
    corrupt_local_d.mkdir(parents=True)
    (corrupt_local_d / "TRAIN_DONE.json").write_text("{}", encoding="utf-8")
    # Force CAS commit itself to stop right after pre-CAS validation so we verify `corrupt_local_d` was wiped BEFORE CAS!
    orig_create_commit = _R14Api.create_commit

    def _stop_at_cas(self: Any, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
        assert not corrupt_local_d.exists(), "Stray `{}` TRAIN_DONE.json bundle was NOT wiped before CAS acquisition!"
        raise RuntimeError("PRE_CAS_WIPE_VERIFIED_STOP")

    monkeypatch.setattr(_R14Api, "create_commit", _stop_at_cas)
    with pytest.raises(RuntimeError, match="PRE_CAS_WIPE_VERIFIED_STOP"):
        camp.phase_step2_extension_31004(w_ext_5a)
    monkeypatch.setattr(_R14Api, "create_commit", orig_create_commit)

    # --- 6. Direct End-to-End `phase_step2_shard` Execution Test (`Astra §2.2` + `R14-4A` + `§5.3`) ---
    _populate_r14()
    monkeypatch.setattr(camp, "STEP1_GATE1A_ANCHOR_IDS", ())
    monkeypatch.setattr(camp, "MANDATORY_GATE1A_VAULTED_IDS", set())
    r14_store[f"{STEP1_AUDIT_HF_DIR}/audit_gate1a_execution_and_bf16_report.json"] = {
        "all_same_card_aa_passed": True,
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": camp.verify_addendum3_preregistration_binding(repo_root / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"),
        "frozen_hashes": {"eval_harness_sha256": camp.FROZEN_EVAL_HARNESS_SHA256, "data_pipeline_sha256": camp.FROZEN_DATA_PIPELINE_SHA256},
        "probe_sha256": camp.CANONICAL_QWEN3_PROBE_SHA256,
        "probe_item_count": 64,
        "anchors": {
            "orig_qwen3_1p7b_base": {
                "same_card_aa_math500": {"gate_1a_passed": True, "n_items": 500, "acc_a": 0.50, "acc_b": 0.50, "abs_acc_diff": 0.0, "correctness_flips": 0, "correctness_flip_rate": 0.0}
            }
        },
    }
    monkeypatch.setattr(camp, "_gpu_total_gib", lambda *a, **k: 96.0)
    monkeypatch.setattr(camp, "_gpu_free_gib", lambda *a, **k: 64.0)
    monkeypatch.setattr(camp, "_wait_for_primary_steady_state", lambda *a, **k: None)
    monkeypatch.setattr(camp, "_wait_for_sustained_vram_headroom", lambda *a, **k: True)
    monkeypatch.setattr(camp, "verify_frozen_p0_code_sandbox_preflight", lambda: None)
    monkeypatch.setattr(camp, "verify_sidecar_code_sandbox_preflight", lambda: {"positive_passed": True, "negative_rejected": True})

    def _mock_merge_bundle(bdir: Path, exp_dir: Path, **kw: Any) -> List[Tuple[float, Path]]:
        out_m = Path(exp_dir)
        out_m.mkdir(parents=True, exist_ok=True)
        save_file({"model.weight": torch.ones(2, 2)}, str(out_m / "model.safetensors"))
        return [(1.0, out_m)]

    monkeypatch.setattr(camp, "merge_saved_bundle_to_export_dir", _mock_merge_bundle)
    p0_sha_override: Dict[str, str] = {}

    def _mock_shard_subproc_run(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, list) and "neo_modern.orchestrator" in cmd:
            rid_s = cmd[cmd.index("--single_run_id") + 1]
            sp_s = json.loads(cmd[cmd.index("--spec_json") + 1])
            out_root_s = Path(cmd[cmd.index("--output_root") + 1])
            res_dir_s = Path(cmd[cmd.index("--results_dir") + 1])
            ds_p_s = Path(cmd[cmd.index("--dataset_jsonl") + 1])
            pr_p_s = Path(cmd[cmd.index("--probe_jsonl") + 1])
            ds_sha_s = hashlib.sha256(ds_p_s.read_bytes()).hexdigest()
            pr_sha_s = hashlib.sha256(pr_p_s.read_bytes()).hexdigest()
            rdir_s = out_root_s / rid_s
            rdir_s.mkdir(parents=True, exist_ok=True)
            if "--train_only_no_eval" in cmd:
                wf_s = rdir_s / "adapter_weights.safetensors"
                save_file({"q_proj.lora_A.weight": torch.ones(2, 2)}, str(wf_s))
                w_sha_s = compute_model_dir_weights_sha256(wf_s)
                tr_hash_s = "0123456789abcdef"
                pt_f_s = rdir_s / "probe_trace.jsonl"
                pt_f_s.write_text(
                    "\n".join(
                        json.dumps({"run_id": rid_s, "step": st_i, "probe/ce": 1.0, "probe/valid_tokens": 512.0})
                        for st_i in (0, 100, 200, 300, 400, 500, 600, 625)
                    )
                    + "\n",
                    encoding="utf-8",
                )
                pt_sha_s = hashlib.sha256(pt_f_s.read_bytes()).hexdigest()
                gpu_doc_s = {
                    "run_id": rid_s,
                    "spec_hash": sp_s["spec_hash"],
                    "training_hash": tr_hash_s,
                    "dataset_sha256": ds_sha_s,
                    "probe_sha256": pr_sha_s,
                    "probe_trace_sha256": pt_sha_s,
                    "target_steps": 625,
                    "weights_sha256": w_sha_s,
                    "assigned_physical_gpu": {"name": "PRO6000_EXT14", "uuid": "GPU-EXT-1414"},
                    "gpus": [{"index": 0, "name": "PRO6000_EXT14", "uuid": "GPU-EXT-1414"}],
                    "gpu_devices": [{"index": 0, "name": "PRO6000_EXT14", "uuid": "GPU-EXT-1414"}],
                    "host_provenance_history": [
                        {
                            "segment_start_step": 0,
                            "assigned_physical_gpu": {"name": "PRO6000_EXT14", "uuid": "GPU-EXT-1414"},
                            "gpu_devices": [{"index": 0, "name": "PRO6000_EXT14", "uuid": "GPU-EXT-1414"}],
                        }
                    ],
                }
                _sc_s = resolve_scaling_spec(
                    sp_s["parameterization"],
                    sp_s["scaling_rule"],
                    lora_rank=sp_s["lora_rank"],
                    ref_rank=sp_s["ref_rank"],
                    ref_scaling=sp_s["ref_scaling"],
                    init_lora_weights=sp_s.get("init_lora_weights"),
                    target_modules=sp_s.get("target_modules"),
                )
                (rdir_s / "adapter_meta.json").write_text(
                    json.dumps(
                        {
                            "run_id": rid_s,
                            "is_lora": True,
                            "weights_file": "adapter_weights.safetensors",
                            "student_model": sp_s["student_model"],
                            "parameterization": sp_s["parameterization"],
                            "scaling_rule": sp_s["scaling_rule"],
                            "lora_rank": sp_s["lora_rank"],
                            "ref_rank": sp_s["ref_rank"],
                            "ref_scaling": sp_s["ref_scaling"],
                            "lora_alpha": float(_sc_s.lora_alpha),
                            "scaling_s": float(_sc_s.expected_scaling),
                            "init_lora_weights": sp_s.get("init_lora_weights"),
                            "target_modules": sp_s.get("target_modules"),
                            "spec_hash": sp_s["spec_hash"],
                            "training_hash": tr_hash_s,
                            "dataset_sha256": ds_sha_s,
                            "weights_sha256": w_sha_s,
                            "probe_sha256": pr_sha_s,
                            "probe_trace_sha256": pt_sha_s,
                        }
                    ),
                    encoding="utf-8",
                )
                (rdir_s / "train_metrics.jsonl").write_text(json.dumps({"step": 625, "loss": 1.0}) + "\n", encoding="utf-8")
                (rdir_s / "training_gpu_provenance.json").write_text(json.dumps(gpu_doc_s), encoding="utf-8")
                (rdir_s / "train_manifest.json").write_text(
                    json.dumps(
                        {
                            **gpu_doc_s,
                            "completed_steps": 625,
                            "world_size": 1,
                            "samples_consumed": 10000,
                            "effective_supervised_tokens": 500000,
                            "config": {"per_device_batch_size": 4, "grad_accum_steps": 4, "eval_probe_every": 100},
                        }
                    ),
                    encoding="utf-8",
                )
                (rdir_s / "TRAIN_DONE.json").write_text(
                    json.dumps(
                        {
                            "status": "train_completed",
                            "run_id": rid_s,
                            "spec_hash": sp_s["spec_hash"],
                            "training_hash": tr_hash_s,
                            "dataset_sha256": ds_sha_s,
                            "probe_sha256": pr_sha_s,
                            "probe_trace_sha256": pt_sha_s,
                            "target_steps": 625,
                            "completed_steps": 625,
                            "steps": 625,
                            "weights_sha256": w_sha_s,
                            "provenance": gpu_doc_s,
                        }
                    ),
                    encoding="utf-8",
                )
            elif "--eval_pending_only" in cmd:
                res_dir_s.mkdir(parents=True, exist_ok=True)
                src_w_sha = compute_model_dir_weights_sha256(rdir_s / "adapter_weights.safetensors")
                tr_hash_s = "0123456789abcdef"
                tmp_m = tmp_path / f"_exp_sha_probe_{rid_s}"
                exp_m_p = _mock_merge_bundle(rdir_s, tmp_m)[0][1]
                real_exp_sha = compute_model_dir_weights_sha256(exp_m_p)
                rec_exp_sha = p0_sha_override.get(rid_s, real_exp_sha)
                sp_obj = next(s for s in all_specs14 if s.run_id == rid_s)
                eh_s = camp._expected_eval_hash_for_spec(sp_obj)
                c6_s = camp._expected_core6_eval_hash_for_spec(sp_obj)
                pf_s = res_dir_s / f"paired_{rid_s}.jsonl.gz"
                pf_s.write_bytes(ok_gz14)
                pf_sha_s = hashlib.sha256(ok_gz14).hexdigest()
                m_doc_s = {
                    "run_id": rid_s,
                    "macro_avg": 1.0,
                    "weights_sha256": rec_exp_sha,
                    "source_weights_sha256": src_w_sha,
                    "training_hash": tr_hash_s,
                    "paired_file": str(pf_s),
                    "benchmarks": ok_benches14,
                    "provenance": {
                        "spec_hash": sp_obj.spec_hash,
                        "eval_hash": eh_s,
                        "core6_eval_hash": c6_s,
                        "training_hash": tr_hash_s,
                        "source_weights_sha256": src_w_sha,
                        "weights_sha256": rec_exp_sha,
                        "wise_ft_scale": 1.0,
                        "export_probe_consistency_gate": {
                            "passed": True,
                            "run_id": rid_s,
                            "probe_sha256": pr_sha_s,
                            "exported_weights_sha256": rec_exp_sha,
                            "source_weights_sha256": src_w_sha,
                            "training_hash": tr_hash_s,
                            "inproc_final_step": 625,
                            "exported_probe_ce": 1.0,
                            "inproc_final_probe_ce": 1.0,
                            "exported_valid_tokens": 512.0,
                            "inproc_valid_tokens": 512.0,
                            "abs_probe_ce_diff": 0.0,
                        },
                    },
                }
                mp_s = res_dir_s / f"metrics_{rid_s}.json"
                mp_s.write_text(json.dumps(m_doc_s), encoding="utf-8")
                mp_sha_s = hashlib.sha256(mp_s.read_bytes()).hexdigest()
                ev_prov_s = {
                    "spec_hash": sp_obj.spec_hash,
                    "eval_hash": eh_s,
                    "core6_eval_hash": c6_s,
                    "training_hash": tr_hash_s,
                    "source_weights_sha256": src_w_sha,
                    "weights_sha256": rec_exp_sha,
                }
                (rdir_s / "EVAL_DONE.json").write_text(
                    json.dumps({"run_id": rid_s, "status": "completed", **ev_prov_s, "provenance": ev_prov_s}),
                    encoding="utf-8",
                )
                (rdir_s / "VERIFIED.json").write_text(
                    json.dumps(
                        {
                            "run_id": rid_s,
                            "status": "verified",
                            **ev_prov_s,
                            "provenance": ev_prov_s,
                            "variants": [
                                {
                                    "run_id": rid_s,
                                    "metrics_file": str(mp_s),
                                    "metrics_sha256": mp_sha_s,
                                    "paired_sha256": pf_sha_s,
                                    **ev_prov_s,
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=0)

    def _mock_shard_three_score(model_path: str, *, run_id: str, out_dir: Path, **kw: Any) -> Dict[str, Any]:
        am_s = {
            "run_id": run_id,
            "weights_sha256": compute_model_dir_weights_sha256(model_path),
            "hardware_and_stack": camp._collect_hardware_and_stack_provenance(),
            "three_scores_summary": {"gsm8k_first_answer_acc": 0.7, "gsm8k_self_terminated_acc": 0.7, "gsm8k_natural_eos_before_delim": 0.9},
        }
        (out_dir / f"audit_metrics_{run_id}.json").write_text(json.dumps(am_s), encoding="utf-8")
        return am_s

    monkeypatch.setattr(camp.subprocess, "run", _mock_shard_subproc_run)
    monkeypatch.setattr(camp.subprocess, "call", lambda cmd, *a, **kw: _mock_shard_subproc_run(cmd, *a, **kw).returncode)
    monkeypatch.setattr(camp, "_run_three_score_audit_in_subprocess", _mock_shard_three_score)

    # Shard 2 (`Qwen 31003` + `OLMo 31002` = 8 runs, zero W_lambda) executes end-to-end and emits `STEP2_SHARD_2_DONE.json`!
    w_shard2_ok = tmp_path / "r14_shard2_ok"
    shard2_res = camp.phase_step2_shard(w_shard2_ok, shard_idx=2, num_cards=3)
    assert shard2_res["status"] == "done" and len(shard2_res["runs_completed"]) == 8
    assert (w_shard2_ok / "STEP2_SHARD_2_DONE.json").is_file()
    assert not (w_shard2_ok / "ALL_H200_DONE.json").exists()

    # Forcing a P0 vs sidecar `exported_weights_sha256` mismatch inside `phase_step2_shard` MUST fail closed (`STEP2_SHARD_2_ERROR.json`)!
    p0_sha_override["p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s31003"] = "0" * 64
    w_shard2_bad = tmp_path / "r14_shard2_bad_p0sha"
    with pytest.raises(RuntimeError, match="incomplete shard checklist"):
        camp.phase_step2_shard(w_shard2_bad, shard_idx=2, num_cards=3)
    assert (w_shard2_bad / "STEP2_SHARD_2_ERROR.json").is_file()
    assert not (w_shard2_bad / "STEP2_SHARD_2_DONE.json").exists()


def test_31_round15_dual_all_blockers_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    Comprehensive closure verification for ALL Round-15 Dual Pre-Run `L`-Gate findings from BOTH
    `Astra-6.3 @ ultra` (`49_prerun_l_gate_round15_astra_ultra.md`, `Astra R15-1..R15-9`) AND
    `Opus-5.5 @ high` (`50_prerun_l_gate_round15_opus55_high.md`, `Opus R15-1..R15-5`):
      1. `Opus R15-1` + `Astra R15-4` + `Astra R15-8B`:
         - Real legacy Step-1 `adapter_meta.json` (`s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42` & `w3_g3_fixedalpha16`) omitting
           derived `lora_alpha` & `scaling_s` PASSES `_validate_registered_bundle_meta_strict` & `_pull_vaulted_bundle`
           (including `TRAIN_DONE.json` fallback when `vault_sha256.json` is absent on mandatory G3!),
         - `target_modules=[]` / `""` / `False` fails closed (`zero falsy coercion`),
         - Local cached `w3_h3_armX` without any remote authenticator fails closed,
         - Step-2 `p2_*` bundle with tampered `ref_scaling: 2 -> 16` OR omitted `lora_alpha` fails closed BEFORE reuse/merge!
      2. `Astra R15-1`:
         - `run_three_score_model_audit` hashes and parses Heldout questions/answers/probe from single immutable buffers;
         - Changing 1 Heldout answer (`m1600_0747` `42 -> 43`, changing `gold_map_sha256` while preserving `answers_sha256`)
           OR `full_output_accuracy = 748/1600 != first_answer_accuracy = 747/1600` with `continued_into_new_question_rate = 0.0`
           BOTH fail closed in `phase_step2_analyze` AND pre-CAS `phase_step2_extension_31004`!
      3. `Astra R15-2A/2B` + `Astra R15-9` + `Opus R15-4/R15-5`:
         - `resolve_model_eos_id_set` enforces `{151643}` on Qwen3 Base students (`rejecting [151643, 151645]`), `{151643, 151645}`
           on Qwen3-8B teacher, `{100257}` on OLMo-2, and rejects malformed `generation_config.json` `eos_token_id`;
         - `score_termination_intervention_records(..., tokenizer=tok)` rejects 2-token `{"text": "#### 18", "token_ids": [10, 151643]}`;
         - `_vllm_generate_multi_batches` accepts mixed `(100+2048)` and `(2100+1024)` requests on `max_position_embeddings=4096`,
           preserves conflicting `raw_stop_reason` on exact-cap EOS, and fails closed if `max_position_embeddings` is unresolvable;
         - Arm-N validator rejects `teacher_has_interior_eos=1` / `"true"` / missing, rejects `18/20` (`90%`) usable spares, and
           cleanly filters 1 literal `<|im_end|>` `"stop"` spare in 20 (`19/20 = 95% > 90%`).
      4. `Astra R15-3A & R15-3B`:
         - Rejects `cyclic_mean_correct=1.0, semantic_mean_logprobs=[-3,-3,-3,-1], semantic_agg_correct=0`, rejects deleted
           `mcq_gate.answer_key_sha256`, and rejects `K_chat` fair `HumanEval+` `94` passes against `exclusive_taxonomy_counts={"passed": 93}`!
      5. `Astra R15-5`:
         - `NEO_EXPECTED_DATASET_SHA256` / `NEO_EXPECTED_PROBE_SHA256` reject drifted dataset/probe bytes BEFORE tokenization in
           `train_kd.py` (`compute_expected_total_steps_and_training_hash` and `run_train_kd`).
      6. `Opus R15-3` + `Astra R15-6` + `Astra R15-8A`:
         - Pre-CAS `phase_step2_extension_31004` rejects reusable same-GPU `s31004` Arm-R bundle with `samples_consumed=9984`,
           rejects broken code sandbox preflight, rejects missing/contradictory P0 `export_probe_consistency_gate`, and rejects
           tampered Arm-P `s31001` exported weights BEFORE `STEP2_EXTENSION_31004_LOCK.json` is committed!
      7. `Opus R15-2` + `Astra R15-7A/7B`:
         - `K_bare s31001` `scalar_kl_full_vocab = 0.0` (while `historical = 0.2`) fails closed in `phase_step2_analyze` (blocking `C1` flip);
         - `search_trace=[[0.0, 5e-10]]`, `lambda_star=1.0` with `W_lambda != K_chat`, and `doselam0p0` with `scalar_kl_top64_tail=0.99` fail closed;
         - `phase_step2_shard(..., shard_idx=0, num_cards=3)` uploads raw forensic `doselam*`/`wlam*` JSONs FIRST when `$W_\lambda$` raises,
           recording `STEP2_SHARD_0_ERROR.json` cleanly!
    """
    import gzip
    import hashlib
    import io
    from types import SimpleNamespace
    import huggingface_hub
    import transformers
    from safetensors.torch import save_file

    import neo_modern.contract_audit_eval as cae
    import neo_modern.orchestrator as orch_r15
    import neo_modern.tools.run_post_review_campaign as camp
    import neo_modern.train_kd as tkd
    from neo_modern.data_pipeline import _canonical_hash
    from neo_modern.eval_harness import compute_model_dir_weights_sha256
    from neo_modern.scaling import resolve_scaling_spec
    from neo_modern.stage2_specs import build_stage2_manifest
    from neo_modern.step2_supervision_matrix import (
        build_dual_stream_gpu_schedule,
        build_step2_extension_31004_specs,
        build_step2_specs,
    )
    from neo_modern.tools.run_post_review_campaign import STEP1_AUDIT_HF_DIR, STEP2_AUDIT_HF_DIR
    from neo_modern.tools.wave3_decisive_verification import (
        CANONICAL_QWEN3_DATASET_SHA256,
        CANONICAL_QWEN3_PROBE_SHA256,
        build_wave3_specs,
        expected_training_hash_for_wave3_spec,
    )

    repo_root = Path(__file__).resolve().parents[1]
    bound12_r15 = camp.verify_addendum3_preregistration_binding(repo_root / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    assert camp.EXPECTED_ADDENDUM3_VERSION == "addendum_3_v2.11_locked" and len(bound12_r15) == 12

    # --- 1. Opus R15-1 + Astra R15-4 + Astra R15-8B: Real historical metadata & reachable fallback vs falsy/Step-2 tamper ---
    s2a_seq_sp = next(s for s in build_stage2_manifest() if s.run_id == "s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42")
    b_s2a = tmp_path / "r15_s2a_real" / s2a_seq_sp.run_id
    b_s2a.mkdir(parents=True)
    save_file({"q_proj.lora_A.weight": torch.ones(8, 16)}, str(b_s2a / "adapter_weights.safetensors"))
    s2a_real_w = compute_model_dir_weights_sha256(b_s2a / "adapter_weights.safetensors")
    monkeypatch.setitem(camp.PINNED_PRE_PROBE_SHA_STAGE2_BUNDLES, s2a_seq_sp.run_id, (s2a_real_w, "40159b38b8848d5a"))
    # Exact historical schema (NO `lora_alpha`, NO `scaling_s`, NO `probe_sha256` on pinned `s2a_seqkd_r8`)!
    real_s2a_meta = {
        "run_id": s2a_seq_sp.run_id,
        "is_lora": True,
        "weights_file": "adapter_weights.safetensors",
        "student_model": "Qwen/Qwen3-1.7B-Base",
        "parameterization": "lora",
        "scaling_rule": "alpha_2r",
        "lora_rank": 8,
        "ref_rank": 64,
        "ref_scaling": 2.0,
        "init_lora_weights": None,
        "target_modules": None,
        "spec_hash": s2a_seq_sp.spec_hash,
        "training_hash": "40159b38b8848d5a",
        "dataset_sha256": "0e8c72f8d50c1f3c99133bbcc83ede5f3805e2a1f2175c03b01e17ef1e3e01e7",
        "weights_sha256": s2a_real_w,
        "wise_ft_lambdas": "1.0",
    }
    (b_s2a / "adapter_meta.json").write_text(json.dumps(real_s2a_meta), encoding="utf-8")
    assert camp._validate_registered_bundle_meta_strict(s2a_seq_sp.run_id, b_s2a) == s2a_real_w

    # Falsy `target_modules` coercion (`[]`, `""`, `False`) MUST fail closed (`Astra R15-4`)!
    for bad_tm_falsy in ([], "", False, 0):
        (b_s2a / "adapter_meta.json").write_text(json.dumps({**real_s2a_meta, "target_modules": bad_tm_falsy}), encoding="utf-8")
        with pytest.raises(ValueError, match="zero falsy coercion|target_modules"):
            camp._validate_registered_bundle_meta_strict(s2a_seq_sp.run_id, b_s2a)
    (b_s2a / "adapter_meta.json").write_text(json.dumps(real_s2a_meta), encoding="utf-8")

    # Mandatory G3 with missing `vault_sha256.json` AND matching remote `TRAIN_DONE.json` reaches fallback cleanly (`Astra R15-4`),
    # while cached local `w3_h3_armX` with NEITHER remote authenticator fails closed!
    g3_sp15 = next(s for s in build_wave3_specs() if s.run_id == "w3_g3_qwen3_1p7b_skl_r64_fixedalpha16_lr2e-05_mb4_s42")
    g3_th15 = expected_training_hash_for_wave3_spec(g3_sp15, dataset_sha256=CANONICAL_QWEN3_DATASET_SHA256)
    vroot15 = tmp_path / "r15_vault_root"
    bg3_15 = vroot15 / g3_sp15.run_id
    bg3_15.mkdir(parents=True)
    save_file({"q_proj.lora_A.weight": torch.ones(64, 16)}, str(bg3_15 / "adapter_weights.safetensors"))
    g3_w15 = compute_model_dir_weights_sha256(bg3_15 / "adapter_weights.safetensors")
    # Real `w3_g3_fixedalpha16` historical meta also omitted `lora_alpha` & `scaling_s`!
    (bg3_15 / "adapter_meta.json").write_text(
        json.dumps(
            {
                "run_id": g3_sp15.run_id,
                "is_lora": True,
                "weights_file": "adapter_weights.safetensors",
                "student_model": g3_sp15.student_model,
                "parameterization": "fixed_alpha",
                "scaling_rule": "fixed_alpha",
                "lora_rank": 64,
                "ref_rank": 8,
                "ref_scaling": 2.0,
                "init_lora_weights": None,
                "target_modules": None,
                "spec_hash": g3_sp15.spec_hash,
                "training_hash": g3_th15,
                "dataset_sha256": CANONICAL_QWEN3_DATASET_SHA256,
                "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
                "weights_sha256": g3_w15,
            }
        ),
        encoding="utf-8",
    )
    g3_td_rel = f"llm_neo_stage2_2027/runs/{g3_sp15.run_id}/TRAIN_DONE.json"
    v_store15 = {g3_td_rel: {"run_id": g3_sp15.run_id, "weights_sha256": g3_w15, "training_hash": g3_th15}}

    class _V15Api:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha="rev_v15", private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return list(v_store15.keys())

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            pass

    def _v15_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        p = Path(cache_dir) / filename.replace("/", "__")
        p.write_text(json.dumps(v_store15[filename]), encoding="utf-8")
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _v15_dl)
    assert camp._pull_vaulted_bundle(g3_sp15.run_id, vroot15, _V15Api(), "tok", remote_files=set(v_store15.keys()), inspected_rev="rev_v15") == bg3_15

    # Local cached `w3_h3_armX` with NEITHER `vault_sha256.json` NOR `TRAIN_DONE.json` on remote fails closed (`Astra R15-4`)!
    hx_sp15 = next(s for s in build_wave3_specs() if s.run_id == "w3_h3_armX_traj8b_prob1p7b_skl_r8_lr2e-05_mb4_s42")
    hx_th15 = expected_training_hash_for_wave3_spec(hx_sp15, dataset_sha256=CANONICAL_QWEN3_DATASET_SHA256)
    bhx_15 = vroot15 / hx_sp15.run_id
    bhx_15.mkdir(parents=True)
    save_file({"q_proj.lora_A.weight": torch.ones(8, 16)}, str(bhx_15 / "adapter_weights.safetensors"))
    hx_w15 = compute_model_dir_weights_sha256(bhx_15 / "adapter_weights.safetensors")
    (bhx_15 / "adapter_meta.json").write_text(
        json.dumps(
            {
                "run_id": hx_sp15.run_id,
                "is_lora": True,
                "weights_file": "adapter_weights.safetensors",
                "student_model": hx_sp15.student_model,
                "parameterization": "lora",
                "scaling_rule": "alpha_2r",
                "lora_rank": 8,
                "ref_rank": 64,
                "ref_scaling": 2.0,
                "lora_alpha": 16.0,
                "scaling_s": 2.0,
                "init_lora_weights": None,
                "target_modules": None,
                "spec_hash": hx_sp15.spec_hash,
                "training_hash": hx_th15,
                "dataset_sha256": CANONICAL_QWEN3_DATASET_SHA256,
                "probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
                "weights_sha256": hx_w15,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing remote sidecar"):
        camp._pull_vaulted_bundle(hx_sp15.run_id, vroot15, _V15Api(), "tok", remote_files=set(v_store15.keys()), inspected_rev="rev_v15")

    # Step-2 `p2_*` bundle with tampered `ref_scaling: 2 -> 16` OR omitted `lora_alpha` MUST fail closed (`Astra R15-8B`)!
    p2_kb_sp = next(s for s in build_step2_specs() if s.run_id == "p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s31001")
    bp2_15 = tmp_path / "r15_p2_meta" / p2_kb_sp.run_id
    bp2_15.mkdir(parents=True)
    save_file({"q_proj.lora_A.weight": torch.ones(8, 16)}, str(bp2_15 / "adapter_weights.safetensors"))
    p2_w15 = compute_model_dir_weights_sha256(bp2_15 / "adapter_weights.safetensors")
    base_p2_meta = {
        "run_id": p2_kb_sp.run_id,
        "is_lora": True,
        "weights_file": "adapter_weights.safetensors",
        "student_model": p2_kb_sp.student_model,
        "parameterization": p2_kb_sp.parameterization,
        "scaling_rule": p2_kb_sp.scaling_rule,
        "lora_rank": p2_kb_sp.lora_rank,
        "ref_rank": p2_kb_sp.ref_rank,
        "ref_scaling": 2.0,
        "lora_alpha": 16.0,
        "scaling_s": 2.0,
        "init_lora_weights": None,
        "target_modules": None,
        "spec_hash": p2_kb_sp.spec_hash,
        "weights_sha256": p2_w15,
    }
    (bp2_15 / "adapter_meta.json").write_text(json.dumps({**base_p2_meta, "ref_scaling": 16.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="ref_scaling"):
        camp._validate_registered_bundle_meta_strict(p2_kb_sp.run_id, bp2_15)
    (bp2_15 / "adapter_meta.json").write_text(json.dumps({k: v for k, v in base_p2_meta.items() if k != "lora_alpha"}), encoding="utf-8")
    with pytest.raises(ValueError, match="lora_alpha"):
        camp._validate_registered_bundle_meta_strict(p2_kb_sp.run_id, bp2_15)

    # --- 2. Astra R15-2A/2B, Astra R15-9, & Astra R15-5: Student EOS separation, 2-token text mismatch, mixed 4096 fit, & pre-tokenization SHA check ---
    stu_dir_bad_gc = tmp_path / "qwen3_1p7b_base_drifted"
    stu_dir_bad_gc.mkdir()
    (stu_dir_bad_gc / "config.json").write_text(json.dumps({"_name_or_path": "Qwen/Qwen3-1.7B-Base", "max_position_embeddings": 32768}), encoding="utf-8")
    (stu_dir_bad_gc / "generation_config.json").write_text(json.dumps({"eos_token_id": [151643, 151645]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Qwen3 Base student.*drifted EOS set"):
        cae.resolve_model_eos_id_set(stu_dir_bad_gc)

    bad_gc_type = tmp_path / "bad_gc_elem"
    bad_gc_type.mkdir()
    (bad_gc_type / "generation_config.json").write_text(json.dumps({"eos_token_id": [151643, "bad"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed"):
        cae.resolve_model_eos_id_set(bad_gc_type)

    # 2-token `{"text": "#### 18", "token_ids": [10, 151643]}` fails closed under tokenizer decode reconciliation (`Astra R15-2B`)!
    class _StrictDecodeTok:
        eos_token_id = 151643

        def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
            return [ord(c) for c in text]

        def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
            return "".join("+" if i == 10 else ("<eos>" if (i == 151643 and not skip_special_tokens) else "") for i in ids)

    with pytest.raises(ValueError, match="contradicts .*token_ids"):
        cae.score_termination_intervention_records(
            "gsm8k",
            [{"id": "gsm8k_0", "question": "9+9?", "answer": "18"}],
            [{"text": "#### 18", "token_ids": [10, 151643], "finish_reason": "stop", "stop_reason": None}],
            eos_id_set={151643},
            tokenizer=_StrictDecodeTok(),
        )

    # Mixed `(100 + 2048 <= 4096)` and `(2100 + 1024 <= 4096)` requests fit OLMo-2 `max_position_embeddings=4096`,
    # AND conflicting `raw_stop_reason="\nProblem:"` on exact-cap EOS is NOT erased (`Astra R15-9`)!
    import sys
    import types

    seen_4096: Dict[str, Any] = {}

    class _FakeComp15:
        def __init__(self, text: str, tids: List[int], fin: str, sr: Any) -> None:
            self.text = text
            self.token_ids = tids
            self.finish_reason = fin
            self.stop_reason = sr

    class _FakeLLM15:
        def __init__(self, **kw: Any) -> None:
            seen_4096.update(kw)

        def generate(self, prompts_in: Any, sp: Any, lora_request: Any = None) -> List[Any]:
            mt = int(sp.max_tokens)
            return [
                SimpleNamespace(outputs=[_FakeComp15("+" * (mt - 1), [10] * (mt - 1) + [100257], "length", 999)])
                for _ in prompts_in
            ]

    fake_v15 = types.ModuleType("vllm")
    fake_v15.LLM = _FakeLLM15  # type: ignore[attr-defined]
    fake_v15.SamplingParams = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_v15)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **k: SimpleNamespace(max_position_embeddings=4096))

    class _OlmoLenTok:
        eos_token_id = 100257

        def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
            return [10] * len(text)

        def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
            return "".join("+" for i in ids if i != 100257)

    mixed_out = cae._vllm_generate_multi_batches(
        "allenai/OLMo-2-0425-1B",
        [
            {"tag": "short_p_long_gen", "prompts": ["a" * 100], "max_tokens": 2048},
            {"tag": "long_p_short_gen", "prompts": ["b" * 2100], "max_tokens": 1024},
        ],
        tokenizer=_OlmoLenTok(),
    )
    assert seen_4096["max_model_len"] == 4096
    # Conflicting non-EOS `raw_stop_reason=999` prevented cap-EOS `"length"` -> `"stop"` normalization and preserved `raw_stop_reason`!
    assert mixed_out["short_p_long_gen"][0]["finish_reason"] == "length"
    assert mixed_out["short_p_long_gen"][0]["raw_stop_reason"] == 999
    with pytest.raises(ValueError, match="not permitted under allowed_stop_sequences"):
        cae._verify_decoded_text_matches_token_ids(
            "+" * 10, [10] * 10 + [100257], {100257}, _OlmoLenTok(), "vllm:bad_len_str_stop", raw_stop_reason="\nProblem:", finish_reason="length"
        )

    # Pre-tokenization `NEO_EXPECTED_DATASET_SHA256` rejection (`Astra R15-5`)!
    drifted_ds = tmp_path / "drifted_ds.jsonl"
    drifted_ds.write_text(json.dumps({"id": "0", "prompt": "P", "response": "R"}) + "\n", encoding="utf-8")
    monkeypatch.setenv("NEO_EXPECTED_DATASET_SHA256", "a" * 64)
    with pytest.raises(ValueError, match="Dataset SHA-256 mismatch before tokenization"):
        tkd.compute_expected_total_steps_and_training_hash(
            tkd.TrainKDConfig(run_id="t_r15_5", student_model="Qwen/Qwen3-1.7B-Base", teacher_model=None, dataset_jsonl=str(drifted_ds), output_dir=str(tmp_path / "o15"), objective="ce")
        )
    monkeypatch.delenv("NEO_EXPECTED_DATASET_SHA256", raising=False)

    # --- 3. Full 26-Run Replays for `Astra R15-1`, `R15-2A`, `R15-3A/3B`, `R15-6`, `R15-7A/7B`, `R15-8A`, & `Opus R15-2/R15-3` ---
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"m_{i}": [4, 1] for i in range(2000)}))
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    monkeypatch.setattr(
        orch_r15,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_r15.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )

    r15_store: Dict[str, Any] = {}
    r15_bytes: Dict[str, bytes] = {}
    r15_rev = {"sha": "rev_r15_0001"}
    all_specs15 = build_step2_specs(include_olmo2=True)
    sched15 = build_dual_stream_gpu_schedule(all_specs15, num_cards=3)
    he_ids15 = [f"HumanEval/{i}" for i in range(164)]
    c6_cnts15 = orch_r15.CANONICAL_BENCHMARK_ITEM_COUNTS
    buf15 = io.BytesIO()
    with gzip.GzipFile(fileobj=buf15, mode="wb") as gzf15:
        for bn in orch_r15.CORE6_BENCHMARK_NAMES:
            for idx in range(c6_cnts15[bn]):
                iid = f"HumanEval/{idx}" if bn == "humaneval_plus" else f"{bn}_{idx}"
                gzf15.write((json.dumps({"benchmark": bn, "id": iid, "correct": 1.0, "exec_status": "passed"}) + "\n").encode("utf-8"))
    ok_gz15 = buf15.getvalue()
    ok_benches15 = {bn: {"accuracy": 1.0, "n_items": c6_cnts15[bn]} for bn in orch_r15.CORE6_BENCHMARK_NAMES}
    math_ids15 = [f"m1600_{i:04d}" for i in range(1600)]
    gsm_ids15 = [f"gsm8k_{i}" for i in range(1319)]

    def _populate_r15() -> None:
        r15_store.clear()
        r15_bytes.clear()
        r15_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        r15_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids15, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids15, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            }
        }
        r15_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
                    }
                }
            },
        }
        for sp in all_specs15:
            gh = 100 if "_armKbare_" in sp.run_id else (800 if ("_armKchat_" in sp.run_id and "qwen3" in sp.run_id) else 900)
            mh = 740 if ("_armT_" in sp.run_id and "qwen3" in sp.run_id) else 700
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r15_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id, "macro_avg": 1.0, "paired_file": pf_n, "benchmarks": ok_benches15
            }
            r15_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok_gz15
            r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "ids": math_ids15,
                "fair_first_answer_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
            }
            r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-R15-{sp.seed}"}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-R15-{sp.seed}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": max(gh, 500) / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": gh / 1319.0,
                    "mmlu_raw_r0_acc": 1000 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1150 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {"contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": mh / 1600.0}},
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 88 / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 96 / 164.0},
                        }
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids15[i],
                    "first_answer_correct": (1.0 if i < max(gh, 500) else 0.0),
                    "final_natural_eos": (i < gh),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= gh),
                    "natural_eos_before_next_question": (i < gh),
                    "self_terminated_correct": (1.0 if i < gh else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1150 else 0.0)} for i in range(2000)]
                }
                r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids15, "per_item_scores": [1.0 if i < 88 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids15, "per_item_scores": [1.0 if i < 96 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched15.items():
            r15_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": bound12_r15,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        for sd in (31001, 31002):
            w_rid = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
            kc_rid = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
            w_h = 950
            r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w_rid}.json"] = {
                "run_id": w_rid,
                "weights_sha256": "f" * 64,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sd}", "uuid": f"GPU-R15-{sd}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": w_h / 1319.0,
                    "gsm8k_self_terminated_acc": w_h / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                },
                "gates": {
                    "math_heldout_1600": {"contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": 700 / 1600.0}},
                    "five_bucket_position_kl_1c": {"scalar_kl_full_vocab": 0.199},
                },
            }
            r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{w_rid}.json"] = {
                "run_id": w_rid,
                "ids": math_ids15,
                "fair_first_answer_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < 700 else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{w_rid}.json"] = [
                {
                    "id": gsm_ids15[i],
                    "first_answer_correct": (1.0 if i < w_h else 0.0),
                    "final_natural_eos": (i < 1200),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= 1200),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if i < w_h else 0.0),
                }
                for i in range(1319)
            ]
            r15_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"] = {
                "run_id": w_rid,
                "seed": sd,
                "kl_match_status": "matched",
                "source_kbare_run_id": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}",
                "source_kchat_run_id": kc_rid,
                "kbare_calibration_kl": 0.200,
                "kbare_verification_kl": 0.200,
                "solver_result": {
                    "target_kl": 0.200,
                    "rel_tol": 0.005,
                    "converged_within_tol": True,
                    "converged_within_5pct": True,
                    "lambda_star": 0.875,
                    "achieved_calibration_kl": 0.199,
                    "relative_error": 0.005,
                },
                "lambda_star": 0.875,
                "kchat_lambda_verification_kl": 0.199,
                "verification_relative_error": 0.005,
                "verification_within_5pct": True,
                "w_lambda_gsm8k_natural_eos": 1200 / 1319.0,
                "w_lambda_gsm8k_self_terminated_acc": w_h / 1319.0,
                "kbare_gsm8k_self_terminated_acc": 100 / 1319.0,
                "self_terminated_advantage_over_kbare": (w_h - 100) / 1319.0,
                "preregistered_w_lambda_hypothesis_passed": True,
                "exported_weights_sha256": "f" * 64,
                "dose_response_curve": (
                    [
                        {
                            "lambda": lv,
                            "run_id": (
                                w_rid
                                if lv == 0.875
                                else (kc_rid if lv == 1.0 else f"p2_qwen3_1p7b_armKchat_doselam{str(lv).replace('.', 'p')}_s31001")
                            ),
                            "scalar_kl": 0.15 * lv,
                            "gsm8k_natural_eos_before_delim": (1200 / 1319.0 if lv == 0.875 else (800 / 1319.0 if lv == 1.0 else 0.90)),
                            "gsm8k_self_terminated_acc": (w_h / 1319.0 if lv == 0.875 else (800 / 1319.0 if lv == 1.0 else 0.72)),
                            "heldout1600_fair_first_acc": 700 / 1600.0,
                        }
                        for lv in (0.0, 0.25, 0.5, 0.75, 0.875, 1.0, 1.25)
                    ]
                    if sd == 31001
                    else []
                ),
            }
        _inject_r9_mandatory_store_fields(
            r15_store,
            math_ids=math_ids15,
            gsm_ids=gsm_ids15,
            hq_sha="1" * 64,
            ha_sha="2" * 64,
            s31001_gpu_name="PRO6000_31001",
            s31001_gpu_uuid="GPU-R15-31001",
            bytes_dict=r15_bytes,
        )

    class _R15Api:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha=r15_rev["sha"], private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            assert revision == r15_rev["sha"]
            return list(set(r15_store.keys()) | set(r15_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            for op in operations:
                raw_b = (
                    bytes(op.path_or_fileobj)
                    if isinstance(op.path_or_fileobj, (bytes, bytearray))
                    else Path(op.path_or_fileobj).read_bytes()
                )
                if op.path_in_repo.endswith(".json"):
                    r15_store[op.path_in_repo] = json.loads(raw_b.decode("utf-8"))
                else:
                    r15_bytes[op.path_in_repo] = raw_b

    def _r15_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        assert revision == r15_rev["sha"] and force_download is True and cache_dir is not None
        out_f = Path(cache_dir) / filename.replace("/", "__")
        if filename in r15_bytes:
            out_f.write_bytes(r15_bytes[filename])
            return str(out_f)
        if filename not in r15_store:
            raise FileNotFoundError(filename)
        out_f.write_text(json.dumps(r15_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R15Api(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r15_dl)
    monkeypatch.setattr(camp, "_startup_preflight_banner", lambda *a, **k: {})
    monkeypatch.setattr(
        camp,
        "_collect_hardware_and_stack_provenance",
        lambda: {"assigned_physical_gpu": {"name": "PRO6000_EXT15", "uuid": "GPU-EXT-1515"}, "gpus": [{"index": 0, "name": "PRO6000_EXT15", "uuid": "GPU-EXT-1515"}]},
    )
    monkeypatch.setattr(camp, "verify_frozen_p0_code_sandbox_preflight", lambda: None)
    monkeypatch.setattr(camp, "verify_sidecar_code_sandbox_preflight", lambda: {"positive_passed": True, "negative_rejected": True})

    # Clean baseline passes!
    _populate_r15()
    syn_ok_15 = camp.phase_step2_analyze(tmp_path / "r15_baseline_ok")
    assert syn_ok_15["outcome_tree"]["outcome"] == "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping"

    # R15-1A: Changing 1 Heldout answer (`m1600_0747` `42 -> 43`, changing `gold_map_sha256` while preserving `answers_sha256`) MUST fail closed!
    _populate_r15()
    t3_id = "p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s31003"
    drifted_gold_sha = _canonical_hash({mid: ("43" if mid == "m1600_0747" else "42") for mid in math_ids15})
    r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{t3_id}.json"]["gold_map_sha256"] = drifted_gold_sha
    r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{t3_id}.json"]["gates"]["math_heldout_1600"]["contract_fair_concise_boxed_eos_only"][
        "gold_map_sha256"
    ] = drifted_gold_sha
    with pytest.raises(RuntimeError, match="gold_map_sha256.*authenticated answer-file gold digest"):
        camp.phase_step2_analyze(tmp_path / "r15_1a_held_gold_tamper")

    # R15-1B: Contradictory Heldout `full_output_accuracy = 748/1600 != first_answer_accuracy = 747/1600` with `continued_into_new_question_rate = 0.0` MUST fail closed!
    _populate_r15()
    r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{t3_id}.json"]["gates"]["math_heldout_1600"]["contract_fair_concise_boxed_eos_only"].update(
        {"first_answer_accuracy": 747 / 1600.0, "full_output_accuracy": 748 / 1600.0, "continued_into_new_question_rate": 0.0}
    )
    r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{t3_id}.json"]["fair_first_answer_correct"] = [
        1.0 if i < 747 else 0.0 for i in range(1600)
    ]
    r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{t3_id}.json"]["fair_self_terminated_correct"] = [
        1.0 if i < 747 else 0.0 for i in range(1600)
    ]
    r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{t3_id}.json"]["gates"]["math_heldout_1600"]["contract_fair_concise_boxed_eos_only"][
        "self_terminated_accuracy"
    ] = 747 / 1600.0
    with pytest.raises(RuntimeError, match="exceeds continued_into_new_question_rate"):
        camp.phase_step2_analyze(tmp_path / "r15_1b_held_full_vs_first")

    # R15-2A: Qwen3 Base student run declaring `[151643, 151645]` in `gates.gsm8k_termination_1b.eos_id_set` MUST fail closed!
    _populate_r15()
    kc1_id = "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001"
    r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1_id}.json"]["gates"]["gsm8k_termination_1b"]["eos_id_set"] = [151643, 151645]
    with pytest.raises(RuntimeError, match="drifted `eos_id_set`=\\[151643, 151645\\] != registered \\[151643\\]"):
        camp.phase_step2_analyze(tmp_path / "r15_2a_student_eos_drift")

    # R15-3A: `cyclic_mean_correct=1.0, semantic_mean_logprobs=[-3,-3,-3,-1], semantic_agg_correct=0` AND missing `mcq_gate.answer_key_sha256` BOTH fail closed!
    _populate_r15()
    orig_m0 = r15_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"]["mmlu_strat2000"][0]
    # R15-3A: `cyclic_mean_correct=1.0` (4/4 rotations won by gold) with `semantic_mean_logprobs` strictly favoring wrong option MUST fail closed!
    _populate_r15()
    orig_m0 = r15_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"]["mmlu_strat2000"][0]
    orig_m0.update({"raw_r0_correct": 1.0, "raw_r0_pred_slot": 1, "cyclic_mean_correct": 1.0, "per_rotation_pred_orig_idx": [1, 1, 1, 1], "semantic_mean_logprobs": [-3.0, -3.0, -3.0, -1.0], "semantic_agg_pred": 3, "semantic_agg_correct": 0.0})
    r15_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"]["three_scores_summary"]["mmlu_contract_fair_semantic_acc"] = 1199 / 2000.0
    r15_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"]["gates"]["mcq_cyclic_counterbalancing_1d"]["mmlu_strat2000"]["semantic_agg_accuracy"] = 1199 / 2000.0
    r15_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"]["gates"]["mcq_cyclic_counterbalancing_1d"]["mmlu_strat2000"]["semantic_minus_raw_diff"] = -1 / 2000.0
    with pytest.raises(RuntimeError, match="impossible cyclic_mean_correct=1\\.0.*while semantic_mean_logprobs"):
        camp.phase_step2_analyze(tmp_path / "r15_3a_cyc1_sem0")

    _populate_r15()
    del r15_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"]["gates"]["mcq_cyclic_counterbalancing_1d"]["mmlu_strat2000"]["answer_key_sha256"]
    with pytest.raises(RuntimeError, match="mcq_gate\\.answer_key_sha256"):
        camp.phase_step2_analyze(tmp_path / "r15_3a_missing_gate_ak_sha")

    # R15-3B & Opus R16-2: Changing `K_chat` fair `HumanEval+` score `96 -> 97` while retaining `exclusive_taxonomy_counts["pass"] == 96` MUST fail closed!
    _populate_r15()
    r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{kc1_id}.json"]["humaneval_plus"]["plain_fewshot__no_early_stops__fence_ast_fair"][
        "per_item_scores"
    ][96] = 1.0
    r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1_id}.json"]["gates"]["code_contract_grid_1e"]["humaneval_plus"][
        "plain_fewshot__no_early_stops__fence_ast_fair"
    ]["accuracy"] = 97 / 164.0
    with pytest.raises(RuntimeError, match="contradicts exclusive_taxonomy_counts\\['pass'\\]"):
        camp.phase_step2_analyze(tmp_path / "r15_3b_he_tax_mismatch")

    # R15-7A: Setting `K_bare s31001` `scalar_kl_full_vocab = 0.0` (while `historical = 0.2`) MUST fail closed (preventing C1 conclusion flip)!
    _populate_r15()
    kb1_id = "p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s31001"
    r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kb1_id}.json"]["gates"]["five_bucket_position_kl_1c"]["scalar_kl_full_vocab"] = 0.0
    with pytest.raises(RuntimeError, match="contradicts 5-bucket mass"):
        camp.phase_step2_analyze(tmp_path / "r15_7a_kbare_zero_scalar_kl")

    # R15-7B: `search_trace=[[0.0, 5e-10]]` AND `doselam0p0` `scalar_kl_top64_tail=0.99` BOTH fail closed!
    _populate_r15()
    w1_rep = r15_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]
    w1_rep["solver_result"]["search_trace"][0] = [0.0, 5e-10]
    with pytest.raises(RuntimeError, match="exact 0\\.0 at lambda=0\\.0"):
        camp.phase_step2_analyze(tmp_path / "r15_7b_trace_5e10")

    _populate_r15()
    r15_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armKchat_doselam0p0_s31001.json"]["gates"]["five_bucket_position_kl_1c"][
        "scalar_kl_top64_tail"
    ] = 0.99
    with pytest.raises(RuntimeError, match="zero-dose sidecar.*scalar_kl_top64_tail"):
        camp.phase_step2_analyze(tmp_path / "r15_7b_d0_top64_nonzero")

    # R15-8A: Contradictory top-level `weights_sha256` vs nested `export_probe_consistency_gate.exported_weights_sha256` OR missing gate fails closed!
    _populate_r15()
    r15_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{kb1_id}.json"]["weights_sha256"] = "9" * 64
    with pytest.raises(RuntimeError, match="contradicts top-level weights_sha256"):
        camp.phase_step2_analyze(tmp_path / "r15_8a_contra_top_p0")

    _populate_r15()
    del r15_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{kb1_id}.json"]["provenance"]["export_probe_consistency_gate"]
    with pytest.raises(RuntimeError, match="missing passing `provenance\\.export_probe_consistency_gate`"):
        camp.phase_step2_analyze(tmp_path / "r15_8a_missing_epg")

    # R15-6, R15-8A (Arm P), & Opus R15-3: Pre-CAS `phase_step2_extension_31004` rejects Arm-P P0 tamper, broken sandbox,
    # AND reusable same-GPU `s31004` Arm-R bundle with `samples_consumed=9984` BEFORE committing `STEP2_EXTENSION_31004_LOCK.json`!
    _populate_r15()
    _ = camp.phase_step2_analyze(tmp_path / "r15_ext_elig")
    p1_id = "p2_qwen3_1p7b_armP_prefixonly_align1_std_r8_lr2e-05_s31001"
    r15_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{p1_id}.json"]["weights_sha256"] = "8" * 64
    r15_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{p1_id}.json"]["provenance"]["export_probe_consistency_gate"]["exported_weights_sha256"] = "8" * 64
    with pytest.raises(RuntimeError, match="contradicts sidecar weights_sha256.*armP"):
        camp.phase_step2_extension_31004(tmp_path / "r15_8a_armp_prelock")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r15_store

    _populate_r15()
    _ = camp.phase_step2_analyze(tmp_path / "r15_ext_sbx_elig")
    monkeypatch.setattr(camp, "verify_frozen_p0_code_sandbox_preflight", lambda: (_ for _ in ()).throw(RuntimeError("Simulated broken sandbox preflight")))
    with pytest.raises(RuntimeError, match="Simulated broken sandbox preflight"):
        camp.phase_step2_extension_31004(tmp_path / "r15_opus3_sbx_prelock")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r15_store
    monkeypatch.setattr(camp, "verify_frozen_p0_code_sandbox_preflight", lambda: None)

    _populate_r15()
    _ = camp.phase_step2_analyze(tmp_path / "r15_ext_9984_elig")
    w_9984 = tmp_path / "r15_6_manifest_samples_check"
    sp_r4 = next(s for s in build_step2_extension_31004_specs() if "_armR_" in s.run_id)
    rdir_9984 = w_9984 / "runs_step2_ext31004" / sp_r4.run_id
    rdir_9984.mkdir(parents=True)
    save_file({"q_proj.lora_A.weight": torch.ones(8, 16)}, str(rdir_9984 / "adapter_weights.safetensors"))
    w_sha_9984 = compute_model_dir_weights_sha256(rdir_9984 / "adapter_weights.safetensors")
    pt_9984 = rdir_9984 / "probe_trace.jsonl"
    pt_9984.write_text(
        "\n".join(json.dumps({"run_id": sp_r4.run_id, "step": st_i, "probe/ce": 1.0, "probe/valid_tokens": 512.0}) for st_i in (0, 100, 200, 300, 400, 500, 600, 625)) + "\n",
        encoding="utf-8",
    )
    pt_sha_9984 = hashlib.sha256(pt_9984.read_bytes()).hexdigest()
    ds_sha_r4 = _get_cached_r13_step2_assets()[1]["qwen3_step2_source_r.jsonl"]
    pr_sha_r4 = _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"]
    gpu_9984 = {
        "run_id": sp_r4.run_id,
        "spec_hash": sp_r4.spec_hash,
        "training_hash": "0123456789abcdef",
        "dataset_sha256": ds_sha_r4,
        "probe_sha256": pr_sha_r4,
        "probe_trace_sha256": pt_sha_9984,
        "target_steps": 625,
        "weights_sha256": w_sha_9984,
        "assigned_physical_gpu": {"name": "PRO6000_EXT15", "uuid": "GPU-EXT-1515"},
        "gpus": [{"index": 0, "name": "PRO6000_EXT15", "uuid": "GPU-EXT-1515"}],
        "gpu_devices": [{"index": 0, "name": "PRO6000_EXT15", "uuid": "GPU-EXT-1515"}],
        "host_provenance_history": [{"segment_start_step": 0, "assigned_physical_gpu": {"name": "PRO6000_EXT15", "uuid": "GPU-EXT-1515"}, "gpu_devices": [{"index": 0, "name": "PRO6000_EXT15", "uuid": "GPU-EXT-1515"}]}],
    }
    (rdir_9984 / "adapter_meta.json").write_text(
        json.dumps(
            {
                "run_id": sp_r4.run_id,
                "is_lora": True,
                "weights_file": "adapter_weights.safetensors",
                "student_model": sp_r4.student_model,
                "parameterization": sp_r4.parameterization,
                "scaling_rule": sp_r4.scaling_rule,
                "lora_rank": sp_r4.lora_rank,
                "ref_rank": sp_r4.ref_rank,
                "ref_scaling": sp_r4.ref_scaling,
                "lora_alpha": 16.0,
                "scaling_s": 2.0,
                "init_lora_weights": None,
                "target_modules": None,
                "spec_hash": sp_r4.spec_hash,
                "training_hash": "0123456789abcdef",
                "dataset_sha256": ds_sha_r4,
                "probe_sha256": pr_sha_r4,
                "probe_trace_sha256": pt_sha_9984,
                "weights_sha256": w_sha_9984,
            }
        ),
        encoding="utf-8",
    )
    (rdir_9984 / "training_gpu_provenance.json").write_text(json.dumps(gpu_9984), encoding="utf-8")
    (rdir_9984 / "train_manifest.json").write_text(
        json.dumps({**gpu_9984, "completed_steps": 625, "world_size": 1, "samples_consumed": 9984, "effective_supervised_tokens": 500000, "config": {"per_device_batch_size": 4, "grad_accum_steps": 4, "eval_probe_every": 100}}),
        encoding="utf-8",
    )
    (rdir_9984 / "TRAIN_DONE.json").write_text(
        json.dumps({"status": "train_completed", **gpu_9984, "completed_steps": 625, "steps": 625, "provenance": gpu_9984}),
        encoding="utf-8",
    )
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 10000)
    with pytest.raises(RuntimeError, match="Consumed examples \\(9984\\) != 10000"):
        camp.phase_step2_extension_31004(tmp_path / "r15_6_manifest_samples_check")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r15_store


def test_32_round16_dual_all_blockers_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    Comprehensive closure verification for ALL Round-16 Dual Pre-Run `L`-Gate findings from BOTH
    `Astra-6.3 @ ultra` (`51_prerun_l_gate_round16_astra_ultra.md`, `Astra R16-1..R16-10` + `§5.1..§5.3`) AND
    `Opus-5.5 @ high` (`52_prerun_l_gate_round16_opus55_high.md`, `Opus R16-1..R16-3`):
      1. `Opus R16-1` + `Astra R16-1` + `Astra R16-2`:
         - Legitimate vLLM external stop-string output (`text="42"`, `token_ids` decoding to `"42\nProblem:"`,
           `stop_reason="\nProblem:"`) PASSES `_vllm_generate_multi_batches` when `stop_sequences=["\nProblem:", "\n\nProblem:"]`,
           and FAILS CLOSED when external stops are disabled or `stop_reason` is not in `stop_sequences`;
         - Trailing withheld partial UTF-8 (`\ufffd`) on `"length"` capped output PASSES cleanly;
         - Leading newline erasure (`"\nQuestion:\n#### 18"` vs `"Question:\n#### 18"`) FAILS CLOSED (`zero .strip()`!).
      2. `Opus R16-2` + `Astra R16-5`:
         - Real `score_unstopped_code_generations_grid` output (`classify_code_error -> "pass"`) passes
           `verify_code_grid_paired_and_audit_metrics_strict` end-to-end, while `"passed"` fails closed;
         - Missing `$W_\lambda$` `audit_mcq_paired_*` or `audit_code_grid_paired_*` fails closed in synthesis & pre-CAS!
      3. `Astra R16-3`:
         - Omitting `fair_full_output_correct` + `fair_continued_into_new_question` (`748` first/self-term vs `747` full-output)
           OR missing `plain_4shot_eos_only` OR wrong `plain_4shot_eos_only.eos_id_set` ALL fail closed (blocking Outcome I flip)!
      4. `Astra R16-4`:
         - Unanimous non-gold per-rotation prediction (`per_rotation_pred_orig_idx=[2, 2, 2, 2]` with
           `semantic_mean_logprobs=[-3, -1, -3, -3]`, `semantic_agg_pred=1`, `orig_answer_idx=1`) fails closed (blocking Outcome II flip)!
      5. `Astra R16-6` + `§5.1..§5.3`:
         - Pre-CAS `phase_step2_extension_31004` rejects changed Arm-P P0 probe digest, deleted Arm-P P0 paired archive,
           deleted Arm-P `training_gpu_provenance`, stale `v2.5` shard marker, orphan OLMo artifact when disabled,
           `samples_consumed=10000.99` float truncation, P0 `abs_probe_ce_diff=1.0`, and `resume_state.pt` missing `probe_sha256`!
         - `phase_step2_analyze` rejects `STEP2_EXTENSION_31004_LOCK.json` with `seed=39999` / empty nonce / empty runs!
         - `compute_expected_total_steps_and_training_hash` & `run_train_kd` reject wrong `NEO_EXPECTED_PROBE_SHA256` before tokenization!
         - Generic merged student dir (`step1_merged/w3_g3_gamma1` without `_name_or_path`) enforces `{151643}` and rejects `[151643, 151645]` / `null`,
           and local `config.json` lacking `max_position_embeddings` fails closed!
      6. `Astra R16-7`, `R16-8`, `R16-9`:
         - Extra unregistered backup JSON `audit_metrics_p2_qwen3_1p7b_armKbare_backup.json` (`scalar_kl=0.0`) is IGNORED by `C1` predictor (zero `C1` flip!);
         - Removing split-half KL fields, altering `kchat_lambda_verification_kl` `0.190000 -> 0.189999` across 5% boundary,
           or `search_trace` `λ=1.0` KL contradicting `K_chat` `calibration_half_kl_full_vocab` (even at `λ*=0.875`) ALL fail closed;
         - Mid-evaluation mutation of `K_chat` `adapter_meta.json` (`ref_scaling: 2 -> 16`) during `$W_\lambda$` merges fails closed!
      7. `Opus R16-3` + `Astra R16-10`:
         - Direct `phase_step2_shard(..., shard_idx=0, num_cards=3)` execution:
           (a) when `$W_\lambda$` evaluation raises, uploads raw forensic JSONs FIRST and writes `STEP2_SHARD_0_ERROR.json`;
           (b) when `$W_\lambda$` evaluation succeeds locally but HF upload fails, writes `STEP2_SHARD_0_ERROR.json` and NEVER commits `STEP2_SHARD_0_DONE.json`!
    """
    import gzip
    import hashlib
    import io
    import sys
    import types
    from types import SimpleNamespace
    import huggingface_hub
    import transformers
    from safetensors.torch import save_file

    import neo_modern.contract_audit_eval as cae
    import neo_modern.orchestrator as orch_r16
    import neo_modern.tools.run_post_review_campaign as camp
    import neo_modern.train_kd as tkd
    from neo_modern.data_pipeline import _canonical_hash
    from neo_modern.eval_harness import compute_model_dir_weights_sha256
    from neo_modern.scaling import resolve_scaling_spec
    from neo_modern.step2_supervision_matrix import (
        build_dual_stream_gpu_schedule,
        build_step2_specs,
    )
    from neo_modern.tools.run_post_review_campaign import (
        STEP1_AUDIT_HF_DIR,
        STEP2_AUDIT_HF_DIR,
    )

    repo_root = Path(__file__).resolve().parents[1]
    bound12_r16 = camp.verify_addendum3_preregistration_binding(repo_root / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    assert camp.EXPECTED_ADDENDUM3_VERSION == "addendum_3_v2.11_locked" and len(bound12_r16) == 12

    # --- 1. Opus R16-1 + Astra R16-1 + Astra R16-2: Stop-string vLLM batches, partial UTF-8 on length, & leading-newline strictness ---
    q_tok16 = _DummyByteUTF8Tokenizer()
    q_tok16.eos_token_id = 151643  # type: ignore[assignment]

    class _StopMockVllm:
        def __init__(self, **kw: Any) -> None:
            pass

        def generate(self, prompts_in: Any, sp: Any, lora_request: Any = None) -> List[Any]:
            if getattr(sp, "stop", None):
                # Real vLLM behavior: `text` truncated at `"\nProblem:"`, while `token_ids` retains `"42\nProblem:"`!
                full_tids = q_tok16.encode("42\nProblem:", add_special_tokens=False)
                comp = SimpleNamespace(text="42", token_ids=full_tids, finish_reason="stop", stop_reason="\nProblem:")
            else:
                # `"length"` capped row where vLLM withheld trailing incomplete UTF-8 byte -> tokenizer decode ends with `\ufffd`
                valid_tids = q_tok16.encode("step " * 409 + "ab", add_special_tokens=False)[:2047] + [255 + 4]
                comp = SimpleNamespace(text="step " * 409 + "ab", token_ids=valid_tids, finish_reason="length", stop_reason=None)
            return [SimpleNamespace(outputs=[comp]) for _ in prompts_in]

    fake_vllm16 = types.ModuleType("vllm")
    fake_vllm16.LLM = _StopMockVllm  # type: ignore[attr-defined]
    fake_vllm16.SamplingParams = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm16)
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda mp, *a, **k: SimpleNamespace(max_position_embeddings=32768),
    )

    out_stop_ok = cae._vllm_generate_multi_batches(
        "Qwen/Qwen3-1.7B-Base",
        [
            {"tag": "math_stopped", "prompts": ["Problem: 6*7?\nSolution:"], "max_tokens": 2048, "stop_sequences": ["\nProblem:", "\n\nProblem:"]},
            {"tag": "utf8_capped", "prompts": ["Problem: long\nSolution:"], "max_tokens": 2048, "stop_sequences": None},
        ],
        tokenizer=q_tok16,
    )
    assert out_stop_ok["math_stopped"][0]["text"] == "42" and out_stop_ok["math_stopped"][0]["raw_stop_reason"] == "\nProblem:"
    assert out_stop_ok["utf8_capped"][0]["finish_reason"] == "length"

    # Unrequested stop_reason `"\nAnswer:"` not in `stop_sequences` MUST fail closed!
    with pytest.raises(ValueError, match="not permitted under allowed_stop_sequences"):
        cae._verify_decoded_text_matches_token_ids(
            "42",
            q_tok16.encode("42\nAnswer:", add_special_tokens=False),
            {151643},
            q_tok16,
            "bad_stop",
            allowed_stop_sequences=["\nProblem:"],
            raw_stop_reason="\nAnswer:",
            finish_reason="stop",
        )

    # Astra R16-2: Identical token_ids decoding to `"\nQuestion:\n#### 18"` with supplied text `"Question:\n#### 18"` MUST fail closed!
    delim_tids = q_tok16.encode("\nQuestion:\n#### 18", add_special_tokens=False) + [151643]
    s_true_nl, _ = cae.score_termination_intervention_records(
        "gsm8k",
        [{"id": "gsm8k_0", "question": "Q?", "answer": "18"}],
        [{"text": "\nQuestion:\n#### 18", "token_ids": delim_tids, "finish_reason": "stop", "stop_reason": None}],
        eos_id_set={151643},
        tokenizer=q_tok16,
    )
    assert s_true_nl["self_terminated_accuracy"] == 0.0 and s_true_nl["continued_into_new_question_rate"] == 1.0
    with pytest.raises(ValueError, match="contradicts .*token_ids"):
        cae.score_termination_intervention_records(
            "gsm8k",
            [{"id": "gsm8k_0", "question": "Q?", "answer": "18"}],
            [{"text": "Question:\n#### 18", "token_ids": delim_tids, "finish_reason": "stop", "stop_reason": None}],
            eos_id_set={151643},
            tokenizer=q_tok16,
        )

    # --- 2. Opus R16-2: Real `score_unstopped_code_generations_grid` (`"pass"`) -> `verify_code_grid_paired_and_audit_metrics_strict` ---
    monkeypatch.setattr(cae, "_probe_linux_unshare_support", lambda: False)
    real_exec_iso = cae._execute_isolated_untrusted_python
    real_sbx_calls = {"n": 0}

    def _fast_hybrid_exec_iso(cand_src: str, test_src: str, entry_pt: str, timeout_sec: float = 6.0) -> Tuple[bool, str]:
        real_sbx_calls["n"] += 1
        if real_sbx_calls["n"] <= 4:
            return real_exec_iso(cand_src, test_src, entry_pt, timeout_sec=timeout_sec)
        return ((True, "passed") if "x + 1" in cand_src else (False, "AssertionError"))

    monkeypatch.setattr(cae, "_execute_isolated_untrusted_python", _fast_hybrid_exec_iso)
    he_164_suite = [
        {"id": f"HumanEval/{i}", "question": "def add1(x):\n", "entry_point": "add1", "test_code": "def check(candidate):\n    assert candidate(2) == 3\n"}
        for i in range(164)
    ]
    he_164_gens = [{"text": ("    return x + 1\n" if (i == 0 or (2 <= i < 95)) else "    return x - 1\n")} for i in range(164)]
    real_grid = cae.score_unstopped_code_generations_grid("humaneval_plus", he_164_suite, he_164_gens, protocol_label="plain_fewshot", max_workers=1)
    monkeypatch.setattr(cae, "_execute_isolated_untrusted_python", real_exec_iso)
    assert real_sbx_calls["n"] >= 4
    real_code_paired = {"humaneval_plus": {gk: {"item_ids": gv["item_ids"], "per_item_scores": gv["per_item_scores"]} for gk, gv in real_grid.items()}}
    real_code_am = {
        "run_id": "orig_qwen3_1p7b_base",
        "gates": {"code_contract_grid_1e": {"humaneval_plus": {gk: {kk: vv for kk, vv in gv.items() if kk not in ("per_item_scores", "item_ids")} for gk, gv in real_grid.items()}}},
    }
    _, ver_raw_he, ver_fair_he = camp.verify_code_grid_paired_and_audit_metrics_strict(
        real_code_paired, real_code_am, expected_run_id="orig_qwen3_1p7b_base"
    )
    assert sum(ver_raw_he) == 94.0 and sum(ver_fair_he) == 94.0
    bad_passed_am = json.loads(json.dumps(real_code_am))
    bad_passed_am["gates"]["code_contract_grid_1e"]["humaneval_plus"]["plain_fewshot__no_early_stops__fence_ast_fair"]["exclusive_taxonomy_counts"] = {
        "passed": 94,
        "AssertionError": 70,
    }
    with pytest.raises(RuntimeError, match="non-canonical label 'passed'"):
        camp.verify_code_grid_paired_and_audit_metrics_strict(real_code_paired, bad_passed_am, expected_run_id="orig_qwen3_1p7b_base")

    # --- 3. Astra §5.2 & §5.3: Merged student dir without `_name_or_path`, missing local `max_position_embeddings`, & `NEO_EXPECTED_PROBE_SHA256` ---
    merged_anon_dir = tmp_path / "step1_merged" / "w3_g3_gamma1"
    merged_anon_dir.mkdir(parents=True)
    (merged_anon_dir / "config.json").write_text(json.dumps({"model_type": "qwen3", "max_position_embeddings": 32768}), encoding="utf-8")
    (merged_anon_dir / "generation_config.json").write_text(json.dumps({"eos_token_id": [151643, 151645]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Qwen3 Base student.*drifted EOS set \\[151643, 151645\\] != \\[151643\\]"):
        cae.resolve_model_eos_id_set(merged_anon_dir)
    (merged_anon_dir / "generation_config.json").write_text(json.dumps({"eos_token_id": None}), encoding="utf-8")
    with pytest.raises(ValueError, match="Explicit null eos_token_id"):
        cae.resolve_model_eos_id_set(merged_anon_dir)
    (merged_anon_dir / "generation_config.json").write_text(json.dumps({"eos_token_id": 151643}), encoding="utf-8")
    assert cae.resolve_model_eos_id_set(merged_anon_dir) == {151643}
    (merged_anon_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    with pytest.raises(ValueError, match="config\\.json lacks positive integer max_position_embeddings"):
        cae._vllm_generate_multi_batches(
            str(merged_anon_dir),
            [{"tag": "t", "prompts": ["hi"], "max_tokens": 16}],
            tokenizer=q_tok16,
        )

    ds_ok16 = tmp_path / "ds16.jsonl"
    pr_bad16 = tmp_path / "pr16.jsonl"
    ds_ok16.write_text(json.dumps({"id": "0", "prompt": "P", "response": "R"}) + "\n", encoding="utf-8")
    pr_bad16.write_text(json.dumps({"id": "p0", "prompt": "PP", "response": "PR"}) + "\n", encoding="utf-8")
    monkeypatch.setenv("NEO_EXPECTED_DATASET_SHA256", hashlib.sha256(ds_ok16.read_bytes()).hexdigest())
    monkeypatch.setenv("NEO_EXPECTED_PROBE_SHA256", "b" * 64)
    with pytest.raises(ValueError, match="Probe SHA-256 mismatch before tokenization in compute_expected_total_steps_and_training_hash"):
        tkd.compute_expected_total_steps_and_training_hash(
            tkd.TrainKDConfig(
                run_id="t_r16_probe",
                student_model="Qwen/Qwen3-1.7B-Base",
                teacher_model=None,
                dataset_jsonl=str(ds_ok16),
                probe_jsonl=str(pr_bad16),
                output_dir=str(tmp_path / "o16"),
                objective="ce",
            )
        )
    monkeypatch.delenv("NEO_EXPECTED_DATASET_SHA256", raising=False)
    monkeypatch.delenv("NEO_EXPECTED_PROBE_SHA256", raising=False)

    # --- 4. Full 26-Run Replays for `Astra R16-3..R16-9` + Direct Shard-0 Execution for `Opus R16-3` / `Astra R16-10` ---
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"m_{i}": [4, 1] for i in range(2000)}))
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])
    monkeypatch.setattr(
        orch_r16,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_r16.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )

    r16_store: Dict[str, Any] = {}
    r16_bytes: Dict[str, bytes] = {}
    r16_rev = {"sha": "rev_r16_0001"}
    all_specs16 = build_step2_specs(include_olmo2=True)
    sched16 = build_dual_stream_gpu_schedule(all_specs16, num_cards=3)
    he_ids16 = [f"HumanEval/{i}" for i in range(164)]
    ok_gz16, ok_benches16 = _get_cached_synth_p0_paired_gz()
    math_ids16 = [f"m1600_{i:04d}" for i in range(1600)]
    gsm_ids16 = [f"gsm8k_{i}" for i in range(1319)]

    def _populate_r16() -> None:
        r16_store.clear()
        r16_bytes.clear()
        r16_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        r16_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids16, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids16, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            }
        }
        r16_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {
                "code_contract_grid_1e": {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
                    }
                }
            },
        }
        for sp in all_specs16:
            sd_i = int(sp.seed)
            gpu_p = {"name": f"PRO6000_{sd_i}", "uuid": f"GPU-R16-{sd_i}"}
            gh = 100 if "_armKbare_" in sp.run_id else 800
            mh = 738 if ("_armT_" in sp.run_id and "qwen3" in sp.run_id) else 700
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r16_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "macro_avg": 1.0,
                "paired_file": pf_n,
                "benchmarks": ok_benches16,
            }
            r16_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok_gz16
            r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": gpu_p},
                "training_hardware_and_stack": {"assigned_physical_gpu": gpu_p},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": gh / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                    "mmlu_raw_r0_acc": 1000 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1099 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": mh / 1600.0,
                            "self_terminated_accuracy": mh / 1600.0,
                            "natural_eos_before_next_question_rate": 1.0,
                        },
                    },
                    "code_contract_grid_1e": {
                        "humaneval_plus": {
                            "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 88 / 164.0},
                            "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 93 / 164.0},
                        }
                    },
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": (0.200 if "_armKbare_" in sp.run_id else 0.15),
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": (-1.5 if "_armKbare_" in sp.run_id else 2.5),
                    },
                },
            }
            r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "ids": math_ids16,
                "fair_first_answer_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids16[i],
                    "first_answer_correct": (1.0 if i < gh else 0.0),
                    "final_natural_eos": (i < 1200),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= 1200),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < gh and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"m_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1099 else 0.0)} for i in range(2000)]
                }
                r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids16, "per_item_scores": [1.0 if i < 88 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids16, "per_item_scores": [1.0 if i < 93 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched16.items():
            r16_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": bound12_r16,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        _inject_r9_mandatory_store_fields(
            r16_store,
            math_ids=math_ids16,
            gsm_ids=gsm_ids16,
            hq_sha="1" * 64,
            ha_sha="2" * 64,
            s31001_gpu_name="PRO6000_31001",
            s31001_gpu_uuid="GPU-R16-31001",
            bytes_dict=r16_bytes,
        )

    class _R16Api:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha=r16_rev["sha"], private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            assert revision == r16_rev["sha"]
            return list(set(r16_store.keys()) | set(r16_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            if parent_commit is not None and parent_commit != r16_rev["sha"]:
                raise RuntimeError("412 CAS conflict")
            for op in operations:
                raw_txt = (
                    op.path_or_fileobj.decode("utf-8")
                    if isinstance(op.path_or_fileobj, (bytes, bytearray))
                    else Path(op.path_or_fileobj).read_text(encoding="utf-8")
                )
                r16_store[op.path_in_repo] = json.loads(raw_txt)

    def _r16_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        assert revision == r16_rev["sha"] and force_download is True and cache_dir is not None
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        out_f = cdir / filename.replace("/", "__")
        if filename in r16_bytes:
            out_f.write_bytes(r16_bytes[filename])
            return str(out_f)
        out_f.write_text(json.dumps(r16_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R16Api(), "tok"))
    monkeypatch.setattr(
        camp,
        "_collect_hardware_and_stack_provenance",
        lambda: {"assigned_physical_gpu": {"name": "PRO6000_EXT16", "uuid": "GPU-EXT-1616"}, "gpus": [{"index": 0, "name": "PRO6000_EXT16", "uuid": "GPU-EXT-1616"}]},
    )
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r16_dl)

    _populate_r16()
    base_syn16 = camp.phase_step2_analyze(tmp_path / "r16_baseline_ok")
    assert base_syn16["eligible_for_one_time_31004_extension"] is True
    base_c1_gate = base_syn16["leave_recipe_out_c1_predictor"]["c1_predictive_gate_passed"]

    # R16-3: Omitting BOTH `fair_full_output_correct` and `fair_continued_into_new_question` (`748` first vs `747` full) MUST fail closed!
    _populate_r16()
    t3_id = "p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s31003"
    del r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{t3_id}.json"]["fair_full_output_correct"]
    del r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{t3_id}.json"]["fair_continued_into_new_question"]
    with pytest.raises(RuntimeError, match="missing mandatory `fair_full_output_correct` or `fair_continued_into_new_question`"):
        camp.phase_step2_analyze(tmp_path / "r16_3_omitted_heldout_vecs")

    # R16-4: Unanimous wrong option `per_rotation_pred_orig_idx=[2, 2, 2, 2]` with `semantic_mean_logprobs=[-3, -1, -3, -3]` MUST fail closed!
    _populate_r16()
    kc1_id = "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001"
    m_1099 = r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{kc1_id}.json"]["mmlu_strat2000"][1099]
    m_1099.update(
        {
            "orig_answer_idx": 1,
            "raw_r0_pred_slot": 2,
            "raw_r0_correct": 0.0,
            "cyclic_mean_correct": 0.0,
            "per_rotation_pred_orig_idx": [2, 2, 2, 2],
            "semantic_mean_logprobs": [-3.0, -1.0, -3.0, -3.0],
            "semantic_agg_pred": 1,
            "semantic_agg_correct": 1.0,
        }
    )
    r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1_id}.json"]["three_scores_summary"]["mmlu_contract_fair_semantic_acc"] = 1100 / 2000.0
    r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1_id}.json"]["gates"]["mcq_cyclic_counterbalancing_1d"]["mmlu_strat2000"]["semantic_agg_accuracy"] = 1100 / 2000.0
    r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1_id}.json"]["gates"]["mcq_cyclic_counterbalancing_1d"]["mmlu_strat2000"]["semantic_minus_raw_diff"] = 100 / 2000.0
    with pytest.raises(RuntimeError, match="unanimous per-rotation winner option 2"):
        camp.phase_step2_analyze(tmp_path / "r16_4_unanimous_wrong_sem_win")

    # R16-5: Deleting `$W_\lambda$` `audit_code_grid_paired_*` or `audit_mcq_paired_*` MUST fail closed!
    _populate_r16()
    del r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_p2_qwen3_1p7b_armKchat_klmatched_wlam_s31001.json"]
    with pytest.raises(RuntimeError, match="Missing mandatory KL-matched W_lambda paired HumanEval\\+ file"):
        camp.phase_step2_analyze(tmp_path / "r16_5_missing_wlam_code")

    # R16-6: Pre-CAS `phase_step2_extension_31004` rejects deleted Arm-P P0 paired archive, stale `v2.5` shard marker,
    # P0 `abs_probe_ce_diff=1.0`, `samples_consumed=10000.99`, and `resume_state.pt` missing `probe_sha256` BEFORE CAS!
    p1_id = "p2_qwen3_1p7b_armP_prefixonly_align1_std_r8_lr2e-05_s31001"
    _populate_r16()
    _ = camp.phase_step2_analyze(tmp_path / "r16_6_elig_a")
    del r16_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/paired_{p1_id}.jsonl.gz"]
    with pytest.raises(RuntimeError, match="missing remote P0 paired archive.*armP"):
        camp.phase_step2_extension_31004(tmp_path / "r16_6_del_armp_paired")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r16_store

    _populate_r16()
    _ = camp.phase_step2_analyze(tmp_path / "r16_6_elig_b")
    r16_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_0_DONE.json"]["addendum_version"] = "addendum_3_v2.5_locked"
    with pytest.raises(RuntimeError, match="shard marker.*implementation binding mismatch"):
        camp.phase_step2_extension_31004(tmp_path / "r16_6_stale_shard_ver")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r16_store

    _populate_r16()
    _ = camp.phase_step2_analyze(tmp_path / "r16_6_elig_c")
    r16_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{p1_id}.json"]["provenance"]["export_probe_consistency_gate"].update(
        {"exported_probe_ce": 2.02, "inproc_final_probe_ce": 2.00, "abs_probe_ce_diff": 0.02}
    )
    with pytest.raises(RuntimeError, match="invalid probe CE diff"):
        camp.phase_step2_extension_31004(tmp_path / "r16_6_bad_p0_ce_diff")
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r16_store

    _populate_r16()
    _ = camp.phase_step2_analyze(tmp_path / "r16_6_elig_d")
    w_res_bad = tmp_path / "r16_6_resume_no_probe"
    sp_ext0 = camp.build_step2_extension_31004_specs()[0]
    rdir_res = w_res_bad / "runs_step2_ext31004" / sp_ext0.run_id
    rdir_res.mkdir(parents=True)
    torch.save({"dataset_sha256": _get_cached_r13_step2_assets()[1]["qwen3_step2_source_r.jsonl"], "completed_steps": 100}, str(rdir_res / "resume_state.pt"))
    with pytest.raises(RuntimeError, match="incomplete, corrupt, or mismatched pre-existing resume_state\\.pt"):
        camp.phase_step2_extension_31004(w_res_bad)
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r16_store

    # R16-7: Adding an unregistered duplicate backup JSON `audit_metrics_p2_qwen3_1p7b_armKbare_backup.json` (`scalar_kl=0.0`) NEVER flips C1!
    _populate_r16()
    kb1_id = "p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s31001"
    rogue_backup = json.loads(json.dumps(r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kb1_id}.json"]))
    rogue_backup["gates"]["five_bucket_position_kl_1c"]["scalar_kl_full_vocab"] = 0.0
    r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armKbare_roguebackup_r8_lr2e-05_s31001.json"] = rogue_backup
    syn_with_rogue = camp.phase_step2_analyze(tmp_path / "r16_7_rogue_backup_ignored")
    assert syn_with_rogue["leave_recipe_out_c1_predictor"]["c1_predictive_gate_passed"] is base_c1_gate
    assert syn_with_rogue["leave_recipe_out_c1_predictor"]["n_runs"] == 19

    # R16-8B & R16-8C: `0.190000` sidecar verification KL vs `0.189999` report verification KL across 5% boundary,
    # AND `search_trace` `λ=1.0` KL contradicting `K_chat` `calibration_half_kl_full_vocab` BOTH fail closed!
    _populate_r16()
    w1_id = "p2_qwen3_1p7b_armKchat_klmatched_wlam_s31001"
    r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w1_id}.json"]["gates"]["five_bucket_position_kl_1c"]["verification_half_kl_full_vocab"] = 0.190000
    r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w1_id}.json"]["gates"]["five_bucket_position_kl_1c"]["historical_non_mcq_probe_kl_full_vocab"] = (0.199 + 0.190000) / 2.0
    r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w1_id}.json"]["gates"]["five_bucket_position_kl_1c"]["bucket_kl_full_vocab"] = {b_k: (0.199 + 0.190000) / 2.0 for b_k in camp.FIVE_BUCKET_NAMES}
    r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w1_id}.json"]["gates"]["five_bucket_position_kl_1c"]["scalar_kl_full_vocab"] = (0.199 + 0.190000) / 2.0
    r16_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"].update(
        {"kchat_lambda_verification_kl": 0.189999, "verification_relative_error": 0.050005, "verification_within_5pct": False, "kl_match_status": "not_adjudicable_kl_mismatch", "preregistered_w_lambda_hypothesis_passed": False}
    )
    with pytest.raises(
        RuntimeError,
        match="W_lambda sidecar split-half KLs.*contradict report|contradicts token-weighted calibration\\+verification probe KL",
    ):
        camp.phase_step2_analyze(tmp_path / "r16_8b_boundary_0189999")

    _populate_r16()
    r16_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1_id}.json"]["gates"]["five_bucket_position_kl_1c"].update(
        {
            "calibration_half_kl_full_vocab": 0.15,
            "verification_half_kl_full_vocab": 0.15,
            "historical_non_mcq_probe_kl_full_vocab": 0.15,
            "scalar_kl_full_vocab": 0.15,
            "bucket_kl_full_vocab": {b_k: 0.15 for b_k in camp.FIVE_BUCKET_NAMES},
        }
    )
    with pytest.raises(RuntimeError, match="search_trace.*at lambda=1\\.0.*contradicts K_chat sidecar calibration_half_kl_full_vocab"):
        camp.phase_step2_analyze(tmp_path / "r16_8c_trace_lam1_vs_kchat")

    # --- 5. Opus R16-3 & Astra R16-10: Direct `phase_step2_shard(..., shard_idx=0, num_cards=3)` Execution ---
    _populate_r16()
    monkeypatch.setattr(camp, "STEP1_GATE1A_ANCHOR_IDS", ())
    monkeypatch.setattr(camp, "MANDATORY_GATE1A_VAULTED_IDS", set())
    r16_store[f"{STEP1_AUDIT_HF_DIR}/audit_gate1a_execution_and_bf16_report.json"] = {
        "all_same_card_aa_passed": True,
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": bound12_r16,
        "frozen_hashes": {"eval_harness_sha256": camp.FROZEN_EVAL_HARNESS_SHA256, "data_pipeline_sha256": camp.FROZEN_DATA_PIPELINE_SHA256},
        "probe_sha256": camp.CANONICAL_QWEN3_PROBE_SHA256,
        "probe_item_count": 64,
        "anchors": {"orig_qwen3_1p7b_base": {"same_card_aa_math500": {"gate_1a_passed": True, "n_items": 500, "acc_a": 0.50, "acc_b": 0.50, "abs_acc_diff": 0.0, "correctness_flips": 0, "correctness_flip_rate": 0.0}}},
    }
    monkeypatch.setattr(camp, "_gpu_total_gib", lambda *a, **k: 96.0)
    monkeypatch.setattr(camp, "_gpu_free_gib", lambda *a, **k: 64.0)
    monkeypatch.setattr(camp, "_wait_for_primary_steady_state", lambda *a, **k: None)
    monkeypatch.setattr(camp, "_wait_for_sustained_vram_headroom", lambda *a, **k: True)
    monkeypatch.setattr(camp, "verify_frozen_p0_code_sandbox_preflight", lambda: None)
    monkeypatch.setattr(camp, "verify_sidecar_code_sandbox_preflight", lambda: {"positive_passed": True, "negative_rejected": True})

    def _mock_merge16(bdir: Path, exp_dir: Path, **kw: Any) -> List[Tuple[float, Path]]:
        out_m = Path(exp_dir)
        out_m.mkdir(parents=True, exist_ok=True)
        save_file({"model.weight": torch.ones(2, 2)}, str(out_m / "model.safetensors"))
        return [(1.0, out_m)]

    monkeypatch.setattr(camp, "merge_saved_bundle_to_export_dir", _mock_merge16)

    def _mock_subproc16(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, list) and "neo_modern.orchestrator" in cmd:
            rid_s = cmd[cmd.index("--single_run_id") + 1]
            sp_s = json.loads(cmd[cmd.index("--spec_json") + 1])
            out_root_s = Path(cmd[cmd.index("--output_root") + 1])
            res_dir_s = Path(cmd[cmd.index("--results_dir") + 1])
            ds_p_s = Path(cmd[cmd.index("--dataset_jsonl") + 1])
            pr_p_s = Path(cmd[cmd.index("--probe_jsonl") + 1])
            ds_sha_s = hashlib.sha256(ds_p_s.read_bytes()).hexdigest()
            pr_sha_s = hashlib.sha256(pr_p_s.read_bytes()).hexdigest()
            rdir_s = out_root_s / rid_s
            rdir_s.mkdir(parents=True, exist_ok=True)
            if "--train_only_no_eval" in cmd:
                wf_s = rdir_s / "adapter_weights.safetensors"
                save_file({"q_proj.lora_A.weight": torch.ones(2, 2)}, str(wf_s))
                w_sha_s = compute_model_dir_weights_sha256(wf_s)
                tr_hash_s = "0123456789abcdef"
                pt_f_s = rdir_s / "probe_trace.jsonl"
                pt_f_s.write_text("\n".join(json.dumps({"run_id": rid_s, "step": st_i, "probe/ce": 1.0, "probe/valid_tokens": 512.0}) for st_i in (0, 100, 200, 300, 400, 500, 600, 625)) + "\n", encoding="utf-8")
                pt_sha_s = hashlib.sha256(pt_f_s.read_bytes()).hexdigest()
                gpu_doc_s = {
                    "run_id": rid_s, "spec_hash": sp_s["spec_hash"], "training_hash": tr_hash_s, "dataset_sha256": ds_sha_s,
                    "probe_sha256": pr_sha_s, "probe_trace_sha256": pt_sha_s, "target_steps": 625, "weights_sha256": w_sha_s,
                    "assigned_physical_gpu": {"name": "PRO6000_EXT16", "uuid": "GPU-EXT-1616"},
                    "gpus": [{"index": 0, "name": "PRO6000_EXT16", "uuid": "GPU-EXT-1616"}],
                    "gpu_devices": [{"index": 0, "name": "PRO6000_EXT16", "uuid": "GPU-EXT-1616"}],
                    "host_provenance_history": [{"segment_start_step": 0, "assigned_physical_gpu": {"name": "PRO6000_EXT16", "uuid": "GPU-EXT-1616"}, "gpu_devices": [{"index": 0, "name": "PRO6000_EXT16", "uuid": "GPU-EXT-1616"}]}],
                }
                _sc_s = resolve_scaling_spec(sp_s["parameterization"], sp_s["scaling_rule"], lora_rank=sp_s["lora_rank"], ref_rank=sp_s["ref_rank"], ref_scaling=sp_s["ref_scaling"])
                (rdir_s / "adapter_meta.json").write_text(json.dumps({"run_id": rid_s, "is_lora": True, "weights_file": "adapter_weights.safetensors", "student_model": sp_s["student_model"], "parameterization": sp_s["parameterization"], "scaling_rule": sp_s["scaling_rule"], "lora_rank": sp_s["lora_rank"], "ref_rank": sp_s["ref_rank"], "ref_scaling": sp_s["ref_scaling"], "lora_alpha": float(_sc_s.lora_alpha), "scaling_s": float(_sc_s.expected_scaling), "init_lora_weights": None, "target_modules": None, "spec_hash": sp_s["spec_hash"], "training_hash": tr_hash_s, "dataset_sha256": ds_sha_s, "weights_sha256": w_sha_s, "probe_sha256": pr_sha_s, "probe_trace_sha256": pt_sha_s}), encoding="utf-8")
                (rdir_s / "train_metrics.jsonl").write_text(json.dumps({"step": 625, "loss": 1.0}) + "\n", encoding="utf-8")
                (rdir_s / "training_gpu_provenance.json").write_text(json.dumps(gpu_doc_s), encoding="utf-8")
                (rdir_s / "train_manifest.json").write_text(json.dumps({**gpu_doc_s, "completed_steps": 625, "world_size": 1, "samples_consumed": 10000, "effective_supervised_tokens": 500000, "config": {"per_device_batch_size": 4, "grad_accum_steps": 4, "eval_probe_every": 100}}), encoding="utf-8")
                (rdir_s / "TRAIN_DONE.json").write_text(json.dumps({"status": "train_completed", "run_id": rid_s, "spec_hash": sp_s["spec_hash"], "training_hash": tr_hash_s, "dataset_sha256": ds_sha_s, "probe_sha256": pr_sha_s, "probe_trace_sha256": pt_sha_s, "weights_sha256": w_sha_s, "target_steps": 625, "completed_steps": 625, "steps": 625, "provenance": gpu_doc_s}), encoding="utf-8")
            elif "--eval_pending_only" in cmd:
                sp_obj = next(s for s in all_specs16 if s.run_id == rid_s)
                eh_s = camp._expected_eval_hash_for_spec(sp_obj)
                c6_s = camp._expected_core6_eval_hash_for_spec(sp_obj)
                exp_m_p = _mock_merge16(rdir_s, tmp_path / "_exp_tmp16" / rid_s)[0][1]
                exp_w_sha = compute_model_dir_weights_sha256(exp_m_p)
                src_w_sha = json.loads((rdir_s / "TRAIN_DONE.json").read_text(encoding="utf-8"))["weights_sha256"]
                tr_hash_s = "0123456789abcdef"
                pf_s = res_dir_s / f"paired_{rid_s}.jsonl.gz"
                res_dir_s.mkdir(parents=True, exist_ok=True)
                pf_s.write_bytes(ok_gz16)
                pf_sha_s = hashlib.sha256(ok_gz16).hexdigest()
                mp_s = res_dir_s / f"metrics_{rid_s}.json"
                mp_s.write_text(json.dumps({"run_id": rid_s, "macro_avg": 1.0, "weights_sha256": exp_w_sha, "source_weights_sha256": src_w_sha, "training_hash": tr_hash_s, "paired_file": str(pf_s), "benchmarks": ok_benches16, "provenance": {"spec_hash": sp_obj.spec_hash, "eval_hash": eh_s, "core6_eval_hash": c6_s, "training_hash": tr_hash_s, "source_weights_sha256": src_w_sha, "weights_sha256": exp_w_sha, "wise_ft_scale": 1.0, "export_probe_consistency_gate": {"passed": True, "run_id": rid_s, "probe_sha256": pr_sha_s, "exported_weights_sha256": exp_w_sha, "source_weights_sha256": src_w_sha, "training_hash": tr_hash_s, "inproc_final_step": 625, "exported_probe_ce": 1.0, "inproc_final_probe_ce": 1.0, "exported_valid_tokens": 512.0, "inproc_valid_tokens": 512.0, "abs_probe_ce_diff": 0.0}}}), encoding="utf-8")
                mp_sha_s = hashlib.sha256(mp_s.read_bytes()).hexdigest()
                ev_prov_s = {"spec_hash": sp_obj.spec_hash, "eval_hash": eh_s, "core6_eval_hash": c6_s, "training_hash": tr_hash_s, "source_weights_sha256": src_w_sha, "weights_sha256": exp_w_sha}
                (rdir_s / "EVAL_DONE.json").write_text(json.dumps({"run_id": rid_s, "status": "completed", **ev_prov_s, "provenance": ev_prov_s}), encoding="utf-8")
                (rdir_s / "VERIFIED.json").write_text(json.dumps({"run_id": rid_s, "status": "verified", **ev_prov_s, "provenance": ev_prov_s, "variants": [{"run_id": rid_s, "metrics_file": str(mp_s), "metrics_sha256": mp_sha_s, "paired_sha256": pf_sha_s, **ev_prov_s}]}), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    def _mock_three_score16(model_path: str, *, run_id: str, out_dir: Path, **kw: Any) -> Dict[str, Any]:
        am_s = {"run_id": run_id, "weights_sha256": compute_model_dir_weights_sha256(model_path), "hardware_and_stack": camp._collect_hardware_and_stack_provenance(), "three_scores_summary": {"gsm8k_first_answer_acc": 0.7, "gsm8k_self_terminated_acc": 0.7, "gsm8k_natural_eos_before_delim": 0.9}}
        (out_dir / f"audit_metrics_{run_id}.json").write_text(json.dumps(am_s), encoding="utf-8")
        return am_s

    monkeypatch.setattr(camp.subprocess, "run", _mock_subproc16)
    monkeypatch.setattr(camp.subprocess, "call", lambda cmd, *a, **kw: _mock_subproc16(cmd, *a, **kw).returncode)
    monkeypatch.setattr(camp, "_run_three_score_audit_in_subprocess", _mock_three_score16)

    # Case A (`Opus R15-2`): `$W_\lambda$` raises AFTER writing partial `doselam0p0` JSON -> uploads forensic JSON FIRST, then records `STEP2_SHARD_0_ERROR.json`!
    wlam_commit_msgs: List[str] = []
    orig_cc16 = _R16Api.create_commit

    def _fail_wlam_eval(*, seed: int, res_audit_dir: Path, **kw: Any) -> Dict[str, Any]:
        (res_audit_dir / f"audit_metrics_p2_qwen3_1p7b_armKchat_doselam0p0_s{seed}.json").write_text(
            json.dumps({"run_id": f"p2_qwen3_1p7b_armKchat_doselam0p0_s{seed}", "forensic": True}), encoding="utf-8"
        )
        raise RuntimeError("Simulated W_lambda evaluation failure")

    def _track_cc16(self: Any, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
        wlam_commit_msgs.append(commit_message)
        if "[neo-step2-wlambda]" in commit_message:
            raise RuntimeError("Simulated HF 429 during W_lambda upload")
        for op in operations:
            if op.path_in_repo.endswith(".json"):
                r16_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    monkeypatch.setattr(_R16Api, "create_commit", _track_cc16)
    monkeypatch.setattr(camp, "_run_kl_matched_w_lambda_evaluation", _fail_wlam_eval)
    w_s0_forensic = tmp_path / "r16_shard0_forensic"
    with pytest.raises(RuntimeError, match="incomplete shard checklist"):
        camp.phase_step2_shard(w_s0_forensic, shard_idx=0, num_cards=3)
    assert any("[neo-step2-wlambda-forensic]" in m for m in wlam_commit_msgs)
    assert f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armKchat_doselam0p0_s31001.json" in r16_store
    assert (w_s0_forensic / "STEP2_SHARD_0_ERROR.json").is_file()
    assert not (w_s0_forensic / "STEP2_SHARD_0_DONE.json").exists()

    # Case B (`Opus R16-3` & `Astra R16-10`): `$W_\lambda$` succeeds locally, but HF upload raises -> NEVER publishes `STEP2_SHARD_0_DONE.json`!
    wlam_commit_msgs.clear()
    monkeypatch.setattr(camp.time, "sleep", lambda *_: None)

    def _ok_wlam_eval(*, seed: int, res_audit_dir: Path, **kw: Any) -> Dict[str, Any]:
        doc_ok = {"seed": seed, "run_id": f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{seed}"}
        (res_audit_dir / f"kl_matched_w_lambda_s{seed}.json").write_text(json.dumps(doc_ok), encoding="utf-8")
        return doc_ok

    monkeypatch.setattr(camp, "_run_kl_matched_w_lambda_evaluation", _ok_wlam_eval)
    w_s0_upfail = tmp_path / "r16_shard0_upload_fail"
    with pytest.raises(RuntimeError, match="w_lambda_s31001_hf_upload_failed"):
        camp.phase_step2_shard(w_s0_upfail, shard_idx=0, num_cards=3)
    assert sum(1 for m in wlam_commit_msgs if "[neo-step2-wlambda]" in m) == 3  # 3 retries attempted!
    assert (w_s0_upfail / "STEP2_SHARD_0_ERROR.json").is_file()
    assert not (w_s0_upfail / "STEP2_SHARD_0_DONE.json").exists()
    monkeypatch.setattr(_R16Api, "create_commit", orig_cc16)


def test_33_round17_dual_all_blockers_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    Comprehensive executable closure verification for ALL Round-17 findings (`Astra R17-1..R17-10` + `Opus N1..N3`):
      1. `Astra R17-1`: Single canonical `skip_special_tokens=True` decoding rejects `"\n<|im_start|>Question:\n#### 18"`
         when non-EOS special token `3` (`<|im_start|>`) sits between `\n` and `Question:`, scoring `"\nQuestion:\n#### 18"`
         uniquely (`self_terminated_correct == 0.0`).
      2. `Astra R17-2` & `Opus N3`:
         - Claimed external stop `stop_reason="\nProblem:"` on `token_ids` decoding to `"42"` (without decoded delimiter) FAILS CLOSED;
         - Trailing withheld incomplete UTF-8 bytes (`[244]`) PASS on BOTH `"length"` and EOS `"stop"` rows, whereas stripping
           a complete literal `U+FFFD` replacement-character token sequence (`tok.encode("\ufffd")`) FAILS CLOSED!
      3. `Astra R17-3`: Mandatory `per_rotation_semantic_logprobs` with slot-order tie-break reconstruction rejects
         unanimous `[2, 2, 2, 2]` with swapped near-tie `[-3.0, -1.0, -1.0000005, -3.0]`.
      4. `Astra R17-4`: All 4 `HumanEval+` `plain_fewshot` grid cells are mandatory; mutating `no_early_stops__fence_ast_fair`
         `91 -> 92` while `offline_default_stops__fence_ast_fair` stays `91` with `offline_stop_hit_rate=0.0` FAILS CLOSED.
      5. `Opus N2` & `Astra R17-5` & `Astra R17-6`:
         - 3-field `{dataset_sha256, probe_sha256, completed_steps}` `resume_state.pt` FAILS CLOSED BEFORE CAS, whereas a
           genuine trainer-shaped `global_step` checkpoint PASSES pre-CAS validation;
         - Foreign `archive/STEP2_SHARD_90_DONE.json` replacing canonical `STEP2_SHARD_{0,1,2}_DONE.json` FAILS CLOSED;
         - Malformed 4-seed `STEP2_EXTENSION_31004_LOCK.json` (missing `addendum_version`, `parent_commit="xxxx"`,
           `launcher_nonce="xxxxxxxx"`, `done.seed=39999`, or missing `step2_runs/*/adapter_bundle.tar.gz`) FAILS CLOSED.
      6. `Astra R17-7` & `Astra R17-8`:
         - `null` or `"NaN"` `terminal_eos_vs_top_continuation_log_odds_median_stu` on Arm R FAILS CLOSED;
         - Omitting split-half probe KL fields on Arm R/N/T/P/E FAILS CLOSED;
         - `0.199` K_chat sidecar calibration KL vs `0.198999` `λ=1.0` `search_trace` across `0.5%` boundary FAILS CLOSED;
         - `λ* == 0.75` contradicting `doselam0p75` KLs/endpoints FAILS CLOSED.
      7. `Astra R17-9` & `Astra R17-10`:
         - Gate-1A `acc_a=0.25, acc_b=0.75, abs_acc_diff=0.0` or `merged_bf16_probe_ce=3.0, runtime_fp32_lora_probe_ce=2.0, abs_probe_ce_diff=0.0` FAILS CLOSED;
         - Teacher trajectory validator rejects 2-token `"12345"` while accepting `<think>\n\n</think>\n\nHi` (`teacher_stripped_tokens=5`).
    """
    from types import SimpleNamespace
    import huggingface_hub
    import neo_modern.contract_audit_eval as cae
    import neo_modern.orchestrator as orch_mod
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.data_pipeline import _canonical_hash
    from neo_modern.train_kd import TrainKDConfig, _compute_training_hash

    assert camp.EXPECTED_ADDENDUM3_VERSION == "addendum_3_v2.11_locked"
    bound17 = camp.verify_addendum3_preregistration_binding(
        Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
    )
    assert len(bound17) == 12

    # --- 1. Astra R17-1: Special token `3` (`<|im_start|>`) outside EOS set `{1}` resolves uniquely to `skip_special_tokens=True` ---
    class _Special151644Tok(_DummyByteUTF8Tokenizer):
        def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
            out_parts: List[str] = []
            buf = bytearray()
            for raw_i in ids:
                tid = int(raw_i)
                if tid in (0, 1, 2, 151643, 151644):
                    if buf:
                        out_parts.append(buf.decode("utf-8", errors="replace"))
                        buf.clear()
                    if not skip_special_tokens:
                        if tid in (1, 151643):
                            out_parts.append("<|endoftext|>")
                        elif tid == 151644:
                            out_parts.append("<|im_start|>")
                    continue
                if 4 <= tid < 260:
                    buf.append(tid - 4)
            if buf:
                out_parts.append(buf.decode("utf-8", errors="replace"))
            return "".join(out_parts)

    sp_tok17 = _Special151644Tok(eos_id=151643)
    ambig_tids = (
        sp_tok17.encode("\n", add_special_tokens=False)
        + [151644]
        + sp_tok17.encode("Question:\n#### 18", add_special_tokens=False)
        + [151643]
    )
    with pytest.raises(ValueError, match="contradicts .*canonical"):
        cae.score_termination_intervention_records(
            "gsm8k",
            [{"id": "gsm8k_0", "question": "Q?", "answer": "18"}],
            [{"text": "\n<|im_start|>Question:\n#### 18", "token_ids": ambig_tids, "finish_reason": "stop", "stop_reason": None}],
            eos_id_set={151643},
            tokenizer=sp_tok17,
        )
    s_canon17, _ = cae.score_termination_intervention_records(
        "gsm8k",
        [{"id": "gsm8k_0", "question": "Q?", "answer": "18"}],
        [{"text": "\nQuestion:\n#### 18", "token_ids": ambig_tids, "finish_reason": "stop", "stop_reason": None}],
        eos_id_set={151643},
        tokenizer=sp_tok17,
    )
    assert s_canon17["self_terminated_accuracy"] == 0.0 and s_canon17["continued_into_new_question_rate"] == 1.0

    # --- 2. Astra R17-2 & Opus N3: Nonexistent external stop rejected; incomplete UTF-8 on EOS accepted; literal `\ufffd` stripping rejected ---
    with pytest.raises(ValueError, match="lacks matching decoded stop delimiter"):
        cae._verify_decoded_text_matches_token_ids(
            "42",
            sp_tok17.encode("42", add_special_tokens=False),
            {151643},
            sp_tok17,
            "fake_ext_stop",
            allowed_stop_sequences=["\nProblem:"],
            raw_stop_reason="\nProblem:",
            finish_reason="stop",
        )
    # Genuine incomplete trailing UTF-8 byte `[244]` (`0xF0` + 4) on EOS-terminated `"stop"` row PASSES (`Opus N3`)!
    eos_partial_utf8 = sp_tok17.encode("42", add_special_tokens=False) + [244, 151643]
    assert (
        cae._verify_decoded_text_matches_token_ids(
            "42",
            eos_partial_utf8,
            {151643},
            sp_tok17,
            "eos_partial_utf8_ok",
            finish_reason="stop",
        )
        == "42"
    )
    # Complete literal `\ufffd` sequence CANNOT be stripped (`Astra R17-2`)!
    lit_ufffd_eos = sp_tok17.encode("42\ufffd", add_special_tokens=False) + [151643]
    with pytest.raises(ValueError, match="contradicts .*canonical"):
        cae._verify_decoded_text_matches_token_ids(
            "42",
            lit_ufffd_eos,
            {151643},
            sp_tok17,
            "strip_complete_ufffd_bad",
            finish_reason="length",
        )

    # --- 3. Astra R17-9: Gate-1A derived metric contradictions fail closed ---
    bad_g1a_aa = {
        "all_same_card_aa_passed": True,
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": bound17,
        "frozen_hashes": {"eval_harness_sha256": camp.FROZEN_EVAL_HARNESS_SHA256, "data_pipeline_sha256": camp.FROZEN_DATA_PIPELINE_SHA256},
        "probe_sha256": camp.CANONICAL_QWEN3_PROBE_SHA256,
        "probe_item_count": 64,
        "anchors": {
            "orig_qwen3_1p7b_base": {
                "same_card_aa_math500": {"gate_1a_passed": True, "n_items": 500, "acc_a": 0.25, "acc_b": 0.75, "abs_acc_diff": 0.0, "correctness_flips": 250, "correctness_flip_rate": 0.0}
            },
            **{
                aid: {
                    "same_card_aa_math500": {"gate_1a_passed": True, "n_items": 500, "acc_a": 0.50, "acc_b": 0.50, "abs_acc_diff": 0.0, "correctness_flips": 0, "correctness_flip_rate": 0.0},
                    "pytorch_fp32_lora_vs_bf16_merged_probe": {"total_valid_tokens": 512, "probe_sha256": camp.CANONICAL_QWEN3_PROBE_SHA256, "probe_item_count": 64, "merged_bf16_probe_ce": 3.0, "runtime_fp32_lora_probe_ce": 2.0, "abs_probe_ce_diff": 0.0, "next_token_argmax_agreement_rate": 0.99},
                    "vllm_merged_vs_runtime_lora_math500": {"n_items": 500, "acc_a": 0.50, "acc_b": 0.50, "abs_acc_diff": 0.0, "correctness_flips": 0, "correctness_flip_rate": 0.0},
                }
                for aid in camp.MANDATORY_GATE1A_VAULTED_IDS
            },
        },
    }
    with pytest.raises(RuntimeError, match="contradicts \\|acc_a - acc_b\\|"):
        camp.validate_gate1a_report_strict(bad_g1a_aa)
    bad_g1a_aa["anchors"]["orig_qwen3_1p7b_base"]["same_card_aa_math500"] = {
        "gate_1a_passed": True, "n_items": 500, "acc_a": 0.50, "acc_b": 0.50, "abs_acc_diff": 0.0, "correctness_flips": 0, "correctness_flip_rate": 0.0
    }
    with pytest.raises(RuntimeError, match="contradicts \\|merged - runtime\\|"):
        camp.validate_gate1a_report_strict(bad_g1a_aa)

    # --- 4. Astra R17-3, R17-4, R17-5, R17-6, R17-7, R17-8: Full 26-Run Synthesis & Pre-CAS Matrix Counterexamples ---
    monkeypatch.setattr(
        orch_mod,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_mod.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"mmlu_{i}": [4, 1] for i in range(2000)}))
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"])

    r17_store: Dict[str, Any] = {}
    r17_bytes: Dict[str, bytes] = {}
    r17_rev = {"sha": "rev_r17_0001"}
    all_specs17 = build_step2_specs()
    sched17 = build_dual_stream_gpu_schedule(all_specs17, num_cards=3)
    ok_gz17, ok_benches17 = _get_cached_synth_p0_paired_gz()
    math_ids17 = [f"math1600_{i}" for i in range(1600)]
    gsm_ids17 = [f"gsm8k_{i}" for i in range(1319)]
    he_ids17 = [f"HumanEval/{i}" for i in range(164)]

    def _populate_r17() -> None:
        r17_store.clear()
        r17_bytes.clear()
        r17_rev["sha"] = "rev_r17_0001"
        r17_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"mmlu_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        r17_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids17, "per_item_scores": [1.0 if i < 94 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids17, "per_item_scores": [1.0 if i < 94 else 0.0 for i in range(164)]},
            }
        }
        r17_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {"code_contract_grid_1e": {"humaneval_plus": {"plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 94 / 164.0}, "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 94 / 164.0}}}},
        }
        for sp in all_specs17:
            gpu_tag = "PRO6000_EXT17" if sp.seed == 31001 else f"PRO6000_S{sp.seed}"
            gpu_u = "GPU-EXT-1717" if sp.seed == 31001 else f"GPU-S{sp.seed}"
            g_hits = 100 if "_armKbare_" in sp.run_id else 1100
            m_hits = 738 if ("_armT_" in sp.run_id and "qwen3" in sp.run_id) else 700
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r17_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {"run_id": sp.run_id, "macro_avg": 1.0, "paired_file": pf_n, "benchmarks": ok_benches17}
            r17_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok_gz17
            r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": gpu_tag, "uuid": gpu_u}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": gpu_tag, "uuid": gpu_u}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": g_hits / 1319.0,
                    "gsm8k_self_terminated_acc": g_hits / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                    "mmlu_raw_r0_acc": 1000 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1099 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {"contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": m_hits / 1600.0}},
                    "code_contract_grid_1e": {"humaneval_plus": {"plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 90 / 164.0}, "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 91 / 164.0}}},
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "ids": math_ids17,
                "fair_first_answer_correct": [1.0 if i < m_hits else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < m_hits else 0.0 for i in range(1600)],
            }
            r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {"id": gsm_ids17[i], "first_answer_correct": (1.0 if i < g_hits else 0.0), "natural_eos_before_next_question": (i < 1200), "self_terminated_correct": (1.0 if i < g_hits else 0.0)}
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"mmlu_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1099 else 0.0)} for i in range(2000)]
                }
                r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids17, "per_item_scores": [1.0 if i < 90 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids17, "per_item_scores": [1.0 if i < 91 else 0.0 for i in range(164)]},
                    }
                }
        for c_i, str_i in sched17.items():
            r17_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_i}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": bound17,
                "runs_completed": str_i["primary_kd_stream"] + str_i["companion_ce_stream"],
            }
        _inject_r9_mandatory_store_fields(
            r17_store,
            math_ids=math_ids17,
            gsm_ids=gsm_ids17,
            hq_sha="1" * 64,
            ha_sha="2" * 64,
            s31001_gpu_name="PRO6000_EXT17",
            s31001_gpu_uuid="GPU-EXT-1717",
            bytes_dict=r17_bytes,
        )

    class _R17Api:
        def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
            return SimpleNamespace(sha=r17_rev["sha"], private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return list(set(r17_store.keys()) | set(r17_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            for op in operations:
                if op.path_in_repo.endswith(".json"):
                    r17_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))
            r17_rev["sha"] = "rev_r17_0002"

    dl_r17 = tmp_path / "dl_r17"
    dl_r17.mkdir()

    def _r17_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        out_f = Path(cache_dir or dl_r17) / filename.replace("/", "__")
        if filename in r17_bytes:
            out_f.write_bytes(r17_bytes[filename])
            return str(out_f)
        out_f.write_text(json.dumps(r17_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R17Api(), "tok"))
    monkeypatch.setattr(
        camp,
        "_collect_hardware_and_stack_provenance",
        lambda: {"assigned_physical_gpu": {"name": "PRO6000_EXT17", "uuid": "GPU-EXT-1717"}, "gpus": [{"index": 0, "name": "PRO6000_EXT17", "uuid": "GPU-EXT-1717"}]},
    )
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r17_dl)
    monkeypatch.setattr(camp, "verify_frozen_p0_code_sandbox_preflight", lambda: None)
    monkeypatch.setattr(camp, "verify_sidecar_code_sandbox_preflight", lambda: {"positive_passed": True, "negative_rejected": True})

    _populate_r17()
    syn17_ok = camp.phase_step2_analyze(tmp_path / "r17_base_ok")
    assert syn17_ok["eligible_for_one_time_31004_extension"] is True

    # R17-3: Swapping near-tie `[-3, -1.0000005, -1, -3]` -> `[-3, -1, -1.0000005, -3]` on unanimous `[2, 2, 2, 2]` FAILS CLOSED!
    _populate_r17()
    kc1 = "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001"
    m_item = r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{kc1}.json"]["mmlu_strat2000"][1099]
    m_item.update(
        {
            "orig_answer_idx": 1,
            "raw_r0_pred_slot": 2,
            "raw_r0_correct": 0.0,
            "cyclic_mean_correct": 0.0,
            "per_rotation_pred_orig_idx": [2, 2, 2, 2],
            "per_rotation_semantic_logprobs": [[-3.0, -1.0000005, -1.0, -3.0] for _ in range(4)],
            "semantic_mean_logprobs": [-3.0, -1.0, -1.0000005, -3.0],
            "semantic_agg_pred": 1,
            "semantic_agg_correct": 1.0,
        }
    )
    r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1}.json"]["three_scores_summary"]["mmlu_contract_fair_semantic_acc"] = 1100 / 2000.0
    r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1}.json"]["gates"]["mcq_cyclic_counterbalancing_1d"]["mmlu_strat2000"]["semantic_agg_accuracy"] = 1100 / 2000.0
    r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1}.json"]["gates"]["mcq_cyclic_counterbalancing_1d"]["mmlu_strat2000"]["semantic_minus_raw_diff"] = 100 / 2000.0
    with pytest.raises(RuntimeError, match="unanimous per-rotation winner option 2|recomputed rotation mean"):
        camp.phase_step2_analyze(tmp_path / "r17_3_neartie_mcq")

    # R17-4: Mutating ONLY `no_early_stops__fence_ast_fair` `91 -> 92` while `offline_default_stops__fence_ast_fair` stays `91` with `offline_stop_hit_rate=0.0` FAILS CLOSED!
    _populate_r17()
    r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{kc1}.json"]["humaneval_plus"]["plain_fewshot__no_early_stops__fence_ast_fair"]["per_item_scores"][91] = 1.0
    r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1}.json"]["gates"]["code_contract_grid_1e"]["humaneval_plus"]["plain_fewshot__no_early_stops__fence_ast_fair"].update(
        {"accuracy": 92 / 164.0, "exclusive_taxonomy_counts": {"pass": 92, "AssertionError": 72}}
    )
    with pytest.raises(RuntimeError, match="> offline_stop_hits=0"):
        camp.phase_step2_analyze(tmp_path / "r17_4_he_grid_diff")

    # R17-6: Replacing canonical 3 shard markers with `archive/STEP2_SHARD_90_DONE.json` FAILS CLOSED, AND malformed 4-seed lock FAILS CLOSED!
    _populate_r17()
    all_rids17 = [s.run_id for s in all_specs17]
    for _ci in (0, 1, 2):
        del r17_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{_ci}_DONE.json"]
    r17_store[f"{STEP2_AUDIT_HF_DIR}/archive/STEP2_SHARD_90_DONE.json"] = {
        "status": "done",
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": bound17,
        "runs_completed": all_rids17,
    }
    with pytest.raises(RuntimeError, match="!= canonical 3-shard locations"):
        camp.phase_step2_analyze(tmp_path / "r17_6_foreign_shard90")

    _populate_r17()
    syn3_for_lock = camp.phase_step2_analyze(tmp_path / "r17_6_elig3")
    elig_sha17 = _canonical_hash(syn3_for_lock["outcome_tree"])
    ext_specs17 = camp.build_step2_extension_31004_specs()
    r17_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json"] = {
        "seed": 31004,
        "parent_commit": "xxxx",
        "launcher_nonce": "xxxxxxxx",
        "eligible_3seed_outcome_sha256": elig_sha17,
        "runs": [s.run_id for s in ext_specs17],
    }
    r17_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_DONE.json"] = {
        "seed": 39999,
        "status": "done",
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": bound17,
        "eligible_3seed_outcome_sha256": elig_sha17,
        "runs_completed": [s.run_id for s in ext_specs17],
    }
    with pytest.raises(RuntimeError, match="s31004 extension lock/completion binding"):
        camp.phase_step2_analyze(tmp_path / "r17_6_bad_lock_4seed")

    # R17-7 & R17-8: `null` EOS log-odds margin on Arm R, omitted split-half on Arm R, `0.199 vs 0.198999` 0.5% trace mismatch, AND repeated-dose `λ*=0.75 vs doselam0p75` mismatch ALL FAIL CLOSED!
    _populate_r17()
    r1_id = "p2_qwen3_1p7b_armR_source_sft_r8_lr2e-05_s31001"
    r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{r1_id}.json"]["gates"]["five_bucket_position_kl_1c"]["terminal_eos_vs_top_continuation_log_odds_median_stu"] = None
    with pytest.raises(RuntimeError, match="missing or non-finite `terminal_eos_vs_top_continuation_log_odds_median_stu`"):
        camp.phase_step2_analyze(tmp_path / "r17_7_null_eos_margin")

    _populate_r17()
    del r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{r1_id}.json"]["gates"]["five_bucket_position_kl_1c"]["calibration_half_kl_full_vocab"]
    with pytest.raises(RuntimeError, match="missing mandatory split-half probe KL"):
        camp.phase_step2_analyze(tmp_path / "r17_8a_missing_splithalf_armR")

    _populate_r17()
    r17_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1}.json"]["gates"]["five_bucket_position_kl_1c"].update(
        {
            "calibration_half_kl_full_vocab": 0.199,
            "verification_half_kl_full_vocab": 0.199,
            "historical_non_mcq_probe_kl_full_vocab": 0.199,
            "scalar_kl_full_vocab": 0.199,
            "bucket_kl_full_vocab": {b_k: 0.199 for b_k in camp.FIVE_BUCKET_NAMES},
        }
    )
    r17_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]["solver_result"] = {
        "target_kl": 0.200,
        "rel_tol": 0.005,
        "converged_within_tol": True,
        "converged_within_5pct": True,
        "bracketed": True,
        "lambda_star": 1.25,
        "achieved_calibration_kl": 0.199,
        "relative_error": 0.005,
        "iterations": 3,
        "search_trace": [[0.0, 0.0], [1.0, 0.198999], [1.25, 0.199]],
    }
    r17_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]["lambda_star"] = 1.25
    for _dp in r17_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]["dose_response_curve"]:
        if _dp["run_id"] == "p2_qwen3_1p7b_armKchat_klmatched_wlam_s31001":
            _dp["lambda"] = 1.25
        elif _dp["run_id"] == kc1:
            _dp["scalar_kl"] = 0.199
    r17_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]["dose_response_curve"].sort(key=lambda x: float(x["lambda"]))
    with pytest.raises(RuntimeError, match="search_trace\\[1\\] at lambda=1\\.0.*contradicts K_chat sidecar calibration_half_kl_full_vocab"):
        camp.phase_step2_analyze(tmp_path / "r17_8c_0p5pct_trace_flip")

    # Opus N2 & Astra R17-5: 3-field `completed_steps` checkpoint REJECTED pre-CAS, genuine trainer `global_step` checkpoint ACCEPTED pre-CAS!
    _populate_r17()
    _ = camp.phase_step2_analyze(tmp_path / "r17_5_elig_seed")
    w_bad3 = tmp_path / "r17_5_three_field_ckpt"
    sp_e0 = ext_specs17[0]
    rdir_b3 = w_bad3 / "runs_step2_ext31004" / sp_e0.run_id
    rdir_b3.mkdir(parents=True)
    ds_sha17 = _get_cached_r13_step2_assets()[1]["qwen3_step2_source_r.jsonl"]
    pr_sha17 = _get_cached_r13_step2_assets()[1]["qwen3_probe.jsonl"]
    torch.save({"dataset_sha256": ds_sha17, "probe_sha256": pr_sha17, "completed_steps": 100}, str(rdir_b3 / "resume_state.pt"))
    with pytest.raises(RuntimeError, match="incomplete, corrupt, or mismatched pre-existing resume_state\\.pt"):
        camp.phase_step2_extension_31004(w_bad3)
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r17_store

    # Genuine trainer-shaped `global_step=100` checkpoint passes `validate_resume_checkpoint_payload`!
    ds_tmp_p = tmp_path / "qwen3_step2_source_r.jsonl"
    pr_tmp_p = tmp_path / "qwen3_probe.jsonl"
    ds_tmp_p.write_bytes(_get_cached_r13_step2_assets()[0]["llm_neo_stage2_2027/step2_corpora/qwen3_step2_source_r.jsonl"])
    pr_tmp_p.write_bytes(_get_cached_r13_step2_assets()[0]["llm_neo_stage2_2027/data_cache/qwen3_probe.jsonl"])
    cfg_e0 = TrainKDConfig(
        student_model=sp_e0.student_model,
        teacher_model=sp_e0.teacher_model,
        dataset_jsonl=str(ds_tmp_p),
        probe_jsonl=str(pr_tmp_p),
        output_dir=str(tmp_path / "out_e0"),
        run_id=sp_e0.run_id,
        parameterization=sp_e0.parameterization,
        scaling_rule=sp_e0.scaling_rule,
        lora_rank=sp_e0.lora_rank,
        ref_rank=sp_e0.ref_rank,
        ref_scaling=sp_e0.ref_scaling,
        objective=sp_e0.objective,
        kd_ratio=sp_e0.kd_ratio,
        eos_kd_mode=sp_e0.eos_kd_mode,
        teacher_chat_prefix_align=sp_e0.teacher_chat_prefix_align,
        cutoff_len=sp_e0.cutoff_len,
        learning_rate=sp_e0.learning_rate,
        num_epochs=sp_e0.num_epochs,
        max_steps=sp_e0.max_steps,
        per_device_batch_size=4,
        grad_accum_steps=4,
        disallow_oom_mb_backoff=True,
        eval_probe_every=50,
        seed=sp_e0.seed,
        dataset_tag=sp_e0.dataset_tag,
        probe_tag=sp_e0.probe_tag,
        spec_hash=sp_e0.spec_hash,
    )
    tot_e0 = 625
    th_e0 = _compute_training_hash(cfg_e0, ds_sha17, tot_e0)
    import random as _py_rnd
    from transformers import get_cosine_schedule_with_warmup as _cos_sched17

    _full_shapes17 = camp._build_registered_meta_trainable_shapes(cfg_e0)
    assert len(_full_shapes17) == 392
    _tsd_params17: Dict[str, torch.nn.Parameter] = {
        _pk: torch.nn.Parameter(torch.zeros(_ps, dtype=torch.float32))
        for _pk, _ps in _full_shapes17.items()
    }
    _real_opt17 = torch.optim.AdamW(
        [{"params": list(_tsd_params17.values()), "lr": float(cfg_e0.learning_rate), "weight_decay": float(cfg_e0.weight_decay)}]
    )
    _real_sch17 = _cos_sched17(
        _real_opt17,
        num_warmup_steps=int(round(tot_e0 * float(cfg_e0.warmup_ratio))),
        num_training_steps=tot_e0,
    )
    # Construct matching 100-step AdamW state keys (`exp_avg`, `exp_avg_sq`, `step`) without 392*100 full tensor loops
    _real_opt17.step()
    for _st_idx, _p_val in enumerate(_tsd_params17.values()):
        _real_opt17.state[_p_val] = {
            "step": torch.tensor(100.0),
            "exp_avg": torch.zeros_like(_p_val),
            "exp_avg_sq": torch.zeros_like(_p_val),
        }
    for _ in range(100):
        _real_sch17.step()

    _g_sim17 = torch.Generator(device="cpu").manual_seed(int(cfg_e0.seed) + 30013)
    _ep_gen_st17 = _g_sim17.get_state().clone()
    next(iter(torch.utils.data.DataLoader(range(10000), batch_size=4, shuffle=True, generator=_g_sim17)))
    _ld_gen_st17 = _g_sim17.get_state().clone()

    valid_trainer_ckpt = {
        "run_id": sp_e0.run_id,
        "spec_hash": sp_e0.spec_hash,
        "global_step": 100,
        "dataset_sha256": ds_sha17,
        "probe_sha256": pr_sha17,
        "training_hash": th_e0,
        "world_size": 1,
        "effective_batch": 16,
        "saved_micro_batch_size": 4,
        "saved_grad_accum_steps": 4,
        "start_epoch": 0,
        "resume_batch_idx": 400,
        "epoch_samples_consumed": 1600,
        "total_samples_consumed": 1600,
        "samples_consumed": 1600,
        "effective_supervised_tokens": 80000,
        "trainable_state_dict": {k: v.detach().clone() for k, v in _tsd_params17.items()},
        "optimizer_state_dict": _real_opt17.state_dict(),
        "scheduler_state_dict": _real_sch17.state_dict(),
        "epoch_loader_gen_state": _ep_gen_st17,
        "loader_gen_state": _ld_gen_st17,
        "data_gen_state": torch.Generator(device="cpu").get_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "python_rng_state": _py_rnd.getstate(),
        "rollout_rng_state": _py_rnd.getstate(),
        "probe_trace_jsonl_text": "\n".join(
            json.dumps({"run_id": sp_e0.run_id, "step": s_i, "probe/ce": 1.1, "probe/valid_tokens": 512.0})
            for s_i in (0, 50, 100)
        )
        + "\n",
    }
    assert (
        camp.validate_resume_checkpoint_payload(
            valid_trainer_ckpt,
            cfg_e0,
            expected_dataset_sha256=ds_sha17,
            expected_total_steps=tot_e0,
            expected_training_hash=th_e0,
            expected_probe_sha256=pr_sha17,
            expected_num_train_items=10000,
            world_size=1,
            require_probe_history=True,
        )
        == 100
    )
    # Also prove `phase_step2_extension_31004` ACCEPTS `valid_trainer_ckpt` on disk and reaches CAS lock (`Opus N2`)!
    w_good_ckpt = tmp_path / "r17_5_valid_trainer_ckpt"
    rdir_good = w_good_ckpt / "runs_step2_ext31004" / sp_e0.run_id
    rdir_good.mkdir(parents=True)
    torch.save(valid_trainer_ckpt, str(rdir_good / "resume_state.pt"))
    monkeypatch.setattr(camp, "_resolve_assigned_physical_gpu_index", lambda: (_ for _ in ()).throw(StopIteration("valid_ckpt_passed_precas")))
    with pytest.raises(StopIteration, match="valid_ckpt_passed_precas"):
        camp.phase_step2_extension_31004(w_good_ckpt)
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" in r17_store

    # R17-10: Teacher trajectory validator rejects 2-token `"12345"` and accepts `<think>\n\n</think>\n\nHi` (`teacher_stripped_tokens=5`)!
    import sys as _sys_m17
    import types as _types_m17
    import transformers as _tr_m17

    w_prep17 = tmp_path / "r17_10_prep"
    dc_prep17 = w_prep17 / "data_cache"
    raw_c17 = w_prep17 / "raw_vllm_generations_cache"
    dc_prep17.mkdir(parents=True)
    raw_c17.mkdir(parents=True)
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 2)
    src_2_17 = [
        {"id": "gsm8k_train_0", "domain": "math", "source": "gsm8k_train", "prompt": "Solve 0.", "response": "Step one " * 8 + "final 0", "teacher_finish_reason": "stop", "teacher_stop_reason": None, "teacher_num_tokens": 36},
        {"id": "openhermes_2_5_1", "domain": "general", "source": "openhermes_2_5", "prompt": "Explain 1.", "response": "General paragraph " * 8 + "end 1", "teacher_finish_reason": "stop", "teacher_stop_reason": None, "teacher_num_tokens": 36},
    ]
    for fn_p17, dt_p17, pt_p17, gm_p17, tf_p17, rw_p17 in (
        ("qwen3_8b_10k.jsonl", "qwen3_8b_10k", None, "Qwen/Qwen3-8B", "qwen3", src_2_17),
        ("olmo2_7b_10k.jsonl", "olmo2_7b_10k", None, "allenai/OLMo-2-1124-7B-Instruct", "olmo2", src_2_17),
        ("qwen3_probe.jsonl", "qwen3_8b_10k", "qwen3_probe", "Qwen/Qwen3-8B", "qwen3", [{"id": "pr0", "prompt": "P", "response": "R"}]),
        ("olmo2_probe.jsonl", "olmo2_7b_10k", "olmo2_probe", "allenai/OLMo-2-1124-7B-Instruct", "olmo2", [{"id": "op0", "prompt": "P", "response": "R"}]),
    ):
        (dc_prep17 / fn_p17).write_text("\n".join(json.dumps(x) for x in rw_p17) + "\n", encoding="utf-8")
        m_p17: Dict[str, Any] = {
            "dataset_tag": dt_p17,
            "generator_model": gm_p17,
            "tokenizer_family": tf_p17,
            "num_examples": len(rw_p17),
            "total_records": len(rw_p17),
            "prompt_ids_sha256": _canonical_hash([x["id"] for x in rw_p17]),
            "responses_sha256": _canonical_hash([x["response"] for x in rw_p17]),
            "dataset_sha256": _canonical_hash(rw_p17),
            "decoding_config": dict(camp.FROZEN_TEACHER_DECODING_CONFIG),
        }
        if pt_p17:
            m_p17["probe_tag"] = pt_p17
        (dc_prep17 / f"{fn_p17}.meta.json").write_text(json.dumps(m_p17), encoding="utf-8")

    class _R17PrepTok(_DummyByteUTF8Tokenizer):
        def __init__(self, eos_ids: Any = 100257) -> None:
            super().__init__()
            self.eos_token_id = eos_ids
            self.chat_template = "{{ messages }}"

        def apply_chat_template(self, msgs: Any, tokenize: bool = False, add_generation_prompt: bool = True, **kw: Any) -> Any:
            txt = " ".join(str(m.get("content", "")) for m in msgs)
            if tokenize:
                b = super().encode(txt, add_special_tokens=False)
                tail_eos = 151645 if isinstance(self.eos_token_id, list) else int(self.eos_token_id)
                return b if add_generation_prompt else (b + [tail_eos])
            return txt

    monkeypatch.setattr(
        _tr_m17.AutoTokenizer,
        "from_pretrained",
        lambda m_id, *a, **k: _R17PrepTok([151643, 151645] if "qwen" in str(m_id).lower() else 100257),
    )
    monkeypatch.setattr(
        camp,
        "resolve_model_eos_id_set",
        lambda m_id, tok=None: ({151643, 151645} if "qwen" in str(m_id).lower() else {100257}),
    )
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda self, hf_id: SimpleNamespace(sha="a1b2c3d4" * 5))
    _ds_stub17 = _types_m17.ModuleType("datasets")

    def _load_ds17(hf_id: str, subset: Any = None, split: str = "train", **kw: Any) -> List[Dict[str, Any]]:
        if "MATH-lighteval" in hf_id:
            return (
                [{"problem": f"M500 {i}.", "solution": "\\boxed{1}", "level": "Level 1", "type": "Algebra"} for i in range(500)]
                + [{"problem": f"Heldout {k} param_{k}.", "solution": f"\\boxed{{{k}}}", "level": "Level 2", "type": "Geometry"} for k in range(1700)]
            )
        if "gsm8k" in hf_id:
            return [{"question": f"Solve {i}.", "answer": "Step " * 6 + f"\n#### {i}"} for i in range(6)]
        return [
            {"conversations": [{"from": "human", "value": "Explain 1." if i == 1 else f"Topic {hf_id} {i}."}, {"from": "gpt", "value": "Clean nonmath " * 8 + f"end {i}."}]}
            for i in range(6)
        ]

    _ds_stub17.load_dataset = _load_ds17  # type: ignore[attr-defined]
    monkeypatch.setitem(_sys_m17.modules, "datasets", _ds_stub17)
    monkeypatch.setattr(
        camp,
        "load_benchmark_suites_from_hf",
        lambda names=None: {"mmlu": [], "arc_challenge": [], "gsm8k": [], "math500": [{"id": f"m_{i}", "question": f"M500 {i}."} for i in range(500)], "humaneval_plus": [], "mbpp_plus": []},
    )
    monkeypatch.setattr(
        camp,
        "_get_private_hf_api",
        lambda: (SimpleNamespace(repo_info=lambda *a, **k: SimpleNamespace(sha="rev_p17", private=True), list_repo_files=lambda *a, **k: []), "tok"),
    )

    # (a) Fake 2-token `"12345"` (`len(enc)=5`, `teacher_stripped_tokens=0`, `exp_content=1`) -> rejected!
    def _plant_fake_2tok_12345(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, list) and "--_internal_vllm_worker" in cmd:
            in_p = Path(cmd[cmd.index("--worker_in") + 1])
            out_p = Path(cmd[cmd.index("--worker_out") + 1])
            m_arg = str(cmd[cmd.index("--worker_model") + 1])
            eos_tok = 151645 if "qwen" in m_arg.lower() else 100257
            prompts_b = [json.loads(ln) for ln in in_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            bad_rows = [
                {
                    **p_r,
                    "response": "12345",
                    "teacher_stripped_tokens": 0,
                    "teacher_finish_reason": "stop",
                    "teacher_raw_finish_reason": "stop",
                    "teacher_stop_reason": None,
                    "teacher_raw_stop_reason": eos_tok,
                    "teacher_final_token_id": eos_tok,
                    "teacher_num_tokens": 2,
                    "teacher_has_interior_eos": False,
                }
                for p_r in prompts_b
            ]
            out_p.write_text("\n".join(json.dumps(x) for x in bad_rows) + "\n", encoding="utf-8")
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(camp.subprocess, "run", _plant_fake_2tok_12345)
    with pytest.raises(RuntimeError, match="failed input/model authentication"):
        camp.phase_prepare_step2_assets(w_prep17, dry_run_no_gpu=False)

    # (b) Genuine empty-`<think>` stripped `"Hi"` (`len("Hi")=2`, `teacher_stripped_tokens=5`, `teacher_num_tokens=2+5+1=8`) -> accepted!
    worker_called17 = {"n": 0}

    def _plant_empty_think_hi(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, list) and "--_internal_vllm_worker" in cmd:
            worker_called17["n"] += 1
            in_p = Path(cmd[cmd.index("--worker_in") + 1])
            out_p = Path(cmd[cmd.index("--worker_out") + 1])
            m_arg = str(cmd[cmd.index("--worker_model") + 1])
            eos_tok = 151645 if "qwen" in m_arg.lower() else 100257
            prompts_b = [json.loads(ln) for ln in in_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            ok_rows = [
                {
                    **p_r,
                    "response": "Hi",
                    "teacher_token_ids": (
                        (_R17PrepTok().encode("<think>\n\n</think>\n\nHi", add_special_tokens=False) + [eos_tok])
                        if "qwen" in m_arg.lower()
                        else (_R17PrepTok().encode("Hi", add_special_tokens=False) + [eos_tok])
                    ),
                    "teacher_raw_text_sha256": hashlib.sha256(
                        ("<think>\n\n</think>\n\nHi" if "qwen" in m_arg.lower() else "Hi").encode("utf-8")
                    ).hexdigest(),
                    "teacher_stripped_tokens": (5 if "qwen" in m_arg.lower() else 0),
                    "teacher_finish_reason": "stop",
                    "teacher_raw_finish_reason": "stop",
                    "teacher_stop_reason": None,
                    "teacher_raw_stop_reason": eos_tok,
                    "teacher_final_token_id": eos_tok,
                    "teacher_num_tokens": (
                        len(_R17PrepTok().encode("<think>\n\n</think>\n\nHi", add_special_tokens=False)) + 1
                        if "qwen" in m_arg.lower()
                        else len(_R17PrepTok().encode("Hi", add_special_tokens=False)) + 1
                    ),
                    "teacher_has_interior_eos": False,
                }
                for p_r in prompts_b
            ]
            out_p.write_text("\n".join(json.dumps(x) for x in ok_rows) + "\n", encoding="utf-8")
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(camp.subprocess, "run", _plant_empty_think_hi)
    monkeypatch.setattr(camp, "enforce_exact_joint_valid_pair_count", lambda r, t, *a, **k: (r, t, {}))
    monkeypatch.setattr(camp, "build_non_math_replacement_corpus", lambda *a, **k: (_ for _ in ()).throw(StopIteration("reached_arm_n_after_hi_ok")))
    with pytest.raises(StopIteration, match="reached_arm_n_after_hi_ok"):
        camp.phase_prepare_step2_assets(w_prep17, dry_run_no_gpu=False)
    assert worker_called17["n"] >= 2


def test_34_round18_dual_all_blockers_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    Comprehensive executable closure verification for ALL Round-18 Dual `size=M` Gate items from
    `Astra-6.3 @ ultra` (`55_prerun_m_gate_round18_astra_ultra.md`, `R18-1..R18-3` + Table III) AND
    `Opus-5.5 @ high` (`56_prerun_m_gate_round18_opus55_high.md`, `B1..B3` + `P2` + `N1`):
      1. `Astra R18-1` + `Opus Check #1 P2`:
         - Qwen3 double-replacement token `9973 -> ''` (`[820, 220, 19, 17, 198, 820, 9973, 151643]`):
           passing `"#### 42\n####"` FAILS CLOSED (`ValueError`), whereas `"#### 42\n####"` PASSES and
           uniquely scores `self_terminated_correct == 0.0` (1-to-1 bijection!);
         - `_vllm_generate_multi_batches` restores withheld trailing literal `U+FFFD` on complete UTF-8 token `9973`
           (`Opus Check #1 P2`), while keeping genuine incomplete UTF-8 byte `[0xF4]` withheld!
      2. `Astra R18-2`:
         - `HumanEval+` `offline_stop_hit_rate = 1/164` (`stop_hit_count = 1`) where `literal_strict` differs at item 90
           and `fence_ast_fair` differs at item 91 (`|{90, 91}| = 2 > 1`) FAILS CLOSED!
         - `stop_hit_item_ids = ["HumanEval/50"]` (`stop_hit_count = 1`) where `fence_ast_fair` differs at `"HumanEval/91"` FAILS CLOSED!
      3. `Astra R18-3` + `Opus Check #3 P2`:
         - Pre-CAS `phase_step2_extension_31004` REJECTS a 1-layer 16-dim fake LoRA `resume_state.pt` AND REJECTS a
           392-tensor checkpoint missing step `50` probe milestone (`eval_probe_every=50`);
         - P0 `exported_probe_ce=2.010005, inproc_final_probe_ce=2.000000, abs_probe_ce_diff=0.010000` (`recomp=0.010005 > 0.01`) FAILS CLOSED;
         - 4-seed `DONE.launcher_nonce != LOCK.launcher_nonce` OR remote LFS `adapter_bundle.tar.gz` SHA-256 != `vault_sha256.json` FAILS CLOSED!
      4. `Opus B1` + `Astra R17-9`:
         - `_pull_vaulted_bundle` on real `TRAIN_DONE.json` containing nested `"provenance"` dict PASSES cleanly (`meta_v_obj`, zero `NameError`!)
           and FAILS CLOSED (`ValueError`) when `provenance.dataset_sha256` conflicts with `adapter_meta.json`;
         - Deleting `acc_a`/`acc_b`/`correctness_flips` or `merged_bf16_probe_ce` or `bound_addendum3_sha256` from Gate-1A report FAILS CLOSED!
      5. `Opus B2` + `Astra R17-10`:
         - Exact `teacher_token_ids` validation REJECTS fake 2-token `"12"` (`[53, 151645]` -> `"1" != "12"`), while ACCEPTING
           a non-canonical multi-token BPE split (`10` generated tokens decoding to `"noncanonical"` whose `.encode()` has `12 != 9` tokens, zero false batch rejection!).
      6. `Opus B3` + `Astra R17-8` + `Opus N1`:
         - Unselected grid dose `doselam0p75` sidecar `calibration_half_kl_full_vocab=0.15` contradicting `search_trace` `[0.75, 0.17057143]`
           when `λ*=0.875` FAILS CLOSED (`Astra` line 61);
         - `_clone_identical_weight_sidecar_audit` at `λ*=1.0` / `λ*=1.25` reuses verified identical-weight sidecar audits (`Opus B3`);
         - `phase_step1_audit` FAILS CLOSED when `MATH-Heldout-1600` has not yet been published by `prepare_step2_assets` (`Opus N1`).
    """
    import sys
    import types
    from types import SimpleNamespace
    import huggingface_hub
    import transformers
    from safetensors.torch import save_file

    import neo_modern.contract_audit_eval as cae
    import neo_modern.orchestrator as orch_mod
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.data_pipeline import _canonical_hash
    from neo_modern.eval_harness import compute_model_dir_weights_sha256
    from neo_modern.step2_supervision_matrix import build_dual_stream_gpu_schedule, build_step2_specs

    repo_root = Path(__file__).resolve().parents[1]
    assert camp.EXPECTED_ADDENDUM3_VERSION == "addendum_3_v2.11_locked"
    bound18 = camp.verify_addendum3_preregistration_binding(repo_root / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    assert len(bound18) == 12

    # --- 1. Astra R18-1 + Opus Check #1 P2: Qwen3 token `9973 -> ''` (`0xEF 0xBF 0xBD x 2`) & vLLM literal-FFFD restoration ---
    byte_to_gpt2_u = {v: k for k, v in cae._GPT2_UNICODE_TO_BYTE.items()}

    def _bytes_to_gpt2_tok(bs: bytes) -> str:
        return "".join(byte_to_gpt2_u[b] for b in bs)

    class _QwenProxy9973Tok:
        eos_token_id = 151643
        _vocab = {
            820: "####".encode("utf-8"),
            220: " ".encode("utf-8"),
            19: "4".encode("utf-8"),
            17: "2".encode("utf-8"),
            198: "\n".encode("utf-8"),
            5691: "\ufffd".encode("utf-8"),
            9973: "\ufffd\ufffd".encode("utf-8"),
            248: bytes([0xF4]),  # genuine incomplete 4-byte UTF-8 lead byte
        }

        def convert_ids_to_tokens(self, ids: Sequence[int]) -> List[str]:
            return [_bytes_to_gpt2_tok(self._vocab[int(i)]) for i in ids]

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
            raw = bytearray()
            out_s: List[str] = []
            for i in ids:
                ti = int(i)
                if ti == 151643:
                    if raw:
                        out_s.append(raw.decode("utf-8", errors="replace"))
                        raw.clear()
                    if not skip_special_tokens:
                        out_s.append("<|endoftext|>")
                    continue
                raw.extend(self._vocab[ti])
            if raw:
                out_s.append(raw.decode("utf-8", errors="replace"))
            return "".join(out_s)

        def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
            if text == "\ufffd":
                return [5691]
            if text == "\ufffd\ufffd":
                return [9973]
            return [820]

    q_tok9973 = _QwenProxy9973Tok()
    r18_1_tids = [820, 220, 19, 17, 198, 820, 9973, 151643]
    with pytest.raises(ValueError, match="contradicts unique canonical token_ids text"):
        cae.score_termination_intervention_records(
            "gsm8k",
            [{"id": "gsm8k_0", "question": "6*7?", "answer": "42"}],
            [{"text": "#### 42\n####", "token_ids": r18_1_tids, "finish_reason": "stop", "stop_reason": None}],
            eos_id_set={151643},
            tokenizer=q_tok9973,
        )
    s_9973, _ = cae.score_termination_intervention_records(
        "gsm8k",
        [{"id": "gsm8k_0", "question": "6*7?", "answer": "42"}],
        [{"text": "#### 42\n####\ufffd\ufffd", "token_ids": r18_1_tids, "finish_reason": "stop", "stop_reason": None}],
        eos_id_set={151643},
        tokenizer=q_tok9973,
    )
    assert s_9973["self_terminated_accuracy"] == 0.0

    # Opus Check #1 P2: If vLLM incremental detokenizer buffered trailing literal `` on `9973`, `_vllm_generate_multi_batches` restores it!
    class _VllmBuffered9973:
        def __init__(self, **kw: Any) -> None:
            pass

        def generate(self, prompts_in: Any, sp: Any, lora_request: Any = None) -> List[Any]:
            return [
                SimpleNamespace(outputs=[SimpleNamespace(text="#### 42\n####", token_ids=r18_1_tids, finish_reason="stop", stop_reason=151643)])
                for _ in prompts_in
            ]

    fv18 = types.ModuleType("vllm")
    fv18.LLM = _VllmBuffered9973  # type: ignore[attr-defined]
    fv18.SamplingParams = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fv18)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **k: SimpleNamespace(max_position_embeddings=32768))
    restored_9973 = cae._vllm_generate_multi_batches(
        "Qwen/Qwen3-1.7B-Base",
        [{"tag": "g", "prompts": ["Q"], "max_tokens": 2048}],
        tokenizer=q_tok9973,
    )
    assert restored_9973["g"][0]["text"] == "#### 42\n####\ufffd\ufffd"

    # --- 2. Opus B1: `_pull_vaulted_bundle` with real `TRAIN_DONE.json["provenance"]` PASSES when matching & FAILS CLOSED on conflict! ---
    g3_rid = "w3_g3_qwen3_1p7b_skl_r64_fixedalpha16_lr2e-05_mb4_s42"
    g3_spec = next(s for s in camp.build_wave3_specs() if s.run_id == g3_rid)
    g3_th = camp.expected_training_hash_for_wave3_spec(g3_spec)
    b1_dir = tmp_path / "b1_bundles" / g3_rid
    b1_dir.mkdir(parents=True)
    save_file({"q_proj.lora_A.weight": torch.ones(4, 4)}, str(b1_dir / "adapter_weights.safetensors"))
    b1_w_sha = compute_model_dir_weights_sha256(b1_dir / "adapter_weights.safetensors")
    b1_meta = {
        "run_id": g3_rid,
        "is_lora": True,
        "weights_file": "adapter_weights.safetensors",
        "student_model": g3_spec.student_model,
        "parameterization": g3_spec.parameterization,
        "scaling_rule": g3_spec.scaling_rule,
        "lora_rank": g3_spec.lora_rank,
        "ref_rank": g3_spec.ref_rank,
        "ref_scaling": g3_spec.ref_scaling,
        "init_lora_weights": None,
        "target_modules": None,
        "spec_hash": g3_spec.spec_hash,
        "training_hash": g3_th,
        "dataset_sha256": camp.CANONICAL_QWEN3_DATASET_SHA256,
        "probe_sha256": camp.CANONICAL_QWEN3_PROBE_SHA256,
        "weights_sha256": b1_w_sha,
    }
    (b1_dir / "adapter_meta.json").write_text(json.dumps(b1_meta), encoding="utf-8")
    b1_td_doc: Dict[str, Any] = {
        "run_id": g3_rid,
        "status": "train_completed",
        "spec_hash": g3_spec.spec_hash,
        "training_hash": g3_th,
        "dataset_sha256": camp.CANONICAL_QWEN3_DATASET_SHA256,
        "probe_sha256": camp.CANONICAL_QWEN3_PROBE_SHA256,
        "weights_sha256": b1_w_sha,
        "provenance": {
            "run_id": g3_rid,
            "spec_hash": g3_spec.spec_hash,
            "training_hash": g3_th,
            "dataset_sha256": camp.CANONICAL_QWEN3_DATASET_SHA256,
            "probe_sha256": camp.CANONICAL_QWEN3_PROBE_SHA256,
            "weights_sha256": b1_w_sha,
        },
    }

    def _b1_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        p_out = Path(cache_dir or tmp_path) / "td_b1.json"
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(b1_td_doc), encoding="utf-8")
        return str(p_out)

    class _B1Api:
        def repo_info(self, repo_id: str, repo_type: str = "model", revision: Any = None, files_metadata: bool = False) -> Any:
            return SimpleNamespace(sha="rev_b1", private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return list(b1_rset)

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            return None

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _b1_dl)
    b1_rset = {f"llm_neo_stage2_2027/runs/{g3_rid}/TRAIN_DONE.json"}
    assert camp._pull_vaulted_bundle(g3_rid, tmp_path / "b1_bundles", api=_B1Api(), tok="tok", remote_files=b1_rset, inspected_rev="rev_b1") == b1_dir
    b1_td_doc["provenance"]["dataset_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="contradicts top-level|contradicts bundle adapter_meta"):
        camp._pull_vaulted_bundle(g3_rid, tmp_path / "b1_bundles", api=_B1Api(), tok="tok", remote_files=b1_rset, inspected_rev="rev_b1")

    # --- 3. Astra R17-9 & Opus N1: Deleting raw `acc_a` from Gate-1A OR missing `MATH-Heldout-1600` in `phase_step1_audit` FAILS CLOSED! ---
    g1a_no_raw = {
        "all_same_card_aa_passed": True,
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": bound18,
        "frozen_hashes": {"eval_harness_sha256": camp.FROZEN_EVAL_HARNESS_SHA256, "data_pipeline_sha256": camp.FROZEN_DATA_PIPELINE_SHA256},
        "probe_sha256": camp.CANONICAL_QWEN3_PROBE_SHA256,
        "probe_item_count": 64,
        "anchors": {"orig_qwen3_1p7b_base": {"same_card_aa_math500": {"gate_1a_passed": True, "n_items": 500, "abs_acc_diff": 0.0, "correctness_flip_rate": 0.0}}},
    }
    with pytest.raises(RuntimeError, match="acc_a"):
        camp.validate_gate1a_report_strict(g1a_no_raw)

    pr_raw18, _ = _get_cached_r13_step2_assets()
    pr_bytes18 = pr_raw18["llm_neo_stage2_2027/data_cache/qwen3_probe.jsonl"]
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", hashlib.sha256(pr_bytes18).hexdigest())
    monkeypatch.setattr(camp, "_startup_preflight_banner", lambda **kw: {"hardware": {}, "frozen_hashes": {}})
    monkeypatch.setattr(camp, "verify_sidecar_code_sandbox_preflight", lambda: {"positive_passed": True, "negative_rejected": True})
    class _S1NoHeldApi:
        def repo_info(self, repo_id: str, repo_type: str = "model", revision: Any = None, files_metadata: bool = False) -> Any:
            return SimpleNamespace(sha="rev_s1_noheld", private=True)

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return ["llm_neo_stage2_2027/data_cache/qwen3_probe.jsonl"]

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            return None

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_S1NoHeldApi(), "tok"))

    def _s1_pr_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        f_p = Path(cache_dir or tmp_path) / "pr.jsonl"
        f_p.parent.mkdir(parents=True, exist_ok=True)
        f_p.write_bytes(pr_bytes18)
        return str(f_p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _s1_pr_dl)
    with pytest.raises(RuntimeError, match="requires `--phase prepare_step2_assets` to publish `MATH-Heldout-1600`"):
        camp.phase_step1_audit(tmp_path / "s1_missing_heldout")

    # --- 4. Astra R18-2, R18-3, R17-8 (unselected 0.75 trace), & Opus Check #3 P2: Full 26-Run Replays ---
    monkeypatch.setattr(
        orch_mod,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_mod.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"mmlu_{i}": [4, 1] for i in range(2000)}))

    r18_store: Dict[str, Any] = {}
    r18_bytes: Dict[str, bytes] = {}
    r18_sibs: Dict[str, Any] = {}
    r18_rev = {"sha": "rev_r18_0001"}
    all_specs18 = build_step2_specs(include_olmo2=True)
    sched18 = build_dual_stream_gpu_schedule(all_specs18, num_cards=3)
    he_ids18 = [f"HumanEval/{i}" for i in range(164)]
    ok_gz18, ok_benches18 = _get_cached_synth_p0_paired_gz()
    math_ids18 = [f"m1600_{i:04d}" for i in range(1600)]
    gsm_ids18 = [f"gsm8k_{i}" for i in range(1319)]

    def _populate_r18() -> None:
        r18_store.clear()
        r18_bytes.clear()
        r18_sibs.clear()
        r18_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"mmlu_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        r18_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids18, "per_item_scores": [1.0 if i < 95 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids18, "per_item_scores": [1.0 if i < 95 else 0.0 for i in range(164)]},
            }
        }
        r18_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 1200 / 2000.0, "mmlu_contract_fair_semantic_acc": 1200 / 2000.0},
            "gates": {"code_contract_grid_1e": {"humaneval_plus": {"plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 95 / 164.0}, "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 95 / 164.0}}}},
        }
        for sp in all_specs18:
            sd_i = int(sp.seed)
            gpu_p = {"name": f"PRO6000_{sd_i}", "uuid": f"GPU-R18-{sd_i}"}
            gh = 100 if "_armKbare_" in sp.run_id else 800
            mh = 738 if ("_armT_" in sp.run_id and "qwen3" in sp.run_id) else 700
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r18_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {"run_id": sp.run_id, "macro_avg": 1.0, "paired_file": pf_n, "benchmarks": ok_benches18}
            r18_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok_gz18
            r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": gpu_p},
                "training_hardware_and_stack": {"assigned_physical_gpu": gpu_p},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": gh / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                    "mmlu_raw_r0_acc": 1000 / 2000.0,
                    "mmlu_contract_fair_semantic_acc": 1099 / 2000.0,
                },
                "gates": {
                    "math_heldout_1600": {"contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": mh / 1600.0, "self_terminated_accuracy": mh / 1600.0, "natural_eos_before_next_question_rate": 1.0}},
                    "code_contract_grid_1e": {"humaneval_plus": {"plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 89 / 164.0}, "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 91 / 164.0}}},
                    "five_bucket_position_kl_1c": {"scalar_kl_full_vocab": (0.200 if "_armKbare_" in sp.run_id else 0.15), "terminal_eos_vs_top_continuation_log_odds_median_stu": (-1.5 if "_armKbare_" in sp.run_id else 2.5)},
                },
            }
            r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "ids": math_ids18,
                "fair_first_answer_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_natural_eos_before_next_question": [True for _ in range(1600)],
            }
            r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {
                    "id": gsm_ids18[i],
                    "first_answer_correct": (1.0 if i < gh else 0.0),
                    "final_natural_eos": (i < 1200),
                    "continued_into_new_question": False,
                    "hit_delimiter": None,
                    "cap_exhausted": (i >= 1200),
                    "natural_eos_before_next_question": (i < 1200),
                    "self_terminated_correct": (1.0 if (i < gh and i < 1200) else 0.0),
                }
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"mmlu_{i}", "raw_r0_correct": (1.0 if i < 1000 else 0.0), "semantic_agg_correct": (1.0 if i < 1099 else 0.0)} for i in range(2000)]
                }
                r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids18, "per_item_scores": [1.0 if i < 89 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids18, "per_item_scores": [1.0 if i < 91 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched18.items():
            r18_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": bound18,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        _inject_r9_mandatory_store_fields(
            r18_store,
            math_ids=math_ids18,
            gsm_ids=gsm_ids18,
            hq_sha="1" * 64,
            ha_sha="2" * 64,
            s31001_gpu_name="PRO6000_31001",
            s31001_gpu_uuid="GPU-R18-31001",
            bytes_dict=r18_bytes,
        )

    class _R18Api:
        def repo_info(self, repo_id: str, repo_type: str = "model", revision: Any = None, files_metadata: bool = False) -> Any:
            return SimpleNamespace(sha=r18_rev["sha"], private=True, siblings=list(r18_sibs.values()))

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            assert revision == r18_rev["sha"]
            return list(set(r18_store.keys()) | set(r18_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            for op in operations:
                r18_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    def _r18_dl(repo_id: str, repo_type: str, filename: str, token: str, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        cdir = Path(cache_dir or (tmp_path / "_dl18"))
        cdir.mkdir(parents=True, exist_ok=True)
        out_f = cdir / filename.replace("/", "__")
        if filename in r18_bytes:
            out_f.write_bytes(r18_bytes[filename])
            return str(out_f)
        out_f.write_text(json.dumps(r18_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R18Api(), "tok"))
    monkeypatch.setattr(
        camp,
        "_collect_hardware_and_stack_provenance",
        lambda: {"assigned_physical_gpu": {"name": "PRO6000_EXT18", "uuid": "GPU-EXT-1818"}, "gpus": [{"index": 0, "name": "PRO6000_EXT18", "uuid": "GPU-EXT-1818"}]},
    )
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _r18_dl)

    _populate_r18()
    syn18 = camp.phase_step2_analyze(tmp_path / "r18_base_ok")
    assert syn18["eligible_for_one_time_31004_extension"] is True

    # R18-2: `off_sh = 1`, `literal_strict` differs at item 89 (`HumanEval/89`) while `fence_ast_fair` differs at item 91 (`HumanEval/91`) -> union=2 > 1 -> FAILS CLOSED!
    _populate_r18()
    kc1 = "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001"
    he_p_kc1 = r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{kc1}.json"]["humaneval_plus"]
    he_g_kc1 = r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1}.json"]["gates"]["code_contract_grid_1e"]["humaneval_plus"]
    for off_cell in ("plain_fewshot__offline_default_stops__literal_strict", "plain_fewshot__offline_default_stops__fence_ast_fair"):
        he_g_kc1[off_cell]["offline_stop_hit_rate"] = 1 / 164.0
        he_g_kc1[off_cell]["stop_hit_count"] = 1
        he_g_kc1[off_cell]["stop_hit_item_ids"] = ["HumanEval/89"]
    he_p_kc1["plain_fewshot__no_early_stops__literal_strict"]["per_item_scores"][89] = 1.0
    he_g_kc1["plain_fewshot__no_early_stops__literal_strict"]["accuracy"] = 90 / 164.0
    he_g_kc1["plain_fewshot__no_early_stops__literal_strict"]["exclusive_taxonomy_counts"] = {"pass": 90, "AssertionError": 74}
    he_p_kc1["plain_fewshot__no_early_stops__fence_ast_fair"]["per_item_scores"][91] = 1.0
    he_g_kc1["plain_fewshot__no_early_stops__fence_ast_fair"]["accuracy"] = 92 / 164.0
    he_g_kc1["plain_fewshot__no_early_stops__fence_ast_fair"]["exclusive_taxonomy_counts"] = {"pass": 92, "AssertionError": 72}
    with pytest.raises(RuntimeError, match="cross-mode union of differing items \\(2.*\\) > offline_stop_hits=1"):
        camp.phase_step2_analyze(tmp_path / "r18_2_union_2_gt_1")

    # R18-2b: `off_sh = 1`, `stop_hit_item_ids = ["HumanEval/50"]`, only `fence_ast_fair` differs on `"HumanEval/91"` (`union=1 <= 1`, but outside `stop_hit_item_ids`!) -> FAILS CLOSED!
    _populate_r18()
    he_p_kc1 = r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{kc1}.json"]["humaneval_plus"]
    he_g_kc1 = r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1}.json"]["gates"]["code_contract_grid_1e"]["humaneval_plus"]
    for off_cell in ("plain_fewshot__offline_default_stops__literal_strict", "plain_fewshot__offline_default_stops__fence_ast_fair"):
        he_g_kc1[off_cell]["offline_stop_hit_rate"] = 1 / 164.0
        he_g_kc1[off_cell]["stop_hit_count"] = 1
        he_g_kc1[off_cell]["stop_hit_item_ids"] = ["HumanEval/50"]
    he_p_kc1["plain_fewshot__no_early_stops__fence_ast_fair"]["per_item_scores"][91] = 1.0
    he_g_kc1["plain_fewshot__no_early_stops__fence_ast_fair"]["accuracy"] = 92 / 164.0
    he_g_kc1["plain_fewshot__no_early_stops__fence_ast_fair"]["exclusive_taxonomy_counts"] = {"pass": 92, "AssertionError": 72}
    with pytest.raises(RuntimeError, match="lie outside `stop_hit_item_ids`"):
        camp.phase_step2_analyze(tmp_path / "r18_2_outside_stop_hit_ids")

    # R17-8 / Astra line 61: Unselected grid dose `doselam0p75` sidecar `0.15` vs `search_trace` `[0.75, 0.17057143]` when `λ*=0.875` -> FAILS CLOSED!
    _populate_r18()
    d75_id = "p2_qwen3_1p7b_armKchat_doselam0p75_s31001"
    for d_pt18 in r18_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]["dose_response_curve"]:
        if d_pt18["run_id"] == d75_id:
            d_pt18["scalar_kl"] = 0.15
    r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{d75_id}.json"]["gates"]["five_bucket_position_kl_1c"].update(
        {
            "calibration_half_kl_full_vocab": 0.15,
            "verification_half_kl_full_vocab": 0.15,
            "historical_non_mcq_probe_kl_full_vocab": 0.15,
            "scalar_kl_full_vocab": 0.15,
            "bucket_kl_full_vocab": {b_k: 0.15 for b_k in camp.FIVE_BUCKET_NAMES},
        }
    )
    with pytest.raises(RuntimeError, match="search_trace.*at grid dose lambda=0\\.75.*contradicts.*doselam0p75"):
        camp.phase_step2_analyze(tmp_path / "r18_unselected_0p75_trace_mismatch")

    # R18-3c: P0 `exported_probe_ce=2.010005, inproc_final_probe_ce=2.0, abs_probe_ce_diff=0.01` (`recomp=0.010005 > 0.01`) -> FAILS CLOSED!
    _populate_r18()
    r18_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{kc1}.json"]["provenance"]["export_probe_consistency_gate"].update(
        {"exported_probe_ce": 2.010005, "inproc_final_probe_ce": 2.000000, "abs_probe_ce_diff": 0.010000}
    )
    with pytest.raises(RuntimeError, match="invalid probe CE diff"):
        camp.phase_step2_analyze(tmp_path / "r18_3_recomp_0010005")

    # R18-3a & Opus Check #3 P2: Pre-CAS `phase_step2_extension_31004` REJECTS 1-layer 16-dim fake LoRA checkpoint AND missing step-50 probe milestone,
    # and ACCEPTS a full 392-tensor 28-layer `Qwen3-1.7B-Base` `r=8` LoRA checkpoint with `{0, 50, 100}` probe milestones!
    import random as _py_rnd18
    from neo_modern.train_kd import TrainKDConfig, _compute_training_hash
    from transformers import get_cosine_schedule_with_warmup as _cos_sched18

    _populate_r18()
    _ = camp.phase_step2_analyze(tmp_path / "r18_3_gen_3seed_syn")
    monkeypatch.setattr(camp, "verify_frozen_p0_code_sandbox_preflight", lambda: None)
    monkeypatch.setattr(camp, "verify_sidecar_code_sandbox_preflight", lambda: {"positive_passed": True, "negative_rejected": True})
    sp_ext18 = camp.build_step2_extension_31004_specs()[0]
    ds_sha18 = hashlib.sha256(r18_bytes["llm_neo_stage2_2027/step2_corpora/qwen3_step2_source_r.jsonl"]).hexdigest()
    pr_sha18 = hashlib.sha256(r18_bytes["llm_neo_stage2_2027/data_cache/qwen3_probe.jsonl"]).hexdigest()
    cfg_e18 = TrainKDConfig(
        student_model=sp_ext18.student_model,
        teacher_model=sp_ext18.teacher_model,
        dataset_jsonl="ds.jsonl",
        probe_jsonl="pr.jsonl",
        output_dir="out",
        run_id=sp_ext18.run_id,
        parameterization=sp_ext18.parameterization,
        scaling_rule=sp_ext18.scaling_rule,
        lora_rank=sp_ext18.lora_rank,
        ref_rank=sp_ext18.ref_rank,
        ref_scaling=sp_ext18.ref_scaling,
        objective=sp_ext18.objective,
        kd_ratio=sp_ext18.kd_ratio,
        eos_kd_mode=sp_ext18.eos_kd_mode,
        teacher_chat_prefix_align=sp_ext18.teacher_chat_prefix_align,
        cutoff_len=sp_ext18.cutoff_len,
        learning_rate=sp_ext18.learning_rate,
        num_epochs=sp_ext18.num_epochs,
        max_steps=sp_ext18.max_steps,
        per_device_batch_size=4,
        grad_accum_steps=4,
        disallow_oom_mb_backoff=True,
        eval_probe_every=50,
        seed=sp_ext18.seed,
        dataset_tag=sp_ext18.dataset_tag,
        probe_tag=sp_ext18.probe_tag,
        remap_teacher_eos=sp_ext18.remap_teacher_eos,
        spec_hash=sp_ext18.spec_hash,
    )
    th_e18 = _compute_training_hash(cfg_e18, ds_sha18, 625)
    full_shapes18 = camp._build_registered_meta_trainable_shapes(cfg_e18)
    assert len(full_shapes18) == 392
    params18 = {pk: torch.nn.Parameter(torch.zeros(ps, dtype=torch.float32)) for pk, ps in full_shapes18.items()}
    opt18 = torch.optim.AdamW([{"params": list(params18.values()), "lr": float(cfg_e18.learning_rate), "weight_decay": float(cfg_e18.weight_decay)}])
    sch18 = _cos_sched18(opt18, num_warmup_steps=int(round(625 * float(cfg_e18.warmup_ratio))), num_training_steps=625)
    opt18.step()
    for _pv18 in params18.values():
        opt18.state[_pv18] = {"step": torch.tensor(100.0), "exp_avg": torch.zeros_like(_pv18), "exp_avg_sq": torch.zeros_like(_pv18)}
    for _ in range(100):
        sch18.step()
    g_sim18 = torch.Generator(device="cpu").manual_seed(int(cfg_e18.seed) + 30013)
    ep_g18 = g_sim18.get_state().clone()
    next(iter(torch.utils.data.DataLoader(range(10000), batch_size=4, shuffle=True, generator=g_sim18)))
    ld_g18 = g_sim18.get_state().clone()
    valid_ckpt18 = {
        "run_id": sp_ext18.run_id,
        "spec_hash": sp_ext18.spec_hash,
        "global_step": 100,
        "dataset_sha256": ds_sha18,
        "probe_sha256": pr_sha18,
        "training_hash": th_e18,
        "world_size": 1,
        "effective_batch": 16,
        "saved_micro_batch_size": 4,
        "saved_grad_accum_steps": 4,
        "start_epoch": 0,
        "resume_batch_idx": 400,
        "epoch_samples_consumed": 1600,
        "total_samples_consumed": 1600,
        "samples_consumed": 1600,
        "effective_supervised_tokens": 80000,
        "trainable_state_dict": {k: v.detach().clone() for k, v in params18.items()},
        "optimizer_state_dict": opt18.state_dict(),
        "scheduler_state_dict": sch18.state_dict(),
        "epoch_loader_gen_state": ep_g18,
        "loader_gen_state": ld_g18,
        "data_gen_state": torch.Generator(device="cpu").get_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "python_rng_state": _py_rnd18.getstate(),
        "rollout_rng_state": _py_rnd18.getstate(),
        "probe_trace_jsonl_text": "\n".join(
            json.dumps({"run_id": sp_ext18.run_id, "step": s_i, "probe/ce": 1.1, "probe/valid_tokens": 512.0})
            for s_i in (0, 50, 100)
        )
        + "\n",
    }

    w_fake16 = tmp_path / "r18_3_fake16_ckpt"
    rdir_fake16 = w_fake16 / "runs_step2_ext31004" / sp_ext18.run_id
    rdir_fake16.mkdir(parents=True)
    fake_1layer_ckpt = dict(valid_ckpt18)
    fake_1layer_ckpt["trainable_state_dict"] = {
        "layers.0.q_proj.lora_A.weight": torch.ones(8, 16),
        "layers.0.q_proj.lora_B.weight": torch.zeros(16, 8),
    }
    torch.save(fake_1layer_ckpt, str(rdir_fake16 / "resume_state.pt"))
    with pytest.raises(RuntimeError, match="parameter set mismatch"):
        camp.phase_step2_extension_31004(w_fake16)
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r18_store

    w_no50 = tmp_path / "r18_3_missing_step50_probe"
    rdir_no50 = w_no50 / "runs_step2_ext31004" / sp_ext18.run_id
    rdir_no50.mkdir(parents=True)
    no50_ckpt = dict(valid_ckpt18)
    no50_ckpt["probe_trace_jsonl_text"] = "\n".join(
        json.dumps({"run_id": sp_ext18.run_id, "step": s_i, "probe/ce": 1.1, "probe/valid_tokens": 512.0})
        for s_i in (0, 100)
    ) + "\n"
    torch.save(no50_ckpt, str(rdir_no50 / "resume_state.pt"))
    with pytest.raises(RuntimeError, match="missing required probe milestones"):
        camp.phase_step2_extension_31004(w_no50)
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" not in r18_store

    # Full 392-tensor checkpoint with `{0, 50, 100}` probe milestones PASSES pre-CAS validation!
    w_full392 = tmp_path / "r18_3_full392_ok"
    rdir_full392 = w_full392 / "runs_step2_ext31004" / sp_ext18.run_id
    rdir_full392.mkdir(parents=True)
    torch.save(valid_ckpt18, str(rdir_full392 / "resume_state.pt"))
    monkeypatch.setattr(camp, "_resolve_assigned_physical_gpu_index", lambda: (_ for _ in ()).throw(StopIteration("full392_passed_precas")))
    with pytest.raises(StopIteration, match="full392_passed_precas"):
        camp.phase_step2_extension_31004(w_full392)
    assert f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json" in r18_store

    # R17-6 / R18: `DONE.launcher_nonce != LOCK.launcher_nonce` AND mismatched LFS `adapter_bundle.tar.gz` SHA-256 FAIL CLOSED!
    _populate_r18()
    elig_sha18 = _canonical_hash(camp.phase_step2_analyze(tmp_path / "r18_elig_sha")["outcome_tree"])
    ext_all18 = camp.build_step2_extension_31004_specs()
    r18_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json"] = {
        "seed": 31004,
        "parent_commit": "rev_r18_0001",
        "launcher_nonce": "a" * 32,
        "eligible_3seed_outcome_sha256": elig_sha18,
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": bound18,
        "runs": [s.run_id for s in ext_all18],
    }
    r18_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_DONE.json"] = {
        "seed": 31004,
        "status": "done",
        "launcher_nonce": "b" * 32,
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": bound18,
        "eligible_3seed_outcome_sha256": elig_sha18,
        "runs_completed": [s.run_id for s in ext_all18],
    }
    with pytest.raises(RuntimeError, match="extension lock/completion binding"):
        camp.phase_step2_analyze(tmp_path / "r18_nonce_mismatch")

    r18_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_DONE.json"]["launcher_nonce"] = "a" * 32
    for sp_e18 in ext_all18:
        trel18 = f"llm_neo_stage2_2027/step2_runs/{sp_e18.run_id}/adapter_bundle.tar.gz"
        r18_bytes[trel18] = b"tar_bytes"
        r18_store[f"llm_neo_stage2_2027/step2_runs/{sp_e18.run_id}/vault_sha256.json"] = {
            "run_id": sp_e18.run_id,
            "adapter_weights_sha256": "1" * 64,
            "adapter_meta_sha256": "2" * 64,
            "bundle_tar_gz_sha256": "3" * 64,
        }
        r18_sibs[trel18] = SimpleNamespace(rfilename=trel18, size=128, lfs={"sha256": "4" * 64})
        r18_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp_e18.run_id}.json"] = {"run_id": sp_e18.run_id, "macro_avg": 1.0, "paired_file": f"paired_{sp_e18.run_id}.jsonl.gz", "benchmarks": ok_benches18}
        r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp_e18.run_id}.json"] = json.loads(json.dumps(r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1}.json"]))
        r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp_e18.run_id}.json"]["run_id"] = sp_e18.run_id
        r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp_e18.run_id}.json"]["training_hardware_and_stack"]["run_id"] = sp_e18.run_id
        r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp_e18.run_id}.json"] = json.loads(json.dumps(r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kc1}.json"]))
        r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp_e18.run_id}.json"] = {**json.loads(json.dumps(r18_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{kc1}.json"])), "run_id": sp_e18.run_id}
    _inject_r9_mandatory_store_fields(
        r18_store,
        math_ids=math_ids18,
        gsm_ids=gsm_ids18,
        hq_sha="1" * 64,
        ha_sha="2" * 64,
        s31001_gpu_name="PRO6000_31001",
        s31001_gpu_uuid="GPU-R18-31001",
        bytes_dict=r18_bytes,
    )
    with pytest.raises(RuntimeError, match="remote LFS adapter_bundle\\.tar\\.gz SHA-256"):
        camp.phase_step2_analyze(tmp_path / "r18_lfs_tar_sha_mismatch")

    # --- 5. Opus B2 + Astra R17-10: Fake 2-token `"12"` FAILS CLOSED, while non-canonical BPE token split PASSES! ---
    w_prep18 = tmp_path / "r18_b2_prep"
    dc_prep18 = w_prep18 / "data_cache"
    raw_c18 = w_prep18 / "raw_vllm_generations_cache"
    dc_prep18.mkdir(parents=True)
    raw_c18.mkdir(parents=True)
    src_2_18 = [
        {"id": "gsm8k_train_0", "domain": "math", "source": "gsm8k_train", "prompt": "Solve 0.", "response": "Step one " * 8 + "final 0", "teacher_finish_reason": "stop", "teacher_stop_reason": None, "teacher_num_tokens": 36},
        {"id": "openhermes_2_5_1", "domain": "general", "source": "openhermes_2_5", "prompt": "Explain 1.", "response": "General paragraph " * 8 + "end 1", "teacher_finish_reason": "stop", "teacher_stop_reason": None, "teacher_num_tokens": 36},
    ]
    for fn_p18, dt_p18, pt_p18, gm_p18, tf_p18, rw_p18 in (
        ("qwen3_8b_10k.jsonl", "qwen3_8b_10k", None, "Qwen/Qwen3-8B", "qwen3", src_2_18),
        ("olmo2_7b_10k.jsonl", "olmo2_7b_10k", None, "allenai/OLMo-2-1124-7B-Instruct", "olmo2", src_2_18),
        ("qwen3_probe.jsonl", "qwen3_8b_10k", "qwen3_probe", "Qwen/Qwen3-8B", "qwen3", [{"id": "pr0", "prompt": "P", "response": "R"}]),
        ("olmo2_probe.jsonl", "olmo2_7b_10k", "olmo2_probe", "allenai/OLMo-2-1124-7B-Instruct", "olmo2", [{"id": "op0", "prompt": "P", "response": "R"}]),
    ):
        (dc_prep18 / fn_p18).write_text("\n".join(json.dumps(x) for x in rw_p18) + "\n", encoding="utf-8")
        m_p18: Dict[str, Any] = {
            "dataset_tag": dt_p18,
            "generator_model": gm_p18,
            "tokenizer_family": tf_p18,
            "num_examples": len(rw_p18),
            "total_records": len(rw_p18),
            "prompt_ids_sha256": _canonical_hash([x["id"] for x in rw_p18]),
            "responses_sha256": _canonical_hash([x["response"] for x in rw_p18]),
            "dataset_sha256": _canonical_hash(rw_p18),
            "decoding_config": dict(camp.FROZEN_TEACHER_DECODING_CONFIG),
        }
        if pt_p18:
            m_p18["probe_tag"] = pt_p18
        (dc_prep18 / f"{fn_p18}.meta.json").write_text(json.dumps(m_p18), encoding="utf-8")

    class _NonCanonBPETok(_DummyByteUTF8Tokenizer):
        def __init__(self, eos_ids: Any = 100257) -> None:
            super().__init__()
            self.eos_token_id = eos_ids
            self.chat_template = "{{ messages }}"

        @property
        def vocab_size(self) -> int:
            return 400

        def apply_chat_template(self, msgs: Any, tokenize: bool = False, add_generation_prompt: bool = True, **kw: Any) -> Any:
            txt = " ".join(str(m.get("content", "")) for m in msgs)
            if tokenize:
                b = super().encode(txt, add_special_tokens=False)
                tail_eos = 151645 if isinstance(self.eos_token_id, list) else int(self.eos_token_id)
                return b if add_generation_prompt else (b + [tail_eos])
            return txt

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
            if [int(x) for x in ids] == [301, 302, 303, 304, 305, 306, 307, 308, 309]:
                return "noncanonical"
            return super().decode(ids, skip_special_tokens=skip_special_tokens)

    _ds_stub18 = types.ModuleType("datasets")

    def _load_ds18(hf_id: str, subset: Any = None, split: str = "train", **kw: Any) -> List[Dict[str, Any]]:
        if "MATH-lighteval" in hf_id:
            return (
                [{"problem": f"M500 {i}.", "solution": "\\boxed{1}", "level": "Level 1", "type": "Algebra"} for i in range(500)]
                + [{"problem": f"Heldout {k} param_{k}.", "solution": f"\\boxed{{{k}}}", "level": "Level 2", "type": "Geometry"} for k in range(1700)]
            )
        if "gsm8k" in hf_id:
            return [{"question": f"Solve {i}.", "answer": "Step " * 6 + f"\n#### {i}"} for i in range(6)]
        return [
            {"conversations": [{"from": "human", "value": "Explain 1." if i == 1 else f"Topic {hf_id} {i}."}, {"from": "gpt", "value": "Clean nonmath " * 8 + f"end {i}."}]}
            for i in range(6)
        ]

    _ds_stub18.load_dataset = _load_ds18  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", _ds_stub18)
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda m_id, *a, **k: _NonCanonBPETok([151643, 151645] if "qwen" in str(m_id).lower() else 100257),
    )
    monkeypatch.setattr(
        camp,
        "resolve_model_eos_id_set",
        lambda m_id, tok=None: ({151643, 151645} if "qwen" in str(m_id).lower() else {100257}),
    )
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda self, hf_id: SimpleNamespace(sha="a1b2c3d4" * 5))
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 2)
    monkeypatch.setattr(
        camp,
        "load_benchmark_suites_from_hf",
        lambda names=None: {"mmlu": [], "arc_challenge": [], "gsm8k": [], "math500": [{"id": f"m_{i}", "question": f"M500 {i}."} for i in range(500)], "humaneval_plus": [], "mbpp_plus": []},
    )
    monkeypatch.setattr(
        camp,
        "_get_private_hf_api",
        lambda: (SimpleNamespace(repo_info=lambda *a, **k: SimpleNamespace(sha="rev_p18", private=True), list_repo_files=lambda *a, **k: []), "tok"),
    )

    def _plant_fake_2tok_12(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, list) and "--_internal_vllm_worker" in cmd:
            in_p = Path(cmd[cmd.index("--worker_in") + 1])
            out_p = Path(cmd[cmd.index("--worker_out") + 1])
            m_arg = str(cmd[cmd.index("--worker_model") + 1])
            eos_tok = 151645 if "qwen" in m_arg.lower() else 100257
            prompts_b = [json.loads(ln) for ln in in_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            bad12 = [
                {
                    **p_r,
                    "response": "12",
                    "teacher_token_ids": [4 + ord("1"), eos_tok],
                    "teacher_stripped_tokens": 0,
                    "teacher_finish_reason": "stop",
                    "teacher_raw_finish_reason": "stop",
                    "teacher_stop_reason": None,
                    "teacher_raw_stop_reason": eos_tok,
                    "teacher_final_token_id": eos_tok,
                    "teacher_num_tokens": 2,
                    "teacher_has_interior_eos": False,
                }
                for p_r in prompts_b
            ]
            out_p.write_text("\n".join(json.dumps(x) for x in bad12) + "\n", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(camp.subprocess, "run", _plant_fake_2tok_12)
    with pytest.raises(RuntimeError, match="failed input/model authentication"):
        camp.phase_prepare_step2_assets(w_prep18, dry_run_no_gpu=False)

    def _plant_noncanon_bpe_10tok(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, list) and "--_internal_vllm_worker" in cmd:
            in_p = Path(cmd[cmd.index("--worker_in") + 1])
            out_p = Path(cmd[cmd.index("--worker_out") + 1])
            m_arg = str(cmd[cmd.index("--worker_model") + 1])
            eos_tok = 151645 if "qwen" in m_arg.lower() else 100257
            prompts_b = [json.loads(ln) for ln in in_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            # 9 content tokens `[301..309]` decode to `"noncanonical"` (whose `.encode()` has `12 != 9` tokens, `|12-9|=3 > 1`!),
            # proving `Opus B2` zero-drift `teacher_token_ids` verification accepts real non-canonical BPE splits!
            ok_nc = [
                {
                    **p_r,
                    "response": "noncanonical",
                    "teacher_token_ids": [301, 302, 303, 304, 305, 306, 307, 308, 309, eos_tok],
                    "teacher_raw_text_sha256": hashlib.sha256(b"noncanonical").hexdigest(),
                    "teacher_stripped_tokens": 0,
                    "teacher_finish_reason": "stop",
                    "teacher_raw_finish_reason": "stop",
                    "teacher_stop_reason": None,
                    "teacher_raw_stop_reason": eos_tok,
                    "teacher_final_token_id": eos_tok,
                    "teacher_num_tokens": 10,
                    "teacher_has_interior_eos": False,
                }
                for p_r in prompts_b
            ]
            out_p.write_text("\n".join(json.dumps(x) for x in ok_nc) + "\n", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(camp.subprocess, "run", _plant_noncanon_bpe_10tok)
    monkeypatch.setattr(camp, "enforce_exact_joint_valid_pair_count", lambda r, t, *a, **k: (r, t, {}))
    monkeypatch.setattr(camp, "build_non_math_replacement_corpus", lambda *a, **k: (_ for _ in ()).throw(StopIteration("noncanon_bpe_passed_ok")))
    with pytest.raises(StopIteration, match="noncanon_bpe_passed_ok"):
        camp.phase_prepare_step2_assets(w_prep18, dry_run_no_gpu=False)


def test_35_round19_dual_all_blockers_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Exhaustive regression verification for every Round-19 `size=M` Dual Pre-Run Gate finding
    (`Astra-6.3 @ ultra` `57_*` `R19-1..5` + `Opus-5.5 @ high` `58_*` `N1` & `P2 #1..4`):
      1. `Astra R19-1` + `Opus N1`:
         - `[21704, 249, 820, 220, 19, 17, 198, 820, 21704, 151643]` (`"∛#### 42\\n####" + "\\xe2\\x88" + <eos>`,
           where `content_tids[-8]` is continuation byte `249 = 0x9B` of `∛`) resolves uniquely to
           `("∛#### 42\\n####", True)` and scores `self_terminated_correct == 1.0` for `gold="42"`!
         - vLLM incremental holdback tokens `11995 -> " \\xe2\\x88"`, `[2858, 234] -> " \\xe2" + "\\x88"`,
           `29333 -> " \\ufffd"`, `82266 -> ".\\ufffd"`, and `9973 -> "\\ufffd\\ufffd"` reconcile cleanly via
           `_reconcile_vllm_incremental_utf8_holdback`, while dropping any normal trailing token raises `ValueError`!
      2. `Astra R19-2` + `Opus P2 #3`: Omitting `stop_hit_item_ids` on `HumanEval+` cells FAILS CLOSED!
      3. `Astra R19-3`: Out-of-vocabulary `teacher_token_ids` (`[16, 17] + [999999]*2046`) or mismatched
         `teacher_raw_text_sha256` FAILS CLOSED!
      4. `Astra R19-4` + `Opus P2 #4`: `s31004` remote archive with empty `siblings` (no LFS SHA) AND mismatched
         raw archive bytes (`7b6dd9b0... != 33333333...`) FAILS CLOSED in `phase_step2_analyze`!
      5. `Astra R19-5` + `Opus P2 #1 & #2`: Direct unit test of `_clone_identical_weight_sidecar_audit`, and
         `inshard_interm_ev` preserving `calibration_half_kl` / `verification_half_kl` catches unselected `0.75`
         grid-dose `search_trace` mismatch immediately!
    """
    import gzip
    import io
    import sys
    import types
    from types import SimpleNamespace
    import huggingface_hub
    import transformers
    import neo_modern.contract_audit_eval as cae
    import neo_modern.orchestrator as orch_r19
    import neo_modern.tools.run_post_review_campaign as camp
    from neo_modern.data_pipeline import _canonical_hash
    from neo_modern.step2_supervision_matrix import build_dual_stream_gpu_schedule, build_step2_specs
    from neo_modern.tools.wave3_decisive_verification import CANONICAL_QWEN3_PROBE_SHA256

    assert camp.EXPECTED_ADDENDUM3_VERSION == "addendum_3_v2.11_locked"
    bound19 = camp.verify_addendum3_preregistration_binding(
        Path(__file__).resolve().parents[1] / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
    )
    assert len(bound19) == 12

    # --- 1. Astra R19-1 + Opus N1: Exact Qwen ByteLevel BPE table reproduction ---
    b2u = {v: k for k, v in cae._GPT2_UNICODE_TO_BYTE.items()}

    def _bytes_to_gpt2_str(bs: bytes) -> str:
        return "".join(b2u[b] for b in bs)

    class _QwenByteLevelR19Tok:
        eos_token_id = [151643, 151645]
        byte_decoder = dict(cae._GPT2_UNICODE_TO_BYTE)
        _id_to_bytes = {
            21704: b"\xe2\x88",          # first 2 bytes of `∛` (`\xe2\x88\x9b`)
            249: b"\x9b",                # 3rd continuation byte of `∛`!
            820: b"####",
            220: b" ",
            19: b"4",
            17: b"2",
            198: b"\n",
            11995: b" \xe2\x88",         # Opus N1: space + partial 3-byte UTF-8 (`ĠâĪ`)
            2858: b" \xe2",              # Opus N1: space + 1st byte of 3-byte UTF-8 (`Ġâ`)
            234: b"\x88",                # 2nd byte of 3-byte UTF-8 (`Ī`)
            29333: b" \xef\xbf\xbd",     # Opus N1 & Astra R19-1: space + complete U+FFFD (`Ġï¿½`)
            82266: b".\xef\xbf\xbd",     # Astra R19-1: dot + complete U+FFFD (`.ï¿½`)
            9973: b"\xef\xbf\xbd\xef\xbf\xbd",
        }
        _special_ids = {151643: "<|endoftext|>", 151644: "<|im_start|>", 151645: "<|im_end|>"}

        def get_vocab(self) -> Dict[str, int]:
            out = {_bytes_to_gpt2_str(v): k for k, v in self._id_to_bytes.items()}
            for sid, sstr in self._special_ids.items():
                out[sstr] = sid
            return out

        def convert_ids_to_tokens(self, ids: Any) -> Any:
            single = isinstance(ids, int)
            seq = [ids] if single else list(ids)
            res = []
            for tid in seq:
                t_i = int(tid)
                if t_i in self._special_ids:
                    res.append(self._special_ids[t_i])
                elif t_i in self._id_to_bytes:
                    res.append(_bytes_to_gpt2_str(self._id_to_bytes[t_i]))
                else:
                    res.append(None)
            return res[0] if single else res

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
            buf = bytearray()
            parts: List[str] = []
            for tid in ids:
                t_i = int(tid)
                if t_i in self._special_ids:
                    if not skip_special_tokens:
                        if buf:
                            parts.append(buf.decode("utf-8", errors="replace"))
                            buf.clear()
                        parts.append(self._special_ids[t_i])
                    continue
                if t_i in self._id_to_bytes:
                    buf.extend(self._id_to_bytes[t_i])
            if buf:
                parts.append(buf.decode("utf-8", errors="replace"))
            return "".join(parts)

    q19_tok = _QwenByteLevelR19Tok()
    q_eos = {151643, 151645}

    # Astra R19-1 exact sequence `[21704, 249, 820, 220, 19, 17, 198, 820, 21704, 151643]`, gold="42":
    r19_seq = [21704, 249, 820, 220, 19, 17, 198, 820, 21704, 151643]
    u_txt_cuberoot, dang_cuberoot = cae._resolve_canonical_decode_and_utf8_tail(r19_seq[:-1], q19_tok)
    assert dang_cuberoot is True
    assert u_txt_cuberoot == "∛#### 42\n####"
    rec_cuberoot = cae._reconcile_vllm_incremental_utf8_holdback("∛#### 42\n####", r19_seq, q_eos, q19_tok)
    ver_cuberoot = cae._verify_decoded_text_matches_token_ids(rec_cuberoot, r19_seq, q_eos, q19_tok, "r19_cuberoot", finish_reason="stop")
    assert ver_cuberoot == "∛#### 42\n####"
    sc_r19, _ = cae.score_termination_intervention_records(
        "gsm8k",
        [{"id": "g_r19", "answer": "42"}],
        [{"text": ver_cuberoot, "token_ids": r19_seq, "num_tokens": len(r19_seq), "finish_reason": "stop", "stop_reason": None}],
        eos_id_set=q_eos,
        tokenizer=q19_tok,
    )
    assert sc_r19["self_terminated_accuracy"] == 1.0

    # Astra R20-1 exact sequence `[21704, 249, 820, 220, 19, 17, 198, 820, 21704, 151644, 151643]` (`151644 = <|im_start|>` skipped by canonical decode!):
    r20_seq = [21704, 249, 820, 220, 19, 17, 198, 820, 21704, 151644, 151643]
    u_txt_r20, dang_r20 = cae._resolve_canonical_decode_and_utf8_tail(r20_seq[:-1], q19_tok)
    assert dang_r20 is True
    assert u_txt_r20 == "∛#### 42\n####"
    rec_r20 = cae._reconcile_vllm_incremental_utf8_holdback("∛#### 42\n####", r20_seq, q_eos, q19_tok)
    ver_r20 = cae._verify_decoded_text_matches_token_ids(rec_r20, r20_seq, q_eos, q19_tok, "r20_special_mask", finish_reason="stop")
    assert ver_r20 == "∛#### 42\n####"
    sc_r20, _ = cae.score_termination_intervention_records(
        "gsm8k",
        [{"id": "g_r20", "answer": "42"}],
        [{"text": ver_r20, "token_ids": r20_seq, "num_tokens": len(r20_seq), "finish_reason": "stop", "stop_reason": None}],
        eos_id_set=q_eos,
        tokenizer=q19_tok,
    )
    assert sc_r20["self_terminated_accuracy"] == 1.0

    # Opus N1 `[... 11995]` (`" \xe2\x88"`), `[... 2858, 234]` (`" \xe2" + "\x88"`), `[... 29333]` (`" \ufffd"`), `[... 82266]` (`".\ufffd"`):
    base_42 = [820, 220, 19, 17]  # `"#### 42"`
    for tail_toks, vllm_held_text, exp_unique in (
        ([11995], "#### 42", "#### 42 "),
        ([2858, 234], "#### 42", "#### 42 "),
        ([29333], "#### 42", "#### 42 \ufffd"),
        ([82266], "#### 42", "#### 42.\ufffd"),
        ([9973], "#### 42", "#### 42\ufffd\ufffd"),
    ):
        seq_t = base_42 + tail_toks
        rec_t = cae._reconcile_vllm_incremental_utf8_holdback(vllm_held_text, seq_t, q_eos, q19_tok)
        assert rec_t == exp_unique
        assert cae._verify_decoded_text_matches_token_ids(rec_t, seq_t, q_eos, q19_tok, "r19_holdback", finish_reason="length") == exp_unique

    # Dropping a normal trailing token (`base_42` = `"#### 42"`, feeding `"#### 4"`) MUST STILL FAIL CLOSED!
    rec_drop_norm = cae._reconcile_vllm_incremental_utf8_holdback("#### 4", base_42, q_eos, q19_tok)
    assert rec_drop_norm == "#### 4"
    with pytest.raises(ValueError, match="contradicts unique canonical token_ids"):
        cae._verify_decoded_text_matches_token_ids(rec_drop_norm, base_42, q_eos, q19_tok, "r19_drop_norm", finish_reason="length")
    # Dropping a normal token BEFORE `[29333]` (`"#### 42 \ufffd"`, feeding `"#### 4"`) MUST ALSO FAIL CLOSED!
    rec_drop_before_fffd = cae._reconcile_vllm_incremental_utf8_holdback("#### 4", base_42 + [29333], q_eos, q19_tok)
    with pytest.raises(ValueError, match="contradicts unique canonical token_ids"):
        cae._verify_decoded_text_matches_token_ids(rec_drop_before_fffd, base_42 + [29333], q_eos, q19_tok, "r19_drop_before_fffd", finish_reason="length")
    # Astra R20 line 33: Feeding partial `"#### 42 "` (which is NOT an exact `j`-token holdback prefix for `[... 29333]`) MUST ALSO FAIL CLOSED!
    rec_partial_29333 = cae._reconcile_vllm_incremental_utf8_holdback("#### 42 ", base_42 + [29333], q_eos, q19_tok)
    assert rec_partial_29333 == "#### 42 "
    with pytest.raises(ValueError, match="contradicts unique canonical token_ids"):
        cae._verify_decoded_text_matches_token_ids(rec_partial_29333, base_42 + [29333], q_eos, q19_tok, "r20_partial_29333", finish_reason="length")

    # --- 2, 4, & 5. End-to-End `phase_step2_analyze` + `_clone_identical_weight_sidecar_audit` + `R19-5` ---
    pr_raw19, _ = _get_cached_r13_step2_assets()
    monkeypatch.setattr(camp, "CANONICAL_QWEN3_PROBE_SHA256", hashlib.sha256(pr_raw19["llm_neo_stage2_2027/data_cache/qwen3_probe.jsonl"]).hexdigest())
    monkeypatch.setattr(
        orch_r19,
        "CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256",
        {k: v for k, v in orch_r19.CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256.items() if k in ("mmlu", "gsm8k", "humaneval_plus")},
    )
    monkeypatch.setattr(camp, "CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256", _canonical_hash({f"gsm8k_{i}": "42" for i in range(1319)}))
    monkeypatch.setattr(camp, "CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256", _canonical_hash({f"mmlu_{i}": [4, 1] for i in range(2000)}))
    r19_store: Dict[str, Any] = {}
    r19_bytes: Dict[str, bytes] = {}
    all_specs19 = build_step2_specs(include_olmo2=True)
    sched19 = build_dual_stream_gpu_schedule(all_specs19, num_cards=3)
    ok_gz19, ok_benches19 = _get_cached_synth_p0_paired_gz()
    he_ids19 = [f"HumanEval/{i}" for i in range(164)]
    math_ids19 = [f"m1600_{i:04d}" for i in range(1600)]
    gsm_ids19 = [f"gsm8k_{i}" for i in range(1319)]

    def _populate_r19() -> None:
        r19_store.clear()
        r19_bytes.clear()
        r19_store[f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"] = {
            "mmlu_strat2000": [{"id": f"mmlu_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
        }
        r19_store[f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"] = {
            "humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids19, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids19, "per_item_scores": [1.0 if i < 100 else 0.0 for i in range(164)]},
            }
        }
        r19_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"] = {
            "run_id": "orig_qwen3_1p7b_base",
            "three_scores_summary": {"mmlu_raw_r0_acc": 0.6, "mmlu_contract_fair_semantic_acc": 0.6},
            "gates": {"code_contract_grid_1e": {"humaneval_plus": {
                "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 100 / 164.0},
                "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 100 / 164.0},
            }}},
        }
        _olmo_p19 = {
            "model": "allenai/OLMo-2-0425-1B",
            "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
            "gsm8k_first_answer_acc": 0.45,
            "gsm8k_self_terminated_acc": 0.42,
            "threshold": 0.80,
            "olmo2_replication_enabled": True,
            "audit_protocol_hash": "proto_olmo",
            "evaluated_utc": "2026-12-17T00:00:00Z",
        }
        _olmo_p19["precondition_sha256"] = _canonical_hash(_olmo_p19)
        r19_store["llm_neo_stage2_2027/step2_corpora/olmo2_orig_precondition.json"] = _olmo_p19
        r19_store[f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json"] = {"run_id": "orig_olmo2_0425_1b", "three_scores_summary": {"gsm8k_natural_eos_before_delim": 1200 / 1319.0}}
        r19_store[f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json"] = [{"id": f"gsm8k_{i}", "natural_eos_before_next_question": (i < 1200)} for i in range(1319)]
        for sp in all_specs19:
            gh = 100 if "_armKbare_" in sp.run_id else 950
            mh = 738 if "_armT_" in sp.run_id else 700
            pf_n = f"paired_{sp.run_id}.jsonl.gz"
            r19_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json"] = {"run_id": sp.run_id, "macro_avg": 1.0, "paired_file": pf_n, "benchmarks": ok_benches19}
            r19_bytes[f"{STEP2_AUDIT_HF_DIR}/p0/{pf_n}"] = ok_gz19
            r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json"] = {
                "run_id": sp.run_id,
                "hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-R19-{sp.seed}"}},
                "training_hardware_and_stack": {"assigned_physical_gpu": {"name": f"PRO6000_{sp.seed}", "uuid": f"GPU-R19-{sp.seed}"}},
                "three_scores_summary": {
                    "gsm8k_first_answer_acc": gh / 1319.0,
                    "gsm8k_self_terminated_acc": gh / 1319.0,
                    "gsm8k_natural_eos_before_delim": 1200 / 1319.0,
                    "mmlu_raw_r0_acc": 0.6,
                    "mmlu_contract_fair_semantic_acc": 0.6,
                },
                "gates": {
                    "math_heldout_1600": {"questions_sha256": "1" * 64, "answers_sha256": "2" * 64, "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": mh / 1600.0}},
                    "code_contract_grid_1e": {"humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"accuracy": 88 / 164.0},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"accuracy": 92 / 164.0},
                    }},
                    "five_bucket_position_kl_1c": {
                        "scalar_kl_full_vocab": 0.15,
                        "bucket_kl_full_vocab": {"terminal_eos_fence_delim": 0.04, "math_derivation_body": 0.11, "general_code_body": 0.10},
                        "terminal_eos_vs_top_continuation_log_odds_median_stu": 2.5,
                    },
                },
            }
            r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json"] = {
                "run_id": sp.run_id, "questions_sha256": "1" * 64, "answers_sha256": "2" * 64, "ids": math_ids19,
                "fair_first_answer_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
                "fair_self_terminated_correct": [1.0 if i < mh else 0.0 for i in range(1600)],
            }
            r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json"] = [
                {"id": gsm_ids19[i], "first_answer_correct": (1.0 if i < gh else 0.0), "natural_eos_before_next_question": (i < 1200), "self_terminated_correct": (1.0 if (i < gh and i < 1200) else 0.0)}
                for i in range(1319)
            ]
            if "_armKchat_" in sp.run_id and "qwen3" in sp.run_id:
                r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sp.run_id}.json"] = {
                    "mmlu_strat2000": [{"id": f"mmlu_{i}", "raw_r0_correct": (1.0 if i < 1200 else 0.0), "semantic_agg_correct": (1.0 if i < 1200 else 0.0)} for i in range(2000)]
                }
                r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sp.run_id}.json"] = {
                    "humaneval_plus": {
                        "plain_fewshot__offline_default_stops__literal_strict": {"item_ids": he_ids19, "per_item_scores": [1.0 if i < 88 else 0.0 for i in range(164)]},
                        "plain_fewshot__offline_default_stops__fence_ast_fair": {"item_ids": he_ids19, "per_item_scores": [1.0 if i < 92 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__literal_strict": {"item_ids": he_ids19, "per_item_scores": [1.0 if i < 88 else 0.0 for i in range(164)]},
                        "plain_fewshot__no_early_stops__fence_ast_fair": {"item_ids": he_ids19, "per_item_scores": [1.0 if i < 92 else 0.0 for i in range(164)]},
                    }
                }
        for c_idx, streams in sched19.items():
            r19_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{c_idx}_DONE.json"] = {
                "status": "done",
                "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
                "bound_addendum3_sha256": bound19,
                "runs_completed": streams["primary_kd_stream"] + streams["companion_ce_stream"],
            }
        _inject_r9_mandatory_store_fields(
            r19_store,
            math_ids=math_ids19,
            gsm_ids=gsm_ids19,
            hq_sha="1" * 64,
            ha_sha="2" * 64,
            s31001_gpu_name="PRO6000_31001",
            s31001_gpu_uuid="GPU-R19-31001",
            bytes_dict=r19_bytes,
        )

    class _R19EmptySibsApi:
        def repo_info(self, repo_id: str, repo_type: str = "model", revision: Any = None, files_metadata: bool = False) -> Any:
            return SimpleNamespace(sha="rev_r19_0001", private=True, siblings=[])

        def list_repo_files(self, repo_id: str, repo_type: str = "model", revision: Any = None) -> List[str]:
            return list(set(r19_store.keys()) | set(r19_bytes.keys()))

        def create_commit(self, repo_id: str, repo_type: str, operations: List[Any], commit_message: str, parent_commit: Any = None) -> None:
            for op in operations:
                r19_store[op.path_in_repo] = json.loads(Path(op.path_or_fileobj).read_text(encoding="utf-8"))

    def _dl_r19(repo_id: str, repo_type: str, filename: str, token: Any = None, revision: Any = None, cache_dir: Any = None, force_download: bool = False) -> str:
        out_f = Path(cache_dir) / filename.replace("/", "__")
        out_f.parent.mkdir(parents=True, exist_ok=True)
        if filename in r19_bytes:
            out_f.write_bytes(r19_bytes[filename])
        else:
            out_f.write_text(json.dumps(r19_store[filename]), encoding="utf-8")
        return str(out_f)

    monkeypatch.setattr(camp, "_get_private_hf_api", lambda: (_R19EmptySibsApi(), "tok"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _dl_r19)

    # Astra R19-2: Deleting `stop_hit_item_ids` on BOTH `offline_default_stops` cells FAILS CLOSED!
    _populate_r19()
    kc1_19 = "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001"
    he_g_19 = r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1_19}.json"]["gates"]["code_contract_grid_1e"]["humaneval_plus"]
    for off_c19 in (
        "plain_fewshot__offline_default_stops__literal_strict",
        "plain_fewshot__offline_default_stops__fence_ast_fair",
    ):
        del he_g_19[off_c19]["stop_hit_item_ids"]
    with pytest.raises(RuntimeError, match="missing mandatory `stop_hit_item_ids` list"):
        camp.phase_step2_analyze(tmp_path / "r19_2_missing_stop_hit_ids")

    # Opus P2 #1: Direct unit test of `_clone_identical_weight_sidecar_audit`!
    _populate_r19()
    clone_dir = tmp_path / "r19_clone_unit"
    clone_dir.mkdir(parents=True)
    src_am_c = json.loads(json.dumps(r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1_19}.json"]))
    src_am_c["weights_sha256"] = "e" * 64
    (clone_dir / f"audit_metrics_{kc1_19}.json").write_text(json.dumps(src_am_c), encoding="utf-8")
    for p_pref, sk_rel in (
        ("audit_gsm8k_paired_", f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kc1_19}.json"),
        ("audit_heldout1600_paired_", f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{kc1_19}.json"),
        ("audit_code_grid_paired_", f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{kc1_19}.json"),
        ("audit_mcq_paired_", f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{kc1_19}.json"),
    ):
        (clone_dir / f"{p_pref}{kc1_19}.json").write_text(json.dumps(r19_store[sk_rel]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="weights_sha256 mismatch"):
        camp._clone_identical_weight_sidecar_audit(clone_dir, kc1_19, "dst_bad_sha", "f" * 64, include_code_and_mcq=True)
    cloned_doc = camp._clone_identical_weight_sidecar_audit(
        clone_dir, kc1_19, "p2_qwen3_1p7b_armKchat_klmatched_wlam_s31001", "e" * 64, include_code_and_mcq=True
    )
    assert cloned_doc["run_id"] == "p2_qwen3_1p7b_armKchat_klmatched_wlam_s31001"
    assert cloned_doc["cloned_from_identical_weight_run_id"] == kc1_19
    assert "training_hardware_and_stack" not in cloned_doc
    assert json.loads((clone_dir / "audit_heldout1600_paired_p2_qwen3_1p7b_armKchat_klmatched_wlam_s31001.json").read_text())["run_id"] == "p2_qwen3_1p7b_armKchat_klmatched_wlam_s31001"

    # Astra R19-5 & Opus P2 #2: In-shard `inshard_interm_ev` preserving `calibration_half_kl` catches unselected `0.75` grid-dose `search_trace` mismatch!
    _populate_r19()
    d75_r19 = "p2_qwen3_1p7b_armKchat_doselam0p75_s31001"
    w1_doc = json.loads(json.dumps(r19_store[f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s31001.json"]))
    for d_pt19 in w1_doc["dose_response_curve"]:
        if d_pt19["run_id"] == d75_r19:
            d_pt19["scalar_kl"] = 0.15
    r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{d75_r19}.json"]["gates"]["five_bucket_position_kl_1c"].update(
        {
            "calibration_half_kl_full_vocab": 0.15,
            "verification_half_kl_full_vocab": 0.15,
            "historical_non_mcq_probe_kl_full_vocab": 0.15,
            "scalar_kl_full_vocab": 0.15,
            "bucket_kl_full_vocab": {b_k: 0.15 for b_k in camp.FIVE_BUCKET_NAMES},
        }
    )
    interm_ev_r19 = {}
    for _it19 in ("0p0", "0p25", "0p5", "0p75", "1p25"):
        _ir19 = f"p2_qwen3_1p7b_armKchat_doselam{_it19}_s31001"
        _iam19 = r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_ir19}.json"]
        _ifb19 = _iam19["gates"]["five_bucket_position_kl_1c"]
        interm_ev_r19[_ir19] = {
            "scalar_kl": float(_ifb19["scalar_kl_full_vocab"]),
            "calibration_half_kl": float(_ifb19["calibration_half_kl_full_vocab"]),
            "verification_half_kl": float(_ifb19["verification_half_kl_full_vocab"]),
            "gsm8k_natural_eos_before_delim": float(_iam19["three_scores_summary"]["gsm8k_natural_eos_before_delim"]),
            "gsm8k_self_terminated_acc": float(_iam19["three_scores_summary"]["gsm8k_self_terminated_acc"]),
            "heldout1600_fair_first_acc": float(_iam19["gates"]["math_heldout_1600"]["contract_fair_concise_boxed_eos_only"]["first_answer_accuracy"]),
        }
    with pytest.raises(RuntimeError, match="search_trace.*at grid dose lambda=0\\.75.*contradicts.*doselam0p75"):
        camp.validate_w_lambda_report_strict(
            w1_doc,
            expected_seed=31001,
            lr_s="2e-05",
            aligned_kbare_selfterm_vec=[1.0 if i < 100 else 0.0 for i in range(1319)],
            aligned_wlam_selfterm_vec=[1.0 if i < 950 else 0.0 for i in range(1319)],
            aligned_wlam_nateos_vec=[i < 1200 for i in range(1319)],
            sidecar_audit_metrics=r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armKchat_klmatched_wlam_s31001.json"],
            aligned_kchat_selfterm_vec=[1.0 if i < 950 else 0.0 for i in range(1319)],
            aligned_kchat_nateos_vec=[i < 1200 for i in range(1319)],
            aligned_wlam_heldout_vec=[1.0 if i < 700 else 0.0 for i in range(1600)],
            aligned_kchat_heldout_vec=[1.0 if i < 700 else 0.0 for i in range(1600)],
            kbare_audit_metrics=r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s31001.json"],
            kchat_audit_metrics=r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1_19}.json"],
            interm_dose_verified_endpoints=interm_ev_r19,
            doselam0_audit_metrics=r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_armKchat_doselam0p0_s31001.json"],
        )

    # Astra R19-4: Empty `siblings` (no LFS SHA) + mismatched archive bytes (`sha256(b"real_archive") != "3"*64`) FAILS CLOSED!
    _populate_r19()
    elig_sha19 = _canonical_hash(camp.phase_step2_analyze(tmp_path / "r19_elig")["outcome_tree"])
    ext_all19 = camp.build_step2_extension_31004_specs()
    r19_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json"] = {
        "seed": 31004, "parent_commit": "rev_r19_0001", "launcher_nonce": "a" * 32,
        "eligible_3seed_outcome_sha256": elig_sha19, "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": bound19, "runs": [s.run_id for s in ext_all19],
    }
    r19_store[f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_DONE.json"] = {
        "seed": 31004, "status": "done", "launcher_nonce": "a" * 32,
        "addendum_version": camp.EXPECTED_ADDENDUM3_VERSION, "bound_addendum3_sha256": bound19,
        "eligible_3seed_outcome_sha256": elig_sha19, "runs_completed": [s.run_id for s in ext_all19],
    }
    for sp_e19 in ext_all19:
        trel19 = f"llm_neo_stage2_2027/step2_runs/{sp_e19.run_id}/adapter_bundle.tar.gz"
        r19_bytes[trel19] = b"real_archive_bytes_7b6dd9b0"
        r19_store[f"llm_neo_stage2_2027/step2_runs/{sp_e19.run_id}/vault_sha256.json"] = {
            "run_id": sp_e19.run_id, "adapter_weights_sha256": "1" * 64, "adapter_meta_sha256": "2" * 64, "bundle_tar_gz_sha256": "3" * 64,
        }
        r19_store[f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp_e19.run_id}.json"] = {"run_id": sp_e19.run_id, "macro_avg": 1.0, "paired_file": f"paired_{sp_e19.run_id}.jsonl.gz", "benchmarks": ok_benches19}
        r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp_e19.run_id}.json"] = json.loads(json.dumps(r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{kc1_19}.json"]))
        r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp_e19.run_id}.json"]["run_id"] = sp_e19.run_id
        r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp_e19.run_id}.json"]["training_hardware_and_stack"]["run_id"] = sp_e19.run_id
        r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp_e19.run_id}.json"] = json.loads(json.dumps(r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{kc1_19}.json"]))
        r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp_e19.run_id}.json"] = {**json.loads(json.dumps(r19_store[f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{kc1_19}.json"])), "run_id": sp_e19.run_id}
    _inject_r9_mandatory_store_fields(
        r19_store, math_ids=math_ids19, gsm_ids=gsm_ids19, hq_sha="1" * 64, ha_sha="2" * 64,
        s31001_gpu_name="PRO6000_31001", s31001_gpu_uuid="GPU-R19-31001", bytes_dict=r19_bytes,
    )
    w_r19_4_bad = tmp_path / "r19_4_empty_sibs_bad_bytes"
    with pytest.raises(RuntimeError, match="remote adapter_bundle\\.tar\\.gz SHA-256"):
        camp.phase_step2_analyze(w_r19_4_bad)
    assert not (w_r19_4_bad / "ALL_H200_DONE.json").exists()

    # --- 3. Astra R19-3: Out-of-vocabulary `[16, 17] + [999999]*2046` FAILS CLOSED! ---
    w_prep19 = tmp_path / "r19_3_oov_prep"
    dc_prep19 = w_prep19 / "data_cache"
    (w_prep19 / "raw_vllm_generations_cache").mkdir(parents=True)
    dc_prep19.mkdir(parents=True)
    src_2_19 = [
        {"id": "gsm8k_train_0", "domain": "math", "source": "gsm8k_train", "prompt": "Solve 0.", "response": "Step one " * 8 + "final 0", "teacher_finish_reason": "stop", "teacher_stop_reason": None, "teacher_num_tokens": 36},
        {"id": "openhermes_2_5_1", "domain": "general", "source": "openhermes_2_5", "prompt": "Explain 1.", "response": "General paragraph " * 8 + "end 1", "teacher_finish_reason": "stop", "teacher_stop_reason": None, "teacher_num_tokens": 36},
    ]
    for fn_p19, dt_p19, pt_p19, gm_p19, tf_p19, rw_p19 in (
        ("qwen3_8b_10k.jsonl", "qwen3_8b_10k", None, "Qwen/Qwen3-8B", "qwen3", src_2_19),
        ("olmo2_7b_10k.jsonl", "olmo2_7b_10k", None, "allenai/OLMo-2-1124-7B-Instruct", "olmo2", src_2_19),
        ("qwen3_probe.jsonl", "qwen3_8b_10k", "qwen3_probe", "Qwen/Qwen3-8B", "qwen3", [{"id": "pr0", "prompt": "P", "response": "R"}]),
        ("olmo2_probe.jsonl", "olmo2_7b_10k", "olmo2_probe", "allenai/OLMo-2-1124-7B-Instruct", "olmo2", [{"id": "op0", "prompt": "P", "response": "R"}]),
    ):
        (dc_prep19 / fn_p19).write_text("\n".join(json.dumps(x) for x in rw_p19) + "\n", encoding="utf-8")
        m_p19: Dict[str, Any] = {
            "dataset_tag": dt_p19, "generator_model": gm_p19, "tokenizer_family": tf_p19,
            "num_examples": len(rw_p19), "total_records": len(rw_p19),
            "prompt_ids_sha256": _canonical_hash([x["id"] for x in rw_p19]),
            "responses_sha256": _canonical_hash([x["response"] for x in rw_p19]),
            "dataset_sha256": _canonical_hash(rw_p19),
            "decoding_config": dict(camp.FROZEN_TEACHER_DECODING_CONFIG),
        }
        if pt_p19:
            m_p19["probe_tag"] = pt_p19
        (dc_prep19 / f"{fn_p19}.meta.json").write_text(json.dumps(m_p19), encoding="utf-8")

    class _R19OovIgnoreTok(_DummyByteUTF8Tokenizer):
        def __init__(self, eos_ids: Any = 100257) -> None:
            super().__init__()
            self.eos_token_id = eos_ids
            self.chat_template = "{{ messages }}"

        def get_vocab(self) -> Dict[str, int]:
            out = {f"tok_{i}": i for i in range(260)}
            e_l = self.eos_token_id if isinstance(self.eos_token_id, list) else [int(self.eos_token_id)]
            for eid in e_l:
                out[f"<eos_{eid}>"] = int(eid)
            return out

        def apply_chat_template(self, msgs: Any, tokenize: bool = False, add_generation_prompt: bool = True, **kw: Any) -> Any:
            txt = " ".join(str(m.get("content", "")) for m in msgs)
            if tokenize:
                b = super().encode(txt, add_special_tokens=False)
                tail_eos = 151645 if isinstance(self.eos_token_id, list) else int(self.eos_token_id)
                return b if add_generation_prompt else (b + [tail_eos])
            return txt

    _ds_stub19 = types.ModuleType("datasets")
    _ds_stub19.load_dataset = lambda hf_id, subset=None, split="train", **kw: (  # type: ignore[attr-defined]
        ([{"problem": f"M500 {i}.", "solution": "\\boxed{1}", "level": "Level 1", "type": "Algebra"} for i in range(500)] + [{"problem": f"Heldout {k} param_{k}.", "solution": f"\\boxed{{{k}}}", "level": "Level 2", "type": "Geometry"} for k in range(1700)])
        if "MATH-lighteval" in hf_id
        else (
            [{"question": f"Solve {i}.", "answer": "Step " * 6 + f"\n#### {i}"} for i in range(6)]
            if "gsm8k" in hf_id
            else [{"conversations": [{"from": "human", "value": "Explain 1." if i == 1 else f"Topic {hf_id} {i}."}, {"from": "gpt", "value": "Clean nonmath " * 8 + f"end {i}."}]} for i in range(6)]
        )
    )
    monkeypatch.setitem(sys.modules, "datasets", _ds_stub19)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda m_id, *a, **k: _R19OovIgnoreTok([151643, 151645] if "qwen" in str(m_id).lower() else 100257))
    monkeypatch.setattr(camp, "resolve_model_eos_id_set", lambda m_id, tok=None: ({151643, 151645} if "qwen" in str(m_id).lower() else {100257}))
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda self, hf_id: SimpleNamespace(sha="a1b2c3d4" * 5))
    monkeypatch.setattr(camp, "STEP2_REQUIRED_EXAMPLES", 2)
    monkeypatch.setattr(camp, "load_benchmark_suites_from_hf", lambda names=None: {"mmlu": [], "arc_challenge": [], "gsm8k": [], "math500": [{"id": f"m_{i}", "question": f"M500 {i}."} for i in range(500)], "humaneval_plus": [], "mbpp_plus": []})

    def _plant_oov_999999(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, list) and "--_internal_vllm_worker" in cmd:
            in_p = Path(cmd[cmd.index("--worker_in") + 1])
            out_p = Path(cmd[cmd.index("--worker_out") + 1])
            prompts_b = [json.loads(ln) for ln in in_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            oov_rows = [
                {
                    **p_r,
                    "response": "12",
                    "teacher_token_ids": [4 + ord("1"), 4 + ord("2")] + [999999] * 2046,
                    "teacher_raw_text_sha256": hashlib.sha256(b"12").hexdigest(),
                    "teacher_stripped_tokens": 0,
                    "teacher_finish_reason": "length",
                    "teacher_raw_finish_reason": "length",
                    "teacher_stop_reason": None,
                    "teacher_raw_stop_reason": None,
                    "teacher_final_token_id": 999999,
                    "teacher_num_tokens": 2048,
                    "teacher_has_interior_eos": False,
                }
                for p_r in prompts_b
            ]
            out_p.write_text("\n".join(json.dumps(x) for x in oov_rows) + "\n", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(camp.subprocess, "run", _plant_oov_999999)
    with pytest.raises(RuntimeError, match="failed input/model authentication"):
        camp.phase_prepare_step2_assets(w_prep19, dry_run_no_gpu=False)

    # Opus R20 P2 #4a: Valid in-vocab `teacher_token_ids` with mismatched `teacher_raw_text_sha256` ALSO FAILS CLOSED!
    def _plant_bad_raw_sha(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, list) and "--_internal_vllm_worker" in cmd:
            in_p = Path(cmd[cmd.index("--worker_in") + 1])
            out_p = Path(cmd[cmd.index("--worker_out") + 1])
            m_arg = str(cmd[cmd.index("--worker_model") + 1])
            eos_tok = 151645 if "qwen" in m_arg.lower() else 100257
            prompts_b = [json.loads(ln) for ln in in_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            bad_sha_rows = [
                {
                    **p_r,
                    "response": "12",
                    "teacher_token_ids": [4 + ord("1"), 4 + ord("2"), eos_tok],
                    "teacher_raw_text_sha256": "0" * 64,
                    "teacher_stripped_tokens": 0,
                    "teacher_finish_reason": "stop",
                    "teacher_raw_finish_reason": "stop",
                    "teacher_stop_reason": None,
                    "teacher_raw_stop_reason": eos_tok,
                    "teacher_final_token_id": eos_tok,
                    "teacher_num_tokens": 3,
                    "teacher_has_interior_eos": False,
                }
                for p_r in prompts_b
            ]
            out_p.write_text("\n".join(json.dumps(x) for x in bad_sha_rows) + "\n", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(camp.subprocess, "run", _plant_bad_raw_sha)
    with pytest.raises(RuntimeError, match="failed input/model authentication"):
        camp.phase_prepare_step2_assets(w_prep19, dry_run_no_gpu=False)

    # Addendum 3 v2.11: Full-corpus vs replaced-subset natural-EOS parity gate in `build_non_math_replacement_corpus`!
    t_mix = [
        {"id": f"gen_{i}", "domain": "general", "source": "openhermes_2_5", "prompt": f"Gen {i}?", "response": "Clean answer " * 4, "teacher_finish_reason": "stop", "teacher_stop_reason": None}
        for i in range(6)
    ] + [
        {"id": f"m_{i}", "domain": "math", "source": "gsm8k_train", "prompt": f"Math {i}?", "response": "Proof " * 4, "teacher_finish_reason": ("length" if i == 0 else "stop"), "teacher_stop_reason": None}
        for i in range(4)
    ]
    n_cands = [
        {"id": f"sp_{i}", "domain": "general", "source": "slimorca", "prompt": f"Spare {i}?", "response": "Spare clean " * 4, "teacher_finish_reason": "stop", "teacher_stop_reason": None}
        for i in range(8)
    ]
    # Here replaced math subset has `rep_t = 3/4 = 0.75` vs `sel_n = 1.00` (`|diff| = 0.25`), while full 10-row corpus has `full_t = 0.90` vs `full_n = 1.00` (`|diff| = 0.10`):
    with pytest.raises(ValueError, match="full-corpus natural-EOS rate mismatch"):
        camp.build_non_math_replacement_corpus(
            t_mix, n_cands, token_length_fn=len, max_token_exposure_rel_diff=0.50, max_eos_rate_abs_diff=0.30, max_full_corpus_eos_rate_abs_diff=0.035
        )
    out_n_ok, rep_n_ok = camp.build_non_math_replacement_corpus(
        t_mix, n_cands, token_length_fn=len, max_token_exposure_rel_diff=0.50, max_eos_rate_abs_diff=0.30, max_full_corpus_eos_rate_abs_diff=0.12
    )
    assert len(out_n_ok) == 10 and abs(rep_n_ok["full_corpus_eos_rate_abs_diff"] - 0.10) < 1e-9






