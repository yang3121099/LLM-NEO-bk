"""Unit tests for Step-3 `8xH200` `Fleet-v4.2` Multi-Scale & Cross-Family Distillation Module."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import pytest

from neo_modern.contract_audit_eval import resolve_model_eos_id_set
from neo_modern.step3_scale_crossfamily_fleet import (
    EXPECTED_STEP3_VERSION,
    SECRET_ENV_KEYS,
    STEP3_GAMMA05_LR,
    STEP3_PILLARS,
    LogicalGpuSlot,
    PrivateHfCredentialBroker,
    analyze_step3_paired_contrasts,
    assert_not_dev_shm_path,
    build_sanitized_worker_env,
    build_step3_specs,
    parse_outer_cuda_visible_devices,
    plan_step3_slot_assignments,
    resolve_fleet_v42_gpu_slots,
    verify_pillar_single_gpu_parity,
    verify_step3_preregistration_binding,
)


def test_step3_13file_preregistration_sha256_lock() -> None:
    verified = verify_step3_preregistration_binding()
    assert len(verified) == 13
    assert "neo_modern/step3_scale_crossfamily_fleet.py" in verified
    assert "neo_modern/eval_harness.py" in verified


def test_fleet_v42_gpu_slot_resolution_no_hardcoding_and_uuid_support() -> None:
    # 1. Arbitrary non-contiguous slice `2,5,7` -> slots 0..2 bind strictly within `{2,5,7}`
    slots_pool = resolve_fleet_v42_gpu_slots(
        execution_mode="node_pool",
        env={"CUDA_VISIBLE_DEVICES": "2,5,7"},
    )
    assert [s.assigned_cvd_token for s in slots_pool] == ["2", "5", "7"]
    assert all(not s.preserve_outer_cvd_untouched for s in slots_pool)

    # 2. Pre-isolated single-GPU per-rank worker (`Fleet-v4.2` sets 1 UUID per worker + LOCAL_RANK/WORLD_SIZE)
    slots_rank_pre = resolve_fleet_v42_gpu_slots(
        execution_mode="per_rank",
        env={"CUDA_VISIBLE_DEVICES": "GPU-abcd-1234", "LOCAL_RANK": "3", "WORLD_SIZE": "8"},
    )
    assert len(slots_rank_pre) == 1
    assert slots_rank_pre[0].slot_index == 3
    assert slots_rank_pre[0].total_slots == 8
    assert slots_rank_pre[0].assigned_cvd_token == "GPU-abcd-1234"
    assert slots_rank_pre[0].preserve_outer_cvd_untouched is True

    # 3. Multi-GPU slice passed to per_rank worker (`CUDA_VISIBLE_DEVICES=4,6,7,9`, `LOCAL_RANK=2, WORLD_SIZE=4`)
    slots_rank_slice = resolve_fleet_v42_gpu_slots(
        execution_mode="per_rank",
        env={"CUDA_VISIBLE_DEVICES": "4,6,7,9", "LOCAL_RANK": "2", "WORLD_SIZE": "4"},
    )
    assert len(slots_rank_slice) == 1
    assert slots_rank_slice[0].assigned_cvd_token == "7"
    assert slots_rank_slice[0].preserve_outer_cvd_untouched is False

    # 4. Reject duplicate, empty, or negative tokens fail-closed
    for bad in ("", "0,,1", "2,2", "-1,0"):
        with pytest.raises(ValueError):
            parse_outer_cuda_visible_devices(bad)


def test_fleet_v42_zero_trust_hf_token_isolation_and_no_dev_shm(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="/dev/shm"):
        assert_not_dev_shm_path("/dev/shm/neo_bad_cache", "HF_HOME")

    secret_val = "hf_SuperSecretUnitTestToken987654321"
    tok_file = tmp_path / ".hf_token_stage2"
    tok_file.write_text(secret_val + "\n", encoding="utf-8")

    old_hf = os.environ.get("HF_TOKEN")
    try:
        os.environ["HF_TOKEN"] = secret_val
        broker = PrivateHfCredentialBroker.from_token_file(tok_file)
        assert "HF_TOKEN" not in os.environ
        assert secret_val not in repr(broker)
        assert secret_val not in str(broker)

        slot = LogicalGpuSlot(
            slot_index=0,
            total_slots=1,
            assigned_cvd_token="GPU-abcd-1234",
            preserve_outer_cvd_untouched=True,
            outer_cvd_raw="GPU-abcd-1234",
        )
        w_env = build_sanitized_worker_env(
            work_dir=tmp_path / "work",
            slot=slot,
            base_env={"HF_TOKEN": secret_val, "HUGGING_FACE_HUB_TOKEN": secret_val, "CUSTOM_API_KEY": "abc", "PATH": "/usr/bin"},
            offline=True,
            vllm_v1_multiprocessing="1",
            broker=broker,
        )
        assert w_env["CUDA_VISIBLE_DEVICES"] == "GPU-abcd-1234"
        assert w_env["HF_HUB_OFFLINE"] == "1"
        assert w_env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"
        for k in SECRET_ENV_KEYS:
            assert k not in w_env
        assert "CUSTOM_API_KEY" not in w_env
        broker.assert_env_and_cmd_free_of_secret(w_env, ["python3", "-m", "neo_modern.train_kd"])

        with pytest.raises(RuntimeError, match="Security violation"):
            broker.assert_env_and_cmd_free_of_secret({"LEAKED_VAR": f"prefix_{secret_val}"}, ["python3"])
        with pytest.raises(RuntimeError, match="Security violation"):
            broker.assert_env_and_cmd_free_of_secret(w_env, ["python3", "--token", secret_val])
    finally:
        if old_hf is not None:
            os.environ["HF_TOKEN"] = old_hf


def test_step3_21_specs_gamma05_lr_and_alias_eos_compatibility(tmp_path: Path) -> None:
    assert math.isclose(STEP3_GAMMA05_LR, 2e-5 / math.sqrt(8.0), rel_tol=1e-9)
    specs = build_step3_specs(local_models_root=tmp_path / "local_models")
    assert len(specs) == 21
    counts = {p.pillar_id: sum(1 for s in specs if s.batch_group == p.pillar_id) for p in STEP3_PILLARS}
    assert counts == {
        "P1_QWEN3_8B_FROM_32B": 6,
        "P2_QWEN3_14B_FROM_32B": 5,
        "P3_LLAMA31_8B": 5,
        "P4_OLMO2_7B": 5,
    }

    # Verify Qwen3-32B-Instruct alias resolves `{151643, 151645}` and Qwen3-8B/14B-Base resolve `{151643}`
    q32_alias = tmp_path / "local_models" / "Qwen__Qwen3-32B-Instruct"
    q32_alias.mkdir(parents=True)
    (q32_alias / "config.json").write_text(json.dumps({"model_type": "qwen3", "eos_token_id": 151645}))
    (q32_alias / "generation_config.json").write_text(json.dumps({"eos_token_id": [151645, 151643]}))
    assert resolve_model_eos_id_set(q32_alias) == {151643, 151645}

    q8_base = tmp_path / "local_models" / "Qwen__Qwen3-8B-Base"
    q8_base.mkdir(parents=True)
    (q8_base / "config.json").write_text(json.dumps({"model_type": "qwen3", "eos_token_id": 151643}))
    assert resolve_model_eos_id_set(q8_base) == {151643}

    llama_tea = tmp_path / "local_models" / "meta-llama__Llama-3.1-8B-Instruct"
    llama_tea.mkdir(parents=True)
    (llama_tea / "config.json").write_text(json.dumps({"model_type": "llama", "eos_token_id": [128001, 128008, 128009]}))
    assert resolve_model_eos_id_set(llama_tea) == {128001, 128008, 128009}

    llama_stu = tmp_path / "local_models" / "meta-llama__Llama-3.1-8B-Base"
    llama_stu.mkdir(parents=True)
    (llama_stu / "config.json").write_text(json.dumps({"model_type": "llama", "eos_token_id": 128001}))
    assert resolve_model_eos_id_set(llama_stu) == {128001}

    # Verify node_pool and per_rank produce identical 8-slot load balance & single-card eval assignments
    slots_8 = resolve_fleet_v42_gpu_slots(
        execution_mode="node_pool",
        env={"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"},
    )
    slots_rank3 = resolve_fleet_v42_gpu_slots(
        execution_mode="per_rank",
        env={"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "LOCAL_RANK": "3", "WORLD_SIZE": "8"},
    )
    assert plan_step3_slot_assignments(specs, slots_8) == plan_step3_slot_assignments(specs, slots_rank3)


def test_step3_single_gpu_parity_and_paired_synthesis() -> None:
    specs = build_step3_specs()
    # Cross-card UUID mismatch must fail closed
    with pytest.raises(RuntimeError, match="single-card evaluation parity violated"):
        verify_pillar_single_gpu_parity(
            "P1_QWEN3_8B_FROM_32B",
            {
                "a": {"hardware_and_stack": {"gpus": [{"uuid": "GPU-111"}]}},
                "b": {"hardware_and_stack": {"gpus": [{"uuid": "GPU-222"}]}},
            },
        )

    audit_by_run = {}
    held_by_run = {}
    gsm_by_run = {}
    p0_by_run = {}
    h_ids = [f"mh_{i}" for i in range(1600)]
    g_ids = [f"gsm_{i}" for i in range(1319)]

    for pil in STEP3_PILLARS:
        u = f"GPU-H200-PILLAR-{pil.pillar_index}"
        pil_rids = [pil.orig_run_id] + [s.run_id for s in specs if s.batch_group == pil.pillar_id]
        for idx, rid in enumerate(pil_rids):
            k_cut = 700 + idx * 40
            h_vec = [1.0 if i < k_cut else 0.0 for i in range(1600)]
            g_vec = [1.0 if i < (600 + idx * 35) else 0.0 for i in range(1319)]
            audit_by_run[rid] = {
                "run_id": rid,
                "hardware_and_stack": {"gpus": [{"uuid": u}]},
                "gates": {
                    "gsm8k_termination_1b": {
                        "first_answer_accuracy": sum(g_vec) / 1319.0,
                        "self_terminated_accuracy": sum(g_vec) / 1319.0,
                        "natural_eos_before_delimiter_rate": 0.95,
                    },
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {
                            "first_answer_accuracy": sum(h_vec) / 1600.0,
                        }
                    },
                },
            }
            held_by_run[rid] = {
                "ids": h_ids,
                "fair_first_answer_correct": h_vec,
                "questions_sha256": "a" * 64,
                "answers_sha256": "b" * 64,
                "gold_map_sha256": "c" * 64,
            }
            gsm_by_run[rid] = {"ids": g_ids, "self_terminated_correct": g_vec}
            p0_by_run[rid] = {"core6_macro_accuracy": 0.60 + idx * 0.01}

    rep = analyze_step3_paired_contrasts(
        specs=specs,
        audit_metrics_by_run=audit_by_run,
        heldout_paired_by_run=held_by_run,
        gsm8k_paired_by_run=gsm_by_run,
        p0_metrics_by_run=p0_by_run,
        expected_heldout_q_sha="a" * 64,
        expected_heldout_a_sha="b" * 64,
        expected_heldout_gold_sha="c" * 64,
        n_boot=200,
    )
    assert rep["step3_version"] == EXPECTED_STEP3_VERSION
    assert len(rep["pillars"]) == 4
    assert len(rep["holm_adjusted_primary_p_values"]) == 8
    for pid, p_rep in rep["pillars"].items():
        assert p_rep["rows_orig_first"][0]["row"] == 1
        assert p_rep["rows_orig_first"][0]["arm"] == "Orig"
