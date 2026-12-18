"""Unit tests for Step-3 `8xH200` `Fleet-v4.2` Multi-Scale & Cross-Family Distillation Module (`v1.1`)."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import pytest

from neo_modern.step3_scale_crossfamily_fleet import (
    CORE6_BENCHMARKS,
    EXPECTED_ALIAS_EOS_SETS,
    EXPECTED_STEP3_VERSION,
    MANDATORY_STEP3_CORPORA_FILES,
    SECRET_ENV_KEYS,
    STEP3_GAMMA05_LR,
    STEP3_PILLARS,
    LogicalGpuSlot,
    PrivateHfCredentialBroker,
    analyze_step3_paired_contrasts,
    assert_not_dev_shm_path,
    build_sanitized_worker_env,
    build_step3_specs,
    load_p0_paired_archive_records,
    parse_outer_cuda_visible_devices,
    phase_prepare_step3_assets,
    phase_run_step3_fleet,
    plan_step3_slot_assignments,
    resolve_fleet_v42_gpu_slots,
    verify_olmo2_7b_paired_corpora_strict,
    verify_pillar_single_gpu_parity,
    verify_staged_local_model_eos_contracts,
    verify_step3_corpora_against_manifest,
    verify_step3_preregistration_binding,
)


def test_step3_13file_preregistration_sha256_lock() -> None:
    verified = verify_step3_preregistration_binding()
    assert len(verified) == 13
    assert "neo_modern/step3_scale_crossfamily_fleet.py" in verified
    assert "neo_modern/eval_harness.py" in verified


def test_fleet_v42_gpu_slot_resolution_no_slice_escape_and_mig_uuid_support() -> None:
    # 1. Arbitrary non-contiguous slice `2,5,7` -> slots 0..2 bind strictly within `{2,5,7}`
    slots_pool = resolve_fleet_v42_gpu_slots(
        execution_mode="node_pool",
        env={"CUDA_VISIBLE_DEVICES": "2,5,7"},
    )
    assert [s.assigned_cvd_token for s in slots_pool] == ["2", "5", "7"]
    assert all(not s.preserve_outer_cvd_untouched for s in slots_pool)

    # 2. Legacy MIG token format `MIG-GPU-.../1/0` + standard UUIDs (`Opus P2-2`)
    mig_tok = "MIG-GPU-12345678-abcd-ef00/1/0"
    slots_mig = resolve_fleet_v42_gpu_slots(
        execution_mode="per_rank",
        env={"CUDA_VISIBLE_DEVICES": mig_tok, "LOCAL_RANK": "3", "WORLD_SIZE": "8"},
    )
    assert len(slots_mig) == 1
    assert slots_mig[0].slot_index == 3
    assert slots_mig[0].total_slots == 8
    assert slots_mig[0].assigned_cvd_token == mig_tok
    assert slots_mig[0].preserve_outer_cvd_untouched is True

    # 3. Explicit empty `CUDA_VISIBLE_DEVICES=""` MUST fail closed even if `probed_device_count=8` is passed (`Astra P0-1`)!
    with pytest.raises(ValueError, match="non-empty outer"):
        resolve_fleet_v42_gpu_slots(
            execution_mode="node_pool",
            env={"CUDA_VISIBLE_DEVICES": ""},
            probed_device_count=8,
        )

    # 4. Unset `CUDA_VISIBLE_DEVICES` without explicit `probed_device_count` MUST fail closed (no implicit 8-GPU fallback!)
    with pytest.raises(ValueError, match="not set in environment"):
        resolve_fleet_v42_gpu_slots(execution_mode="node_pool", env={})

    # 5. Reject duplicate, empty, or negative tokens fail-closed
    for bad in ("", "   ", "0,,1", "2,2", "-1,0"):
        with pytest.raises(ValueError):
            parse_outer_cuda_visible_devices(bad)


def test_fleet_v42_zero_trust_multi_secret_isolation_reserved_keys_and_symlink_shm(tmp_path: Path) -> None:
    # Symlink pointing to `/dev/shm` with nonexistent child path MUST fail closed (`Astra P1-8`)
    shm_root = Path("/dev/shm") if Path("/dev/shm").exists() else Path("/run/shm")
    with pytest.raises(ValueError, match="/dev/shm|/run/shm"):
        assert_not_dev_shm_path("/dev/shm/nonexistent_subdir_123/cache", "HF_HOME")
    if shm_root.exists():
        sym_to_shm = tmp_path / "sneaky_shm_link"
        sym_to_shm.symlink_to(shm_root)
        with pytest.raises(ValueError, match="/dev/shm|/run/shm"):
            assert_not_dev_shm_path(sym_to_shm / "nonexistent_deep" / "hf_cache", "HF_HOME")

    broker_secret = "hf_PrimaryBrokerSecretToken987654321"
    other_env_secret = "ghp_DistinctSecondaryEnvSecret654321"
    tok_file = tmp_path / ".hf_token_stage2"
    tok_file.write_text(broker_secret + "\n", encoding="utf-8")

    saved_env = {k: os.environ.get(k) for k in ("HF_TOKEN", "HF_TOKEN_PATH", "GH_TOKEN")}
    try:
        os.environ["HF_TOKEN"] = broker_secret
        os.environ["HF_TOKEN_PATH"] = str(tok_file)
        os.environ["GH_TOKEN"] = other_env_secret
        broker = PrivateHfCredentialBroker.from_token_file(tok_file)
        assert "HF_TOKEN" not in os.environ
        assert "HF_TOKEN_PATH" not in os.environ
        assert "GH_TOKEN" not in os.environ
        assert broker_secret not in repr(broker)
        assert other_env_secret not in repr(broker)

        slot = LogicalGpuSlot(
            slot_index=0,
            total_slots=1,
            assigned_cvd_token="2",
            preserve_outer_cvd_untouched=True,
            outer_cvd_raw="2",
        )
        w_env = build_sanitized_worker_env(
            work_dir=tmp_path / "work",
            slot=slot,
            base_env={
                "HF_TOKEN": broker_secret,
                "HF_TOKEN_FILE": str(tok_file),
                "CUSTOM_AUTH_TOKEN": "tok_custom_secret_12345",
                "PATH": "/usr/bin",
            },
            offline=True,
            vllm_v1_multiprocessing="1",
            broker=broker,
        )
        assert w_env["CUDA_VISIBLE_DEVICES"] == "2"
        for k in SECRET_ENV_KEYS:
            assert k not in w_env
        assert "CUSTOM_AUTH_TOKEN" not in w_env
        broker.assert_env_and_cmd_free_of_secret(w_env, ["python3", "-m", "neo_modern.train_kd"])

        # `extra_env` attempting to override `CUDA_VISIBLE_DEVICES` or `LOCAL_RANK` MUST fail closed (`Astra P0-1`)
        for reserved_k in ("CUDA_VISIBLE_DEVICES", "LOCAL_RANK", "WORLD_SIZE", "HF_HOME"):
            with pytest.raises(ValueError, match="reserved"):
                build_sanitized_worker_env(
                    work_dir=tmp_path / "work",
                    slot=slot,
                    extra_env={reserved_k: "0,1,2,3"},
                    broker=broker,
                )

        # Distinct non-broker secret value observed in parent env MUST also be caught (`Astra P1-7`)
        with pytest.raises(RuntimeError, match="Security violation"):
            broker.assert_env_and_cmd_free_of_secret({"SNEAKY": f"bearer_{other_env_secret}"}, ["python3"])
        with pytest.raises(RuntimeError, match="Security violation"):
            broker.assert_env_and_cmd_free_of_secret(w_env, ["python3", "--arg", "tok_custom_secret_12345"])
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_step3_all_7_lexical_aliases_preserved_and_eos_verified(tmp_path: Path) -> None:
    assert math.isclose(STEP3_GAMMA05_LR, 2e-5 / math.sqrt(8.0), rel_tol=1e-9)

    # Stage symlinks pointing to bare HF snapshot hash directories (no `-Instruct` in target!)
    # to prove lexical alias preservation (`Astra P1-4` & `Opus P1-5`)!
    snap_base = tmp_path / "hf_snapshots"
    local_models = tmp_path / "local_models"
    local_models.mkdir(parents=True)

    alias_configs = {
        "Qwen__Qwen3-32B-Instruct": ({"model_type": "qwen3", "eos_token_id": 151645}, {"eos_token_id": [151645, 151643]}),
        "Qwen__Qwen3-8B-Base": ({"model_type": "qwen3", "eos_token_id": 151643}, {"eos_token_id": 151643}),
        "Qwen__Qwen3-14B-Base": ({"model_type": "qwen3", "eos_token_id": 151643}, {"eos_token_id": 151643}),
        "meta-llama__Llama-3.1-8B-Base": ({"model_type": "llama", "eos_token_id": 128001}, {"eos_token_id": 128001}),
        "meta-llama__Llama-3.1-8B-Instruct": ({"model_type": "llama", "eos_token_id": [128001, 128008, 128009]}, {"eos_token_id": [128001, 128008, 128009]}),
        "allenai__OLMo-2-1124-7B-Base": ({"model_type": "olmo2", "eos_token_id": 100257}, {"eos_token_id": 100257}),
        "allenai__OLMo-2-1124-7B-Instruct": ({"model_type": "olmo2", "eos_token_id": 100257}, {"eos_token_id": 100257}),
    }
    for idx, (alias, (cfg, gcfg)) in enumerate(alias_configs.items()):
        bare_snap = snap_base / f"0123456789abcdef_{idx}"
        bare_snap.mkdir(parents=True)
        (bare_snap / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (bare_snap / "generation_config.json").write_text(json.dumps(gcfg), encoding="utf-8")
        (local_models / alias).symlink_to(bare_snap, target_is_directory=True)

    verified_eos = verify_staged_local_model_eos_contracts(local_models, load_tokenizers=False)
    assert set(verified_eos.keys()) == set(EXPECTED_ALIAS_EOS_SETS.keys())
    for alias, exp_s in EXPECTED_ALIAS_EOS_SETS.items():
        assert set(verified_eos[alias]) == exp_s

    specs = build_step3_specs(local_models_root=local_models)
    assert len(specs) == 21
    # Ensure `.resolve()` was NOT called: teacher_model path for P1/P2 retains `Qwen__Qwen3-32B-Instruct`!
    p1_specs = [s for s in specs if s.batch_group == "P1_QWEN3_8B_FROM_32B"]
    assert all(s.teacher_model.endswith("Qwen__Qwen3-32B-Instruct") for s in p1_specs)
    # Distinct pillar-scoped teacher audit run IDs (`Astra P0-2`)
    teacher_audit_ids = [p.teacher_audit_run_id for p in STEP3_PILLARS]
    assert len(set(teacher_audit_ids)) == 4


def test_per_rank_guards_and_manifest_digest_verification(tmp_path: Path) -> None:
    tok_file = tmp_path / ".hf_token_stage2"
    tok_file.write_text("hf_TestTokenForPerRankGuards12345\n", encoding="utf-8")
    broker = PrivateHfCredentialBroker.from_token_file(tok_file)
    rank_slots = resolve_fleet_v42_gpu_slots(
        execution_mode="per_rank",
        env={"CUDA_VISIBLE_DEVICES": "2", "LOCAL_RANK": "1", "WORLD_SIZE": "4"},
    )
    # `prepare_step3_assets` MUST reject `per_rank` mode (`Opus P1-4` & `Astra P1-3`)
    with pytest.raises(ValueError, match="node_pool"):
        phase_prepare_step3_assets(
            work_dir=tmp_path / "w",
            broker=broker,
            slots=rank_slots,
            execution_mode="per_rank",
        )
    # `run_step3_fleet` in `per_rank` mode MUST require explicit `--attempt_id` (`Opus P1-3`)
    with pytest.raises(ValueError, match="attempt_id"):
        phase_run_step3_fleet(
            work_dir=tmp_path / "w",
            broker=broker,
            slots=rank_slots,
            attempt_id="",
        )

    # Corpus manifest SHA-256 verification detects tampering fail-closed (`Astra P1-6`)
    corp_dir = tmp_path / "corp"
    corp_dir.mkdir()
    digests = {}
    for fn in MANDATORY_STEP3_CORPORA_FILES:
        fp = corp_dir / fn
        fp.write_text(f'{{"file": "{fn}"}}\n', encoding="utf-8")
        digests[fn] = hashlib.sha256(fp.read_bytes()).hexdigest()
    (corp_dir / "step3_corpora_manifest.json").write_text(
        json.dumps({"step3_version": EXPECTED_STEP3_VERSION, "corpora_sha256": digests}),
        encoding="utf-8",
    )
    assert len(verify_step3_corpora_against_manifest(corp_dir)) == len(MANDATORY_STEP3_CORPORA_FILES)
    (corp_dir / "qwen3_probe.jsonl").write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="tamper/drift"):
        verify_step3_corpora_against_manifest(corp_dir)


def test_real_8gpu_hw_schema_list_gsm8k_and_core6_paired_synthesis(tmp_path: Path) -> None:
    specs = build_step3_specs()
    all_8_smi_gpus = [
        {"index": str(i), "name": "NVIDIA H200", "uuid": f"GPU-H200-NODE-CARD-{i}", "memory": "143771 MiB"}
        for i in range(8)
    ]

    def _mk_real_hw(slot_idx: int) -> dict:
        u = f"GPU-H200-NODE-CARD-{slot_idx}"
        return {
            "gpus": all_8_smi_gpus,  # Real 8-entry nvidia-smi list (`Opus P0-1`)!
            "assigned_physical_gpu": {"index": str(slot_idx), "name": "NVIDIA H200", "uuid": u},
            "cuda_runtime_device": {"index": 0, "name": "NVIDIA H200", "uuid": u},
        }

    # Cross-card UUID mismatch across Orig/Teacher/Student must fail closed even when `gpus` has 8 entries
    with pytest.raises(RuntimeError, match="single-card evaluation parity violated"):
        verify_pillar_single_gpu_parity(
            "P1_QWEN3_8B_FROM_32B",
            {
                "orig": {"hardware_and_stack": _mk_real_hw(0)},
                "teacher": {"hardware_and_stack": _mk_real_hw(1)},
            },
        )

    audit_by_run = {}
    held_by_run = {}
    gsm_by_run = {}
    p0_by_run = {}
    p0_paired_by_run = {}
    h_ids = [f"mh_{i}" for i in range(1600)]

    for pil in STEP3_PILLARS:
        hw_pil = _mk_real_hw(pil.pillar_index)
        u_pil = hw_pil["assigned_physical_gpu"]["uuid"]
        student_rids = [pil.orig_run_id] + [s.run_id for s in specs if s.batch_group == pil.pillar_id]
        all_rids = student_rids + [pil.teacher_audit_run_id]

        for idx, rid in enumerate(all_rids):
            k_cut = 700 + idx * 30
            h_vec = [1.0 if i < k_cut else 0.0 for i in range(1600)]
            # Real list-of-dicts GSM8K paired format (`contract_audit_eval.py:3470`, `Opus P0-2`)!
            gsm_recs = [
                {
                    "id": f"gsm_{i}",
                    "first_answer_correct": 1.0 if i < (650 + idx * 25) else 0.0,
                    "self_terminated_correct": 1.0 if i < (600 + idx * 30) else 0.0,
                }
                for i in range(1319)
            ]
            st_acc = sum(r["self_terminated_correct"] for r in gsm_recs) / 1319.0
            fa_acc = sum(r["first_answer_correct"] for r in gsm_recs) / 1319.0
            audit_by_run[rid] = {
                "run_id": rid,
                "hardware_and_stack": hw_pil,
                "gates": {
                    "gsm8k_termination_1b": {
                        "first_answer_accuracy": fa_acc,
                        "self_terminated_accuracy": st_acc,
                        "natural_eos_before_next_question_rate": 0.94,  # Real producer key (`Opus P1-1`)!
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
            gsm_by_run[rid] = gsm_recs

            if rid in student_rids:
                p_file = tmp_path / f"paired_{rid}.jsonl"
                lines = []
                for b_i, bname in enumerate(CORE6_BENCHMARKS):
                    for q_i in range(20):
                        c_val = 1.0 if q_i < (10 + idx + (b_i % 2)) else 0.0
                        lines.append(json.dumps({"benchmark": bname, "id": f"{bname}_{q_i}", "correct": c_val}))
                p_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
                p0_paired_by_run[rid] = load_p0_paired_archive_records(p_file)
                macro = sum(sum(m.values()) / len(m) for m in p0_paired_by_run[rid].values()) / len(CORE6_BENCHMARKS)
                p0_by_run[rid] = {
                    "run_id": rid,
                    "macro_avg": macro,
                    "provenance": {"assigned_physical_gpu": {"uuid": u_pil}},
                }

    rep = analyze_step3_paired_contrasts(
        specs=specs,
        audit_metrics_by_run=audit_by_run,
        heldout_paired_by_run=held_by_run,
        gsm8k_paired_by_run=gsm_by_run,
        p0_metrics_by_run=p0_by_run,
        p0_paired_by_run=p0_paired_by_run,
        expected_heldout_q_sha="a" * 64,
        expected_heldout_a_sha="b" * 64,
        expected_heldout_gold_sha="c" * 64,
        n_boot=100,
    )
    assert rep["step3_version"] == EXPECTED_STEP3_VERSION
    assert len(rep["pillars"]) == 4
    assert len(rep["holm_adjusted_primary_p_values"]) == 8
    assert len(rep["holm_adjusted_secondary_p_values"]) == 18  # 4 pillars * 4 + 2 naive r64 controls on P1
    for pid, p_rep in rep["pillars"].items():
        assert p_rep["rows_orig_first"][0]["row"] == 1
        assert p_rep["rows_orig_first"][0]["arm"] == "Orig"
        assert p_rep["rows_orig_first"][0]["gsm8k_natural_eos_before_next_question_rate"] == 0.94
        assert "C3_Kchat_minus_T_core6" in p_rep["contrasts"]
        assert "C4_r64_gamma05_minus_r8_core6" in p_rep["contrasts"]
