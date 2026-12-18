"""Unit tests for Step-3 `8xH200` `Fleet-v4.2` Multi-Scale & Cross-Family Distillation Module (`v1.2`)."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import pytest

from neo_modern.data_pipeline import DEFAULT_SEED_SOURCES, _extract_prompt_from_hf_row
from neo_modern.orchestrator import detect_hardware_profile, run_single_experiment
from neo_modern.step2_supervision_matrix import extract_ground_truth_response_from_hf_row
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
    _is_valid_cached_audit_eval,
    _is_valid_cached_p0_eval,
    analyze_step3_paired_contrasts,
    assert_mapping_and_cmd_free_of_observed_secrets,
    assert_not_dev_shm_path,
    build_sanitized_worker_env,
    build_step3_specs,
    compute_heldout1600_normalized_gold_map_sha256,
    load_p0_paired_archive_records,
    parse_outer_cuda_visible_devices,
    phase_prepare_step3_assets,
    phase_run_step3_fleet,
    plan_step3_slot_assignments,
    resolve_fleet_v42_gpu_slots,
    validate_step3_attempt_id,
    verify_pillar_single_gpu_parity,
    verify_staged_local_model_eos_contracts,
    verify_step3_corpora_against_manifest,
    verify_step3_preregistration_binding,
)


def test_step3_13file_preregistration_sha256_lock() -> None:
    verified = verify_step3_preregistration_binding()
    assert len(verified) == 13
    assert EXPECTED_STEP3_VERSION == "step3_8xh200_fleet_v42_v1.2_locked"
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


def test_fleet_v42_zero_trust_multi_secret_short_tokens_and_merged_root_no_shm(tmp_path: Path) -> None:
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
    short_env_secret = "shrt6!"  # < 8 chars (`Astra R2-P1-2` test!)
    tok_file = tmp_path / ".hf_token_stage2"
    tok_file.write_text(broker_secret + "\n", encoding="utf-8")

    saved_env = {k: os.environ.get(k) for k in ("HF_TOKEN", "HF_TOKEN_PATH", "GH_TOKEN", "NEO_MERGED_ROOT")}
    try:
        os.environ["HF_TOKEN"] = broker_secret
        os.environ["HF_TOKEN_PATH"] = str(tok_file)
        os.environ["GH_TOKEN"] = short_env_secret
        broker = PrivateHfCredentialBroker.from_token_file(tok_file)
        assert "HF_TOKEN" not in os.environ
        assert "HF_TOKEN_PATH" not in os.environ
        assert "GH_TOKEN" not in os.environ
        assert broker_secret not in repr(broker)
        assert short_env_secret not in repr(broker)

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
                "CUSTOM_AUTH_TOKEN": "tok7!",
                "PATH": "/usr/bin",
            },
            offline=True,
            vllm_v1_multiprocessing="1",
            broker=broker,
        )
        assert w_env["CUDA_VISIBLE_DEVICES"] == "2"
        assert "NEO_MERGED_ROOT" in w_env
        assert not w_env["NEO_MERGED_ROOT"].startswith(("/dev/shm", "/run/shm"))
        # Verify detect_hardware_profile honors NEO_MERGED_ROOT rather than /dev/shm/neo_merged
        os.environ["NEO_MERGED_ROOT"] = w_env["NEO_MERGED_ROOT"]
        prof = detect_hardware_profile()
        assert prof.merged_temp_root == w_env["NEO_MERGED_ROOT"]
        assert_not_dev_shm_path(prof.merged_temp_root, "profile.merged_temp_root")

        for k in SECRET_ENV_KEYS:
            assert k not in w_env
        assert "CUSTOM_AUTH_TOKEN" not in w_env
        broker.assert_env_and_cmd_free_of_secret(w_env, ["python3", "-m", "neo_modern.train_kd"])

        # `extra_env` attempting to override `CUDA_VISIBLE_DEVICES`, `LOCAL_RANK`, or `NEO_MERGED_ROOT` MUST fail closed
        for reserved_k in ("CUDA_VISIBLE_DEVICES", "LOCAL_RANK", "WORLD_SIZE", "HF_HOME", "NEO_MERGED_ROOT"):
            with pytest.raises(ValueError, match="reserved"):
                build_sanitized_worker_env(
                    work_dir=tmp_path / "work",
                    slot=slot,
                    extra_env={reserved_k: "/dev/shm/bad"},
                    broker=broker,
                )

        # Short (<8 char) non-broker secret observed in parent env MUST also be caught (`Astra R2-P1-2`)
        with pytest.raises(RuntimeError, match="Security violation"):
            broker.assert_env_and_cmd_free_of_secret({"SNEAKY": f"bearer_{short_env_secret}"}, ["python3"])
        with pytest.raises(RuntimeError, match="Security violation"):
            assert_mapping_and_cmd_free_of_observed_secrets(w_env, ["zstd", "-d", "-c", "tok7!"])
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_step3_all_7_lexical_aliases_preserved_and_eos_verified(tmp_path: Path) -> None:
    assert math.isclose(STEP3_GAMMA05_LR, 2e-5 / math.sqrt(8.0), rel_tol=1e-9)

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
    p1_specs = [s for s in specs if s.batch_group == "P1_QWEN3_8B_FROM_32B"]
    assert all(s.teacher_model.endswith("Qwen__Qwen3-32B-Instruct") for s in p1_specs)
    teacher_audit_ids = [p.teacher_audit_run_id for p in STEP3_PILLARS]
    assert len(set(teacher_audit_ids)) == 4


def test_per_rank_guards_dot_attempt_ids_reused_barriers_and_manifest_digest(tmp_path: Path) -> None:
    # Dot-segment / traversal attempt_ids MUST fail closed (`Astra R2-P0-5`)
    for bad_att in (".", "..", "../escape", "a/b", "run.v1", "-bad"):
        with pytest.raises(ValueError, match="attempt_id"):
            validate_step3_attempt_id(bad_att, require_explicit=True)
    assert validate_step3_attempt_id("step3_h200_run01", require_explicit=True) == "step3_h200_run01"

    tok_file = tmp_path / ".hf_token_stage2"
    tok_file.write_text("hf_TestTokenForPerRankGuards12345\n", encoding="utf-8")
    broker = PrivateHfCredentialBroker.from_token_file(tok_file)
    rank0_slots = resolve_fleet_v42_gpu_slots(
        execution_mode="per_rank",
        env={"CUDA_VISIBLE_DEVICES": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "4"},
    )
    rank1_slots = resolve_fleet_v42_gpu_slots(
        execution_mode="per_rank",
        env={"CUDA_VISIBLE_DEVICES": "2", "LOCAL_RANK": "1", "WORLD_SIZE": "4"},
    )
    with pytest.raises(ValueError, match="node_pool"):
        phase_prepare_step3_assets(
            work_dir=tmp_path / "w",
            broker=broker,
            slots=rank1_slots,
            execution_mode="per_rank",
        )
    with pytest.raises(ValueError, match="attempt_id"):
        phase_run_step3_fleet(
            work_dir=tmp_path / "w",
            broker=broker,
            slots=rank1_slots,
            attempt_id="",
        )

    # Reusing a non-empty `per_rank` attempt_id directory MUST fail closed on BOTH rank 0 and rank 1 (`Astra R2-P1-1` & `Opus P2-b`)
    stale_bar = tmp_path / "w_reuse" / "barriers_step3" / "reused_att_01"
    stale_bar.mkdir(parents=True)
    (stale_bar / "HF_TRAIN_COMMITTED.json").write_text('{"attempt_id": "reused_att_01"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Refusing to reuse non-empty per_rank"):
        phase_run_step3_fleet(
            work_dir=tmp_path / "w_reuse",
            broker=broker,
            slots=rank0_slots,
            attempt_id="reused_att_01",
        )
    with pytest.raises(RuntimeError, match="Refusing to reuse non-empty per_rank"):
        phase_run_step3_fleet(
            work_dir=tmp_path / "w_reuse",
            broker=broker,
            slots=rank1_slots,
            attempt_id="reused_att_01",
        )

    # Corpus manifest SHA-256 + pinned `expected_manifest_sha256` (`Astra P1-6` & `Opus P2-c`)
    corp_dir = tmp_path / "corp"
    corp_dir.mkdir()
    digests = {}
    for fn in MANDATORY_STEP3_CORPORA_FILES:
        fp = corp_dir / fn
        fp.write_text(f'{{"file": "{fn}"}}\n', encoding="utf-8")
        digests[fn] = hashlib.sha256(fp.read_bytes()).hexdigest()
    man_p = corp_dir / "step3_corpora_manifest.json"
    man_p.write_text(
        json.dumps({"step3_version": EXPECTED_STEP3_VERSION, "corpora_sha256": digests}),
        encoding="utf-8",
    )
    man_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()
    assert len(verify_step3_corpora_against_manifest(corp_dir, expected_manifest_sha256=man_sha)) == len(
        MANDATORY_STEP3_CORPORA_FILES
    )
    with pytest.raises(RuntimeError, match="manifest.json SHA-256 mismatch"):
        verify_step3_corpora_against_manifest(corp_dir, expected_manifest_sha256="f" * 64)
    (corp_dir / "qwen3_probe.jsonl").write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="tamper/drift"):
        verify_step3_corpora_against_manifest(corp_dir)


def test_seed_source_api_heldout1600_gold_sha_and_cached_eval_validators(tmp_path: Path) -> None:
    # 1. `SeedDatasetSource.hf_id` & `_extract_prompt_from_hf_row(row, src)` (`Astra R2-P0-1`)
    assert len(DEFAULT_SEED_SOURCES) > 0
    src0 = DEFAULT_SEED_SOURCES[0]
    assert isinstance(src0.hf_id, str) and "/" in src0.hf_id
    sample_row = {"instruction": "Solve 2 + 2.", "output": "The answer is 4."}
    assert _extract_prompt_from_hf_row(sample_row, src0) == "Solve 2 + 2."
    assert extract_ground_truth_response_from_hf_row(sample_row, source_name=src0.name) == "The answer is 4."

    # 2. `run_single_experiment` requires keyword-only `profile` (`Astra R2-P0-2`)
    sig = inspect.signature(run_single_experiment)
    assert "profile" in sig.parameters
    assert sig.parameters["profile"].kind == inspect.Parameter.KEYWORD_ONLY

    # 3. `compute_heldout1600_normalized_gold_map_sha256` on 1,600 answer rows (`Astra R2-P0-3`)
    ha_rows = [{"id": f"mh_{i}", "answer": str(i)} for i in range(1600)]
    gold_sha = compute_heldout1600_normalized_gold_map_sha256(ha_rows)
    assert len(gold_sha) == 64

    # 4. Cached eval validators reject incomplete / missing-provenance artifacts (`Astra R2-P1-3`)
    sp0 = build_step3_specs()[0]
    res_p0 = tmp_path / "res_p0"
    res_p0.mkdir()
    (res_p0 / f"metrics_{sp0.run_id}.json").write_text(json.dumps({"run_id": sp0.run_id, "macro_avg": 0.5}), encoding="utf-8")
    assert _is_valid_cached_p0_eval(res_p0, sp0) is False  # Missing paired archive & eval GPU provenance sidecar

    res_aud = tmp_path / "res_aud"
    res_aud.mkdir()
    (res_aud / f"audit_metrics_{sp0.run_id}.json").write_text(json.dumps({"run_id": sp0.run_id}), encoding="utf-8")
    assert (
        _is_valid_cached_audit_eval(
            res_aud,
            sp0.run_id,
            expected_q_sha="a" * 64,
            expected_a_sha="b" * 64,
            expected_gold_sha=gold_sha,
        )
        is False
    )


def test_real_8gpu_cross_slot_train_vs_eval_provenance_and_core6_paired_synthesis(tmp_path: Path) -> None:
    specs = build_step3_specs()
    plan8 = plan_step3_slot_assignments(specs, 8)
    train_slot_of_run = {
        rid: slot_idx for slot_idx, q in plan8["train_queues"].items() for rid in q
    }
    all_8_smi_gpus = [
        {"index": str(i), "name": "NVIDIA H200", "uuid": f"GPU-H200-NODE-CARD-{i}", "memory": "143771 MiB"}
        for i in range(8)
    ]

    def _mk_real_hw(slot_idx: int) -> dict:
        u = f"GPU-H200-NODE-CARD-{slot_idx}"
        return {
            "gpus": all_8_smi_gpus,
            "assigned_physical_gpu": {"index": str(slot_idx), "name": "NVIDIA H200", "uuid": u},
            "cuda_runtime_device": {"index": 0, "name": "NVIDIA H200", "uuid": u},
        }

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
    p0_eval_prov_by_run = {}
    h_ids = [f"mh_{i}" for i in range(1600)]

    for pil in STEP3_PILLARS:
        eval_slot = plan8["pillar_eval_slots"][pil.pillar_id]
        hw_eval = _mk_real_hw(eval_slot)
        student_rids = [pil.orig_run_id] + [s.run_id for s in specs if s.batch_group == pil.pillar_id]
        all_rids = student_rids + [pil.teacher_audit_run_id]

        for idx, rid in enumerate(all_rids):
            k_cut = 700 + idx * 30
            h_vec = [1.0 if i < k_cut else 0.0 for i in range(1600)]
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
                "hardware_and_stack": hw_eval,
                "gates": {
                    "gsm8k_termination_1b": {
                        "first_answer_accuracy": fa_acc,
                        "self_terminated_accuracy": st_acc,
                        "natural_eos_before_next_question_rate": 0.94,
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
                # Real `metrics_<rid>.json["provenance"]`: Orig has NO GPU UUID, and trained runs carry their
                # TRAINING slot GPU UUID (`GPU-H200-NODE-CARD-4..7`), DIFFERENT from `eval_slot` (`Astra R2-P0-4`)!
                if rid == pil.orig_run_id:
                    train_prov = {"eval_only_model_source": pil.student_repo_id}
                else:
                    tr_slot = train_slot_of_run[rid]
                    train_prov = {"assigned_physical_gpu": {"uuid": f"GPU-H200-NODE-CARD-{tr_slot}"}}
                p0_by_run[rid] = {
                    "run_id": rid,
                    "macro_avg": macro,
                    "provenance": train_prov,
                }
                p0_eval_prov_by_run[rid] = {
                    "run_id": rid,
                    "eval_hardware_and_stack": hw_eval,
                }

    rep = analyze_step3_paired_contrasts(
        specs=specs,
        audit_metrics_by_run=audit_by_run,
        heldout_paired_by_run=held_by_run,
        gsm8k_paired_by_run=gsm_by_run,
        p0_metrics_by_run=p0_by_run,
        p0_paired_by_run=p0_paired_by_run,
        p0_eval_provenance_by_run=p0_eval_prov_by_run,
        expected_heldout_q_sha="a" * 64,
        expected_heldout_a_sha="b" * 64,
        expected_heldout_gold_sha="c" * 64,
        n_boot=100,
    )
    assert rep["step3_version"] == EXPECTED_STEP3_VERSION
    assert len(rep["pillars"]) == 4
    assert len(rep["holm_adjusted_primary_p_values"]) == 8
    assert len(rep["holm_adjusted_secondary_p_values"]) == 18
    for pid, p_rep in rep["pillars"].items():
        assert p_rep["rows_orig_first"][0]["row"] == 1
        assert p_rep["rows_orig_first"][0]["arm"] == "Orig"
        assert p_rep["rows_orig_first"][0]["gsm8k_natural_eos_before_next_question_rate"] == 0.94
        assert "C3_Kchat_minus_T_core6" in p_rep["contrasts"]
        assert "C4_r64_gamma05_minus_r8_core6" in p_rep["contrasts"]

    # Missing `Orig` P0 eval provenance OR wrong P0 eval GPU UUID MUST fail closed (`Astra R2-P0-4` & `Opus P2-a`)!
    missing_orig_prov = dict(p0_eval_prov_by_run)
    missing_orig_prov.pop(STEP3_PILLARS[0].orig_run_id)
    with pytest.raises(RuntimeError, match="missing mandatory P0 evaluation GPU provenance"):
        analyze_step3_paired_contrasts(
            specs=specs,
            audit_metrics_by_run=audit_by_run,
            heldout_paired_by_run=held_by_run,
            gsm8k_paired_by_run=gsm_by_run,
            p0_metrics_by_run=p0_by_run,
            p0_paired_by_run=p0_paired_by_run,
            p0_eval_provenance_by_run=missing_orig_prov,
            n_boot=20,
        )

    wrong_card_prov = dict(p0_eval_prov_by_run)
    wrong_card_prov[STEP3_PILLARS[0].orig_run_id] = {
        "run_id": STEP3_PILLARS[0].orig_run_id,
        "eval_hardware_and_stack": _mk_real_hw(7),
    }
    with pytest.raises(RuntimeError, match="single-card evaluation parity violated"):
        analyze_step3_paired_contrasts(
            specs=specs,
            audit_metrics_by_run=audit_by_run,
            heldout_paired_by_run=held_by_run,
            gsm8k_paired_by_run=gsm_by_run,
            p0_metrics_by_run=p0_by_run,
            p0_paired_by_run=p0_paired_by_run,
            p0_eval_provenance_by_run=wrong_card_prov,
            n_boot=20,
        )
