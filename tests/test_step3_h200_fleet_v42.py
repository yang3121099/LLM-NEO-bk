"""Unit tests for Step-3 `8xH200` `Fleet-v4.2` Multi-Scale & Cross-Family Distillation Module (`v1.5`)."""

from __future__ import annotations

import concurrent.futures
from dataclasses import replace
import gzip
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import pytest

from neo_modern.data_pipeline import DEFAULT_SEED_SOURCES, _canonical_hash, _extract_prompt_from_hf_row
from neo_modern.eval_harness import compute_model_dir_weights_sha256
from neo_modern.orchestrator import compute_spec_hash, detect_hardware_profile, run_single_experiment
from neo_modern.step2_supervision_matrix import extract_ground_truth_response_from_hf_row
from neo_modern.step3_scale_crossfamily_fleet import (
    CORE6_BENCHMARKS,
    EXPECTED_ALIAS_EOS_SETS,
    EXPECTED_STEP3_VERSION,
    MANDATORY_STEP3_CORPORA_FILES,
    REPO_ROOT,
    SECRET_ENV_KEYS,
    STEP3_CORPORA_HF_DIR,
    STEP3_GAMMA05_LR,
    STEP3_PILLARS,
    STEP3_PINNED_STEP2_ASSET_MAP,
    STEP3_RESULTS_HF_DIR,
    STEP3_RUNS_HF_DIR,
    LogicalGpuSlot,
    PrivateHfCredentialBroker,
    _establish_step3_barrier_cohort,
    _is_valid_cached_audit_eval,
    _is_valid_cached_p0_eval,
    _purge_stale_p0_eval_state,
    analyze_step3_paired_contrasts,
    assert_mapping_and_cmd_free_of_observed_secrets,
    assert_not_dev_shm_path,
    build_sanitized_worker_env,
    build_step3_orig_p0_spec,
    build_step3_specs,
    compute_heldout1600_normalized_gold_map_sha256,
    load_p0_paired_archive_records,
    parse_outer_cuda_visible_devices,
    phase_analyze_step3,
    phase_prepare_step3_assets,
    phase_run_step3_fleet,
    plan_step3_slot_assignments,
    resolve_fleet_v42_gpu_slots,
    validate_step3_attempt_id,
    verify_pillar_single_gpu_parity,
    verify_staged_local_model_eos_contracts,
    verify_step2_pinned_assets_against_heldout_manifest,
    verify_step3_corpora_against_manifest,
    verify_step3_preregistration_binding,
)


def test_step3_13file_preregistration_sha256_lock_and_heldout_manifest_auth(tmp_path: Path) -> None:
    verified = verify_step3_preregistration_binding()
    assert len(verified) == 13
    assert EXPECTED_STEP3_VERSION == "step3_8xh200_fleet_v42_v1.5_locked"
    assert "neo_modern/step3_scale_crossfamily_fleet.py" in verified
    assert "neo_modern/eval_harness.py" in verified

    camp_src = (REPO_ROOT / "neo_modern" / "tools" / "run_post_review_campaign.py").read_text(encoding="utf-8")
    expected_remote_paths = {
        "llm_neo_stage2_2027/step2_corpora/qwen3_step2_source_r.jsonl",
        "llm_neo_stage2_2027/step2_corpora/olmo2_step2_source_r.jsonl",
        "llm_neo_stage2_2027/step2_corpora/olmo2_step2_teacher_t.jsonl",
        "llm_neo_stage2_2027/data_cache/qwen3_probe.jsonl",
        "llm_neo_stage2_2027/data_cache/olmo2_probe.jsonl",
        "llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_questions.jsonl",
        "llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_answers.jsonl",
        "llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_manifest.json",
    }
    assert set(STEP3_PINNED_STEP2_ASSET_MAP.keys()) == expected_remote_paths
    for rel_p in STEP3_PINNED_STEP2_ASSET_MAP:
        bn = rel_p.rsplit("/", 1)[-1]
        subdir = rel_p.split("/", 1)[1].rsplit("/", 1)[0]
        assert bn in camp_src
        assert subdir in camp_src

    # `verify_step2_pinned_assets_against_heldout_manifest` checks `manifest_body_sha256` AND all 5 reused corpus/probe SHAs (`Astra R4-P1-3`)
    cdir = tmp_path / "cdir"
    cdir.mkdir()
    hq = cdir / "math_heldout_1600_questions.jsonl"
    ha = cdir / "math_heldout_1600_answers.jsonl"
    hq.write_text('{"id": "1"}\n', encoding="utf-8")
    ha.write_text('{"id": "1", "answer": "2"}\n', encoding="utf-8")
    reused_local = {
        "qwen3_step2_source_r.jsonl": cdir / "base_common_r.jsonl",
        "olmo2_step2_source_r.jsonl": cdir / "olmo2_step2_source_r.jsonl",
        "olmo2_step2_teacher_t.jsonl": cdir / "olmo2_step2_teacher_t.jsonl",
        "qwen3_probe.jsonl": cdir / "qwen3_probe.jsonl",
        "olmo2_probe.jsonl": cdir / "olmo2_probe.jsonl",
    }
    audited_shas = {}
    for cname, fp in reused_local.items():
        fp.write_text(f'{{"asset": "{cname}"}}\n', encoding="utf-8")
        audited_shas[cname] = hashlib.sha256(fp.read_bytes()).hexdigest()
    hman = {
        "questions_sha256": hashlib.sha256(hq.read_bytes()).hexdigest(),
        "answers_sha256": hashlib.sha256(ha.read_bytes()).hexdigest(),
        "audited_corpus_and_probe_sha256": audited_shas,
    }
    hman["manifest_body_sha256"] = _canonical_hash(hman)
    (cdir / "math_heldout_1600_manifest.json").write_text(json.dumps(hman), encoding="utf-8")
    verify_step2_pinned_assets_against_heldout_manifest(cdir)

    # Tampering any reused corpus file or `manifest_body_sha256` MUST fail closed!
    (cdir / "olmo2_probe.jsonl").write_text('{"tampered": 1}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256"):
        verify_step2_pinned_assets_against_heldout_manifest(cdir)


def test_fleet_v42_gpu_slot_resolution_no_slice_escape_and_mig_uuid_support() -> None:
    slots_pool = resolve_fleet_v42_gpu_slots(
        execution_mode="node_pool",
        env={"CUDA_VISIBLE_DEVICES": "2,5,7"},
    )
    assert [s.assigned_cvd_token for s in slots_pool] == ["2", "5", "7"]
    assert all(not s.preserve_outer_cvd_untouched for s in slots_pool)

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

    with pytest.raises(ValueError, match="non-empty outer"):
        resolve_fleet_v42_gpu_slots(
            execution_mode="node_pool",
            env={"CUDA_VISIBLE_DEVICES": ""},
            probed_device_count=8,
        )

    with pytest.raises(ValueError, match="not set in environment"):
        resolve_fleet_v42_gpu_slots(execution_mode="node_pool", env={})

    for bad in ("", "   ", "0,,1", "2,2", "-1,0"):
        with pytest.raises(ValueError):
            parse_outer_cuda_visible_devices(bad)


def test_fleet_v42_zero_trust_multi_secret_short_tokens_and_merged_root_no_shm(tmp_path: Path) -> None:
    shm_root = Path("/dev/shm") if Path("/dev/shm").exists() else Path("/run/shm")
    with pytest.raises(ValueError, match="/dev/shm|/run/shm"):
        assert_not_dev_shm_path("/dev/shm/nonexistent_subdir_123/cache", "HF_HOME")
    if shm_root.exists():
        sym_to_shm = tmp_path / "sneaky_shm_link"
        sym_to_shm.symlink_to(shm_root)
        with pytest.raises(ValueError, match="/dev/shm|/run/shm"):
            assert_not_dev_shm_path(sym_to_shm / "nonexistent_deep" / "hf_cache", "HF_HOME")

    broker_secret = "hf_PrimaryBrokerSecretToken987654321"
    short_env_secret = "shrt6!"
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
        os.environ["NEO_MERGED_ROOT"] = w_env["NEO_MERGED_ROOT"]
        prof = detect_hardware_profile()
        assert prof.merged_temp_root == w_env["NEO_MERGED_ROOT"]
        assert_not_dev_shm_path(prof.merged_temp_root, "profile.merged_temp_root")

        for k in SECRET_ENV_KEYS:
            assert k not in w_env
        assert "CUSTOM_AUTH_TOKEN" not in w_env
        broker.assert_env_and_cmd_free_of_secret(w_env, ["python3", "-m", "neo_modern.train_kd"])

        for reserved_k in ("CUDA_VISIBLE_DEVICES", "LOCAL_RANK", "WORLD_SIZE", "HF_HOME", "NEO_MERGED_ROOT"):
            with pytest.raises(ValueError, match="reserved"):
                build_sanitized_worker_env(
                    work_dir=tmp_path / "work",
                    slot=slot,
                    extra_env={reserved_k: "/dev/shm/bad"},
                    broker=broker,
                )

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


def test_per_rank_three_phase_cohort_ack_blocks_forward_and_reverse_restart_races(tmp_path: Path) -> None:
    for bad_att in (".", "..", "../escape", "a/b", "run.v1", "-bad"):
        with pytest.raises(ValueError, match="attempt_id"):
            validate_step3_attempt_id(bad_att, require_explicit=True)
    assert validate_step3_attempt_id("step3_h200_run01", require_explicit=True) == "step3_h200_run01"

    tok_file = tmp_path / ".hf_token_stage2"
    tok_file.write_text("hf_TestTokenForPerRankGuards12345\n", encoding="utf-8")
    broker = PrivateHfCredentialBroker.from_token_file(tok_file)
    rank1_slots = resolve_fleet_v42_gpu_slots(
        execution_mode="per_rank",
        env={"CUDA_VISIBLE_DEVICES": "2", "LOCAL_RANK": "1", "WORLD_SIZE": "2"},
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

    # 1. Forward partial-restart race: rank 0 had written `RANK_INIT_0` + `STAGE_READY`, rank 1 enters first -> rejected!
    partial_bar = tmp_path / "w_partial" / "barriers_step3" / "partial_att_01"
    partial_bar.mkdir(parents=True)
    (partial_bar / "RANK_INIT_0.json").write_text('{"attempt_id": "partial_att_01", "rank_nonce": "0123456789abcdef0123"}', encoding="utf-8")
    (partial_bar / "STAGE_READY.json").write_text('{"attempt_id": "partial_att_01"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Refusing to reuse non-empty per_rank"):
        phase_run_step3_fleet(
            work_dir=tmp_path / "w_partial",
            broker=broker,
            slots=rank1_slots,
            attempt_id="partial_att_01",
        )

    # 2. Reverse-order timed-out claim race (`Astra R4-P1-1`): dead rank 1 left `RANK_INIT_1.json` earlier.
    # Rank 0 starting alone MUST NOT succeed — it waits for live `RANK_ACK_1.json` with the new `cohort_nonce` and fails closed!
    rev_bar = tmp_path / "bar_rev_r1_dead"
    rev_bar.mkdir(parents=True)
    (rev_bar / "RANK_INIT_1.json").write_text('{"attempt_id": "att_r1_dead", "rank_nonce": "deadbeef0123456789ab"}', encoding="utf-8")
    with pytest.raises(TimeoutError, match="RANK_ACK_1"):
        _establish_step3_barrier_cohort(
            rev_bar,
            clean_attempt="att_r1_dead",
            slot_index=0,
            total_slots=2,
            is_per_rank=True,
            timeout_sec=0.25,
            poll_interval_sec=0.05,
        )

    # 3. Fresh 2-rank concurrent 3-phase handshake (`INIT -> RENDEZVOUS -> ACK`) succeeds and yields identical `cohort_nonce`!
    fresh_bar = tmp_path / "bar_fresh"
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(
            _establish_step3_barrier_cohort,
            fresh_bar,
            clean_attempt="fresh_att",
            slot_index=0,
            total_slots=2,
            is_per_rank=True,
            timeout_sec=5.0,
            poll_interval_sec=0.02,
        )
        f1 = pool.submit(
            _establish_step3_barrier_cohort,
            fresh_bar,
            clean_attempt="fresh_att",
            slot_index=1,
            total_slots=2,
            is_per_rank=True,
            timeout_sec=5.0,
            poll_interval_sec=0.02,
        )
        n0, n1 = f0.result(), f1.result()
    assert len(n0) == 64 and n0 == n1
    assert (fresh_bar / "RANK_ACK_0.json").is_file()
    assert (fresh_bar / "RANK_ACK_1.json").is_file()

    # 4. Corpus manifest SHA-256 + pinned `expected_manifest_sha256`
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


def test_adapter_file_vs_bundle_dir_weight_shas_and_cache_auth(tmp_path: Path) -> None:
    assert len(DEFAULT_SEED_SOURCES) > 0
    src0 = DEFAULT_SEED_SOURCES[0]
    sample_row = {"instruction": "Solve 2 + 2.", "output": "The answer is 4."}
    assert _extract_prompt_from_hf_row(sample_row, src0) == "Solve 2 + 2."
    assert extract_ground_truth_response_from_hf_row(sample_row, source_name=src0.name) == "The answer is 4."
    assert inspect.signature(run_single_experiment).parameters["profile"].kind == inspect.Parameter.KEYWORD_ONLY

    # Prove `adapter_weights.safetensors` FILE digest != `bundle_dir` DIRECTORY digest when `adapter_config.json` / directory
    # entries exist (`Astra R4-P0`): P0 uses file digest, Audit uses directory digest!
    bundle_d = tmp_path / "sample_lora_bundle"
    bundle_d.mkdir()
    (bundle_d / "adapter_weights.safetensors").write_bytes(b"fake_safetensors_payload_bytes_123")
    (bundle_d / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
    file_w_sha = compute_model_dir_weights_sha256(bundle_d / "adapter_weights.safetensors")
    dir_w_sha = compute_model_dir_weights_sha256(bundle_d)
    assert file_w_sha != dir_w_sha

    ha_rows = [{"id": f"mh_{i}", "answer": str(i)} for i in range(1600)]
    gold_sha = compute_heldout1600_normalized_gold_map_sha256(ha_rows)

    sp0 = build_step3_specs()[0]
    runs_d = tmp_path / "runs_p0"
    res_p0 = tmp_path / "res_p0"
    (runs_d / sp0.run_id).mkdir(parents=True)
    res_p0.mkdir(parents=True)
    for keep_fn in ("TRAIN_DONE.json", "adapter_weights.safetensors"):
        (runs_d / sp0.run_id / keep_fn).write_text("keep", encoding="utf-8")
    for purge_r in ("EVAL_DONE.json", "VERIFIED.json", "partial_metrics.json", "partial_metrics.json.auth.json"):
        (runs_d / sp0.run_id / purge_r).write_text("stale", encoding="utf-8")
    for purge_res in (
        f"{sp0.run_id}_partial_metrics.json",
        f"{sp0.run_id}_partial_metrics.json.auth.json",
        f"partial_metrics_{sp0.run_id}.json",
        f"partial_metrics_{sp0.run_id}.json.auth.json",
        f"metrics_{sp0.run_id}.json",
        f"paired_{sp0.run_id}.jsonl.gz",
        f"p0_eval_gpu_provenance_{sp0.run_id}.json",
    ):
        (res_p0 / purge_res).write_text("stale", encoding="utf-8")
    _purge_stale_p0_eval_state(runs_d, res_p0, sp0.run_id)
    assert (runs_d / sp0.run_id / "TRAIN_DONE.json").is_file()
    assert list(res_p0.iterdir()) == []

    res_aud = tmp_path / "res_aud"
    res_aud.mkdir()
    hw0 = {
        "gpus": [{"index": "0", "name": "H200", "uuid": "GPU-H200-0"}],
        "assigned_physical_gpu": {"index": "0", "name": "H200", "uuid": "GPU-H200-0"},
        "cuda_runtime_device": {"index": 0, "name": "H200", "uuid": "GPU-H200-0"},
    }
    h_vec = [1.0 if i < 800 else 0.0 for i in range(1600)]
    g_recs = [{"id": f"g_{i}", "self_terminated_correct": (1.0 if i < 660 else 0.0)} for i in range(1319)]
    (res_aud / f"audit_metrics_{sp0.run_id}.json").write_text(
        json.dumps(
            {
                "run_id": sp0.run_id,
                "weights_sha256": dir_w_sha,
                "hardware_and_stack": hw0,
                "gates": {
                    "math_heldout_1600": {
                        "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": 800.0 / 1600.0}
                    },
                    "gsm8k_termination_1b": {"self_terminated_accuracy": 660.0 / 1319.0},
                },
            }
        ),
        encoding="utf-8",
    )
    (res_aud / f"audit_heldout1600_paired_{sp0.run_id}.json").write_text(
        json.dumps(
            {
                "run_id": sp0.run_id,
                "questions_sha256": "a" * 64,
                "answers_sha256": "b" * 64,
                "gold_map_sha256": gold_sha,
                "ids": [f"mh_{i}" for i in range(1600)],
                "fair_first_answer_correct": h_vec,
            }
        ),
        encoding="utf-8",
    )
    (res_aud / f"audit_gsm8k_paired_{sp0.run_id}.json").write_text(json.dumps(g_recs), encoding="utf-8")
    assert _is_valid_cached_audit_eval(
        res_aud,
        sp0.run_id,
        expected_q_sha="a" * 64,
        expected_a_sha="b" * 64,
        expected_gold_sha=gold_sha,
        expected_weights_sha256=dir_w_sha,
        expected_eval_gpu_uuid="GPU-H200-0",
    )
    assert not _is_valid_cached_audit_eval(
        res_aud,
        sp0.run_id,
        expected_q_sha="a" * 64,
        expected_a_sha="b" * 64,
        expected_gold_sha=gold_sha,
        expected_weights_sha256=file_w_sha,  # File SHA != Directory SHA!
        expected_eval_gpu_uuid="GPU-H200-0",
    )

    sp0_lim = replace(sp0, eval_limit=10, spec_hash="")
    sp0_lim.spec_hash = compute_spec_hash(sp0_lim)
    paired_gz = res_p0 / f"paired_{sp0_lim.run_id}.jsonl.gz"
    lines = []
    benches_obj = {}
    for bname in CORE6_BENCHMARKS:
        benches_obj[bname] = {"n_items": 10, "accuracy": 0.5}
        for q_i in range(10):
            lines.append(json.dumps({"benchmark": bname, "id": f"{bname}_{q_i}", "correct": (1.0 if q_i < 5 else 0.0)}))
    with gzip.open(paired_gz, "wt", encoding="utf-8") as gzf:
        gzf.write("\n".join(lines) + "\n")
    pr_recs = load_p0_paired_archive_records(paired_gz)
    exact_macro = sum(sum(m.values()) / len(m) for m in pr_recs.values()) / len(CORE6_BENCHMARKS)
    mp = res_p0 / f"metrics_{sp0_lim.run_id}.json"
    mp.write_text(
        json.dumps(
            {
                "run_id": sp0_lim.run_id,
                "macro_avg": exact_macro,
                "paired_file": str(paired_gz),
                "benchmarks": benches_obj,
                "provenance": {"spec_hash": sp0_lim.spec_hash, "source_weights_sha256": file_w_sha},
            }
        ),
        encoding="utf-8",
    )
    prov_p = res_p0 / f"p0_eval_gpu_provenance_{sp0_lim.run_id}.json"
    prov_p.write_text(
        json.dumps(
            {
                "run_id": sp0_lim.run_id,
                "spec_hash": sp0_lim.spec_hash,
                "source_weights_sha256": file_w_sha,
                "metrics_sha256": hashlib.sha256(mp.read_bytes()).hexdigest(),
                "paired_sha256": hashlib.sha256(paired_gz.read_bytes()).hexdigest(),
                "eval_hardware_and_stack": hw0,
            }
        ),
        encoding="utf-8",
    )
    assert _is_valid_cached_p0_eval(
        res_p0,
        sp0_lim,
        expected_source_weights_sha256=file_w_sha,
        expected_eval_gpu_uuid="GPU-H200-0",
    )
    assert not _is_valid_cached_p0_eval(
        res_p0,
        sp0_lim,
        expected_source_weights_sha256=dir_w_sha,
        expected_eval_gpu_uuid="GPU-H200-0",
    )


def test_real_8gpu_cross_slot_provenance_pinned_hashes_and_core6_synthesis(tmp_path: Path) -> None:
    specs = build_step3_specs()
    specs_by_id = {s.run_id: s for s in specs}
    plan8 = plan_step3_slot_assignments(specs, 8)
    train_slot_of_run = {rid: slot_idx for slot_idx, q in plan8["train_queues"].items() for rid in q}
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

    audit_by_run = {}
    held_by_run = {}
    gsm_by_run = {}
    p0_by_run = {}
    p0_paired_by_run = {}
    p0_eval_prov_by_run = {}
    pinned_prov_by_run = {}
    h_ids = [f"mh_{i}" for i in range(1600)]

    for pil in STEP3_PILLARS:
        eval_slot = plan8["pillar_eval_slots"][pil.pillar_id]
        hw_eval = _mk_real_hw(eval_slot)
        student_rids = [pil.orig_run_id] + [s.run_id for s in specs if s.batch_group == pil.pillar_id]
        all_rids = student_rids + [pil.teacher_audit_run_id]
        orig_w_hex = hashlib.sha256(f"orig:{pil.student_local_alias}".encode()).hexdigest()
        tea_w_hex = hashlib.sha256(f"tea:{pil.teacher_local_alias}".encode()).hexdigest()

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
            if rid == pil.orig_run_id:
                aud_w = orig_w_hex
                p0_sw = orig_w_hex
                exp_sh = build_step3_orig_p0_spec(pil).spec_hash
            elif rid == pil.teacher_audit_run_id:
                aud_w = tea_w_hex
                p0_sw = ""
                exp_sh = ""
            else:
                aud_w = hashlib.sha256(f"bundle_dir:{rid}".encode()).hexdigest()
                p0_sw = hashlib.sha256(f"adapter_file:{rid}".encode()).hexdigest()
                exp_sh = specs_by_id[rid].spec_hash

            audit_by_run[rid] = {
                "run_id": rid,
                "weights_sha256": aud_w,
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
                "run_id": rid,
                "ids": h_ids,
                "fair_first_answer_correct": h_vec,
                "questions_sha256": "a" * 64,
                "answers_sha256": "b" * 64,
                "gold_map_sha256": "c" * 64,
            }
            gsm_by_run[rid] = gsm_recs

            if rid == pil.teacher_audit_run_id:
                pinned_prov_by_run[rid] = {"expected_audit_weights_sha256": aud_w}
            else:
                pinned_prov_by_run[rid] = {
                    "expected_spec_hash": exp_sh,
                    "expected_p0_source_weights_sha256": p0_sw,
                    "expected_audit_weights_sha256": aud_w,
                }
                p_file = tmp_path / f"paired_{rid}.jsonl"
                lines = []
                for b_i, bname in enumerate(CORE6_BENCHMARKS):
                    for q_i in range(20):
                        c_val = 1.0 if q_i < (10 + idx + (b_i % 2)) else 0.0
                        lines.append(json.dumps({"benchmark": bname, "id": f"{bname}_{q_i}", "correct": c_val}))
                p_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
                p0_paired_by_run[rid] = load_p0_paired_archive_records(p_file)
                macro = sum(sum(m.values()) / len(m) for m in p0_paired_by_run[rid].values()) / len(CORE6_BENCHMARKS)
                if rid == pil.orig_run_id:
                    train_prov = {
                        "spec_hash": exp_sh,
                        "source_weights_sha256": p0_sw,
                        "eval_only_model_source": pil.student_repo_id,
                    }
                else:
                    tr_slot = train_slot_of_run[rid]
                    train_prov = {
                        "spec_hash": exp_sh,
                        "source_weights_sha256": p0_sw,
                        "assigned_physical_gpu": {"uuid": f"GPU-H200-NODE-CARD-{tr_slot}"},
                    }
                p0_by_run[rid] = {
                    "run_id": rid,
                    "macro_avg": macro,
                    "provenance": train_prov,
                }
                p0_eval_prov_by_run[rid] = {
                    "run_id": rid,
                    "spec_hash": exp_sh,
                    "source_weights_sha256": p0_sw,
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
        pinned_provenance_by_run=pinned_prov_by_run,
        expected_heldout_q_sha="a" * 64,
        expected_heldout_a_sha="b" * 64,
        expected_heldout_gold_sha="c" * 64,
        n_boot=100,
    )
    assert rep["step3_version"] == EXPECTED_STEP3_VERSION
    assert len(rep["pillars"]) == 4

    # Missing `weights_sha256` OR missing `source_weights_sha256` / `spec_hash` MUST fail closed (`Astra R4-P1-2`)!
    bad_aud = dict(audit_by_run)
    bad_aud[STEP3_PILLARS[0].orig_run_id] = dict(bad_aud[STEP3_PILLARS[0].orig_run_id], weights_sha256="")
    with pytest.raises(RuntimeError, match="weights_sha256"):
        analyze_step3_paired_contrasts(
            specs=specs,
            audit_metrics_by_run=bad_aud,
            heldout_paired_by_run=held_by_run,
            gsm8k_paired_by_run=gsm_by_run,
            p0_metrics_by_run=p0_by_run,
            p0_paired_by_run=p0_paired_by_run,
            p0_eval_provenance_by_run=p0_eval_prov_by_run,
            pinned_provenance_by_run=pinned_prov_by_run,
            n_boot=20,
        )

    bad_p0 = dict(p0_by_run)
    bad_p0[specs[0].run_id] = dict(bad_p0[specs[0].run_id], provenance={"spec_hash": "", "source_weights_sha256": ""})
    with pytest.raises(RuntimeError, match="spec_hash"):
        analyze_step3_paired_contrasts(
            specs=specs,
            audit_metrics_by_run=audit_by_run,
            heldout_paired_by_run=held_by_run,
            gsm8k_paired_by_run=gsm_by_run,
            p0_metrics_by_run=bad_p0,
            p0_paired_by_run=p0_paired_by_run,
            p0_eval_provenance_by_run=p0_eval_prov_by_run,
            pinned_provenance_by_run=pinned_prov_by_run,
            n_boot=20,
        )


def test_phase_analyze_step3_e2e_real_trainer_schema_and_missing_digest_rejection(tmp_path: Path) -> None:
    """
    End-to-end integration test for `phase_analyze_step3` using a mocked `PrivateHfCredentialBroker` and the
    EXACT `train_kd.py:3107-3121` `TRAIN_DONE.json` schema (`provenance.spec_hash` ONLY, no top-level `spec_hash`!)
    plus `None == None` missing `dataset_sha256` rejection (`Astra R5-P0` & `Astra R5-P1`).
    """
    local_models_mock = Path("/var/tmp/neo_step3_h200/local_models")
    specs_trained = build_step3_specs(local_models_root=local_models_mock)
    remote_store = tmp_path / "remote_hf_repo"
    remote_store.mkdir(parents=True)

    def _put_remote(rel_path: str, content: str) -> bytes:
        fp = remote_store / rel_path
        fp.parent.mkdir(parents=True, exist_ok=True)
        raw = content.encode("utf-8")
        fp.write_bytes(raw)
        return raw

    hq_lines = "\n".join(json.dumps({"id": f"mh_{i}", "question": f"Q{i}?"}) for i in range(1600)) + "\n"
    ha_lines = "\n".join(json.dumps({"id": f"mh_{i}", "answer": str(i)}) for i in range(1600)) + "\n"
    hq_b = _put_remote(f"{STEP3_CORPORA_HF_DIR}/math_heldout_1600_questions.jsonl", hq_lines)
    ha_b = _put_remote(f"{STEP3_CORPORA_HF_DIR}/math_heldout_1600_answers.jsonl", ha_lines)
    hq_sha = hashlib.sha256(hq_b).hexdigest()
    ha_sha = hashlib.sha256(ha_b).hexdigest()
    gold_sha = compute_heldout1600_normalized_gold_map_sha256([json.loads(l) for l in ha_lines.splitlines() if l.strip()])

    corpora_shas = {}
    for fn in MANDATORY_STEP3_CORPORA_FILES:
        if fn == "math_heldout_1600_questions.jsonl":
            corpora_shas[fn] = hq_sha
        elif fn == "math_heldout_1600_answers.jsonl":
            corpora_shas[fn] = ha_sha
        else:
            corpora_shas[fn] = hashlib.sha256(f"corpus:{fn}".encode()).hexdigest()

    _put_remote(
        f"{STEP3_CORPORA_HF_DIR}/step3_corpora_manifest.json",
        json.dumps({"step3_version": EXPECTED_STEP3_VERSION, "corpora_sha256": corpora_shas}),
    )

    alias_w = {
        alias: hashlib.sha256(f"alias_weights:{alias}".encode()).hexdigest()
        for alias in EXPECTED_ALIAS_EOS_SETS
    }
    orig_sh = {
        pil.orig_run_id: build_step3_orig_p0_spec(pil, local_models_root=local_models_mock).spec_hash
        for pil in STEP3_PILLARS
    }
    _put_remote(
        f"{STEP3_RESULTS_HF_DIR}/step3_pinned_model_digests.json",
        json.dumps({"step3_version": EXPECTED_STEP3_VERSION, "alias_weights_sha256": alias_w, "orig_p0_spec_hash": orig_sh}),
    )

    for sp in specs_trained:
        fw = hashlib.sha256(f"adapter_file:{sp.run_id}".encode()).hexdigest()
        dw = hashlib.sha256(f"bundle_dir:{sp.run_id}".encode()).hexdigest()
        ds_sha = corpora_shas[f"{sp.dataset_tag}.jsonl"]
        pr_sha = corpora_shas[f"{sp.probe_tag}.jsonl"]
        # Exact `train_kd.py:3107-3121` schema: `spec_hash` ONLY inside `provenance`, NOT top-level (`Astra R5-P0`)!
        td_payload = {
            "run_id": sp.run_id,
            "status": "train_completed",
            "target_steps": 625,
            "completed_steps": 625,
            "steps": 625,
            "effective_supervised_tokens": 5200000,
            "weights_sha256": fw,
            "training_hash": hashlib.sha256(f"th:{sp.run_id}".encode()).hexdigest()[:16],
            "dataset_sha256": ds_sha,
            "probe_sha256": pr_sha,
            "probe_trace_sha256": hashlib.sha256(f"pt:{sp.run_id}".encode()).hexdigest(),
            "integrity": {},
            "provenance": {"spec_hash": sp.spec_hash},
        }
        assert "spec_hash" not in td_payload
        _put_remote(f"{STEP3_RUNS_HF_DIR}/{sp.run_id}/TRAIN_DONE.json", json.dumps(td_payload))
        _put_remote(
            f"{STEP3_RUNS_HF_DIR}/{sp.run_id}/step3_bundle_digests.json",
            json.dumps(
                {
                    "run_id": sp.run_id,
                    "spec_hash": sp.spec_hash,
                    "dataset_sha256": ds_sha,
                    "probe_sha256": pr_sha,
                    "adapter_file_weights_sha256": fw,
                    "bundle_dir_weights_sha256": dw,
                }
            ),
        )

    specs_by_id = {sp.run_id: sp for sp in specs_trained}
    h_ids = [f"mh_{i}" for i in range(1600)]
    for pil in STEP3_PILLARS:
        u = f"GPU-H200-EVAL-{pil.pillar_index}"
        hw = {
            "gpus": [{"index": str(pil.pillar_index), "name": "H200", "uuid": u}],
            "assigned_physical_gpu": {"index": str(pil.pillar_index), "name": "H200", "uuid": u},
            "cuda_runtime_device": {"index": 0, "name": "H200", "uuid": u},
        }
        stu_rids = [pil.orig_run_id] + [s.run_id for s in specs_trained if s.batch_group == pil.pillar_id]
        for idx, rid in enumerate(stu_rids + [pil.teacher_audit_run_id]):
            h_vec = [1.0 if i < (800 + idx * 10) else 0.0 for i in range(1600)]
            g_recs = [{"id": f"g_{i}", "first_answer_correct": 0.5, "self_terminated_correct": (1.0 if i < (650 + idx * 10) else 0.0)} for i in range(1319)]
            if rid == pil.orig_run_id:
                aud_w = alias_w[pil.student_local_alias]
                p0_sw = aud_w
                sh = orig_sh[rid]
            elif rid == pil.teacher_audit_run_id:
                aud_w = alias_w[pil.teacher_local_alias]
                p0_sw = ""
                sh = ""
            else:
                aud_w = hashlib.sha256(f"bundle_dir:{rid}".encode()).hexdigest()
                p0_sw = hashlib.sha256(f"adapter_file:{rid}".encode()).hexdigest()
                sh = specs_by_id[rid].spec_hash
            _put_remote(
                f"{STEP3_RESULTS_HF_DIR}/audit_metrics_{rid}.json",
                json.dumps(
                    {
                        "run_id": rid,
                        "weights_sha256": aud_w,
                        "hardware_and_stack": hw,
                        "gates": {
                            "gsm8k_termination_1b": {
                                "first_answer_accuracy": 0.5,
                                "self_terminated_accuracy": sum(r["self_terminated_correct"] for r in g_recs) / 1319.0,
                                "natural_eos_before_next_question_rate": 0.92,
                            },
                            "math_heldout_1600": {
                                "contract_fair_concise_boxed_eos_only": {"first_answer_accuracy": sum(h_vec) / 1600.0}
                            },
                        },
                    }
                ),
            )
            _put_remote(
                f"{STEP3_RESULTS_HF_DIR}/audit_heldout1600_paired_{rid}.json",
                json.dumps(
                    {
                        "run_id": rid,
                        "ids": h_ids,
                        "fair_first_answer_correct": h_vec,
                        "questions_sha256": hq_sha,
                        "answers_sha256": ha_sha,
                        "gold_map_sha256": gold_sha,
                    }
                ),
            )
            _put_remote(f"{STEP3_RESULTS_HF_DIR}/audit_gsm8k_paired_{rid}.json", json.dumps(g_recs))
            if rid in stu_rids:
                pr_lines = []
                for bname in CORE6_BENCHMARKS:
                    for q_i in range(10):
                        pr_lines.append(json.dumps({"benchmark": bname, "id": f"{bname}_{q_i}", "correct": (1.0 if q_i < 5 else 0.0)}))
                pr_b = _put_remote(f"{STEP3_RESULTS_HF_DIR}/p0/paired_{rid}.jsonl", "\n".join(pr_lines) + "\n")
                m_b = _put_remote(
                    f"{STEP3_RESULTS_HF_DIR}/p0/metrics_{rid}.json",
                    json.dumps({"run_id": rid, "macro_avg": 0.5, "provenance": {"spec_hash": sh, "source_weights_sha256": p0_sw}}),
                )
                _put_remote(
                    f"{STEP3_RESULTS_HF_DIR}/p0/p0_eval_gpu_provenance_{rid}.json",
                    json.dumps(
                        {
                            "run_id": rid,
                            "spec_hash": sh,
                            "source_weights_sha256": p0_sw,
                            "metrics_sha256": hashlib.sha256(m_b).hexdigest(),
                            "paired_sha256": hashlib.sha256(pr_b).hexdigest(),
                            "eval_hardware_and_stack": hw,
                        }
                    ),
                )

    class _MockBroker:
        def __init__(self, root: Path) -> None:
            self.root = root
            self.commits = []

        def verify_private_repo_and_get_revision(self) -> str:
            return "a" * 40

        def list_repo_files(self, *, revision: str):
            return {p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()}

        def download_private_file(self, *, filename: str, revision: str, cache_dir: Path) -> Path:
            src = self.root / filename
            dst = cache_dir / filename.replace("/", "__")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
            return dst

        def commit_files_atomic(self, *, operations, commit_message: str) -> str:
            self.commits.append((list(operations), commit_message))
            return "https://huggingface.co/mock/commit/1"

    broker_ok = _MockBroker(remote_store)
    rep_e2e = phase_analyze_step3(work_dir=tmp_path / "ana_ok", broker=broker_ok)  # type: ignore[arg-type]
    assert rep_e2e["step3_version"] == EXPECTED_STEP3_VERSION
    assert len(broker_ok.commits) == 1

    # Removing `dataset_sha256` from BOTH `step3_corpora_manifest.json` and `TRAIN_DONE.json` MUST NOT pass via `None == None` (`Astra R5-P1`)!
    bad_corps = dict(corpora_shas)
    bad_corps.pop(f"{specs_trained[0].dataset_tag}.jsonl")
    _put_remote(
        f"{STEP3_CORPORA_HF_DIR}/step3_corpora_manifest.json",
        json.dumps({"step3_version": EXPECTED_STEP3_VERSION, "corpora_sha256": bad_corps}),
    )
    td0_p = remote_store / f"{STEP3_RUNS_HF_DIR}/{specs_trained[0].run_id}/TRAIN_DONE.json"
    td0_doc = json.loads(td0_p.read_text(encoding="utf-8"))
    td0_doc.pop("dataset_sha256", None)
    td0_p.write_text(json.dumps(td0_doc), encoding="utf-8")
    with pytest.raises(RuntimeError, match="step3_corpora_manifest|dataset_sha256"):
        phase_analyze_step3(work_dir=tmp_path / "ana_bad", broker=_MockBroker(remote_store))  # type: ignore[arg-type]
