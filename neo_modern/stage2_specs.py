"""Declarative Stage-2 experiment manifest: exact 102 self-contained training specs + 40 eval-only specs."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .data_pipeline import CodeEvalProtocol
from .orchestrator import ExperimentSpec, _canonical_dedup_key, _lr_tag

STAGE2_PROTOCOL_DIAGNOSTICS: Tuple[CodeEvalProtocol, ...] = (
    "P0_default",
    "P1_no_fence_stop",
    "P2_plain_unopened",
    "P3_chat_template",
)

QWEN35_HYBRID_TARGETS: List[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

_GROUP_ALIASES: Dict[str, str] = {
    "2a": "batch2a",
    "batch2a": "batch2a",
    "pakd": "batch2a",
    "2b": "batch2b",
    "batch2b": "batch2b",
    "amplitude_scaling": "batch2b",
    "2c": "batch2c",
    "batch2c": "batch2c",
    "gkd_decouple": "batch2c",
    "2d": "batch2d",
    "batch2d": "batch2d",
    "scale_arch": "batch2d",
}


def build_stage2_manifest(
    *,
    groups: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (42, 43, 44),
    node_shard: Optional[str] = None,
    teacher_qwen3: str = "Qwen/Qwen3-8B",
    student_qwen3_1p7b: str = "Qwen/Qwen3-1.7B-Base",
    student_qwen3_4b: str = "Qwen/Qwen3-4B-Base",
    teacher_olmo: str = "allenai/OLMo-2-1124-7B-Instruct",
    student_olmo: str = "allenai/OLMo-2-0425-1B",
    teacher_qwen35: str = "Qwen/Qwen3.5-9B",
    student_qwen35: str = "Qwen/Qwen3.5-2B",
    zebralogic_cache_jsonl: Optional[str] = None,
) -> List[ExperimentSpec]:
    """
    Build the exact 102 self-contained Stage-2 training specs (`v2.0 eval_hash`, zero dead-node deps):
      - Batch 2A (`18`): Self-contained anchors (8) + PA-KD ablation (8) + true Self-KD (2)
      - Batch 2B (`30`): Low-LR grid + 623-step fix (10) + Full/Dense WiSE-FT (10) + u1/u0.5 matched (10)
      - Batch 2C (`10`): Unconfounded On-Policy GKD (6) + single-variable controls (4), all `disallow_oom_mb_backoff=True`
      - Batch 2D (`44`): Qwen3-4B (22, incl. 2 H200 Full-KD >=130GiB) + OLMo-2 1B<-7B (15) + Qwen3.5-2B<-9B Gated DeltaNet (7)
    """
    if groups:
        selected_groups = {_GROUP_ALIASES.get(g.lower(), g.lower()) for g in groups}
    else:
        selected_groups = {"batch2a", "batch2b", "batch2c", "batch2d"}

    seed_list = list(seeds) if seeds else [42, 43, 44]
    while len(seed_list) < 3:
        seed_list.append(seed_list[-1] + 1)
    s42, s43, s44 = seed_list[0], seed_list[1], seed_list[2]
    all3 = (s42, s43, s44)

    specs: List[ExperimentSpec] = []
    seen_keys: Dict[Tuple[object, ...], str] = {}
    seen_ids: set[str] = set()

    def _add(spec: ExperimentSpec) -> None:
        key = _canonical_dedup_key(spec)
        if spec.run_id in seen_ids:
            raise ValueError(f"Duplicate Stage-2 run_id generated: {spec.run_id}")
        if key in seen_keys:
            raise ValueError(
                f"Duplicate canonical spec hash collision between {spec.run_id!r} and {seen_keys[key]!r}"
            )
        seen_keys[key] = spec.run_id
        seen_ids.add(spec.run_id)
        specs.append(spec)

    # =========================================================================
    # Batch 2A (18 training tasks)
    # =========================================================================
    if "batch2a" in selected_groups:
        # 2A-Anchors (8): self-contained v2.0 baselines
        for sd in all3:
            _add(
                ExperimentSpec(
                    run_id=f"s2a_qwen3_1p7b_skl_r8_lr{_lr_tag(2e-5)}_s{sd}",
                    tier="tier1",
                    stage="stage2_batch2a",
                    dataset_tag="qwen3_8b_10k",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_1p7b,
                    parameterization="lora",
                    scaling_rule="alpha_2r",
                    lora_rank=8,
                    ref_rank=64,
                    ref_scaling=2.0,
                    learning_rate=2e-5,
                    objective="skl",
                    kd_ratio=0.5,
                    seed=sd,
                    retain_adapter=True,
                    include_zebralogic=(sd == s42),
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    notes="2A anchor: SKL r=8 lr=2e-5",
                )
            )
        for sd in all3:
            _add(
                ExperimentSpec(
                    run_id=f"s2a_qwen3_1p7b_seqkd_r8_lr{_lr_tag(2e-5)}_s{sd}",
                    tier="tier1",
                    stage="stage2_batch2a",
                    dataset_tag="qwen3_8b_10k",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_1p7b,
                    parameterization="lora",
                    scaling_rule="alpha_2r",
                    lora_rank=8,
                    ref_rank=64,
                    ref_scaling=2.0,
                    learning_rate=2e-5,
                    objective="ce",
                    kd_ratio=0.0,
                    seed=sd,
                    include_zebralogic=(sd == s42),
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    notes="2A anchor: SeqKD (CE) r=8 lr=2e-5 with teacher attached for probe val_fkl/CKA",
                )
            )
        _add(
            ExperimentSpec(
                run_id=f"s2a_qwen3_1p7b_skl_r64_lr{_lr_tag(2e-4)}_s{s42}",
                tier="tier1",
                stage="stage2_batch2a",
                dataset_tag="qwen3_8b_10k",
                teacher_model=teacher_qwen3,
                student_model=student_qwen3_1p7b,
                parameterization="lora",
                scaling_rule="alpha_2r",
                lora_rank=64,
                ref_rank=64,
                ref_scaling=2.0,
                learning_rate=2e-4,
                objective="skl",
                kd_ratio=0.5,
                wise_ft_lambdas="0.25,0.5,0.75,1.0",
                seed=s42,
                retain_adapter=True,
                include_zebralogic=True,
                zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                notes="2A anchor: SKL r=64 lr=2e-4 with WiSE-FT sweep + retained adapter for P0..P3",
            )
        )
        _add(
            ExperimentSpec(
                run_id=f"s2a_qwen3_1p7b_seqkd_r64_lr{_lr_tag(2e-4)}_s{s42}",
                tier="tier1",
                stage="stage2_batch2a",
                dataset_tag="qwen3_8b_10k",
                teacher_model=teacher_qwen3,
                student_model=student_qwen3_1p7b,
                parameterization="lora",
                scaling_rule="alpha_2r",
                lora_rank=64,
                ref_rank=64,
                ref_scaling=2.0,
                learning_rate=2e-4,
                objective="ce",
                kd_ratio=0.0,
                seed=s42,
                retain_adapter=True,
                zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                notes="2A anchor: SeqKD r=64 lr=2e-4",
            )
        )

        # 2A-PA-KD (8): 2x3 ablation + 2 extra seeds on r=8 full PA-KD
        for rank, lr in ((8, 2e-5), (64, 2e-4)):
            for align, eos_mode in ((True, "standard"), (False, "ce_only"), (True, "ce_only")):
                is_full_pakd = align and eos_mode == "ce_only"
                _add(
                    ExperimentSpec(
                        run_id=f"s2a_qwen3_1p7b_pakd_align{int(align)}_{eos_mode}_r{rank}_lr{_lr_tag(lr)}_s{s42}",
                        tier="tier2",
                        stage="stage2_batch2a",
                        dataset_tag="qwen3_8b_10k",
                        teacher_model=teacher_qwen3,
                        student_model=student_qwen3_1p7b,
                        parameterization="lora",
                        scaling_rule="alpha_2r",
                        lora_rank=rank,
                        ref_rank=64,
                        ref_scaling=2.0,
                        learning_rate=lr,
                        objective="skl",
                        kd_ratio=0.5,
                        eos_kd_mode=eos_mode,  # type: ignore[arg-type]
                        teacher_chat_prefix_align=align,
                        seed=s42,
                        retain_adapter=is_full_pakd,
                        include_zebralogic=(rank == 8 and is_full_pakd),
                        zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                        notes="2A PA-KD ablation",
                    )
                )
        for sd in (s43, s44):
            _add(
                ExperimentSpec(
                    run_id=f"s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr{_lr_tag(2e-5)}_s{sd}",
                    tier="tier2",
                    stage="stage2_batch2a",
                    dataset_tag="qwen3_8b_10k",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_1p7b,
                    parameterization="lora",
                    scaling_rule="alpha_2r",
                    lora_rank=8,
                    ref_rank=64,
                    ref_scaling=2.0,
                    learning_rate=2e-5,
                    objective="skl",
                    kd_ratio=0.5,
                    eos_kd_mode="ce_only",
                    teacher_chat_prefix_align=True,
                    seed=sd,
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    notes="2A PA-KD r=8 multi-seed confirmation",
                )
            )

        # 2A-Self-KD (2): true student-generated trajectories (no Base chat-template mismatch)
        for rank, lr in ((8, 2e-5), (64, 2e-4)):
            _add(
                ExperimentSpec(
                    run_id=f"s2a_qwen3_1p7b_selfkd_origtraj_r{rank}_lr{_lr_tag(lr)}_s{s42}",
                    tier="tier2",
                    stage="stage2_batch2a",
                    dataset_tag="self_kd_orig_1p7b_10k",
                    teacher_model=student_qwen3_1p7b,
                    student_model=student_qwen3_1p7b,
                    parameterization="lora",
                    scaling_rule="alpha_2r",
                    lora_rank=rank,
                    ref_rank=64,
                    ref_scaling=2.0,
                    learning_rate=lr,
                    objective="skl",
                    kd_ratio=0.5,
                    eos_kd_mode="ce_only",
                    teacher_chat_prefix_align=False,
                    seed=s42,
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    notes="2A true self-generated Self-KD (Base prompt, eos_kd_mode=ce_only)",
                )
            )

    # =========================================================================
    # Batch 2B (30 training tasks)
    # =========================================================================
    if "batch2b" in selected_groups:
        # 2B-LowLR grid (9) + full 623-step r=8 lr=2e-4 (1) = 10
        for rank in (4, 8, 16):
            for lr in (2.5e-6, 5e-6, 1e-5):
                _add(
                    ExperimentSpec(
                        run_id=f"s2b_qwen3_1p7b_skl_lowlr_r{rank}_lr{_lr_tag(lr)}_s{s42}",
                        tier="tier1",
                        stage="stage2_batch2b",
                        dataset_tag="qwen3_8b_10k",
                        teacher_model=teacher_qwen3,
                        student_model=student_qwen3_1p7b,
                        parameterization="lora",
                        scaling_rule="alpha_2r",
                        lora_rank=rank,
                        ref_rank=64,
                        ref_scaling=2.0,
                        learning_rate=lr,
                        objective="skl",
                        kd_ratio=0.5,
                        seed=s42,
                        zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                        notes="2B low-LR interior grid",
                    )
                )
        _add(
            ExperimentSpec(
                run_id=f"s2b_qwen3_1p7b_skl_full623_r8_lr{_lr_tag(2e-4)}_s{s42}",
                tier="tier1",
                stage="stage2_batch2b",
                dataset_tag="qwen3_8b_10k",
                teacher_model=teacher_qwen3,
                student_model=student_qwen3_1p7b,
                parameterization="lora",
                scaling_rule="alpha_2r",
                lora_rank=8,
                ref_rank=64,
                ref_scaling=2.0,
                learning_rate=2e-4,
                objective="skl",
                kd_ratio=0.5,
                num_epochs=1.0,
                max_steps=None,
                seed=s42,
                zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                notes="2B full 1-epoch 623-step SKL r=8 lr=2e-4 replacing incomplete Stage-1 log",
            )
        )

        # 2B-Full/Dense strong baselines (8 + 2 = 10)
        for param_mode, tag in (("full", "fullkd"), ("same_module_dense", "densekd")):
            for lr in (1e-6, 2.5e-6, 5e-6, 1e-5):
                _add(
                    ExperimentSpec(
                        run_id=f"s2b_qwen3_1p7b_{tag}_lr{_lr_tag(lr)}_s{s42}",
                        tier="tier1",
                        stage="stage2_batch2b",
                        dataset_tag="qwen3_8b_10k",
                        teacher_model=teacher_qwen3,
                        student_model=student_qwen3_1p7b,
                        parameterization=param_mode,  # type: ignore[arg-type]
                        scaling_rule=None,
                        lora_rank=0,
                        learning_rate=lr,
                        objective="skl",
                        kd_ratio=0.5,
                        wise_ft_lambdas="0.25,0.5,0.75,1.0",
                        include_zebralogic=(param_mode == "full" and lr == 5e-6),
                        zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                        seed=s42,
                        notes="2B low-LR Full/Dense baseline with sequential WiSE-FT sweep",
                    )
                )
        for sd in (s43, s44):
            _add(
                ExperimentSpec(
                    run_id=f"s2b_qwen3_1p7b_fullkd_lr{_lr_tag(5e-6)}_s{sd}",
                    tier="tier1",
                    stage="stage2_batch2b",
                    dataset_tag="qwen3_8b_10k",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_1p7b,
                    parameterization="full",
                    scaling_rule=None,
                    lora_rank=0,
                    learning_rate=5e-6,
                    objective="skl",
                    kd_ratio=0.5,
                    wise_ft_lambdas="0.25,0.5,0.75,1.0",
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    seed=sd,
                    notes="2B Full-KD lr=5e-6 extra seed",
                )
            )

        # 2B-Amplitude matched (u1: 8 + u0.5: 2 = 10)
        u1_arms = [
            (32, 5e-6, (s42,), False),
            (64, 2.5e-6, all3, True),
            (128, 1.25e-6, (s42,), False),
            (512, 3.125e-7, all3, True),
        ]
        for rank, lr, rank_seeds, zl_s42 in u1_arms:
            for sd in rank_seeds:
                _add(
                    ExperimentSpec(
                        run_id=f"s2b_qwen3_1p7b_u1_r{rank}_lr{_lr_tag(lr)}_s{sd}",
                        tier="tier1",
                        stage="stage2_batch2b",
                        dataset_tag="qwen3_8b_10k",
                        teacher_model=teacher_qwen3,
                        student_model=student_qwen3_1p7b,
                        parameterization="lora",
                        scaling_rule="alpha_2r",
                        lora_rank=rank,
                        ref_rank=8,
                        ref_scaling=2.0,
                        amplitude_match_power=1.0,
                        ref_lr=2e-5,
                        learning_rate=lr,
                        objective="skl",
                        kd_ratio=0.5,
                        include_zebralogic=(zl_s42 and sd == s42),
                        zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                        seed=sd,
                        notes="2B u1 amplitude-matched (ref r=8, s=2, lr=2e-5)",
                    )
                )
        for rank, lr in ((64, 2e-5 / (8.0**0.5)), (512, 2.5e-6)):
            _add(
                ExperimentSpec(
                    run_id=f"s2b_qwen3_1p7b_u05_r{rank}_lr{_lr_tag(lr)}_s{s42}",
                    tier="tier1",
                    stage="stage2_batch2b",
                    dataset_tag="qwen3_8b_10k",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_1p7b,
                    parameterization="lora",
                    scaling_rule="alpha_2r",
                    lora_rank=rank,
                    ref_rank=8,
                    ref_scaling=2.0,
                    amplitude_match_power=0.5,
                    ref_lr=2e-5,
                    learning_rate=lr,
                    objective="skl",
                    kd_ratio=0.5,
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    seed=s42,
                    notes="2B u0.5 sqrt-rank amplitude-matched under fixed alpha_2r s=2.0",
                )
            )

    # =========================================================================
    # Batch 2C (10 training tasks, disallow_oom_mb_backoff=True)
    # =========================================================================
    if "batch2c" in selected_groups:
        # 2C Standard GKD (6): on_policy_prob=0.5, srkl, ce_ratio=0.0
        gkd_std_arms = [
            (8, 2e-5, all3, True, True),
            (64, 2e-5, (s42,), False, False),
            (8, 2e-4, (s42,), False, False),
            (64, 2e-4, (s42,), True, True),
        ]
        for rank, lr, rank_seeds, ret_s42, zl_s42 in gkd_std_arms:
            for sd in rank_seeds:
                _add(
                    ExperimentSpec(
                        run_id=f"s2c_qwen3_1p7b_gkd_srkl_ce0_r{rank}_lr{_lr_tag(lr)}_s{sd}",
                        tier="tier2",
                        stage="stage2_batch2c",
                        dataset_tag="qwen3_8b_10k",
                        teacher_model=teacher_qwen3,
                        student_model=student_qwen3_1p7b,
                        parameterization="lora",
                        scaling_rule="alpha_2r",
                        lora_rank=rank,
                        ref_rank=64,
                        ref_scaling=2.0,
                        learning_rate=lr,
                        objective="skl",
                        on_policy_objective="srkl",
                        on_policy_loss_type="srkl",
                        on_policy_prob=0.5,
                        on_policy_ce_ratio=0.0,
                        kd_ratio=0.5,
                        seed=sd,
                        retain_adapter=(ret_s42 and sd == s42),
                        disallow_oom_mb_backoff=True,
                        include_zebralogic=(zl_s42 and sd == s42),
                        zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                        notes="2C clean single-node On-Policy GKD (SRKL, ce=0)",
                    )
                )

        # 2C Single-variable controls (4): offline_mixed + online_skl_ce05 at (r8@2e-5, r64@2e-4)
        for rank, lr in ((8, 2e-5), (64, 2e-4)):
            _add(
                ExperimentSpec(
                    run_id=f"s2c_qwen3_1p7b_offline_mixed_srkl_r{rank}_lr{_lr_tag(lr)}_s{s42}",
                    tier="tier2",
                    stage="stage2_batch2c",
                    dataset_tag="qwen3_8b_10k",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_1p7b,
                    parameterization="lora",
                    scaling_rule="alpha_2r",
                    lora_rank=rank,
                    ref_rank=64,
                    ref_scaling=2.0,
                    learning_rate=lr,
                    objective="skl",
                    kd_ratio=0.5,
                    on_policy_prob=0.0,
                    on_policy_ce_ratio=0.0,
                    offline_mixed_loss_control=True,
                    disallow_oom_mb_backoff=True,
                    seed=s42,
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    notes="2C pure offline alternating (CE+SKL)/SRKL loss control",
                )
            )
            _add(
                ExperimentSpec(
                    run_id=f"s2c_qwen3_1p7b_gkd_skl_ce05_r{rank}_lr{_lr_tag(lr)}_s{s42}",
                    tier="tier2",
                    stage="stage2_batch2c",
                    dataset_tag="qwen3_8b_10k",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_1p7b,
                    parameterization="lora",
                    scaling_rule="alpha_2r",
                    lora_rank=rank,
                    ref_rank=64,
                    ref_scaling=2.0,
                    learning_rate=lr,
                    objective="skl",
                    on_policy_objective="skl",
                    on_policy_loss_type="skl",
                    on_policy_prob=0.5,
                    on_policy_ce_ratio=0.5,
                    kd_ratio=0.5,
                    retain_adapter=(rank == 64),
                    disallow_oom_mb_backoff=True,
                    seed=s42,
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    notes="2C single-variable On-Policy SKL + 0.5 CE control",
                )
            )

    # =========================================================================
    # Batch 2D (44 training tasks = 22 Qwen3-4B + 15 OLMo-2 + 7 Qwen3.5)
    # =========================================================================
    if "batch2d" in selected_groups:
        # 2D.1 Qwen3-4B (22)
        # Low-LR & u1 matched (5)
        for tag, rank, lr, amp_pow in (
            ("lowlr", 16, 5e-6, None),
            ("lowlr", 16, 1e-5, None),
            ("u1", 8, 4e-5, 1.0),
            ("std", 8, 2e-5, None),
            ("u1", 64, 5e-6, 1.0),
        ):
            _add(
                ExperimentSpec(
                    run_id=f"s2d1_qwen3_4b_skl_{tag}_r{rank}_lr{_lr_tag(lr)}_s{s42}",
                    tier="tier3",
                    stage="stage2_batch2d",
                    dataset_tag="qwen3_8b_10k",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_4b,
                    parameterization="lora",
                    scaling_rule="alpha_2r",
                    lora_rank=rank,
                    ref_rank=16,
                    ref_scaling=2.0,
                    amplitude_match_power=amp_pow,
                    ref_lr=2e-5 if amp_pow is not None else None,
                    learning_rate=lr,
                    objective="skl",
                    kd_ratio=0.5,
                    seed=s42,
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    notes="2D.1 Qwen3-4B low-LR / u1-matched (ref r=16, lr=2e-5)",
                )
            )
        # lr=2e-5 objective cross + 3-seed confirmation (15)
        q4b_arms = [
            ("skl", 0.5, 16, all3, True),
            ("skl", 0.5, 64, all3, True),
            ("ce", 0.0, 16, all3, True),
            ("fkl", 0.5, 16, all3, True),
            ("fkl", 0.5, 64, (s42,), False),
            ("rkl", 0.5, 16, (s42,), False),
            ("ce", 0.0, 64, (s42,), False),
        ]
        for obj, kd_r, rank, rank_seeds, zl_s42 in q4b_arms:
            obj_tag = "seqkd" if obj == "ce" else obj
            for sd in rank_seeds:
                _add(
                    ExperimentSpec(
                        run_id=f"s2d1_qwen3_4b_{obj_tag}_r{rank}_lr{_lr_tag(2e-5)}_s{sd}",
                        tier="tier3",
                        stage="stage2_batch2d",
                        dataset_tag="qwen3_8b_10k",
                        teacher_model=teacher_qwen3,
                        student_model=student_qwen3_4b,
                        parameterization="lora",
                        scaling_rule="alpha_2r",
                        lora_rank=rank,
                        ref_rank=64,
                        ref_scaling=2.0,
                        learning_rate=2e-5,
                        objective=obj,  # type: ignore[arg-type]
                        kd_ratio=kd_r,
                        include_zebralogic=(zl_s42 and sd == s42),
                        zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                        seed=sd,
                        notes="2D.1 Qwen3-4B objective x rank comparison",
                    )
                )
        # H200 Full-KD 4B (2)
        for lr in (5e-6, 2e-5):
            _add(
                ExperimentSpec(
                    run_id=f"s2d1_qwen3_4b_fullkd_lr{_lr_tag(lr)}_s{s42}",
                    tier="tier3",
                    stage="stage2_batch2d",
                    dataset_tag="qwen3_8b_10k",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_4b,
                    parameterization="full",
                    scaling_rule=None,
                    lora_rank=0,
                    learning_rate=lr,
                    objective="skl",
                    kd_ratio=0.5,
                    wise_ft_lambdas="0.25,0.5,0.75,1.0",
                    require_min_vram_gib=130,
                    include_zebralogic=(lr == 5e-6),
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    seed=s42,
                    notes="2D.1 Qwen3-4B Full-KD requiring >=130 GiB VRAM (H200/B200)",
                )
            )

        # 2D.2 OLMo-2 1B <- 7B (15)
        for obj, kd_r in (("rkl", 0.5), ("fkl", 0.5), ("skl", 0.5), ("ce", 0.0)):
            obj_tag = "seqkd" if obj == "ce" else obj
            _add(
                ExperimentSpec(
                    run_id=f"s2d2_olmo2_{obj_tag}_r64_lr{_lr_tag(2e-5)}_s{s42}",
                    tier="tier3",
                    stage="stage2_batch2d",
                    dataset_tag="olmo2_7b_10k",
                    teacher_model=teacher_olmo,
                    student_model=student_olmo,
                    parameterization="lora",
                    scaling_rule="alpha_2r",
                    lora_rank=64,
                    ref_rank=64,
                    ref_scaling=2.0,
                    learning_rate=2e-5,
                    objective=obj,  # type: ignore[arg-type]
                    kd_ratio=kd_r,
                    include_zebralogic=True,
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    seed=s42,
                    notes="2D.2 OLMo-2 1B<-7B r=64 objective comparison",
                )
            )
        for obj in ("rkl", "fkl"):
            _add(
                ExperimentSpec(
                    run_id=f"s2d2_olmo2_{obj}_r64_lr{_lr_tag(7e-5)}_s{s42}",
                    tier="tier3",
                    stage="stage2_batch2d",
                    dataset_tag="olmo2_7b_10k",
                    teacher_model=teacher_olmo,
                    student_model=student_olmo,
                    parameterization="lora",
                    scaling_rule="alpha_2r",
                    lora_rank=64,
                    ref_rank=64,
                    ref_scaling=2.0,
                    learning_rate=7e-5,
                    objective=obj,  # type: ignore[arg-type]
                    kd_ratio=0.5,
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    seed=s42,
                    notes="2D.2 OLMo-2 1B<-7B interior lr=7e-5",
                )
            )
        for obj, rank, rank_seeds, zl_s42 in (
            ("rkl", 8, all3, True),
            ("rkl", 64, (s43, s44), False),
            ("fkl", 64, (s43, s44), False),
        ):
            for sd in rank_seeds:
                _add(
                    ExperimentSpec(
                        run_id=f"s2d2_olmo2_{obj}_r{rank}_lr{_lr_tag(2e-5)}_s{sd}",
                        tier="tier3",
                        stage="stage2_batch2d",
                        dataset_tag="olmo2_7b_10k",
                        teacher_model=teacher_olmo,
                        student_model=student_olmo,
                        parameterization="lora",
                        scaling_rule="alpha_2r",
                        lora_rank=rank,
                        ref_rank=64,
                        ref_scaling=2.0,
                        learning_rate=2e-5,
                        objective=obj,  # type: ignore[arg-type]
                        kd_ratio=0.5,
                        include_zebralogic=(zl_s42 and sd == s42),
                        zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                        seed=sd,
                        notes="2D.2 OLMo-2 1B<-7B cross-rank & 3-seed confirmation",
                    )
                )
        _add(
            ExperimentSpec(
                run_id=f"s2d2_olmo2_rkl_r256_lr{_lr_tag(2e-5)}_s{s42}",
                tier="tier3",
                stage="stage2_batch2d",
                dataset_tag="olmo2_7b_10k",
                teacher_model=teacher_olmo,
                student_model=student_olmo,
                parameterization="lora",
                scaling_rule="alpha_2r",
                lora_rank=256,
                ref_rank=64,
                ref_scaling=2.0,
                learning_rate=2e-5,
                objective="rkl",
                kd_ratio=0.5,
                zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                seed=s42,
                notes="2D.2 OLMo-2 1B<-7B r=256 lr=2e-5",
            )
        )
        _add(
            ExperimentSpec(
                run_id=f"s2d2_olmo2_rkl_u1_r256_lr{_lr_tag(5e-6)}_s{s42}",
                tier="tier3",
                stage="stage2_batch2d",
                dataset_tag="olmo2_7b_10k",
                teacher_model=teacher_olmo,
                student_model=student_olmo,
                parameterization="lora",
                scaling_rule="alpha_2r",
                lora_rank=256,
                ref_rank=64,
                ref_scaling=2.0,
                amplitude_match_power=1.0,
                ref_lr=2e-5,
                learning_rate=5e-6,
                objective="rkl",
                kd_ratio=0.5,
                zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                seed=s42,
                notes="2D.2 OLMo-2 1B<-7B u1-matched r=256 lr=5e-6 (ref r=64, lr=2e-5)",
            )
        )

        # 2D.3 Qwen3.5-2B <- 9B Gated DeltaNet hybrid (7)
        q35_arms = [
            ("skl", 0.5, 8, 2e-5, False, "standard", False),
            ("skl", 0.5, 64, 2e-5, False, "standard", True),
            ("skl", 0.5, 256, 2e-5, False, "standard", False),
            ("skl", 0.5, 16, 2e-5, True, "ce_only", True),
            ("ce", 0.0, 64, 2e-5, False, "standard", True),
            ("fkl", 0.5, 64, 2e-5, False, "standard", False),
            ("skl", 0.5, 64, 2e-4, False, "standard", True),
        ]
        for obj, kd_r, rank, lr, align, eos_mode, ret in q35_arms:
            tag = "pakd" if (align and eos_mode == "ce_only") else ("seqkd" if obj == "ce" else obj)
            _add(
                ExperimentSpec(
                    run_id=f"s2d3_qwen35_{tag}_r{rank}_lr{_lr_tag(lr)}_s{s42}",
                    tier="tier3",
                    stage="stage2_batch2d",
                    dataset_tag="qwen35_9b_10k",
                    teacher_model=teacher_qwen35,
                    student_model=student_qwen35,
                    parameterization="lora",
                    scaling_rule="alpha_2r",
                    lora_rank=rank,
                    ref_rank=64,
                    ref_scaling=2.0,
                    learning_rate=lr,
                    objective=obj,  # type: ignore[arg-type]
                    kd_ratio=kd_r,
                    eos_kd_mode=eos_mode,  # type: ignore[arg-type]
                    teacher_chat_prefix_align=align,
                    target_modules=list(QWEN35_HYBRID_TARGETS),
                    retain_adapter=ret,
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    seed=s42,
                    notes="2D.3 Qwen3.5-2B<-9B Gated DeltaNet full 623-step run",
                )
            )

    if node_shard is not None:
        parts = node_shard.split("/")
        if len(parts) != 2:
            raise ValueError(f"node_shard must be 'idx/total', got {node_shard!r}")
        shard_idx, num_shards = int(parts[0]), int(parts[1])
        if num_shards <= 0 or not (0 <= shard_idx < num_shards):
            raise ValueError(f"Invalid node_shard {node_shard!r}: require 0 <= idx < total.")
        specs = [s for i, s in enumerate(specs) if (i % num_shards) == shard_idx]

    return specs


def build_stage2_eval_only_manifest(
    *,
    node_shard: Optional[str] = None,
    seed: int = 42,
    zebralogic_cache_jsonl: Optional[str] = None,
) -> List[ExperimentSpec]:
    """
    Build the exact 40 standalone Eval-Only Stage-2 tasks (`v2.0 eval_hash`, zero dummy training):
      - `8`: Full 7-benchmark (6 core + ZebraLogic-CSP-500) baselines on public base/teacher checkpoints
      - `32`: Dual-code (`humaneval_plus`, `mbpp_plus`) x 4-protocol (`P0..P3`) diagnostics across
              8 surviving Qwen3.5 + Qwen3-1.7B models
    """
    specs: List[ExperimentSpec] = []
    seen_ids: set[str] = set()

    def _add(spec: ExperimentSpec) -> None:
        if spec.run_id in seen_ids:
            raise ValueError(f"Duplicate eval-only run_id: {spec.run_id}")
        seen_ids.add(spec.run_id)
        specs.append(spec)

    # 8 Raw HF base/teacher 7-benchmark baselines
    base_models = [
        ("qwen3_1p7b_base", "Qwen/Qwen3-1.7B-Base"),
        ("qwen3_4b_base", "Qwen/Qwen3-4B-Base"),
        ("qwen3_8b_teacher", "Qwen/Qwen3-8B"),
        ("olmo2_1b_base", "allenai/OLMo-2-0425-1B"),
        ("olmo2_7b_teacher", "allenai/OLMo-2-1124-7B-Instruct"),
        ("qwen35_2b_base", "Qwen/Qwen3.5-2B"),
        ("qwen35_9b_teacher", "Qwen/Qwen3.5-9B"),
        ("llama3_pruned_1b_base", "princeton-nlp/Llama-3-pruned-1B"),
    ]
    for slug, model_id in base_models:
        _add(
            ExperimentSpec(
                run_id=f"s2eval_base_{slug}_7bench_s{seed}",
                tier="tier0",
                stage="stage2_eval_only",
                teacher_model=None,
                student_model=model_id,
                parameterization="full",
                scaling_rule=None,
                lora_rank=0,
                learning_rate=0.0,
                objective="ce",
                kd_ratio=0.0,
                code_eval_protocol="P0_default",
                include_zebralogic=True,
                zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                eval_only_model_source=model_id,
                seed=seed,
                notes=f"Eval-only 7-benchmark baseline on raw {model_id}",
            )
        )

    # 32 Code 4-protocol P0..P3 diagnostic units (8 models x 4 protocols)
    p0_p3_sources = [
        ("qwen35_orig", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-2B"),
        ("qwen35_teacher", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-9B"),
        (
            "qwen35_skl_r64_lr2e-04",
            f"s2d3_qwen35_skl_r64_lr{_lr_tag(2e-4)}_s{seed}",
            "Qwen/Qwen3.5-2B",
        ),
        (
            "qwen35_seqkd_r64_lr2e-05",
            f"s2d3_qwen35_seqkd_r64_lr{_lr_tag(2e-5)}_s{seed}",
            "Qwen/Qwen3.5-2B",
        ),
        ("qwen3_1p7b_orig", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B-Base"),
        (
            "qwen3_1p7b_skl_r64_lr2e-04",
            f"s2a_qwen3_1p7b_skl_r64_lr{_lr_tag(2e-4)}_s{seed}",
            "Qwen/Qwen3-1.7B-Base",
        ),
        (
            "qwen3_1p7b_gkd_r64_lr2e-04",
            f"s2c_qwen3_1p7b_gkd_srkl_ce0_r64_lr{_lr_tag(2e-4)}_s{seed}",
            "Qwen/Qwen3-1.7B-Base",
        ),
        (
            "qwen3_1p7b_pakd_r64_lr2e-04",
            f"s2a_qwen3_1p7b_pakd_align1_ce_only_r64_lr{_lr_tag(2e-4)}_s{seed}",
            "Qwen/Qwen3-1.7B-Base",
        ),
    ]
    for slug, source, base_stu in p0_p3_sources:
        for proto in STAGE2_PROTOCOL_DIAGNOSTICS:
            _add(
                ExperimentSpec(
                    run_id=f"s2eval_code_{slug}_{proto}_s{seed}",
                    tier="tier3",
                    stage="stage2_eval_only",
                    teacher_model=None,
                    student_model=base_stu,
                    parameterization="full",
                    scaling_rule=None,
                    lora_rank=0,
                    learning_rate=0.0,
                    objective="ce",
                    kd_ratio=0.0,
                    code_eval_protocol=proto,
                    include_zebralogic=False,
                    target_benchmarks=["humaneval_plus", "mbpp_plus"],
                    eval_only_model_source=source,
                    seed=seed,
                    notes=f"Eval-only {proto} code protocol diagnostic on {source}",
                )
            )

    if node_shard is not None:
        parts = node_shard.split("/")
        if len(parts) != 2:
            raise ValueError(f"node_shard must be 'idx/total', got {node_shard!r}")
        shard_idx, num_shards = int(parts[0]), int(parts[1])
        if num_shards <= 0 or not (0 <= shard_idx < num_shards):
            raise ValueError(f"Invalid node_shard {node_shard!r}: require 0 <= idx < total.")
        specs = [s for i, s in enumerate(specs) if (i % num_shards) == shard_idx]

    return specs


def build_headlight_protocol_specs(
    manifest: Sequence[ExperimentSpec],
    *,
    protocols: Sequence[CodeEvalProtocol] = STAGE2_PROTOCOL_DIAGNOSTICS,
) -> List[Dict[str, object]]:
    """Return multi-protocol (`P0..P3`) & ZebraLogic re-eval plans for retained LoRA adapter runs."""
    plans: List[Dict[str, object]] = []
    for spec in manifest:
        if spec.retain_adapter or spec.retain_lora_adapter:
            plans.append(
                {
                    "run_id": spec.run_id,
                    "student_model": spec.student_model,
                    "protocols": list(protocols),
                    "include_zebralogic": True,
                }
            )
    return plans
