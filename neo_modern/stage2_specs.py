"""Declarative Stage-2 experiment manifest: exact 102 self-contained training specs + 40 eval-only specs."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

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

ALL_STAGE2_BATCH_GROUPS: Tuple[str, ...] = ("2A", "2B", "2C", "2D.1", "2D.2", "2D.3")

_GROUP_ALIASES: Dict[str, Tuple[str, ...]] = {
    "2a": ("2A",),
    "batch2a": ("2A",),
    "pakd": ("2A",),
    "2b": ("2B",),
    "batch2b": ("2B",),
    "amplitude_scaling": ("2B",),
    "2c": ("2C",),
    "batch2c": ("2C",),
    "gkd_decouple": ("2C",),
    "2d": ("2D.1", "2D.2", "2D.3"),
    "batch2d": ("2D.1", "2D.2", "2D.3"),
    "scale_arch": ("2D.1", "2D.2", "2D.3"),
    "2d.1": ("2D.1",),
    "2d1": ("2D.1",),
    "4b": ("2D.1",),
    "2d.2": ("2D.2",),
    "2d2": ("2D.2",),
    "olmo": ("2D.2",),
    "olmo2": ("2D.2",),
    "2d.3": ("2D.3",),
    "2d3": ("2D.3",),
    "qwen35": ("2D.3",),
}


def resolve_stage2_batch_groups(
    groups: Optional[Sequence[str]] = None,
    batch_groups: Optional[Sequence[str]] = None,
) -> Set[str]:
    """Expand subpackage/prefix aliases (e.g. `2D` -> `2D.1,2D.2,2D.3`) and reject unknown groups."""
    raw: List[str] = []
    if groups:
        raw.extend(groups)
    if batch_groups:
        raw.extend(batch_groups)
    if not raw:
        return set(ALL_STAGE2_BATCH_GROUPS)
    selected: Set[str] = set()
    for item in raw:
        key = str(item).strip().lower()
        if key not in _GROUP_ALIASES:
            raise ValueError(
                f"Unknown Stage-2 batch_group {item!r}; valid values: {list(ALL_STAGE2_BATCH_GROUPS)} or '2D'."
            )
        selected.update(_GROUP_ALIASES[key])
    return selected


def _apply_final_filters(
    specs: List[ExperimentSpec],
    *,
    run_id_regex: Optional[str] = None,
    node_shard: Optional[str] = None,
) -> List[ExperimentSpec]:
    filtered = list(specs)
    if run_id_regex is not None:
        pat = re.compile(run_id_regex)
        filtered = [s for s in filtered if pat.search(s.run_id)]
    if node_shard is not None:
        parts = node_shard.split("/")
        if len(parts) != 2:
            raise ValueError(f"node_shard must be 'idx/total', got {node_shard!r}")
        shard_idx, num_shards = int(parts[0]), int(parts[1])
        if num_shards <= 0 or not (0 <= shard_idx < num_shards):
            raise ValueError(f"Invalid node_shard {node_shard!r}: require 0 <= idx < total.")
        filtered = [s for i, s in enumerate(filtered) if (i % num_shards) == shard_idx]
    if not filtered:
        raise ValueError(
            f"Empty manifest after filtering (run_id_regex={run_id_regex!r}, node_shard={node_shard!r})."
        )
    return filtered


def build_stage2_manifest(
    *,
    groups: Optional[Sequence[str]] = None,
    batch_groups: Optional[Sequence[str]] = None,
    run_id_regex: Optional[str] = None,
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
      - `2A` (`18`): Self-contained anchors (8) + PA-KD ablation (8) + true Self-KD (2)
      - `2B` (`30`): Low-LR grid + 623-step fix (10) + Full/Dense WiSE-FT (10) + u1/u0.5 matched (10)
      - `2C` (`10`): Unconfounded On-Policy GKD (6) + single-variable controls (4), all locked `(8,2)` & `disallow_oom_mb_backoff=True`
      - `2D.1` (`22`): Qwen3-4B (incl. 2 H200 Full-KD >=130GiB)
      - `2D.2` (`15`): OLMo-2 1B<-7B
      - `2D.3` (`7`): Qwen3.5-2B<-9B Gated DeltaNet
    """
    selected_bg = resolve_stage2_batch_groups(groups=groups, batch_groups=batch_groups)

    seed_list = list(seeds) if seeds else [42, 43, 44]
    while len(seed_list) < 3:
        seed_list.append(seed_list[-1] + 1)
    s42, s43, s44 = seed_list[0], seed_list[1], seed_list[2]
    all3 = (s42, s43, s44)

    specs: List[ExperimentSpec] = []
    seen_keys: Dict[Tuple[object, ...], str] = {}
    seen_ids: set[str] = set()

    def _add(spec: ExperimentSpec) -> None:
        if spec.probe_tag == "default":
            raise ValueError(f"Stage-2 training spec {spec.run_id!r} must set explicit family probe_tag.")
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
    if "2A" in selected_bg:
        for sd in all3:
            _add(
                ExperimentSpec(
                    run_id=f"s2a_qwen3_1p7b_skl_r8_lr{_lr_tag(2e-5)}_s{sd}",
                    tier="tier1",
                    stage="stage2_batch2a",
                    batch_group="2A",
                    dataset_tag="qwen3_8b_10k",
                    probe_tag="qwen3_probe",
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
                    batch_group="2A",
                    dataset_tag="qwen3_8b_10k",
                    probe_tag="qwen3_probe",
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
                    retain_adapter=True,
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
                batch_group="2A",
                dataset_tag="qwen3_8b_10k",
                probe_tag="qwen3_probe",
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
                batch_group="2A",
                dataset_tag="qwen3_8b_10k",
                probe_tag="qwen3_probe",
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

        for rank, lr in ((8, 2e-5), (64, 2e-4)):
            for align, eos_mode in ((True, "standard"), (False, "ce_only"), (True, "ce_only")):
                is_full_pakd = align and eos_mode == "ce_only"
                _add(
                    ExperimentSpec(
                        run_id=f"s2a_qwen3_1p7b_pakd_align{int(align)}_{eos_mode}_r{rank}_lr{_lr_tag(lr)}_s{s42}",
                        tier="tier2",
                        stage="stage2_batch2a",
                        batch_group="2A",
                        dataset_tag="qwen3_8b_10k",
                        probe_tag="qwen3_probe",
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
                    batch_group="2A",
                    dataset_tag="qwen3_8b_10k",
                    probe_tag="qwen3_probe",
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
                    retain_adapter=True,
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    notes="2A PA-KD r=8 multi-seed confirmation",
                )
            )

        for rank, lr in ((8, 2e-5), (64, 2e-4)):
            _add(
                ExperimentSpec(
                    run_id=f"s2a_qwen3_1p7b_selfkd_origtraj_r{rank}_lr{_lr_tag(lr)}_s{s42}",
                    tier="tier2",
                    stage="stage2_batch2a",
                    batch_group="2A",
                    dataset_tag="self_kd_orig_1p7b_10k",
                    probe_tag="qwen3_probe",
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
    if "2B" in selected_bg:
        for rank in (4, 8, 16):
            for lr in (2.5e-6, 5e-6, 1e-5):
                _add(
                    ExperimentSpec(
                        run_id=f"s2b_qwen3_1p7b_skl_lowlr_r{rank}_lr{_lr_tag(lr)}_s{s42}",
                        tier="tier1",
                        stage="stage2_batch2b",
                        batch_group="2B",
                        dataset_tag="qwen3_8b_10k",
                        probe_tag="qwen3_probe",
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
                batch_group="2B",
                dataset_tag="qwen3_8b_10k",
                probe_tag="qwen3_probe",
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

        for param_mode, tag in (("full", "fullkd"), ("same_module_dense", "densekd")):
            for lr in (1e-6, 2.5e-6, 5e-6, 1e-5):
                _add(
                    ExperimentSpec(
                        run_id=f"s2b_qwen3_1p7b_{tag}_lr{_lr_tag(lr)}_s{s42}",
                        tier="tier1",
                        stage="stage2_batch2b",
                        batch_group="2B",
                        dataset_tag="qwen3_8b_10k",
                        probe_tag="qwen3_probe",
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
                    batch_group="2B",
                    dataset_tag="qwen3_8b_10k",
                    probe_tag="qwen3_probe",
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
                        batch_group="2B",
                        dataset_tag="qwen3_8b_10k",
                        probe_tag="qwen3_probe",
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
                    batch_group="2B",
                    dataset_tag="qwen3_8b_10k",
                    probe_tag="qwen3_probe",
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
    # Batch 2C (10 training tasks, H200/B200 >=130 GiB, world_size=1, locked (8,2), disallow_oom_mb_backoff=True)
    # =========================================================================
    if "2C" in selected_bg:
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
                        batch_group="2C",
                        dataset_tag="qwen3_8b_10k",
                        probe_tag="qwen3_probe",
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
                        require_min_vram_gib=130,
                        include_zebralogic=(zl_s42 and sd == s42),
                        zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                        notes="2C clean single-node H200/B200 On-Policy GKD (SRKL, ce=0)",
                    )
                )

        for rank, lr in ((8, 2e-5), (64, 2e-4)):
            _add(
                ExperimentSpec(
                    run_id=f"s2c_qwen3_1p7b_offline_mixed_srkl_r{rank}_lr{_lr_tag(lr)}_s{s42}",
                    tier="tier2",
                    stage="stage2_batch2c",
                    batch_group="2C",
                    dataset_tag="qwen3_8b_10k",
                    probe_tag="qwen3_probe",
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
                    require_min_vram_gib=130,
                    seed=s42,
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    notes="2C pure offline alternating (CE+SKL)/SRKL loss control (H200/B200 >=130 GiB)",
                )
            )
            _add(
                ExperimentSpec(
                    run_id=f"s2c_qwen3_1p7b_gkd_skl_ce05_r{rank}_lr{_lr_tag(lr)}_s{s42}",
                    tier="tier2",
                    stage="stage2_batch2c",
                    batch_group="2C",
                    dataset_tag="qwen3_8b_10k",
                    probe_tag="qwen3_probe",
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
                    require_min_vram_gib=130,
                    seed=s42,
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    notes="2C single-variable On-Policy SKL + 0.5 CE control (H200/B200 >=130 GiB)",
                )
            )

    # =========================================================================
    # Batch 2D.1 Qwen3-4B (22 training tasks)
    # =========================================================================
    if "2D.1" in selected_bg:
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
                    batch_group="2D.1",
                    dataset_tag="qwen3_8b_10k",
                    probe_tag="qwen3_probe",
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
                        batch_group="2D.1",
                        dataset_tag="qwen3_8b_10k",
                        probe_tag="qwen3_probe",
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
        for lr in (5e-6, 2e-5):
            _add(
                ExperimentSpec(
                    run_id=f"s2d1_qwen3_4b_fullkd_lr{_lr_tag(lr)}_s{s42}",
                    tier="tier3",
                    stage="stage2_batch2d",
                    batch_group="2D.1",
                    dataset_tag="qwen3_8b_10k",
                    probe_tag="qwen3_probe",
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

    # =========================================================================
    # Batch 2D.2 OLMo-2 1B <- 7B (15 training tasks)
    # =========================================================================
    if "2D.2" in selected_bg:
        for obj, kd_r in (("rkl", 0.5), ("fkl", 0.5), ("skl", 0.5), ("ce", 0.0)):
            obj_tag = "seqkd" if obj == "ce" else obj
            _add(
                ExperimentSpec(
                    run_id=f"s2d2_olmo2_{obj_tag}_r64_lr{_lr_tag(2e-5)}_s{s42}",
                    tier="tier3",
                    stage="stage2_batch2d",
                    batch_group="2D.2",
                    dataset_tag="olmo2_7b_10k",
                    probe_tag="olmo2_probe",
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
                    batch_group="2D.2",
                    dataset_tag="olmo2_7b_10k",
                    probe_tag="olmo2_probe",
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
                        batch_group="2D.2",
                        dataset_tag="olmo2_7b_10k",
                        probe_tag="olmo2_probe",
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
                batch_group="2D.2",
                dataset_tag="olmo2_7b_10k",
                probe_tag="olmo2_probe",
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
                batch_group="2D.2",
                dataset_tag="olmo2_7b_10k",
                probe_tag="olmo2_probe",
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

    # =========================================================================
    # Batch 2D.3 Qwen3.5-2B <- 9B Gated DeltaNet hybrid (7 training tasks)
    # =========================================================================
    if "2D.3" in selected_bg:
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
                    batch_group="2D.3",
                    dataset_tag="qwen35_9b_10k",
                    probe_tag="qwen35_probe",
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

    return _apply_final_filters(specs, run_id_regex=run_id_regex, node_shard=node_shard)


def build_stage2_eval_only_manifest(
    *,
    groups: Optional[Sequence[str]] = None,
    batch_groups: Optional[Sequence[str]] = None,
    run_id_regex: Optional[str] = None,
    node_shard: Optional[str] = None,
    seed: int = 42,
    zebralogic_cache_jsonl: Optional[str] = None,
) -> List[ExperimentSpec]:
    """
    Build the exact 40 standalone Eval-Only Stage-2 tasks (`v2.0 eval_hash`, bound by `batch_group`
    so each retained-adapter unit executes on the node that trained its family):
      - `8`: Full 7-benchmark (6 core + ZebraLogic-CSP-500) baselines on public base/teacher checkpoints
      - `32`: Dual-code (`humaneval_plus`, `mbpp_plus`) x 4-protocol (`P0..P3`) diagnostics across
              3 public + 5 fine-tuned Qwen3.5 / Qwen3-1.7B models
    """
    selected_bg = resolve_stage2_batch_groups(groups=groups, batch_groups=batch_groups)
    specs: List[ExperimentSpec] = []
    seen_ids: set[str] = set()

    def _add(spec: ExperimentSpec) -> None:
        if spec.run_id in seen_ids:
            raise ValueError(f"Duplicate eval-only run_id: {spec.run_id}")
        seen_ids.add(spec.run_id)
        if spec.batch_group in selected_bg:
            specs.append(spec)

    base_models = [
        ("qwen3_1p7b_base", "Qwen/Qwen3-1.7B-Base", "2A"),
        ("qwen3_4b_base", "Qwen/Qwen3-4B-Base", "2D.1"),
        ("qwen3_8b_teacher", "Qwen/Qwen3-8B", "2A"),
        ("olmo2_1b_base", "allenai/OLMo-2-0425-1B", "2D.2"),
        ("olmo2_7b_teacher", "allenai/OLMo-2-1124-7B-Instruct", "2D.2"),
        ("qwen35_2b_base", "Qwen/Qwen3.5-2B", "2D.3"),
        ("qwen35_9b_teacher", "Qwen/Qwen3.5-9B", "2D.3"),
        ("llama3_pruned_1b_base", "princeton-nlp/Llama-3-pruned-1B", "2A"),
    ]
    for slug, model_id, bg in base_models:
        _add(
            ExperimentSpec(
                run_id=f"s2eval_base_{slug}_7bench_s{seed}",
                tier="tier0",
                stage="stage2_eval_only",
                batch_group=bg,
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

    p0_p3_sources = [
        ("qwen35_orig", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-2B", "2D.3"),
        ("qwen35_teacher", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-9B", "2D.3"),
        (
            "qwen35_skl_r64_lr2e-04",
            f"s2d3_qwen35_skl_r64_lr{_lr_tag(2e-4)}_s{seed}",
            "Qwen/Qwen3.5-2B",
            "2D.3",
        ),
        (
            "qwen35_seqkd_r64_lr2e-05",
            f"s2d3_qwen35_seqkd_r64_lr{_lr_tag(2e-5)}_s{seed}",
            "Qwen/Qwen3.5-2B",
            "2D.3",
        ),
        ("qwen3_1p7b_orig", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B-Base", "2A"),
        (
            "qwen3_1p7b_skl_r64_lr2e-04",
            f"s2a_qwen3_1p7b_skl_r64_lr{_lr_tag(2e-4)}_s{seed}",
            "Qwen/Qwen3-1.7B-Base",
            "2A",
        ),
        (
            "qwen3_1p7b_gkd_r64_lr2e-04",
            f"s2c_qwen3_1p7b_gkd_srkl_ce0_r64_lr{_lr_tag(2e-4)}_s{seed}",
            "Qwen/Qwen3-1.7B-Base",
            "2C",
        ),
        (
            "qwen3_1p7b_pakd_r64_lr2e-04",
            f"s2a_qwen3_1p7b_pakd_align1_ce_only_r64_lr{_lr_tag(2e-4)}_s{seed}",
            "Qwen/Qwen3-1.7B-Base",
            "2A",
        ),
    ]
    for slug, source, base_stu, bg in p0_p3_sources:
        for proto in STAGE2_PROTOCOL_DIAGNOSTICS:
            _add(
                ExperimentSpec(
                    run_id=f"s2eval_code_{slug}_{proto}_s{seed}",
                    tier="tier3",
                    stage="stage2_eval_only",
                    batch_group=bg,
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

    return _apply_final_filters(specs, run_id_regex=run_id_regex, node_shard=node_shard)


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
                    "batch_group": spec.batch_group,
                    "protocols": list(protocols),
                    "include_zebralogic": True,
                }
            )
    return plans
