"""Declarative Stage-2 experiment manifest for causal mechanisms, PA-KD, unconfounded GKD, and 4B/cross-arch verification."""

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
    Build the deterministic Stage-2 experimental manifest across 4 causal groups:
      - `amplitude_scaling`: Amplitude-matched cross-rank (3 seeds), downward ranks, low-LR Full/Dense, step scaling.
      - `pakd`: PA-KD (EOS KD mode + teacher chat prefix align) + Orig self-distill format controls.
      - `gkd_decouple`: Unconfounded On-Policy GKD (data-source vs direction vs CE-dose vs 0.5x data vs offline-mix).
      - `scale_arch`: 4B Orig + amplitude-matched + low-LR Full-KD, OLMo, Qwen3.5 Gated DeltaNet + ZebraLogic OOD.
    """
    selected_groups = set(groups) if groups else {"amplitude_scaling", "pakd", "gkd_decouple", "scale_arch"}
    specs: List[ExperimentSpec] = []
    seen_keys = set()
    seen_ids = set()

    def _add(spec: ExperimentSpec) -> None:
        key = _canonical_dedup_key(spec)
        if key in seen_keys:
            return
        if spec.run_id in seen_ids:
            raise ValueError(f"Duplicate Stage-2 run_id generated: {spec.run_id}")
        seen_keys.add(key)
        seen_ids.add(spec.run_id)
        specs.append(spec)

    primary_seed = seeds[0] if seeds else 42

    # --- Group 1: Amplitude-Matched Cross-Rank, Downward Scaling, Low-LR Full/Dense, Step Scaling ---
    if "amplitude_scaling" in selected_groups:
        # 1A: Amplitude-matched cross-rank at gamma=1.0 (r*s*eta matched to r=8, s=2.0, lr=2e-5) across 3 seeds
        for sd in seeds:
            for rank in (8, 64, 512):
                for rule_name, param_mode in (("alpha_2r", "lora"), ("rslora", "rslora"), ("fixed_alpha", "fixed_alpha")):
                    is_headlight = (sd == primary_seed and rule_name == "rslora" and rank in (8, 64))
                    _add(
                        ExperimentSpec(
                            run_id=f"s2_amp_g1_{rule_name}_r{rank}_sd{sd}",
                            tier="tier1",
                            stage="stage2_amplitude_scaling",
                            teacher_model=teacher_qwen3,
                            student_model=student_qwen3_1p7b,
                            parameterization=param_mode,  # type: ignore[arg-type]
                            scaling_rule=rule_name,  # type: ignore[arg-type]
                            lora_rank=rank,
                            ref_rank=8,
                            ref_scaling=2.0,
                            amplitude_match_power=1.0,
                            ref_lr=2e-5,
                            learning_rate=2e-5,
                            objective="skl",
                            kd_ratio=0.5,
                            seed=sd,
                            retain_lora_adapter=is_headlight,
                            include_zebralogic=is_headlight,
                            zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                            notes="Gamma=1.0 matched update amplitude r*s*eta = const (ref r=8, s=2, lr=2e-5)",
                        )
                    )
        # 1A-sqrt: gamma=0.5 sqrt-rank match (single primary seed)
        for rank in (8, 64, 512):
            _add(
                ExperimentSpec(
                    run_id=f"s2_amp_g05_rslora_r{rank}_sd{primary_seed}",
                    tier="tier1",
                    stage="stage2_amplitude_scaling",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_1p7b,
                    parameterization="rslora",
                    scaling_rule="rslora",
                    lora_rank=rank,
                    ref_rank=8,
                    ref_scaling=2.0,
                    amplitude_match_power=0.5,
                    ref_lr=2e-5,
                    learning_rate=2e-5,
                    objective="skl",
                    kd_ratio=0.5,
                    seed=primary_seed,
                    notes="Gamma=0.5 sqrt(r)*s*eta matched cross-rank control",
                )
            )

        # 1B: Downward rank scaling r in {2, 4, 8} x lr in {2e-6, 5e-6, 1e-5}
        for rank in (2, 4, 8):
            for lr in (2e-6, 5e-6, 1e-5):
                _add(
                    ExperimentSpec(
                        run_id=f"s2_down_alpha2r_r{rank}_lr{_lr_tag(lr)}",
                        tier="tier1",
                        stage="stage2_amplitude_scaling",
                        teacher_model=teacher_qwen3,
                        student_model=student_qwen3_1p7b,
                        parameterization="lora",
                        scaling_rule="alpha_2r",
                        lora_rank=rank,
                        learning_rate=lr,
                        objective="skl",
                        kd_ratio=0.5,
                        seed=primary_seed,
                        notes="Downward low-rank regime probe (r=2,4,8)",
                    )
                )

        # 1C: Low-LR Full-KD & Same-Module Dense-KD baselines + WiSE-FT
        for param_mode, tag in (("full", "fullkd"), ("same_module_dense", "densekd")):
            for lr in (1e-6, 2e-6, 5e-6, 1e-5):
                _add(
                    ExperimentSpec(
                        run_id=f"s2_lowlr_{tag}_lr{_lr_tag(lr)}",
                        tier="tier1",
                        stage="stage2_amplitude_scaling",
                        teacher_model=teacher_qwen3,
                        student_model=student_qwen3_1p7b,
                        parameterization=param_mode,  # type: ignore[arg-type]
                        scaling_rule=None,
                        lora_rank=0,
                        learning_rate=lr,
                        objective="skl",
                        kd_ratio=0.5,
                        wise_ft_lambdas="0.25,0.5,0.75,1.0",
                        include_zebralogic=(lr == 2e-6 and param_mode == "full"),
                        zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                        seed=primary_seed,
                        notes="Low-LR Full/Dense baseline fixing Stage-1 over-step collapse",
                    )
                )

        # 1D: Step-count scaling (0.25x, 0.5x, 2x of 625-step epoch budget)
        for rank, lr in ((8, 2e-5), (64, 2e-5)):
            for step_tag, steps in (("0p25x", 156), ("0p5x", 312), ("2x", 1250)):
                _add(
                    ExperimentSpec(
                        run_id=f"s2_steps_{step_tag}_r{rank}_lr{_lr_tag(lr)}",
                        tier="tier1",
                        stage="stage2_amplitude_scaling",
                        teacher_model=teacher_qwen3,
                        student_model=student_qwen3_1p7b,
                        parameterization="rslora",
                        scaling_rule="rslora",
                        lora_rank=rank,
                        learning_rate=lr,
                        objective="skl",
                        kd_ratio=0.5,
                        max_steps=steps,
                        num_epochs=3.0 if steps > 625 else 1.0,
                        seed=primary_seed,
                        notes=f"Step-budget ablation ({step_tag}, {steps} steps)",
                    )
                )

    # --- Group 2: PA-KD (Prefix Align + EOS Boundary Decoupling) & Orig Format Controls ---
    if "pakd" in selected_groups:
        for rank, lr in ((8, 2e-5), (64, 2e-4)):
            for eos_mode, align in (
                ("ce_only", False),
                ("masked", False),
                ("standard", True),
                ("ce_only", True),
                ("masked", True),
            ):
                is_headlight = align and eos_mode == "ce_only"
                _add(
                    ExperimentSpec(
                        run_id=f"s2_pakd_eos-{eos_mode}_align{int(align)}_r{rank}_lr{_lr_tag(lr)}",
                        tier="tier2",
                        stage="stage2_pakd",
                        teacher_model=teacher_qwen3,
                        student_model=student_qwen3_1p7b,
                        parameterization="rslora",
                        scaling_rule="rslora",
                        lora_rank=rank,
                        learning_rate=lr,
                        objective="skl",
                        kd_ratio=0.5,
                        eos_kd_mode=eos_mode,  # type: ignore[arg-type]
                        teacher_chat_prefix_align=align,
                        seed=primary_seed,
                        retain_lora_adapter=is_headlight,
                        include_zebralogic=is_headlight,
                        zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                        notes="PA-KD causal isolation of EOS boundary suppression & chat-prefix mismatch",
                    )
                )

        # Orig self-distill format controls (teacher == student Orig)
        for tag, obj, eos_mode, align in (
            ("ce", "ce", "standard", False),
            ("skl_std", "skl", "standard", False),
            ("skl_pakd", "skl", "ce_only", True),
        ):
            _add(
                ExperimentSpec(
                    run_id=f"s2_orig_selfdistill_{tag}_r64",
                    tier="tier2",
                    stage="stage2_pakd",
                    teacher_model=None if obj == "ce" else student_qwen3_1p7b,
                    student_model=student_qwen3_1p7b,
                    parameterization="rslora",
                    scaling_rule="rslora",
                    lora_rank=64,
                    learning_rate=2e-4,
                    objective=obj,  # type: ignore[arg-type]
                    kd_ratio=0.0 if obj == "ce" else 0.5,
                    eos_kd_mode=eos_mode,  # type: ignore[arg-type]
                    teacher_chat_prefix_align=align,
                    seed=primary_seed,
                    notes="Orig self-distill control separating trajectory/format shift from teacher knowledge",
                )
            )

    # --- Group 3: Unconfounded On-Policy GKD (Data-Source vs Direction vs CE-Dose vs Mix Controls) ---
    if "gkd_decouple" in selected_groups:
        for rank, lr in ((8, 2e-5), (64, 2e-4)):
            # Pure offline 0.5 CE + 0.5 SKL baseline
            _add(
                ExperimentSpec(
                    run_id=f"s2_gkd_offline_skl_r{rank}_lr{_lr_tag(lr)}",
                    tier="tier2",
                    stage="stage2_gkd_decouple",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_1p7b,
                    parameterization="rslora",
                    scaling_rule="rslora",
                    lora_rank=rank,
                    learning_rate=lr,
                    objective="skl",
                    kd_ratio=0.5,
                    on_policy_prob=0.0,
                    seed=primary_seed,
                )
            )
            # Online GKD matching 0.5 CE + 0.5 SKL strictly (isolates ONLY on-policy rollout data!)
            _add(
                ExperimentSpec(
                    run_id=f"s2_gkd_online_skl_ce05_r{rank}_lr{_lr_tag(lr)}",
                    tier="tier2",
                    stage="stage2_gkd_decouple",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_1p7b,
                    parameterization="rslora",
                    scaling_rule="rslora",
                    lora_rank=rank,
                    learning_rate=lr,
                    objective="skl",
                    on_policy_objective="skl",
                    on_policy_loss_type="skl",
                    on_policy_prob=0.5,
                    on_policy_ce_ratio=0.5,
                    kd_ratio=0.5,
                    seed=primary_seed,
                    retain_lora_adapter=(rank == 64),
                    include_zebralogic=(rank == 64),
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    notes="Unconfounded GKD: exact same 0.5 CE + 0.5 SKL on 50% student rollout",
                )
            )
            # Online GKD with SRKL & 0.5 CE ratio (isolates ONLY divergence direction!)
            _add(
                ExperimentSpec(
                    run_id=f"s2_gkd_online_srkl_ce05_r{rank}_lr{_lr_tag(lr)}",
                    tier="tier2",
                    stage="stage2_gkd_decouple",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_1p7b,
                    parameterization="rslora",
                    scaling_rule="rslora",
                    lora_rank=rank,
                    learning_rate=lr,
                    objective="skl",
                    on_policy_objective="srkl",
                    on_policy_loss_type="srkl",
                    on_policy_prob=0.5,
                    on_policy_ce_ratio=0.5,
                    kd_ratio=0.5,
                    seed=primary_seed,
                    notes="Unconfounded GKD: SRKL with matched 0.5 CE ratio",
                )
            )

        # Additional r=64 GKD confound controls: CE-dose (kd_ratio=0.75), 0.5x offline data, and offline mixed loss
        _add(
            ExperimentSpec(
                run_id="s2_gkd_ctrl_offline_cedose_kd075_r64",
                tier="tier2",
                stage="stage2_gkd_decouple",
                teacher_model=teacher_qwen3,
                student_model=student_qwen3_1p7b,
                parameterization="rslora",
                scaling_rule="rslora",
                lora_rank=64,
                learning_rate=2e-4,
                objective="skl",
                kd_ratio=0.75,
                seed=primary_seed,
                notes="Offline CE-dose match (0.25 CE + 0.75 SKL) matching GKD total CE weight",
            )
        )
        _add(
            ExperimentSpec(
                run_id="s2_gkd_ctrl_offline_0p5x_data_r64",
                tier="tier2",
                stage="stage2_gkd_decouple",
                teacher_model=teacher_qwen3,
                student_model=student_qwen3_1p7b,
                parameterization="rslora",
                scaling_rule="rslora",
                lora_rank=64,
                learning_rate=2e-4,
                objective="skl",
                kd_ratio=0.5,
                max_steps=312,
                seed=primary_seed,
                notes="Offline 0.5x step/data control matching number of offline teacher batches in 50% GKD",
            )
        )
        _add(
            ExperimentSpec(
                run_id="s2_gkd_ctrl_offline_mixed_srkl_r64",
                tier="tier2",
                stage="stage2_gkd_decouple",
                teacher_model=teacher_qwen3,
                student_model=student_qwen3_1p7b,
                parameterization="rslora",
                scaling_rule="rslora",
                lora_rank=64,
                learning_rate=2e-4,
                objective="skl",
                kd_ratio=0.5,
                on_policy_prob=0.0,
                on_policy_ce_ratio=0.0,
                offline_mixed_loss_control=True,
                seed=primary_seed,
                notes="Pure offline control alternating 0.5(CE+SKL) & pure SRKL at p=0.5",
            )
        )

    # --- Group 4: 4B Scale, OLMo, Qwen3.5 Gated DeltaNet + Multi-Protocol & ZebraLogic Headlights ---
    if "scale_arch" in selected_groups:
        # 4B Orig paired baseline check (WiSE-FT lam=0.0 exports exact clean Orig weights)
        _add(
            ExperimentSpec(
                run_id="s2_4b_orig_paired",
                tier="tier3",
                stage="stage2_scale_arch",
                teacher_model=None,
                student_model=student_qwen3_4b,
                parameterization="lora",
                scaling_rule="alpha_2r",
                lora_rank=8,
                learning_rate=1e-12,
                objective="ce",
                kd_ratio=0.0,
                max_steps=1,
                wise_ft_lambdas="0.0",
                include_zebralogic=True,
                zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                seed=primary_seed,
                notes="4B clean Orig paired baseline via WiSE-FT lam=0.0",
            )
        )
        for rank in (8, 16):
            _add(
                ExperimentSpec(
                    run_id=f"s2_4b_amp_rslora_r{rank}",
                    tier="tier3",
                    stage="stage2_scale_arch",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_4b,
                    parameterization="rslora",
                    scaling_rule="rslora",
                    lora_rank=rank,
                    ref_rank=8,
                    ref_scaling=2.0,
                    amplitude_match_power=1.0,
                    ref_lr=2e-5,
                    learning_rate=2e-5,
                    objective="skl",
                    kd_ratio=0.5,
                    retain_lora_adapter=(rank == 8),
                    include_zebralogic=(rank == 8),
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    seed=primary_seed,
                    notes="Qwen3-4B amplitude-matched low-rank KD",
                )
            )
        for lr in (1e-6, 2e-6, 5e-6):
            _add(
                ExperimentSpec(
                    run_id=f"s2_4b_fullkd_lr{_lr_tag(lr)}",
                    tier="tier3",
                    stage="stage2_scale_arch",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_4b,
                    parameterization="full",
                    scaling_rule=None,
                    lora_rank=0,
                    learning_rate=lr,
                    objective="skl",
                    kd_ratio=0.5,
                    seed=primary_seed,
                    notes="Qwen3-4B low-LR Full-KD baseline",
                )
            )

        # OLMo-2 slice
        _add(
            ExperimentSpec(
                run_id="s2_olmo_skl_r8_lr2e-5",
                tier="tier3",
                stage="stage2_scale_arch",
                teacher_model=teacher_olmo,
                student_model=student_olmo,
                parameterization="rslora",
                scaling_rule="rslora",
                lora_rank=8,
                learning_rate=2e-5,
                objective="skl",
                kd_ratio=0.5,
                retain_lora_adapter=True,
                include_zebralogic=True,
                zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                seed=primary_seed,
            )
        )
        _add(
            ExperimentSpec(
                run_id="s2_olmo_pakd_r8_lr2e-5",
                tier="tier3",
                stage="stage2_scale_arch",
                teacher_model=teacher_olmo,
                student_model=student_olmo,
                parameterization="rslora",
                scaling_rule="rslora",
                lora_rank=8,
                learning_rate=2e-5,
                objective="skl",
                kd_ratio=0.5,
                eos_kd_mode="ce_only",
                teacher_chat_prefix_align=True,
                seed=primary_seed,
            )
        )

        # Qwen3.5 Hybrid Gated DeltaNet slice (safe LR + explicit Gated DeltaNet module targets)
        for rank in (8, 64):
            _add(
                ExperimentSpec(
                    run_id=f"s2_qwen35_hybrid_skl_r{rank}_lr2e-5",
                    tier="tier3",
                    stage="stage2_scale_arch",
                    teacher_model=teacher_qwen35,
                    student_model=student_qwen35,
                    parameterization="rslora",
                    scaling_rule="rslora",
                    lora_rank=rank,
                    learning_rate=2e-5,
                    objective="skl",
                    kd_ratio=0.5,
                    target_modules=list(QWEN35_HYBRID_TARGETS),
                    retain_lora_adapter=(rank == 8),
                    include_zebralogic=(rank == 8),
                    zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                    seed=primary_seed,
                    notes="Qwen3.5 Gated DeltaNet + Full-Attn hybrid low-rank KD at safe lr=2e-5",
                )
            )
        _add(
            ExperimentSpec(
                run_id="s2_qwen35_hybrid_pakd_r8_lr2e-5",
                tier="tier3",
                stage="stage2_scale_arch",
                teacher_model=teacher_qwen35,
                student_model=student_qwen35,
                parameterization="rslora",
                scaling_rule="rslora",
                lora_rank=8,
                learning_rate=2e-5,
                objective="skl",
                kd_ratio=0.5,
                eos_kd_mode="ce_only",
                teacher_chat_prefix_align=True,
                target_modules=list(QWEN35_HYBRID_TARGETS),
                seed=primary_seed,
                notes="Qwen3.5 hybrid PA-KD (eos_kd_mode=ce_only + teacher_chat_prefix_align)",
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
        if spec.retain_lora_adapter:
            plans.append(
                {
                    "run_id": spec.run_id,
                    "student_model": spec.student_model,
                    "protocols": list(protocols),
                    "include_zebralogic": True,
                }
            )
    return plans
