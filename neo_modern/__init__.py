"""Modern, mathematically verified distillation and capability-frontier engine for LLM-Neo (2027)."""

from .losses import (
    ChunkedDistillationLoss,
    DistillationLossOutput,
    compute_chunked_kd_loss,
    compute_offline_topk_kd_loss,
    prepare_teacher_inputs,
)
from .probes import (
    HorizonHealthStats,
    SpectralDeltaStats,
    block_bootstrap_cka,
    build_seven_zone_token_weights,
    compute_competing_risks_cif,
    compute_horizon_and_format_health,
    compute_intruder_threshold_damping,
    compute_lora_top_singular_value_exact,
    compute_weight_delta_spectrum,
    debiased_linear_cka,
    debiased_linear_cka_feature,
    debiased_linear_cka_gram,
    estimate_top_singular_value_power_iter,
    map_relative_layers,
)
from .scaling import (
    LoRAScalingSpec,
    StandaloneLoRALinear,
    apply_parameterization,
    build_optimizer_param_groups,
    compute_lora_delta_fp32,
    configure_full_kd,
    configure_same_module_dense_kd,
    export_wise_ft_model,
    resolve_scaling_spec,
    verify_lora_scaling,
    wise_ft_merge_state_dict,
)

__all__ = [
    "ChunkedDistillationLoss",
    "DistillationLossOutput",
    "compute_chunked_kd_loss",
    "compute_offline_topk_kd_loss",
    "prepare_teacher_inputs",
    "HorizonHealthStats",
    "SpectralDeltaStats",
    "block_bootstrap_cka",
    "build_seven_zone_token_weights",
    "compute_competing_risks_cif",
    "compute_horizon_and_format_health",
    "compute_intruder_threshold_damping",
    "compute_lora_top_singular_value_exact",
    "compute_weight_delta_spectrum",
    "debiased_linear_cka",
    "debiased_linear_cka_feature",
    "debiased_linear_cka_gram",
    "estimate_top_singular_value_power_iter",
    "map_relative_layers",
    "LoRAScalingSpec",
    "StandaloneLoRALinear",
    "apply_parameterization",
    "build_optimizer_param_groups",
    "compute_lora_delta_fp32",
    "configure_full_kd",
    "configure_same_module_dense_kd",
    "export_wise_ft_model",
    "resolve_scaling_spec",
    "verify_lora_scaling",
    "wise_ft_merge_state_dict",
    "ContaminationReport",
    "deduplicate_against_benchmarks",
    "generate_teacher_trajectories_vllm",
    "run_full_benchmark_suite",
    "verify_zero_benchmark_contamination",
    "BatchSchedule",
    "ExperimentSpec",
    "GPUDeviceSpec",
    "HardwareProfile",
    "build_experiment_manifest",
    "detect_hardware_profile",
    "execute_companion_with_oom_backoff",
    "resolve_batch_schedule",
    "sync_run_to_private_hf",
]

_LAZY_EXPORTS = {
    "ContaminationReport": ".data_pipeline",
    "deduplicate_against_benchmarks": ".data_pipeline",
    "generate_teacher_trajectories_vllm": ".data_pipeline",
    "run_full_benchmark_suite": ".data_pipeline",
    "verify_zero_benchmark_contamination": ".data_pipeline",
    "BatchSchedule": ".orchestrator",
    "ExperimentSpec": ".orchestrator",
    "GPUDeviceSpec": ".orchestrator",
    "HardwareProfile": ".orchestrator",
    "build_experiment_manifest": ".orchestrator",
    "detect_hardware_profile": ".orchestrator",
    "execute_companion_with_oom_backoff": ".orchestrator",
    "resolve_batch_schedule": ".orchestrator",
    "sync_run_to_private_hf": ".orchestrator",
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        mod = importlib.import_module(_LAZY_EXPORTS[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
