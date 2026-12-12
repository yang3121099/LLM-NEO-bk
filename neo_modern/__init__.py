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
    compute_horizon_and_format_health,
    compute_weight_delta_spectrum,
    debiased_linear_cka,
    debiased_linear_cka_feature,
    debiased_linear_cka_gram,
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
    "compute_horizon_and_format_health",
    "compute_weight_delta_spectrum",
    "debiased_linear_cka",
    "debiased_linear_cka_feature",
    "debiased_linear_cka_gram",
    "map_relative_layers",
    "LoRAScalingSpec",
    "StandaloneLoRALinear",
    "apply_parameterization",
    "build_optimizer_param_groups",
    "compute_lora_delta_fp32",
    "configure_full_kd",
    "configure_same_module_dense_kd",
    "export_wise_ft_model",
    "verify_lora_scaling",
    "wise_ft_merge_state_dict",
]
