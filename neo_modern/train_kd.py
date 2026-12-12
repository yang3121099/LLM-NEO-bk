"""Modern CausalLM knowledge distillation trainer with EOS integrity, chunked losses, and periodic CKA probes."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from .losses import (
    DistillationObjective,
    build_on_policy_rollout_batch,
    compute_chunked_kd_loss,
    compute_offline_topk_kd_loss,
    prepare_teacher_inputs,
)
from .probes import debiased_linear_cka, extract_valid_token_hidden_states, map_relative_layers
from .scaling import (
    LoRAScalingSpec,
    ParameterizationMode,
    ScalingRule,
    apply_parameterization,
    build_optimizer_param_groups,
    export_wise_ft_model,
    extract_lora_deltas_fp32,
)

TruncationPolicy = Literal["drop", "preserve_eos", "warn_only"]


@dataclass
class DatasetIntegrityReport:
    """Audit summary of dataset tokenization and EOS integrity under `cutoff_len`."""

    total_examples: int
    kept_examples: int
    dropped_examples: int
    truncated_examples: int
    eos_present_rate: float
    zero_valid_label_examples: int


def tokenize_and_validate_sft_examples(
    examples: Sequence[Dict[str, str]],
    tokenizer: Any,
    *,
    cutoff_len: int = 2048,
    truncation_policy: TruncationPolicy = "drop",
    ignore_index: int = -100,
) -> Tuple[List[Dict[str, List[int]]], DatasetIntegrityReport]:
    """
    Tokenize `(prompt, response)` records while enforcing explicit EOS integrity under `cutoff_len`.

    Unlike legacy `supervised.py`, this never silently strips `eos_token_id` during truncation.
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        raise ValueError("Tokenizer must define `eos_token_id`.")

    processed: List[Dict[str, List[int]]] = []
    truncated = 0
    dropped = 0
    eos_present = 0
    zero_valid = 0

    for ex in examples:
        prompt_text = ex.get("prompt", "")
        response_text = ex.get("response", "")
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
        r_ids = tokenizer.encode(response_text, add_special_tokens=False)
        if not r_ids or r_ids[-1] != eos_id:
            r_ids = r_ids + [eos_id]

        total_len = len(p_ids) + len(r_ids)
        if total_len > cutoff_len:
            truncated += 1
            if truncation_policy == "drop":
                dropped += 1
                continue
            elif truncation_policy == "preserve_eos":
                if len(p_ids) >= cutoff_len - 1:
                    dropped += 1
                    continue
                avail_r = cutoff_len - len(p_ids)
                r_ids = r_ids[: max(avail_r - 1, 0)] + [eos_id]
            elif truncation_policy == "warn_only":
                avail_r = max(cutoff_len - len(p_ids), 0)
                r_ids = r_ids[:avail_r]
            else:
                raise ValueError(f"Unknown truncation_policy: {truncation_policy}")

        input_ids = p_ids + r_ids
        labels = [ignore_index] * len(p_ids) + r_ids
        valid_count = sum(1 for y in labels[1:] if y != ignore_index)
        if valid_count == 0:
            zero_valid += 1
            dropped += 1
            continue

        if r_ids and r_ids[-1] == eos_id:
            eos_present += 1

        processed.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            }
        )

    kept = len(processed)
    report = DatasetIntegrityReport(
        total_examples=len(examples),
        kept_examples=kept,
        dropped_examples=dropped,
        truncated_examples=truncated,
        eos_present_rate=(eos_present / kept) if kept > 0 else 0.0,
        zero_valid_label_examples=zero_valid,
    )
    return processed, report


class JsonlDistillDataset(Dataset):
    """Simple in-memory tokenized dataset with optional offline teacher top-K cache."""

    def __init__(self, items: List[Dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def collate_distill_batch(
    features: Sequence[Dict[str, Any]],
    pad_token_id: int,
    ignore_index: int = -100,
    pad_to_multiple_of: int = 8,
) -> Dict[str, torch.Tensor]:
    """Right-pad variable-length sequences cleanly without altering prompt/response boundary masks."""
    max_len = max(len(f["input_ids"]) for f in features)
    if pad_to_multiple_of > 1 and max_len % pad_to_multiple_of != 0:
        max_len = ((max_len // pad_to_multiple_of) + 1) * pad_to_multiple_of

    bsz = len(features)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), ignore_index, dtype=torch.long)

    for i, f in enumerate(features):
        n = len(f["input_ids"])
        input_ids[i, :n] = torch.tensor(f["input_ids"], dtype=torch.long)
        attention_mask[i, :n] = torch.tensor(f["attention_mask"], dtype=torch.long)
        labels[i, :n] = torch.tensor(f["labels"], dtype=torch.long)

    batch: Dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
    if "teacher_topk_indices" in features[0]:
        top_k = len(features[0]["teacher_topk_indices"][0])
        t_idx = torch.zeros((bsz, max_len, top_k), dtype=torch.long)
        t_logp = torch.full((bsz, max_len, top_k), -100.0, dtype=torch.float32)
        for i, f in enumerate(features):
            m = len(f["teacher_topk_indices"])
            t_idx[i, :m] = torch.tensor(f["teacher_topk_indices"], dtype=torch.long)
            t_logp[i, :m] = torch.tensor(f["teacher_topk_logprobs"], dtype=torch.float32)
        batch["teacher_topk_indices"] = t_idx
        batch["teacher_topk_logprobs"] = t_logp
        if "teacher_tail_logprob" in features[0]:
            t_tail = torch.full((bsz, max_len), -100.0, dtype=torch.float32)
            for i, f in enumerate(features):
                m = len(f["teacher_tail_logprob"])
                t_tail[i, :m] = torch.tensor(f["teacher_tail_logprob"], dtype=torch.float32)
            batch["teacher_tail_logprob"] = t_tail

    return batch


@torch.no_grad()
def evaluate_heldout_probe(
    student_model: torch.nn.Module,
    teacher_model: Optional[torch.nn.Module],
    probe_batches: Sequence[Dict[str, torch.Tensor]],
    *,
    objective: DistillationObjective = "fkl",
    temperature: float = 1.0,
    skew_beta: float = 0.1,
    chunk_size: int = 512,
) -> Dict[str, float]:
    """
    Evaluate validation CE, validation KD, and Token-level Debiased Linear CKA on a held-out probe set.

    Normal training steps leave `output_hidden_states=False` to save ~20% activation memory;
    only this periodic probe enables `output_hidden_states=True`.
    """
    was_training = student_model.training
    student_model.eval()
    device = next(student_model.parameters()).device

    total_ce = 0.0
    total_kd = 0.0
    total_tokens = 0
    layer_x: Dict[int, List[torch.Tensor]] = {}
    layer_y: Dict[int, List[torch.Tensor]] = {}
    layer_pairs: Optional[List[Tuple[int, int]]] = None

    for batch in probe_batches:
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        labels = b["labels"]
        s_in = prepare_teacher_inputs(b)
        s_out = student_model(**s_in, output_hidden_states=(teacher_model is not None), return_dict=True)
        t_logits = None
        t_out = None
        if teacher_model is not None:
            t_out = teacher_model(**s_in, output_hidden_states=True, return_dict=True)
            t_logits = t_out.logits

        loss_out = compute_chunked_kd_loss(
            s_out.logits,
            labels,
            teacher_logits=t_logits,
            objective=objective,
            kd_ratio=1.0 if teacher_model is not None else 0.0,
            temperature=temperature,
            skew_beta=skew_beta,
            chunk_size=chunk_size,
        )
        total_ce += float(loss_out.ce_sum.item())
        total_kd += float(loss_out.kd_sum.item())
        total_tokens += loss_out.valid_tokens

        if teacher_model is not None and s_out.hidden_states is not None and t_out is not None and t_out.hidden_states is not None:
            if layer_pairs is None:
                layer_pairs = map_relative_layers(len(s_out.hidden_states) - 1, len(t_out.hidden_states) - 1)
            for s_idx, t_idx in layer_pairs:
                x_tok, _ = extract_valid_token_hidden_states(s_out.hidden_states[s_idx], labels)
                y_tok, _ = extract_valid_token_hidden_states(t_out.hidden_states[t_idx], labels)
                if x_tok.numel() > 0:
                    layer_x.setdefault(s_idx, []).append(x_tok.cpu())
                    layer_y.setdefault(s_idx, []).append(y_tok.cpu())

    if was_training:
        student_model.train()

    metrics: Dict[str, float] = {
        "probe/valid_tokens": float(total_tokens),
        "probe/ce": total_ce / max(total_tokens, 1),
        "probe/kd": total_kd / max(total_tokens, 1),
    }
    cka_scores: List[float] = []
    if layer_pairs:
        for s_idx, t_idx in layer_pairs:
            if s_idx in layer_x:
                X = torch.cat(layer_x[s_idx], dim=0)
                Y = torch.cat(layer_y[s_idx], dim=0)
                val = float(debiased_linear_cka(X, Y).item())
                metrics[f"probe/cka_s{s_idx}_t{t_idx}"] = val
                if math.isfinite(val):
                    cka_scores.append(val)
    metrics["probe/cka_mean"] = sum(cka_scores) / len(cka_scores) if cka_scores else float("nan")
    return metrics


@dataclass
class TrainKDConfig:
    """Explicit, reproducible training configuration for `neo_modern.train_kd`."""

    student_model: str
    dataset_jsonl: str
    output_dir: str
    teacher_model: Optional[str] = None
    probe_jsonl: Optional[str] = None
    export_dir: Optional[str] = None
    wise_ft_lambdas: str = "1.0"
    parameterization: ParameterizationMode = "lora"
    scaling_rule: ScalingRule = "alpha_2r"
    lora_rank: int = 64
    ref_rank: int = 64
    ref_scaling: float = 2.0
    loraplus_lr_ratio: Optional[float] = None
    objective: DistillationObjective = "skl"
    kd_ratio: float = 0.5
    temperature: float = 1.0
    skew_beta: float = 0.1
    on_policy_prob: float = 0.0
    on_policy_max_new_tokens: int = 512
    chunk_size: int = 512
    cutoff_len: int = 2048
    truncation_policy: TruncationPolicy = "drop"
    per_device_batch_size: int = 1
    grad_accum_steps: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    num_epochs: float = 1.0
    warmup_ratio: float = 0.1
    seed: int = 42
    eval_probe_every: int = 50
    attn_implementation: str = "sdpa"
    bf16: bool = True
    gradient_checkpointing: bool = True


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _count_step_valid_tokens(micro_batches: Sequence[Dict[str, torch.Tensor]], device: torch.device) -> torch.Tensor:
    """Count exact shifted valid tokens across all micro-batches in an optimizer step (and all DDP ranks)."""
    local_count = 0
    for mb in micro_batches:
        lbl = mb["labels"]
        if lbl.size(1) >= 2:
            local_count += int(lbl[:, 1:].ne(-100).sum().item())
    t = torch.tensor(float(local_count), dtype=torch.float32, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def run_training(cfg: TrainKDConfig) -> Dict[str, Any]:
    """Execute end-to-end modern distillation run (requires `transformers` and optional `peft`)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    _set_seed(cfg.seed)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_dist = world_size > 1
    if is_dist and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    is_main = local_rank == 0

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (cfg.bf16 and torch.cuda.is_available()) else torch.float32

    out_dir = Path(cfg.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "train_kd_config.json", "w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, indent=2)

    tokenizer = AutoTokenizer.from_pretrained(cfg.student_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _load_jsonl(path: str) -> List[Dict[str, str]]:
        rows = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    raw_train = _load_jsonl(cfg.dataset_jsonl)
    train_items, integrity = tokenize_and_validate_sft_examples(
        raw_train, tokenizer, cutoff_len=cfg.cutoff_len, truncation_policy=cfg.truncation_policy
    )
    if is_main:
        with open(out_dir / "dataset_integrity.json", "w", encoding="utf-8") as f:
            json.dump(asdict(integrity), f, indent=2)

    probe_batches: List[Dict[str, torch.Tensor]] = []
    if cfg.probe_jsonl:
        raw_probe = _load_jsonl(cfg.probe_jsonl)
        probe_items, _ = tokenize_and_validate_sft_examples(
            raw_probe, tokenizer, cutoff_len=cfg.cutoff_len, truncation_policy="drop"
        )
        for i in range(0, len(probe_items), max(1, cfg.per_device_batch_size)):
            probe_batches.append(
                collate_distill_batch(probe_items[i : i + cfg.per_device_batch_size], tokenizer.pad_token_id)
            )

    student = AutoModelForCausalLM.from_pretrained(
        cfg.student_model,
        torch_dtype=dtype,
        attn_implementation=cfg.attn_implementation,
    ).to(device)
    if cfg.gradient_checkpointing and hasattr(student, "gradient_checkpointing_enable"):
        student.config.use_cache = False
        student.gradient_checkpointing_enable()

    spec = LoRAScalingSpec(
        rule=cfg.scaling_rule,
        rank=cfg.lora_rank,
        ref_rank=cfg.ref_rank,
        ref_scaling=cfg.ref_scaling,
        use_dora=(cfg.parameterization == "dora"),
    )
    student = apply_parameterization(student, mode=cfg.parameterization, spec=spec)
    student.train()

    teacher = None
    if cfg.teacher_model and cfg.objective != "ce" and cfg.kd_ratio > 0.0:
        teacher = AutoModelForCausalLM.from_pretrained(
            cfg.teacher_model,
            torch_dtype=dtype,
            attn_implementation=cfg.attn_implementation,
        ).to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    dataset = JsonlDistillDataset(train_items)
    sampler = DistributedSampler(dataset, shuffle=True, seed=cfg.seed) if is_dist else None
    loader = DataLoader(
        dataset,
        batch_size=cfg.per_device_batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=lambda fs: collate_distill_batch(fs, tokenizer.pad_token_id),
    )

    param_groups = build_optimizer_param_groups(
        student,
        base_lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        loraplus_lr_ratio=cfg.loraplus_lr_ratio,
    )
    optimizer = torch.optim.AdamW(param_groups)
    steps_per_epoch = max(1, math.ceil(len(loader) / cfg.grad_accum_steps))
    total_steps = max(1, int(math.ceil(steps_per_epoch * cfg.num_epochs)))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * cfg.warmup_ratio), num_training_steps=total_steps
    )

    if is_dist:
        student = torch.nn.parallel.DistributedDataParallel(student, device_ids=[local_rank] if torch.cuda.is_available() else None)

    metrics_log_path = out_dir / "train_metrics.jsonl"
    global_step = 0
    total_epochs = int(math.ceil(cfg.num_epochs))

    for epoch in range(total_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        micro_buffer: List[Dict[str, torch.Tensor]] = []
        for batch in loader:
            micro_buffer.append(batch)
            if len(micro_buffer) < cfg.grad_accum_steps:
                continue

            global_step += 1
            if global_step > total_steps:
                break

            # Optional on-policy student rollout GKD
            processed_buffer: List[Dict[str, torch.Tensor]] = []
            for mb in micro_buffer:
                mb_dev = {k: v.to(device) if torch.is_tensor(v) else v for k, v in mb.items()}
                if cfg.on_policy_prob > 0.0 and random.random() < cfg.on_policy_prob:
                    base_stu = student.module if hasattr(student, "module") else student
                    new_ids, new_mask, new_lbl = build_on_policy_rollout_batch(
                        base_stu,
                        mb_dev["input_ids"],
                        mb_dev["labels"],
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                        max_new_tokens=cfg.on_policy_max_new_tokens,
                    )
                    mb_dev = {"input_ids": new_ids, "attention_mask": new_mask, "labels": new_lbl}
                processed_buffer.append(mb_dev)

            total_step_tokens = _count_step_valid_tokens(processed_buffer, device)
            # In DDP, gradients are averaged across world_size, so multiply per-rank contribution by world_size
            denom = total_step_tokens / float(world_size) if is_dist else total_step_tokens

            optimizer.zero_grad(set_to_none=True)
            step_ce = 0.0
            step_kd = 0.0

            for mb_idx, mb_dev in enumerate(processed_buffer):
                labels = mb_dev["labels"]
                stu_inputs = prepare_teacher_inputs(mb_dev)
                stu_out = student(**stu_inputs, output_hidden_states=False, return_dict=True)

                if "teacher_topk_indices" in mb_dev:
                    loss_out = compute_offline_topk_kd_loss(
                        stu_out.logits,
                        labels,
                        mb_dev["teacher_topk_indices"],
                        mb_dev["teacher_topk_logprobs"],
                        mb_dev.get("teacher_tail_logprob"),
                        objective=cfg.objective if cfg.objective in ("fkl", "rkl", "skl", "srkl") else "fkl",
                        kd_ratio=cfg.kd_ratio,
                        temperature=cfg.temperature,
                        skew_beta=cfg.skew_beta,
                        chunk_size=cfg.chunk_size,
                        total_valid_tokens_in_step=denom,
                    )
                else:
                    t_logits = None
                    if teacher is not None:
                        with torch.no_grad():
                            t_logits = teacher(**stu_inputs, output_hidden_states=False, return_dict=True).logits
                    loss_out = compute_chunked_kd_loss(
                        stu_out.logits,
                        labels,
                        teacher_logits=t_logits,
                        objective=cfg.objective,
                        kd_ratio=cfg.kd_ratio,
                        temperature=cfg.temperature,
                        skew_beta=cfg.skew_beta,
                        chunk_size=cfg.chunk_size,
                        total_valid_tokens_in_step=denom,
                    )

                loss_out.loss.backward()
                step_ce += float(loss_out.ce_sum.item())
                step_kd += float(loss_out.kd_sum.item())

            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            micro_buffer.clear()

            if is_main:
                tok_f = max(float(total_step_tokens.item()), 1.0)
                rec: Dict[str, Any] = {
                    "step": global_step,
                    "lr": scheduler.get_last_lr()[0],
                    "train/ce": step_ce / tok_f,
                    "train/kd": step_kd / tok_f,
                    "train/valid_tokens": float(total_step_tokens.item()),
                }
                if probe_batches and (global_step % cfg.eval_probe_every == 0 or global_step == total_steps):
                    base_stu = student.module if hasattr(student, "module") else student
                    rec.update(
                        evaluate_heldout_probe(
                            base_stu,
                            teacher,
                            probe_batches,
                            objective=cfg.objective,
                            temperature=cfg.temperature,
                            skew_beta=cfg.skew_beta,
                            chunk_size=cfg.chunk_size,
                        )
                    )
                with open(metrics_log_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")

    if is_main and cfg.export_dir:
        base_stu = student.module if hasattr(student, "module") else student
        lambdas = [float(x.strip()) for x in cfg.wise_ft_lambdas.split(",") if x.strip()]
        if cfg.parameterization in ("lora", "rslora", "fixed_alpha", "dora"):
            deltas = extract_lora_deltas_fp32(base_stu)
            clean_base = AutoModelForCausalLM.from_pretrained(cfg.student_model, torch_dtype=torch.float32)
            for lam in lambdas:
                target = Path(cfg.export_dir) if len(lambdas) == 1 else Path(f"{cfg.export_dir}_lam{lam:g}")
                export_wise_ft_model(
                    clean_base,
                    target,
                    delta_state_dict=deltas,
                    lam=lam,
                    out_dtype=dtype,
                    tokenizer=tokenizer,
                )
        else:
            tuned_sd = {k: v.detach().cpu() for k, v in base_stu.state_dict().items()}
            clean_base = AutoModelForCausalLM.from_pretrained(cfg.student_model, torch_dtype=torch.float32)
            for lam in lambdas:
                target = Path(cfg.export_dir) if len(lambdas) == 1 else Path(f"{cfg.export_dir}_lam{lam:g}")
                export_wise_ft_model(
                    clean_base,
                    target,
                    tuned_state_dict=tuned_sd,
                    lam=lam,
                    out_dtype=dtype,
                    tokenizer=tokenizer,
                )

    return {"steps": global_step, "integrity": asdict(integrity)}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Modern LLM-Neo Distillation Trainer")
    p.add_argument("--student_model", required=True)
    p.add_argument("--dataset_jsonl", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--teacher_model", default=None)
    p.add_argument("--probe_jsonl", default=None)
    p.add_argument("--export_dir", default=None)
    p.add_argument("--wise_ft_lambdas", default="1.0")
    p.add_argument("--parameterization", default="lora", choices=["lora", "rslora", "fixed_alpha", "dora", "same_module_dense", "full"])
    p.add_argument("--scaling_rule", default="alpha_2r", choices=["alpha_2r", "rslora", "fixed_alpha"])
    p.add_argument("--lora_rank", type=int, default=64)
    p.add_argument("--ref_rank", type=int, default=64)
    p.add_argument("--ref_scaling", type=float, default=2.0)
    p.add_argument("--loraplus_lr_ratio", type=float, default=None)
    p.add_argument("--objective", default="skl", choices=["ce", "fkl", "rkl", "skl", "srkl", "jsd"])
    p.add_argument("--kd_ratio", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--skew_beta", type=float, default=0.1)
    p.add_argument("--on_policy_prob", type=float, default=0.0)
    p.add_argument("--on_policy_max_new_tokens", type=int, default=512)
    p.add_argument("--chunk_size", type=int, default=512)
    p.add_argument("--cutoff_len", type=int, default=2048)
    p.add_argument("--truncation_policy", default="drop", choices=["drop", "preserve_eos", "warn_only"])
    p.add_argument("--per_device_batch_size", type=int, default=1)
    p.add_argument("--grad_accum_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--num_epochs", type=float, default=1.0)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_probe_every", type=int, default=50)
    p.add_argument("--attn_implementation", default="sdpa")
    p.add_argument("--no_bf16", action="store_true")
    p.add_argument("--no_gradient_checkpointing", action="store_true")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    cfg = TrainKDConfig(
        student_model=args.student_model,
        dataset_jsonl=args.dataset_jsonl,
        output_dir=args.output_dir,
        teacher_model=args.teacher_model,
        probe_jsonl=args.probe_jsonl,
        export_dir=args.export_dir,
        wise_ft_lambdas=args.wise_ft_lambdas,
        parameterization=args.parameterization,
        scaling_rule=args.scaling_rule,
        lora_rank=args.lora_rank,
        ref_rank=args.ref_rank,
        ref_scaling=args.ref_scaling,
        loraplus_lr_ratio=args.loraplus_lr_ratio,
        objective=args.objective,
        kd_ratio=args.kd_ratio,
        temperature=args.temperature,
        skew_beta=args.skew_beta,
        on_policy_prob=args.on_policy_prob,
        on_policy_max_new_tokens=args.on_policy_max_new_tokens,
        chunk_size=args.chunk_size,
        cutoff_len=args.cutoff_len,
        truncation_policy=args.truncation_policy,
        per_device_batch_size=args.per_device_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_epochs=args.num_epochs,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        eval_probe_every=args.eval_probe_every,
        attn_implementation=args.attn_implementation,
        bf16=not args.no_bf16,
        gradient_checkpointing=not args.no_gradient_checkpointing,
    )
    run_training(cfg)
