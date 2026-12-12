"""Protocol-aware evaluation harness (plain few-shot vs chat), scorers, and paired bootstrap statistics."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import torch

from .probes import HorizonHealthStats, compute_competing_risks_cif, compute_horizon_and_format_health

EvalProtocol = Literal["plain_fewshot", "chat_template"]


@dataclass
class EvalConfig:
    """Explicit evaluation protocol and decoding configuration."""

    protocol: EvalProtocol = "plain_fewshot"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 2048
    stop_sequences: List[str] = field(default_factory=list)
    tensor_parallel_size: int = 1
    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.85


def format_prompt_for_protocol(
    question: str,
    protocol: EvalProtocol,
    *,
    fewshot_prefix: str = "",
    tokenizer: Any = None,
    system_prompt: Optional[str] = None,
) -> str:
    """Strictly separate plain-text few-shot prompts (fair for Base Orig) from chat-template prompts."""
    if protocol == "plain_fewshot":
        return f"{fewshot_prefix}{question}" if fewshot_prefix else question

    if protocol == "chat_template":
        if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
            raise ValueError("tokenizer with `apply_chat_template` is required for `chat_template` protocol.")
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": f"{fewshot_prefix}{question}" if fewshot_prefix else question})
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    raise ValueError(f"Unknown eval protocol: {protocol}")


def _strip_trailing_punct(val: str) -> str:
    return val.strip().rstrip(".,;:")


def normalize_numeric_str(val: Optional[str]) -> Optional[str]:
    """Normalize numeric strings such as '42.00' or '1,234.' to canonical form for comparison."""
    if val is None:
        return None
    s = _strip_trailing_punct(val).replace(",", "")
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s):
        f = float(s)
        if math.isfinite(f):
            if abs(f - round(f)) < 1e-9:
                return str(int(round(f)))
            return f"{f:g}"
    return s


def extract_gsm8k_answer(text: str) -> Optional[str]:
    """Extract final answer from the LAST `#### <ans>` marker (supporting fractions/decimals) or last number."""
    matches = re.findall(r"####\s*([^\n]+)", text)
    if matches:
        last = _strip_trailing_punct(matches[-1])
        m_num = re.match(r"^([-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)", last)
        if m_num:
            return normalize_numeric_str(m_num.group(1)) if "/" not in m_num.group(1) else m_num.group(1)
        return last
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return normalize_numeric_str(nums[-1]) if nums else None


def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract balanced `\\boxed{...}` content from math generations."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for pos in range(start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return text[start:pos].strip()
            depth -= 1
    return None


def extract_mcq_choice(text: str, choices: Sequence[str] = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J")) -> Optional[str]:
    """
    Extract explicit multiple-choice option letter (case-sensitive on option letters).

    Avoids false positives like 'I think...' or 'A good...' by taking the LAST explicit answer pattern,
    falling back only to standalone option lines `^\\(?[A-J]\\)?$`.
    """
    c_cls = "".join(choices)
    explicit_matches = re.findall(
        rf"(?:[Aa]nswer(?:\s+is)?\s*:?\s*|\b[Cc]hoice\s*:?\s*)\(?([{c_cls}])\)?(?=\b|[\s.,;]|$)",
        text,
    )
    if explicit_matches:
        return explicit_matches[-1]
    standalone_matches = re.findall(rf"^\s*\(?([{c_cls}])\)?\.?\s*$", text, flags=re.MULTILINE)
    if standalone_matches:
        return standalone_matches[-1]
    return None


def paired_bootstrap_diff(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    num_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
    ids_a: Optional[Sequence[Any]] = None,
    ids_b: Optional[Sequence[Any]] = None,
) -> Dict[str, float]:
    """
    Compute paired bootstrap confidence interval & smooth two-sided p-value for mean(scores_a) - mean(scores_b).
    """
    if ids_a is not None or ids_b is not None:
        if ids_a is None or ids_b is None or list(ids_a) != list(ids_b):
            raise ValueError("Paired problem IDs `ids_a` and `ids_b` must match identically.")
    if len(scores_a) != len(scores_b):
        raise ValueError(f"Paired items must match in length: {len(scores_a)} vs {len(scores_b)}")
    n = len(scores_a)
    if n == 0:
        return {"mean_a": 0.0, "mean_b": 0.0, "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    if num_resamples <= 0:
        raise ValueError(f"num_resamples must be > 0, got {num_resamples}")

    a = torch.tensor(scores_a, dtype=torch.float64)
    b = torch.tensor(scores_b, dtype=torch.float64)
    d = a - b
    obs_diff = float(d.mean().item())

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    idx = torch.randint(0, n, (num_resamples, n), generator=gen)
    boot_diffs = d[idx].mean(dim=1)
    ci_low = float(torch.quantile(boot_diffs, alpha / 2.0).item())
    ci_high = float(torch.quantile(boot_diffs, 1.0 - alpha / 2.0).item())

    d_null = d - obs_diff
    null_diffs = d_null[idx].mean(dim=1)
    hits = int((torch.abs(null_diffs) >= abs(obs_diff) - 1e-12).sum().item())
    p_val = float(hits + 1) / float(num_resamples + 1)

    return {
        "mean_a": float(a.mean().item()),
        "mean_b": float(b.mean().item()),
        "diff": obs_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_val,
    }


def spearman_rank_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation with average-rank tie handling, returning NaN on non-finite inputs."""
    if len(x) != len(y) or len(x) < 2:
        return float("nan")
    if any(not math.isfinite(float(v)) for v in x) or any(not math.isfinite(float(v)) for v in y):
        return float("nan")

    def _rankdata(vals: Sequence[float]) -> torch.Tensor:
        indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(indexed):
            j = i
            while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_rank
            i = j + 1
        return torch.tensor(ranks, dtype=torch.float64)

    rx = _rankdata(x)
    ry = _rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = torch.sqrt((rx * rx).sum() * (ry * ry).sum())
    if denom <= 1e-12:
        return float("nan")
    return float(((rx * ry).sum() / denom).item())


def topk_hit_rate(predicted_scores: Sequence[float], true_scores: Sequence[float], k: int = 3) -> float:
    """Fraction of top-k predicted configurations inside true top-k (rejects NaN/Inf inputs)."""
    if len(predicted_scores) != len(true_scores) or k <= 0 or len(predicted_scores) == 0:
        return float("nan")
    if any(not math.isfinite(float(v)) for v in predicted_scores) or any(not math.isfinite(float(v)) for v in true_scores):
        return float("nan")
    k_eff = min(k, len(predicted_scores))
    pred_top = set(sorted(range(len(predicted_scores)), key=lambda i: predicted_scores[i], reverse=True)[:k_eff])
    true_top = set(sorted(range(len(true_scores)), key=lambda i: true_scores[i], reverse=True)[:k_eff])
    return len(pred_top & true_top) / float(k_eff)


@torch.no_grad()
def score_mcq_loglikelihood(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    choices: Sequence[str],
    *,
    length_normalize: bool = True,
) -> Tuple[int, List[float]]:
    """
    Compute conditional log-likelihood (or length-normalized log-prob) for MMLU / ARC-C multiple choice.
    """
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    scores: List[float] = []
    for ch in choices:
        ch_ids = tokenizer.encode(ch, add_special_tokens=False)
        full_ids = torch.tensor([prompt_ids + ch_ids], dtype=torch.long, device=device)
        out = model(input_ids=full_ids, return_dict=True)
        log_probs = torch.log_softmax(out.logits[:, :-1, :].float(), dim=-1)
        start = max(len(prompt_ids) - 1, 0)
        end = start + len(ch_ids)
        tok_lps = log_probs[0, start:end].gather(-1, torch.tensor(ch_ids, device=device).unsqueeze(-1)).squeeze(-1)
        val = float(tok_lps.mean().item()) if length_normalize else float(tok_lps.sum().item())
        scores.append(val)
    best_idx = max(range(len(scores)), key=lambda i: scores[i])
    return best_idx, scores


def run_vllm_eval(
    model_path: str,
    items: Sequence[Dict[str, Any]],
    cfg: EvalConfig,
    *,
    extractor: Callable[[str], Optional[str]] = extract_gsm8k_answer,
    fewshot_prefix: str = "",
    system_prompt: Optional[str] = None,
    cif_budgets: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Evaluate an exported BF16 merged model using native vLLM with double-BOS avoidance and CIF reporting.
    """
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams  # type: ignore

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    prompts = [
        format_prompt_for_protocol(
            item["question"],
            cfg.protocol,
            fewshot_prefix=fewshot_prefix,
            tokenizer=tokenizer,
            system_prompt=system_prompt,
        )
        for item in items
    ]
    # Avoid duplicate BOS when apply_chat_template already emits BOS
    if cfg.protocol == "chat_template":
        prompt_inputs: Any = [{"prompt_token_ids": tokenizer.encode(p, add_special_tokens=False)} for p in prompts]
    else:
        prompt_inputs = prompts

    llm = LLM(
        model=model_path,
        dtype=cfg.dtype,
        tensor_parallel_size=cfg.tensor_parallel_size,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
    )
    sampling = SamplingParams(
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        max_tokens=cfg.max_tokens,
        stop=cfg.stop_sequences or None,
    )
    outputs = llm.generate(prompt_inputs, sampling)

    records: List[Dict[str, Any]] = []
    correct_flags: List[float] = []
    for item, out in zip(items, outputs):
        comp = out.outputs[0]
        text = comp.text
        parsed = extractor(text)
        gold_raw = str(item["answer"]).strip()
        gold_norm = normalize_numeric_str(gold_raw)
        parsed_norm = normalize_numeric_str(parsed)
        is_ok = 1.0 if (parsed_norm is not None and gold_norm is not None and parsed_norm == gold_norm) else 0.0
        correct_flags.append(is_ok)
        records.append(
            {
                "id": item.get("id"),
                "text": text,
                "num_tokens": len(comp.token_ids),
                "finish_reason": comp.finish_reason,
                "stop_reason": getattr(comp, "stop_reason", None),
                "parsed_answer": parsed,
                "gold": gold_raw,
                "correct": is_ok,
            }
        )

    health: HorizonHealthStats = compute_horizon_and_format_health(records)
    summary: Dict[str, Any] = {
        "protocol": cfg.protocol,
        "accuracy": sum(correct_flags) / max(len(correct_flags), 1),
        "n_items": len(correct_flags),
        "eos_stop_rate": health.eos_stop_rate,
        "max_tokens_truncation_rate": health.max_tokens_truncation_rate,
        "parse_failure_rate": health.parse_failure_rate,
        "repetition_loop_rate": health.repetition_loop_rate,
        "empty_rate": health.empty_rate,
        "length_mean": health.length_mean,
        "length_p90": health.length_p90,
    }
    if cif_budgets:
        valid_budgets = [b for b in cif_budgets if b <= cfg.max_tokens]
        summary["cif"] = compute_competing_risks_cif(records, valid_budgets, max_observed_budget=cfg.max_tokens)
    return summary, records
