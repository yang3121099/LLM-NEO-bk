"""Protocol-aware evaluation harness (plain few-shot vs chat), scorers, and paired bootstrap statistics."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import torch

from .probes import HorizonHealthStats, compute_competing_risks_cif, compute_horizon_and_format_health

EVAL_HARNESS_VERSION = "neo_modern_eval_v2.0"

EvalProtocol = Literal["plain_fewshot", "chat_template"]
_GROUPED_SCALAR_RE = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?")


def compute_core6_eval_protocol_hash(
    code_eval_protocol: str = "P0_default",
    *,
    stop_sequences: Optional[Sequence[str]] = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> str:
    """
    Compute SHA-256 fingerprint over ONLY the 6 core benchmarks (MMLU, ARC-C, GSM8K, MATH-500,
    HumanEval+, MBPP+), decoding params, and `code_eval_protocol`, independent of ZebraLogic inclusion.
    """
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in ("eval_harness.py", "data_pipeline.py"):
        fpath = here / fname
        if fpath.exists():
            h.update(fname.encode("utf-8"))
            h.update(fpath.read_bytes())
    cfg_payload = (
        f"{EVAL_HARNESS_VERSION}|core6|{code_eval_protocol}|"
        f"max_tokens={int(max_tokens)}|temp={float(temperature):.6g}|top_p={float(top_p):.6g}|"
        f"stops={list(stop_sequences or ())}"
    )
    h.update(cfg_payload.encode("utf-8"))
    return h.hexdigest()


def compute_zebralogic_eval_hash(
    *,
    include_zebralogic: bool = True,
    zebralogic_sha256: Optional[str] = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> Optional[str]:
    """Compute SHA-256 fingerprint for ZebraLogic-CSP-500 evaluator + asset hash (None when omitted)."""
    if not include_zebralogic:
        return None
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    z_path = here / "zebralogic_csp.py"
    if z_path.exists():
        h.update(b"zebralogic_csp.py")
        h.update(z_path.read_bytes())
    cfg_payload = (
        f"{EVAL_HARNESS_VERSION}|zebralogic|zl_sha={zebralogic_sha256 or ''}|"
        f"max_tokens={int(max_tokens)}|temp={float(temperature):.6g}|top_p={float(top_p):.6g}"
    )
    h.update(cfg_payload.encode("utf-8"))
    return h.hexdigest()


def compute_eval_protocol_hash(
    code_eval_protocol: str = "P0_default",
    *,
    include_zebralogic: bool = False,
    zebralogic_sha256: Optional[str] = None,
    stop_sequences: Optional[Sequence[str]] = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> str:
    """Compute full-suite SHA-256 fingerprint combining `core6_eval_hash` and optional `zebralogic_eval_hash`."""
    core6 = compute_core6_eval_protocol_hash(
        code_eval_protocol=code_eval_protocol,
        stop_sequences=stop_sequences,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    zl_h = compute_zebralogic_eval_hash(
        include_zebralogic=include_zebralogic,
        zebralogic_sha256=zebralogic_sha256,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    h = hashlib.sha256()
    h.update(f"core6={core6}|zl={int(include_zebralogic)}|zl_h={zl_h or ''}".encode("utf-8"))
    return h.hexdigest()


_MODEL_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt")
_MODEL_CONFIG_NAMES = ("config.json", "adapter_config.json")


def compute_model_dir_weights_sha256(model_dir_or_id: str | Path) -> str:
    """
    Compute deterministic streaming SHA-256 over actual model weight/config artifacts:
      - If `model_dir_or_id` is a file: hashes filename, size, and raw bytes.
      - If it is a directory containing `.safetensors / .bin / .pt / config.json / adapter_config.json`:
        streams sorted relative paths + sizes + bytes.
      - If it is an empty test mock directory without weight/config files: returns constant `empty_model_dir` hash.
      - If it does not exist locally (e.g. HF Hub repo ID): hashes `"hf_repo:" + str(model_dir_or_id)`.
    """
    p = Path(model_dir_or_id)
    h = hashlib.sha256()
    if p.is_file():
        h.update(f"file:{p.name}:{p.stat().st_size}\0".encode("utf-8"))
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    if p.is_dir():
        matched: List[Tuple[str, Path]] = []
        for f in p.rglob("*"):
            if not f.is_file():
                continue
            if f.suffix.lower() in _MODEL_WEIGHT_SUFFIXES or f.name in _MODEL_CONFIG_NAMES:
                matched.append((f.relative_to(p).as_posix(), f))
        if not matched:
            h.update(b"empty_model_dir")
            return h.hexdigest()
        matched.sort(key=lambda kv: kv[0])
        for rel_pos, f in matched:
            st = f.stat()
            h.update(f"{rel_pos}\0{st.st_size}\0".encode("utf-8"))
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
        return h.hexdigest()

    h.update(f"hf_repo:{model_dir_or_id}".encode("utf-8"))
    return h.hexdigest()


def strip_thousands_commas(text: str) -> str:
    """
    Strip commas ONLY on well-formed standalone thousands-grouped scalars (`1,000`, `-1,234,567.89`).
    Preserves ordered pairs/tuples like `(1,234)` and `(1, 23)` and non-grouped `1234,567`.
    """
    s = text.strip()
    if _GROUPED_SCALAR_RE.fullmatch(s):
        return s.replace(",", "")
    return s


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
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    raise ValueError(f"Unknown eval protocol: {protocol}")


def _strip_trailing_punct(val: str) -> str:
    return val.strip().rstrip(".,;:")


def normalize_numeric_str(val: Optional[str]) -> Optional[str]:
    """Normalize numeric strings such as '42.00' or '1,234.' to canonical form without breaking tuples."""
    if val is None:
        return None
    s = strip_thousands_commas(_strip_trailing_punct(val))
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s):
        f = float(s)
        if math.isfinite(f):
            if abs(f - round(f)) < 1e-12:
                return str(int(round(f)))
            return f"{f:.12g}"
    return s


def _unwrap_latex_cmd(expr: str, cmd: str) -> str:
    """Replace `\\cmd{inner}` with `inner`, supporting nested braces."""
    token = f"\\{cmd}{{"
    while token in expr:
        idx = expr.find(token)
        start = idx + len(token)
        depth = 0
        end = -1
        for pos in range(start, len(expr)):
            if expr[pos] == "{":
                depth += 1
            elif expr[pos] == "}":
                if depth == 0:
                    end = pos
                    break
                depth -= 1
        if end == -1:
            break
        expr = expr[:idx] + expr[start:end] + expr[end + 1 :]
    return expr


def _replace_latex_frac_with_slash(expr: str) -> str:
    """Convert `\\frac{a}{b}` (and `\\frac12`) to `a/b` or `(a)/(b)` cleanly."""
    # Expand shorthand \frac12 -> \frac{1}{2}
    expr = re.sub(r"\\frac\s*([0-9])\s*([0-9])", r"\\frac{\1}{\2}", expr)
    while "\\frac{" in expr:
        idx = expr.find("\\frac{")
        # parse numerator
        pos = idx + len("\\frac{")
        depth = 0
        num_end = -1
        for p in range(pos, len(expr)):
            if expr[p] == "{":
                depth += 1
            elif expr[p] == "}":
                if depth == 0:
                    num_end = p
                    break
                depth -= 1
        if num_end == -1:
            break
        num = expr[pos:num_end].strip()
        # skip spaces before denominator brace
        den_start = num_end + 1
        while den_start < len(expr) and expr[den_start].isspace():
            den_start += 1
        if den_start >= len(expr) or expr[den_start] != "{":
            break
        depth = 0
        den_end = -1
        for p in range(den_start + 1, len(expr)):
            if expr[p] == "{":
                depth += 1
            elif expr[p] == "}":
                if depth == 0:
                    den_end = p
                    break
                depth -= 1
        if den_end == -1:
            break
        den = expr[den_start + 1 : den_end].strip()
        rep = f"{num}/{den}" if (re.fullmatch(r"[-+]?[A-Za-z0-9.]+", num) and re.fullmatch(r"[-+]?[A-Za-z0-9.]+", den)) else f"({num})/({den})"
        expr = expr[:idx] + rep + expr[den_end + 1 :]
    return expr


def normalize_math_answer(val: Optional[str]) -> Optional[str]:
    """
    Normalize MATH-500 / LaTeX answers: strips `$`, `\\left`/`\\right`, `\\text{...}`,
    normalizes `\\dfrac`/`\\tfrac` -> `\\frac`, `\\frac{a}{b}` <-> `a/b`, and canonicalizes
    rational/decimal equivalence (e.g., `\\dfrac{1}{2}` == `0.5` == `\\frac{ 1 }{ 2 }`).
    """
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    s = s.strip("$").strip()
    s = _strip_trailing_punct(s)
    for noise in ("\\left", "\\right", "\\displaystyle", "\\,", "\\!", "\\;", "\\:"):
        s = s.replace(noise, "")
    for cmd in ("text", "mathrm", "mbox", "mathbf", "textbf"):
        s = _unwrap_latex_cmd(s, cmd)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\frac\s+\{", r"\\frac{", s)
    s = _replace_latex_frac_with_slash(s)
    s = strip_thousands_commas(s).replace(" ", "")
    if not s:
        return None
    if "/" in s and s.count("/") == 1:
        num_p, den_p = s.split("/", 1)
        num_c, den_c = strip_thousands_commas(num_p), strip_thousands_commas(den_p)
        s = f"{num_c}/{den_c}"
    # Numeric / rational equivalence check
    if re.fullmatch(r"[-+]?\d+/\d+", s):
        try:
            frac = Fraction(s)
            f = float(frac)
            if math.isfinite(f):
                if abs(f - round(f)) < 1e-12:
                    return str(int(round(f)))
                return f"{f:.12g}"
        except ZeroDivisionError:
            return s
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s):
        f = float(s)
        if math.isfinite(f):
            if abs(f - round(f)) < 1e-12:
                return str(int(round(f)))
            return f"{f:.12g}"
    return s


GSM8K_FEWSHOT_PREFIX = (
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?\n"
    "Answer: Natalia sold 48/2 = 24 clips in May. Natalia sold 48+24 = 72 clips altogether in April and May. #### 72\n\n"
    "Question: Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?\n"
    "Answer: Weng earns 12/60 = $0.2 per minute. Working 50 minutes, she earned 0.2 x 50 = $10. #### 10\n\n"
    "Question: Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?\n"
    "Answer: In the beginning, Betty has only 100 / 2 = $50. Betty's grandparents gave her 15 * 2 = $30. This means, Betty needs 100 - 50 - 30 - 15 = $5 more. #### 5\n\n"
    "Question: Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of the remaining pages tomorrow, how many pages should she read?\n"
    "Answer: Maila read 12 x 2 = 24 pages today. So she was able to read a total of 12 + 24 = 36 pages since yesterday. There are 120 - 36 = 84 pages left to be read. Since she wants to read half of the remaining pages tomorrow, then she should read 84 / 2 = 42 pages. #### 42\n\n"
)

MATH_FEWSHOT_PREFIX = (
    "Problem:\nFind the domain of the expression $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.\n"
    "Solution:\nThe expressions inside each square root must be non-negative. Therefore, $x - 2 \\ge 0$ so $x \\ge 2$, and $5 - x \\ge 0$ so $x \\le 5$. "
    "Also, the denominator cannot be zero, so $5 - x > 0$, giving $x < 5$. Therefore, the domain is $[2, 5)$. The final answer is $\\boxed{[2,5)}$.\n\n"
    "Problem:\nIf $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12$, then find $\\det (\\mathbf{A} \\mathbf{B})$.\n"
    "Solution:\nWe have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (2)(12) = 24$. The final answer is $\\boxed{24}$.\n\n"
    "Problem:\nTerrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times must Terrell lift them in order to lift the same total weight?\n"
    "Solution:\nIf Terrell lifts two 20-pound weights 12 times, he lifts a total of $2 \\cdot 12 \\cdot 20 = 480$ pounds. With two 15-pound weights, he lifts $2 \\cdot 15 \\cdot n = 30n$ pounds. "
    "Setting $30n = 480$ gives $n = 16$. The final answer is $\\boxed{16}$.\n\n"
    "Problem:\nCompute $\\frac{1}{2} + \\frac{1}{3}$.\n"
    "Solution:\nFinding a common denominator of 6, we get $\\frac{3}{6} + \\frac{2}{6} = \\frac{5}{6}$. The final answer is $\\boxed{\\frac{5}{6}}$.\n\n"
)


def format_mcq_prompt(question: str) -> str:
    """Format MMLU / ARC-Challenge prompts with standard `Question: ...\\nAnswer:` suffix."""
    q = question.strip()
    if re.search(r"(?:^|\n)Answer:\s*$", q):
        return q
    if not q.startswith("Question:"):
        q = f"Question: {q}"
    return f"{q}\nAnswer:"


def format_gsm8k_prompt(question: str, protocol: EvalProtocol, tokenizer: Any = None, system_prompt: Optional[str] = None) -> str:
    q = f"Question: {question.strip()}\nAnswer:"
    if protocol == "plain_fewshot":
        return f"{GSM8K_FEWSHOT_PREFIX}{q}"
    return format_prompt_for_protocol(question.strip(), protocol, tokenizer=tokenizer, system_prompt=system_prompt)


def format_math_prompt(question: str, protocol: EvalProtocol, tokenizer: Any = None, system_prompt: Optional[str] = None) -> str:
    q = f"Problem:\n{question.strip()}\nSolution:\n"
    if protocol == "plain_fewshot":
        return f"{MATH_FEWSHOT_PREFIX}{q}"
    return format_prompt_for_protocol(question.strip(), protocol, tokenizer=tokenizer, system_prompt=system_prompt)


def extract_gsm8k_answer(text: str) -> Optional[str]:
    """Extract final answer from the LAST `#### <ans>` marker (supporting `$72`, `**72**`, fractions/decimals) or last number."""
    matches = re.findall(r"####\s*([^\n]+)", text)
    if matches:
        last = _strip_trailing_punct(matches[-1])
        cleaned = re.sub(r"^[\s$*\\]+", "", last).rstrip("*$ ")
        m_num = re.match(r"^([-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?)", cleaned)
        if m_num:
            raw_tok = m_num.group(1)
            return normalize_numeric_str(raw_tok) if "/" not in raw_tok else raw_tok
        m_plain = re.match(r"^([-+]?\d+(?:\.\d+)?(?:/\d+)?)", cleaned)
        if m_plain:
            raw_tok = m_plain.group(1)
            return normalize_numeric_str(raw_tok) if "/" not in raw_tok else raw_tok
        return cleaned or last
    nums = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?|[-+]?\d+(?:\.\d+)?(?:/\d+)?", text)
    if not nums:
        return None
    last_n = nums[-1]
    return normalize_numeric_str(last_n) if "/" not in last_n else last_n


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
    auto_format: bool = True,
) -> Tuple[int, List[float]]:
    """
    Compute conditional log-likelihood (or length-normalized log-prob) for MMLU / ARC-C multiple choice.
    """
    device = next(model.parameters()).device
    formatted = format_mcq_prompt(prompt) if auto_format else prompt
    prompt_ids = tokenizer.encode(formatted, add_special_tokens=True)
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


@torch.no_grad()
def score_mcq_loglikelihood_batch(
    model: torch.nn.Module,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    *,
    batch_size: int = 32,
    length_normalize: bool = True,
    auto_format: bool = True,
) -> List[Tuple[int, List[float]]]:
    """
    Fast left-padded batched MCQ scorer (`batch_size=32`, 1 forward pass per batch when all
    choices are single-token IDs), falling back per-item to `score_mcq_loglikelihood` for
    multi-token choices. Mathematically equivalent to `score_mcq_loglikelihood`.
    """
    if not items:
        return []
    device = next(model.parameters()).device
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0

    results: List[Optional[Tuple[int, List[float]]]] = [None] * len(items)
    single_tok_indices: List[int] = []
    single_tok_prompts: List[List[int]] = []
    single_tok_choice_ids: List[List[int]] = []

    for idx, item in enumerate(items):
        choices = item["choices"]
        ch_encoded = [tokenizer.encode(ch, add_special_tokens=False) for ch in choices]
        if all(len(c) == 1 for c in ch_encoded) and len(ch_encoded) > 0:
            formatted = format_mcq_prompt(str(item["question"])) if auto_format else str(item["question"])
            p_ids = tokenizer.encode(formatted, add_special_tokens=True)
            single_tok_indices.append(idx)
            single_tok_prompts.append(p_ids)
            single_tok_choice_ids.append([c[0] for c in ch_encoded])
        else:
            results[idx] = score_mcq_loglikelihood(
                model,
                tokenizer,
                str(item["question"]),
                choices,
                length_normalize=length_normalize,
                auto_format=auto_format,
            )

    for start in range(0, len(single_tok_indices), max(1, batch_size)):
        end = min(start + max(1, batch_size), len(single_tok_indices))
        b_prompts = single_tok_prompts[start:end]
        max_len = max(len(p) for p in b_prompts)
        bsz = len(b_prompts)
        input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for row_i, p_ids in enumerate(b_prompts):
            n = len(p_ids)
            input_ids[row_i, max_len - n :] = torch.tensor(p_ids, dtype=torch.long, device=device)
            attn_mask[row_i, max_len - n :] = 1
        pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp_min(0)

        try:
            out = model(input_ids=input_ids, attention_mask=attn_mask, position_ids=pos_ids, return_dict=True)
        except TypeError:
            out = model(input_ids=input_ids, attention_mask=attn_mask, return_dict=True)

        last_log_probs = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
        for row_i in range(bsz):
            orig_idx = single_tok_indices[start + row_i]
            c_ids = single_tok_choice_ids[start + row_i]
            scores = [float(last_log_probs[row_i, cid].item()) for cid in c_ids]
            best_idx = max(range(len(scores)), key=lambda i: scores[i])
            results[orig_idx] = (best_idx, scores)

    return [r for r in results if r is not None]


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
        "eval_harness_version": EVAL_HARNESS_VERSION,
        "accuracy": sum(correct_flags) / max(len(correct_flags), 1),
        "n_items": len(correct_flags),
        "eos_stop_rate": health.eos_stop_rate,
        "natural_eos_rate": health.natural_eos_rate,
        "stop_string_rate": health.stop_string_rate,
        "length_trunc_rate": health.length_trunc_rate,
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
