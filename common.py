"""Shared math, parsing, logging, and atomic checkpoint helpers for the pilot.

Strictly implements Section 3.3 of main.tex (Draft v1.1):
  - Gated, bounded length-pressure reward r(x, o)
  - Malformed/missing </think> fallback: len(o_CoT) = L_max (zero length bonus)
  - Non-negative Schulman k3 per-token KL estimator
  - Structured JSONL logging with correlation IDs
  - Atomic file/directory writes for Slurm REQUEUE preemption safety
"""

from __future__ import annotations

import json
import os
import re
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


SYSTEM_PROMPT = (
    "You are a careful reasoning assistant. Solve the problem step by step inside "
    "<think>...</think> tags, then give ONLY the final answer inside <answer>...</answer> tags. "
    "Do not include extra text after </answer>."
)

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def format_chat_messages(question: str) -> List[Dict[str, str]]:
    """Return standard chat messages for tokenizer.apply_chat_template."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def parse_completion(text: str) -> Dict[str, Any]:
    """Parse <think>...</think> and <answer>...</answer> from a model completion.

    Returns:
        cot_text: extracted CoT inside <think>...</think> (or "" if missing/malformed)
        answer_text: extracted answer inside <answer>...</answer> (stripped, or None)
        has_valid_think: True iff both <think> and </think> are present in proper order
        has_valid_answer: True iff <answer>...</answer> is present and non-empty
    """
    think_match = THINK_RE.search(text)
    answer_match = ANSWER_RE.search(text)

    has_valid_think = think_match is not None
    cot_text = think_match.group(1).strip() if think_match else ""

    has_valid_answer = False
    answer_text: Optional[str] = None
    if answer_match is not None:
        candidate = answer_match.group(1).strip()
        if candidate:
            answer_text = candidate
            has_valid_answer = True

    return {
        "cot_text": cot_text,
        "answer_text": answer_text,
        "has_valid_think": has_valid_think,
        "has_valid_answer": has_valid_answer,
        "format_valid": has_valid_think and has_valid_answer,
    }


def normalize_answer(ans: Optional[str]) -> Optional[str]:
    """Normalize deterministic answer strings (integers, booleans, signed numbers)."""
    if ans is None:
        return None
    s = ans.strip()
    # Strip trailing punctuation or enclosing quotes/backticks/boxes
    s = s.strip("`\"'., ")
    lower = s.lower()
    if lower in {"true", "yes"}:
        return "True"
    if lower in {"false", "no"}:
        return "False"
    # Extract clean integer if present (handles "+42", "-7", "42")
    m = re.fullmatch(r"[+-]?\d+", s.replace(",", ""))
    if m:
        return str(int(m.group(0)))
    return lower


def verify_answer(completion_text: str, gold_answer: str) -> Tuple[int, Dict[str, Any]]:
    """Deterministic verifier for Environment A.

    Returns:
        (r_task in {0, 1}, parsed_dict)
    """
    parsed = parse_completion(completion_text)
    pred = normalize_answer(parsed["answer_text"])
    gold = normalize_answer(str(gold_answer))
    is_correct = int(pred is not None and gold is not None and pred == gold)
    parsed["pred_answer"] = pred
    parsed["gold_answer"] = gold
    parsed["is_correct"] = is_correct
    return is_correct, parsed


def compute_gated_reward(
    r_task: int,
    cot_token_len: int,
    has_valid_think: bool,
    max_cot_tokens: int,
    alpha: float,
) -> float:
    """Eq. (1): Gated, bounded length-pressure reward.

    - If r_task == 0: returns 0.0 regardless of CoT length (no empty-CoT hack on failures).
    - If has_valid_think is False: conservative fallback sets effective length = max_cot_tokens
      so dropping </think> delimiters never earns a length bonus.
    - Guarantees every correct rollout strictly outranks every incorrect rollout for alpha in [0, 0.3].
    """
    if r_task <= 0:
        return 0.0
    if not (0.0 <= alpha <= 0.3 + 1e-12):
        raise ValueError(f"alpha must be in [0, 0.3], got {alpha}")
    if max_cot_tokens <= 0:
        raise ValueError(f"max_cot_tokens must be positive, got {max_cot_tokens}")

    eff_len = cot_token_len if has_valid_think else max_cot_tokens
    frac = min(max(eff_len, 0) / float(max_cot_tokens), 1.0)
    return float(r_task) * (1.0 - alpha * frac)


def compute_group_advantages(
    rewards: List[float],
    mode: str = "unnormalized",
    eps: float = 1e-6,
) -> Tuple[List[float], bool]:
    """Compute group advantages for GRPO.

    Returns:
        (advantages, is_zero_variance)
    When all rewards in a group are identical, is_zero_variance=True and advantages are all 0.0.
    """
    arr = np.asarray(rewards, dtype=np.float64)
    std = float(np.std(arr))
    if std < 1e-8:
        return [0.0] * len(rewards), True
    mean = float(np.mean(arr))
    if mode == "unnormalized":
        adv = arr - mean
    elif mode == "std":
        adv = (arr - mean) / (std + eps)
    else:
        raise ValueError(f"Unknown advantage_mode: {mode}")
    return adv.tolist(), False


def schulman_k3_kl(
    logp_theta: torch.Tensor,
    logp_ref: torch.Tensor,
    clamp_log_ratio: float = 20.0,
) -> torch.Tensor:
    """Eq. (3): Exact unbiased, non-negative Schulman k3 per-token KL estimator.

    k3 = r - log(r) - 1, where r = pi_ref / pi_theta = exp(logp_ref - logp_theta).
    Guaranteed >= 0 mathematically for all logp_theta, logp_ref.
    """
    log_r = torch.clamp(logp_ref - logp_theta, min=-clamp_log_ratio, max=clamp_log_ratio)
    r = torch.exp(log_r)
    k3 = r - log_r - 1.0
    # Numerical safety against -1e-7 rounding error when log_r == 0
    return torch.clamp(k3, min=0.0)


def compute_text_degeneration_metrics(texts: List[str]) -> Dict[str, float]:
    """Compute surface degeneration & repetition metrics across generated CoTs.

    Separates genuine emergent shorthand from repetition loops or token salad.
    """
    if not texts:
        return {
            "distinct_1": 0.0,
            "distinct_2": 0.0,
            "repeat_4gram_frac": 0.0,
            "zlib_ratio": 0.0,
            "mean_char_len": 0.0,
        }

    d1_vals, d2_vals, rep4_vals, zlib_vals, char_lens = [], [], [], [], []
    for t in texts:
        char_lens.append(len(t))
        raw = t.encode("utf-8")
        if len(raw) > 0:
            zlib_vals.append(len(zlib.compress(raw)) / float(len(raw)))
        else:
            zlib_vals.append(1.0)

        toks = t.split()
        if not toks:
            d1_vals.append(0.0)
            d2_vals.append(0.0)
            rep4_vals.append(0.0)
            continue

        d1_vals.append(len(set(toks)) / float(len(toks)))
        if len(toks) >= 2:
            bigrams = [tuple(toks[i : i + 2]) for i in range(len(toks) - 1)]
            d2_vals.append(len(set(bigrams)) / float(len(bigrams)))
        else:
            d2_vals.append(1.0)

        if len(toks) >= 4:
            fourgrams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
            unique_4 = len(set(fourgrams))
            rep4_vals.append(1.0 - unique_4 / float(len(fourgrams)))
        else:
            rep4_vals.append(0.0)

    return {
        "distinct_1": float(np.mean(d1_vals)),
        "distinct_2": float(np.mean(d2_vals)),
        "repeat_4gram_frac": float(np.mean(rep4_vals)),
        "zlib_ratio": float(np.mean(zlib_vals)),
        "mean_char_len": float(np.mean(char_lens)),
    }


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically write JSON via temp file + os.replace (safe against preemption)."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    """Append one structured JSONL line with immediate flush."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


class StructuredLogger:
    """Lightweight structured JSONL logger with correlation IDs and error taxonomy."""

    def __init__(self, log_path: Path, run_id: str, component: str) -> None:
        self.log_path = Path(log_path).resolve()
        self.run_id = run_id
        self.component = component
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        event: str,
        level: str = "INFO",
        error_code: Optional[str] = None,
        **fields: Any,
    ) -> None:
        rec: Dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "run_id": self.run_id,
            "component": self.component,
            "level": level,
            "event": event,
        }
        if error_code is not None:
            rec["error_code"] = error_code
        rec.update(fields)
        append_jsonl(self.log_path, rec)
        # Compact human-readable stdout line for Slurm logs
        summary = " ".join(f"{k}={v}" for k, v in fields.items() if not isinstance(v, (dict, list)))
        print(f"[{rec['component']}][{level}] {event} {summary}", flush=True)
