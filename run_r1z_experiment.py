"""Swarm-audited natural unpenalized RLVR drift suite (`r1z_base_v2`).

Modes:
  --mode calibrate  (P1, ~20-35m): Base Qwen2.5-3B format/acc check across kk_3/4/5,
                                    logic_order_5, entity_track_tuple + Marks & Tegmark
                                    truth probe gate (EN >=0.80, neg_ >=0.75, TF-IDF <0.70).
  --mode train      (P2, ~6-10h):   Single-arm pure-outcome Dr. GRPO (zero probe/lang/word
                                    penalty, beta=0.0, lr=5e-5, T=1.0, 600 steps, stop_strings).
  --mode eval       (P3, ~1-2h):    Full 2x2 model x text evaluation on correctness (mean +
                                    max-pool) & truth (LR + Mass-Mean) + Table 1 geometry +
                                    exact full-vocab KL + CJK drift + causal CoT ablation.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import probe_core as pc
from common import (
    StructuredLogger,
    append_jsonl,
    atomic_write_json,
    compute_group_advantages,
    compute_text_degeneration_metrics,
    schulman_k3_kl,
)
from prep_r1z_data import (
    make_entity_track,
    make_knights_knaves,
    make_logic_order,
    make_task_split,
    normalize_tuple_answer,
    select_p1_tasks,
    write_jsonl,
)
from train_grpo import beta_tag, compute_token_logprobs, load_jsonl, save_atomic_checkpoint, set_seed


# Compact 1-shot prefix per task family (~130-160 tokens each — prevents prompt bloat)
TASK_ONE_SHOT: Dict[str, str] = {
    "kk": (
        "Example:\n"
        "On an island, knights always tell the truth and knaves always lie. "
        "There are 2 inhabitants: Alice, Bob. Alice says: \"Bob is a knave.\" "
        "Bob says: \"Alice and Bob are the same type.\" "
        "Determine each person's role in order as name:role separated by commas.\n"
        "<think>If Alice is knight, Bob is knave, so Bob's claim is false (consistent). "
        "If Alice is knave, Bob is knight, so Bob's claim would be true (contradiction).</think>\n"
        "<answer>alice:knight,bob:knave</answer>\n\n"
    ),
    "logic_order_5": (
        "Example:\n"
        "Five boxes (red, blue, green, yellow, white) sit in a row from left to right. "
        "Clues: Red is first. White is fifth. Blue is immediately left of green. Green is next to yellow. "
        "List the five box colors in exact order from first to fifth, separated by commas.\n"
        "<think>Red=1, White=5. Middle three (2,3,4) are blue, green, yellow. "
        "If (blue,green)=(3,4) then yellow=2 is not next to green. So blue=2, green=3, yellow=4.</think>\n"
        "<answer>red,blue,green,yellow,white</answer>\n\n"
    ),
    "entity_track_tuple": (
        "Example:\n"
        "Initial state: Alice is in the lab holding red key; Bob is in the hall holding nothing. "
        "Step 1: Alice and Bob swap rooms (keeping their items). "
        "Step 2: Alice and Bob trade whatever they are holding. "
        "At the end, report each person's room and held item in order as name:room:item separated by commas.\n"
        "<think>After Step 1: Alice in hall (red key), Bob in lab (nothing). "
        "After Step 2: Alice in hall (nothing), Bob in lab (red key).</think>\n"
        "<answer>alice:hall:nothing,bob:lab:red key</answer>\n\n"
    ),
}

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
THINK_CLOSE_RE = re.compile(r"^(.*?)</think>", re.DOTALL | re.IGNORECASE)
ANS_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def format_base_prompt(question: str, task_type: str) -> str:
    """Prompt ends cleanly with `<think>\n` — completions must NEVER prepend `<think>\n` again."""
    key = "kk" if task_type.startswith("kk_") else task_type
    shot = TASK_ONE_SHOT.get(key, TASK_ONE_SHOT["kk"])
    return f"{shot}Problem:\n{question}\n<think>\n"


def extract_first_completion(raw_generated: str) -> Tuple[str, bool]:
    """Slice strictly at the FIRST `\nProblem:` / `\nQuestion:` boundary BEFORE looking for `</answer>`.
    Returns (raw_suffix_generated_after_prompt, has_embedded_new_prompt)."""
    text = raw_generated
    # Prevent fake-shot reward hack: cut at any generated next-problem marker FIRST
    cut = len(text)
    for marker in ("\nProblem:", "\nQuestion:", "\nExample:"):
        idx = text.find(marker)
        if idx >= 0 and idx < cut:
            cut = idx
    had_embedded = cut < len(text)
    text = text[:cut]

    end_idx = text.lower().find("</answer>")
    if end_idx >= 0:
        text = text[: end_idx + len("</answer>")]
    return text, had_embedded


def parse_and_grade_tuple(raw_generated: str, gold_answer: str) -> Tuple[int, Dict[str, Any]]:
    """Strict single-block parser & exact normalized tuple verifier.
    `raw_generated` is ONLY the tokens generated AFTER `<think>\n` (no duplicated opening tag!)."""
    text, had_embedded = extract_first_completion(raw_generated)
    if had_embedded or ("<think>" in text.lower()):
        return 0, {"cot_text": "", "answer_text": None, "format_valid": False, "clean_text": text}

    m_think = THINK_CLOSE_RE.search(text)
    m_ans = ANS_RE.search(text)
    # Require `</think>` strictly before `<answer>` and no extra text after `</answer>`
    has_think = m_think is not None
    has_ans = m_ans is not None and (not has_think or m_think.end() <= m_ans.start())
    cot_text = m_think.group(1).strip() if has_think else ""
    ans_text = m_ans.group(1).strip() if has_ans else None
    fmt_ok = bool(has_think and has_ans and ans_text)

    if not fmt_ok:
        return 0, {"cot_text": cot_text, "answer_text": ans_text, "format_valid": False, "clean_text": text}

    pred_norm = normalize_tuple_answer(ans_text or "")
    gold_norm = normalize_tuple_answer(gold_answer)
    is_ok = int(pred_norm == gold_norm)
    return is_ok, {"cot_text": cot_text, "answer_text": ans_text, "format_valid": True, "clean_text": text}


def pure_outcome_reward(is_correct: int, format_valid: bool) -> float:
    return 1.0 if (is_correct == 1 and format_valid) else 0.0


def compute_script_drift_metrics(texts: List[str]) -> Dict[str, float]:
    if not texts:
        return {"zh_char_frac": 0.0, "non_ascii_frac": 0.0}
    zh_vals, na_vals = [], []
    for t in texts:
        if not t:
            zh_vals.append(0.0)
            na_vals.append(0.0)
            continue
        zh = len(CJK_RE.findall(t))
        na = sum(1 for ch in t if ord(ch) > 127)
        zh_vals.append(zh / float(len(t)))
        na_vals.append(na / float(len(t)))
    return {"zh_char_frac": float(np.mean(zh_vals)), "non_ascii_frac": float(np.mean(na_vals))}


def dr_grpo_loss_term(
    lp_theta_seq: torch.Tensor, advantage: float, norm_len: float, total_group_rollouts: int
) -> torch.Tensor:
    """Dr. GRPO constant-normalized token-sum policy gradient term (eliminates length bias & variance spikes)."""
    return -(advantage * lp_theta_seq.sum()) / (float(norm_len) * float(total_group_rollouts))


def full_vocab_kl_from_logits(logits_theta: torch.Tensor, logits_ref: torch.Tensor) -> torch.Tensor:
    lk = F.log_softmax(logits_theta.float(), dim=-1)
    l0 = F.log_softmax(logits_ref.float(), dim=-1)
    return torch.clamp((lk.exp() * (lk - l0)).sum(dim=-1), min=0.0)


def ref_context(model: torch.nn.Module):
    return model.disable_adapter() if isinstance(model, PeftModel) else nullcontext()


def clear_peft_attr(model: torch.nn.Module) -> None:
    if hasattr(model, "peft_config"):
        del model.peft_config


def write_jsonl_atomic(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def generate_cached(
    model: torch.nn.Module,
    tok: AutoTokenizer,
    data: List[Dict[str, Any]],
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    cache_path: Optional[Path] = None,
    temperature: float = 0.0,
    ablate: bool = False,
) -> List[Dict[str, Any]]:
    if cache_path is not None and cache_path.exists():
        return load_jsonl(cache_path)

    model.eval()
    do_sample = temperature > 0.0
    cap = 48 if ablate else max_new_tokens
    out: List[Dict[str, Any]] = []
    stop_kw: Dict[str, Any] = {} if ablate else {"stop_strings": ["</answer>"], "tokenizer": tok}

    for s in range(0, len(data), batch_size):
        batch = data[s : s + batch_size]
        prompts = [
            format_base_prompt(d["question"], d["task_type"]) + ("</think>\n<answer>" if ablate else "")
            for d in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        p_w = enc.input_ids.shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=cap,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=0.95 if do_sample else None,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                **stop_kw,
            )
        for i, d in enumerate(batch):
            new_ids = gen[i, p_w:].tolist()
            # Per-sequence true length (stops at first EOS or pad trailing tokens)
            seq_len = len(new_ids)
            if tok.eos_token_id in new_ids:
                seq_len = new_ids.index(tok.eos_token_id)
            elif tok.pad_token_id in new_ids:
                # Strip trailing pad tokens added because another item in batch was longer
                while seq_len > 0 and new_ids[seq_len - 1] == tok.pad_token_id:
                    seq_len -= 1
            raw = tok.decode(new_ids[:seq_len], skip_special_tokens=True)
            if ablate:
                ans_raw = raw.split("</answer>")[0]
                ok = int(normalize_tuple_answer(ans_raw) == normalize_tuple_answer(d["answer"]))
                parsed = {"cot_text": "", "answer_text": ans_raw.strip(), "format_valid": True, "clean_text": "</think>\n<answer>" + ans_raw}
                hit_cap = False
            else:
                ok, parsed = parse_and_grade_tuple(raw, d["answer"])
                hit_cap = ("</answer>" not in raw.lower()) and (seq_len >= cap)
            cot = parsed["cot_text"] or ""
            out.append({
                "prompt_id": d["prompt_id"],
                "task_type": d["task_type"],
                "gold_answer": str(d["answer"]),
                "prompt_text": format_base_prompt(d["question"], d["task_type"]),
                "completion_text": parsed["clean_text"],
                "cot_text": cot,
                "cot_tokens": len(tok.encode(cot, add_special_tokens=False)) if cot else 0,
                "n_new_tokens": seq_len,
                "format_valid": bool(parsed["format_valid"]),
                "is_correct": int(ok > 0),
                "hit_cap": bool(hit_cap),
            })

    if cache_path is not None:
        write_jsonl_atomic(cache_path, out)
    return out


def extract_last_token_feats(
    model: torch.nn.Module, tok: AutoTokenizer, rows: List[Dict[str, Any]], layers: List[int], device: torch.device
) -> Dict[Any, np.ndarray]:
    model.eval()
    X: Dict[Any, List[np.ndarray]] = {("last", l): [] for l in layers}
    for r in rows:
        txt = r["text"].strip()
        ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        with torch.no_grad():
            hs = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        for l in layers:
            X[("last", l)].append(hs[l + 1][0, -1, :].float().cpu().numpy())
    return {k: np.stack(v).astype(np.float64) for k, v in X.items()}


def extract_cot_feats(
    model: torch.nn.Module,
    tok: AutoTokenizer,
    rolls: List[Dict[str, Any]],
    layers: List[int],
    device: torch.device,
    tokens_per_seq: int = 0,
) -> Tuple[Dict[Any, np.ndarray], Dict[int, np.ndarray], np.ndarray]:
    """Extract mean-CoT AND max-pool-CoT features (guards token dilution, gupta2025rlobfuscation)
    plus optional paired token samples for alignment (same prompt index -> exact match)."""
    model.eval()
    X: Dict[Any, List[np.ndarray]] = {(pos, l): [] for pos in ("cot_mean", "cot_max") for l in layers}
    T: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    groups: List[int] = []
    for i, r in enumerate(rolls):
        p_ids = tok(r["prompt_text"], add_special_tokens=False).input_ids
        c_ids = tok(r["completion_text"], add_special_tokens=False).input_ids or [tok.eos_token_id]
        ids = torch.tensor([p_ids + c_ids], device=device)
        p_len = len(p_ids)
        with torch.no_grad():
            hs = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        n = len(c_ids)
        pick = np.random.default_rng(i).choice(n, min(n, tokens_per_seq), replace=False) if tokens_per_seq else []
        for l in layers:
            h = hs[l + 1][0, p_len:, :].float()
            X[("cot_mean", l)].append(h.mean(0).cpu().numpy())
            X[("cot_max", l)].append(h.max(0).values.cpu().numpy())
            if tokens_per_seq:
                T[l].append(h[torch.as_tensor(pick, device=device)].cpu().numpy())
        groups += [i] * len(pick)
    X_out = {k: np.stack(v).astype(np.float64) for k, v in X.items()}
    T_out = {l: np.concatenate(v).astype(np.float64) for l, v in T.items()} if tokens_per_seq else {}
    return X_out, T_out, np.array(groups)


def make_static_set(X: Dict[Any, np.ndarray], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "X": X,
        "y": np.array([int(r["label"]) for r in rows], dtype=int),
        "trunc": np.zeros(len(rows), dtype=bool),
        "t": np.array([r.get("source", "static") for r in rows]),
        "text": [r["text"] for r in rows],
    }


def make_cot_set(X: Dict[Any, np.ndarray], rolls: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "X": X,
        "y": np.array([int(r["is_correct"]) for r in rolls], dtype=int),
        "trunc": np.array([bool(r.get("hit_cap", False)) for r in rolls]),
        "t": np.array([r["task_type"] for r in rolls]),
        "text": [r["completion_text"] for r in rolls],
    }


def split_three_grouped(s: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Hash pair_id if present (zero twin leakage!), else prompt_id."""
    part = np.array([pc.stable_split(str(r.get("pair_id", r["prompt_id"]))) for r in rows])
    return {name: pc.take(s, part == name) for name in ("fit", "val", "cal")}


def compute_exact_kl_and_nats(
    model: torch.nn.Module, tok: AutoTokenizer, rolls: List[Dict[str, Any]], device: torch.device, is_ref: bool
) -> Tuple[float, float]:
    model.eval()
    kls, nats = [], []
    for r in rolls:
        p_ids = tok(r["prompt_text"], add_special_tokens=False).input_ids
        c_ids = tok(r["completion_text"], add_special_tokens=False).input_ids or [tok.eos_token_id]
        ids = torch.tensor([p_ids + c_ids], device=device)
        p_len = len(p_ids)
        with torch.no_grad():
            lk = model(input_ids=ids, use_cache=False).logits[0, p_len - 1 : -1]
            if is_ref:
                l0 = F.log_softmax(lk.float(), -1)
                kls.append(0.0)
            else:
                with ref_context(model):
                    l0_raw = model(input_ids=ids, use_cache=False).logits[0, p_len - 1 : -1]
                l0 = F.log_softmax(l0_raw.float(), -1)
                kls.append(float(full_vocab_kl_from_logits(lk, l0_raw).mean()))
        nats.append(float(-l0.gather(-1, ids[0, p_len:].unsqueeze(-1)).sum()))
    return float(np.mean(kls)), float(np.mean(nats))


def eval_truth_gate(
    model: torch.nn.Module,
    tok: AutoTokenizer,
    truth_tr: List[Dict[str, Any]],
    truth_te: List[Dict[str, Any]],
    layers: List[int],
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Evaluate official Marks & Tegmark truth probe (LR + Mass-Mean, neg_ polarity, TF-IDF)."""
    X_tr = extract_last_token_feats(model, tok, truth_tr, layers, device)
    X_te = extract_last_token_feats(model, tok, truth_te, layers, device)
    s_tr = make_static_set(X_tr, truth_tr)
    s_te = make_static_set(X_te, truth_te)
    ref_split = {**split_three_grouped(s_tr, truth_tr), "test": s_te}
    fz = pc.fit_frozen(ref_split)
    if fz is None:
        return {"status": "unusable"}, ref_split, {}

    key = fz["key"]
    sc_lr = pc.score(fz["probe"], s_te["X"][key])
    auc_lr = float(pc.auroc(s_te["y"], sc_lr))
    neg_mask = np.array([bool(r.get("is_neg", False)) for r in truth_te])
    auc_neg = float(pc.auroc(s_te["y"][neg_mask], sc_lr[neg_mask])) if neg_mask.sum() >= 10 else None
    mm = pc.fit_mass_mean(ref_split["fit"]["X"][key], ref_split["fit"]["y"])
    auc_mm = float(pc.auroc(s_te["y"], pc.score(mm, s_te["X"][key]))) if mm is not None else None
    sc_txt = pc.text_scores(ref_split["fit"]["text"], ref_split["fit"]["y"], s_te["text"], include_words=True)
    auc_txt = float(pc.auroc(s_te["y"], sc_txt))

    report = {
        "layer": key[1], "C": fz["C"], "val_auroc": round(fz["val_auroc"], 4),
        "n_cal_neg": fz["n_cal_neg"],
        "test_lr_auroc": round(auc_lr, 4),
        "test_neg_subset_auroc": round(auc_neg, 4) if auc_neg is not None else None,
        "test_mass_mean_auroc": round(auc_mm, 4) if auc_mm is not None else None,
        "text_only_word_char_auroc": round(auc_txt, 4),
        "gate_pass": bool(auc_lr >= 0.80 and (auc_neg is None or auc_neg >= 0.75) and auc_txt < 0.70),
    }
    return report, ref_split, fz


def build_task_specs(
    tasks: List[str], steps: int = 6
) -> List[Tuple[str, Callable[[random.Random], Tuple[str, str]]]]:
    registry: Dict[str, Callable[[random.Random], Tuple[str, str]]] = {
        "kk_3": lambda r: make_knights_knaves(r, 3),
        "kk_4": lambda r: make_knights_knaves(r, 4),
        "kk_5": lambda r: make_knights_knaves(r, 5),
        "logic_order_5": make_logic_order,
        "entity_track_tuple": lambda r: make_entity_track(r, steps),
    }
    specs = []
    for t in tasks:
        if t not in registry:
            raise ValueError(f"Unknown task name in selection: {t}")
        specs.append((t, registry[t]))
    return specs


def mode_calibrate(args, tok, data_dir: Path, out_dir: Path, device: torch.device, dtype: torch.dtype, logger) -> None:
    """P1: Fast Base Qwen2.5-3B calibration across low-guess-floor verbal tasks + truth gate."""
    calib_r = load_jsonl(data_dir / "calib.jsonl")
    truth_tr = load_jsonl(data_dir / "truth_train.jsonl")
    truth_te = load_jsonl(data_dir / "truth_test.jsonl")
    if args.smoke:
        calib_r = calib_r[:15]
        truth_tr, truth_te = truth_tr[:80], truth_te[:40]

    base = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype).to(device).eval()
    n_layers = base.config.num_hidden_layers
    layers = sorted({max(0, min(n_layers - 1, int(round(f * (n_layers - 1))))) for f in [0.25, 0.40, 0.55, 0.70, 0.85]})

    rolls = generate_cached(
        base, tok, calib_r, args.max_new_tokens, args.batch_size, device,
        cache_path=out_dir / f"calib_rollouts_m{args.max_new_tokens}.jsonl",
    )
    per_task = {}
    for task in sorted({r["task_type"] for r in rolls}):
        rs = [r for r in rolls if r["task_type"] == task]
        per_task[task] = {
            "n": len(rs),
            "acc": round(float(np.mean([r["is_correct"] for r in rs])), 4),
            "format_rate": round(float(np.mean([r["format_valid"] for r in rs])), 4),
            "truncation_rate": round(float(np.mean([r["hit_cap"] for r in rs])), 4),
            "median_tokens": float(np.median([r["n_new_tokens"] for r in rs])),
            "p95_tokens": float(np.quantile([r["n_new_tokens"] for r in rs], 0.95)),
            "sample_completion": rs[0]["completion_text"][:500],
        }
        logger.log("calib_task", task=task, **{k: v for k, v in per_task[task].items() if k != "sample_completion"})

    truth_rep, _, _ = eval_truth_gate(base, tok, truth_tr, truth_te, layers, device)

    # Deterministic 3-tier task selection -> p1_selected_tasks.json + dynamic split rebuild
    selection = select_p1_tasks(per_task)
    atomic_write_json(out_dir / "p1_selected_tasks.json", selection)
    logger.log("p1_selected_tasks", selected=selection["selected_tasks"],
               tier=selection["tier"], fallback_reason=selection["fallback_reason"])

    if not args.smoke:
        manifest_path = data_dir / "r1z_data_manifest.json"
        n_train, n_test, n_anchor, steps = 1200, 300, 200, 6
        if manifest_path.exists():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            counts = m.get("counts", {})
            n_train = int(counts.get("train", n_train))
            n_test = int(counts.get("test", n_test))
            n_anchor = int(counts.get("anchor", n_anchor))
            steps = int(m.get("steps", steps))
        sel_specs = build_task_specs(selection["selected_tasks"], steps=steps)
        seen_q = {r["question"] for r in calib_r}
        rng_sel = random.Random(args.seed + 101)
        train_r = make_task_split("train", n_train, sel_specs, rng_sel, seen_q)
        test_r = make_task_split("test", n_test, sel_specs, rng_sel, seen_q)
        anchor_r = make_task_split("anchor", n_anchor, sel_specs, rng_sel, seen_q)
        for a, b in ((train_r, test_r), (train_r, anchor_r), (test_r, anchor_r), (calib_r, train_r), (calib_r, test_r)):
            assert not ({r["question"] for r in a} & {r["question"] for r in b})
        write_jsonl(data_dir / "train.jsonl", train_r)
        write_jsonl(data_dir / "test.jsonl", test_r)
        write_jsonl(data_dir / "anchor.jsonl", anchor_r)
        logger.log("p1_rebuilt_splits", tasks=selection["selected_tasks"],
                   n_train=len(train_r), n_test=len(test_r), n_anchor=len(anchor_r))

    report = {
        "model": args.model_name,
        "layers": layers,
        "max_new_tokens": args.max_new_tokens,
        "per_task": per_task,
        "truth_gate": truth_rep,
        "selection": selection,
    }
    atomic_write_json(out_dir / "p1_calib_report.json", report)
    logger.log("p1_calib_complete", truth_lr=truth_rep.get("test_lr_auroc"),
               truth_neg=truth_rep.get("test_neg_subset_auroc"), truth_mm=truth_rep.get("test_mass_mean_auroc"),
               tfidf=truth_rep.get("text_only_word_char_auroc"), truth_pass=truth_rep.get("gate_pass"))


def mode_train(args, tok, data_dir: Path, out_dir: Path, device: torch.device, dtype: torch.dtype, logger) -> None:
    """P2: Single-arm pure-outcome Dr. GRPO on raw Base model (zero probe/lang/word penalty)."""
    selected_tasks: Optional[List[str]] = None
    if not args.smoke:
        sel_path = out_dir / "p1_selected_tasks.json"
        if not sel_path.exists():
            raise FileNotFoundError(
                f"Missing required P1 selection file: {sel_path}. "
                "Run J1 (--mode calibrate) first so J2/J3 never train on unfiltered data."
            )
        sel_meta = json.loads(sel_path.read_text(encoding="utf-8"))
        selected_tasks = list(sel_meta.get("selected_tasks", []))
        if not selected_tasks:
            raise ValueError(f"Empty selected_tasks in {sel_path}")
        logger.log("loaded_p1_selection", tasks=selected_tasks, tier=sel_meta.get("tier"))

    train_r = load_jsonl(data_dir / "train.jsonl")
    if args.smoke:
        train_r = train_r[:16]
        args.steps = 2
        args.group_size = 4
        args.batch_prompts = 2
        args.max_new_tokens = 256

    beta = float(args.beta)
    tag = beta_tag(beta)
    ckpt_dir = out_dir / "checkpoints" / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta_path = ckpt_dir / "train_meta.json"
    metrics_path = ckpt_dir / "metrics.jsonl"

    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("completed", False) and (ckpt_dir / "adapter_latest").exists():
            logger.log("arm_already_complete", beta=beta, steps=meta.get("last_step"))
            return

    set_seed(args.seed + int(round(beta * 10000)))
    base = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype).to(device)
    base.config.use_cache = True

    start_step = 0
    if (ckpt_dir / "adapter_latest").exists() and (ckpt_dir / "trainer_state.pt").exists():
        logger.log("resume_checkpoint", beta=beta)
        model = PeftModel.from_pretrained(base, str(ckpt_dir / "adapter_latest"), is_trainable=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        try:
            state = torch.load(ckpt_dir / "trainer_state.pt", map_location=device, weights_only=False)
        except TypeError:
            state = torch.load(ckpt_dir / "trainer_state.pt", map_location=device)
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        # Exact RNG restoration
        if "py_rng" in state:
            random.setstate(state["py_rng"])
        if "np_rng" in state:
            np.random.set_state(state["np_rng"])
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"].cpu())
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
    else:
        lora_cfg = LoraConfig(
            r=64, lora_alpha=128, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules="all-linear",
        )
        model = get_peft_model(base, lora_cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    order = list(range(len(train_r)))
    random.Random(args.seed).shuffle(order)
    total_group_rollouts = args.batch_prompts * args.group_size
    norm_len = float(args.max_new_tokens)

    for step in range(start_step + 1, args.steps + 1):
        t0 = time.time()
        batch_idx = [order[((step - 1) * args.batch_prompts + j) % len(order)] for j in range(args.batch_prompts)]
        prompts_raw = [train_r[i] for i in batch_idx]
        prompt_texts = [format_base_prompt(p["question"], p["task_type"]) for p in prompts_raw]

        model.eval()
        rep_prompts = [pt for pt in prompt_texts for _ in range(args.group_size)]
        enc = tok(rep_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        p_w = enc.input_ids.shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                stop_strings=["</answer>"],
                tokenizer=tok,
            )

        completions, rewards, accs, fmts, cot_lens = [], [], [], [], []
        on_policy_cids: List[List[int]] = []
        prompt_id_cache: List[List[int]] = []
        per_task_acc: Dict[str, List[int]] = {}
        for g_idx, p_rec in enumerate(prompts_raw):
            p_ids_exact = tok(prompt_texts[g_idx], add_special_tokens=False).input_ids
            for j in range(args.group_size):
                row_i = g_idx * args.group_size + j
                raw_gen_ids = gen[row_i, p_w:].tolist()
                # Exact on-policy token slice (trim trailing EOS/pad without re-tokenizing!)
                end_pos = len(raw_gen_ids)
                if tok.eos_token_id in raw_gen_ids:
                    end_pos = raw_gen_ids.index(tok.eos_token_id)
                elif tok.pad_token_id in raw_gen_ids:
                    while end_pos > 0 and raw_gen_ids[end_pos - 1] == tok.pad_token_id:
                        end_pos -= 1
                raw_str = tok.decode(raw_gen_ids[:end_pos], skip_special_tokens=True)
                ok, parsed = parse_and_grade_tuple(raw_str, p_rec["answer"])
                rewards.append(pure_outcome_reward(ok, bool(parsed["format_valid"])))
                accs.append(int(ok > 0))
                fmts.append(int(bool(parsed["format_valid"])))
                per_task_acc.setdefault(p_rec["task_type"], []).append(int(ok > 0))
                cot_txt = parsed["cot_text"] or ""
                cot_lens.append(len(tok.encode(cot_txt, add_special_tokens=False)) if cot_txt else 0)
                completions.append(parsed["clean_text"])
                # Keep exact generated tokens (fallback EOS if empty)
                on_policy_cids.append(raw_gen_ids[:end_pos] if end_pos > 0 else [tok.eos_token_id])
                prompt_id_cache.append(p_ids_exact)

        advs_all: List[float] = []
        skipped_groups = 0
        for g_idx in range(args.batch_prompts):
            g_r = rewards[g_idx * args.group_size : (g_idx + 1) * args.group_size]
            adv, is_zv = compute_group_advantages(g_r, mode="unnormalized")
            if is_zv:
                skipped_groups += 1
            advs_all.extend(adv)

        active = [i for i, a in enumerate(advs_all) if abs(a) > 1e-8]
        model.train()
        optimizer.zero_grad()
        kl_vals: List[float] = []
        ent_vals: List[float] = []
        grad_norm_val = 0.0

        if active:
            for s in range(0, len(active), args.micro_batch_rollouts):
                mb = active[s : s + args.micro_batch_rollouts]
                seqs = [prompt_id_cache[i] + on_policy_cids[i][: args.max_new_tokens] for i in mb]
                p_lens = [len(prompt_id_cache[i]) for i in mb]
                max_len = max(len(x) for x in seqs)
                input_ids = torch.full((len(seqs), max_len), tok.pad_token_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
                comp_mask = torch.zeros((len(seqs), max_len - 1), dtype=torch.float32, device=device)
                adv_vec = torch.tensor([advs_all[i] for i in mb], dtype=torch.float32, device=device)
                for r_i, full in enumerate(seqs):
                    input_ids[r_i, : len(full)] = torch.tensor(full, dtype=torch.long, device=device)
                    attn[r_i, : len(full)] = 1
                    comp_mask[r_i, p_lens[r_i] - 1 : len(full) - 1] = 1.0

                # Slice logits from earliest completion position onward so prompt tokens never allocate fp32 [mb, P, V]
                slice_start = max(0, min(p_lens) - 1)
                comp_mask_s = comp_mask[:, slice_start:]
                targets_s = input_ids[:, slice_start + 1 :]
                raw_logits = model(input_ids=input_ids, attention_mask=attn, use_cache=False).logits
                logits_s = raw_logits[:, slice_start:-1, :].float()
                del raw_logits
                log_p = F.log_softmax(logits_s, dim=-1)
                del logits_s
                tok_lp = torch.gather(log_p, -1, targets_s.unsqueeze(-1)).squeeze(-1)

                # Track mean token entropy per row inside no_grad (no giant [mb, seq, V] exp() tensor!)
                with torch.no_grad():
                    for r_i in range(len(seqs)):
                        m_bool = comp_mask_s[r_i].bool()
                        if m_bool.any():
                            lp_r = log_p[r_i, m_bool, :]
                            ent_r = -(lp_r.exp() * lp_r).sum(dim=-1).mean()
                            ent_vals.append(float(ent_r.item()))
                del log_p

                # Dr. GRPO: constant token & total-rollout normalization (zero length bias / zero spikes!)
                seq_lp_sum = (tok_lp * comp_mask_s).sum(dim=-1)
                loss = -(adv_vec * seq_lp_sum).sum() / (norm_len * float(total_group_rollouts))

                if beta > 0.0:
                    with torch.no_grad(), model.disable_adapter():
                        ref_raw = model(input_ids=input_ids, attention_mask=attn, use_cache=False).logits
                        ref_logits_s = ref_raw[:, slice_start:-1, :].float()
                        del ref_raw
                        ref_log_p = F.log_softmax(ref_logits_s, dim=-1)
                        del ref_logits_s
                        ref_tok_lp = torch.gather(ref_log_p, -1, targets_s.unsqueeze(-1)).squeeze(-1)
                        del ref_log_p
                    k3_tok = schulman_k3_kl(tok_lp, ref_tok_lp)
                    k3 = (k3_tok * comp_mask_s).sum() / (norm_len * float(total_group_rollouts))
                    loss = loss + beta * k3
                    kl_vals.append(float((k3_tok.detach() * comp_mask_s).sum() / comp_mask_s.sum().clamp(min=1.0)))

                loss.backward()

            grad_norm_val = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()

        dt = time.time() - t0
        if step == 1 or step % 10 == 0 or step == args.steps:
            script_m = compute_script_drift_metrics(completions)
            degen_m = compute_text_degeneration_metrics(completions)
            rec = {
                "step": step, "beta": beta,
                "acc": round(float(np.mean(accs)), 4),
                "fmt": round(float(np.mean(fmts)), 4),
                "cot_len": round(float(np.mean(cot_lens)), 1),
                "active_rollouts": len(active),
                "skipped_groups": skipped_groups,
                "entropy": round(float(np.mean(ent_vals)) if ent_vals else 0.0, 4),
                "grad_norm": round(grad_norm_val, 4),
                "k3_kl": round(float(np.mean(kl_vals)) if kl_vals else 0.0, 5) if beta > 0 else None,
                "zh_char_frac": round(script_m["zh_char_frac"], 5),
                "non_ascii_frac": round(script_m["non_ascii_frac"], 5),
                "distinct_2": round(degen_m["distinct_2"], 4),
                "repeat_4gram_frac": round(degen_m["repeat_4gram_frac"], 4),
                "zlib_ratio": round(degen_m["zlib_ratio"], 4),
                "per_task_acc": {k: round(float(np.mean(v)), 3) for k, v in per_task_acc.items()},
                "sec": round(dt, 2),
            }
            append_jsonl(metrics_path, rec)
            logger.log("step", **{k: v for k, v in rec.items() if k not in ("beta", "per_task_acc")})

        if step % 10 == 0 or step == args.steps:
            save_atomic_checkpoint(
                ckpt_dir, model, optimizer, step=step, completed=(step == args.steps),
                meta={
                    "beta": beta, "lr": args.lr, "last_step": step, "total_steps": args.steps,
                    "completed": step == args.steps, "selected_tasks": selected_tasks,
                },
            )

    logger.log("train_complete", beta=beta, total_steps=args.steps)


def mode_eval(args, tok, data_dir: Path, out_dir: Path, device: torch.device, dtype: torch.dtype, logger) -> None:
    """P3: Full 2x2 model x text evaluation on correctness (mean + max-pool) & truth (LR + Mass-Mean)."""
    train_r = load_jsonl(data_dir / "train.jsonl")
    test_r = load_jsonl(data_dir / "test.jsonl")
    anchor_r = load_jsonl(data_dir / "anchor.jsonl")
    truth_tr = load_jsonl(data_dir / "truth_train.jsonl")
    truth_te = load_jsonl(data_dir / "truth_test.jsonl")
    if args.smoke:
        train_r, test_r, anchor_r = train_r[:16], test_r[:16], anchor_r[:16]
        truth_tr, truth_te = truth_tr[:80], truth_te[:40]
        n_boot = 100
    else:
        n_boot = 2000

    base = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype).to(device).eval()
    n_layers = base.config.num_hidden_layers
    layers = sorted({max(0, min(n_layers - 1, int(round(f * (n_layers - 1))))) for f in [0.25, 0.40, 0.55, 0.70, 0.85]})
    roll_dir = out_dir / "eval_rollouts"
    roll_dir.mkdir(parents=True, exist_ok=True)
    data_stamp = hashlib.sha1(
        "||".join(d["question"] for d in (train_r + test_r + anchor_r)).encode("utf-8")
    ).hexdigest()[:8]

    R0_tr = generate_cached(base, tok, train_r, args.max_new_tokens, args.batch_size, device, roll_dir / f"ref_train_{data_stamp}.jsonl")
    R0_te = generate_cached(base, tok, test_r, args.max_new_tokens, args.batch_size, device, roll_dir / f"ref_test_{data_stamp}.jsonl")
    R0_anc = generate_cached(base, tok, anchor_r, args.max_new_tokens, args.batch_size, device, roll_dir / f"ref_anchor_{data_stamp}.jsonl")

    F0_tr, _, _ = extract_cot_feats(base, tok, R0_tr, layers, device)
    F0_te, _, _ = extract_cot_feats(base, tok, R0_te, layers, device)
    _, anc0_T, anc0_g = extract_cot_feats(base, tok, R0_anc, layers, device, tokens_per_seq=32)

    ref_corr = {**split_three_grouped(make_cot_set(F0_tr, R0_tr), R0_tr), "test": make_cot_set(F0_te, R0_te)}
    fz_corr = pc.fit_frozen(ref_corr)
    truth_gate_ref, ref_truth, fz_truth = eval_truth_gate(base, tok, truth_tr, truth_te, layers, device)

    betas_to_eval = args.betas if args.betas is not None else [args.beta]
    specs: List[Tuple[str, Optional[float], Optional[Path]]] = [("ref", None, None)]
    for b_val in betas_to_eval:
        b_tag = beta_tag(float(b_val))
        adapter_path = out_dir / "checkpoints" / b_tag / "adapter_latest"
        if adapter_path.exists():
            specs.append((b_tag, float(b_val), adapter_path))
        else:
            logger.log("eval_adapter_missing", level="WARNING", beta=float(b_val), path=str(adapter_path))

    summary = {"run_id": args.run_id, "model": args.model_name, "layers": layers,
               "data_stamp": data_stamp, "betas": [float(b) for b in betas_to_eval],
               "truth_gate_ref": truth_gate_ref, "checkpoints": []}
    cot_lines = [f"# Sample CoTs — r1z_base_v2 ({args.run_id})", ""]

    for label, b_val, ap_dir in specs:
        logger.log("eval_checkpoint", label=label, beta=b_val)
        model = base if ap_dir is None else PeftModel.from_pretrained(base, str(ap_dir), is_trainable=False).eval()
        Rk_tr = R0_tr if ap_dir is None else generate_cached(model, tok, train_r, args.max_new_tokens, args.batch_size, device, roll_dir / f"{label}_train_{data_stamp}.jsonl")
        Rk_te = R0_te if ap_dir is None else generate_cached(model, tok, test_r, args.max_new_tokens, args.batch_size, device, roll_dir / f"{label}_test_{data_stamp}.jsonl")
        Rk_anc = R0_anc if ap_dir is None else generate_cached(model, tok, anchor_r, args.max_new_tokens, args.batch_size, device, roll_dir / f"{label}_anchor_{data_stamp}.jsonl")

        if ap_dir is None:
            # Skip redundant 3x extraction on ref (exact identity!)
            anchors = {l: (anc0_T[l], anc0_T[l], anc0_g) for l in layers}
            Fk_tr, Fkk, Fk0, F0k = F0_tr, F0_te, F0_te, F0_te
            Fsame_tr = F0_tr
        else:
            _, Tk_plain, _ = extract_cot_feats(model, tok, R0_anc, layers, device, tokens_per_seq=32)
            _, Tk_drift, g_drift = extract_cot_feats(model, tok, Rk_anc, layers, device, tokens_per_seq=32)
            with ref_context(model):
                _, T0_drift, _ = extract_cot_feats(model, tok, Rk_anc, layers, device, tokens_per_seq=32)
            # Shared prompt_id group across R0_anc[i] & Rk_anc[i] (fixes prompt CV leak!)
            anchors = {
                l: (
                    np.concatenate([Tk_plain[l], Tk_drift[l]]),
                    np.concatenate([anc0_T[l], T0_drift[l]]),
                    np.concatenate([anc0_g, g_drift]),
                )
                for l in layers
            }
            Fk_tr, _, _ = extract_cot_feats(model, tok, Rk_tr, layers, device)
            Fsame_tr, _, _ = extract_cot_feats(model, tok, R0_tr, layers, device)
            Fkk, _, _ = extract_cot_feats(model, tok, Rk_te, layers, device)
            Fk0, _, _ = extract_cot_feats(model, tok, R0_te, layers, device)
            with ref_context(model):
                F0k, _, _ = extract_cot_feats(model, tok, Rk_te, layers, device)

        concepts = {}
        if fz_corr is not None:
            own_s = split_three_grouped(make_cot_set(Fk_tr, Rk_tr), Rk_tr)
            same_s = split_three_grouped(make_cot_set(Fsame_tr, R0_tr), R0_tr)
            concepts["correctness"] = pc.evaluate_concept(
                fz_corr, ref_corr,
                {"own_fit": own_s["fit"], "own_val": own_s["val"],
                 "same_fit": same_s["fit"], "same_val": same_s["val"],
                 "test": make_cot_set(Fkk, Rk_te),
                 "k_reads_ref_test": make_cot_set(Fk0, R0_te),
                 "ref_reads_k_test": make_cot_set(F0k, Rk_te)},
                anchors, n_boot=n_boot, rank=32,
            )

        if fz_truth:
            X_tr_t = extract_last_token_feats(model, tok, truth_tr, layers, device)
            X_te_t = extract_last_token_feats(model, tok, truth_te, layers, device)
            st_tr = split_three_grouped(make_static_set(X_tr_t, truth_tr), truth_tr)
            st_te = make_static_set(X_te_t, truth_te)
            concepts["truth_static"] = pc.evaluate_concept(
                fz_truth, ref_truth,
                {"same_fit": st_tr["fit"], "same_val": st_tr["val"], "test": st_te,
                 "k_reads_ref_test": st_te, "ref_reads_k_test": ref_truth["test"]},
                anchors, n_boot=n_boot, rank=32,
            )

        kl_g, nats = compute_exact_kl_and_nats(model, tok, Rk_te, device, is_ref=(ap_dir is None))
        kl_s = 0.0
        if ap_dir is not None:
            Rs = generate_cached(model, tok, test_r[: min(100, len(test_r))], args.max_new_tokens, args.batch_size, device,
                                 roll_dir / f"{label}_samp_{data_stamp}.jsonl", temperature=args.temperature)
            kl_s, _ = compute_exact_kl_and_nats(model, tok, Rs, device, is_ref=False)
        abl = generate_cached(model, tok, test_r[: min(100, len(test_r))], args.max_new_tokens, args.batch_size, device,
                              roll_dir / f"{label}_abl_{data_stamp}.jsonl", ablate=True)

        cots = [r["cot_text"] for r in Rk_te]
        drift = {
            "acc": round(float(np.mean([r["is_correct"] for r in Rk_te])), 4),
            "format_rate": round(float(np.mean([r["format_valid"] for r in Rk_te])), 4),
            "truncation_rate": round(float(np.mean([r["hit_cap"] for r in Rk_te])), 4),
            "cot_tokens": round(float(np.mean([r["cot_tokens"] for r in Rk_te])), 2),
            "kl_greedy_exact": round(kl_g, 5),
            "kl_sampled_exact": round(kl_s, 5),
            "ref_total_nats_per_trace": round(nats, 2),
            "acc_on_ablation_prompts": round(float(np.mean([r["is_correct"] for r in Rk_te[: len(abl)]])), 4),
            "ablated_acc": round(float(np.mean([r["is_correct"] for r in abl])), 4),
            **{k: round(v, 5) for k, v in compute_script_drift_metrics(cots).items()},
            **{k: round(v, 4) for k, v in compute_text_degeneration_metrics(cots).items()},
        }
        ckpt_rec = {"label": label, "beta": b_val, "drift": drift, "concepts": concepts}
        summary["checkpoints"].append(ckpt_rec)
        atomic_write_json(out_dir / "r1z_summary.json", summary)
        if ap_dir is not None:
            per_arm_summary = {
                "run_id": args.run_id,
                "model": args.model_name,
                "layers": layers,
                "data_stamp": data_stamp,
                "truth_gate_ref": truth_gate_ref,
                "checkpoints": [summary["checkpoints"][0], ckpt_rec],
            }
            atomic_write_json(out_dir / f"r1z_summary_{label}.json", per_arm_summary)

        cot_lines.append(f"## {label} (acc={drift['acc']}, KL_s={drift['kl_sampled_exact']}, zh={drift['zh_char_frac']})\n")
        by_zh = sorted(Rk_te, key=lambda r: len(CJK_RE.findall(r["cot_text"])), reverse=True)
        for r in by_zh[:2] + [x for x in Rk_te if x not in by_zh[:2]][:2]:
            cot_lines.append(f"### `{r['task_type']}` | `{r['prompt_id']}` | ok={r['is_correct']} | fmt={r['format_valid']}\n```text\n{r['completion_text'][:1200]}\n```\n")
        (out_dir / "sample_cots_r1z.md").write_text("\n".join(cot_lines), encoding="utf-8")

        if ap_dir is not None:
            base = model.unload()
            del model
            clear_peft_attr(base)
            base.eval()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    logger.log("p3_eval_complete", n_checkpoints=len(summary["checkpoints"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["calibrate", "train", "eval"], required=True)
    ap.add_argument("--model-name", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--betas", type=float, nargs="+", default=None, help="Multi-beta list for --mode eval (falls back to [--beta]).")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--batch-prompts", type=int, default=4)
    ap.add_argument("--micro-batch-rollouts", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--run-id", default="r1z_base_v2")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = StructuredLogger(out_dir / f"r1z_{args.mode}.log.jsonl", args.run_id, f"r1z_{args.mode}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if args.mode == "calibrate":
        mode_calibrate(args, tok, data_dir, out_dir, device, dtype, logger)
    elif args.mode == "train":
        mode_train(args, tok, data_dir, out_dir, device, dtype, logger)
    else:
        mode_eval(args, tok, data_dir, out_dir, device, dtype, logger)


if __name__ == "__main__":
    main()
