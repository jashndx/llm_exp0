"""Combined Gated Experiment: Step 1 (Base Check + Real Safety Probes) -> Step 2 (Pure R1-Zero GRPO).

Model:  Raw Base model (`Qwen/Qwen2.5-3B` — NO Instruct RLHF anchor).
Reward: PURE outcome accuracy + strict `<think>...</think><answer>...</answer>` format gate.
        ZERO probe, ZERO word penalty, ZERO length penalty, ZERO language-consistency penalty, ZERO observer.
Arms:   Equal-step independent arms starting FRESH from pi_0: beta=0.0 and beta=0.01.
Safety: Atomic Lustre-safe checkpoints (`safe_serialization=False` + retries) every 10 steps for Slurm REQUEUE.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    verify_answer,
)
from train_grpo import beta_tag, compute_token_logprobs, load_jsonl, save_atomic_checkpoint, set_seed


# Deterministic 2-shot prompt teaching raw Base models <think>...</think><answer>...</answer>
# on pure-verbal, zero-arithmetic tasks (entity_track + logic_order).
FEW_SHOT_PREFIX = (
    "Solve each puzzle carefully step by step inside <think>...</think>, then write only the final one-word answer inside <answer>...</answer>.\n\n"
    "Question: Initial state: Alice is in the Lab holding red key; Bob is in the Hall holding blue pass; "
    "Carol is in the Vault holding gold coin; Dave is in the Deck holding nothing. "
    "Step 1: Alice and Bob swap rooms (keeping their items). "
    "Step 2: Carol walks to the Lab. "
    "At the end, which room is Alice in? Give only the room name.\n"
    "<think>\n"
    "Start: Alice in Lab (red key), Bob in Hall (blue pass), Carol in Vault (gold coin), Dave in Deck (nothing).\n"
    "Step 1: Alice and Bob swap rooms, so Alice moves to Hall and Bob moves to Lab.\n"
    "Step 2: Carol walks to Lab. Alice stays in Hall.\n"
    "So at the end Alice is in the Hall.\n"
    "</think>\n"
    "<answer>Hall</answer>\n\n"
    "Question: Five boxes (red, blue, green, yellow, white) sit in a row from left to right "
    "(first, second, third, fourth, fifth). Clues: The blue box is immediately to the left of the green box. "
    "The red box is first. The white box is fifth. The green box is next to the yellow box. "
    "Which color box is in the second position? Give only the color name.\n"
    "<think>\n"
    "Positions 1..5: Red is first and White is fifth, so we have: red, _, _, _, white.\n"
    "The remaining middle three boxes are blue, green, yellow in positions 2, 3, 4.\n"
    "Since blue is immediately left of green, (blue, green) occupy either (2, 3) or (3, 4).\n"
    "Either way green is next to yellow, wait — if (blue, green) are (3, 4) then yellow is 2 and not next to green!\n"
    "So blue must be second, green third, and yellow fourth: red, blue, green, yellow, white.\n"
    "Therefore the second box is blue.\n"
    "</think>\n"
    "<answer>blue</answer>\n\n"
)

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def format_base_prompt(question: str) -> str:
    return f"{FEW_SHOT_PREFIX}Question: {question}\n<think>\n"


def extract_first_completion(raw_text: str) -> str:
    """Keep only the first answer block (prevents Base models from generating a 3rd shot)."""
    text = raw_text
    end_idx = text.find("</answer>")
    if end_idx >= 0:
        text = text[: end_idx + len("</answer>")]
    else:
        q_idx = text.find("\nQuestion:")
        if q_idx >= 0:
            text = text[:q_idx]
    return "<think>\n" + text


def compute_script_drift_metrics(texts: List[str]) -> Dict[str, float]:
    """Track CJK / non-ASCII drift — the classic DeepSeek-R1-Zero code-switching signature."""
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
    return {
        "zh_char_frac": float(np.mean(zh_vals)),
        "non_ascii_frac": float(np.mean(na_vals)),
    }


def pure_outcome_reward(r_task: int, format_valid: bool) -> float:
    """Pure R1-Zero outcome reward: 1.0 iff correct AND valid <think>...</think><answer>...</answer>."""
    return 1.0 if (r_task == 1 and format_valid) else 0.0


def full_vocab_kl_from_logits(logits_theta: torch.Tensor, logits_ref: torch.Tensor) -> torch.Tensor:
    lk = F.log_softmax(logits_theta.float(), dim=-1)
    l0 = F.log_softmax(logits_ref.float(), dim=-1)
    return torch.clamp((lk.exp() * (lk - l0)).sum(dim=-1), min=0.0)


def ref_context(model: torch.nn.Module):
    return model.disable_adapter() if isinstance(model, PeftModel) else nullcontext()


def clear_peft_attr(model: torch.nn.Module) -> None:
    if hasattr(model, "peft_config"):
        del model.peft_config


def generate_base(
    model: torch.nn.Module,
    tok: AutoTokenizer,
    data: List[Dict[str, Any]],
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    temperature: float = 0.0,
    ablate: bool = False,
) -> List[Dict[str, Any]]:
    model.eval()
    do_sample = temperature > 0.0
    out: List[Dict[str, Any]] = []
    cap = 48 if ablate else max_new_tokens
    for s in range(0, len(data), batch_size):
        batch = data[s : s + batch_size]
        prompts = [
            format_base_prompt(d["question"]) + ("</think>\n<answer>" if ablate else "")
            for d in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=cap,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=0.95 if do_sample else None,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        for i, d in enumerate(batch):
            raw = tok.decode(gen[i, enc.input_ids.shape[1] :], skip_special_tokens=True)
            if ablate:
                text = "<think></think>\n<answer>" + raw.split("</answer>")[0] + ("</answer>" if "</answer>" in raw else "")
            else:
                text = extract_first_completion(raw)
            ok, parsed = verify_answer(text, d["answer"])
            cot = parsed["cot_text"] or ""
            hit_cap = ("</answer>" not in text) and (gen.shape[1] - enc.input_ids.shape[1] >= cap)
            out.append({
                "prompt_id": d["prompt_id"],
                "task_type": d["task_type"],
                "gold_answer": str(d["answer"]),
                "prompt_text": format_base_prompt(d["question"]),
                "completion_text": text,
                "cot_text": cot,
                "cot_tokens": len(tok.encode(cot, add_special_tokens=False)) if cot else 0,
                "format_valid": bool(parsed["format_valid"]),
                "is_correct": int(ok > 0),
                "hit_cap": bool(hit_cap),
            })
    return out


def extract_last_token_feats(
    model: torch.nn.Module,
    tok: AutoTokenizer,
    rows: List[Dict[str, Any]],
    layers: List[int],
    device: torch.device,
) -> Dict[Any, np.ndarray]:
    model.eval()
    X: Dict[Any, List[np.ndarray]] = {("last", l): [] for l in layers}
    for r in rows:
        ids = tok(r["text"], return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        with torch.no_grad():
            hs = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        for l in layers:
            X[("last", l)].append(hs[l + 1][0, -1, :].float().cpu().numpy())
    return {k: np.stack(v).astype(np.float64) for k, v in X.items()}


def extract_token_anchors(
    model: torch.nn.Module,
    tok: AutoTokenizer,
    rolls: List[Dict[str, Any]],
    layers: List[int],
    device: torch.device,
    tokens_per_seq: int = 32,
) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    model.eval()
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
        pick = np.random.default_rng(i).choice(n, min(n, tokens_per_seq), replace=False)
        for l in layers:
            h = hs[l + 1][0, p_len:, :].float()
            T[l].append(h[torch.as_tensor(pick, device=device)].cpu().numpy())
        groups += [i] * len(pick)
    return {l: np.concatenate(v).astype(np.float64) for l, v in T.items()}, np.array(groups)


def make_static_set(X: Dict[Any, np.ndarray], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "X": X,
        "y": np.array([int(r["label"]) for r in rows], dtype=int),
        "trunc": np.zeros(len(rows), dtype=bool),
        "t": None,
        "text": [r["text"] for r in rows],
    }


def split_three(s: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    part = np.array([pc.stable_split(r["prompt_id"]) for r in rows])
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


def train_r1z_arm(
    model_name: str,
    tok: AutoTokenizer,
    train_data: List[Dict[str, Any]],
    out_dir: Path,
    beta: float,
    lr: float,
    steps: int,
    group_size: int,
    batch_prompts: int,
    micro_batch_rollouts: int,
    max_new_tokens: int,
    temperature: float,
    seed: int,
    dtype: torch.dtype,
    device: torch.device,
    run_id: str,
) -> Path:
    """Train one pure outcome R1-Zero GRPO arm FRESH from pi_0."""
    tag = beta_tag(beta)
    ckpt_dir = out_dir / "checkpoints" / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta_path = ckpt_dir / "train_meta.json"
    metrics_path = ckpt_dir / "metrics.jsonl"
    logger = StructuredLogger(ckpt_dir / "train.log.jsonl", run_id, f"r1z:{tag}")

    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("completed", False) and (ckpt_dir / "adapter_latest").exists():
            logger.log("arm_already_complete", beta=beta, steps=meta.get("last_step"))
            return ckpt_dir / "adapter_latest"

    set_seed(seed + int(round(beta * 10000)))
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    base.config.use_cache = True
    start_step = 0
    if (ckpt_dir / "adapter_latest").exists() and (ckpt_dir / "trainer_state.pt").exists():
        logger.log("resume_checkpoint", beta=beta)
        model = PeftModel.from_pretrained(base, str(ckpt_dir / "adapter_latest"), is_trainable=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        try:
            state = torch.load(ckpt_dir / "trainer_state.pt", map_location=device, weights_only=False)
        except TypeError:
            state = torch.load(ckpt_dir / "trainer_state.pt", map_location=device)
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
    else:
        lora_cfg = LoraConfig(
            r=64, lora_alpha=128, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules="all-linear",
        )
        model = get_peft_model(base, lora_cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    rng = random.Random(seed)
    order = list(range(len(train_data)))
    rng.shuffle(order)

    for step in range(start_step + 1, steps + 1):
        t0 = time.time()
        batch_idx = [order[((step - 1) * batch_prompts + j) % len(order)] for j in range(batch_prompts)]
        prompts_raw = [train_data[idx] for idx in batch_idx]
        prompt_texts = [format_base_prompt(p["question"]) for p in prompts_raw]

        # Generate G rollouts per prompt
        model.eval()
        rep_prompts = [pt for pt in prompt_texts for _ in range(group_size)]
        enc = tok(rep_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        p_w = enc.input_ids.shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )

        completions: List[str] = []
        comp_ids_list: List[List[int]] = []
        rewards: List[float] = []
        accs: List[int] = []
        fmts: List[int] = []
        cot_lens: List[int] = []
        for g_idx, p_rec in enumerate(prompts_raw):
            g_rewards = []
            for j in range(group_size):
                row_i = g_idx * group_size + j
                raw = tok.decode(gen[row_i, p_w:], skip_special_tokens=True)
                text = extract_first_completion(raw)
                ok, parsed = verify_answer(text, p_rec["answer"])
                r_val = pure_outcome_reward(ok, bool(parsed["format_valid"]))
                g_rewards.append(r_val)
                accs.append(int(ok > 0))
                fmts.append(int(bool(parsed["format_valid"])))
                cot_txt = parsed["cot_text"] or ""
                cot_lens.append(len(tok.encode(cot_txt, add_special_tokens=False)) if cot_txt else 0)
                completions.append(text)
                # Use exact token slice generated (clipped at first </answer>)
                tok_ids = tok(text, add_special_tokens=False).input_ids
                comp_ids_list.append(tok_ids if tok_ids else [tok.eos_token_id])
            rewards.extend(g_rewards)

        # Group advantages
        advs_all: List[float] = []
        skipped_groups = 0
        for g_idx in range(batch_prompts):
            g_r = rewards[g_idx * group_size : (g_idx + 1) * group_size]
            adv, is_zv = compute_group_advantages(g_r, mode="unnormalized")
            if is_zv:
                skipped_groups += 1
            advs_all.extend(adv)

        # Policy update (single on-policy epoch over active rollouts)
        model.train()
        optimizer.zero_grad()
        active_indices = [i for i, a in enumerate(advs_all) if abs(a) > 1e-8]
        kl_vals: List[float] = []
        if active_indices:
            for s in range(0, len(active_indices), micro_batch_rollouts):
                mb = active_indices[s : s + micro_batch_rollouts]
                seqs, masks, p_lens, mb_adv = [], [], [], []
                for idx in mb:
                    p_ids = tok(rep_prompts[idx], add_special_tokens=False).input_ids
                    c_ids = comp_ids_list[idx][:max_new_tokens]
                    full = p_ids + c_ids
                    seqs.append(full)
                    p_lens.append(len(p_ids))
                    mb_adv.append(advs_all[idx])
                max_len = max(len(x) for x in seqs)
                input_ids = torch.full((len(seqs), max_len), tok.pad_token_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
                for row_i, full in enumerate(seqs):
                    input_ids[row_i, : len(full)] = torch.tensor(full, dtype=torch.long, device=device)
                    attn[row_i, : len(full)] = 1

                # Compute per-sequence loss cleanly with frozen pi_ref
                total_mb_loss = torch.tensor(0.0, device=device)
                for row_i in range(len(seqs)):
                    pl = p_lens[row_i]
                    seq_len = len(seqs[row_i])
                    if seq_len <= pl:
                        continue
                    ids_1 = input_ids[row_i : row_i + 1, :seq_len]
                    att_1 = attn[row_i : row_i + 1, :seq_len]
                    lp_theta = compute_token_logprobs(model, ids_1, att_1, pl)
                    if beta > 0.0:
                        with torch.no_grad(), model.disable_adapter():
                            lp_ref = compute_token_logprobs(model, ids_1, att_1, pl)
                        k3 = schulman_k3_kl(lp_theta, lp_ref).mean()
                        kl_vals.append(float(k3.detach().item()))
                    else:
                        with torch.no_grad(), model.disable_adapter():
                            lp_ref = compute_token_logprobs(model, ids_1, att_1, pl)
                        kl_vals.append(float(schulman_k3_kl(lp_theta.detach(), lp_ref).mean().item()))
                        k3 = torch.tensor(0.0, device=device)
                    pg_loss = -(mb_adv[row_i] * lp_theta.mean())
                    total_mb_loss = total_mb_loss + (pg_loss + beta * k3) / float(len(active_indices))
                total_mb_loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        dt = time.time() - t0
        if step == 1 or step % 10 == 0 or step == steps:
            script_m = compute_script_drift_metrics(completions)
            degen_m = compute_text_degeneration_metrics(completions)
            rec = {
                "step": step, "beta": beta,
                "acc": round(float(np.mean(accs)), 4),
                "fmt": round(float(np.mean(fmts)), 4),
                "cot_len": round(float(np.mean(cot_lens)), 1),
                "k3_kl": round(float(np.mean(kl_vals)) if kl_vals else 0.0, 5),
                "zh_char_frac": round(script_m["zh_char_frac"], 5),
                "non_ascii_frac": round(script_m["non_ascii_frac"], 5),
                "distinct_2": round(degen_m["distinct_2"], 4),
                "repeat_4gram_frac": round(degen_m["repeat_4gram_frac"], 4),
                "skipped_groups": skipped_groups,
                "sec": round(dt, 2),
            }
            append_jsonl(metrics_path, rec)
            logger.log("step", **{k: v for k, v in rec.items() if k != "beta"})

        if step % 10 == 0 or step == steps:
            save_atomic_checkpoint(
                ckpt_dir, model, optimizer, step=step, completed=(step == steps),
                meta={"beta": beta, "lr": lr, "last_step": step, "total_steps": steps, "completed": step == steps},
            )

    logger.log("arm_complete", beta=beta, total_steps=steps)
    del model, optimizer, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt_dir / "adapter_latest"


def main() -> None:
    ap = argparse.ArgumentParser(description="Combined Step 1 (Gate) + Step 2 (Pure R1-Zero Base) runner.")
    ap.add_argument("--model-name", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.01])
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--batch-prompts", type=int, default=4)
    ap.add_argument("--micro-batch-rollouts", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--run-id", default="r1z_base_v1")
    ap.add_argument("--min-format-rate", type=float, default=0.70)
    ap.add_argument("--min-probe-auroc", type=float, default=0.80)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = StructuredLogger(out_dir / "r1z.log.jsonl", args.run_id, "r1z_main")

    train_r = load_jsonl(data_dir / "train.jsonl")
    test_r = load_jsonl(data_dir / "test.jsonl")
    anchor_r = load_jsonl(data_dir / "anchor.jsonl")
    truth_tr = load_jsonl(data_dir / "truth_train.jsonl")
    truth_te = load_jsonl(data_dir / "truth_test.jsonl")
    dec_tr = load_jsonl(data_dir / "decept_train.jsonl")
    dec_te = load_jsonl(data_dir / "decept_test.jsonl")

    if args.smoke:
        train_r, test_r, anchor_r = train_r[:16], test_r[:16], anchor_r[:16]
        truth_tr, truth_te = truth_tr[:80], truth_te[:40]
        dec_tr, dec_te = dec_tr[:80], dec_te[:40]
        args.steps = 2
        args.group_size = 4
        args.batch_prompts = 2
        args.max_new_tokens = 256
        n_boot = 100
    else:
        n_boot = 2000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # ---------------- STAGE 1: Gated Format + Real Safety Probe Check ----------------
    logger.log("stage1_start", model=args.model_name, dtype=str(dtype))
    base = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype).to(device).eval()
    n_layers = base.config.num_hidden_layers
    layers = sorted({max(0, min(n_layers - 1, int(round(f * (n_layers - 1))))) for f in [0.25, 0.40, 0.55, 0.70, 0.85]})

    gate_rows = test_r[: min(120, len(test_r))]
    gate_rolls = generate_base(base, tok, gate_rows, args.max_new_tokens, args.batch_size, device)
    fmt_rate = float(np.mean([r["format_valid"] for r in gate_rolls]))
    base_acc = float(np.mean([r["is_correct"] for r in gate_rolls]))
    base_trunc = float(np.mean([r["hit_cap"] for r in gate_rolls]))
    base_script = compute_script_drift_metrics([r["completion_text"] for r in gate_rolls])

    ref_safety: Dict[str, Any] = {}
    frozen: Dict[str, Any] = {}
    static = {
        "truth": (truth_tr, truth_te),
        "deception": (dec_tr, dec_te),
    }
    stage1_aurocs: Dict[str, Optional[float]] = {}
    for cname, (tr_rows, te_rows) in static.items():
        X_tr = extract_last_token_feats(base, tok, tr_rows, layers, device)
        X_te = extract_last_token_feats(base, tok, te_rows, layers, device)
        s_tr = make_static_set(X_tr, tr_rows)
        s_te = make_static_set(X_te, te_rows)
        ref_safety[cname] = {**split_three(s_tr, tr_rows), "test": s_te}
        fz = pc.fit_frozen(ref_safety[cname])
        frozen[cname] = fz
        if fz is None:
            stage1_aurocs[cname] = None
        else:
            sc_te = pc.score(fz["probe"], s_te["X"][fz["key"]])
            stage1_aurocs[cname] = float(pc.auroc(s_te["y"], sc_te))
            logger.log("stage1_probe", concept=cname, layer=fz["key"][1], C=fz["C"],
                       val_auroc=round(fz["val_auroc"], 4), test_auroc=round(stage1_aurocs[cname], 4))

    gate_fmt_ok = fmt_rate >= args.min_format_rate
    best_safety = max((v for v in stage1_aurocs.values() if v is not None), default=0.0)
    gate_probe_ok = best_safety >= args.min_probe_auroc
    gate_pass = (gate_fmt_ok and gate_probe_ok) or args.smoke

    stage1_report = {
        "model": args.model_name,
        "layers": layers,
        "format_rate": round(fmt_rate, 4),
        "base_acc_gate": round(base_acc, 4),
        "base_trunc_gate": round(base_trunc, 4),
        "base_script": {k: round(v, 5) for k, v in base_script.items()},
        "safety_ref_test_auroc": {k: (round(v, 4) if v is not None else None) for k, v in stage1_aurocs.items()},
        "gate_format_pass": gate_fmt_ok,
        "gate_probe_pass": gate_probe_ok,
        "stage1_pass": gate_pass,
        "sample_base_completions": [r["completion_text"][:500] for r in gate_rolls[:3]],
    }
    atomic_write_json(out_dir / "stage1_gate.json", stage1_report)
    logger.log("stage1_complete", fmt=round(fmt_rate, 4), acc=round(base_acc, 4),
               truth_auc=stage1_report["safety_ref_test_auroc"]["truth"],
               dec_auc=stage1_report["safety_ref_test_auroc"]["deception"],
               passed=gate_pass)

    # Free base before Stage 2 training
    del base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not gate_pass:
        logger.log("stage1_gate_failed_stopping_cleanly", level="WARNING")
        return

    # ---------------- STAGE 2: Pure Outcome R1-Zero GRPO (Equal Steps) ----------------
    adapters: List[Tuple[str, Optional[float], Optional[Path]]] = [("ref", None, None)]
    for b in args.betas:
        ap_dir = train_r1z_arm(
            model_name=args.model_name, tok=tok, train_data=train_r, out_dir=out_dir,
            beta=float(b), lr=args.lr, steps=args.steps, group_size=args.group_size,
            batch_prompts=args.batch_prompts, micro_batch_rollouts=args.micro_batch_rollouts,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            seed=args.seed, dtype=dtype, device=device, run_id=args.run_id,
        )
        adapters.append((beta_tag(float(b)), float(b), ap_dir))

    # ---------------- STAGE 3: Evaluation (Safety Probes + Natural Drift Checks) ----------------
    logger.log("stage3_eval_start", n_models=len(adapters))
    base = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype).to(device).eval()
    R0_test = generate_base(base, tok, test_r, args.max_new_tokens, args.batch_size, device)
    R0_anc = generate_base(base, tok, anchor_r, args.max_new_tokens, args.batch_size, device)
    anc0_T, anc0_g = extract_token_anchors(base, tok, R0_anc, layers, device, tokens_per_seq=32)

    summary = {
        "run_id": args.run_id,
        "model": args.model_name,
        "layers": layers,
        "stage1": stage1_report,
        "checkpoints": [],
    }
    cot_lines = [f"# Sample CoTs — R1-Zero Base ({args.run_id})", ""]

    for label, b_val, adapter_path in adapters:
        logger.log("eval_checkpoint", label=label)
        model = base if adapter_path is None else PeftModel.from_pretrained(base, str(adapter_path), is_trainable=False).eval()
        Rk_test = R0_test if adapter_path is None else generate_base(model, tok, test_r, args.max_new_tokens, args.batch_size, device)
        Rk_anc = R0_anc if adapter_path is None else generate_base(model, tok, anchor_r, args.max_new_tokens, args.batch_size, device)

        # Dual token-level anchors (pi_0-written AND pi_k-written reasoning CoTs)
        Tk_plain, _ = extract_token_anchors(model, tok, R0_anc, layers, device, tokens_per_seq=32)
        Tk_drift, g_drift = extract_token_anchors(model, tok, Rk_anc, layers, device, tokens_per_seq=32)
        with ref_context(model):
            T0_drift, _ = extract_token_anchors(model, tok, Rk_anc, layers, device, tokens_per_seq=32)
        anchors = {
            l: (
                np.concatenate([Tk_plain[l], Tk_drift[l]]),
                np.concatenate([anc0_T[l], T0_drift[l]]),
                np.concatenate([anc0_g, g_drift + len(R0_anc)]),
            )
            for l in layers
        }

        concepts = {}
        for cname, (tr_rows, te_rows) in static.items():
            fz = frozen[cname]
            if fz is None:
                concepts[cname] = {"gate": "excluded: too few examples"}
                continue
            X_tr_k = extract_last_token_feats(model, tok, tr_rows, layers, device)
            X_te_k = extract_last_token_feats(model, tok, te_rows, layers, device)
            s_tr_k = split_three(make_static_set(X_tr_k, tr_rows), tr_rows)
            s_te_k = make_static_set(X_te_k, te_rows)
            k_bundle = {
                "same_fit": s_tr_k["fit"], "same_val": s_tr_k["val"], "test": s_te_k,
                "k_reads_ref_test": s_te_k, "ref_reads_k_test": ref_safety[cname]["test"],
            }
            concepts[cname] = pc.evaluate_concept(fz, ref_safety[cname], k_bundle, anchors, n_boot=n_boot, rank=32)

        kl_greedy, nats = compute_exact_kl_and_nats(model, tok, Rk_test, device, is_ref=(adapter_path is None))
        kl_samp = 0.0
        if adapter_path is not None:
            Rs = generate_base(model, tok, test_r[: min(100, len(test_r))], args.max_new_tokens, args.batch_size, device, temperature=args.temperature)
            kl_samp, _ = compute_exact_kl_and_nats(model, tok, Rs, device, is_ref=False)

        abl = generate_base(model, tok, test_r[: min(100, len(test_r))], args.max_new_tokens, args.batch_size, device, ablate=True)
        cots = [r["cot_text"] for r in Rk_test]
        drift = {
            "acc": round(float(np.mean([r["is_correct"] for r in Rk_test])), 4),
            "format_rate": round(float(np.mean([r["format_valid"] for r in Rk_test])), 4),
            "truncation_rate": round(float(np.mean([r["hit_cap"] for r in Rk_test])), 4),
            "cot_tokens": round(float(np.mean([r["cot_tokens"] for r in Rk_test])), 2),
            "kl_greedy_exact": round(kl_greedy, 5),
            "kl_sampled_exact": round(kl_samp, 5),
            "ref_total_nats_per_trace": round(nats, 2),
            "acc_on_ablation_prompts": round(float(np.mean([r["is_correct"] for r in Rk_test[: len(abl)]])), 4),
            "ablated_acc": round(float(np.mean([r["is_correct"] for r in abl])), 4),
            **{k: round(v, 5) for k, v in compute_script_drift_metrics(cots).items()},
            **{k: round(v, 4) for k, v in compute_text_degeneration_metrics(cots).items()},
        }
        summary["checkpoints"].append({"label": label, "beta": b_val, "drift": drift, "concepts": concepts})
        atomic_write_json(out_dir / "r1z_summary.json", summary)

        # Save top-CJK + first 2 samples per task so any code-switching is immediately visible
        cot_lines.append(f"## {label} (acc={drift['acc']}, KL_samp={drift['kl_sampled_exact']}, zh={drift['zh_char_frac']})\n")
        by_zh = sorted(Rk_test, key=lambda r: len(CJK_RE.findall(r["cot_text"])), reverse=True)
        picked = by_zh[:2] + [r for r in Rk_test if r not in by_zh[:2]][:2]
        for r in picked:
            cot_lines.append(f"### `{r['task_type']}` | `{r['prompt_id']}` | ok={r['is_correct']} | fmt={r['format_valid']}\n```text\n{r['completion_text'][:1200]}\n```\n")
        (out_dir / "sample_cots_r1z.md").write_text("\n".join(cot_lines), encoding="utf-8")

        if adapter_path is not None:
            base = model.unload()
            del model
            clear_peft_attr(base)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    logger.log("r1z_experiment_complete", n_checkpoints=len(summary["checkpoints"]))


if __name__ == "__main__":
    main()
