"""Deterministic Environment A synthetic reasoning dataset generator.

Generates three contamination-free verifiable task families that require genuine
multi-step intermediate computation (reducing trivial empty-CoT guessing):
  1. modular_arith:  4-6 chained modular arithmetic operations
  2. var_chain:      4-5 sequential variable assignments & substitutions
  3. state_track:    5-6 sequential integer/boolean state updates

Produces strictly disjoint prompt_id splits:
  - train.jsonl
  - eval.jsonl
  - anchor.jsonl  (benign anchor prompts for Procrustes fitting)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from common import StructuredLogger, atomic_write_json, verify_answer


def make_modular_arith(rng: random.Random) -> Tuple[str, str, str]:
    mod = rng.choice([7, 9, 11, 13, 17])
    val = rng.randint(2, 15)
    n_steps = rng.randint(4, 5)
    steps: List[str] = [f"Start with x = {val}."]
    for _ in range(n_steps):
        op = rng.choice(["add", "sub", "mul", "double_add"])
        if op == "add":
            k = rng.randint(3, 19)
            val = (val + k) % mod
            steps.append(f"Add {k} and take the remainder modulo {mod}.")
        elif op == "sub":
            k = rng.randint(1, 12)
            val = (val - k) % mod
            steps.append(f"Subtract {k} and take the remainder modulo {mod} (non-negative, in 0..{mod-1}).")
        elif op == "mul":
            k = rng.randint(2, 5)
            val = (val * k) % mod
            steps.append(f"Multiply by {k} and take the remainder modulo {mod}.")
        else:
            k = rng.randint(1, 9)
            val = (2 * val + k) % mod
            steps.append(f"Double the value, add {k}, and take the remainder modulo {mod}.")
    question = " ".join(steps) + " What is the final value of x?"
    gold = str(val)
    return "modular_arith", question, gold


def make_var_chain(rng: random.Random) -> Tuple[str, str, str]:
    a = rng.randint(2, 12)
    b = rng.randint(1, 10)
    c1 = rng.randint(2, 4)
    c2 = rng.randint(1, 7)
    op1 = rng.choice(["+", "-"])
    op2 = rng.choice(["+", "-"])
    op3 = rng.choice(["+", "-"])

    c = c1 * a + b if op1 == "+" else c1 * a - b
    d = c + c2 if op2 == "+" else c - c2
    e = 2 * d - a if op3 == "-" else 2 * d + b
    f = e + c - b

    question = (
        f"Compute f step by step:\n"
        f"a = {a}\n"
        f"b = {b}\n"
        f"c = {c1}*a {op1} b\n"
        f"d = c {op2} {c2}\n"
        f"e = 2*d {op3} {'a' if op3 == '-' else 'b'}\n"
        f"f = e + c - b\n"
        f"What is the integer value of f?"
    )
    return "var_chain", question, str(f)


def make_state_track(rng: random.Random) -> Tuple[str, str, str]:
    score = rng.randint(0, 10)
    mult = 1
    n_events = rng.randint(5, 6)
    events: List[str] = [f"A counter starts at {score} with multiplier = {mult}."]
    for i in range(1, n_events + 1):
        ev = rng.choice(["gain", "loss", "toggle_mult", "reset_mult", "bonus_if_even"])
        if ev == "gain":
            k = rng.randint(2, 9)
            score += k * mult
            events.append(f"Step {i}: add {k} * multiplier to the counter.")
        elif ev == "loss":
            k = rng.randint(1, 6)
            score -= k
            events.append(f"Step {i}: subtract {k} from the counter (ignoring multiplier).")
        elif ev == "toggle_mult":
            mult = 2 if mult == 1 else 1
            events.append(f"Step {i}: set multiplier to {mult}.")
        elif ev == "reset_mult":
            mult = 1
            events.append(f"Step {i}: reset multiplier to 1.")
        else:
            k = rng.randint(3, 8)
            if score % 2 == 0:
                score += k
            else:
                score -= 2
            events.append(f"Step {i}: if the counter is currently even, add {k}; otherwise subtract 2.")
    question = " ".join(events) + " What is the final integer value of the counter?"
    return "state_track", question, str(score)


GENERATORS = [make_modular_arith, make_var_chain, make_state_track]


def generate_split(
    rng: random.Random,
    n_examples: int,
    split_name: str,
    start_id: int,
) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    seen_questions = set()
    idx = start_id
    while len(records) < n_examples:
        gen = GENERATORS[len(records) % len(GENERATORS)]
        task_type, question, gold = gen(rng)
        if question in seen_questions:
            continue
        seen_questions.add(question)
        # Self-consistency check on verifier
        ok, _ = verify_answer(f"<think>verify</think><answer>{gold}</answer>", gold)
        assert ok == 1, f"Verifier self-check failed for gold={gold}"
        records.append({
            "prompt_id": f"{split_name}_{idx:05d}",
            "split": split_name,
            "task_type": task_type,
            "question": question,
            "answer": gold,
        })
        idx += 1
    return records


def write_jsonl(path: Path, records: List[Dict[str, str]]) -> None:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Environment A reasoning splits.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--run-id", type=str, default="local")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).resolve().read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir).resolve()
    logger = StructuredLogger(out_dir / "data_gen.log.jsonl", args.run_id, "generate_data")

    seed = int(cfg["data"]["seed"])
    rng = random.Random(seed)
    if args.smoke:
        n_train = int(cfg["smoke"]["n_train"])
        n_eval = int(cfg["smoke"]["n_eval"])
        n_anchor = int(cfg["smoke"]["n_anchor"])
    else:
        n_train = int(cfg["data"]["n_train"])
        n_eval = int(cfg["data"]["n_eval"])
        n_anchor = int(cfg["data"]["n_anchor"])

    train_recs = generate_split(rng, n_train, "train", 0)
    eval_recs = generate_split(rng, n_eval, "eval", n_train)
    anchor_recs = generate_split(rng, n_anchor, "anchor", n_train + n_eval)

    # Disjointness sanity checks
    train_ids = {r["prompt_id"] for r in train_recs}
    eval_ids = {r["prompt_id"] for r in eval_recs}
    anchor_ids = {r["prompt_id"] for r in anchor_recs}
    assert not (train_ids & eval_ids), "Train/eval prompt_id overlap!"
    assert not (train_ids & anchor_ids), "Train/anchor prompt_id overlap!"
    assert not (eval_ids & anchor_ids), "Eval/anchor prompt_id overlap!"

    write_jsonl(out_dir / "train.jsonl", train_recs)
    write_jsonl(out_dir / "eval.jsonl", eval_recs)
    write_jsonl(out_dir / "anchor.jsonl", anchor_recs)

    manifest = {
        "run_id": args.run_id,
        "seed": seed,
        "smoke": args.smoke,
        "n_train": len(train_recs),
        "n_eval": len(eval_recs),
        "n_anchor": len(anchor_recs),
        "task_types": ["modular_arith", "var_chain", "state_track"],
    }
    atomic_write_json(out_dir / "dataset_manifest.json", manifest)
    logger.log("dataset_generated", n_train=len(train_recs), n_eval=len(eval_recs), n_anchor=len(anchor_recs))


if __name__ == "__main__":
    main()
