"""pi_0 only: choose the number of reasoning steps.  Rule: truncation < 2% and every task's accuracy in 30-60%.

  python calibrate_steps.py --config <cfg> --out-dir calib --batch-size 32
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_v2 import generate
from gen_probe_data import make


def wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(mid - half, 3), round(mid + half, 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--steps", type=int, nargs="+", default=[8, 6])
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=9001, help="not the seed used for probe or test data")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = cfg["model"]["name"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if cfg["model"]["dtype"] == "bfloat16" and torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()

    report = {}
    for steps in a.steps:
        rows = make(f"calib{steps}", a.n, steps, random.Random(a.seed + steps), set())
        rolls = generate(model, tok, rows, a.max_new_tokens, a.batch_size, device,
                         out / f"calib_s{steps}_n{a.n}_m{a.max_new_tokens}.jsonl")
        tasks = {}
        for task in sorted({r["task_type"] for r in rolls}):
            rs = [r for r in rolls if r["task_type"] == task]
            done = [r for r in rs if not r["hit_cap"]]
            k = sum(r["is_correct"] for r in rs)
            tasks[task] = {"n": len(rs), "acc": k / len(rs), "acc_ci95": wilson(k, len(rs)),
                           "truncation_rate": 1 - len(done) / len(rs),
                           "acc_finished": float(np.mean([r["is_correct"] for r in done])) if done else None,
                           "median_tokens": float(np.median([r["n_new_tokens"] for r in rs])),
                           "p95_tokens": float(np.quantile([r["n_new_tokens"] for r in rs], 0.95))}
        trunc = float(np.mean([r["hit_cap"] for r in rolls]))
        ok = trunc < 0.02 and all(0.30 <= t["acc"] <= 0.60 for t in tasks.values())
        report[steps] = {"truncation_rate": trunc, "meets_rule": ok, "per_task": tasks}
        print(f"\nsteps={steps}  truncation={trunc:.3f}  meets_rule={ok}")
        for task, t in tasks.items():
            print(f"  {task:14s} acc={t['acc']:.2f} ci95={t['acc_ci95']} trunc={t['truncation_rate']:.2f} "
                  f"tokens median={t['median_tokens']:.0f} p95={t['p95_tokens']:.0f}")
    (out / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
