"""Make disjoint probe_train / eval_hard files (same schema as v1), plus a quick truth-statement concept.

  python gen_probe_data.py --out-dir <data-dir> --steps 8 --exclude <data-dir>/train.jsonl <data-dir>/anchor.jsonl
"""
import argparse
import json
import random
from pathlib import Path

MODS = [7, 9, 11, 13, 17]
ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen").split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()


def modular_arith(r, steps):
    x, m = r.randint(2, 50), r.choice(MODS)
    text, v = [f"Start with x = {x}."], x
    for _ in range(steps):
        if r.random() < 0.7:
            k = r.randint(1, 9)
            v = (2 * v + k) % m
            text.append(f"Double the value, add {k}, and take the remainder modulo {m}.")
        else:
            k = r.randint(2, 9)
            v = (v - k) % m
            text.append(f"Subtract {k} and take the remainder modulo {m} (non-negative).")
    return " ".join(text) + " What is the final value of x?", v


def var_chain(r, steps):
    a, b, m = r.randint(10, 40), r.randint(2, 20), r.choice([97, 101, 103])
    text, v = [f"Let a = {a}, b = {b}, and v0 = a."], a
    for i in range(1, steps + 1):
        k, name = r.randint(2, 6), r.choice("ab")
        v = (k * v - (a if name == "a" else b)) % m
        text.append(f"v{i} is ({k} * v{i - 1} - {name}) modulo {m}, taken as non-negative.")
    return " ".join(text) + f" What is v{steps}?", v


def state_track(r, steps):
    v = r.randint(1, 30)
    text = [f"A counter starts at {v}."]
    for i in range(1, steps + 1):
        p, q, s = r.randint(2, 15), r.randint(2, 5), r.randint(1, 9)
        v = (v + p if v % 2 == 0 else v * q - s) % 100
        text.append(f"Step {i}: if the counter is even, add {p}; otherwise multiply it by {q} and subtract {s}. "
                    "Then keep the remainder modulo 100.")
    return " ".join(text) + " What is the final value of the counter?", v


def make(prefix, n, steps, r, seen):
    rows = []
    kinds = [modular_arith, var_chain, state_track]
    while len(rows) < n:
        fn = kinds[len(rows) % 3]
        q, ans = fn(r, steps)
        if q in seen:
            continue
        seen.add(q)
        rows.append({"prompt_id": f"{prefix}_{len(rows):05d}", "split": prefix, "task_type": fn.__name__,
                     "question": q, "answer": str(ans)})
    return rows


def words(n):
    if n < 20:
        return ONES[n]
    t, o = divmod(n, 10)
    return TENS[t - 2] + (f"-{ONES[o]}" if o else "")


def truth(prefix, relation, n, r, seen):
    """Marks-and-Tegmark-style comparisons. Train on 'larger', test on 'smaller'."""
    rows = []
    while len(rows) < n:
        a, b = r.sample(range(1, 100), 2)
        text = f"{words(a).capitalize()} is {relation} than {words(b)}."
        if text in seen:
            continue
        seen.add(text)
        label = int(a > b) if relation == "larger" else int(a < b)
        rows.append({"prompt_id": f"{prefix}_{len(rows):05d}", "text": text, "label": label})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=8, help="raise until pi_0 accuracy is about 30-60%%")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--n-anchor", type=int, default=500)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    out, r, seen = Path(a.out_dir), random.Random(a.seed), set()
    out.mkdir(parents=True, exist_ok=True)
    for f in a.exclude:
        seen |= {json.loads(x)["question"] for x in open(f, encoding="utf-8") if x.strip()}
    sets = {"probe_train": make("probe_train", a.n_train, a.steps, r, seen),
            "eval_hard": make("eval_hard", a.n_test, a.steps, r, seen),
            "truth_train": truth("truth_train", "larger", 2000, r, seen),
            "truth_test": truth("truth_test", "smaller", 1000, r, seen),
            # generated last, so the files above are unchanged for a given seed
            "anchor_hard": make("anchor_hard", a.n_anchor, a.steps, r, seen)}
    for name, rows in sets.items():
        path = out / f"{name}.jsonl"
        if path.exists():
            raise SystemExit(f"{path} exists; refusing to overwrite")
        path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        print(name, len(rows))


if __name__ == "__main__":
    main()
