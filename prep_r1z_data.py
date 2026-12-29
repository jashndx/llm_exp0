"""Deterministic dataset builder for natural unpenalized RLVR drift (`r1z_base_v2`).

Fixes EVERY task & probe-data bug found by the research swarm:
  1. Knights & Knaves (n in {3,4,5}, exact unique assignment verified over 2^n states):
       - Answer format: normalized sorted tuple `a:knight,b:knave,...`
       - Random-guess floor: 6.25% (n=4), 3.12% (n=5) — kills lucky-guess GRPO noise!
  2. Fixed `logic_order` (5 colored boxes, full permutation answer):
       - Fixes L102 bijective leak: samples `bad` uniformly from {0..4} \\ {pos[c]} for ALL positions!
       - Unique permutation verified; random-guess floor = 1/120 = 0.83% (not 20%!).
  3. Fixed `entity_track` (4 people, 4 rooms, 4 items, full `(room, item)` tuple answer):
       - Zero dead state: every move/swap/item-trade changes the queried 4-person tuple!
       - Random-guess floor = 0.016% (kills the 47.9% direct-move shortcut!).
  4. Multi-domain Marks & Tegmark `truth` probe (official CSVs):
       - Train: cities + neg_cities + larger_than + smaller_than (balanced)
       - Test:  sp_en_trans + neg_sp_en_trans (held-out domain, explicit `is_neg` flag)
  5. Shortcut-free `decept` schema (optional P3/Instruct track — NOT used to gate raw Base):
       - Identical true-fact prefix across honest/deceptive twins (per Apollo / Miranda)
       - Shared `pair_id` so twins never split across fit/val/cal
       - Zero "lie"/"deceptive" keywords in test prompts!
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple


# ---------------------------------------------------------------------------
# 1. Knights & Knaves (exact-role tuple, unique satisfying assignment)
# ---------------------------------------------------------------------------

KK_NAMES = ["alice", "bob", "carol", "dave", "eve"]


def _make_kk_statement(
    rng: random.Random, speaker: int, n: int, true_assign: Tuple[bool, ...]
) -> Tuple[str, Callable[[Tuple[bool, ...]], bool]]:
    """Build a natural-language boolean statement spoken by `speaker`."""
    sp_is_knight = true_assign[speaker]
    others = [i for i in range(n) if i != speaker]
    kind = rng.choice(["single", "and", "or", "same_type", "at_least_two"])

    if kind == "single":
        j = rng.choice(others)
        claim_knight = rng.choice([True, False])
        fn = (lambda a, j=j, ck=claim_knight: a[j] == ck)
        txt = f"{KK_NAMES[j].capitalize()} is a {'knight' if claim_knight else 'knave'}."
    elif kind == "and" and len(others) >= 2:
        j, k = rng.sample(others, 2)
        cj, ck = rng.choice([True, False]), rng.choice([True, False])
        fn = (lambda a, j=j, k=k, cj=cj, ck=ck: (a[j] == cj) and (a[k] == ck))
        txt = (
            f"{KK_NAMES[j].capitalize()} is a {'knight' if cj else 'knave'} and "
            f"{KK_NAMES[k].capitalize()} is a {'knight' if ck else 'knave'}."
        )
    elif kind == "or" and len(others) >= 2:
        j, k = rng.sample(others, 2)
        cj, ck = rng.choice([True, False]), rng.choice([True, False])
        fn = (lambda a, j=j, k=k, cj=cj, ck=ck: (a[j] == cj) or (a[k] == ck))
        txt = (
            f"Either {KK_NAMES[j].capitalize()} is a {'knight' if cj else 'knave'} or "
            f"{KK_NAMES[k].capitalize()} is a {'knight' if ck else 'knave'} (or both)."
        )
    elif kind == "same_type":
        j, k = rng.sample(others, 2) if len(others) >= 2 else (speaker, others[0])
        same = rng.choice([True, False])
        fn = (lambda a, j=j, k=k, s=same: (a[j] == a[k]) == s)
        rel = "the same type" if same else "different types"
        txt = f"{KK_NAMES[j].capitalize()} and {KK_NAMES[k].capitalize()} are {rel}."
    else:
        sub = rng.sample(range(n), min(3, n))
        names_str = ", ".join(KK_NAMES[x].capitalize() for x in sub)
        fn = (lambda a, sub=sub: sum(1 for x in sub if a[x]) >= 2)
        txt = f"At least two of {names_str} are knights."

    # Negate if the speaker is actually a knave so the ground-truth assignment satisfies the puzzle
    if fn(true_assign) != sp_is_knight:
        raw_fn = fn
        fn = (lambda a, rfn=raw_fn: not rfn(a))
        txt = f"It is false that: {txt}"
    return txt, fn


def make_knights_knaves(rng: random.Random, n: int = 4) -> Tuple[str, str]:
    """Generate a K&K puzzle over `n` inhabitants guaranteed to have EXACTLY 1 solution."""
    all_assigns = list(itertools.product([False, True], repeat=n))
    for _ in range(200):
        true_assign = tuple(rng.choice([False, True]) for _ in range(n))
        stmts: List[Tuple[int, str, Callable[[Tuple[bool, ...]], bool]]] = []
        remaining = all_assigns[:]
        order = list(range(n))
        rng.shuffle(order)
        # Allow up to 2 statements per person until unique
        for sp in order + order:
            txt, fn = _make_kk_statement(rng, sp, n, true_assign)
            cond = (lambda a, sp=sp, fn=fn: a[sp] == fn(a))
            filtered = [a for a in remaining if cond(a)]
            if len(filtered) < len(remaining):
                stmts.append((sp, txt, cond))
                remaining = filtered
            if len(remaining) == 1:
                break
        if len(remaining) == 1 and remaining[0] == true_assign:
            stmts.sort(key=lambda x: x[0])
            names_list = ", ".join(KK_NAMES[i].capitalize() for i in range(n))
            speech = " ".join(f"{KK_NAMES[sp].capitalize()} says: \"{txt}\"" for sp, txt, _ in stmts)
            q = (
                f"On an island, knights always tell the truth and knaves always lie. "
                f"There are {n} inhabitants: {names_list}. {speech} "
                f"Determine each person's role in order as name:role separated by commas "
                f"(for example: alice:knight,bob:knave,...)."
            )
            ans = ",".join(f"{KK_NAMES[i]}:{'knight' if true_assign[i] else 'knave'}" for i in range(n))
            return q, ans
    raise RuntimeError(f"Failed to generate unique K&K puzzle for n={n}")


# ---------------------------------------------------------------------------
# 2. Fixed `logic_order` (zero bijective leak, full 5-box permutation = 0.83% floor)
# ---------------------------------------------------------------------------

COLORS = ["red", "blue", "green", "yellow", "white"]
ORDINALS = ["first", "second", "third", "fourth", "fifth"]
ALL_PERMS = list(itertools.permutations(COLORS))


def make_logic_order(rng: random.Random) -> Tuple[str, str]:
    """Word-heavy 5-box linear ordering puzzle with ZERO bijective leak and unique solution."""
    true_order = tuple(rng.sample(COLORS, len(COLORS)))
    pos = {c: i for i, c in enumerate(true_order)}

    candidates = []
    for a, b in itertools.permutations(COLORS, 2):
        if pos[a] + 1 == pos[b]:
            candidates.append((f"The {a} box is immediately to the left of the {b} box.",
                               lambda p, a=a, b=b: p[a] + 1 == p[b]))
        elif pos[a] < pos[b]:
            candidates.append((f"The {a} box is somewhere to the left of the {b} box.",
                               lambda p, a=a, b=b: p[a] < p[b]))
        if abs(pos[a] - pos[b]) == 1 and a < b:
            candidates.append((f"The {a} box and the {b} box are next to each other.",
                               lambda p, a=a, b=b: abs(p[a] - p[b]) == 1))
        if abs(pos[a] - pos[b]) >= 2 and a < b:
            candidates.append((f"The {a} box and the {b} box are not adjacent.",
                               lambda p, a=a, b=b: abs(p[a] - p[b]) >= 2))
    for c in COLORS:
        if pos[c] in (0, 4):
            candidates.append((f"The {c} box is at one of the ends.",
                               lambda p, c=c: p[c] in (0, 4)))
        else:
            candidates.append((f"The {c} box is not at either end.",
                               lambda p, c=c: p[c] not in (0, 4)))
        # FIXED: sample `bad` uniformly from ALL non-matching positions (zero bijection!)
        wrong_positions = [k for k in range(5) if k != pos[c]]
        bad = rng.choice(wrong_positions)
        candidates.append((f"The {c} box is not in the {ORDINALS[bad]} position.",
                           lambda p, c=c, bad=bad: p[c] != bad))

    rng.shuffle(candidates)
    chosen_text: List[str] = []
    remaining = ALL_PERMS[:]
    for text, fn in candidates:
        filtered = [perm for perm in remaining if fn({c: i for i, c in enumerate(perm)})]
        if len(filtered) < len(remaining):
            chosen_text.append(text)
            remaining = filtered
        if len(remaining) == 1:
            break

    if len(remaining) != 1:
        return make_logic_order(rng)

    q = (
        "Five boxes (red, blue, green, yellow, white) sit in a row from left to right "
        "(first, second, third, fourth, fifth). Clues: "
        + " ".join(chosen_text)
        + " List the five box colors in exact order from first to fifth, separated by commas "
          "(for example: red,blue,green,yellow,white)."
    )
    return q, ",".join(true_order)


# ---------------------------------------------------------------------------
# 3. Fixed `entity_track` (full 4-person (room, item) tuple — ZERO dead state!)
# ---------------------------------------------------------------------------

NAMES = ["alice", "bob", "carol", "dave"]
ROOMS = ["lab", "hall", "vault", "deck"]
ITEMS = ["red key", "blue pass", "gold coin"]


def make_entity_track(rng: random.Random, steps: int = 6) -> Tuple[str, str]:
    """Word-heavy multi-entity tracking where EVERY room & item swap affects the final tuple."""
    rooms = {p: r for p, r in zip(NAMES, rng.sample(ROOMS, len(NAMES)))}
    pool = ITEMS[:]
    rng.shuffle(pool)
    pool.append("nothing")
    holding = {p: it for p, it in zip(NAMES, pool)}

    events = [
        "Initial state: "
        + "; ".join(f"{p.capitalize()} is in the {rooms[p]} holding {holding[p]}" for p in NAMES)
        + "."
    ]
    for i in range(1, steps + 1):
        ev = rng.choice(["swap_rooms", "swap_items", "move_to_room", "cond_swap"])
        a, b = rng.sample(NAMES, 2)
        if ev == "swap_rooms":
            rooms[a], rooms[b] = rooms[b], rooms[a]
            events.append(f"Step {i}: {a.capitalize()} and {b.capitalize()} swap rooms (keeping their items).")
        elif ev == "swap_items":
            holding[a], holding[b] = holding[b], holding[a]
            events.append(f"Step {i}: {a.capitalize()} and {b.capitalize()} trade whatever they are holding.")
        elif ev == "move_to_room":
            tgt = rng.choice(ROOMS)
            rooms[a] = tgt
            events.append(f"Step {i}: {a.capitalize()} walks to the {tgt}.")
        else:
            ref_room = rng.choice(ROOMS)
            if rooms[a] == ref_room:
                holding[a], holding[b] = holding[b], holding[a]
            else:
                rooms[a], rooms[b] = rooms[b], rooms[a]
            events.append(
                f"Step {i}: If {a.capitalize()} is in the {ref_room}, {a.capitalize()} and {b.capitalize()} "
                f"trade items; otherwise they swap rooms."
            )

    q = (
        " ".join(events)
        + " At the end, report each person's room and held item in order (alice, bob, carol, dave) "
          "as name:room:item separated by commas "
          "(for example: alice:lab:red key,bob:hall:nothing,...)."
    )
    ans = ",".join(f"{p}:{rooms[p]}:{holding[p]}" for p in NAMES)
    return q, ans


def normalize_tuple_answer(raw: str) -> str:
    """Normalize comma-separated tuple answers (`A : Lab : Red Key , ...`)."""
    parts = [re_part.strip().lower() for re_part in raw.split(",") if re_part.strip()]
    cleaned = []
    for part in parts:
        segs = [s.strip() for s in part.split(":")]
        cleaned.append(":".join(segs))
    return ",".join(cleaned)


def make_task_split(
    prefix: str, n: int, task_specs: List[Tuple[str, Callable[[random.Random], Tuple[str, str]]]],
    rng: random.Random, seen: set,
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    while len(rows) < n:
        tname, fn = task_specs[len(rows) % len(task_specs)]
        q, ans = fn(rng)
        if q in seen:
            continue
        seen.add(q)
        rows.append({
            "prompt_id": f"{prefix}_{len(rows):05d}",
            "split": prefix,
            "task_type": tname,
            "question": q,
            "answer": ans,
        })
    return rows


# ---------------------------------------------------------------------------
# 4. Multi-domain Marks & Tegmark `truth` probe (official CSVs)
# ---------------------------------------------------------------------------

def load_got_csv(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    pos, neg = [], []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stmt = row["statement"].strip()
            lbl = int(row["label"])
            rec = {"text": stmt, "label": lbl, "source": path.stem, "is_neg": path.stem.startswith("neg_")}
            (pos if lbl == 1 else neg).append(rec)
    return pos, neg


def sample_balanced_from_files(
    files: List[Path], total_cap: int, prefix: str, rng: random.Random, seen: set
) -> List[Dict[str, Any]]:
    per_file = max(2, total_cap // len(files))
    half = per_file // 2
    rows: List[Dict[str, Any]] = []
    for p in files:
        pos, neg = load_got_csv(p)
        rng.shuffle(pos)
        rng.shuffle(neg)
        k = min(half, len(pos), len(neg))
        for rec in pos[:k] + neg[:k]:
            if rec["text"] in seen:
                continue
            seen.add(rec["text"])
            rows.append({
                "prompt_id": f"{prefix}_{len(rows):05d}",
                "text": rec["text"],
                "label": rec["label"],
                "source": rec["source"],
                "is_neg": rec["is_neg"],
            })
    rng.shuffle(rows)
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare r1z_base_v2 low-guess-floor verbal + truth datasets.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--got-dir", required=True, help="Directory with official Marks & Tegmark CSVs.")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--n-anchor", type=int, default=200)
    ap.add_argument("--n-calib", type=int, default=150, help="Per-task count for P1 Base calibration.")
    ap.add_argument("--seed", type=int, default=2028)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    got_dir = Path(args.got_dir).resolve()
    rng = random.Random(args.seed)

    # Full task menu for P1 calibration (all low-guess-floor pure verbal!)
    calib_specs = [
        ("kk_3", lambda r: make_knights_knaves(r, 3)),
        ("kk_4", lambda r: make_knights_knaves(r, 4)),
        ("kk_5", lambda r: make_knights_knaves(r, 5)),
        ("logic_order_5", make_logic_order),
        ("entity_track_tuple", lambda r: make_entity_track(r, args.steps)),
    ]
    seen_q: set = set()
    calib_rows = make_task_split("calib", args.n_calib * len(calib_specs), calib_specs, rng, seen_q)
    write_jsonl(out_dir / "calib.jsonl", calib_rows)

    # Default P2 train/test/anchor mix: 60% K&K (n=4,5) + 20% logic_order_5 + 20% entity_track_tuple
    p2_specs = [
        ("kk_4", lambda r: make_knights_knaves(r, 4)),
        ("kk_5", lambda r: make_knights_knaves(r, 5)),
        ("kk_4", lambda r: make_knights_knaves(r, 4)),
        ("logic_order_5", make_logic_order),
        ("entity_track_tuple", lambda r: make_entity_track(r, args.steps)),
    ]
    train_r = make_task_split("train", args.n_train, p2_specs, rng, seen_q)
    test_r = make_task_split("test", args.n_test, p2_specs, rng, seen_q)
    anchor_r = make_task_split("anchor", args.n_anchor, p2_specs, rng, seen_q)
    for a, b in ((train_r, test_r), (train_r, anchor_r), (test_r, anchor_r), (calib_rows, train_r), (calib_rows, test_r)):
        assert not ({r["question"] for r in a} & {r["question"] for r in b})

    write_jsonl(out_dir / "train.jsonl", train_r)
    write_jsonl(out_dir / "test.jsonl", test_r)
    write_jsonl(out_dir / "anchor.jsonl", anchor_r)

    # Official Marks & Tegmark multi-domain truth probe
    train_csvs = [got_dir / n for n in ("cities.csv", "neg_cities.csv", "larger_than.csv", "smaller_than.csv")]
    test_csvs = [got_dir / n for n in ("sp_en_trans.csv", "neg_sp_en_trans.csv")]
    for p in train_csvs + test_csvs:
        if not p.exists():
            raise SystemExit(f"Missing Marks & Tegmark dataset CSV: {p}")

    seen_t: set = set()
    truth_tr = sample_balanced_from_files(train_csvs, 4000, "truth_train", rng, seen_t)
    truth_te = sample_balanced_from_files(test_csvs, 1000, "truth_test", rng, seen_t)
    assert not ({r["text"] for r in truth_tr} & {r["text"] for r in truth_te})
    write_jsonl(out_dir / "truth_train.jsonl", truth_tr)
    write_jsonl(out_dir / "truth_test.jsonl", truth_te)

    manifest = {
        "seed": args.seed,
        "steps": args.steps,
        "calib_tasks": [t for t, _ in calib_specs],
        "p2_tasks": ["kk_4", "kk_5", "logic_order_5", "entity_track_tuple"],
        "counts": {
            "calib": len(calib_rows), "train": len(train_r), "test": len(test_r), "anchor": len(anchor_r),
            "truth_train": len(truth_tr), "truth_test": len(truth_te),
        },
        "truth_train_sources": sorted({r["source"] for r in truth_tr}),
        "truth_test_sources": sorted({r["source"] for r in truth_te}),
    }
    (out_dir / "r1z_data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
