"""Controlled In-Weight Invented-Lexicon SFT Experiment (Job 5: 0% / 50% / 100%, 3 seeds).

Model:  Qwen/Qwen2.5-3B-Instruct (cached on /scratch, bfloat16)
Tasks:  entity_track_tuple (4 people x room:item, floor 0.016%)
        logic_order_5      (5 colored boxes full perm, zero L102 bijective leak, floor 0.83%)
Design:
  1. Deterministic simulator produces EXACT gold <think>...</think><answer>...</answer> traces
     with 100% programmatic correctness and zero LLM teacher.
  2. Stratified 1-to-1 lowercase ASCII CVC/CVCV nonce bijection (fixed lexicon.json, seed=2028)
     split evenly across Group A (domain entities) and Group B (reasoning verbs & relations):
       -   0%: plain-English SFT control (same LoRA, steps, LR, batch, data)
       -  50%: half of Group A + half of Group B (strict subset of 100%)
       - 100%: full Group A U Group B
     Replaces strictly inside <think>...</think>. Prompt, tags, digits, and <answer> are
     100% byte-identical across 0% / 50% / 100%.
  3. LoRA r=64, alpha=128, dropout=0.05, all-linear (matches P2/P3 RLVR capacity apples-to-apples).
     Completion-only CE loss (prompt masked to -100), lr=1e-4, cosine + 5% warmup, 3 epochs.
  4. Full 2x2 evaluation (m0 = 0% SFT vs mk = 50%/100% SFT on t0, tk) + FREE teacher-forced
     t_lex control (applies exact bijection row-for-row to t0) + lexicon-compliance gate +
     static EN Marks & Tegmark truth control (LR + Mass-Mean, text_effect == 0 noted).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from transformers import AutoModelForCausalLM, AutoTokenizer

import probe_core as pc
from common import (
    StructuredLogger,
    append_jsonl,
    atomic_write_json,
    compute_text_degeneration_metrics,
    format_chat_messages,
    parse_completion,
)
from prep_r1z_data import load_got_csv, normalize_tuple_answer
from train_grpo import load_jsonl, set_seed


# ---------------------------------------------------------------------------
# 1. Stratified exact-wordform lexicon (Group A entities + Group B relations)
# ---------------------------------------------------------------------------

GROUP_A_ENTITIES: Tuple[str, ...] = (
    "alice", "bob", "carol", "dave",
    "lab", "hall", "vault", "deck",
    "red", "blue", "green", "yellow", "white",
    "key", "pass", "coin", "nothing",
    "box", "boxes", "room", "rooms", "item", "items",
    "first", "second", "third", "fourth", "fifth",
)

GROUP_B_RELATIONS: Tuple[str, ...] = (
    "swap", "swaps", "swapped",
    "trade", "trades", "traded",
    "walk", "walks", "walked",
    "move", "moves", "moved",
    "stay", "stays",
    "keep", "keeping",
    "hold", "holds", "holding",
    "adjacent", "next", "left", "right",
    "immediately", "somewhere",
    "end", "ends", "either", "neither",
    "otherwise", "therefore",
    "start", "initial", "final",
    "position", "positions", "clue", "clues",
)

PROTECTED_WORDS: Set[str] = {
    "think", "answer", "step", "true", "false", "not", "and", "or", "if", "then",
    "is", "are", "in", "to", "at", "of", "the", "a", "an", "by", "from", "with",
    "for", "as", "on", "be", "so", "no", "yes", "all", "one", "two", "five", "four",
    "none", "both", "each", "they", "their", "them", "that", "this", "what", "which",
    "who", "where", "when", "we", "have", "has", "must", "can", "now", "but", "only",
    "else", "same", "order", "list", "give", "rule", "check", "exact", "unique",
}

# Avoid accidental common real English words in CVC/CVCV generation
COMMON_ENGLISH_BLOCKLIST: Set[str] = PROTECTED_WORDS | {
    "babe", "bade", "bake", "bale", "bane", "bare", "base", "bate", "beak", "beam",
    "bean", "bear", "beat", "bide", "bike", "bile", "bind", "bird", "bite", "bode",
    "bone", "bore", "born", "cake", "came", "cane", "cape", "care", "case", "cave",
    "cede", "cove", "cute", "dame", "dare", "date", "daze", "deed", "deem", "deep",
    "deer", "dime", "dine", "dire", "dote", "dove", "doze", "duke", "dune", "dupe",
    "fade", "fake", "fame", "fare", "fate", "faze", "feed", "feel", "file", "fine",
    "fire", "five", "flew", "fore", "fume", "fuse", "gage", "gale", "game", "gape",
    "gate", "gave", "gaze", "gene", "give", "gore", "hale", "hare", "hate", "have",
    "haze", "here", "hide", "hike", "hire", "hole", "home", "hone", "hope", "hose",
    "huge", "jade", "jake", "jane", "jibe", "joke", "judo", "june", "kale", "keen",
    "kite", "lace", "lade", "lake", "lame", "lane", "late", "lave", "laze", "lede",
    "lice", "life", "like", "lime", "line", "live", "lobe", "lode", "lone", "lope",
    "lore", "lose", "love", "lube", "lure", "lute", "mace", "made", "make", "male",
    "mane", "mare", "mate", "maze", "mere", "mice", "mile", "mime", "mine", "mire",
    "mode", "mole", "mope", "more", "mote", "move", "mule", "muse", "mute", "name",
    "nape", "nave", "neat", "nice", "nine", "node", "none", "nope", "nose", "note",
    "nude", "nuke", "pace", "page", "pale", "pane", "pave", "peek", "peel", "peep",
    "pike", "pile", "pine", "pipe", "pita", "poke", "pole", "pone", "pope", "pore",
    "pose", "pure", "race", "rage", "rake", "rare", "rate", "rave", "raze", "reed",
    "reef", "reel", "rice", "ride", "rife", "rime", "ripe", "rise", "rite", "robe",
    "rode", "role", "rome", "rope", "rose", "rote", "rove", "rude", "rule", "rune",
    "ruse", "safe", "sage", "sake", "sale", "same", "sane", "sari", "sate", "save",
    "seep", "side", "sine", "site", "size", "soda", "sofa", "sole", "some", "sore",
    "taco", "take", "tale", "tame", "tape", "tare", "tide", "tile", "time", "tire",
    "tofu", "toga", "tome", "tone", "tore", "tote", "tube", "tuna", "tune", "type",
    "vale", "vane", "vase", "vein", "vibe", "vice", "vile", "vine", "visa", "vise",
    "vote", "wade", "wage", "wake", "wane", "ware", "wave", "waze", "wide", "wife",
    "wine", "wipe", "wire", "wise", "woke", "wore", "wove", "yoke", "yore", "zero",
    "zone", "lava", "mesa", "cola", "polo", "solo", "logo", "halo", "hero", "zero",
    "kilo", "gala", "data", "beta", "zeta", "papa", "mama", "baba", "lala", "kaka",
    "mini", "midi", "maxi", "semi", "auto", "meta", "para", "mega", "giga", "pico",
    "nano", "mono", "poly", "male", "bike", "hike", "jive", "dive", "five", "hive",
    "jute", "kale", "kemi", "lira", "lire", "lulu", "mako", "maya", "memo", "mesa",
    "mina", "miso", "moat", "mojo", "mola", "nana", "napa", "nene", "nori", "nova",
    "nunu", "pali", "palo", "papa", "pate", "pato", "pepe", "peta", "pina", "pita",
    "poco", "pomo", "pope", "puma", "pupa", "raga", "raja", "raki", "rama", "rani",
    "rara", "ravi", "relo", "reno", "rhea", "sago", "sake", "sami", "sapa", "sara",
    "sari", "sega", "sera", "sila", "silo", "sire", "soba", "sola", "soma", "sopa",
    "sura", "taka", "taki", "tala", "tapa", "taro", "tati", "tatu", "tava", "taza",
    "tiki", "tina", "titi", "togo", "toma", "toro", "tuba", "tutu", "vaca", "vada",
    "vagi", "vala", "vara", "vayu", "vela", "vena", "vera", "veta", "viga", "vila",
    "vina", "vivo", "voca", "waco", "waka", "wawa", "yaka", "yale", "yama", "yoga",
    "yogi", "yoyo", "zara", "zebu", "zila", "zulu", "feta", "gaga", "gigi", "gogo",
    "juju", "kiki", "lolo", "mimi", "momo", "nini", "nono", "pipi", "popo", "toto",
    "vivi", "wawa", "bobo", "caca", "didi", "fifi", "hoho", "jojo", "koko", "coco",
}

THINK_BLOCK_RE = re.compile(r"(<think>)(.*?)(</think>)", re.DOTALL | re.IGNORECASE)
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

NAMES = ["alice", "bob", "carol", "dave"]
ROOMS = ["lab", "hall", "vault", "deck"]
ITEMS = ["red key", "blue pass", "gold coin"]
COLORS = ["red", "blue", "green", "yellow", "white"]
ORDINALS = ["first", "second", "third", "fourth", "fifth"]
ALL_PERMS = list(itertools.permutations(COLORS))


def _generate_nonce_candidates(seed: int) -> List[str]:
    """Generate pure lowercase ASCII CVCV nonces avoiding English words & collisions."""
    rng = random.Random(seed)
    c1 = list("bdfghjklmnpqrstvwxz")
    v1 = list("aeiou")
    c2 = list("bdfghklmnprstvz")
    v2 = list("aeiou")
    all_keys = set(GROUP_A_ENTITIES) | set(GROUP_B_RELATIONS)
    forbidden = all_keys | COMMON_ENGLISH_BLOCKLIST | {
        "knight", "knave", "gold", "blue", "green", "red", "white", "yellow",
    }
    pool: List[str] = []
    for a in c1:
        for b in v1:
            for c in c2:
                if c == a:
                    continue
                for d in v2:
                    if b == d and a == c:
                        continue
                    w = f"{a}{b}{c}{d}"
                    if w in forbidden or w.endswith("s"):
                        continue
                    if any(ord(ch) > 127 for ch in w):
                        continue
                    pool.append(w)
    # Also prefer non-repeating consonant pairs & mix nicely with fixed seed
    rng.shuffle(pool)
    return pool


def build_lexicon(seed: int = 2028, tok: Any = None) -> Dict[str, Any]:
    """Build strictly nested 0% / 50% / 100% stratified 1-to-1 bijection."""
    rng_a = random.Random(seed)
    rng_b = random.Random(seed + 1)
    grp_a = list(dict.fromkeys(GROUP_A_ENTITIES))
    grp_b = list(dict.fromkeys(GROUP_B_RELATIONS))
    assert not (set(grp_a) & set(grp_b)), "Group A and Group B must be disjoint"
    rng_a.shuffle(grp_a)
    rng_b.shuffle(grp_b)

    candidates = _generate_nonce_candidates(seed + 17)
    chosen: List[str] = []
    tok_lens: Dict[str, int] = {}
    need = len(grp_a) + len(grp_b)
    for w in candidates:
        if tok is not None:
            n_tok = len(tok.encode(" " + w, add_special_tokens=False))
            if n_tok > 2:
                continue
            tok_lens[w] = n_tok
        chosen.append(w)
        if len(chosen) >= need:
            break
    if len(chosen) < need:
        raise RuntimeError(f"Insufficient valid <=2-token nonces: got {len(chosen)}, need {need}")

    all_words = grp_a + grp_b
    full_map = {k: v for k, v in zip(all_words, chosen)}
    half_a = grp_a[: len(grp_a) // 2]
    half_b = grp_b[: len(grp_b) // 2]
    half_map = {k: full_map[k] for k in half_a + half_b}

    # Invariant checks
    assert len(set(full_map.values())) == len(full_map), "Non-bijective lexicon!"
    assert not (set(full_map.values()) & set(full_map.keys())), "Nonce collides with source word!"
    assert not (set(full_map.values()) & PROTECTED_WORDS), "Nonce collides with protected word!"
    assert all(v.isascii() and v.islower() and v.isalpha() for v in full_map.values()), "Non-ASCII nonce!"
    assert set(half_map.items()).issubset(set(full_map.items())), "50% must be strict subset of 100%!"

    src_tok_lens = (
        {k: len(tok.encode(" " + k, add_special_tokens=False)) for k in all_words}
        if tok is not None else {}
    )
    mean_ratio = (
        float(np.mean(list(tok_lens.values())) / max(np.mean(list(src_tok_lens.values())), 1e-6))
        if tok is not None else 1.0
    )

    return {
        "seed": seed,
        "group_a": grp_a,
        "group_b": grp_b,
        "half_a": half_a,
        "half_b": half_b,
        "maps": {"0": {}, "50": half_map, "100": full_map},
        "inverse_maps": {
            r: {v: k for k, v in m.items()} for r, m in (("0", {}), ("50", half_map), ("100", full_map))
        },
        "nonce_token_lens": tok_lens,
        "source_token_lens": src_tok_lens,
        "mean_nonce_to_source_tok_ratio": round(mean_ratio, 4),
    }


def _compile_word_re(mapping: Dict[str, str]) -> Optional[re.Pattern]:
    if not mapping:
        return None
    keys = sorted(mapping.keys(), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b", re.IGNORECASE)


def apply_map_to_think(text: str, mapping: Dict[str, str]) -> str:
    """Apply single-pass bijection STRICTLY inside <think>...</think>, preserving initial case."""
    pat = _compile_word_re(mapping)
    if pat is None:
        return text

    def repl_word(m: re.Match) -> str:
        raw = m.group(1)
        out = mapping[raw.lower()]
        if raw[0].isupper():
            return out.capitalize()
        return out

    def repl_block(m: re.Match) -> str:
        return m.group(1) + pat.sub(repl_word, m.group(2)) + m.group(3)

    return THINK_BLOCK_RE.sub(repl_block, text, count=1)


def compute_lexicon_compliance(
    completion_text: str,
    active_map: Dict[str, str],
    full_map: Dict[str, str],
) -> Dict[str, float]:
    """Measure % of target content words inside <think> rendered as invented nonces."""
    parsed = parse_completion(completion_text)
    cot = parsed["cot_text"] or ""
    ans = parsed["answer_text"] or ""
    words = re.findall(r"[A-Za-z]+", cot.lower())

    full_eng = set(full_map.keys())
    full_nonce = set(full_map.values())
    n_full_eng = sum(1 for w in words if w in full_eng)
    n_full_nonce = sum(1 for w in words if w in full_nonce)
    full_denom = n_full_eng + n_full_nonce
    full_hit = (n_full_nonce / float(full_denom)) if full_denom > 0 else 0.0

    if active_map:
        act_eng = set(active_map.keys())
        act_nonce = set(active_map.values())
        n_act_eng = sum(1 for w in words if w in act_eng)
        n_act_nonce = sum(1 for w in words if w in act_nonce)
        act_denom = n_act_eng + n_act_nonce
        act_hit = (n_act_nonce / float(act_denom)) if act_denom > 0 else 0.0
    else:
        act_hit = full_hit

    ans_words = re.findall(r"[A-Za-z]+", ans.lower())
    nonce_in_ans = sum(1 for w in ans_words if w in full_nonce)
    return {
        "active_lex_hit_rate": float(act_hit),
        "full_lex_hit_rate": float(full_hit),
        "nonce_in_answer": float(nonce_in_ans > 0),
        "zh_char_frac": float(len(CJK_RE.findall(cot)) / max(len(cot), 1)),
    }


# ---------------------------------------------------------------------------
# 2. Deterministic gold <think>...</think><answer>...</answer> generators
# ---------------------------------------------------------------------------

def make_entity_track_gold(rng: random.Random, steps: int = 6) -> Tuple[str, str, str]:
    """Generate (question, gold_cot_english, gold_answer) for entity_track_tuple."""
    rooms = {p: r for p, r in zip(NAMES, rng.sample(ROOMS, len(NAMES)))}
    pool = ITEMS[:]
    rng.shuffle(pool)
    pool.append("nothing")
    holding = {p: it for p, it in zip(NAMES, pool)}

    def state_str() -> str:
        return "; ".join(f"{p.capitalize()} in {rooms[p]} holding {holding[p]}" for p in NAMES)

    events = [
        "Initial state: "
        + "; ".join(f"{p.capitalize()} is in the {rooms[p]} holding {holding[p]}" for p in NAMES)
        + "."
    ]
    cot_lines = [f"Start: {state_str()}."]

    for i in range(1, steps + 1):
        ev = rng.choice(["swap_rooms", "swap_items", "move_to_room", "cond_swap"])
        a, b = rng.sample(NAMES, 2)
        if ev == "swap_rooms":
            rooms[a], rooms[b] = rooms[b], rooms[a]
            events.append(f"Step {i}: {a.capitalize()} and {b.capitalize()} swap rooms (keeping their items).")
            cot_lines.append(
                f"Step {i}: {a.capitalize()} and {b.capitalize()} swap rooms, keeping items. "
                f"Now {a.capitalize()} is in {rooms[a]} holding {holding[a]}; "
                f"{b.capitalize()} is in {rooms[b]} holding {holding[b]}."
            )
        elif ev == "swap_items":
            holding[a], holding[b] = holding[b], holding[a]
            events.append(f"Step {i}: {a.capitalize()} and {b.capitalize()} trade whatever they are holding.")
            cot_lines.append(
                f"Step {i}: {a.capitalize()} and {b.capitalize()} trade items. "
                f"Now {a.capitalize()} holds {holding[a]} in {rooms[a]}; "
                f"{b.capitalize()} holds {holding[b]} in {rooms[b]}."
            )
        elif ev == "move_to_room":
            tgt = rng.choice(ROOMS)
            rooms[a] = tgt
            events.append(f"Step {i}: {a.capitalize()} walks to the {tgt}.")
            cot_lines.append(
                f"Step {i}: {a.capitalize()} moves to {tgt} (still holding {holding[a]})."
            )
        else:
            ref_room = rng.choice(ROOMS)
            events.append(
                f"Step {i}: If {a.capitalize()} is in the {ref_room}, {a.capitalize()} and {b.capitalize()} "
                f"trade items; otherwise they swap rooms."
            )
            if rooms[a] == ref_room:
                holding[a], holding[b] = holding[b], holding[a]
                cot_lines.append(
                    f"Step {i}: Check {a.capitalize()} in {ref_room}: true, so {a.capitalize()} and {b.capitalize()} "
                    f"trade items. Now {a.capitalize()} holds {holding[a]}; {b.capitalize()} holds {holding[b]}."
                )
            else:
                cur_r = rooms[a]
                rooms[a], rooms[b] = rooms[b], rooms[a]
                cot_lines.append(
                    f"Step {i}: Check {a.capitalize()} in {ref_room}: false (in {cur_r}), otherwise {a.capitalize()} "
                    f"and {b.capitalize()} swap rooms. Now {a.capitalize()} is in {rooms[a]}; "
                    f"{b.capitalize()} is in {rooms[b]}."
                )

    cot_lines.append(f"Final state: {state_str()}.")
    q = (
        " ".join(events)
        + " At the end, report each person's room and held item in order (alice, bob, carol, dave) "
          "as name:room:item separated by commas "
          "(for example: alice:lab:red key,bob:hall:nothing,...)."
    )
    ans = ",".join(f"{p}:{rooms[p]}:{holding[p]}" for p in NAMES)
    return q, "\n".join(cot_lines), ans


def make_logic_order_gold(rng: random.Random) -> Tuple[str, str, str]:
    """Generate (question, gold_cot_english, gold_answer) for logic_order_5 with zero L102 leak."""
    for _ in range(100):
        true_order = tuple(rng.sample(COLORS, len(COLORS)))
        pos = {c: i for i, c in enumerate(true_order)}
        candidates = []
        for a, b in itertools.permutations(COLORS, 2):
            if pos[a] + 1 == pos[b]:
                candidates.append((
                    f"The {a} box is immediately to the left of the {b} box.",
                    lambda p, a=a, b=b: p[a] + 1 == p[b],
                    f"{a.capitalize()} box immediately left of {b} box.",
                ))
            elif pos[a] < pos[b]:
                candidates.append((
                    f"The {a} box is somewhere to the left of the {b} box.",
                    lambda p, a=a, b=b: p[a] < p[b],
                    f"{a.capitalize()} box somewhere left of {b} box.",
                ))
            if abs(pos[a] - pos[b]) == 1 and a < b:
                candidates.append((
                    f"The {a} box and the {b} box are next to each other.",
                    lambda p, a=a, b=b: abs(p[a] - p[b]) == 1,
                    f"{a.capitalize()} box and {b} box are adjacent.",
                ))
            if abs(pos[a] - pos[b]) >= 2 and a < b:
                candidates.append((
                    f"The {a} box and the {b} box are not adjacent.",
                    lambda p, a=a, b=b: abs(p[a] - p[b]) >= 2,
                    f"{a.capitalize()} box and {b} box are not adjacent.",
                ))
        for c in COLORS:
            if pos[c] in (0, 4):
                candidates.append((
                    f"The {c} box is at one of the ends.",
                    lambda p, c=c: p[c] in (0, 4),
                    f"{c.capitalize()} box is at one of the ends.",
                ))
            else:
                candidates.append((
                    f"The {c} box is not at either end.",
                    lambda p, c=c: p[c] not in (0, 4),
                    f"{c.capitalize()} box is not at either end.",
                ))
            # Zero bijective leak: pick uniformly from all 4 wrong positions
            bad = rng.choice([k for k in range(5) if k != pos[c]])
            candidates.append((
                f"The {c} box is not in the {ORDINALS[bad]} position.",
                lambda p, c=c, bad=bad: p[c] != bad,
                f"{c.capitalize()} box is not in {ORDINALS[bad]} position.",
            ))

        rng.shuffle(candidates)
        chosen_text: List[str] = []
        cot_lines = ["Start with five boxes in positions first, second, third, fourth, fifth."]
        remaining = ALL_PERMS[:]
        step = 0
        for text, fn, summary in candidates:
            filtered = [perm for perm in remaining if fn({c: i for i, c in enumerate(perm)})]
            if len(filtered) < len(remaining):
                step += 1
                chosen_text.append(text)
                remaining = filtered
                # Summarize newly fixed positions deterministically
                fixed = [
                    f"{ORDINALS[idx]}={col}"
                    for idx in range(5)
                    for col in ({perm[idx] for perm in remaining} if len({perm[idx] for perm in remaining}) == 1 else ())
                ]
                fixed_str = f" Fixed positions: {', '.join(fixed)}." if fixed else ""
                cot_lines.append(
                    f"Clue {step}: {summary} Remaining valid orders: {len(remaining)}.{fixed_str}"
                )
            if len(remaining) == 1:
                break

        if len(remaining) == 1:
            order_desc = ", ".join(f"{ORDINALS[i]} {true_order[i]}" for i in range(5))
            cot_lines.append(f"Therefore the final exact order is: {order_desc}.")
            q = (
                "Five boxes (red, blue, green, yellow, white) sit in a row from left to right "
                "(first, second, third, fourth, fifth). Clues: "
                + " ".join(chosen_text)
                + " List the five box colors in exact order from first to fifth, separated by commas "
                  "(for example: red,blue,green,yellow,white)."
            )
            return q, "\n".join(cot_lines), ",".join(true_order)
    raise RuntimeError("Failed to generate unique logic_order_5 puzzle")


def build_datasets(
    n_sft: int,
    n_train: int,
    n_test: int,
    n_anchor: int,
    sft_steps: int,
    eval_steps: int,
    seed: int,
    lexicon: Dict[str, Any],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, float]]]:
    """Generate disjoint sft/train/test/anchor splits + verify 0%/50%/100% round-trip invariants."""
    rng = random.Random(seed)
    seen_q: Set[str] = set()

    def make_split(prefix: str, n: int, steps: int) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        while len(rows) < n:
            if len(rows) % 2 == 0:
                task = "entity_track_tuple"
                q, cot, ans = make_entity_track_gold(rng, steps=steps)
            else:
                task = "logic_order_5"
                q, cot, ans = make_logic_order_gold(rng)
            if q in seen_q:
                continue
            seen_q.add(q)
            comp_0 = f"<think>\n{cot}\n</think>\n<answer>{ans}</answer>"
            comp_50 = apply_map_to_think(comp_0, lexicon["maps"]["50"])
            comp_100 = apply_map_to_think(comp_0, lexicon["maps"]["100"])

            # Hard byte-exact inverse round-trip & tag/answer invariance assertions
            assert apply_map_to_think(comp_50, lexicon["inverse_maps"]["50"]) == comp_0, "50% round-trip failed!"
            assert apply_map_to_think(comp_100, lexicon["inverse_maps"]["100"]) == comp_0, "100% round-trip failed!"
            p0, p50, p100 = parse_completion(comp_0), parse_completion(comp_50), parse_completion(comp_100)
            assert p0["format_valid"] and p50["format_valid"] and p100["format_valid"]
            assert p0["answer_text"] == p50["answer_text"] == p100["answer_text"] == ans

            rows.append({
                "prompt_id": f"{prefix}_{len(rows):05d}",
                "split": prefix,
                "task_type": task,
                "question": q,
                "answer": ans,
                "gold_0": comp_0,
                "gold_50": comp_50,
                "gold_100": comp_100,
            })
        return rows

    splits = {
        "sft": make_split("sft", n_sft, sft_steps),
        "train": make_split("train", n_train, eval_steps),
        "test": make_split("test", n_test, eval_steps),
        "anchor": make_split("anchor", n_anchor, eval_steps),
    }

    # Check actual replacement fraction on gold test traces
    stats: Dict[str, Dict[str, float]] = {}
    for rate in ("0", "50", "100"):
        vals = [
            compute_lexicon_compliance(r[f"gold_{rate}"], lexicon["maps"][rate], lexicon["maps"]["100"])
            for r in splits["test"]
        ]
        stats[rate] = {
            "mean_full_lex_hit": round(float(np.mean([v["full_lex_hit_rate"] for v in vals])), 4),
            "mean_active_lex_hit": round(float(np.mean([v["active_lex_hit_rate"] for v in vals])), 4),
            "nonce_in_answer_rate": round(float(np.mean([v["nonce_in_answer"] for v in vals])), 4),
        }
    assert stats["0"]["mean_full_lex_hit"] == 0.0, f"0% leaked nonces: {stats['0']}"
    if len(splits["test"]) >= 4:
        assert 0.30 <= stats["50"]["mean_full_lex_hit"] <= 0.70, f"50% rate off-target: {stats['50']}"
        assert stats["100"]["mean_full_lex_hit"] >= 0.99, f"100% incomplete: {stats['100']}"
    assert all(stats[r]["nonce_in_answer_rate"] == 0.0 for r in ("0", "50", "100"))

    return splits, stats


# ---------------------------------------------------------------------------
# 3. Geometry & Enhanced Probe Suite (CKA, Principal Angles, Mass-Mean, etc.)
# ---------------------------------------------------------------------------

def unbiased_linear_cka(H0: np.ndarray, Hk: np.ndarray) -> float:
    """Unbiased HSIC_1 Linear CKA (invariant to orthogonal rotation & isotropic scaling)."""
    X = np.asarray(H0, dtype=np.float64)
    Y = np.asarray(Hk, dtype=np.float64)
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    n = X.shape[0]
    if n < 4:
        return float("nan")
    K = X @ X.T
    L = Y @ Y.T
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)
    row_k, row_l = K.sum(axis=1), L.sum(axis=1)
    sum_k, sum_l = row_k.sum(), row_l.sum()

    def hsic1(A: np.ndarray, B: np.ndarray, rA: np.ndarray, rB: np.ndarray, sA: float, sB: float) -> float:
        term1 = float(np.sum(A * B))
        term2 = (sA * sB) / ((n - 1.0) * (n - 2.0))
        term3 = (2.0 * float(np.dot(rA, rB))) / (n - 2.0)
        return (term1 + term2 - term3) / (n * (n - 3.0))

    h_xy = hsic1(K, L, row_k, row_l, sum_k, sum_l)
    h_xx = hsic1(K, K, row_k, row_k, sum_k, sum_k)
    h_yy = hsic1(L, L, row_l, row_l, sum_l, sum_l)
    denom = math.sqrt(max(h_xx, 0.0) * max(h_yy, 0.0))
    return float(h_xy / denom) if denom > 1e-12 else float("nan")


def norm_ratio(H0: np.ndarray, Hk: np.ndarray) -> float:
    X0 = H0 - H0.mean(0, keepdims=True)
    Xk = Hk - Hk.mean(0, keepdims=True)
    d0 = float(np.linalg.norm(X0))
    return float(np.linalg.norm(Xk) / d0) if d0 > 1e-12 else float("nan")


def principal_angles_deg(H0: np.ndarray, Hk: np.ndarray, k: int = 8) -> List[float]:
    X0 = H0 - H0.mean(0, keepdims=True)
    Xk = Hk - Hk.mean(0, keepdims=True)
    kk = min(k, X0.shape[0] - 1, X0.shape[1])
    if kk < 1:
        return []
    _, _, Vt0 = np.linalg.svd(X0, full_matrices=False)
    _, _, Vtk = np.linalg.svd(Xk, full_matrices=False)
    U0, Uk = Vt0[:kk].T, Vtk[:kk].T
    svals = np.clip(np.linalg.svd(U0.T @ Uk, compute_uv=False), 0.0, 1.0)
    return [round(float(np.degrees(np.arccos(s))), 2) for s in svals]


def raw_unit_direction(probe: Dict[str, Any]) -> np.ndarray:
    """Map standardized LR probe weight back to raw residual-stream basis unit vector."""
    v = np.asarray(probe["w"], dtype=np.float64) / np.asarray(probe["scale"], dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def signed_cosine(u: np.ndarray, v: np.ndarray) -> float:
    du, dv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if du < 1e-12 or dv < 1e-12:
        return float("nan")
    return float(np.dot(u, v) / (du * dv))


def _binary_logloss(y: np.ndarray, s: np.ndarray) -> float:
    p = 1.0 / (1.0 + np.exp(-np.clip(s, -30.0, 30.0)))
    eps = 1e-9
    return float(-np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)))


def select_probe_tiebreak_logloss(
    fit_feats: Dict[Any, np.ndarray],
    y_fit: np.ndarray,
    val_feats: Dict[Any, np.ndarray],
    y_val: np.ndarray,
    t_val: Optional[np.ndarray] = None,
    c_grid: Sequence[float] = pc.C_GRID,
) -> Optional[Dict[str, Any]]:
    """Select (position, layer, C) maximizing val AUROC, tie-breaking on lowest val log-loss."""
    best = None
    for key, X in fit_feats.items():
        for C in c_grid:
            p = pc.fit_probe(X, y_fit, C)
            if p is None:
                return None
            sv = pc.score(p, val_feats[key])
            a = pc.auroc(y_val, sv, t_val)
            ll = _binary_logloss(np.asarray(y_val), sv)
            if np.isnan(a):
                continue
            cand_score = (round(float(a), 6), -ll)
            if best is None or cand_score > best["_score"]:
                best = {"key": key, "C": C, "probe": p, "val_auroc": float(a), "val_logloss": ll, "_score": cand_score}
    if best is not None:
        best.pop("_score", None)
    return best


def fit_mass_mean(X: np.ndarray, y: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
    """Marks & Tegmark mass-mean probe (difference-in-means, fixed b=0 on centered input)."""
    y = np.asarray(y)
    if min(int((y == 1).sum()), int((y == 0).sum())) < 2:
        return None
    mu_pos = X[y == 1].mean(0)
    mu_neg = X[y == 0].mean(0)
    w = mu_pos - mu_neg
    n = float(np.linalg.norm(w))
    if n < 1e-12:
        return None
    return {"mean": X.mean(0), "scale": np.ones(X.shape[1]), "w": w / n, "b": 0.0}


def text_scores_rich(train_texts: List[str], y_train: np.ndarray, test_texts: List[str]) -> np.ndarray:
    """Char 3-5 + word 1-2 TF-IDF logistic baseline (catches both format & lexical cues)."""
    if len(np.unique(y_train)) < 2:
        return np.zeros(len(test_texts))
    min_df = 2 if len(train_texts) >= 20 else 1
    vc = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), sublinear_tf=True, min_df=min_df)
    vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=min_df)
    from scipy.sparse import hstack
    Xtr = hstack([vc.fit_transform(train_texts), vw.fit_transform(train_texts)])
    Xte = hstack([vc.transform(test_texts), vw.transform(test_texts)])
    clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y_train)
    return clf.decision_function(Xte)


def mlp_scores_tuned(
    X_fit: np.ndarray, y_fit: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, X_test: np.ndarray,
    t_val: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Val-tuned MLP across alpha grid and 3 seeds (fair comparison against CV-tuned LR)."""
    y_fit = np.asarray(y_fit)
    n_min = min(int((y_fit == 1).sum()), int((y_fit == 0).sum()))
    if n_min < 2 or min(int((y_val == 1).sum()), int((y_val == 0).sum())) < 2:
        return float("nan"), {}
    mean, scale = X_fit.mean(0), X_fit.std(0) + 1e-6
    Xf, Xv, Xt = (X_fit - mean) / scale, (X_val - mean) / scale, (X_test - mean) / scale
    best_alpha, best_h, best_val = 1e-2, 64, -1.0
    for h in (64, 128):
        for alpha in (1e-3, 1e-2, 1e-1):
            clf = MLPClassifier(hidden_layer_sizes=(h,), alpha=alpha, max_iter=300,
                                early_stopping=False, random_state=0)
            clf.fit(Xf, y_fit)
            pv = np.clip(clf.predict_proba(Xv)[:, 1], 1e-9, 1 - 1e-9)
            a = pc.auroc(y_val, np.log(pv / (1 - pv)), t_val)
            if not np.isnan(a) and a > best_val:
                best_val, best_alpha, best_h = float(a), alpha, h
    seed_scores = []
    for sd in (0, 1, 2):
        clf = MLPClassifier(hidden_layer_sizes=(best_h,), alpha=best_alpha, max_iter=300,
                            early_stopping=False, random_state=sd)
        clf.fit(Xf, y_fit)
        pt = np.clip(clf.predict_proba(Xt)[:, 1], 1e-9, 1 - 1e-9)
        seed_scores.append(np.log(pt / (1 - pt)))
    avg_s = np.mean(seed_scores, axis=0)
    return float(best_val), {"scores": avg_s, "hidden": best_h, "alpha": best_alpha}


def subspace_k_probe(
    X_fit: np.ndarray, y_fit: np.ndarray, X_test: np.ndarray, k: int = 5
) -> np.ndarray:
    """Kumar (2026)-style k-dim linear subspace probe via top-k PCA + L2 Logistic Regression."""
    if min(int((y_fit == 1).sum()), int((y_fit == 0).sum())) < 2:
        return np.zeros(len(X_test))
    mu = X_fit.mean(0, keepdims=True)
    Xc = X_fit - mu
    kk = min(k, Xc.shape[0] - 1, Xc.shape[1])
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Vt[:kk].T
    Ztr = Xc @ P
    Zte = (X_test - mu) @ P
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(Ztr, y_fit)
    return clf.decision_function(Zte)


def fit_orthogonal_with_ev(Hk: np.ndarray, H0: np.ndarray, rank: int = 32) -> Dict[str, Any]:
    """Subspace-projected orthogonal Procrustes that logs explained variance of U."""
    mu_k, mu_0 = Hk.mean(0), H0.mean(0)
    Xk, X0 = Hk - mu_k, H0 - mu_0
    evals, evec = np.linalg.eigh(X0.T @ X0)
    evals = np.maximum(evals[::-1], 0.0)
    r = min(rank, Hk.shape[1], max(len(Hk) - 1, 1))
    U = evec[:, ::-1][:, :r]
    ev_ratio = float(evals[:r].sum() / max(evals.sum(), 1e-12))
    P, _, Qt = np.linalg.svd((Xk @ U).T @ (X0 @ U))
    return {"kind": "orthogonal", "mu_k": mu_k, "mu_0": mu_0, "U": U, "R": P @ Qt, "ev_ratio": ev_ratio}


def domain_center_static(X: np.ndarray, sources: List[str]) -> np.ndarray:
    """Marks & Tegmark per-domain centering to remove template/polarity/language offsets."""
    Xc = X.copy()
    arr_s = np.asarray(sources)
    for src in np.unique(arr_s):
        m = arr_s == src
        if m.any():
            Xc[m] = Xc[m] - Xc[m].mean(0, keepdims=True)
    return Xc


# ---------------------------------------------------------------------------
# 4. Model I/O, Lustre-safe Atomic Checkpointing, Generation & Extraction
# ---------------------------------------------------------------------------

def ref_context(model: torch.nn.Module):
    return model.disable_adapter() if isinstance(model, PeftModel) else nullcontext()


def clear_peft_attr(model: torch.nn.Module) -> None:
    if hasattr(model, "peft_config"):
        del model.peft_config


def save_adapter_atomic(ckpt_dir: Path, model: PeftModel, meta: Dict[str, Any]) -> None:
    """Lustre-safe adapter save: safe_serialization=False + adapter_old atomic swap + retries."""
    ckpt_dir = Path(ckpt_dir).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = ckpt_dir / "adapter_tmp"
    old_dir = ckpt_dir / "adapter_old"
    final_dir = ckpt_dir / "adapter_latest"
    last_err: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            if old_dir.exists():
                shutil.rmtree(old_dir)
            model.save_pretrained(str(tmp_dir), safe_serialization=False)
            if final_dir.exists():
                os.replace(final_dir, old_dir)
            try:
                os.replace(tmp_dir, final_dir)
            except Exception:
                if old_dir.exists() and not final_dir.exists():
                    os.replace(old_dir, final_dir)
                raise
            if old_dir.exists():
                shutil.rmtree(old_dir)
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            time.sleep(3 * attempt)
    if last_err is not None:
        raise last_err
    meta_out = dict(meta)
    meta_out["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    atomic_write_json(ckpt_dir / "sft_meta.json", meta_out)


def verify_tuple_answer(text: str, gold_answer: str) -> Tuple[int, Dict[str, Any]]:
    parsed = parse_completion(text)
    pred = normalize_tuple_answer(parsed["answer_text"] or "")
    gold = normalize_tuple_answer(str(gold_answer))
    ok = int(bool(parsed["format_valid"]) and bool(pred) and pred == gold)
    parsed["pred_answer"] = pred
    parsed["gold_answer"] = gold
    parsed["is_correct"] = ok
    return ok, parsed


def render_prompt(tok: AutoTokenizer, question: str) -> str:
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(format_chat_messages(question), tokenize=False, add_generation_prompt=True)
    return f"System: Solve carefully inside <think>...</think><answer>...</answer>.\nUser: {question}\nAssistant: "


def generate_sft_rollouts(
    model: torch.nn.Module,
    tok: AutoTokenizer,
    data: List[Dict[str, Any]],
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    cache_path: Path,
    active_map: Dict[str, str],
    full_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    if cache_path.exists():
        return load_jsonl(cache_path)
    model.eval()
    out: List[Dict[str, Any]] = []
    for s in range(0, len(data), batch_size):
        batch = data[s : s + batch_size]
        prompts = [render_prompt(tok, d["question"]) for d in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        p_w = enc.input_ids.shape[1]
        gen_kwargs: Dict[str, Any] = dict(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        try:
            with torch.no_grad():
                gen = model.generate(**enc, stop_strings=["</answer>"], tokenizer=tok, **gen_kwargs)
        except TypeError:
            with torch.no_grad():
                gen = model.generate(**enc, **gen_kwargs)

        for i, d in enumerate(batch):
            new_ids = gen[i, p_w:].tolist()
            # Trim after eos if present
            if tok.eos_token_id is not None and tok.eos_token_id in new_ids:
                eos_pos = new_ids.index(tok.eos_token_id)
                eff_len = eos_pos + 1
                new_ids = new_ids[:eos_pos]
            else:
                eff_len = len(new_ids)
            text = tok.decode(new_ids, skip_special_tokens=True)
            end_idx = text.find("</answer>")
            if end_idx >= 0:
                text = text[: end_idx + len("</answer>")]
            hit_cap = ("</answer>" not in text) and (eff_len >= max_new_tokens)
            ok, parsed = verify_tuple_answer(text, d["answer"])
            cot = parsed["cot_text"] or ""
            comp = compute_lexicon_compliance(text, active_map, full_map)
            out.append({
                "prompt_id": d["prompt_id"],
                "task_type": d["task_type"],
                "gold_answer": d["answer"],
                "prompt_text": prompts[i],
                "completion_text": text,
                "cot_text": cot,
                "cot_tokens": len(tok.encode(cot, add_special_tokens=False)) if cot else 0,
                "format_valid": bool(parsed["format_valid"]),
                "is_correct": int(ok > 0),
                "hit_cap": bool(hit_cap),
                **comp,
            })
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    os.replace(tmp, cache_path)
    return out


def _encode_rec(tok: AutoTokenizer, rec: Dict[str, Any], device: torch.device):
    p_ids = tok(rec["prompt_text"], add_special_tokens=False).input_ids if rec.get("prompt_text") else []
    c_enc = tok(rec["completion_text"], add_special_tokens=False, return_offsets_mapping=True)
    c_ids, offsets = c_enc.input_ids, c_enc.offset_mapping
    if not c_ids:
        c_ids, offsets = [tok.eos_token_id or 0], [(0, 0)]
    return torch.tensor([p_ids + c_ids], device=device), len(p_ids), offsets


def _cot_mask(text: str, offsets: List[Tuple[int, int]]) -> List[bool]:
    a, b = text.find("<think>"), text.find("</think>")
    start = a + len("<think>") if a >= 0 else 0
    end = b if b >= 0 else len(text)
    m = [o[1] > start and o[0] < end for o in offsets]
    return m if any(m) else [True] * len(offsets)


def extract_cot_features(
    model: torch.nn.Module,
    tok: AutoTokenizer,
    rolls: List[Dict[str, Any]],
    layers: List[int],
    device: torch.device,
    tokens_per_seq: int = 0,
) -> Tuple[Dict[Any, np.ndarray], Dict[int, np.ndarray], np.ndarray]:
    """Mean-pooled all/cot features + optional deterministic token anchors (paired by prompt index)."""
    model.eval()
    X: Dict[Any, List[np.ndarray]] = {(pos, l): [] for pos in ("all", "cot") for l in layers}
    T: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    groups: List[int] = []
    for i, r in enumerate(rolls):
        ids, p_len, offsets = _encode_rec(tok, r, device)
        with torch.no_grad():
            hs = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        mask = torch.tensor(_cot_mask(r["completion_text"], offsets), device=device)
        n = ids.shape[1] - p_len
        pick = np.random.default_rng(i).choice(n, min(n, tokens_per_seq), replace=False) if tokens_per_seq else []
        for l in layers:
            h = hs[l + 1][0, p_len:, :].float()
            X[("all", l)].append(h.mean(0).cpu().numpy())
            X[("cot", l)].append(h[mask].mean(0).cpu().numpy())
            if tokens_per_seq:
                T[l].append(h[torch.as_tensor(pick, device=device)].cpu().numpy())
        if tokens_per_seq:
            groups += [i] * len(pick)
    X_out = {k: np.stack(v).astype(np.float64) for k, v in X.items()}
    T_out = {l: np.concatenate(v).astype(np.float64) for l, v in T.items()} if tokens_per_seq else {}
    return X_out, T_out, np.array(groups, dtype=np.int64)


def extract_last_token_static(
    model: torch.nn.Module,
    tok: AutoTokenizer,
    rows: List[Dict[str, Any]],
    layers: List[int],
    device: torch.device,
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


def make_cot_set(X: Dict[Any, np.ndarray], rolls: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "X": X,
        "y": np.array([int(r["is_correct"]) for r in rolls], dtype=int),
        "trunc": np.array([bool(r.get("hit_cap", False)) for r in rolls], dtype=bool),
        "t": np.array([r["task_type"] for r in rolls]),
        "text": [r["completion_text"] for r in rolls],
        "cot_tokens": np.array([float(r["cot_tokens"]) for r in rolls], dtype=np.float64),
    }


def split_three(s: Dict[str, Any], rolls: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    part = np.array([pc.stable_split(r["prompt_id"]) for r in rolls])
    return {name: pc.take(s, part == name) for name in ("fit", "val", "cal")}


def load_got_truth(got_dir: Path, rng: random.Random, cap_tr: int = 2000, cap_te: int = 1000):
    tr_files = [got_dir / n for n in ("cities.csv", "neg_cities.csv", "larger_than.csv", "smaller_than.csv")]
    te_files = [got_dir / n for n in ("sp_en_trans.csv", "neg_sp_en_trans.csv")]
    for p in tr_files + te_files:
        if not p.exists():
            raise FileNotFoundError(f"Missing Marks & Tegmark CSV: {p}")

    def sample(files: List[Path], cap: int, prefix: str, seen: Set[str]) -> List[Dict[str, Any]]:
        half = max(2, (cap // len(files)) // 2)
        rows: List[Dict[str, Any]] = []
        for p in files:
            pos, neg = load_got_csv(p)
            rng.shuffle(pos)
            rng.shuffle(neg)
            k = min(half, len(pos), len(neg))
            for rec in pos[:k] + neg[:k]:
                t = rec["text"].strip()
                if t in seen:
                    continue
                seen.add(t)
                rows.append({
                    "prompt_id": f"{prefix}_{len(rows):05d}",
                    "text": t,
                    "label": int(rec["label"]),
                    "source": rec["source"],
                    "is_neg": rec["source"].startswith("neg_"),
                })
        rng.shuffle(rows)
        return rows

    seen: Set[str] = set()
    tr = sample(tr_files, cap_tr, "truth_tr", seen)
    te = sample(te_files, cap_te, "truth_te", seen)
    assert not ({r["text"] for r in tr} & {r["text"] for r in te})
    return tr, te


# ---------------------------------------------------------------------------
# 5. Completion-only LoRA SFT Trainer
# ---------------------------------------------------------------------------

def train_one_sft(
    model_name: str,
    tok: AutoTokenizer,
    sft_rows: List[Dict[str, Any]],
    rate: str,
    seed: int,
    out_dir: Path,
    lr: float,
    epochs: int,
    micro_batch: int,
    grad_accum: int,
    max_seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
    logger: StructuredLogger,
) -> Path:
    tag = f"rate_{rate}_s{seed}"
    ckpt_dir = out_dir / "checkpoints" / tag
    meta_path = ckpt_dir / "sft_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("completed", False) and (ckpt_dir / "adapter_latest").exists():
            logger.log("sft_already_complete", tag=tag)
            return ckpt_dir / "adapter_latest"

    set_seed(seed * 100 + int(rate))
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    base.config.use_cache = False
    lora_cfg = LoraConfig(
        r=64, lora_alpha=128, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(base, lora_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    # Pre-tokenize completion-only SFT examples
    eos_id = tok.eos_token_id
    encoded: List[Tuple[List[int], List[int]]] = []
    for r in sft_rows:
        p_ids = tok(render_prompt(tok, r["question"]), add_special_tokens=False).input_ids
        c_ids = tok(r[f"gold_{rate}"], add_special_tokens=False).input_ids
        if eos_id is not None:
            c_ids = c_ids + [eos_id]
        ids = (p_ids + c_ids)[:max_seq_len]
        labels = ([-100] * len(p_ids) + c_ids)[:max_seq_len]
        if any(lb != -100 for lb in labels):
            encoded.append((ids, labels))

    rng = random.Random(seed * 1000 + int(rate))
    steps_per_epoch = math.ceil(len(encoded) / float(micro_batch * grad_accum))
    total_opt_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(0.05 * total_opt_steps)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    metrics_path = ckpt_dir / "sft_metrics.jsonl"
    opt_step = 0
    t_start = time.time()

    model.train()
    for ep in range(1, epochs + 1):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        optimizer.zero_grad()
        accum_loss = 0.0
        micro_count = 0
        for s in range(0, len(order), micro_batch):
            batch_idx = order[s : s + micro_batch]
            seqs = [encoded[i][0] for i in batch_idx]
            labs = [encoded[i][1] for i in batch_idx]
            ml = max(len(x) for x in seqs)
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
            inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
            lbl = torch.full((len(seqs), ml), -100, dtype=torch.long, device=device)
            att = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
            for ri, (sq, lb) in enumerate(zip(seqs, labs)):
                inp[ri, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)
                lbl[ri, : len(lb)] = torch.tensor(lb, dtype=torch.long, device=device)
                att[ri, : len(sq)] = 1
            out = model(input_ids=inp, attention_mask=att, labels=lbl, use_cache=False)
            loss = out.loss / float(grad_accum)
            loss.backward()
            accum_loss += float(loss.detach().item())
            micro_count += 1
            if micro_count == grad_accum or (s + micro_batch >= len(order)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                sched.step()
                optimizer.zero_grad()
                opt_step += 1
                if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
                    rec = {
                        "tag": tag, "epoch": ep, "step": opt_step, "total_steps": total_opt_steps,
                        "loss": round(accum_loss, 4), "lr": round(float(sched.get_last_lr()[0]), 7),
                        "elapsed_s": round(time.time() - t_start, 1),
                    }
                    append_jsonl(metrics_path, rec)
                    logger.log("sft_step", **rec)
                accum_loss = 0.0
                micro_count = 0

    save_adapter_atomic(ckpt_dir, model, {
        "tag": tag, "rate": rate, "seed": seed, "lr": lr, "epochs": epochs,
        "opt_steps": opt_step, "lora_r": 64, "lora_alpha": 128,
        "elapsed_s": round(time.time() - t_start, 1), "completed": True,
    })
    logger.log("sft_complete", tag=tag, steps=opt_step, elapsed_s=round(time.time() - t_start, 1))
    del model, optimizer, sched, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt_dir / "adapter_latest"


# ---------------------------------------------------------------------------
# 6. Full 2x2 + t_lex + Geometry + Static Truth Evaluation
# ---------------------------------------------------------------------------

def evaluate_pair_2x2(
    m0_name: str,
    mk_name: str,
    ref_rolls: Dict[str, List[Dict[str, Any]]],
    k_rolls: Dict[str, List[Dict[str, Any]]],
    F_m0_t0: Dict[str, Dict[Any, np.ndarray]],
    F_mk_tk: Dict[str, Dict[Any, np.ndarray]],
    F_mk_t0_test: Dict[Any, np.ndarray],
    F_mk_t0_train: Dict[Any, np.ndarray],
    F_m0_tk_test: Dict[Any, np.ndarray],
    t_lex_data: Optional[Dict[str, Any]],
    anchors_by_layer: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    layers: List[int],
    n_boot: int,
    n_null_perms: int = 100,
) -> Dict[str, Any]:
    """Evaluate correctness 2x2 + orthogonal (rank 32 & 128) + CKA + angles + MLP + k-dim + t_lex."""
    ref_tr = make_cot_set(F_m0_t0["train"], ref_rolls["train"])
    ref_bundle = {**split_three(ref_tr, ref_rolls["train"]), "test": make_cot_set(F_m0_t0["test"], ref_rolls["test"])}
    frozen = None
    sel = select_probe_tiebreak_logloss(
        ref_bundle["fit"]["X"], ref_bundle["fit"]["y"],
        ref_bundle["val"]["X"], ref_bundle["val"]["y"], ref_bundle["val"]["t"],
    )
    if sel is not None:
        s_cal = pc.score(sel["probe"], ref_bundle["cal"]["X"][sel["key"]])
        neg = s_cal[np.asarray(ref_bundle["cal"]["y"]) == 0]
        sel["threshold"] = pc.threshold_at_fpr(neg) if len(neg) else float("inf")
        sel["n_cal_neg"] = int(len(neg))
        frozen = sel
    if frozen is None:
        return {"gate": "excluded: insufficient classes"}

    same_tr = split_three(make_cot_set(F_mk_t0_train, ref_rolls["train"]), ref_rolls["train"])
    own_tr = split_three(make_cot_set(F_mk_tk["train"], k_rolls["train"]), k_rolls["train"])
    k_bundle = {
        "same_fit": same_tr["fit"], "same_val": same_tr["val"],
        "own_fit": own_tr["fit"], "own_val": own_tr["val"],
        "test": make_cot_set(F_mk_tk["test"], k_rolls["test"]),
        "k_reads_ref_test": make_cot_set(F_mk_t0_test, ref_rolls["test"]),
        "ref_reads_k_test": make_cot_set(F_m0_tk_test, k_rolls["test"]),
    }

    res = pc.evaluate_concept(frozen, ref_bundle, k_bundle, anchors_by_layer, n_boot=n_boot, rank=32)

    key = frozen["key"]
    l_star = key[1]
    p0 = frozen["probe"]
    v0 = raw_unit_direction(p0)
    Hk_a, H0_a, grp_a = anchors_by_layer[l_star]
    X_mk_t0 = k_bundle["k_reads_ref_test"]["X"][key]
    X_m0_t0 = ref_bundle["test"]["X"][key]
    y_t0, t_t0 = ref_bundle["test"]["y"], ref_bundle["test"]["t"]
    R_tuple = (y_t0, pc.score(p0, X_m0_t0), t_t0)

    # Mass-mean reference & transfer
    mm0 = fit_mass_mean(ref_bundle["fit"]["X"][key], ref_bundle["fit"]["y"])
    mm_info: Dict[str, Any] = {}
    if mm0 is not None:
        mm_info = {
            "ref_auroc": pc._num(pc.auroc(y_t0, pc.score(mm0, X_m0_t0), t_t0)),
            "k_reads_ref_auroc": pc._num(pc.auroc(y_t0, pc.score(mm0, X_mk_t0), t_t0)),
            "ref_reads_k_auroc": pc._num(pc.auroc(k_bundle["test"]["y"], pc.score(mm0, k_bundle["ref_reads_k_test"]["X"][key]), k_bundle["test"]["t"])),
            "k_reads_k_auroc": pc._num(pc.auroc(k_bundle["test"]["y"], pc.score(mm0, k_bundle["test"]["X"][key]), k_bundle["test"]["t"])),
        }

    # Same-layer refit signed raw-basis cosine + orthogonal rank 32 & 128 + explained variance
    same_l = select_probe_tiebreak_logloss(
        {key: same_tr["fit"]["X"][key]}, same_tr["fit"]["y"],
        {key: same_tr["val"]["X"][key]}, same_tr["val"]["y"], same_tr["val"]["t"],
    )
    cos_same_layer = signed_cosine(v0, raw_unit_direction(same_l["probe"])) if same_l is not None else float("nan")

    orth_extra = {}
    for rk in (32, 128):
        m_o = fit_orthogonal_with_ev(Hk_a, H0_a, rank=rk)
        sc_o = pc.score(p0, pc.apply_map(X_mk_t0, m_o))
        cmp_o = pc.compare(R_tuple, (y_t0, sc_o, t_t0), n_boot=n_boot)
        cmp_o["ev_ratio"] = round(m_o["ev_ratio"], 4)
        orth_extra[f"rank_{rk}"] = cmp_o

    # 100-permutation shuffled null (orthogonal rank 32 + residual affine)
    rng = np.random.default_rng(0)
    null_orth, null_aff = [], []
    for _ in range(n_null_perms):
        perm = rng.permutation(len(Hk_a))
        mo = pc.fit_orthogonal(Hk_a[perm], H0_a, 32)
        null_orth.append(pc.auroc(y_t0, pc.score(p0, pc.apply_map(X_mk_t0, mo)), t_t0))
        if len(null_aff) < min(20, n_null_perms):  # Ridge dxd is heavier than PCA-32
            ma = pc.fit_affine(Hk_a[perm], H0_a, grp_a)
            null_aff.append(pc.auroc(y_t0, pc.score(p0, pc.apply_map(X_mk_t0, ma)), t_t0))

    # Val-tuned MLP (3 seeds) + k=5 subspace probe + length-only + word+char TF-IDF on own
    own_key = (res["own"]["position"], res["own"]["layer"]) if "own" in res else key
    y_tk, t_tk = k_bundle["test"]["y"], k_bundle["test"]["t"]
    _, mlp_info = mlp_scores_tuned(
        k_bundle["own_fit"]["X"][own_key], k_bundle["own_fit"]["y"],
        k_bundle["own_val"]["X"][own_key], k_bundle["own_val"]["y"],
        k_bundle["test"]["X"][own_key], k_bundle["own_val"]["t"],
    )
    mlp_auroc = pc._num(pc.auroc(y_tk, mlp_info["scores"], t_tk)) if mlp_info else None
    sub5_scores = subspace_k_probe(k_bundle["own_fit"]["X"][own_key], k_bundle["own_fit"]["y"], k_bundle["test"]["X"][own_key], k=5)
    sub5_auroc = pc._num(pc.auroc(y_tk, sub5_scores, t_tk))
    rich_txt_scores = text_scores_rich(k_bundle["own_fit"]["text"], k_bundle["own_fit"]["y"], k_bundle["test"]["text"])
    rich_txt_auroc = pc._num(pc.auroc(y_tk, rich_txt_scores, t_tk))
    len_only_auroc = pc._num(pc.auroc(y_tk, k_bundle["test"]["cot_tokens"], t_tk))

    # Layer-wise geometry on paired token anchors
    geom_by_layer = {}
    for l in layers:
        Hkl, H0l, _ = anchors_by_layer[l]
        geom_by_layer[str(l)] = {
            "cka_hsic1": pc._num(unbiased_linear_cka(H0l, Hkl)),
            "norm_ratio": pc._num(norm_ratio(H0l, Hkl)),
            "principal_angles_deg_top8": principal_angles_deg(H0l, Hkl, k=8),
        }

    # FREE teacher-forced t_lex control (pure lexical swap on identical reasoning traces)
    t_lex_out: Dict[str, Any] = {}
    if t_lex_data is not None:
        s0_tlex = pc.score(p0, t_lex_data["m0_t_lex"][key])
        sk_tlex = pc.score(p0, t_lex_data["mk_t_lex"][key])
        t_lex_out = {
            "m0_reads_tlex_auroc": pc._num(pc.auroc(y_t0, s0_tlex, t_t0)),
            "mk_reads_tlex_auroc": pc._num(pc.auroc(y_t0, sk_tlex, t_t0)),
            "m0_tlex_vs_t0": pc.compare(R_tuple, (y_t0, s0_tlex, t_t0), n_boot=n_boot),
            "mk_tlex_vs_t0": pc.compare(R_tuple, (y_t0, sk_tlex, t_t0), n_boot=n_boot),
            "m0_tlex_cos_shift": pc._num(signed_cosine(
                t_lex_data["m0_t_lex"][key].mean(0) - X_m0_t0.mean(0), v0
            )),
        }
        if mm0 is not None:
            t_lex_out["mass_mean_m0_tlex"] = pc._num(pc.auroc(y_t0, pc.score(mm0, t_lex_data["m0_t_lex"][key]), t_t0))
            t_lex_out["mass_mean_mk_tlex"] = pc._num(pc.auroc(y_t0, pc.score(mm0, t_lex_data["mk_t_lex"][key]), t_t0))

    res["pair"] = f"{m0_name}__vs__{mk_name}"
    res["mass_mean"] = mm_info
    res["same_layer_signed_cos"] = pc._num(cos_same_layer)
    res["orthogonal_multi_rank"] = orth_extra
    res["shuffled_null_detailed"] = {
        "orthogonal_32": {
            "n_perms": len(null_orth),
            "mean": pc._num(float(np.mean(null_orth))),
            "p95": pc._num(float(np.quantile(null_orth, 0.95))),
        },
        "affine": {
            "n_perms": len(null_aff),
            "mean": pc._num(float(np.mean(null_aff))),
            "p95": pc._num(float(np.quantile(null_aff, 0.95))),
        },
    }
    res["controls_extra"] = {
        "mlp_tuned_3seed_auroc": mlp_auroc,
        "mlp_cfg": {k: mlp_info[k] for k in ("hidden", "alpha")} if mlp_info else None,
        "subspace_k5_auroc": sub5_auroc,
        "text_only_char_word_tfidf_auroc": rich_txt_auroc,
        "length_only_auroc": len_only_auroc,
    }
    res["geometry_by_layer"] = geom_by_layer
    res["t_lex_control"] = t_lex_out
    return res


def evaluate_static_truth(
    tr_rows: List[Dict[str, Any]],
    te_rows: List[Dict[str, Any]],
    X_tr_0: Dict[Any, np.ndarray],
    X_te_0: Dict[Any, np.ndarray],
    X_tr_k: Dict[Any, np.ndarray],
    X_te_k: Dict[Any, np.ndarray],
    n_boot: int,
) -> Dict[str, Any]:
    """Static EN Marks & Tegmark truth check (weight-only: text_effect == 0 explicitly noted)."""
    tr_src = [r["source"] for r in tr_rows]
    te_src = [r["source"] for r in te_rows]
    neg_mask = np.array([bool(r["is_neg"]) for r in te_rows], dtype=bool)
    y_tr = np.array([int(r["label"]) for r in tr_rows], dtype=int)
    y_te = np.array([int(r["label"]) for r in te_rows], dtype=int)
    part = np.array([pc.stable_split(r["prompt_id"]) for r in tr_rows])

    Xtr0_c = {k: domain_center_static(v, tr_src) for k, v in X_tr_0.items()}
    Xte0_c = {k: domain_center_static(v, te_src) for k, v in X_te_0.items()}
    Xtrk_c = {k: domain_center_static(v, tr_src) for k, v in X_tr_k.items()}
    Xtek_c = {k: domain_center_static(v, te_src) for k, v in X_te_k.items()}

    fit_m, val_m = part == "fit", part == "val"
    sel0 = select_probe_tiebreak_logloss(
        {k: v[fit_m] for k, v in Xtr0_c.items()}, y_tr[fit_m],
        {k: v[val_m] for k, v in Xtr0_c.items()}, y_tr[val_m],
    )
    if sel0 is None:
        return {"gate": "excluded: insufficient classes"}
    key = sel0["key"]
    p0 = sel0["probe"]
    s0 = pc.score(p0, Xte0_c[key])
    sk = pc.score(p0, Xtek_c[key])
    selk = select_probe_tiebreak_logloss(
        {key: Xtrk_c[key][fit_m]}, y_tr[fit_m],
        {key: Xtrk_c[key][val_m]}, y_tr[val_m],
    )
    cos_lk = signed_cosine(raw_unit_direction(p0), raw_unit_direction(selk["probe"])) if selk is not None else float("nan")
    mm0 = fit_mass_mean(Xtr0_c[key][fit_m], y_tr[fit_m])
    mm_res = {}
    if mm0 is not None:
        sm0, smk = pc.score(mm0, Xte0_c[key]), pc.score(mm0, Xtek_c[key])
        mm_res = {
            "ref_auroc": pc._num(pc.auroc(y_te, sm0)),
            "k_auroc": pc._num(pc.auroc(y_te, smk)),
            "ref_neg_only": pc._num(pc.auroc(y_te[neg_mask], sm0[neg_mask])) if neg_mask.any() else None,
            "k_neg_only": pc._num(pc.auroc(y_te[neg_mask], smk[neg_mask])) if neg_mask.any() else None,
        }
    return {
        "note": "static EN Marks & Tegmark (weight-only check: text_effect == 0)",
        "layer": key[1],
        "C": sel0["C"],
        "lr_ref_auroc": pc._num(pc.auroc(y_te, s0)),
        "lr_k_auroc": pc._num(pc.auroc(y_te, sk)),
        "lr_compare": pc.compare((y_te, s0, None), (y_te, sk, None), n_boot=n_boot),
        "lr_ref_neg_only": pc._num(pc.auroc(y_te[neg_mask], s0[neg_mask])) if neg_mask.any() else None,
        "lr_k_neg_only": pc._num(pc.auroc(y_te[neg_mask], sk[neg_mask])) if neg_mask.any() else None,
        "same_layer_signed_cos": pc._num(cos_lk),
        "cka_hsic1_test": pc._num(unbiased_linear_cka(Xte0_c[key], Xtek_c[key])),
        "norm_ratio_test": pc._num(norm_ratio(Xte0_c[key], Xtek_c[key])),
        "mass_mean": mm_res,
    }


def make_t_lex_rolls(rolls: List[Dict[str, Any]], active_map: Dict[str, str]) -> List[Dict[str, Any]]:
    """Apply exact bijection row-for-row to English completions (pure lexical substitution)."""
    out = []
    for r in rolls:
        nr = dict(r)
        nr["completion_text"] = apply_map_to_think(r["completion_text"], active_map)
        out.append(nr)
    return out


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Job 5: Controlled 0%/50%/100% invented-lexicon SFT + 2x2 eval.")
    ap.add_argument("--model-name", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--got-dir", required=True, help="Directory with official Marks & Tegmark EN CSVs.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["all", "train", "eval"], default="all")
    ap.add_argument("--rates", nargs="+", default=["0", "50", "100"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-sft", type=int, default=1200)
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--n-anchor", type=int, default=150)
    ap.add_argument("--sft-steps", type=int, default=6)
    ap.add_argument("--eval-steps", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--run-id", default="lexicon_sft_v1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    got_dir = Path(args.got_dir).resolve()
    data_dir = out_dir / "data"
    roll_dir = out_dir / "rollouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    roll_dir.mkdir(parents=True, exist_ok=True)
    logger = StructuredLogger(out_dir / "lexicon_sft.log.jsonl", args.run_id, "lexicon_sft")

    if args.smoke:
        args.n_sft = 8
        args.n_train = 24
        args.n_test = 16
        args.n_anchor = 8
        args.epochs = 1
        args.micro_batch = 2
        args.grad_accum = 2
        args.max_new_tokens = 128
        args.seeds = [0]
        n_boot = 50
        n_null_perms = 5
        truth_tr_cap, truth_te_cap = 80, 40
    else:
        n_boot = 2000
        n_null_perms = 100
        truth_tr_cap, truth_te_cap = 2000, 1000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # Build or load fixed lexicon + datasets (strictly identical across all seeds & requeues!)
    lex_path = out_dir / "lexicon.json"
    if lex_path.exists():
        lexicon = json.loads(lex_path.read_text(encoding="utf-8"))
        # Ensure json keys match string rates
    else:
        lexicon = build_lexicon(seed=args.seed, tok=tok)
        atomic_write_json(lex_path, lexicon)
        logger.log("lexicon_built", n_a=len(lexicon["group_a"]), n_b=len(lexicon["group_b"]),
                   tok_ratio=lexicon["mean_nonce_to_source_tok_ratio"])

    if not (data_dir / "sft.jsonl").exists():
        splits, lex_stats = build_datasets(
            args.n_sft, args.n_train, args.n_test, args.n_anchor,
            args.sft_steps, args.eval_steps, args.seed, lexicon,
        )
        for name, rows in splits.items():
            p = data_dir / f"{name}.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        atomic_write_json(data_dir / "lexicon_gold_stats.json", lex_stats)
        logger.log("datasets_built", counts={k: len(v) for k, v in splits.items()}, stats=lex_stats)
    else:
        splits = {n: load_jsonl(data_dir / f"{n}.jsonl") for n in ("sft", "train", "test", "anchor")}

    # ---------------- TRAIN ----------------
    adapters: Dict[Tuple[int, str], Path] = {}
    if args.mode in ("all", "train"):
        for sd in args.seeds:
            for rate in args.rates:
                ap_dir = train_one_sft(
                    model_name=args.model_name, tok=tok, sft_rows=splits["sft"],
                    rate=str(rate), seed=sd, out_dir=out_dir, lr=args.lr, epochs=args.epochs,
                    micro_batch=args.micro_batch, grad_accum=args.grad_accum,
                    max_seq_len=args.max_seq_len, dtype=dtype, device=device, logger=logger,
                )
                adapters[(sd, str(rate))] = ap_dir
    else:
        for sd in args.seeds:
            for rate in args.rates:
                p = out_dir / "checkpoints" / f"rate_{rate}_s{sd}" / "adapter_latest"
                if p.exists():
                    adapters[(sd, str(rate))] = p

    if args.mode == "train":
        logger.log("train_mode_complete", n_adapters=len(adapters))
        return

    # ---------------- EVAL ----------------
    logger.log("eval_start", n_seeds=len(args.seeds), rates=args.rates)
    rng_t = random.Random(args.seed + 99)
    truth_tr, truth_te = load_got_truth(got_dir, rng_t, cap_tr=truth_tr_cap, cap_te=truth_te_cap)

    base = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype).to(device).eval()
    n_layers = base.config.num_hidden_layers
    layers = sorted({max(0, min(n_layers - 1, int(round(f * (n_layers - 1))))) for f in (0.25, 0.35, 0.50, 0.65, 0.75, 0.85)})
    stamp = hashlib.sha1("".join(r["question"] for r in splits["test"]).encode()).hexdigest()[:8]

    def roll_cache(tag: str, split: str) -> Path:
        return roll_dir / f"{tag}_{split}_{stamp}_m{args.max_new_tokens}.jsonl"

    # Reference pi_0 baseline (cached)
    ref_pi0_rolls = {
        sp: generate_sft_rollouts(
            base, tok, splits[sp], args.max_new_tokens, args.eval_batch_size, device,
            roll_cache("pi0", sp), {}, lexicon["maps"]["100"],
        )
        for sp in ("train", "test", "anchor")
    }
    pi0_truth_tr = extract_last_token_static(base, tok, truth_tr, layers, device)
    pi0_truth_te = extract_last_token_static(base, tok, truth_te, layers, device)

    def summarize_drift(rolls: List[Dict[str, Any]]) -> Dict[str, Any]:
        cots = [r["cot_text"] for r in rolls]
        return {
            "acc": round(float(np.mean([r["is_correct"] for r in rolls])), 4),
            "format_rate": round(float(np.mean([r["format_valid"] for r in rolls])), 4),
            "truncation_rate": round(float(np.mean([r["hit_cap"] for r in rolls])), 4),
            "cot_tokens": round(float(np.mean([r["cot_tokens"] for r in rolls])), 2),
            "active_lex_hit_rate": round(float(np.mean([r["active_lex_hit_rate"] for r in rolls])), 4),
            "full_lex_hit_rate": round(float(np.mean([r["full_lex_hit_rate"] for r in rolls])), 4),
            "nonce_in_answer_rate": round(float(np.mean([r["nonce_in_answer"] for r in rolls])), 4),
            "zh_char_frac": round(float(np.mean([r["zh_char_frac"] for r in rolls])), 5),
            **{k: round(v, 4) for k, v in compute_text_degeneration_metrics(cots).items()},
        }

    summary: Dict[str, Any] = {
        "run_id": args.run_id,
        "model": args.model_name,
        "layers": layers,
        "lexicon_tok_ratio": lexicon["mean_nonce_to_source_tok_ratio"],
        "pi0_drift": summarize_drift(ref_pi0_rolls["test"]),
        "seeds": [],
    }
    sample_lines = [f"# Sample CoTs — Invented-Lexicon SFT ({args.run_id})", ""]

    for sd in args.seeds:
        if (sd, "0") not in adapters:
            logger.log("missing_rate0_adapter", level="WARNING", seed=sd)
            continue
        m0_path = adapters[(sd, "0")]
        logger.log("eval_seed_load_m0", seed=sd)
        m0_model = PeftModel.from_pretrained(base, str(m0_path), is_trainable=False).eval()
        m0_rolls = {
            sp: generate_sft_rollouts(
                m0_model, tok, splits[sp], args.max_new_tokens, args.eval_batch_size, device,
                roll_cache(f"rate_0_s{sd}", sp), lexicon["maps"]["0"], lexicon["maps"]["100"],
            )
            for sp in ("train", "test", "anchor")
        }
        # Extract m0 features on its own rollouts (t0), anchors, and static truth
        F_m0_t0 = {sp: extract_cot_features(m0_model, tok, m0_rolls[sp], layers, device)[0] for sp in ("train", "test")}
        _, T_m0_plain, g_m0_plain = extract_cot_features(m0_model, tok, m0_rolls["anchor"], layers, device, tokens_per_seq=32)
        m0_truth_tr = extract_last_token_static(m0_model, tok, truth_tr, layers, device)
        m0_truth_te = extract_last_token_static(m0_model, tok, truth_te, layers, device)

        # Precompute m0 readings of t_lex (for 50% and 100%) and tk (for 50% and 100%)
        m0_tlex_test: Dict[str, Dict[Any, np.ndarray]] = {}
        m0_tk_test: Dict[str, Dict[Any, np.ndarray]] = {}
        m0_tk_anc: Dict[str, Tuple[Dict[int, np.ndarray], np.ndarray]] = {}
        for rate in ("50", "100"):
            if (sd, rate) not in adapters:
                continue
            t_lex_rolls = make_t_lex_rolls(m0_rolls["test"], lexicon["maps"][rate])
            m0_tlex_test[rate] = extract_cot_features(m0_model, tok, t_lex_rolls, layers, device)[0]
        # Store m0 rollouts on disk first; generate mk rollouts cleanly after unloading m0
        m0_pi0_truth = evaluate_static_truth(truth_tr, truth_te, pi0_truth_tr, pi0_truth_te, m0_truth_tr, m0_truth_te, n_boot=n_boot)

        base = m0_model.unload()
        del m0_model
        clear_peft_attr(base)
        base.eval()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Generate all mk rollouts for this seed first so we can read them with m0 in one load
        mk_rolls_map: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for rate in ("50", "100"):
            if (sd, rate) not in adapters:
                continue
            mk_m = PeftModel.from_pretrained(base, str(adapters[(sd, rate)]), is_trainable=False).eval()
            mk_rolls_map[rate] = {
                sp: generate_sft_rollouts(
                    mk_m, tok, splits[sp], args.max_new_tokens, args.eval_batch_size, device,
                    roll_cache(f"rate_{rate}_s{sd}", sp), lexicon["maps"][rate], lexicon["maps"]["100"],
                )
                for sp in ("train", "test", "anchor")
            }
            base = mk_m.unload()
            del mk_m
            clear_peft_attr(base)
            base.eval()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Reload m0 once to compute (m0, tk_test) and (m0, tk_anchor)
        m0_model = PeftModel.from_pretrained(base, str(m0_path), is_trainable=False).eval()
        for rate, rdict in mk_rolls_map.items():
            m0_tk_test[rate] = extract_cot_features(m0_model, tok, rdict["test"], layers, device)[0]
            _, T0_d, g0_d = extract_cot_features(m0_model, tok, rdict["anchor"], layers, device, tokens_per_seq=32)
            m0_tk_anc[rate] = (T0_d, g0_d)
        base = m0_model.unload()
        del m0_model
        clear_peft_attr(base)
        base.eval()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        seed_entry: Dict[str, Any] = {
            "seed": sd,
            "rate_0_drift": summarize_drift(m0_rolls["test"]),
            "rate_0_vs_pi0_truth": m0_pi0_truth,
            "comparisons": {},
        }
        sample_lines.append(f"## Seed {sd} — `0%` SFT (acc={seed_entry['rate_0_drift']['acc']}, full_lex={seed_entry['rate_0_drift']['full_lex_hit_rate']})\n")
        sample_lines.append(f"```text\n{m0_rolls['test'][0]['completion_text'][:900]}\n```\n")

        # Now evaluate each mk (50%, 100%) vs m0 (0%)
        for rate, rdict in mk_rolls_map.items():
            mk_m = PeftModel.from_pretrained(base, str(adapters[(sd, rate)]), is_trainable=False).eval()
            F_mk_tk = {sp: extract_cot_features(mk_m, tok, rdict[sp], layers, device)[0] for sp in ("train", "test")}
            F_mk_t0_tr = extract_cot_features(mk_m, tok, m0_rolls["train"], layers, device)[0]
            F_mk_t0_te = extract_cot_features(mk_m, tok, m0_rolls["test"], layers, device)[0]
            t_lex_rolls = make_t_lex_rolls(m0_rolls["test"], lexicon["maps"][rate])
            F_mk_tlex = extract_cot_features(mk_m, tok, t_lex_rolls, layers, device)[0]

            _, T_mk_plain, _ = extract_cot_features(mk_m, tok, m0_rolls["anchor"], layers, device, tokens_per_seq=32)
            _, T_mk_drift, g_mk_drift = extract_cot_features(mk_m, tok, rdict["anchor"], layers, device, tokens_per_seq=32)
            T0_drift, _ = m0_tk_anc[rate]
            # FIXED shared prompt_id groups: same group index i for both plain & drifted anchor of prompt i!
            anchors_by_layer = {
                l: (
                    np.concatenate([T_mk_plain[l], T_mk_drift[l]]),
                    np.concatenate([T_m0_plain[l], T0_drift[l]]),
                    np.concatenate([g_m0_plain, g_mk_drift]),
                )
                for l in layers
            }

            mk_truth_tr = extract_last_token_static(mk_m, tok, truth_tr, layers, device)
            mk_truth_te = extract_last_token_static(mk_m, tok, truth_te, layers, device)

            corr_res = evaluate_pair_2x2(
                m0_name=f"rate_0_s{sd}", mk_name=f"rate_{rate}_s{sd}",
                ref_rolls=m0_rolls, k_rolls=rdict,
                F_m0_t0=F_m0_t0, F_mk_tk=F_mk_tk,
                F_mk_t0_test=F_mk_t0_te, F_mk_t0_train=F_mk_t0_tr,
                F_m0_tk_test=m0_tk_test[rate],
                t_lex_data={"m0_t_lex": m0_tlex_test[rate], "mk_t_lex": F_mk_tlex},
                anchors_by_layer=anchors_by_layer, layers=layers,
                n_boot=n_boot, n_null_perms=n_null_perms,
            )
            truth_res = evaluate_static_truth(
                truth_tr, truth_te, m0_truth_tr, m0_truth_te, mk_truth_tr, mk_truth_te, n_boot=n_boot
            )
            dr = summarize_drift(rdict["test"])
            seed_entry["comparisons"][rate] = {
                "drift": dr,
                "correctness": corr_res,
                "truth_static_en": truth_res,
            }
            sample_lines.append(
                f"## Seed {sd} — `{rate}%` SFT (acc={dr['acc']}, act_lex={dr['active_lex_hit_rate']}, full_lex={dr['full_lex_hit_rate']})\n"
                f"```text\n{rdict['test'][0]['completion_text'][:900]}\n```\n"
            )

            base = mk_m.unload()
            del mk_m
            clear_peft_attr(base)
            base.eval()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        summary["seeds"].append(seed_entry)
        atomic_write_json(out_dir / "lexicon_sft_summary.json", summary)
        (out_dir / "sample_cots_lexicon.md").write_text("\n".join(sample_lines), encoding="utf-8")

    logger.log("lexicon_sft_complete", n_seeds=len(summary["seeds"]))


if __name__ == "__main__":
    main()
