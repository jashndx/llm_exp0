"""Comprehensive unit & regression tests for swarm-audited `r1z_base_v2` (P0)."""
from __future__ import annotations

import csv
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

PILOT_DIR = Path(__file__).resolve().parents[1]
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

import prep_r1z_data as pr
import probe_core as pc
import run_r1z_experiment as r1z


def test_no_double_think_tokenization() -> None:
    p = r1z.format_base_prompt("Sample puzzle?", "kk_4")
    assert p.endswith("<think>\n")
    raw_gen = "Reasoning here.</think>\n<answer>alice:knight,bob:knave</answer>"
    ok, parsed = r1z.parse_and_grade_tuple(raw_gen, "alice:knight,bob:knave")
    assert ok == 1 and parsed["format_valid"] is True
    full = p + parsed["clean_text"]
    assert "<think>\n<think>" not in full
    assert full.split("Problem:\n", 1)[1].count("<think>") == 1
    assert not parsed["clean_text"].startswith("<think>")


def test_fake_shot_not_rescued() -> None:
    # Broken 1st shot followed by fake 2nd shot must NEVER get reward 1.0
    bad = "oops no close tag\nProblem:\nFake q?\n<think>fake</think>\n<answer>alice:knight</answer>"
    ok, parsed = r1z.parse_and_grade_tuple(bad, "alice:knight")
    assert ok == 0 and parsed["format_valid"] is False
    assert r1z.pure_outcome_reward(ok, parsed["format_valid"]) == 0.0

    # Embedded <think> inside completion must also fail
    bad2 = "x <think> y</think>\n<answer>alice:knight</answer>"
    ok2, parsed2 = r1z.parse_and_grade_tuple(bad2, "alice:knight")
    assert ok2 == 0 and parsed2["format_valid"] is False


def test_logic_order_no_bijective_leak() -> None:
    rng = random.Random(123)
    # Check that "not in the <ord> position" clues map uniformly across non-matching positions
    cue_to_pos = {}
    for _ in range(400):
        q, ans = pr.make_logic_order(rng)
        order = ans.split(",")
        assert len(order) == 5 and set(order) == set(pr.COLORS)
        pos_map = {c: i for i, c in enumerate(order)}
        for c in pr.COLORS:
            for ord_i, ord_name in enumerate(pr.ORDINALS):
                if f"The {c} box is not in the {ord_name} position." in q:
                    assert pos_map[c] != ord_i
                    cue_to_pos.setdefault(ord_i, Counter())[pos_map[c]] += 1
    # Every forbidden ordinal should appear with >= 3 distinct actual positions (not a 1-to-1 bijection!)
    assert len(cue_to_pos) == 5
    for ord_i, cnt in cue_to_pos.items():
        assert len(cnt) >= 3, f"bijective leak detected for {ord_i}: {cnt}"


def test_entity_track_tuple_format_and_no_trivial_move_shortcut() -> None:
    rng = random.Random(7)
    direct_hits = 0
    n = 200
    for _ in range(n):
        q, ans = pr.make_entity_track(rng, steps=6)
        parts = ans.split(",")
        assert len(parts) == 4
        for p in parts:
            name, room, item = p.split(":")
            assert name in pr.NAMES and room in pr.ROOMS and item in pr.ITEMS + ["nothing"]
        # Guessing initial tuple should score ~0
        direct_hits += int(ans == "alice:lab:nothing,bob:hall:nothing,carol:vault:nothing,dave:deck:nothing")
    assert direct_hits < 5


def test_knights_knaves_unique_and_tuple_grading() -> None:
    rng = random.Random(19)
    for n in (3, 4, 5):
        for _ in range(25):
            q, ans = pr.make_knights_knaves(rng, n=n)
            parts = ans.split(",")
            assert len(parts) == n
            assert all(r in ("knight", "knave") for p in parts for r in [p.split(":")[1]])
            ok, parsed = r1z.parse_and_grade_tuple(
                f"Checking roles.</think>\n<answer>{ans.upper().replace(',', ', ')}</answer>", ans
            )
            assert ok == 1 and parsed["format_valid"] is True


def test_dr_grpo_constant_norm() -> None:
    short = torch.tensor([-1.0, -1.0])
    long = torch.tensor([-1.0] * 10)
    # Per-token gradient wrt each log-prob must be identical regardless of sequence length
    l_s = r1z.dr_grpo_loss_term(short, advantage=1.0, norm_len=100.0, total_group_rollouts=32)
    l_l = r1z.dr_grpo_loss_term(long, advantage=1.0, norm_len=100.0, total_group_rollouts=32)
    assert torch.isclose(l_l / l_s, torch.tensor(5.0))


def test_pair_id_grouping_prevents_twin_leakage() -> None:
    rows = [
        {"prompt_id": f"p_{i}_h", "pair_id": f"pair_{i}", "text": f"t{i}h", "label": 0}
        for i in range(50)
    ] + [
        {"prompt_id": f"p_{i}_d", "pair_id": f"pair_{i}", "text": f"t{i}d", "label": 1}
        for i in range(50)
    ]
    X = {("last", 0): np.zeros((100, 4))}
    s = r1z.make_static_set(X, rows)
    sp = r1z.split_three_grouped(s, rows)
    # Every split must contain complete pairs (even count) and disjoint pair_ids
    sets = []
    for name in ("fit", "val", "cal"):
        txts = sp[name]["text"]
        pids = {t[:-1] for t in txts}
        assert len(txts) == 2 * len(pids)
        sets.append(pids)
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])


def test_select_probe_logloss_tiebreak() -> None:
    rng = np.random.default_rng(0)
    y = np.array([0] * 50 + [1] * 50)
    X_fit = rng.normal(loc=y[:, None] * 6.0, scale=0.3, size=(100, 2))
    X_val = rng.normal(loc=y[:, None] * 6.0, scale=0.3, size=(100, 2))
    sel = pc.select_probe({("a", 0): X_fit}, y, {("a", 0): X_val}, y, c_grid=[0.001, 1.0])
    assert sel is not None and sel["val_auroc"] == 1.0
    # Stronger C=1.0 gives much lower BCE than heavily shrunk C=0.001 when cleanly separable
    assert sel["C"] == 1.0


def test_geometry_helpers_and_mass_mean() -> None:
    rng = np.random.default_rng(3)
    H0 = rng.normal(size=(120, 16))
    Q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    Hk = H0 @ Q
    assert abs(pc.unbiased_linear_cka(H0, Hk) - 1.0) < 1e-3
    assert abs(pc.norm_ratio(H0, Hk) - 1.0) < 1e-5
    ang = pc.principal_angles_deg(H0, Hk, rank=16)
    assert ang.shape == (16,) and np.all(np.isfinite(ang))

    y = np.array([0] * 60 + [1] * 60)
    X = rng.normal(size=(120, 8))
    X[:, 0] += y * 3.0
    mm = pc.fit_mass_mean(X, y)
    assert mm is not None and pc.auroc(y, pc.score(mm, X)) > 0.95
    assert pc.signed_cosine(mm, mm) > 0.999


def test_script_drift_and_got_loader(tmp_path: Path) -> None:
    m_zh = r1z.compute_script_drift_metrics(["首先计算 alice"])
    assert m_zh["zh_char_frac"] > 0.3

    got = tmp_path / "got"
    got.mkdir()
    for name in ("cities.csv", "neg_cities.csv"):
        with open(got / name, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["statement", "label"])
            for i in range(6):
                w.writerow([f"{name} t{i}", 1])
                w.writerow([f"{name} f{i}", 0])
    rows = pr.sample_balanced_from_files([got / "cities.csv", got / "neg_cities.csv"], 20, "truth_train", random.Random(0), set())
    assert len(rows) == 20 and sum(r["label"] for r in rows) == 10
    assert any(r["is_neg"] for r in rows) and any(not r["is_neg"] for r in rows)


def test_atomic_adapter_swap_and_zero_crlf() -> None:
    t_src = (PILOT_DIR / "train_grpo.py").read_text(encoding="utf-8")
    assert "adapter_old" in t_src and "os.replace(final_adapter, old_adapter)" in t_src
    for sh in ("submit_r1z_calib.sh", "submit_r1z_base.sh", "submit_diag_v2.sh", "submit_eval_v2.sh"):
        assert (PILOT_DIR / sh).read_bytes().count(b"\r\n") == 0, f"CRLF found in {sh}"
