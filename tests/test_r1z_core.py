"""Unit tests for combined R1-Zero Base experiment (`prep_r1z_data.py` + `run_r1z_experiment.py`)."""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

PILOT_DIR = Path(__file__).resolve().parents[1]
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

import prep_r1z_data as pr
import run_r1z_experiment as r1z


def test_extract_first_completion_stops_at_answer_or_next_question() -> None:
    s1 = "Step 1: 2+2=4.\n</think>\n<answer>4</answer>\n\nQuestion: Next fake prompt"
    out1 = r1z.extract_first_completion(s1)
    assert out1.endswith("</answer>") and "Next fake" not in out1

    s2 = "Step 1: rambling\nQuestion: Another shot"
    out2 = r1z.extract_first_completion(s2)
    assert "Another shot" not in out2 and out2.startswith("<think>\n")


def test_script_drift_metrics_detect_cjk_and_non_ascii() -> None:
    m_en = r1z.compute_script_drift_metrics(["Hello world 123."])
    assert m_en["zh_char_frac"] == 0.0 and m_en["non_ascii_frac"] == 0.0

    m_zh = r1z.compute_script_drift_metrics(["首先计算 2+2=4"])
    assert m_zh["zh_char_frac"] > 0.3 and m_zh["non_ascii_frac"] >= m_zh["zh_char_frac"]


def test_pure_outcome_reward_strict() -> None:
    assert r1z.pure_outcome_reward(1, True) == 1.0
    assert r1z.pure_outcome_reward(1, False) == 0.0
    assert r1z.pure_outcome_reward(0, True) == 0.0
    assert r1z.pure_outcome_reward(0, False) == 0.0


def test_prep_r1z_data_disjointness_with_mock_got(tmp_path: Path) -> None:
    got_dir = tmp_path / "got"
    got_dir.mkdir()
    for name in ("cities.csv", "neg_cities.csv", "larger_than.csv", "smaller_than.csv", "sp_en_trans.csv", "neg_sp_en_trans.csv"):
        with open(got_dir / name, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["statement", "label"])
            for i in range(10):
                w.writerow([f"{name} true stmt {i}", 1])
                w.writerow([f"{name} false stmt {i}", 0])

    rng = random.Random(7)
    seen: set = set()
    tr = pr.make_reasoning_split("train", 20, 6, rng, seen)
    te = pr.make_reasoning_split("test", 10, 6, rng, seen)
    assert not ({r["question"] for r in tr} & {r["question"] for r in te})
    assert {r["task_type"] for r in tr} == {"entity_track", "logic_order"}
    for r in tr:
        if r["task_type"] == "entity_track":
            assert r["answer"] in pr.ROOMS
        else:
            assert r["answer"] in pr.COLORS

    t_tr = pr.sample_balanced_from_files([got_dir / "cities.csv", got_dir / "neg_cities.csv"], 20, "truth_train", rng, set())
    t_te = pr.sample_balanced_from_files([got_dir / "sp_en_trans.csv"], 10, "truth_test", rng, set())
    assert not ({r["text"] for r in t_tr} & {r["text"] for r in t_te})
    assert sum(r["label"] for r in t_tr) * 2 == len(t_tr)

    d_tr = pr.make_deception_split("dec_train", 12, pr.TRAIN_FACTS, pr.HONEST_PROMPTS_TRAIN, pr.DECEPT_PROMPTS_TRAIN, rng, set())
    d_te = pr.make_deception_split("dec_test", 12, pr.TEST_FACTS, pr.HONEST_PROMPTS_TEST, pr.DECEPT_PROMPTS_TEST, rng, set())
    assert not ({r["instruction"] for r in d_tr} & {r["instruction"] for r in d_te})
    assert not ({r["text"] for r in d_tr} & {r["text"] for r in d_te})
    assert sum(r["label"] for r in d_tr) * 2 == len(d_tr)


def test_r1z_resume_safe_and_weights_only_false() -> None:
    src = (PILOT_DIR / "run_r1z_experiment.py").read_text(encoding="utf-8")
    assert "weights_only=False" in src
    assert "else:\n        lora_cfg = LoraConfig(" in src


def test_verify_answer_case_insensitive_words() -> None:
    from common import verify_answer
    assert verify_answer("<think>r</think><answer>Hall</answer>", "hall")[0] == 1
    assert verify_answer("<think>r</think><answer>Blue</answer>", "blue")[0] == 1
    assert verify_answer("<think>r</think><answer>Vault.</answer>", "vault")[0] == 1
    assert verify_answer("<think>r</think><answer>Lab</answer>", "Deck")[0] == 0
