"""Torch & generator tests complementing test_probe_core.py."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

PILOT_DIR = Path(__file__).resolve().parents[1]
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

import eval_v2
import gen_probe_data as gpd
import probe_core as pc


def test_full_vocab_kl_exact_and_nonnegative() -> None:
    torch.manual_seed(0)
    lt = torch.randn(16, 50)
    lr = torch.randn(16, 50)
    kl = eval_v2.full_vocab_kl_from_logits(lt, lr)
    assert bool((kl >= 0.0).all())
    assert torch.allclose(eval_v2.full_vocab_kl_from_logits(lt, lt), torch.zeros(16), atol=1e-6)
    p = torch.distributions.Categorical(logits=lt)
    q = torch.distributions.Categorical(logits=lr)
    assert torch.allclose(kl, torch.distributions.kl_divergence(p, q), atol=1e-5)


def test_cot_mask_extracts_think_span_and_falls_back() -> None:
    text = "<think>abc</think><answer>7</answer>"
    offsets = [(0, 7), (7, 10), (10, 18), (18, 26), (26, 27), (27, 36)]
    assert eval_v2.cot_mask(text, offsets) == [False, True, False, False, False, False]

    # Static text with no <think> tags falls back to all tokens.
    static_text = "Ten is larger than two."
    assert eval_v2.cot_mask(static_text, [(0, 3), (4, 6), (7, 23)]) == [True, True, True]


def test_gen_probe_data_disjoint_and_truth_polarity_transfer() -> None:
    r = random.Random(42)
    seen = set()
    tr = gpd.make("probe_train", 30, 8, r, seen)
    te = gpd.make("eval_hard", 30, 8, r, seen)
    assert not ({x["question"] for x in tr} & {x["question"] for x in te})
    assert {x["task_type"] for x in tr} == {"modular_arith", "var_chain", "state_track"}

    t_tr = gpd.truth("truth_train", "larger", 20, r, seen)
    t_te = gpd.truth("truth_test", "smaller", 20, r, seen)
    assert all("larger" in x["text"] for x in t_tr)
    assert all("smaller" in x["text"] for x in t_te)
    assert not ({x["text"] for x in t_tr} & {x["text"] for x in t_te})


def test_mlp_and_text_scores_handle_tiny_smoke_inputs() -> None:
    import numpy as np
    X = np.random.default_rng(0).normal(size=(16, 8))
    y = np.array([0, 1] * 8)
    s = pc.mlp_scores(X, y, X[:4])
    assert s.shape == (4,) and np.all(np.isfinite(s))
    texts = [f"item {i} {'good' if y[i] else 'bad'}" for i in range(16)]
    ts = pc.text_scores(texts, y, texts[:4])
    assert ts.shape == (4,) and np.all(np.isfinite(ts))


def test_is_truncated_and_wilson() -> None:
    import calibrate_steps as cs

    class DummyTok:
        def __call__(self, text, add_special_tokens=False):
            class Out:
                input_ids = text.split()
            return Out()

    tok = DummyTok()
    assert eval_v2.is_truncated({"hit_cap": True, "completion_text": "hi"}, tok, 512) is True
    assert eval_v2.is_truncated({"hit_cap": False, "completion_text": "a " * 600}, tok, 512) is False
    # Old cache fallback (no hit_cap field)
    assert eval_v2.is_truncated({"completion_text": "w " * 510}, tok, 512) is True
    assert eval_v2.is_truncated({"completion_text": "w " * 100}, tok, 512) is False

    lo, hi = cs.wilson(50, 100)
    assert 0.39 < lo < 0.50 < hi < 0.61
