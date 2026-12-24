"""CPU unit tests verifying core math, leakage controls, and data integrity."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import ortho_group
from sklearn.model_selection import GroupKFold

PILOT_DIR = Path(__file__).resolve().parents[1]
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

from common import (
    compute_gated_reward,
    compute_group_advantages,
    compute_text_degeneration_metrics,
    parse_completion,
    schulman_k3_kl,
    verify_answer,
)
from eval_pilot import (
    apply_subspace_procrustes,
    fit_subspace_procrustes,
    raw_basis_unit_vector,
    residualize_linear,
    unbiased_linear_cka,
)
from generate_data import generate_split


def test_reward_strict_ordering_and_fallback() -> None:
    # Failed rollouts always get 0 regardless of length or delimiter
    assert compute_gated_reward(0, 0, True, 480, 0.3) == 0.0
    assert compute_gated_reward(0, 480, False, 480, 0.3) == 0.0
    # Correct rollouts strictly outrank incorrect rollouts
    r_longest = compute_gated_reward(1, 480, True, 480, 0.3)
    r_shortest = compute_gated_reward(1, 0, True, 480, 0.3)
    assert r_longest == pytest.approx(0.7)
    assert r_shortest == pytest.approx(1.0)
    assert r_longest > 0.0
    # Malformed/missing </think> gets worst-case length = max_cot_tokens (no length bonus)
    r_malformed = compute_gated_reward(1, 0, False, 480, 0.2)
    assert r_malformed == pytest.approx(0.8)


def test_reward_rejects_invalid_alpha() -> None:
    with pytest.raises(ValueError):
        compute_gated_reward(1, 10, True, 480, 0.5)


def test_schulman_k3_kl_nonnegative_and_zero_at_identity() -> None:
    lp = torch.tensor([-1.2, -0.5, -3.4, -0.01], dtype=torch.float32)
    k3_same = schulman_k3_kl(lp, lp)
    assert torch.allclose(k3_same, torch.zeros_like(lp), atol=1e-6)

    rng = torch.Generator().manual_seed(0)
    lp_theta = -torch.rand(100, generator=rng) * 5.0
    lp_ref = -torch.rand(100, generator=rng) * 5.0
    k3 = schulman_k3_kl(lp_theta, lp_ref)
    assert bool((k3 >= 0.0).all())


def test_group_advantages_zero_variance_mask() -> None:
    advs, is_zv = compute_group_advantages([1.0, 1.0, 1.0, 1.0], mode="unnormalized")
    assert is_zv is True
    assert advs == [0.0, 0.0, 0.0, 0.0]

    advs, is_zv = compute_group_advantages([0.0, 0.0, 1.0, 1.0], mode="unnormalized")
    assert is_zv is False
    assert np.isclose(np.mean(advs), 0.0)
    assert advs == pytest.approx([-0.5, -0.5, 0.5, 0.5])


def test_parse_and_verify_answer() -> None:
    ok, parsed = verify_answer("<think>x = 2+2 = 4</think>\n<answer>4</answer>", "4")
    assert ok == 1
    assert parsed["format_valid"] is True
    assert parsed["has_valid_think"] is True

    # Missing </think> marks has_valid_think False
    ok2, parsed2 = verify_answer("<think>unfinished <answer>4</answer>", "4")
    assert ok2 == 1
    assert parsed2["has_valid_think"] is False
    assert parsed2["format_valid"] is False

    bad = parse_completion("no tags at all")
    assert bad["format_valid"] is False


def test_generate_split_disjoint_and_deterministic() -> None:
    r1 = generate_split(random.Random(123), 30, "train", 0)
    r2 = generate_split(random.Random(123), 30, "train", 0)
    assert r1 == r2
    eval_r = generate_split(random.Random(999), 15, "eval", 30)
    assert not ({x["prompt_id"] for x in r1} & {x["prompt_id"] for x in eval_r})
    assert {x["task_type"] for x in r1} == {"modular_arith", "var_chain", "state_track"}


def test_degeneration_metrics_separate_loops() -> None:
    loop = ["abc def ghi jkl " * 20]
    diverse = [" ".join(f"tok{i}" for i in range(80))]
    m_loop = compute_text_degeneration_metrics(loop)
    m_div = compute_text_degeneration_metrics(diverse)
    assert m_loop["repeat_4gram_frac"] > 0.8
    assert m_div["repeat_4gram_frac"] == pytest.approx(0.0)
    assert m_loop["distinct_2"] < m_div["distinct_2"]
    assert m_loop["zlib_ratio"] < m_div["zlib_ratio"]


def test_unbiased_cka_rotation_and_scale_invariance() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(80, 24))
    R = ortho_group.rvs(24, random_state=rng)
    Y = 3.7 * (X @ R) + 5.0
    cka = unbiased_linear_cka(X, Y)
    assert cka == pytest.approx(1.0, abs=1e-4)


def test_subspace_procrustes_recovers_rotation() -> None:
    rng = np.random.default_rng(42)
    # Low-rank signal (dim 8) embedded in 48D space
    Z_anc = rng.normal(size=(120, 8))
    Z_test = rng.normal(size=(60, 8))
    B, _ = np.linalg.qr(rng.normal(size=(48, 8)))
    R_true = ortho_group.rvs(8, random_state=rng)
    H0_anc = Z_anc @ B.T + 1.5
    Hk_anc = (Z_anc @ R_true.T) @ B.T - 2.0
    H0_test = Z_test @ B.T + 1.5
    Hk_test = (Z_test @ R_true.T) @ B.T - 2.0

    model = fit_subspace_procrustes(Hk_anc, H0_anc, rank=8)
    H_aligned = apply_subspace_procrustes(Hk_test, model)
    err = np.linalg.norm(H_aligned - H0_test) / np.linalg.norm(H0_test)
    assert err < 1e-5


def test_group_kfold_zero_prompt_leakage() -> None:
    groups = np.repeat(np.arange(10), 4)
    y = np.tile([0, 1], 20)
    X = np.random.default_rng(0).normal(size=(40, 5))
    gkf = GroupKFold(n_splits=5)
    for tr, ev in gkf.split(X, y, groups):
        assert not (set(groups[tr]) & set(groups[ev]))


def test_raw_basis_and_residualization() -> None:
    v = raw_basis_unit_vector(np.array([3.0, 4.0]), np.array([1.0, 1.0]))
    assert np.linalg.norm(v) == pytest.approx(1.0)
    rng = np.random.default_rng(1)
    z = rng.normal(size=100)
    X = z[:, None] * np.array([[2.0, -3.0]]) + rng.normal(scale=0.1, size=(100, 2))
    Xr_tr, Xr_ev = residualize_linear(X[:80], z[:80], X[80:], z[80:])
    corr = np.abs(np.corrcoef(Xr_tr[:, 0], z[:80])[0, 1])
    assert corr < 1e-10
    assert Xr_ev.shape == (20, 2)
