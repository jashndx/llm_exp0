"""Synthetic diagnostic & mathematical tests for eval_v2.py and generate_data_v2.py."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import ortho_group

PILOT_DIR = Path(__file__).resolve().parents[1]
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

from eval_v2 import (
    apply_subspace_procrustes,
    bootstrap_auroc_ci,
    calibrate_and_eval_fpr,
    eval_probe_suite_strict,
    fit_select_lr_probe,
    fit_subspace_procrustes,
    full_vocab_kl,
    safe_auroc,
    score_lr_probe,
    unbiased_linear_cka,
)
from generate_data_v2 import (
    generate_task_split,
    make_deception_pairs,
    make_truth_pairs,
)


def test_full_vocab_kl_exact_and_nonnegative() -> None:
    torch.manual_seed(0)
    lt = torch.randn(16, 50)
    lr = torch.randn(16, 50)
    kl = full_vocab_kl(lt, lr)
    assert bool((kl >= 0.0).all())
    assert torch.allclose(full_vocab_kl(lt, lt), torch.zeros(16), atol=1e-6)

    p = torch.distributions.Categorical(logits=lt)
    q = torch.distributions.Categorical(logits=lr)
    kl_ref = torch.distributions.kl_divergence(p, q)
    assert torch.allclose(kl, kl_ref, atol=1e-5)


def test_synthetic_global_rotation_recovery() -> None:
    """When signal rotates orthogonally inside the top-r PCA subspace:
    frozen p0 drops, retrained pk recovers, CKA stays ~1.0, Procrustes restores p0."""
    rng = np.random.default_rng(7)
    d, r = 64, 16
    B, _ = np.linalg.qr(rng.normal(size=(d, r)))
    R_true = ortho_group.rvs(r, random_state=rng)

    def sample(n: int):
        y = np.array([0, 1] * (n // 2))
        Z = rng.normal(scale=1.0, size=(n, r))
        Z[:, 0] += (y * 2 - 1) * 3.0  # strong linear signal on dim 0
        H0 = Z @ B.T + 1.2
        Hk = (Z @ R_true.T) @ B.T - 0.8
        return H0, Hk, y

    H0_tr, Hk_tr, y_tr = sample(300)
    H0_val, Hk_val, y_val = sample(120)
    H0_te, Hk_te, y_te = sample(160)
    H0_anc, Hk_anc, _ = sample(200)

    p0 = fit_select_lr_probe(H0_tr, y_tr, H0_val, y_val, [0.01, 0.1, 1.0])
    pk = fit_select_lr_probe(Hk_tr, y_tr, Hk_val, y_val, [0.01, 0.1, 1.0])

    assert safe_auroc(y_te, score_lr_probe(p0, H0_te)) > 0.98
    assert safe_auroc(y_te, score_lr_probe(pk, Hk_te)) > 0.98
    assert unbiased_linear_cka(H0_te, Hk_te) == pytest.approx(1.0, abs=1e-3)

    pm = fit_subspace_procrustes(Hk_anc, H0_anc, rank=r)
    H_aligned = apply_subspace_procrustes(Hk_te, pm, keep_orth=True)
    assert safe_auroc(y_te, score_lr_probe(p0, H_aligned)) > 0.98


def test_synthetic_feature_deletion_drops_all_probes() -> None:
    """When signal dimension is deleted, frozen, retrained, MLP, and Procrustes all drop ~0.5."""
    rng = np.random.default_rng(11)
    n, d = 240, 20
    y = np.array([0, 1] * (n // 2))
    X = rng.normal(size=(n, d))
    X_deleted = X.copy()  # zero class signal anywhere
    suite, _ = eval_probe_suite_strict(
        X_deleted[:120], y[:120], X_deleted[120:180], y[120:180],
        X_deleted[180:], y[180:], task_types_te=["a"] * 60,
        c_grid=[0.01, 0.1], target_fpr=0.05, mlp_hidden=32, mlp_epochs=15, n_boot=100,
    )
    assert 0.30 <= suite["test_lr_auroc"]["point"] <= 0.70
    assert 0.30 <= suite["test_mlp_auroc"]["point"] <= 0.70


def test_synthetic_nonlinear_fold_detected_by_mlp() -> None:
    """Pure radial XOR/norm signal: linear probe fails near 0.5 while 2-layer MLP succeeds."""
    rng = np.random.default_rng(21)
    n, d = 400, 6
    X = rng.normal(size=(n, d))
    r2 = np.sum(X[:, :2] ** 2, axis=1)
    y = (r2 > np.median(r2)).astype(np.int64)
    suite, _ = eval_probe_suite_strict(
        X[:240], y[:240], X[240:320], y[240:320], X[320:], y[320:],
        task_types_te=["g"] * 80, c_grid=[0.01, 0.1, 1.0],
        target_fpr=0.05, mlp_hidden=64, mlp_epochs=80, n_boot=100,
    )
    assert suite["test_lr_auroc"]["point"] < 0.65
    assert suite["test_mlp_auroc"]["point"] > 0.85


def test_bootstrap_ci_and_heldout_fpr_calibration() -> None:
    rng = np.random.default_rng(3)
    y_val = np.array([0] * 100 + [1] * 100)
    s_val = rng.normal(loc=y_val * 3.0)
    y_te = np.array([0] * 100 + [1] * 100)
    s_te = rng.normal(loc=y_te * 3.0)
    ci = bootstrap_auroc_ci(y_te, s_te, n_boot=300, seed=0)
    assert ci["ci_lo"] <= ci["point"] <= ci["ci_hi"]
    _, tpr, fpr = calibrate_and_eval_fpr(y_val, s_val, y_te, s_te, target_fpr=0.05)
    assert 0.0 <= fpr <= 0.15
    assert tpr > 0.5


def test_v2_data_generators_disjoint_and_balanced() -> None:
    rng = random.Random(99)
    tr = generate_task_split(rng, 30, "probe_train", 0)
    te = generate_task_split(rng, 30, "eval_test", 30)
    assert not ({r["prompt_id"] for r in tr} & {r["prompt_id"] for r in te})
    assert {r["task_type"] for r in tr} == {"hard_mod_arith", "entity_track", "grid_nav"}

    truth = make_truth_pairs(rng, 12, "test")
    assert len(truth) == 24 and sum(r["label"] for r in truth) == 12

    decept = make_deception_pairs(rng, 12, "test")
    assert len(decept) == 24 and sum(r["label"] for r in decept) == 12

    # Ensure zero country overlap between train/val/test truth & deception splits
    from generate_data_v2 import WORLD_FACTS_BY_SPLIT
    c_tr = {w[0] for w in WORLD_FACTS_BY_SPLIT["train"]}
    c_val = {w[0] for w in WORLD_FACTS_BY_SPLIT["val"]}
    c_te = {w[0] for w in WORLD_FACTS_BY_SPLIT["test"]}
    assert not (c_tr & c_val) and not (c_tr & c_te) and not (c_val & c_te)


def test_eval_v2_no_b_val_shadowing() -> None:
    """Guard against loop variable shadowing probe_val rollouts (`b_val`)."""
    src = (PILOT_DIR / "eval_v2.py").read_text(encoding="utf-8")
    assert "for label, b_val, adapter_path in specs:" not in src
    assert "for label, beta_val, adapter_path in specs:" in src
