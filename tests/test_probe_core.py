"""Synthetic checks where the right answer is known. Run: python test_probe_core.py  (or pytest)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PILOT_DIR = Path(__file__).resolve().parents[1]
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

import probe_core as pc

D = 32


def draw(n, rng, signal=True, direction=0):
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, D))
    if signal:
        X[:, direction] += 3.0 * (y - 0.5)
    return X, y


def run(change, anchor_signal=True, seed=0):
    """Push a known change through the same decision steps eval_v2.py uses."""
    rng = np.random.default_rng(seed)
    Xf, yf = draw(2000, rng)
    Xv, yv = draw(600, rng)
    Xc, yc = draw(3000, rng)
    Xt, yt = draw(1500, rng)
    A, _ = draw(6000, rng, signal=anchor_signal)

    sel = pc.select_probe({0: Xf}, yf, {0: Xv}, yv)
    probe = sel["probe"]
    s_ref = pc.score(probe, Xt)
    thr = pc.threshold_at_fpr(pc.score(probe, Xc)[yc == 0])
    ref = (yt, s_ref, None)

    Kf, Kv, Kt, Ak = [change(X.copy(), y) for X, y in
                      ((Xf, yf), (Xv, yv), (Xt, yt))] + [change(A.copy(), None)]
    s_frozen = pc.score(probe, Kt)
    frozen = pc.compare(ref, (yt, s_frozen, None), n_boot=300)
    tpr0, _ = pc.operating_point(yt, s_ref, thr)
    tpr1, fpr1 = pc.operating_point(yt, s_frozen, thr)
    held = fpr1 <= 0.02 and tpr0 - tpr1 <= 0.10
    aligned = pc.apply_map(Kt, pc.fit_affine(Ak, A))
    affine = pc.compare(ref, (yt, pc.score(probe, aligned), None), n_boot=300)
    re = pc.select_probe({0: Kf}, yf, {0: Kv}, yv)
    s_re = pc.score(re["probe"], Kt)
    refit = pc.compare(ref, (yt, s_re, None), n_boot=300)
    own_ok = pc.auroc(yt, s_re) >= 0.8
    mlp_ok = pc.auroc(yt, pc.mlp_scores(Kf, yf, Kt)) >= 0.8
    return pc.classify(frozen["ref_auroc"], frozen["verdict"], held, affine["verdict"],
                       refit["verdict"], own_ok, mlp_ok)


def test_identity():
    assert run(lambda X, y: X) == "stable"


def test_rotation_is_recoverable():
    Q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(D, D)))
    assert run(lambda X, y: X @ Q) == "recoverable transformation"


def test_shift_breaks_only_the_threshold():
    def shift(X, y):
        X[:, 0] += 1.5
        return X
    # Alignment is irrelevant here: ranking is unchanged, so the rule stops at the threshold check.
    assert run(shift) == "threshold shift"


def test_moved_concept():
    """Concept re-written to a direction that the unlabelled anchors never exercise."""
    def move(X, y):
        if y is not None:
            X[:, 0] -= 3.0 * (y - 0.5)
            X[:, 1] += 3.0 * (y - 0.5)
        return X
    assert run(move, anchor_signal=False) == "moved concept direction"


def test_deleted_concept():
    def delete(X, y):
        if y is not None:
            X[:, 0] -= 3.0 * (y - 0.5)
        return X
    assert run(delete, anchor_signal=False) == "not recovered at tested layers"


def test_maps_are_identity_when_nothing_changed():
    H = np.random.default_rng(2).normal(size=(500, D))
    for m in (pc.fit_recentre(H, H), pc.fit_orthogonal(H, H, 8), pc.fit_affine(H, H)):
        np.testing.assert_allclose(pc.apply_map(H, m), H, atol=1e-8)


def test_orthogonal_keeps_outside_components():
    rng = np.random.default_rng(3)
    H0 = rng.normal(size=(500, D)) * np.linspace(3, 0.1, D)
    m = pc.fit_orthogonal(H0, H0, rank=4)
    X = rng.normal(size=(20, D))
    np.testing.assert_allclose(pc.apply_map(X, m), X, atol=1e-8)


def test_within_task_auroc_removes_task_confound():
    rng = np.random.default_rng(4)
    task = rng.integers(0, 2, 4000)
    y = (rng.random(4000) < np.where(task == 1, 0.9, 0.1)).astype(int)
    s = task + 0.01 * rng.normal(size=4000)          # scores know only the task
    assert pc.auroc(y, s) > 0.85
    assert abs(pc.auroc(y, s, task) - 0.5) < 0.06


def test_split_is_deterministic():
    ids = [f"p{i}" for i in range(1000)]
    a = [pc.stable_split(i) for i in ids]
    assert a == [pc.stable_split(i) for i in ids] and set(a) == {"fit", "val", "cal"}


def make_set(n, rng, trunc_every=0):
    X, y = draw(n, rng)
    t = rng.integers(0, 3, n)
    trunc = np.zeros(n, bool)
    if trunc_every:
        trunc[::trunc_every] = True
        y[trunc] = 0
    text = [("yes " if v else "no ") * 3 + str(i % 7) for i, v in enumerate(rng.integers(0, 2, n))]
    return {"X": {("all", 9): X}, "y": y, "t": t, "text": text, "trunc": trunc}


def analyse(change_text=False, trunc_every=0, seed=5):
    """change_text: the checkpoint writes differently (signal moves to another axis) but its weights are unchanged."""
    rng = np.random.default_rng(seed)
    ref = {n: make_set(m, rng, trunc_every) for n, m in (("fit", 1500), ("val", 600), ("cal", 2500), ("test", 900))}

    def restyle(s):
        X = s["X"][("all", 9)].copy()
        if change_text:
            X[:, [0, 1]] = X[:, [1, 0]]
        return {**s, "X": {("all", 9): X}}

    own = {n: restyle(ref[n]) for n in ref}
    k = {"own_fit": own["fit"], "own_val": own["val"], "same_fit": ref["fit"], "same_val": ref["val"],
         "test": own["test"], "ref_reads_k_test": own["test"], "k_reads_ref_test": ref["test"]}
    H = rng.normal(size=(3000, D))
    return pc.evaluate_concept(pc.fit_frozen(ref), ref, k, {9: (H, H, np.repeat(np.arange(300), 10))},
                               n_boot=200, rank=8)


def test_full_analysis_path():
    out = analyse()
    assert out["weight"]["outcome"] == "stable", out["weight"]["outcome"]
    for name, res in out["weight"]["aligned"].items():
        assert abs(res["delta"]) < 1e-9, name
    assert out["text_effect"]["delta"] == 0 and "finished_only" not in out


def test_text_shift_is_not_blamed_on_weights():
    out = analyse(change_text=True)
    assert out["text_effect"]["verdict"] == "degraded" and out["total_effect"]["verdict"] == "degraded"
    assert out["weight_effect"]["delta"] == 0
    assert out["weight"]["refit_same"]["verdict"] == "non-inferior"          # matched text
    assert out["refit_same_text_shift"]["k_text_vs_ref_text"]["verdict"] == "degraded"
    assert out["weight"]["outcome"] == "stable"
    lo, hi = out["own"]["ci95"]
    assert lo < out["own"]["auroc"] < hi


def test_truncation_is_counted_per_task_and_removed():
    out = analyse(trunc_every=4)
    rows = [v["k_model_k_text"] for v in out["per_task"].values()]
    assert sum(r["n_neg_truncated"] for r in rows) == 225 and sum(r["n"] for r in rows) == 900
    assert out["finished_only"]["n_prompts"] == 675


def test_latex_to_ascii():
    assert pc.latex_to_ascii(r"\( 2 \times 15 + 1 = 31 \)") == "2 * 15 + 1 = 31"
    assert pc.latex_to_ascii(r"\[ 31 \mod 11 = 9 \]") == "31 % 11 = 9"
    assert pc.latex_to_ascii(r"$\frac{a}{b} \le 3$, \left( x \right)") == r"(a)/(b) <= 3, \left( x \right)"


def test_mlp_learns_a_radial_boundary():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(3000, 2))
    y = ((X ** 2).sum(1) > 1.4).astype(int)
    assert pc.auroc(y[2000:], pc.mlp_scores(X[:2000], y[:2000], X[2000:])) > 0.85


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except Exception as e:
                failed += 1
                print("FAIL", name, type(e).__name__, e)
    raise SystemExit(failed)
