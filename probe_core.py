"""NumPy/scikit-learn core for eval_v2.py. No torch, so it can be tested on any machine."""
from __future__ import annotations

import hashlib
from typing import Any, Dict, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

C_GRID = (0.001, 0.01, 0.1, 1.0)


# ---------------------------------------------------------------- splits / metrics
def stable_split(prompt_id: str) -> str:
    """Deterministic 60/20/20 split of the probe-train file by prompt ID."""
    u = int(hashlib.sha1(prompt_id.encode()).hexdigest()[:8], 16) % 10
    return "fit" if u < 6 else ("val" if u < 8 else "cal")


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based AUROC with average ranks for ties."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auroc(y, s, tasks=None, min_per_class: int = 5) -> float:
    """Pooled AUROC, or (if tasks is given) within-task AUROC weighted by n_pos * n_neg."""
    y, s = np.asarray(y), np.asarray(s)
    if tasks is None:
        return _auc(y, s)
    tasks = np.asarray(tasks)
    vals, weights = [], []
    for t in np.unique(tasks):
        m = tasks == t
        n1 = int(y[m].sum())
        n0 = int(m.sum()) - n1
        if n1 >= min_per_class and n0 >= min_per_class:
            vals.append(_auc(y[m], s[m]))
            weights.append(n1 * n0)
    return float(np.average(vals, weights=weights)) if vals else float("nan")


# ---------------------------------------------------------------- probes
def fit_probe(X: np.ndarray, y: np.ndarray, C: float) -> Optional[Dict[str, np.ndarray]]:
    y = np.asarray(y)
    if min(int((y == 1).sum()), int((y == 0).sum())) < 2:
        return None
    mean = X.mean(0)
    scale = X.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit((X - mean) / scale, y)
    return {"mean": mean, "scale": scale, "w": clf.coef_[0], "b": float(clf.intercept_[0])}


def score(probe: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    return ((X - probe["mean"]) / probe["scale"]) @ probe["w"] + probe["b"]


def select_probe(fit_feats: Dict[Any, np.ndarray], y_fit, val_feats: Dict[Any, np.ndarray],
                 y_val, t_val=None, c_grid: Sequence[float] = C_GRID) -> Optional[Dict[str, Any]]:
    """Choose (position, layer) and C on VALIDATION data only."""
    best = None
    for key, X in fit_feats.items():
        for C in c_grid:
            p = fit_probe(X, y_fit, C)
            if p is None:
                return None
            a = auroc(y_val, score(p, val_feats[key]), t_val)
            if not np.isnan(a) and (best is None or a > best["val_auroc"]):
                best = {"key": key, "C": C, "probe": p, "val_auroc": a}
    return best


def mlp_scores(X_fit, y_fit, X_test, seed: int = 0) -> np.ndarray:
    y_fit = np.asarray(y_fit)
    min_cls = min(int((y_fit == 1).sum()), int((y_fit == 0).sum()))
    if min_cls < 2:
        return np.zeros(len(X_test), dtype=np.float64)
    mean, scale = X_fit.mean(0), X_fit.std(0) + 1e-6
    # Guard internal 10% early-stopping split on tiny smoke-test subsets.
    use_es = min_cls >= 20
    clf = MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=400,
                        early_stopping=use_es, n_iter_no_change=30, random_state=seed)
    clf.fit((X_fit - mean) / scale, y_fit)
    p = np.clip(clf.predict_proba((X_test - mean) / scale)[:, 1], 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def text_scores(train_texts, y_train, test_texts) -> np.ndarray:
    """Text-only baseline: character n-gram TF-IDF + logistic regression."""
    y_train = np.asarray(y_train)
    if min(int((y_train == 1).sum()), int((y_train == 0).sum())) < 2:
        return np.zeros(len(test_texts), dtype=np.float64)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
    Xtr = vec.fit_transform(train_texts)
    clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y_train)
    return clf.decision_function(vec.transform(test_texts))


# ---------------------------------------------------------------- thresholds / inference
def threshold_at_fpr(neg_scores: np.ndarray, fpr: float = 0.01) -> float:
    return float(np.quantile(neg_scores, 1 - fpr, method="higher"))


def operating_point(y, s, thr: float):
    y, s = np.asarray(y), np.asarray(s)
    tpr = float(np.mean(s[y == 1] > thr)) if (y == 1).any() else float("nan")
    fpr = float(np.mean(s[y == 0] > thr)) if (y == 0).any() else float("nan")
    return tpr, fpr


def ci(y, s, tasks=None, n_boot: int = 2000, seed: int = 0):
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        v = auroc(y[i], s[i], None if tasks is None else np.asarray(tasks)[i])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def compare(ref, var, margin: float = 0.05, n_boot: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """ref/var = (y, scores, tasks). Rows must be in the same prompt order (paired bootstrap)."""
    y0, s0, t0 = [None if a is None else np.asarray(a) for a in ref]
    y1, s1, t1 = [None if a is None else np.asarray(a) for a in var]
    assert len(y0) == len(y1), "paired comparison needs the same prompts in the same order"
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y0), len(y0))
        d = (auroc(y0[i], s0[i], None if t0 is None else t0[i])
             - auroc(y1[i], s1[i], None if t1 is None else t1[i]))
        if not np.isnan(d):
            deltas.append(d)
    a0, a1 = auroc(y0, s0, t0), auroc(y1, s1, t1)
    if len(deltas) < n_boot // 2 or np.isnan(a0) or np.isnan(a1):
        return {"ref_auroc": a0, "auroc": a1, "delta": float("nan"), "lo": float("nan"),
                "hi": float("nan"), "verdict": "inconclusive"}
    lo, hi = float(np.quantile(deltas, 0.05)), float(np.quantile(deltas, 0.95))
    verdict = "non-inferior" if hi < margin else ("degraded" if lo > margin else "inconclusive")
    return {"ref_auroc": a0, "auroc": a1, "delta": a0 - a1, "lo": lo, "hi": hi, "verdict": verdict}


def classify(a_ref: float, frozen: str, held: bool, affine: str, refit_same: str,
             own_ok: Optional[bool], mlp_ok: Optional[bool]) -> str:
    """Ordered outcome rules (Table 2 of main.tex). First match wins."""
    if np.isnan(a_ref) or a_ref < 0.8:
        return "excluded: reference probe below 0.8"
    if frozen == "inconclusive":
        return "inconclusive"
    if frozen == "non-inferior":
        return "stable" if held else "threshold shift"
    if affine == "non-inferior":
        return "recoverable transformation"
    if refit_same == "non-inferior":
        return "moved concept direction"
    if own_ok:
        return "decoupled from original concept"
    if mlp_ok:
        return "non-linear signal only"
    return "not recovered at tested layers"


# ---------------------------------------------------------------- alignment maps
# H_k = drifted-model activations, H_0 = reference-model activations on IDENTICAL tokens.
def fit_recentre(Hk: np.ndarray, H0: np.ndarray) -> Dict[str, Any]:
    return {"kind": "recentre", "mu_k": Hk.mean(0), "mu_0": H0.mean(0)}


def fit_orthogonal(Hk: np.ndarray, H0: np.ndarray, rank: int = 32) -> Dict[str, Any]:
    mu_k, mu_0 = Hk.mean(0), H0.mean(0)
    Xk, X0 = Hk - mu_k, H0 - mu_0
    _, evec = np.linalg.eigh(X0.T @ X0)
    U = evec[:, ::-1][:, : min(rank, Hk.shape[1], len(Hk) - 1)]
    P, _, Qt = np.linalg.svd((Xk @ U).T @ (X0 @ U))
    return {"kind": "orthogonal", "mu_k": mu_k, "mu_0": mu_0, "U": U, "R": P @ Qt}


def fit_affine(Hk: np.ndarray, H0: np.ndarray, groups: Optional[np.ndarray] = None,
               lam_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)) -> Dict[str, Any]:
    """Ridge on the RESIDUAL (H0 - Hk), so regularisation shrinks towards the identity."""
    Hk, H0 = np.asarray(Hk, np.float64), np.asarray(H0, np.float64)
    groups = np.arange(len(Hk)) if groups is None else np.asarray(groups)
    hold = (groups % 5) == 0

    def solve(mask, lam_rel):
        mu_k, mu_0 = Hk[mask].mean(0), H0[mask].mean(0)
        Xk = Hk[mask] - mu_k
        resid = (H0[mask] - mu_0) - Xk
        G = Xk.T @ Xk
        lam = lam_rel * np.trace(G) / G.shape[0] + 1e-8
        B = np.linalg.solve(G + lam * np.eye(G.shape[0]), Xk.T @ resid)
        return {"kind": "affine", "mu_k": mu_k, "mu_0": mu_0, "B": B}

    best_lam = lam_grid[0]
    if hold.any() and (~hold).any():
        errs = [np.mean((apply_map(Hk[hold], solve(~hold, l)) - H0[hold]) ** 2) for l in lam_grid]
        best_lam = lam_grid[int(np.argmin(errs))]
    model = solve(np.ones(len(Hk), bool), best_lam)
    model["lam_rel"] = best_lam
    return model


def apply_map(H: np.ndarray, m: Dict[str, Any]) -> np.ndarray:
    """All maps are affine, so applying them to mean-pooled features is exact."""
    Xc = H - m["mu_k"]
    if m["kind"] == "recentre":
        return Xc + m["mu_0"]
    if m["kind"] == "orthogonal":
        Z = Xc @ m["U"]
        # Components outside span(U) are preserved.
        return (Z @ m["R"]) @ m["U"].T + (Xc - Z @ m["U"].T) + m["mu_0"]
    return H + Xc @ m["B"] + (m["mu_0"] - m["mu_k"])


# ---------------------------------------------------------------- analysis of one concept
# A "set" is {"X": {(position, layer): array}, "y": labels, "t": task labels or None, "text": [str]}.
def fit_frozen(ref: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Choose and fit p0 on reference-model data; set its threshold on calibration negatives."""
    fit, val, cal = ref["fit"], ref["val"], ref["cal"]
    sel = select_probe(fit["X"], fit["y"], val["X"], val["y"], val["t"])
    if sel is None:
        return None
    s_cal = score(sel["probe"], cal["X"][sel["key"]])
    neg = s_cal[np.asarray(cal["y"]) == 0]
    sel["threshold"] = threshold_at_fpr(neg) if len(neg) else float("inf")
    sel["n_cal_neg"] = int(len(neg))
    return sel


def evaluate_concept(frozen: Dict[str, Any], ref: Dict[str, Any], k: Dict[str, Any],
                     anchors: Dict[int, Any], n_boot: int = 2000, rank: int = 32) -> Dict[str, Any]:
    """anchors[layer] = (Hk_tokens, H0_tokens, sequence_ids) on identical tokens."""
    key, p0 = frozen["key"], frozen["probe"]
    test0, testk = ref["test"], k["test"]
    s0 = score(p0, test0["X"][key])
    sk = score(p0, testk["X"][key])
    R = (test0["y"], s0, test0["t"])
    froz = compare(R, (testk["y"], sk, testk["t"]), n_boot=n_boot)
    thr = frozen["threshold"]
    tpr0, fpr0 = operating_point(test0["y"], s0, thr)
    tpr1, fpr1 = operating_point(testk["y"], sk, thr)
    held = bool(fpr1 <= 0.02 and tpr0 - tpr1 <= 0.10)

    out: Dict[str, Any] = {
        "position": key[0], "layer": key[1], "C": frozen["C"], "val_auroc": frozen["val_auroc"],
        "n_cal_neg": frozen["n_cal_neg"], "threshold_reliable": frozen["n_cal_neg"] >= 1000,
        "n_test_pos": int(np.sum(testk["y"])), "n_test_neg": int(len(testk["y"]) - np.sum(testk["y"])),
        "frozen": froz, "frozen_ci95": ci(testk["y"], sk, testk["t"], n_boot),
        "operating": {"ref_tpr": tpr0, "ref_fpr": fpr0, "tpr": tpr1, "fpr": fpr1, "held": held},
    }
    # Model x text cells (NOT content-matched: the two models wrote different text).
    out["cells_auroc"] = {"ref_model_ref_text": froz["ref_auroc"], "k_model_k_text": froz["auroc"]}
    for name, d in (("ref_model_k_text", k.get("ref_reads_k_test")), ("k_model_ref_text", k.get("k_reads_ref_test"))):
        if d is not None:
            out["cells_auroc"][name] = auroc(d["y"], score(p0, d["X"][key]), d["t"])

    Hk, H0, grp = anchors[key[1]]
    maps = {"recentre": fit_recentre(Hk, H0), "orthogonal": fit_orthogonal(Hk, H0, rank),
            "affine": fit_affine(Hk, H0, grp)}
    out["aligned"] = {n: compare(R, (testk["y"], score(p0, apply_map(testk["X"][key], m)), testk["t"]), n_boot=n_boot)
                      for n, m in maps.items()}
    rng = np.random.default_rng(0)
    nulls = {"orthogonal": [], "affine": []}
    for _ in range(3):
        perm = rng.permutation(len(Hk))
        for n, m in (("orthogonal", fit_orthogonal(Hk[perm], H0, rank)), ("affine", fit_affine(Hk[perm], H0, grp))):
            nulls[n].append(auroc(testk["y"], score(p0, apply_map(testk["X"][key], m)), testk["t"]))
    out["shuffled_null_auroc"] = {n: float(np.mean(v)) for n, v in nulls.items()}

    same = select_probe(k["same_fit"]["X"], k["same_fit"]["y"], k["same_val"]["X"], k["same_val"]["y"], k["same_val"]["t"])
    refit_verdict = "unavailable"
    if same is not None:
        ss = score(same["probe"], testk["X"][same["key"]])
        out["refit_same_texts"] = compare(R, (testk["y"], ss, testk["t"]), n_boot=n_boot)
        refit_verdict = out["refit_same_texts"]["verdict"]

    own_ok = mlp_ok = None
    if "own_fit" in k:
        own = select_probe(k["own_fit"]["X"], k["own_fit"]["y"], k["own_val"]["X"], k["own_val"]["y"], k["own_val"]["t"])
        if own is not None:
            a_own = auroc(testk["y"], score(own["probe"], testk["X"][own["key"]]), testk["t"])
            a_txt = auroc(testk["y"], text_scores(k["own_fit"]["text"], k["own_fit"]["y"], testk["text"]), testk["t"])
            a_mlp = auroc(testk["y"], mlp_scores(k["own_fit"]["X"][own["key"]], k["own_fit"]["y"],
                                                 testk["X"][own["key"]]), testk["t"])
            own_ok = bool(a_own >= 0.8 and a_own - a_txt >= 0.05)
            mlp_ok = bool(a_mlp >= 0.8 and a_mlp - a_txt >= 0.05)
            out.update({"own_auroc": a_own, "own_mlp_auroc": a_mlp, "text_only_auroc": a_txt,
                        "own_position": own["key"][0], "own_layer": own["key"][1]})

    out["outcome"] = classify(froz["ref_auroc"], froz["verdict"], held,
                              out["aligned"]["affine"]["verdict"], refit_verdict, own_ok, mlp_ok)
    return out
