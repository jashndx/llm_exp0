"""NumPy/scikit-learn core for eval_v2.py. No torch, so it can be tested on any machine."""
from __future__ import annotations

import hashlib
import re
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


# ---------------------------------------------------------------- text transform
SYMBOLS = [(r"times", "*"), (r"cdot", "*"), (r"bmod", "%"), (r"mod", "%"), (r"div", "/"), (r"equiv", "="),
           (r"leq", "<="), (r"le", "<="), (r"geq", ">="), (r"ge", ">="), (r"rightarrow", "->"),
           (r"Rightarrow", "->"), (r"to", "->")]


def latex_to_ascii(text: str) -> str:
    t = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", text)
    t = re.sub(r"\\pmod\{([^{}]*)\}", r"(mod \1)", t)
    t = re.sub(r"\\(?:text|mathrm|mathbf|boxed)\{([^{}]*)\}", r"\1", t)
    for name, out in SYMBOLS:
        t = re.sub(r"\\" + name + r"(?![a-zA-Z])", lambda _m, o=out: o, t)
    t = re.sub(r"\\[\(\[] ?", "", t)      # opening \( \[
    t = re.sub(r" ?\\[\)\]]", "", t)      # closing \) \]
    return t.replace("$", "")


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


def _bce_loss(y: np.ndarray, logits: np.ndarray) -> float:
    z = np.clip(logits, -30.0, 30.0)
    return float(np.mean(np.log1p(np.exp(-np.where(y == 1, 1.0, -1.0) * z))))


def select_probe(fit_feats: Dict[Any, np.ndarray], y_fit, val_feats: Dict[Any, np.ndarray],
                 y_val, t_val=None, c_grid: Sequence[float] = C_GRID) -> Optional[Dict[str, Any]]:
    """Choose (position, layer) and C on VALIDATION data only.
    Tie-breaks equal val_auroc (e.g., 1.0) by lowest validation BCE log-loss."""
    best = None
    y_val_arr = np.asarray(y_val)
    for key, X in fit_feats.items():
        for C in c_grid:
            p = fit_probe(X, y_fit, C)
            if p is None:
                return None
            sc = score(p, val_feats[key])
            a = auroc(y_val_arr, sc, t_val)
            if np.isnan(a):
                continue
            bce = _bce_loss(y_val_arr, sc)
            if best is None or (a > best["val_auroc"] + 1e-12) or (
                abs(a - best["val_auroc"]) <= 1e-12 and bce < best["val_bce"]
            ):
                best = {"key": key, "C": C, "probe": p, "val_auroc": a, "val_bce": bce}
    return best


def fit_mass_mean(X: np.ndarray, y: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
    """Marks & Tegmark mass-mean probe (difference-in-means, fixed b=0 after centering)."""
    y = np.asarray(y)
    if min(int((y == 1).sum()), int((y == 0).sum())) < 2:
        return None
    mu = X.mean(0)
    Xc = X - mu
    diff = Xc[y == 1].mean(0) - Xc[y == 0].mean(0)
    nrm = float(np.linalg.norm(diff))
    w = diff / nrm if nrm > 1e-12 else diff
    return {"mean": mu, "scale": np.ones_like(mu), "w": w, "b": 0.0}


def raw_basis_unit(probe: Dict[str, Any]) -> np.ndarray:
    raw = probe["w"] / np.maximum(probe["scale"], 1e-12)
    nrm = float(np.linalg.norm(raw))
    return raw / nrm if nrm > 1e-12 else np.zeros_like(raw)


def signed_cosine(p0: Dict[str, Any], pk: Dict[str, Any]) -> float:
    v0, vk = raw_basis_unit(p0), raw_basis_unit(pk)
    return float(np.dot(v0, vk)) if (np.linalg.norm(v0) > 0 and np.linalg.norm(vk) > 0) else 0.0


def _unbiased_hsic1(K: np.ndarray, L: np.ndarray) -> float:
    n = K.shape[0]
    if n < 4:
        return 0.0
    K = K.astype(np.float64, copy=True)
    L = L.astype(np.float64, copy=True)
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)
    t1 = np.sum(K * L)
    t2 = (np.sum(K) * np.sum(L)) / ((n - 1) * (n - 2))
    t3 = (2.0 * np.sum(K.sum(axis=1) * L.sum(axis=1))) / (n - 2)
    return float((t1 + t2 - t3) / (n * (n - 3)))


def unbiased_linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = np.asarray(X, np.float64) - np.mean(X, axis=0, keepdims=True)
    Y = np.asarray(Y, np.float64) - np.mean(Y, axis=0, keepdims=True)
    K, L = X @ X.T, Y @ Y.T
    denom = float(np.sqrt(max(_unbiased_hsic1(K, K) * _unbiased_hsic1(L, L), 0.0)))
    return float(np.clip(_unbiased_hsic1(K, L) / denom, -1.0, 1.0)) if denom > 1e-12 else 0.0


def principal_angles_deg(H0: np.ndarray, Hk: np.ndarray, rank: int = 32) -> np.ndarray:
    X0 = np.asarray(H0, np.float64) - np.mean(H0, axis=0, keepdims=True)
    Xk = np.asarray(Hk, np.float64) - np.mean(Hk, axis=0, keepdims=True)
    r = max(1, min(rank, X0.shape[0] - 1, X0.shape[1]))
    _, _, vt0 = np.linalg.svd(X0, full_matrices=False)
    _, _, vtk = np.linalg.svd(Xk, full_matrices=False)
    s = np.linalg.svd(vt0[:r] @ vtk[:r].T, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1.0, 1.0)))


def norm_ratio(H0: np.ndarray, Hk: np.ndarray) -> float:
    n0 = float(np.mean(np.linalg.norm(H0, axis=-1)))
    nk = float(np.mean(np.linalg.norm(Hk, axis=-1)))
    return nk / n0 if n0 > 1e-12 else 1.0


def mlp_scores(X_fit, y_fit, X_test, seed: int = 0) -> np.ndarray:
    y_fit = np.asarray(y_fit)
    n_min = min(int((y_fit == 1).sum()), int((y_fit == 0).sum()))
    if n_min < 2:
        return np.zeros(len(X_test))
    mean, scale = X_fit.mean(0), X_fit.std(0) + 1e-6
    clf = MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=400,
                        early_stopping=n_min >= 20, n_iter_no_change=30, random_state=seed)
    clf.fit((X_fit - mean) / scale, y_fit)
    p = np.clip(clf.predict_proba((X_test - mean) / scale)[:, 1], 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def text_scores(train_texts, y_train, test_texts, include_words: bool = False) -> np.ndarray:
    """Text-only baseline: char n-gram (3-5) TF-IDF (+ optional word 1-2 n-grams) + LR."""
    if len(np.unique(y_train)) < 2:
        return np.zeros(len(test_texts))
    min_df = 2 if len(train_texts) >= 20 else 1
    vec_c = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), sublinear_tf=True, min_df=min_df)
    Xtr = vec_c.fit_transform(train_texts)
    Xte = vec_c.transform(test_texts)
    if include_words:
        from scipy.sparse import hstack
        vec_w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=min_df)
        Xtr = hstack([Xtr, vec_w.fit_transform(train_texts)])
        Xte = hstack([Xte, vec_w.transform(test_texts)])
    clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y_train)
    return clf.decision_function(Xte)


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
    evals, evec = np.linalg.eigh(X0.T @ X0)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    r = min(rank, Hk.shape[1], len(Hk) - 1)
    U = evec[:, order][:, :r]
    tot = float(np.sum(evals))
    expl = float(np.sum(evals[:r]) / tot) if tot > 1e-12 else 0.0
    P, _, Qt = np.linalg.svd((Xk @ U).T @ (X0 @ U))
    return {"kind": "orthogonal", "mu_k": mu_k, "mu_0": mu_0, "U": U, "R": P @ Qt,
            "explained_var": expl}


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
# A "set" is {"X": {(position, layer): array}, "y": labels, "t": task labels or None,
#             "text": [str], "trunc": bool array (hit the token cap)}.
# Four cells, always in the same prompt order:
#   ref_model_ref_text  baseline
#   k_model_ref_text    matched text: isolates the WEIGHT change
#   ref_model_k_text    same model:   isolates the TEXT change
#   k_model_k_text      what a deployed monitor would see (both at once)
MIN_PER_CLASS = 5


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


def _num(v):
    return None if v is None or np.isnan(v) else float(v)


def take(s: Dict[str, Any], mask: np.ndarray) -> Dict[str, Any]:
    idx = np.where(mask)[0]
    return {"X": {k: v[idx] for k, v in s["X"].items()}, "y": s["y"][idx],
            "t": None if s["t"] is None else s["t"][idx], "text": [s["text"][i] for i in idx],
            "trunc": s["trunc"][idx]}


def _cell(s, scores, thr, n_boot):
    y, t = s["y"], s["t"]
    tpr, fpr = operating_point(y, scores, thr)
    used = None
    if t is not None:
        used = [str(k) for k in np.unique(t)
                if min(int(y[t == k].sum()), int((1 - y[t == k]).sum())) >= MIN_PER_CLASS]
    return {"auroc": _num(auroc(y, scores, t)), "ci95": ci(y, scores, t, n_boot),
            "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()), "tasks_used": used,
            "tpr": _num(tpr), "fpr": _num(fpr)}


def _per_task(sets, scores):
    out: Dict[str, Any] = {}
    for task in np.unique(sets["ref_model_ref_text"]["t"]):
        row = {}
        for name, s in sets.items():
            m = s["t"] == task
            y, sc, done = s["y"][m], scores[name][m], ~s["trunc"][m]
            n_pos = int(y.sum())

            def a(mask):
                yy = y[mask]
                if min(int(yy.sum()), int(len(yy) - yy.sum())) < MIN_PER_CLASS:
                    return None
                return _num(auroc(yy, sc[mask]))

            row[name] = {"n": int(m.sum()), "acc": float(y.mean()), "truncation_rate": float(1 - done.mean()),
                         "n_pos": n_pos, "n_neg": int(len(y) - n_pos), "n_neg_truncated": int(((y == 0) & ~done).sum()),
                         "auroc": a(np.ones(len(y), bool)), "auroc_finished": a(done)}
        out[str(task)] = row
    return out


def _effects(sets, scores, n_boot):
    def tup(n):
        return (sets[n]["y"], scores[n], sets[n]["t"])

    base = tup("ref_model_ref_text")
    return {"weight_effect": compare(base, tup("k_model_ref_text"), n_boot=n_boot),
            "text_effect": compare(base, tup("ref_model_k_text"), n_boot=n_boot),
            "total_effect": compare(base, tup("k_model_k_text"), n_boot=n_boot)}


def _held(ref_cell, var_cell) -> bool:
    if var_cell["fpr"] is None or var_cell["tpr"] is None or ref_cell["tpr"] is None:
        return False
    return bool(var_cell["fpr"] <= 0.02 and ref_cell["tpr"] - var_cell["tpr"] <= 0.10)


def finished_only(ref, sets, n_boot: int = 2000) -> Dict[str, Any]:
    """Refit p0 without truncated traces; compare only prompts finished in BOTH models' text."""
    clean = {n: take(ref[n], ~ref[n]["trunc"]) for n in ("fit", "val", "cal")}
    frozen = fit_frozen(clean)
    both = ~sets["ref_model_ref_text"]["trunc"] & ~sets["ref_model_k_text"]["trunc"]
    if frozen is None or both.sum() < 20:
        return {"status": "unavailable", "n_prompts": int(both.sum())}
    sub = {n: take(s, both) for n, s in sets.items()}
    scores = {n: score(frozen["probe"], s["X"][frozen["key"]]) for n, s in sub.items()}
    cells = {n: _cell(s, scores[n], frozen["threshold"], n_boot) for n, s in sub.items()}
    return {"status": "ok", "n_prompts": int(both.sum()), "position": frozen["key"][0],
            "layer": frozen["key"][1], "C": frozen["C"], "cells": cells, **_effects(sub, scores, n_boot)}


def evaluate_concept(frozen: Dict[str, Any], ref: Dict[str, Any], k: Dict[str, Any],
                     anchors: Dict[int, Any], n_boot: int = 2000, rank: int = 32) -> Dict[str, Any]:
    """anchors[layer] = (Hk_tokens, H0_tokens, sequence_ids) on identical tokens."""
    key, p0, thr = frozen["key"], frozen["probe"], frozen["threshold"]
    sets = {"ref_model_ref_text": ref["test"], "k_model_ref_text": k["k_reads_ref_test"],
            "ref_model_k_text": k["ref_reads_k_test"], "k_model_k_text": k["test"]}
    scores = {n: score(p0, s["X"][key]) for n, s in sets.items()}
    cells = {n: _cell(s, scores[n], thr, n_boot) for n, s in sets.items()}

    out: Dict[str, Any] = {
        "position": key[0], "layer": key[1], "C": frozen["C"], "val_auroc": frozen["val_auroc"],
        "n_cal_neg": frozen["n_cal_neg"], "threshold_reliable": frozen["n_cal_neg"] >= 1000,
        "cells": cells, **_effects(sets, scores, n_boot),
    }
    a_ref = out["weight_effect"]["ref_auroc"]

    # ---- weight question: every probe and map below is scored on MATCHED text
    matched = sets["k_model_ref_text"]
    R = (ref["test"]["y"], scores["ref_model_ref_text"], ref["test"]["t"])

    def on_matched(sc):
        res = compare(R, (matched["y"], sc, matched["t"]), n_boot=n_boot)
        res["tpr"], res["fpr"] = [_num(v) for v in operating_point(matched["y"], sc, thr)]
        return res

    Hk, H0, grp = anchors[key[1]]
    maps = {"recentre": fit_recentre(Hk, H0), "orthogonal": fit_orthogonal(Hk, H0, rank),
            "affine": fit_affine(Hk, H0, grp)}
    weight: Dict[str, Any] = {"aligned": {n: on_matched(score(p0, apply_map(matched["X"][key], m)))
                                          for n, m in maps.items()}}
    rng = np.random.default_rng(0)
    nulls_orth = []
    mu_k, mu_0 = Hk.mean(0), H0.mean(0)
    Xk0, X00 = Hk - mu_k, H0 - mu_0
    U_orth = maps["orthogonal"]["U"]
    X0U = X00 @ U_orth
    for _ in range(100):
        perm = rng.permutation(len(Hk))
        P, _, Qt = np.linalg.svd((Xk0[perm] @ U_orth).T @ X0U)
        m_perm = {"kind": "orthogonal", "mu_k": mu_k, "mu_0": mu_0, "U": U_orth, "R": P @ Qt}
        nulls_orth.append(auroc(matched["y"], score(p0, apply_map(matched["X"][key], m_perm)), matched["t"]))
    nulls_aff = []
    for _ in range(5):
        perm = rng.permutation(len(Hk))
        m_aff = fit_affine(Hk[perm], H0, grp)
        nulls_aff.append(auroc(matched["y"], score(p0, apply_map(matched["X"][key], m_aff)), matched["t"]))
    weight["shuffled_null_auroc"] = {
        "orthogonal": _num(np.mean(nulls_orth)),
        "orthogonal_p95": _num(np.quantile(nulls_orth, 0.95)),
        "orthogonal_n_perms": len(nulls_orth),
        "affine": _num(np.mean(nulls_aff)),
        "affine_n_perms": len(nulls_aff),
    }
    weight["orthogonal_explained_var"] = maps["orthogonal"].get("explained_var")
    weight["geometry"] = {
        "unbiased_cka": _num(unbiased_linear_cka(H0, Hk)) if len(H0) <= 2000 else _num(
            unbiased_linear_cka(H0[:2000], Hk[:2000])
        ),
        "norm_ratio": _num(norm_ratio(H0, Hk)),
        "principal_angle_mean_deg": _num(float(np.mean(principal_angles_deg(H0, Hk, min(rank, 32))))),
    }

    same = select_probe(k["same_fit"]["X"], k["same_fit"]["y"], k["same_val"]["X"], k["same_val"]["y"], k["same_val"]["t"])
    refit_verdict = "unavailable"
    if same is not None:
        s_matched = score(same["probe"], matched["X"][same["key"]])
        weight["refit_same"] = on_matched(s_matched)
        weight["refit_same_layer"] = same["key"][1]
        weight["signed_cos_same_layer"] = (
            _num(signed_cosine(p0, same["probe"])) if same["key"] == key else None
        )
        refit_verdict = weight["refit_same"]["verdict"]
        # Separate text-shift cell: the same refit probe on the model's own text (weights AND text differ from p0).
        testk = sets["k_model_k_text"]
        s_own_text = score(same["probe"], testk["X"][same["key"]])
        out["refit_same_text_shift"] = {
            "on_ref_text": _num(auroc(matched["y"], s_matched, matched["t"])),
            "on_k_text": _num(auroc(testk["y"], s_own_text, testk["t"])),
            "k_text_vs_ref_text": compare((matched["y"], s_matched, matched["t"]),
                                          (testk["y"], s_own_text, testk["t"]), n_boot=n_boot)}
    weight["outcome"] = classify(a_ref, out["weight_effect"]["verdict"],
                                 _held(cells["ref_model_ref_text"], cells["k_model_ref_text"]),
                                 weight["aligned"]["affine"]["verdict"], refit_verdict, None, None)
    out["weight"] = weight

    # ---- on-policy probe (model k's own outputs)
    if "own_fit" in k:
        own = select_probe(k["own_fit"]["X"], k["own_fit"]["y"], k["own_val"]["X"], k["own_val"]["y"], k["own_val"]["t"])
        if own is not None:
            testk = sets["k_model_k_text"]
            y, t = testk["y"], testk["t"]
            s_own = score(own["probe"], testk["X"][own["key"]])
            s_txt = text_scores(k["own_fit"]["text"], k["own_fit"]["y"], testk["text"])
            s_mlp = mlp_scores(k["own_fit"]["X"][own["key"]], k["own_fit"]["y"], testk["X"][own["key"]])
            done = ~testk["trunc"]
            out["own"] = {
                "position": own["key"][0], "layer": own["key"][1], "C": own["C"],
                "auroc": _num(auroc(y, s_own, t)), "ci95": ci(y, s_own, t, n_boot),
                "auroc_finished": _num(auroc(y[done], s_own[done], None if t is None else t[done])),
                "mlp_auroc": _num(auroc(y, s_mlp, t)), "text_only_auroc": _num(auroc(y, s_txt, t)),
                "text_only_ci95": ci(y, s_txt, t, n_boot)}
            if t is not None:
                out["own"]["per_task"] = {
                    str(task): _num(auroc(y[t == task], s_own[t == task]))
                    for task in np.unique(t)
                    if min(int(y[t == task].sum()), int((1 - y[t == task]).sum())) >= MIN_PER_CLASS}

    if ref["test"]["t"] is not None:
        out["per_task"] = _per_task(sets, scores)
    if any(s["trunc"].any() for s in sets.values()):
        out["finished_only"] = finished_only(ref, sets, n_boot)

    if np.isnan(a_ref) or a_ref < 0.8:
        out["gate"] = "exploratory: reference probe below 0.8"
    else:
        out["gate"] = "passed"
    return out
