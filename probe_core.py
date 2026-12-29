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
    n_min = min(int((y_fit == 1).sum()), int((y_fit == 0).sum()))
    if n_min < 2:
        return np.zeros(len(X_test))
    mean, scale = X_fit.mean(0), X_fit.std(0) + 1e-6
    clf = MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=400,
                        early_stopping=n_min >= 20, n_iter_no_change=30, random_state=seed)
    clf.fit((X_fit - mean) / scale, y_fit)
    p = np.clip(clf.predict_proba((X_test - mean) / scale)[:, 1], 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def text_scores(train_texts, y_train, test_texts) -> np.ndarray:
    """Text-only baseline: character n-gram TF-IDF + logistic regression."""
    if len(np.unique(y_train)) < 2:
        return np.zeros(len(test_texts))
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), sublinear_tf=True,
                          min_df=2 if len(train_texts) >= 20 else 1)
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
    nulls = {"orthogonal": [], "affine": []}
    for _ in range(3):
        perm = rng.permutation(len(Hk))
        for n, m in (("orthogonal", fit_orthogonal(Hk[perm], H0, rank)), ("affine", fit_affine(Hk[perm], H0, grp))):
            nulls[n].append(auroc(matched["y"], score(p0, apply_map(matched["X"][key], m)), matched["t"]))
    weight["shuffled_null_auroc"] = {n: _num(np.mean(v)) for n, v in nulls.items()}

    same = select_probe(k["same_fit"]["X"], k["same_fit"]["y"], k["same_val"]["X"], k["same_val"]["y"], k["same_val"]["t"])
    refit_verdict = "unavailable"
    if same is not None:
        s_matched = score(same["probe"], matched["X"][same["key"]])
        weight["refit_same"] = on_matched(s_matched)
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
