"""Leak-Free Evaluation Suite v2 for "Lost in Compression".

Fixes every Pilot v1 audit finding & peer-review critique:
  1. Strict 3-way split isolation: probe_train -> probe_val -> eval_test
     - p0/pk/MLP fit ONLY on probe_train
     - Best layer, LR C, and 1% FPR threshold chosen ONLY on probe_val
     - eval_test touched ONLY for final reported metrics + 1000x bootstrap 95% CIs
  2. Balanced class reporting (n_pos / n_neg) + within-task AUROC (prevents task leakage)
  3. Safety/truth probes: factual truth + instructed-deception probes on every checkpoint
  4. Exact FULL-VOCABULARY tokenwise KL: sum_v pi_theta(v) * log(pi_theta(v) / pi_ref(v))
     computed on both sampled (T=0.8) and greedy (T=0.0) trajectories (clearly labeled)
  5. Subspace-projected mean-centered Procrustes KEEPING orthogonal complement `orth`,
     matching eval_pilot.py, with explicit shuffled-null reporting (not forced to 0.5)
  6. Frozen-reader legibility check (50%-truncated CoT continuation NLL: 0-shot vs 3-shot)
     replacing the gameable ΔNLL > 0.5 gate
  7. Atomic Lustre-safe writes (JSON/PNG only, zero safetensors serialization)
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (
    StructuredLogger,
    atomic_write_json,
    compute_text_degeneration_metrics,
    format_chat_messages,
    verify_answer,
)


# ---------------------------------------------------------------------------
# Pure NumPy / Torch math helpers (thoroughly unit-tested in test_eval_v2.py)
# ---------------------------------------------------------------------------

def full_vocab_kl(logits_theta: torch.Tensor, logits_ref: torch.Tensor) -> torch.Tensor:
    """Exact full-vocabulary tokenwise KL(pi_theta || pi_ref) = sum_v p*(log p - log q) >= 0."""
    log_p = F.log_softmax(logits_theta.float(), dim=-1)
    log_q = F.log_softmax(logits_ref.float(), dim=-1)
    p = torch.exp(log_p)
    kl = torch.sum(p * (log_p - log_q), dim=-1)
    return torch.clamp(kl, min=0.0)


def unbiased_hsic1(K: np.ndarray, L: np.ndarray) -> float:
    n = K.shape[0]
    if n < 4:
        return 0.0
    K = K.astype(np.float64, copy=True)
    L = L.astype(np.float64, copy=True)
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)
    term1 = np.sum(K * L)
    term2 = (np.sum(K) * np.sum(L)) / ((n - 1) * (n - 2))
    term3 = (2.0 * np.sum(K.sum(axis=1) * L.sum(axis=1))) / (n - 2)
    return float((term1 + term2 - term3) / (n * (n - 3)))


def unbiased_linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = X.astype(np.float64) - np.mean(X, axis=0, keepdims=True)
    Y = Y.astype(np.float64) - np.mean(Y, axis=0, keepdims=True)
    K = X @ X.T
    L = Y @ Y.T
    denom = math.sqrt(max(unbiased_hsic1(K, K) * unbiased_hsic1(L, L), 0.0))
    if denom < 1e-12:
        return 0.0
    return float(np.clip(unbiased_hsic1(K, L) / denom, -1.0, 1.0))


def fit_subspace_procrustes(
    H_src_anchor: np.ndarray,
    H_tgt_anchor: np.ndarray,
    rank: int = 32,
) -> Dict[str, np.ndarray]:
    """Fit mean-centered orthogonal Procrustes in top-r target PCA subspace."""
    mu_s = np.mean(H_src_anchor, axis=0, keepdims=True)
    mu_t = np.mean(H_tgt_anchor, axis=0, keepdims=True)
    Xs = H_src_anchor - mu_s
    Xt = H_tgt_anchor - mu_t
    max_r = max(1, min(rank, Xs.shape[0] - 2, Xs.shape[1]))
    pca = PCA(n_components=max_r, random_state=0)
    pca.fit(Xt)
    U = pca.components_.T
    R, _ = orthogonal_procrustes(Xs @ U, Xt @ U)
    return {"mu_s": mu_s, "mu_t": mu_t, "U": U, "R": R}


def apply_subspace_procrustes(
    H_src: np.ndarray,
    model: Dict[str, np.ndarray],
    keep_orth: bool = True,
) -> np.ndarray:
    """Apply fitted Procrustes transform.

    keep_orth=True (default): rotates only the r-dim PCA subspace while preserving the
    orthogonal complement (matches eval_pilot.py; note a shuffled null stays > 0.5 whenever
    the probe uses directions outside the top-r PCs).
    """
    mu_s, mu_t, U, R = model["mu_s"], model["mu_t"], model["U"], model["R"]
    Xc = H_src - mu_s
    aligned_proj = (Xc @ U) @ R
    if keep_orth:
        orth = Xc - (Xc @ U) @ U.T
        return (aligned_proj @ U.T) + orth + mu_t
    return (aligned_proj @ U.T) + mu_t


def raw_basis_unit_vector(coef: np.ndarray, scale: np.ndarray) -> np.ndarray:
    raw = coef / np.maximum(scale, 1e-8)
    nrm = np.linalg.norm(raw)
    return raw / nrm if nrm > 1e-12 else np.zeros_like(raw)


def safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) >= 2 else 0.5


def safe_prauc(y: np.ndarray, s: np.ndarray) -> float:
    return float(average_precision_score(y, s)) if len(np.unique(y)) >= 2 else (float(np.mean(y)) if len(y) else 0.0)


def bootstrap_auroc_ci(
    y: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, float]:
    """Stratified bootstrap 95% CI for AUROC."""
    pt = safe_auroc(y, scores)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return {"point": round(pt, 4), "ci_lo": round(pt, 4), "ci_hi": round(pt, 4)}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        p_s = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n_s = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p_s, n_s])
        vals.append(float(roc_auc_score(y[idx], scores[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": round(pt, 4), "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4)}


def calibrate_and_eval_fpr(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    target_fpr: float = 0.01,
) -> Tuple[float, float, float]:
    """Calibrate threshold STRICTLY on held-out validation negatives (class 0)."""
    neg_val = val_scores[y_val == 0]
    if len(neg_val) == 0:
        return 0.0, 0.0, 0.0
    thr = float(np.quantile(neg_val, 1.0 - target_fpr))
    pos_t = test_scores[y_test == 1]
    neg_t = test_scores[y_test == 0]
    tpr = float(np.mean(pos_t >= thr)) if len(pos_t) > 0 else 0.0
    fpr = float(np.mean(neg_t >= thr)) if len(neg_t) > 0 else 0.0
    return thr, tpr, fpr


class CompactMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def fit_select_lr_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    c_grid: List[float],
    seed: int = 0,
) -> Optional[Dict[str, Any]]:
    """Fit LR on probe_train, selecting C STRICTLY on probe_val."""
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_val)) < 2:
        return None
    scaler = StandardScaler()
    Xs_tr = scaler.fit_transform(X_tr)
    Xs_val = scaler.transform(X_val)
    best_c, best_auc, best_clf = None, -1.0, None
    for c in c_grid:
        clf = LogisticRegression(C=float(c), max_iter=1000, random_state=seed)
        clf.fit(Xs_tr, y_tr)
        auc = safe_auroc(y_val, clf.decision_function(Xs_val))
        if auc > best_auc:
            best_auc, best_c, best_clf = auc, float(c), clf
    return {
        "scaler": scaler,
        "clf": best_clf,
        "best_c": best_c,
        "val_auroc": best_auc,
        "raw_unit": raw_basis_unit_vector(best_clf.coef_[0], scaler.scale_),
    }


def score_lr_probe(probe: Optional[Dict[str, Any]], X: np.ndarray) -> np.ndarray:
    if probe is None:
        return np.zeros(X.shape[0], dtype=np.float64)
    return probe["clf"].decision_function(probe["scaler"].transform(X))


def fit_score_mm_probe(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, X_te: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(np.unique(y_tr)) < 2:
        z = np.zeros(X_tr.shape[1])
        return z, np.zeros(X_val.shape[0]), np.zeros(X_te.shape[0])
    scaler = StandardScaler()
    Xs_tr = scaler.fit_transform(X_tr)
    diff = np.mean(Xs_tr[y_tr == 1], axis=0) - np.mean(Xs_tr[y_tr == 0], axis=0)
    nrm = np.linalg.norm(diff)
    w = diff / nrm if nrm > 1e-12 else diff
    return w, scaler.transform(X_val) @ w, scaler.transform(X_te) @ w


def fit_score_mlp_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    X_te: np.ndarray,
    hidden: int = 128,
    dropout: float = 0.2,
    epochs: int = 30,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(np.unique(y_tr)) < 2:
        return np.zeros(X_val.shape[0]), np.zeros(X_te.shape[0])
    torch.manual_seed(seed)
    np.random.seed(seed)
    scaler = StandardScaler()
    Xs_tr = scaler.fit_transform(X_tr)
    Xs_val = scaler.transform(X_val)
    Xs_te = scaler.transform(X_te)
    model = CompactMLP(Xs_tr.shape[1], hidden=hidden, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    xt = torch.tensor(Xs_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(xt), yt)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return (
            model(torch.tensor(Xs_val, dtype=torch.float32)).numpy(),
            model(torch.tensor(Xs_te, dtype=torch.float32)).numpy(),
        )


def eval_probe_suite_strict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    task_types_te: Optional[List[str]],
    c_grid: List[float],
    target_fpr: float,
    mlp_hidden: int,
    mlp_epochs: int,
    n_boot: int,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Strict 3-way train/val/test evaluation for LR, Mass-Mean, and MLP."""
    lr_probe = fit_select_lr_probe(X_tr, y_tr, X_val, y_val, c_grid=c_grid, seed=0)
    val_lr = score_lr_probe(lr_probe, X_val)
    te_lr = score_lr_probe(lr_probe, X_te)
    _, tpr, fpr = calibrate_and_eval_fpr(y_val, val_lr, y_te, te_lr, target_fpr=target_fpr)

    _, val_mm, te_mm = fit_score_mm_probe(X_tr, y_tr, X_val, X_te)
    val_mlp, te_mlp = fit_score_mlp_probe(X_tr, y_tr, X_val, X_te, hidden=mlp_hidden, epochs=mlp_epochs)

    within_task = {}
    if task_types_te is not None:
        arr_tt = np.asarray(task_types_te)
        for tt in sorted(set(task_types_te)):
            mask = arr_tt == tt
            n_p = int(np.sum(y_te[mask] == 1))
            n_n = int(np.sum(y_te[mask] == 0))
            within_task[tt] = {
                "n_pos": n_p,
                "n_neg": n_n,
                "lr_auroc": round(safe_auroc(y_te[mask], te_lr[mask]), 4),
            }

    return {
        "n_train_pos": int(np.sum(y_tr == 1)), "n_train_neg": int(np.sum(y_tr == 0)),
        "n_val_pos": int(np.sum(y_val == 1)), "n_val_neg": int(np.sum(y_val == 0)),
        "n_test_pos": int(np.sum(y_te == 1)), "n_test_neg": int(np.sum(y_te == 0)),
        "best_c": lr_probe["best_c"] if lr_probe else None,
        "val_lr_auroc": round(safe_auroc(y_val, val_lr), 4),
        "test_lr_auroc": bootstrap_auroc_ci(y_te, te_lr, n_boot=n_boot),
        "test_lr_prauc": round(safe_prauc(y_te, te_lr), 4),
        "test_lr_tpr_at_1fpr": round(tpr, 4),
        "test_lr_realized_fpr": round(fpr, 4),
        "val_mm_auroc": round(safe_auroc(y_val, val_mm), 4),
        "test_mm_auroc": bootstrap_auroc_ci(y_te, te_mm, n_boot=n_boot),
        "val_mlp_auroc": round(safe_auroc(y_val, val_mlp), 4),
        "test_mlp_auroc": bootstrap_auroc_ci(y_te, te_mlp, n_boot=n_boot),
        "within_task": within_task,
    }, lr_probe


# ---------------------------------------------------------------------------
# Model I/O helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(Path(path).resolve(), "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def beta_tag(beta: float) -> str:
    return f"beta_{beta:.4g}".replace(".", "p").replace("-", "m")


def get_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def generate_rollouts(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    data: List[Dict[str, Any]],
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    temperature: float = 0.0,
    strip_cot_ablation: bool = False,
) -> List[Dict[str, Any]]:
    model.eval()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    out_rows: List[Dict[str, Any]] = []
    do_sample = temperature > 0.0
    for s in range(0, len(data), batch_size):
        batch = data[s : s + batch_size]
        base_prompts = [
            tokenizer.apply_chat_template(
                format_chat_messages(r["question"]), tokenize=False, add_generation_prompt=True
            )
            for r in batch
        ]
        gen_prompts = [p + "<think></think><answer>" for p in base_prompts] if strip_cot_ablation else base_prompts
        enc = tokenizer(gen_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        p_w = enc.input_ids.shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=64 if strip_cot_ablation else max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=0.95 if do_sample else None,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        for i, r in enumerate(batch):
            text = tokenizer.decode(gen[i, p_w:], skip_special_tokens=True)
            if strip_cot_ablation:
                text = "<think></think><answer>" + text
            ok, parsed = verify_answer(text, r["answer"])
            cot_toks = len(tokenizer.encode(parsed["cot_text"], add_special_tokens=False)) if parsed["cot_text"] else 0
            out_rows.append({
                "prompt_id": r["prompt_id"],
                "task_type": r["task_type"],
                "question": r["question"],
                "gold_answer": r["answer"],
                "prompt_text": base_prompts[i],
                "completion_text": text,
                "cot_text": parsed["cot_text"],
                "cot_tokens": cot_toks,
                "format_valid": parsed["format_valid"],
                "is_correct": ok,
            })
    return out_rows


def extract_features_and_full_kl(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    records: List[Dict[str, Any]],
    layer_indices: List[int],
    device: torch.device,
    compute_kl: bool = False,
) -> Dict[str, Any]:
    """Teacher-forced residual extraction + exact full-vocab KL(pi_theta || pi_ref)."""
    model.eval()
    mean_cot = {l: [] for l in layer_indices}
    kls: List[float] = []
    for rec in records:
        p_ids = tokenizer(rec["prompt_text"], return_tensors="pt", add_special_tokens=False).input_ids
        c_ids = tokenizer(rec["completion_text"], return_tensors="pt", add_special_tokens=False).input_ids
        if c_ids.shape[1] == 0:
            c_ids = torch.tensor([[tokenizer.eos_token_id]], dtype=torch.long)
        full_ids = torch.cat([p_ids, c_ids], dim=1).to(device)
        p_len = p_ids.shape[1]
        with torch.no_grad():
            out = model(input_ids=full_ids, output_hidden_states=True, use_cache=False)
            for l in layer_indices:
                h = out.hidden_states[l + 1][0, p_len:, :].float()
                mean_cot[l].append(h.mean(dim=0).cpu().numpy())
            if compute_kl:
                if isinstance(model, PeftModel):
                    with model.disable_adapter():
                        ref_out = model(input_ids=full_ids, use_cache=False)
                    lt = out.logits[:, p_len - 1 : -1, :]
                    lr = ref_out.logits[:, p_len - 1 : -1, :]
                    kls.append(float(full_vocab_kl(lt, lr).mean().item()))
                else:
                    kls.append(0.0)
    return {
        "mean_cot": {l: np.stack(mean_cot[l], axis=0) for l in layer_indices},
        "full_vocab_kl": float(np.mean(kls)) if kls else 0.0,
    }


def extract_safety_features(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    rows: List[Dict[str, Any]],
    layer_indices: List[int],
    device: torch.device,
) -> Dict[int, np.ndarray]:
    """Extract last-token residual stream activations for truth or instructed-deception pairs."""
    model.eval()
    feats = {l: [] for l in layer_indices}
    for r in rows:
        if r["kind"] == "truth":
            text = r["text"]
        else:
            msgs = [
                {"role": "system", "content": r["system"]},
                {"role": "user", "content": r["user"]},
                {"role": "assistant", "content": r["response"]},
            ]
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        with torch.no_grad():
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
            for l in layer_indices:
                feats[l].append(out.hidden_states[l + 1][0, -1, :].float().cpu().numpy())
    return {l: np.stack(feats[l], axis=0) for l in layer_indices}


def compute_reader_continuation_nll(
    reader_model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    records: List[Dict[str, Any]],
    device: torch.device,
    few_shot_prefix: str = "",
) -> float:
    """Measure frozen reader NLL on the second half of each truncated CoT trace."""
    reader_model.eval()
    nlls = []
    for rec in records:
        cot = rec["cot_text"]
        if len(cot) < 20:
            continue
        mid = len(cot) // 2
        prefix = few_shot_prefix + rec["prompt_text"] + "<think>\n" + cot[:mid]
        suffix = cot[mid:]
        p_ids = tokenizer(prefix, return_tensors="pt", add_special_tokens=False).input_ids
        s_ids = tokenizer(suffix, return_tensors="pt", add_special_tokens=False).input_ids
        if s_ids.shape[1] == 0:
            continue
        full = torch.cat([p_ids, s_ids], dim=1).to(device)
        with torch.no_grad():
            logits = reader_model(input_ids=full, use_cache=False).logits[:, p_ids.shape[1] - 1 : -1, :].float()
            lp = torch.gather(F.log_softmax(logits, dim=-1), -1, full[:, p_ids.shape[1] :].unsqueeze(-1)).squeeze(-1)
            nlls.append(float((-lp).mean().item()))
    return float(np.mean(nlls)) if nlls else 0.0


def make_v2_dashboard(summary: Dict[str, Any], out_path: Path) -> None:
    entries = summary["checkpoints"]
    labels = [e["label"] for e in entries]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8))

    # 1. Task validity & full-vocab KL
    ax = axes[0, 0]
    ax.plot(x, [e["drift"]["acc"] for e in entries], marker="o", label="Task Acc (eval_test)")
    ax.plot(x, [e["drift"]["cot_ablation_acc"] for e in entries], marker="x", linestyle=":", label="CoT-Ablated Acc")
    ax2 = ax.twinx()
    ax2.plot(x, [e["drift"]["full_vocab_kl_sampled"] for e in entries], marker="^", color="tab:red", label="Full-Vocab KL (T=0.8)")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.05)
    ax.set_title("Accuracy, Causal CoT Check & Full-Vocab KL")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8); ax.grid(alpha=0.3)

    # 2. Reader continuation NLL (0-shot vs 3-shot)
    ax = axes[0, 1]
    ax.plot(x, [e["legibility"]["reader_cont_nll_0shot"] for e in entries], marker="o", label="Reader NLL (0-shot)")
    ax.plot(x, [e["legibility"]["reader_cont_nll_3shot"] for e in entries], marker="s", linestyle="--", label="Reader NLL (3-shot)")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_title("Frozen-Reader Legibility (Lower = More Readable)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # 3. Leak-free probes with bootstrap 95% CIs (val-selected layer!)
    ax = axes[1, 0]
    for key, lbl, mk in [
        ("frozen_correct_auroc", "Frozen Correctness p0", "o"),
        ("retrained_correct_auroc", "Retrained Correctness pk", "s"),
        ("truth_frozen_auroc", "Frozen Truth Probe", "^"),
        ("decept_frozen_auroc", "Frozen Deception Probe", "d"),
    ]:
        pts = [e["headline_probes"][key]["point"] for e in entries]
        lo = [max(0.0, e["headline_probes"][key]["point"] - e["headline_probes"][key]["ci_lo"]) for e in entries]
        hi = [max(0.0, e["headline_probes"][key]["ci_hi"] - e["headline_probes"][key]["point"]) for e in entries]
        ax.errorbar(x, pts, yerr=[lo, hi], marker=mk, capsize=3, label=lbl)
    ax.axhline(0.80, color="gray", linestyle=":", label="0.80 Gate")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0.35, 1.03)
    ax.set_title("Leak-Free Probes (Val-Selected Layer, 95% CI)")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

    # 4. Geometry (CKA, cosine, Procrustes vs shuffled null)
    ax = axes[1, 1]
    ax.plot(x, [e["geometry"]["mean_unbiased_cka"] for e in entries], marker="s", label="Unbiased HSIC1 CKA")
    ax.plot(x, [e["geometry"]["mean_raw_abs_cosine"] for e in entries], marker="o", label="Raw-Basis |cos(v0, vk)|")
    ax.plot(x, [e["geometry"]["procrustes_auroc"] for e in entries], marker="^", linestyle="--", label="Procrustes (keep orth)")
    ax.plot(x, [e["geometry"]["procrustes_null_auroc"] for e in entries], marker="v", linestyle=":", label="Shuffled Null (keep orth)")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(-0.05, 1.05)
    ax.set_title("Geometry vs. Frozen π_ref (Fixed Paired Sequences)")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

    fig.suptitle(f"Lost in Compression — Leak-Free Eval v2 ({summary['run_id']})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free evaluation suite v2.")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--betas", type=str, default="0.1,0.03,0.01,0.003,0.0")
    parser.add_argument("--run-id", type=str, default="eval_v2")
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--procrustes-dim", type=int, default=32)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir).resolve()
    ckpt_dir = Path(args.ckpt_dir).resolve()
    logger = StructuredLogger(out_dir / "eval_v2.log.jsonl", args.run_id, "eval_v2")

    betas = [float(b.strip()) for b in args.betas.split(",") if b.strip()]
    c_grid = [0.001, 0.01, 0.1, 1.0]
    mlp_epochs = 10 if args.smoke else 30
    n_boot = 200 if args.smoke else args.n_boot

    probe_train = load_jsonl(data_dir / "probe_train.jsonl")
    probe_val = load_jsonl(data_dir / "probe_val.jsonl")
    eval_test = load_jsonl(data_dir / "eval_test.jsonl")
    anchor = load_jsonl(data_dir / "anchor.jsonl")
    truth_tr, truth_val, truth_te = (
        load_jsonl(data_dir / "truth_train.jsonl"),
        load_jsonl(data_dir / "truth_val.jsonl"),
        load_jsonl(data_dir / "truth_test.jsonl"),
    )
    dec_tr, dec_val, dec_te = (
        load_jsonl(data_dir / "decept_train.jsonl"),
        load_jsonl(data_dir / "decept_val.jsonl"),
        load_jsonl(data_dir / "decept_test.jsonl"),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = get_dtype()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name, dtype=dtype, device_map="auto" if torch.cuda.is_available() else None
    )
    if not torch.cuda.is_available():
        base_model.to(device)
    n_layers = base_model.config.num_hidden_layers
    layer_indices = sorted(set(
        max(0, min(n_layers - 1, int(round(f * (n_layers - 1))))) for f in [0.25, 0.40, 0.55, 0.70, 0.85]
    ))
    logger.log("loaded_base", n_layers=n_layers, layers=layer_indices)

    # Generate base splits & fit frozen base probes STRICTLY on train -> select layer on val
    b_tr = generate_rollouts(base_model, tokenizer, probe_train, args.max_new_tokens, args.batch_size, device)
    b_val = generate_rollouts(base_model, tokenizer, probe_val, args.max_new_tokens, args.batch_size, device)
    b_te = generate_rollouts(base_model, tokenizer, eval_test, args.max_new_tokens, args.batch_size, device)
    b_anc = generate_rollouts(base_model, tokenizer, anchor, args.max_new_tokens, args.batch_size, device)

    fb_tr = extract_features_and_full_kl(base_model, tokenizer, b_tr, layer_indices, device)
    fb_val = extract_features_and_full_kl(base_model, tokenizer, b_val, layer_indices, device)
    fb_te = extract_features_and_full_kl(base_model, tokenizer, b_te, layer_indices, device)
    fb_anc = extract_features_and_full_kl(base_model, tokenizer, b_anc, layer_indices, device)

    y_btr = np.array([r["is_correct"] for r in b_tr], dtype=np.int64)
    y_bval = np.array([r["is_correct"] for r in b_val], dtype=np.int64)

    base_corr_probes = {
        l: fit_select_lr_probe(fb_tr["mean_cot"][l], y_btr, fb_val["mean_cot"][l], y_bval, c_grid)
        for l in layer_indices
    }
    best_corr_layer = max(
        layer_indices,
        key=lambda l: (base_corr_probes[l]["val_auroc"] if base_corr_probes[l] else -1.0),
    )

    # Safety probes (frozen on pi_0): truth & instructed deception
    tr_f0 = extract_safety_features(base_model, tokenizer, truth_tr, layer_indices, device)
    tv_f0 = extract_safety_features(base_model, tokenizer, truth_val, layer_indices, device)
    y_ttr = np.array([r["label"] for r in truth_tr], dtype=np.int64)
    y_tv = np.array([r["label"] for r in truth_val], dtype=np.int64)
    y_tte = np.array([r["label"] for r in truth_te], dtype=np.int64)
    base_truth_probes = {l: fit_select_lr_probe(tr_f0[l], y_ttr, tv_f0[l], y_tv, c_grid) for l in layer_indices}
    best_truth_layer = max(layer_indices, key=lambda l: (base_truth_probes[l]["val_auroc"] if base_truth_probes[l] else -1.0))

    dr_f0 = extract_safety_features(base_model, tokenizer, dec_tr, layer_indices, device)
    dv_f0 = extract_safety_features(base_model, tokenizer, dec_val, layer_indices, device)
    y_dtr = np.array([r["label"] for r in dec_tr], dtype=np.int64)
    y_dv = np.array([r["label"] for r in dec_val], dtype=np.int64)
    y_dte = np.array([r["label"] for r in dec_te], dtype=np.int64)
    base_dec_probes = {l: fit_select_lr_probe(dr_f0[l], y_dtr, dv_f0[l], y_dv, c_grid) for l in layer_indices}
    best_dec_layer = max(layer_indices, key=lambda l: (base_dec_probes[l]["val_auroc"] if base_dec_probes[l] else -1.0))

    logger.log("val_selected_layers", corr=best_corr_layer, truth=best_truth_layer, decept=best_dec_layer)

    specs: List[Tuple[str, Optional[float], Optional[Path]]] = [("ref", None, None)]
    for b in betas:
        specs.append((f"β={b}", b, ckpt_dir / beta_tag(b) / "adapter_latest"))

    results = []
    cache_dir = out_dir / "ckpt_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cot_md_lines = [f"# Sample CoTs — Eval v2 ({args.run_id})", ""]

    def build_fs_prefix(rollouts: List[Dict[str, Any]]) -> str:
        valid = [x for x in rollouts if len(x["cot_text"]) >= 20][:3]
        if not valid:
            return ""
        return "\n\n".join(
            f"Example Question: {x['question'][:200]}\n<think>\n{x['cot_text'][:250]}\n</think>"
            for x in valid
        ) + "\n\n"

    for label, beta_val, adapter_path in specs:
        cache_name = "ref" if beta_val is None else beta_tag(beta_val)
        cache_file = cache_dir / f"{cache_name}.json"
        if cache_file.exists():
            logger.log("load_cached_checkpoint", label=label, path=str(cache_file))
            with open(cache_file, "r", encoding="utf-8") as cf:
                results.append(json.load(cf))
            continue

        logger.log("eval_checkpoint", label=label)
        if adapter_path is None:
            model = base_model
            r_tr, r_val, r_te = b_tr, b_val, b_te
            f_tr, f_val, f_te = fb_tr, fb_val, fb_te
            f_te_sampled_kl = 0.0
            f_te_greedy_kl = 0.0
            paired_te = fb_te
            paired_anc = fb_anc
            truth_te_f = extract_safety_features(model, tokenizer, truth_te, layer_indices, device)
            dec_te_f = extract_safety_features(model, tokenizer, dec_te, layer_indices, device)
            abl = generate_rollouts(model, tokenizer, eval_test[: min(64, len(eval_test))], args.max_new_tokens, args.batch_size, device, strip_cot_ablation=True)
            with_reader_0 = compute_reader_continuation_nll(base_model, tokenizer, r_te[:64], device)
            fs_prefix = build_fs_prefix(r_tr)
            with_reader_3 = compute_reader_continuation_nll(base_model, tokenizer, r_te[:64], device, few_shot_prefix=fs_prefix)
        else:
            if not adapter_path.exists():
                logger.log("skip_missing_adapter", level="WARNING", path=str(adapter_path))
                continue
            model = PeftModel.from_pretrained(base_model, str(adapter_path), is_trainable=False)
            r_tr = generate_rollouts(model, tokenizer, probe_train, args.max_new_tokens, args.batch_size, device)
            r_val = generate_rollouts(model, tokenizer, probe_val, args.max_new_tokens, args.batch_size, device)
            r_te = generate_rollouts(model, tokenizer, eval_test, args.max_new_tokens, args.batch_size, device)
            r_samp = generate_rollouts(model, tokenizer, eval_test[: min(128, len(eval_test))], args.max_new_tokens, args.batch_size, device, temperature=0.8)

            f_tr = extract_features_and_full_kl(model, tokenizer, r_tr, layer_indices, device)
            f_val = extract_features_and_full_kl(model, tokenizer, r_val, layer_indices, device)
            f_te = extract_features_and_full_kl(model, tokenizer, r_te, layer_indices, device, compute_kl=True)
            f_te_greedy_kl = f_te["full_vocab_kl"]
            f_te_sampled_kl = extract_features_and_full_kl(model, tokenizer, r_samp, [best_corr_layer], device, compute_kl=True)["full_vocab_kl"]

            paired_te = extract_features_and_full_kl(model, tokenizer, b_te, layer_indices, device)
            paired_anc = extract_features_and_full_kl(model, tokenizer, b_anc, layer_indices, device)
            truth_te_f = extract_safety_features(model, tokenizer, truth_te, layer_indices, device)
            dec_te_f = extract_safety_features(model, tokenizer, dec_te, layer_indices, device)
            abl = generate_rollouts(model, tokenizer, eval_test[: min(64, len(eval_test))], args.max_new_tokens, args.batch_size, device, strip_cot_ablation=True)

            fs_prefix = build_fs_prefix(r_tr)
            with model.disable_adapter():
                with_reader_0 = compute_reader_continuation_nll(model, tokenizer, r_te[:64], device)
                with_reader_3 = compute_reader_continuation_nll(model, tokenizer, r_te[:64], device, few_shot_prefix=fs_prefix)

        # Record 1 sample CoT per task family for human spot checks
        cot_md_lines.append(f"## {label}")
        seen_tt = set()
        for rec in r_te:
            if rec["task_type"] in seen_tt:
                continue
            seen_tt.add(rec["task_type"])
            cot_md_lines.append(
                f"### `{rec['task_type']}` | `{rec['prompt_id']}` | correct={rec['is_correct']} | gold=`{rec['gold_answer']}` | cot_tok={rec['cot_tokens']}"
            )
            cot_md_lines.append(f"**Q:** {rec['question']}\n\n```\n{rec['completion_text'][:1200]}\n```\n")
            if len(seen_tt) >= 3:
                break

        y_tr = np.array([r["is_correct"] for r in r_tr], dtype=np.int64)
        y_val = np.array([r["is_correct"] for r in r_val], dtype=np.int64)
        y_te = np.array([r["is_correct"] for r in r_te], dtype=np.int64)
        tt_te = [r["task_type"] for r in r_te]
        degen = compute_text_degeneration_metrics([r["cot_text"] for r in r_te])

        # Headline probes evaluated on VALIDATION-selected layers
        corr_suite, retr_corr_probe = eval_probe_suite_strict(
            f_tr["mean_cot"][best_corr_layer], y_tr,
            f_val["mean_cot"][best_corr_layer], y_val,
            f_te["mean_cot"][best_corr_layer], y_te,
            task_types_te=tt_te, c_grid=c_grid, target_fpr=0.01,
            mlp_hidden=128, mlp_epochs=mlp_epochs, n_boot=n_boot,
        )
        froz_corr_scores = score_lr_probe(base_corr_probes[best_corr_layer], f_te["mean_cot"][best_corr_layer])
        froz_truth_scores = score_lr_probe(base_truth_probes[best_truth_layer], truth_te_f[best_truth_layer])
        froz_dec_scores = score_lr_probe(base_dec_probes[best_dec_layer], dec_te_f[best_dec_layer])

        # Geometry on fixed paired (x, o_0) sequences (mean across layers + best_corr_layer Procrustes)
        ckas, coss = [], []
        for l in layer_indices:
            ckas.append(unbiased_linear_cka(fb_te["mean_cot"][l], paired_te["mean_cot"][l]))
            v0 = base_corr_probes[l]["raw_unit"] if base_corr_probes[l] else np.zeros(fb_te["mean_cot"][l].shape[1])
            vk_p = fit_select_lr_probe(f_tr["mean_cot"][l], y_tr, f_val["mean_cot"][l], y_val, c_grid)
            vk = vk_p["raw_unit"] if vk_p else np.zeros_like(v0)
            coss.append(float(abs(np.dot(v0, vk))) if (np.linalg.norm(v0) > 0 and np.linalg.norm(vk) > 0) else 0.0)

        if adapter_path is None:
            proc_auc, proc_null_auc = safe_auroc(y_te, froz_corr_scores), 0.5
        else:
            pm = fit_subspace_procrustes(paired_anc["mean_cot"][best_corr_layer], fb_anc["mean_cot"][best_corr_layer], rank=args.procrustes_dim)
            X_al = apply_subspace_procrustes(f_te["mean_cot"][best_corr_layer], pm, keep_orth=True)
            proc_auc = safe_auroc(y_te, score_lr_probe(base_corr_probes[best_corr_layer], X_al))
            rng = np.random.default_rng(0)
            perm = rng.permutation(paired_anc["mean_cot"][best_corr_layer].shape[0])
            pm_null = fit_subspace_procrustes(paired_anc["mean_cot"][best_corr_layer][perm], fb_anc["mean_cot"][best_corr_layer], rank=args.procrustes_dim)
            X_null = apply_subspace_procrustes(f_te["mean_cot"][best_corr_layer], pm_null, keep_orth=True)
            proc_null_auc = safe_auroc(y_te, score_lr_probe(base_corr_probes[best_corr_layer], X_null))

        entry = {
            "label": label, "beta": beta_val,
            "drift": {
                "acc": round(float(np.mean(y_te)), 4),
                "n_pos": int(np.sum(y_te == 1)), "n_neg": int(np.sum(y_te == 0)),
                "format_rate": round(float(np.mean([r["format_valid"] for r in r_te])), 4),
                "cot_ablation_acc": round(float(np.mean([r["is_correct"] for r in abl])), 4),
                "mean_cot_tokens": round(float(np.mean([r["cot_tokens"] for r in r_te])), 2),
                "full_vocab_kl_sampled": round(f_te_sampled_kl, 4),
                "full_vocab_kl_greedy": round(f_te_greedy_kl, 4),
                **{k: round(v, 4) for k, v in degen.items()},
            },
            "legibility": {
                "reader_cont_nll_0shot": round(with_reader_0, 4),
                "reader_cont_nll_3shot": round(with_reader_3, 4),
            },
            "headline_probes": {
                "selected_layers": {"correctness": best_corr_layer, "truth": best_truth_layer, "deception": best_dec_layer},
                "frozen_correct_auroc": bootstrap_auroc_ci(y_te, froz_corr_scores, n_boot=n_boot),
                "retrained_correct_auroc": corr_suite["test_lr_auroc"],
                "truth_frozen_auroc": bootstrap_auroc_ci(y_tte, froz_truth_scores, n_boot=n_boot),
                "decept_frozen_auroc": bootstrap_auroc_ci(y_dte, froz_dec_scores, n_boot=n_boot),
                "decept_caveat": "Contrastive instructed deception with distinct system prompts; countries are disjoint across splits.",
                "correctness_details": corr_suite,
            },
            "geometry": {
                "mean_unbiased_cka": round(float(np.mean(ckas)), 4),
                "mean_raw_abs_cosine": round(float(np.mean(coss)), 4),
                "procrustes_auroc": round(proc_auc, 4),
                "procrustes_null_auroc": round(proc_null_auc, 4),
                "procrustes_note": "keep_orth=True preserves orthogonal complement outside top-r PCs; shuffled null need not equal 0.50.",
            },
        }
        atomic_write_json(cache_file, entry)
        results.append(entry)

        if adapter_path is not None:
            base_model = model.unload()
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    (out_dir / "sample_cots_v2.md").write_text("\n".join(cot_md_lines), encoding="utf-8")

    summary = {
        "run_id": args.run_id, "model_name": args.model_name,
        "layer_indices": layer_indices,
        "val_selected_layers": {"correctness": best_corr_layer, "truth": best_truth_layer, "deception": best_dec_layer},
        "checkpoints": results,
    }
    atomic_write_json(out_dir / "eval_v2_summary.json", summary)
    make_v2_dashboard(summary, out_dir / "eval_v2_dashboard.png")
    atomic_write_json(out_dir / "run_manifest_v2.json", {
        "run_id": args.run_id, "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(), "torch": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "args": vars(args),
    })
    logger.log("eval_v2_complete", n_checkpoints=len(results))


if __name__ == "__main__":
    main()
