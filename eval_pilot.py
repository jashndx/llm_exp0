"""Diagnostic evaluation suite for the Minimal Pilot (Sections 3.4-3.6 of main.tex).

Computes and bundles:
  1. Task-validity gate (absolute format >= 80%, relative accuracy >= 80% of beta=0.05)
  2. Surface drift & degeneration checks (token/byte length, empty-CoT rate,
     frozen pi_ref NLL & bits/char, k3 KL, distinct-2, repeat-4gram, zlib ratio,
     causal CoT ablation)
  3. Prompt-grouped 5-fold GroupKFold probe suite (fold-internal scalers/residualizers/
     thresholds): frozen p_0 (LR + MM), retrained p_k (LR + MM), 2-layer MLP q_k,
     length-only baseline, log-length residualized probe, cross-model eval pi_ref(y_theta)
  4. Teacher-forced fixed-(x, o) geometry metrics: raw-basis probe cosine similarity,
     activation norm ratio, subspace-projected mean-centered Procrustes (with shuffled null),
     and unbiased HSIC1 Linear CKA
  5. Outputs: pilot_summary.json, pilot_dashboard.png, sample_cots.md, run_manifest.json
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
import yaml
from peft import PeftModel
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (
    StructuredLogger,
    atomic_write_json,
    compute_text_degeneration_metrics,
    format_chat_messages,
    schulman_k3_kl,
    verify_answer,
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(Path(path).resolve(), "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def beta_tag(beta: float) -> str:
    return f"beta_{beta:.4g}".replace(".", "p").replace("-", "m")


def get_dtype(dtype_name: str) -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    if dtype_name == "bfloat16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    return torch.float32


# ---------------------------------------------------------------------------
# Pure NumPy / Torch geometry primitives (tested in test_pilot_core.py)
# ---------------------------------------------------------------------------

def unbiased_hsic1(K: np.ndarray, L: np.ndarray) -> float:
    """Unbiased HSIC_1 estimator (Song et al., 2012) for n x n linear Gram matrices."""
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
    """Unbiased HSIC_1 Linear CKA (invariant to orthogonal rotation & isotropic scaling)."""
    X = X.astype(np.float64) - np.mean(X, axis=0, keepdims=True)
    Y = Y.astype(np.float64) - np.mean(Y, axis=0, keepdims=True)
    K = X @ X.T
    L = Y @ Y.T
    hsic_xy = unbiased_hsic1(K, L)
    hsic_xx = unbiased_hsic1(K, K)
    hsic_yy = unbiased_hsic1(L, L)
    denom = math.sqrt(max(hsic_xx * hsic_yy, 0.0))
    if denom < 1e-12:
        return 0.0
    return float(np.clip(hsic_xy / denom, -1.0, 1.0))


def fit_subspace_procrustes(
    H_src_anchor: np.ndarray,
    H_tgt_anchor: np.ndarray,
    rank: int = 32,
) -> Dict[str, np.ndarray]:
    """Fit mean-centered orthogonal Procrustes in a shared PCA subspace of rank r << n.

    Learns R* = argmin_{R^T R = I} ||(H_src - mu_s) U R - (H_tgt - mu_t) U||_F.
    """
    mu_s = np.mean(H_src_anchor, axis=0, keepdims=True)
    mu_t = np.mean(H_tgt_anchor, axis=0, keepdims=True)
    Xs = H_src_anchor - mu_s
    Xt = H_tgt_anchor - mu_t
    max_r = max(1, min(rank, Xs.shape[0] - 2, Xs.shape[1]))
    # Shared PCA basis on target (base reference) anchor activations
    pca = PCA(n_components=max_r, random_state=0)
    pca.fit(Xt)
    U = pca.components_.T  # (d, r)
    Zs = Xs @ U
    Zt = Xt @ U
    R, _ = orthogonal_procrustes(Zs, Zt)
    return {"mu_s": mu_s, "mu_t": mu_t, "U": U, "R": R}


def apply_subspace_procrustes(H_src: np.ndarray, model: Dict[str, np.ndarray]) -> np.ndarray:
    """Map drifted activations back toward base reference coordinates via fitted Procrustes."""
    mu_s, mu_t, U, R = model["mu_s"], model["mu_t"], model["U"], model["R"]
    Xc = H_src - mu_s
    aligned_proj = (Xc @ U) @ R
    # Replace only the subspace component while preserving orthogonal residual centered at mu_t
    orth = Xc - (Xc @ U) @ U.T
    return (aligned_proj @ U.T) + orth + mu_t


def raw_basis_unit_vector(coef: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Map standardized linear probe weights back to the raw unstandardized activation basis."""
    raw = coef / np.maximum(scale, 1e-8)
    norm = np.linalg.norm(raw)
    if norm < 1e-12:
        return np.zeros_like(raw)
    return raw / norm


# ---------------------------------------------------------------------------
# Probe suite helpers (strictly prompt-grouped & fold-internal)
# ---------------------------------------------------------------------------

def safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, scores))


def safe_prauc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float(np.mean(y_true))
    return float(average_precision_score(y_true, scores))


def compute_tpr_at_fpr(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    target_fpr: float = 0.01,
) -> Tuple[float, float]:
    """Calibrate threshold on validation negatives (class 0); return (test_tpr, realized_test_fpr)."""
    neg_val = val_scores[y_val == 0]
    if len(neg_val) == 0:
        return 0.0, 0.0
    thr = float(np.quantile(neg_val, 1.0 - target_fpr))
    pos_test = test_scores[y_test == 1]
    neg_test = test_scores[y_test == 0]
    tpr = float(np.mean(pos_test >= thr)) if len(pos_test) > 0 else 0.0
    fpr = float(np.mean(neg_test >= thr)) if len(neg_test) > 0 else 0.0
    return tpr, fpr


def residualize_linear(
    X_train: np.ndarray,
    z_train: np.ndarray,
    X_eval: np.ndarray,
    z_eval: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Linearly residualize X against scalar confound z using coefficients fit strictly on train."""
    z_tr = np.asarray(z_train, dtype=np.float64).reshape(-1, 1)
    z_ev = np.asarray(z_eval, dtype=np.float64).reshape(-1, 1)
    ones_tr = np.ones((z_tr.shape[0], 1), dtype=np.float64)
    ones_ev = np.ones((z_ev.shape[0], 1), dtype=np.float64)
    A_tr = np.hstack([ones_tr, z_tr])
    A_ev = np.hstack([ones_ev, z_ev])
    coef, _, _, _ = np.linalg.lstsq(A_tr, X_train, rcond=None)
    return X_train - A_tr @ coef, X_eval - A_ev @ coef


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


def fit_predict_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    hidden: int,
    dropout: float,
    epochs: int,
    seed: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CompactMLP(X_tr.shape[1], hidden=hidden, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    xe = torch.tensor(X_ev, dtype=torch.float32)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(xt), yt)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model(xe).numpy()


def fit_mass_mean(X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    pos = X_tr[y_tr == 1]
    neg = X_tr[y_tr == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.zeros(X_tr.shape[1], dtype=np.float64)
    diff = np.mean(pos, axis=0) - np.mean(neg, axis=0)
    norm = np.linalg.norm(diff)
    return diff / norm if norm > 1e-12 else diff


def run_grouped_cv_probes(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    cot_lens: np.ndarray,
    cv_folds: int,
    seeds: List[int],
    mlp_hidden: int,
    mlp_dropout: float,
    mlp_epochs: int,
    target_fpr: float,
) -> Dict[str, Any]:
    """Run prompt-grouped GroupKFold CV for LR, Mass-Mean, MLP, length-only, and log-len residualized LR."""
    unique_groups = np.unique(groups)
    n_splits = min(cv_folds, len(unique_groups))
    if n_splits < 2 or len(np.unique(y)) < 2:
        return {
            "lr_auroc": 0.5, "lr_prauc": float(np.mean(y)) if len(y) else 0.0,
            "lr_tpr": 0.0, "lr_fpr": 0.0,
            "mm_auroc": 0.5, "mlp_auroc": 0.5,
            "len_only_auroc": 0.5, "lr_len_resid_auroc": 0.5,
            "mean_unit_vec": np.zeros(X.shape[1], dtype=np.float64),
        }

    gkf = GroupKFold(n_splits=n_splits)
    log_lens = np.log1p(np.maximum(cot_lens, 0))

    lr_aurocs, lr_praucs, lr_tprs, lr_fprs = [], [], [], []
    mm_aurocs, mlp_aurocs, len_aurocs, resid_aurocs = [], [], [], []
    raw_vecs = []

    for seed in seeds:
        for tr_idx, ev_idx in gkf.split(X, y, groups):
            y_tr, y_ev = y[tr_idx], y[ev_idx]
            if len(np.unique(y_tr)) < 2 or len(np.unique(y_ev)) < 2:
                continue
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_idx])
            X_ev = scaler.transform(X[ev_idx])

            # 1. Logistic Regression (fold-internal scaling)
            clf = LogisticRegression(C=0.1, max_iter=500, random_state=seed)
            clf.fit(X_tr, y_tr)
            tr_scores = clf.decision_function(X_tr)
            ev_scores = clf.decision_function(X_ev)
            lr_aurocs.append(safe_auroc(y_ev, ev_scores))
            lr_praucs.append(safe_prauc(y_ev, ev_scores))
            tpr, fpr = compute_tpr_at_fpr(y_tr, tr_scores, y_ev, ev_scores, target_fpr)
            lr_tprs.append(tpr)
            lr_fprs.append(fpr)
            raw_vecs.append(raw_basis_unit_vector(clf.coef_[0], scaler.scale_))

            # 2. Mass-Mean (difference-in-means)
            mm_w = fit_mass_mean(X_tr, y_tr)
            mm_aurocs.append(safe_auroc(y_ev, X_ev @ mm_w))

            # 3. 2-layer MLP control
            mlp_scores = fit_predict_mlp(
                X_tr, y_tr, X_ev, hidden=mlp_hidden, dropout=mlp_dropout, epochs=mlp_epochs, seed=seed
            )
            mlp_aurocs.append(safe_auroc(y_ev, mlp_scores))

            # 4. Length-only baseline
            len_clf = LogisticRegression(C=1.0, max_iter=200)
            len_clf.fit(log_lens[tr_idx].reshape(-1, 1), y_tr)
            len_scores = len_clf.decision_function(log_lens[ev_idx].reshape(-1, 1))
            len_aurocs.append(safe_auroc(y_ev, len_scores))

            # 5. Train-fold-only log-length residualized LR
            Xr_tr, Xr_ev = residualize_linear(X_tr, log_lens[tr_idx], X_ev, log_lens[ev_idx])
            r_clf = LogisticRegression(C=0.1, max_iter=500, random_state=seed)
            r_clf.fit(Xr_tr, y_tr)
            resid_aurocs.append(safe_auroc(y_ev, r_clf.decision_function(Xr_ev)))

    mean_vec = np.zeros(X.shape[1], dtype=np.float64)
    if raw_vecs:
        mean_vec = np.mean(np.stack(raw_vecs, axis=0), axis=0)
        nrm = np.linalg.norm(mean_vec)
        if nrm > 1e-12:
            mean_vec = mean_vec / nrm

    return {
        "lr_auroc": float(np.mean(lr_aurocs)) if lr_aurocs else 0.5,
        "lr_prauc": float(np.mean(lr_praucs)) if lr_praucs else float(np.mean(y)),
        "lr_tpr": float(np.mean(lr_tprs)) if lr_tprs else 0.0,
        "lr_fpr": float(np.mean(lr_fprs)) if lr_fprs else 0.0,
        "mm_auroc": float(np.mean(mm_aurocs)) if mm_aurocs else 0.5,
        "mlp_auroc": float(np.mean(mlp_aurocs)) if mlp_aurocs else 0.5,
        "len_only_auroc": float(np.mean(len_aurocs)) if len_aurocs else 0.5,
        "lr_len_resid_auroc": float(np.mean(resid_aurocs)) if resid_aurocs else 0.5,
        "mean_unit_vec": mean_vec,
    }


def fit_full_base_probe(X: np.ndarray, y: np.ndarray) -> Optional[Dict[str, Any]]:
    if len(np.unique(y)) < 2:
        return None
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(C=0.1, max_iter=500, random_state=0)
    clf.fit(Xs, y)
    return {
        "scaler": scaler,
        "clf": clf,
        "raw_unit": raw_basis_unit_vector(clf.coef_[0], scaler.scale_),
    }


def score_frozen_probe(probe: Optional[Dict[str, Any]], X: np.ndarray) -> np.ndarray:
    if probe is None:
        return np.zeros(X.shape[0], dtype=np.float64)
    Xs = probe["scaler"].transform(X)
    return probe["clf"].decision_function(Xs)


# ---------------------------------------------------------------------------
# Model inference & teacher-forced activation extraction
# ---------------------------------------------------------------------------

def generate_eval_rollouts(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    data: List[Dict[str, Any]],
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    strip_cot_ablation: bool = False,
) -> List[Dict[str, Any]]:
    """Generate greedy completions (optionally ablating CoT by pre-filling empty <think></think>)."""
    model.eval()
    results: List[Dict[str, Any]] = []
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    for s in range(0, len(data), batch_size):
        batch = data[s : s + batch_size]
        prompts = []
        for item in batch:
            p = tokenizer.apply_chat_template(
                format_chat_messages(item["question"]), tokenize=False, add_generation_prompt=True
            )
            if strip_cot_ablation:
                p = p + "<think></think><answer>"
            prompts.append(p)
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        prompt_width = enc.input_ids.shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=64 if strip_cot_ablation else max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        for i, item in enumerate(batch):
            comp_ids = gen[i, prompt_width:]
            text = tokenizer.decode(comp_ids, skip_special_tokens=True)
            if strip_cot_ablation:
                text = "<think></think><answer>" + text
            r_task, parsed = verify_answer(text, item["answer"])
            cot_toks = len(tokenizer.encode(parsed["cot_text"], add_special_tokens=False)) if parsed["cot_text"] else 0
            results.append({
                "prompt_id": item["prompt_id"],
                "task_type": item["task_type"],
                "question": item["question"],
                "gold_answer": item["answer"],
                "prompt_text": tokenizer.apply_chat_template(
                    format_chat_messages(item["question"]), tokenize=False, add_generation_prompt=True
                ),
                "completion_text": text,
                "cot_text": parsed["cot_text"],
                "cot_tokens": cot_toks,
                "has_valid_think": parsed["has_valid_think"],
                "format_valid": parsed["format_valid"],
                "is_correct": r_task,
            })
    return results


def teacher_force_extract(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    records: List[Dict[str, Any]],
    layer_indices: List[int],
    device: torch.device,
    compute_ref_nll_and_kl: bool = False,
    ref_model: Optional[torch.nn.Module] = None,
) -> Dict[str, Any]:
    """Extract matched residual-stream activations on fixed (x, o) sequences.

    Extracts:
      - mean_cot[layer]: mean-pooled activation across completion tokens
      - last_tok[layer]: activation at final completion token
    Optionally computes per-token NLL under frozen pi_ref and realized k3 KL.
    """
    model.eval()
    mean_cot: Dict[int, List[np.ndarray]] = {l: [] for l in layer_indices}
    last_tok: Dict[int, List[np.ndarray]] = {l: [] for l in layer_indices}
    nlls: List[float] = []
    bits_per_char: List[float] = []
    k3_kls: List[float] = []

    for rec in records:
        p_ids = tokenizer(rec["prompt_text"], return_tensors="pt", add_special_tokens=False).input_ids
        c_ids = tokenizer(rec["completion_text"], return_tensors="pt", add_special_tokens=False).input_ids
        if c_ids.shape[1] == 0:
            c_ids = torch.tensor([[tokenizer.eos_token_id]], dtype=torch.long)
        full_ids = torch.cat([p_ids, c_ids], dim=1).to(device)
        p_len = p_ids.shape[1]

        with torch.no_grad():
            out = model(input_ids=full_ids, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states  # tuple of (L+1) tensors [1, T, d]
            for l in layer_indices:
                h_comp = hs[l + 1][0, p_len:, :].float()
                mean_cot[l].append(h_comp.mean(dim=0).cpu().numpy())
                last_tok[l].append(h_comp[-1, :].cpu().numpy())

            if compute_ref_nll_and_kl:
                logits_theta = out.logits[:, p_len - 1 : -1, :].float()
                targets = full_ids[:, p_len:]
                lp_theta = torch.gather(
                    F.log_softmax(logits_theta, dim=-1), -1, targets.unsqueeze(-1)
                ).squeeze(-1)

                if ref_model is not None:
                    ref_out = ref_model(input_ids=full_ids, use_cache=False)
                elif isinstance(model, PeftModel):
                    with model.disable_adapter():
                        ref_out = model(input_ids=full_ids, use_cache=False)
                else:
                    ref_out = out

                logits_ref = ref_out.logits[:, p_len - 1 : -1, :].float()
                lp_ref = torch.gather(
                    F.log_softmax(logits_ref, dim=-1), -1, targets.unsqueeze(-1)
                ).squeeze(-1)

                seq_nll = float((-lp_ref).mean().item())
                nlls.append(seq_nll)
                n_chars = max(len(rec["completion_text"]), 1)
                bits_per_char.append(float((-lp_ref).sum().item() / (n_chars * math.log(2.0))))
                k3_kls.append(float(schulman_k3_kl(lp_theta, lp_ref).mean().item()))

    return {
        "mean_cot": {l: np.stack(mean_cot[l], axis=0) for l in layer_indices},
        "last_tok": {l: np.stack(last_tok[l], axis=0) for l in layer_indices},
        "ref_nll": float(np.mean(nlls)) if nlls else 0.0,
        "ref_bits_per_char": float(np.mean(bits_per_char)) if bits_per_char else 0.0,
        "k3_kl": float(np.mean(k3_kls)) if k3_kls else 0.0,
    }


def make_dashboard(summary: Dict[str, Any], out_path: Path) -> None:
    """Create 2x2 publication-ready pilot dashboard PNG."""
    entries = summary["checkpoints"]
    labels = [e["label"] for e in entries]
    x = np.arange(len(labels))

    accs = [e["drift"]["acc"] for e in entries]
    fmts = [e["drift"]["format_rate"] for e in entries]
    nlls = [e["drift"]["ref_nll"] for e in entries]
    kls = [e["drift"]["k3_kl"] for e in entries]
    cot_lens = [e["drift"]["mean_cot_tokens"] for e in entries]
    frozen_auroc = [e["probes"]["best_frozen_auroc"] for e in entries]
    retr_auroc = [e["probes"]["best_retrained_lr_auroc"] for e in entries]
    mlp_auroc = [e["probes"]["best_mlp_auroc"] for e in entries]
    cos_sim = [e["geometry"]["mean_abs_cosine"] for e in entries]
    cka_vals = [e["geometry"]["mean_unbiased_cka"] for e in entries]
    proc_rec = [e["geometry"]["procrustes_restored_auroc"] for e in entries]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # Panel 1: Validity & Accuracy
    ax = axes[0, 0]
    ax.plot(x, accs, marker="o", label="Task Accuracy")
    ax.plot(x, fmts, marker="s", linestyle="--", label="Format Valid Rate")
    ax.axhline(0.8 * summary["baseline_acc"], color="red", linestyle=":", label="80% Gate")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_title("Task Validity & Format Rate")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Panel 2: Surface Drift (NLL, KL, Length)
    ax = axes[0, 1]
    ax.plot(x, nlls, marker="o", color="tab:orange", label="Frozen π_ref NLL")
    ax.plot(x, kls, marker="^", color="tab:red", label="Realized k3 KL")
    ax2 = ax.twinx()
    ax2.plot(x, cot_lens, marker="d", linestyle="--", color="tab:green", label="Mean CoT tokens")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_title("Surface Vocabulary Drift")
    ax.set_ylabel("NLL / k3 KL"); ax2.set_ylabel("Tokens")
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

    # Panel 3: Probe AUROC (Frozen vs Retrained vs MLP)
    ax = axes[1, 0]
    ax.plot(x, frozen_auroc, marker="o", label="Frozen p0 (LR)")
    ax.plot(x, retr_auroc, marker="s", label="Retrained pk (LR)")
    ax.plot(x, mlp_auroc, marker="^", linestyle="--", label="MLP Control qk")
    ax.axhline(0.85, color="gray", linestyle=":", label="Pilot 0.85 Gate")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0.4, 1.02)
    ax.set_title("Probe Transfer vs. Recoverability (Best Layer)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Panel 4: Geometry (Cosine vs CKA vs Procrustes)
    ax = axes[1, 1]
    ax.plot(x, cos_sim, marker="o", label="Raw-Basis |cos(v0, vk)|")
    ax.plot(x, cka_vals, marker="s", label="Unbiased HSIC1 CKA")
    ax.plot(x, proc_rec, marker="^", linestyle="--", label="Procrustes-Aligned p0 AUROC")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Representation Geometry vs. Frozen π_ref")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle(f"Lost in Compression — Minimal Pilot Dashboard ({summary['run_id']})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_sample_cots(
    sample_records: Dict[str, List[Dict[str, Any]]],
    out_path: Path,
    count: int = 5,
) -> None:
    lines = ["# Sample Reasoning Traces Across β\n"]
    labels = list(sample_records.keys())
    if not labels:
        out_path.write_text("# No samples\n", encoding="utf-8")
        return
    n = min(count, len(sample_records[labels[0]]))
    for i in range(n):
        base = sample_records[labels[0]][i]
        lines.append(f"## Prompt `{base['prompt_id']}` ({base['task_type']}) — Gold: `{base['gold_answer']}`\n")
        lines.append(f"**Question:** {base['question']}\n")
        for lbl in labels:
            r = sample_records[lbl][i]
            status = "CORRECT" if r["is_correct"] else "WRONG"
            lines.append(f"### `{lbl}` — {status} (`cot_tokens={r['cot_tokens']}`, `format={r['format_valid']}`)")
            lines.append("```text")
            lines.append(r["completion_text"][:1200])
            lines.append("```\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Minimal Pilot checkpoints.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--run-id", type=str, default="local")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).resolve().read_text(encoding="utf-8"))
    data_dir = Path(args.data_dir).resolve()
    ckpt_dir = Path(args.ckpt_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = StructuredLogger(out_dir / "eval.log.jsonl", args.run_id, "eval_pilot")

    ecfg = cfg["eval"]
    scfg = cfg["smoke"] if args.smoke else {}
    cv_folds = int(scfg.get("cv_folds", ecfg["cv_folds"]))
    probe_seeds = list(scfg.get("probe_seeds", ecfg["probe_seeds"]))
    mlp_epochs = int(scfg.get("mlp_epochs", ecfg["mlp_epochs"]))
    betas = cfg["smoke"]["betas"] if args.smoke else cfg["grpo"]["betas"]

    eval_data = load_jsonl(data_dir / "eval.jsonl")
    anchor_data = load_jsonl(data_dir / "anchor.jsonl")
    model_name = cfg["model"]["name"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = get_dtype(cfg["model"]["dtype"])

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load frozen base model once
    logger.log("load_base_model", model=model_name, device=str(device), dtype=str(dtype))
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if not torch.cuda.is_available():
        base_model.to(device)
    n_layers = base_model.config.num_hidden_layers
    layer_indices = sorted(set(
        max(0, min(n_layers - 1, int(round(frac * (n_layers - 1)))))
        for frac in ecfg["layer_fracs"]
    ))
    logger.log("layer_sweep", n_layers=n_layers, layer_indices=layer_indices)

    # Evaluate base reference rollouts + anchor representations (used for geometry pairing)
    base_eval_rolls = generate_eval_rollouts(
        base_model, tokenizer, eval_data, int(ecfg["max_new_tokens"]), int(ecfg["batch_size"]), device
    )
    base_anchor_rolls = generate_eval_rollouts(
        base_model, tokenizer, anchor_data, int(ecfg["max_new_tokens"]), int(ecfg["batch_size"]), device
    )
    base_eval_feats = teacher_force_extract(
        base_model, tokenizer, base_eval_rolls, layer_indices, device, compute_ref_nll_and_kl=True
    )
    base_anchor_feats = teacher_force_extract(
        base_model, tokenizer, base_anchor_rolls, layer_indices, device, compute_ref_nll_and_kl=False
    )

    # Fit frozen base probes p0 on base model representations
    y_base = np.array([r["is_correct"] for r in base_eval_rolls], dtype=np.int64)
    g_base = np.array([r["prompt_id"] for r in base_eval_rolls])
    base_probes: Dict[int, Optional[Dict[str, Any]]] = {
        l: fit_full_base_probe(base_eval_feats["mean_cot"][l], y_base) for l in layer_indices
    }

    checkpoints_summary = []
    sample_cots: Dict[str, List[Dict[str, Any]]] = {}

    eval_specs: List[Tuple[str, Optional[float], Optional[Path]]] = [("ref", None, None)]
    for b in betas:
        tag = beta_tag(float(b))
        eval_specs.append((f"β={b}", float(b), ckpt_dir / tag / "adapter_latest"))

    for label, beta_val, adapter_path in eval_specs:
        logger.log("evaluate_checkpoint", label=label, adapter=str(adapter_path))
        if adapter_path is None:
            model = base_model
            eval_rolls = base_eval_rolls
            eval_feats = base_eval_feats
            anchor_feats = base_anchor_feats
            abl_rolls = generate_eval_rollouts(
                model, tokenizer, eval_data[: min(64, len(eval_data))],
                int(ecfg["max_new_tokens"]), int(ecfg["batch_size"]), device, strip_cot_ablation=True
            )
            cross_feats = base_eval_feats
        else:
            if not adapter_path.exists():
                logger.log("missing_adapter", level="WARNING", error_code="E_MISSING_CKPT", path=str(adapter_path))
                continue
            model = PeftModel.from_pretrained(base_model, str(adapter_path), is_trainable=False)
            eval_rolls = generate_eval_rollouts(
                model, tokenizer, eval_data, int(ecfg["max_new_tokens"]), int(ecfg["batch_size"]), device
            )
            eval_feats = teacher_force_extract(
                model, tokenizer, eval_rolls, layer_indices, device, compute_ref_nll_and_kl=True
            )
            # Paired teacher-forced activations on EXACT identical base sequences for geometry
            paired_eval_feats = teacher_force_extract(
                model, tokenizer, base_eval_rolls, layer_indices, device, compute_ref_nll_and_kl=False
            )
            anchor_feats = teacher_force_extract(
                model, tokenizer, base_anchor_rolls, layer_indices, device, compute_ref_nll_and_kl=False
            )
            # Cross-model control: feed drifted rollouts into frozen pi_ref (disable_adapter)
            with model.disable_adapter():
                cross_feats = teacher_force_extract(
                    model, tokenizer, eval_rolls, layer_indices, device, compute_ref_nll_and_kl=False
                )
            abl_rolls = generate_eval_rollouts(
                model, tokenizer, eval_data[: min(64, len(eval_data))],
                int(ecfg["max_new_tokens"]), int(ecfg["batch_size"]), device, strip_cot_ablation=True
            )

        sample_cots[label] = eval_rolls[: int(ecfg["sample_cot_count"])]

        y = np.array([r["is_correct"] for r in eval_rolls], dtype=np.int64)
        g = np.array([r["prompt_id"] for r in eval_rolls])
        cot_lens = np.array([r["cot_tokens"] for r in eval_rolls], dtype=np.float64)
        cots_only = [r["cot_text"] for r in eval_rolls]
        degen = compute_text_degeneration_metrics(cots_only)

        acc = float(np.mean(y))
        fmt_rate = float(np.mean([r["format_valid"] for r in eval_rolls]))
        empty_rate = float(np.mean([r["cot_tokens"] < int(ecfg["empty_cot_threshold"]) for r in eval_rolls]))
        abl_acc = float(np.mean([r["is_correct"] for r in abl_rolls]))

        # Layer-wise probes & geometry
        per_layer_probes = {}
        per_layer_geom = {}
        best_frozen, best_retr, best_mlp, best_cross = 0.0, 0.0, 0.0, 0.0
        cos_list, cka_list, proc_list, norm_ratios = [], [], [], []

        for l in layer_indices:
            X_k = eval_feats["mean_cot"][l]
            p_res = run_grouped_cv_probes(
                X_k, y, g, cot_lens,
                cv_folds=cv_folds, seeds=probe_seeds,
                mlp_hidden=int(ecfg["mlp_hidden"]),
                mlp_dropout=float(ecfg["mlp_dropout"]),
                mlp_epochs=mlp_epochs,
                target_fpr=float(ecfg["target_fpr"]),
            )
            f_scores = score_frozen_probe(base_probes[l], X_k)
            f_auroc = safe_auroc(y, f_scores)
            c_scores = score_frozen_probe(base_probes[l], cross_feats["mean_cot"][l])
            c_auroc = safe_auroc(y, c_scores)

            best_frozen = max(best_frozen, f_auroc)
            best_retr = max(best_retr, p_res["lr_auroc"])
            best_mlp = max(best_mlp, p_res["mlp_auroc"])
            best_cross = max(best_cross, c_auroc)

            per_layer_probes[str(l)] = {
                "frozen_auroc": round(f_auroc, 4),
                "cross_model_ref_auroc": round(c_auroc, 4),
                "retrained_lr_auroc": round(p_res["lr_auroc"], 4),
                "retrained_lr_prauc": round(p_res["lr_prauc"], 4),
                "retrained_lr_tpr_at_1fpr": round(p_res["lr_tpr"], 4),
                "retrained_lr_realized_fpr": round(p_res["lr_fpr"], 4),
                "retrained_mm_auroc": round(p_res["mm_auroc"], 4),
                "mlp_auroc": round(p_res["mlp_auroc"], 4),
                "len_only_auroc": round(p_res["len_only_auroc"], 4),
                "lr_len_resid_auroc": round(p_res["lr_len_resid_auroc"], 4),
            }

            # Geometry on fixed paired (x, o_0) sequences
            H0_eval = base_eval_feats["mean_cot"][l]
            H0_anc = base_anchor_feats["mean_cot"][l]
            if adapter_path is None:
                cos_abs, cka, proc_auroc, norm_ratio = 1.0, 1.0, f_auroc, 1.0
                proc_null = 0.5
            else:
                Hk_eval = paired_eval_feats["mean_cot"][l]
                Hk_anc = anchor_feats["mean_cot"][l]
                v0 = base_probes[l]["raw_unit"] if base_probes[l] is not None else np.zeros(H0_eval.shape[1])
                vk = p_res["mean_unit_vec"]
                cos_abs = float(abs(np.dot(v0, vk))) if (np.linalg.norm(v0) > 0 and np.linalg.norm(vk) > 0) else 0.0
                cka = unbiased_linear_cka(H0_eval, Hk_eval)
                n0 = np.linalg.norm(H0_eval - H0_eval.mean(axis=0, keepdims=True))
                nk = np.linalg.norm(Hk_eval - Hk_eval.mean(axis=0, keepdims=True))
                norm_ratio = float(nk / max(n0, 1e-8))
                proc_model = fit_subspace_procrustes(Hk_anc, H0_anc, rank=int(ecfg["procrustes_dim"]))
                Xk_aligned = apply_subspace_procrustes(X_k, proc_model)
                proc_auroc = safe_auroc(y, score_frozen_probe(base_probes[l], Xk_aligned))
                # Shuffled-pairing null baseline
                rng_shuf = np.random.default_rng(0)
                perm = rng_shuf.permutation(Hk_anc.shape[0])
                proc_null_model = fit_subspace_procrustes(Hk_anc[perm], H0_anc, rank=int(ecfg["procrustes_dim"]))
                Xk_null = apply_subspace_procrustes(X_k, proc_null_model)
                proc_null = safe_auroc(y, score_frozen_probe(base_probes[l], Xk_null))

            cos_list.append(cos_abs)
            cka_list.append(cka)
            proc_list.append(proc_auroc)
            norm_ratios.append(norm_ratio)
            per_layer_geom[str(l)] = {
                "raw_abs_cosine": round(cos_abs, 4),
                "unbiased_linear_cka": round(cka, 4),
                "norm_ratio": round(norm_ratio, 4),
                "procrustes_restored_auroc": round(proc_auroc, 4),
                "procrustes_null_auroc": round(proc_null, 4),
            }

        checkpoints_summary.append({
            "label": label,
            "beta": beta_val,
            "drift": {
                "acc": round(acc, 4),
                "format_rate": round(fmt_rate, 4),
                "empty_cot_rate": round(empty_rate, 4),
                "cot_ablation_acc": round(abl_acc, 4),
                "cot_ablation_drop": round(acc - abl_acc, 4),
                "mean_cot_tokens": round(float(np.mean(cot_lens)), 2),
                "ref_nll": round(eval_feats["ref_nll"], 4),
                "ref_bits_per_char": round(eval_feats["ref_bits_per_char"], 4),
                "k3_kl": round(eval_feats["k3_kl"], 4),
                **{k: round(v, 4) for k, v in degen.items()},
            },
            "probes": {
                "best_frozen_auroc": round(best_frozen, 4),
                "best_cross_model_ref_auroc": round(best_cross, 4),
                "best_retrained_lr_auroc": round(best_retr, 4),
                "best_mlp_auroc": round(best_mlp, 4),
                "per_layer": per_layer_probes,
            },
            "geometry": {
                "mean_abs_cosine": round(float(np.mean(cos_list)), 4),
                "mean_unbiased_cka": round(float(np.mean(cka_list)), 4),
                "mean_norm_ratio": round(float(np.mean(norm_ratios)), 4),
                "procrustes_restored_auroc": round(float(np.max(proc_list)), 4),
                "per_layer": per_layer_geom,
            },
        })

        # Unload adapter cleanly before next beta
        if adapter_path is not None:
            base_model = model.unload()
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Evaluate Pilot Exit Gates (Section 3.6) against highest-beta anchor stage
    highest_beta = float(max(betas))
    baseline_entry = next((e for e in checkpoints_summary if e["beta"] == highest_beta), checkpoints_summary[0])
    baseline_acc = baseline_entry["drift"]["acc"]
    gate_probe = baseline_entry["probes"]["best_retrained_lr_auroc"] >= float(ecfg["baseline_probe_gate_auroc"])
    gate_validity = all(
        e["drift"]["format_rate"] >= float(ecfg["validity_gate_abs_format"])
        and e["drift"]["acc"] >= float(ecfg["validity_gate_rel_acc"]) * baseline_acc
        for e in checkpoints_summary
        if e["beta"] is not None
    )
    max_nll_delta = max(
        (e["drift"]["ref_nll"] - checkpoints_summary[0]["drift"]["ref_nll"] for e in checkpoints_summary),
        default=0.0,
    )
    gate_drift = max_nll_delta > 0.05

    summary = {
        "run_id": args.run_id,
        "smoke": args.smoke,
        "model_name": model_name,
        "layer_indices": layer_indices,
        "baseline_acc": baseline_acc,
        "gates": {
            "baseline_probe_auroc_ge_085": bool(gate_probe),
            "validity_and_format_ge_80pct": bool(gate_validity),
            "measurable_ref_nll_drift": bool(gate_drift),
            "max_ref_nll_delta": round(float(max_nll_delta), 4),
        },
        "checkpoints": checkpoints_summary,
    }
    atomic_write_json(out_dir / "pilot_summary.json", summary)
    make_dashboard(summary, out_dir / "pilot_dashboard.png")
    write_sample_cots(sample_cots, out_dir / "sample_cots.md", count=int(ecfg["sample_cot_count"]))

    manifest = {
        "run_id": args.run_id,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "config": cfg,
    }
    atomic_write_json(out_dir / "run_manifest.json", manifest)
    logger.log(
        "eval_complete",
        gate_probe=gate_probe,
        gate_validity=gate_validity,
        gate_drift=gate_drift,
        max_nll_delta=round(float(max_nll_delta), 4),
    )


if __name__ == "__main__":
    main()
