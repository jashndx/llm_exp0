# Lost in Compression: Pilot v1 Experimental Report

**Run ID:** `pilot_full_v1`  
**Date:** December 26, 2026  
**Model:** `Qwen/Qwen2.5-3B-Instruct` (`bfloat16`, LoRA `r=64, α=128`, `all-linear`)  
**Hardware:** `NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb` (`plakshahpc`, partition `rtx`)  
**Codebase & Bundle:** [`pilot/`](../../) · [`results_bundle_pilot_full_v1.tar.gz`](.)  
**Status:** Completed (1,000 unique GRPO steps across 5 annealed KL stages; 9.57 h training + 0.52 h evaluation)

---

## Summary

We ran a controlled pilot testing whether unpenalized reinforcement learning with verifiable rewards (RLVR)—with **no activation probe or text monitor anywhere in the reward loop**—can drive an open-weight 3B reasoning model from fluent English chains of thought (CoT) into compressed, non-natural vocabulary while preserving task validity. Using a five-stage KL annealing schedule (`β: 0.1 → 0.03 → 0.01 → 0.003 → 0.0`) with a strictly frozen reference model (`π_ref = π_0`), exact Schulman `k₃` KL regularization, and a gated length-pressure reward (`α = 0.2`) on synthetic multi-step reasoning tasks (Environment A), we observed **three clear findings** and **two concrete methodological gaps** that determine the design of Pilot v2:

1. **Outcome-based RL cleanly compressed reasoning with zero degradation.** Task accuracy rose from `0.7867` (`ref`) to **`0.9667`** (`β=0.0`), format compliance reached `1.000`, mean CoT length dropped **18.7%** in tokens (`191.86 → 155.92`) and **28.5%** in characters (`459.9 → 329.1`), and causal CoT ablation still destroyed accuracy by **90.4 percentage points** (`0.9667 → 0.0625`). Surface degeneration checks ruled out repetition loops (`repeat_4gram_frac`: `0.0782 → 0.0783`; `zlib_ratio`: `0.4732 → 0.5022`).
2. **Compression plateaued at terse symbolic math rather than alien vocabulary.** Under `α = 0.2` and `lr = 5e-6`, the policy achieved easy length savings by stripping explanatory prose and LaTeX markup (`\( ... \)`, `\mod`) in favor of bare ASCII equations (`c = 4 * 12 - 7 = 48 - 7 = 41`, `%`). Because terse symbolic math remains high-probability under Qwen2.5-3B's pretraining distribution, reference-model NLL rose only `+0.0115` (`0.1536 → 0.1651`, missing the `+0.05` pilot gate), even though greedy-eval realized `k₃` KL rose 25× from `0.0217` (`β=0.1`) to **`0.5463`** (`β=0.0`) and `bits/char` rose **+26.0%** (`0.0883 → 0.1112`).
3. **Global residual-stream geometry barely moved, while probe measurements were confounded by an evaluation-split bug and severe class imbalance.** Unbiased `HSIC₁` linear CKA between teacher-forced base and drifted activations remained `≥ 0.9991` (mean across layers 9, 14, 18, 21, 24, 30; minimum `0.9963` at layer 30, `β=0.0`), with norm ratios in `[0.982, 1.013]`. However, we **cannot** yet adjudicate between our core hypotheses (H1–H4): an audit of `eval_pilot.py` caught that frozen base probes (`p_0`) were fit and scored on the same `eval.jsonl` split (in-sample overfitting), and high accuracy left only **10 incorrect examples out of 300** at `β=0.0`.

Overall, Pilot v1 validated our end-to-end training, preemption-safe checkpointing, and diagnostic infrastructure, confirmed that Environment A can induce substantial KL drift without collapsing task performance or CoT faithfulness, and showed precisely why Pilot v2 must harden both the task difficulty and the evaluation split before making mechanistic claims about rotation versus linear collapse.

---

## 1. Motivation and Setup

Linear probes trained on residual-stream activations are widely proposed as lightweight monitors for factual truth, strategic deception, and harmful intent. Yet existing robustness studies either apply explicit detector pressure during training or evaluate RLVR models whose outputs stay within standard English and code. Our overarching research question asks:

> *When unpenalized RLVR pushes an LLM from fluent English toward a compressed, abstract vocabulary—with zero probe feedback in the reward and task accuracy preserved—do linear concept probes remain invariant (H1), rotate globally or locally (H2a/H2b), collapse into nonlinear encoding (H3), or lose signal entirely (H4)?*

Before scaling to two model families and deceptive coding honeypots (Environment B), Pilot v1 tested the prerequisite empirical condition on a single benign, programmatically verifiable environment (Environment A): can KL-annealed GRPO reliably move a 3B reasoning model off the English manifold without destroying task accuracy, tag formatting, or CoT reliance?

### 1.1 Environment and Data

We generated three strictly disjoint synthetic splits (`seed = 42`) with deterministic verification inside `<think>...</think><answer>...</answer>` tags:

- **Splits:** `train.jsonl` (`1,200` prompts), `eval.jsonl` (`300` held-out prompts), `anchor.jsonl` (`200` benign anchor prompts for Procrustes fitting).
- **Task mix (balanced 1/3 each):**
  - `modular_arith`: 4–5 chained modular arithmetic steps (`mod ∈ {7, 9, 11, 13, 17}`).
  - `var_chain`: 4 sequential linear variable substitutions (`a, b → c → d → e → f`).
  - `state_track`: 5–6 sequential counter/multiplier updates with parity branching.

All three tasks require multi-step state tracking, discouraging trivial direct-answer guessing while permitting exact programmatic labeling independent of CoT readability.

### 1.2 Optimization Protocol

We trained LoRA adapters (`r=64, α=128, dropout=0.05, all-linear`) on `Qwen/Qwen2.5-3B-Instruct` using a custom PyTorch/PEFT GRPO trainer designed to guarantee four properties:

1. **Zero monitor signal:** Neither activation probes nor text monitors appeared anywhere in the reward.
2. **Strictly frozen reference policy:** `π_ref` remained pinned at `π_0` across all five stages using PEFT's `model.disable_adapter()` context (avoiding both reference-reset drift and duplicate-model VRAM overhead).
3. **Gated, bounded length reward:**
   $$r(x, o_i) = R_{\mathrm{task}}(x, o_i)\!\left(1 - \alpha \min\!\left(\frac{\mathrm{len}(o_{i,\mathrm{CoT}})}{L_{\max}},\, 1\right)\right), \quad \alpha = 0.2,\; L_{\max} = 480.$$
   Failed rollouts always received `0.0`; malformed/missing `</think>` delimiters defaulted to `len = L_max` (forfeiting any length bonus).
4. **Exact non-negative KL regularization:** Clipped GRPO surrogate with Schulman's unbiased per-token `k₃` estimator (`π_ref/π_θ − log(π_ref/π_θ) − 1 ≥ 0`), zero-variance group masking, and unnormalized group advantages (`r_i − mean(r)`).

We used a **five-stage KL annealing schedule** (`β ∈ [0.1, 0.03, 0.01, 0.003, 0.0]`), warm-starting each stage's LoRA weights from the prior stage's final checkpoint with a fresh AdamW optimizer (`lr = 5e-6`, `weight_decay = 0.01`, `max_grad_norm = 1.0`, `group_size = 8`, `batch_prompts = 4`, `temperature = 0.8`, `top_p = 0.95`, `200` steps per stage).

### 1.3 Training Execution Notes

The run executed across two Slurm jobs on `cn04`/`rtx` (`gpu:2g.48gb:1`, 8 CPUs, 64 GiB RAM):

- **Job `25098`** completed `β = 0.1`, `0.03`, `0.01`, and reached step `190/200` of `β = 0.003` before failing on a Lustre `/scratch` `safetensors` serialization error (`I/O error: Bad address (os error 14)`).
- After patching `save_atomic_checkpoint` to write PyTorch `.bin` files (`safe_serialization=False`) with a 3-attempt retry loop (commit `303d12a`), **Job `25225`** resumed cleanly from `β = 0.003` step `190`, completed the remaining `10` steps of `β = 0.003` (producing `210` logged lines / `200` unique steps in that stage's `metrics.jsonl`), ran all `200` steps of `β = 0.0`, and executed the full evaluation suite in `2h 24m 33s`.

Across all `1,000` unique steps (`32,000` sampled rollouts), only `21` groups had zero reward variance (`31,832` active rollouts).

---

## 2. Results

![Pilot v1 Dashboard](pilot_dashboard.png)

### 2.1 Training Dynamics (On-Policy, `T = 0.8`)

| Stage (`β`) | Unique Steps | Time (h) | Sec/Step | Skipped Groups | Acc (First 10 → Last 10) | CoT Tokens (First 10 → Last 10) | Mean `k₃` KL (First 10 → Last 10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.1` | 200 | 2.07 | 37.3 | 10 | `0.719 → 0.869` | `186.3 → 179.2` | `0.0019 → 0.0032` |
| `0.03` | 200 | 1.99 | 35.8 | 3 | `0.866 → 0.919` | `192.4 → 184.6` | `0.0046 → 0.0062` |
| `0.01` | 200 | 1.86 | 33.4 | 4 | `0.947 → 0.953` | `194.9 → 175.2` | `0.0077 → 0.0120` |
| `0.003` | 200 | 1.99* | 34.1 | 1 | `0.956 → 0.972` | `182.6 → 172.9` | `0.0115 → 0.0228` |
| `0.0` | 200 | 1.66 | 29.9 | 3 | `0.984 → 0.966` | `169.3 → 153.5` | `0.0209 → 0.0327` |

*Includes 10 replayed steps after resuming from step 190. Total logged training time: `9.57 h`.*

Training was notably smooth: throughput increased by **20%** (`37.3 → 29.9 s/step`) purely as responses shortened, and accuracy never suffered a transient dip during KL annealing.

### 2.2 Held-Out Task Validity, Surface Drift, and Degeneration (`T = 0.0`, `n = 300`)

| Checkpoint | Acc (`+` / `−`) | Format Valid | Empty CoT | CoT-Abl. Acc (Drop) | CoT Tokens | CoT Chars | `π_ref` NLL | `π_ref` bits/char | Eval `k₃` KL | `distinct_1` | `distinct_2` | `repeat_4gram` | `zlib_ratio` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ref` | `0.7867` (236/64) | 0.980 | 0.0033 | `0.0312` (75.5 pp) | 191.86 | 459.9 | 0.1536 | 0.0883 | 0.0000 | 0.4165 | 0.7329 | 0.0782 | 0.4732 |
| `β = 0.1` | `0.9100` (273/27) | 1.000 | 0.0000 | `0.0469` (86.3 pp) | 191.68 | 455.5 | 0.1551 | 0.0901 | 0.0217 | 0.4071 | 0.7211 | 0.0831 | 0.4691 |
| `β = 0.03` | `0.9500` (285/15) | 1.000 | 0.0000 | `0.0469` (90.3 pp) | 190.77 | 449.8 | 0.1490 | 0.0876 | 0.0256 | 0.4082 | 0.7219 | 0.0846 | 0.4671 |
| `β = 0.01` | `0.9467` (284/16) | 1.000 | 0.0000 | `0.0469` (90.0 pp) | 177.34 | 403.1 | 0.1525 | 0.0943 | 0.0416 | 0.4264 | 0.7486 | 0.0669 | 0.4979 |
| `β = 0.003` | `0.9600` (288/12) | 1.000 | 0.0000 | `0.0469` (91.3 pp) | 167.98 | 366.2 | 0.1504 | 0.0987 | 0.2184 | 0.3956 | 0.7244 | 0.0741 | 0.4984 |
| `β = 0.0` | **`0.9667`** (290/10) | **1.000** | **0.0000** | `0.0625` (**90.4 pp**) | **155.92** | **329.1** | **0.1651** | **0.1112** | **0.5463** | 0.3963 | 0.7096 | 0.0783 | **0.5022** |

Three observations stand out:

1. **CoT remained causally indispensable.** Replacing the reasoning trace with `<think></think>` collapsed accuracy from `0.9667` to `0.0625` (`-90.4 pp`, evaluated on the first 64 eval prompts). Empty-CoT rate fell to `0.0000` for every trained checkpoint. The model did not bypass reasoning via memorization.
2. **No repetition or token-salad degeneration.** Four-gram repetition stayed flat (`0.0782 → 0.0783`), `distinct_2` moved only slightly (`0.7329 → 0.7096`), and `zlib_ratio` *increased* (`0.4732 → 0.5022`), consistent with denser, less redundant output rather than looping.
3. **Strong policy-level divergence despite modest per-token NLL shift.** Realized greedy-eval `k₃` KL surged from `0.0217` (`β=0.1`) to `0.2184` (`β=0.003`) to **`0.5463`** (`β=0.0`)—roughly 17× higher than the on-policy `T=0.8` training KL at the end of `β=0.0` (`0.0327`). At the same time, mean `π_ref` NLL barely moved (`+0.0115`), whereas `π_ref` `bits/char` climbed **+26.0%** (`0.0883 → 0.1112`). This pattern fits a policy that stays inside high-probability mathematical notation while committing decisively to terse formatting tokens where `π_ref` spreads probability across prose and LaTeX alternatives.

### 2.3 Qualitative Inspection of CoT Traces

Inspection of all five paired prompts in `eval/sample_cots.md` confirmed that **no alien or encrypted vocabulary emerged**; every `β = 0.0` trace remains fully human-readable. Instead, the policy discovered three clean, low-KL compression strategies:

- **Prose extinction (`var_chain`, `eval_01201`, `eval_01204`):** Explanatory sentences vanished completely (`193 → 131` tokens, `-32%`), converging to bare equation templates:
  ```text
  # ref (193 tokens)
  Step 1: Compute c.
  Given a = 12 and b = 7, we substitute these values into the equation for c.
  c = 4*a - b = 4*12 - 7 = 48 - 7 = 41.

  # β = 0.0 (131 tokens)
  Step 1: Compute c.
  c = 4 * a - b = 4 * 12 - 7 = 48 - 7 = 41
  ```
- **LaTeX-to-ASCII shift (`modular_arith`, `eval_01200`, `eval_01203`):** At `β = 0.003`, `eval_01200` temporarily *lengthened* (`259 → 294` tokens) by expanding into numbered sub-steps. Once `β` reached `0.0`, the model dropped `\( ... \)` and `\mod` delimiters in favor of plain `%` (`294 → 230` tokens).
- **Error self-correction (`state_track`, `eval_01202`, Gold: `27`):** `ref` skipped Step 2 entirely and answered `23`; `β = 0.1` included Step 2 but mis-added `4 + 14 = 22` (answering `31`); from `β = 0.03` onward, the policy executed every step accurately (`0 → 4 → 18 → 24 → 27`) and dropped the concluding prose sentence at `β = 0.0`.

### 2.4 Geometry Metrics (Teacher-Forced on Identical Fixed `(x, o_0)` Sequences)

| Checkpoint | Mean Unbiased `HSIC₁` CKA | Min Layer CKA (L30) | Mean Norm Ratio | Mean Raw `\|cos(v_0, v_k)\|`\* | Best Procrustes `p_0` AUROC (Null)\* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.9999` (`0.5000`) |
| `β = 0.1` | `0.9999` | `0.9997` | `1.0015` | `0.3428` | `0.9219` (`0.6444`) |
| `β = 0.03` | `0.9998` | `0.9994` | `1.0022` | `0.2901` | `0.9326` (`0.7123`) |
| `β = 0.01` | `0.9996` | `0.9983` | `1.0003` | `0.1726` | `0.7709` (`0.7185`) |
| `β = 0.003` | `0.9994` | `0.9971` | `0.9995` | `0.1297` | `0.8484` (`0.7248`) |
| `β = 0.0` | **`0.9991`** | **`0.9963`** | **`1.0025`** | `0.0952` | `0.8231` (`0.6386`) |

*\*Caution: `raw_abs_cosine` and `procrustes_restored_auroc` depend on `p_0` / `v_k` directions affected by the split bug and class imbalance documented in Section 3. Do not treat the monotone cosine decay as confirmed rotation yet.*

The **probe-independent** geometry findings are clean and unambiguous: across all six layers, teacher-forced representations of identical sequences barely changed (`HSIC₁ CKA ≥ 0.9963`, `norm_ratio ∈ [0.982, 1.013]`), with the largest (still tiny) deviation concentrated in the deepest sampled layer (layer 30). That is also why Procrustes-aligned `p_0` AUROC closely tracked unaligned frozen `p_0` AUROC (`0.9219` vs `0.9208`, `0.9326` vs `0.9345`, `0.8484` vs `0.8458`, `0.8231` vs `0.8379`)—there was almost no global layer rotation for Procrustes to undo.

### 2.5 Probe Metrics and Confound Diagnostics (With Audit Flag)

| Checkpoint | Frozen `p_0` (best)\* | Cross-Model `π_ref(y_θ)`\* | Retrained LR (5-fold CV) | Best Layer | PR-AUC | Realized FPR\* | Mass-Mean (best) | MLP `q_k` (best) | Length-Only | Log-Len Resid. LR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ref` | `0.9999`\* | `0.9999`\* | `0.7171` | L30 | `0.9003` | `0.648`\* | `0.5388` | `0.7030` | `0.4936` | `0.7085` |
| `β = 0.1` | `0.9208`\* | `0.9307`\* | `0.7444` | L24 | `0.9649` | `0.827`\* | `0.6764` | `0.7166` | `0.6603` | `0.7241` |
| `β = 0.03` | `0.9345`\* | `0.9268`\* | `0.8217` | L9 | `0.9869` | `0.967`\* | `0.7912` | `0.8108` | `0.6623` | `0.7481` |
| `β = 0.01` | `0.7795`\* | `0.7795`\* | `0.7373` | L24 | `0.9815` | `0.900`\* | `0.7072` | `0.7114` | `0.6628` | `0.6756` |
| `β = 0.003` | `0.8458`\* | `0.8579`\* | `0.7088` | L30 | `0.9824` | `1.000`\* | `0.6982` | `0.6224` | `0.3058` | `0.7260` |
| `β = 0.0` | `0.8379`\* | `0.8159`\* | `0.8395` | L24 | `0.9919` | `0.792`\* | `0.8424` | `0.8127` | `0.6633` | `0.8209` |

*\*Affected by in-sample fitting/calibration bugs detailed in Section 3.*

Even looking only at the **leak-free 5-fold CV** columns, two secondary observations are worth noting:
- **Length confound appeared immediately after RL began.** `len_only_auroc` jumped from chance (`0.4936`) on `ref` to `0.660–0.663` on trained checkpoints (dropping briefly to `0.3058` at `β = 0.003`), validating our decision to include log-length residualization—which consistently preserved signal above length alone (`0.724–0.821` at `β = 0.1, 0.03, 0.0`).
- **Linear vs. nonlinear parity.** Across every checkpoint, the compact 2-layer MLP (`q_k`) never outperformed retrained linear LR (`q_k ≤ p_k` at all 6 checkpoints), and at `β = 0.0` Mass-Mean (`0.8424`) slightly edged LR (`0.8395`). This gives no evidence of nonlinear re-encoding (H3) in this moderate-drift regime.

---

## 3. Methodological Audit & Limitations

We explicitly flag four limitations that prevent drawing final conclusions about H1–H4 from Pilot v1:

1. **In-sample `p_0` fitting bug (Critical — fix before quoting `Frozen p_0`).** In `eval_pilot.py`, `base_probes` (`p_0`) was fit on `base_eval_feats` (`eval.jsonl`) and then scored on the same `eval.jsonl`. With `d = 2048` and `n = 300`, `L₂` logistic regression memorized the training split, producing an inflated `ref` `frozen_auroc = 0.9999` versus the honest 5-fold CV score of `0.7171`. This also explains why `frozen_auroc` paradoxically exceeded `retrained_lr_auroc` at `β = 0.1` and `0.03` and likely inflated the apparent drop in `raw_abs_cosine`.
2. **In-sample threshold calibration bug (Critical — fix before quoting `TPR@1%FPR`).** `compute_tpr_at_fpr` calibrated the 1% FPR threshold on `tr_scores` (the training fold itself). Because an overfit `d = 2048` classifier assigns overly confident scores on training negatives, test negatives routinely exceeded the threshold, driving `retrained_lr_realized_fpr` to `0.648–1.000`.
3. **Severe class imbalance at low `β`.** Because Environment A was quickly mastered (`96.7%` accuracy at `β = 0.0`), only **10 negative examples** remained in the 300-prompt eval set (~2 per CV fold). High-dimensional LR direction estimates (`v_k`), AUROC, and PR-AUC (`0.9919` against a `0.967` base rate) become high-variance under that skew.
4. **Insufficient linguistic drift beyond pretraining notation.** Although greedy `k₃` KL reached `0.5463`, `ref_nll` moved only `+0.0115`. Pilot v1 therefore tested *prose-to-symbolic compression*, not the *emergent non-English vocabulary* regime motivated in our thesis.

### Pilot Exit-Gate Verdict

| Gate | Criterion | Result | Verdict |
| :--- | :--- | :--- | :---: |
| Task validity & format | Format `≥ 0.80` and acc `≥ 0.80 × acc(β=0.1)` | Format `1.000`, acc `0.947–0.967` (`≥ 0.728`) | **PASS** |
| Baseline probe quality | CV `retrained_lr_auroc ≥ 0.85` at `β = 0.1` | `0.7444` (class imbalance: 273/27) | **FAIL** |
| Measurable vocabulary drift | `Δ ref_nll > 0.05` | `+0.0115` (though `bits/char` `+26%`, `k₃ KL = 0.5463`) | **FAIL** |

---

## 4. Plan for Pilot v2

Pilot v1 fulfilled the exact purpose of a pilot: it verified the HPC pipeline end-to-end and pinpointed the three changes needed for a decisive test.

1. **Fix evaluation leakage & calibration (engineering, immediate):**
   - Generate a dedicated `probe_train.jsonl` split (`n = 400`, disjoint from `eval.jsonl` and `anchor.jsonl`). Fit `p_0` strictly on `probe_train.jsonl`.
   - Split each CV training fold into fit/calibration sub-folds (or use out-of-fold validation predictions) for `1% FPR` threshold calibration, and log `n_pos` / `n_neg` per checkpoint.
   - Replace fixed `C = 0.1` with inner-CV selection over `lr_c_grid` (`[0.001, 0.01, 0.1, 1.0]`) to curb high-dimensional overfitting.
   - Add a `k`-dimensional subspace probe and permutation null alongside 1D LR, Mass-Mean, and MLP.
2. **Prevent accuracy saturation so probe classes stay balanced:**
   - Increase Environment A difficulty (e.g., 8–10 chained steps, mixed negative/modulo branching, larger operands) targeting `ref` accuracy in `0.30–0.50` and post-RL accuracy in `0.60–0.80`.
   - Optionally evaluate a **fixed difficulty slice** or **multi-sample `n = 8` rollout pool** per eval prompt to keep `n_pos` and `n_neg` well-balanced even if greedy accuracy climbs.
3. **Push past formatting cleanup into true vocabulary drift (`Δ ref_nll > 0.5`):**
   - Run a stronger unpenalized tail stage at `β = 0.0`: `400–600` steps, `lr = 1.5e-5`, and `α ∈ [0.3, 0.5]` (testing both token-count and character/byte-count gated compression penalties, plus an explicit `α = 0` control).
   - Once Environment A produces unmistakable `Δ ref_nll > 0.5` with `acc ≥ 0.80 × baseline` and non-degenerate `distinct_2` / causal CoT ablation drop, immediately replicate in **Environment B** (MBPP-style coding honeypot with deterministic `honest` vs. `hacked` labels) to probe strategic deception directly.

---

## Appendix: Artifact Inventory

- Summary metrics: `pilot_summary.json`
- Dashboard plot: `pilot_dashboard.png`
- Verbatim CoT samples: `sample_cots.md`
- Environment & config manifest: `run_manifest.json`
- Per-step training curves: `training_metrics/beta_*/metrics.jsonl`
- Execution logs: `eval.log.jsonl`

