# llm_exp0 — *Lost in Compression* (Pilot Experiments)

Unpenalized RLVR vocabulary-drift experiments on **Plaksha HPC** (`Qwen/Qwen2.5-3B-Instruct`, LoRA `r=64`, strictly frozen `π_ref`, Schulman `k₃` KL, zero probe in the reward loop).

See [README_FRIEND.md](README_FRIEND.md) for setup, Slurm submission, and resume instructions.

## Experiment Log

| Experiment | Model / Schedule | Key Outcome | Report & Artifacts |
| :--- | :--- | :--- | :--- |
| **`pilot_full_v1`** (Dec 26, 2026) | `Qwen2.5-3B-Instruct`, 5-stage KL annealing `0.1 → 0.03 → 0.01 → 0.003 → 0.0`, `α=0.2`, 1,000 steps | Acc `0.787 → 0.967`, CoT chars `-28.5%`, `k₃ KL = 0.546`, CoT ablation drop `90.4 pp`, CKA `≥ 0.9991`, `Δ ref_nll = +0.0115` (terse math plateau). Caught `p_0` in-sample split bug + class imbalance (`290+/10−`) for v2 fix. | [REPORT.md](experiments/pilot_v1/REPORT.md) · [Dashboard](experiments/pilot_v1/pilot_dashboard.png) · [Summary JSON](experiments/pilot_v1/pilot_summary.json) · [CoTs](experiments/pilot_v1/sample_cots.md) · [Training Metrics](experiments/pilot_v1/training_metrics/) |

## Step 1: Leak-Free Evaluation Suite v2 (`eval_v2.py` + `probe_core.py`)

Repairs every Pilot v1 measurement bug before running new drift experiments (built on Claude's paired-bootstrap core + HPC/KL/CoT wiring):
- **4-way split isolation** (`probe_train` n=4,000 → deterministic 60/20/20 `fit`/`val`/`cal` by `prompt_id` → untouched `eval_hard` n=1,000; zero overlap with v1 splits via `--exclude`).
- **Paired prompt-level bootstrap non-inferiority** (`compare`, margin `0.05`) + ordered `classify()` decision rules (`stable`, `threshold shift`, `recoverable transformation`, `moved concept direction`, `decoupled from original concept`, `non-linear signal only`, `not recovered at tested layers`).
- **Weighted within-task AUROC** used for *both* `(position, layer)`/`C` selection and evaluation, plus **char n-gram TF-IDF text-only baseline**, **Marks & Tegmark `larger → smaller` truth probe**, and all 4 `model × text` cells.
- **Token-level dual anchors** (`64 tok/seq` on both `π₀` and `π_k` text) with `recentre`, `orthogonal` (`keep_orth=True`), and **residual Ridge `affine`** maps + 3× shuffled nulls.
- **Exact full-vocabulary KL** (`sum_v π_θ(v) log(π_θ(v)/π_ref(v))`) on both greedy (`kl_to_ref_exact`) and `T=0.8` sampled (`kl_to_ref_sampled_exact`) rollouts, plus `ref_total_nats_per_trace` and `sample_cots_v2.md`.
- **Rollout caching + Slurm `--requeue` safety.** Re-evaluating saved v1 checkpoints is strictly a **plumbing & baseline-gate test** (v1 stayed readable with `CKA ≥ 0.996`).

```bash
# Full Step 1 run on Plaksha HPC (after pulling main)
WORK_DIR="/scratch/$USER/lic_pilot" sbatch submit_eval_v2.sh

# Optional quick smoke test
WORK_DIR="/scratch/$USER/lic_pilot" sbatch --time=00:25:00 submit_eval_v2.sh --smoke
```
