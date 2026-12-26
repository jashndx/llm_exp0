# llm_exp0 — *Lost in Compression* (Pilot Experiments)

Unpenalized RLVR vocabulary-drift experiments on **Plaksha HPC** (`Qwen/Qwen2.5-3B-Instruct`, LoRA `r=64`, strictly frozen `π_ref`, Schulman `k₃` KL, zero probe in the reward loop).

See [README_FRIEND.md](README_FRIEND.md) for setup, Slurm submission, and resume instructions.

## Experiment Log

| Experiment | Model / Schedule | Key Outcome | Report & Artifacts |
| :--- | :--- | :--- | :--- |
| **`pilot_full_v1`** (Dec 26, 2026) | `Qwen2.5-3B-Instruct`, 5-stage KL annealing `0.1 → 0.03 → 0.01 → 0.003 → 0.0`, `α=0.2`, 1,000 steps | Acc `0.787 → 0.967`, CoT chars `-28.5%`, `k₃ KL = 0.546`, CoT ablation drop `90.4 pp`, CKA `≥ 0.9991`, `Δ ref_nll = +0.0115` (terse math plateau). Caught `p_0` in-sample split bug + class imbalance (`290+/10−`) for v2 fix. | [REPORT.md](experiments/pilot_v1/REPORT.md) · [Dashboard](experiments/pilot_v1/pilot_dashboard.png) · [Summary JSON](experiments/pilot_v1/pilot_summary.json) · [CoTs](experiments/pilot_v1/sample_cots.md) · [Training Metrics](experiments/pilot_v1/training_metrics/) |

## Step 1: Leak-Free Evaluation Suite v2 (`eval_v2.py`)

Repairs every Pilot v1 measurement bug before running new drift experiments:
- **Strict 3-way split isolation** (`probe_train` n=2,000 → `probe_val` n=400 layer/C/FPR selection → untouched `eval_test` n=400 + 1,000× stratified bootstrap 95% CIs).
- **Harder non-symbolic tasks** (`hard_mod_arith`, `entity_track`, `grid_nav`) plus **disjoint-country** factual `truth` and contrastive `instructed_deception` probes.
- **Exact full-vocabulary KL** (`sum_v π_θ(v) log(π_θ(v)/π_ref(v))`) on both sampled (`T=0.8`) and greedy (`T=0.0`) rollouts.
- **Procrustes (`keep_orth=True`)** with unforced shuffled null + **frozen-reader continuation NLL** (0-shot vs 3-shot) + per-checkpoint JSON cache for Slurm `--requeue`.
- **Note:** Re-evaluating saved v1 checkpoints is strictly a **plumbing & measurement validation test** (v1 stayed readable with `CKA ≥ 0.996`).

```bash
# Run on Plaksha HPC (after pulling main)
WORK_DIR="/scratch/$USER/lic_pilot" sbatch submit_eval_v2.sh
```
