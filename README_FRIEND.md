# Plaksha HPC Runbook — *Lost in Compression* Pilot (GitHub + `/scratch/$USER`)

Everything runs inside your **own** account with heavy files (`.venv`, `.hf_cache`, checkpoints, outputs, bundles) automatically stored under `/scratch/$USER/lic_pilot` (override anytime with `WORK_DIR=/scratch/<your_name>/lic_pilot`).

You do **not** need a Hugging Face token (`Qwen/Qwen2.5-3B-Instruct` is ungated/public).

## Step 1: Clone the repo on `/scratch/$USER` & check Slurm association
```bash
mkdir -p "/scratch/$USER/lic_pilot"
cd "/scratch/$USER/lic_pilot"
git clone <YOUR_PRIVATE_GITHUB_REPO_URL> repo
cd repo
sacctmgr show user "$USER" withassoc format=User,Account,Partition,QOS,DefaultQOS
```
*(Confirm `general` appears under `Account` and `QOS`. If you have `courses`/`course`, you can use that for higher priority.)*

## Step 2: One-time setup (login node with internet)
```bash
chmod +x env_setup.sh submit_slurm.sh
bash env_setup.sh
```
Creates `/scratch/$USER/lic_pilot/.venv`, installs PyTorch + Transformers + PEFT + sklearn, and pre-caches `Qwen/Qwen2.5-3B-Instruct` into `/scratch/$USER/lic_pilot/.hf_cache` (~6 GB) so compute nodes work offline.

## Step 3: Validate Slurm header + 5-minute smoke test
```bash
mkdir -p logs
sbatch --test-only submit_slurm.sh
sbatch --time=00:20:00 submit_slurm.sh --smoke
squeue --me --start
```
Confirm `/scratch/$USER/lic_pilot/results_bundle_pilot_smoke_v1.tar.gz` appears and `logs/slurm-<jobid>.err` has no traceback.

## Step 4: Submit the full pilot job (48 GB RTX slice, `cn02`)
```bash
sbatch submit_slurm.sh
```
- Uses `partition=rtx`, `gres=gpu:2g.48gb:1`, `account=general`, `qos=general`, 8 CPUs, 64G RAM, 8h limit (`--requeue` enabled).
- **Preemption-safe:** Saves atomic checkpoints every 10 steps to `/scratch/$USER/lic_pilot/outputs/pilot_full_v1/` and **auto-resumes** if requeued.
- **Fallback if `cn02` queue is full:** Switch `--gres=gpu:2g.48gb:1` → `--gres=gpu:1g.24gb:1` (`cn03` has 4× 24 GB slices) and set `micro_batch_rollouts: 2` in `configs/pilot.yaml`.

Monitoring:
```bash
squeue --me --start
tail -f logs/slurm-<jobid>.out
sacct -j <jobid> --format=JobID,State,Elapsed,AllocCPUS,ReqMem,MaxRSS,AllocTRES
```

## Step 5: Pull updates & retrieve results
Whenever you push fixes/tweaks to GitHub:
```bash
cd "/scratch/$USER/lic_pilot/repo" && git pull
```
When the job finishes, grab this one compact file (no model weights):
```text
/scratch/$USER/lic_pilot/results_bundle_pilot_full_v1.tar.gz
```
It contains `eval/pilot_summary.json`, `eval/pilot_dashboard.png`, `eval/sample_cots.md`, `eval/run_manifest.json`, and `checkpoints/beta_*/metrics.jsonl`.
