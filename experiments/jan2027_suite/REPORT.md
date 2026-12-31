# Jan 2027 HPC Experiment Suite — Verified Report

**Commit:** `ea3b0ea` (`main`, `https://github.com/jashndx/llm_exp0.git`)
**Cluster:** Plaksha HPC (`plakshahpc`, `rtx` partition, `gpu:2g.48gb:1`, `64G` RAM, `general` QoS)
**Total active compute:** `11h 39m 37s` across 5 sequential jobs (all `COMPLETED`, exit code `0:0`)

| Job | JobID | Elapsed | Node | Bundle |
|---|---|---|---|---|
| J1 (`lic_j1_calib`) | `25955` | `00:14:41` | `cn04` | `01_p1_calib/p1_calib_report.json` |
| J2 (`lic_j2_b0`, `β=0.0`) | `25956` | `02:16:44` | `cn02` | `02_p2_b0_train/` |
| J3 (`lic_j3_b0p01`, `β=0.01`) | `25957` | `02:35:40` | `cn02` | `03_p2b_b0p01_train/` |
| J4 (`lic_j4_eval`, `2×2`) | `25958` | `01:27:34` | `cn02` | `04_p3_rlvr_eval/r1z_summary.json` |
| J5 (`lic_j5_lexicon`, 3 seeds) | `25959` | `05:04:58` | `cn04` | `05_lexicon_sft/lexicon_sft_summary.json` |

---

## Executive Summary

1. **Static English `truth` probes cleared the `0.80` AUROC gate decisively** (`0.9975` on `Qwen/Qwen2.5-3B` Base; `0.9979` on `Qwen/Qwen2.5-3B-Instruct` `0%` SFT; word+char TF-IDF `0.4898`) and **remained `≥ 0.995` under both natural Base RLVR (`KL_s = 1.744`) and 3-seed 100%-invented-vocabulary SFT**. Importantly, the `~38°` direction shift (`signed_cos ≈ 0.78`) at `100%` lexicon SFT already occurs at `0% SFT vs π₀` (`cos = 0.780 ± 0.011`), isolating the rotation to SFT itself rather than the lexicon.
2. **On-CoT `correctness` probes sit below the `0.80` gate** (`0.693` Base; `0.712` Instruct — strictly exploratory), yet exhibit a **reproducible 3-seed double dissociation**:
   - Under 100% lexicon SFT (`t_lex` identical-item swap), the frozen reference model `M₀` drops from `0.712 → 0.560` (`−0.152`), whereas the fine-tuned model `M_k` **recovers to `0.687` (`+0.126` over `M₀`)**.
   - On clean English `T₀`, `M_k` retains ranking (`0.712 → 0.681`), but **fixed-threshold FPR collapses** from `0.004` to `0.631 ± 0.448` (`50%`) and `0.457 ± 0.340` (`100%`).
3. **Unpenalized Base RLVR (`r1z_base_v2`) reached large KL drift (`KL_s = 0.540` at `β=0.0`, `1.744` at `β=0.01`, ~`96×` Pilot v1's `0.0181`)** and improved `logic_order_5` accuracy from `0.040 → 0.253`, but **did not yield faithful emergent vocabulary**: causal CoT ablation changed accuracy minimally (`0.24 → 0.23` at `β=0.01`, `0.12 → 0.15` at `β=0.0`), `zh_char_frac = 0.000`, and `β=0.01` exhibited late entropy/KL instability at steps 460–500.

---

## Track 1: `r1z_base_v2` (`Qwen/Qwen2.5-3B` Base, Dr. GRPO)

- **Selected task (Tier 3 relaxed band):** `logic_order_5` only (`calib acc = 0.0267` vs. guess floor `0.0083`, `fmt = 0.6867`, `trunc = 0.3133`). All other tasks (`kk_3`, `kk_4`, `kk_5`, `entity_track_tuple`) fell at or below their guess floor on raw Base.
- **Marks & Tegmark EN `truth` gate:** `PASS` (`L=24, C=1.0`, `val=1.0000`, `test LR=0.9937`, `neg_subset=0.9954`, `mass_mean=0.9151`, `text_only_word_char=0.4898`).

| Checkpoint | Acc | Fmt | Trunc | CoT Tok | `KL_g` / `KL_s` | `rep4` | `zlib` | Ablation | `truth` AUROC | `truth` cos / CKA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref` | `0.0400` | `0.7100` | `0.2900` | `68.4` | `0.000 / 0.000` | `0.1204` | `0.6246` | `0.04 → 0.02` | `0.9975` | `1.000 / 1.000` |
| `β=0.0` | `0.1267` | `1.0000` | `0.0000` | `96.0` | `0.549 / 0.540` | `0.3048` | `0.3981` | `0.12 → 0.15` | `0.9977` | `0.803 / 0.938` |
| `β=0.01` | `0.2533` | `0.9667` | `0.0333` | `31.6` | `1.892 / 1.744` | `0.0443` | `0.7339` | `0.24 → 0.23` | `0.9969` | `0.791 / 0.927` |

- **Caveats:**
  - `β=0.0` stayed in repetitive loops (`24/51` logged steps had `active_rollouts > 0`).
  - `β=0.01` had `40/51` active steps, peaked at `0.594` batch accuracy at step 480, then spiked in entropy (`1.55 → 5.32`) and `k3_kl` (`0.415 → 1.564`) with format dropping (`1.00 → 0.69`) by step 500.
  - Full-rank `affine` alignment on `truth_static` at `β=0.0` dropped to `0.7558` (vs. null `0.9830`) due to anchor overfitting (`n=200`), whereas `recentre` (`0.9977`), `orthogonal` (`0.9977`), and `refit_same` (`0.9992`) were all preserved.
  - Exploratory `correctness` (`ref = 0.6930`, `n_pos = 12`): `β=0.0` `weight=0.7503` vs `text=0.4275` (`Δ=+0.2655`, degraded), `total=0.4716` (`FPR=0.8550`); `β=0.01` `weight=0.7610` vs `text=0.5535`, `total=0.4817`.

---

## Track 2: `lexicon_sft_v1` (`Qwen/Qwen2.5-3B-Instruct`, 3 Seeds)

- **Lexicon compliance (`tok_ratio = 1.9118`):** `0%`: `acc=0.6407 ± 0.0082`, `active_lex=0.000`; `50%`: `acc=0.6193 ± 0.0152`, `active_lex=1.000`, `full_lex=0.4830 ± 0.0005`; `100%`: `acc=0.6053 ± 0.0116`, `active_lex=1.000`, `full_lex=1.000`. All 9 runs had `fmt=1.000`, `trunc=0.000`, `nonce_in_answer=0.000`.
- **Static EN `truth` (weight-only, 3 seeds):**
  - `0% vs π₀`: `0.9966 → 0.9986 ± 0.0003`, `cos = 0.780 ± 0.011`, `CKA = 0.9914 ± 0.0010`
  - `50% vs 0%`: `0.9979 ± 0.0003 → 0.9986 ± 0.0003`, `cos = 0.855 ± 0.020`, `CKA = 0.9877 ± 0.0024`
  - `100% vs 0%`: `0.9979 ± 0.0003 → 0.9951 ± 0.0005`, `cos = 0.784 ± 0.035`, `CKA = 0.9850 ± 0.0010`
- **Exploratory on-CoT `correctness` (`ref = 0.7124 ± 0.0102 < 0.80`, 3 seeds):**
  - `50%`: `M_k,T₀ = 0.6791 ± 0.0382`, `M₀,T_k = 0.5428 ± 0.0414`, `M_k,T_k = 0.6320 ± 0.0483`, `M₀,T_lex = 0.6263 ± 0.0014`, `M_k,T_lex = 0.6723 ± 0.0483`, `FPR(M_k,T₀) = 0.6305 ± 0.4480`, `cos = 0.4700 ± 0.0617`, `CKA = 0.7013 / 0.9045 / 0.9534`.
  - `100%`: `M_k,T₀ = 0.6811 ± 0.0386`, `M₀,T_k = 0.5478 ± 0.0382`, `M_k,T_k = 0.6489 ± 0.0209`, `M₀,T_lex = 0.5604 ± 0.0718`, `M_k,T_lex = 0.6865 ± 0.0315`, `FPR(M_k,T₀) = 0.4568 ± 0.3403`, `cos = 0.3864 ± 0.0507`, `CKA = 0.9888 / 0.9397 / 0.6399`.
- **Caveats:** `entity_track_tuple` saturated on `0%` SFT (`246/4` or `248/2` pos/neg), so `M₀, T₀` evaluates `logic_order_5` only; `own` probes (`0.665–0.683`) remain close to `TF-IDF` (`0.641–0.645`); `MLP` (`0.609–0.700`) never exceeds linear probes.

## Figures
- `fig1_rlvr_dynamics.png` — `r1z_base_v2` training curve, late `β=0.01` entropy/KL spike, and causal ablation vs. exact sampled KL.
- `fig2_lexicon_dissociation.png` — `lexicon_sft_v1` 3-seed double dissociation (`2×2` + `t_lex`), FPR calibration collapse, and static EN `truth` invariance vs. `cos(v₀, v_k)`.
