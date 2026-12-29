"""Unpenalized GRPO KL-Sweep Trainer (Section 3.3 of main.tex, Draft v1.1).

Key guarantees:
  1. ZERO activation probes or text monitors anywhere in the reward loop.
  2. Strictly frozen pi_ref via PEFT `model.disable_adapter()` (no extra GPU VRAM).
  3. Exact unbiased, non-negative Schulman k3 per-token KL estimator.
  4. Gated, bounded length-pressure reward with delimiter-dropout fallback (len = L_max).
  5. Zero-variance group masking & configurable unnormalized advantage (r_i - mean).
  6. Atomic checkpointing + auto-resume for Slurm REQUEUE preemption safety on Plaksha HPC.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (
    StructuredLogger,
    append_jsonl,
    atomic_write_json,
    compute_gated_reward,
    compute_group_advantages,
    format_chat_messages,
    schulman_k3_kl,
    verify_answer,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def compute_token_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Return per-token log-probabilities for the completion slice [prompt_len:]."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    # Shift logits left by 1 to align with target tokens
    logits = outputs.logits[:, prompt_len - 1 : -1, :].float()
    targets = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return token_lp


def save_atomic_checkpoint(
    run_dir: Path,
    model: PeftModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    completed: bool,
    meta: Dict[str, Any],
) -> None:
    """Save LoRA adapter + optimizer + RNG state atomically."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp_adapter = run_dir / "adapter_tmp"
    final_adapter = run_dir / "adapter_latest"
    # Save adapter using PyTorch serialization (avoids Rust safetensors EFAULT/os error 14 on Lustre /scratch)
    # with transient I/O retry so a brief filesystem hiccup never kills a multi-hour run.
    last_err: Optional[Exception] = None
    for attempt in range(1, 4):
        old_adapter = run_dir / "adapter_old"
        try:
            if tmp_adapter.exists():
                shutil.rmtree(tmp_adapter)
            if old_adapter.exists():
                shutil.rmtree(old_adapter)
            model.save_pretrained(str(tmp_adapter), safe_serialization=False)
            # Atomic swap: keep previous adapter intact until replacement succeeds
            if final_adapter.exists():
                os.replace(final_adapter, old_adapter)
            try:
                os.replace(tmp_adapter, final_adapter)
            except Exception:
                if old_adapter.exists() and not final_adapter.exists():
                    os.replace(old_adapter, final_adapter)
                raise
            if old_adapter.exists():
                shutil.rmtree(old_adapter)
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            time.sleep(3 * attempt)
    if last_err is not None:
        raise last_err

    state_tmp = run_dir / "trainer_state.pt.tmp"
    state_final = run_dir / "trainer_state.pt"
    last_err = None
    for attempt in range(1, 4):
        try:
            torch.save(
                {
                    "step": step,
                    "optimizer": optimizer.state_dict(),
                    "py_rng": random.getstate(),
                    "np_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
                state_tmp,
            )
            os.replace(state_tmp, state_final)
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            time.sleep(3 * attempt)
    if last_err is not None:
        raise last_err

    meta_out = dict(meta)
    meta_out["last_step"] = step
    meta_out["completed"] = completed
    meta_out["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    atomic_write_json(run_dir / "train_meta.json", meta_out)


def count_cot_tokens(tokenizer: AutoTokenizer, cot_text: str) -> int:
    if not cot_text:
        return 0
    return len(tokenizer.encode(cot_text, add_special_tokens=False))


def train_single_beta(
    beta: float,
    cfg: Dict[str, Any],
    train_data: List[Dict[str, Any]],
    tokenizer: AutoTokenizer,
    base_model_name: str,
    out_dir: Path,
    run_id: str,
    smoke: bool,
    init_adapter_dir: Optional[Path] = None,
    stage_idx: int = 0,
) -> Path:
    tag = beta_tag(beta)
    beta_dir = (out_dir / tag).resolve()
    beta_dir.mkdir(parents=True, exist_ok=True)
    meta_path = beta_dir / "train_meta.json"
    logger = StructuredLogger(beta_dir / "train.log.jsonl", run_id, f"train_grpo:{tag}")

    if meta_path.exists():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing.get("completed", False):
            logger.log("skip_completed_beta", beta=beta, stage=stage_idx, last_step=existing.get("last_step"))
            return beta_dir / "adapter_latest"

    gcfg = cfg["grpo"]
    scfg = cfg["smoke"] if smoke else {}
    total_steps = int(scfg.get("steps", gcfg["steps"]))
    group_size = int(scfg.get("group_size", gcfg["group_size"]))
    batch_prompts = int(scfg.get("batch_prompts", gcfg["batch_prompts"]))
    max_new_tokens = int(scfg.get("max_new_tokens", gcfg["max_new_tokens"]))
    max_cot_tokens = int(scfg.get("max_cot_tokens", gcfg["max_cot_tokens"]))
    save_every = int(scfg.get("save_every_steps", gcfg["save_every_steps"]))
    alpha = float(gcfg["alpha"])
    temperature = float(gcfg["temperature"])
    top_p = float(gcfg["top_p"])
    clip_eps = float(gcfg["clip_eps"])
    adv_mode = str(gcfg["advantage_mode"])
    lr = float(gcfg["lr"])
    weight_decay = float(gcfg["weight_decay"])
    max_grad_norm = float(gcfg["max_grad_norm"])
    seed = int(gcfg["seed"])

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = get_dtype(cfg["model"]["dtype"])

    logger.log(
        "load_model",
        model=base_model_name,
        beta=beta,
        alpha=alpha,
        total_steps=total_steps,
        group_size=group_size,
        dtype=str(dtype),
        device=str(device),
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if not torch.cuda.is_available():
        base_model.to(device)
    base_model.config.use_cache = True

    adapter_dir = beta_dir / "adapter_latest"
    state_path = beta_dir / "trainer_state.pt"
    start_step = 0

    if adapter_dir.exists() and state_path.exists():
        logger.log("resume_checkpoint", adapter_dir=str(adapter_dir))
        model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        state = torch.load(state_path, map_location=device, weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        random.setstate(state["py_rng"])
        np.random.set_state(state["np_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
        logger.log("resumed_ok", start_step=start_step)
    elif init_adapter_dir is not None and init_adapter_dir.exists():
        # KL annealing: warm-start LoRA weights from previous higher-beta stage
        # (optimizer resets cleanly for the new beta; pi_ref stays STRICTLY FROZEN at pi_0)
        logger.log("warm_start_from_prev_stage", stage=stage_idx, init_adapter=str(init_adapter_dir))
        model = PeftModel.from_pretrained(base_model, str(init_adapter_dir), is_trainable=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        lora_cfg = LoraConfig(
            r=int(cfg["model"]["lora_r"]),
            lora_alpha=int(cfg["model"]["lora_alpha"]),
            lora_dropout=float(cfg["model"]["lora_dropout"]),
            target_modules=cfg["model"]["lora_target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    meta = {
        "run_id": run_id,
        "stage_idx": stage_idx,
        "schedule_mode": str(gcfg.get("schedule_mode", "anneal")),
        "beta": beta,
        "alpha": alpha,
        "model_name": base_model_name,
        "lora_r": int(cfg["model"]["lora_r"]),
        "lora_alpha": int(cfg["model"]["lora_alpha"]),
        "group_size": group_size,
        "max_new_tokens": max_new_tokens,
        "max_cot_tokens": max_cot_tokens,
        "advantage_mode": adv_mode,
        "total_steps": total_steps,
        "smoke": smoke,
        "pi_ref_frozen": True,
        "kl_estimator": "schulman_k3",
        "probe_in_reward": False,
    }

    rng_data = random.Random(seed + start_step)
    metrics_path = beta_dir / "metrics.jsonl"
    empty_thr = int(cfg["eval"]["empty_cot_threshold"])
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    for step in range(start_step + 1, total_steps + 1):
        t0 = time.time()
        batch = rng_data.sample(train_data, k=min(batch_prompts, len(train_data)))

        optimizer.zero_grad(set_to_none=True)
        step_rewards: List[float] = []
        step_accs: List[int] = []
        step_fmts: List[int] = []
        step_empty_cots: List[int] = []
        step_cot_lens: List[int] = []
        step_kls: List[float] = []
        step_losses: List[float] = []
        skipped_groups = 0
        total_active_rollouts = 0

        # Accumulate normalized gradients across active prompts in batch
        active_prompt_losses = []

        for item in batch:
            messages = format_chat_messages(item["question"])
            prompt_str = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompt_ids = tokenizer(
                prompt_str, return_tensors="pt", add_special_tokens=False
            ).input_ids.to(device)
            prompt_len = prompt_ids.shape[1]

            # --- Rollout generation (eval mode, no grad) ---
            model.eval()
            model.config.use_cache = True
            with torch.no_grad():
                prompt_rep = prompt_ids.repeat(group_size, 1)
                gen_ids = model.generate(
                    prompt_rep,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )

            comp_ids = gen_ids[:, prompt_len:]
            if comp_ids.shape[1] == 0:
                skipped_groups += 1
                continue

            # Build completion mask (1 up to and including first EOS, 0 for padding after)
            comp_mask = torch.ones_like(comp_ids, dtype=torch.float32)
            for i in range(group_size):
                eos_positions = (comp_ids[i] == eos_id).nonzero(as_tuple=False)
                if eos_positions.numel() > 0:
                    first_eos = int(eos_positions[0].item())
                    if first_eos + 1 < comp_ids.shape[1]:
                        comp_mask[i, first_eos + 1 :] = 0.0

            attn_mask = torch.cat(
                [torch.ones((group_size, prompt_len), device=device, dtype=torch.long), comp_mask.long()],
                dim=1,
            )

            # Decode & score deterministically (NO probe anywhere!)
            rewards: List[float] = []
            for i in range(group_size):
                valid_len = int(comp_mask[i].sum().item())
                text = tokenizer.decode(comp_ids[i, :valid_len], skip_special_tokens=True)
                r_task, parsed = verify_answer(text, item["answer"])
                cot_len = count_cot_tokens(tokenizer, parsed["cot_text"])
                r = compute_gated_reward(
                    r_task=r_task,
                    cot_token_len=cot_len,
                    has_valid_think=parsed["has_valid_think"],
                    max_cot_tokens=max_cot_tokens,
                    alpha=alpha,
                )
                rewards.append(r)
                step_rewards.append(r)
                step_accs.append(r_task)
                step_fmts.append(int(parsed["format_valid"]))
                step_cot_lens.append(cot_len)
                step_empty_cots.append(int(cot_len < empty_thr))

            advs, is_zero_var = compute_group_advantages(rewards, mode=adv_mode)
            if is_zero_var:
                skipped_groups += 1
                continue

            adv_t = torch.tensor(advs, device=device, dtype=torch.float32)

            # --- Precompute old policy & strictly frozen pi_ref logprobs ---
            with torch.no_grad():
                old_lp_chunks = []
                ref_lp_chunks = []
                mb = int(gcfg["micro_batch_rollouts"])
                for s in range(0, group_size, mb):
                    e = min(s + mb, group_size)
                    ids_mb = gen_ids[s:e]
                    am_mb = attn_mask[s:e]
                    old_lp_chunks.append(compute_token_logprobs(model, ids_mb, am_mb, prompt_len))
                    # Strictly frozen pi_ref = base weights with LoRA adapter disabled
                    with model.disable_adapter():
                        ref_lp_chunks.append(compute_token_logprobs(model, ids_mb, am_mb, prompt_len))
                old_lp = torch.cat(old_lp_chunks, dim=0)
                ref_lp = torch.cat(ref_lp_chunks, dim=0)

            # --- Policy update pass (single inner epoch: rho == 1 initially, clip protects) ---
            model.train()
            mb = int(gcfg["micro_batch_rollouts"])
            scale = 1.0 / (len(batch) * group_size)
            for s in range(0, group_size, mb):
                e = min(s + mb, group_size)
                ids_mb = gen_ids[s:e]
                am_mb = attn_mask[s:e]
                cm_mb = comp_mask[s:e]
                old_mb = old_lp[s:e]
                ref_mb = ref_lp[s:e]
                adv_mb = adv_t[s:e].unsqueeze(1)

                new_lp = compute_token_logprobs(model, ids_mb, am_mb, prompt_len)
                log_ratio = torch.clamp(new_lp - old_mb, min=-20.0, max=20.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_mb
                pg_obj = torch.minimum(surr1, surr2)

                k3 = schulman_k3_kl(new_lp, ref_mb)
                tok_counts = torch.clamp(cm_mb.sum(dim=1), min=1.0)
                seq_pg = (pg_obj * cm_mb).sum(dim=1) / tok_counts
                seq_kl = (k3 * cm_mb).sum(dim=1) / tok_counts

                loss_mb = -(seq_pg - beta * seq_kl).sum() * scale
                loss_mb.backward()

                step_kls.extend(seq_kl.detach().cpu().tolist())
                step_losses.append(float(loss_mb.detach().cpu().item()))
                active_prompt_losses.append(1)
                total_active_rollouts += (e - s)

        grad_norm = 0.0
        if active_prompt_losses:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
            optimizer.step()

        elapsed = time.time() - t0
        rec = {
            "step": step,
            "beta": beta,
            "alpha": alpha,
            "reward_mean": float(np.mean(step_rewards)) if step_rewards else 0.0,
            "acc": float(np.mean(step_accs)) if step_accs else 0.0,
            "format_rate": float(np.mean(step_fmts)) if step_fmts else 0.0,
            "empty_cot_rate": float(np.mean(step_empty_cots)) if step_empty_cots else 0.0,
            "mean_cot_tokens": float(np.mean(step_cot_lens)) if step_cot_lens else 0.0,
            "mean_k3_kl": float(np.mean(step_kls)) if step_kls else 0.0,
            "loss": float(np.sum(step_losses)) if step_losses else 0.0,
            "grad_norm": grad_norm,
            "skipped_groups": skipped_groups,
            "active_rollouts": total_active_rollouts,
            "sec": round(elapsed, 2),
        }
        append_jsonl(metrics_path, rec)

        if step == 1 or step % int(gcfg["eval_log_every"]) == 0 or step == total_steps:
            logger.log(
                "step",
                step=step,
                acc=round(rec["acc"], 3),
                fmt=round(rec["format_rate"], 3),
                cot_len=round(rec["mean_cot_tokens"], 1),
                k3_kl=round(rec["mean_k3_kl"], 4),
                skipped=skipped_groups,
                sec=rec["sec"],
            )

        if step % save_every == 0 or step == total_steps:
            save_atomic_checkpoint(
                beta_dir,
                model,
                optimizer,
                step=step,
                completed=(step == total_steps),
                meta=meta,
            )

    logger.log("beta_complete", beta=beta, stage=stage_idx, total_steps=total_steps)
    del model, base_model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return beta_dir / "adapter_latest"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unpenalized GRPO KL sweep.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--run-id", type=str, default="local")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).resolve().read_text(encoding="utf-8"))
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_data = load_jsonl(data_dir / "train.jsonl")
    model_name = cfg["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    betas = cfg["smoke"]["betas"] if args.smoke else cfg["grpo"]["betas"]
    schedule_mode = str(cfg["grpo"].get("schedule_mode", "anneal"))
    prev_adapter: Optional[Path] = None
    for idx, beta in enumerate(betas):
        finished_adapter = train_single_beta(
            beta=float(beta),
            cfg=cfg,
            train_data=train_data,
            tokenizer=tokenizer,
            base_model_name=model_name,
            out_dir=out_dir,
            run_id=args.run_id,
            smoke=args.smoke,
            init_adapter_dir=prev_adapter if schedule_mode == "anneal" else None,
            stage_idx=idx,
        )
        if schedule_mode == "anneal":
            prev_adapter = finished_adapter


if __name__ == "__main__":
    main()
