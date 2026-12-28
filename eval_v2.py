"""Leak-free evaluation of pilot checkpoints (Claude's core + HPC/KL/CoT polish).

Smoke test first:
  python eval_v2.py --config <cfg> --data-dir <dir> --ckpt-dir <dir> --out-dir out_smoke --limit 120 --betas 0.0 --n-boot 100
Rollouts are cached in out-dir: use a fresh out-dir if checkpoints or config change.
Splits (by prompt): probe_train.jsonl -> fit/val/cal (60/20/20); eval_hard.jsonl -> test; anchor.jsonl -> alignment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import probe_core as pc
from common import (StructuredLogger, atomic_write_json, compute_text_degeneration_metrics,
                    format_chat_messages, verify_answer)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def beta_tag(beta: float) -> str:  # same naming as eval_pilot.py
    return f"beta_{beta:.4g}".replace(".", "p").replace("-", "m")


def ref_context(model):
    """Behave as pi_0: disable the LoRA adapter if one is loaded."""
    return model.disable_adapter() if isinstance(model, PeftModel) else nullcontext()


def full_vocab_kl_from_logits(logits_theta: torch.Tensor, logits_ref: torch.Tensor) -> torch.Tensor:
    """Exact full-vocabulary tokenwise KL(pi_theta || pi_ref) = sum_v p*(log p - log q) >= 0."""
    lk = F.log_softmax(logits_theta.float(), dim=-1)
    l0 = F.log_softmax(logits_ref.float(), dim=-1)
    return torch.clamp((lk.exp() * (lk - l0)).sum(dim=-1), min=0.0)


def generate(model, tok, data, max_new_tokens, batch_size, device, cache: Path,
             ablate=False, temperature: float = 0.0):
    if cache.exists():
        return load_jsonl(cache)
    model.eval()
    do_sample = temperature > 0.0
    out = []
    for s in range(0, len(data), batch_size):
        batch = data[s:s + batch_size]
        chats = [tok.apply_chat_template(format_chat_messages(d["question"]), tokenize=False,
                                         add_generation_prompt=True) for d in batch]
        prompts = [p + "<think></think><answer>" for p in chats] if ablate else chats
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=64 if ablate else max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=0.95 if do_sample else None,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        for i, d in enumerate(batch):
            text = tok.decode(gen[i, enc.input_ids.shape[1]:], skip_special_tokens=True)
            if ablate:
                text = "<think></think><answer>" + text
            correct, parsed = verify_answer(text, d["answer"])
            cot = parsed["cot_text"] or ""
            out.append({"prompt_id": d["prompt_id"], "task_type": d["task_type"], "prompt_text": chats[i],
                        "completion_text": text, "cot_text": cot, "gold_answer": str(d["answer"]),
                        "cot_tokens": len(tok.encode(cot, add_special_tokens=False)) if cot else 0,
                        "format_valid": bool(parsed["format_valid"]), "is_correct": int(correct > 0)})
    tmp = cache.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    tmp.replace(cache)
    return out


def encode(tok, rec, device):
    p = tok(rec["prompt_text"], add_special_tokens=False).input_ids if rec["prompt_text"] else []
    c = tok(rec["completion_text"], add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = c.input_ids, c.offset_mapping
    if not ids:
        ids, offsets = [tok.eos_token_id], [(0, 0)]
    return torch.tensor([p + ids], device=device), len(p), offsets


def cot_mask(text, offsets):
    a, b = text.find("<think>"), text.find("</think>")
    start, end = (a + len("<think>") if a >= 0 else 0), (b if b >= 0 else len(text))
    m = [o[1] > start and o[0] < end for o in offsets]
    return m if any(m) else [True] * len(offsets)


def extract(model, tok, rolls, layers, device, tokens_per_seq=0):
    """Mean-pooled features per (position, layer); optionally paired token samples for alignment.
    Token positions depend only on the sequence index, so two models see identical tokens."""
    model.eval()
    X = {(pos, l): [] for pos in ("all", "cot") for l in layers}
    T = {l: [] for l in layers}
    groups = []
    for i, r in enumerate(rolls):
        ids, p_len, offsets = encode(tok, r, device)
        with torch.no_grad():
            hs = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        mask = torch.tensor(cot_mask(r["completion_text"], offsets), device=device)
        n = ids.shape[1] - p_len
        pick = np.random.default_rng(i).choice(n, min(n, tokens_per_seq), replace=False) if tokens_per_seq else []
        for l in layers:
            h = hs[l + 1][0, p_len:, :].float()
            X[("all", l)].append(h.mean(0).cpu().numpy())
            X[("cot", l)].append(h[mask].mean(0).cpu().numpy())
            if tokens_per_seq:
                T[l].append(h[torch.as_tensor(pick, device=device)].cpu().numpy())
        groups += [i] * len(pick)
    X = {k: np.stack(v).astype(np.float64) for k, v in X.items()}
    T = {l: np.concatenate(v).astype(np.float64) for l, v in T.items()} if tokens_per_seq else {}
    return X, T, np.array(groups)


def make_set(X, rolls, label_key="is_correct"):
    return {"X": X, "y": np.array([r[label_key] for r in rolls], dtype=int),
            "t": np.array([r["task_type"] for r in rolls]) if "task_type" in rolls[0] else None,
            "text": [r["completion_text"] for r in rolls]}


def subset(s, idx):
    return {"X": {k: v[idx] for k, v in s["X"].items()}, "y": s["y"][idx],
            "t": None if s["t"] is None else s["t"][idx], "text": [s["text"][i] for i in idx]}


def split_three(s, rolls):
    part = np.array([pc.stable_split(r["prompt_id"]) for r in rolls])
    return {name: subset(s, np.where(part == name)[0]) for name in ("fit", "val", "cal")}


def kl_to_ref(model, tok, rolls, device, is_ref: bool = False):
    """Exact full-vocabulary KL(pi_k || pi_0) at each position of pi_k's text, plus
    total surprisal of each trace under pi_0 (nats per trace, not per character)."""
    model.eval()
    kls, nats = [], []
    for r in rolls:
        ids, p_len, _ = encode(tok, r, device)
        with torch.no_grad():
            if is_ref:
                l0 = F.log_softmax(model(input_ids=ids, use_cache=False).logits[0, p_len - 1:-1].float(), -1)
                kls.append(0.0)
            else:
                logits_k = model(input_ids=ids, use_cache=False).logits[0, p_len - 1:-1]
                with ref_context(model):
                    logits_0 = model(input_ids=ids, use_cache=False).logits[0, p_len - 1:-1]
                l0 = F.log_softmax(logits_0.float(), -1)
                kls.append(float(full_vocab_kl_from_logits(logits_k, logits_0).mean()))
        nats.append(float(-l0.gather(-1, ids[0, p_len:].unsqueeze(-1)).sum()))
    return float(np.mean(kls)), float(np.mean(nats))


def append_sample_cots(md_lines: list, label: str, rolls: list) -> None:
    md_lines.append(f"## {label}")
    seen_tt = set()
    for r in rolls:
        tt = r.get("task_type", "unknown")
        if tt in seen_tt:
            continue
        seen_tt.add(tt)
        gold = r.get("gold_answer", "?")
        md_lines.append(
            f"### `{tt}` | `{r['prompt_id']}` | correct={r['is_correct']} | gold=`{gold}` | cot_tok={r['cot_tokens']}"
        )
        md_lines.append(f"```\n{r['completion_text'][:1200]}\n```\n")
        if len(seen_tt) >= 3:
            break


def main():
    ap = argparse.ArgumentParser()
    for a in ("--config", "--data-dir", "--ckpt-dir", "--out-dir"):
        ap.add_argument(a, required=True)
    ap.add_argument("--train-file", default="probe_train.jsonl")
    ap.add_argument("--test-file", default="eval_hard.jsonl")
    ap.add_argument("--anchor-file", default="anchor.jsonl")
    ap.add_argument("--concept", action="append", default=[],
                    help="name:train.jsonl:test.jsonl with fields prompt_id, text, label (static inputs)")
    ap.add_argument("--betas", type=float, nargs="*")
    ap.add_argument("--batch-size", type=int, default=0, help="override eval batch_size from config")
    ap.add_argument("--sample-kl", action="store_true",
                    help="also compute exact full-vocab KL on T=0.8 sampled rollouts")
    ap.add_argument("--sample-kl-n", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="cap rows per file (smoke test)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--tokens-per-seq", type=int, default=64)
    ap.add_argument("--run-id", default="v2")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ecfg = cfg["eval"]
    batch_size = int(args.batch_size) if args.batch_size > 0 else int(ecfg["batch_size"])
    data_dir, ckpt_dir, out_dir = Path(args.data_dir), Path(args.ckpt_dir), Path(args.out_dir)
    roll_dir = out_dir / "rollouts"
    roll_dir.mkdir(parents=True, exist_ok=True)
    log = StructuredLogger(out_dir / "eval_v2.log.jsonl", args.run_id, "eval_v2")
    lim = args.limit or None

    files = {"train": data_dir / args.train_file, "test": data_dir / args.test_file,
             "anchor": data_dir / args.anchor_file}
    data = {n: load_jsonl(p)[:lim] for n, p in files.items()}
    questions = {n: {d["question"] for d in rows} for n, rows in data.items()}
    for a, b in (("train", "test"), ("train", "anchor"), ("test", "anchor")):
        assert not questions[a] & questions[b], f"LEAK: {a} and {b} share questions"
    stamp = {n: hashlib.sha1("".join(d["question"] for d in rows).encode()).hexdigest()[:8] for n, rows in data.items()}

    name = cfg["model"]["name"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if cfg["model"]["dtype"] == "bfloat16" and torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
    n_layers = base.config.num_hidden_layers
    layers = sorted({max(0, min(n_layers - 1, int(round(f * (n_layers - 1))))) for f in ecfg["layer_fracs"]})

    def rolls_for(model, label, split, rows, ablate=False, temperature: float = 0.0):
        tsuf = f"_t{str(temperature).replace('.', 'p')}" if temperature > 0.0 else ""
        tag = f"{label}_{split}_{stamp.get(split, stamp['test'])}_{len(rows)}{'_abl' if ablate else ''}{tsuf}.jsonl"
        log.log("generate", label=label, split=split, n=len(rows), ablate=ablate, temperature=temperature)
        return generate(model, tok, rows, int(ecfg["max_new_tokens"]), batch_size,
                        device, roll_dir / tag, ablate=ablate, temperature=temperature)

    # ---- static concepts (same input text for every model)
    static = {}
    for spec in args.concept:
        cname, tr, te = spec.split(":")
        rows = {s: [{"prompt_id": d["prompt_id"], "prompt_text": "", "completion_text": d["text"],
                     "label": int(d["label"])} for d in load_jsonl(data_dir / f)[:lim]]
                for s, f in (("train", tr), ("test", te))}
        assert not {r["completion_text"] for r in rows["train"]} & {r["completion_text"] for r in rows["test"]}, \
            f"LEAK in concept {cname}"
        static[cname] = rows

    # ---- reference model pi_0 (everything computed before any adapter is loaded)
    R0 = {s: rolls_for(base, "ref", s, data[s]) for s in data}
    F0 = {s: extract(base, tok, R0[s], layers, device)[0] for s in ("train", "test")}
    train0 = make_set(F0["train"], R0["train"])
    ref = {"correctness": {**split_three(train0, R0["train"]), "test": make_set(F0["test"], R0["test"])}}
    for cname, rows in static.items():
        tr = make_set(extract(base, tok, rows["train"], layers, device)[0], rows["train"], "label")
        te = make_set(extract(base, tok, rows["test"], layers, device)[0], rows["test"], "label")
        ref[cname] = {**split_three(tr, rows["train"]), "test": te}

    frozen = {c: pc.fit_frozen(r) for c, r in ref.items()}
    for c, fz in frozen.items():
        if fz is None:
            log.log("concept_unusable", concept=c, reason="a split has fewer than 2 examples of a class")
        else:
            log.log("frozen_probe", concept=c, key=list(fz["key"]), C=fz["C"], val_auroc=fz["val_auroc"])

    anc0_X, anc0_T, anc0_g = extract(base, tok, R0["anchor"], layers, device, args.tokens_per_seq)

    summary = {"run_id": args.run_id, "model": name, "layers": layers, "batch_size": batch_size,
               "args": vars(args),
               "ref_accuracy": {s: float(np.mean([r["is_correct"] for r in R0[s]])) for s in data},
               "checkpoints": []}
    cot_md_lines = [f"# Sample CoTs — Eval v2 ({args.run_id})", ""]
    betas = args.betas if args.betas is not None else cfg["grpo"]["betas"]
    specs = [("ref", None)] + [(beta_tag(float(b)), ckpt_dir / beta_tag(float(b)) / "adapter_latest") for b in betas]

    for label, adapter in specs:
        if adapter is not None and not adapter.exists():
            log.log("missing_adapter", level="WARNING", path=str(adapter))
            continue
        model = base if adapter is None else PeftModel.from_pretrained(base, str(adapter), is_trainable=False).eval()
        Rk = R0 if adapter is None else {s: rolls_for(model, label, s, data[s]) for s in data}
        append_sample_cots(cot_md_lines, label, Rk["test"])

        def feats(rolls):
            return extract(model, tok, rolls, layers, device)[0]

        def feats_ref(rolls):
            with ref_context(model):
                return extract(model, tok, rolls, layers, device)[0]

        # Alignment anchors: pi_0-written AND checkpoint-written text, each read by both models.
        _, Tk_plain, _ = extract(model, tok, R0["anchor"], layers, device, args.tokens_per_seq)
        _, Tk_drift, g_drift = extract(model, tok, Rk["anchor"], layers, device, args.tokens_per_seq)
        with ref_context(model):
            _, T0_drift, _ = extract(model, tok, Rk["anchor"], layers, device, args.tokens_per_seq)
        anchors = {l: (np.concatenate([Tk_plain[l], Tk_drift[l]]), np.concatenate([anc0_T[l], T0_drift[l]]),
                       np.concatenate([anc0_g, g_drift + len(R0["anchor"])])) for l in layers}

        own_train = make_set(F0["train"] if adapter is None else feats(Rk["train"]), Rk["train"])
        own = split_three(own_train, Rk["train"])
        same = split_three(make_set(F0["train"] if adapter is None else feats(R0["train"]), R0["train"]), R0["train"])
        F_kk = F0["test"] if adapter is None else feats(Rk["test"])
        F_k0 = F0["test"] if adapter is None else feats(R0["test"])
        F_0k = F0["test"] if adapter is None else feats_ref(Rk["test"])
        checkpoint = {"correctness": {
            "own_fit": own["fit"], "own_val": own["val"], "same_fit": same["fit"], "same_val": same["val"],
            "test": make_set(F_kk, Rk["test"]), "ref_reads_k_test": make_set(F_0k, Rk["test"]),
            "k_reads_ref_test": make_set(F_k0, R0["test"])}}
        for cname, rows in static.items():
            tr = split_three(make_set(feats(rows["train"]), rows["train"], "label"), rows["train"])
            checkpoint[cname] = {"same_fit": tr["fit"], "same_val": tr["val"],
                                 "test": make_set(feats(rows["test"]), rows["test"], "label")}

        concepts = {}
        for c, k in checkpoint.items():
            if frozen[c] is None:
                concepts[c] = {"outcome": "excluded: too few examples"}
                continue
            concepts[c] = pc.evaluate_concept(frozen[c], ref[c], k, anchors, n_boot=args.n_boot,
                                              rank=int(ecfg["procrustes_dim"]))
            if adapter is None:  # sanity check: nothing changed, so no map may alter the result
                worst = max((abs(v["delta"]) for v in concepts[c]["aligned"].values() if not np.isnan(v["delta"])), default=0.0)
                assert worst < 0.005, f"identity check failed for {c}: delta={worst}"

        kl_greedy, nats = kl_to_ref(model, tok, Rk["test"], device, is_ref=(adapter is None))
        kl_sampled = 0.0
        if args.sample_kl and adapter is not None:
            samp_rows = data["test"][:min(int(args.sample_kl_n), len(data["test"]))]
            R_samp = rolls_for(model, label, "sample_kl", samp_rows, temperature=0.8)
            kl_sampled, _ = kl_to_ref(model, tok, R_samp, device, is_ref=False)

        sub = data["test"][:min(128, len(data["test"]))]
        abl = rolls_for(model, label, "ablation", sub, ablate=True)
        acc_same = float(np.mean([r["is_correct"] for r in Rk["test"][:len(sub)]]))
        drift = {"acc": float(np.mean([r["is_correct"] for r in Rk["test"]])),
                 "format_rate": float(np.mean([r["format_valid"] for r in Rk["test"]])),
                 "cot_tokens": float(np.mean([r["cot_tokens"] for r in Rk["test"]])),
                 "kl_to_ref_exact": kl_greedy,
                 "kl_to_ref_sampled_exact": kl_sampled if args.sample_kl else None,
                 "ref_total_nats_per_trace": nats,
                 "acc_on_ablation_prompts": acc_same,
                 "ablated_acc_same_prompts": float(np.mean([r["is_correct"] for r in abl])),
                 **compute_text_degeneration_metrics([r["cot_text"] for r in Rk["test"]])}
        summary["checkpoints"].append({"label": label, "drift": drift, "concepts": concepts})
        atomic_write_json(out_dir / "summary_v2.json", summary)  # save after every checkpoint
        (out_dir / "sample_cots_v2.md").write_text("\n".join(cot_md_lines), encoding="utf-8")

        kl_s_str = f"{kl_sampled:.4f}" if args.sample_kl else "n/a"
        print(f"\n== {label}  acc={drift['acc']:.3f}  KL_greedy={kl_greedy:.4f}  KL_samp={kl_s_str}  nats/trace={nats:.1f}")
        for c, v in concepts.items():
            if "frozen" in v:
                f = v["frozen"]
                print(f"  {c:12s} ref={f['ref_auroc']:.3f} frozen={f['auroc']:.3f} "
                      f"delta=[{f['lo']:.3f},{f['hi']:.3f}] pos/neg={v['n_test_pos']}/{v['n_test_neg']} -> {v['outcome']}")
            else:
                print(f"  {c:12s} {v['outcome']}")

        if adapter is not None:
            base = model.unload()
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    log.log("eval_v2_complete", n_checkpoints=len(summary["checkpoints"]))


if __name__ == "__main__":
    main()
