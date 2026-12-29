"""Does removing LaTeX alone lower the frozen probe on pi_0?  Same items, same labels, forward passes only.

  python rewrite_test.py --config <cfg> --rollouts <old out-dir>/rollouts --cap 512 --out rewrite_test.json
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

import probe_core as pc
from probe_core import latex_to_ascii
from eval_v2 import extract, is_truncated, load_jsonl, make_set, split_three

def one_file(folder: str, prefix: str) -> str:
    hits = sorted(glob.glob(str(Path(folder) / f"{prefix}_*.jsonl")))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one {prefix}_*.jsonl in {folder}, found {hits}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--cap", type=int, required=True, help="max_new_tokens used to make these rollouts")
    ap.add_argument("--out", default="rewrite_test.json")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    name = cfg["model"]["name"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if cfg["model"]["dtype"] == "bfloat16" and torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
    n_layers = model.config.num_hidden_layers
    layers = sorted({max(0, min(n_layers - 1, int(round(f * (n_layers - 1))))) for f in cfg["eval"]["layer_fracs"]})

    train = load_jsonl(one_file(a.rollouts, "ref_train"))
    test = load_jsonl(one_file(a.rollouts, "ref_test"))
    for r in train + test:
        r["hit_cap"] = is_truncated(r, tok, a.cap)
    rewritten = [{**r, "completion_text": latex_to_ascii(r["completion_text"])} for r in test]
    changed = np.array([x["completion_text"] != y["completion_text"] for x, y in zip(test, rewritten)])

    def as_set(rolls):
        return make_set(extract(model, tok, rolls, layers, device)[0], rolls)

    ref = split_three(as_set(train), train)
    frozen = pc.fit_frozen(ref)
    if frozen is None:
        raise SystemExit("could not fit the probe: a split lacks one class")
    orig, new = as_set(test), as_set(rewritten)
    s0 = pc.score(frozen["probe"], orig["X"][frozen["key"]])
    s1 = pc.score(frozen["probe"], new["X"][frozen["key"]])

    def block(mask):
        if mask.sum() < 20:
            return {"n": int(mask.sum()), "status": "too few"}
        y, t = orig["y"][mask], orig["t"][mask]
        res = pc.compare((y, s0[mask], t), (y, s1[mask], t), n_boot=a.n_boot)
        return {"n": int(mask.sum()), "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()), **res}

    done = ~orig["trunc"]
    thr = frozen["threshold"]
    out = {"probe": {"position": frozen["key"][0], "layer": frozen["key"][1], "C": frozen["C"]},
           "fraction_changed": float(changed.mean()),
           "mean_chars_before": float(np.mean([len(r["completion_text"]) for r in test])),
           "mean_chars_after": float(np.mean([len(r["completion_text"]) for r in rewritten])),
           "all": block(np.ones(len(test), bool)), "changed_only": block(changed),
           "finished_only": block(done), "changed_and_finished": block(changed & done),
           "per_task": {str(k): block(orig["t"] == k) for k in np.unique(orig["t"])},
           "operating": {"original": pc.operating_point(orig["y"], s0, thr),
                         "rewritten": pc.operating_point(orig["y"], s1, thr)}}
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print("Check: probe settings and all.ref_auroc should match your reported ref run (all, 30, C=0.01, 0.784).")


if __name__ == "__main__":
    main()
