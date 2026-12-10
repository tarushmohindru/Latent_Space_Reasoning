"""Post-hoc analysis of a trained run (DECISIONS.md D8: F4 K-sweep, F5 interventions).

Usage: python scripts/analyze.py <run_id> [--split test]
Writes research/results/<run_id>/analysis.json.
"""
import argparse
import json
import os
import sys

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import METHODS, batches, build_example, collate, load_split  # noqa: E402
from train import DEFAULTS, extract_answer, load_model, to_dev  # noqa: E402


@torch.no_grad()
def run_eval(model, data, cfg, tok, stage, intervention=None, bs=64, seed=0):
    model.eval()
    items = [build_example(ex, cfg["method"], stage, cfg, tok, with_target=False) for ex in data]
    by_idx = {ex["idx"]: ex for ex in data}
    g = torch.Generator(device="cpu").manual_seed(seed)
    cor = ntok = 0
    tf_items = [build_example(ex, cfg["method"], stage, cfg, tok) for ex in data]  # with targets, for teacher-forced loss
    tf_loss = tf_n = 0.0
    for ci, chunk in enumerate(batches(items, bs, shuffle=False)):
        b = to_dev(collate(chunk, tok))
        fn = None
        if intervention:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                clean = model.latent_trace(b)
            table = model.enc.embed_tokens if METHODS[cfg["method"]]["loc"] == "enc" else model.dec.embed_tokens
            K = len(clean)
            perm = torch.randperm(K, generator=g).tolist() if K > 1 else [0]

            def fn(i, src, batch, clean=clean, perm=perm, table=table, K=K):
                if intervention == "constant":  # the placeholder <latent> embedding, i.e. no feedback at all
                    return (table.weight[tok.latent] * model.scale).expand_as(src).to(src.dtype)
                if intervention == "zero":
                    return torch.zeros_like(src)
                if intervention == "swap":  # latents computed for a different question
                    return clean[i].roll(1, dims=0)
                if intervention == "reverse":
                    return clean[K - 1 - i]
                if intervention == "shuffle":
                    return clean[perm[i]]
                if intervention == "first_only":  # keep thought 0, then constant
                    return clean[0] if i == 0 else (table.weight[tok.latent] * model.scale).expand_as(src).to(src.dtype)
                raise ValueError(intervention)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(b, max_new_tokens=cfg["max_new_tokens"], intervene=fn)
            # D17: teacher-forced loss of the gold target under the same intervention (more sensitive than accuracy)
            tb = to_dev(collate(tf_items[ci * bs : (ci + 1) * bs], tok))
            tf_loss += model(tb, intervene=fn).item() * len(chunk)
            tf_n += len(chunk)
        for it, gtoks in zip(chunk, gen):
            cor += extract_answer(tok.tk.decode(gtoks, skip_special_tokens=True)) == by_idx[it["idx"]]["answer"]
            ntok += len(gtoks) + 1
    return dict(acc=cor / len(items), avg_tokens=ntok / len(items), n_slots=items[0]["n_slots"], tf_loss=tf_loss / tf_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    rdir = os.path.join(ROOT, "research", "results", args.run_id)
    cfg = {**DEFAULTS, **yaml.safe_load(open(os.path.join(rdir, "config.yaml")))}
    final = json.load(open(os.path.join(rdir, "final.json")))
    model, tok = load_model(cfg)
    model.load_state_dict(torch.load(os.path.join(ROOT, "checkpoints", args.run_id, "best.pt"), map_location="cuda"))
    data = load_split(os.path.join(ROOT, cfg["data_dir"], f"{args.split}.json"), tok, cfg.get("test_size"))
    spec = METHODS[cfg["method"]]
    st = final["best_stage"]
    out = dict(run_id=args.run_id, method=cfg["method"], split=args.split, best_stage=st)
    out["reference"] = run_eval(model, data, cfg, tok, st)
    print("reference", out["reference"], flush=True)
    if spec["curriculum"]:  # F4: accuracy vs number of latent thoughts at test time (remaining steps in language)
        out["k_sweep"] = {}
        for k in range(cfg["max_latent_stage"] + 1):
            out["k_sweep"][k] = run_eval(model, data, cfg, tok, k)
            print("k", k, out["k_sweep"][k], flush=True)
    if spec["slot"] == "latent" and out["reference"]["n_slots"] > 0:  # F5: interventions on fed-back latents
        out["interventions"] = {}
        for iv in ["constant", "zero", "swap", "reverse", "shuffle", "first_only"]:
            out["interventions"][iv] = run_eval(model, data, cfg, tok, st, intervention=iv)
            print("intervention", iv, out["interventions"][iv], flush=True)
    json.dump(out, open(os.path.join(rdir, "analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
