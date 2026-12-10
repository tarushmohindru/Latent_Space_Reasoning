"""Train + evaluate one run from a YAML config. Usage: python src/train.py research/configs/<run_id>.yaml

Writes research/results/<run_id>/{config.yaml, metrics.jsonl, final.json, test_predictions.jsonl, log.txt}
and the best checkpoint to checkpoints/<run_id>/best.pt (not committed).
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from data import METHODS, Tok, batches, build_example, collate, load_split, train_stage_for  # noqa: E402
from model import LatentT5  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULTS = dict(
    model_id="google/t5gemma-s-s-prefixlm",
    c_thought=1, max_latent_stage=6, epochs_per_stage=5, num_epochs=50,
    lr=1e-4, weight_decay=0.01, batch_size=128, micro_batch=32, eval_batch=64,
    max_new_tokens=128, seed=0, train_size=None, val_size=None, test_size=None,
    n_slots_override=None, n_passes_parallel=None, init_from=None, start_epoch=0,
    grad_clip=None, latency_n=100, eval_every=1, grad_ckpt=False, uniform_prob=0.0, stage0_epochs=None,
    save_epochs=(), bottleneck=False, compile=False, fused_adam=False, length_bucket=False,
)


def log(msg, fh):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def scheduled_stage(cfg, epoch):
    """Coconut schedule. stage0_epochs (GSM8K) lets the initial CoT stage last longer than later stages."""
    m = METHODS[cfg["method"]]
    if not m["curriculum"]:
        return 0
    s0 = cfg.get("stage0_epochs")
    if s0 is None:
        return epoch // cfg["epochs_per_stage"]
    return 0 if epoch < s0 else 1 + (epoch - s0) // cfg["epochs_per_stage"]


def latent_only(cfg, stage, data, tok):
    """D14: an epoch is eligible for checkpoint selection only if no language reasoning step remains in any target
    (always true for non-curriculum methods: nocot / cot / pause / nocurr are trained in one fixed format)."""
    if not METHODS[cfg["method"]]["curriculum"]:
        return True
    from data import stage_plan
    return all(stage_plan(cfg["method"], stage, len(ex["steps"]), cfg)[0] >= len(ex["steps"]) for ex in data)


def to_dev(b):
    return {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def extract_answer(text):
    return text.split("#")[-1].replace(",", "").strip()


@torch.no_grad()
def evaluate(model, data, cfg, tok, stage, bs, record=False, intervene=None):
    model.eval()
    items = [build_example(ex, cfg["method"], stage, cfg, tok, with_target=False) for ex in data]
    by_idx = {ex["idx"]: ex for ex in data}
    cor, ntok, preds = 0, 0, []
    t0 = time.time()
    for chunk in batches(items, bs, shuffle=False):
        b = to_dev(collate(chunk, tok))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(b, max_new_tokens=cfg["max_new_tokens"], intervene=intervene)
        for it, g in zip(chunk, gen):
            ex = by_idx[it["idx"]]
            text = tok.tk.decode(g, skip_special_tokens=True)
            pa = extract_answer(text)
            ok = pa == ex["answer"]
            cor += ok
            ntok += len(g) + 1  # +1 for eos, as in Coconut's token count
            if record:
                preds.append(dict(idx=ex["idx"], correct=bool(ok), pred=pa, gold=ex["answer"], text=text, n_tokens=len(g) + 1))
    torch.cuda.synchronize()
    return dict(acc=cor / len(items), avg_tokens=ntok / len(items), wall_s=time.time() - t0, n=len(items)), preds


@torch.no_grad()
def latency(model, data, cfg, tok, stage, n):
    """Batch-size-1 latency per example, as in Coconut Appendix B."""
    model.eval()
    items = [build_example(ex, cfg["method"], stage, cfg, tok, with_target=False) for ex in data[:n]]
    for it in items[:3]:  # warmup
        b = to_dev(collate([it], tok))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.generate(b, max_new_tokens=cfg["max_new_tokens"])
    torch.cuda.synchronize()
    t0 = time.time()
    for it in items:
        b = to_dev(collate([it], tok))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.generate(b, max_new_tokens=cfg["max_new_tokens"])
    torch.cuda.synchronize()
    return (time.time() - t0) / len(items)


def load_model(cfg):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tk = AutoTokenizer.from_pretrained(cfg["model_id"])
    hf = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_id"], dtype=torch.float32, attn_implementation="eager")
    tok = Tok(tk)
    if cfg.get("grad_ckpt"):  # only affects the naive full-pass paths (enc_parallel, single-pass methods)
        hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # D3: initialise special tokens from "<<" in both embedding tables (decoder table is tied to the LM head)
    src = tk.convert_tokens_to_ids("<<")
    with torch.no_grad():
        for emb in (hf.model.encoder.embed_tokens.weight, hf.model.decoder.embed_tokens.weight):
            for t in (tok.bot, tok.eot, tok.latent, tok.pause):
                emb[t] = emb[src]
    model = LatentT5(hf, tok, cfg["method"], n_passes_parallel=cfg.get("n_passes_parallel"),
                     bottleneck=bool(cfg.get("bottleneck"))).cuda()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = {**DEFAULTS, **yaml.safe_load(open(args.config))}
    run_id = cfg["run_id"]
    out_dir = os.path.join(ROOT, "research", "results", run_id)
    ck_dir = os.path.join(ROOT, "checkpoints", run_id)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ck_dir, exist_ok=True)
    cfg["git_commit"] = git_commit()
    yaml.safe_dump(cfg, open(os.path.join(out_dir, "config.yaml"), "w"))
    fh = open(os.path.join(out_dir, "log.txt"), "a")
    log(f"run {run_id} cfg={cfg}", fh)
    set_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True

    model, tok = load_model(cfg)
    if cfg["compile"]:
        model.optimize()
    if cfg["init_from"]:
        sd = torch.load(cfg["init_from"], map_location="cuda")
        log(f"init_from {cfg['init_from']}: {model.load_state_dict(sd, strict=True)}", fh)
    d = cfg["data_dir"]
    train = load_split(os.path.join(ROOT, d, "train.json"), tok, cfg["train_size"])
    val = load_split(os.path.join(ROOT, d, "valid.json"), tok, cfg["val_size"])
    test = load_split(os.path.join(ROOT, d, "test.json"), tok, cfg["test_size"])
    log(f"data: train={len(train)} val={len(val)} test={len(test)}", fh)

    rng = random.Random(cfg["seed"])
    accum = cfg["batch_size"] // cfg["micro_batch"]
    opt, cur_stage = None, None
    best = dict(acc=-1.0, epoch=-1, stage=None)  # selection pool (D14): latent-only epochs for curriculum methods
    best_any = dict(acc=-1.0, epoch=-1, stage=None)  # reference: best at any stage
    mfh = open(os.path.join(out_dir, "metrics.jsonl"), "a")
    torch.cuda.reset_peak_memory_stats()
    t_train = 0.0
    for epoch in range(cfg["start_epoch"], cfg["num_epochs"]):
        stage = scheduled_stage(cfg, epoch)
        if opt is None or stage != cur_stage:  # reset optimizer at each stage switch (Coconut)
            opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                                    fused=bool(cfg["fused_adam"]))
            cur_stage = stage
        items = [build_example(ex, cfg["method"], train_stage_for(cfg["method"], stage, ex, cfg, rng), cfg, tok)
                 for ex in train]
        model.train()
        t0 = time.time()
        losses = []
        mbs = list(batches(items, cfg["micro_batch"], shuffle=True, rng=rng, length_bucket=cfg["length_bucket"]))
        for step, mb in enumerate(mbs):
            b = to_dev(collate(mb, tok))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(b)
            (loss * len(mb) / cfg["batch_size"]).backward()
            losses.append(loss.item())
            if (step + 1) % accum == 0 or step == len(mbs) - 1:
                if cfg["grad_clip"]:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                opt.step()
                opt.zero_grad(set_to_none=True)
            if not np.isfinite(losses[-1]):
                log(f"non-finite loss at epoch {epoch} step {step}; aborting", fh)
                json.dump(dict(status="diverged", epoch=epoch), open(os.path.join(out_dir, "final.json"), "w"))
                return
        torch.cuda.synchronize()
        ep_time = time.time() - t0
        t_train += ep_time
        rec = dict(epoch=epoch, stage=stage, train_loss=float(np.mean(losses)), epoch_time_s=ep_time,
                   peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30)
        if (epoch + 1) % cfg["eval_every"] == 0 or epoch == cfg["num_epochs"] - 1:
            vm, vp = evaluate(model, val, cfg, tok, stage, cfg["eval_batch"], record=True)
            rec.update(val_acc=vm["acc"], val_tokens=vm["avg_tokens"])
            for p in vp[:2]:
                log(f"  val sample idx={p['idx']} ok={p['correct']} gold={p['gold']!r} text={p['text'][:160]!r}", fh)
            if vm["acc"] > best_any["acc"]:
                best_any = dict(acc=vm["acc"], epoch=epoch, stage=stage)
            eligible = latent_only(cfg, stage, val, tok) or cfg.get("select_any_stage")
            if eligible and vm["acc"] > best["acc"]:
                best = dict(acc=vm["acc"], epoch=epoch, stage=stage)
                torch.save(model.state_dict(), os.path.join(ck_dir, "best.pt"))
        if epoch + 1 in cfg["save_epochs"]:  # e.g. CoT checkpoint after 6 epochs to initialise GSM8K curriculum runs
            torch.save(model.state_dict(), os.path.join(ck_dir, f"epoch{epoch + 1}.pt"))
        mfh.write(json.dumps(rec) + "\n")
        mfh.flush()
        log(json.dumps(rec), fh)
    train_peak = torch.cuda.max_memory_allocated() / 2**30

    # ---- final test eval with the best-validation checkpoint
    model.load_state_dict(torch.load(os.path.join(ck_dir, "best.pt"), map_location="cuda"))
    torch.cuda.reset_peak_memory_stats()
    tm, preds = evaluate(model, test, cfg, tok, best["stage"], cfg["eval_batch"], record=True)
    eval_peak = torch.cuda.max_memory_allocated() / 2**30
    lat = latency(model, test, cfg, tok, best["stage"], cfg["latency_n"])
    with open(os.path.join(out_dir, "test_predictions.jsonl"), "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    n_slots = build_example(test[0], cfg["method"], best["stage"], cfg, tok, with_target=False)["n_slots"]
    final = dict(status="done", run_id=run_id, method=cfg["method"], seed=cfg["seed"], git_commit=cfg["git_commit"],
                 best_val_acc=best["acc"], best_epoch=best["epoch"], best_stage=best["stage"], n_slots_at_test=n_slots,
                 best_any_stage_val_acc=best_any["acc"], best_any_stage_epoch=best_any["epoch"],
                 best_any_stage_stage=best_any["stage"], selection="latent_only" if not cfg.get("select_any_stage") else "any",
                 test_acc=tm["acc"], test_avg_gen_tokens=tm["avg_tokens"], test_eval_wall_s=tm["wall_s"],
                 latency_bs1_s=lat, train_time_s=t_train, train_peak_mem_gb=train_peak, eval_peak_mem_gb=eval_peak)
    json.dump(final, open(os.path.join(out_dir, "final.json"), "w"), indent=1)
    log(f"FINAL {json.dumps(final)}", fh)


if __name__ == "__main__":
    main()
