"""Speed benchmark of training-step variants (D16). Usage: python scripts/bench_speed.py [micro_batch]
For each workload: loss on a fixed batch (equivalence check) and mean step time (fwd+bwd+optimizer) over timed steps.
"""
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import batches, build_example, collate, load_split  # noqa: E402
from train import DEFAULTS, load_model, to_dev  # noqa: E402

MB = int(sys.argv[1]) if len(sys.argv) > 1 else 16
WORK = [
    ("prosqa", "enc_coconut", 6, {}),
    ("prosqa", "cot", 0, {}),
    ("gsm8k", "cot", 0, dict(c_thought=2, max_latent_stage=3)),
    ("mult5x5", "cot", 0, dict(max_latent_stage=5)),
]


def bench(task, method, stage, extra, variant):
    torch.manual_seed(0)
    cfg = dict(DEFAULTS, method=method, **extra)
    model, tok = load_model(cfg)
    if variant in ("compile", "compile+fused"):
        model.optimize()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=(variant == "compile+fused"))
    data = load_split(os.path.join(ROOT, f"data/{task}/valid.json"), tok, MB * 6)
    items = [build_example(ex, method, stage, cfg, tok) for ex in data]
    bs = [to_dev(collate(c, tok)) for c in batches(items, MB, shuffle=False)]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model.eval()
        ref_loss = model(bs[0]).item()
    model.train()
    times = []
    for i in range(12):
        b = bs[i % len(bs)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    res = dict(task=task, method=method, variant=variant, mb=MB, loss_fixed_batch=ref_loss,
               first_step_s=times[0], step_s=sum(times[4:]) / len(times[4:]),
               peak_gb=torch.cuda.max_memory_allocated() / 2**30)
    print("BENCH", json.dumps(res), flush=True)
    del model, opt
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return res


if __name__ == "__main__":
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None  # e.g. gsm8k,mult5x5
    variants = sys.argv[3].split(",") if len(sys.argv) > 3 else ["base", "compile", "compile+fused"]
    for task, method, stage, extra in WORK:
        if only and task not in only:
            continue
        for variant in variants:
            bench(task, method, stage, extra, variant)
