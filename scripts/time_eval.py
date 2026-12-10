"""Isolated inference timing for trained runs (run with nothing else on the GPU).

Usage: python scripts/time_eval.py <run_id> [<run_id> ...]
Writes research/results/<run_id>/timing.json: batch-1 latency (mean/median over n questions, after warmup),
batched (64) test wall-clock, peak eval memory, avg generated tokens, n_slots, and GPU concurrency check.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import build_example, collate, load_split  # noqa: E402
from train import DEFAULTS, evaluate, load_model, to_dev  # noqa: E402


def other_gpu_jobs():
    out = subprocess.run(["pgrep", "-f", "src/train.py"], capture_output=True, text=True).stdout.split()
    return [p for p in out if int(p) != os.getpid()]


@torch.no_grad()
def main():
    for run_id in sys.argv[1:]:
        rdir = os.path.join(ROOT, "research", "results", run_id)
        cfg = {**DEFAULTS, **yaml.safe_load(open(os.path.join(rdir, "config.yaml")))}
        final = json.load(open(os.path.join(rdir, "final.json")))
        model, tok = load_model(cfg)
        model.load_state_dict(torch.load(os.path.join(ROOT, "checkpoints", run_id, "best.pt"), map_location="cuda"))
        model.eval()
        test = load_split(os.path.join(ROOT, cfg["data_dir"], "test.json"), tok)
        st = final["best_stage"]
        busy = other_gpu_jobs()
        items = [build_example(ex, cfg["method"], st, cfg, tok, with_target=False) for ex in test[:200]]
        lat = []
        for i, it in enumerate(items):
            b = to_dev(collate([it], tok))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model.generate(b, max_new_tokens=cfg["max_new_tokens"])
            torch.cuda.synchronize()
            if i >= 5:  # warmup
                lat.append(time.perf_counter() - t0)
        torch.cuda.reset_peak_memory_stats()
        tm, _ = evaluate(model, test, cfg, tok, st, 64)
        res = dict(run_id=run_id, method=cfg["method"], n_slots=items[0]["n_slots"], latency_bs1_mean_s=float(np.mean(lat)),
                   latency_bs1_median_s=float(np.median(lat)), n_latency=len(lat), batched64_test_wall_s=tm["wall_s"],
                   test_acc_recheck=tm["acc"], avg_gen_tokens=tm["avg_tokens"],
                   eval_peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30, other_gpu_jobs_during_timing=len(busy),
                   gpu=torch.cuda.get_device_name(0))
        json.dump(res, open(os.path.join(rdir, "timing.json"), "w"), indent=1)
        print(json.dumps(res), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
