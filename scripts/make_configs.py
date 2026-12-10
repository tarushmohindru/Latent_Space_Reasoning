"""Generate one YAML config per run into research/configs/. Usage: python scripts/make_configs.py <group>"""
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "research", "configs")
ALL = ["nocot", "cot", "dec_coconut", "enc_pause", "enc_coconut",
       "enc_coconut_nocurr", "enc_pause_curr", "enc_nothought", "enc_parallel"]


def write(run_id, **kw):
    path = os.path.join(CFG, f"{run_id}.yaml")
    if os.path.exists(path):
        print("exists, not overwriting:", path)
        return
    yaml.safe_dump(dict(run_id=run_id, **kw), open(path, "w"), sort_keys=False)
    print(path)


def main(group):
    os.makedirs(CFG, exist_ok=True)
    if group == "p2_tiny":  # Phase 2 pipeline check: whole curriculum in 7 tiny epochs
        for m in ALL:
            extra = dict(grad_ckpt=True) if m == "enc_parallel" else {}
            write(f"p2-prosqa-{m}-s0", method=m, data_dir="data/prosqa", seed=0, train_size=512, val_size=64,
                  test_size=64, num_epochs=7, epochs_per_stage=1, latency_n=10, **extra)
    elif group == "p2b_learn":  # Phase 2b: prove learning on full data, short schedules
        for m in ["nocot", "cot"]:
            write(f"p2b-prosqa-{m}-s0", method=m, data_dir="data/prosqa", seed=0, num_epochs=3, latency_n=20)
        write("p2b-prosqa-enc_coconut-s0", method="enc_coconut", data_dir="data/prosqa", seed=0, num_epochs=8,
              epochs_per_stage=1, latency_n=20)
    elif group == "p2c_lr":  # D11: lr selection on baselines only
        for m in ["nocot", "cot"]:
            for lr in [1e-5, 3e-5]:
                write(f"p2c-prosqa-{m}-lr{lr:.0e}-s0", method=m, data_dir="data/prosqa", seed=0, num_epochs=3,
                      lr=lr, grad_clip=1.0, latency_n=20)
    else:
        raise SystemExit(f"unknown group {group}")


if __name__ == "__main__":
    main(sys.argv[1])
