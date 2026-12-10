"""Generate one YAML config per run into research/configs/. Usage: python scripts/make_configs.py <group>"""
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "research", "configs")
ALL = ["nocot", "cot", "dec_coconut", "enc_pause", "enc_coconut",
       "enc_coconut_nocurr", "enc_pause_curr", "enc_nothought", "enc_parallel"]


def speed_flags(kw):
    """D16: one code path per task. ProsQA eager (compile does not help latent recurrence); GSM8K/mult compiled."""
    if kw.get("data_dir", "").startswith("data/prosqa") and kw["run_id"].startswith("p3"):
        kw.update(micro_batch=32, fused_adam=True, length_bucket=True, compile=False)
    elif kw["run_id"].startswith("p3"):
        kw.update(micro_batch=64, fused_adam=True, length_bucket=True, compile=True)
    return kw


def write(run_id, **kw):
    kw = speed_flags(dict(kw, run_id=run_id))
    kw.pop("run_id")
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
    elif group == "mult_main":  # D13: iCoT multiplication 5x5 / 7x7, one stage per partial product
        for n, mnt in ((5, 200),):  # D15: 7x7 dropped for the 10-day budget; 5x5 trained on a fixed 200k subset
            base = dict(data_dir=f"data/mult{n}x{n}", lr=1e-5, grad_clip=1.0, micro_batch=32, c_thought=1,
                        max_latent_stage=n, epochs_per_stage=1, num_epochs=n + 3, max_new_tokens=mnt,
                        train_size=200000)
            for seed in [0, 1, 2]:
                for m in ALL:
                    extra = dict(grad_ckpt=True) if m == "enc_parallel" else {}
                    write(f"p3-mult{n}x{n}-{m}-s{seed}", method=m, seed=seed, **base, **extra)
    elif group == "gsm8k_main":  # Coconut GSM8K protocol (args/gsm_*.yaml + paper: 6 CoT epochs before the curriculum)
        base = dict(data_dir="data/gsm8k", lr=1e-5, grad_clip=1.0, micro_batch=32, c_thought=2, max_latent_stage=3,
                    epochs_per_stage=3, num_epochs=25, max_new_tokens=64)
        for seed in [0, 1, 2]:
            write(f"p3-gsm8k-cot-s{seed}", method="cot", seed=seed, save_epochs=[6], **base)
            for m in ["nocot", "enc_pause", "enc_coconut_nocurr"]:
                write(f"p3-gsm8k-{m}-s{seed}", method=m, seed=seed, **base)
            for m in ["enc_coconut", "dec_coconut", "enc_pause_curr", "enc_nothought", "enc_parallel"]:
                extra = dict(grad_ckpt=True) if m == "enc_parallel" else {}
                write(f"p3-gsm8k-{m}-s{seed}", method=m, seed=seed, init_from=f"checkpoints/p3-gsm8k-cot-s{seed}/epoch6.pt",
                      start_epoch=6, stage0_epochs=6, **base, **extra)
    elif group.startswith("p3_"):  # Phase 3 main grid. usage: p3_<task>_<lr>  e.g. p3_prosqa_1e-05
        _, task, lr = group.split("_")
        lr = float(lr)
        base = dict(data_dir=f"data/{task}", lr=lr, grad_clip=1.0, micro_batch=16)
        if task == "prontoqa":
            base.update(max_latent_stage=6, c_thought=1, epochs_per_stage=5, num_epochs=50)
        for seed in [0, 1, 2]:
            for m in ALL:
                extra = dict(grad_ckpt=True) if m == "enc_parallel" else {}
                write(f"p3-{task}-{m}-s{seed}", method=m, seed=seed, **base, **extra)
    elif group.startswith("p3k_"):  # K / N study + Coconut-style analysis models (uniform_prob 0.3), seed 0
        _, task, lr = group.split("_")
        base = dict(data_dir=f"data/{task}", lr=float(lr), grad_clip=1.0, micro_batch=16, seed=0)
        for K in [1, 3, 12]:
            write(f"p3-{task}-enc_pause-K{K}-s0", method="enc_pause", n_slots_override=K, variant=f"K{K}", **base)
        write(f"p3-{task}-enc_coconut-c2-s0", method="enc_coconut", c_thought=2, variant="c2", **base)
        for N in [3, 13]:
            write(f"p3-{task}-enc_parallel-N{N}-s0", method="enc_parallel", n_passes_parallel=N, grad_ckpt=True,
                  variant=f"N{N}", **base)
        for m in ["enc_coconut", "dec_coconut"]:
            write(f"p3-{task}-{m}-mix-s0", method=m, uniform_prob=0.3, variant="mix", **base)
    elif group == "p3bn":  # D18: bottleneck variant (decoder sees only the slots and <eot>), with its pause control, seed 0
        tasks = {"prosqa": dict(data_dir="data/prosqa", lr=1e-5, grad_clip=1.0),
                 "mult5x5": dict(data_dir="data/mult5x5", lr=1e-5, grad_clip=1.0, c_thought=1, max_latent_stage=5,
                                 epochs_per_stage=1, num_epochs=8, max_new_tokens=200, train_size=200000)}
        for task, base in tasks.items():
            for m in ["enc_coconut", "enc_pause_curr"]:
                write(f"p3-{task}-{m}-bn-s0", method=m, seed=0, bottleneck=True, variant="bn", **base)
    else:
        raise SystemExit(f"unknown group {group}")


if __name__ == "__main__":
    main(sys.argv[1])
