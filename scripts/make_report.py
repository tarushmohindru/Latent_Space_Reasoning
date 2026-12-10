"""Rebuild every table and plot from saved results. Usage: python scripts/make_report.py

Reads research/results/<run_id>/{final.json, config.yaml, analysis.json, probe.json} (never research/results/failed/).
Writes research/tables/*.md and research/figures/*.png. Run ids: <phase>-<task>-<method>[-<variant>]-s<seed>.
"""
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "research", "results")
TAB = os.path.join(ROOT, "research", "tables")
FIG = os.path.join(ROOT, "research", "figures")
# dataviz reference palette (light): categorical slots in fixed order; text inks; recessive grid
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
ORDER = ["nocot", "cot", "dec_coconut", "enc_pause", "enc_coconut", "enc_coconut_nocurr", "enc_pause_curr",
         "enc_nothought", "enc_parallel"]
LABEL = {"nocot": "No-CoT", "cot": "CoT", "dec_coconut": "Decoder Coconut", "enc_pause": "Encoder pause (no curr.)",
         "enc_coconut": "Encoder Coconut (ours)", "enc_coconut_nocurr": "Enc. Coconut w/o curriculum",
         "enc_pause_curr": "Enc. pause as thought", "enc_nothought": "Curriculum w/o thought",
         "enc_parallel": "Enc. parallel (option a)"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def group_key(run_id):
    return re.sub(r"-s\d+$", "", run_id)


def load_runs():
    runs = []
    for f in sorted(glob.glob(os.path.join(RES, "*", "final.json"))):
        d = os.path.dirname(f)
        fin = json.load(open(f))
        if fin.get("status") != "done":
            continue
        cfg = yaml.safe_load(open(os.path.join(d, "config.yaml")))
        r = dict(fin, cfg=cfg, group=group_key(fin["run_id"]), phase=fin["run_id"].split("-")[0],
                 task=os.path.basename(cfg["data_dir"]))
        for extra in ("analysis", "probe", "timing"):
            p = os.path.join(d, f"{extra}.json")
            r[extra] = json.load(open(p)) if os.path.exists(p) else None
        runs.append(r)
    return runs


def ms(xs, scale=1.0, fmt="{:.1f}"):
    xs = [x * scale for x in xs if x is not None]
    if not xs:
        return "–"
    if len(xs) == 1:
        return fmt.format(xs[0])
    return f"{fmt.format(np.mean(xs))} ± {fmt.format(np.std(xs, ddof=1))}"


def summary_table(runs):
    groups = defaultdict(list)
    for r in runs:
        groups[r["group"]].append(r)
    lines = ["| group | method | n seeds | test acc % | best val % | gen tokens | bs1 latency ms | train h | peak train GB | peak eval GB | best stage | slots@test |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def sk(g):
        m = groups[g][0]["method"]
        return (groups[g][0]["phase"], groups[g][0]["task"], ORDER.index(m) if m in ORDER else 99, g)

    for g in sorted(groups, key=sk):
        rs = groups[g]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            g, rs[0]["method"], len(rs), ms([r["test_acc"] for r in rs], 100), ms([r["best_val_acc"] for r in rs], 100),
            ms([r["test_avg_gen_tokens"] for r in rs]),
            ms([(r["timing"]["latency_bs1_mean_s"] if r["timing"] else r["latency_bs1_s"]) for r in rs], 1000, "{:.0f}")
            + ("" if all(r["timing"] for r in rs) else "*"),
            ms([r["train_time_s"] for r in rs], 1 / 3600, "{:.2f}"), ms([r["train_peak_mem_gb"] for r in rs]),
            ms([r["eval_peak_mem_gb"] for r in rs]), ",".join(str(r["best_stage"]) for r in rs),
            ",".join(str(r["n_slots_at_test"]) for r in rs)))
    return "\n".join(lines), groups


def fig_main(groups, phase, task, path):
    """Dot plot: test accuracy per method; seeds as dots, mean as tick; ours highlighted (slot 1), others muted."""
    gs = [g for g in groups if groups[g][0]["phase"] == phase and groups[g][0]["task"] == task
          and groups[g][0]["method"] in ORDER and groups[g][0]["cfg"].get("variant") is None]
    if not gs:
        return False
    gs = sorted(gs, key=lambda g: ORDER.index(groups[g][0]["method"]))
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(gs) + 0.9))
    for i, g in enumerate(gs):
        m = groups[g][0]["method"]
        acc = [100 * r["test_acc"] for r in groups[g]]
        col = SLOT[0] if m == "enc_coconut" else INK2
        ax.scatter(acc, [i] * len(acc), s=18, color=col, zorder=3, edgecolor="white", linewidth=0.8)
        ax.plot([np.mean(acc)] * 2, [i - 0.3, i + 0.3], color=col, lw=2, zorder=4)
        ax.text(101, i, f"{np.mean(acc):.1f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(gs)), [LABEL[groups[g][0]["method"]] for g in gs], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Test accuracy (%) · dots = seeds, bar = mean")
    ax.set_title(f"{task}: test accuracy by method (T5Gemma S-S)", loc="left", color=INK, fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_acc_tokens(groups, phase, task, path):
    gs = [g for g in groups if groups[g][0]["phase"] == phase and groups[g][0]["task"] == task
          and groups[g][0]["method"] in ORDER and groups[g][0]["cfg"].get("variant") is None]
    if not gs:
        return False
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for g in gs:
        m = groups[g][0]["method"]
        x = np.mean([r["test_avg_gen_tokens"] for r in groups[g]])
        y = 100 * np.mean([r["test_acc"] for r in groups[g]])
        col = SLOT[0] if m == "enc_coconut" else INK2
        ax.scatter([x], [y], s=28, color=col, zorder=3, edgecolor="white", linewidth=1)
        ax.annotate(LABEL[m], (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Generated tokens per test question (log scale, incl. EOS)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title(f"{task}: accuracy vs. generated tokens (mean over seeds)", loc="left", color=INK, fontsize=10)
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_k_sweep(runs, phase, task, path):
    by_m = defaultdict(list)
    for r in runs:
        if r["phase"] == phase and r["task"] == task and r["analysis"] and r["analysis"].get("k_sweep") \
                and r["cfg"].get("variant") is None:
            by_m[r["method"]].append(r["analysis"]["k_sweep"])
    ms_ = [m for m in ["enc_coconut", "dec_coconut", "enc_pause_curr", "enc_nothought", "enc_parallel"] if m in by_m]
    if not ms_:
        return False
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for ci, m in enumerate(ms_):
        ks = sorted(by_m[m][0], key=int)
        acc = np.array([[100 * s[k]["acc"] for k in ks] for s in by_m[m]])
        tok = np.array([[s[k]["avg_tokens"] for k in ks] for s in by_m[m]])
        x = [int(k) for k in ks]
        for ax, y in ((axs[0], acc), (axs[1], tok)):
            ax.plot(x, y.mean(0), color=SLOT[ci], lw=2, marker="o", ms=4, label=LABEL[m])
            if len(y) > 1:
                ax.fill_between(x, y.mean(0) - y.std(0, ddof=1), y.mean(0) + y.std(0, ddof=1), color=SLOT[ci], alpha=0.12, lw=0)
    axs[0].set_ylabel("Test accuracy (%)")
    axs[1].set_ylabel("Generated tokens")
    for ax in axs:
        ax.set_xlabel("k = latent thoughts at test time (steps 1..k replaced)")
    axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"{task}: test-time sweep of k on final models (mean ± std over seeds)", x=0.02, ha="left", color=INK, fontsize=10)
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_interventions(runs, phase, task, path):
    by_m = defaultdict(list)
    for r in runs:
        if r["phase"] == phase and r["task"] == task and r["analysis"] and r["analysis"].get("interventions") \
                and r["cfg"].get("variant") is None:
            by_m[r["method"]].append(r["analysis"])
    ms_ = [m for m in ["enc_coconut", "dec_coconut", "enc_parallel", "enc_coconut_nocurr"] if m in by_m]
    if not ms_:
        return False
    ivs = ["none", "constant", "zero", "swap", "shuffle", "reverse", "first_only"]
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    w = 0.8 / len(ms_)
    for ci, m in enumerate(ms_):
        vals = []
        for iv in ivs:
            vs = [100 * (a["reference"]["acc"] if iv == "none" else a["interventions"][iv]["acc"]) for a in by_m[m]]
            vals.append(vs)
        mu = [np.mean(v) for v in vals]
        sd = [np.std(v, ddof=1) if len(v) > 1 else 0 for v in vals]
        xs = np.arange(len(ivs)) + (ci - (len(ms_) - 1) / 2) * w
        ax.bar(xs, mu, w * 0.92, yerr=sd, color=SLOT[ci], label=LABEL[m], error_kw=dict(ecolor=INK2, lw=0.8))
    ax.set_xticks(range(len(ivs)), ["clean", "constant\n(no feedback)", "zero", "other\nquestion", "shuffled\norder",
                                    "reversed\norder", "keep 1st\nonly"])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=7, ncol=len(ms_))
    ax.set_title(f"{task}: accuracy when fed-back latents are replaced at test time", loc="left", color=INK, fontsize=10)
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_probes(runs, phase, task, path):
    rs = [r for r in runs if r["phase"] == phase and r["task"] == task and r["probe"] and r["cfg"].get("variant") is None]
    if not rs:
        return False
    by_m = defaultdict(list)
    for r in rs:
        by_m[r["method"]].append(r["probe"])
    ms_ = [m for m in ORDER if m in by_m]
    fig, axs = plt.subplots(1, len(ms_), figsize=(3.0 * len(ms_), 2.8), squeeze=False)
    for ax, m in zip(axs[0], ms_):
        keys = sorted({k.split("|")[1] for p in by_m[m] for k in p["probes"]}, key=lambda k: (k != "bot", k))
        depths = sorted({int(k.split("|")[2]) for p in by_m[m] for k in p["probes"]})
        for ci, key in enumerate(keys[:8]):
            ys = []
            for d in depths:
                v = [p["probes"].get(f"path|{key}|{d}") for p in by_m[m]]
                v = [x["top1"] * 100 for x in v if x]
                ys.append(np.mean(v) if v else np.nan)
            col = INK2 if key == "bot" else SLOT[ci % 8]
            ax.plot(depths, ys, marker="o", ms=3, lw=1.6 if key != "bot" else 2.2, color=col,
                    ls="--" if key == "bot" else "-", label="question only" if key == "bot" else f"thought {key[1:]}")
        ch = np.mean([p["probes"][k]["chance"] * 100 for p in by_m[m] for k in p["probes"] if k.startswith("path") and p["probes"][k]])
        ax.axhline(ch, color=MUTED, lw=1, ls=":")
        ax.set_title(LABEL[m], fontsize=8, color=INK, loc="left")
        ax.set_xlabel("depth d on gold path")
        ax.set_ylim(0, 100)
        ax.set_xticks(depths)
    axs[0][0].set_ylabel("probe top-1 (%) for path node @ d")
    axs[0][-1].legend(frameon=False, fontsize=6)
    fig.suptitle(f"{task}: bilinear probe, which node at depth d does each vector point to? (dotted = chance)",
                 x=0.02, ha="left", color=INK, fontsize=9)
    fig.savefig(path)
    plt.close(fig)
    return True


def analysis_tables(runs):
    out = []
    rows = [r for r in runs if r["analysis"]]
    if rows:
        out.append("## Interventions and k-sweep (per run)\n")
        out.append("| run | ref acc % | " + " | ".join(["constant", "zero", "swap", "shuffle", "reverse", "first_only"]) + " | k-sweep acc % (k=0..) |")
        out.append("|---|---|" + "---|" * 7)
        for r in rows:
            a = r["analysis"]
            iv = a.get("interventions") or {}
            ks = a.get("k_sweep") or {}
            out.append(f"| {r['run_id']} | {100 * a['reference']['acc']:.1f} | " + " | ".join(
                f"{100 * iv[k]['acc']:.1f}" if k in iv else "–" for k in ["constant", "zero", "swap", "shuffle", "reverse", "first_only"])
                + " | " + " / ".join(f"{100 * ks[k]['acc']:.0f}" for k in sorted(ks, key=int)) + " |")
    prows = [r for r in runs if r["probe"]]
    if prows:
        out.append("\n## Probes (per run): path top-1 % (chance) and frontier AUC, by source vector and depth\n")
        for r in prows:
            p = r["probe"]["probes"]
            out.append(f"### {r['run_id']}\n")
            keys = sorted({k.split("|")[1] for k in p}, key=lambda k: (k != "bot", k))
            depths = sorted({int(k.split("|")[2]) for k in p})
            out.append("| source | " + " | ".join(f"path@{d}" for d in depths) + " | " + " | ".join(f"AUC frontier@{d}" for d in depths) + " |")
            out.append("|---|" + "---|" * (2 * len(depths)))
            for key in keys:
                pa = [p.get(f"path|{key}|{d}") for d in depths]
                fr = [p.get(f"frontier|{key}|{d}") for d in depths]
                out.append(f"| {key} | " + " | ".join(f"{100 * x['top1']:.1f} ({100 * x['chance']:.1f})" if x else "–" for x in pa)
                           + " | " + " | ".join(f"{x['auc']:.3f}" if x else "–" for x in fr) + " |")
            ll = r["probe"].get("logit_lens", {})
            if ll:
                out.append("\nLogit lens (median rank of the path node's first token; top-10 rate): " + "; ".join(
                    f"{k}: head {v['head_median_rank']:.0f} ({100 * v['head_top10']:.0f}%), emb {v['emb_median_rank']:.0f} ({100 * v['emb_top10']:.0f}%)"
                    for k, v in ll.items()) + "\n")
    return "\n".join(out)


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    runs = load_runs()
    tbl, groups = summary_table(runs)
    open(os.path.join(TAB, "summary.md"), "w").write(
        "# Summary of all completed runs (auto-generated by scripts/make_report.py)\n\n"
        "mean ± std over seeds (sample std, ddof=1). Gen tokens include EOS. Latency = batch-size-1 greedy, per question, "
        "from the isolated timing pass (scripts/time_eval.py); `*` = in-training measurement (may overlap other jobs).\n\n"
        + tbl + "\n")
    open(os.path.join(TAB, "analysis.md"), "w").write("# Analyses (auto-generated)\n\n" + analysis_tables(runs) + "\n")
    made = []
    for phase, task in sorted({(r["phase"], r["task"]) for r in runs}):
        for name, fn in (("acc", fig_main), ("acc_vs_tokens", fig_acc_tokens)):
            p = os.path.join(FIG, f"{phase}_{task}_{name}.png")
            if fn(groups, phase, task, p):
                made.append(p)
        for name, fn in (("k_sweep", fig_k_sweep), ("interventions", fig_interventions), ("probes", fig_probes)):
            p = os.path.join(FIG, f"{phase}_{task}_{name}.png")
            if fn(runs, phase, task, p):
                made.append(p)
    print(f"{len(runs)} runs; tables in {TAB}; figures:", *[os.path.relpath(m, ROOT) for m in made], sep="\n  ")


if __name__ == "__main__":
    main()
