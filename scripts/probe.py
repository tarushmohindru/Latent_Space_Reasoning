"""Probe latent thoughts on ProsQA (DECISIONS.md D8 F6).

For each source vector (question-only <bot> encoding, and thought i = output at latent slot i) and each depth
d = 1..D, a bilinear probe s(v, n) = v^T W e_n scores every candidate graph node n, where e_n is the encoder's own
representation of n's name (mean encoder output over its mentions in the question). Trained on ProsQA-train
questions, evaluated on test:
  * path@d:     softmax over candidates, target = node at depth d on the gold path -> top-1 accuracy
  * frontier@d: sigmoid, label = node at BFS distance exactly d from the root -> ROC-AUC
Also a logit-lens readout of each thought (no training): rank of the depth-d path node's first token under
(a) the decoder LM head and (b) the encoder input-embedding table (the space the thought is fed back into).

Usage: python scripts/probe.py <run_id> [--n_train 4000]
Writes research/results/<run_id>/probe.json
"""
import argparse
import json
import os
import random
import re
import sys
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import METHODS, batches, build_example, collate, load_split  # noqa: E402
from train import DEFAULTS, load_model, to_dev  # noqa: E402


def bfs_depth(raw):
    adj = {}
    for a, b in raw["edges"]:
        adj.setdefault(a, []).append(b)
    dist = {raw["root"]: 0}
    q = deque([raw["root"]])
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def path_nodes(raw):
    """Node indices along the gold path: depth 1..len(steps). Step j's last word names the depth-j node."""
    sym = {s: i for i, s in enumerate(raw["idx_to_symbol"])}
    out = []
    for s in raw["steps"]:
        name = s.rstrip(".").split()[-1]
        out.append(sym[name])
    return out


def name_positions(tk, question, names):
    """Token positions (in [bos]+q layout) of every mention of each name in the question text."""
    enc = tk(question + "\n", add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    pos = {}
    for n in names:
        spans = [(m.start(), m.end()) for m in re.finditer(r"\b" + re.escape(n) + r"\b", question)]
        ps = [i + 1 for i, (a, b) in enumerate(offs) if any(a < e and b > s for s, e in spans)]
        pos[n] = ps
    return pos


@torch.no_grad()
def collect(model, data, cfg, tok, stage, max_depth):
    """Returns per-question dicts with source vectors (bot, thoughts) and candidate node features + labels."""
    method = cfg["method"]
    loc = METHODS[method]["loc"]
    items = [build_example(ex, method, stage, cfg, tok, with_target=False) for ex in data]
    by_idx = {ex["idx"]: ex for ex in data}
    recs = []
    for chunk in batches(items, 32, shuffle=False):
        b = to_dev(collate(chunk, tok))
        thoughts = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc_h, enc_m = model.encode(b)
            K = b["n_slots"]
            if loc == "dec" and K > 0:
                trace = []
                dec_emb = model.dec.embed_tokens(b["dec_prefix"])
                dec_emb = model._dec_latent_embeds(dec_emb, enc_h, enc_m, K, b["dec_slot_start"], trace=trace)
                last = model.dec(inputs_embeds=dec_emb[:, : b["dec_slot_start"] + K], encoder_hidden_states=enc_h,
                                 encoder_attention_mask=enc_m, use_cache=False).last_hidden_state[:, -1]
                thoughts = torch.stack(trace[1:] + [last], 1) if K > 0 else None
        enc_h, P = enc_h.float(), b["prefix_len"]
        if loc == "enc" and K > 0:
            if method == "enc_parallel":
                s0 = b["slot_start"]
                thoughts = torch.stack([enc_h[torch.arange(len(chunk)), s0 + i] for i in range(K)], 1)
            elif METHODS[method]["slot"] == "pause":  # single pass, naive layout: slots at slot_start..
                s0 = b["slot_start"]
                thoughts = torch.stack([enc_h[torch.arange(len(chunk)), s0 + i] for i in range(K)], 1)
            else:  # cached layout: [prefix padded to Pmax ; slots ; eot]
                Pmax = int(P.max())
                thoughts = enc_h[:, Pmax : Pmax + K]
        for j, it in enumerate(chunk):
            ex = by_idx[it["idx"]]
            raw = ex["raw"]
            dist = bfs_depth(raw)
            path = path_nodes(raw)
            cands = [n for n in range(len(raw["idx_to_symbol"])) if n != raw["root"]]
            names = [raw["idx_to_symbol"][n] for n in cands]
            pos = name_positions(tok.tk, raw["question"], names)
            keep = [k for k, nm in enumerate(names) if pos[nm]]
            if not keep:
                continue
            cands = [cands[k] for k in keep]
            feats = torch.stack([enc_h[j, pos[raw["idx_to_symbol"][n]]].mean(0) for n in cands]).cpu()
            src = {"bot": enc_h[j, int(P[j]) - 1].cpu()}  # question-only encoding (before any thought)
            if K > 0 and thoughts is not None:
                for i in range(K):
                    src[f"t{i + 1}"] = thoughts[j, i].float().cpu()
            recs.append(dict(
                src=src, feats=feats, cands=cands,
                path={d: path[d - 1] for d in range(1, min(len(path), max_depth) + 1)},
                frontier={d: [int(dist.get(n, -1) == d) for n in cands] for d in range(1, max_depth + 1)},
                names=[raw["idx_to_symbol"][n] for n in cands],
            ))
    return recs


def train_probe(tr, key, depth, kind, d, epochs=30, lr=3e-3, wd=1e-3, seed=0):
    torch.manual_seed(seed)
    W = torch.zeros(d, d, device="cuda", requires_grad=True)
    torch.nn.init.normal_(W, std=1e-3)
    opt = torch.optim.Adam([W], lr=lr, weight_decay=wd)
    data = [r for r in tr if key in r["src"] and (kind == "frontier" or depth in r["path"])]
    if not data:
        return None
    for _ in range(epochs):
        random.Random(seed).shuffle(data)
        for i in range(0, len(data), 64):
            loss = 0
            for r in data[i : i + 64]:
                v = r["src"][key].cuda()
                s = r["feats"].cuda() @ (W.T @ v) / d
                if kind == "path":
                    tgt = r["cands"].index(r["path"][depth])
                    loss = loss + F.cross_entropy(s[None], torch.tensor([tgt], device="cuda"))
                else:
                    y = torch.tensor(r["frontier"][depth], device="cuda", dtype=torch.float)
                    loss = loss + F.binary_cross_entropy_with_logits(s, y)
            opt.zero_grad()
            (loss / len(data[i : i + 64])).backward()
            opt.step()
    return W.detach()


def auc(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def eval_probe(W, te, key, depth, kind, d):
    if W is None:
        return None
    hits, n, S, Y = 0, 0, [], []
    for r in te:
        if key not in r["src"]:
            continue
        s = (r["feats"].cuda() @ (W.T @ r["src"][key].cuda()) / d).cpu()
        if kind == "path":
            if depth not in r["path"]:
                continue
            hits += int(r["cands"][int(s.argmax())] == r["path"][depth])
            n += 1
        else:
            S += s.tolist()
            Y += r["frontier"][depth]
    if kind == "path":
        return dict(top1=hits / max(n, 1), n=n, chance=float(np.mean([1 / len(r["cands"]) for r in te])))
    return dict(auc=auc(S, Y), n_pos=int(sum(Y)), n=len(Y))


@torch.no_grad()
def logit_lens(model, te, tok, max_depth):
    """Rank of the depth-d path node's first token among the vocab, under the decoder LM head and the encoder
    input-embedding table, for each source vector. Lower is better; median over questions."""
    E_enc = model.enc.embed_tokens.weight.float()
    out = {}
    for key in sorted({k for r in te for k in r["src"]}):
        for d in range(1, max_depth + 1):
            rk_head, rk_emb = [], []
            for r in te:
                if key not in r["src"] or d not in r["path"]:
                    continue
                name = r["names"][r["cands"].index(r["path"][d])]
                tid = tok.enc(" " + name)[0]
                v = r["src"][key].cuda()
                lh = model._logits(v[None].to(torch.float32))[0]
                rk_head.append(int((lh > lh[tid]).sum()))
                le = E_enc @ (v / model.scale)
                rk_emb.append(int((le > le[tid]).sum()))
            if rk_head:
                out[f"{key}@{d}"] = dict(head_median_rank=float(np.median(rk_head)),
                                         head_top10=float(np.mean(np.array(rk_head) < 10)),
                                         emb_median_rank=float(np.median(rk_emb)),
                                         emb_top10=float(np.mean(np.array(rk_emb) < 10)), n=len(rk_head))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--n_train", type=int, default=4000)
    ap.add_argument("--max_depth", type=int, default=4)
    args = ap.parse_args()
    rdir = os.path.join(ROOT, "research", "results", args.run_id)
    cfg = {**DEFAULTS, **yaml.safe_load(open(os.path.join(rdir, "config.yaml")))}
    final = json.load(open(os.path.join(rdir, "final.json")))
    model, tok = load_model(cfg)
    model.load_state_dict(torch.load(os.path.join(ROOT, "checkpoints", args.run_id, "best.pt"), map_location="cuda"))
    model.eval()
    st = final["best_stage"]
    tr_data = load_split(os.path.join(ROOT, cfg["data_dir"], "train.json"), tok, args.n_train)
    te_data = load_split(os.path.join(ROOT, cfg["data_dir"], "test.json"), tok)
    tr = collect(model, tr_data, cfg, tok, st, args.max_depth)
    te = collect(model, te_data, cfg, tok, st, args.max_depth)
    d = model.d
    keys = sorted({k for r in te for k in r["src"]}, key=lambda k: (k != "bot", k))
    out = dict(run_id=args.run_id, method=cfg["method"], best_stage=st, n_train=len(tr), n_test=len(te), probes={})
    for key in keys:
        for depth in range(1, args.max_depth + 1):
            for kind in ("path", "frontier"):
                W = train_probe(tr, key, depth, kind, d)
                res = eval_probe(W, te, key, depth, kind, d)
                out["probes"][f"{kind}|{key}|{depth}"] = res
                print(kind, key, depth, res, flush=True)
    out["logit_lens"] = logit_lens(model, te, tok, args.max_depth)
    json.dump(out, open(os.path.join(rdir, "probe.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
