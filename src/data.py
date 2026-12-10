"""Data loading and per-method / per-stage sequence construction.

Follows Coconut's dataset.py: question + "\n", each step + "\n" tokenised separately (so whole steps can be
dropped at token level), answer as "### " + answer, then <eos>. See research/DECISIONS.md D3-D5.
"""
import json
import random
from dataclasses import dataclass

import torch

BOT, EOT, LATENT, PAUSE = "<unused0>", "<unused1>", "<unused2>", "<unused3>"

# method -> (thought location, uses curriculum, slot token kind)
METHODS = {
    "nocot": dict(loc=None, curriculum=False, slot=None),
    "cot": dict(loc=None, curriculum=False, slot=None),
    "enc_coconut": dict(loc="enc", curriculum=True, slot="latent"),
    "enc_coconut_nocurr": dict(loc="enc", curriculum=False, slot="latent"),
    "enc_pause": dict(loc="enc", curriculum=False, slot="pause"),
    "enc_pause_curr": dict(loc="enc", curriculum=True, slot="pause"),
    "enc_nothought": dict(loc=None, curriculum=True, slot=None),
    "enc_parallel": dict(loc="enc", curriculum=True, slot="latent"),
    "dec_coconut": dict(loc="dec", curriculum=True, slot="latent"),
}


class Tok:
    """Caches special ids and tokenisation of the raw json."""

    def __init__(self, tokenizer):
        self.tk = tokenizer
        self.bos, self.eos, self.pad = tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id
        ids = tokenizer.convert_tokens_to_ids([BOT, EOT, LATENT, PAUSE])
        self.bot, self.eot, self.latent, self.pause = ids
        assert len(set(ids)) == 4 and all(i < 100 for i in ids), ids

    def enc(self, s):
        return self.tk.encode(s, add_special_tokens=False)


def load_split(path, tok: Tok, max_size=None):
    """Batched tokenisation (identical ids to per-string encode; checked on the first example)."""
    data = json.load(open(path))
    if max_size:
        data = data[:max_size]
    qs = tok.tk([d["question"] + "\n" for d in data], add_special_tokens=False)["input_ids"]
    flat = [s + "\n" for d in data for s in d["steps"]]
    st = tok.tk(flat, add_special_tokens=False)["input_ids"] if flat else []
    ans = tok.tk(["### " + d["answer"] for d in data], add_special_tokens=False)["input_ids"]
    out, k = [], 0
    for i, d in enumerate(data):
        n = len(d["steps"])
        out.append(dict(idx=i, q=qs[i], steps=st[k : k + n], ans=ans[i],
                        answer=d["answer"].replace(",", "").strip(), raw=d))
        k += n
    d0 = data[0]
    assert out[0]["q"] == tok.enc(d0["question"] + "\n") and out[0]["ans"] == tok.enc("### " + d0["answer"])
    assert [tok.enc(s + "\n") for s in d0["steps"]] == out[0]["steps"]
    return out


def stage_plan(method, stage, n_steps, cfg):
    """Return (n_skip_steps, n_slots) for an example at a given scheduled stage.

    Mirrors coconut/dataset.py get_cot_latent_dataset with pad_latent_to_max=True and uniform_prob=0.
    """
    m = METHODS[method]
    max_stage, c = cfg["max_latent_stage"], cfg["c_thought"]
    if method == "nocot":
        return 10_000, 0
    if method == "cot":
        return 0, 0
    if not m["curriculum"]:  # trained directly in the last stage
        stage = max_stage + 1
    if stage > max_stage:
        n_skip, n_lat = 10_000, max_stage
    else:
        n_skip, n_lat = stage, stage
    if m["slot"] is None:  # enc_nothought: curriculum, but no slots at all
        return n_skip, 0
    if cfg.get("n_slots_override") is not None and not m["curriculum"]:
        n_lat = cfg["n_slots_override"]
        return n_skip, n_lat
    return n_skip, n_lat * c


def build_example(ex, method, stage, cfg, tok: Tok, with_target=True):
    m = METHODS[method]
    n_skip, n_slots = stage_plan(method, stage, len(ex["steps"]), cfg)
    slot_id = tok.latent if m["slot"] == "latent" else tok.pause
    enc = [tok.bos] + ex["q"]
    prefix_len = len(enc)  # bidirectional prefix (question)
    slot_start = -1
    if m["loc"] == "enc":
        enc = enc + [tok.bot]
        prefix_len = len(enc)  # <bot> belongs to the bidirectional prefix
        slot_start = len(enc)
        enc = enc + [slot_id] * n_slots + [tok.eot]
    dec_prefix = [tok.bos]
    dec_slot_start = -1
    if m["loc"] == "dec":
        dec_prefix = [tok.bos, tok.bot]
        dec_slot_start = 2
        dec_prefix = dec_prefix + [slot_id] * n_slots + [tok.eot]
    item = dict(
        idx=ex["idx"],
        enc=enc,
        prefix_len=prefix_len,
        slot_start=slot_start,
        n_slots=n_slots,
        dec_prefix=dec_prefix,
        dec_slot_start=dec_slot_start,
    )
    if with_target:
        target = [t for s in ex["steps"][n_skip:] for t in s] + ex["ans"] + [tok.eos]
        seq = dec_prefix + target
        item["dec_in"] = seq[:-1]
        item["labels"] = [-100] * (len(dec_prefix) - 1) + target
    return item


def collate(items, tok: Tok):
    B = len(items)
    n_slots = {it["n_slots"] for it in items}
    assert len(n_slots) == 1, f"non-uniform slot count in batch: {n_slots}"
    Le = max(len(it["enc"]) for it in items)
    enc = torch.full((B, Le), tok.pad, dtype=torch.long)
    enc_attn = torch.zeros((B, Le), dtype=torch.long)
    for i, it in enumerate(items):
        enc[i, : len(it["enc"])] = torch.tensor(it["enc"])
        enc_attn[i, : len(it["enc"])] = 1
    batch = dict(
        idx=torch.tensor([it["idx"] for it in items]),
        enc=enc,
        enc_attn=enc_attn,
        prefix_len=torch.tensor([it["prefix_len"] for it in items]),
        slot_start=torch.tensor([it["slot_start"] for it in items]),
        n_slots=items[0]["n_slots"],
        dec_prefix=torch.tensor([it["dec_prefix"] for it in items]),  # same length within a batch
        dec_slot_start=items[0]["dec_slot_start"],
    )
    if "dec_in" in items[0]:
        Ld = max(len(it["dec_in"]) for it in items)
        dec_in = torch.full((B, Ld), tok.pad, dtype=torch.long)
        labels = torch.full((B, Ld), -100, dtype=torch.long)
        dec_attn = torch.zeros((B, Ld), dtype=torch.long)
        for i, it in enumerate(items):
            n = len(it["dec_in"])
            dec_in[i, :n] = torch.tensor(it["dec_in"])
            labels[i, :n] = torch.tensor(it["labels"])
            dec_attn[i, :n] = 1
        batch.update(dec_in=dec_in, labels=labels, dec_attn=dec_attn)
    return batch


def batches(items, bs, shuffle, rng: random.Random | None = None, length_bucket=False):
    """Batches with a uniform slot count (needed for uniform_prob stage mixing). Without mixing, one bucket.
    length_bucket (D16): after shuffling, sort windows of 64 batches by length so each batch has little padding;
    batch order is shuffled afterwards."""
    buckets = {}
    for j, it in enumerate(items):
        buckets.setdefault(it["n_slots"], []).append(j)
    out = []
    for _, idx in sorted(buckets.items()):
        if shuffle:
            rng.shuffle(idx)
        if length_bucket:
            W = 64 * bs
            ln = lambda j: len(items[j]["enc"]) + len(items[j].get("dec_in", ()))  # noqa: E731
            idx = [j for w in range(0, len(idx), W) for j in sorted(idx[w : w + W], key=ln)]
        out += [idx[i : i + bs] for i in range(0, len(idx), bs)]
    if shuffle:
        rng.shuffle(out)
    for b in out:
        yield [items[j] for j in b]


def train_stage_for(method, stage, ex, cfg, rng):
    """Coconut uniform_prob: with prob p, train this example at a stage drawn uniformly from 0..n_steps."""
    p = cfg.get("uniform_prob", 0.0)
    if p > 0 and METHODS[method]["curriculum"] and rng.random() < p:
        return rng.choice(range(len(ex["steps"]) + 1))
    return stage
