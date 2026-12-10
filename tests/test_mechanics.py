"""Correctness checks for the latent machinery. Run: python tests/test_mechanics.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import METHODS, build_example, collate, load_split  # noqa: E402
from train import DEFAULTS, load_model, to_dev  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
torch.manual_seed(0)


def main():
    cfg = dict(DEFAULTS, method="enc_coconut")
    model, tok = load_model(cfg)
    model.eval()
    data = load_split(os.path.join(ROOT, "data/prosqa/valid.json"), tok, 4)

    # 1. sequence construction for every method / a few stages
    for meth in METHODS:
        c = dict(cfg, method=meth)
        for st in (0, 2, 7):
            it = build_example(data[0], meth, st, c, tok)
            enc_tail = tok.tk.decode(it["enc"][-12:])
            tgt = tok.tk.decode([t for t in it["labels"] if t != -100])
            print(f"{meth:20s} st={st} n_slots={it['n_slots']} enc_tail=...{enc_tail!r} | dec_prefix={it['dec_prefix']} | target={tgt[:60]!r}")

    # 2. option (b) causality: fed-back vector i must equal final-pass output at the preceding position,
    #    and question encodings must be independent of slot contents.
    model.method, model.spec = "enc_coconut", METHODS["enc_coconut"]
    c = dict(cfg, method="enc_coconut")
    items = [build_example(ex, "enc_coconut", 3, c, tok, with_target=True) for ex in data]
    b = to_dev(collate(items, tok))
    with torch.no_grad():
        # 2a. cached (production) path == naive K+1-pass path: compare fed-back vectors and decoder loss
        hc, mc, trc = model.encode(b, return_trace=True)
        hn, mn, trn = model.encode(b, return_trace=True, naive=True)
        err = max((a - z).abs().max().item() for a, z in zip(trc, trn))
        print(f"[cached==naive] max |fed-back diff| = {err:.2e}")
        assert err < 2e-3 * max(1.0, trn[0].abs().max().item()), err
        loss_c = model(b).item()
        orig = model.encode
        model.encode = lambda bb, **kw: orig(bb, naive=True, **kw)
        loss_n = model(b).item()
        model.encode = orig
        print(f"[cached==naive] loss cached={loss_c:.5f} naive={loss_n:.5f}")
        assert abs(loss_c - loss_n) < 1e-3
        h, _, trace = model.encode(b, return_trace=True, naive=True)
        ar = torch.arange(len(items), device="cuda")
        for i, src in enumerate(trace):
            err = (h[ar, b["slot_start"].cuda() + i - 1] - src).abs().max().item()
            print(f"[causality] slot {i}: |final_out(prev pos) - fed_back| = {err:.2e}")
            assert err < 1e-3, err
        # question part unchanged vs. a single pass with no feedback
        emb = model.enc.embed_tokens(b["enc"])
        h0 = model._run_enc(emb, model.enc_mask(b["enc_attn"], b["prefix_len"], emb.dtype))
        P = int(b["prefix_len"].min())
        err = (h0[:, :P] - h[:, :P]).abs().max().item()
        print(f"[prefix independence] max diff on question positions = {err:.2e}")
        assert err < 1e-3
        # D2 scale check
        tok_norm = (model.enc.embed_tokens.weight[1000:5000].norm(dim=-1) * model.scale).mean().item()
        fb_norm = torch.stack(trace).norm(dim=-1).mean().item()
        print(f"[D2 scale] mean |token emb * sqrt(d)| = {tok_norm:.1f}; mean |fed-back h| (enters residual as-is) = {fb_norm:.1f}")

    # 3. decoder-coconut causality + 4. cached greedy == teacher-forced argmax, for several methods
    for meth in ("cot", "enc_coconut", "dec_coconut", "enc_parallel", "enc_pause"):
        model.method, model.spec = meth, METHODS[meth]
        c = dict(cfg, method=meth)
        items = [build_example(ex, meth, 2, c, tok, with_target=False) for ex in data]
        b = to_dev(collate(items, tok))
        with torch.no_grad():
            gen = model.generate(b, max_new_tokens=12)
            # teacher-forced recompute without cache
            enc_h, enc_m = model.encode(b)
            dec_emb = model.dec.embed_tokens(b["dec_prefix"])
            if meth == "dec_coconut":
                dec_emb = model._dec_latent_embeds(dec_emb, enc_h, enc_m, b["n_slots"], b["dec_slot_start"])
            ok = True
            for bi, g in enumerate(gen):
                if not g:
                    continue
                ge = model.dec.embed_tokens(torch.tensor(g, device="cuda"))[None]
                e = torch.cat([dec_emb[bi : bi + 1], ge], 1)
                hh = model.dec(inputs_embeds=e, encoder_hidden_states=enc_h[bi : bi + 1],
                               encoder_attention_mask=enc_m[bi : bi + 1], use_cache=False).last_hidden_state
                am = model._logits(hh).argmax(-1)[0]
                P = dec_emb.shape[1]
                tf = am[P - 1 : P - 1 + len(g)].tolist()
                ok &= tf == g
            print(f"[cache==teacher-forced] {meth}: {ok}  sample={tok.tk.decode(gen[0])!r}")
            assert ok
    # D18 bottleneck: the decoder loss has exactly zero gradient w.r.t. encoder states at question positions
    for meth in ("enc_coconut", "enc_pause_curr"):
        cfgb = dict(DEFAULTS, method=meth, bottleneck=True)
        mb, _ = load_model(cfgb)
        itb = [build_example(ex, meth, 3, cfgb, tok) for ex in data[:8]]
        bb = to_dev(collate(itb, tok))
        orig = mb.encode
        with torch.no_grad():
            hb, mm = orig(bb)
        hl = hb.detach().clone().requires_grad_(True)
        mb.encode = lambda batch, return_trace=False, intervene=None, naive=False: (hl, mm)
        mb(bb).backward()
        g = hl.grad.norm(dim=-1)
        pre = torch.arange(g.shape[1], device=g.device)[None] < bb["prefix_len"].cuda()[:, None]
        print(f"[bottleneck] {meth}: max grad at question positions {g[pre].max().item()}, visible {mm.sum(1).tolist()}")
        assert g[pre].max().item() == 0 and (mm.sum(1) == bb["n_slots"] + 1).all()
        del mb
    print("ALL MECHANICS TESTS PASSED")


if __name__ == "__main__":
    main()
