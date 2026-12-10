"""Latent-reasoning wrapper around T5GemmaForConditionalGeneration.

Encoder-side Coconut (DECISIONS.md D1 option b): encoder input = [BOS Q <bot>] l_1..l_K <eot>, prefix-LM mask
(prefix bidirectional, slots causal), K+1 encoder passes; input of l_i := last-layer output at the preceding
position / sqrt(d) (D2). Option (a) "parallel": bidirectional mask, every slot's input := its own output / sqrt(d),
N passes. Decoder-side Coconut: the same recurrence on decoder positions [bos <bot> l_1..l_K <eot>].
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from data import METHODS


class _KV:
    """Minimal cache: T5GemmaSelfAttention calls cache.update(k, v, layer_idx) and attends to the result."""

    def __init__(self):
        self.k, self.v = {}, {}

    def update(self, k, v, layer_idx, **kwargs):
        if layer_idx in self.k:
            k = torch.cat([self.k[layer_idx], k], 2)
            v = torch.cat([self.v[layer_idx], v], 2)
        self.k[layer_idx], self.v[layer_idx] = k, v
        return k, v


class LatentT5(nn.Module):
    def __init__(self, hf_model, tok, method, n_passes_parallel=None, bottleneck=False):
        super().__init__()
        assert not bottleneck or METHODS[method]["loc"] == "enc", "bottleneck is defined for encoder-side methods only"
        self.bottleneck = bottleneck
        self.m = hf_model
        self.tok = tok
        self.method = method
        self.spec = METHODS[method]
        self.enc = hf_model.model.encoder
        self.dec = hf_model.model.decoder
        self.d = hf_model.config.encoder.hidden_size
        self.scale = math.sqrt(self.d)
        self.softcap = hf_model.config.decoder.final_logit_softcapping
        self.n_passes_parallel = n_passes_parallel  # None -> K+1 (compute-matched to option b)

    # ---------------------------------------------------------------- masks
    def enc_mask(self, enc_attn, prefix_len, dtype):
        """Additive 4D mask. Prefix-LM for methods with encoder slots (except 'parallel'), else bidirectional."""
        B, L = enc_attn.shape
        dev = enc_attn.device
        key_ok = enc_attn.bool()[:, None, :]  # B,1,L
        if self.spec["loc"] == "enc" and self.method != "enc_parallel":
            pos = torch.arange(L, device=dev)
            q = pos[None, :, None]
            k = pos[None, None, :]
            P = prefix_len.to(dev)[:, None, None]
            allowed = ((q < P) & (k < P)) | ((q >= P) & (k <= q))
            allowed = allowed & key_ok
        else:
            allowed = key_ok.expand(B, L, L)
        m = torch.zeros((B, 1, L, L), dtype=dtype, device=dev)
        m = m.masked_fill(~allowed[:, None], torch.finfo(dtype).min)
        return {"full_attention": m, "sliding_attention": m}

    def _run_enc(self, emb, mask):
        return self.enc(inputs_embeds=emb, attention_mask=mask).last_hidden_state

    def _enc_step(self, emb, pos_ids, mask4d, kv):
        """Encoder forward on new positions only, attending to cached K/V of earlier positions.
        Re-implements T5GemmaEncoderLayer.forward (dropout is 0) but passes a cache to self-attention."""
        h = emb * torch.tensor(self.scale, dtype=emb.dtype)
        pe = self.enc.rotary_emb(h, pos_ids)
        for layer in self.enc.layers:
            r = h
            x = layer.pre_self_attn_layernorm(h)
            x, _ = layer.self_attn(hidden_states=x, position_embeddings=pe, attention_mask=mask4d, cache=kv)
            h = r + layer.post_self_attn_layernorm(x)
            r = h
            h = r + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
        return self.enc.norm(h)

    def _encode_cached(self, batch, trace, intervene):
        """Option (b), mathematically identical to the naive K+1-pass version (tests/test_mechanics.py) but the
        question prefix is encoded once and each latent slot is one incremental step (as Coconut does with its KV
        cache). Returns encoder states laid out as [prefix (padded to Pmax) ; slots ; <eot>] and the 2D mask."""
        ids, P = batch["enc"], batch["prefix_len"].to(batch["enc"].device)
        B, K, dev = ids.shape[0], batch["n_slots"], ids.device
        Pmax = int(P.max())
        ar = torch.arange(B, device=dev)
        pre_ids = ids[:, :Pmax]
        pre_valid = torch.arange(Pmax, device=dev)[None] < P[:, None]  # B,Pmax
        emb = self.enc.embed_tokens(pre_ids)
        dtype = torch.bfloat16 if torch.is_autocast_enabled() else emb.dtype
        neg = torch.finfo(dtype).min

        def mask_for(n_new, n_slots_so_far):
            keys = torch.cat([pre_valid, torch.ones(B, n_slots_so_far, dtype=torch.bool, device=dev)], 1)
            m = torch.zeros(B, 1, n_new, keys.shape[1], dtype=dtype, device=dev)
            return m.masked_fill(~keys[:, None, None, :], neg)

        kv = _KV()
        pos = torch.arange(Pmax, device=dev)[None].expand(B, -1)
        h_pre = self._enc_step(emb, pos, mask_for(Pmax, 0), kv)
        src = h_pre[ar, P - 1]  # output at <bot>
        outs = []
        for i in range(K + 1):  # K latent slots, then <eot>
            if i < K:
                if intervene is not None:
                    src = intervene(i, src, batch)
                trace.append(src)
                x = (src / self.scale).to(emb.dtype)[:, None]
            else:
                x = self.enc.embed_tokens(torch.full((B, 1), self.tok.eot, device=dev))
            o = self._enc_step(x, (P + i)[:, None], mask_for(1, i + 1), kv)[:, 0]
            outs.append(o)
            src = o
        h = torch.cat([h_pre, torch.stack(outs, 1)], 1)
        m2 = torch.cat([pre_valid, torch.ones(B, K + 1, dtype=torch.bool, device=dev)], 1).long()
        return h, m2

    # ---------------------------------------------------------------- encoder
    def encode(self, batch, return_trace=False, intervene=None, naive=False):
        """Returns (encoder hidden states (B,L,d), 2D encoder mask (B,L)) [+ list of fed-back latent vectors].
        bottleneck (D18): the decoder's cross-attention mask keeps only positions at or after prefix_len (the slots and <eot>), so
        question information can reach the decoder only through them. Both encoder layouts keep the slots after prefix_len."""
        out = self._encode(batch, return_trace, intervene, naive)
        if not self.bottleneck:
            return out
        h, m2 = out[0], out[1]
        P = batch["prefix_len"].to(m2.device)
        keep = torch.arange(m2.shape[1], device=m2.device)[None] >= P[:, None]
        m2 = m2 * keep.to(m2.dtype)
        return (h, m2) + tuple(out[2:])

    def _encode(self, batch, return_trace=False, intervene=None, naive=False):
        ids, attn = batch["enc"], batch["enc_attn"]
        K = batch["n_slots"]
        trace = []
        feedback = self.spec["loc"] == "enc" and self.spec["slot"] == "latent" and K > 0
        if feedback and self.method != "enc_parallel" and not naive:
            h, m2 = self._encode_cached(batch, trace, intervene)
            return (h, m2, trace) if return_trace else (h, m2)
        emb = self.enc.embed_tokens(ids)
        dtype = torch.bfloat16 if torch.is_autocast_enabled() else emb.dtype
        mask = self.enc_mask(attn, batch["prefix_len"], dtype)
        if not feedback:
            h = self._run_enc(emb, mask)
            return (h, attn, trace) if return_trace else (h, attn)
        B = ids.shape[0]
        ar = torch.arange(B, device=ids.device)
        s0 = batch["slot_start"].to(ids.device)
        if self.method == "enc_parallel":
            N = self.n_passes_parallel or (K + 1)
            slot_pos = s0[:, None] + torch.arange(K, device=ids.device)[None]  # B,K
            for _ in range(N - 1):
                h = self._run_enc(emb, mask)
                new = h[ar[:, None], slot_pos] / self.scale  # B,K,d
                trace.append(new * self.scale)
                emb = emb.index_put((ar[:, None].expand_as(slot_pos), slot_pos), new.to(emb.dtype))
            h = self._run_enc(emb, mask)
            return (h, attn, trace) if return_trace else (h, attn)
        for i in range(K):  # option (b): sequential, K+1 passes total (Coconut)
            h = self._run_enc(emb, mask)
            src = h[ar, s0 + i - 1]  # output at the position preceding slot i (<bot> for i=0)
            if intervene is not None:
                src = intervene(i, src, batch)
            trace.append(src)
            emb = emb.index_put((ar, s0 + i), (src / self.scale).to(emb.dtype))
        h = self._run_enc(emb, mask)
        return (h, attn, trace) if return_trace else (h, attn)

    # ---------------------------------------------------------------- decoder
    def _logits(self, h):
        logits = self.m.lm_head(h).float()
        if self.softcap is not None:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits

    def _dec_latent_embeds(self, dec_emb, enc_h, enc_attn, K, s0, trace=None, intervene=None, batch=None):
        """Decoder-side Coconut feedback on positions s0..s0+K-1 (uniform across batch). K passes."""
        for i in range(K):
            h = self.dec(
                inputs_embeds=dec_emb[:, : s0 + i], encoder_hidden_states=enc_h, encoder_attention_mask=enc_attn,
                use_cache=False,
            ).last_hidden_state
            src = h[:, -1]
            if intervene is not None:
                src = intervene(i, src, batch)
            if trace is not None:
                trace.append(src)
            idx = torch.full((dec_emb.shape[0],), s0 + i, device=dec_emb.device)
            ar = torch.arange(dec_emb.shape[0], device=dec_emb.device)
            dec_emb = dec_emb.index_put((ar, idx), (src / self.scale).to(dec_emb.dtype))
        return dec_emb

    def forward(self, batch, intervene=None):
        enc_h, enc_attn = self.encode(batch, intervene=intervene)
        dec_emb = self.dec.embed_tokens(batch["dec_in"])
        K = batch["n_slots"]
        if self.spec["loc"] == "dec" and self.spec["slot"] == "latent" and K > 0:
            dec_emb = self._dec_latent_embeds(dec_emb, enc_h, enc_attn, K, batch["dec_slot_start"],
                                              intervene=intervene, batch=batch)
        h = self.dec(
            inputs_embeds=dec_emb, attention_mask=batch["dec_attn"], encoder_hidden_states=enc_h,
            encoder_attention_mask=enc_attn, use_cache=False,
        ).last_hidden_state
        labels = batch["labels"]
        sel = labels != -100
        return self._chunked_ce(h[sel], labels[sel])

    def optimize(self, compile_blocks=True, compile_ce=True):
        """Speed-only changes (D16): compile attention / MLP / norm submodules in place (state_dict keys unchanged) and
        the per-chunk LM-head + softcap + CE. Same math; kernels fused by inductor."""
        if compile_blocks:
            for layer in list(self.enc.layers) + list(self.dec.layers):
                for name, mod in layer.named_children():
                    if name in ("self_attn", "cross_attn", "mlp"):
                        mod.compile(dynamic=True)
        if compile_ce:
            self._ce_part = torch.compile(self._ce_part_eager, dynamic=True)

    def _ce_part_eager(self, hh, yy):
        return F.cross_entropy(self._logits(hh), yy, reduction="sum")

    def _chunked_ce(self, h, y, chunk=1024):
        """Mean CE over label tokens; logits for at most `chunk` tokens exist at once (recomputed in backward).
        Identical to F.cross_entropy(self._logits(h), y) (tests/test_mechanics.py)."""
        part = getattr(self, "_ce_part", None) or self._ce_part_eager
        total = 0.0
        for i in range(0, h.shape[0], chunk):
            hh, yy = h[i : i + chunk], y[i : i + chunk]
            if torch.is_grad_enabled():
                total = total + torch.utils.checkpoint.checkpoint(part, hh, yy, use_reentrant=False)
            else:
                total = total + part(hh, yy)
        return total / h.shape[0]

    @torch.no_grad()
    def generate(self, batch, max_new_tokens=128, intervene=None):
        """Greedy decoding with KV cache. Returns list[list[int]] of generated tokens (without eos)."""
        enc_h, enc_attn = self.encode(batch, intervene=intervene)
        dec_emb = self.dec.embed_tokens(batch["dec_prefix"])
        K = batch["n_slots"]
        if self.spec["loc"] == "dec" and self.spec["slot"] == "latent" and K > 0:
            dec_emb = self._dec_latent_embeds(dec_emb, enc_h, enc_attn, K, batch["dec_slot_start"],
                                              intervene=intervene, batch=batch)
        B = dec_emb.shape[0]
        cache = EncoderDecoderCache(DynamicCache(config=self.dec.config), DynamicCache())
        out = self.dec(
            inputs_embeds=dec_emb, encoder_hidden_states=enc_h, encoder_attention_mask=enc_attn,
            use_cache=True, cache=cache,
        )
        cache = out.cache
        nxt = self._logits(out.last_hidden_state[:, -1]).argmax(-1)
        gen = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=nxt.device)
        stop = torch.tensor([self.tok.eos, 107], device=nxt.device)
        for _ in range(max_new_tokens):
            done = done | torch.isin(nxt, stop)
            for b in range(B):
                if not done[b]:
                    gen[b].append(int(nxt[b]))
            if bool(done.all()):
                break
            out = self.dec(
                input_ids=nxt[:, None], encoder_hidden_states=enc_h, encoder_attention_mask=enc_attn,
                use_cache=True, cache=cache,
            )
            cache = out.cache
            nxt = self._logits(out.last_hidden_state[:, -1]).argmax(-1)
        return gen

    @torch.no_grad()
    def latent_trace(self, batch):
        """Clean fed-back latent vectors, list of K tensors (B,d), for encoder- or decoder-side Coconut."""
        if self.spec["loc"] == "enc":
            return self.encode(batch, return_trace=True)[2]
        enc_h, enc_attn = self.encode(batch)
        trace = []
        dec_emb = self.dec.embed_tokens(batch["dec_prefix"])
        self._dec_latent_embeds(dec_emb, enc_h, enc_attn, batch["n_slots"], batch["dec_slot_start"], trace=trace)
        return trace
