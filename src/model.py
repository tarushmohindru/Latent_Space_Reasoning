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
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from data import METHODS


class LatentT5(nn.Module):
    def __init__(self, hf_model, tok, method, n_passes_parallel=None):
        super().__init__()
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

    # ---------------------------------------------------------------- encoder
    def encode(self, batch, return_trace=False, intervene=None):
        """Returns encoder hidden states (B,L,d). With return_trace, also the list of fed-back latent vectors."""
        ids, attn = batch["enc"], batch["enc_attn"]
        emb = self.enc.embed_tokens(ids)
        dtype = torch.bfloat16 if torch.is_autocast_enabled() else emb.dtype
        mask = self.enc_mask(attn, batch["prefix_len"], dtype)
        K = batch["n_slots"]
        trace = []
        feedback = self.spec["loc"] == "enc" and self.spec["slot"] == "latent" and K > 0
        if not feedback:
            h = self._run_enc(emb, mask)
            return (h, trace) if return_trace else h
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
            return (h, trace) if return_trace else h
        for i in range(K):  # option (b): sequential, K+1 passes total (Coconut)
            h = self._run_enc(emb, mask)
            src = h[ar, s0 + i - 1]  # output at the position preceding slot i (<bot> for i=0)
            if intervene is not None:
                src = intervene(i, src, batch)
            trace.append(src)
            emb = emb.index_put((ar, s0 + i), (src / self.scale).to(emb.dtype))
        h = self._run_enc(emb, mask)
        return (h, trace) if return_trace else h

    # ---------------------------------------------------------------- decoder
    def _logits(self, h):
        logits = self.m.lm_head(h).float()
        if self.softcap is not None:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits

    def _dec_latent_embeds(self, dec_emb, enc_h, enc_attn, K, s0, trace=None):
        """Decoder-side Coconut feedback on positions s0..s0+K-1 (uniform across batch). K passes."""
        for i in range(K):
            h = self.dec(
                inputs_embeds=dec_emb[:, : s0 + i], encoder_hidden_states=enc_h, encoder_attention_mask=enc_attn,
                use_cache=False,
            ).last_hidden_state
            src = h[:, -1]
            if trace is not None:
                trace.append(src)
            idx = torch.full((dec_emb.shape[0],), s0 + i, device=dec_emb.device)
            ar = torch.arange(dec_emb.shape[0], device=dec_emb.device)
            dec_emb = dec_emb.index_put((ar, idx), (src / self.scale).to(dec_emb.dtype))
        return dec_emb

    def forward(self, batch):
        enc_h = self.encode(batch)
        dec_emb = self.dec.embed_tokens(batch["dec_in"])
        K = batch["n_slots"]
        if self.spec["loc"] == "dec" and self.spec["slot"] == "latent" and K > 0:
            dec_emb = self._dec_latent_embeds(dec_emb, enc_h, batch["enc_attn"], K, batch["dec_slot_start"])
        h = self.dec(
            inputs_embeds=dec_emb, attention_mask=batch["dec_attn"], encoder_hidden_states=enc_h,
            encoder_attention_mask=batch["enc_attn"], use_cache=False,
        ).last_hidden_state
        labels = batch["labels"]
        sel = labels != -100
        logits = self._logits(h[sel])
        loss = F.cross_entropy(logits, labels[sel])
        return loss

    @torch.no_grad()
    def generate(self, batch, max_new_tokens=128, intervene=None):
        """Greedy decoding with KV cache. Returns list[list[int]] of generated tokens (without eos)."""
        enc_h = self.encode(batch, intervene=intervene)
        enc_attn = batch["enc_attn"]
        dec_emb = self.dec.embed_tokens(batch["dec_prefix"])
        K = batch["n_slots"]
        if self.spec["loc"] == "dec" and self.spec["slot"] == "latent" and K > 0:
            dec_emb = self._dec_latent_embeds(dec_emb, enc_h, enc_attn, K, batch["dec_slot_start"])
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
