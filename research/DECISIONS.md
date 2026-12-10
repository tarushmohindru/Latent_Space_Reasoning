# DECISIONS

One entry per decision. Format: date · decision · options considered · reason · what would make us reverse it.

---

## D0 — Sources read before design (2026-12-10)

- **Coconut paper**, arXiv:2412.06769 (HTML v4). Key facts used below:
  - Base model: GPT-2. lr 1e-4, effective batch 128.
  - ProsQA/ProntoQA: c=1, 6 stages, 5 epochs per stage, 50 epochs total.
  - GSM8K: c=2, 3 stages plus a final stage, initialised from a CoT checkpoint.
  - The optimizer is reset at every stage. The checkpoint is chosen by validation accuracy.
  - At test time, the number of thoughts matches the last training stage.
  - Published GPT-2 accuracy on ProsQA: CoT 77.5±1.9, No-CoT 76.7±1.0, Coconut 97.0±0.3, Pause 75.9±0.7,
    w/o-curriculum 76.1±0.2, w/o-thought 95.5±1.1, pause-as-thought 96.6±0.8.
  - Important: on ProsQA, most of Coconut's gain is already obtained by the curriculum alone (w/o-thought,
    pause-as-thought). Our controls must separate "latent feedback" from "curriculum".
- **Official code**, facebookresearch/coconut @ 27273cb (`coconut.py`, `dataset.py`, `run.py`, `args/*.yaml`).
  - A latent token's input embedding is the last-layer hidden state at the position before it. This takes
    n_latent + 1 sequential forward passes.
  - The training sequence is `Q <bot> <latent>×(k·c) <eot> steps[k:] ### answer <eos>`.
  - Loss is computed on the remaining steps and the answer only.
  - `pad_latent_to_max=True`: every example at stage k has min(k, max_stage)·c latents.
  - New tokens are initialised from the embedding of "<<".
- **T5Gemma model card** (google/t5gemma-s-s-prefixlm) and the transformers 5.27 implementation
  (`modeling_t5gemma.py`):
  - S-S size: 8-layer encoder and 8-layer decoder, d=512, vocab 256k, 312.5M parameters (mostly the two
    131M-parameter embedding tables).
  - Encoder and decoder embeddings are **not** shared. The decoder embedding is tied to the LM head.
  - **Inputs are multiplied by √d** inside both stacks. Outputs pass through a final RMSNorm.
  - Attention-logit softcap 50 and final-logit softcap 30, so eager attention is used.
  - The encoder accepts `inputs_embeds` and a dict of precomputed 4D masks.
  - The tokenizer adds no BOS/EOS. bos=2, eos=1, pad=0. Unused tokens `<unused0..98>` (ids 7..) exist.

## D1 — How to put Coconut into a bidirectional encoder (2026-12-10) — **the key design problem**

Coconut works because a decoder is autoregressive: thought i+1's input is thought i's output, giving a
chain of k·c sequential passes ("depth through recurrence"). A T5Gemma encoder is bidirectional and runs
once. Notation: Q = question tokens (with BOS), K = number of latent slots, N = number of encoder passes,
L = encoder layers.

### Option (a): parallel iterative refinement
Append `<bot> s_1..s_K <eot>` to the encoder input and keep full bidirectional attention. Run N encoder
passes. After each pass, every slot's input becomes its own last-layer output, scaled by 1/√d.
- **Pros:** keeps the encoder's native bidirectional attention. All slots update together, so it is cheap
  in wall-clock terms. It is simple to implement.
- **Cons:** there is no order among thoughts, so "thought i = step i" alignment, which the curriculum and
  the probing depend on, is lost. Q tokens attend to the slots, so the question encoding drifts between
  passes. K and N are two separate knobs, and the curriculum has to choose how each grows with the stage.
  This is closer to a looped or universal transformer than to Coconut.
- **Cost:** N × encoder(|Q|+K+2).
- **Faithfulness:** medium-low. It keeps "hidden state fed back as input" but loses the sequential chain.

### Option (b): sequential latent slots with a causal mask on the slots only (prefix-LM mask in the encoder)
The encoder input is `[BOS Q <bot>] l_1 .. l_K <eot>`, with this mask:
- The prefix `[BOS Q <bot>]` attends bidirectionally to the prefix only. Encoding the question is
  therefore exactly the pretrained bidirectional encoder.
- l_i attends to the prefix and to l_1..l_i.
- `<eot>` attends to everything.
- In effect the encoder becomes a prefix-LM over [question | thoughts]. This matches T5Gemma's PrefixLM
  adaptation objective.

Each l_i's input embedding is the last-layer output at the preceding position (`<bot>` for l_1), scaled by
1/√d. This is Coconut's rule exactly. It takes K+1 encoder passes. The decoder cross-attends to the whole
final encoder output: question, thoughts and `<eot>`. It then generates only the remaining CoT steps and
the answer, and only the answer in the final stage.
- **Pros:** the most faithful mapping. Thought i depends only on the question and thoughts before i, so
  "first k steps → first k·c thoughts" keeps its meaning, and probing thought i against step i or the BFS
  frontier is well defined. The question encoding is unchanged from pretraining. N is tied to K
  (N = K+1), the same as Coconut, so there is one knob.
- **Cons:** sequential, needing K+1 passes. This implementation recomputes the whole sequence each pass
  instead of caching question key/values, which costs about (K+1)× the encoder FLOPs. That is affordable
  at |Q|≈310–500 tokens and K≤6. Causal attention among slots is new to the encoder, but the slot
  positions are new anyway.
- **Cost:** (K+1) × encoder(|Q|+K+2), plus one decoder pass. Caching could cut this to about
  1 × encoder(|Q|) + K small passes. Not needed at this scale; logged in OPEN_QUESTIONS.
- **Faithfulness:** high. The same recurrence and the same number of sequential passes as Coconut. The
  only change is that the thoughts sit in the encoder and the decoder reads them through cross-attention.

### Option (c): a small recurrent module on top of the encoder
A new, small module (GRU or a 1–2 layer transformer) reads the encoder output and writes K latent
vectors autoregressively. The decoder cross-attends to [encoder output ; latents].
- **Pros:** cheap, and leaves the encoder untouched.
- **Cons:** the "thoughts" are computed by new, randomly initialised parameters, not by the pretrained
  network. Coconut's central idea is that the language model's own computation produces the thoughts.
  It adds a parameter-count confound, and the module may simply act as a learned summary.
- **Cost:** negligible compute, plus new parameters.
- **Faithfulness:** low.

### Decision
**Main method: option (b).** It is the only option where Coconut's recurrence (last hidden state → next
input, K+1 sequential passes, thought i ↔ step i under the curriculum) carries over unchanged. The
bidirectional question encoding is kept, so the encoder's pretrained strength is not given up.

**Option (a) is kept as an ablation** ("parallel refinement", N passes, bidirectional). It tests whether
ordering and causality among thoughts matter. Option (c) is deferred and is the lowest priority. See
OPEN_QUESTIONS.

**Reverse if:** (b) cannot train stably, meaning loss spikes or divergence at stage transitions not fixed by
the scale fix in D2, or if (a) clearly beats (b) at equal compute. In that case (a) becomes the main method
and the probing analysis is redesigned around passes instead of positions.

## D2 — Scale of the fed-back hidden state (2026-12-10)
Both T5Gemma stacks multiply `inputs_embeds` by √d (=22.6) and end in RMSNorm. Coconut on GPT-2 feeds
the post-ln_f hidden state in directly, with no scaling. **Decision:** feed `h / √d`, so that after the
model's own normalizer the residual stream at layer 0 receives exactly `h`. Options considered: raw `h`
(22.6× too large once the normalizer is applied), or a learned linear projection (adds parameters and moves
away from Coconut).
**Reverse if:** training is unstable or the norms do not match. This will be checked empirically: the norm
of the fed-back vector against the norm of the token embedding × √d.

## D3 — Special tokens (2026-12-10)
`<bot>` = `<unused0>` (id 7), `<eot>` = `<unused1>` (8), `<latent>` = `<unused2>` (9), `<pause>` = `<unused3>` (10).
Reusing unused ids avoids resizing the two 256k×512 embedding tables. Following Coconut, each is initialised
from the embedding of `<<` (id 5539) in both the encoder and decoder embedding tables. The decoder
table is tied to the LM head, as in GPT-2.
**Reverse if:** never needed, since this is cosmetic.

## D4 — Sequence formats (2026-12-10)
- Encoder: `<bos> question\n [method-specific slots] <eos>`. BOS is added explicitly; the tokenizer adds none.
- Decoder target: `steps[k:] joined by \n` + `\n### answer` + `<eos>`. Decoder input = `<bos>` + target[:-1]
  (T5Gemma `_shift_right` convention). Answer extraction follows Coconut: the text after the last `#`, stripped.

## D5 — Methods and controls (2026-12-10)
All run on the same T5Gemma S-S model, with the same data, optimizer, batch, epoch budget and
checkpoint selection.

| id | where the "thinking" is | curriculum | feedback | maps to |
|---|---|---|---|---|
| `nocot` | none | no | – | baseline 1 |
| `cot` | decoder writes the steps | no | – | baseline 2 |
| `dec_coconut` | decoder latents, `<bot> l×k <eot>` at the start of the decoder | yes | yes | baseline 3 |
| `enc_pause` | K `<pause>` slots in the encoder, prefix-LM mask, 1 pass | no | no | baseline 4 (pure compute/slots) |
| `enc_coconut` | encoder latents, option (b) | yes | yes | **method** |
| `enc_coconut_nocurr` | option (b), last stage only | no | yes | ablation: curriculum |
| `enc_pause_curr` | `<pause>` slots in place of latents | yes | no | ablation: "pause as thought" (feedback vs curriculum) |
| `enc_nothought` | curriculum, no slots (steps simply dropped) | yes | – | ablation: "w/o thought" (iCoT-like) |
| `enc_parallel` | option (a), K slots and N passes, bidirectional | yes | yes | ablation: ordering |

Reason: the paper's own ablations show that on ProsQA the curriculum explains most of the gain. Without
`enc_pause_curr` and `enc_nothought`, a positive `enc_coconut` result would not support the claim of
"latent reasoning".

## D6 — Training recipe (2026-12-10)
Copied from Coconut, `args/prosqa_coconut.yaml`:
- AdamW, lr 1e-4, wd 0.01, effective batch 128 (micro-batch with accumulation), optimizer reset at each stage.
- c=1, 6 stages, 5 epochs per stage, 50 epochs total. `pad_latent_to_max=True`.
- Validation accuracy (greedy) every epoch; the best-validation checkpoint is evaluated on test.
- Non-curriculum methods get the same 50 epochs and the same checkpoint selection.
- bf16 autocast with fp32 master weights. Gradient checkpointing only if memory requires it.

Deviations: a single GPU instead of 4 × A100, so accumulation is used. T5Gemma S-S instead of GPT-2.
**Reverse if:** the per-run time estimate exceeds the budget. Then the epoch count is cut uniformly for
**all** methods and logged here.

## D7 — Task order (2026-12-10)
ProsQA first: the data is in the Coconut repo, it is small, and it shows the largest Coconut effect.
ProntoQA second: it must be generated with the official ProntoQA generator at the commit the paper used.
GSM8K last and only if time allows: the 385k-example augmented training set × 25 epochs is likely over
budget on one MIG slice. If run, it may use a subset, which must be logged.

## D8 — Pre-registered falsification criteria (2026-12-10)
Written before any results. The encoder-latent idea **fails** on a task if any of these hold
(mean ± std over 3 seeds; "≈" means the difference is within one pooled std):
- **F1:** `enc_coconut` ≤ `nocot` or ≈ `enc_pause` → no benefit beyond extra slots.
- **F2:** `enc_coconut` ≈ `enc_pause_curr` or ≈ `enc_nothought` → the gain comes from the curriculum, not
  from latent feedback. It is "reasoning in the curriculum", not in the latents.
- **F3:** `enc_coconut` is clearly below `cot` and gives no token saving that compensates.
- **F4:** accuracy does not increase with K. This tests whether the latents act as reasoning steps.
- **F5 (intervention):** at test time, replacing the fed-back latents with (i) the `<latent>` constant
  embedding, (ii) latents from a different question, or (iii) shuffled order leaves accuracy unchanged →
  the decoder does not use the latent content.
- **F6 (probing):** linear probes on the latent vectors do not decode the step-i node/frontier above a
  question-only-encoding baseline.
The idea is **supported** only if F1, F2, F5 and F6 all fail to trigger.

## D2 (evidence added 2026-12-10)
Measured on ProsQA questions: T5Gemma-S encoder, mean ‖token emb × √d‖ = 20.6 against mean ‖fed-back h‖ = 150.5 (7.3×).
GPT-2 (what Coconut used): mean ‖wte‖ = 3.96 against mean ‖last hidden, post-ln_f‖ = 242.6 (61×). The original method
therefore already feeds back vectors far larger than token embeddings, and `h/√d` is faithful (milder, in fact).
No rescaling. Possible ablation: norm-matched feedback (OPEN_QUESTIONS).

## D9 — KV-cached encoder latents (2026-12-10)
Decision: implement option (b) as one prefix pass plus K+1 single-token incremental encoder steps with cached
K/V (`LatentT5._encode_cached`), instead of K+1 full passes. Under the prefix-LM mask the prefix never attends to the
slots, so its K/V are identical in every pass, and the two implementations are mathematically equal.
`tests/test_mechanics.py` checks this: fed-back vectors match to 1e-5 and the loss is identical. Coconut does the
same with its decoder KV cache.
Options: naive full passes (OOM at K=4 with micro-batch 32, about 5 h per run), gradient checkpointing (fixes
memory, not time), smaller micro-batch (slower).
Reason: memory and time. It also makes the wall-clock comparison fair to the method.
Reverse if: the equality test ever fails.
`enc_parallel` (option a) cannot be cached because it is bidirectional, so it uses gradient checkpointing (`grad_ckpt: true`).

## D10 — ProntoQA data (2026-12-10)
Generated with the official ProntoQA repo at the commit Coconut names (f0145b8), using the exact command from the
Coconut README (5-hop, fictional ontology, random ordering, 10,000 trials). It was then preprocessed with logic
identical to `coconut/preprocessing/prontoqa.py` (9000/200/800 split). Result: 10,000 examples, all with 6 steps,
answers True 4917 / False 5083. md5 of train/valid/test is recorded in `data/prontoqa/MD5`.
The generator seeds `random` and `numpy` with a fixed default (`--seed 62471893`), so these instances are very
likely the paper's exact ones. This would only fail if Python or numpy RNG behaviour differs across versions.
Not verified against the paper's files, which are not distributed.

## D11 — Learning rate and clipping: a deviation from Coconut's 1e-4 (2026-12-10)
Evidence: see EXPERIMENTS p2b. With lr 1e-4, T5Gemma-S collapses to a constant answer on ProsQA (validation about 0%), and fails
to memorise 64 examples. My loss is verified equal to HF's.
Decision: select the lr on **validation accuracy of the two baselines only** (nocot, cot), from {1e-5, 3e-5}, with 3 epochs
each, then use it for **all** methods. Add grad-norm clipping at 1.0 for all methods, because the initial grad norm is about 2000 and
optimizer resets at stage switches cause loss spikes (p2 tiny: 10 → 20 at stage 1). The method itself is not tuned. This avoids
choosing a learning rate that favours encoder latents.
Options: keep 1e-4 (fails), tune per method (unfair and expensive), warmup plus 1e-4 (untested, more knobs).
Reverse if: the chosen lr makes a curriculum method diverge at stage switches. Then add a short warmup after each
optimizer reset, for all curriculum methods, and log it.

## D12 — Scope change: no time cap; GSM8K at the full protocol; multiplication added (2026-12-10)
The user removed the ~6 h per-run limit ("unlimited access to the GPU"). The lr sweep showed ProsQA is close to the ceiling for
T5Gemma-S: CoT reaches 98.7% validation after 2 epochs and No-CoT 88% after 3 (lr 1e-5). The No-CoT to CoT gap (~11 points) is still a
valid test for latents, but there is little room above CoT.
Decision:
1. **ProsQA:** the full grid (9 methods × 3 seeds), which is the faithful Coconut replication.
2. **GSM8K:** the full Coconut protocol on all 385,620 training examples. c=2, 3 stages plus a final stage, 3 epochs per stage, 25 epochs in total.
   Curriculum methods start from a CoT checkpoint after 6 epochs (paper: "6 epochs in the initial stage"). This was a stretch goal under the
   time cap; it is now a main task because it has headroom (GPT-2: No-CoT 16.5, CoT 42.9).
3. **Multi-digit multiplication (5×5 and 7×7)** from the iCoT repo (Deng et al.) at the same pinned commit as our GSM8K data. Added as
   a third, synthetic hard task where No-CoT is expected to fail and the "reasoning or compute" controls can separate.
   It is not a Coconut-paper task, so there is no published Coconut number.
4. **ProntoQA:** lowest priority (GPT-2 No-CoT 93.8, likely at the ceiling here).
Options: ProsQA only (ceiling risk), a harder ProsQA with our own generator (no reference numbers), GSM8K only (weak base model:
T5Gemma-S scores 2% on GSM8K 5-shot).
Reverse if: GSM8K CoT on T5Gemma-S stays near 0 after the CoT stage. Then the task is beyond the model, and only multiplication and ProsQA
are informative, unless a larger checkpoint is used (D-next).

## D13 — Multiplication protocol and chunked loss (2026-12-10)
- Tasks: 5×5 and 7×7 multiplication, iCoT data (808k train / 1000 valid / 1000 test_bigbench). Steps = partial products (each with its
  running sum), so there are n steps. Curriculum: c=1, max_latent_stage=n, **1 epoch per stage** (each epoch is about 6.3k optimizer steps at
  batch 128), plus 2 final-stage epochs: 8 epochs (5×5) and 10 epochs (7×7) for every method. max_new_tokens 200 / 352.
  lr 1e-5 and clip 1.0, as chosen on ProsQA baselines (D11). Not retuned per task, so that methods stay comparable.
- Cross-entropy over the 256k vocabulary is computed in chunks of 1024 label tokens with recomputation in backward
  (`LatentT5._chunked_ce`). Bit-identical loss and gradients against the unchunked version (scratch test, 1216 label tokens). It is needed
  because 16 examples of 7×7 CoT already ran out of memory unchunked next to two other jobs.
Reverse if: CoT on 5×5 fails to learn (val < 50% after the CoT stage). Then the budget, not the method, is limiting: increase epochs per
stage for all methods.

## D14 — Checkpoint selection only from latent-only epochs for curriculum methods (2026-12-10)
Problem: on ProsQA, T5Gemma reaches 100% validation during CoT or early stages. With Coconut's rule ("best validation accuracy", strict >),
the selected checkpoint would come from a stage where the decoder still generates language reasoning. The latent-only model could
never be selected.
Decision: for curriculum methods, only epochs where **no language step remains in any target** are eligible (ProsQA stage ≥6,
GSM8K ≥4, 5×5 ≥5, 7×7 ≥7). The best validation at any stage is still recorded (`best_any_stage_*` in final.json) for reference.
Non-curriculum methods are unchanged.
Options: Coconut's rule as is (silently reports a CoT model), selecting the last epoch (ignores validation).
Reason: the research question is about latent-only reasoning. This is also what the paper's setup implies, since its Coconut
generates about 14 tokens on ProsQA, which means its selected model was latent-only.
Reverse if: never for the main claim. A config flag `select_any_stage: true` exists for side analyses.

## D15 — Fit the plan to a 10-day GPU budget (2026-12-10)
The user has about 10 days (about 240 GPU-hours) of the single 40 GB MIG slice. Measured costs: ProsQA about 1.3 GPU-h per run. GSM8K CoT about 17 min per
epoch alone (34 min with 2 concurrent jobs), so about 7 h per 25-epoch run. Two concurrent workers give **no** throughput gain, since per-job epoch
time roughly doubles. The full queue (116 runs, with 7×7 and GSM8K at 3 seeds) would need about 3–4 weeks.
Decision: tiered queue (`research/queue.txt`), with an estimated total of about 225 GPU-h:
1. Seed 0 of the core: the ProsQA grid (9 methods), 5×5 multiplication (9), GSM8K (8, without enc_parallel). About 80 h.
2. ProsQA seeds 1–2 (9 each), 5×5 seeds 1–2 (8 each, no enc_parallel), and the ProsQA uniform_prob=0.3 analysis models. About 80 h.
3. The ProsQA K/N study (pause K ∈ {1,3,12}, Coconut c=2, parallel N ∈ {3,13}). About 15 h.
4. Only if the budget remains: GSM8K seeds 1–2 for cot, nocot, enc_coconut, dec_coconut, enc_pause_curr. About 50 h.
Cuts: 7×7 multiplication (dropped), ProntoQA (dropped, likely at the ceiling), GSM8K enc_parallel, and GSM8K extra controls beyond seed 0.
5×5 is trained on a **fixed 200k subset** (the first 200k of 808k) for all methods and seeds.
Never-run configs that were removed from the plan are kept in `research/configs/unrun_dropped/`.
Consequence: GSM8K headline numbers may be single-seed for the controls. This will be stated where it applies.
Reverse if: measured costs come in well under the estimates (re-add tier-4 or 7×7), or well over (cut tier 4, then tier 3's N13).

## D16 — Speed optimisations with one code path per task (2026-12-10, user request: "mixed precision, compiling, every optimisation")
Already in place: bf16 autocast with fp32 master weights, TF32 matmuls, the KV-cached encoder latents (D9), and chunked CE (D13).
Benchmark (`scripts/bench_speed.py`, training paused, step time at micro-batch 16, in seconds; eager → compiled → compiled + fused AdamW):
ProsQA encoder Coconut 0.232 → 0.252 → 0.241 (**no gain**; many small incremental steps). ProsQA CoT 0.118 → 0.103 → 0.089.
GSM8K CoT 0.096 → 0.085 → 0.072. 5×5 CoT 0.148 → 0.104 → 0.090.
The micro-batch size matters most: at 32 (compiled + fused), per-example time is 2.38 ms (GSM8K) and 3.26 ms (5×5), against 4.5 and 5.6 ms at 16.
Length bucketing cuts padding: ProsQA encoder 26% → 4%. GSM8K encoder 45% → 24%, decoder 57% → 27%. Multiplication has no padding.
Two concurrent workers gave no throughput gain (D15). So: **one worker**.
Numerics: compiled and eager losses agree for CoT (1.4180 vs 1.4178, 2.4900 vs 2.4875). For encoder Coconut (6 recurrent latent steps) they
differ by 1.6% (5.387 vs 5.472): the feedback loop amplifies bf16 kernel-order differences. Compiled greedy decoding on a trained GSM8K
CoT checkpoint gives 121/128 identical outputs (accuracy 33.6 vs 32.8%).
Decision: **one code path per task, so no comparison mixes paths.**
- ProsQA: eager (compiling gives no gain for the latent methods and shifts their numerics), fused AdamW, length bucketing, micro-batch 32.
- GSM8K and 5×5: `torch.compile` (attention, MLP, and LM-head + CE chunk; in place, so state_dict keys are unchanged), fused AdamW, length bucketing,
  micro-batch 64. The effective batch stays 128 everywhere, so the optimisation is unchanged.
- Restart p3-gsm8k-cot-s0 (it was at epoch 2) on this path. p3-prosqa-nocot-s0 (pre-D16 path: micro-batch 16, no bucketing) is allowed to finish
  and is kept as `p3pre` reference. The grid's nocot seed 0 is rerun on the D16 path.
- Isolated latency (`time_eval.py`) uses the eager path for all methods, which is consistent within a task.
Not done: attention-kernel swaps (SDPA drops Gemma's logit softcap, which changes the math; flex-attention with per-length recompiles is risky), and CUDA graphs (variable shapes).
Reverse if: a compiled run's curve departs from its eager counterpart's expected behaviour, for example GSM8K CoT validation after epoch 1 far below 36.8%.

## D17 — ProsQA seed 0: the encoder latents are causally unused (F5, F6 met); queue reprioritised (2026-12-10 17:30)
Evidence (p3-prosqa-enc_coconut-s0; test 99.6% vs p3pre nocot 91.8%):
- k-sweep: accuracy 99.6% and 8.44 tokens for every k = 0..6. With k=0 the model skips the language steps it was once trained to write.
- Interventions (constant, zero, swap, reverse, shuffle, first_only): all exactly 99.6%, 8.44 tokens.
- Direct check (64 test questions): zeroing the fed-back inputs changes slot outputs by 153 (mean norm 148) and the prefix by exactly 0
  (prefix-LM mask, by design). Teacher-forced answer loss is 0.00025 for reference, zeroed and swapped latents alike. **The decoder reads
  nothing from the slot or `<eot>` positions.**
- Probes: path top-1 and frontier AUC from t1..t6 equal those from `<bot>` (the question-only encoding) at every depth, e.g. depth 1: 0.796 vs
  0.794–0.814. F6 met.
Reading: on ProsQA, the pre-registered falsification criteria F4, F5 and F6 hold for option (b). The 7.8-point gain over No-CoT is not latent reasoning.
Candidates: (i) the CoT stages of the curriculum improve the question encoding itself (the enc_nothought control tests this); (ii) the D16 vs
pre-D16 training path (the nocot rerun tests this); (iii) seed noise (seeds 1–2).
Structural cause, a hypothesis: in option (b) the decoder cross-attends to the question tokens directly, and the bidirectional 8-layer encoder plus 8-layer
decoder can solve ProsQA without the slots. Nothing forces information through the latents. GPT-2 Coconut had no such bypass of depth-limited
computation on a 1-hop-per-layer-limited task.
Action, with no change to the run set yet:
- Queue order: enc_nothought s0, nocot s0 (D16 path), enc_pause_curr s0, then mult5x5 enc_coconut and nocot s0 (a task where No-CoT is
  expected to fail, so latents could be needed), then the rest.
- analyze.py also records the teacher-forced answer loss under each intervention (more sensitive than accuracy).
Reported to the user, with a proposal for a bottleneck variant (the decoder sees only the slot and `<eot>` positions). Not adopted until the user decides.

## D18 — Bottleneck variant added (2026-12-10, user approved)
Motivation: D17. With option (b), the decoder bypasses the latents by cross-attending to the question.
Definition: `bottleneck: true` masks the decoder's cross-attention to every encoder position before `prefix_len`, i.e. the question
and `<bot>`. The decoder sees only the K slots and `<eot>`; the encoder (prefix-LM mask, latent feedback) is unchanged. Training, generation and
analysis all go through `LatentT5.encode`, so the mask applies everywhere.
Test (tests/test_mechanics.py): with encoder states detached, the decoder-loss gradient at question positions is exactly 0 for enc_coconut and
enc_pause_curr, and each row's visible positions equal K+1.
This changes the question to: *can encoder latents carry the reasoning when they are the only path to the decoder?*
Runs (seed 0, otherwise identical to the main grid configs): enc_coconut-bn and its matched control enc_pause_curr-bn (same curriculum, same bottleneck width, no
feedback) on ProsQA and 5×5. The control is needed to tell latent feedback from "K+1 extra positions to compute in".
Caveat: at curriculum stage 0 the decoder must write the full CoT from `<eot>` alone (K=0), so early stages are harder than in the main grid.
This is accepted as part of the variant's definition.
Pre-stated readings:
- enc_coconut-bn > enc_pause_curr-bn, with interventions (zero/swap/shuffle) dropping accuracy → latent feedback carries reasoning.
- ≈ pause control → width or compute, not feedback.
- Both far below the non-bottleneck runs → the encoder latents can't hold the needed information at this scale.
Queue: ProsQA pair after the D17 controls; 5×5 pair after mult5x5 enc_coconut/nocot s0. Estimated cost: about 2 h per ProsQA run and 2–3 h per 5×5 run.
