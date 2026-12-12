# EXPERIMENTS

One entry per run, including failed or killed runs. Fields: run id · git commit · config · hypothesis · result · interpretation.
Raw results: `results/<run_id>/` (metrics.jsonl, final.json, log.txt). Configs: `configs/<run_id>.yaml`.

## p2-prosqa-enc_coconut-s0 (attempt 1) — FAILED (OOM)
- commit 499b793 · config `configs/p2-prosqa-enc_coconut-s0.yaml` (tiny: 512 train, 7 epochs, 1 epoch per stage)
- Hypothesis: the pipeline runs end to end.
- Result: out of memory at stage 4 (peak 37.2 GB of 39.4 GB). Peak memory grew with K: 19.2 / 25.6 / 30.0 / 36.9 GB at stages 0–3.
  Train loss by stage: 10.2, 20.0, 10.8, 7.2 (only 4 optimizer steps per epoch, so not meaningful yet).
  Epoch time for 512 examples grew 3.0 → 6.2 s, which extrapolates to about 4–5 h per full run.
- Interpretation: the naive option-(b) implementation keeps K+1 full encoder graphs for backprop. Fixed by
  encoding the question prefix once and running each slot as an incremental step with cached K/V (D9). This was
  verified identical to the naive path (loss 3.39464 for both). Raw files: `results/failed/p2-prosqa-enc_coconut-s0__oom_naive/`.

## Phase 2 tiny pipeline runs: p2-prosqa-{method}-s0 (all 9 methods) — DONE (mechanics only)
- commit b6e7850 · configs `configs/p2-prosqa-*-s0.yaml`. Tiny settings: 512 train / 64 val / 64 test, 7 epochs, 1 epoch per stage
  (so curriculum methods pass through stages 0–6), seed 0.
- Hypothesis: every method trains, evaluates, measures latency and memory, and writes results without errors.
- Result: all 9 finished with status `done`. Accuracy was 0 for all of them, because about 28 optimizer steps are not
  enough to learn the format (nocot train loss 9.8 → 0.86). Validation accuracy was 0 at every epoch, so the
  "best" checkpoint was epoch 0, the untrained model.

| method | train s | peak train mem GB | bs1 latency ms (untrained) |
|---|---|---|---|
| cot | 18 | 19.4 | 1201 |
| dec_coconut | 27 | 19.2 | 1200 |
| enc_coconut | 25 | 19.2 | 1206 |
| enc_coconut_nocurr | 30 | 15.6 | 1225 |
| enc_nothought | 16 | 19.1 | 1199 |
| enc_parallel | 62 | 10.8 | 1191 |
| enc_pause | 15 | 14.0 | 30 |
| enc_pause_curr | 16 | 19.2 | 1201 |
| nocot | 15 | 13.9 | 29 |
- Interpretation: the pipeline works mechanically for all methods. With the KV-cached latents, `enc_coconut` peaks at
  19.2 GB, down from 37 GB or more. Learning is not yet demonstrated (see p2b). The latency numbers come from
  untrained models, which mostly emit 128 tokens, so they mean nothing yet.

## p2b-prosqa-{nocot,cot,enc_coconut}-s0 — FAILED (collapse at lr 1e-4), enc_coconut KILLED
- commits 52705e1 (nocot), 2c615eb (cot, enc_coconut) · configs `configs/p2b-prosqa-*-s0.yaml` (full ProsQA, lr 1e-4 as in Coconut; nocot/cot 3 epochs)
- Hypothesis: on full data, the baselines learn well above the 50% chance level within 3 epochs.
- Result: **collapse**. nocot validation accuracy 0.3 / 0.0 / 0.3% over epochs 0–2, with train loss flat at 0.77, and the same answer for
  every question ("### Alex is a zumpus."). cot validation 0.0 / 0.3 / 0.0%, loss flat at 0.41. enc_coconut was killed during epoch 0
  once the cause was found. Throughput: nocot 74 s per epoch, cot 130–160 s per epoch.
- Diagnosis (scratch tests, not runs; script at scratchpad `overfit.py`, logic reproduced in D11):
  1. My loss equals the Hugging Face T5Gemma loss on the same batch (3.36295 for both), so this is not a loss or wiring bug.
     My greedy decoding matches `model.generate` exactly on 3 prompts.
  2. Memorising 64 examples in 150 steps: lr 1e-4 (clip 1.0, fp32) gets 28% with loss 0.28. lr 3e-5 (clip 1.0) gets 100% with loss < 1e-3 by
     step 50. lr 1e-5 (no clip) gets 100%.
  3. Initial gradient norm is about 1950.
- Interpretation: Coconut's GPT-2 learning rate (1e-4) is too high for T5Gemma-S and collapses it to the mode answer. Retune (D11).
  Raw files: `results/failed/p2b-*__lr1e-4_collapse/`.

## p2c lr sweep: p2c-prosqa-{nocot,cot}-lr{1e-05,3e-05}-s0 — DONE (D11 selection)
- commits d6e0eef / later · configs `configs/p2c-*.yaml`: full ProsQA, 3 epochs, grad clip 1.0, micro-batch 32
- Hypothesis: a lower lr than Coconut's 1e-4 avoids the collapse, and the baselines learn well above 50%.
- Result (best val → test at the best epoch):

| run | best val % | test % | gen tokens |
|---|---|---|---|
| nocot lr 1e-5 | 88.0 | 85.8 | 8.5 |
| nocot lr 3e-5 | 63.0 | 55.6 | 8.4 |
| cot lr 1e-5 | 98.7 (epoch 1) | 95.6 | 45.5 |
| cot lr 3e-5 | 51.3 | 54.6 | 36.9 |

- Interpretation: **lr 1e-5 is chosen for all methods** and is better on both baselines by more than 25 points. At 3e-5, CoT is also
  unstable. T5Gemma-S beats GPT-2 on ProsQA by a lot (GPT-2 published: No-CoT 76.7, CoT 77.5), and CoT is near the ceiling after 2 epochs.
  This is a ceiling risk (OPEN_QUESTIONS), and it motivates adding GSM8K and multiplication (D12).
  Note: the cot-3e-5 run overlapped worker 1's start, so its timing is not clean. Accuracy is unaffected.

## p3-gsm8k-cot-s0 (attempt 1) — FAILED (OOM, scheduling error)
- commit 0b2aac5 · config `configs/p3-gsm8k-cot-s0.yaml`
- Out of memory in its first epoch: it was started while the p2c cot run (about 21 GB) was still on the GPU. Not a property of the method.
  Archived at `results/failed/p3-gsm8k-cot-s0__oom_concurrent/`, and its claim was released so the pool reruns it.
  Lesson: at most 2 workers, and never start a pool worker while another job is running.

## p3-prosqa-enc_coconut-s0 (attempt 1) — KILLED at epoch 11 (checkpoint-selection flaw, D14)
- commit 0b2aac5 · config `configs/p3-prosqa-enc_coconut-s0.yaml`
- Validation during the CoT and early-latent stages: 86.3 (ep0, st0), 94.3, 99.3, ... reached 100% before the latent-only stage, then 99.7% at epoch 10
  (stage 2, 25.6 generated tokens). Epoch time 120–220 s with 2 concurrent jobs. Peak memory 13.2 GB.
- Killed because selection by best validation accuracy (strict >) would have locked onto a 100% epoch from stage ≤1, where the decoder still
  writes most of the CoT. The reported "Encoder Coconut" number would then not be a latent-only model. Fixed in D14, and the rerun is queued.
  Archived: `results/failed/p3-prosqa-enc_coconut-s0__killed_ckpt_selection/`.
- Side observation: even at stage 2 (first 2 steps as latents) the model keeps 99.7% validation, so it handles 2 thoughts without loss.

## p3-gsm8k-cot-s0 (attempt 2) — KILLED at epoch 2 to restart on the D16 speed path
- commit 63f551f · eager, micro-batch 32, no bucketing, 2 concurrent jobs: epoch time 2048 s; validation 36.8% after epoch 0 (GPT-2 CoT final: 42.9).
- Killed so that every GSM8K run shares one code path (D16), and because the restart is faster overall.
  Archived: `results/failed/p3-gsm8k-cot-s0__killed_preD16/`.

## Benchmark pauses (2026-12-10 11:52–11:54 and about 12:00)
- p3-prosqa-nocot-s0 and p3-gsm8k-cot-s0 were paused (SIGSTOP) for about 2 min each while `scripts/bench_speed.py` ran (D16). Their epoch times
  around those minutes include the pause.

## p3-prosqa-nocot-s0 → filed as p3pre-prosqa-nocot-s0 (pre-D16 path: micro-batch 16, no bucketing) — DONE
- commit 0b2aac5 · best validation 94.0% (epoch 5); **test 91.8%**, 8.4 generated tokens, bs1 latency 0.123 s; 7896 s training; 10.5 GB peak.
- Validation was flat (92–94%) from about epoch 5 onwards. A reference run; the grid's nocot seed 0 is rerun on the D16 path.

## p3-prosqa-enc_coconut-s0 — DONE (D16 path, eager)
- commit 6e6c3d5 · selection latent_only (D14): best validation 100% at epoch 36 (stage 7, 6 slots); **test 99.6%**, 8.44 generated tokens,
  bs1 latency 0.128 s; 6797 s training; 20.7 GB peak (micro-batch 32).
- Curve: 91.3% validation at epoch 0 (full CoT, 47.8 tokens); 98–100% at every stage; 97.7–100% in every fully latent epoch (30–49).
- Interpretation pending the controls (enc_pause_curr, enc_nothought: F2) and the analyses (k-sweep, interventions F5, probes F6).

## Analysis v2 of p3-prosqa-enc_coconut-s0 (teacher-forced loss added, D17)
- Interventions: answer loss 0.00452–0.00457 against 0.00454 reference (within ±0.7%). This confirms the latents are unused. v1 is kept as `analysis_v1.json`.
- k-sweep loss rises at k<6 (4.53 at k=0) only because the target there includes language steps the model no longer writes. Generation is unchanged.

## Probes of p3-prosqa-enc_coconut-s0 (`probe.json`)
- Bilinear path top-1 (chance 4.6%), by depth 1/2/3/4: `<bot>` 0.796/0.806/0.740/0.846; t1..t6 0.794–0.814 / 0.806–0.816 / 0.740–0.750 /
  0.849–0.883. Frontier AUC: equal to `<bot>`'s within 0.003 at every depth. **The latents hold no more path information than the
  question-only encoding (F6 met).**
- Logit lens (LM head and encoder embedding): the path node's first token has median rank about 210–230k of 256k; top-10 hit rate 0 for every source.
  The latents are not token-like.

## p3-gsm8k-cot-s0 (attempt 3, D16 path) — DONE
- commit b542ae5 · best validation 48.8% (epoch 7); **test 43.9%** (GPT-2 CoT in the paper: 42.9%). 40.8 generated tokens; bs1 latency 0.48 s; 14198 s
  training (about 570 s per epoch, against about 2048 s with two concurrent jobs pre-D16); 21.4 GB peak. `epoch6.pt` saved for the GSM8K curriculum runs.
- Validation peaked at epoch 7 and drifted to 44–46% by epoch 19 (overfitting); test is from epoch 7.

## p3-prosqa-enc_nothought-s0 (control: curriculum without latent slots) — DONE
- commit 1a4a095 · latent_only selection: best validation 99.7% (epoch 35); **test 99.2%**, 8.44 tokens, bs1 latency 0.089 s; 3214 s training.
- Curve mirrors enc_coconut: 91.7% at epoch 0, 98–100% through every stage, 97.3–99.7% after the steps are dropped.
- **Against enc_coconut (99.6%): a 0.4-point gap (2 of 500 questions); F2 met.** The gain over No-CoT (91.8%) comes with the curriculum
  (CoT training followed by gradual removal), not with the latent slots.

## p3-prosqa-nocot-s0 (D16 path) — DONE
- commit 59339d6 · best validation 94.7% (epoch 36); **test 91.8%**, the same as the pre-D16 run (91.8%). 8.43 tokens; bs1 latency 0.089 s;
  2958 s training; 15.9 GB peak. **The D16 training path doesn't explain the curriculum gain.**

## p3-prosqa-enc_pause_curr-s0 (control: pause tokens as thoughts, same curriculum) — DONE
- commit d5dc44a · best validation 100% (epoch 43, stage 8, 6 pause slots); **test 100.0%**, 8.44 tokens; bs1 latency 0.088 s; 3266 s
  training. **At least as good as enc_coconut (99.6%), with no latent feedback.**

## ProsQA seed-0 summary (test): nocot 91.8 · enc_nothought 99.2 · enc_coconut 99.6 · enc_pause_curr 100.0
The curriculum gives the gain; the latent content adds nothing (D17). Next: the bottleneck pair (D18).
Bottleneck enc_coconut started 20:45: stage-0 validation was 17–22% after 2 epochs, against 92% without the bottleneck. As expected, writing the full CoT from
`<eot>` alone is hard.

## Runs completed unattended, 2026-12-10 20:45 → 2026-12-12 03:17 (logged 2026-12-12; all rc=0)
Test accuracy / best validation (epoch, stage) / generated tokens / bs1 latency / training time / peak memory. Commit = the `git_commit` in final.json.

- `p3-gsm8k-enc_pause-s0` (bd4cad5): test **28.4%** / val 31.6% (ep 20, st 0) / 5.5 tok / 0.076 s / 2.53 h / 11.3 GB
- `p3-gsm8k-nocot-s0` (54e7937): test **28.6%** / val 32.8% (ep 20, st 0) / 5.5 tok / 0.075 s / 2.47 h / 11.1 GB
- `p3-mult5x5-cot-s0` (9556163): test **100.0%** / val 100.0% (ep 0, st 0) / 156.0 tok / 1.826 s / 1.30 h / 11.4 GB
- `p3-mult5x5-dec_coconut-s0` (b7308b7): test **0.0%** / val 0.0% (ep 5, st 5) / 22.0 tok / 0.331 s / 1.40 h / 11.5 GB
- `p3-mult5x5-enc_coconut-bn-s0` (563e047): test **0.2%** / val 0.3% (ep 6, st 6) / 22.0 tok / 0.318 s / 1.44 h / 11.4 GB
- `p3-mult5x5-enc_coconut-s0` (5784ec3): test **0.0%** / val 0.0% (ep 5, st 5) / 22.0 tok / 0.320 s / 1.45 h / 11.4 GB
- `p3-mult5x5-enc_coconut_nocurr-s0` (5f27b9b): test **0.0%** / val 0.0% (ep 0, st 0) / 22.0 tok / 0.314 s / 1.49 h / 8.4 GB
- `p3-mult5x5-enc_nothought-s0` (45bb7de): test **0.0%** / val 0.0% (ep 5, st 5) / 22.0 tok / 0.271 s / 0.77 h / 11.4 GB
- `p3-mult5x5-enc_parallel-s0` (d35f80d): test **0.0%** / val 0.0% (ep 5, st 5) / 22.0 tok / 0.312 s / 1.94 h / 7.2 GB
- `p3-mult5x5-enc_pause-s0` (b7e5133): test **0.0%** / val 0.0% (ep 0, st 0) / 22.0 tok / 0.270 s / 0.47 h / 8.0 GB
- `p3-mult5x5-enc_pause_curr-bn-s0` (9aa879d): test **36.0%** / val 34.2% (ep 7, st 7) / 22.0 tok / 0.273 s / 0.78 h / 11.4 GB
- `p3-mult5x5-enc_pause_curr-s0` (5b55d61): test **0.0%** / val 0.0% (ep 5, st 5) / 22.0 tok / 0.271 s / 0.78 h / 11.4 GB
- `p3-mult5x5-nocot-s0` (1a16099): test **0.0%** / val 0.0% (ep 0, st 0) / 22.0 tok / 0.270 s / 0.47 h / 7.9 GB
- `p3-prosqa-cot-s0` (0b20385): test **99.8%** / val 100.0% (ep 10, st 0) / 43.5 tok / 0.423 s / 1.10 h / 20.3 GB
- `p3-prosqa-dec_coconut-s0` (0617150): test **99.6%** / val 100.0% (ep 34, st 6) / 8.4 tok / 0.146 s / 1.85 h / 20.7 GB
- `p3-prosqa-enc_coconut-bn-s0` (c7f857a): test **99.2%** / val 99.3% (ep 44, st 8) / 8.4 tok / 0.132 s / 1.56 h / 20.7 GB
- `p3-prosqa-enc_coconut_nocurr-s0` (99d8fee): test **90.2%** / val 95.0% (ep 6, st 0) / 8.4 tok / 0.132 s / 1.85 h / 18.0 GB
- `p3-prosqa-enc_parallel-s0` (c3a2de0): test **99.6%** / val 100.0% (ep 31, st 6) / 8.4 tok / 0.125 s / 3.81 h / 9.9 GB
- `p3-prosqa-enc_pause-s0` (9ff5b29): test **90.2%** / val 94.7% (ep 6, st 0) / 8.4 tok / 0.090 s / 0.84 h / 16.1 GB
- `p3-prosqa-enc_pause_curr-bn-s0` (b2ef325): test **98.0%** / val 99.3% (ep 43, st 8) / 8.4 tok / 0.089 s / 0.91 h / 20.3 GB

Notes:
- ProsQA: every curriculum method reaches 99–100% (cot 99.8, dec_coconut 99.6, enc_parallel 99.6, enc_coconut-bn 99.2, enc_pause_curr-bn 98.0).
  The no-curriculum methods sit at No-CoT level (enc_pause 90.2, enc_coconut_nocurr 90.2; nocot 91.8).
- 5×5: CoT 100%. Every method that removes the steps, Coconut-style, ends at 0.0% except **enc_pause_curr-bn, at 36.0%, with validation still rising**
  (14.9 → 30.0 → 34.2% over the last 3 epochs), and enc_coconut-bn at 0.2%. Without the bottleneck, enc_coconut drops from 100% (stage 0) to 94.9 / 32.7 / 1.2 / 0%
  as stages 1–4 remove partial products: one epoch per stage is far too fast for this task. Outputs are well-formed products with the outer digits right
  and the middle digits wrong (checked in test_predictions.jsonl), so this is not a pipeline bug. No-CoT on 5×5 is 0% (not yet checked against the published iCoT No-CoT number: open item).
- GSM8K: No-CoT 28.6% test (paper, GPT-2: 16.5%); enc_pause (no curriculum) 28.4%.

## ALL WORK STOPPED at the user's request (2026-12-12, about 10:22 UTC)
- Stopped: queue worker w1, the training run p3-gsm8k-enc_coconut-s0, and the autosave loop. Nothing restarts by itself.
- **p3-gsm8k-enc_coconut-s0: KILLED during its last epoch (24 of 0–24); no final.json, no test score.** Latent-only validation (epochs 15–23)
  was 28.2–32.2%, best 32.2% at epoch 18 (nocot s0 best validation: 32.8%; cot: 48.8%). `checkpoints/p3-gsm8k-enc_coconut-s0/best.pt` (local only, not in
  git) is that epoch-18 model, so the test score can be computed without retraining.
- To resume: remove `research/results/.claims/p3-gsm8k-enc_coconut-s0` only if that run is to be retrained (archive its results dir first), then start
  `scripts/pool.py research/queue.txt w1` and `scripts/autosave.sh`. There is no mid-run resume.

## Analysis of p3-prosqa-enc_coconut-bn-s0 (bottleneck; complete) — `analysis.json`
- Test accuracy: reference 99.2%. Zero 13.2%, constant 21.4%, swap (another question's latents) 8.8%. **With the bottleneck the fed-back latents are causally
  used**, unlike the main grid (D17).
- Reverse 99.2%, shuffle 99.2%: order doesn't matter. first_only 93.8%, and k=1 94.2%: the first thought, which is the `<bot>` output
  (question-only encoding, before any latent step), carries most of it. k-sweep: 22.8 / 94.2 / 98.4 / 99.2 / 99.2 / 99.2 / 99.2% for k = 0..6.
- The pause control (enc_pause_curr-bn) scores 98.0% without feedback: a gap of 6 of 500 questions, one seed.
- Reading: the latents carry question information, but there is no evidence of step-by-step reasoning.
- INCOMPLETE: the enc_pause_curr-bn k-sweep stopped after k=3 (30.6 / 72.4 / 89.6 / 97.4%); the two 5×5 bottleneck analyses never started.

