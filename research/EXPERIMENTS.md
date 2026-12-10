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

