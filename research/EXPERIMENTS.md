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

