# Conclusions (living document; seed 0 only so far, with confidence stated per claim)

## C1 — ProsQA, option (b): encoder latents are not used (high confidence for seed 0; seeds 1–2 pending)
- enc_coconut test 99.6% vs No-CoT 91.8% (pre-D16 path), at equal generated tokens (8.4).
- The latents are causally inert: the k-sweep is flat (k=0..6 all 99.6%); constant/zero/swap/reverse/shuffle interventions leave accuracy and
  teacher-forced answer loss unchanged (±0.7%).
- Probes on the latents equal the question-only `<bot>` encoding; the logit lens is null. (D17)
- The control without latent slots (enc_nothought) reaches 99.2%, and pause tokens through the same curriculum (enc_pause_curr) reach 100%.
  No-CoT rerun on the D16 path: 91.8%, the same as before, so the training path isn't the cause. **The gain is a curriculum effect:** training on CoT, then dropping steps, improves the model's
  direct answering. Falsification criteria F2, F4, F5 and F6 are met.
- Likely mechanism: the decoder cross-attends to the question directly, and the prefix-LM mask keeps the question encoding independent of the
  latents, so the latents are a dead end. This motivated the bottleneck variant (D18), now queued.

## C2 — Baseline reproduction
- GSM8K CoT test 43.9% (paper, GPT-2: 42.9%). Reproduced at about the published level.
- ProsQA No-CoT is far stronger with T5Gemma (91.8%) than with GPT-2 (76.7%), leaving little headroom (OPEN_QUESTIONS).

## C3 — ProsQA with the bottleneck (seed 0): latents are used, but not shown to reason
- enc_coconut-bn 99.2% vs its pause control 98.0% (6 of 500 questions; one seed, so not established).
- Swapping or zeroing the latents drops accuracy to 8.8% / 13.2%, so content matters. Reversing or shuffling them changes nothing, and the first thought
  alone gives 93.8%. That fits "a channel for the question encoding" better than "sequential reasoning steps".

## C4 — 5×5 multiplication (seed 0, one epoch per stage)
- CoT 100%, No-CoT 0%, every step-removing method 0–0.2%, except the bottleneck pause control at 36.0% (still rising, unexplained, unreplicated).

Status: work stopped by the user on 2026-12-12. GSM8K latent methods, seeds 1–2 and the K/N study were not completed.
