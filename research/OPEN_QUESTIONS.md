# OPEN QUESTIONS

- Option (c) (recurrent module over the encoder) is not implemented. Implement it only if (b) works and the question is "is the pretrained encoder needed to compute the thoughts?".
- Encoder KV caching for the question prefix in option (b). It would cut encoder FLOPs from (K+1)×full to about 1×full plus K small passes. It matters for wall-clock claims, not for accuracy.
- GSM8K budget: is a subset of the 385k augmented set enough for a fair comparison?
- **Ceiling risk on ProsQA (raised 2026-12-10).** In the lr sweep, No-CoT reaches 88% validation accuracy after only 3 epochs at lr 1e-5,
  already above GPT-2 No-CoT (76.7%). If the bidirectional encoder alone solves ProsQA, there is little headroom for latent reasoning to show a
  benefit, and a null result would be uninformative rather than negative. Mitigations, if No-CoT ends up ≥ 95%:
  (i) report it honestly as "encoder-decoder No-CoT already solves ProsQA";
  (ii) move to a harder split, for example only questions with the longest gold path (5–6 steps), or regenerate ProsQA-style graphs with
  more hops;
  (iii) rely more on GSM8K, which has headroom but is expensive at 385k training examples.
- Dropped for budget (D15): 7×7 multiplication, ProntoQA, GSM8K enc_parallel, and GSM8K seeds 1–2 for the controls. These are the first to re-add if time remains.
