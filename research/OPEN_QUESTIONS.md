# OPEN QUESTIONS

- Option (c) (recurrent module over the encoder) is not implemented. Implement it only if (b) works and the question is "is the pretrained encoder needed to compute the thoughts?".
- Encoder KV caching for the question prefix in option (b). It would cut encoder FLOPs from (K+1)×full to about 1×full plus K small passes. It matters for wall-clock claims, not for accuracy.
- GSM8K budget: is a subset of the 385k augmented set enough for a fair comparison?
