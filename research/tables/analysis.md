# Analyses (auto-generated)

## Interventions and k-sweep (per run)

| run | ref acc % | constant | zero | swap | shuffle | reverse | first_only | k-sweep acc % (k=0..) |
|---|---|---|---|---|---|---|---|---|
| p2-prosqa-enc_coconut_nocurr-s0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |  |

## Probes (per run): path top-1 % (chance) and frontier AUC, by source vector and depth

### p2-prosqa-enc_coconut_nocurr-s0

| source | path@1 | path@2 | path@3 | AUC frontier@1 | AUC frontier@2 | AUC frontier@3 |
|---|---|---|---|---|---|---|
| bot | 17.0 (4.6) | 13.2 (4.6) | 14.0 (4.6) | 0.619 | 0.591 | 0.586 |
| t1 | 17.2 (4.6) | 13.4 (4.6) | 14.0 (4.6) | 0.624 | 0.587 | 0.586 |
| t2 | 17.4 (4.6) | 13.4 (4.6) | 14.0 (4.6) | 0.636 | 0.584 | 0.587 |
| t3 | 17.0 (4.6) | 13.2 (4.6) | 14.0 (4.6) | 0.632 | 0.597 | 0.595 |
| t4 | 17.2 (4.6) | 13.2 (4.6) | 14.4 (4.6) | 0.629 | 0.596 | 0.594 |
| t5 | 17.4 (4.6) | 13.2 (4.6) | 14.2 (4.6) | 0.635 | 0.586 | 0.589 |
| t6 | 17.6 (4.6) | 13.2 (4.6) | 14.4 (4.6) | 0.640 | 0.596 | 0.590 |

Logit lens (median rank of the path node's first token; top-10 rate): bot@1: head 58466 (0%), emb 118220 (0%); bot@2: head 52539 (0%), emb 116398 (0%); bot@3: head 57086 (0%), emb 118262 (0%); t1@1: head 106416 (0%), emb 177344 (0%); t1@2: head 103630 (0%), emb 171977 (0%); t1@3: head 105807 (0%), emb 174586 (0%); t2@1: head 141334 (0%), emb 209278 (0%); t2@2: head 138578 (0%), emb 204251 (0%); t2@3: head 141460 (0%), emb 208174 (0%); t3@1: head 160079 (0%), emb 216344 (0%); t3@2: head 156318 (0%), emb 211877 (0%); t3@3: head 158536 (0%), emb 213322 (0%); t4@1: head 169970 (0%), emb 221278 (0%); t4@2: head 164954 (0%), emb 217402 (0%); t4@3: head 167534 (0%), emb 217950 (0%); t5@1: head 174965 (0%), emb 218746 (0%); t5@2: head 168510 (0%), emb 218826 (0%); t5@3: head 171914 (0%), emb 219528 (0%); t6@1: head 176374 (0%), emb 219790 (0%); t6@2: head 171158 (0%), emb 216161 (0%); t6@3: head 173360 (0%), emb 220708 (0%)

