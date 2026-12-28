# Track B Tournament Leaderboard (8.3M scaled, steps_mult=3, seed=1337)

Target CE (control final): **5.160088**. Negative Δ CE is better.

| Rank | Contender | Params | Reached? | Tokens to target | Final CE | Δ vs ablation | Δ vs danik_bigram | tok/s | Peak GiB | Idea |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `control` | 8,264,696 | yes | 14,745,600 | 5.16009 | -0.05942 | -0.05329 | 458,223 | 1.35 | Reference 100% plan, stock model (defines pilot target) |
| 2 | `value_residual` | 8,264,701 | no | — | 5.17905 | -0.04046 | -0.03433 | 417,501 | 1.35 | Value residual skip from layer 0 (+5 scalars) |
| 3 | `mtp2` | 8,314,232 | no | — | 5.20318 | -0.01633 | -0.01020 | 197,494 | 1.39 | Auxiliary t+2 prediction head during training (mtp_weight=0.3) |
| 4 | `danik_bigram` | 8,791,048 | no | — | 5.21338 | -0.00613 | +0.00000 | 453,818 | 1.35 | Danik causal hashed bigram table |
| 5 | `bigram_trigram` | 8,791,048 | no | — | 5.21537 | -0.00415 | +0.00198 | 422,212 | 1.35 | Half bigram + half trigram hash in same table budget |
| 6 | `sqrt_cooldown` | 8,264,696 | no | — | 5.21578 | -0.00373 | +0.00240 | 456,386 | 1.35 | 1 - sqrt(t) WSD cooldown + 1.5x muon_lr (4.8e-3), +0 params |
| 7 | `combo_best` | 8,791,053 | no | — | 5.21927 | -0.00025 | +0.00588 | 243,932 | 1.36 | Bigram + full_softmax + sqrt_cooldown (1.5x muon) + value_residual |
| 8 | `ablation` | 8,264,696 | no | — | 5.21951 | +0.00000 | +0.00613 | 454,990 | 1.35 | 90% short plan, stock model (equal-token baseline) |
| 9 | `global_rope` | 8,264,696 | no | — | 5.22512 | +0.00561 | +0.01174 | 442,812 | 1.35 | Enable RoPE on global layers 1-2 (--no-global-nope), +0 params |
| 10 | `ablation_unigram` | 8,791,048 | no | — | 5.22877 | +0.00926 | +0.01539 | 449,705 | 1.35 | Capacity control: same table, previous token masked |
| 11 | `full_softmax` | 8,264,696 | no | — | 5.23561 | +0.01610 | +0.02223 | 254,602 | 1.35 | Disable sampled softmax (--sampled-softmax off), +0 params |
