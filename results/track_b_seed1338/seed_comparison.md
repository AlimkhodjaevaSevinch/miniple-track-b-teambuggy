# Value Residual across seeds (candidate minus ablation, equal tokens)

| Seed | Wins | Final CE cand / abl | Final diff | Mean diff | Range | Control final | Plan cost | Recovered |
|---:|---:|---|---:|---:|---|---:|---:|---:|
| 1337 | 66/66 | 3.015593 / 3.020195 | -0.004603 | -0.006754 | -0.0178 to -0.0037 | 3.008384 | +0.011811 | 39.0% |
| 1338 | 65/66 | 3.013297 / 3.018612 | -0.005316 | -0.006590 | -0.0183 to +0.0020 | — | — | — |

Negative difference = candidate (Value Residual) has the lower loss.
Sanity check: within one seed the step-1 training loss of candidate and ablation must be identical (lambda = 0 at start).
- seed 1337: step-1 loss candidate 9.365549087524414, ablation 9.365549087524414 -> OK
- seed 1338: step-1 loss candidate 9.359648704528809, ablation 9.359647750854492 -> DIFFERENT!
