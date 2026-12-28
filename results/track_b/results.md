# Track B results

Target: CE ≤ 3.0081611946225166.

## Tokens to target

| Arm | Seed | Parameters | Planned tokens | Reached? | Tokens to target | CE there | Preceding evaluation (tokens / CE) | Best CE | Final CE |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|
| control | 1337 | 146,496,016 | 2,999,910,400 | NOT REACHED | — | — | — | 3.008384 | 3.008384 |
| candidate | 1337 | 146,496,033 | 2,703,360,000 | NOT REACHED | — | — | — | 3.015593 | 3.015593 |
| ablation | 1337 | 146,496,016 | 2,703,360,000 | NOT REACHED | — | — | — | 3.020195 | 3.020195 |

## Cost

| Arm | Seed | Consumed tokens | Replayed | Hours to target | Total training hours | tok/s (median) | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 1337 | 2,999,910,400 | 0 | — | 10.60 | 82,415 | 19.25 |
| candidate | 1337 | 2,703,360,000 | 0 | — | 9.59 | 82,208 | 19.58 |
| ablation | 1337 | 2,703,360,000 | 0 | — | 9.57 | 82,309 | 19.25 |

## Verdict

- seed 1337: **not_reached**. The candidate never met the target at a scheduled validation: the hypothesis is not supported.
- overall: **not_reached** (preliminary: a single seed).

Scores use only scheduled evaluations (no interpolation) and count replayed tokens. A saving of one evaluation interval is at the resolution limit of the measurement.
The historical target was set on different training slices; the fresh control is the matched comparison.
