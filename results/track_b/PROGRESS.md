# Training progress (Track B)

Updated: 2026-12-13 09:16
Target: validation CE ≤ 3.0081611946225166

| Run | n-gram | Plan | Status | Step | Train loss | Val CE | At tokens | CE − target | Target reached | Δ ablation | tok/s | Training ETA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| candidate_seed1337 | off | 2.703B | complete | 16,500/16,500 (100.0%) | 2.7141 (P=32,768) | 3.0156 | 2.703B | +0.0074 | NOT REACHED | -0.0046 | 72,415 | - |
| ablation_seed1337 | off | 2.703B | complete | 16,500/16,500 (100.0%) | 2.7204 (P=32,768) | 3.0202 | 2.703B | +0.0120 | NOT REACHED | - | 72,628 | - |
| control_seed1337 | off | 3.000B | complete | 18,310/18,310 (100.0%) | 2.7125 (P=32,768) | 3.0084 | 3.000B | +0.0002 | NOT REACHED | - | 72,628 | - |

"CE − target" ≤ 0 at a scheduled evaluation means the target is met. Δ ablation compares runs with the same LR plan (negative is better). The score is the first crossing, not the final value. The ETA excludes validation and checkpoint time.

## Warnings
- none
