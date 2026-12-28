# Training progress (Track B)

Updated: 2026-12-22 08:03
Target: validation CE ≤ 3.0081611946225166

| Run | n-gram | Plan | Status | Step | Train loss | Val CE | At tokens | CE − target | Target reached | Δ ablation | tok/s | Training ETA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| candidate_seed1338 | off | 2.703B | complete | 16,500/16,500 (100.0%) | 2.7124 (P=32,768) | 3.0133 | 2.703B | +0.0051 | NOT REACHED | -0.0053 | 59,907 | - |
| ablation_seed1338 | off | 2.703B | complete | 16,500/16,500 (100.0%) | 2.7173 (P=32,768) | 3.0186 | 2.703B | +0.0105 | NOT REACHED | - | 59,932 | - |

"CE − target" ≤ 0 at a scheduled evaluation means the target is met. Δ ablation compares runs with the same LR plan (negative is better). The score is the first crossing, not the final value. The ETA excludes validation and checkpoint time.

## Warnings
- none
