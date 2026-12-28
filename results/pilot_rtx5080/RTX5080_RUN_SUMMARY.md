# Dual Pilot & Tournament Run Summary (NVIDIA GeForce RTX 5080)

Everything completed cleanly on the **NVIDIA GeForce RTX 5080** (`CUDA_VISIBLE_DEVICES=0`, `torch 2.11.0+cu128`, `bf16`, `sdpa`, `chunked` loss backend).

---

## 1. Danik's 8.3M Pilot (`danik_strict/results/pilot_8m/results.md`)

| Arm | Seed | Parameters | Planned tokens | Reached? | Final CE | tok/s (median) | Peak GiB |
|---|---:|---:|---:|---|---:|---:|---:|
| `control` | 1337 | 8,264,696 | 4,915,200 | yes | 5.766037 | 414,305 | 1.35 |
| `candidate` | 1337 | 8,791,048 | 4,423,680 | NOT REACHED | 5.825942 | 405,721 | 1.35 |
| `ablation` | 1337 | 8,264,696 | 4,423,680 | NOT REACHED | 5.835091 | 412,189 | 1.35 |
| `ablation_unigram` | 1337 | 8,791,048 | 4,423,680 | NOT REACHED | 5.826789 | 406,726 | 1.35 |

---

## 2. Full 146M / 154.9M Smoke Check (`danik_strict/results/smoke_146m_summary.txt`)

Ran with `--grad-checkpointing` (`cuda/bf16`, `sdpa`, `chunked` loss, `micro_batch=10`, `grad_accum=8`):

- **`control`** (146,496,016 params): 60 steps (9.83M tokens), final val L2 loss `6.5159` (ppl `675.80`), median `25,863 tok/s`, peak allocated `4.40 GiB` (reserved `5.45 GiB`).
- **`candidate`** (154,925,648 params): 54 steps (8.85M tokens), final val L2 loss `6.5539` (ppl `702.00`), median `25,646 tok/s`, peak allocated `4.53 GiB` (reserved `5.45 GiB`).
- **`ablation`** (146,496,016 params): 54 steps (8.85M tokens), final val L2 loss `6.5640` (ppl `709.09`), median `26,528 tok/s`, peak allocated `4.40 GiB` (reserved `5.45 GiB`).

### Control vs Ablation train loss on steps 1, 10, 20, 30:
- step  1: `control=9.365503311157227` | `ablation=9.365503311157227` | `|diff|=0.0`
- step 10: `control=8.70040512084961` | `ablation=8.700557708740234` | `|diff|=0.000152587890625`
- step 20: `control=7.471832275390625` | `ablation=7.472026348114014` | `|diff|=0.00019407272338867188`
- step 30: `control=6.675083160400391` | `ablation=6.6750688552856445` | `|diff|=1.430511474609375e-05`

---

## 3. 11-Variant Tournament (`tournament/results/tournament/leaderboard.md`, `steps_mult=3`)

Target CE (`control` final): **5.160088**. Negative Δ CE is better.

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
