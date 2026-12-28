# Experiment proposal — Track B: reaching the 3B target on a shorter plan via Value Residual

Updated: 11 December 2026 (prior to renting any `1× RTX 3090` cloud GPU).
Status of the long 3B / 2.70B RTX 3090 runs: **completed (11–13 December 2026)**; full results and post-run analysis are reported in [REPORT.md](REPORT.md). (The pre-registered design below is preserved unchanged from 11 December 2026.)

**Pre-registered pilot selection.** Earlier code in this workspace explored a causal hashed bigram input feature (`+5.75%` parameters). Before spending cloud GPU hours, we ran a controlled 11-variant scaled tournament (`8.3M` params, `13.27M–14.75M` tokens, seed `1337`) plus a full-size `146.5M / 154.9M` memory smoke check on a local **NVIDIA GeForce RTX 5080 (16 GB, BF16)**. Based on the pilot evidence below, we selected **`value_residual`** as the primary RTX 3090 candidate: it delivered **6.6× larger CE improvement** than the hashed bigram (`-0.04046` vs `-0.00613` nats against the matched `ablation`) while adding only **17 scalar parameters (`+0.00001%`)**, completely eliminating any parameter-capacity confound.

- **Team / authors:** TeamBuggy — Diar Kustavletov, Sevinch Alimkhodjaeva, Daniyar Aligulov
- **Primary track:** B — token efficiency, from random initialization.
- **One-sentence research question:** Can MiniPLE augmented with layer-0 Value Residual connections, trained on a 2.70B-token plan, reach frozen validation CE ≤ `3.0081611946225166` with fewer training tokens than the unchanged 3B recipe on the same reconstructed data?

## Hypothesis and mechanism

In deep causal Transformers, value representations (`V`) in upper layers drift away from the raw token-level representation established in layer 0, forcing intermediate layers to re-encode low-level lexical identity through attention. Following **ResFormer / Value Residual** (Zhou et al., 2024; `modded-nanogpt`), each attention layer $l > 0$ mixes its own value projection $V_l$ with layer 0's value projection $V_0$ via a learned per-layer scalar gate $\lambda_l$:

$$V_l \leftarrow V_l + \tanh(\lambda_l)\,(V_0 - V_l), \qquad \lambda_l^{(0)} = 0.$$

- At initialization ($\lambda_l = 0$), the model computes the **exact bit-identical function** of the reference MiniPLE model under the same seed (`1337`), and uses **0 extra RNG draws**.
- During training, `v_lambda` (`17` scalars for layers `1..17`) is assigned to the auxiliary AdamW group (`weight_decay=0.0`).
- During cached KV inference (`forward_cached`), $V_l$ is mixed with $V_0$ before writing to the KV cache, preserving exact mathematical equivalence with full-sequence recomputation with **zero extra KV-cache memory**.

**Prediction:** `value_residual` improves token efficiency enough that a pre-registered 2.70B-token WSD plan reaches `CE ≤ 3.0081611946225166`, while the matched 2.70B `ablation` (without `value_residual`) does not reach it as early.

## Local Pilot Tournament Evidence (RTX 5080, 2026-12-11)

Before renting a cloud RTX 3090, we evaluated 11 configurations on a scaled `8.3M` MiniPLE (`steps_mult=3`, `13.27M` tokens for short-plan contenders vs `14.75M` for `control` whose final CE = `5.16009`):

| Contender | Params (8.3M scale) | Final CE | Δ vs `ablation` | Notes |
|---|---:|---:|---:|---|
| `control` (100% plan) | 8,264,696 | 5.16009 | -0.05942 | Reference budget |
| **`value_residual`** | **8,264,701 (+5)** | **5.17905** | **-0.04046** | **Selected RTX 3090 candidate** |
| `mtp2` (`mtp_weight=0.3`) | 8,314,232 | 5.20318 | -0.01633 | ~2.3× slower throughput |
| `danik_bigram` | 8,791,048 | 5.21338 | -0.00613 | Baseline n-gram feature |
| `bigram_trigram` | 8,791,048 | 5.21537 | -0.00415 | 50/50 bigram + trigram |
| `sqrt_cooldown` | 8,264,696 | 5.21578 | -0.00373 | `1 - sqrt(t)` + `1.5x muon_lr` |
| `combo_best` | 8,791,053 | 5.21927 | -0.00025 | Hurt by `full_softmax` |
| `ablation` (90% plan) | 8,264,696 | 5.21951 | +0.00000 | Matched short-plan control |
| `global_rope` | 8,264,696 | 5.22512 | +0.00561 | Hurt CE |
| `ablation_unigram` | 8,791,048 | 5.22877 | +0.00926 | Capacity-matched unigram |
| `full_softmax` | 8,264,696 | 5.23561 | +0.01610 | Removing `pr360` hurt & slowed |

We also verified `146.5M / 154.9M` CUDA BF16 training (`--grad-checkpointing`, `micro_batch=10`, `grad_accum=8`, `peak_reserved=5.45 GiB`) on RTX 5080, confirming `control` and `ablation` train-loss equivalence (`|diff| <= 0.00019` on steps 1–30).

## Primary metric and exact success criterion

**Predicted training tokens consumed at the first scheduled validation with CE ≤ `3.0081611946225166`**, where CE is the full-vocabulary next-token cross-entropy on the first `128 × 2048` targets of the frozen `val_l2.bin`. Scheduled validations happen every 250 updates (`40,960,000` tokens) and at the end of a plan. Replayed tokens after a restart are added. No interpolation. Cap: `2,999,910,400` tokens.

Decision rule (implemented in `experiments/track_b/analyze.py` and unit-tested):
1. `candidate` never reaches target → `not_reached`
2. `T(candidate) >= cap` or `>= T(control)` → `reached_not_earlier`
3. `T(ablation) <= T(candidate)` → `earlier_without_the_feature`
4. Otherwise → `supported` (preliminary for single seed)

## Control and treatment (RTX 3090)

| Arm | Mechanism | Training plan (updates; cooldown from) | Role |
|---|---|---|---|
| `control` | off | reference: `18,310`; `12,817` (`2.9999B`) | required fresh baseline |
| `candidate` | **`value_residual=True`** | short: `16,500`; `11,550` (`2.7034B`, 90.1%) | primary method |
| `ablation` | off | short: `16,500`; `11,550` (`2.7034B`, 90.1%) | removes `value_residual`, keeps plan |

*(Optional legacy comparison arms `candidate_bigram` and `ablation_unigram` remain available in `scripts/run_track_b.sh` if extra budget is allocated.)*

## Parameters

| Arm | Total = trainable = deployed | Change | Active per token | Auxiliary heads |
|---|---:|---:|---:|---:|
| `control`, `ablation` | 146,496,016 | — | 108,748,432 | 0 |
| `candidate` (`value_residual`) | **146,496,033** | **+17 scalars (+0.00001%)** | 108,748,449 | 0 |

Course band: `131,846,415–161,145,617` (enforced by `train.py`).

## Starting point, data, and stopping policy

- Seed `1337`; random initialization; identical prepared corpus (`openbmb/Ultra-FineWeb` + `Ultra-FineWeb-L3`), frozen `tokenizer.json` and `val_l2.bin`.
- **GPU allocation:** `1× RTX 3090 (24 GB)` on-demand Linux (`20 × 2048 × 4` batch, FlashAttention-2, Liger, BF16, `torch.compile`). Estimated ~35 GPU-hours total (`control` ~11h, `candidate` ~10h, `ablation` ~10h, data prep + pilot + eval ~4h).
- **Mandatory preflight:** `GPU_ID=0 bash scripts/gpu_pilot_track_b.sh` (must pass all 3 arms, match control/ablation steps 1–30, stay `< 23 GiB` peak reserved, and pass `check_cached_generation.py`).
- **Stopping conditions:** abort only for non-finite loss, failed data check, or `> 0.1` nat divergence at update 2,000. Do not alter the plan mid-run.
