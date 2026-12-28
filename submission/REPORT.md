> **Note (28 December 2026):** this markdown report was written after seed 1337 only. The final submitted report, with both seeds (1337 and 1338), is [`report/TeamBuggy_TrackB_Report.pdf`](../report/TeamBuggy_TrackB_Report.pdf).

# Reaching the 3B target on a shorter plan via Value Residual (Track B)

> **Status: Final Report (13 December 2026).** All pre-registered RTX 5080 pilot runs, RTX 3090 3B/2.70B training runs (`control`, `candidate`, `ablation`), full-vocabulary frozen validations, zero-shot benchmark evaluations, and ablations are complete.
> **Primary Track B verdict:** **`not_reached` (preliminary: single seed `1337`).**

- **Team / authors:** **TeamBuggy** — Diar Kustavletov, Sevinch Alimkhodjaeva, Daniyar Aligulov
- **Pre-registered proposal:** [PROPOSAL.md](PROPOSAL.md) (finalized 11 December 2026 before renting cloud compute)

---

## 1. Question and claim

- **Track:** B — token efficiency from random initialization (`seed=1337`).
- **Target:** frozen `val_l2.bin` full-vocabulary cross-entropy $\le 3.0081611946225166$; cap `2,999,910,400` predicted tokens.
- **Research question:** Can MiniPLE augmented with layer-0 **Value Residual** connections (`+17` scalar parameters), trained on a `2,703,360,000`-token WSD plan (`90.1%` of 3B), reach frozen validation CE $\le 3.0081611946225166$ with fewer tokens than the unchanged 3B baseline on the same reconstructed corpus?
- **Pre-registered decision rule:** Fixed prior to GPU runs in [PROPOSAL.md](PROPOSAL.md) and enforced by `experiments/track_b/analyze.py` (no interpolation; qualifying checkpoint saved only at scheduled 250-update validations or plan end; replayed tokens included).
- **Primary target met?** **No (`not_reached`).** Under seed `1337`, `candidate` ended at **`3.015593`** CE (`+0.007431` nats above target), `ablation` ended at **`3.020195`** CE, and even the fresh 3.000B `control` ended at **`3.008384`** CE (`+0.000223` nats above the historical target set on different corpus slices).
- **Strongest supported conclusion:** Although the 9.9% token budget cut (`296.55M` fewer tokens) was too aggressive to cross `3.008161`, **Value Residual delivered a clean, parameter-neutral improvement over the equal-token `ablation` (`-0.004603` nats final CE; lower CE at `66/66` scheduled evaluations; wins on 3 of 4 zero-shot benchmarks) while adding only `+17` scalar parameters (`+0.00001%`) and `<0.13%` throughput difference**. On the matched control–ablation scale, `-0.004603` nats recovers **`39.0%`** of the `0.011811`-nat penalty of stopping at 2.703B tokens (equivalent to roughly `~116M` saved tokens, or `~3.9%` of 3B).

---

## 2. Method

### 2.1 Shorter WSD plan on the exact prefix of the reference data stream

`train.py` separates the **data schedule** (the exact token stream and mixture transition points at updates `9,155` and `12,817`, identical across all arms) from the **training plan** (warmup, cooldown start, sampled-softmax schedule, and stopping update):

| Schedule property | Reference (`control`) | Short plan (`candidate`, `ablation`) |
|---|---:|---:|
| Updates / predicted tokens | `18,310` / `2,999,910,400` | `16,500` / `2,703,360,000` (`90.11%`) |
| Warmup updates | `62` | `62` |
| Linear cooldown to zero | from update `12,817` (`70%`) | from update `11,550` (`70%`) |
| Sampled softmax `P = 14,336` / full vocab from | `10,437` / `12,817` | `9,405` / `11,550` |
| Tokens in 50/25/25 mixture | `899,973,120` | `603,422,720` |
| Planned exposure L2 / QA / style | `80.0% / 10.0% / 10.0%` | `83.3% / 8.35% / 8.35%` |

Peak learning rates (Muon `8e-4`, AdamW `6e-4`), effective batch (`163,840` tokens = `20 × 2048 × 4`), architecture, and seeds remain identical. Figure and schedule CSV: `results/design/schedules.png`, `results/design/schedules.csv`.

### 2.2 Candidate mechanism: Layer-0 Value Residual (`value_residual`)

In deep causal Transformers, value vectors $V_l$ in deeper layers lose direct low-level lexical identity captured in the first layer ($V_0$). Following ResFormer / Value Residual (Zhou et al., 2024; `modded-nanogpt`), each block $l \in \{1, \dots, 17\}$ blends its own projected value tensor $V_l$ with layer 0's value tensor $V_0$ via a learned per-layer scalar gate $\lambda_l$:

$$V_l \leftarrow V_l + \tanh(\lambda_l)\,(V_0 - V_l), \qquad \lambda_l^{(0)} = 0.$$

Key properties verified in code (`model.py`, `train.py`):
- **Bit-identical initialization:** At $\lambda_l = 0$, $\tanh(\lambda_l) = 0$, so step 0 computes the exact same function as stock MiniPLE with zero extra RNG draws (initial shared tensors and first-step updates match `control` and `ablation`).
- **No capacity confound:** Adds `17` scalar parameters (`146,496,033` vs `146,496,016` = `+0.00001%`), assigned to the AdamW group with `weight_decay=0.0`.
- **Exact KV-cached inference:** In `MiniPLE._decoder` (`forward_cached`), `v` is mixed with `v0` prior to appending into `kv_cache[index][1]`, preserving bit-exact mathematical equivalence with full-sequence recomputation while adding **0 bytes** to the KV cache (`tests/test_tournament_features.py`, `experiments/track_b/check_cached_generation.py`).

### 2.3 Pre-registered pilot selection on RTX 5080 (eliminating the bigram capacity confound)

Earlier exploration in this repository implemented a causal hashed bigram table (`+8,429,632` params, `+5.75%`). Before renting cloud GPU hours, we ran a controlled **11-variant tournament** at `8.3M` scale (`steps_mult=3`, `13.27M` tokens for short-plan contenders vs `14.75M` for `control` with final CE `5.16009`, `seed=1337`) plus a full-size `146.5M / 154.9M` BF16 memory check on a local **NVIDIA GeForce RTX 5080 (16 GB)** (`results/pilot_rtx5080/leaderboard.md`, `tournament_curves.png`):

| Rank | Contender | Params (8.3M scale) | Final CE | Δ vs `ablation` | `tok/s` | Outcome |
|---:|---|---:|---:|---:|---:|---|
| 1 | `control` (100% plan) | 8,264,696 | 5.16009 | -0.05942 | 458,223 | Reference budget target |
| **2** | **`value_residual`** | **8,264,701 (+5)** | **5.17905** | **-0.04046** | **417,501** | **Selected RTX 3090 candidate** |
| 3 | `mtp2` (`mtp_weight=0.3`) | 8,314,232 | 5.20318 | -0.01633 | 197,494 | Rejected (~2.3× slower) |
| 4 | `danik_bigram` | 8,791,048 | 5.21338 | -0.00613 | 453,818 | Rejected (`+5.75%` confound, 6.6× smaller gain) |
| 5 | `bigram_trigram` | 8,791,048 | 5.21537 | -0.00415 | 422,212 | Rejected |
| 6 | `sqrt_cooldown` | 8,264,696 | 5.21578 | -0.00373 | 456,386 | Rejected (small gain) |
| 7 | `combo_best` | 8,791,053 | 5.21927 | -0.00025 | 243,932 | Rejected (hurt by `full_softmax`) |
| 8 | `ablation` (90% plan) | 8,264,696 | 5.21951 | +0.00000 | 454,990 | Matched short baseline |
| 9 | `global_rope` | 8,264,696 | 5.22512 | +0.00561 | 442,812 | Negative: hurt CE |
| 10 | `ablation_unigram` | 8,791,048 | 5.22877 | +0.00926 | 449,705 | Negative: unigram capacity control |
| 11 | `full_softmax` (`pr360` off) | 8,264,696 | 5.23561 | +0.01610 | 254,602 | Negative: worst CE & slower |

Selecting `value_residual` directly eliminated the `+5.75%` parameter-capacity confound of `danik_bigram` while showing 6.6× stronger token efficiency in the scaled pilot.

### 2.4 Arms and parameters (RTX 3090 production runs)

| Arm | Feature | Plan | Parameters (total = trainable = deployed) | Delta vs control | Active per token | Auxiliary heads |
|---|---|---|---:|---:|---:|---:|
| `control` | off | reference (`18,310` steps / `3.000B`) | `146,496,016` | — | `108,748,432` | 0 |
| **`candidate`** | **`value_residual=True`** | short (`16,500` steps / `2.703B`) | **`146,496,033`** | **`+17 scalars (+0.00001%)`** | **`108,748,449`** | **0** |
| `ablation` | off | short (`16,500` steps / `2.703B`) | `146,496,016` | `0` | `108,748,432` | 0 |

Course parameter band: `131,846,415–161,145,617` (verified on every run).

### 2.5 Data, lineage, and accounting

- **Initialization:** random, `seed=1337`, no teacher, no warm-start checkpoint.
- **Reconstructed corpus (`prepare_data.py`, `3,040 s` total preparation):**
  - `openbmb/Ultra-FineWeb` (`split=en`, revision `02c85641e3d19a854be2e09139c25adaa9518063`)
  - `openbmb/Ultra-FineWeb-L3` (`QA` + `Multi-Style` synthetic, revision `bc3b1ba986fcaef6871b9790a413b16267c2de0f`)
- **Verified SHA256 hashes (`results/track_b/runs/candidate_seed1337/environment.json`, `results/track_b/data_metadata.json`):**
  - `val_l2.bin` (frozen): `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` (`5,000,001` tokens)
  - `tokenizer.json` (frozen): `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` (`32,768` vocab)
  - `stage1_l2.bin`: `9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454` (`1,500,000,001` tokens)
  - `decay_l2.bin`: `138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007` (`901,000,001` tokens)
  - `decay_l3_qa.bin`: `1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c` (`301,000,001` tokens)
  - `decay_l3_style.bin`: `4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de` (`301,000,001` tokens)
  - `metadata.json`: `4f613f398f2011aaf00177d7621598b071962ab268580a6f8f16b1f5e892435a`
- **Restarts & replayed tokens:** **`0` restarts, `0` replayed tokens** across all three runs.

---

## 3. Reproduction and hardware environment

Source code is self-contained in `track_b_3090/` (derived from `spindro/miniple-challenge` v1.0.2; exact file hashes recorded in `environment.json`: `model.py` `7bfedbc0aa39da3fc032805ad09128dc06f7f682440dd49fee544dc79e6e0be5`, `train.py` `a0200cb5135050d5a3cbfc556ca58560b5c7f2d3c6fc5b0813bf5a108aad86b0`, `inference.py` `25461c8480b92f5ba6e76e0b32ccb9c99aa37fcb11e43a960c9b024439af012a`).

```bash
bash scripts/install.sh && source .venv/bin/activate
python scripts/check_starter.py && python scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -v
python -u prepare_data.py --out-dir data/ultrafineweb_3b
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
GPU_ID=0 bash scripts/gpu_pilot_track_b.sh
for arm in candidate ablation control; do GPU_ID=0 bash scripts/run_track_b.sh "$arm" || break; done
python -m pip install -r requirements-eval.txt
for arm in control candidate ablation; do GPU_ID=0 bash scripts/eval_track_b.sh "runs/track_b/${arm}_seed1337"; done
python experiments/track_b/analyze.py \
  --control runs/track_b/control_seed1337 \
  --candidate runs/track_b/candidate_seed1337 \
  --ablation runs/track_b/ablation_seed1337 \
  --out results/track_b
```

- **Training environment (Vast.ai `1× RTX 3090`, Ubuntu `24.04.5 LTS`, Linux `6.8.0-138-generic x86_64`, `glibc 2.39`):**
  - GPU: `NVIDIA GeForce RTX 3090`, UUID `GPU-d87e9092-a958-dca8-8eee-309df6f0d1f9`, `24,576 MiB` VRAM, default `350.00 W` power limit
  - Driver / CUDA / PyTorch: Driver `595.99.02`, CUDA `12.8`, `torch==2.8.0+cu128`, `flash_attn==2.8.3.post1`, `liger_kernel==0.8.4`, `triton==3.4.0`, `lm_eval==0.4.14.dev0`, `Python 3.12.3`
  - Compile & threads: `torch.compile(mode='max-autotune-no-cudagraphs')`, `OMP_NUM_THREADS=6`
  - Full package freeze: `results/track_b/runs/{control,candidate,ablation}_seed1337/environment.json`
- **Final checkpoints (stored externally in `track_b_results.tar.gz`, excluded from Git):**
  - `control` (`final_l3_mix.pt`, `1.311 GiB`): SHA256 `2ccc9be03a56bb3778f731b562dd2c027fec3c930140f978e0b46bbfd4109222`
  - `candidate` (`final_l3_mix.pt`, `1.311 GiB`): SHA256 `6d3a1302e6fdfb6290de5062f832756fab4492fd45905a40303dc3b5b6113ff6`
  - `ablation` (`final_l3_mix.pt`, `1.311 GiB`): SHA256 `b673418a8452c833655b70ac1a022a634eb6c9c9e5e53ab2291ac3ce0466d07a`

---

## 4. Correctness checks (CPU, RTX 5080, and RTX 3090)

| Check | Scope / Environment | Outcome |
|---|---|---|
| Starter manifest vs `v1.0.2` | Windows CPU (`results/logs/`) | `73/73` base files matched before Track B additions |
| `verify_artifacts.py --checkpoints none` | Windows CPU, Mac M1, RTX 3090 | **PASS** (3 frozen files verified) |
| `check_starter.py` | Mac M1, RTX 3090 | **PASS** |
| Mutation check (`experiments/track_b/mutation_check.py`) | Windows CPU (`results/logs/mutation_check.log`) | **24/24** planted bugs caught |
| Full-size CPU smoke test (`smoke_test.py`) | Windows CPU (`results/smoke/summary.json`) | **8/8** checks PASS |
| Full unit & integration test suite (`tests/`) | Mac M1 & **RTX 3090 (`torch 2.8.0+cu128`)** | **94/94 OK** (`25.45 s` on Mac; `21.521 s` on RTX 3090) |
| RTX 5080 `146.5M / 154.9M` BF16 smoke check | RTX 5080 16 GB (`--grad-checkpointing`, `micro_batch=10`) | Peak `5.45 GiB`; `control` vs `ablation` `|diff| <= 0.00019` (steps 1–30) |
| Official 3B `val_l2.bin` reconstruction | RTX 3090 (`prepare_3b.log`) | Exact SHA256 match `cd9b0e5c...e81a8` (**PASS**) |
| Mandatory GPU pilot (`scripts/gpu_pilot_track_b.sh`) | RTX 3090 BF16 + FlashAttn-2 + Liger + `torch.compile` | All 3 arms **PASS**; peak VRAM `19.58 GiB < 23 GiB` |
| Cached KV decoding parity (`check_cached_generation.py`) | RTX 3090 on `value_residual` pilot checkpoint (`results/track_b/gpu_pilot_generation_check.txt`) | **PASS** (`greedy agreement: 32/32; largest logit gap: 0.0000`) |

---

## 5. Results

### 5.1 Frozen validation loss & Track B target

| Arm | Parameters | Planned & consumed tokens | Reached? | Best / Final CE | Final PPL | Δ CE vs `ablation` |
|---|---:|---:|---|---:|---:|---:|
| `control` | `146,496,016` | `2,999,910,400` | NOT REACHED (`+0.000223`) | `3.008384` | `20.2546` | `-0.011811` |
| **`candidate`** (`value_residual`) | **`146,496,033`** | **`2,703,360,000`** | **NOT REACHED (`+0.007431`)** | **`3.015593`** | **`20.4012`** | **`-0.004603`** |
| `ablation` | `146,496,016` | `2,703,360,000` | NOT REACHED (`+0.012034`) | `3.020195` | `20.4953` | `0.000000` |

### 5.2 Compute cost, throughput, and memory

| Arm | Consumed tokens | Replayed tokens | Restarts | Training wall hours | Median `tok/s` | Peak allocated / reserved VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `control` | `2,999,910,400` | `0` | `0` | `10.60 h` (`38,162.7 s`) | `82,415` | `19.25 GiB` / `20.31 GiB` |
| **`candidate`** | `2,703,360,000` | `0` | `0` | `9.59 h` (`34,525.3 s`) | `82,208` | `19.58 GiB` / `20.74 GiB` |
| `ablation` | `2,703,360,000` | `0` | `0` | `9.57 h` (`34,442.0 s`) | `82,309` | `19.25 GiB` / `20.31 GiB` |

### 5.3 Zero-shot downstream benchmarks (full datasets, `limit=null`, `truncated_requests=0`)

Evaluated on `final_l3_mix.pt` (as `target_reached.pt` was not triggered), totaling `15,428` examples across four benchmarks:

| Benchmark (`primary metric`) | `control` (3.000B) | `candidate` (2.703B, `value_residual`) | `ablation` (2.703B) | `candidate − ablation` | Historical 3B (other slices) |
|---|---:|---:|---:|---:|---:|
| HellaSwag `acc_norm` (`n=10,042`) | `32.91% ± 0.47%` | **`32.93% ± 0.47%`** | `32.60% ± 0.47%` | **`+0.33%`** | `32.95%` |
| PIQA `acc` (`n=1,838`) | `63.93% ± 1.12%` | **`64.09% ± 1.12%`** | `63.98% ± 1.12%` | **`+0.11%`** | `64.15%` |
| ARC-Easy `acc` (`n=2,376`) | `54.55% ± 1.02%` | **`53.16% ± 1.02%`** | `52.19% ± 1.02%` | **`+0.97%`** | `54.59%` |
| ARC-Challenge `acc_norm` (`n=1,172`) | `26.11% ± 1.28%` | `25.17% ± 1.27%` | `25.77% ± 1.28%` | `-0.60%` *(within 1 stderr; raw `acc` `23.55%` vs `21.84%`)* | `26.88%` |

Plots and underlying CSV/JSON data: `results/track_b/validation_ce.png`, `results/track_b/ce_difference.png`, `results/track_b/validation_curves.csv`, `results/track_b/summary.json`, `results/track_b/results.md`, and per-run `results/track_b/runs/*/losses.png`.

---

## 6. Interpretation and analysis

1. **Pre-registered hypothesis:** **Not supported (`not_reached`).** `candidate` finished at `3.015593` CE (`+0.007431` nats above `3.0081611946225166`).
2. **What the matched ablation proved:** At the exact same `2,703,360,000` training tokens, identical batch stream, and effectively identical parameter count (`+17` scalars = `+0.00001%`), `value_residual` lowered frozen validation CE on **all `66/66` scheduled evaluation points** from step `250` (`5.425340` vs `5.435464`, `-0.010125` nats) through step `16,500` (`3.015593` vs `3.020195`, **`-0.004603` nats**), with a mean advantage of **`-0.006754` nats** across the curve (`min -0.017806` at step `500`, `max -0.003736` at step `9,000`, `-0.008951` mid-cooldown at step `14,000`). It also outperformed `ablation` on 3 of 4 zero-shot tasks and matched/edged out the 3.000B `control` on HellaSwag (`32.93%` vs `32.91%`) and PIQA (`64.09%` vs `63.93%`).
3. **Why the target was missed despite a clean mechanism win:**
   - **Budget cut size vs mechanism gain:** Removing `296.55M` tokens (`9.89%` of 3B) degraded final validation CE by `+0.011811` nats (`ablation` `3.020195` vs fresh `control` `3.008384`). `value_residual` recovered **`39.0%`** of that deficit (`0.004603 / 0.011811`), corresponding to roughly `~116M` tokens (`~3.9%` token savings) rather than the pre-registered `~10%` savings.
   - **Corpus-slice variance:** Even the unmodified 3.000B `control` landed at `3.008384` (`+0.000223` nats above the historical target `3.008161` measured on earlier corpus slices), confirming that historical targets are sensitive at the fourth decimal place to HuggingFace shard reconstruction.
4. **Pilot-to-3B scaling attenuation (key empirical finding):** In the 6-layer `8.3M` RTX 5080 pilot (`13.27M` tokens), `value_residual` recovered `68.1%` of the 10%-token gap (`-0.04046` of `0.05942` nats), whereas in the 18-layer `146.5M` model over `2.703B` tokens it recovered `39.0%` (`-0.004603` of `0.011811` nats). In wider and longer-trained models, residual blocks have more capacity to preserve early lexical features on their own, making the architectural shortcut smaller — though still reliably positive at zero parameter cost.
5. **Secondary negative findings from the pilot tournament:** Turning off PR #360 sampled softmax (`full_softmax`) worsened `8.3M` validation CE by `+0.01610` nats while nearly halving throughput (`254.6k` vs `455.0k tok/s`), indicating that PR #360 acts as beneficial implicit regularization on this corpus; replacing global NoPE with RoPE (`global_rope`) also degraded CE (`+0.00561` nats), validating the starter's hybrid GGLLL NoPE/RoPE layout.

---

## 7. Cost and limitations

- **Cloud GPU compute (Vast.ai `1× RTX 3090`, `$0.218/hr`, Bulgaria):**
  - Training runs: `29.76` GPU-hours (`candidate` `9.59 h` + `ablation` `9.57 h` + `control` `10.60 h`).
  - Data preparation, mandatory GPU pilot (`0.37 h`), evaluations, and archiving: `~5.7` wall hours (`data prep` `3,040 s` = `0.84 h`).
  - **Total cloud spend: exactly `$7.84`** (`$2.16` remaining from `$10.00` deposit; cloud instance destroyed, `$0.00/hr` ongoing).
- **Local compute (`$0` spent):** Windows laptop CPU (early baseline & Track A archive), MacBook M1 (unit tests & packaging), teammate's friend's RTX 5080 16 GB workstation (pilot tournament & 146M smoke verification).
- **Limitations:**
  - Single random seed (`1337`): Track B verdict is strictly preliminary.
  - Development-set evaluations only (frozen `val_l2.bin` and public zero-shot suites; no hidden instructor test set).
  - Pre-registered 2.703B plan cut `9.9%` of tokens, exceeding the `~3.9%` token-efficiency gain measured for `value_residual`.
  - Evaluated uniform scalar mixing with layer 0 (`V_0`) only, without per-head gates or `V_{l-1}` variants.

**Next experiment:** Evaluate `value_residual` on a **`2.88B`-token plan** (`~4%` token reduction, matched to the observed `-0.0046` nat gain) or at the full **3.000B budget**, and replicate all arms across seeds `1338` and `1339` to establish multi-seed confidence bounds.

---

## 8. Artifact index and references

| Artifact | Location (relative to `track_b_3090/`) |
|---|---|
| Pre-registered proposal | `submission/PROPOSAL.md` |
| Final report, ledger, 5-min demo script | `submission/REPORT.md`, `submission/LEDGER.md`, `submission/DEMO.md` |
| Machine-readable result metadata | `submission/results/result_control.json`, `result_candidate.json`, `result_ablation.json`, `result_ablation_unigram.json` |
| RTX 3090 plots, summary, & curves | `results/track_b/validation_ce.png`, `ce_difference.png`, `validation_curves.csv`, `summary.json`, `results.md` |
| RTX 3090 per-run logs, SHA256, envs, & evals | `results/track_b/runs/{control,candidate,ablation}_seed1337/` |
| RTX 3090 GPU pilot generation check & data manifest | `results/track_b/gpu_pilot_generation_check.txt`, `results/track_b/data_metadata.json` |
| RTX 5080 11-variant pilot tournament evidence | `results/pilot_rtx5080/leaderboard.md`, `leaderboard.json`, `tournament_curves.png`, `smoke_146m_summary.txt` |
| Design schedules & local correctness logs | `results/design/`, `results/logs/`, `results/smoke/`, `results/pilot_interrupted/` |
| Checkpoints (`final_l3_mix.pt`, 3 × `1.311 GiB`) | External archive `../track_b_results.tar.gz` (SHA256 verified above; excluded from Git) |

**References:** course starter `spindro/miniple-challenge` v1.0.2; Zhou et al. (2024), *Value Residual Learning For Alleviating Attention Concentration In Transformers* (ResFormer), arXiv:2410.17897; Roy et al. (2022), arXiv:2207.06366; Kazemnejad et al. (2023), arXiv:2305.19466; Hägele et al. (2024), arXiv:2405.18392; KellerJordan/modded-nanogpt (Value Residual & PR #360 sampled softmax); Muon / Moonlight scaling, arXiv:2502.16982.
