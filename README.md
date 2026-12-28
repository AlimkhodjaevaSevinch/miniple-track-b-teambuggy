# TeamBuggy — MiniPLE Challenge, Track B: Value Residual on a shorter training plan

**Fundamentals of Data Science, Sapienza University of Rome (2026/27)**
Team: **Diar Kustavletov, Sevinch Alimkhodjaeva, Daniyar Aligulov**

| Deliverable | File |
|---|---|
| Report (2 pages + references, course template) | [`report/TeamBuggy_TrackB_Report.pdf`](report/TeamBuggy_TrackB_Report.pdf) · LaTeX source in [`report/latex/`](report/latex/) |
| Slides used for the presentation | [`slides/TeamBuggy_TrackB_Defense_Slides.pdf`](slides/TeamBuggy_TrackB_Defense_Slides.pdf) |
| Code | this repository (fork of the course starter [`spindro/miniple-challenge` v1.0.2](https://github.com/spindro/miniple-challenge)) |
| Raw results | [`results/track_b/`](results/track_b/) (seed 1337) and [`results/track_b_seed1338/`](results/track_b_seed1338/) (seed 1338) |

## Question

Track B asks whether a 146.5M-parameter MiniPLE model can reach the frozen validation target
**CE ≤ 3.0081611946225166** on `val_l2.bin` with fewer than **2,999,910,400** training tokens.

We trained on a pre-registered **2,703,360,000-token plan (90.1%)** with an earlier cooldown, and added
**layer-0 Value Residual** connections (ResFormer, Zhou et al. 2024):

```
V_l <- V_l + tanh(lambda_l) * (V_0 - V_l),   lambda_l = 0 at initialization
```

One learned scalar per layer 1–17: **+17 parameters** (146,496,033 vs 146,496,016). At step 0 the model is exactly the baseline.

## Result

| Run | Seed | Tokens | Final CE | Δ vs ablation | Scheduled evals won |
|---|---:|---:|---:|---:|---:|
| control (unchanged, full plan) | 1337 | 3.00B | 3.008384 | −0.011811 | — |
| **candidate** (Value Residual, short plan) | 1337 | 2.70B | **3.015593** | **−0.004603** | **66 / 66** |
| ablation (short plan only) | 1337 | 2.70B | 3.020195 | 0 | — |
| **candidate** | 1338 | 2.70B | **3.013297** | **−0.005316** | **65 / 66** |
| ablation | 1338 | 2.70B | 3.018612 | 0 | — |

* **Track B verdict: `not_reached`.** No run crossed the target; the 9.9% cut was too large.
* **Value Residual helps consistently:** lower CE than the equal-token ablation at **131 of 132** scheduled
  validations over two seeds, with no throughput cost. It recovers **39%** of the loss caused by the
  shorter plan (≈116M tokens, ≈3.9% of 3B).
* Zero-shot benchmarks (HellaSwag, PIQA, ARC-E, ARC-C) differ by less than about one standard error.

Details, limitations and costs are in the [report](report/TeamBuggy_TrackB_Report.pdf).

## What we changed in the starter code

| File | Change |
|---|---|
| `model.py` | `value_residual` option: layer-0 value mixing with one `tanh`-gated scalar per layer, also in KV-cached decoding |
| `train.py` | `--value-residual`; data schedule separated from the training plan (`--train-tokens`, earlier cooldown on the same data prefix); `--seed` |
| `scripts/run_track_b.sh`, `scripts/eval_track_b.sh` | the three arms (`control`, `candidate`, `ablation`) and the zero-shot evaluation |
| `scripts/run_seed.sh`, `scripts/check_seed_start.sh` | repeat the experiment with another seed (used for seed 1338) |
| `experiments/track_b/` | pilot tournament, monitoring, `analyze.py` (pre-registered decision rule), `compare_seeds.py` |
| `tests/`, `experiments/track_b/mutation_check.py` | 94 unit tests and 24 planted-bug (mutation) checks |

Full diff against the starter: [`submission/track_b.patch`](submission/track_b.patch).

## Reproduce

Hardware: one NVIDIA RTX 3090 (24 GB). Step-by-step guides: [`RUN_ON_VAST_RTX3090.md`](RUN_ON_VAST_RTX3090.md) (seed 1337, all three arms)
and [`RUN_SEED1338.md`](RUN_SEED1338.md) (another seed).

```bash
bash scripts/install.sh && source .venv/bin/activate
pip install "tokenizers==0.23.3"        # tokenizers 1.0.0 removed get_vocab_size()
python -m unittest discover -s tests     # 94 tests
python -u prepare_data.py --out-dir data/ultrafineweb_3b
GPU_ID=0 bash scripts/gpu_pilot_track_b.sh
GPU_ID=0 SEED=1337 bash scripts/run_track_b.sh control     # also: candidate, ablation
```

Training data and model checkpoints are not included (they are large and are rebuilt by `prepare_data.py`);
checkpoint SHA256 hashes are stored in each run folder.

## Repository layout

* `report/`, `slides/` — final report and presentation.
* `results/track_b/` — seed 1337: metrics, validation curves, evaluations, figures (`results.md`, `summary.json`).
* `results/track_b_seed1338/` — seed 1338: run log, seed comparison, monitoring; raw runs in `results/track_b/runs/*_seed1338`.
* `results/pilot_rtx5080/` — 11-run pilot tournament on an 8.3M-parameter model.
* `submission/` — pre-registered proposal, experiment ledger, demo, earlier markdown report.
* `COURSE_README.md`, `docs/`, `templates/`, `baselines/` — unchanged material from the course starter.
