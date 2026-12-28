# Brief demonstration (about 5 minutes) — TeamBuggy (Track B)

Steps 1–3 run on a laptop CPU in under a minute without training data or checkpoints. Run from `track_b_3090/` using `.venv` (Python + PyTorch).

## 1. The hypothesis and pre-registered pilot selection (1 minute)

> **Track B goal:** Reach frozen `val_l2.bin` CE ≤ `3.0081611946225166` in fewer than `2,999,910,400` predicted tokens.
> **Method:** Shorten the WSD plan to `2,703,360,000` tokens (`90.1%` of 3B, reading an exact prefix of the data stream) and add **layer-0 Value Residual** connections ($V_l \leftarrow V_l + \tanh(\lambda_l)(V_0 - V_l)$, $\lambda_l^{(0)} = 0$), adding only **`+17` scalar parameters (`+0.00001%`)**.

- Show `results/design/schedules.png`: only the learning-rate schedule and stop update move (`18,310` → `16,500`), while data boundaries (`9,155` and `12,817`) remain locked.
- Show `results/pilot_rtx5080/tournament_curves.png` and `leaderboard.md`: from an 11-variant scaled RTX 5080 pilot, `value_residual` (`-0.04046` nats vs `ablation`) beat `danik_bigram` (`-0.00613` nats) by **6.6×** with **0 capacity confound**.

## 2. Show mathematical exactness & zero capacity confound in code (1 minute)

```bash
python -m unittest tests.test_tournament_features -v
python experiments/track_b/count_parameters.py
```

Key guarantees verified live:
- At init ($\lambda_l = 0$), `value_residual` produces identical outputs to stock MiniPLE (exact no-op, 0 extra RNG draws).
- `forward_cached` (KV-cached generation) agrees bit-for-bit with full-sequence recomputation (`0` extra KV-cache bytes; also verified in CUDA BF16 on RTX 3090 in `results/track_b/gpu_pilot_generation_check.txt`: **`greedy agreement: 32/32; largest logit gap: 0.0000; PASS`**).
- Parameter count matches `146,496,033` vs `146,496,016` (`+17` scalars inside the `131.85M–161.15M` course band).

## 3. Reproducible evaluation, fairness, and RTX 3090 results (2 minutes)

```bash
python -m unittest tests.test_track_b_training -v
```

Show the fair-comparison invariants (exact batch prefix, `0` replayed tokens, identical control/ablation behavior until cooldown) and walk through the final RTX 3090 plots and summary (`results/track_b/`):
- Show `results/track_b/validation_ce.png` and `results/track_b/ce_difference.png`: `candidate` beats the matched `ablation` at **every single one of the `66/66` scheduled validations** (`-0.004603` nats final CE: `3.015593` vs `3.020195`, mean `-0.006754` nats across the run), recovering `39.0%` of the 9.9%-token gap (`~116M` token-equivalent).
- Show `results/track_b/runs/candidate_seed1337/evaluation.json` vs `ablation_seed1337/evaluation.json`: `candidate` improves **3 of 4 zero-shot benchmarks** (HellaSwag `32.93%` vs `32.60%`, PIQA `64.09%` vs `63.98%`, ARC-Easy `53.16%` vs `52.19%`).
- Reproducible evaluation command on the final checkpoint (downloaded externally in `track_b_results.tar.gz`; since the target was not met, `final_l3_mix.pt` is evaluated rather than `target_reached.pt`):

```bash
python scripts/evaluate_loss.py \
  --checkpoint runs/track_b/candidate_seed1337/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 20 --out runs/demo_validation.json
```

(Expected frozen `val_l2.bin` CE on CUDA BF16: `3.0155925`, perplexity `20.4012`, checkpoint SHA256 `6d3a1302e6fdfb6290de5062f832756fab4492fd45905a40303dc3b5b6113ff6`.)

## 4. Meaningful failure cases and scientific lessons (1 minute)

1. **Primary Track B failure (`not_reached` + scaling attenuation):** Cutting 9.9% of training tokens (`296.55M` tokens) cost `+0.011811` nats (`ablation` `3.020195` vs fresh `control` `3.008384`), while `value_residual` recovered `39.0%` (`-0.004603` nats) — missing the `3.008161` target by `+0.007431` nats. Crucially, the relative gain attenuated from `68.1%` gap recovery in the 6-layer `8.3M` pilot (`-0.04046` nats) down to `39.0%` in the 18-layer `146.5M` 3B run (`-0.004603` nats), showing why scaled pilots must be calibrated conservatively (next step: `~2.88B` tokens rather than `2.70B`).
2. **Corpus-slice sensitivity:** Even the unmodified fresh `3.000B` `control` (`3.008384`) narrowly missed the historical `3.008161` threshold (`+0.000223` nats) due to HuggingFace slice reconstruction, proving why a matched control on the same prepared corpus is mandatory.
3. **Negative pilot finding (`full_softmax`) & starter check lesson:** Turning off PR #360 sampled softmax in the RTX 5080 pilot *worsened* CE (`+0.01610` nats) while slowing training by ~44%; earlier in development, `scripts/check_starter.py` caught a CLI parser `NameError` missed by unit tests (fixed prior to any GPU run).
