# Experiment ledger (all attempts, including failures)

- **Team:** **TeamBuggy** — Diar Kustavletov, Sevinch Alimkhodjaeva, Daniyar Aligulov
- **Total cloud GPU-hours (3B / 2.70B training runs):** **`29.76` GPU-hours** (`candidate` `9.59 h` + `ablation` `9.57 h` + `control` `10.60 h`) on `1× NVIDIA GeForce RTX 3090` (`24 GB`, `$0.218/hr`)
- **Total cloud rental & spend:** ~`35.5` billed hours including data prep (`3,040 s` = `0.84 h`), mandatory GPU pilot (`0.37 h`), evaluations, and archiving; **exact total spend = `$7.84`** (`$2.16` remaining of `$10.00` deposit; instance destroyed, `$0.00/hr` ongoing)
- **Local compute spend (`$0`):** Windows laptop CPU (early baseline & Track A archive), MacBook Air M1 (unit tests & packaging), and teammate's friend's `RTX 5080 (16 GB)` workstation (pilot tournament & memory smoke checks)

## Environments used

1. **Windows 11 CPU laptop (26 Nov 2026):** Intel i5-1135G7 (4 cores), 7.7 GB RAM, no NVIDIA GPU; Python 3.11.4, PyTorch 2.15.0+cpu.
2. **MacBook Air M1 (30 Nov – 13 Dec 2026):** Apple Silicon CPU/MPS; Python 3.13.2, PyTorch 2.10.0 (`mps: True`).
3. **Local RTX 5080 16 GB workstation (11 Dec 2026):** Linux, Python 3.14.10, PyTorch `2.11.0+cu128`, `bf16`, `sdpa`, `chunked` loss backend (`results/pilot_rtx5080/friend_gpu_env.json`).
4. **Cloud `1× RTX 3090 24 GB` (11–13 Dec 2026, Vast.ai Bulgaria):** Ubuntu 24.04.5 LTS, Driver `595.99.02`, CUDA `12.8`, Python `3.12.3`, PyTorch `2.8.0+cu128`, `flash_attn 2.8.3.post1`, `liger_kernel 0.8.4`, `triton 3.4.0`, `lm_eval 0.4.14.dev0` (`results/track_b/runs/*/environment.json`).

## Chronological log (all attempts)

| # | Date | Environment | Activity | Configuration | Result / status | Decision |
|---|---|---|---|---|---|---|
| 1 | 2026-11-26 | Windows CPU | Checks of unmodified starter `v1.0.2` | `verify_artifacts`, `check_starter`, unit tests, source manifest | 73/73 files match manifest; artifacts PASS; `check_starter` fails in PowerShell (`bash` missing), passes in Git Bash; tests 27/29 (2 Windows platform errors) | Baseline recorded |
| 2 | 2026-11-26 | Windows CPU | Local 36M smoke data prep | `prepare_data.py --stage1-tokens 24000000 --decay-tokens 4000000 --mix-start-tokens 20000000` | `365 s`; frozen `val_l2.bin` SHA256 exact match; 36M tokens in `data/local_smoke_36m` | Used for local tests |
| 3 | 2026-11-26 | Windows CPU | Track A start (**abandoned** — team switched to Track B) | Bigram module + Track A tooling | Tests & 10/10 mutation checks passed; `check_starter` failed (`NameError`), fixed; first smoke test timed out, second stopped at Track B switch. No Track A quality result | Archived outside submission |
| 4 | 2026-11-26 | Windows CPU | Track B unit tests (first full run) | 84 tests (29 course + 55 new) | 82 pass, same 2 Windows platform errors | Continue |
| 5 | 2026-11-26 | Windows CPU | `check_starter` after Track B changes | Git Bash | PASS | Continue |
| 6 | 2026-11-26 | Windows CPU | Mutation check | `experiments/track_b/mutation_check.py`, 24 planted bugs | 24/24 caught (`results/logs/mutation_check.log`) | Continue |
| 7 | 2026-11-26 | Windows CPU | Full-size CPU smoke test | `experiments/track_b/smoke_test.py`, 4–5 updates, ctx 64 | `349 s`; 8/8 checks PASS (`results/smoke/summary.json`) | Continue |
| 8 | 2026-11-26 | Windows CPU | Scaled-down CPU pilot | `experiments/track_b/pilot.py`, 8.26M params, 600/540/540 updates | **Interrupted** (~13:50, started 13:33) by low-memory guard (7.7 GB RAM): control reached update 410/600 (`6.0843` CE at step 390); candidate & ablation never started (`results/pilot_interrupted/`) | Move pilots to GPU |
| 9 | 2026-11-26 | Windows CPU | Final local checks on bigram draft | `results/logs/final_checks.log` | Artifacts PASS; `check_starter` PASS; 86 tests (84 pass, 2 Windows errors) | Package draft |
| 10 | 2026-11-26 | Windows CPU | Packaging verification | Patch & code archive check | Archive & working tree identical; 86 tests pass (same 2 Windows errors) | Hand off to pilot phase |
| 11 | 2026-11-30 | MacBook Air M1 | Audit + 11-variant tournament kit | Created cross-platform 16 GB dual pilot (`danik_strict` + `tournament` testing `value_residual`, `mtp2`, `sqrt_cooldown`, `bigram_trigram`, `global_rope`, `full_softmax`) | `check_starter` PASS; `verify_artifacts` PASS; **86/86** (`danik_strict`) and **92/92** (`tournament`) unit tests PASS | Sent dual kit to RTX 5080 |
| 12 | 2026-12-11 | RTX 5080 16 GB | Danik strict `8.3M` pilot (4 arms) | `seed=1337`, `control` `4.92M` vs `4.42M` tokens, `bf16`, `sdpa` | `control` `5.766037` (`yes`), `candidate` `5.825942`, `ablation` `5.835091`, `ablation_unigram` `5.826789` (`NOT REACHED`) | Confirmed 9.9% cut is steep for bigram |
| 13 | 2026-12-11 | RTX 5080 16 GB | Full `146.5M / 154.9M` BF16 memory & parity smoke | `--grad-checkpointing`, `micro_batch=10`, `grad_accum=8`, 60/54/54 steps | Peak reserved `5.45 GiB`; `control` vs `ablation` `|diff| <= 0.00019` on steps 1–30 (`results/pilot_rtx5080/smoke_146m_summary.txt`) | Validated 146M BF16 baseline |
| 14 | 2026-12-11 | RTX 5080 16 GB | **11-variant `8.3M` tournament** (`steps_mult=3`) | `seed=1337`, `13.27M` short tokens vs `14.75M` `control` (`5.16009` CE) | **`value_residual` #1 contender** (`5.17905` CE, **`-0.04046`** nats vs `ablation`, `+5` scalars); `mtp2` `-0.01633` (2.3× slower); `danik_bigram` `-0.00613`; **`global_rope` (`+0.00561`) & `full_softmax` (`+0.01610`) hurt CE** | **Selected `value_residual` for RTX 3090** |
| 15 | 2026-12-11 | MacBook Air M1 | Build RTX 3090 `value_residual` release | Added `value_residual` to `forward_cached` (`model.py`), resume check (`train.py`), updated `PROPOSAL.md` & launchers | `check_starter` PASS; `verify_artifacts` PASS; **94/94** unit tests OK (`25.45 s`) | Packaged `miniple_track_b_3090.zip` |
| 16 | 2026-12-11 | Vast.ai `1× RTX 3090` | Cloud setup, tests, & 3B data preparation | `torch 2.8.0+cu128`, `flash-attn 2.8.3.post1`, `liger 0.8.4`, `prepare_data.py --out-dir data/ultrafineweb_3b` | **94/94** unit tests OK (`21.521 s`); `val_l2.bin` SHA256 PASS; ~3B corpus prepared in `~3,040 s` (`50.7 min`) | Proceed to mandatory GPU pilot |
| 17 | 2026-12-11 | `1× RTX 3090` | Mandatory `scripts/gpu_pilot_track_b.sh` + cached gen parity | 3 arms (`control` 60 steps, `candidate` & `ablation` 54 steps), BF16 + FlashAttn-2 + Liger + `torch.compile` | All 3 arms PASS; peak `19.58 GiB < 23 GiB`; `check_cached_generation.py`: **`32/32` greedy agreement, `0.0000` max gap, PASS** | Green light for 30h budget |
| 18 | 2026-12-11 – 12-12 | `1× RTX 3090` | **Full `candidate_seed1337` (`value_residual`)** | `16,500` updates / `2,703,360,000` tokens, `+17` scalars (`146,496,033` params) | `9.59 h` (`34,525.3 s`), `0` restarts, `82,208 tok/s`, peak `19.58 / 20.74 GiB`; Val CE **`3.015593`** (`NOT REACHED`, `-0.004603` vs `ablation`) | Run `ablation` |
| 19 | 2026-12-12 | `1× RTX 3090` | **Full `ablation_seed1337`** | `16,500` updates / `2,703,360,000` tokens, `146,496,016` params | `9.57 h` (`34,442.0 s`), `0` restarts, `82,309 tok/s`, peak `19.25 / 20.31 GiB`; Val CE `3.020195` (`NOT REACHED`) | Run `control` |
| 20 | 2026-12-12 – 12-13 | `1× RTX 3090` | **Full `control_seed1337`** | `18,310` updates / `2,999,910,400` tokens, `146,496,016` params | `10.60 h` (`38,162.7 s`), `0` restarts, `82,415 tok/s`, peak `19.25 / 20.31 GiB`; Val CE `3.008384` (`NOT REACHED`, `+0.000223` vs historical target) | Run full evaluations |
| 21 | 2026-12-13 | `1× RTX 3090` | `eval_track_b.sh` + `analyze.py` + archive & destroy | Full `val_l2.bin` + 4 `lm_eval` zero-shot benchmarks (15,428 examples per arm) on `final_l3_mix.pt` | `candidate` beat `ablation` on 3/4 tasks (HellaSwag `32.93%`, PIQA `64.09%`, ARC-E `53.16%`) & `control` on 2/4; verdict `not_reached`; archives verified; Vast.ai instance destroyed (**`$7.84` total**) | Finalize Stage 6 submission docs |

## Completed long runs (RTX 3090 summary)

| Run | Feature | Seed | Consumed tokens | Replayed | Training GPU-hours | Final Val CE | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `control` | off (3B baseline) | 1337 | 2,999,910,400 | 0 | 10.60 h | 3.008384 | NOT REACHED |
| **`candidate`** | **`value_residual` (`+17` scalars)** | **1337** | **2,703,360,000** | **0** | **9.59 h** | **3.015593** | **NOT REACHED (`-0.004603` vs `ablation`)** |
| `ablation` | off (short plan) | 1337 | 2,703,360,000 | 0 | 9.57 h | 3.020195 | NOT REACHED |
| `ablation_unigram` | superseded optional arm | — | — | — | — | — | Not run (`value_residual` has no capacity confound) |
