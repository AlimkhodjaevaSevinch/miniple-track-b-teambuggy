#!/usr/bin/env bash
# Repeat the Track B experiment with another seed (default 1338), then evaluate and compare.
#   GPU_ID=0 bash scripts/run_seed.sh                      # candidate, ablation, control
#   ARMS="candidate ablation" GPU_ID=0 bash scripts/run_seed.sh   # cheaper: no control
#   SEED=1339 GPU_ID=0 bash scripts/run_seed.sh            # another seed
# Results go to runs/track_b/<arm>_seed<SEED>; seed 1337 is never touched.
# Safe to re-run after a crash: finished arms are skipped, an interrupted arm resumes
# from its latest.pt.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export SEED="${SEED:-1338}"
export GPU_ID="${GPU_ID:-0}"
arms="${ARMS:-candidate ablation control}"
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
[[ "$SEED" != 1337 ]] || { echo "Seed 1337 is already done; choose another SEED." >&2; exit 2; }

for arm in $arms; do
  run="runs/track_b/${arm}_seed${SEED}"
  if [[ "$(cat "$run/status" 2>/dev/null || true)" == complete ]]; then
    echo "=== $arm seed $SEED: already complete, skipping ==="
  elif [[ -f "$run/latest.pt" ]]; then
    echo "=== $arm seed $SEED: resuming from $run/latest.pt ==="
    bash scripts/run_track_b.sh "$arm" --resume "$run/latest.pt"
  else
    if [[ -e "$run/metrics.jsonl" ]]; then  # crashed before the first checkpoint
      mv "$run" "${run}_failed_$(date +%s)"
      echo "=== $arm: earlier attempt had no checkpoint, moved aside ==="
    fi
    echo "=== $arm seed $SEED: training from scratch ==="
    bash scripts/run_track_b.sh "$arm"
  fi
done

"$python_bin" -m pip install -q -r requirements-eval.txt
for arm in $arms; do
  run="runs/track_b/${arm}_seed${SEED}"
  if [[ -f "$run/evaluation.json" ]]; then echo "=== $arm: already evaluated ==="; continue; fi
  bash scripts/eval_track_b.sh "$run"
done

# Seed 1337 reference curves (metrics only) next to the new runs, for the comparison.
for arm in candidate ablation control; do
  ref="runs/track_b/${arm}_seed1337"
  if [[ ! -f "$ref/metrics.jsonl" ]]; then
    mkdir -p "$ref"
    cp "results/track_b/runs/${arm}_seed1337/metrics.jsonl" "$ref/"
  fi
done
"$python_bin" experiments/track_b/compare_seeds.py runs/track_b --seeds 1337 "$SEED" \
  --out "results/track_b_seed${SEED}"

if [[ " $arms " == *" control "* ]]; then
  "$python_bin" experiments/track_b/analyze.py \
    --control runs/track_b/control_seed1337 "runs/track_b/control_seed${SEED}" \
    --candidate runs/track_b/candidate_seed1337 "runs/track_b/candidate_seed${SEED}" \
    --ablation runs/track_b/ablation_seed1337 "runs/track_b/ablation_seed${SEED}" \
    --out "results/track_b_seed${SEED}"
fi

archive="$(cd .. && pwd)/track_b_seed${SEED}_results.tar.gz"
tar --exclude='*.pt' -czf "$archive" runs/track_b "results/track_b_seed${SEED}"
echo "Done. Download $archive, check that it opens, then Destroy the server."
