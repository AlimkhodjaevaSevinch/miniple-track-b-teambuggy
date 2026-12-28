#!/usr/bin/env bash
# Final measurements for one finished run (use on the rented GPU).
#   GPU_ID=0 bash scripts/eval_track_b.sh runs/track_b/candidate_seed1337
# Scores target_reached.pt when the run reached the target, otherwise the final
# checkpoint. The four benchmarks need once:
#   python -m pip install -r requirements-eval.txt
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
run="${1:?Usage: GPU_ID=0 bash scripts/eval_track_b.sh RUN_DIRECTORY}"
if [[ -f "$run/target_reached.pt" ]]; then
  checkpoint="$run/target_reached.pt"
  echo "Qualifying checkpoint found."
else
  checkpoint="$run/final_l3_mix.pt"
  echo "TARGET NOT REACHED in this run; scoring the final checkpoint."
fi
[[ -f "$checkpoint" ]] || { echo "No checkpoint: $checkpoint" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "${GPU_ID:-0}" --query-gpu=uuid --format=csv,noheader)"
export PYTHONUNBUFFERED=1

# Same evaluator settings as the training monitor (batch 20).
"$python_bin" scripts/evaluate_loss.py --checkpoint "$checkpoint" \
  --data-dir baselines/validation --batch-size 20 --out "$run/validation.json"
# Full benchmark suite, no --limit.
"$python_bin" scripts/evaluate.py --checkpoint "$checkpoint" \
  --data-dir baselines/validation --batch-size 8 --out "$run/evaluation.json"
"$python_bin" loss_plots.py "$run"
"$python_bin" experiments/track_b/collect_env.py --out "$run/environment.json" \
  --data-dir "${DATA_DIR:-data/ultrafineweb_3b}"
sha256sum "$checkpoint" | tee "$run/checkpoint.sha256"
echo "Done. Copy $run to your own computer before deleting the rented machine."
