#!/usr/bin/env bash
# First-minutes check for a new seed: prints the step-1 training loss of every run.
#   bash scripts/check_seed_start.sh            (default SEED=1338)
# Expected:
#   * the new seed's step-1 loss is NOT 9.365549087524414 (that is seed 1337),
#     otherwise the seed did not reach train.py;
#   * once the ablation has started, its step-1 loss equals the candidate's exactly
#     (Value Residual starts at lambda = 0, so both models are identical at step 1).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
seed="${SEED:-1338}"
reference=9.365549087524414
declare -A loss=()
for arm in candidate ablation control; do
  file="runs/track_b/${arm}_seed${seed}/metrics.jsonl"
  value=""
  if [[ -f "$file" ]]; then
    value="$(grep -m1 '"event": "train", "step": 1,' "$file" \
      | sed -E 's/.*"loss": ([0-9.eE+-]+).*/\1/' || true)"
  fi
  loss[$arm]="${value:-not started}"
  printf '%-10s seed %s  step-1 loss: %s\n' "$arm" "$seed" "${loss[$arm]}"
done
status=0
if [[ "${loss[candidate]}" == "$reference" ]]; then
  echo "PROBLEM: candidate has the seed-1337 loss; the new seed was not used. Stop the run."
  status=1
fi
if [[ "${loss[ablation]}" != "not started" && "${loss[candidate]}" != "not started" ]]; then
  if [[ "${loss[ablation]}" == "${loss[candidate]}" ]]; then
    echo "OK: candidate and ablation start identically."
  else
    echo "PROBLEM: candidate and ablation differ at step 1. Stop and ask before continuing."
    status=1
  fi
fi
(( status )) || echo "Nothing wrong so far."
exit $status
