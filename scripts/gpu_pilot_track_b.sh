#!/usr/bin/env bash
# A few minutes per arm with the real GPU settings (FlashAttention, Liger, BF16,
# torch.compile), BEFORE paying for the long runs. Not a result.
#   GPU_ID=0 bash scripts/gpu_pilot_track_b.sh        (needs data/ultrafineweb_3b)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHON="${PYTHON:-$PWD/.venv/bin/python}"
source_data="${DATA_DIR:-data/ultrafineweb_3b}"
pilot_data=data/track_b_gpu_pilot
pilot_runs=runs/track_b_gpu_pilot
step=163840 # tokens per update: 20 x 2048 x 4
[[ -f "$pilot_data/metadata.json" ]] || "$PYTHON" experiments/track_b/make_subset.py \
  --source "$source_data" --out "$pilot_data" --mix-steps 20 --stage1-steps 40 --decay-steps 20
mkdir -p "$pilot_runs"

# name : n-gram mode : value_residual : updates to train : first cooldown update
for spec in control:off:0:60:40 candidate:off:1:54:38 ablation:off:0:54:38; do
  IFS=: read -r arm mode vr train cooldown <<<"$spec"
  echo "=== pilot: $arm ==="
  # A target of 100 is always met: this exercises the target checkpoint save.
  DATA_DIR="$pilot_data" OUT_DIR="$pilot_runs/$arm" NGRAM_MODE="$mode" VALUE_RESIDUAL="$vr" \
    MIX_START_TOKENS=$((20 * step)) STAGE1_TOKENS=$((40 * step)) \
    DECAY_TOKENS=$((20 * step)) WARMUP_TOKENS=$((2 * step)) \
    TRAIN_TOKENS=$((train * step)) LR_DECAY_START_TOKENS=$((cooldown * step)) \
    TARGET_LOSS=100 bash scripts/train.sh
  [[ -f "$pilot_runs/$arm/target_reached.pt" ]] || { echo "No target checkpoint: $arm" >&2; exit 1; }
  if [[ "$arm" == candidate ]]; then
    CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "${GPU_ID:-0}" --query-gpu=uuid --format=csv,noheader)" \
      "$PYTHON" experiments/track_b/check_cached_generation.py \
      --checkpoint "$pilot_runs/$arm/target_reached.pt" | tee "$pilot_runs/generation_check.txt"
  fi
  rm -f "$pilot_runs/$arm"/*.pt # several GB of pilot checkpoints per arm
done

echo "=== control and ablation should print the same losses for steps 1-30 ==="
grep -H '^step ' "$pilot_runs"/{control,ablation}/train.log
echo "=== speed and memory ==="
grep -H 'tok/s' "$pilot_runs"/*/train.log | tail -n 18
