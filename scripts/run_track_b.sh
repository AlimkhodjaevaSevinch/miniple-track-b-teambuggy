#!/usr/bin/env bash
# One arm of the Track B experiment, launched through the standard launcher.
#   GPU_ID=0 bash scripts/run_track_b.sh ARM [--resume CHECKPOINT]
# ARM: control | candidate | ablation | candidate_bigram (optional) | ablation_unigram (optional)
# Optional environment: SEED (default 1337), DATA_DIR, OUT_DIR, GPU_ID, PYTHON.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
usage="Usage: GPU_ID=0 bash scripts/run_track_b.sh control|candidate|ablation|candidate_bigram|ablation_unigram [--resume CHECKPOINT]"
arm="${1:-}"
case "$arm" in
  control)          mode=off;     vr=0; short=0 ;;  # reference model, reference 3B plan
  candidate)        mode=off;     vr=1; short=1 ;;  # value_residual (+17 scalars), short plan
  ablation)         mode=off;     vr=0; short=1 ;;  # no feature, same short plan
  candidate_bigram) mode=bigram;  vr=0; short=1 ;;  # optional bigram arm, short plan
  ablation_unigram) mode=unigram; vr=0; short=1 ;;  # optional unigram arm, short plan
  *) echo "$usage" >&2; exit 2 ;;
esac
shift
export SEED="${SEED:-1337}"
export NGRAM_MODE="$mode" NGRAM_BUCKETS=131072 NGRAM_DIM=64
export VALUE_RESIDUAL="$vr"
export OUT_DIR="${OUT_DIR:-runs/track_b/${arm}_seed${SEED}}"
export DATA_DIR="${DATA_DIR:-data/ultrafineweb_3b}"
# The data schedule (which batches are read, and when the mixture changes) is the
# reference one for every arm.
export STAGE1_TOKENS=2100000000 DECAY_TOKENS=900000000
export MIX_START_TOKENS=1500000000 WARMUP_TOKENS=10000000
# Same target and save policy for every arm (docs/PROTOCOL.md).
export TARGET_LOSS=3.0081611946225166
unset TRAIN_TOKENS LR_DECAY_START_TOKENS
if (( short )); then
  # Pre-registered short plan: 16,500 updates = 2,703,360,000 tokens, with the
  # reference 70/30 split: cooldown from update 11,550 = 1,892,352,000 tokens.
  export TRAIN_TOKENS=2703360000 LR_DECAY_START_TOKENS=1892352000
fi
echo "arm=$arm ngram=$NGRAM_MODE value_residual=$VALUE_RESIDUAL train_tokens=${TRAIN_TOKENS:-reference} seed=$SEED data=$DATA_DIR out=$OUT_DIR"
exec bash scripts/train.sh "$@"
