#!/usr/bin/env bash
# Train Mask2Former + 5 backbones sequentially on CV3.
# Logs go to a single combined file plus per-run elapsed time.
set -u
set -o pipefail  # without this, tee swallows train.py exit code

cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

LOG_DIR="logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/mask2former_5backbones_cv3.log"
: > "$LOG_FILE"

# (display name | yaml path)
RUNS=(
  "Mask2Former + ResNet-50|configs/blueberry_mask2former_resnet_50_bcedice_cv3.yaml"
  "Mask2Former + UniFormer-S|configs/blueberry_mask2former_uniformer_s_bcedice_cv3.yaml"
  "Mask2Former + PVTv2-B2|configs/blueberry_mask2former_pvtv2_b2_bcedice_cv3.yaml"
  "Mask2Former + MiT-B2|configs/blueberry_mask2former_mit_b2_bcedice_cv3.yaml"
  "Mask2Former + SwinTransformer-T|configs/blueberry_mask2former_swin_t_bcedice_cv3.yaml"
)

OVERALL_START=$(date +%s)

for entry in "${RUNS[@]}"; do
  NAME="${entry%%|*}"
  CFG="${entry##*|}"

  {
    echo
    echo "========== $NAME START =========="
    echo "config : $CFG"
    echo "started: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=================================="
  } | tee -a "$LOG_FILE"

  START=$(date +%s)
  if python tools/train.py --cfg "$CFG" 2>&1 | tee -a "$LOG_FILE"; then
    STATUS="OK"
  else
    STATUS="FAILED (exit ${PIPESTATUS[0]})"
  fi
  END=$(date +%s)
  ELAPSED=$((END - START))

  {
    echo
    echo "---------- $NAME DONE ($STATUS, $(printf '%02d:%02d:%02d' $((ELAPSED/3600)) $(( (ELAPSED%3600)/60 )) $((ELAPSED%60)))) ----------"
  } | tee -a "$LOG_FILE"
done

OVERALL_END=$(date +%s)
TOTAL=$((OVERALL_END - OVERALL_START))
{
  echo
  echo "========== ALL DONE (total $(printf '%02d:%02d:%02d' $((TOTAL/3600)) $(( (TOTAL%3600)/60 )) $((TOTAL%60)))) =========="
} | tee -a "$LOG_FILE"
