#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

DATASET="mosei"
SEEDS=("1111" "1112" "1113")
DEVICE=""
MISSING_SEED=""
METRICS=()
METRICS_SET=0

usage() {
  cat <<'EOF'
Usage:
  bash evaluate_all_metrics.sh [options]

Options:
  --dataset DATASET          Dataset name: mosi, mosei, or sims. Default: mosei
  --seeds SEED [SEED ...]    Checkpoint seeds. Default: 1111 1112 1113
  --device DEVICE            CUDA_VISIBLE_DEVICES value, e.g. 0
  --missing_seed SEED        Fixed missing-mask seed. Default: config base.seed
  --metrics M [M ...]        Override metrics to evaluate
  -h, --help                 Show this help

Examples:
  bash evaluate_all_metrics.sh --dataset mosei --device 0
  bash evaluate_all_metrics.sh --dataset mosei --seeds 1111 1112 1113 --metrics MAE Corr

Notes:
  MOSI/MOSEI binary metrics also print their paired F1 values:
    Has0_acc_2 -> Has0_F1_score
    Non0_acc_2 -> Non0_F1_score
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset)
      DATASET="$2"
      shift 2
      ;;
    --seeds)
      SEEDS=()
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do
        SEEDS+=("$1")
        shift
      done
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --missing_seed)
      MISSING_SEED="$2"
      shift 2
      ;;
    --metrics)
      METRICS=()
      METRICS_SET=1
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do
        METRICS+=("$1")
        shift
      done
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ ${#SEEDS[@]} -eq 0 ]]; then
  echo "At least one seed is required." >&2
  exit 1
fi

case "${DATASET,,}" in
  mosi|mosei)
    DEFAULT_METRICS=("Has0_acc_2" "Non0_acc_2" "Mult_acc_5" "Mult_acc_7" "MAE" "Corr")
    ;;
  sims)
    DEFAULT_METRICS=("Mult_acc_2" "Mult_acc_3" "Mult_acc_5" "MAE" "Corr")
    ;;
  *)
    echo "Unsupported dataset: ${DATASET}" >&2
    echo "Supported datasets: mosi, mosei, sims" >&2
    exit 2
    ;;
esac

if [[ "$METRICS_SET" -eq 0 ]]; then
  METRICS=("${DEFAULT_METRICS[@]}")
elif [[ ${#METRICS[@]} -eq 0 ]]; then
  echo "At least one metric is required." >&2
  exit 1
fi

CONFIG_FILE="${SCRIPT_DIR}/configs/eval_${DATASET,,}.yaml"
if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "Config file not found: ${CONFIG_FILE}" >&2
  exit 1
fi

COMMON_ARGS=(
  --config_file "$CONFIG_FILE"
  --seeds "${SEEDS[@]}"
)

if [[ -n "$MISSING_SEED" ]]; then
  COMMON_ARGS+=(--missing_seed "$MISSING_SEED")
fi

echo "[All Metrics] dataset: ${DATASET,,}"
echo "[All Metrics] config: $CONFIG_FILE"
echo "[All Metrics] seeds: ${SEEDS[*]}"
echo "[All Metrics] metrics: ${METRICS[*]}"
if [[ -n "$MISSING_SEED" ]]; then
  echo "[All Metrics] missing_seed: $MISSING_SEED"
fi

for metric in "${METRICS[@]}"; do
  echo
  echo "[All Metrics] Evaluating key_eval=${metric}"
  if [[ -n "$DEVICE" ]]; then
    CUDA_VISIBLE_DEVICES="$DEVICE" "${PYTHON_BIN}" "${SCRIPT_DIR}/robust_evaluation.py" \
      "${COMMON_ARGS[@]}" \
      --key_eval "$metric"
  else
    "${PYTHON_BIN}" "${SCRIPT_DIR}/robust_evaluation.py" \
      "${COMMON_ARGS[@]}" \
      --key_eval "$metric"
  fi
done

echo
echo "[All Metrics] Finished."
