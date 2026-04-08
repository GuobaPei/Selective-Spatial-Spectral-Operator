#!/usr/bin/env bash
#
# One-click launcher for S³O training/evaluation.
# Usage:
#   bash scripts/run_all_s3o.sh [DATASET_CONFIG] [LOG_ROOT]
#
# DATASET_CONFIG defaults to configs/datasets.yaml
# LOG_ROOT defaults to ./experiments
set -euo pipefail

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( dirname "$SCRIPT_DIR" )"

DATASET_CONFIG="${1:-$PROJECT_ROOT/configs/datasets.yaml}"
LOG_ROOT="${2:-$PROJECT_ROOT/experiments}"

cd "$PROJECT_ROOT"

echo "=============================================="
echo "   S³O One-Click Launcher"
echo "----------------------------------------------"
echo "Dataset config : $DATASET_CONFIG"
echo "Log root       : $LOG_ROOT"
echo "Python         : $(command -v python)"
echo "=============================================="

run_step () {
    local title="$1"
    shift
    echo ""
    echo ">>> $title"
    echo "Command: $*"
    "$@"
}

run_step "Training CAVE (×4)" \
    python train/train_cave.py \
        --dataset_config "$DATASET_CONFIG" \
        --log_root "$LOG_ROOT" \
        --sf 4 \
        --epochs 1000

run_step "Training Harvard (×4)" \
    python train/train_harvard.py \
        --dataset_config "$DATASET_CONFIG" \
        --log_root "$LOG_ROOT" \
        --sf 4 \
        --epochs 1000

run_step "Training Chikusei (×8)" \
    python train/train_chikusei.py \
        --dataset_config "$DATASET_CONFIG" \
        --log_root "$LOG_ROOT" \
        --sf 8 \
        --epochs 1000

echo ""
echo "=============================================="
echo " Launch complete. Check $LOG_ROOT for results."
echo "=============================================="

