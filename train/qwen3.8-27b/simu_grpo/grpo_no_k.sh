#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "$0")/../../.." && pwd)"
BASE_DIR="$(dirname -- "$PROJECT_DIR")"
export GRPO_REWARD_CONFIG="${PROJECT_DIR}/configs/reward/grpo_no_k.yaml"
export EVAL_CONFIG="${EVAL_CONFIG:-${PROJECT_DIR}/train/qwen3.8-27b/simu_grpo/eval_datasets.yaml}"
NO_K_RECIPE=grpo_no_k
if [[ "${1:-}" == "--turn-weighted" ]]; then
    NO_K_RECIPE=turn_weighted_no_k
fi
export SAVE_CKPT_FOLDER="${SAVE_CKPT_FOLDER:-${BASE_DIR}/ckpt/qwen3.8-27b/simu_grpo/${NO_K_RECIPE}}"

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/grpo.sh" "$@"
