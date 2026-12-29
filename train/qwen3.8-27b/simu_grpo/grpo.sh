#!/usr/bin/env bash
set -euo pipefail

# Qwen3.8-27B. The training recipe is shared by all advantage variants.
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
BASE_DIR="$(dirname -- "${PROJECT_DIR}")"

# Accept paths relative to the caller, including when starting a child in another directory.
for name in SLIME_PATH MEGATRON_PATH MODEL_ARGS_PATH HF_CKPT_FOLDER CHAT_TEMPLATE_PATH \
    SIMULATOR_PATH SIMULATOR_CONFIG TOOL_PROXY_CONFIG GRPO_REWARD_CONFIG \
    DATA_PATH EVAL_DATA_PATH MIMIC_DATA_PATH EVAL_CONFIG SAVE_CKPT_FOLDER TENSORBOARD_DIR; do
    if [[ -n "${!name:-}" && "${!name}" != /* ]]; then
        printf -v "$name" '%s/%s' "$PWD" "${!name}"
    fi
done

SIMULATOR_PATH="${SIMULATOR_PATH:-$PROJECT_DIR/simulator}"
SIMULATOR_CONFIG="${SIMULATOR_CONFIG:-$SIMULATOR_PATH/patient_simulator/simulator.yaml}"
SLIME_PATH="${SLIME_PATH:-$BASE_DIR/slime}"
MEGATRON_PATH="${MEGATRON_PATH:-$BASE_DIR/Megatron-LM}"
MODEL_ARGS_PATH="${MODEL_ARGS_PATH:-$SLIME_PATH/scripts/models/qwen3.5-27B.sh}"

DATA_PATH="${DATA_PATH:-$BASE_DIR/data/train.jsonl}"
EVAL_DATA_PATH="${EVAL_DATA_PATH:-$PROJECT_DIR/evaluation/datasets/previsit-core.jsonl}"
MIMIC_DATA_PATH="${MIMIC_DATA_PATH:-$PROJECT_DIR/evaluation/datasets/mimic-iv.jsonl}"
EVAL_CONFIG="${EVAL_CONFIG:-}"
MULTIMODAL_KEYS="${MULTIMODAL_KEYS:-}"
HF_CKPT_FOLDER="${HF_CKPT_FOLDER:-$BASE_DIR/models/Qwen3.8-27B}"
CHAT_TEMPLATE_PATH="${CHAT_TEMPLATE_PATH:-${HF_CKPT_FOLDER}/chat_template.jinja}"
RECIPE=grpo
TURN_WEIGHTING_ARGS=()
if [[ "${1:-}" == "--turn-weighted" ]]; then
    RECIPE=turn_weighted
    TURN_WEIGHTING_ARGS=(--custom-advantage-function-path previsit.slime.grpo.compute_turn_weighted_advantages)
elif [[ "${1:-}" == "--turn-uniform-matched" ]]; then
    RECIPE=uniform_matched
    TURN_WEIGHTING_ARGS=(--custom-advantage-function-path previsit.slime.grpo.compute_turn_uniform_matched_advantages)
fi
SAVE_CKPT_FOLDER="${SAVE_CKPT_FOLDER:-${BASE_DIR}/ckpt/qwen3.8-27b/simu_grpo/${RECIPE}}"
LEARNING_RATE=7e-7  # Actor learning rate.
TENSORBOARD_DIR="${TENSORBOARD_DIR:-${SAVE_CKPT_FOLDER}/tfevent}"
TOOL_PROXY_CONFIG="${TOOL_PROXY_CONFIG:-$PROJECT_DIR/configs/proxy/simulator.json}"
GRPO_REWARD_CONFIG="${GRPO_REWARD_CONFIG:-${PROJECT_DIR}/configs/reward/grpo.yaml}"
GRPO_RUNTIME_CONFIG="${SAVE_CKPT_FOLDER}/grpo_reward_config.yaml"

ROLLOUT_STEPS=120
SAVE_INTERVAL=40
EVAL_INTERVAL="${EVAL_INTERVAL:-40}"

PREVISIT_TOOL_PROXY_TIMEOUT_S="${PREVISIT_TOOL_PROXY_TIMEOUT_S:-1200}"
PREVISIT_SLIME_MAX_ASSISTANT_TURNS=20
PREVISIT_SLIME_MAX_PROMPT_TOKENS=16384
PREVISIT_SLIME_MAX_RESPONSE_TOKENS=8192
PREVISIT_SLIME_MAX_OBSERVATION_TOKENS=4096
PREVISIT_SLIME_MAX_CONTEXT_TOKENS=24576

# The worker environment owns CUDA, networking and filesystem tuning.
ACTOR_NODE_NUM="${ACTOR_NODE_NUM:-${NUM_NODES:-1}}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(python3 -c 'import torch; print(torch.cuda.device_count())')}"
PP="${PP:-1}"
for name in ACTOR_NODE_NUM GPUS_PER_NODE PP; do
    [[ ${!name} =~ ^[1-9][0-9]*$ ]] || { echo "Set $name to a positive integer." >&2; exit 1; }
done
# The Qwen model has four KV groups. Choose a compatible tensor split.
world_size=$((ACTOR_NODE_NUM * GPUS_PER_NODE))
if [[ -z "${TP:-}" ]]; then
    for TP in 4 2 1; do
        if (( GPUS_PER_NODE % TP == 0 && world_size % (TP * PP) == 0 )); then break; fi
    done
fi
ROLLOUT_GPUS_PER_ENGINE="${ROLLOUT_GPUS_PER_ENGINE:-$TP}"
if [[ ! $TP =~ ^(1|2|4)$ || ! $ROLLOUT_GPUS_PER_ENGINE =~ ^[1-9][0-9]*$ ]] ||
   (( world_size % (TP * PP) || GPUS_PER_NODE % ROLLOUT_GPUS_PER_ENGINE )); then
    echo "Invalid GPU layout. Check TP (1, 2 or 4), PP and ROLLOUT_GPUS_PER_ENGINE." >&2
    exit 1
fi

RAY_ARGS=()
if [[ -z "${RAY_JOBS_ADDR:-}" && -n "${RAY_DASHBOARD_PORT:-}" ]]; then
    RAY_JOBS_ADDR="http://127.0.0.1:$RAY_DASHBOARD_PORT"
fi
if [[ -n "${RAY_JOBS_ADDR:-}" ]]; then
    [[ $RAY_JOBS_ADDR == *://* ]] || RAY_JOBS_ADDR="http://$RAY_JOBS_ADDR"
    RAY_ARGS+=(--address="$RAY_JOBS_ADDR")
fi
if (( ACTOR_NODE_NUM > 1 )) && [[ -z "${PREVISIT_TOOL_PROXY_URL:-}" ]]; then
    echo "Set PREVISIT_TOOL_PROXY_URL to a proxy reachable by all workers." >&2
    exit 1
fi

REQUIRED_PATHS=(
    "${PROJECT_DIR}"
    "${SLIME_PATH}/train.py"
    "${SLIME_PATH}/slime/__init__.py"
    "${MEGATRON_PATH}/megatron/training"
    "${MODEL_ARGS_PATH}"
    "${GRPO_REWARD_CONFIG}"
    "${DATA_PATH}"
    "${HF_CKPT_FOLDER}/config.json"
    "${CHAT_TEMPLATE_PATH}"
    "${TOOL_PROXY_CONFIG}"
)
if [[ -z "${PREVISIT_TOOL_PROXY_URL:-}" ]]; then
    REQUIRED_PATHS+=("$SIMULATOR_PATH/patient_simulator/api.py" "$SIMULATOR_CONFIG")
fi
if [[ -n "${EVAL_CONFIG}" ]]; then
    REQUIRED_PATHS+=("$EVAL_CONFIG")
    if [[ "$EVAL_CONFIG" == "$PROJECT_DIR/train/qwen3.8-27b/simu_grpo/eval_datasets.yaml" ]]; then
        REQUIRED_PATHS+=("$EVAL_DATA_PATH" "$MIMIC_DATA_PATH")
    fi
else
    REQUIRED_PATHS+=("${EVAL_DATA_PATH}")
fi
for required_path in "${REQUIRED_PATHS[@]}"; do
    if [[ ! -e "${required_path}" ]]; then
        echo "Required path does not exist: ${required_path}" >&2
        exit 1
    fi
done

mkdir -p "${SAVE_CKPT_FOLDER}" "${TENSORBOARD_DIR}"
# Snapshot GRPO settings and opt into trajectory export without PPO hooks.
python3 - "${GRPO_REWARD_CONFIG}" "${GRPO_RUNTIME_CONFIG}" "${SAVE_CKPT_FOLDER}" <<'PY'
import sys
from pathlib import Path
import yaml
source, target, save = map(Path, sys.argv[1:])
config = yaml.safe_load(source.read_text()) or {}
config["save_debug_trajectory_data"] = config.get("save_debug_trajectory_data") or str(save / "trajectory/{rollout_id}.jsonl")
target.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
PY
# Resolve the judge settings without copying API keys to the job.
PREVISIT_REWARD_LLM_CONFIG_JSON="$(
    python3 "$PROJECT_DIR/reward/llm_config.py" --proxy-config "$TOOL_PROXY_CONFIG" \
        --save-dir "$SAVE_CKPT_FOLDER/reward_llm_configs"
)"

if [[ -z "${PREVISIT_TOOL_PROXY_URL:-}" ]]; then
    source "$PROJECT_DIR/train/start_simulator.sh"
    start_previsit_services local
fi

source "${MODEL_ARGS_PATH}"

# Slime has no --chat-template-path; pass the unchanged template via native kwargs.
CHAT_TEMPLATE_KWARGS="$(python3 -c \
    'import json, pathlib, sys; print(json.dumps({"chat_template": pathlib.Path(sys.argv[1]).read_text(), "enable_thinking": False}))' \
    "${CHAT_TEMPLATE_PATH}")"

CKPT_ARGS=(
    --hf-checkpoint "${HF_CKPT_FOLDER}"
    --ref-load "${HF_CKPT_FOLDER}"
    --save "${SAVE_CKPT_FOLDER}"
    --save-interval "${SAVE_INTERVAL}"
    --no-save-optim
    --no-save-rng
    --no-load-optim
    --no-load-rng
)

ROLLOUT_ARGS=(
    --prompt-data "${DATA_PATH}"
    --input-key prompt
    --metadata-key extra_info
    --label-key reward_reference
    --apply-chat-template-kwargs "${CHAT_TEMPLATE_KWARGS}"
    --data-source-path previsit.slime.data_source.ToolcallRolloutDataSource
    --custom-generate-function-path previsit.slime.generate.generate_with_patient
    --custom-rollout-log-function-path previsit.slime.metrics.log_interaction_rollout_metrics
    --rollout-shuffle
    --over-sampling-batch-size 32
    --dynamic-sampling-filter-path previsit.slime.ppo.slime_adapter.check_no_aborted
    --num-rollout "${ROLLOUT_STEPS}"
    --rollout-max-prompt-len "${PREVISIT_SLIME_MAX_PROMPT_TOKENS}"
    --rollout-max-response-len "${PREVISIT_SLIME_MAX_RESPONSE_TOKENS}"
    --rollout-max-context-len "${PREVISIT_SLIME_MAX_CONTEXT_TOKENS}"
    --rollout-temperature 1.0
    --rollout-top-p 0.95
    --rollout-top-k 15
    --rollout-stop-token-ids 248046 248044
    --balance-data
    --global-batch-size 256
    --rollout-batch-size 32
    --n-samples-per-prompt 8
    --num-steps-per-rollout 1
)
if [[ -n "${MULTIMODAL_KEYS}" ]]; then
    ROLLOUT_ARGS+=(--multimodal-keys "${MULTIMODAL_KEYS}")
fi

EVAL_ARGS=(
    --eval-interval "${EVAL_INTERVAL}"
    --n-samples-per-eval-prompt 1
    --custom-eval-rollout-log-function-path previsit.slime.metrics.log_eval_rollout_metrics
)
if [[ -n "${EVAL_CONFIG}" ]]; then
    EVAL_ARGS+=(--eval-config "${EVAL_CONFIG}")
else
    EVAL_ARGS+=(--eval-prompt-data previsit_core "${EVAL_DATA_PATH}")
fi

CUSTOM_REWARD_ARGS=(
    --reward-key score
    --custom-rm-path previsit.slime.reward.interaction.rubrics.consultation.grpo_conclusion_only.interaction_reward
    --custom-config-path "${GRPO_RUNTIME_CONFIG}"
)

PERF_ARGS=(
    --tensor-model-parallel-size "$TP"
    --pipeline-model-parallel-size "$PP"
    --qwen-gdn-implementation replicated
    --attention-backend flash
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --micro-batch-size 1
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-8192}"
    --use-dynamic-batch-size
)

if (( TP > 1 )); then PERF_ARGS+=(--sequence-parallel); fi
if (( PP > 1 )) && [[ -n "${LAST_STAGE_LAYERS:-}" ]]; then
    PERF_ARGS+=(--decoder-last-pipeline-num-layers "$LAST_STAGE_LAYERS")
fi

GRPO_ARGS=(
    --advantage-estimator grpo
    "${TURN_WEIGHTING_ARGS[@]}"
    --kl-coef 0.0
    --use-kl-loss
    --kl-loss-coef 0.003
    --kl-loss-type low_var_kl
    --entropy-coef 0.0001
    --eps-clip 0.2
    --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LEARNING_RATE}"
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --offload-train
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1.0
    --use-precision-aware-optimizer
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine "$ROLLOUT_GPUS_PER_ENGINE"
    --sglang-mamba-radix-cache-strategy extra_buffer
    --sglang-disable-radix-cache
    --sglang-kv-cache-dtype bfloat16
)

MISC_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --actor-num-nodes "${ACTOR_NODE_NUM}"
    --actor-num-gpus-per-node "${GPUS_PER_NODE}"
    --num-gpus-per-node "${GPUS_PER_NODE}"
    --colocate
    --model-name qwen3_5
    --seed 42
    --rollout-seed 42
)

TENSORBOARD_ARGS=(
    --use-tensorboard
)

# Forward an explicit set of training settings. Ray workers retain their own environment.
PREVISIT_CORE_DATA="$EVAL_DATA_PATH"
PREVISIT_MIMIC_DATA="$MIMIC_DATA_PATH"
RUNTIME_KEYS=(
    TENSORBOARD_DIR PREVISIT_REWARD_LLM_CONFIG_JSON PREVISIT_TOOL_PROXY_URL
    PREVISIT_TOOL_PROXY_TIMEOUT_S PREVISIT_CORE_DATA PREVISIT_MIMIC_DATA
    PREVISIT_SLIME_MAX_ASSISTANT_TURNS PREVISIT_SLIME_MAX_PROMPT_TOKENS
    PREVISIT_SLIME_MAX_RESPONSE_TOKENS PREVISIT_SLIME_MAX_OBSERVATION_TOKENS
    PREVISIT_SLIME_MAX_CONTEXT_TOKENS
)
export "${RUNTIME_KEYS[@]}"
RUNTIME_ENV="$(python3 - "$SLIME_PATH:$MEGATRON_PATH:$BASE_DIR" "$TP" "${RUNTIME_KEYS[@]}" <<'PY'
import json, os, sys
from urllib.parse import urlsplit

env = {key: os.environ[key] for key in sys.argv[3:]}
proxy = urlsplit(env["PREVISIT_TOOL_PROXY_URL"])
if (proxy.scheme not in {"http", "https"} or not proxy.hostname
        or proxy.username is not None or proxy.query or proxy.fragment):
    sys.exit("Provide a plain HTTP(S) proxy URL without credentials, query or fragment.")
env["PYTHONPATH"] = sys.argv[1]
if int(sys.argv[2]) > 1:
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"  # Megatron sequence parallelism
print(json.dumps({"env_vars": env}))
PY
)"
ray job submit "${RAY_ARGS[@]}" --runtime-env-json="$RUNTIME_ENV" \
    -- python3 "${SLIME_PATH}/train.py" \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${ROLLOUT_ARGS[@]}" \
    "${EVAL_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${GRPO_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${SGLANG_ARGS[@]}" \
    "${MISC_ARGS[@]}" \
    "${CUSTOM_REWARD_ARGS[@]}" \
    "${TENSORBOARD_ARGS[@]}"
