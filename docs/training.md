# Training guide

[PreVisit](../README.md) · [Evaluation guide](evaluation.md)

Run commands from the `previsit` repository root. Start with [environment setup](#environment-setup), choose a [recipe](#recipes) and follow the [single-node](#single-node) or [multi-node](#multiple-nodes) instructions.

## Environment setup

Follow the [official slime environment setup](https://github.com/THUDM/slime/blob/main/docs/en/get_started/quick_start.md) on each training node. Use the upstream instructions for the GPU runtime, Megatron-LM, SGLang and their matching patches. Verify GPU visibility there before continuing.

### Connect PreVisit to slime

Run the following steps **inside the slime environment**, from the root of a checkout named `previsit`. If you use a container, mount PreVisit, the data and the checkpoints where the training processes can read them. Use the same paths on all nodes.

The [launcher](../train/qwen3.8-27b/simu_grpo/grpo.sh) submits the upstream `$SLIME_PATH/train.py` through Ray Jobs. The two directories named `slime` serve different purposes in the default layout.

```text
workspace/
├── slime/                 # Upstream checkout with train.py and the slime package
├── Megatron-LM/           # Checkout used by the slime environment
└── previsit/              # This repository
    ├── slime/             # Interview and training hooks imported as previsit.slime
    └── train/             # Launch scripts for all three GRPO recipes
```

Point `SLIME_PATH` and `MEGATRON_PATH` to the checkout roots inside your environment. The commands below use the default layout. Keep the Python and Ray installations from slime, and install the additional PreVisit dependencies on each node. The launch scripts also use Bash 4.3+ and `curl`.

```bash
export SLIME_PATH="${SLIME_PATH:-$(dirname "$PWD")/slime}"
export MEGATRON_PATH="${MEGATRON_PATH:-$(dirname "$PWD")/Megatron-LM}"
python3 -m pip install -r simulator/requirements.txt requests numpy jsonschema \
  openai python-dotenv huggingface_hub
```

The launcher sets the Python path for Ray workers. For a manual check, run the imports from the parent directory so that the local `previsit/slime/` directory cannot shadow upstream `slime`.

```bash
(
  cd .. || exit 1
  export PYTHONPATH="$SLIME_PATH:$MEGATRON_PATH:$PWD${PYTHONPATH:+:$PYTHONPATH}"
  python3 - <<'PY'
import slime
import previsit.slime
print("Training framework", slime.__file__)
print("PreVisit hooks", previsit.slime.__file__)
PY
)
```

The first path should end in `slime/slime/__init__.py` for the layout above. The second should end in `previsit/slime/__init__.py`. Keep the two checkouts separate.

### How the recipes use slime

The launcher registers these hooks with upstream `train.py`. The first three apply to all recipes.

| slime argument | PreVisit implementation |
| --- | --- |
| `--data-source-path` | [Load cases and filter prompts](../slime/data_source/sources.py) |
| `--custom-generate-function-path` | [Alternate doctor turns with simulated patient replies](../slime/generate.py) |
| `--custom-rm-path` | [Score the interview and attach turn scores when needed](../slime/reward/interaction/rubrics/consultation/grpo_conclusion_only.py) |
| `--custom-advantage-function-path` | [Assign token advantages](../slime/grpo.py) for turn-weighted GRPO and Uniform-Matched |

Standard GRPO uses slime's native advantage calculation. The two variants need a slime revision that passes per-turn metadata and aligned loss masks to the advantage hook. Run the [hook tests](#test-the-training-hooks) when changing the upstream revision.

### Prepare the model, cases and services

Supply the **base** Qwen3.8-27B weights and your own training split in the [case format](../README.md#dataset-format). Reserve the evaluation cases for testing.

```bash
export HF_CKPT_FOLDER="$PWD/../models/Qwen3.8-27B"
export DATA_PATH="$PWD/../data/train.jsonl"
export TOOL_PROXY_CONFIG="$PWD/configs/proxy/simulator.local.json"
cp -n configs/proxy/simulator.json "$TOOL_PROXY_CONFIG"
```

During training, slime uses SGLang to generate the doctor's replies. Start a separate [model endpoint for the patient and judge](evaluation.md#serve-the-models) and set `reward_llm.base_url` and `reward_llm.model` in the local JSON. For authenticated services, set `reward_llm.auth` to `env` and export `JUDGE_API_KEY` in the simulator shell and on every host before starting Ray.

The default training run evaluates on the public [PreVisit-Core test split](evaluation.md#previsit-core). Download it once before submitting the job. No Hugging Face login is required.

```bash
python3 evaluation/download_previsit_core.py
```

### Model settings and parallelism

- Include the tokenizer, `config.json` and `chat_template.jinja` in the base snapshot. The Qwen3.8-27B recipe takes its architecture arguments from `$SLIME_PATH/scripts/models/qwen3.5-27B.sh` and its weights from `$HF_CKPT_FOLDER`. Override `MODEL_ARGS_PATH` and `CHAT_TEMPLATE_PATH` for other layouts.
- GPU count is detected locally. Override `GPUS_PER_NODE` when submitting from a CPU host. Tensor parallelism defaults to the largest compatible `TP` in 4, 2, 1. Pipeline parallelism defaults to `PP=1`. Adjust `ROLLOUT_GPUS_PER_ENGINE` and `MAX_TOKENS_PER_GPU` for available memory.

## Recipes

Choose one submission command. The examples below use turn-weighted GRPO. Each recipe samples 32 cases × 8 interviews per update, runs for 120 steps, and saves and evaluates every 40 steps. The public checkpoints are from step 120.

| Method | Launch from the checkout root |
| --- | --- |
| Standard GRPO | `bash train/qwen3.8-27b/simu_grpo/grpo.sh` |
| Turn-weighted GRPO | `bash train/qwen3.8-27b/simu_grpo/turn_weighted.sh` |
| Uniform-Matched | `bash train/qwen3.8-27b/simu_grpo/uniform_matched.sh` |

Outputs default to `../ckpt/qwen3.8-27b/simu_grpo/<recipe>/`. Set `SAVE_CKPT_FOLDER` to keep repeated runs separate.

Both [advantage hooks](../slime/grpo.py) use the same turn scores. When a judge failure makes a turn score unreliable, the turn-weighted update keeps its original advantage. Uniform-Matched computes the absolute sum after this fallback and divides by the number of trainable doctor tokens in the complete interview.

### Two datasets and coverage ablations

The three main recipes evaluate one interview per PreVisit-Core case. To include MIMIC-IV, first prepare the [controlled-access data](evaluation.md#mimic-iv-ext-previsit) and then set the following before submission. Override `EVAL_DATA_PATH` and `MIMIC_DATA_PATH` for other file locations.

```bash
export EVAL_CONFIG="$PWD/train/qwen3.8-27b/simu_grpo/eval_datasets.yaml"
```

The [GRPO](../train/qwen3.8-27b/simu_grpo/grpo_no_k.sh) and [turn-weighted](../train/qwen3.8-27b/simu_grpo/turn_weighted_no_k.sh) ablations omit K during training and restore it for evaluation. Both default to the two-dataset configuration.

## Single node

Start Ray once and submit a recipe. The launcher manages the local simulator and proxy unless `PREVISIT_TOOL_PROXY_URL` points to a running proxy.

```bash
bash train/start_cluster.sh
ray status
bash train/qwen3.8-27b/simu_grpo/turn_weighted.sh
```

## Multiple nodes

Start one Ray head, join each worker, then run one shared proxy and submit **once on the head**. Use a trusted private network, identical file paths and GPU counts on every node, and a judge endpoint reachable by all workers.

Replace `<head-private-ip>` with the same reachable IPv4 address in each shell. Keep the Ray dashboard on loopback.

**1. Start the head in the training shell.**

```bash
export MASTER_ADDR='<head-private-ip>'
export NUM_NODES=2
NODE_RANK=0 bash train/start_cluster.sh
```

**2. Join the worker.** For more hosts, increase `NUM_NODES` everywhere and assign each worker a distinct rank from 1 to `NUM_NODES - 1`.

```bash
export MASTER_ADDR='<head-private-ip>'
export NUM_NODES=2
NODE_RANK=1 bash train/start_cluster.sh
```

**3. Start one shared proxy.** In a second terminal on the head, run the [service launcher](../train/start_simulator.sh) and leave it running. The simulator stays on loopback. Restrict proxy access to the training hosts.

```bash
export TOOL_PROXY_CONFIG="$PWD/configs/proxy/simulator.local.json"
export PREVISIT_PROXY_HOST='<head-private-ip>'
bash train/start_simulator.sh
```

**4. Submit once from the original head shell.** Wait for `Ready`. Check that Ray lists all GPUs and that every worker can reach the printed proxy URL.

```bash
export PREVISIT_TOOL_PROXY_URL="http://$MASTER_ADDR:8765"
export RAY_JOBS_ADDR="http://127.0.0.1:8265"
ray status
curl -fsS "$PREVISIT_TOOL_PROXY_URL/health"
bash train/qwen3.8-27b/simu_grpo/turn_weighted.sh
```

After training, press Ctrl+C in the proxy terminal. To shut down a dedicated cluster after all jobs finish, run `ray stop` on workers first and then the head.

[Cluster startup](../train/start_cluster.sh) uses `RAY_PORT=6379` and `RAY_DASHBOARD_PORT=8265`. For an existing cluster, set `RAY_JOBS_ADDR`, `NUM_NODES`, `GPUS_PER_NODE` and `PREVISIT_TOOL_PROXY_URL` in the submitting shell.

## Test the training hooks

Install the [test dependencies](evaluation.md#offline-tests) in the slime environment. From the PreVisit root, use the same checkout paths as the launcher. Check the skip report because tests that depend on `slime.data.batch_builder` can be skipped when the upstream module is missing.

```bash
(
  cd .. || exit 1
  export PYTHONPATH="$SLIME_PATH:$MEGATRON_PATH:$PWD${PYTHONPATH:+:$PYTHONPATH}"
  python3 -m pytest -q -rs previsit/slime/tests
)
```
