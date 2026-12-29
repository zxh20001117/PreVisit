# Evaluation guide

[PreVisit](../README.md) · [Training guide](training.md)

Run commands from the `previsit` repository root after [installing the dependencies](../README.md#installation). For a local check with no model or dataset access, skip to [offline tests](#offline-tests).

The [evaluator](../evaluation/launch.py) runs one interview per case, with up to 20 doctor turns including the conclusion. The doctor asks questions in plain text and starts the final assessment with `$conclusion$`. The runner adds a reminder on the last turn.

## Prepare the data

### PreVisit-Core

The [public test split](https://huggingface.co/datasets/XXXuanHughes/PreVisit-Core) contains 256 cases in JSONL and Parquet. Both the evaluator and the training recipes use JSONL. Run the [download script](../evaluation/download_previsit_core.py) without a Hugging Face account or token.

```bash
python3 evaluation/download_previsit_core.py
```

The script downloads `data/previsit-core.jsonl` from the [pinned revision](https://huggingface.co/datasets/XXXuanHughes/PreVisit-Core/tree/d8ad1bd21f61f8074a497d1a9b507c20fd005c5f), verifies its SHA-256 checksum and installs it at `evaluation/datasets/previsit-core.jsonl`. Rerunning the command reuses a verified local copy and leaves a conflicting file untouched.

### MIMIC-IV-Ext-PreVisit

We are preparing this evaluation set for controlled release through [PhysioNet](https://physionet.org/). The [public Hugging Face repository](https://huggingface.co/datasets/XXXuanHughes/MIMIC-IV-Ext-PreVisit) contains only an access notice. Once publication is confirmed, the notice will link to the official download page and explain how to obtain access.

After release, authorized users can validate the package with `python3 -B scripts/validate_dataset.py` from its root. Place `data/mimic-iv.jsonl` at `evaluation/datasets/mimic-iv.jsonl`. Keep records and generated transcripts in a restricted environment and use only approved services.

## Serve the models

The launcher starts the patient simulator, request proxy and local Ray runtime. Supply two OpenAI-compatible model endpoints. If you already have a doctor endpoint, skip the weight download.

<details>
<summary>Download a model for local serving (about 56 GB per checkpoint)</summary>

With `huggingface_hub` installed, choose one of the following commands.

```bash
hf download XXXuanHughes/PreVisit-Core-Qwen3.8-27B-GRPO --local-dir ../models/PreVisit-GRPO
hf download XXXuanHughes/PreVisit-Core-Qwen3.8-27B-Weighted-GRPO --local-dir ../models/PreVisit-Weighted-GRPO
```

</details>

| Endpoint | Settings | Default URL |
| --- | --- | --- |
| Doctor | `chat.base_url`, `chat.model` | `http://127.0.0.1:8000/v1` |
| Patient and judge | `reward_llm.base_url`, `reward_llm.model` | `http://127.0.0.1:8001/v1` |

## Configure a single dataset

The [example YAML](../evaluation/configs/qwen3.8-27b.yaml) expects both datasets. Run this once to create a local configuration for PreVisit-Core alone.

```bash
cp -n configs/proxy/simulator.json configs/proxy/simulator.local.json
python3 - <<'PY'
from pathlib import Path
import yaml

path = Path("evaluation/configs/qwen3.8-27b.yaml")
config = yaml.safe_load(path.read_text())
config["services"]["proxy_config"] = "configs/proxy/simulator.local.json"
config["data"]["datasets"].pop("mimic-iv")
config["run"]["run_id"] = "first-run"
with path.with_name("core.local.yaml").open("x") as out:
    yaml.safe_dump(config, out, sort_keys=False)
PY
```

1. Set the doctor endpoint in `evaluation/configs/core.local.yaml`. Export `CHAT_API_KEY` or use `export CHAT_API_KEY=unused` for an unauthenticated local server. The Qwen example disables thinking through `chat.extra_body`.
2. Set the patient and judge endpoint in `configs/proxy/simulator.local.json`. It must accept both streaming and non-streaming requests. For authentication, set `reward_llm.auth` to `env` and export `JUDGE_API_KEY`.

For other doctor models, check that the server supports the Qwen-specific template options or adjust `chat.extra_body`. Set `run.run_id` to a distinct name for each experiment.

## Run two cases

```bash
python3 evaluation/launch.py evaluation/configs/core.local.yaml --limit 2
```

Check `../eval_outputs/first-run-previsit-core/summary.json`. Both `sample_count` and `scored_count` should be 2. Remove the limit to evaluate the remaining cases.

```bash
python3 evaluation/launch.py evaluation/configs/core.local.yaml
```

To run both datasets, restore `data.datasets.mimic-iv` from the example YAML. Paths resolve from the checkout root. The launcher runs the splits in YAML order.

## Resume and inspect a run

Rerun the same command to keep scored cases and retry failures. Use a new `run.run_id` whenever the weights, prompt, data or scoring protocol change, even if the served model name stays the same.

- `--rollout-only` saves interviews. You can release the doctor endpoint after generation.
- `--judge-only` scores unscored interviews from disk without calling the doctor or simulator.
- `--skip-fail` skips recorded failures during a normal resume.

Concurrent runs need distinct IDs and unused `services.simulator_port` and `services.proxy_port` values. Defaults are `17319` and `18765`.

Each split writes to `../eval_outputs/<run_id>-<dataset>/`.

| File | What to check |
| --- | --- |
| `summary.json` | Cases attempted and scored, stop reasons, mean reward and component metrics |
| `trajectory/0.jsonl` | Per-case dialogue, termination status, private state and reward |
| `reward_metrics/0.jsonl` | Turn scores, judge status and component breakdown |
| `run_manifest.json` | Input fingerprint used to validate a resumed run |
| `service_logs/` | Simulator and proxy startup logs for each attempt |

## Fixed reader

[Run the example](../README.md#fixed-reader) with scored trajectories from one dataset. Use `--judge-only` first if you previously ran `--rollout-only`. The [entry point](../evaluation/fixed_reader.py) uses the saved turn routes and patient replies. It does not run another interview or re-evaluate ASK or K.

| Input | Policy | Required for |
| --- | --- | --- |
| `--baseline` | G, standard GRPO | All runs |
| `--ours` | W, turn-weighted GRPO | All runs |
| `--uniform` | U, Uniform-Matched | W versus U and patient facts |

Run each dataset and reader in its own output directory. The default dataset is `PreVisit-Core`. Use `--dataset MIMIC-IV` for MIMIC-IV trajectories and keep all data on authorized storage and endpoints.

### Choose the reader and judge

The reader **writes** a new conclusion. The judge **scores** it. The DeepSeek preset uses temperature 0, a 1,024-token output limit and disabled thinking. By default the reader uses the judge's `reward_llm` settings from `--judge-config`, including `auth` and `key_name`. Export any required credentials in the shell. The reader endpoint must accept non-streaming requests. The judge uses the standard streaming reward client and starts a local CPU-only Ray instance.

For the second reader, keep the DeepSeek judge unchanged and configure a separate OpenAI-compatible endpoint. Set `READER_URL` and `READER_API_KEY` in your shell. The GPT-5.4 preset uses temperature 0, `max_completion_tokens=4096` and `reasoning_effort=none`. A separate reader URL never receives the judge's key unless you explicitly select that key variable.

```bash
python3 evaluation/fixed_reader.py \
  --baseline ../eval_outputs/grpo-previsit-core/trajectory/0.jsonl \
  --ours ../eval_outputs/weighted-previsit-core/trajectory/0.jsonl \
  --reader-preset gpt-5.4 --reader-model gpt-5.4 \
  --reader-url "$READER_URL" --reader-key-env READER_API_KEY \
  --judge-config configs/proxy/simulator.local.json \
  --output-dir ../eval_outputs/reader-gpt54-core
```

### Read the comparisons

Each interview contributes one history per eligible cutoff. The [prefix selector](../evaluation/reader_history.py) pairs cases by opening and reference label, checks the exact opening and patient record, and checks case IDs where available. It counts only turns tagged `consult_question` with an inserted, successful, nonempty patient reply. It stops at the original conclusion. An interview that stops early is excluded only at cutoffs it does not reach. The reader sees the original opening, alternating questions and replies, then the [forced conclusion instruction](../configs/prompts/fixed_reader_final_user.txt) as a separate user message. The reader never receives the interviewer's conclusion, the model identity, the private record or the reference labels.

| `summary.json` field | Interpretation |
| --- | --- |
| `full` (Figure 3) | Compare W with G and, if supplied, U separately at 6, 8 and 10 exchanges. Both policies must reach the cutoff and have the metric. |
| `length_controlled` (Table 4B) | At ten exchanges, compare F where W's questions total no more characters than the control's and the longer set of replies is at most 1.2 times the shorter. Count visible non-whitespace characters without the opening, prompts or response markers. |
| `patient_facts` → `facts_only` (Table 4A) | At ten exchanges, require all three policies and three valid scores for the metric. |
| `patient_facts` → `matched_both_arms` (Figure 12) | Require all six scores for that metric. Compute each case's W advantage on patient facts minus its W advantage on the full dialogue. |

Add `--uniform PATH --facts` to the DeepSeek run to enable both patient-facts analyses. Include `10` in `--turns`. The [transcriber](../configs/prompts/patient_facts_transcription.txt) uses the reader's model in a separate call with a 2,048-token limit. It uses questions to resolve short answers. The reader then receives only the opening and the ordered patient statements in a single user message before the final instruction. The full-dialogue comparison remains pairwise, even with `--facts` enabled.

The [scoring adapter](../evaluation/reader_scoring.py) passes the reader's answer through the native conclusion route and the [P/F/C rubric](../slime/reward/interaction/rubrics/consultation/consult_result.py). Dx is the diagnostic direction subscore of F. For reader replay, an otherwise valid F assessment with imprecise evidence quotations is flagged after strict parsing fails. Recommended and escalation-only department names must still occur verbatim. A fallback supplies no observed score on that axis. A valid F remains usable if P or C fails.

For each metric, `n` is the paired case count, `means` gives policy scores on a 0–100 scale and `contrasts` reports W minus the control in points. The [paired bootstrap](../evaluation/reader_metrics.py) resamples cases 10,000 times with seed `20261209` and reports percentile 95% intervals. A single pair gives a point estimate only. No valid pairs gives `n=0` and a null contrast.

### Inspect and resume

- `--dry-run` prints eligible prefixes and the number of distinct reader inputs, transcription jobs and first-pass judge axes before caching or retries. No model or configuration file is needed. `--limit 2` selects up to two eligible cases for a smoke test.
- Rerun the command with the same output directory to resume. Each distinct history is read once within a case. The runner reuses saved reader answers and successful scores. Add `--retry-failed` to retry invalid generations or missing judge axes. Use `--concurrency` to limit simultaneous histories (default 4).
- `summary.json` contains aggregate results. `scores.jsonl` contains unrounded 0–1 scores and statuses for each policy and cutoff. `reader_manifest.json` identifies the protocol and configuration. Changing the model behind a serving alias requires a fresh directory.
- **Keep the run directory private.** The runner writes a local `.gitignore` covering the entire output directory, including `checkpoints/` with generated text and judge assessments. Keep outputs outside the checkout, especially when sharing a ZIP archive. Never publish case-level files or credentials.

## What the reward measures

The [reward configuration](../configs/reward/grpo.yaml) controls how the evaluator combines the three scores.

| Component | How it is scored |
| --- | --- |
| [Question quality (Ask)](../slime/reward/interaction/rubrics/consultation/consult_question.py) | For each question, multiply relevance by the lowest of three scores for timing and repetition, friendliness, and factual grounding. Average across questions. |
| [History coverage (K)](../slime/reward/interaction/rubrics/consultation/grpo_coverage.py) | Count each reference topic the doctor asks about or the patient discloses. Training applies a normalized exponential transform to the fraction covered, so an additional topic earns more credit when coverage is low. |
| [Conclusion](../slime/reward/interaction/rubrics/consultation/consult_result.py) | Combine practical advice (P), [case fit (F)](../slime/reward/interaction/rubrics/consultation/professionalism.py) and medical correctness (C) using a shifted harmonic mean. |

K counts each `ask_point` independently. Asking whether a patient takes medication leaves the name and dose uncovered. Use `100 × raw_coverage_rate` to report coverage as a percentage. F assesses diagnosis, referral department, urgency and use of the history.

### Aggregation and format errors

The [aggregator](../slime/reward/interaction/rubrics/consultation/grpo.py) assigns 0 to an absent question component and 0 to a missing conclusion. A late or repeated [conclusion marker](../interaction/conclusion_marker.py) ends the interview and sets the conclusion component to −1. Check `judge_status` in the per-case audit for fallback scores.

## Patient simulator

Use the [dataset format](../README.md#dataset-format) to supply the opening and select the patient information available during each interview.

In `answer_only` mode the patient answers the question and can express uncertainty. `extra_info.simulator_reference.include` selects one-based fragment numbers from `sections`. The patient model sees these fragments and the chief complaint. **Omitting `simulator_reference` exposes the full vignette to the patient model.**

### Standalone service

Configure approved records and dialogue samples in [simulator.yaml](../simulator/patient_simulator/simulator.yaml). The standalone `/init` endpoint generates an opening from the supplied record. The `/simulate` endpoint continues from the state you provide. To start this service independently, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`, then run `python3 simulator/main.py` on a trusted host. It listens on all interfaces on port 7319 by default.

## Offline tests

**Try the interview loop offline.** The following test simulates a consultation and checks that private state and reference labels stay out of doctor requests. No GPU, credentials or dataset access are required.

```bash
python3 -m pip install 'pytest>=8.3,<9' 'pytest-asyncio>=0.24,<1'
(cd .. && python3 -m pytest -q previsit/evaluation/tests/test_api_evaluation.py \
  -k test_profiles_use_one_runner_and_keep_private_fields_out_of_model_requests)
```

### Evaluation, scoring and simulator tests

```bash
(cd .. && python3 -m pytest -q previsit/evaluation/tests \
  previsit/slime/tests/test_atomic_coverage.py previsit/slime/tests/test_question.py \
  previsit/slime/tests/test_conclusion_format.py previsit/slime/tests/test_route_gt.py)
(cd simulator && python3 -m pytest -q)
```
