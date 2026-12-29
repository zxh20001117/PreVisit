<h1 align="center">Beyond the Chief Complaint:<br>Learning to Ask What Matters for Diagnosis</h1>

<p align="center">
  <a href="https://huggingface.co/XXXuanHughes/PreVisit-Core-Qwen3.8-27B-GRPO"><img alt="Hugging Face – GRPO" src="https://img.shields.io/badge/%F0%9F%A4%97%20Qwen3.8--27B-GRPO-31598a"></a>
  <a href="https://huggingface.co/XXXuanHughes/PreVisit-Core-Qwen3.8-27B-Weighted-GRPO"><img alt="Hugging Face – Turn-weighted GRPO" src="https://img.shields.io/badge/%F0%9F%A4%97%20Qwen3.8--27B-Turn--weighted%20GRPO-087f71"></a>
  <a href="https://huggingface.co/datasets/XXXuanHughes/PreVisit-Core"><img alt="PreVisit-Core public evaluation set" src="https://img.shields.io/badge/PreVisit--Core-256_cases-5865a3"></a>
  <a href="https://huggingface.co/datasets/XXXuanHughes/MIMIC-IV-Ext-PreVisit"><img alt="MIMIC-IV-Ext-PreVisit access notice" src="https://img.shields.io/badge/MIMIC--IV-access_notice-64748b"></a>
</p>

<p align="center">
  <a href="#framework">Framework</a> ·
  <a href="#turn-weighted-grpo">Turn-weighted GRPO</a> ·
  <a href="#resources">Models &amp; Datasets</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#fixed-reader">Fixed reader</a> ·
  <a href="#training">Training</a> ·
  <a href="#dataset-format">Dataset format</a>
</p>

## 📌 Introduction

> *“I sometimes choke when I eat.”*

**What would you ask next?** Before a visit, this may be all a patient volunteers. Yet they want to know what might be wrong, which specialist to see and how soon.

The same doctor model interviewed the same simulated patient twice. In **A**, it explored swallowing difficulties and never asked about breathing. In **B**, it learned that the patient had been short of breath for a month. A follow-up revealed that even talking left them winded.

<p align="center">
  <a href="assets/task-overview.png"><img src="assets/task-overview.png" width="540" alt="Two interviews with the same opening. One focuses on swallowing, while the other elicits breathlessness during walking and speaking."></a>
</p>

<p align="center"><em>One opening, two referrals. The interviews already differed before the highlighted follow-up.</em></p>

A doctor model can miss the urgency because it **never asked about breathing**, or because it **heard the answer and failed to act on it**. The final recommendation alone cannot distinguish those errors.

**PreVisit** is built on [slime](https://github.com/THUDM/slime) for reinforcement learning. It trains doctor models to ask questions that inform diagnosis and referral, and evaluates the histories they collect.

- **Reconstruct the interview.** We use discharge records to separate what a patient could report before a visit from what clinicians learned later.
- **Evaluate the history.** We ask a fixed model to interpret histories collected by different interviewers with the same patient and the same number of exchanges.
- **Assign credit by turn.** We reuse the scores of individual questions and the final assessment to adjust how strongly each turn contributes to the GRPO update.

<a name="framework"></a>

## 🧩 Framework

The doctor starts with the patient's opening message and conducts the interview in Chinese. After each reply, it can ask another question or give its assessment. The default budget is **20 doctor turns**, including the conclusion.

<p align="center">
  <a href="assets/method-overview.png"><img src="assets/method-overview.png" width="100%" alt="PreVisit framework showing case preparation, patient simulation, interview evaluation and turn-weighted GRPO"></a>
</p>

### What can the patient tell the doctor?

The opening may mention only one symptom. The [patient simulator](simulator/patient_simulator/simulator.yaml) also receives the recorded complaint, speaker context and selected facts available before the visit. We prompt it to answer the current question in everyday language and express uncertainty when the record leaves a detail unclear.

For example, a patient can describe their sputum if asked. Coarse breath sounds require an examination. In the illustrated case, the evaluator can consult that finding and the discharge diagnosis, while the doctor must work from the conversation.

### How do we evaluate an interview?

The [evaluator](evaluation/launch.py) examines three aspects of each interview.

- **Question quality (Ask).** Does the doctor ask relevant, timely questions that are easy to answer and take earlier replies into account?
- **History coverage (K).** How many of the case's key topics did the doctor ask about or the patient bring up?
- **Conclusion.** Does the assessment fit the case, and is the advice medically sound and practical to follow?

In interview A, the patient denies hoarseness and is unsure about weight loss. **Both topics count toward K.** Asking about either again adds no coverage. See the [evaluation guide](docs/evaluation.md#what-the-reward-measures) for how each score is computed.

### Could another doctor use the history?

In the **fixed-reader study (§4.3)**, we compare one model's diagnoses and referrals across histories of the same case. Withhold the interviewer's identity and advice. For each history, start a fresh call with the [reader system prompt](configs/prompts/fixed_reader_system.txt), insert the history, then append the [final instruction](configs/prompts/fixed_reader_final_user.txt) as a `user` message.

- **Full dialogue (Figure 3).** For each cutoff (**6, 8 or 10 exchanges**), pair interviews that both reach it. Send the opening (`user`) followed by the question–reply pairs (`assistant`, `user`). Table 4B also controls for length at ten exchanges.
- **Patient facts only (Table 4A).** In a separate call, use the [transcription prompt](configs/prompts/patient_facts_transcription.txt) as `system`. Send `opening` and `pairs` as JSON, with ten `[turn, question, reply]` entries. Give the reader only the opening and nonempty statements in order as one `user` message. Both calls use DeepSeek V4 Flash 0731.

Figure 12 compares the gains with and without the doctor's questions. [Run the fixed-reader study](#fixed-reader) on saved interviews.

### Turn-weighted GRPO

A useful question can precede poor advice. If the interview scores below its group mean, standard GRPO penalizes both turns equally per token. **How can we preserve a useful question while correcting the advice?**

The training recipe samples eight interviews from the same opening and normalizes their rewards within that group. Let $A_i$ be the resulting advantage for interview $i$. Our [turn-weighted update](slime/grpo.py) keeps the reward and group normalization unchanged. It reuses the individual question score or the full conclusion score as $q_{it}$ for turn $t$. Coverage affects the interview reward only.

$$
\widetilde{A}_{it} =
\begin{cases}
q_{it} A_i & A_i \geq 0, \\
(1-q_{it}) A_i & A_i < 0.
\end{cases}
$$

Consider **ASK 2** and **ASK 4** in the framework figure. ASK 2 scores 1 and ASK 4 scores 0. When the interview falls below the group mean, ASK 2 receives no penalty and ASK 4 receives the full penalty. Above the mean, ASK 2 keeps the full credit and ASK 4 receives none. Patient replies are masked in both cases.

**Why include Uniform-Matched?** Turn weighting changes both how much credit the model receives and where it goes. For each interview it samples, Uniform-Matched computes the weighted advantages and assigns their token-level mean to every trainable doctor token. This preserves the total absolute advantage for that interview while removing the variation across turns.

<a name="resources"></a>

## 🤗 Models & Datasets

The paper uses a separate training split from PreVisit-Core. Physicians screened candidate diagnoses and referral specialties for its training and held-out cases. MIMIC-IV serves as an external test of the same interview protocol on cases drawn from a different source.

| Resource | Description | Access |
| --- | --- | --- |
| [Qwen3.8-27B · GRPO](https://huggingface.co/XXXuanHughes/PreVisit-Core-Qwen3.8-27B-GRPO) | Standard GRPO, step 120 | Public weights |
| [Qwen3.8-27B · Weighted GRPO](https://huggingface.co/XXXuanHughes/PreVisit-Core-Qwen3.8-27B-Weighted-GRPO) | Turn-weighted GRPO, step 120 | Public weights |
| [PreVisit-Core](https://huggingface.co/datasets/XXXuanHughes/PreVisit-Core) | 256 evaluation cases | [Public JSONL and Parquet](docs/evaluation.md#previsit-core) |
| [MIMIC-IV-Ext-PreVisit](https://huggingface.co/datasets/XXXuanHughes/MIMIC-IV-Ext-PreVisit) | 512 evaluation cases derived from English discharge notes | [Public notice only](docs/evaluation.md#mimic-iv-ext-previsit) |

We are preparing MIMIC-IV-Ext-PreVisit for controlled release through [PhysioNet](https://physionet.org/). The Hugging Face notice will link to the official download page once available.

The release includes evaluation cases only. The training split remains private. These resources are intended for research.

<a name="installation"></a>

## 🛠 Installation

Name the checkout `previsit` for Python imports and run commands from its root.

**Training.** Follow the [official slime environment setup](https://github.com/THUDM/slime/blob/main/docs/en/get_started/quick_start.md) first. Then [connect PreVisit to slime](docs/training.md#connect-previsit-to-slime) in that environment.

**API evaluation and offline examples.** These run independently of the slime trainer. Use Python 3.11 or 3.12 and Bash.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r simulator/requirements.txt requests numpy jsonschema \
  openai ray python-dotenv huggingface_hub
```

## 🚀 Quick Start

### Inspect the patient's view offline

This synthetic example uses the [same selection code](simulator/patient_simulator/state.py) as the patient simulator. It requires no model, API key or dataset. The record contains two symptoms and an examination finding. Only the symptoms are selected for the patient.

```bash
PYTHONPATH=simulator python3 - <<'PY'
from typing import get_args
from patient_simulator.state import CaseSection, SimulatorReference

# Use the dataset's section names in schema order.
background, symptoms, treatments, visits, findings, diagnoses = get_args(CaseSection)

case = SimulatorReference(
    sections={
        symptoms: ["I developed a fever yesterday.", "I get short of breath when I talk."],
        findings: ["Coarse breath sounds in both lungs."],
    },
    include={symptoms: [1, 2]},
)
print(case.render_vignette().replace(symptoms, "Symptoms"))
PY
```

The output includes fever since yesterday and breathlessness while speaking. The examination finding stays hidden. The [offline interview test](docs/evaluation.md#offline-tests) also checks that the doctor never receives the private state or reference labels.

### Evaluation

The doctor asks follow-up questions in plain text and begins its final answer with `$conclusion$`. The [launcher](evaluation/launch.py) starts the patient simulator and request proxy. You supply [two model endpoints](docs/evaluation.md#serve-the-models), one for the doctor and one shared by the simulator and judge.

Download the [pinned PreVisit-Core split](docs/evaluation.md#previsit-core). No Hugging Face login or token is required.

```bash
python3 evaluation/download_previsit_core.py
```

The [example YAML](evaluation/configs/qwen3.8-27b.yaml) expects both datasets. [Create `core.local.yaml`](docs/evaluation.md#configure-a-single-dataset) for PreVisit-Core alone, set the endpoints and run two cases.

```bash
python3 evaluation/launch.py evaluation/configs/core.local.yaml --limit 2
```

Open `../eval_outputs/first-run-previsit-core/summary.json` and check that `scored_count` is 2. To trace a score back to a question, compare the interview in `trajectory/0.jsonl` with its turn scores in `reward_metrics/0.jsonl` under the same run directory. Keep these files private.

Remove `--limit 2` to continue the same run. See the [evaluation guide](docs/evaluation.md#resume-and-inspect-a-run) for resuming or scoring saved interviews.

### Fixed reader

To compare **what the interviewers elicited**, run the [end-to-end evaluation](#evaluation) once per policy on the same dataset. Use distinct run IDs such as `grpo` and `weighted`. The [fixed reader](evaluation/fixed_reader.py) needs the scored `trajectory/0.jsonl` files. You can stop the interviewer and patient simulator after collecting them.

First check which cases reach each cutoff. This command makes **no API calls**.

```bash
python3 evaluation/fixed_reader.py \
  --baseline ../eval_outputs/grpo-previsit-core/trajectory/0.jsonl \
  --ours ../eval_outputs/weighted-previsit-core/trajectory/0.jsonl \
  --turns 6 8 10 \
  --judge-config configs/proxy/simulator.local.json \
  --output-dir ../eval_outputs/reader-core \
  --dry-run
```

Remove `--dry-run` to generate and score the conclusions. Both roles default to the `reward_llm` endpoint in the [local configuration](docs/evaluation.md#configure-a-single-dataset). For the paper's DeepSeek run, serve **DeepSeek V4 Flash 0731** there. The reader sees each matched history without the original advice. The native judge evaluates P, F and C in separate calls.

Open `../eval_outputs/reader-core/summary.json` for paired **Dx** and **F** gains and 95% confidence intervals. To include the ten-exchange patient-only comparison, add `--uniform ../eval_outputs/uniform-previsit-core/trajectory/0.jsonl --facts`. The [fixed-reader guide](docs/evaluation.md#fixed-reader) covers the second reader, length control, paired changes and resuming a run.

### Training

Start from the Qwen3.8-27B base weights and your own training cases. All three GRPO recipes run through slime's training loop with the same sampling settings and reward. After [configuring PreVisit in your slime environment](docs/training.md#connect-previsit-to-slime), start Ray on a single node and submit one recipe.

```bash
bash train/start_cluster.sh
ray status
bash train/qwen3.8-27b/simu_grpo/turn_weighted.sh
```

To change the credit assignment rule, replace the last command with the corresponding script.

| Recipe | Entry point | Advantage on trainable doctor tokens |
| --- | --- | --- |
| Standard GRPO | [`grpo.sh`](train/qwen3.8-27b/simu_grpo/grpo.sh) | One group-relative advantage per interview |
| Turn-weighted GRPO | [`turn_weighted.sh`](train/qwen3.8-27b/simu_grpo/turn_weighted.sh) | A separate coefficient for each turn |
| Uniform-Matched | [`uniform_matched.sh`](train/qwen3.8-27b/simu_grpo/uniform_matched.sh) | One coefficient per interview, matched to its turn-weighted total magnitude |

The [launch scripts](docs/training.md#recipes) run for 120 steps and save a checkpoint every 40 steps. For [multiple nodes](docs/training.md#multiple-nodes), join the workers to one Ray head, start a shared patient simulator and proxy, then submit the job once on the head.

<a name="dataset-format"></a>

## 📚 Dataset Format

Each JSONL row initializes one interview. The doctor sees the conversation and receives no private case state or reference labels.

| Field | Used by | Contents |
| --- | --- | --- |
| `prompt` | Doctor | System instructions and the opening patient message. The example evaluator uses [this system prompt](configs/prompts/consultation.txt). |
| `extra_info` | Patient simulator | [Patient state](simulator/patient_simulator/state.py) with `turn_state.turn_index = 1` and `init_query` matching the opening message. |
| `reward_reference` | Judge | Case-specific inquiry targets and [reference labels](slime/reward/interaction/rubrics/consultation/route_gt.py). |

In `answer_only` mode, [`extra_info.simulator_reference.include`](docs/evaluation.md#patient-simulator) selects fragments by their one-based position within each section. The [offline example](#inspect-the-patients-view-offline) selects the first two symptom fragments. **Omitting `simulator_reference` exposes the full vignette to the patient model.**

## 🙏 Acknowledgements

We thank the [slime](https://github.com/THUDM/slime) team for the reinforcement learning framework behind PreVisit. Its rollout, reward and advantage hooks let us train on complete interviews and study how individual turns contribute to the policy update.

Our training pipeline relies on [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) for distributed model training, [SGLang](https://github.com/sgl-project/sglang) for generating doctor responses during rollouts, and [Ray](https://github.com/ray-project/ray) for coordinating workers. We are grateful to their contributors.

We thank the [MIMIC-IV](https://physionet.org/content/mimiciv/3.1/) and [MIMIC-IV-Note](https://physionet.org/content/mimic-iv-note/2.2/) teams and [PhysioNet](https://physionet.org/) for providing the records and research infrastructure used to build our external evaluation set.
