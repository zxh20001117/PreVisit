"""Evaluate a stateful conclusion-only dialogue through a Chat Completions API."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from collections import Counter
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
from functools import partial
from importlib import import_module
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
from typing import Any

from previsit.api_proxy.client import ToolProxyClient
from previsit.interaction.conclusion_marker import CONCLUSION_ONLY
from previsit.reward.llm_config import (
    SNAPSHOT_ENV,
    RewardLLMConfig,
    get_reward_llm_config,
)
from previsit.slime.execution import ToolExecutor
from previsit.slime.reward.interaction.judge import checkpoint_judge_results
from previsit.slime.reward.interaction.metrics import collect_reward_metrics
from previsit.slime.reward.interaction.reporting import audit_record
from previsit.slime.reward.interaction.routing import REWARD_METADATA_KEY
from previsit.slime.trajectory_export import trajectory_record
from previsit.slime.user_simulator import (
    FINAL_TURN_INSTRUCTION,
    MARKED_PROTOCOL,
    build_stateful_context,
    load_dataset_initialization,
    process_conclusion_only_turn,
)

from .api_chat import ChatOptions, UnexpectedReasoningError, open_model_chat
from .resume import (
    CheckpointWriteError,
    JudgeCheckpoints,
    apply_pending_replacements,
    load_judge_checkpoints,
    lock_run,
    pending_replacements_path,
    prepare_resume,
    rebuild_audit,
    run_fingerprint,
    write_checkpoint_record,
)

_PROTECTED_REQUEST_FIELDS = {
    "model",
    "messages",
    "stream",
    "n",
    "tools",
    "tool_choice",
    "functions",
    "function_call",
    "temperature",
    "top_p",
    "max_tokens",
    "api_key",
    "authorization",
}


def _prompt_messages(prompt, system_prompt):
    if not isinstance(prompt, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("content"), str)
        for item in prompt
    ):
        raise ValueError("API evaluation requires a text message list")
    messages = [{"role": item["role"], "content": item["content"]} for item in prompt]
    if system_prompt is not None:
        if not system_prompt.strip():
            raise ValueError("system prompt override is empty")
        system = {"role": "system", "content": system_prompt}
        positions = [i for i, item in enumerate(messages) if item["role"] == "system"]
        if len(positions) > 1:
            raise ValueError(
                "system prompt override requires at most one system message"
            )
        if positions:
            messages[positions[0]] = system
        else:
            messages.insert(0, system)
    return messages


def _stop(sample, reason, *, status="completed", error=None):
    trajectory = sample.metadata["toolcall_trajectory"]
    trajectory["stop_reason"] = reason
    if error is not None:
        trajectory["error"] = error
    messages = trajectory["messages"]
    trajectory["usage"] = {
        "assistant_turns": sum(item["role"] == "assistant" for item in messages),
        "user_turns": sum(item["role"] == "user" for item in messages),
        "tool_executions": 0,
    }
    sample.response = "\n\n".join(
        item["content"]
        for item in messages
        if item["role"] == "assistant" or item.get("inserted")
    )
    sample.status = status
    return sample


async def _generate_episode(
    sample, *, complete, executor, max_turns, initialization, rollout_slots,
    simulator_slots, mark_started,
):
    trajectory = sample.metadata["toolcall_trajectory"]
    records = trajectory["messages"]
    state = initialization["raw_response"]
    history = list(sample.prompt)
    for turn_index in range(max_turns):
        last_turn = turn_index + 1 == max_turns
        request = [dict(item) for item in history]
        if last_turn:
            request[-1]["content"] += "\n\n" + FINAL_TURN_INSTRUCTION
        try:
            async with rollout_slots or nullcontext():
                if turn_index == 0 and mark_started is not None:
                    mark_started()
                content, finish_reason = await complete(request)
        except UnexpectedReasoningError:
            raise
        except Exception as exc:  # noqa: BLE001 - isolate model transport failures per case.
            return _stop(
                sample,
                "generation_request_error",
                status="aborted",
                error=type(exc).__name__,
            )
        if finish_reason in {"abort", "content_filter", "tool_calls", "function_call"}:
            return _stop(sample, f"api_finish_{finish_reason}", status="aborted")
        if not isinstance(content, str):
            return _stop(sample, "invalid_assistant_content", status="aborted")
        if not content:
            return _stop(sample, "empty_assistant_tokens", status="truncated")
        turn = {
            "role": "assistant",
            "turn_index": turn_index,
            "content": content,
            "parsed_content": content,
            "finish_reason": finish_reason,
            "tool_calls": [],
        }
        records.append(turn)
        stopped = process_conclusion_only_turn(
            turn, complete=finish_reason != "length", stop_on_tag=True
        )
        if finish_reason == "length":
            return _stop(sample, "assistant_turn_length", status="truncated")
        if stopped is not None:
            return _stop(sample, stopped)
        if last_turn:
            return _stop(sample, "max_assistant_turns", status="truncated")
        try:
            context = build_stateful_context(records, state)
            async with simulator_slots or nullcontext():
                execution = await executor.simulate_user(turn["visible_content"], context)
        except Exception as exc:  # noqa: BLE001 - isolate simulator failures per case.
            return _stop(
                sample,
                "user_simulator_error",
                status="aborted",
                error=type(exc).__name__,
            )
        user = {**execution.as_dict(), "turn_index": turn_index}
        records.append(user)
        if not execution.success:
            user["user_turn_error"] = "simulator request failed"
            return _stop(sample, "user_simulator_error", status="aborted")
        if execution.done:
            return _stop(sample, "user_simulator_done")
        if execution.user_image is not None:
            user["user_turn_error"] = (
                "API evaluation requires text-only simulator replies"
            )
            return _stop(sample, "unsupported_simulator_image", status="aborted")
        user.update(content=execution.user_content, inserted=True)
        if turn_index + 2 == max_turns:
            user["generation_instruction"] = FINAL_TURN_INSTRUCTION
        history.extend(
            (
                {"role": "assistant", "content": content},
                {"role": "user", "content": execution.user_content},
            )
        )
        state = execution.state_info
    raise AssertionError("max_turns must be positive")


async def evaluate_episode(
    row,
    *,
    case_index,
    complete,
    executor,
    reward,
    reward_args,
    max_turns,
    system_prompt=None,
    rollout_slots=None,
    simulator_slots=None,
    admit_rollout=nullcontext,
    on_rollout=None,
):
    """Generate one trajectory and optionally apply the selected scalar reward."""
    if max_turns < 1:
        raise ValueError("max_turns must be positive")
    trajectory: dict[str, Any] = {
        "version": 2,
        "interaction": {**MARKED_PROTOCOL, "protocol": CONCLUSION_ONLY},
        "messages": [],
    }
    sample = SimpleNamespace(
        index=case_index,
        group_index=case_index,
        prompt=[],
        metadata={},
        label=None,
        reward=None,
    )
    try:
        sample.prompt = _prompt_messages(row["prompt"], system_prompt)
        source_metadata = row["extra_info"]
        if not isinstance(source_metadata, dict):
            raise TypeError("extra_info must be an object")
        sample.metadata = dict(source_metadata)
        sample.metadata.pop(REWARD_METADATA_KEY, None)
        sample.label = row["reward_reference"]
        initialization = load_dataset_initialization(sample)
    except (KeyError, TypeError, ValueError) as exc:
        sample.metadata["toolcall_trajectory"] = trajectory
        return _stop(
            sample, "invalid_input", status="aborted", error=type(exc).__name__
        )

    sample.metadata.update(source_prompt=sample.prompt, toolcall_trajectory=trajectory)
    trajectory["initialization"] = initialization
    async with admit_rollout() as mark_started:
        await _generate_episode(
            sample,
            complete=complete,
            executor=executor,
            max_turns=max_turns,
            initialization=initialization,
            rollout_slots=rollout_slots,
            simulator_slots=simulator_slots,
            mark_started=mark_started,
        )
    if sample.status == "aborted":
        return sample
    if on_rollout is not None:
        on_rollout(sample)
    if reward is None:
        return sample
    return await _score_episode(sample, reward, reward_args)


async def _score_episode(sample, reward, reward_args):
    trajectory = sample.metadata["toolcall_trajectory"]
    trajectory.pop("reward_error", None)
    try:
        result = await reward(reward_args, sample)
        score = result["score"] if isinstance(result, dict) else result
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise ValueError("reward must be a finite scalar or a score object")
        sample.reward = {"score": score}
    except CheckpointWriteError:
        raise
    except Exception as exc:  # noqa: BLE001 - the selected reward is an external callable.
        sample.metadata.pop(REWARD_METADATA_KEY, None)
        trajectory["reward_error"] = type(exc).__name__
    return sample


def _load_rows(dataset, limit):
    rows = []
    with dataset.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                raise ValueError(
                    f"invalid JSON on dataset line {line_number}"
                ) from None
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError("evaluation dataset is empty")
    return rows


def _load_reward(path, config):
    import yaml

    module, _, name = path.rpartition(".")
    if not module:
        raise ValueError("reward hook must be a dotted Python callable path")
    reward = getattr(import_module(module), name, None)
    if not callable(reward):
        raise TypeError("reward hook is not callable")
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or any(not isinstance(key, str) for key in data):
        raise ValueError("reward config must be a mapping with string keys")
    data.update(
        advantage_estimator="grpo",
        reward_key="score",
        custom_advantage_function_path=None,
    )
    return reward, SimpleNamespace(**data)


class _CaseProgress:
    def __init__(self, total, resumed, *, rollout_only=False):
        self.total = total
        self.rollout_only = rollout_only
        self.scored = sum(sample.reward is not None for sample in resumed)
        self.ready = (
            sum(sample.status in {"completed", "truncated"} for sample in resumed)
            if rollout_only else 0
        )
        self.failed = len(resumed) - (self.ready if rollout_only else self.scored)
        self.rollout_samples: set[int] = set()
        self.judging = 0
        self.saving = 0
        self._width = len(str(total))
        self._interactive = sys.stderr.isatty()
        self._last_line = None

    def saved(self, sample):
        self.saving -= 1
        if self.rollout_only:
            if sample.status in {"completed", "truncated"}:
                self.ready += 1
            else:
                self.failed += 1
        elif sample.reward is None:
            self.failed += 1
        else:
            self.scored += 1

    def display(self, *, final=False):
        processed = (self.ready if self.rollout_only else self.scored) + self.failed
        filled = 20 * processed // self.total
        width = self._width
        bar = f"{'=' * filled:-<20}"
        line = (
            f"Eval [{bar}] {processed:>{width}}/{self.total}"
            f" | rollout {len(self.rollout_samples):>{width}}"
            f" | judge {self.judging:>{width}}"
        )
        if self.saving:
            line += f" | saving {self.saving:>{width}}"
        if self.rollout_only:
            line += f" | ready {self.ready:>{width}}"
        line += f" | scored {self.scored:>{width}} | failed {self.failed:>{width}}"
        if line != self._last_line:
            end = "\r" if self._interactive and not final else "\n"
            print(line, end=end, file=sys.stderr, flush=True)
            self._last_line = line
        elif final and self._interactive:
            print(file=sys.stderr, flush=True)

    async def report(self):
        while True:
            self.display()
            await asyncio.sleep(5)


class _EvaluationCheckpoint:
    def __init__(self, retry_ids, judge_results):
        self.retry_ids = retry_ids
        self.judge_results = judge_results
        self.rollouts = set()
        self.trajectory = None
        self.journal = None

    def save_rollout(self, sample):
        row = _trajectory_row(sample)
        if sample.index in self.retry_ids:
            write_checkpoint_record(self.journal, {"checkpoint_kind": "rollout", **row})
        else:
            write_checkpoint_record(self.trajectory, row)
        self.rollouts.add(sample.index)

    def judge_checkpoint(self, index):
        return JudgeCheckpoints(self.journal, index, self.judge_results.get(index, {}))


def _trajectory_row(sample):
    row = trajectory_record(vars(sample), occurrence=0)
    if row is None:
        raise ValueError("evaluation sample is missing its trajectory")
    return row


async def _save_as_completed(
    episodes, output_dir, *, resume=False, on_saved=None, retry_ids=frozenset(),
    progress_checkpoint=None,
):
    trajectory_path = output_dir / "trajectory" / "0.jsonl"
    audit_path = output_dir / "reward_metrics" / "0.jsonl"
    trajectory_path.parent.mkdir(exist_ok=resume)
    audit_path.parent.mkdir(exist_ok=resume)
    mode = "a" if resume else "x"
    samples = []
    with (
        trajectory_path.open(mode, encoding="utf-8", buffering=1) as trajectory_file,
        audit_path.open(mode, encoding="utf-8", buffering=1) as audit_file,
        (
            pending_replacements_path(output_dir).open(
                "a", encoding="utf-8", buffering=1
            )
            if retry_ids or progress_checkpoint is not None
            else nullcontext()
        ) as checkpoint,
    ):
        if progress_checkpoint is not None:
            progress_checkpoint.trajectory = trajectory_file
            progress_checkpoint.journal = checkpoint
        pending = [asyncio.create_task(episode) for episode in episodes]
        try:
            for finished in asyncio.as_completed(pending):
                sample = await finished
                replace_row = sample.index in retry_ids or (
                    progress_checkpoint is not None
                    and sample.index in progress_checkpoint.rollouts
                )
                stream = checkpoint if replace_row else trajectory_file
                write_checkpoint_record(stream, _trajectory_row(sample))
                samples.append(sample)
                if REWARD_METADATA_KEY in sample.metadata:
                    audit = audit_record(sample, rollout_id=0, step=0)
                    write_checkpoint_record(audit_file, audit)
                if on_saved is not None:
                    on_saved(sample)
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
    if retry_ids or progress_checkpoint is not None:
        # Replace the canonical file only after the append handles are closed.
        apply_pending_replacements(output_dir)
    return samples


async def run(args):
    if args.resume:
        with lock_run(args.output_dir):
            return await _run(args)
    return await _run(args)


async def _run(args):
    rows = _load_rows(args.dataset, args.limit)
    rollout_only = getattr(args, "rollout_only", False)
    reward, reward_args = (
        (None, None) if rollout_only else _load_reward(args.reward_hook, args.reward_config)
    )
    system_prompt = (
        args.system_prompt.read_bytes().decode("utf-8")
        if args.system_prompt is not None
        else None
    )
    if system_prompt is not None and not system_prompt.strip():
        raise ValueError("system prompt override is empty")
    sampling = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        **({"max_tokens": args.max_tokens} if args.max_tokens is not None else {}),
    }
    chat_options = ChatOptions(
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        sampling=sampling,
        extra_body=args.extra_body,
        require_no_reasoning=getattr(args, "require_no_reasoning", False),
    )
    executor = ToolExecutor(ToolProxyClient(base_url=args.simulator_proxy_url))
    simulator_concurrency = args.simulator_concurrency or args.rollout_concurrency
    rollout_slots = asyncio.Semaphore(args.rollout_concurrency)
    simulator_slots = asyncio.Semaphore(simulator_concurrency)
    # Keep both services fed without placing every new first turn ahead of continuations.
    rollout_window = asyncio.Semaphore(args.rollout_concurrency + simulator_concurrency)

    resumed = (
        prepare_resume(args.output_dir, run_fingerprint(args, sampling), len(rows))
        if args.resume
        else {}
    )
    score_ids = set()
    failed_ids = set()
    for index, sample in resumed.items():
        if sample.reward is not None:
            continue
        trajectory = sample.metadata["toolcall_trajectory"]
        reward_error = trajectory.get("reward_error")
        if reward_error and sample.status == "aborted":
            # Older versions marked failed scoring as aborted despite a full rollout.
            sample.status = (
                "truncated" if trajectory["stop_reason"] in {
                    "assistant_turn_length", "empty_assistant_tokens", "max_assistant_turns"
                } else "completed"
            )
        if sample.status in {"completed", "truncated"}:
            score_ids.add(index)
        if sample.status == "aborted" or reward_error:
            failed_ids.add(index)

    if args.judge_only:
        retry_ids = score_ids
        pending_rows = [(i, rows[i]) for i in sorted(retry_ids)]
    else:
        if rollout_only:
            # Preserve both scored cases and complete dialogues waiting for scoring.
            retry_ids = set() if args.skip_fail else failed_ids - score_ids
        else:
            retry_ids = score_ids - failed_ids if args.skip_fail else score_ids | failed_ids
        pending_rows = [
            (i, row) for i, row in enumerate(rows) if i not in resumed or i in retry_ids
        ]
    checkpoint = None if rollout_only else _EvaluationCheckpoint(
        retry_ids, load_judge_checkpoints(args.output_dir) if args.resume else {}
    )
    samples = [sample for i, sample in resumed.items() if i not in retry_ids]
    progress = _CaseProgress(
        (len(resumed) or len(rows)) if args.judge_only else len(rows),
        samples,
        rollout_only=rollout_only,
    )

    @asynccontextmanager
    async def admit_rollout(case_index):
        async with rollout_window:
            try:
                yield partial(progress.rollout_samples.add, case_index)
            finally:
                progress.rollout_samples.discard(case_index)

    if pending_rows:
        client = (
            nullcontext()
            if all(i in score_ids for i, _ in pending_rows)
            else open_model_chat(args.chat_provider, chat_options)
        )
        async with client as complete:
            if not args.resume:
                args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
            else:
                (args.output_dir / "summary.json").unlink(missing_ok=True)

            async def tracked_reward(reward_args, sample):
                progress.judging += 1
                try:
                    with checkpoint_judge_results(checkpoint.judge_checkpoint(sample.index)):
                        return await reward(reward_args, sample)
                finally:
                    progress.judging -= 1

            async def evaluate_case(case_index, row):
                if case_index in score_ids:
                    sample = await _score_episode(
                        resumed[case_index], tracked_reward, reward_args
                    )
                else:
                    sample = await evaluate_episode(
                        row,
                        case_index=case_index,
                        complete=complete,
                        executor=executor,
                        reward=None if rollout_only else tracked_reward,
                        reward_args=reward_args,
                        max_turns=args.max_turns,
                        system_prompt=system_prompt,
                        rollout_slots=rollout_slots,
                        simulator_slots=simulator_slots,
                        admit_rollout=partial(admit_rollout, case_index),
                        on_rollout=None if rollout_only else checkpoint.save_rollout,
                    )
                progress.saving += 1
                return sample

            progress_task = asyncio.create_task(progress.report())
            try:
                saved = await _save_as_completed(
                    (evaluate_case(i, row) for i, row in pending_rows),
                    args.output_dir,
                    resume=args.resume,
                    on_saved=progress.saved,
                    retry_ids=retry_ids,
                    progress_checkpoint=checkpoint,
                )
                resumed.update((sample.index, sample) for sample in saved)
                samples = list(resumed.values())
                if retry_ids:
                    rebuild_audit(args.output_dir, samples)
            finally:
                progress_task.cancel()
                await asyncio.gather(progress_task, return_exceptions=True)
                progress.display(final=True)
    else:
        progress.display(final=True)
    scores = [sample.reward["score"] for sample in samples if sample.reward is not None]
    summary = {
        "dataset": str(args.dataset),
        "model": args.model,
        "chat_provider": args.chat_provider,
        "reward_hook": args.reward_hook,
        "reward_config": str(args.reward_config),
        "max_turns": args.max_turns,
        "system_prompt": str(args.system_prompt)
        if args.system_prompt is not None
        else None,
        "sampling": sampling,
        "extra_body": args.extra_body,
        "sample_count": len(samples),
        "scored_count": len(scores),
        "status_counts": dict(Counter(sample.status for sample in samples)),
        "stop_reasons": dict(
            Counter(
                sample.metadata["toolcall_trajectory"]["stop_reason"]
                for sample in samples
            )
        ),
        "mean_score": fmean(scores) if scores else None,
        "reward_metrics": collect_reward_metrics(samples),
    }
    if rollout_only:
        summary["rollout_completed_count"] = sum(
            sample.status in {"completed", "truncated"} for sample in samples
        )
    if args.resume:
        summary["run_id"] = args.output_dir.name
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def _positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _extra_body(value):
    try:
        body = json.loads(value)
        json.dumps(body, allow_nan=False)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "expected a JSON object with finite values"
        ) from None
    if not isinstance(body, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    fields = _PROTECTED_REQUEST_FIELDS & body.keys()
    if fields:
        raise argparse.ArgumentTypeError(
            f"extra-body cannot set {', '.join(sorted(fields))}"
        )
    return body


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate a text-only stateful conclusion-only consultation through a model API."
    )
    parser.add_argument("dataset", type=Path, help="training-format held-out JSONL")
    parser.add_argument(
        "--system-prompt", type=Path, help="override dataset system text with this file"
    )
    parser.add_argument(
        "--reward-hook", required=True, help="dotted async scalar reward callable"
    )
    parser.add_argument(
        "--reward-config", type=Path, required=True, help="training reward YAML"
    )
    parser.add_argument(
        "--chat-provider",
        default="openai",
        help="openai (default) or a dotted model-provider factory",
    )
    parser.add_argument(
        "--base-url",
        help="model API base URL, including /v1 for Chat Completions",
    )
    parser.add_argument("--model", required=True, help="served model ID")
    credentials = parser.add_mutually_exclusive_group()
    credentials.add_argument(
        "--api-key-env",
        help="candidate model API key environment variable name",
    )
    parser.add_argument(
        "--simulator-proxy-url",
        help="simulator proxy base URL (default PREVISIT_TOOL_PROXY_URL)",
    )
    parser.add_argument(
        "--ray-address",
        help="Judge runtime: local starts CPU Ray; auto or an address connects to Ray",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="result directory for this evaluation",
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue a saved evaluation run"
    )
    parser.add_argument(
        "--skip-fail",
        action="store_true",
        help="skip saved unscored failures on resume",
    )
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument(
        "--judge-only", action="store_true", help="score existing unscored trajectories"
    )
    phase.add_argument(
        "--rollout-only", action="store_true", help="generate trajectories without scoring"
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument(
        "--extra-body",
        type=_extra_body,
        help="JSON object with provider-specific options",
    )
    parser.add_argument(
        "--max-tokens", type=_positive_integer, help="optional token cap per API call"
    )
    parser.add_argument("--max-turns", type=_positive_integer, default=20)
    parser.add_argument(
        "--rollout-concurrency", "--concurrency",
        type=_positive_integer, default=4,
        help="maximum in-flight requests to the candidate model",
    )
    parser.add_argument(
        "--simulator-concurrency", type=_positive_integer,
        help="maximum in-flight simulator requests (default: rollout concurrency)",
    )
    parser.add_argument(
        "--judge-concurrency", type=_positive_integer,
        help="maximum in-flight Judge requests (default: Judge transport policy)",
    )
    parser.add_argument(
        "--judge-base-url",
        help="use another endpoint serving the same Judge model and protocol",
    )
    parser.add_argument(
        "--limit", type=_positive_integer, help="evaluate only the first N rows"
    )
    parser.add_argument(
        "--require-no-reasoning", action="store_true",
        help="stop evaluation if the model returns evidence of reasoning",
    )
    args = parser.parse_args(argv)
    if args.judge_only:
        if not (args.output_dir / "trajectory/0.jsonl").is_file():
            parser.error("--judge-only requires an existing trajectory/0.jsonl")
        args.resume = True
    if not (
        math.isfinite(args.temperature)
        and args.temperature >= 0
        and 0 < args.top_p <= 1
    ):
        parser.error("require nonnegative finite temperature and top-p in (0, 1]")
    started_ray = None
    judge_snapshot = os.environ.get(SNAPSHOT_ENV)
    # Keep the manifest tied to the configured Judge model and rubric. The
    # same-model endpoint and request limits can change across scoring attempts.
    args.original_judge_snapshot = judge_snapshot or "null"
    judge_overrides = {
        name: value
        for name, value in (
            ("base_url", args.judge_base_url),
            ("max_in_flight", args.judge_concurrency),
        )
        if value is not None
    } if not args.rollout_only else {}
    try:
        if judge_overrides:
            judge_config = get_reward_llm_config() or RewardLLMConfig()
            os.environ[SNAPSHOT_ENV] = replace(judge_config, **judge_overrides).snapshot()
        if args.ray_address is not None and not args.rollout_only:
            import ray

            if not ray.is_initialized():
                started_ray = ray
                if args.ray_address == "local":
                    ray.init(address="local", num_gpus=0, include_dashboard=False)
                else:
                    env_vars = {
                        key: os.environ[key]
                        for key in ("PYTHONPATH", SNAPSHOT_ENV)
                        if key in os.environ
                    }
                    ray.init(
                        address=args.ray_address, runtime_env={"env_vars": env_vars}
                    )
        summary = asyncio.run(run(args))
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(2, f"API evaluation setup failed: {exc}\n")
    finally:
        if started_ray is not None and started_ray.is_initialized():
            started_ray.shutdown()
        if judge_overrides:
            if judge_snapshot is None:
                os.environ.pop(SNAPSHOT_ENV, None)
            else:
                os.environ[SNAPSHOT_ENV] = judge_snapshot
    result = {
        "sample_count": summary["sample_count"],
        "scored_count": summary["scored_count"],
        "mean_score": summary["mean_score"],
        "output_dir": str(args.output_dir),
    }
    completion_field = "scored_count"
    if args.rollout_only:
        completion_field = "rollout_completed_count"
        result[completion_field] = summary[completion_field]
    print(json.dumps(result, ensure_ascii=False))
    return int(summary[completion_field] < summary["sample_count"])


if __name__ == "__main__":
    raise SystemExit(main())
