"""Sampled raw rollout logs and compact audit export, independent of scoring."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np

from .routing import REWARD_METADATA_KEY, matches_expected_scene

LOG_RATE = 1000
logger = logging.getLogger(__name__)
_LOG_RANDOM = random.SystemRandom()


def log_reward_sample(sample: Any, result: dict[str, Any]) -> None:
    """Draw once per scored rollout, independent of its prompt/group siblings."""
    if _LOG_RANDOM.random() >= 1 / LOG_RATE:
        return
    reward = sample.metadata[REWARD_METADATA_KEY]
    prompt = sample.metadata.get("source_prompt", getattr(sample, "prompt", None))
    query = ""
    if isinstance(prompt, list):
        query = next(
            (
                message["content"]
                for message in reversed(prompt)
                if message["role"] == "user"
            ),
            "",
        )
    lines = [
        (
            f"interaction_reward_sample sample_index={getattr(sample, 'index', None)} "
            f"group_index={getattr(sample, 'group_index', None)} "
            f"score={result['score']:.4f} stop_reason={reward['stop_reason']}"
        ),
        "=== user (initial) ===",
        query if isinstance(query, str) else json.dumps(query, ensure_ascii=False),
        "=== rollout (raw) ===",
        sample.response or "",
        "=== turn rewards ===",
    ]
    for turn in reward["turns"]:
        declaration = turn["declaration"]
        judge = turn["judge_result"]
        status = judge["judge_status"] if judge is not None else "not_requested"
        state = "".join(
            f"{label}={turn[key]} "
            for label, key in (("asks", "ask_count"), ("reset", "conclusion_reset"))
            if key in turn
        )
        lines.append(
            f"turn={turn['turn_index']} user_scene={turn['user_scene']} "
            f"tag={declaration['scene']},{declaration['action']} route={turn['route']} "
            f"base={turn['base_score']:.4f} weight={turn['reward_weight']:.4f} "
            f"score={turn['score']:.4f} {state}judge={status} "
            f"error={turn['alignment_error']}"
        )
        if judge is not None:
            lines.append(json.dumps(judge["details"], ensure_ascii=False, indent=2))
    if "trajectory_reward" in reward:
        lines.extend(
            [
                "=== trajectory reward ===",
                json.dumps(reward["trajectory_reward"], ensure_ascii=False, indent=2),
            ]
        )
    logger.info("%s", "\n".join(lines))


def _judge_summary(judge: dict | None) -> dict | None:
    if judge is None:
        return None
    details = judge["details"]
    return {
        "status": judge["judge_status"],
        "attempts": judge["attempts"],
        "duration_seconds": judge.get("duration_seconds"),
        "dimensions": details.get("dimensions"),
        "basic_error": details.get("basic_error"),
        **{
            key: details[key]
            for key in (
                "eligible", "pfc", "dimension_scale", "group_scores",
                "hook_requirement", "hook_requirement_reason",
            )
            if key in details
        },
        "stages": {
            name: {
                key: value[key]
                for key in (
                    "score",
                    "judge_status",
                    "attempts",
                    "duration_seconds",
                    "details",
                )
            }
            for name, value in details.get("stages", {}).items()
        },
    }


def audit_record(sample: Any, rollout_id: int, step: int) -> dict:
    """Keep identifiers and judgments, not hidden patient state or duplicated text."""
    record = sample.metadata[REWARD_METADATA_KEY]
    turns = []
    for turn in record["turns"]:
        item = {
            key: turn[key]
            for key in (
                "turn_index",
                "user_scene",
                "previous_user_scene",
                "expected_scene",
                "declaration",
                "route",
                "alignment_error",
                "score",
                "content_score",
            )
        }
        item.update(
            {
                key: turn[key]
                for key in (
                    "base_score",
                    "reward_weight",
                    "ask_count",
                    "conclusion_reset",
                )
                if key in turn
            }
        )
        if record.get("response_protocol", "scene_action") not in {"conclusion_only", "conclusion_tool"}:
            item["tag_matches_expected"] = matches_expected_scene(
                turn["declaration"], turn["expected_scene"]
            )
        item["judge"] = _judge_summary(turn.get("judge_result"))
        turns.append(item)
    error_count_key = (
        "tool_call_error_count"
        if record.get("response_protocol") == "conclusion_tool"
        else "marker_error_count"
        if record.get("response_protocol", "scene_action") == "conclusion_only"
        else "tag_error_count"
    )
    return {
        "rollout_id": rollout_id,
        "step": step,
        "data_id": sample.metadata.get("data_id", sample.metadata.get("sample_id")),
        "sample_index": getattr(sample, "index", None),
        "group_index": getattr(sample, "group_index", None),
        "status": record["status"],
        "mechanism_version": record.get("mechanism_version"),
        "reward_version": record.get("reward_version", "consultation"),
        "reward_config": record.get("reward_config"),
        "aggregation": record.get("aggregation"),
        "ask_decay": record.get("ask_decay"),
        "stop_reason": record.get("stop_reason"),
        "duration_seconds": record.get("duration_seconds"),
        "rm_duration_seconds": record.get("rm_duration_seconds"),
        "score_sum": sum(record["scores"]),
        "mean_score": float(np.mean(record["scores"])) if record["scores"] else None,
        error_count_key: sum(
            t["declaration"].get("error") is not None for t in turns
        ),
        "turns": turns,
        **{
            key: record[key]
            for key in ("reward_mode", "response_protocol", "trajectory_reward")
            if key in record
        },
    }


def save_audit(samples: list[Any], save_dir: str, rollout_id: int, step: int) -> None:
    path = Path(save_dir) / "reward_metrics" / f"{rollout_id}.jsonl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for sample in samples:
                if REWARD_METADATA_KEY in sample.metadata:
                    stream.write(
                        json.dumps(
                            audit_record(sample, rollout_id, step),
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        + "\n"
                    )
    except OSError:
        logger.warning("Could not save reward audit to %s", path, exc_info=True)
