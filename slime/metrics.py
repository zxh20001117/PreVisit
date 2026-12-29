"""Reward-independent rollout statistics and native logging hooks."""

from __future__ import annotations

import importlib
from statistics import fmean
from typing import Any

from previsit.interaction.conclusion_marker import CONCLUSION_ONLY
from previsit.interaction.conclusion_tool import CONCLUSION_TOOL

from .trajectory_export import save_trajectory_data
from .user_simulator import MARKED_PROTOCOL, scene_from_consult_mode, simulator_payload


def _scene_turn_counts(trajectory: dict[str, Any]) -> dict[str, int]:
    interaction = trajectory.get("interaction")
    if isinstance(interaction, dict) and interaction.get("protocol") in {CONCLUSION_ONLY, CONCLUSION_TOOL}:
        return _untagged_scene_turn_counts(trajectory)
    marked = (
        isinstance(interaction, dict)
        and interaction.get("protocol") == MARKED_PROTOCOL["protocol"]
    )
    declarations, simulator_scenes = [], []
    for message in trajectory["messages"]:
        if message["role"] == "assistant":
            marker = message.get("response_marker")
            if isinstance(marker, dict):
                declarations.append(marker)
        elif message["role"] == "user" and message.get("inserted"):
            try:
                payload = simulator_payload(message.get("raw_response"))
                reward_info = payload.get("reward_info")
                if isinstance(reward_info, dict):
                    simulator_scenes.append(
                        scene_from_consult_mode(reward_info.get("in_consult_mode"))
                    )
            except (TypeError, ValueError):
                continue
    counts = {}
    for scene in ("consult", "chat"):
        if marked or declarations:
            counts[f"agent/{scene}_turns/mean"] = sum(
                marker.get("error") is None and marker.get("scene") == scene
                for marker in declarations
            )
        if marked or simulator_scenes:
            counts[f"simulator/{scene}_turns/mean"] = simulator_scenes.count(scene)
    return counts


def _untagged_scene_turn_counts(trajectory: dict[str, Any]) -> dict[str, int]:
    """Count environment scenes, without inventing Agent scene declarations."""
    counts = {
        "agent/conclusion_turns/mean": 0,
        "simulator/consult_turns/mean": 0,
        "simulator/chat_turns/mean": 0,
    }
    scene = None
    initialization = trajectory.get("initialization")
    if initialization is not None:
        payload = simulator_payload(initialization.get("raw_response"))
        scene = scene_from_consult_mode(payload["turn_state"]["in_consult_mode"])
        counts.update(
            {
                "environment/consult_agent_turns/mean": 0,
                "environment/chat_agent_turns/mean": 0,
            }
        )
    for message in trajectory["messages"]:
        if message["role"] == "assistant":
            if scene is not None:
                counts[f"environment/{scene}_agent_turns/mean"] += 1
            marker = message.get("response_marker") or {}
            if marker.get("error") is None and marker.get("action") == "conclusion":
                counts["agent/conclusion_turns/mean"] += 1
        elif message["role"] == "user" and message.get("inserted"):
            try:
                payload = simulator_payload(message.get("raw_response"))
                scene = scene_from_consult_mode(
                    payload["reward_info"]["in_consult_mode"]
                )
            except (KeyError, TypeError, ValueError):
                continue
            counts[f"simulator/{scene}_turns/mean"] += 1
            counts.setdefault("environment/consult_agent_turns/mean", 0)
            counts.setdefault("environment/chat_agent_turns/mean", 0)
    return counts


def collect_rollout_metrics(samples: list[Any]) -> dict[str, float]:
    """Count generated replies; omit input prompts and uninserted environment events."""
    assistant_turns, user_turns = [], []
    scene_counts: dict[str, list[int]] = {}
    for sample in samples:
        trajectory = (sample.metadata or {}).get("toolcall_trajectory")
        if trajectory is None or "messages" not in trajectory:
            continue
        messages = trajectory["messages"]
        assistant_turns.append(sum(m["role"] == "assistant" for m in messages))
        user_turns.append(
            sum(m["role"] == "user" and bool(m.get("inserted")) for m in messages)
        )
        for key, count in _scene_turn_counts(trajectory).items():
            scene_counts.setdefault(key, []).append(count)
    if not assistant_turns:
        return {}
    return {
        "assistant_turns/mean": fmean(assistant_turns),
        "user_turns/mean": fmean(user_turns),
        **{key: fmean(counts) for key, counts in scene_counts.items()},
    }


def _log_metrics(args, rollout_id, metrics, extra_metrics, *, evaluation=False):
    if not metrics:
        return
    if extra_metrics is not None:
        extra_metrics.update(metrics)
        return
    from ._framework import FRAMEWORK

    native = importlib.import_module(
        "miles.ray.rollout.metrics"
        if FRAMEWORK == "miles"
        else "slime.observability.rollout_metrics"
    )
    tracking = native.tracking if FRAMEWORK == "miles" else native.logging_utils
    step_key = "eval/step" if evaluation else "rollout/step"
    tracking.log(
        args,
        {**metrics, step_key: native.compute_rollout_step(args, rollout_id)},
        step_key=step_key,
    )


def log_rollout_metrics(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    """Training hook usable with any RM; leave native rollout logging enabled."""
    del rollout_time
    save_trajectory_data(args, samples, rollout_id)
    if args.load_debug_rollout_data:
        return False
    metrics = {f"rollout/{k}": v for k, v in collect_rollout_metrics(samples).items()}
    _log_metrics(args, rollout_id, metrics, rollout_extra_metrics)
    return False


def log_interaction_rollout_metrics(
    rollout_id, args, samples, rollout_extra_metrics, rollout_time
):
    """Compose generation statistics with the existing interaction reward hook."""
    from .reward.interaction import metrics as reward_metrics

    log_rollout_metrics(rollout_id, args, samples, rollout_extra_metrics, rollout_time)
    reward_metrics.log_rollout_metrics(
        rollout_id, args, samples, rollout_extra_metrics, rollout_time
    )
    return False


def log_eval_rollout_metrics(rollout_id, args, data, extra_metrics):
    """Evaluation hook: keep dataset populations separate, without invoking RM."""
    samples, datasets = [], []
    for name, result in data.items():
        entries = result.get("samples") or []
        samples.extend(entries)
        datasets.extend([name] * len(entries))
    save_trajectory_data(args, samples, rollout_id, evaluation=True, datasets=datasets)
    metrics = {}
    for name, result in data.items():
        metrics.update(
            {
                f"eval/{name}/{k}": v
                for k, v in collect_rollout_metrics(result.get("samples") or []).items()
            }
        )
    _log_metrics(args, rollout_id, metrics, extra_metrics, evaluation=True)
    return False
