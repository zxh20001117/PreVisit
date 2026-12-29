"""Batch observability for interaction reward, leaving native rollout logs intact."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .reporting import save_audit
from .routing import REWARD_METADATA_KEY, matches_expected_scene

TAGS = {
    "consult_ask": ("consult", "ask"),
    "consult_conclusion": ("consult", "conclusion"),
    "chat_reply": ("chat", "reply"),
}


def _mean(metrics: dict[str, float], key: str, values: Sequence[float]) -> None:
    if values:
        metrics[key] = float(np.mean(values))


def _p95(metrics: dict[str, float], key: str, values: Sequence[float]) -> None:
    if values:
        metrics[key] = float(np.percentile(values, 95))


def _successful(turn: dict) -> bool:
    return (turn.get("judge_result") or {}).get("judge_status") == "ok"


def _tag_matches_expected(turn: dict) -> bool:
    return matches_expected_scene(turn["declaration"], turn["expected_scene"])


def _tag_metrics(metrics: dict[str, float], turns: list[dict]) -> None:
    _mean(metrics, "tags/overall_accuracy", [_tag_matches_expected(t) for t in turns])
    _mean(
        metrics,
        "tags/format_error_ratio",
        [t["declaration"]["error"] is not None for t in turns],
    )
    for name, (scene, action) in TAGS.items():
        selected = [
            t
            for t in turns
            if t["declaration"]["error"] is None
            and t["declaration"]["scene"] == scene
            and t["declaration"]["action"] == action
        ]
        _mean(
            metrics,
            f"tags/by_declared_tag/{name}/accuracy",
            [_tag_matches_expected(t) for t in selected],
        )


def _question_group_metrics(
    metrics: dict[str, float], prefix: str, turns: list[dict]
) -> None:
    groups = [t["judge_result"]["details"].get("group_scores", {}) for t in turns]
    for name in ("medical", "interaction", "question_value", "gate"):
        _mean(
            metrics,
            f"{prefix}/groups/{name}/mean",
            [scores[name] for scores in groups if scores.get(name) is not None],
        )


def _conclusion_subdimension_metrics(
    metrics: dict[str, float], prefix: str, turns: list[dict]
) -> None:
    assessments = [
        (t.get("judge_result") or {}).get("details", {}).get("assessments", {}).get("F")
        for t in turns
    ]
    dimensions = [
        result["details"].get("subdimensions", {})
        for result in assessments
        if result is not None and result["judge_status"] == "ok"
    ]
    for name in (
        "diagnosis_reasonableness",
        "referral_path_reasonableness",
        "information_coverage",
    ):
        _mean(
            metrics,
            f"{prefix}/dimensions/F/subdimensions/{name}/mean",
            [
                scores[name]["score"]
                for scores in dimensions
                if name in scores and scores[name]["score"] is not None
            ],
        )


def _route_metrics(metrics: dict[str, float], turns: list[dict]) -> None:
    for route in sorted({t["route"] for t in turns if t["route"] is not None}):
        selected = [t for t in turns if t["route"] == route]
        successful = [t for t in selected if _successful(t)]
        dimension_sets = [
            t["judge_result"]["details"].get("dimensions", {}) for t in successful
        ]
        prefix = f"routes/{route}"
        _mean(metrics, f"{prefix}/score_mean", [t["score"] for t in selected])
        _mean(
            metrics,
            f"{prefix}/base_score_mean",
            [t["base_score"] for t in selected if "base_score" in t],
        )
        if route == "consult_question":
            _question_group_metrics(metrics, prefix, successful)
            _mean(
                metrics,
                f"{prefix}/weight_mean",
                [t["reward_weight"] for t in selected if "reward_weight" in t],
            )
        for dimension in sorted({name for values in dimension_sets for name in values}):
            values = [
                values[dimension]["score"]
                for values in dimension_sets
                if dimension in values
            ]
            scored = [value for value in values if value is not None]
            key = f"{prefix}/dimensions/{dimension}"
            _mean(metrics, f"{key}/mean", scored)
        if route == "consult_result":
            _conclusion_subdimension_metrics(metrics, prefix, selected)
            stages = [
                t["judge_result"]["details"].get("stages", {})
                for t in selected
                if t.get("judge_result") is not None
            ]
            gates = [result["timing"] for result in stages if "timing" in result]
            _mean(
                metrics,
                f"{prefix}/timing/eligible_ratio",
                [
                    gate["details"]["eligible"]
                    for gate in gates
                    if gate["judge_status"] == "ok"
                ],
            )
            for stage in ("timing", "pfc"):
                _p95(
                    metrics,
                    f"{prefix}/{stage}/latency_p95",
                    [
                        result[stage]["duration_seconds"]
                        for result in stages
                        if stage in result
                        and result[stage].get("duration_seconds") is not None
                    ],
                )


def collect_reward_metrics(samples: list[Any]) -> dict[str, float]:
    """Split incompatible versions, reward modes and response protocols."""
    groups: dict[tuple[str, str, str], list[Any]] = {}
    for sample in samples:
        record = sample.metadata.get(REWARD_METADATA_KEY)
        if record is not None:
            identity = (
                record.get("reward_version", "consultation"),
                record.get("reward_mode", "ppo"),
                record.get("response_protocol", "scene_action"),
            )
            groups.setdefault(identity, []).append(sample)
    if len(groups) <= 1:
        return _collect_metrics(samples)
    # Add only varying axes, preserving the established version-only prefixes.
    axes = ("versions", "modes", "protocols")
    varying = [len({identity[i] for identity in groups}) > 1 for i in range(3)]
    metrics = {}
    for identity, selected in groups.items():
        prefix = "interaction_reward/" + "".join(
            f"{axis}/{value}/"
            for axis, value, split in zip(axes, identity, varying, strict=True)
            if split
        )
        metrics.update(
            (key.replace("interaction_reward/", prefix, 1), value)
            for key, value in _collect_metrics(selected).items()
        )
    return metrics


def _conclusion_metrics(metrics: dict[str, float], records: list[dict]) -> None:
    _mean(
        metrics,
        "conclusions/emitted_trajectory_ratio",
        [
            any(
                t["declaration"]["error"] is None
                and t["declaration"]["scene"] == "consult"
                and t["declaration"]["action"] == "conclusion"
                for t in record["turns"]
            )
            for record in records
        ],
    )


def _grpo_metrics(metrics: dict[str, float], records: list[dict]) -> None:
    summaries = [
        r["trajectory_reward"]
        for r in records
        if r.get("trajectory_reward") is not None
    ]
    _mean(metrics, "grpo/score_mean", [r["score"] for r in summaries])
    _mean(
        metrics,
        "grpo/missing_conclusion_ratio",
        [r["missing_conclusion"] for r in summaries if "missing_conclusion" in r],
    )
    names = dict.fromkeys(name for r in summaries for name in r["components"])
    for name in names:
        components = [r["components"][name] for r in summaries if name in r["components"]]
        prefix = f"grpo/components/{name}"
        # Conclusion quality describes only trajectories that emitted conclusions.
        # Keep observed zero scores; reward aggregation still retains missing zeros.
        _mean(
            metrics,
            f"{prefix}/score_mean",
            [
                c["score"] for c in components
                if c["active"] and (name != "conclusion" or c["count"] > 0)
            ],
        )
        _mean(
            metrics,
            f"{prefix}/observed_score_mean",
            [c["mean_score"] for c in components if c["mean_score"] is not None],
        )
        _mean(metrics, f"{prefix}/presence_ratio", [c["count"] > 0 for c in components])
        _mean(metrics, f"{prefix}/missing_ratio", [c["count"] == 0 for c in components])
    assessments = [
        r["k_coverage_assessment"]
        for r in summaries
        if r.get("k_coverage_assessment") is not None
    ]
    _mean(
        metrics,
        "grpo/k_coverage/judge_score_mean",
        [r["score"] for r in assessments if r["judge_status"] == "ok"],
    )
    _mean(
        metrics,
        "grpo/k_coverage/fallback_ratio",
        [r["judge_status"].endswith("_fallback") for r in assessments],
    )
    _p95(
        metrics,
        "grpo/k_coverage/latency_p95",
        [
            r["duration_seconds"]
            for r in assessments
            if r.get("duration_seconds") is not None
        ],
    )


def _collect_metrics(samples: list[Any]) -> dict[str, float]:
    """Summarize selected training rollouts, not all generated/filter candidates.

    Trajectory means weight each nonempty trajectory equally; turn means pool
    all scored turns. Actual rewards include fallback scores; dimensions do not.
    Tags check only supervised scene/protocol, not ask/conclusion appropriateness.
    Missing populations/timing are omitted, not reported as artificial zeros.
    """
    records = [
        s.metadata[REWARD_METADATA_KEY]
        for s in samples
        if REWARD_METADATA_KEY in s.metadata
    ]
    turns = [turn for record in records for turn in record["turns"]]
    metrics: dict[str, float] = {}
    nonempty = [record for record in records if record["scores"]]
    _mean(
        metrics,
        "trajectory_mean_score",
        [float(np.mean(r["scores"])) for r in nonempty],
    )
    _mean(metrics, "turn_mean_score", [turn["score"] for turn in turns])
    _mean(
        metrics,
        "base_turn_mean_score",
        [turn["base_score"] for turn in turns if "base_score" in turn],
    )
    _mean(
        metrics,
        "base_trajectory_mean_score",
        [
            float(np.mean([t["base_score"] for t in record["turns"]]))
            for record in nonempty
            if all("base_score" in t for t in record["turns"])
        ],
    )
    conclusion_only = (
        bool(records)
        and records[0].get("response_protocol", "scene_action") in {"conclusion_only", "conclusion_tool"}
    )
    grpo = bool(records) and records[0].get("reward_mode") == "grpo"
    if conclusion_only:
        _mean(
            metrics,
            "tool_calls/format_error_ratio"
            if records[0].get("response_protocol") == "conclusion_tool"
            else "markers/format_error_ratio",
            [t["declaration"]["error"] is not None for t in turns],
        )
    else:
        _tag_metrics(metrics, turns)
    if conclusion_only or grpo:
        _conclusion_metrics(metrics, records)
    if grpo:
        _grpo_metrics(metrics, records)
    _route_metrics(metrics, turns)
    _service_metrics(metrics, turns, records, samples)
    return {f"interaction_reward/{key}": value for key, value in metrics.items()}


def _service_metrics(
    metrics: dict[str, float],
    turns: list[dict],
    records: list[dict],
    samples: list[Any],
) -> None:
    judged = [t["judge_result"] for t in turns if t.get("judge_result") is not None]
    _p95(
        metrics,
        "services/reward/turn_latency_p95",
        [
            result["duration_seconds"]
            for result in judged
            if result.get("duration_seconds") is not None
        ],
    )
    _p95(
        metrics,
        "services/reward/sample_latency_p95",
        [
            record["rm_duration_seconds"]
            for record in records
            if record.get("rm_duration_seconds") is not None
        ],
    )
    simulator_calls = {"init": [], "simulate": []}
    for sample in samples:
        trajectory = sample.metadata.get("toolcall_trajectory", {})
        initialization = trajectory.get("initialization")
        if initialization is not None:
            simulator_calls["init"].append(initialization)
        simulator_calls["simulate"].extend(
            record
            for record in trajectory.get("messages", [])
            if record.get("name") == "user_simulator"
        )
    # Include every recorded logical call, even failed or terminal responses.
    for operation, calls in simulator_calls.items():
        _p95(
            metrics,
            f"services/simulator/{operation}/latency_p95",
            [
                call["duration_ms"] / 1000
                for call in calls
                if call.get("duration_ms") is not None
            ],
        )


def log_rollout_metrics(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    """Merge reward curves and leave the selected framework's logging enabled."""
    del rollout_time
    if args.load_debug_rollout_data:
        return False
    from previsit.slime._framework import FRAMEWORK

    if FRAMEWORK == "miles":
        from miles.utils.metric_utils import compute_rollout_step
        from miles.utils.tracking_utils import tracking

    else:
        from slime.observability import logging_utils as tracking
        from slime.observability.metric_utils import compute_rollout_step

    metrics = collect_reward_metrics(samples)
    step = compute_rollout_step(args, rollout_id)
    if FRAMEWORK == "miles":
        tracking.define_step_key_metric_group("interaction_reward", "rollout/step")
    if rollout_extra_metrics is not None:
        rollout_extra_metrics.update(metrics)
    else:
        tracking.log(args, {**metrics, "rollout/step": step}, step_key="rollout/step")
    if getattr(args, "save", None):
        save_audit(samples, args.save, rollout_id, step)
    return False
