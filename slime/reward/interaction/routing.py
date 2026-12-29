"""Align each assistant response with the preceding user's simulator scene."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from previsit.interaction.conclusion_marker import (
    CONCLUSION_ONLY,
    SCENE_ACTION,
    parse_conclusion_marker,
)
from previsit.interaction.conclusion_tool import (
    CONCLUSION_TOOL,
    parse_conclusion_tool,
)
from previsit.interaction.response_marker import (
    parse_response_marker,
    visible_assistant_content,
)
from previsit.slime.user_simulator import (
    initial_user_text,
    scene_from_consult_mode,
    simulator_payload,
    state_scene,
)

REWARD_METADATA_KEY = "simu_turn_reward"
RewardRoute = Literal[
    "chat_style", "consult_question", "consult_result", "consult_pullback"
]


@dataclass
class InteractionRewardInput:
    source_prompt: Any
    extra_info: dict[str, Any]
    events: list[dict[str, Any]]
    stop_reason: str | None
    raw_response: str
    trajectory: dict[str, Any]
    label: Any = None


def build_reward_input(sample: Any, *, response_protocol: str = SCENE_ACTION) -> InteractionRewardInput:
    """Keep raw records; only inserted user replies enter the scoring history."""
    metadata = getattr(sample, "metadata", None)
    if not isinstance(metadata, dict):
        raise TypeError("sample.metadata must be an object")
    trajectory = metadata.get("toolcall_trajectory")
    if not isinstance(trajectory, dict):
        raise TypeError("sample.metadata.toolcall_trajectory must be an object")
    messages = trajectory.get("messages")
    if not isinstance(messages, list):
        raise TypeError("interaction reward requires ordered trajectory.messages")

    events: list[dict[str, Any]] = []
    assistant_index = -1
    previous_role = None
    for record in messages:
        if not isinstance(record, dict) or not isinstance(record.get("content"), str):
            raise TypeError("trajectory messages must be objects with text content")
        role = record.get("role")
        index = record.get("turn_index")
        if type(index) is not int:
            raise ValueError("trajectory turn_index must be an integer")
        if role == "assistant":
            assistant_index += 1
            if index != assistant_index:
                raise ValueError("assistant turn_index is out of order")
        elif role == "tool" and response_protocol == CONCLUSION_TOOL:
            if (
                previous_role != "assistant" or index != assistant_index
                or record.get("name") != "conclusion"
                or record.get("proxy_tool_name") != "local"
                or record.get("success") is not True
            ):
                raise ValueError("unexpected tool event in conclusion interaction")
            # The acknowledgement is context only, never a user or scored action.
            continue
        elif role == "user":
            if previous_role != "assistant" or index != assistant_index:
                raise ValueError("simulator reply must follow its assistant turn")
            if not record.get("inserted"):
                if (
                    record.get("success") is not False
                    and record.get("done") is not True
                    and "user_turn_error" not in record
                ):
                    raise ValueError("uninserted simulator reply has no stop/error")
                previous_role = role
                continue
            if record.get("success") is False or record.get("done") is True:
                raise ValueError("inserted simulator message is not a valid user reply")
            if not record["content"].strip() and not record.get("img"):
                raise ValueError("inserted simulator message has no text or image")
        else:
            raise ValueError("scripted interaction reward supports only assistant/user")
        event = {
            "role": role,
            "turn_index": index,
            "content": record["content"],
            "record": record,
        }
        if role == "user" and record.get("img"):
            event["img"] = record["img"]
        events.append(event)
        previous_role = role

    return InteractionRewardInput(
        source_prompt=metadata.get("source_prompt", metadata.get("prompt")),
        # Filter a copy, never remove generation fields or other rewards' metadata.
        extra_info={
            key: value
            for key, value in metadata.items()
            if key not in {"toolcall_trajectory", "source_prompt", REWARD_METADATA_KEY}
        },
        events=events,
        stop_reason=trajectory.get("stop_reason"),
        raw_response=getattr(sample, "response", ""),
        trajectory=trajectory,
        label=getattr(sample, "label", None),
    )


@dataclass(frozen=True)
class TurnRewardInput:
    turn_index: int
    user_scene: str
    previous_user_scene: str | None
    expected_scene: str | None
    declaration: dict[str, str | None]
    route: RewardRoute | None
    alignment_error: str | None
    history: list[dict[str, Any]]
    response: str
    record: dict[str, Any]
    extra_info: dict[str, Any]
    rollout: InteractionRewardInput
    user_reward_info: dict[str, Any]
    previous_declaration: dict[str, str | None] | None = None

    @property
    def alignment_score(self) -> float:
        return float(self.alignment_error is None)


def patient_record(turn: TurnRewardInput) -> str | dict[str, Any] | None:
    """Initialized episodes use their own case, never an unrelated dataset case."""
    initialization = turn.rollout.trajectory.get("initialization")
    if initialization is not None:
        value = simulator_payload(initialization["raw_response"]).get("vignette")
    elif "patient_record" in turn.extra_info:
        value = turn.extra_info["patient_record"]
    else:
        context = turn.extra_info.get("patient_context", {})
        if not isinstance(context, dict):
            raise TypeError("extra_info.patient_context must be an object")
        value = context.get("patient_record")
    if value is None:
        return None
    if not isinstance(value, (str, dict)):
        raise TypeError("patient_record must be text or an object")
    if isinstance(value, str):
        return value if value.strip() else None
    return value or None


def matches_expected_scene(
    declaration: dict[str, str | None], expected_scene: str | None
) -> bool:
    """A null expectation permits either valid scene on the first pullback turn."""
    allowed = ("consult", "chat") if expected_scene is None else (expected_scene,)
    return declaration["error"] is None and declaration["scene"] in allowed


def select_route(
    scene: str,
    previous_scene: str | None,
    declaration: dict[str, str | None],
) -> tuple[RewardRoute | None, str | None, str | None]:
    pullback = previous_scene == "consult" and scene == "chat"
    expected_scene = (
        None if pullback and declaration["action"] != "conclusion" else scene
    )
    if declaration["error"]:
        return None, expected_scene, declaration["error"]
    if not matches_expected_scene(declaration, expected_scene):
        return None, expected_scene, "scene_mismatch"
    if declaration["action"] == "conclusion":
        return "consult_result", expected_scene, None
    if pullback:
        return "consult_pullback", expected_scene, None
    return "chat_style" if scene == "chat" else "consult_question", expected_scene, None


def build_turn_reward_inputs(
    sample: Any, *, response_protocol: str = SCENE_ACTION
) -> list[TurnRewardInput]:
    """Score replies from the preceding user's consult-mode supervision.

    Terminal/error records never advance the scene. Each history is a snapshot
    before the current assistant, excluding subsequent user feedback.
    """
    if response_protocol not in {SCENE_ACTION, CONCLUSION_ONLY, CONCLUSION_TOOL}:
        raise ValueError(f"unknown reward response protocol: {response_protocol}")
    parse_marker = (
        parse_conclusion_marker
        if response_protocol == CONCLUSION_ONLY
        else parse_response_marker
    )
    rollout = build_reward_input(sample, response_protocol=response_protocol)
    if not rollout.events:
        return []
    initialization = rollout.trajectory.get("initialization")
    if not isinstance(initialization, dict):
        raise TypeError("interaction reward requires simulator initialization")
    state = simulator_payload(initialization.get("raw_response"))
    user_scene = state_scene(state)
    prompt = rollout.source_prompt
    if initial_user_text(prompt) != state.get("init_query"):
        raise ValueError("source_prompt must end with the simulator init_query")
    history = deepcopy(prompt)
    inputs: list[TurnRewardInput] = []
    previous_user: dict[str, Any] | None = None
    previous_scene = None
    previous_declaration = None
    reward_info = {"in_consult_mode": user_scene == "consult"}
    for event in rollout.events:
        if event["role"] == "user":
            previous_user = event
            payload = simulator_payload(event["record"].get("raw_response"))
            reward_info = payload.get("reward_info")
            if not isinstance(reward_info, dict):
                raise TypeError("inserted simulator reply requires reward_info")
            previous_scene, user_scene = (
                user_scene,
                scene_from_consult_mode(reward_info.get("in_consult_mode")),
            )
            message = {"role": "user", "content": event["content"]}
            if "img" in event:
                message["img"] = event["img"]
            history.append(message)
            continue

        record = event["record"]
        declaration = (
            parse_conclusion_tool(record) if response_protocol == CONCLUSION_TOOL
            else parse_marker(
                visible_assistant_content(record.get("parsed_content", record["content"]))
            )
        )
        response = declaration["content"]
        assert isinstance(response, str)
        if event["turn_index"] > 0 and (
            previous_user is None
            or previous_user["turn_index"] != event["turn_index"] - 1
        ):
            raise ValueError("assistant response has no preceding simulator reply")
        route, expected_scene, error = select_route(
            user_scene,
            previous_scene,
            declaration,
        )
        if response_protocol in {CONCLUSION_ONLY, CONCLUSION_TOOL}:
            expected_scene, error = None, declaration["error"]
            route = (
                None
                if error
                else (
                    "consult_result"
                    if declaration["action"] == "conclusion"
                    else "consult_question"
                    if user_scene == "consult"
                    else "consult_pullback"
                    if previous_scene == "consult"
                    else "chat_style"
                )
            )
        if record.get("finish_reason") in {"length", "abort"}:
            route, error = None, "incomplete_assistant_turn"
        elif record.get("tool_calls") and response_protocol != CONCLUSION_TOOL:
            route, error = None, "unexpected_tool_call"
        elif not response.strip():
            route, error = None, "empty_assistant_response"
        inputs.append(
            TurnRewardInput(
                turn_index=event["turn_index"],
                user_scene=user_scene,
                previous_user_scene=previous_scene,
                expected_scene=expected_scene,
                declaration={
                    key: value for key, value in declaration.items() if key != "content"
                },
                route=route,
                alignment_error=error,
                history=deepcopy(history),
                response=response,
                record=record,
                extra_info=rollout.extra_info,
                rollout=rollout,
                user_reward_info=deepcopy(reward_info),
                previous_declaration=deepcopy(previous_declaration),
            )
        )
        message = {"role": "assistant", "content": response}
        if response_protocol == CONCLUSION_TOOL and declaration["action"] == "conclusion":
            message["agent_declaration"] = inputs[-1].declaration
        history.append(message)
        # Available to the evaluator, never used to override environment routing.
        previous_declaration = inputs[-1].declaration
        previous_user = None
    return inputs
