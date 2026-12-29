from __future__ import annotations

import asyncio
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from previsit.api_proxy.client import ToolProxyClient
from previsit.slime.user_simulator import (
    SCRIPT_FIELD,
    SimulatorReply,
    parse_initialization,
    parse_reply,
    parse_stateful_reply,
    simulator_payload,
)

def _error_message(result: dict[str, Any]) -> str:
    payload = result.get("result") if isinstance(result.get("result"), dict) else {}
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    return str(
        result.get("error")
        or result.get("message")
        or payload.get("message")
        or data.get("errorMsg")
        or "tool call failed"
    )


def _format_user_simulator(
    result: dict[str, Any], *, require_done: bool, stateful: bool = False
) -> SimulatorReply | None:
    if not result.get("success"):
        return None
    if result.get("result_is_user_turn") is not True:
        raise TypeError("proxy did not mark user_simulator result as a user turn")
    payload = result.get("result")
    if not isinstance(payload, dict):
        raise TypeError("user_simulator result must be an object")
    return (
        parse_stateful_reply(payload)
        if stateful
        else parse_reply(payload, require_done=require_done)
    )


def _episode_initialization(state: dict[str, Any]) -> dict[str, Any]:
    """Compare simulator snapshots using only the simulator's known legacy defaults."""
    fixed = {key: value for key, value in state.items() if key != "turn_state"}
    config = fixed.get("config")
    if isinstance(config, dict):
        config = deepcopy(config)
        config.setdefault(
            "realism",
            {
                "enabled": False,
                "topic_shift_probability": None,
                "asr_error_probability": None,
                "style_reference_probability": None,
            },
        )
        data = config.get("data")
        if isinstance(data, dict):
            data.setdefault("profiles", None)
        behavior = config.get("behavior")
        if isinstance(behavior, dict):
            behavior.setdefault("profile_topics", [])
            when_asked = behavior.get("when_asked")
            if isinstance(when_asked, dict):
                for scene in ("in_consult", "outside_consult"):
                    actions = when_asked.get(scene)
                    if isinstance(actions, dict):
                        actions.setdefault("refuse", 0.0)
                        actions.setdefault("non_answer", 0.0)
        fixed["config"] = config
    return fixed


@dataclass(frozen=True)
class ToolExecution:
    model_tool_name: str
    proxy_tool_name: str
    arguments: dict[str, Any]
    observation: dict[str, Any] | None
    success: bool
    duration_ms: int
    error: str | None = None
    continuation_role: str = "observation"
    user_content: str | None = None
    raw_response: dict[str, Any] | None = None
    done: bool = False
    user_image: str | None = None
    state_info: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        """Create an environment event; content is filled only after insertion."""
        record = {
            "role": "user" if self.continuation_role == "user" else "tool",
            "name": self.model_tool_name,
            "content": "",
            "inserted": False,
            "proxy_tool_name": self.proxy_tool_name,
            "arguments": self.arguments,
            "success": self.success,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "raw_response": self.raw_response,
        }
        if self.continuation_role == "user":
            record["done"] = self.done
            if self.user_image is not None:
                record["img"] = self.user_image
        return record


class ToolExecutor:
    def __init__(self, client: ToolProxyClient | None = None) -> None:
        self._client = client or ToolProxyClient()

    async def initialize_user(self, context: dict[str, Any]) -> ToolExecution:
        """Initialize through the shared proxy; retain the complete private state."""
        started = time.monotonic()
        result = None
        reply = None
        error = None
        try:
            result = await asyncio.to_thread(
                self._client.call, "user_simulator_init", {}, context
            )
            reply = parse_initialization(simulator_payload(result))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        return ToolExecution(
            model_tool_name="user_simulator_init",
            proxy_tool_name="user_simulator_init",
            arguments={},
            observation=None,
            success=reply is not None,
            duration_ms=int((time.monotonic() - started) * 1000),
            error=error,
            continuation_role="user",
            user_content=reply.content if reply else None,
            raw_response=result,
            state_info=reply.state_info if reply else None,
        )

    async def simulate_user(
        self,
        assistant_content: str,
        context: dict[str, Any],
    ) -> ToolExecution:
        arguments = {
            "question_type": "text",
            "question_content": assistant_content,
        }
        started = time.monotonic()
        user_content: str | None = None
        result: dict[str, Any] | None = None
        done = False
        user_image = None
        state_info = None
        try:
            result = await asyncio.to_thread(
                self._client.call,
                "user_simulator",
                arguments,
                context,
            )
            reply = _format_user_simulator(
                result,
                require_done=SCRIPT_FIELD in context,
                stateful="state_info" in context,
            )
            success = reply is not None
            if reply is not None:
                user_content, done, user_image = reply.content, reply.done, reply.img
                state_info = reply.state_info
                if "state_info" in context:
                    fixed = _episode_initialization(state_info)
                    previous = _episode_initialization(context["state_info"])
                    if fixed != previous:
                        raise ValueError("simulator changed the episode initialization")
            error = None if success else _error_message(result)
        except Exception as exc:
            success = False
            error = f"{type(exc).__name__}: {exc}"

        return ToolExecution(
            model_tool_name="user_simulator",
            proxy_tool_name="user_simulator",
            arguments=arguments,
            observation=None,
            success=success,
            duration_ms=int((time.monotonic() - started) * 1000),
            error=error,
            continuation_role="user",
            user_content=user_content,
            raw_response=result,
            done=done,
            user_image=user_image,
            state_info=state_info,
        )
