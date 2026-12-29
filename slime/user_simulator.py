"""Simulator protocol, visible history and optional consultation/chat declarations."""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from previsit.interaction.conclusion_marker import (
    parse_conclusion_marker,
    strip_conclusion_markers,
)
from previsit.interaction.conclusion_tool import parse_conclusion_tool
from previsit.interaction.response_marker import (
    parse_response_marker,
    strip_response_markers,
    visible_assistant_content,
)

SCRIPT_FIELD = "script"
TURN_INDEX_FIELD = "turn_index"
DONE_FIELD = "done"
IMAGE_FIELD = "img"
MARKED_PROTOCOL = {
    "protocol": "scene_action_draft",
    "simulator_protocol": "initialized_patient",
}
FINAL_TURN_INSTRUCTION = (
    "【问诊流程指令】对话轮次即将达到上限。"
    "本轮直接按当前系统提示规定的格式输出总结，结束问诊，不再追问。"
)
DEFAULT_PATIENT_RECORD = (
    "本次为多轮交互流程测试。没有额外患者病历；对于本轮对话中尚未出现的信息，"
    "患者应回答不知道或不确定，不得编造。"
)


@dataclass(frozen=True)
class SimulatorReply:
    content: str | None
    done: bool
    img: str | None = None
    state_info: dict[str, Any] | None = None


def scene_from_consult_mode(value: Any) -> str:
    """Translate the simulator's strict boolean into reward scene names."""
    if type(value) is not bool:
        raise ValueError("simulator in_consult_mode must be boolean")
    return "consult" if value else "chat"


def state_scene(state: dict[str, Any]) -> str:
    turn_state = state.get("turn_state")
    if not isinstance(turn_state, dict):
        raise TypeError("simulator turn_state must be an object")
    return scene_from_consult_mode(turn_state.get("in_consult_mode"))


def simulator_payload(raw: Any) -> dict[str, Any]:
    """Read a direct simulator result or the existing proxy envelope."""
    if not isinstance(raw, dict):
        raise TypeError("simulator response must be an object")
    if "success" in raw:
        if raw["success"] is not True:
            raise ValueError("simulator request was unsuccessful")
        raw = raw.get("result")
    if not isinstance(raw, dict):
        raise TypeError("simulator payload must be an object")
    return raw


def parse_initialization(payload: dict[str, Any]) -> SimulatorReply:
    if type(payload.get("version")) is not int or payload["version"] != 8:
        raise ValueError("marked generation requires simulator state version 8")
    query = payload.get("init_query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("simulator init_query must be nonempty text")
    state_scene(payload)
    if not isinstance(payload.get("vignette"), str) or not payload["vignette"].strip():
        raise ValueError("simulator initialization requires a nonempty vignette")
    return SimulatorReply(content=query, done=False, state_info=deepcopy(payload))


def initial_user_text(prompt: Any) -> str:
    """Read the opening query without dropping image blocks from the actual prompt."""
    if (
        not isinstance(prompt, list)
        or not prompt
        or any(
            not isinstance(message, dict)
            or "role" not in message
            or "content" not in message
            for message in prompt
        )
    ):
        raise TypeError("initialized simulator requires prompt messages")
    if prompt[-1]["role"] != "user" or any(
        message["role"] not in {"system", "developer"} for message in prompt[:-1]
    ):
        raise ValueError("marked prompt requires instructions followed by one user")
    content = prompt[-1]["content"]
    if isinstance(content, list):
        content = "".join(block["text"] for block in content if block["type"] == "text")
    if not isinstance(content, str):
        raise TypeError("marked opening query must contain text")
    return content


def load_dataset_initialization(sample: Any) -> dict[str, Any]:
    """Snapshot the dataset's complete simulator state without rewriting its query."""
    if not isinstance(sample.metadata, dict):
        raise TypeError("marked dataset metadata must contain simulator state")
    initialized = parse_initialization(sample.metadata)
    if initial_user_text(sample.prompt) != initialized.content:
        raise ValueError("marked prompt must end with metadata.init_query")
    turn_state = sample.metadata["turn_state"]
    if type(turn_state.get("turn_index")) is not int or turn_state["turn_index"] != 1:
        raise ValueError("marked dataset must start at simulator turn_index=1")
    if turn_state.get("terminated", False) is not False:
        raise ValueError("marked dataset state must not be terminated")
    return {
        "source": "dataset_metadata",
        "content": initialized.content,
        "in_prompt": True,
        "raw_response": initialized.state_info,
    }


def build_stateful_context(
    messages: list[dict[str, Any]], state_info: dict[str, Any]
) -> dict[str, Any]:
    """Keep visible history separate from the private state and current declaration."""
    history = [{"role": "user", "content": state_info["init_query"]}]
    for record in messages:
        if record["role"] == "assistant":
            history.append({"role": "assistant", "content": record["visible_content"]})
        elif record["role"] == "user" and record.get("inserted"):
            message = {"role": "user", "content": record["content"]}
            if record.get("img"):
                message["img"] = record["img"]
            history.append(message)
    marker = messages[-1]["response_marker"]
    context = {
        "dialogue_history": history,
        "state_info": deepcopy(state_info),
    }
    if marker["error"] is None and marker["scene"] is not None:
        context["agent_declaration"] = {
            "scene": marker["scene"],
            "action": marker["action"],
        }
    return context


def parse_stateful_reply(payload: dict[str, Any]) -> SimulatorReply:
    done = payload.get("terminate_flag")
    if type(done) is not bool:
        raise TypeError("simulator terminate_flag must be boolean")
    state = payload.get("state_info")
    if not isinstance(state, dict):
        raise TypeError("simulator state_info must be an object")
    initialized = parse_initialization(state)
    reward_info = payload.get("reward_info")
    if not isinstance(reward_info, dict):
        raise TypeError("simulator reward_info must be an object")
    if scene_from_consult_mode(reward_info.get("in_consult_mode")) != state_scene(
        state
    ):
        raise ValueError("simulator reward_info must match the returned state scene")
    response = payload.get("response")
    if not isinstance(response, list):
        raise TypeError("simulator response must be a list")
    if done:
        if response or payload.get("img") is not None:
            raise ValueError("terminated simulator reply must not contain user content")
        return SimulatorReply(
            content=None, done=True, state_info=initialized.state_info
        )
    if len(response) != 1 or not isinstance(response[0], dict):
        raise ValueError("simulator response requires one text block")
    block = response[0]
    if block.get("type") != "text":
        raise ValueError("simulator response block must be text")
    # Keep the existing optional image-address continuation for future simulators.
    reply = parse_reply(
        {"done": False, "reply": block.get("text"), "img": payload.get("img")},
        require_done=True,
    )
    return SimulatorReply(reply.content, False, reply.img, initialized.state_info)


def load_script(metadata: dict[str, Any]) -> list[str]:
    settings = metadata.get("agent_interaction", {})
    if not isinstance(settings, dict):
        raise TypeError("extra_info.agent_interaction must be an object")
    script = settings.get(SCRIPT_FIELD)
    if not isinstance(script, list):
        raise TypeError("extra_info.agent_interaction.script must be a list")
    if any(not isinstance(step, str) or step not in {"D", "C"} for step in script):
        raise ValueError("simulator script steps must be D or C")
    return list(script)


def process_marked_turn(turn: dict[str, Any], *, complete: bool = True) -> str | None:
    """Record declarations without deciding whether the script's scene matches."""
    declaration = parse_response_marker(
        visible_assistant_content(turn["parsed_content"])
    )
    turn["response_marker"] = {
        key: value for key, value in declaration.items() if key != "content"
    }
    turn["visible_content"] = (
        strip_response_markers(declaration["content"])
        if declaration["error"]
        else declaration["content"]
    )
    if not complete:
        return None
    if not turn["visible_content"].strip():
        return "empty_assistant_response"
    return None


def process_conclusion_only_turn(
    turn: dict[str, Any], *, complete: bool = True, stop_on_tag: bool = False
) -> str | None:
    """Record the declaration and return the conclusion-tag stop reason when requested."""
    parsed_text = visible_assistant_content(turn["parsed_content"])
    declaration = parse_conclusion_marker(parsed_text)
    turn["response_marker"] = {k: v for k, v in declaration.items() if k != "content"}
    turn["visible_content"] = (
        strip_conclusion_markers(declaration["content"])
        if declaration["error"]
        else declaration["content"]
    )
    if complete and stop_on_tag:
        if re.search(r"\$conclusion\$", parsed_text, re.IGNORECASE | re.ASCII):
            return "invalid_conclusion" if declaration["error"] else "conclusion"
        if declaration["action"] == "conclusion" and declaration["error"] is None:
            return "conclusion"
    if complete and not turn["visible_content"].strip():
        return "empty_assistant_response"
    return None


def process_conclusion_tool_turn(
    turn: dict[str, Any], *, complete: bool = True
) -> str | None:
    declaration = parse_conclusion_tool(turn)
    turn["response_marker"] = {k: v for k, v in declaration.items() if k != "content"}
    turn["visible_content"] = declaration["content"]
    if not complete:
        return None
    if declaration["error"]:
        return declaration["error"]
    return None if turn["visible_content"].strip() else "empty_assistant_response"


def build_simulator_context(
    messages: list[dict[str, Any]],
    *,
    script: list[str] | None = None,
    turn_index: int | None = None,
) -> dict[str, Any]:
    """Derive completed exchanges; omit prompt, tools and the current question."""
    history = []
    for assistant, user in pairwise(messages):
        if user["role"] != "user" or not user.get("inserted"):
            continue
        if (
            assistant["role"] != "assistant"
            or assistant["turn_index"] != user["turn_index"]
        ):
            raise ValueError("inserted simulator reply must follow its assistant turn")
        content = assistant.get("visible_content")
        if content is None:
            content = visible_assistant_content(assistant["parsed_content"])
        history.append({"role": "doctor", "content": content})
        reply = {"role": "patient", "content": user["content"]}
        if user.get(IMAGE_FIELD):
            reply[IMAGE_FIELD] = user[IMAGE_FIELD]
        history.append(reply)
    context: dict[str, Any] = {
        "patient_record": DEFAULT_PATIENT_RECORD,
        "dialogue_history": history,
    }
    if script is not None:
        if type(turn_index) is not int or turn_index < 0:
            raise ValueError("scripted simulator turn_index must be nonnegative")
        context[SCRIPT_FIELD] = list(script)
        context[TURN_INDEX_FIELD] = turn_index
    return context


def parse_reply(payload: dict[str, Any], *, require_done: bool) -> SimulatorReply:
    """Distinguish a terminal signal from an invalid empty user reply."""
    done = payload.get(DONE_FIELD, None if require_done else False)
    if type(done) is not bool:
        raise TypeError("scripted user_simulator response requires boolean done")
    reply = payload.get("reply")
    image = payload.get(IMAGE_FIELD)
    if image is not None:
        if not isinstance(image, str) or not image.strip():
            raise ValueError("user_simulator img must be a nonempty path or URL")
        image = image.strip()
    if done:
        if reply not in (None, "") or image is not None:
            raise ValueError("user_simulator done=true must not contain a reply or img")
        return SimulatorReply(content=None, done=True)
    if reply is None and image is not None:
        reply = ""
    if not isinstance(reply, str):
        raise TypeError("user_simulator reply must be text")
    if not reply.strip() and image is None:
        raise ValueError("user_simulator returned an empty reply without done=true")
    return SimulatorReply(content=reply.strip(), done=False, img=image)
