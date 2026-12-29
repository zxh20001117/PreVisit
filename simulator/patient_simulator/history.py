"""Extract patient-visible text before validating/counting conversation turns."""

from collections.abc import Mapping


def visible_history(history, *, require_final_assistant=False):
    if not isinstance(history, list) or any(not isinstance(turn, dict) for turn in history):
        raise ValueError("dialogue_history must be a list of role/content dictionaries")
    visible = []
    pending_tool = False
    for turn in history:
        role = turn.get("role")
        if not isinstance(role, str):
            raise ValueError("Unsupported history role")
        if role in {"system", "developer"}:
            continue
        if role in {"tool", "function"} or (
            role == "assistant" and (turn.get("tool_calls") or turn.get("function_call"))
        ):
            pending_tool = True
            continue
        if role not in {"user", "assistant"}:
            raise ValueError("Unsupported history role")
        content = turn.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("visible dialogue content must be nonblank text")
        if pending_tool and role == "user":
            raise ValueError("tool rounds need a final visible assistant reply before the next user")
        pending_tool = False
        visible.append({"role": role, "content": content})
    if require_final_assistant and (pending_tool or not visible or visible[-1]["role"] != "assistant"):
        raise ValueError("wait for the final visible assistant reply after tool calls")
    return visible


def normalize_simulation_input(value):
    if not isinstance(value, Mapping):
        return value
    data = dict(value)
    history = visible_history(data.get("dialogue_history"), require_final_assistant=True)
    if history[-1]["content"] != data.get("agent_utterance"):
        raise ValueError("agent_utterance must equal the final visible assistant message")
    # Multiple visible fragments from one doctor turn form one conversation turn.
    merged = []
    for turn in history:
        if merged and turn["role"] == "assistant" and merged[-1]["role"] == "assistant":
            merged[-1]["content"] += "\n" + turn["content"]
        else:
            merged.append(dict(turn))
    data["dialogue_history"] = merged
    data["agent_utterance"] = merged[-1]["content"]
    return data
