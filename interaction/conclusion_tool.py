"""Interpret normalized native tool calls without rewriting sampled output."""

from previsit.interaction.conclusion_marker import parse_conclusion_marker
from previsit.interaction.response_marker import visible_assistant_content
from previsit.tooling.schema import ToolSchemaError, ToolSchemaRegistry

CONCLUSION_TOOL = "conclusion_tool"


def parse_conclusion_tool(record):
    content = visible_assistant_content(record.get("parsed_content", record["content"]))
    result = {"marker": None, "scene": None, "action": None, "content": content, "error": None}
    calls = record.get("tool_calls") or []
    if record.get("finish_reason") in {"length", "abort"}:
        result["error"] = "incomplete_assistant_turn"
    elif record.get("parser_error"):
        result["error"] = "tool_call_parse_error"
    elif len(calls) > 1:
        result["error"] = "multiple_tool_calls"
    elif not calls:
        legacy = parse_conclusion_marker(content)
        if record.get("marker_found"):
            result["error"] = "malformed_tool_call"
        elif legacy["marker"] or legacy["error"]:
            result["error"] = "unexpected_marker"
    elif content.strip():
        result["error"] = "unexpected_tool_content"
    else:
        call = calls[0]
        if call.get("decode_error"):
            result["error"] = "invalid_tool_arguments"
        else:
            try:
                arguments = ToolSchemaRegistry.for_conclusion().validate_arguments(
                    call.get("name"), call.get("arguments")
                )
            except ToolSchemaError:
                result["error"] = "tool_schema_validation_error"
            else:
                body = arguments["content"]
                result.update(
                    marker="conclusion", scene="consult", action="conclusion",
                    content=body,
                )
    return result
