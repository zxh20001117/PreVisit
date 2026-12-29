from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParsedToolCall:
    name: str | None
    arguments: dict[str, Any] | None
    raw_arguments: Any
    decode_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arguments": self.arguments,
            "decode_error": self.decode_error,
        }


@dataclass(frozen=True)
class ToolCallParseResult:
    content: str
    calls: list[ParsedToolCall] = field(default_factory=list)
    marker_found: bool = False
    parser_error: str | None = None


@dataclass(frozen=True)
class ToolCallFormat:
    name: str
    sglang_parser: str
    markers: tuple[str, ...]

    def create_parser(self, schemas: list[dict[str, Any]], backend=None):
        return ToolCallParser(self, schemas, backend=backend)


_FORMATS = {
    spec.name: spec
    for spec in (
        ToolCallFormat(
            name="deepseekv4",
            sglang_parser="deepseekv4",
            markers=(
                "<｜DSML｜tool_calls>",
                "</｜DSML｜tool_calls>",
                "<｜DSML｜invoke",
                "</｜DSML｜invoke>",
                "<｜DSML｜parameter",
                "</｜DSML｜parameter>",
            ),
        ),
        ToolCallFormat(
            name="qwen3_coder",
            sglang_parser="qwen3_coder",
            markers=(
                "<tool_call>",
                "</tool_call>",
                "<function=",
                "</function>",
                "<parameter=",
                "</parameter>",
            ),
        ),
        ToolCallFormat(
            name="glm47",
            sglang_parser="glm47",
            markers=(
                "<tool_call>",
                "</tool_call>",
                "<arg_key>",
                "</arg_key>",
                "<arg_value>",
                "</arg_value>",
            ),
        ),
    )
}


def get_tool_call_format(name: str) -> ToolCallFormat:
    try:
        return _FORMATS[name]
    except KeyError as exc:
        supported = ", ".join(sorted(_FORMATS))
        raise ValueError(
            f"unsupported tool-call format {name!r}; choose one of: {supported}"
        ) from exc


class ToolCallParser:
    """Normalize an SGLang non-streaming parser into the rollout contract."""

    def __init__(
        self,
        tool_format: ToolCallFormat,
        schemas: list[dict[str, Any]],
        backend=None,
    ) -> None:
        self._format = tool_format
        self._backend = (
            backend
            if backend is not None
            else self._build_backend(tool_format, schemas)
        )

    @staticmethod
    def _build_backend(tool_format: ToolCallFormat, schemas: list[dict[str, Any]]):
        try:
            from sglang.srt.entrypoints.openai.protocol import Tool
            from sglang.srt.function_call.function_call_parser import FunctionCallParser
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "SGLang is required in the rollout worker environment to parse tool calls"
            ) from exc
        tools = [Tool.model_validate(schema) for schema in schemas]
        return FunctionCallParser(tools, tool_format.sglang_parser)

    def parse(self, text: str, *, require_complete: bool = False) -> ToolCallParseResult:
        marker_found = any(marker in text for marker in self._format.markers)
        if require_complete and marker_found:
            markers = self._format.markers
            if any(text.count(markers[i]) != text.count(markers[i + 1])
                   for i in range(0, len(markers), 2)):
                return ToolCallParseResult(
                    content=text, marker_found=True, parser_error="incomplete_tool_call"
                )
        try:
            content, raw_calls = self._backend.parse_non_stream(text)
        except Exception as exc:
            return ToolCallParseResult(
                content=text,
                marker_found=marker_found,
                parser_error=f"{type(exc).__name__}: {exc}",
            )

        calls = [self._normalize_call(call) for call in raw_calls or []]
        if require_complete and calls and marker_found:
            # Some backends discard trailing prose (notably Qwen). Preserve all
            # text outside the native call envelope for strict protocol checks.
            opening, closing = self._format.markers[:2]
            start, end = text.find(opening), text.rfind(closing)
            if start >= 0 and end >= start:
                content = text[:start] + text[end + len(closing):]
        return ToolCallParseResult(
            content=content or "",
            calls=calls,
            marker_found=marker_found,
        )

    @staticmethod
    def _normalize_call(raw_call) -> ParsedToolCall:
        name = getattr(raw_call, "name", None)
        raw_arguments = getattr(raw_call, "parameters", None)
        try:
            if isinstance(raw_arguments, str):
                arguments = json.loads(raw_arguments)
            elif isinstance(raw_arguments, dict):
                arguments = raw_arguments
            else:
                raise TypeError(
                    "tool arguments must be JSON text or object, got "
                    f"{type(raw_arguments).__name__}"
                )
            if not isinstance(arguments, dict):
                raise TypeError(
                    "tool arguments must decode to an object, got "
                    f"{type(arguments).__name__}"
                )
            decode_error = None
        except (TypeError, ValueError) as exc:
            arguments = None
            decode_error = f"{type(exc).__name__}: {exc}"
        return ParsedToolCall(
            name=name,
            arguments=arguments,
            raw_arguments=raw_arguments,
            decode_error=decode_error,
        )
