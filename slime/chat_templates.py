from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from previsit.slime.tool_formats import ToolCallFormat, get_tool_call_format

_FORMAT_TEMPLATE_FAMILIES = {
    "deepseekv4": "deepseek_v4_chat",
    "qwen3_coder": "qwen_im_chat",
    "glm47": "glm_chat",
}


@dataclass(frozen=True)
class RenderedPrompt:
    text: str
    token_ids: list[int]
    thinking_mode: str
    assistant_prefix: str


def ensure_chat_template(tokenizer, checkpoint: str) -> None:
    """Load the checkpoint's template when the tokenizer did not include it."""
    if getattr(tokenizer, "chat_template", None):
        return
    template_path = Path(checkpoint) / "chat_template.jinja"
    if not template_path.is_file():
        raise FileNotFoundError(
            "tokenizer has no chat_template and fallback file does not exist: "
            f"{template_path}"
        )
    tokenizer.chat_template = template_path.read_text(encoding="utf-8")


def _safe_compact_json(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("'", "\\u0027")
    )


def _template_kwargs(kwargs) -> dict[str, Any]:
    values = dict(kwargs or {})
    for reserved in ("tools", "tokenize", "add_generation_prompt", "return_dict"):
        values.pop(reserved, None)
    return values


class ChatTemplateAdapter:
    family: str
    tool_call_format_name: str
    user_role_token: str | None = None
    tool_role_token: str | None = None

    def render_prompt(
        self,
        tokenizer,
        messages,
        schemas: list[dict[str, Any]] | None,
        kwargs,
        tool_format: ToolCallFormat | None,
    ) -> RenderedPrompt:
        expected_family = (
            _FORMAT_TEMPLATE_FAMILIES[tool_format.name] if tool_format else None
        )
        if expected_family is not None and expected_family != self.family:
            raise ValueError(
                f"tool-call format {tool_format.name!r} requires template family "
                f"{expected_family!r}, detected {self.family!r}"
            )
        if not isinstance(messages, list):
            raise TypeError(
                "PreVisit toolcall generation requires a raw message list; "
                "remove --apply-chat-template"
            )
        template_messages = self.prepare_messages(messages)
        try:
            prompt = tokenizer.apply_chat_template(
                template_messages,
                tools=schemas,
                tokenize=False,
                add_generation_prompt=True,
                **_template_kwargs(kwargs),
            )
        except Exception as exc:
            raise ValueError(
                f"chat template {self.family!r} failed to render tools: {exc}"
            ) from exc

        if schemas is not None:
            prompt = self.compact_schema_json(prompt, schemas)
            assert tool_format is not None
            missing = [marker for marker in tool_format.markers if marker not in prompt]
            if missing:
                raise ValueError(
                    f"chat template {self.family!r} did not render the "
                    f"{tool_format.name!r} protocol markers: {missing}"
                )
        thinking_mode, assistant_prefix = self.detect_thinking_mode(prompt)
        token_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        return RenderedPrompt(prompt, token_ids, thinking_mode, assistant_prefix)

    def prepare_messages(self, messages: list[dict[str, Any]]):
        return messages

    def render_user_content(self, tokenizer, content: list[dict[str, Any]]) -> str:
        """Let the model template supply media markers, without its default preamble."""
        sentinel = "PREVISIT_USER_CONTENT_PLACEHOLDER"

        def render(value):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": value}],
                tools=None,
                tokenize=False,
                add_generation_prompt=False,
            )

        baseline = render(sentinel)
        if baseline.count(sentinel) != 1:
            raise ValueError("chat template cannot isolate user content")
        prefix, _, suffix = baseline.partition(sentinel)
        rendered = render(content)
        if not rendered.startswith(prefix) or not rendered.endswith(suffix):
            raise ValueError("multimodal user content changed template role boundaries")
        end = len(rendered) - len(suffix) if suffix else len(rendered)
        return rendered[len(prefix) : end]

    def compact_schema_json(self, prompt: str, schemas: list[dict[str, Any]]) -> str:
        raise NotImplementedError

    def detect_thinking_mode(self, prompt: str) -> tuple[str, str]:
        raise NotImplementedError

    def observation_continuation(
        self, json_text: str, *, eos_prefix: str, assistant_prefix: str
    ) -> str:
        raise NotImplementedError

    def user_continuation(
        self, content: str, *, eos_prefix: str, assistant_prefix: str
    ) -> str:
        raise NotImplementedError

    def user_continuation_after(
        self,
        tokenizer,
        content: str,
        generated_ids: list[int],
        *,
        assistant_prefix: str,
    ) -> tuple[str, bool]:
        role = self.user_role_token
        if role:
            role_ids = list(tokenizer(role, add_special_tokens=False)["input_ids"])
            if role_ids and generated_ids[-len(role_ids) :] == role_ids:
                text = self.user_continuation(
                    content, eos_prefix="", assistant_prefix=assistant_prefix
                )
                return text.removeprefix(role), False
        eos_id = getattr(tokenizer, "eos_token_id", None)
        needs_eos = isinstance(eos_id, int) and (
            not generated_ids or generated_ids[-1] != eos_id
        )
        prefix = str(getattr(tokenizer, "eos_token", "") or "") if needs_eos else ""
        text = self.user_continuation(
            content, eos_prefix=prefix, assistant_prefix=assistant_prefix
        )
        if role and prefix == role and text.startswith(prefix + role):
            text = text[len(prefix) :]
        return text, needs_eos


class DeepSeekV4ChatTemplateAdapter(ChatTemplateAdapter):
    family = "deepseek_v4_chat"
    tool_call_format_name = "deepseekv4"
    _schema_header = "### Available Tool Schemas\n\n"
    _schema_footer = (
        "\n\nYou MUST strictly follow the above defined tool name and parameter "
        "schemas to invoke tool calls."
    )

    def compact_schema_json(self, prompt: str, schemas: list[dict[str, Any]]) -> str:
        header = prompt.find(self._schema_header)
        if header < 0:
            raise ValueError("DeepSeek-V4 template did not render tool schemas")
        start = header + len(self._schema_header)
        end = prompt.find(self._schema_footer, start)
        if end < 0:
            raise ValueError("DeepSeek-V4 tool schema footer is missing")
        rendered = [
            json.loads(line) for line in prompt[start:end].splitlines() if line.strip()
        ]
        expected = [schema.get("function", schema) for schema in schemas]
        if rendered != expected:
            raise ValueError(
                "rendered DeepSeek-V4 tool schemas differ from input schemas"
            )
        payload = "\n".join(_safe_compact_json(schema) for schema in rendered)
        return prompt[:start] + payload + prompt[end:]

    def detect_thinking_mode(self, prompt: str) -> tuple[str, str]:
        if prompt.endswith("<｜Assistant｜><think>"):
            return "thinking", "<think>"
        if prompt.endswith("<｜Assistant｜></think>"):
            return "chat", "</think>"
        raise ValueError("cannot identify DeepSeek-V4 assistant thinking prefix")

    def observation_continuation(
        self, json_text: str, *, eos_prefix: str, assistant_prefix: str
    ) -> str:
        return (
            f"{eos_prefix}<｜User｜><tool_result>{json_text}</tool_result>"
            f"<｜Assistant｜>{assistant_prefix}"
        )

    def user_continuation(
        self, content: str, *, eos_prefix: str, assistant_prefix: str
    ) -> str:
        return f"{eos_prefix}<｜User｜>{content}<｜Assistant｜>{assistant_prefix}"


class QwenImChatTemplateAdapter(ChatTemplateAdapter):
    family = "qwen_im_chat"
    tool_call_format_name = "qwen3_coder"
    _tools_open = "<tools>"
    _tools_close = "</tools>"

    def prepare_messages(self, messages: list[dict[str, Any]]):
        normalized = list(messages)
        for message_index, message in enumerate(messages):
            if not isinstance(message, Mapping):
                raise TypeError(f"message {message_index} must be a mapping")
            tool_calls = message.get("tool_calls")
            if tool_calls is None:
                continue
            if not isinstance(tool_calls, list):
                raise TypeError(f"message {message_index} tool_calls must be a list")

            normalized_calls = []
            for call_index, tool_call in enumerate(tool_calls):
                if not isinstance(tool_call, Mapping):
                    raise TypeError(
                        f"message {message_index} tool call {call_index} "
                        "must be a mapping"
                    )
                normalized_call = dict(tool_call)
                if "function" in normalized_call:
                    function = normalized_call["function"]
                    if not isinstance(function, Mapping):
                        raise TypeError(
                            f"message {message_index} tool call {call_index} "
                            "function must be a mapping"
                        )
                    normalized_function = dict(function)
                    self._normalize_arguments(
                        normalized_function, message_index, call_index
                    )
                    normalized_call["function"] = normalized_function
                else:
                    self._normalize_arguments(
                        normalized_call, message_index, call_index
                    )
                normalized_calls.append(normalized_call)

            normalized_message = dict(message)
            normalized_message["tool_calls"] = normalized_calls
            normalized[message_index] = normalized_message
        return normalized

    @staticmethod
    def _normalize_arguments(owner, message_index: int, call_index: int) -> None:
        if "arguments" not in owner:
            return
        arguments = owner["arguments"]
        if isinstance(arguments, Mapping):
            owner["arguments"] = dict(arguments)
            return
        if not isinstance(arguments, str):
            raise TypeError(
                f"message {message_index} tool call {call_index} arguments "
                "must be a mapping or a JSON object string"
            )
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"message {message_index} tool call {call_index} arguments "
                f"is not valid JSON: {exc.msg}"
            ) from exc
        if not isinstance(parsed, dict):
            raise TypeError(
                f"message {message_index} tool call {call_index} arguments "
                "JSON must decode to an object"
            )
        owner["arguments"] = parsed

    def compact_schema_json(self, prompt: str, schemas: list[dict[str, Any]]) -> str:
        open_at = prompt.find(self._tools_open)
        if open_at < 0:
            raise ValueError("Qwen template did not render tool schemas")
        start = open_at + len(self._tools_open)
        end = prompt.find(self._tools_close, start)
        if end < 0:
            raise ValueError("Qwen tool schema closing marker is missing")
        rendered = [
            json.loads(line) for line in prompt[start:end].splitlines() if line.strip()
        ]
        if rendered != schemas:
            raise ValueError("rendered Qwen tool schemas differ from input schemas")
        payload = (
            "\n" + "\n".join(_safe_compact_json(schema) for schema in rendered) + "\n"
        )
        return prompt[:start] + payload + prompt[end:]

    def detect_thinking_mode(self, prompt: str) -> tuple[str, str]:
        thinking = "<think>\n"
        non_thinking = "<think>\n\n</think>\n\n"
        if prompt.endswith(non_thinking):
            return "non_thinking", non_thinking
        if prompt.endswith(thinking):
            return "thinking", thinking
        raise ValueError("cannot identify Qwen assistant thinking prefix")

    def observation_continuation(
        self, json_text: str, *, eos_prefix: str, assistant_prefix: str
    ) -> str:
        return (
            f"{eos_prefix}\n<|im_start|>user\n<tool_response>\n{json_text}\n"
            f"</tool_response><|im_end|>\n<|im_start|>assistant\n{assistant_prefix}"
        )

    def user_continuation(
        self, content: str, *, eos_prefix: str, assistant_prefix: str
    ) -> str:
        return (
            f"{eos_prefix}\n<|im_start|>user\n{content}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}"
        )


class GlmChatTemplateAdapter(QwenImChatTemplateAdapter):
    family = "glm_chat"
    tool_call_format_name = "glm47"
    user_role_token = "<|user|>"
    tool_role_token = "<|observation|>"
    _schema_open = "\n<tools>\n"
    _schema_close = "</tools>"

    def compact_schema_json(self, prompt: str, schemas: list[dict[str, Any]]) -> str:
        open_at = prompt.find(self._schema_open)
        if open_at < 0:
            raise ValueError("GLM template did not render tool schemas")
        start = open_at + len(self._schema_open)
        end = prompt.find(self._schema_close, start)
        if end < 0:
            raise ValueError("GLM tool schema closing marker is missing")
        rendered = [
            json.loads(line) for line in prompt[start:end].splitlines() if line.strip()
        ]
        expected = []
        for schema in schemas:
            tool = dict(schema.get("function", schema))
            tool.pop("defer_loading", None)
            tool.pop("strict", None)
            expected.append(tool)
        if rendered != expected:
            raise ValueError("rendered GLM tool schemas differ from input schemas")
        payload = "\n".join(_safe_compact_json(schema) for schema in rendered) + "\n"
        return prompt[:start] + payload + prompt[end:]

    def detect_thinking_mode(self, prompt: str) -> tuple[str, str]:
        non_thinking = "<think>\n\n</think>"
        if prompt.endswith("<|assistant|>" + non_thinking):
            return "non_thinking", non_thinking
        if prompt.endswith("<|assistant|><think>\n"):
            return "thinking", "<think>\n"
        raise ValueError("cannot identify GLM assistant thinking prefix")

    def observation_continuation(
        self, json_text: str, *, eos_prefix: str, assistant_prefix: str
    ) -> str:
        return (
            f"{eos_prefix}<|observation|><tool_response>{json_text}</tool_response>"
            f"<|assistant|>{assistant_prefix}"
        )

    def user_continuation(
        self, content: str, *, eos_prefix: str, assistant_prefix: str
    ) -> str:
        return f"{eos_prefix}<|user|>{content}<|assistant|>{assistant_prefix}"


@lru_cache(maxsize=8)
def _adapter_for_template(template: str) -> ChatTemplateAdapter:
    if "<｜DSML｜tool_calls>" in template and "<｜Assistant｜>" in template:
        return DeepSeekV4ChatTemplateAdapter()
    if "<|observation|>" in template and "<arg_key>" in template:
        return GlmChatTemplateAdapter()
    if "<|im_start|>" in template and "<function=" in template:
        return QwenImChatTemplateAdapter()
    raise ValueError("cannot identify a supported chat template family")


def resolve_chat_template_adapter(tokenizer) -> ChatTemplateAdapter:
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str) or not template:
        raise ValueError("tokenizer does not have a usable chat template")
    return _adapter_for_template(template)


def resolve_tool_call_format(
    adapter: ChatTemplateAdapter, configured_name: str | None = None
) -> ToolCallFormat:
    name = (
        adapter.tool_call_format_name
        if configured_name in (None, "auto")
        else configured_name
    )
    return get_tool_call_format(name)
