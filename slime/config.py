from __future__ import annotations

import os
from dataclasses import dataclass
from importlib import import_module
from typing import Literal

GenerationMode = Literal["toolcall", "simulator", "scripted_simulator"]


def resolve_generation_mode(args) -> GenerationMode:
    """Read the selected hook's mode; legacy/third-party hooks retain tool schemas."""
    path = getattr(args, "custom_generate_function_path", None)
    if not path:
        return "toolcall"
    module_name, function_name = path.rsplit(".", 1)
    function = getattr(import_module(module_name), function_name)
    mode = getattr(function, "generation_mode", "toolcall")
    if mode not in {"toolcall", "simulator", "scripted_simulator"}:
        raise ValueError(f"unsupported generation mode: {mode!r}")
    return mode


def resolve_response_protocol(args) -> str | None:
    path = getattr(args, "custom_generate_function_path", None)
    if not path:
        return None
    module, name = path.rsplit(".", 1)
    return getattr(getattr(import_module(module), name), "response_protocol", None)


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    value = default if raw is None else int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


@dataclass(frozen=True)
class ToolcallGenerationConfig:
    max_assistant_turns: int
    max_prompt_tokens: int
    max_response_tokens: int
    max_observation_tokens: int
    max_user_turn_tokens: int
    max_context_tokens: int

    @classmethod
    def from_args(cls, args) -> ToolcallGenerationConfig:
        context_default = int(getattr(args, "rollout_max_context_len", 0) or 20000)
        prompt_default = int(
            getattr(args, "rollout_max_prompt_len", 0) or context_default
        )
        return cls(
            max_assistant_turns=_positive_int("PREVISIT_SLIME_MAX_ASSISTANT_TURNS", 2),
            max_prompt_tokens=_positive_int(
                "PREVISIT_SLIME_MAX_PROMPT_TOKENS", prompt_default
            ),
            max_response_tokens=_positive_int("PREVISIT_SLIME_MAX_RESPONSE_TOKENS", 4096),
            max_observation_tokens=_positive_int(
                "PREVISIT_SLIME_MAX_OBSERVATION_TOKENS", 1536
            ),
            max_user_turn_tokens=_positive_int("PREVISIT_SLIME_MAX_USER_TURN_TOKENS", 512),
            max_context_tokens=_positive_int(
                "PREVISIT_SLIME_MAX_CONTEXT_TOKENS", context_default
            ),
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "max_assistant_turns": self.max_assistant_turns,
            "max_prompt_tokens": self.max_prompt_tokens,
            "max_response_tokens": self.max_response_tokens,
            "max_observation_tokens": self.max_observation_tokens,
            "max_user_turn_tokens": self.max_user_turn_tokens,
            "max_context_tokens": self.max_context_tokens,
        }
