from __future__ import annotations

import copy
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

SCHEMA_PATH = Path(__file__).with_name("tool_schemas.json")


class ToolSchemaError(ValueError):
    """Raised when a tool name or its arguments violate the shared contract."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@lru_cache(maxsize=1)
def _cached_tool_schemas() -> list[dict[str, Any]]:
    schemas = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    if not isinstance(schemas, list) or not schemas:
        raise ToolSchemaError(f"{SCHEMA_PATH} must contain a non-empty JSON array")
    names: set[str] = set()
    for schema in schemas:
        try:
            if schema["type"] != "function":
                raise ToolSchemaError("only OpenAI function tools are supported")
            function = schema["function"]
            name = function["name"]
            parameters = function["parameters"]
        except (KeyError, TypeError) as exc:
            raise ToolSchemaError(f"invalid OpenAI tool schema: {schema!r}") from exc
        if not isinstance(name, str) or not name or name in names:
            raise ToolSchemaError(
                f"tool names must be unique non-empty strings: {name!r}"
            )
        Draft202012Validator.check_schema(parameters)
        names.add(name)
    return schemas


def load_tool_schemas(*, include_local: bool = False) -> list[dict[str, Any]]:
    """Keep proxy-tool defaults unchanged; local actions are explicitly selected."""
    return copy.deepcopy([
        schema for schema in _cached_tool_schemas()
        if include_local or schema["function"]["name"] != "conclusion"
    ])


def schema_digest(schemas: Any | None = None) -> str:
    value = load_tool_schemas() if schemas is None else schemas
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


class ToolSchemaRegistry:
    def __init__(self, schemas: list[dict[str, Any]] | None = None) -> None:
        self.schemas = (
            load_tool_schemas() if schemas is None else copy.deepcopy(schemas)
        )
        self.digest = schema_digest(self.schemas)
        self._validators: dict[str, Draft202012Validator] = {}
        for schema in self.schemas:
            function = schema["function"]
            self._validators[function["name"]] = Draft202012Validator(
                function["parameters"]
            )

    @classmethod
    def from_dataset(cls, schemas: list[dict[str, Any]] | None) -> "ToolSchemaRegistry":
        if schemas is None:
            return cls()
        if not isinstance(schemas, list) or not schemas:
            raise ToolSchemaError("dataset tools must be a non-empty list")

        canonical = {
            schema["function"]["name"]: schema
            for schema in load_tool_schemas(include_local=True)
        }
        seen: set[str] = set()
        for schema in schemas:
            try:
                name = schema["function"]["name"]
            except (KeyError, TypeError) as exc:
                raise ToolSchemaError(
                    "dataset tool_call_definition contains an invalid schema"
                ) from exc
            if name in seen:
                raise ToolSchemaError(f"dataset tools contain duplicate name: {name!r}")
            expected = canonical.get(name)
            if expected is None:
                raise ToolSchemaError(f"dataset tools contain unknown tool: {name!r}")
            if schema != expected:
                raise ToolSchemaError(
                    "dataset tool_call_definition does not match canonical schema: "
                    f"{name}"
                )
            seen.add(name)
        return cls(schemas)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._validators)

    @classmethod
    def for_conclusion(cls, schemas=None) -> ToolSchemaRegistry:
        if schemas is None:
            schemas = [
                schema for schema in load_tool_schemas(include_local=True)
                if schema["function"]["name"] == "conclusion"
            ]
        registry = cls.from_dataset(schemas)
        if registry.names != ("conclusion",):
            raise ToolSchemaError("conclusion protocol requires only the conclusion tool")
        return registry

    def validate_arguments(self, name: str, arguments: Any) -> dict[str, Any]:
        validator = self._validators.get(name)
        if validator is None:
            raise ToolSchemaError(f"unknown tool: {name!r}")
        if not isinstance(arguments, dict):
            raise ToolSchemaError(
                f"arguments for {name!r} must decode to a JSON object, got {type(arguments).__name__}"
            )
        errors = sorted(
            validator.iter_errors(arguments),
            key=lambda error: tuple(str(part) for part in error.absolute_path),
        )
        if errors:
            messages = []
            for error in errors:
                path = "$" + "".join(
                    f"[{part}]" if isinstance(part, int) else f".{part}"
                    for part in error.path
                )
                messages.append(f"{path}: {error.message}")
            raise ToolSchemaError(
                "arguments do not match schema: " + "; ".join(messages)
            )
        return copy.deepcopy(arguments)
