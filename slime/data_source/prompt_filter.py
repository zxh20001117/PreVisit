from __future__ import annotations

from typing import Any

from previsit.slime.chat_templates import (
    resolve_chat_template_adapter,
    resolve_tool_call_format,
)
from previsit.slime.multimodal import prompt_tokens_and_train_inputs
from previsit.slime.tool_formats import ToolCallFormat
from previsit.tooling.schema import ToolSchemaRegistry


def filter_samples_by_prompt_length(
    samples: list[Any],
    tokenizer,
    registry: ToolSchemaRegistry | None,
    max_prompt_tokens: int,
    tool_format: ToolCallFormat | None = None,
    processor=None,
) -> tuple[list[Any], list[tuple[int, int]]]:
    kept = []
    filtered = []
    template_adapter = resolve_chat_template_adapter(tokenizer)
    tool_format = (
        tool_format or resolve_tool_call_format(template_adapter)
        if registry is not None
        else None
    )
    for index, sample in enumerate(samples):
        dataset_tools = (sample.metadata or {}).get("tools")
        sample_registry = registry
        if registry is not None and dataset_tools is not None:
            sample_registry = ToolSchemaRegistry.from_dataset(dataset_tools)

        rendered = template_adapter.render_prompt(
            tokenizer,
            sample.prompt,
            sample_registry.schemas if sample_registry is not None else None,
            getattr(sample, "apply_chat_template_kwargs", None),
            tool_format,
        )
        prompt_ids, _ = prompt_tokens_and_train_inputs(rendered, sample, processor)
        prompt_tokens = len(prompt_ids)
        if prompt_tokens <= max_prompt_tokens:
            kept.append(sample)
        else:
            filtered.append((index, prompt_tokens))
    return kept, filtered
