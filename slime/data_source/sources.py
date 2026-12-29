from __future__ import annotations

import logging

from previsit.interaction.conclusion_tool import CONCLUSION_TOOL
from previsit.slime import _framework
from previsit.slime.chat_templates import ensure_chat_template
from previsit.slime.config import resolve_generation_mode, resolve_response_protocol
from previsit.slime.data_source.prompt_filter import (
    filter_samples_by_prompt_length,
)
from previsit.slime.multimodal import has_images
from previsit.slime.tool_formats import get_tool_call_format
from previsit.tooling.schema import ToolSchemaRegistry

logger = logging.getLogger(__name__)
RolloutDataSourceWithBuffer = _framework.get_rollout_data_source_base()

class ToolcallRolloutDataSource(RolloutDataSourceWithBuffer):
    """Filter raw messages with the schema configuration of the generation hook."""

    def __init__(self, args):
        super().__init__(args)
        if self.dataset is None:
            return

        template_kwargs = dict(getattr(args, "apply_chat_template_kwargs", None) or {})
        for sample in self.dataset.origin_samples:
            if not getattr(sample, "apply_chat_template_kwargs", None):
                sample.apply_chat_template_kwargs = dict(template_kwargs)
        if args.rollout_max_prompt_len is None:
            return

        tokenizer = _framework.load_tokenizer(
            args.hf_checkpoint,
            chat_template_path=getattr(args, "chat_template_path", None),
        )
        ensure_chat_template(tokenizer, args.hf_checkpoint)
        registry = (
            ToolSchemaRegistry.for_conclusion()
            if resolve_response_protocol(args) == CONCLUSION_TOOL
            else None
            if resolve_generation_mode(args) == "scripted_simulator"
            else ToolSchemaRegistry()
        )
        source_samples = self.dataset.origin_samples
        processor = (
            _framework.load_processor(args.hf_checkpoint)
            if any(has_images(sample) for sample in source_samples)
            else None
        )
        configured_format = getattr(args, "generate_tool_call_format", "auto")
        kept, filtered = filter_samples_by_prompt_length(
            source_samples,
            tokenizer,
            registry,
            args.rollout_max_prompt_len,
            None
            if registry is None or configured_format == "auto"
            else get_tool_call_format(configured_format),
            processor=processor,
        )
        if not kept:
            raise ValueError(
                "toolcall prompt filtering removed every dataset sample at "
                f"max_prompt_tokens={args.rollout_max_prompt_len}"
            )

        self.dataset.origin_samples = kept
        self.dataset.samples = list(kept)
        self.dataset.epoch_id = -1
        if args.rollout_shuffle:
            self.dataset.shuffle(self.epoch_id)

        largest = max((tokens for _, tokens in filtered), default=0)
        logger.info(
            "Toolcall prompt filter kept %d/%d samples and removed %d "
            "(max_prompt_tokens=%d, largest_removed=%d).",
            len(kept),
            len(source_samples),
            len(filtered),
            args.rollout_max_prompt_len,
            largest,
        )
