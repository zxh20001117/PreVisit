"""Mode-independent evaluation preflight and readable trajectory export."""

from __future__ import annotations

import argparse
from pathlib import Path

from previsit.slime import _runtime
from previsit.slime.chat_templates import ensure_chat_template
from previsit.slime.data_source.prompt_filter import filter_samples_by_prompt_length
from previsit.slime.tool_formats import get_tool_call_format
from previsit.slime.trajectory_export import write_trajectories
from previsit.tooling.schema import ToolSchemaRegistry


def prepare_evaluation(
    args,
    sample,
    config,
    registry: ToolSchemaRegistry | None,
    configured_format,
    *,
    set_reward: bool = True,
) -> bool:
    """Check the actual prompt; only evaluations set an RM-free reward placeholder."""
    if set_reward:
        sample.reward = 0.0
    if not getattr(sample, "apply_chat_template_kwargs", None):
        sample.apply_chat_template_kwargs = getattr(
            args, "apply_chat_template_kwargs", None
        )
    state = _runtime._get_generate_state(args)
    ensure_chat_template(state.tokenizer, args.hf_checkpoint)
    kept, filtered = filter_samples_by_prompt_length(
        [sample],
        state.tokenizer,
        registry,
        min(config.max_prompt_tokens, config.max_context_tokens - 1),
        None
        if registry is None or configured_format in (None, "auto")
        else get_tool_call_format(configured_format),
        processor=getattr(state, "processor", None),
    )
    if not kept:
        sample.tokens, sample.response, sample.response_length = [], "", 0
        sample.loss_mask, sample.rollout_log_probs = [], []
        # Training must skip RM and let the existing abort filter replenish it.
        sample.status = (
            _runtime.Sample.Status.TRUNCATED
            if set_reward
            else _runtime.Sample.Status.ABORTED
        )
        sample.metadata["toolcall_trajectory"] = {
            "version": 2,
            "messages": [],
            "stop_reason": "prompt_length_exceeded",
            "prompt_tokens": filtered[0][1],
        }
    return bool(kept)


def export_trajectories(rollout_path: Path, output_path: Path) -> int:
    """Export a trusted, locally produced Miles dump, retaining dataset metadata."""
    import torch

    samples = torch.load(rollout_path, map_location="cpu", weights_only=False)[
        "samples"
    ]
    return write_trajectories(samples, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export a trusted evaluation .pt as JSONL"
    )
    parser.add_argument("rollout_path", type=Path)
    parser.add_argument("output_path", type=Path)
    cli_args = parser.parse_args()
    count = export_trajectories(cli_args.rollout_path, cli_args.output_path)
    print(f"Saved {count} trajectories to {cli_args.output_path}")
