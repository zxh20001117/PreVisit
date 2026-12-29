from __future__ import annotations

import argparse
from functools import partial
from typing import Any

from previsit.interaction.conclusion_marker import CONCLUSION_ONLY, SCENE_ACTION
from previsit.interaction.conclusion_tool import CONCLUSION_TOOL
from previsit.interaction.response_marker import visible_assistant_content
from previsit.slime import _runtime
from previsit.slime.config import GenerationMode, ToolcallGenerationConfig
from previsit.slime.evaluation import prepare_evaluation
from previsit.slime.execution import ToolExecutor
from previsit.slime.user_simulator import (
    FINAL_TURN_INSTRUCTION,
    MARKED_PROTOCOL,
    build_simulator_context,
    build_stateful_context,
    load_dataset_initialization,
    process_conclusion_only_turn,
    process_conclusion_tool_turn,
    process_marked_turn,
)
from previsit.tooling.schema import ToolSchemaRegistry

Sample = _runtime.Sample


def _make_parser(schemas, tool_format):
    return tool_format.create_parser(schemas)


def _make_executor():
    return ToolExecutor()


async def _generate(
    args,
    sample: Sample,
    sampling_params: dict[str, Any],
    *,
    mode: GenerationMode,
    evaluation: bool = False,
    response_protocol: str = SCENE_ACTION,
    stop_on_conclusion_tag: bool = False,
    final_turn_instruction: str | None = None,
) -> Sample:
    """Run a model-specific tool loop without making reward-policy decisions."""
    if getattr(args, "partial_rollout", False):
        raise AssertionError("PreVisit toolcall generation does not support partial rollout")

    config = ToolcallGenerationConfig.from_args(args)
    process_turn = (
        process_conclusion_tool_turn
        if response_protocol == CONCLUSION_TOOL
        else partial(process_conclusion_only_turn, stop_on_tag=stop_on_conclusion_tag)
        if response_protocol == CONCLUSION_ONLY
        else process_marked_turn
    )
    # Capture only dataset metadata, before adding generation bookkeeping.
    initialization = (
        load_dataset_initialization(sample) if mode == "scripted_simulator" else None
    )
    state_info = initialization["raw_response"] if initialization is not None else None
    sample.metadata = dict(sample.metadata or {})
    sample.metadata.setdefault("source_prompt", sample.prompt)
    if final_turn_instruction and config.max_assistant_turns == 1:
        # With no simulator turn, append the instruction to the opening prompt.
        messages = list(sample.prompt)
        if messages and messages[-1]["role"] == "user":
            content = messages[-1]["content"]
            content = (
                [*content, {"type": "text", "text": final_turn_instruction}]
                if isinstance(content, list) else f"{content}\n\n{final_turn_instruction}"
            )
            messages[-1] = {**messages[-1], "content": content}
        else:
            messages.append({"role": "user", "content": final_turn_instruction})
        sample.prompt = messages
    dataset_tools = (sample.metadata or {}).get("tools")
    registry = (
        ToolSchemaRegistry.for_conclusion(dataset_tools)
        if response_protocol == CONCLUSION_TOOL
        else None
        if mode == "scripted_simulator"
        else ToolSchemaRegistry.from_dataset(dataset_tools)
    )
    configured_format = getattr(args, "generate_tool_call_format", "auto")
    if (evaluation or mode == "scripted_simulator") and not prepare_evaluation(
        args, sample, config, registry, configured_format, set_reward=evaluation
    ):
        if initialization is not None:
            sample.metadata["toolcall_trajectory"]["initialization"] = initialization
        return sample
    tokenizer, template_adapter, rendered_prompt, trajectory, tool_format = (
        _runtime.prepare_sample(
            args,
            sample,
            config,
            registry,
            configured_format,
        )
    )
    parser = (
        _make_parser(registry.schemas, tool_format) if registry is not None else None
    )
    if mode == "scripted_simulator":
        trajectory["interaction"] = dict(MARKED_PROTOCOL)
        if response_protocol in {CONCLUSION_ONLY, CONCLUSION_TOOL}:
            trajectory["interaction"]["protocol"] = response_protocol
        trajectory["initialization"] = initialization
    executor = _make_executor()
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    for turn_index in range(config.max_assistant_turns):
        available_generation = min(
            config.max_response_tokens - sample.response_length,
            config.max_context_tokens - len(sample.tokens),
        )
        if available_generation <= 0:
            return _runtime.finish(
                sample,
                trajectory,
                "generation_budget_exhausted",
                Sample.Status.TRUNCATED,
            )

        try:
            turn_record, token_ids, finish_reason = await _runtime.generate_turn(
                args,
                sample,
                sampling_params,
                tokenizer,
                url,
                turn_index,
                available_generation,
            )
        except _runtime.GenerationRequestError as exc:
            trajectory["error"] = exc.detail
            return _runtime.finish(
                sample, trajectory, "generation_request_error", Sample.Status.ABORTED
            )

        if finish_reason == "abort":
            return _runtime.finish(
                sample, trajectory, "sglang_abort", Sample.Status.ABORTED
            )
        assert turn_record is not None
        if mode == "scripted_simulator" and not token_ids:
            # No sampled action exists to score or send to the simulator.
            trajectory["empty_generation_turn_index"] = turn_index
            return _runtime.finish(
                sample, trajectory, "empty_assistant_tokens", Sample.Status.TRUNCATED
            )
        trajectory["messages"].append(turn_record)

        if finish_reason == "length":
            if mode == "scripted_simulator":
                turn_record["parsed_content"] = _runtime.parser_text(
                    tokenizer, turn_record["content"], template_adapter
                )
                process_turn(turn_record, complete=False)
            return _runtime.finish(
                sample, trajectory, "assistant_turn_length", Sample.Status.TRUNCATED
            )

        parser_text = _runtime.parser_text(
            tokenizer, turn_record["content"], template_adapter
        )
        if response_protocol == CONCLUSION_TOOL:
            parser_text = visible_assistant_content(parser_text)
        parsed = (
            parser.parse(parser_text, require_complete=True)
            if response_protocol == CONCLUSION_TOOL
            else parser.parse(parser_text) if parser is not None else None
        )
        turn_record["parsed_content"] = (
            parser_text if parsed is None else parsed.content
        )
        if parsed is not None:
            turn_record.update(
                {
                    "marker_found": parsed.marker_found,
                    "parser_error": parsed.parser_error,
                    "tool_calls": [call.as_dict() for call in parsed.calls],
                }
            )
        calls = parsed.calls if parsed is not None else []

        interaction_stop = None
        if mode == "scripted_simulator":
            interaction_stop = process_turn(turn_record)

        if turn_record["parser_error"]:
            return _runtime.finish(sample, trajectory, "tool_call_parse_error")
        if interaction_stop is not None:
            return _runtime.finish(sample, trajectory, interaction_stop)
        if response_protocol == CONCLUSION_TOOL and calls:
            # The complete single call has passed protocol/schema validation.
            # Keep the sampled conclusion for reward, without another user turn.
            return _runtime.finish(sample, trajectory, "conclusion")
        if response_protocol == CONCLUSION_ONLY:
            declaration = turn_record["response_marker"]
            if declaration["action"] == "conclusion" and declaration["error"] is None:
                return _runtime.finish(sample, trajectory, "conclusion")
        if not calls:
            if turn_record["marker_found"]:
                return _runtime.finish(sample, trajectory, "malformed_tool_call")
            if mode == "toolcall":
                return _runtime.finish(sample, trajectory, "final_answer")
            at_turn_limit = turn_index + 1 >= config.max_assistant_turns
            if at_turn_limit:
                if mode == "simulator":
                    return _runtime.finish(sample, trajectory, "final_answer")
                return _runtime.finish(
                    sample, trajectory, "max_assistant_turns", Sample.Status.TRUNCATED
                )

            assistant_content = (
                turn_record["visible_content"]
                if mode == "scripted_simulator"
                else visible_assistant_content(turn_record["parsed_content"])
            )
            if not assistant_content:
                return _runtime.finish(sample, trajectory, "empty_assistant_response")

            request_context = (
                build_stateful_context(trajectory["messages"], state_info)
                if mode == "scripted_simulator"
                else build_simulator_context(trajectory["messages"])
            )
            execution = await executor.simulate_user(
                assistant_content,
                request_context,
            )
            sample.non_generation_time += execution.duration_ms / 1000
            user_turn_record = execution.as_dict()
            user_turn_record["turn_index"] = turn_index
            trajectory["messages"].append(user_turn_record)
            if not execution.success:
                user_turn_record["user_turn_error"] = execution.error
                return _runtime.finish(
                    sample,
                    trajectory,
                    "user_simulator_error",
                    Sample.Status.ABORTED,
                )
            if execution.done:
                return _runtime.finish(sample, trajectory, "user_simulator_done")
            try:
                await _runtime.append_user_turn(
                    args,
                    sample,
                    config,
                    tokenizer,
                    template_adapter,
                    rendered_prompt.assistant_prefix,
                    token_ids,
                    execution,
                    user_turn_record,
                    generation_instruction=(
                        final_turn_instruction
                        if turn_index + 2 == config.max_assistant_turns
                        else None
                    ),
                )
            except (
                _runtime.UserTurnBudgetError,
                _runtime.UserTurnProcessingError,
            ) as exc:
                user_turn_record["user_turn_error"] = str(exc)
                processing_error = isinstance(exc, _runtime.UserTurnProcessingError)
                return _runtime.finish(
                    sample,
                    trajectory,
                    "user_turn_processing_error"
                    if processing_error
                    else "user_turn_budget_exhausted",
                    Sample.Status.ABORTED
                    if processing_error
                    else Sample.Status.TRUNCATED,
                )

            if mode == "scripted_simulator":
                state_info = execution.state_info
            continue

    return _runtime.finish(sample, trajectory, "max_assistant_turns")


async def generate_with_patient(
    args, sample: Sample, sampling_params: dict[str, Any], evaluation: bool = False
) -> Sample:
    """Use the same simulator protocol for training and scored evaluation."""
    result = await _generate(
        args, sample, sampling_params, mode="scripted_simulator",
        response_protocol=CONCLUSION_ONLY, stop_on_conclusion_tag=True,
        final_turn_instruction=FINAL_TURN_INSTRUCTION,
    )
    if evaluation and result.status == Sample.Status.ABORTED:
        # Native eval aggregates a score for every row and logs truncations.
        result.status = Sample.Status.TRUNCATED
        result.reward = {"score": 0.0}
    return result


generate_with_patient.generation_mode = "scripted_simulator"
generate_with_patient.response_protocol = CONCLUSION_ONLY


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--generate-tool-call-format",
        choices=("auto", "deepseekv4", "qwen3_coder", "glm47"),
        default="auto",
        help="Assistant tool-call syntax parsed by custom generation.",
    )


generate_with_patient.add_arguments = _add_arguments
