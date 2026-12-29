from __future__ import annotations

import asyncio
import inspect
import time
from typing import Any

from previsit.slime import _framework
from previsit.slime.chat_templates import (
    ensure_chat_template,
    resolve_chat_template_adapter,
    resolve_tool_call_format,
)
from previsit.slime.multimodal import (
    image_data,
    process_image_user_turn,
    prompt_tokens_and_train_inputs,
)
from previsit.slime.observation import render_observation
from previsit.tooling.schema import ToolSchemaError, schema_digest

Sample = _framework.Sample
_post = _framework.post
_USE_MILES = _framework.FRAMEWORK == "miles"


class GenerationRequestError(RuntimeError):
    def __init__(self, cause: Exception) -> None:
        self.detail = f"{type(cause).__name__}: {cause}"
        super().__init__(self.detail)


class UserTurnBudgetError(RuntimeError):
    pass


class UserTurnProcessingError(RuntimeError):
    pass


async def _post_generate(url: str, payload: dict[str, Any], headers=None):
    """Call the Slime or Miles HTTP helper without assuming matching APIs."""
    if "headers" in inspect.signature(_post).parameters:
        return await _post(url, payload, headers=headers)
    if headers:
        raise RuntimeError(
            "the installed Miles HTTP client does not support routing headers"
        )
    return await _post(url, payload)


def _get_generate_state(args):
    return _framework.get_generate_state(args)


def prepare_sample(args, sample, config, registry, configured_format=None):
    trajectory: dict[str, Any] = {
        "version": 2,
        "schema_digest": registry.digest if registry is not None else None,
        "config": config.as_dict(),
        "messages": [],
        "stop_reason": None,
    }
    sample.metadata = dict(sample.metadata or {})

    dataset_tools = sample.metadata.get("tools")
    if registry is not None and dataset_tools is not None:
        dataset_digest = schema_digest(dataset_tools)
        if dataset_digest != registry.digest:
            raise ToolSchemaError(
                "dataset tool_call_definition does not match the canonical schema: "
                f"dataset={dataset_digest}, canonical={registry.digest}"
            )

    state = _get_generate_state(args)
    tokenizer = state.tokenizer
    ensure_chat_template(tokenizer, args.hf_checkpoint)
    template_adapter = resolve_chat_template_adapter(tokenizer)
    tool_format = (
        resolve_tool_call_format(template_adapter, configured_format)
        if registry is not None
        else None
    )
    template_kwargs = getattr(sample, "apply_chat_template_kwargs", None)
    if not template_kwargs:
        template_kwargs = getattr(args, "apply_chat_template_kwargs", None)
    rendered_prompt = template_adapter.render_prompt(
        tokenizer,
        sample.prompt,
        registry.schemas if registry is not None else None,
        template_kwargs,
        tool_format,
    )
    prompt_tokens, train_inputs = prompt_tokens_and_train_inputs(
        rendered_prompt, sample, getattr(state, "processor", None)
    )

    sample.prompt = rendered_prompt.text
    sample.tokens = prompt_tokens
    sample.multimodal_train_inputs = train_inputs
    sample.response = ""
    sample.response_length = 0
    sample.loss_mask = []
    sample.rollout_log_probs = None
    sample.rollout_top_p_token_ids = None
    sample.rollout_top_p_token_offsets = None
    sample.rollout_routed_experts = None

    trajectory.update(
        {
            "tool_call_format": tool_format.name if tool_format is not None else None,
            "chat_template_family": template_adapter.family,
            "thinking_mode": rendered_prompt.thinking_mode,
            "prompt_over_limit": len(prompt_tokens) > config.max_prompt_tokens,
        }
    )
    if len(prompt_tokens) >= config.max_context_tokens:
        raise ValueError(
            f"rendered prompt has {len(prompt_tokens)} tokens, "
            "exceeding context limit "
            f"{config.max_context_tokens}"
        )
    return tokenizer, template_adapter, rendered_prompt, trajectory, tool_format


def _extract_generated_tokens(output: dict[str, Any]):
    meta_info = output.get("meta_info")
    if not isinstance(meta_info, dict):
        raise RuntimeError("SGLang response is missing meta_info")
    token_logprobs = meta_info.get("output_token_logprobs")
    if token_logprobs is None:
        raise RuntimeError(
            "SGLang response is missing output_token_logprobs; "
            "return_logprob=True is required"
        )
    token_ids = [int(item[1]) for item in token_logprobs]
    log_probs = [float(item[0]) for item in token_logprobs]
    return token_ids, log_probs, meta_info


def _finish_reason(meta_info: dict[str, Any]) -> str:
    reason = meta_info.get("finish_reason")
    if isinstance(reason, dict):
        return str(reason.get("type") or "unknown")
    return str(reason or "unknown")


def _append_response_tokens(
    sample,
    args,
    *,
    tokens: list[int],
    log_probs: list[float] | None = None,
    trainable: bool,
    meta_info: dict[str, Any] | None = None,
    text: str,
) -> None:
    """Append response tokens across current Slime and legacy Miles Sample APIs."""
    append = getattr(sample, "append_response_tokens", None)
    if callable(append):
        append(
            args,
            tokens=tokens,
            log_probs=log_probs,
            trainable=trainable,
            meta_info=meta_info,
            text=text,
        )
        return

    if getattr(args, "use_rollout_routing_replay", False) or getattr(
        args, "use_rollout_indexer_replay", False
    ):
        raise RuntimeError(
            "legacy Miles Sample cannot align routing/indexer replay metadata in "
            "multi-turn generation; disable replay for rollout debugging"
        )
    if trainable and log_probs is None:
        raise ValueError("trainable response tokens require rollout log probabilities")
    if log_probs is not None and len(log_probs) != len(tokens):
        raise ValueError(
            f"log_probs length {len(log_probs)} != tokens length {len(tokens)}"
        )

    previous_length = sample.response_length
    sample.tokens.extend(tokens)
    sample.response += text
    sample.response_length += len(tokens)

    if sample.loss_mask is None:
        sample.loss_mask = [1] * previous_length
    sample.loss_mask.extend([1 if trainable else 0] * len(tokens))

    if sample.rollout_log_probs is None:
        sample.rollout_log_probs = [0.0] * previous_length
    sample.rollout_log_probs.extend(
        log_probs if log_probs is not None else [0.0] * len(tokens)
    )

    if meta_info is not None:
        sample.update_from_meta_info(args, meta_info)


async def generate_turn(
    args,
    sample,
    sampling_params: dict[str, Any],
    tokenizer,
    url: str,
    turn_index: int,
    available_generation: int,
):
    params = dict(sampling_params)
    requested = int(params.get("max_new_tokens") or available_generation)
    params.update(
        {
            "max_new_tokens": min(requested, available_generation),
            "skip_special_tokens": False,
            "no_stop_trim": True,
            "spaces_between_special_tokens": False,
        }
    )
    payload = {
        "input_ids": list(sample.tokens),
        "sampling_params": params,
        "return_logprob": True,
    }
    images = image_data(sample)
    if images is not None:
        payload["image_data"] = images
    if getattr(args, "use_rollout_routing_replay", False):
        payload["return_routed_experts"] = True

    headers = _framework.compute_routing_headers(args, sample)

    try:
        output = await _post_generate(url, payload, headers=headers)
        token_ids, log_probs, meta_info = _extract_generated_tokens(output)
    except Exception as exc:
        raise GenerationRequestError(exc) from exc

    finish_reason = _finish_reason(meta_info)
    if finish_reason == "abort":
        return None, token_ids, finish_reason

    turn_start = sample.response_length
    turn_text = tokenizer.decode(
        token_ids,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
    )
    _append_response_tokens(
        sample,
        args,
        tokens=token_ids,
        log_probs=log_probs,
        trainable=True,
        meta_info=meta_info,
        text=turn_text,
    )
    return (
        {
            "role": "assistant",
            "turn_index": turn_index,
            "content": turn_text,
            "token_start": turn_start,
            "token_end": sample.response_length,
            "finish_reason": finish_reason,
            "tool_calls": [],
            "parser_error": None,
            "marker_found": False,
        },
        token_ids,
        finish_reason,
    )


def append_observation(
    args,
    sample,
    config,
    tokenizer,
    template_adapter,
    assistant_prefix: str,
    generated_token_ids: list[int],
    execution,
    execution_record: dict[str, Any],
) -> None:
    observation_budget = min(
        config.max_observation_tokens,
        config.max_response_tokens - sample.response_length,
        config.max_context_tokens - len(sample.tokens),
    )
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    needs_eos = isinstance(eos_token_id, int) and (
        not generated_token_ids or generated_token_ids[-1] != eos_token_id
    )
    tool_role = getattr(template_adapter, "tool_role_token", None)
    role_ids = list(tokenizer(tool_role, add_special_tokens=False)["input_ids"]) if tool_role else []
    has_tool_role = bool(role_ids) and generated_token_ids[-len(role_ids):] == role_ids
    if has_tool_role:
        needs_eos = False
    prefix = str(getattr(tokenizer, "eos_token", "") or "") if needs_eos else ""
    rendered = render_observation(
        execution.observation,
        tokenizer,
        observation_budget,
        suffix_builder=lambda json_text: template_adapter.observation_continuation(
            json_text,
            eos_prefix=prefix,
            assistant_prefix=assistant_prefix,
        ).removeprefix(tool_role if has_tool_role else ""),
    )

    observation_start = sample.response_length
    _append_response_tokens(
        sample,
        args,
        tokens=rendered.token_ids,
        trainable=False,
        text=rendered.suffix_text,
    )
    execution_record.update(
        {
            "content": rendered.json_text,
            "inserted": True,
            "observation_truncated": rendered.truncated,
            "inserted_eos": needs_eos,
            "token_start": observation_start,
            "token_end": sample.response_length,
        }
    )


async def append_user_turn(
    args,
    sample,
    config,
    tokenizer,
    template_adapter,
    assistant_prefix: str,
    generated_token_ids: list[int],
    execution,
    execution_record: dict[str, Any],
    *,
    generation_instruction: str | None = None,
) -> None:
    content = execution.user_content
    if not isinstance(content, str) or (not content and execution.user_image is None):
        raise ValueError("user_simulator execution is missing user_content")
    model_content = (
        f"{content}\n\n{generation_instruction}" if generation_instruction else content
    )
    user_turn_budget = min(
        config.max_user_turn_tokens,
        config.max_response_tokens - sample.response_length,
        config.max_context_tokens - len(sample.tokens),
    )
    image_turn = None

    def continuation(body):
        return template_adapter.user_continuation_after(
            tokenizer, body, generated_token_ids, assistant_prefix=assistant_prefix
        )

    if execution.user_image is not None:
        started = time.monotonic()
        try:
            body = template_adapter.render_user_content(
                tokenizer,
                [
                    {"type": "image", "image": execution.user_image},
                    {"type": "text", "text": model_content},
                ],
            )
            suffix_text, needs_eos = continuation(body)
            image_turn = await asyncio.to_thread(
                process_image_user_turn,
                sample,
                getattr(_get_generate_state(args), "processor", None),
                suffix_text,
                execution.user_image,
            )
        except Exception as exc:
            raise UserTurnProcessingError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            elapsed = time.monotonic() - started
            sample.non_generation_time += elapsed
            execution_record["image_processing_duration_ms"] = round(elapsed * 1000)
        suffix_text, token_ids = image_turn.text, image_turn.token_ids
    else:
        suffix_text, needs_eos = continuation(model_content)
        token_ids = list(tokenizer(suffix_text, add_special_tokens=False)["input_ids"])
    if len(token_ids) > user_turn_budget:
        raise UserTurnBudgetError(
            f"user turn requires {len(token_ids)} tokens, budget is {user_turn_budget}"
        )
    user_turn_start = sample.response_length
    _append_response_tokens(
        sample,
        args,
        tokens=token_ids,
        trainable=False,
        text=suffix_text,
    )
    if image_turn is not None:
        sample.multimodal_inputs = image_turn.multimodal_inputs
        sample.multimodal_train_inputs = image_turn.train_inputs
    execution_record.update(
        {
            "content": content,
            "inserted": True,
            "inserted_eos": needs_eos,
            "token_start": user_turn_start,
            "token_end": sample.response_length,
        }
    )
    if generation_instruction:
        execution_record["generation_instruction"] = generation_instruction


def parser_text(tokenizer, turn_text: str, template_adapter=None) -> str:
    text = turn_text
    for terminal in (
        getattr(template_adapter, "tool_role_token", None),
        getattr(template_adapter, "user_role_token", None),
        getattr(tokenizer, "pad_token", None),
        getattr(tokenizer, "eos_token", None),
    ):
        if terminal:
            while text.endswith(terminal):
                text = text[: -len(terminal)]
    return text


def finish(sample, trajectory: dict[str, Any], reason: str, status=None):
    trajectory["stop_reason"] = reason
    trajectory["usage"] = {
        "prompt_tokens": len(sample.tokens) - sample.response_length,
        "response_tokens": sample.response_length,
        "context_tokens": len(sample.tokens),
        "assistant_turns": sum(
            m["role"] == "assistant" for m in trajectory["messages"]
        ),
        "tool_executions": sum(m["role"] == "tool" for m in trajectory["messages"]),
        "user_turns": sum(m["role"] == "user" for m in trajectory["messages"]),
    }
    sample.metadata["toolcall_trajectory"] = trajectory
    if status is not None:
        sample.status = status
    elif sample.status not in (Sample.Status.ABORTED, Sample.Status.TRUNCATED):
        sample.status = Sample.Status.COMPLETED
    return sample
