"""Bridge custom toolcall rollout to the framework's native image pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from previsit.slime import _framework

IMAGE_LOAD_TIMEOUT_SECONDS = 120


def _process_multimodal_text(processor, text, inputs):
    output = _framework.call_processor(processor, text, inputs)
    ids = output["input_ids"][0]
    ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
    train_inputs = _framework.extract_multimodal_train_inputs(output)
    if not train_inputs:
        raise ValueError("image processor did not produce multimodal training inputs")
    return ids, train_inputs


def has_images(sample) -> bool:
    return bool((getattr(sample, "multimodal_inputs", None) or {}).get("images"))


def _mentions_image(messages) -> bool:
    if not isinstance(messages, list):
        return False
    for message in messages:
        content = message.get("content") if isinstance(message, Mapping) else None
        if isinstance(content, str) and "<image>" in content:
            return True
        if isinstance(content, list) and any(
            isinstance(part, Mapping) and part.get("type") == "image"
            for part in content
        ):
            return True
    return False


def prompt_tokens_and_train_inputs(rendered_prompt, sample, processor):
    """Use native processor only when the sample contains real images."""
    if not has_images(sample):
        if _mentions_image(sample.prompt):
            raise ValueError(
                "image placeholder has no image payload; configure --multimodal-keys"
            )
        return list(rendered_prompt.token_ids), None

    if processor is None:
        raise ValueError("image sample requires a model image processor")

    return _process_multimodal_text(
        processor, rendered_prompt.text, sample.multimodal_inputs
    )


def image_data(sample) -> list[str] | None:
    if not has_images(sample):
        return None
    encode = _framework.get_processing_utils().encode_image_for_rollout_engine
    return [encode(image) for image in sample.multimodal_inputs["images"]]


@dataclass(frozen=True)
class ImageUserTurn:
    text: str
    token_ids: list[int]
    multimodal_inputs: dict[str, Any]
    train_inputs: dict[str, Any]


def _merge_train_inputs(previous, added, token_offset: int):
    import torch

    merged = dict(previous or {})
    for key, tensor in added.items():
        if not isinstance(tensor, torch.Tensor) or tensor.ndim == 0:
            raise TypeError(
                f"multimodal training input {key} must be a nonscalar tensor"
            )
        if key in {"position_ids", "rope_deltas", "token_type_ids"}:
            raise ValueError(f"sequence-wide processor field {key} cannot be appended")
        # Match the framework's packed-batch handling of absolute media positions.
        if key.endswith("_positions"):
            tensor = tensor + token_offset
        merged[key] = (
            torch.cat([merged[key], tensor], dim=0) if key in merged else tensor
        )
    return merged


def process_image_user_turn(
    sample,
    processor,
    text: str,
    image: str,
) -> ImageUserTurn:
    """Process only the new user segment; existing sampled tokens stay untouched."""
    if processor is None:
        raise ValueError("image user reply requires a model image processor")
    from transformers.image_utils import load_image

    processing = _framework.get_processing_utils()
    # The framework's Qwen URL loader has no timeout. Reuse HF loading first,
    # then retain native vision extraction/resizing with the resulting PIL image.
    source = image.removeprefix("file://")
    loaded = load_image(source, timeout=IMAGE_LOAD_TIMEOUT_SECONDS)
    media = processing.process_vision_info(
        [{"role": "user", "content": [{"type": "image", "image": loaded}]}], processor
    )
    images = media.get("images")
    if not images or len(images) != 1 or media.get("videos"):
        raise ValueError("user_simulator img must resolve to one image")
    processor_inputs = {
        "images": images,
        "text_kwargs": {"add_special_tokens": False},
    }
    ids, added = _process_multimodal_text(processor, text, processor_inputs)
    train_inputs = _merge_train_inputs(
        sample.multimodal_train_inputs, added, len(sample.tokens)
    )
    inputs = dict(sample.multimodal_inputs or {})
    inputs["images"] = list(inputs.get("images") or []) + list(images)
    return ImageUserTurn(text, ids, inputs, train_inputs)
