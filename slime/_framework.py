from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path


def _is_available(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def _detect_framework() -> str:
    # Custom hooks are imported from inside one of these rollout managers. Use
    # that execution boundary instead of guessing from which packages happen to
    # be installed in the image.
    for package in ("slime", "miles"):
        if f"{package}.ray.rollout" in sys.modules:
            return package

    # Ray can deserialize RolloutManager without importing its defining module.
    # The native Slime rollout module is loaded before it calls custom hooks.
    if any(
        name in sys.modules
        for name in ("slime.rollout.sglang_rollout", "slime.data.batch_builder")
    ):
        return "slime"

    available = [package for package in ("slime", "miles") if _is_available(package)]
    if len(available) == 1:
        return available[0]
    if not available:
        raise ModuleNotFoundError("previsit requires either slime or miles")

    # Preserve the Miles default for direct imports outside a rollout runtime.
    return "miles"


FRAMEWORK = _detect_framework()
Sample = importlib.import_module(f"{FRAMEWORK}.utils.types").Sample
post = importlib.import_module(f"{FRAMEWORK}.utils.http_utils").post


def get_rollout_data_source_base():
    module_name = f"{FRAMEWORK}.rollout.data_source"
    if FRAMEWORK == "slime" and not _is_available(module_name):
        module_name = "slime.data.data_source"
    module = importlib.import_module(module_name)
    return module.RolloutDataSourceWithBuffer


def get_generate_state(args):
    module = importlib.import_module(f"{FRAMEWORK}.rollout.sglang_rollout")
    return module.GenerateState(args)


def compute_routing_headers(args, sample):
    """Use native routing fields without imposing a router policy."""
    if FRAMEWORK == "miles":
        module_name = "miles.rollout.generate_utils.generate_endpoint_utils"
        if _is_available(module_name):
            module = importlib.import_module(module_name)
            native = getattr(module, "compute_routing_headers", None)
            if native is not None:
                return native(args, sample)

    session_id = getattr(sample, "session_id", None)
    if session_id and getattr(args, "router_policy", None) == "consistent_hashing":
        return {"X-SMG-Routing-Key": session_id}
    return None


def get_processing_utils():
    return importlib.import_module(f"{FRAMEWORK}.utils.processing_utils")


def call_processor(processor, text, inputs):
    processing = get_processing_utils()
    if hasattr(processing, "call_processor"):
        return processing.call_processor(processor, text, inputs)
    return processor(text=text, **processing.build_processor_kwargs(inputs))


def extract_multimodal_train_inputs(output):
    processing = get_processing_utils()
    if hasattr(processing, "extract_multimodal_train_inputs"):
        return processing.extract_multimodal_train_inputs(output)
    excluded = {"input_ids", "attention_mask", "mm_token_type_ids"}
    return {key: value for key, value in output.items() if key not in excluded} or None


def load_processor(name_or_path: str):
    return get_processing_utils().load_processor(name_or_path, trust_remote_code=True)


def load_tokenizer(name_or_path: str, *, chat_template_path: str | None = None):
    loader = get_processing_utils().load_tokenizer
    tokenizer = loader(name_or_path, trust_remote_code=True)
    if chat_template_path:
        path = Path(chat_template_path)
        if not path.is_file():
            raise FileNotFoundError(f"chat_template_path not found: {path}")
        tokenizer.chat_template = path.read_text(encoding="utf-8")
    return tokenizer
