"""Independent scripted consultation/chat reward; transport reuses the configured endpoint."""

from importlib import import_module

_EXPORTS = {
    "InteractionRewardInput": ".routing",
    "TurnRewardInput": ".routing",
    "build_reward_input": ".routing",
    "build_turn_reward_inputs": ".routing",
    "score_sample_turns": ".scoring",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
