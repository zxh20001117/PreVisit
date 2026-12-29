from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "ToolcallRolloutDataSource",
]

if TYPE_CHECKING:
    from previsit.slime.data_source.sources import (
        ToolcallRolloutDataSource,
    )


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from previsit.slime.data_source import sources

    value = getattr(sources, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
