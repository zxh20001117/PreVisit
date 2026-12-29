from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class ToolConfig:
    qps: float = 1.0
    burst: int = 1
    queue_timeout_s: float = 900.0
    connect_timeout_s: float = 10.0
    timeout_s: float = 120.0
    max_in_flight: int = 1
    max_retries: int = 2
    retry_backoff_s: float = 1.0

    def __post_init__(self) -> None:
        if self.qps <= 0:
            raise ValueError("tool qps must be positive")
        if self.burst < 1:
            raise ValueError("tool burst must be at least 1")
        if (
            self.queue_timeout_s <= 0
            or self.connect_timeout_s <= 0
            or self.timeout_s <= 0
        ):
            raise ValueError("tool timeouts must be positive")
        if self.max_in_flight < 1:
            raise ValueError("tool max_in_flight must be at least 1")
        if self.max_retries < 0 or self.retry_backoff_s < 0:
            raise ValueError("tool retry settings must not be negative")


@dataclass
class ProxyConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    user_simulator_url: str = "http://127.0.0.1:7319/simulate"
    dry_run: bool = False
    tools: Dict[str, ToolConfig] = field(
        default_factory=lambda: {
            "user_simulator": ToolConfig(
                qps=2.0,
                burst=2,
                queue_timeout_s=900.0,
                connect_timeout_s=10.0,
                timeout_s=180.0,
                max_in_flight=16,
                max_retries=2,
                retry_backoff_s=1.0,
            ),
        }
    )


def _tool_config(raw: Dict[str, Any], fallback: ToolConfig) -> ToolConfig:
    return ToolConfig(
        qps=float(raw.get("qps", fallback.qps)),
        burst=int(raw.get("burst", fallback.burst)),
        queue_timeout_s=float(raw.get("queue_timeout_s", fallback.queue_timeout_s)),
        connect_timeout_s=float(
            raw.get("connect_timeout_s", fallback.connect_timeout_s)
        ),
        timeout_s=float(raw.get("timeout_s", fallback.timeout_s)),
        max_in_flight=int(raw.get("max_in_flight", fallback.max_in_flight)),
        max_retries=int(raw.get("max_retries", fallback.max_retries)),
        retry_backoff_s=float(raw.get("retry_backoff_s", fallback.retry_backoff_s)),
    )


def load_config(path: Optional[str] = None) -> ProxyConfig:
    cfg = ProxyConfig()
    raw: Dict[str, Any] = {}
    if path:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))

    cfg.host = os.getenv("PREVISIT_PROXY_HOST", raw.get("host", cfg.host))
    cfg.port = int(os.getenv("PREVISIT_PROXY_PORT", raw.get("port", cfg.port)))
    cfg.user_simulator_url = os.getenv(
        "PREVISIT_USER_SIMULATOR_URL",
        raw.get("user_simulator_url", cfg.user_simulator_url),
    ).rstrip("/")
    cfg.dry_run = os.getenv(
        "PREVISIT_DRY_RUN", str(raw.get("dry_run", cfg.dry_run))
    ).lower() in {"1", "true", "yes", "y"}

    raw_tools = raw.get("tools", {}) if isinstance(raw.get("tools"), dict) else {}
    for name, fallback in list(cfg.tools.items()):
        if isinstance(raw_tools.get(name), dict):
            cfg.tools[name] = _tool_config(raw_tools[name], fallback)
    return cfg
