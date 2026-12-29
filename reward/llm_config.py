"""Immutable reward transport policy, resolved before Ray workers are launched."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

SNAPSHOT_ENV = "PREVISIT_REWARD_LLM_CONFIG_JSON"


@dataclass(frozen=True)
class RewardLLMConfig:
    base_url: str = "http://127.0.0.1:8001/v1"
    model: str = "judge-model"
    auth: str = "none"
    key_name: str | None = None
    qps: float | None = 4.0
    max_in_flight: int = 600
    queue_capacity: int = 10000
    connect_timeout_s: float = 60.0
    read_timeout_s: float = 210.0
    write_timeout_s: float = 90.0
    pool_timeout_s: float = 60.0
    request_timeout_s: float = 600.0
    first_chunk_timeout_s: float = 60.0
    chunk_interval_timeout_s: float = 60.0
    retry_attempts: int = 6
    retry_base_s: float = 1.0
    retry_max_s: float = 30.0
    rate_limit_backoff_s: float = 10.0
    upstream_cooldown_s: float = 10.0
    upstream_retry_s: float = 30.0

    def __post_init__(self):
        if not isinstance(self.base_url, str):
            raise TypeError("reward_llm.base_url must be an HTTP(S) base URL")
        url = urlsplit(self.base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
            or self.base_url.rstrip("/").endswith("/chat/completions")
        ):
            raise ValueError(
                "reward_llm.base_url must be a base URL, usually ending in /v1"
            )
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("reward_llm.model must be nonempty text")
        if not isinstance(self.auth, str) or self.auth not in {"env", "none"}:
            raise ValueError("reward_llm.auth must be env or none")
        if self.key_name is not None and (
            not isinstance(self.key_name, str) or not self.key_name.strip()
        ):
            raise ValueError("reward_llm.key_name must be nonempty text or null")
        if self.auth == "none" and self.key_name is not None:
            raise ValueError(
                "reward_llm.key_name is only valid for env authentication"
            )
        for name in ("max_in_flight", "queue_capacity", "retry_attempts"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"reward_llm.{name} must be a positive integer")
        numeric = [field.name for field in fields(self) if field.name.endswith("_s")]
        if self.qps is not None:
            numeric.append("qps")
        for name in numeric:
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"reward_llm.{name} must be finite and positive")
        if self.retry_base_s > self.retry_max_s:
            raise ValueError("reward_llm.retry_base_s must not exceed retry_max_s")

    @property
    def request_interval(self) -> float:
        return 0.0 if self.qps is None else 1.0 / self.qps

    def to_dict(self) -> dict:
        return asdict(self)

    def snapshot(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def fingerprint(self) -> str:
        return hashlib.sha256(self.snapshot().encode()).hexdigest()

    @classmethod
    def from_dict(cls, value: dict) -> RewardLLMConfig:
        if not isinstance(value, dict):
            raise TypeError("reward_llm must be an object")
        unknown = set(value) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown reward_llm fields: {sorted(unknown)}")
        return cls(**value)


def from_proxy_file(path: str | Path) -> RewardLLMConfig | None:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("proxy configuration must be an object")
    return (
        RewardLLMConfig.from_dict(value["reward_llm"])
        if "reward_llm" in value
        else None
    )


@lru_cache(maxsize=16)
def _parse_snapshot(text: str) -> RewardLLMConfig | None:
    value = json.loads(text)
    return None if value is None else RewardLLMConfig.from_dict(value)


def get_reward_llm_config() -> RewardLLMConfig | None:
    text = os.getenv(SNAPSHOT_ENV)
    return None if text is None else _parse_snapshot(text)


def simulator_environment(config: RewardLLMConfig | None) -> dict[str, str]:
    """Override only the simulator gateway settings; never print credentials."""
    environment = dict(os.environ)
    if config is None:
        return environment
    if config.auth == "env":
        key = os.environ[config.key_name or "JUDGE_API_KEY"]
    else:
        key = "unused"
    environment.update(
        LLM_BASE_URL=config.base_url,
        LLM_MODEL=config.model,
        LLM_API_KEY=key,
        LLM_TIMEOUT_SECONDS=str(config.request_timeout_s),
    )
    return environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy-config", required=True)
    parser.add_argument("--save-dir")
    parser.add_argument("--env-value", action="store_true")
    parser.add_argument("--simulator-command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    config = from_proxy_file(args.proxy_config)
    if args.simulator_command is not None:
        if not args.simulator_command:
            parser.error("--simulator-command requires a command")
        os.execvpe(
            args.simulator_command[0],
            args.simulator_command,
            simulator_environment(config),
        )
        return
    snapshot = "null" if config is None else config.snapshot()
    if args.save_dir:
        folder = Path(args.save_dir)
        folder.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(snapshot.encode()).hexdigest()
        path = folder / f"{digest}.json"
        if path.exists() and path.read_text() != snapshot + "\n":
            raise ValueError(
                "stored reward LLM snapshot does not match its fingerprint"
            )
        if not path.exists():
            path.write_text(snapshot + "\n", encoding="utf-8")
    # --env-value produces a JSON string literal for runtime-env-json interpolation.
    print(json.dumps(snapshot) if args.env_value else snapshot)


if __name__ == "__main__":
    main()
