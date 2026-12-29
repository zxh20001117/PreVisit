"""Start the training simulator and proxy, then run standalone API evaluation."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

import yaml

REPO_DIR = Path(__file__).resolve().parents[1]
LOCALHOST = "127.0.0.1"
EVALUATOR_MODULE = "previsit.evaluation.api_evaluation"
RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
KEY_NAME_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
ENV_FILE = REPO_DIR / "evaluation" / ".env"
CANDIDATE_KEY_ENV = "PREVISIT_EVAL_CHAT_API_KEY"

_SECTIONS = {
    "services": (
        {"proxy_config"},
        {
            "simulator_dir",
            "simulator_config",
            "simulator_port",
            "proxy_port",
            "startup_timeout_s",
        },
    ),
    "chat": (
        {"provider", "base_url", "model"},
        {
            "key_name", "api_key_env", "extra_body", "temperature", "top_p",
            "max_tokens", "require_no_reasoning",
        },
    ),
    "data": (set(), {"dataset", "datasets", "system_prompt"}),
    "reward": ({"hook", "config"}, set()),
    "run": (
        {"run_id", "output_root"},
        {
            "concurrency", "rollout_concurrency", "simulator_concurrency",
            "judge_concurrency", "judge_base_url",
            "limit", "max_turns", "ray_address",
        },
    ),
}


@dataclass(frozen=True)
class LaunchSettings:
    proxy_config: Path
    simulator_dir: Path
    simulator_config: Path
    simulator_port: int
    proxy_port: int
    startup_timeout: float
    output_dir: Path
    evaluator_args: tuple[str, ...]
    chat_key_name: str | None = None
    judge_only: bool = False


def _text(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _path(value, field: str) -> Path:
    path = Path(_text(value, field))
    if not path.is_absolute():
        path = REPO_DIR / path
    return path.resolve()


def _existing_file(value, field: str) -> Path:
    path = _path(value, field)
    if not path.is_file():
        raise FileNotFoundError(f"{field} file does not exist: {path}")
    return path


def _integer(value, field: str, *, maximum: int | None = None) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    if maximum is not None and value > maximum:
        raise ValueError(f"{field} must be at most {maximum}")
    return value


def _number(value, field: str) -> float:
    if type(value) not in {int, float} or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def _config_sections(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != set(_SECTIONS):
        raise ValueError(
            "config requires services, chat, data, reward, and run sections"
        )
    for name, (required, optional) in _SECTIONS.items():
        section = config[name]
        if not isinstance(section, dict) or any(
            not isinstance(key, str) for key in section
        ):
            raise ValueError(f"{name} must be a mapping with string keys")
        missing = required - section.keys()
        unknown = section.keys() - required - optional
        if missing or unknown:
            raise ValueError(
                f"{name} missing keys {sorted(missing)}, unknown keys {sorted(unknown)}"
            )
    return config


def _key_name(value, field: str) -> str:
    name = _text(value, field)
    if not KEY_NAME_PATTERN.fullmatch(name):
        raise ValueError(f"{field} must contain an environment variable name")
    return name


def _chat_args(chat: dict) -> list[str]:
    args = ["--chat-provider", _text(chat["provider"], "chat.provider")]
    for field in ("base_url", "model"):
        args.extend(
            (f"--{field.replace('_', '-')}", _text(chat[field], f"chat.{field}"))
        )
    if ("key_name" in chat) == ("api_key_env" in chat):
        raise ValueError("chat requires exactly one of key_name or api_key_env")
    key_env = (
        CANDIDATE_KEY_ENV
        if "key_name" in chat
        else _key_name(chat["api_key_env"], "chat.api_key_env")
    )
    args.extend(("--api-key-env", key_env))
    strict = chat.get("require_no_reasoning", False)
    if type(strict) is not bool:
        raise ValueError("chat.require_no_reasoning must be a boolean")
    if strict:
        if chat["provider"] != "openai":
            raise ValueError("chat.require_no_reasoning needs the openai provider")
        args.append("--require-no-reasoning")
    for key in ("temperature", "top_p"):
        if chat.get(key) is None:
            continue
        value = _number(chat[key], f"chat.{key}")
        if (key == "temperature" and value < 0) or (
            key == "top_p" and not 0 < value <= 1
        ):
            raise ValueError("require nonnegative temperature and top_p in (0, 1]")
        args.extend((f"--{key.replace('_', '-')}", str(value)))
    if chat.get("max_tokens") is not None:
        args.extend(
            ("--max-tokens", str(_integer(chat["max_tokens"], "chat.max_tokens")))
        )
    if chat.get("extra_body") is not None:
        if not isinstance(chat["extra_body"], dict):
            raise ValueError("chat.extra_body must be a mapping")
        args.extend(("--extra-body", json.dumps(chat["extra_body"], allow_nan=False)))
    return args


def load_settings(
    path: Path,
    *,
    limit: int | None = None,
    skip_fail: bool = False,
    judge_only: bool = False,
    rollout_only: bool = False,
) -> LaunchSettings | tuple[LaunchSettings, ...]:
    specs = _config_sections(path)
    data = specs["data"]
    if judge_only and rollout_only:
        raise ValueError("choose only one of judge-only and rollout-only")
    options = {
        "limit": limit, "skip_fail": skip_fail,
        "judge_only": judge_only, "rollout_only": rollout_only,
    }
    if ("dataset" in data) == ("datasets" in data):
        raise ValueError("data requires exactly one of dataset or datasets")
    if "dataset" in data:
        return _load_settings(specs, **options)

    datasets = data["datasets"]
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("data.datasets must be a nonempty mapping")
    run = specs["run"]
    run_id = _text(run["run_id"], "run.run_id")
    settings = []
    for name, dataset in datasets.items():
        name = _text(name, "data.datasets name")
        if RUN_ID_PATTERN.fullmatch(name) is None:
            raise ValueError(f"invalid dataset name: {name}")
        if (
            not isinstance(dataset, dict)
            or "dataset" not in dataset
            or dataset.keys() - {"dataset", "system_prompt", "run_id"}
        ):
            raise ValueError(f"data.datasets.{name} requires dataset and allows system_prompt and run_id")
        item_specs = {
            **specs,
            "data": {
                "dataset": dataset["dataset"],
                "system_prompt": dataset.get("system_prompt", data.get("system_prompt")),
            },
            "run": {**run, "run_id": dataset.get("run_id", f"{run_id}-{name}")},
        }
        settings.append(_load_settings(item_specs, **options))
    output_dirs = {item.output_dir.resolve() for item in settings}
    if len(output_dirs) != len(settings):
        raise ValueError("each dataset must use a distinct output directory")
    return tuple(settings)


def _load_settings(specs, *, limit, skip_fail, judge_only, rollout_only=False) -> LaunchSettings:
    services, chat, data, reward, run = (specs[key] for key in _SECTIONS)
    proxy_config = _existing_file(services["proxy_config"], "services.proxy_config")
    simulator_dir = _path(
        services.get("simulator_dir", str(REPO_DIR / "simulator")),
        "services.simulator_dir",
    )
    _existing_file(str(simulator_dir / "main.py"), "simulator entry point")
    simulator_config = _existing_file(
        services.get(
            "simulator_config", str(simulator_dir / "patient_simulator/simulator.yaml")
        ),
        "services.simulator_config",
    )
    simulator_port = _integer(
        services.get("simulator_port", 17319), "services.simulator_port", maximum=65535
    )
    proxy_port = _integer(
        services.get("proxy_port", 18765), "services.proxy_port", maximum=65535
    )
    if simulator_port == proxy_port:
        raise ValueError("simulator and proxy ports must be different")
    timeout = _number(
        services.get("startup_timeout_s", 30), "services.startup_timeout_s"
    )
    if timeout <= 0:
        raise ValueError("services.startup_timeout_s must be positive")

    run_id = _text(run["run_id"], "run.run_id")
    if RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise ValueError(
            "run.run_id must start with a letter or digit and use only letters, digits, '.', '_' or '-' (up to 128 characters)"
        )
    result_dir = _path(run["output_root"], "run.output_root") / run_id
    evaluator_args = [
        str(_existing_file(data["dataset"], "data.dataset")),
        *_chat_args(chat),
        "--reward-hook",
        _text(reward["hook"], "reward.hook"),
        "--reward-config",
        str(_existing_file(reward["config"], "reward.config")),
        "--output-dir",
        str(result_dir),
        "--resume",
    ]
    if skip_fail:
        evaluator_args.append("--skip-fail")
    if judge_only:
        if not (result_dir / "trajectory/0.jsonl").is_file():
            raise ValueError(f"no saved trajectories in {result_dir}")
        evaluator_args.append("--judge-only")
    if rollout_only:
        evaluator_args.append("--rollout-only")
    if data.get("system_prompt") is not None:
        prompt = _existing_file(data["system_prompt"], "data.system_prompt")
        evaluator_args.extend(("--system-prompt", str(prompt)))
    if run.get("judge_base_url") is not None:
        evaluator_args.extend((
            "--judge-base-url", _text(run["judge_base_url"], "run.judge_base_url")
        ))
    ray_address = run.get("ray_address", "local")
    if ray_address is not None:
        evaluator_args.extend(("--ray-address", _text(ray_address, "run.ray_address")))
    run = {**run, "limit": limit if limit is not None else run.get("limit")}
    for key in (
        "concurrency", "rollout_concurrency", "simulator_concurrency",
        "judge_concurrency", "limit", "max_turns",
    ):
        if run.get(key) is not None:
            evaluator_args.extend(
                (f"--{key.replace('_', '-')}", str(_integer(run[key], f"run.{key}")))
            )
    return LaunchSettings(
        proxy_config=proxy_config,
        simulator_dir=simulator_dir,
        simulator_config=simulator_config,
        simulator_port=simulator_port,
        proxy_port=proxy_port,
        startup_timeout=timeout,
        output_dir=result_dir,
        judge_only=judge_only,
        evaluator_args=tuple(evaluator_args),
        chat_key_name=_key_name(chat["key_name"], "chat.key_name")
        if "key_name" in chat
        else None,
    )


def _ensure_port_free(port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((LOCALHOST, port))
        except OSError as exc:
            raise OSError(f"cannot use {LOCALHOST}:{port}: {exc.strerror}") from exc


def _wait_healthy(
    name: str, process: subprocess.Popen, url: str, timeout: float
) -> None:
    # Health checks are local even when the evaluation shell uses an HTTP proxy.
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        if (status := process.poll()) is not None:
            raise RuntimeError(f"{name} exited before readiness with status {status}")
        try:
            with opener.open(url, timeout=min(1.0, remaining)) as response:
                if response.status == 200 and process.poll() is None:
                    return
        except (TimeoutError, URLError):
            pass
        time.sleep(min(0.25, remaining))
    raise TimeoutError(f"{name} health check timed out: {url}")


def _start_process(command, sig: signal.Signals, **kwargs) -> subprocess.Popen:
    if sys.platform == "linux":
        command = [
            sys.executable,
            str(Path(__file__).with_name("_child.py")),
            str(os.getpid()),
            str(int(sig)),
            *command,
        ]
    return subprocess.Popen(command, start_new_session=True, **kwargs)


def _stop_process(process: subprocess.Popen, sig: signal.Signals) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, sig)
        process.wait(timeout=10)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        process.wait(timeout=5)


def _environment(settings: LaunchSettings) -> dict[str, str]:
    from previsit.reward.llm_config import SNAPSHOT_ENV, from_proxy_file

    config = from_proxy_file(settings.proxy_config)
    service_hashes = [
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (
            settings.proxy_config,
            settings.simulator_config,
            settings.simulator_dir / "main.py",
        )
    ]
    service_config_digest = hashlib.sha256("".join(service_hashes).encode()).hexdigest()
    inherited = os.environ.get("PYTHONPATH")
    python_path = os.pathsep.join(filter(None, (str(REPO_DIR.parent), inherited)))
    return {
        **os.environ,
        "PYTHONPATH": python_path,
        "PYTHONUNBUFFERED": "1",
        "NO_PROXY": _local_proxy_exclusions("NO_PROXY", "no_proxy"),
        "no_proxy": _local_proxy_exclusions("no_proxy", "NO_PROXY"),
        "PREVISIT_TOOL_PROXY_URL": f"http://{LOCALHOST}:{settings.proxy_port}",
        SNAPSHOT_ENV: "null" if config is None else config.snapshot(),
        "PREVISIT_EVAL_SERVICE_CONFIG_SHA256": service_config_digest,
    }


def _evaluator_environment(
    settings: LaunchSettings, env: dict[str, str]
) -> dict[str, str]:
    if settings.chat_key_name is None:
        return env
    from dotenv import dotenv_values

    values = dotenv_values(ENV_FILE, interpolate=False)
    key = values.get(settings.chat_key_name)
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"set {settings.chat_key_name} in {ENV_FILE}")
    return {**env, CANDIDATE_KEY_ENV: key}


def _local_proxy_exclusions(primary: str, secondary: str) -> str:
    existing = os.environ.get(primary) or os.environ.get(secondary) or ""
    if existing.strip() == "*":
        return "*"
    entries = [host.strip() for host in existing.split(",") if host.strip()]
    return ",".join(dict.fromkeys((*entries, "localhost", LOCALHOST)))


def run(settings: LaunchSettings) -> int:
    output_dir = settings.output_dir
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = output_dir / ".launch"
    lock.touch(mode=0o600, exist_ok=True)
    # Lock a persistent inode. The kernel releases the lock on process exit,
    # including interruption before the launcher can run its cleanup.
    with lock.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FileExistsError(
                f"evaluation run is already active: {output_dir}"
            ) from exc
        return _run_locked(settings)


def _run_evaluator(settings: LaunchSettings, env: dict[str, str]) -> int:
    evaluator = _start_process(
        [sys.executable, "-m", EVALUATOR_MODULE, *settings.evaluator_args],
        signal.SIGINT,
        cwd=REPO_DIR,
        env=env,
    )
    try:
        status = evaluator.wait()
        return 128 - status if status < 0 else status
    finally:
        try:
            _stop_process(evaluator, signal.SIGINT)
        except subprocess.TimeoutExpired:
            print(f"Process group {evaluator.pid} did not stop", file=sys.stderr)


def _run_locked(settings: LaunchSettings) -> int:
    env = _environment(settings)
    if settings.judge_only:
        return _run_evaluator(settings, env)
    evaluator_env = _evaluator_environment(settings, env)
    for port in (settings.simulator_port, settings.proxy_port):
        _ensure_port_free(port)

    proxy_config = str(settings.proxy_config)
    simulator_url = f"http://{LOCALHOST}:{settings.simulator_port}"
    processes: list[tuple[subprocess.Popen, signal.Signals]] = []
    log_root = settings.output_dir / "service_logs"
    log_root.mkdir(mode=0o700, exist_ok=True)
    attempt_prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    logs = Path(mkdtemp(prefix=attempt_prefix, dir=log_root))
    print(f"Service logs: {logs}", file=sys.stderr)
    services = (
        (
            "simulator",
            [
                sys.executable,
                str(REPO_DIR / "reward/llm_config.py"),
                "--proxy-config",
                proxy_config,
                "--simulator-command",
                sys.executable,
                "-u",
                "main.py",
            ],
            settings.simulator_dir,
            {
                **env,
                "PATIENT_SIMULATOR_CONFIG": str(settings.simulator_config),
                "PORT": str(settings.simulator_port),
            },
            f"{simulator_url}/healthz",
        ),
        (
            "proxy",
            [sys.executable, "-u", "-m", "api_proxy.server", "--config", proxy_config],
            REPO_DIR,
            {
                **env,
                "PYTHONPATH": os.pathsep.join((str(REPO_DIR), env["PYTHONPATH"])),
                "PREVISIT_PROXY_HOST": LOCALHOST,
                "PREVISIT_PROXY_PORT": str(settings.proxy_port),
                "PREVISIT_USER_SIMULATOR_URL": f"{simulator_url}/simulate",
            },
            f"{env['PREVISIT_TOOL_PROXY_URL']}/health",
        ),
    )
    try:
        for name, command, cwd, service_env, health in services:
            with (logs / f"{name}.log").open("wb") as log:
                process = _start_process(
                    command,
                    signal.SIGTERM,
                    cwd=cwd,
                    env=service_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            processes.append((process, signal.SIGTERM))
            _wait_healthy(name, process, health, settings.startup_timeout)
        return _run_evaluator(settings, evaluator_env)
    finally:
        for process, sig in reversed(processes):
            try:
                _stop_process(process, sig)
            except subprocess.TimeoutExpired:
                print(f"Process group {process.pid} did not stop", file=sys.stderr)


class _Terminated(KeyboardInterrupt):
    def __init__(self, signum):
        self.signum = signum


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="one-click evaluation YAML")
    parser.add_argument("--limit", type=int, help="override the configured case limit")
    parser.add_argument(
        "--skip-fail",
        action="store_true",
        help="skip saved unscored failures on resume",
    )
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument(
        "--judge-only", action="store_true", help="score existing unscored trajectories"
    )
    phase.add_argument(
        "--rollout-only", action="store_true", help="generate trajectories without scoring"
    )
    args = parser.parse_args(argv)

    received_signal = None

    def handle_termination(signum, _frame):
        nonlocal received_signal
        if received_signal is None:
            received_signal = signum
            raise _Terminated(signum)

    previous_handlers = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous_handlers[sig] = signal.signal(sig, handle_termination)
        settings = load_settings(
            args.config,
            limit=args.limit,
            skip_fail=args.skip_fail,
            judge_only=args.judge_only,
            rollout_only=args.rollout_only,
        )
        if not isinstance(settings, tuple):
            return run(settings)

        exit_code = 0
        for dataset_settings in settings:
            print(f"Evaluation run {dataset_settings.output_dir.name}", file=sys.stderr)
            exit_code = max(exit_code, run(dataset_settings))
        return exit_code
    except _Terminated as exc:
        return 128 + exc.signum
    except KeyboardInterrupt:
        return 128 + signal.SIGINT
    except (
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as exc:
        parser.exit(2, f"Evaluation launch failed: {exc}\n")
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(REPO_DIR.parent))
    raise SystemExit(main())
