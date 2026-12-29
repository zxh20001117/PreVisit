from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from api_proxy.api_client import SimulatorClient
from api_proxy.config import ProxyConfig, load_config
from api_proxy.errors import (
    InvalidRequestError,
    QueueWaitTimeoutError,
    ToolProxyError,
)
from api_proxy.rate_limiter import ConcurrencyGate, TokenBucket



def _log_event(level: str, event: str, **fields: Any) -> None:
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "level": level,
        "event": event,
        **fields,
    }
    print(
        json.dumps(record, ensure_ascii=False, default=str, separators=(",", ":")),
        file=sys.stderr,
        flush=True,
    )


class ToolProxyHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 512


class ToolDispatcher:
    def __init__(self, config: ProxyConfig) -> None:
        self.config = config
        self.client = SimulatorClient(config)
        self.limiters = {
            name: TokenBucket(tc.qps, tc.burst) for name, tc in config.tools.items()
        }
        self.gates = {
            name: ConcurrencyGate(tc.max_in_flight) for name, tc in config.tools.items()
        }

    @staticmethod
    def _remaining(deadline: float) -> float:
        return max(deadline - time.monotonic(), 0.0)

    @staticmethod
    def _required_string(arguments: Dict[str, Any], name: str) -> str:
        value = arguments.get(name)
        if not isinstance(value, str) or not value.strip():
            raise InvalidRequestError(f"missing or empty string argument: {name}")
        return value.strip()

    def _execute(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        context: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if tool_name == "user_simulator_init":
            allowed = {"config_path", "record_path", "dialogue_samples_path"}
            if set(arguments) - allowed:
                raise InvalidRequestError(
                    "unsupported simulator initialization argument"
                )
            for name in arguments:
                self._required_string(arguments, name)
            return self.client.initialize_user(arguments)
        if tool_name == "user_simulator":
            if set(arguments) != {"question_type", "question_content"}:
                raise InvalidRequestError(
                    "user_simulator requires only question_type and question_content"
                )
            question_type = self._required_string(arguments, "question_type")
            if question_type != "text":
                raise InvalidRequestError(
                    "question_type=image is reserved and not supported in training"
                )
            question_content = self._required_string(arguments, "question_content")
            if context is None:
                raise InvalidRequestError("user_simulator requires request context")
            if "state_info" in context:
                history = context.get("dialogue_history")
                if not isinstance(context["state_info"], dict):
                    raise InvalidRequestError("context.state_info must be an object")
                if not isinstance(history, list) or not history:
                    raise InvalidRequestError(
                        "context.dialogue_history must be nonempty"
                    )
                # Preserve whitespace: the simulator API matches utterance and history exactly.
                return self.client.user_simulator(
                    arguments["question_content"], context
                )
            patient_record = context.get("patient_record")
            if not isinstance(patient_record, (str, dict)) or not patient_record:
                raise InvalidRequestError("context.patient_record is required")
            history = context.get("dialogue_history", [])
            if not isinstance(history, list):
                raise InvalidRequestError("context.dialogue_history must be a list")
            for index, turn in enumerate(history):
                if not isinstance(turn, dict) or turn.get("role") not in {
                    "doctor",
                    "patient",
                }:
                    raise InvalidRequestError(f"invalid dialogue_history turn: {index}")
                if (
                    not isinstance(turn.get("content"), str)
                    or not turn["content"].strip()
                ):
                    raise InvalidRequestError(
                        f"empty dialogue_history content: {index}"
                    )
            return self.client.user_simulator(question_content, context)
        raise InvalidRequestError(f"unhandled tool: {tool_name}")

    def dispatch(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
        request_id: str = "",
    ) -> Dict[str, Any]:
        # Both operations consume the same simulator capacity and retry budget.
        capacity_name = (
            "user_simulator" if tool_name == "user_simulator_init" else tool_name
        )
        if capacity_name not in self.config.tools:
            raise InvalidRequestError(f"unknown tool: {tool_name}")

        request_id = request_id or uuid4().hex
        tool_config = self.config.tools[capacity_name]
        queued_at = time.monotonic()
        deadline = queued_at + tool_config.queue_timeout_s
        limiter = self.limiters[capacity_name]
        gate = self.gates[capacity_name]

        acquired_at = None
        attempts = 0
        while True:
            if attempts:
                backoff_s = tool_config.retry_backoff_s * (2 ** (attempts - 1))
                remaining = self._remaining(deadline)
                if backoff_s >= remaining:
                    raise QueueWaitTimeoutError(
                        f"retry deadline exceeded for tool {tool_name}",
                        attempts=attempts,
                    )
                time.sleep(backoff_s)

            wait_kind = "retry QPS" if attempts else "QPS"
            if not limiter.acquire(self._remaining(deadline)):
                raise QueueWaitTimeoutError(
                    f"{wait_kind} wait timeout for tool {tool_name}",
                    attempts=attempts,
                )
            if not gate.acquire(self._remaining(deadline)):
                raise QueueWaitTimeoutError(
                    f"concurrency wait timeout for tool {tool_name}",
                    attempts=attempts,
                )
            if acquired_at is None:
                acquired_at = time.monotonic()

            attempts += 1
            try:
                result = self._execute(tool_name, arguments, context)
                break
            except ToolProxyError as exc:
                exc.attempts = attempts
                if not exc.retryable or attempts > tool_config.max_retries:
                    raise
                _log_event(
                    "WARNING",
                    "upstream_retry",
                    request_id=request_id,
                    tool_name=tool_name,
                    attempt=attempts,
                    max_attempts=tool_config.max_retries + 1,
                    error_code=exc.error_code,
                    error=str(exc),
                )
            finally:
                gate.release()

        if attempts > 1:
            _log_event(
                "INFO",
                "upstream_recovered",
                request_id=request_id,
                tool_name=tool_name,
                attempts=attempts,
            )
        response = {
            "success": True,
            "tool_name": tool_name,
            "arguments": arguments,
            "result": result,
            "request_id": request_id,
            "attempts": attempts,
            "retry_count": attempts - 1,
            "queue_latency_ms": int(((acquired_at or queued_at) - queued_at) * 1000),
            "proxy_latency_ms": int((time.monotonic() - queued_at) * 1000),
        }
        if tool_name == "user_simulator":
            response["result_is_user_turn"] = True
        return response


def _json_response(
    handler: BaseHTTPRequestHandler, status: int, payload: Dict[str, Any]
) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request_id = str(payload.get("request_id") or getattr(handler, "request_id", ""))
    try:
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        if request_id:
            handler.send_header("X-Request-ID", request_id)
        handler.end_headers()
        handler.wfile.write(body)
    except (BrokenPipeError, ConnectionResetError) as exc:
        _log_event(
            "ERROR",
            "client_disconnected",
            request_id=request_id,
            client_ip=handler.client_address[0],
            path=handler.path,
            response_status=status,
            error=f"{type(exc).__name__}: {exc}",
        )


def _parse_arguments(raw: Any) -> Dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        parsed = json.loads(raw) if raw else {}
        if not isinstance(parsed, dict):
            raise ValueError("function arguments JSON must decode to an object")
        return parsed
    raise ValueError("arguments must be an object or JSON string")


def _parse_context(raw: Any) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("context must be a JSON object")
    return raw


def _extract_one(body: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    if "tool_call" in body:
        body = body["tool_call"]
    if "function" in body and isinstance(body["function"], dict):
        fn = body["function"]
        return str(fn.get("name") or body.get("name")), _parse_arguments(
            fn.get("arguments")
        )
    name = body.get("name") or body.get("tool_name")
    if not name:
        raise ValueError("missing tool name; expected name/tool_name/function.name")
    args = body.get("arguments", body.get("args", {}))
    return str(name), _parse_arguments(args)


def _extract_many(body: Dict[str, Any]) -> List[Dict[str, Any]]:
    calls = body.get("tool_calls") or body.get("calls")
    if isinstance(calls, list):
        return calls
    message = body.get("message")
    if isinstance(message, dict) and isinstance(message.get("tool_calls"), list):
        return message["tool_calls"]
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        first_message = (
            choices[0].get("message") if isinstance(choices[0], dict) else None
        )
        if isinstance(first_message, dict) and isinstance(
            first_message.get("tool_calls"), list
        ):
            return first_message["tool_calls"]
    raise ValueError(
        "tool_calls/calls must be a list, or use message.tool_calls / choices[0].message.tool_calls"
    )


def _make_handler(dispatcher: ToolDispatcher):
    class Handler(BaseHTTPRequestHandler):
        server_version = "PreVisitProxy/0.2"

        def log_message(self, fmt: str, *args: Any) -> None:
            request_id = getattr(self, "request_id", "-")
            print(
                f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} "
                f"request_id={request_id} client={self.address_string()} "
                f"{fmt % args}",
                flush=True,
            )

        def _start_request(self) -> None:
            self.request_id = self.headers.get("X-Request-ID") or uuid4().hex

        def _log_failure(
            self,
            error: ToolProxyError,
            tool_name: str,
            arguments: Dict[str, Any],
            *,
            include_traceback: bool = True,
        ) -> None:
            fields: Dict[str, Any] = {
                "request_id": self.request_id,
                "client_ip": self.client_address[0],
                "path": self.path,
                "tool_name": tool_name,
                "response_status": error.status_code,
                "error_code": error.error_code,
                "retryable": error.retryable,
                "attempts": error.attempts,
                "error": str(error),
            }
            if include_traceback:
                fields["traceback"] = traceback.format_exc(limit=8)
            _log_event("ERROR", "request_failed", **fields)

        def do_GET(self) -> None:
            self._start_request()
            if self.path == "/health":
                return _json_response(
                    self,
                    200,
                    {
                        "success": True,
                        "dry_run": dispatcher.config.dry_run,
                        "request_id": self.request_id,
                    },
                )
            if self.path == "/v1/tools":
                return _json_response(
                    self,
                    200,
                    {
                        "success": True,
                        "tools": sorted(dispatcher.config.tools),
                        "request_id": self.request_id,
                    },
                )
            return _json_response(
                self,
                404,
                {
                    "success": False,
                    "error_code": "not_found",
                    "error": "not found",
                    "request_id": self.request_id,
                },
            )

        def do_POST(self) -> None:
            self._start_request()
            name = ""
            arguments: Dict[str, Any] = {}
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                if not isinstance(body, dict):
                    raise InvalidRequestError("request body must be a JSON object")
                if self.path == "/v1/tool-call":
                    name, arguments = _extract_one(body)
                    context = _parse_context(body.get("context"))
                    result = dispatcher.dispatch(
                        name,
                        arguments,
                        context=context,
                        request_id=self.request_id,
                    )
                    return _json_response(self, 200, result)
                if self.path == "/v1/tool-calls":
                    calls = _extract_many(body)
                    results: List[Dict[str, Any]] = []
                    for index, call in enumerate(calls, start=1):
                        name, arguments = _extract_one(call)
                        context = _parse_context(
                            call.get("context", body.get("context"))
                        )
                        results.append(
                            dispatcher.dispatch(
                                name,
                                arguments,
                                context=context,
                                request_id=f"{self.request_id}-{index}",
                            )
                        )
                    return _json_response(
                        self,
                        200,
                        {
                            "success": True,
                            "results": results,
                            "request_id": self.request_id,
                        },
                    )
                return _json_response(
                    self,
                    404,
                    {
                        "success": False,
                        "error_code": "not_found",
                        "error": "not found",
                        "request_id": self.request_id,
                    },
                )
            except ToolProxyError as exc:
                self._log_failure(exc, name, arguments)
                return _json_response(
                    self,
                    exc.status_code,
                    exc.as_payload(self.request_id, name),
                )
            except (KeyError, TypeError, ValueError) as exc:
                error = InvalidRequestError(f"{type(exc).__name__}: {exc}")
                self._log_failure(error, name, arguments)
                return _json_response(
                    self,
                    error.status_code,
                    error.as_payload(self.request_id, name),
                )
            except Exception as exc:
                error = ToolProxyError(
                    f"internal proxy error; see server log request_id={self.request_id}"
                )
                self._log_failure(error, name, arguments)
                _log_event(
                    "ERROR",
                    "internal_exception",
                    request_id=self.request_id,
                    exception_type=type(exc).__name__,
                    exception=str(exc),
                )
                return _json_response(
                    self,
                    error.status_code,
                    error.as_payload(self.request_id, name),
                )

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Patient simulator proxy")
    parser.add_argument("--config", default=None, help="Path to JSON config file")
    args = parser.parse_args()
    config = load_config(args.config)
    server = ToolProxyHTTPServer(
        (config.host, config.port), _make_handler(ToolDispatcher(config))
    )
    print(
        f"Patient proxy listening on http://{config.host}:{config.port} dry_run={config.dry_run}"
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
