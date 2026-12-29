from __future__ import annotations

import time
from collections.abc import Mapping
from queue import Empty, LifoQueue
from typing import Any, Dict
from urllib.parse import urljoin

import requests

from api_proxy.config import ProxyConfig
from api_proxy.errors import (
    UpstreamConnectionError,
    UpstreamHTTPError,
    UpstreamResponseError,
    UpstreamTimeoutError,
)


class SimulatorClient:
    def __init__(self, config: ProxyConfig) -> None:
        self.config = config
        self._sessions: LifoQueue[requests.Session] = LifoQueue()

    def _acquire_session(self) -> requests.Session:
        try:
            return self._sessions.get_nowait()
        except Empty:
            return requests.Session()

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        return headers

    def initialize_user(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        return self._post(
            "user_simulator",
            urljoin(self.config.user_simulator_url, "init"),
            dict(arguments),
            include_latency=False,
        )

    def user_simulator(
        self,
        question_content: str,
        context: Mapping[str, Any],
    ) -> Dict[str, Any]:
        if "state_info" in context:
            payload = {
                "agent_utterance": question_content,
                "dialogue_history": context["dialogue_history"],
                "state_info": context["state_info"],
            }
            if "agent_declaration" in context:
                payload["agent_declaration"] = context["agent_declaration"]
            return self._post(
                "user_simulator",
                self.config.user_simulator_url,
                payload,
                include_latency=False,
            )
        payload: Dict[str, Any] = {
            "doctor_question": question_content,
            "dialogue_history": context.get("dialogue_history", []),
            "patient_record": context["patient_record"],
        }
        for key in ("patient_profile", "patient_knowledge", "response_style"):
            value = context.get(key)
            if value is not None:
                payload[key] = value
        if self.config.dry_run:
            return {
                "reply": "最近就是这样，其他的我暂时想不起来。",
                "model": "dry-run",
                "request": payload,
            }
        return self._post(
            "user_simulator",
            self.config.user_simulator_url,
            payload,
        )

    def _post(
        self,
        tool_name: str,
        url: str,
        payload: Dict[str, Any],
        *,
        include_latency: bool = True,
    ) -> Dict[str, Any]:
        tool_config = self.config.tools[tool_name]
        timeout = (tool_config.connect_timeout_s, tool_config.timeout_s)
        if self.config.dry_run:
            return {"success": True, "dry_run": True, "url": url, "payload": payload}
        started = time.monotonic()
        session = self._acquire_session()
        reusable = False
        try:
            resp = session.post(
                url,
                headers=self._headers(),
                json=payload,
                timeout=timeout,
            )
            reusable = True
        except requests.Timeout as exc:
            raise UpstreamTimeoutError(
                "upstream request timed out "
                f"(connect={timeout[0]:g}s, read={timeout[1]:g}s): {exc}"
            ) from exc
        except requests.ConnectionError as exc:
            raise UpstreamConnectionError(f"upstream connection failed: {exc}") from exc
        except requests.RequestException as exc:
            raise UpstreamConnectionError(
                f"upstream request failed: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            if reusable:
                self._sessions.put(session)
            else:
                session.close()

        latency_ms = int((time.monotonic() - started) * 1000)
        try:
            data = resp.json()
        except ValueError as exc:
            raise UpstreamResponseError(
                f"upstream returned non-JSON response status={resp.status_code} "
                f"body={resp.text[:500]!r}"
            ) from exc

        if resp.status_code >= 400:
            message = (
                data.get("message") or data.get("detail") or str(data)
                if isinstance(data, dict)
                else str(data)
            )
            raise UpstreamHTTPError(
                resp.status_code,
                f"upstream HTTP {resp.status_code}: {str(message)[:500]}",
            )
        if not isinstance(data, dict):
            raise UpstreamResponseError(
                f"upstream JSON response must be an object, got {type(data).__name__}"
            )
        if include_latency:
            data.setdefault("latency_ms", latency_ms)
        return data
