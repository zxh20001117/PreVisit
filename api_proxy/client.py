from __future__ import annotations

import os
from typing import Any, Dict, Optional

import requests


class ToolProxyClient:
    def __init__(
        self, base_url: Optional[str] = None, timeout_s: Optional[float] = None
    ) -> None:
        self.base_url = (
            base_url or os.getenv("PREVISIT_TOOL_PROXY_URL") or "http://127.0.0.1:8765"
        ).rstrip("/")
        self.timeout_s = (
            timeout_s
            if timeout_s is not None
            else float(os.getenv("PREVISIT_TOOL_PROXY_TIMEOUT_S", "1200"))
        )

    def _decode_response(self, resp: requests.Response) -> Dict[str, Any]:
        try:
            payload = resp.json()
        except ValueError:
            payload = {"success": False, "error": resp.text[:2000]}
        if resp.status_code >= 400:
            if isinstance(payload, dict):
                payload.setdefault("success", False)
                payload.setdefault("status_code", resp.status_code)
                return payload
            return {
                "success": False,
                "status_code": resp.status_code,
                "error": str(payload),
            }
        if not isinstance(payload, dict):
            return {
                "success": False,
                "error": "proxy response is not a JSON object",
                "data": payload,
            }
        return payload

    def call(
        self,
        name: str,
        arguments: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload = {"name": name, "arguments": arguments}
        if context is not None:
            payload["context"] = context
        resp = requests.post(
            f"{self.base_url}/v1/tool-call",
            json=payload,
            timeout=self.timeout_s,
        )
        return self._decode_response(resp)
