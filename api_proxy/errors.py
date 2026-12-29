from __future__ import annotations

from typing import Any, Dict, Optional


class ToolProxyError(RuntimeError):
    status_code = 500
    error_code = "proxy_error"
    retryable = False

    def __init__(
        self,
        message: str,
        *,
        attempts: int = 0,
        upstream_status_code: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.upstream_status_code = upstream_status_code

    def as_payload(self, request_id: str, tool_name: str = "") -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "success": False,
            "error_code": self.error_code,
            "error": str(self),
            "retryable": self.retryable,
            "request_id": request_id,
        }
        if tool_name:
            payload["tool_name"] = tool_name
        if self.attempts:
            payload["attempts"] = self.attempts
        if self.upstream_status_code is not None:
            payload["upstream_status_code"] = self.upstream_status_code
        return payload


class InvalidRequestError(ToolProxyError):
    status_code = 400
    error_code = "invalid_request"


class QueueWaitTimeoutError(ToolProxyError):
    status_code = 429
    error_code = "queue_wait_timeout"
    retryable = True


class UpstreamConnectionError(ToolProxyError):
    status_code = 502
    error_code = "upstream_connection_error"
    retryable = True


class UpstreamResponseError(ToolProxyError):
    status_code = 502
    error_code = "upstream_response_error"
    retryable = True


class UpstreamTimeoutError(ToolProxyError):
    status_code = 504
    error_code = "upstream_timeout"
    retryable = True


class UpstreamHTTPError(ToolProxyError):
    status_code = 502
    error_code = "upstream_http_error"

    def __init__(self, upstream_status_code: int, message: str) -> None:
        super().__init__(message, upstream_status_code=upstream_status_code)
        self.retryable = upstream_status_code == 429 or upstream_status_code >= 500
