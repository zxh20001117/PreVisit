"""Shared exception types for remote reward judges."""


class TransientLLMError(RuntimeError):
    """A temporary remote failure remained after retries."""


class LLMTimeoutError(TransientLLMError):
    """API exhausted its retries and the final attempt timed out."""

    def __init__(self, message: str, *, attempts: int = 1):
        super().__init__(message)
        self.attempts = attempts


class NonRetryableLLMError(RuntimeError):
    """The remote request is invalid and retrying cannot fix it."""


class InvalidJudgeResponseError(RuntimeError):
    """The judge returned content that does not match the scoring contract."""
