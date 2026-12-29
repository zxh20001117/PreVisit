from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class TokenBucket:
    qps: float
    burst: int

    def __post_init__(self) -> None:
        self.qps = max(float(self.qps), 0.001)
        self.capacity = max(int(self.burst), 1)
        self.tokens = float(self.capacity)
        self.updated_at = time.monotonic()
        self.condition = threading.Condition()
        self.waiters = deque()

    def acquire(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + max(timeout_s, 0.0)
        ticket = object()
        with self.condition:
            self.waiters.append(ticket)
            while True:
                now = time.monotonic()
                elapsed = now - self.updated_at
                self.updated_at = now
                self.tokens = min(self.capacity, self.tokens + elapsed * self.qps)

                if self.waiters[0] is ticket and self.tokens >= 1.0:
                    self.tokens -= 1.0
                    self.waiters.popleft()
                    self.condition.notify_all()
                    return True

                remaining = deadline - now
                if remaining <= 0:
                    self.waiters.remove(ticket)
                    self.condition.notify_all()
                    return False

                if self.waiters[0] is ticket:
                    token_wait_s = max((1.0 - self.tokens) / self.qps, 0.001)
                    self.condition.wait(timeout=min(token_wait_s, remaining))
                else:
                    self.condition.wait(timeout=remaining)


@dataclass
class ConcurrencyGate:
    limit: int

    def __post_init__(self) -> None:
        self.limit = max(int(self.limit), 1)
        self.active = 0
        self.condition = threading.Condition()
        self.waiters = deque()

    def acquire(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + max(timeout_s, 0.0)
        ticket = object()
        with self.condition:
            self.waiters.append(ticket)
            while True:
                if self.waiters[0] is ticket and self.active < self.limit:
                    self.active += 1
                    self.waiters.popleft()
                    self.condition.notify_all()
                    return True

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.waiters.remove(ticket)
                    self.condition.notify_all()
                    return False
                self.condition.wait(timeout=remaining)

    def release(self) -> None:
        with self.condition:
            if self.active <= 0:
                raise RuntimeError("concurrency gate released without an active holder")
            self.active -= 1
            self.condition.notify_all()
