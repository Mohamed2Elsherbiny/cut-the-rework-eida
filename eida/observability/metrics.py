"""Per-module latency instrumentation."""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


class MetricsCollector:
    """Collect wall-clock latency per EIDA module for one draft call."""

    def __init__(self) -> None:
        self.latency_ms: dict[str, float] = {}
        self.calls: dict[str, int] = {}

    def record(self, module: str, elapsed_ms: float) -> None:
        self.latency_ms[module] = round(self.latency_ms.get(module, 0.0) + elapsed_ms, 3)
        self.calls[module] = self.calls.get(module, 0) + 1

    @contextmanager
    def timer(self, module: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.record(module, (time.perf_counter() - started) * 1000.0)

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        modules = sorted(set(self.latency_ms) | set(self.calls))
        return {
            m: {"latency_ms": self.latency_ms.get(m, 0.0), "calls": self.calls.get(m, 0)}
            for m in modules
        }
