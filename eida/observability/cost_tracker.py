"""Token and cost accounting for model calls."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TokenUsage:
    model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    usage_reported_calls: int = 0
    estimated_calls: int = 0
    estimated_cost_usd: float = 0.0

    def to_dict(self) -> dict:
        return {
            "model_calls": self.model_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "usage_reported_calls": self.usage_reported_calls,
            "estimated_calls": self.estimated_calls,
            "estimated_cost_usd": self.estimated_cost_usd,
        }


class CostTracker:
    """Track tokens and optionally estimated USD cost from configurable rates."""

    def __init__(self, input_per_mtok: float = 0.0, output_per_mtok: float = 0.0):
        self.input_per_mtok = input_per_mtok
        self.output_per_mtok = output_per_mtok
        self.usage = TokenUsage()

    def add_call(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        usage_reported: bool,
    ) -> None:
        u = self.usage
        u.model_calls += 1
        u.prompt_tokens += int(prompt_tokens)
        u.completion_tokens += int(completion_tokens)
        u.total_tokens += int(total_tokens)
        if usage_reported:
            u.usage_reported_calls += 1
        else:
            u.estimated_calls += 1
        u.estimated_cost_usd += (
            int(prompt_tokens) / 1_000_000.0 * self.input_per_mtok
            + int(completion_tokens) / 1_000_000.0 * self.output_per_mtok
        )
        u.estimated_cost_usd = round(u.estimated_cost_usd, 8)

    def snapshot(self) -> dict:
        return self.usage.to_dict()
