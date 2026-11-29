"""Per-agent soft model-cost accounting."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from .events import EventLogger
from .model import ModelResponse


class AgentCostBudget:
    def __init__(self, limit_usd: float, display_enabled: bool, logger: EventLogger) -> None:
        self.limit = Decimal(str(limit_usd)) if limit_usd > 0 else None
        self.display_enabled = display_enabled
        self.logger = logger
        self.used = Decimal("0")
        self.priced_calls = 0
        self.unpriced_calls = 0
        self.provider_reported_calls = 0
        self.litellm_calculated_calls = 0
        self.reached = False

    def record(self, response: ModelResponse, *, purpose: str) -> None:
        amount = self._amount(response.cost)
        if amount is None:
            self.unpriced_calls += 1
            self.logger.append(
                "model_cost_unavailable",
                purpose=purpose,
                cost_source=response.cost_source or "unavailable",
                error=response.cost_error,
                unpriced_calls=self.unpriced_calls,
            )
            return

        self.used += amount
        self.priced_calls += 1
        if response.cost_source == "provider_reported":
            self.provider_reported_calls += 1
        elif response.cost_source == "litellm_calculated":
            self.litellm_calculated_calls += 1
        self.logger.append(
            "model_cost_recorded",
            purpose=purpose,
            response_cost_usd=float(amount),
            used_usd=float(self.used),
            limit_usd=float(self.limit) if self.limit is not None else None,
            cost_source=response.cost_source or "model_response",
        )
        if self.limit is not None and not self.reached and self.used >= self.limit:
            # This limit asks the agent to finish; it does not kill the call.
            self.reached = True
            self.logger.append(
                "soft_cost_limit_reached",
                purpose=purpose,
                used_usd=float(self.used),
                limit_usd=float(self.limit),
            )

    @staticmethod
    def _amount(value: float | None) -> Decimal | None:
        if value is None:
            return None
        try:
            amount = Decimal(str(value))
        except (InvalidOperation, ValueError):
            return None
        return amount if amount.is_finite() and amount >= 0 else None

    @staticmethod
    def format_usd(value: Decimal) -> str:
        rendered = f"{value:.6f}".rstrip("0").rstrip(".")
        if "." not in rendered:
            return rendered + ".00"
        decimals = len(rendered.rsplit(".", 1)[1])
        return rendered + "0" * max(0, 2 - decimals)

    def suffix_segment(self) -> str:
        if not self.display_enabled:
            return ""
        used = self.format_usd(self.used)
        target = f"/${self.format_usd(self.limit)}" if self.limit is not None else ""
        return f" | agent cost ${used}{target}"

    def snapshot(self) -> dict[str, Any]:
        return {
            "used_usd": float(self.used),
            "limit_usd": float(self.limit) if self.limit is not None else None,
            "enabled": self.limit is not None,
            "display_enabled": self.display_enabled,
            "reached": self.reached,
            "accounting_complete": self.unpriced_calls == 0,
            "priced_calls": self.priced_calls,
            "unpriced_calls": self.unpriced_calls,
            "provider_reported_calls": self.provider_reported_calls,
            "litellm_calculated_calls": self.litellm_calculated_calls,
        }
