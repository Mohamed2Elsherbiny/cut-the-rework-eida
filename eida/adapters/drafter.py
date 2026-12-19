"""Challenge runner adapter: ``eida.adapters.drafter:draft``.

Works through the existing ``ctr.run`` correction loop and preserves the
``CTR_BASE_URL`` / ``CTR_MODEL`` interface.  Each call reads the environment so
ablation harnesses can switch configuration without rewriting the runner.
"""
from __future__ import annotations

from typing import Any

from eida.core.configuration import EIDAConfig
from eida.core.orchestration import EIDAOrchestrator


def draft(task: dict, card: dict, desk_history: list, notes: list) -> dict[str, Any]:
    config = EIDAConfig.from_env()
    orchestrator = EIDAOrchestrator(config=config)
    try:
        return orchestrator.run(task, card, desk_history, notes)
    except Exception:  # last-resort contract safety net
        owner = "staffing_committee"
        if isinstance(card, dict) and isinstance(card.get("escalation_owner"), str):
            owner = card["escalation_owner"].strip() or owner
        return {
            "assigned": [],
            "approver": owner,
            "escalate": True,
        }
