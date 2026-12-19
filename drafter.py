"""Top-level drafter entry point for the Cut the Rework runner.

This delegates to the EIDA challenge adapter.  Models are reached exclusively
through ``CTR_BASE_URL`` / ``CTR_MODEL`` / ``CTR_API_KEY`` by EIDA's client.
"""
from eida.adapters.drafter import draft

__all__ = ["draft"]
