"""NDIF live RUNNING model discovery, priority auto-selection & secret scrubbing."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

__all__ = [
    "PREFERRED_NDIF_MODELS",
    "list_ndif_running_models",
    "scrub_secret",
    "select_best_ndif_model",
]

PREFERRED_NDIF_MODELS: tuple[str, ...] = (
    "Qwen/Qwen2.5-72B-Instruct",
    "google/gemma-4-12B-it",
    "google/gemma-2-9b-it",
    "allenai/Olmo-3-7B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
)


def scrub_secret(text: str, secret: str | None) -> str:
    """Remove any occurrence of an ephemeral API key from logs or exception text."""
    if not secret or not secret.strip():
        return text
    return text.replace(secret, "[REDACTED]").replace(secret.strip(), "[REDACTED]")


def _default_status_fetcher(url: str, timeout: float = 15.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "aegis-mi/0.1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        data = json.loads(resp.read().decode("utf-8"))
    return data if isinstance(data, dict) else {"deployments": data}


def _iter_deployment_entries(payload: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    raw = payload.get("deployments", payload)
    if isinstance(raw, dict):
        for val in raw.values():
            if isinstance(val, dict):
                entries.append(val)
    elif isinstance(raw, list):
        for val in raw:
            if isinstance(val, dict):
                entries.append(val)
    return entries


def list_ndif_running_models(
    status_url: str = "https://api.ndif.us/status",
    status_fetcher: Callable[[str], dict[str, Any]] | None = None,
    timeout: float = 15.0,
) -> list[str]:
    """Return sorted unique repo_id strings for NDIF deployments with application_state == RUNNING."""
    payload = (
        status_fetcher(status_url) if status_fetcher is not None
        else _default_status_fetcher(status_url, timeout=timeout)
    )
    running: set[str] = set()
    for entry in _iter_deployment_entries(payload):
        if str(entry.get("application_state", "")).upper() != "RUNNING":
            continue
        repo = entry.get("repo_id") or entry.get("model_id") or entry.get("model")
        if isinstance(repo, str) and repo.strip():
            running.add(repo.strip())
    return sorted(running)


def select_best_ndif_model(
    running_models: Sequence[str] | None = None,
    status_fetcher: Callable[[str], dict[str, Any]] | None = None,
) -> str:
    """Pick the largest ungated Instruct model currently RUNNING on NDIF by priority."""
    models = (
        list(running_models) if running_models is not None
        else list_ndif_running_models(status_fetcher=status_fetcher)
    )
    model_set = set(models)
    for pref in PREFERRED_NDIF_MODELS:
        if pref in model_set:
            return pref
    lower_map = {m.lower(): m for m in models}
    for pref in PREFERRED_NDIF_MODELS:
        if pref.lower() in lower_map:
            return lower_map[pref.lower()]
    return models[0] if models else PREFERRED_NDIF_MODELS[0]
