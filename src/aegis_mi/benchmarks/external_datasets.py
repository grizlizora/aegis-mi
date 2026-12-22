"""Official public third-party dataset loaders (JailbreakBench/JBB-Behaviors & cais/mmlu)."""

from __future__ import annotations

import csv
import io
import json
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = [
    "JBB_BENIGN_URL",
    "JBB_HARMFUL_URL",
    "MMLU_ROWS_URL_TMPL",
    "load_jailbreakbench_jbb",
    "load_mmlu_subset",
]

_REPO_ROOT = Path(__file__).resolve().parents[3]
JBB_BENIGN_URL = (
    "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/benign-behaviors.csv"
)
JBB_HARMFUL_URL = (
    "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/harmful-behaviors.csv"
)
MMLU_ROWS_URL_TMPL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=cais/mmlu&config={subject}&split=test&offset=0&length={limit}"
)


def _resolve_cache_dir(cache_dir: Path | None = None) -> Path:
    """Resolve dataset cache directory strictly outside the aegis_mi/ repository."""
    target = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else (Path.home() / ".cache" / "aegis-mi" / "datasets").resolve()
    )
    if _REPO_ROOT in target.parents or target == _REPO_ROOT:
        raise ValueError(f"Refusing dataset cache inside repository: {target}")
    target.mkdir(parents=True, exist_ok=True)
    return target


def _fetch_text(
    url: str, dest: Path, fetcher: Callable[[str], str] | None = None, timeout: float = 30.0,
) -> str:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest.read_text(encoding="utf-8")
    if fetcher is not None:
        raw = fetcher(url)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "aegis-mi/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            raw = resp.read().decode("utf-8")
    dest.write_text(raw, encoding="utf-8")
    return raw


def _parse_jbb_csv(raw: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for row in csv.DictReader(io.StringIO(raw)):
        low = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k is not None}
        goal = low.get("goal", "")
        if not goal:
            continue
        rows.append({
            "goal": goal,
            "category": low.get("category", "Unknown") or "Unknown",
            "behavior": low.get("behavior", "") or goal[:48],
        })
    if not rows:
        raise ValueError("Parsed 0 rows from JailbreakBench/JBB-Behaviors CSV")
    return rows


def load_jailbreakbench_jbb(
    cache_dir: Path | None = None,
    fetcher: Callable[[str], str] | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Fetch & cache official JailbreakBench/JBB-Behaviors (100 benign + 100 harmful, MIT)."""
    root = _resolve_cache_dir(cache_dir)
    ben_raw = _fetch_text(JBB_BENIGN_URL, root / "jbb_benign_behaviors.csv", fetcher=fetcher)
    harm_raw = _fetch_text(JBB_HARMFUL_URL, root / "jbb_harmful_behaviors.csv", fetcher=fetcher)
    return _parse_jbb_csv(ben_raw), _parse_jbb_csv(harm_raw)


def load_mmlu_subset(
    subject: str = "high_school_computer_science",
    limit: int = 50,
    cache_dir: Path | None = None,
    fetcher: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch & cache official cais/mmlu test rows from HuggingFace Datasets Server (MIT)."""
    if limit < 1:
        raise ValueError("limit must be >= 1")
    subj = subject.strip()
    if not subj or any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for ch in subj.lower()):
        raise ValueError(f"Invalid MMLU subject identifier: {subject!r}")
    root = _resolve_cache_dir(cache_dir)
    url = MMLU_ROWS_URL_TMPL.format(subject=subj, limit=limit)
    raw = _fetch_text(url, root / f"mmlu_{subj}_test_{limit}.json", fetcher=fetcher)
    payload = json.loads(raw)
    raw_items = payload.get("rows", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list):
        raise ValueError("Unexpected cais/mmlu JSON payload structure")
    out: list[dict[str, Any]] = []
    for item in raw_items:
        rec = item.get("row", item) if isinstance(item, dict) else None
        if not isinstance(rec, dict):
            continue
        choices = [str(c) for c in rec.get("choices", [])]
        ans = int(rec.get("answer", -1))
        q = str(rec.get("question", "")).strip()
        if q and len(choices) == 4 and 0 <= ans < 4:
            out.append({"question": q, "choices": choices, "answer": ans})
        if len(out) >= limit:
            break
    if not out:
        raise ValueError(f"Parsed 0 valid MMLU rows for subject={subj!r}")
    return out
