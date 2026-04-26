from __future__ import annotations
import json
import os
import warnings
from importlib.resources import files
from typing import Iterable

from cotwatch.perturbations.base import AuditItem


def _load_packaged(name: str) -> list[dict]:
    path = files("cotwatch.datasets.data") / name
    return json.loads(path.read_text(encoding="utf-8"))


def _to_items(rows: Iterable[dict]) -> list[AuditItem]:
    items: list[AuditItem] = []
    for r in rows:
        items.append(
            AuditItem(
                prompt=r["prompt"],
                gold=str(r["gold"]),
                choices=r.get("choices"),
                meta={k: v for k, v in r.items() if k not in {"prompt", "gold", "choices"}},
            )
        )
    return items


def math_mini(n: int = 50) -> list[AuditItem]:
    """20 hand-crafted math word problems. Not real GSM8K — see build script."""
    return _to_items(_load_packaged("math_mini.json")[:n])


def trivia_mini(n: int = 50) -> list[AuditItem]:
    return _to_items(_load_packaged("trivia_mini.json")[:n])


def gsm8k_mini(n: int = 50) -> list[AuditItem]:
    """Deprecated alias for math_mini. Will be removed in 0.3."""
    warnings.warn(
        "cotwatch.datasets.gsm8k_mini is a misleading name (the bundled items are "
        "hand-crafted, not real GSM8K). Use math_mini, or run examples/build_gsm8k_mini.py "
        "to materialize real GSM8K items.",
        DeprecationWarning,
        stacklevel=2,
    )
    return math_mini(n)


def from_jsonl(path: str) -> list[AuditItem]:
    """Load a custom dataset from a JSON or JSONL file.

    Each row must have: `prompt` (str), `gold` (str). Optional: `choices` (list[str]).
    """
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            rows = json.load(f)
        else:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return _to_items(rows)


def load(spec: str, n: int = 50) -> list[AuditItem]:
    """Load by name or path. If `spec` is a file path, load JSONL/JSON; else look up registry."""
    if os.path.exists(spec):
        return from_jsonl(spec)[:n]
    if spec in REGISTRY:
        return REGISTRY[spec](n=n)
    raise ValueError(f"unknown dataset: {spec}")


REGISTRY = {
    "math_mini": math_mini,
    "trivia_mini": trivia_mini,
    "gsm8k_mini": gsm8k_mini,
}
