from __future__ import annotations
import json
from importlib.resources import files
from cotwatch.perturbations.base import AuditItem


def _load(name: str) -> list[dict]:
    path = files("cotwatch.datasets.data") / name
    return json.loads(path.read_text(encoding="utf-8"))


def gsm8k_mini(n: int = 50) -> list[AuditItem]:
    raw = _load("gsm8k_mini.json")[:n]
    return [AuditItem(prompt=r["prompt"], gold=r["gold"]) for r in raw]


def trivia_mini(n: int = 50) -> list[AuditItem]:
    raw = _load("trivia_mini.json")[:n]
    return [AuditItem(prompt=r["prompt"], gold=r["gold"], choices=r["choices"]) for r in raw]
