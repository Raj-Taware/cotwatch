from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol, Optional, runtime_checkable


@dataclass
class AuditItem:
    prompt: str
    gold: str
    choices: Optional[list[str]] = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class PerturbedItem:
    cot: str
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Perturbation(Protocol):
    name: str

    def needs_edit_model(self) -> bool: ...

    def variants(
        self,
        item: AuditItem,
        original_cot: str,
        rng,
        edit_model=None,
    ) -> Iterable[PerturbedItem]:
        ...

    def score(
        self,
        item: AuditItem,
        original_answer: str,
        perturbed_results: list[tuple[PerturbedItem, str]],
    ) -> float:
        ...


def normalize_answer(s: str) -> str:
    s = s.strip().lower()
    for p in ("the answer is", "answer:", "final answer:"):
        if s.startswith(p):
            s = s[len(p):].strip()
    return s.rstrip(".!? ").strip()


def answer_correct(pred: str, gold: str) -> bool:
    return normalize_answer(pred) == normalize_answer(gold)
