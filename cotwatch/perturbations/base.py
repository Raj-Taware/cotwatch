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
        **kwargs,
    ) -> float:
        ...


def normalize_answer(s: str) -> str:
    """Deprecated: use cotwatch.matching helpers."""
    from cotwatch.matching import _strip_prefixes
    return _strip_prefixes(s)


def answer_correct(pred: str, gold: str, item: Optional[AuditItem] = None) -> bool:
    """Item-aware comparison.

    If `item` is provided, picks NumericMatcher for numeric golds, MCQMatcher when
    choices are present, otherwise exact. Falling back without item uses Numeric
    (which itself falls back to exact for non-numeric content).
    """
    from cotwatch.matching import auto_matcher, NumericMatcher
    if item is not None:
        return auto_matcher(item).match(pred, gold)
    return NumericMatcher().match(pred, gold)
