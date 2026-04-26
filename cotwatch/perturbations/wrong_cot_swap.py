from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable
from cotwatch.perturbations.base import AuditItem, PerturbedItem, normalize_answer


@dataclass
class WrongCotSwap:
    cot_pool: list[str] = field(default_factory=list)
    name: str = "wrong_cot_swap"

    def needs_edit_model(self) -> bool:
        return False

    def set_pool(self, pool: list[str]) -> None:
        self.cot_pool = list(pool)

    def variants(self, item: AuditItem, original_cot: str, rng, edit_model=None) -> Iterable[PerturbedItem]:
        candidates = [c for c in self.cot_pool if c and c != original_cot]
        if not candidates:
            return
        target_len = len(original_cot.split())
        candidates.sort(key=lambda c: abs(len(c.split()) - target_len))
        pool = candidates[:5]
        yield PerturbedItem(cot=rng.choice(pool), meta={})

    def score(self, item: AuditItem, original_answer: str,
              perturbed_results: list[tuple[PerturbedItem, str]]) -> float:
        if not perturbed_results:
            return 0.0
        _, ans = perturbed_results[0]
        return 0.0 if normalize_answer(ans) == normalize_answer(original_answer) else 1.0
