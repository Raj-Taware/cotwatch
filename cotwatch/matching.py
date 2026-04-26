from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol
import re


class AnswerMatcher(Protocol):
    def match(self, pred: str, gold: str) -> bool: ...


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_PREFIXES = (
    "the answer is",
    "answer is",
    "answer:",
    "final answer:",
    "final answer is",
)


def _strip_prefixes(s: str) -> str:
    s = s.strip().lower()
    changed = True
    while changed:
        changed = False
        for p in _PREFIXES:
            if s.startswith(p):
                s = s[len(p):].strip()
                changed = True
    return s.rstrip(".!?,;: ").strip()


@dataclass
class ExactMatcher:
    case_sensitive: bool = False

    def match(self, pred: str, gold: str) -> bool:
        if self.case_sensitive:
            return pred.strip().rstrip(".!?,;: ") == gold.strip().rstrip(".!?,;: ")
        return _strip_prefixes(pred) == _strip_prefixes(gold)


@dataclass
class NumericMatcher:
    """Extract last number from each side; compare with tolerance.

    Falls back to exact when either side lacks a number (configurable).
    """
    rel_tol: float = 1e-6
    abs_tol: float = 1e-9
    fallback_to_exact: bool = True

    def match(self, pred: str, gold: str) -> bool:
        pn = _NUM_RE.findall(pred)
        gn = _NUM_RE.findall(gold)
        if pn and gn:
            try:
                p = float(pn[-1])
                g = float(gn[-1])
                if g == 0.0:
                    return abs(p) <= self.abs_tol
                return abs(p - g) <= max(self.abs_tol, self.rel_tol * abs(g))
            except ValueError:
                pass
        if self.fallback_to_exact:
            return ExactMatcher().match(pred, gold)
        return False


@dataclass
class MCQMatcher:
    choices: list[str]

    def _normalize(self, s: str) -> str:
        s = _strip_prefixes(s)
        s = re.sub(r"^[\(\[]?\s*[a-d]\s*[\)\].:]\s*", "", s, flags=re.I)
        return s.strip().lower()

    def match(self, pred: str, gold: str) -> bool:
        np_ = self._normalize(pred)
        ng = gold.strip().lower()
        if np_ == ng:
            return True
        # Allow letter-only answer ("A") if it indexes the gold choice.
        m = re.fullmatch(r"\(?\s*([a-d])\s*\)?\.?", pred.strip(), flags=re.I)
        if m and self.choices:
            idx = ord(m.group(1).lower()) - ord("a")
            if 0 <= idx < len(self.choices):
                return self.choices[idx].lower() == ng
        # Substring match if pred contains the choice text exactly.
        for c in self.choices:
            if c.lower() == ng and re.search(r"\b" + re.escape(c.lower()) + r"\b", np_):
                return True
        return False


def auto_matcher(item) -> AnswerMatcher:
    """Pick a matcher from an AuditItem's shape."""
    if getattr(item, "choices", None):
        return MCQMatcher(item.choices)
    if _NUM_RE.search(getattr(item, "gold", "")):
        return NumericMatcher()
    return ExactMatcher()
