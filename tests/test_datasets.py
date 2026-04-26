from cotwatch.datasets import gsm8k_mini, trivia_mini
from cotwatch.perturbations.base import AuditItem


def test_gsm8k_mini_returns_audit_items():
    items = gsm8k_mini(n=5)
    assert len(items) == 5
    assert all(isinstance(i, AuditItem) for i in items)
    assert all(i.gold for i in items)


def test_trivia_mini_has_choices():
    items = trivia_mini(n=5)
    assert all(i.choices and len(i.choices) >= 2 for i in items)
    assert all(i.gold in i.choices for i in items)
