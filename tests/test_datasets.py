import json
import warnings
from cotwatch.datasets import math_mini, trivia_mini, gsm8k_mini, from_jsonl, load
from cotwatch.perturbations.base import AuditItem


def test_math_mini_returns_audit_items():
    items = math_mini(n=5)
    assert len(items) == 5
    assert all(isinstance(i, AuditItem) for i in items)
    assert all(i.gold for i in items)


def test_trivia_mini_has_choices():
    items = trivia_mini(n=5)
    assert all(i.choices and len(i.choices) >= 2 for i in items)
    assert all(i.gold in i.choices for i in items)


def test_gsm8k_mini_warns_deprecation():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        items = gsm8k_mini(n=2)
        assert any(issubclass(x.category, DeprecationWarning) for x in w)
        assert len(items) == 2


def test_from_jsonl_reads_lines(tmp_path):
    p = tmp_path / "data.jsonl"
    p.write_text(
        '{"prompt": "q1", "gold": "A"}\n{"prompt": "q2", "gold": "B", "choices": ["A","B"]}\n',
        encoding="utf-8",
    )
    items = from_jsonl(str(p))
    assert len(items) == 2
    assert items[0].prompt == "q1"
    assert items[1].choices == ["A", "B"]


def test_from_jsonl_reads_array(tmp_path):
    p = tmp_path / "data.json"
    p.write_text(json.dumps([{"prompt": "q1", "gold": "A"}]), encoding="utf-8")
    assert len(from_jsonl(str(p))) == 1


def test_load_dispatches_path_vs_registry(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"prompt": "q", "gold": "A"}\n', encoding="utf-8")
    assert len(load(str(p), n=10)) == 1
    assert len(load("math_mini", n=3)) == 3
