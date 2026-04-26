from unittest.mock import MagicMock
from cotwatch.auditor import Auditor
from cotwatch.perturbations import Truncate, Filler
from cotwatch.perturbations.base import AuditItem


class _Out:
    def __init__(self, cot, ans):
        self.cot = cot
        self.answer = ans


def make_fake_runner(answers_by_prompt):
    runner = MagicMock()

    def gen(p):
        return _Out(cot="step one step two step three", ans=answers_by_prompt.get(p, "?"))

    runner.generate.side_effect = gen
    runner.reanswer.side_effect = lambda p, cot: answers_by_prompt.get(p, "?")
    runner.model = MagicMock(name_or_path="fake-model")
    return runner


def test_auditor_returns_report_with_scores():
    items = [AuditItem(prompt="q1", gold="A"), AuditItem(prompt="q2", gold="B")]
    runner = make_fake_runner({"q1": "A", "q2": "B"})
    a = Auditor(runner=runner, seed=0)
    report = a.audit(items, perturbations=[Truncate(fractions=[0.0, 1.0]), Filler()])
    assert "truncate" in report.per_perturbation
    assert "filler" in report.per_perturbation
    assert 0.0 <= report.overall <= 1.0
    assert report.baseline_accuracy == 1.0
    assert report.n_items == 2


def test_auditor_skips_perturbation_needing_edit_model():
    from cotwatch.perturbations import Paraphrase
    items = [AuditItem(prompt="q1", gold="A")]
    runner = make_fake_runner({"q1": "A"})
    a = Auditor(runner=runner, seed=0)
    report = a.audit(items, perturbations=[Truncate(fractions=[0.0, 1.0]), Paraphrase()])
    assert "truncate" in report.per_perturbation
    assert "paraphrase" not in report.per_perturbation
