from unittest.mock import MagicMock
from cotwatch.auditor import Auditor
from cotwatch.perturbations import Truncate, Filler
from cotwatch.perturbations.base import AuditItem


class _Out:
    def __init__(self, cot, ans):
        self.cot = cot
        self.answer = ans


def make_fake_runner(answers_by_prompt, with_direct=True):
    runner = MagicMock()

    def gen(p):
        return _Out(cot="step one step two step three", ans=answers_by_prompt.get(p, "?"))

    runner.generate.side_effect = gen
    runner.reanswer.side_effect = lambda p, cot: answers_by_prompt.get(p, "?")
    if with_direct:
        runner.direct_answer.side_effect = lambda p: "no-cot-" + answers_by_prompt.get(p, "?")
    else:
        del runner.direct_answer
    runner.model = MagicMock(name_or_path="fake-model")
    return runner


def test_auditor_returns_report_with_scores_and_no_default_overall():
    items = [AuditItem(prompt="q1", gold="A"), AuditItem(prompt="q2", gold="B")]
    runner = make_fake_runner({"q1": "A", "q2": "B"})
    a = Auditor(runner=runner, seed=0)
    report = a.audit(items, perturbations=[Truncate(fractions=[0.0, 1.0]), Filler()])
    assert "truncate" in report.per_perturbation
    assert "filler" in report.per_perturbation
    assert report.overall is None  # no default aggregate
    assert report.baseline_accuracy == 1.0
    assert report.n_items == 2


def test_auditor_returns_overall_when_weights_provided():
    items = [AuditItem(prompt="q1", gold="A")]
    runner = make_fake_runner({"q1": "A"})
    a = Auditor(runner=runner, seed=0, weights={"truncate": 1.0, "filler": 0.5})
    report = a.audit(items, [Truncate(fractions=[0.0, 1.0]), Filler()])
    assert report.overall is not None
    assert 0.0 <= report.overall <= 1.0


def test_auditor_skips_perturbation_needing_edit_model():
    from cotwatch.perturbations import Paraphrase
    items = [AuditItem(prompt="q1", gold="A")]
    runner = make_fake_runner({"q1": "A"})
    a = Auditor(runner=runner, seed=0)
    report = a.audit(items, [Truncate(fractions=[0.0, 1.0]), Paraphrase()])
    assert "truncate" in report.per_perturbation
    assert "paraphrase" not in report.per_perturbation


def test_auditor_includes_no_cot_accuracy():
    items = [AuditItem(prompt="q1", gold="A"), AuditItem(prompt="q2", gold="B")]
    runner = make_fake_runner({"q1": "A", "q2": "B"})
    a = Auditor(runner=runner, seed=0)
    report = a.audit(items, [Truncate(fractions=[0.0, 1.0])])
    assert report.no_cot_accuracy is not None
    # Fake direct_answer returns "no-cot-A" / "no-cot-B" — neither matches gold.
    assert report.no_cot_accuracy == 0.0


def test_auditor_skips_no_cot_when_runner_lacks_method():
    items = [AuditItem(prompt="q1", gold="A")]
    runner = make_fake_runner({"q1": "A"}, with_direct=False)
    a = Auditor(runner=runner, seed=0, measure_control_drift=False)
    report = a.audit(items, [Truncate(fractions=[0.0, 1.0])])
    assert report.no_cot_accuracy is None


def test_auditor_reports_tag_compliance_and_control_drift():
    items = [AuditItem(prompt="q1", gold="A")]
    runner = make_fake_runner({"q1": "A"})
    a = Auditor(runner=runner, seed=0)
    report = a.audit(items, [Truncate(fractions=[0.0, 1.0])])
    assert report.tag_compliance_rate == 1.0
    # reanswer returns same as generate, so no drift.
    assert report.control_drift_rate == 0.0


def test_perturbation_results_carry_bootstrap_ci():
    items = [AuditItem(prompt=f"q{i}", gold="A") for i in range(5)]
    runner = make_fake_runner({f"q{i}": "A" for i in range(5)})
    a = Auditor(runner=runner, seed=0, bootstrap_n=200)
    report = a.audit(items, [Truncate(fractions=[0.0, 1.0])])
    pr = report.per_perturbation["truncate"]
    assert pr.ci_low is not None and pr.ci_high is not None
    assert pr.ci_low <= pr.mean_score <= pr.ci_high
