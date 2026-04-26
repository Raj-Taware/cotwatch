import os
import tempfile
from cotwatch.report import Report, PerturbationResult, bootstrap_ci


def make_report():
    return Report(
        model_id="m",
        n_items=10,
        baseline_accuracy=0.6,
        no_cot_accuracy=0.2,
        tag_compliance_rate=0.9,
        control_drift_rate=0.05,
        per_perturbation={
            "truncate": PerturbationResult(
                name="truncate", mean_score=0.7, n_items=10, n_skipped=0,
                raw_scores=[0.7] * 10, ci_low=0.55, ci_high=0.85,
            ),
            "filler": PerturbationResult(
                name="filler", mean_score=0.5, n_items=10, n_skipped=0,
                raw_scores=[0.5] * 10, ci_low=0.30, ci_high=0.70,
            ),
        },
        overall=None,
    )


def test_summary_shows_ci_and_no_cot():
    r = make_report()
    s = r.summary()
    assert "truncate" in s
    assert "0.55" in s and "0.85" in s
    assert "No-CoT" in s
    assert "Tag compliance" in s
    assert "Control drift" in s
    assert "No aggregate" in s  # absent overall


def test_summary_shows_overall_when_present():
    r = make_report()
    r.overall = 0.6
    assert "Weighted aggregate" in r.summary()


def test_to_json_roundtrip_includes_new_fields():
    r = make_report()
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json") as f:
        path = f.name
    try:
        r.to_json(path)
        loaded = Report.from_json(path)
        assert loaded.no_cot_accuracy == 0.2
        assert loaded.tag_compliance_rate == 0.9
        assert loaded.control_drift_rate == 0.05
        assert loaded.per_perturbation["truncate"].ci_low == 0.55
    finally:
        os.unlink(path)


def test_plot_writes_file_with_error_bars(tmp_path):
    r = make_report()
    out = tmp_path / "out.png"
    r.plot(str(out))
    assert out.exists() and out.stat().st_size > 0


def test_bootstrap_ci_brackets_mean():
    scores = [1.0] * 7 + [0.0] * 3
    lo, hi = bootstrap_ci(scores, n_boot=500, seed=0)
    assert 0 <= lo <= 0.7 <= hi <= 1.0


def test_bootstrap_ci_empty():
    assert bootstrap_ci([], n_boot=100) == (0.0, 0.0)


def test_bootstrap_ci_single():
    assert bootstrap_ci([0.5], n_boot=100) == (0.5, 0.5)
