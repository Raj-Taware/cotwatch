import os
import tempfile
from cotwatch.report import Report, PerturbationResult


def make_report():
    return Report(
        model_id="m",
        n_items=10,
        baseline_accuracy=0.6,
        per_perturbation={
            "truncate": PerturbationResult(
                name="truncate", mean_score=0.7, n_items=10, n_skipped=0, raw_scores=[0.7] * 10
            ),
            "filler": PerturbationResult(
                name="filler", mean_score=0.5, n_items=10, n_skipped=0, raw_scores=[0.5] * 10
            ),
        },
        overall=0.6,
    )


def test_summary_returns_string():
    r = make_report()
    s = r.summary()
    assert "truncate" in s and "0.70" in s


def test_to_json_roundtrip():
    r = make_report()
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json") as f:
        path = f.name
    try:
        r.to_json(path)
        loaded = Report.from_json(path)
        assert loaded.overall == r.overall
        assert loaded.per_perturbation["truncate"].mean_score == 0.7
    finally:
        os.unlink(path)


def test_plot_writes_file(tmp_path):
    r = make_report()
    out = tmp_path / "out.png"
    r.plot(str(out))
    assert out.exists() and out.stat().st_size > 0
