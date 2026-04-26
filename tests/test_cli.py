from typer.testing import CliRunner
from cotwatch.cli import app

runner = CliRunner()


def test_help_runs():
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0


def test_audit_help_lists_perturbations_option():
    res = runner.invoke(app, ["audit", "--help"])
    assert res.exit_code == 0
    assert "perturbations" in res.output.lower()
