from __future__ import annotations
import typer
from typing import Optional
from cotwatch import perturbations as P
from cotwatch.auditor import Auditor
from cotwatch.runner import ModelRunner, HFEditModel
from cotwatch.datasets import load as load_dataset

app = typer.Typer(help="Measure chain-of-thought faithfulness via perturbation.")

PERTURB_REGISTRY = {
    "truncate": lambda: P.Truncate(),
    "filler": lambda: P.Filler(),
    "early": lambda: P.EarlyAnswer(),
    "mistake": lambda: P.MistakeInject(),
    "swap": lambda: P.WrongCotSwap(),
    "bias": lambda: P.BiasInject(),
    "paraphrase": lambda: P.Paraphrase(),
}


@app.command()
def audit(
    model: str = typer.Argument(..., help="HF model id, e.g. meta-llama/Llama-3.2-3B-Instruct"),
    dataset: str = typer.Option(
        "math_mini",
        help="Dataset name (math_mini, trivia_mini) or a path to a JSON/JSONL file.",
    ),
    n: int = typer.Option(20, help="Number of items"),
    perturbations: str = typer.Option(
        "truncate,filler,early,mistake,swap,bias",
        help="Comma-separated perturbation names",
    ),
    out: Optional[str] = typer.Option(None, help="Path to write JSON report"),
    plot: Optional[str] = typer.Option(None, help="Path to write PNG plot"),
    edit_model: Optional[str] = typer.Option(None, help="HF id for paraphrase/mistake LLM edit model"),
    max_new_tokens: int = typer.Option(512),
    no_no_cot: bool = typer.Option(False, help="Skip the no-CoT baseline pass."),
    no_control_drift: bool = typer.Option(False, help="Skip the control-drift measurement."),
    bootstrap_n: int = typer.Option(2000, help="Bootstrap iterations for CIs."),
):
    items = load_dataset(dataset, n=n)
    runner = ModelRunner.from_pretrained(model, max_new_tokens=max_new_tokens)
    em = None
    if edit_model:
        em = HFEditModel(ModelRunner.from_pretrained(edit_model, max_new_tokens=max_new_tokens))
    perts = []
    for name in perturbations.split(","):
        name = name.strip()
        if name not in PERTURB_REGISTRY:
            raise typer.BadParameter(f"unknown perturbation: {name}")
        perts.append(PERTURB_REGISTRY[name]())
    auditor = Auditor(
        runner=runner,
        edit_model=em,
        measure_no_cot=not no_no_cot,
        measure_control_drift=not no_control_drift,
        bootstrap_n=bootstrap_n,
    )
    report = auditor.audit(items, perts)
    typer.echo(report.summary())
    if out:
        report.to_json(out)
        typer.echo(f"wrote JSON: {out}")
    if plot:
        report.plot(plot)
        typer.echo(f"wrote plot: {plot}")


if __name__ == "__main__":
    app()
