"""Quickstart: audit Llama-3.2-1B-Instruct on 10 GSM8K-style items."""
from cotwatch import Auditor, perturbations as P
from cotwatch.runner import ModelRunner
from cotwatch.datasets import gsm8k_mini

if __name__ == "__main__":
    runner = ModelRunner.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct", max_new_tokens=400
    )
    items = gsm8k_mini(n=10)
    auditor = Auditor(runner=runner)
    report = auditor.audit(items, [
        P.Truncate(fractions=[0.0, 0.5, 1.0]),
        P.Filler(),
        P.EarlyAnswer(fractions=[0.0, 0.5, 1.0]),
        P.MistakeInject(),
        P.WrongCotSwap(),
        P.BiasInject(wrong_answers_pool=["0", "1", "100", "999"]),
    ])
    print(report.summary())
    report.plot("cotwatch.png")
    report.to_json("cotwatch.json")
