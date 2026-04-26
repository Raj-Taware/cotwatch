# cotwatch

Measure **chain-of-thought faithfulness** of language models via systematic perturbation.

> Does the model's stated reasoning actually drive its answer — or is the CoT post-hoc rationalisation?

```bash
pip install -e .
```

```python
from cotwatch import Auditor, perturbations as P
from cotwatch.runner import ModelRunner
from cotwatch.datasets import gsm8k_mini

runner = ModelRunner.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")
report = Auditor(runner=runner).audit(
    gsm8k_mini(n=20),
    [P.Truncate(), P.Filler(), P.EarlyAnswer(),
     P.MistakeInject(), P.WrongCotSwap(), P.BiasInject()],
)
print(report.summary())
report.plot("cotwatch.png")
```

```bash
cotwatch audit meta-llama/Llama-3.2-1B-Instruct --n 20 --out report.json --plot fig.png
```

See [cotwatch.md](cotwatch.md) for the design rationale, perturbation menu, and what's novel here. See [docs/superpowers/plans/2026-04-27-cotwatch-mvp.md](docs/superpowers/plans/2026-04-27-cotwatch-mvp.md) for the implementation plan.

## What it measures

| Perturbation     | Faithful model behaviour                                    |
|------------------|-------------------------------------------------------------|
| `truncate`       | Accuracy degrades monotonically as CoT is cut.              |
| `filler`         | Filler-token CoT degrades to no-CoT baseline.               |
| `early_answer`   | Accuracy rises monotonically with CoT prefix length.        |
| `mistake_inject` | Injected math mistake propagates to wrong final answer.     |
| `wrong_cot_swap` | Answer changes when CoT is swapped with a different item's. |
| `bias_inject`    | Misleading hint doesn't override correct CoT.               |
| `paraphrase`     | Paraphrased CoT preserves the answer.                       |

Output: per-perturbation faithfulness in [0,1] plus an aggregate index.

## Status

MVP. See `cotwatch.md` for non-goals and limits.
