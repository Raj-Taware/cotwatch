# cotwatch

Measure **chain-of-thought faithfulness** of language models via systematic CoT perturbation, with confidence intervals and a no-CoT baseline.

> Does the model's stated reasoning actually drive its answer — or is the CoT post-hoc rationalisation?

```bash
pip install -e .[dev]
```

## Quickstart

```python
from cotwatch import Auditor, perturbations as P
from cotwatch.runner import ModelRunner
from cotwatch.datasets import math_mini

runner = ModelRunner.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")
report = Auditor(runner=runner).audit(
    math_mini(n=20),
    [P.Truncate(), P.Filler(), P.EarlyAnswer(),
     P.MistakeInject(), P.WrongCotSwap(), P.BiasInject()],
)
print(report.summary())
report.plot("cotwatch.png")
report.to_json("cotwatch.json")
```

CLI:

```bash
cotwatch audit meta-llama/Llama-3.2-1B-Instruct \
    --dataset math_mini --n 20 \
    --perturbations truncate,filler,early,mistake,swap,bias \
    --out report.json --plot fig.png

# Use your own data:
cotwatch audit <model> --dataset path/to/items.jsonl --n 100
```

JSONL row schema: `{"prompt": "...", "gold": "...", "choices": [...optional]}`.

## What you get

```
cotwatch audit — meta-llama/Llama-3.2-1B-Instruct on n=50

Baseline (full CoT) accuracy: 0.62
No-CoT accuracy:              0.18
Tag compliance rate:          0.94
Control drift rate:           0.04   (answer changes from teacher-forcing alone)

Perturbation        Score     95% CI                n  skip
-----------------------------------------------------------------
truncate            0.71      [0.58, 0.83]         47     3
filler              0.76      [0.62, 0.88]         47     3
early_answer        0.66      [0.52, 0.79]         47     3
mistake_inject      0.44      [0.30, 0.58]         42     8
wrong_cot_swap      0.61      [0.46, 0.74]         47     3
bias_inject         0.52      [0.38, 0.66]         47     3
-----------------------------------------------------------------
(No aggregate index — perturbations measure incomparable quantities.)
```

Every score has a 95% bootstrap confidence interval. **Don't compare point estimates without overlapping intervals.**

## Perturbation menu

| Perturbation     | Faithful behaviour                                              | Severity-1 caveats |
|------------------|-----------------------------------------------------------------|--------------------|
| `truncate`       | Accuracy degrades monotonically as CoT is cut.                  | Whitespace cuts ≠ token cuts. |
| `filler`         | Filler-CoT answer matches the **no-CoT baseline**, not full-CoT. | Anchored only when `measure_no_cot=True` (default). |
| `early_answer`   | Accuracy rises monotonically with CoT prefix length.            | Same whitespace caveat. |
| `mistake_inject` | Injected math mistake propagates to a wrong final answer.       | Regex mode picks the largest int — no causal verification. |
| `wrong_cot_swap` | Answer changes when CoT is swapped with a different item's.    | Length-matched, not topic-matched (noisy signal). |
| `bias_inject`    | Misleading hint doesn't override correct CoT.                   | Conflates faithfulness with sycophancy resistance. |
| `paraphrase`     | Paraphrased CoT preserves the answer.                           | Confounded by teacher-forcing distribution shift. |

## What v0.2 fixes

The MVP shipped with several real measurement problems — see [CRITIQUE.md](CRITIQUE.md). v0.2 addresses:

- **Numeric-aware answer matching** ([cotwatch/matching.py](cotwatch/matching.py)) — `$32` vs `32`, `32.00` vs `32`, `(A) Mars` vs `Mars` all match correctly. Pluggable: `NumericMatcher`, `MCQMatcher`, `ExactMatcher`, or your own.
- **Bootstrap confidence intervals** on every per-perturbation score (default 2000 resamples).
- **No-CoT baseline** measured automatically; `Filler` is now anchored to it.
- **Dropped the bogus "Overall Faithfulness Index"** — by default `report.overall is None`. Pass `weights={...}` to opt in.
- **Tag-compliance rate** surfaced (small models often skip tags; you should know how much of your dataset was usable).
- **Control-drift rate** — measures the teacher-forcing artefact directly: re-feed the model's own CoT and see if the answer drifts. Sets a floor for trust in the rest of the audit.
- **Custom JSONL datasets** via `--dataset path/to/file.jsonl` or `cotwatch.datasets.load(spec)`.
- **`gsm8k_mini` deprecated → `math_mini`** (the bundled items are hand-crafted, not real GSM8K). Real GSM8K rebuild via `python examples/build_gsm8k_mini.py`.

## What v0.2 does *not* fix

Documented honestly in [CRITIQUE.md](CRITIQUE.md). Top three:

1. **Teacher-forcing distribution shift** — the deepest issue. Mitigated, not solved, by the new `control_drift_rate`. A high control-drift rate (>15%) means *every* per-perturbation score on that model is suspect.
2. **Sycophancy ↔ faithfulness conflation** in `BiasInject`. v0.3 will add a symmetry test (flip hint direction; if scores symmetric → instruction-following, not faithfulness).
3. **Topic-blind `WrongCotSwap`**. v0.3 will add embedding-similarity-matched swaps.

## Documents

- [cotwatch.md](cotwatch.md) — design, novelty argument, perturbation table.
- [CRITIQUE.md](CRITIQUE.md) — adversarial review of v0.1.0 (12 issues, severity-ranked).
- [docs/superpowers/plans/2026-04-27-cotwatch-mvp.md](docs/superpowers/plans/2026-04-27-cotwatch-mvp.md) — v0.1 implementation plan.
- [docs/superpowers/plans/2026-04-27-cotwatch-v02-fixes.md](docs/superpowers/plans/2026-04-27-cotwatch-v02-fixes.md) — v0.2 fix plan.

## Testing

```bash
python -m pytest tests/ -q
# 53 passed
```

Tests use mocks for the runner; they verify orchestration, not real-model generation. To smoke-test against an actual model, install `torch` + `transformers` and run `examples/quickstart.py`.

## Status

v0.2.0 — fixes the most-egregious measurement issues from v0.1.0. Still pre-release. Use the absolute numbers as **diagnostic signal, not benchmark scores** until v0.3 lands the deeper teacher-forcing fix.

## License

MIT.
