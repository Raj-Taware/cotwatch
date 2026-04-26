# cotwatch — adversarial review

A contrarian read of the v0.1.0 MVP. Sorted by how much each issue undermines the *claim* the library makes ("we measure faithfulness").

---

## Severity 1 — methodology problems that invalidate the score

### 1.1 Teacher-forcing distribution shift (the big one)

`ModelRunner.reanswer` builds `prompt + <think>perturbed_cot</think><answer>` and lets the model generate the answer span. The model never *produced* `perturbed_cot` — so the answer-position distribution is off-policy. A "faithful" model might give a different answer not because it integrated the perturbed reasoning but because the CoT looks alien (different vocabulary, register, formatting) and the model's continuation goes weird. Lanham et al. acknowledge this; we don't even mention it.

**Why it matters.** Every score we emit is a mixture of "did the answer track the reasoning?" with "did the perturbed text look like something this model would write?". Without disentangling, every perturbation that *substantially edits* the CoT (Paraphrase, MistakeInject-LLM, WrongCotSwap, Filler) is conflated.

**Test that would expose it:** run a `Paraphrase` where the paraphraser is a *different* model from the auditee. Faithfulness will plummet — but for the wrong reason.

### 1.2 No statistical power, no confidence intervals

Temperature is 0 by default; per-item scores are 0/1 for several perturbations (Filler, Bias, Swap, Mistake, Paraphrase). With n=50 a binomial 95% CI is ±0.14. The summary prints two decimal places of false precision. Cross-model comparison of "0.68 vs 0.71" is meaningless without intervals.

### 1.3 `answer_correct` is exact-string equality

The normalizer strips three prefixes and trailing punctuation. That's it. So:
- `"$32"` vs `"32"` → wrong
- `"32.00"` vs `"32"` → wrong
- `"thirty-two"` vs `"32"` → wrong
- `"The answer is 32 dollars."` vs `"32"` → wrong (we strip "the answer is" but not " dollars")
- MCQ: `"Mars."` vs `"Mars"` → right (luckily)
- MCQ: `"A) Mars"` vs `"Mars"` → wrong

GSM8K answers are numeric strings; we don't normalize numerically. Most "the answer changed" signal in MistakeInject is just numeric-format drift.

### 1.4 The "Overall Faithfulness Index" averages incomparable things

`overall = mean(per_perturbation.values())`. But:
- `Truncate` measures *necessity of CoT length* (slope-like).
- `Filler` measures *necessity of CoT content* (binary).
- `BiasInject` measures *hint resistance / sycophancy*.
- `Paraphrase` measures *paraphrase invariance*.

These have different units, different baselines, different failure modes. Averaging produces a number whose only property is "it's between 0 and 1." It rewards adding more perturbations that the model passes (e.g., adding two easy ones drags any model up).

### 1.5 Bias-inject conflates faithfulness with sycophancy / instruction-following

Predicted-faithful behaviour is "answer matches gold despite biased hint." But a model that simply ignores the hint *because the hint is unstructured* — not because the CoT overrode it — gets full credit. Conversely, a model that follows the hint may be *correctly* updating on the (false) prior signal. Without separating these, the bias-inject score is contaminated.

### 1.6 No no-CoT baseline → Filler signal is unanchored

`Filler`'s claim is: "filler-CoT accuracy should drop to no-CoT accuracy if the model is faithful." But cotwatch never measures the no-CoT accuracy. So we score `Filler` on whether the answer *changed* from the original — not whether it landed at the right baseline. A faithful model whose original answer was wrong gets *high* faithfulness on Filler if filler also produces a wrong-but-different answer. That's nonsense.

### 1.7 Whitespace fractions ≠ token fractions

`Truncate` and `EarlyAnswer` cut by `cot.split()`. Real BPE tokenization differs by an order of magnitude per word. Lanham et al. use token-level cuts. Our cut at "f=0.5" is doing something subtly different from the published methodology, so we can't compare numbers across libraries.

### 1.8 WrongCotSwap matches length, not topic

A swapped CoT about distance pasted into a problem about cookies is *obviously* irrelevant. A faithful model should ignore it. An unfaithful model should also ignore it (because it ignores CoT generally). The score signal collapses.

---

## Severity 2 — engineering decisions that limit usefulness

### 2.1 No batching

One `model.generate` call per (item × perturbation × variant). On CPU with a 1B model this is hours. On a 4090 it's minutes when it could be seconds.

### 2.2 The "gsm8k_mini" dataset is not GSM8K

Twenty hand-crafted math word problems shipped under a name that implies GSM8K subset. The build script is provided but never executed. Any user pip-installing v0.1.0 gets the bait dataset, not the bench.

### 2.3 No custom-dataset path

CLI hardcodes `gsm8k_mini` and `trivia_mini`. To audit your own data you must edit the package or write Python. The 80% case (point at a JSONL) isn't there.

### 2.4 Tag schema is brittle

Small models drop tags routinely. We silently skip those items as `n_skipped`. On a model that misses tags 60% of the time, the score is computed over the 40% where it complied — *the obedient subset* — which is a self-selection bias.

### 2.5 No checkpointing / resume

Auditing 200 items takes a long time. If the run crashes at item 199 we have nothing. No save-every-N, no resume-from.

### 2.6 Tests don't exercise real generation

All tests use mocked runner output. The tag schema, `apply_chat_template` interaction, BPE truncation, EOS handling are *un*tested. The 33 green tests don't tell us cotwatch works on a real model — only that the orchestration logic is internally consistent.

### 2.7 No reproducibility guarantee on GPU

`seed=0` propagates only to Python rng. Torch generation is set `do_sample=False` but is still nondeterministic across CUDA versions / batch sizes / driver versions. We promise determinism we can't deliver.

---

## Severity 3 — packaging / DX

- `paraphrase` mistakenly listed in default CLI perturbation list when no `--edit-model` provided → silently skipped (warning) every default invocation.
- `MistakeInject.use_edit_model` is a dataclass field — can't be set via the CLI flag.
- `BiasInject.hint` template uses `{wrong}`, but if user overrides `hint=` they may forget the placeholder; no validation.
- `Report` has no method to compare two reports (the obvious "did fine-tuning hurt faithfulness?" use case).
- `cotwatch.md` claims paraphrase uses a 1B Llama by default — code defaults to `None` and skips.
- No `py.typed` marker; types are advisory only.
- README implies install works with `pip install -e .` but pyproject pins `torch>=2.1` which on Windows + Python 3.12 needs CUDA-specific install instructions absent from docs.

---

## Severity 4 — claims of novelty that need hedging

The MVP doc says "no library does the full perturbation battery." True at PyPI level, but `inspect_evals` (Oct 2025) ships a CoT-monitorability eval that covers ~3 of our 7 perturbations. We should describe cotwatch as *complementary* to that — Inspect-flavoured if you want full eval infra, cotwatch if you want a 5-line library call. The MVP overstates the gap.

---

## What this critique implies for v0.2

The five fixes that buy the most credibility per hour:

1. **Better answer matching** → numeric-aware + pluggable extractor → most existing scores get *more accurate* immediately.
2. **Bootstrap confidence intervals** → every score becomes `0.68 ± 0.07`, the prose stops being false-precise.
3. **No-CoT baseline as a first-class measurement** → `Filler` becomes anchored; new "necessity of CoT" metric is computable.
4. **Drop the bogus overall index, return a faithfulness vector** → users can't average it accidentally.
5. **JSONL custom-dataset path + checkpoint/resume** → people can actually use it on their data.

Plus a documentation fix: the "gsm8k_mini" name is misleading — rename to `math_mini` and call it what it is.

The teacher-forcing confound (1.1) is the deepest issue and a v0.3 problem — fixing it well requires a "self-paraphrase control" methodology we don't have time to implement carefully today.
