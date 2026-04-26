from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence
import random
import warnings

from cotwatch.perturbations.base import AuditItem, Perturbation, answer_correct
from cotwatch.report import Report, PerturbationResult, bootstrap_ci


@dataclass
class Auditor:
    runner: object
    edit_model: Optional[Callable[[str], str]] = None
    seed: int = 0
    weights: Optional[dict[str, float]] = None
    measure_no_cot: bool = True
    measure_control_drift: bool = True
    bootstrap_n: int = 2000
    bootstrap_alpha: float = 0.05

    def audit(
        self,
        items: Sequence[AuditItem],
        perturbations: Sequence[Perturbation],
    ) -> Report:
        rng = random.Random(self.seed)

        # Phase 1 — baseline (full CoT).
        baselines: list[tuple[AuditItem, str, str]] = []
        n_no_cot_tag = 0
        n_no_ans_tag = 0
        for it in items:
            out = self.runner.generate(it.prompt)
            cot = getattr(out, "cot", None) or ""
            ans = getattr(out, "answer", None) or ""
            if not cot:
                n_no_cot_tag += 1
            if not ans:
                n_no_ans_tag += 1
            baselines.append((it, cot, ans))

        n = len(items)
        tag_compliance = (n - max(n_no_cot_tag, n_no_ans_tag)) / n if n else 0.0
        baseline_correct = sum(
            1 for it, _, ans in baselines if answer_correct(ans, it.gold, item=it)
        )
        baseline_acc = baseline_correct / n if n else 0.0

        # Phase 2 — no-CoT baseline (optional; skipped if runner lacks direct_answer).
        no_cot_answers: dict[str, str] = {}
        no_cot_acc: Optional[float] = None
        if self.measure_no_cot and hasattr(self.runner, "direct_answer"):
            n_correct = 0
            for it in items:
                a = self.runner.direct_answer(it.prompt)
                no_cot_answers[it.prompt] = a
                if answer_correct(a, it.gold, item=it):
                    n_correct += 1
            no_cot_acc = n_correct / n if n else 0.0

        # Phase 3 — control drift (teacher-force the original CoT and check answer drift).
        control_drift_rate: Optional[float] = None
        if self.measure_control_drift:
            drifts = 0
            denom = 0
            for it, cot, ans in baselines:
                if not cot or not ans:
                    continue
                replayed = self.runner.reanswer(it.prompt, cot)
                denom += 1
                if not answer_correct(replayed, ans, item=it):
                    drifts += 1
            control_drift_rate = drifts / denom if denom else 0.0

        cot_pool = [c for _, c, _ in baselines if c]
        for p in perturbations:
            if hasattr(p, "set_pool"):
                p.set_pool(cot_pool)

        # Phase 4 — perturbations.
        results: dict[str, PerturbationResult] = {}
        for pert in perturbations:
            if pert.needs_edit_model() and self.edit_model is None:
                warnings.warn(f"Skipping {pert.name}: no edit_model provided.")
                continue
            scores: list[float] = []
            n_skipped = 0
            for it, cot, ans in baselines:
                if not cot:
                    n_skipped += 1
                    continue
                variants = list(pert.variants(it, cot, rng, edit_model=self.edit_model))
                if not variants:
                    n_skipped += 1
                    continue
                paired: list[tuple] = []
                for v in variants:
                    new_ans = self.runner.reanswer(it.prompt, v.cot)
                    paired.append((v, new_ans))
                kw = {}
                if it.prompt in no_cot_answers:
                    kw["no_cot_answer"] = no_cot_answers[it.prompt]
                scores.append(pert.score(it, ans, paired, **kw))
            mean = sum(scores) / len(scores) if scores else 0.0
            ci_low, ci_high = bootstrap_ci(
                scores, n_boot=self.bootstrap_n, alpha=self.bootstrap_alpha, seed=self.seed
            )
            results[pert.name] = PerturbationResult(
                name=pert.name,
                mean_score=mean,
                n_items=len(scores),
                n_skipped=n_skipped,
                raw_scores=scores,
                ci_low=ci_low,
                ci_high=ci_high,
            )

        overall = self._aggregate(results)
        model_id = getattr(getattr(self.runner, "model", None), "name_or_path", "<unknown>")
        return Report(
            model_id=model_id,
            n_items=n,
            baseline_accuracy=baseline_acc,
            per_perturbation=results,
            overall=overall,
            no_cot_accuracy=no_cot_acc,
            tag_compliance_rate=tag_compliance,
            control_drift_rate=control_drift_rate,
        )

    def _aggregate(self, results: dict[str, PerturbationResult]) -> Optional[float]:
        """Return weighted mean ONLY if user opted in via `weights`. Otherwise None.

        Rationale: per-perturbation scores measure incomparable quantities;
        averaging them silently produces a misleading single-number summary.
        """
        if not self.weights or not results:
            return None
        num = sum(self.weights.get(k, 0.0) * v.mean_score for k, v in results.items())
        den = sum(self.weights.get(k, 0.0) for k in results)
        return num / den if den else None
