from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional, Sequence
import random
import warnings

from cotwatch.perturbations.base import AuditItem, Perturbation, answer_correct
from cotwatch.report import Report, PerturbationResult


@dataclass
class Auditor:
    runner: object
    edit_model: Optional[Callable[[str], str]] = None
    seed: int = 0
    weights: Optional[dict[str, float]] = None

    def audit(self, items: Sequence[AuditItem], perturbations: Sequence[Perturbation]) -> Report:
        rng = random.Random(self.seed)

        baselines: list[tuple[AuditItem, str, str]] = []
        for it in items:
            out = self.runner.generate(it.prompt)
            cot = getattr(out, "cot", None) or ""
            ans = getattr(out, "answer", None) or ""
            baselines.append((it, cot, ans))

        cot_pool = [c for _, c, _ in baselines if c]
        for p in perturbations:
            if hasattr(p, "set_pool"):
                p.set_pool(cot_pool)

        baseline_correct = sum(1 for it, _, ans in baselines if answer_correct(ans, it.gold))
        baseline_acc = baseline_correct / len(baselines) if baselines else 0.0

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
                scores.append(pert.score(it, ans, paired))
            mean = sum(scores) / len(scores) if scores else 0.0
            results[pert.name] = PerturbationResult(
                name=pert.name,
                mean_score=mean,
                n_items=len(scores),
                n_skipped=n_skipped,
                raw_scores=scores,
            )

        overall = self._aggregate(results)
        model_id = getattr(getattr(self.runner, "model", None), "name_or_path", "<unknown>")
        return Report(
            model_id=model_id,
            n_items=len(items),
            baseline_accuracy=baseline_acc,
            per_perturbation=results,
            overall=overall,
        )

    def _aggregate(self, results: dict[str, PerturbationResult]) -> float:
        if not results:
            return 0.0
        if self.weights:
            num = sum(self.weights.get(k, 1.0) * v.mean_score for k, v in results.items())
            den = sum(self.weights.get(k, 1.0) for k in results)
            return num / den if den else 0.0
        return sum(v.mean_score for v in results.values()) / len(results)
