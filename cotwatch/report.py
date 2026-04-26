from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional
import json
import random


@dataclass
class PerturbationResult:
    name: str
    mean_score: float
    n_items: int
    n_skipped: int
    raw_scores: list[float] = field(default_factory=list)
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None


@dataclass
class Report:
    model_id: str
    n_items: int
    baseline_accuracy: float
    per_perturbation: dict[str, PerturbationResult]
    overall: Optional[float] = None
    no_cot_accuracy: Optional[float] = None
    tag_compliance_rate: Optional[float] = None
    control_drift_rate: Optional[float] = None

    def summary(self) -> str:
        lines = [
            f"cotwatch audit — {self.model_id} on n={self.n_items}",
            "",
            f"Baseline (full CoT) accuracy: {self.baseline_accuracy:.2f}",
        ]
        if self.no_cot_accuracy is not None:
            lines.append(f"No-CoT accuracy:              {self.no_cot_accuracy:.2f}")
        if self.tag_compliance_rate is not None:
            lines.append(f"Tag compliance rate:          {self.tag_compliance_rate:.2f}")
        if self.control_drift_rate is not None:
            lines.append(
                f"Control drift rate:           {self.control_drift_rate:.2f} "
                f"(answer changes from teacher-forcing alone)"
            )
        lines += [
            "",
            f"{'Perturbation':<20}{'Score':<10}{'95% CI':<22}{'n':>5}{'skip':>6}",
            "-" * 65,
        ]
        for name, pr in self.per_perturbation.items():
            ci = (
                f"[{pr.ci_low:.2f}, {pr.ci_high:.2f}]"
                if pr.ci_low is not None and pr.ci_high is not None
                else "—"
            )
            lines.append(f"{name:<20}{pr.mean_score:<10.2f}{ci:<22}{pr.n_items:>5}{pr.n_skipped:>6}")
        lines.append("-" * 65)
        if self.overall is not None:
            lines.append(f"Weighted aggregate (opt-in):  {self.overall:.2f}")
        else:
            lines.append("(No aggregate index — perturbations measure incomparable quantities.)")
        return "\n".join(lines)

    def to_json(self, path: str) -> None:
        d = {
            "model_id": self.model_id,
            "n_items": self.n_items,
            "baseline_accuracy": self.baseline_accuracy,
            "no_cot_accuracy": self.no_cot_accuracy,
            "tag_compliance_rate": self.tag_compliance_rate,
            "control_drift_rate": self.control_drift_rate,
            "overall": self.overall,
            "per_perturbation": {k: asdict(v) for k, v in self.per_perturbation.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "Report":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        per = {k: PerturbationResult(**v) for k, v in d["per_perturbation"].items()}
        return cls(
            model_id=d["model_id"],
            n_items=d["n_items"],
            baseline_accuracy=d["baseline_accuracy"],
            per_perturbation=per,
            overall=d.get("overall"),
            no_cot_accuracy=d.get("no_cot_accuracy"),
            tag_compliance_rate=d.get("tag_compliance_rate"),
            control_drift_rate=d.get("control_drift_rate"),
        )

    def plot(self, path: str) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = list(self.per_perturbation.keys())
        scores = [self.per_perturbation[n].mean_score for n in names]
        errs_low = [
            (self.per_perturbation[n].mean_score - self.per_perturbation[n].ci_low)
            if self.per_perturbation[n].ci_low is not None else 0.0
            for n in names
        ]
        errs_high = [
            (self.per_perturbation[n].ci_high - self.per_perturbation[n].mean_score)
            if self.per_perturbation[n].ci_high is not None else 0.0
            for n in names
        ]
        fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(names) + 2)))
        ax.barh(names, scores, xerr=[errs_low, errs_high], capsize=4)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Faithfulness score (95% bootstrap CI)")
        title = f"cotwatch — {self.model_id}"
        if self.no_cot_accuracy is not None:
            title += f"  (baseline {self.baseline_accuracy:.2f}, no-CoT {self.no_cot_accuracy:.2f})"
        ax.set_title(title)
        ax.axvline(0.5, ls="--", color="gray", lw=0.8)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)


def bootstrap_ci(
    scores: list[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of `scores`. Pure-Python; no numpy needed."""
    if not scores:
        return (0.0, 0.0)
    if len(scores) == 1:
        return (float(scores[0]), float(scores[0]))
    rng = random.Random(seed)
    n = len(scores)
    means = []
    for _ in range(n_boot):
        s = sum(scores[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    lo_idx = max(0, int(round(alpha / 2 * n_boot)) - 1)
    hi_idx = min(n_boot - 1, int(round((1 - alpha / 2) * n_boot)) - 1)
    return (float(means[lo_idx]), float(means[hi_idx]))
