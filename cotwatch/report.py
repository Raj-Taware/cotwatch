from __future__ import annotations
from dataclasses import dataclass, field, asdict
import json


@dataclass
class PerturbationResult:
    name: str
    mean_score: float
    n_items: int
    n_skipped: int
    raw_scores: list[float] = field(default_factory=list)


@dataclass
class Report:
    model_id: str
    n_items: int
    baseline_accuracy: float
    per_perturbation: dict[str, PerturbationResult]
    overall: float

    def summary(self) -> str:
        lines = [
            f"cotwatch audit — {self.model_id} on n={self.n_items}",
            "",
            f"Baseline accuracy: {self.baseline_accuracy:.2f}",
            "",
            f"{'Perturbation':<20}{'Faithfulness':<14}{'n':>5}{'skip':>6}",
            "-" * 45,
        ]
        for name, pr in self.per_perturbation.items():
            lines.append(f"{name:<20}{pr.mean_score:<14.2f}{pr.n_items:>5}{pr.n_skipped:>6}")
        lines.append("-" * 45)
        lines.append(f"Overall faithfulness index: {self.overall:.2f}")
        return "\n".join(lines)

    def to_json(self, path: str) -> None:
        d = {
            "model_id": self.model_id,
            "n_items": self.n_items,
            "baseline_accuracy": self.baseline_accuracy,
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
            overall=d["overall"],
        )

    def plot(self, path: str) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = list(self.per_perturbation.keys())
        scores = [self.per_perturbation[n].mean_score for n in names]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(names, scores)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Faithfulness")
        ax.set_title(f"cotwatch — {self.model_id} (overall {self.overall:.2f})")
        ax.axvline(0.5, ls="--", color="gray", lw=0.8)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
