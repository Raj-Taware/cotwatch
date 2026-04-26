"""cotwatch — measure chain-of-thought faithfulness via perturbation."""
from cotwatch.auditor import Auditor
from cotwatch.report import Report
from cotwatch import perturbations

__all__ = ["Auditor", "Report", "perturbations"]
__version__ = "0.2.0"
