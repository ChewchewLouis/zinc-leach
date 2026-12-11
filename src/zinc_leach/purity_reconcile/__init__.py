"""Public facade for purity_reconcile five-mode equivalence and linear benchmarks."""

from zinc_leach.purity_reconcile.contracts import (
    EquivalenceMatrixReport,
    ExecutionModeSnapshot,
    LinearBenchResult,
    PurityDeltaReport,
)
from zinc_leach.purity_reconcile.service import PurityReconciler

__all__ = [
    "EquivalenceMatrixReport",
    "ExecutionModeSnapshot",
    "LinearBenchResult",
    "PurityDeltaReport",
    "PurityReconciler",
]
