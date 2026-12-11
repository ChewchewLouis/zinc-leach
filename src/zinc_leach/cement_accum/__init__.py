"""Public facade for cement_accum fixed-point integer micro-batch gradient accumulation."""

from zinc_leach.cement_accum.contracts import (
    CementModelSnapshot,
    CementStepSummary,
    FixedGradAccumulatorState,
    PolicySnapshotMismatchError,
)
from zinc_leach.cement_accum.service import CementGradientEngine

__all__ = [
    "CementGradientEngine",
    "CementModelSnapshot",
    "CementStepSummary",
    "FixedGradAccumulatorState",
    "PolicySnapshotMismatchError",
]
