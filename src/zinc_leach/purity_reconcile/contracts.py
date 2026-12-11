"""Contracts for zinc purification equivalence verification, delta audit, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(kw_only=True)
class ExecutionModeSnapshot:
    """Outputs captured for one batching/permutation execution mode."""

    label: str
    live_assays: int
    mean_removal_pct: float
    variance_removal_pct: float
    slopes: tuple[float, ...]
    offset_bias: float
    weighted_mse: float
    flagged_vessels: tuple[str, ...]


@dataclass(kw_only=True)
class EquivalenceMatrixReport:
    """Five-mode equivalence report verifying exact fixed-point alignment."""

    policy_tag: str
    tol: float
    equivalent: bool
    max_mean_gap: float
    max_var_gap: float
    max_slope_gap: float
    max_bias_gap: float
    snapshots: tuple[ExecutionModeSnapshot, ...]

    def to_payload(self) -> dict[str, Any]:
        return {
            "policy_tag": self.policy_tag,
            "tol": self.tol,
            "equivalent": self.equivalent,
            "max_mean_gap": self.max_mean_gap,
            "max_var_gap": self.max_var_gap,
            "max_slope_gap": self.max_slope_gap,
            "max_bias_gap": self.max_bias_gap,
            "labels": [s.label for s in self.snapshots],
        }


@dataclass(kw_only=True)
class PurityDeltaReport:
    """Before-vs-after removal prediction error reconciliation."""

    policy_tag: str
    live_assays: int
    mean_removal_pct: float
    pre_mae: float
    post_mae: float
    error_reduced: bool
    flagged_vessels: tuple[str, ...]
    high_cobalt_vessels: tuple[str, ...]


@dataclass(kw_only=True)
class LinearBenchResult:
    """Linear O(N) runtime throughput, P95 latency, and tracemalloc peak."""

    items: int
    batches: int
    wall_ms: float
    assays_per_sec: float
    p95_batch_ms: float
    peak_mem_kb: float

    def to_payload(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batches": self.batches,
            "wall_ms": round(self.wall_ms, 3),
            "assays_per_sec": round(self.assays_per_sec, 1),
            "p95_batch_ms": round(self.p95_batch_ms, 3),
            "peak_mem_kb": round(self.peak_mem_kb, 2),
        }
