"""Contracts for fixed-point integer cementation removal gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass


class PolicySnapshotMismatchError(RuntimeError):
    """Raised when a batch or snapshot violates the active policy_tag binding."""


@dataclass(kw_only=True)
class CementModelSnapshot:
    """Linear Co/Ni removal predictor parameters pinned to a purification policy."""

    policy_tag: str
    slopes: tuple[float, ...]
    offset_bias: float
    epoch_step: int

    def estimate_removal(self, scaled_vec: tuple[float, ...], metric_masks: tuple[int, ...]) -> float:
        acc = self.offset_bias
        for w, x, m in zip(self.slopes, scaled_vec, metric_masks):
            if m == 1:
                acc += w * x
        return acc


@dataclass(kw_only=True)
class FixedGradAccumulatorState:
    """Exact 10^9 micro-unit integer accumulator state prior to stepping."""

    policy_tag: str
    assay_count: int
    batches_folded: int
    weight_sum_micro: int
    grad_slopes_micro: tuple[int, ...]
    grad_bias_micro: int
    loss_sum_micro: int


@dataclass(kw_only=True)
class CementStepSummary:
    """Outcome of a single hyperbolic-decay parameter step."""

    policy_tag: str
    before_snapshot: CementModelSnapshot
    after_snapshot: CementModelSnapshot
    effective_eta: float
    mean_grad_slopes: tuple[float, ...]
    mean_grad_bias: float
    weighted_mse: float
    assay_count: int
    total_weight: float
