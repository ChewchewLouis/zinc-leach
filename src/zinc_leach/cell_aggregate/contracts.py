"""Contracts for 10^9 resolution fixed-point integer vessel aggregation."""

from __future__ import annotations

from dataclasses import dataclass

MICRO_SCALE: int = 1_000_000_000
MICRO_SCALE_SQ: int = MICRO_SCALE * MICRO_SCALE


@dataclass(kw_only=True)
class FixedPointMoment:
    """Exact arbitrary-precision integer moment block scaled by 10^9 micro-units."""

    count: int
    anchor_micro: int
    sum_dx_micro: int
    sum_dx2_micro2: int

    def mean_float(self) -> float:
        if self.count <= 0:
            return 0.0
        mean_micro = self.anchor_micro + (self.sum_dx_micro / self.count)
        return mean_micro / MICRO_SCALE

    def variance_float(self) -> float:
        if self.count <= 0:
            return 0.0
        numerator = self.count * self.sum_dx2_micro2 - (self.sum_dx_micro * self.sum_dx_micro)
        if numerator <= 0:
            return 0.0
        return numerator / (self.count * self.count * MICRO_SCALE_SQ)


@dataclass(kw_only=True)
class VesselFixedShard:
    """Deterministic fixed-point aggregate for one purification stage and vessel."""

    vessel_key: str
    stage_no: int
    vessel_tag: str
    policy_tag: str
    live_count: int
    removal_moment: FixedPointMoment
    metric_sums_micro: tuple[int, ...]
    metric_counts: tuple[int, ...]
    mean_redissolve_co: float
    mean_orp_mv: float
    max_feed_co_ni: float
    assay_ids: tuple[str, ...]

    def mean_removal_pct(self) -> float:
        return self.removal_moment.mean_float()

    def variance_removal_pct(self) -> float:
        return self.removal_moment.variance_float()


@dataclass(kw_only=True)
class PlantReductionSummary:
    """Global plant-wide reduction merged across sorted vessel shards."""

    policy_tag: str
    live_assays: int
    vessel_count: int
    mean_removal_pct: float
    variance_removal_pct: float
    metric_means: tuple[float, ...]
    vessel_shards: tuple[VesselFixedShard, ...]
    ordered_vessels: tuple[str, ...]
