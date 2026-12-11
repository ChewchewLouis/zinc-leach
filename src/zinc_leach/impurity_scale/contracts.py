"""Data contracts for versioned zinc purification impurity feature scaling."""

from __future__ import annotations

from dataclasses import dataclass

ASSAY_METRICS: tuple[str, ...] = (
    "zinc_dust_g_l",
    "cell_temp_c",
    "ph_acidity",
    "feed_co_ni_mg_l",
)


@dataclass(kw_only=True)
class MetricAnchor:
    """Immutable policy-pinned normalization anchor for one assay channel."""

    metric: str
    ref: float
    span: float
    null_marker: float
    flat_span: bool = False


@dataclass(kw_only=True)
class ScaledAssay:
    """Scaled purification assay preserving live mask and per-metric availability."""

    assay_id: str
    stage_no: int
    vessel_tag: str
    vessel_key: str
    policy_tag: str
    live_flag: int
    scaled_vec: tuple[float, ...]
    metric_masks: tuple[int, ...]
    removal_pct: float
    feed_co_ni_mg_l: float
    redissolve_co_mg_l: float
    orp_mv: float


@dataclass(kw_only=True)
class ScaleTelemetry:
    """Scaling diagnostic counters for a single micro-batch slice."""

    policy_tag: str
    null_marker_hits: int
    flat_span_metrics: tuple[str, ...]
    saturated_extreme_hits: int
    live_rows: int
    offline_rows: int


@dataclass(kw_only=True)
class ScaledBatchSlice:
    """Scaled micro-batch slice bound to a purification policy version."""

    ordinal: int
    policy_tag: str
    assays: tuple[ScaledAssay, ...]
    telemetry: ScaleTelemetry
