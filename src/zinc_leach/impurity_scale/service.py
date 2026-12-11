"""Versioned impurity assay scaler with exact Fraction offset stability and guards."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable

from zinc_leach.electrowin_store.contracts import PurifyPolicy
from zinc_leach.impurity_scale.contracts import (
    ASSAY_METRICS,
    MetricAnchor,
    ScaledAssay,
    ScaledBatchSlice,
    ScaleTelemetry,
)
from zinc_leach.leach_intake.contracts import AssayBatchSlice, GatedAssay

_FLAT_SPAN_EPS = 1e-15
_CAP_BOUND = 18.0
_HUGE_TRIGGER = 1e9
_TINY_TRIGGER = 1e-70


class ImpurityScaler:
    """Scales zinc purification assay metrics deterministically from versioned anchors."""

    def __init__(self, policy: PurifyPolicy) -> None:
        self._policy = policy
        self._anchors: dict[str, MetricAnchor] = {}
        for metric in ASSAY_METRICS:
            cfg = policy.assay_norms.get(metric, {"ref": 0.0, "span": 1.0, "null_marker": -888.0})
            ref_val = float(cfg["ref"])
            span_val = float(cfg["span"])
            marker = float(cfg["null_marker"])
            is_flat = (not math.isfinite(span_val)) or abs(span_val) <= _FLAT_SPAN_EPS
            self._anchors[metric] = MetricAnchor(
                metric=metric,
                ref=ref_val if math.isfinite(ref_val) else 0.0,
                span=0.0 if is_flat else abs(span_val),
                null_marker=marker,
                flat_span=is_flat,
            )

    @property
    def policy_tag(self) -> str:
        return self._policy.policy_tag

    def scale_batch(self, batch: AssayBatchSlice) -> ScaledBatchSlice:
        if batch.policy_tag != self._policy.policy_tag:
            raise ValueError(
                f"Policy mismatch in scaler: batch={batch.policy_tag}, scaler={self._policy.policy_tag}"
            )

        scaled_rows: list[ScaledAssay] = []
        null_hits = 0
        extreme_hits = 0
        live_rows = 0
        offline_rows = 0

        for item in batch.records:
            row, n_hits, e_hits = self._scale_record(item)
            scaled_rows.append(row)
            null_hits += n_hits
            extreme_hits += e_hits
            if row.live_flag == 1:
                live_rows += 1
            else:
                offline_rows += 1

        flat_names = tuple(m for m, a in self._anchors.items() if a.flat_span)
        telem = ScaleTelemetry(
            policy_tag=self._policy.policy_tag,
            null_marker_hits=null_hits,
            flat_span_metrics=flat_names,
            saturated_extreme_hits=extreme_hits,
            live_rows=live_rows,
            offline_rows=offline_rows,
        )
        return ScaledBatchSlice(
            ordinal=batch.ordinal,
            policy_tag=self._policy.policy_tag,
            assays=tuple(scaled_rows),
            telemetry=telem,
        )

    def scale_all(self, batches: Iterable[AssayBatchSlice]) -> tuple[ScaledBatchSlice, ...]:
        return tuple(self.scale_batch(b) for b in batches)

    def _scale_record(self, gated: GatedAssay) -> tuple[ScaledAssay, int, int]:
        a = gated.assay
        if gated.live_flag == 0:
            zeros = tuple(0.0 for _ in ASSAY_METRICS)
            zmask = tuple(0 for _ in ASSAY_METRICS)
            return (
                ScaledAssay(
                    assay_id=a.assay_id,
                    stage_no=a.stage_no,
                    vessel_tag=a.vessel_tag,
                    vessel_key=a.vessel_key(),
                    policy_tag=self._policy.policy_tag,
                    live_flag=0,
                    scaled_vec=zeros,
                    metric_masks=zmask,
                    removal_pct=0.0,
                    feed_co_ni_mg_l=0.0,
                    redissolve_co_mg_l=0.0,
                    orp_mv=0.0,
                ),
                0,
                0,
            )

        raw_metrics = (a.zinc_dust_g_l, a.cell_temp_c, a.ph_acidity, a.feed_co_ni_mg_l)
        vec: list[float] = []
        masks: list[int] = []
        null_hits = 0
        extreme_hits = 0

        for name, val in zip(ASSAY_METRICS, raw_metrics):
            anc = self._anchors[name]
            if (not math.isfinite(val)) or (math.isfinite(anc.null_marker) and val == anc.null_marker):
                vec.append(0.0)
                masks.append(0)
                null_hits += 1
                continue

            masks.append(1)
            if anc.flat_span:
                vec.append(0.0)
                continue

            z_val, saturated = self._stabilized_ratio(val, anc.ref, anc.span)
            if saturated:
                extreme_hits += 1
            vec.append(z_val)

        return (
            ScaledAssay(
                assay_id=a.assay_id,
                stage_no=a.stage_no,
                vessel_tag=a.vessel_tag,
                vessel_key=a.vessel_key(),
                policy_tag=self._policy.policy_tag,
                live_flag=1,
                scaled_vec=tuple(vec),
                metric_masks=tuple(masks),
                removal_pct=float(a.removal_pct),
                feed_co_ni_mg_l=float(a.feed_co_ni_mg_l),
                redissolve_co_mg_l=float(a.redissolve_co_mg_l),
                orp_mv=float(a.orp_mv),
            ),
            null_hits,
            extreme_hits,
        )

    @staticmethod
    def _stabilized_ratio(val: float, ref: float, span: float) -> tuple[float, bool]:
        if abs(val) >= _HUGE_TRIGGER or abs(ref) >= _HUGE_TRIGGER:
            diff_frac = Fraction(val) - Fraction(ref)
            if diff_frac == 0:
                return 0.0, True
            span_frac = Fraction(span)
            ratio_frac = diff_frac / span_frac
            sign = -1.0 if ratio_frac < 0 else 1.0
            abs_r = abs(ratio_frac)
            if abs_r > Fraction(int(_CAP_BOUND)):
                return sign * _CAP_BOUND, True
            return float(ratio_frac), True

        if 0.0 < abs(val) <= _TINY_TRIGGER and abs(ref) <= _TINY_TRIGGER:
            if span <= _TINY_TRIGGER:
                return 0.0, True
            val_ratio = float((Fraction(val) - Fraction(ref)) / Fraction(span))
            return max(-_CAP_BOUND, min(_CAP_BOUND, val_ratio)), True

        ratio = float((Fraction(val) - Fraction(ref)) / Fraction(span))
        if not math.isfinite(ratio):
            return 0.0, True
        if abs(ratio) > _CAP_BOUND:
            return math.copysign(_CAP_BOUND, ratio), True
        return ratio, False

    @staticmethod
    def exact_offset_moments(series: Iterable[float]) -> tuple[float, float]:
        pts = sorted(Fraction(x) for x in series if math.isfinite(x))
        n = len(pts)
        if n == 0:
            return 0.0, 0.0
        anchor = pts[n // 2]
        deltas = [p - anchor for p in pts]
        mean_shift = sum(deltas, Fraction(0)) / n
        mean_val = anchor + mean_shift
        ssq = sum(((d - mean_shift) * (d - mean_shift) for d in deltas), Fraction(0))
        return float(mean_val), float(ssq / n)
