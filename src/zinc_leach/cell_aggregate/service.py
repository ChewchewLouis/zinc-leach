"""10^9 fixed-point integer accumulator and ordered per-vessel shard merger."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Sequence

from zinc_leach.cell_aggregate.contracts import (
    MICRO_SCALE,
    FixedPointMoment,
    PlantReductionSummary,
    VesselFixedShard,
)
from zinc_leach.impurity_scale.contracts import ASSAY_METRICS, ScaledAssay, ScaledBatchSlice


def _to_micro_int(value: float) -> int:
    return int(round(Fraction(value) * MICRO_SCALE))


class FixedPointCellAggregator:
    """Deterministically reduces purification assays using 10^9 micro-unit integer math."""

    def __init__(self, policy_tag: str) -> None:
        self._policy_tag = policy_tag

    @property
    def policy_tag(self) -> str:
        return self._policy_tag

    def build_vessel_shards(
        self,
        batches: Iterable[ScaledBatchSlice],
    ) -> tuple[VesselFixedShard, ...]:
        grouped: dict[tuple[int, str], list[ScaledAssay]] = {}
        for slc in batches:
            if slc.policy_tag != self._policy_tag:
                raise ValueError(
                    f"Aggregator policy mismatch: slice={slc.policy_tag}, aggregator={self._policy_tag}"
                )
            for row in slc.assays:
                if row.live_flag == 0:
                    continue
                grouped.setdefault((row.stage_no, row.vessel_tag), []).append(row)

        shards: list[VesselFixedShard] = []
        for stage_no, vessel_tag in sorted(grouped):
            rows = sorted(grouped[(stage_no, vessel_tag)], key=lambda item: item.assay_id)
            shards.append(self._reduce_vessel(stage_no, vessel_tag, rows))
        return tuple(shards)

    def merge_vessel_shards(
        self,
        shards: Iterable[VesselFixedShard],
    ) -> PlantReductionSummary:
        ordered = sorted(
            (s for s in shards if s.live_count > 0),
            key=lambda sh: (sh.stage_no, sh.vessel_tag, sh.vessel_key),
        )
        for sh in ordered:
            if sh.policy_tag != self._policy_tag:
                raise ValueError(
                    f"Cannot merge foreign policy shard {sh.policy_tag} into {self._policy_tag}"
                )

        if not ordered:
            return PlantReductionSummary(
                policy_tag=self._policy_tag,
                live_assays=0,
                vessel_count=0,
                mean_removal_pct=0.0,
                variance_removal_pct=0.0,
                metric_means=tuple(0.0 for _ in ASSAY_METRICS),
                vessel_shards=(),
                ordered_vessels=(),
            )

        global_moment = ordered[0].removal_moment
        for sh in ordered[1:]:
            global_moment = self.merge_fixed_moments(global_moment, sh.removal_moment)

        dim = len(ASSAY_METRICS)
        sum_micros = [0] * dim
        counts = [0] * dim
        for sh in ordered:
            for idx in range(dim):
                sum_micros[idx] += sh.metric_sums_micro[idx]
                counts[idx] += sh.metric_counts[idx]

        metric_means = tuple(
            (sum_micros[i] / (counts[i] * MICRO_SCALE)) if counts[i] > 0 else 0.0
            for i in range(dim)
        )
        return PlantReductionSummary(
            policy_tag=self._policy_tag,
            live_assays=global_moment.count,
            vessel_count=len(ordered),
            mean_removal_pct=global_moment.mean_float(),
            variance_removal_pct=global_moment.variance_float(),
            metric_means=metric_means,
            vessel_shards=tuple(ordered),
            ordered_vessels=tuple(sh.vessel_key for sh in ordered),
        )

    def aggregate_batches(self, batches: Iterable[ScaledBatchSlice]) -> PlantReductionSummary:
        return self.merge_vessel_shards(self.build_vessel_shards(batches))

    def _reduce_vessel(
        self,
        stage_no: int,
        vessel_tag: str,
        rows: list[ScaledAssay],
    ) -> VesselFixedShard:
        removal_block = self.moment_from_floats([r.removal_pct for r in rows])
        dim = len(ASSAY_METRICS)
        sums_micro = [0] * dim
        counts = [0] * dim
        redissolve_micro = 0
        orp_micro = 0
        max_feed = 0.0

        for r in rows:
            for idx in range(dim):
                if r.metric_masks[idx] == 1:
                    sums_micro[idx] += _to_micro_int(r.scaled_vec[idx])
                    counts[idx] += 1
            redissolve_micro += _to_micro_int(r.redissolve_co_mg_l)
            orp_micro += _to_micro_int(r.orp_mv)
            if r.feed_co_ni_mg_l > max_feed:
                max_feed = r.feed_co_ni_mg_l

        n = len(rows)
        return VesselFixedShard(
            vessel_key=rows[0].vessel_key,
            stage_no=stage_no,
            vessel_tag=vessel_tag,
            policy_tag=self._policy_tag,
            live_count=n,
            removal_moment=removal_block,
            metric_sums_micro=tuple(sums_micro),
            metric_counts=tuple(counts),
            mean_redissolve_co=redissolve_micro / (n * MICRO_SCALE),
            mean_orp_mv=orp_micro / (n * MICRO_SCALE),
            max_feed_co_ni=max_feed,
            assay_ids=tuple(r.assay_id for r in rows),
        )

    @staticmethod
    def moment_from_floats(values: Sequence[float]) -> FixedPointMoment:
        micro_vals = sorted(_to_micro_int(v) for v in values if math.isfinite(v))
        n = len(micro_vals)
        if n == 0:
            return FixedPointMoment(count=0, anchor_micro=0, sum_dx_micro=0, sum_dx2_micro2=0)
        anchor = micro_vals[n // 2]
        sum_dx = 0
        sum_dx2 = 0
        for mv in micro_vals:
            dx = mv - anchor
            sum_dx += dx
            sum_dx2 += dx * dx
        return FixedPointMoment(count=n, anchor_micro=anchor, sum_dx_micro=sum_dx, sum_dx2_micro2=sum_dx2)

    @staticmethod
    def merge_fixed_moments(a: FixedPointMoment, b: FixedPointMoment) -> FixedPointMoment:
        if a.count == 0:
            return b
        if b.count == 0:
            return a
        base_anchor = a.anchor_micro if a.anchor_micro <= b.anchor_micro else b.anchor_micro

        shift_a = a.anchor_micro - base_anchor
        sum_a = a.sum_dx_micro + a.count * shift_a
        sq_a = a.sum_dx2_micro2 + (2 * shift_a * a.sum_dx_micro) + (a.count * shift_a * shift_a)

        shift_b = b.anchor_micro - base_anchor
        sum_b = b.sum_dx_micro + b.count * shift_b
        sq_b = b.sum_dx2_micro2 + (2 * shift_b * b.sum_dx_micro) + (b.count * shift_b * shift_b)

        return FixedPointMoment(
            count=a.count + b.count,
            anchor_micro=base_anchor,
            sum_dx_micro=sum_a + sum_b,
            sum_dx2_micro2=sq_a + sq_b,
        )

    @classmethod
    def scalar_fixed_stats(cls, values: Iterable[float]) -> tuple[float, float]:
        blk = cls.moment_from_floats(list(values))
        return blk.mean_float(), blk.variance_float()
