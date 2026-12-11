"""Detects cobalt/nickel redissolution vessels while preserving high-cobalt ore feeds."""

from __future__ import annotations

import math

from zinc_leach.cell_aggregate.contracts import PlantReductionSummary, VesselFixedShard
from zinc_leach.cement_accum.contracts import CementStepSummary
from zinc_leach.electrowin_store.contracts import PurifyPolicy
from zinc_leach.residue_gate.contracts import (
    CellSafetyReport,
    ResidueGateDecision,
    VesselVerdict,
)


class ResidueSafetyGate:
    """Flags redissolution anomaly vessels and protects valid high-cobalt long-tail feeds."""

    def __init__(self, policy: PurifyPolicy) -> None:
        self._policy = policy

    def evaluate_vessels(self, summary: PlantReductionSummary) -> ResidueGateDecision:
        if summary.policy_tag != self._policy.policy_tag:
            raise ValueError(
                f"Gate policy mismatch: summary={summary.policy_tag}, gate={self._policy.policy_tag}"
            )

        verdicts: list[VesselVerdict] = []
        flagged: list[str] = []
        high_co: list[str] = []
        normal: list[str] = []

        for sh in summary.vessel_shards:
            v = self._judge_vessel(sh)
            verdicts.append(v)
            if v.flagged:
                flagged.append(sh.vessel_key)
            elif v.high_cobalt_preserved:
                high_co.append(sh.vessel_key)
            else:
                normal.append(sh.vessel_key)

        return ResidueGateDecision(
            policy_tag=self._policy.policy_tag,
            verdicts=tuple(verdicts),
            flagged_vessels=tuple(flagged),
            high_cobalt_vessels=tuple(high_co),
            normal_vessels=tuple(normal),
        )

    def _judge_vessel(self, sh: VesselFixedShard) -> VesselVerdict:
        co_out = sh.mean_redissolve_co
        orp = sh.mean_orp_mv
        rem = sh.mean_removal_pct()
        co_lim = self._policy.redissolve_co_limit
        orp_ceil = self._policy.orp_redissolve_ceiling
        hi_feed_th = self._policy.high_cobalt_feed_threshold
        wt_min = self._policy.flagged_cell_weight_min

        co_breach = co_out > co_lim
        orp_breach = orp > orp_ceil
        is_high_cobalt = sh.max_feed_co_ni >= hi_feed_th

        if co_breach and orp_breach:
            excess = (co_out - co_lim) * 3.0 + (orp - orp_ceil) / 50.0
            factor = max(wt_min, round(1.0 / (1.0 + max(0.0, excess)), 6))
            return VesselVerdict(
                vessel_key=sh.vessel_key,
                classification="redissolution_quarantined",
                factor=factor,
                flagged=True,
                high_cobalt_preserved=False,
                mean_removal_pct=rem,
                mean_redissolve_co=co_out,
                mean_orp_mv=orp,
                max_feed_co_ni=sh.max_feed_co_ni,
                diagnosis=f"co_ni_redissolution(co={co_out:.2f},orp={orp:.1f})",
            )

        if co_breach or orp_breach:
            if is_high_cobalt and co_out <= co_lim * 1.15 and orp <= orp_ceil + 15.0 and rem >= 90.0:
                return VesselVerdict(
                    vessel_key=sh.vessel_key,
                    classification="high_cobalt_tough_ore_protected",
                    factor=1.0,
                    flagged=False,
                    high_cobalt_preserved=True,
                    mean_removal_pct=rem,
                    mean_redissolve_co=co_out,
                    mean_orp_mv=orp,
                    max_feed_co_ni=sh.max_feed_co_ni,
                    diagnosis="high_cobalt_load_tail_protected",
                )
            return VesselVerdict(
                vessel_key=sh.vessel_key,
                classification="single_signal_downweighted",
                factor=max(wt_min, 0.32),
                flagged=True,
                high_cobalt_preserved=False,
                mean_removal_pct=rem,
                mean_redissolve_co=co_out,
                mean_orp_mv=orp,
                max_feed_co_ni=sh.max_feed_co_ni,
                diagnosis=f"partial_redissolution_risk(co={co_out:.2f},orp={orp:.1f})",
            )

        if is_high_cobalt:
            return VesselVerdict(
                vessel_key=sh.vessel_key,
                classification="high_cobalt_feed_retained",
                factor=1.0,
                flagged=False,
                high_cobalt_preserved=True,
                mean_removal_pct=rem,
                mean_redissolve_co=co_out,
                mean_orp_mv=orp,
                max_feed_co_ni=sh.max_feed_co_ni,
                diagnosis=f"high_cobalt_long_tail(feed={sh.max_feed_co_ni:.1f})",
            )

        return VesselVerdict(
            vessel_key=sh.vessel_key,
            classification="nominal",
            factor=1.0,
            flagged=False,
            high_cobalt_preserved=False,
            mean_removal_pct=rem,
            mean_redissolve_co=co_out,
            mean_orp_mv=orp,
            max_feed_co_ni=sh.max_feed_co_ni,
            diagnosis="nominal_cementation",
        )

    def verify_plant_safety(
        self,
        decision: ResidueGateDecision,
        step: CementStepSummary,
        *,
        max_slope_norm: float = 40.0,
        max_flagged_ratio: float = 0.6,
    ) -> CellSafetyReport:
        breaches: list[str] = []
        slopes = step.after_snapshot.slopes
        norm = math.sqrt(sum(s * s for s in slopes))
        if not math.isfinite(norm) or norm > max_slope_norm:
            breaches.append(f"slope_norm_exceeded:{norm:.3f}")
        if not math.isfinite(step.after_snapshot.offset_bias):
            breaches.append("non_finite_offset_bias")

        total_v = len(decision.verdicts)
        f_ratio = (len(decision.flagged_vessels) / total_v) if total_v > 0 else 0.0
        if f_ratio > max_flagged_ratio:
            breaches.append(f"excessive_redissolution_ratio:{f_ratio:.2f}")

        if not math.isfinite(step.weighted_mse):
            breaches.append("non_finite_mse")

        return CellSafetyReport(
            policy_tag=self._policy.policy_tag,
            compliant=len(breaches) == 0,
            slope_norm=norm,
            flagged_ratio=f_ratio,
            weighted_mse=step.weighted_mse,
            breaches=tuple(breaches),
        )
