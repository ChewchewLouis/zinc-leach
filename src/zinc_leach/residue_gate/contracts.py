"""Contracts for cobalt/nickel redissolution vessel gating and plant safety checks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(kw_only=True)
class VesselVerdict:
    """Arbitration verdict for a single zinc purification vessel."""

    vessel_key: str
    classification: str
    factor: float
    flagged: bool
    high_cobalt_preserved: bool
    mean_removal_pct: float
    mean_redissolve_co: float
    mean_orp_mv: float
    max_feed_co_ni: float
    diagnosis: str


@dataclass(kw_only=True)
class ResidueGateDecision:
    """Plant-wide vessel weighting and redissolution quarantine report."""

    policy_tag: str
    verdicts: tuple[VesselVerdict, ...]
    flagged_vessels: tuple[str, ...]
    high_cobalt_vessels: tuple[str, ...]
    normal_vessels: tuple[str, ...]

    def factor_map(self) -> dict[str, float]:
        return {v.vessel_key: v.factor for v in self.verdicts}

    def flagged_tuples(self) -> list[tuple[str, float, str]]:
        return [
            (v.vessel_key, v.factor, v.diagnosis)
            for v in self.verdicts
            if v.flagged
        ]


@dataclass(kw_only=True)
class CellSafetyReport:
    """Post-step parameter stability and redissolution ratio safety check."""

    policy_tag: str
    compliant: bool
    slope_norm: float
    flagged_ratio: float
    weighted_mse: float
    breaches: tuple[str, ...]
