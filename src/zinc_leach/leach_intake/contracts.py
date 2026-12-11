"""Contracts for multi-stage zinc purification cell assay ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(kw_only=True)
class LeachAssay:
    """Raw laboratory/sensor assay from a zinc purification cementation vessel."""

    assay_id: str
    stage_no: int
    vessel_tag: str
    captured_ts: int
    zinc_dust_g_l: float
    cell_temp_c: float
    ph_acidity: float
    feed_co_ni_mg_l: float
    redissolve_co_mg_l: float
    orp_mv: float
    removal_pct: float
    cell_offline: bool = False

    def vessel_key(self) -> str:
        return f"S{self.stage_no}:{self.vessel_tag}"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LeachAssay:
        return cls(
            assay_id=str(raw["assay_id"]),
            stage_no=int(raw["stage_no"]),
            vessel_tag=str(raw["vessel_tag"]),
            captured_ts=int(raw["captured_ts"]),
            zinc_dust_g_l=float(raw["zinc_dust_g_l"]),
            cell_temp_c=float(raw["cell_temp_c"]),
            ph_acidity=float(raw["ph_acidity"]),
            feed_co_ni_mg_l=float(raw["feed_co_ni_mg_l"]),
            redissolve_co_mg_l=float(raw["redissolve_co_mg_l"]),
            orp_mv=float(raw["orp_mv"]),
            removal_pct=float(raw["removal_pct"]),
            cell_offline=bool(raw.get("cell_offline", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "assay_id": self.assay_id,
            "stage_no": self.stage_no,
            "vessel_tag": self.vessel_tag,
            "captured_ts": self.captured_ts,
            "zinc_dust_g_l": self.zinc_dust_g_l,
            "cell_temp_c": self.cell_temp_c,
            "ph_acidity": self.ph_acidity,
            "feed_co_ni_mg_l": self.feed_co_ni_mg_l,
            "redissolve_co_mg_l": self.redissolve_co_mg_l,
            "orp_mv": self.orp_mv,
            "removal_pct": self.removal_pct,
            "cell_offline": self.cell_offline,
        }


@dataclass(kw_only=True)
class GatedAssay:
    """Assay annotated with live/offline mask flag and active policy version."""

    assay: LeachAssay
    policy_tag: str
    live_flag: int
    gate_reason: str


@dataclass(kw_only=True)
class WindowExclusion:
    """Assay rejected due to out-of-window timestamp or non-finite removal target."""

    assay_id: str
    vessel_key: str
    captured_ts: int
    code: str


@dataclass(kw_only=True)
class AssayBatchSlice:
    """Micro-batch slice of gated purification assays."""

    ordinal: int
    policy_tag: str
    records: tuple[GatedAssay, ...]
    live_count: int
    offline_count: int


@dataclass(kw_only=True)
class LeachIntakeReport:
    """Complete intake result with micro-batch slices and canonical shift fingerprint."""

    policy_tag: str
    batches: tuple[AssayBatchSlice, ...]
    exclusions: tuple[WindowExclusion, ...]
    received_total: int
    live_total: int
    offline_total: int
    future_blocked: int
    expired_blocked: int
    shift_fingerprint: str
