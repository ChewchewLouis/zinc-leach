"""Multi-stage purification assay intake router enforcing offline masks and window bounds."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence

from zinc_leach.electrowin_store.contracts import PurifyPolicy
from zinc_leach.leach_intake.contracts import (
    AssayBatchSlice,
    GatedAssay,
    LeachAssay,
    LeachIntakeReport,
    WindowExclusion,
)

_OFFLINE_VESSEL_MARKERS = frozenset({"", "CELL-OFFLINE", "STANDBY", "PAD"})


class LeachIntakeRouter:
    """Routes incoming zinc purification assays into masked, window-checked micro-batches."""

    def __init__(self, policy: PurifyPolicy) -> None:
        self._policy = policy

    @property
    def policy_tag(self) -> str:
        return self._policy.policy_tag

    def route_assays(
        self,
        assays: Iterable[LeachAssay],
        *,
        batch_limit: int = 4,
        withdrawn_vessels: set[str] | None = None,
        withdrawn_assays: set[str] | None = None,
    ) -> LeachIntakeReport:
        if batch_limit < 1:
            raise ValueError(f"batch_limit must be >= 1, received {batch_limit}")

        skip_vessels = withdrawn_vessels or set()
        skip_ids = withdrawn_assays or set()
        gated: list[GatedAssay] = []
        exclusions: list[WindowExclusion] = []
        received = 0
        live = 0
        offline = 0
        future_cnt = 0
        expired_cnt = 0

        for item in assays:
            received += 1
            vkey = item.vessel_key()

            if item.cell_offline or item.stage_no <= 0 or item.vessel_tag.strip().upper() in _OFFLINE_VESSEL_MARKERS:
                offline += 1
                gated.append(
                    GatedAssay(assay=item, policy_tag=self._policy.policy_tag, live_flag=0, gate_reason="offline_cell")
                )
                continue

            if vkey in skip_vessels or item.vessel_tag in skip_vessels or item.assay_id in skip_ids:
                offline += 1
                gated.append(
                    GatedAssay(assay=item, policy_tag=self._policy.policy_tag, live_flag=0, gate_reason="withdrawn_shard")
                )
                continue

            if not math.isfinite(item.removal_pct):
                exclusions.append(
                    WindowExclusion(assay_id=item.assay_id, vessel_key=vkey, captured_ts=item.captured_ts, code="non_finite_removal")
                )
                continue

            if item.captured_ts > self._policy.window_close_ts:
                future_cnt += 1
                exclusions.append(
                    WindowExclusion(assay_id=item.assay_id, vessel_key=vkey, captured_ts=item.captured_ts, code="future_window_leak")
                )
                continue

            if item.captured_ts < self._policy.window_open_ts:
                expired_cnt += 1
                exclusions.append(
                    WindowExclusion(assay_id=item.assay_id, vessel_key=vkey, captured_ts=item.captured_ts, code="before_window_open")
                )
                continue

            live += 1
            gated.append(GatedAssay(assay=item, policy_tag=self._policy.policy_tag, live_flag=1, gate_reason="live"))

        batches = self._group_batches(gated, batch_limit)
        fp = self._shift_fingerprint(gated)
        return LeachIntakeReport(
            policy_tag=self._policy.policy_tag,
            batches=tuple(batches),
            exclusions=tuple(exclusions),
            received_total=received,
            live_total=live,
            offline_total=offline,
            future_blocked=future_cnt,
            expired_blocked=expired_cnt,
            shift_fingerprint=fp,
        )

    def inject_offline_padding(self, assays: Sequence[LeachAssay], extra_slots: int) -> list[LeachAssay]:
        if extra_slots < 0:
            raise ValueError("extra_slots must be non-negative")
        padded = list(assays)
        for i in range(extra_slots):
            padded.append(
                LeachAssay(
                    assay_id=f"offline-slot-{i:03d}",
                    stage_no=0,
                    vessel_tag="CELL-OFFLINE",
                    captured_ts=self._policy.window_open_ts,
                    zinc_dust_g_l=500.0,
                    cell_temp_c=500.0,
                    ph_acidity=14.0,
                    feed_co_ni_mg_l=999.0,
                    redissolve_co_mg_l=99.0,
                    orp_mv=0.0,
                    removal_pct=999.0,
                    cell_offline=True,
                )
            )
        return padded

    def _group_batches(self, gated: list[GatedAssay], limit: int) -> list[AssayBatchSlice]:
        slices: list[AssayBatchSlice] = []
        for pos in range(0, len(gated), limit):
            chunk = tuple(gated[pos : pos + limit])
            live_n = sum(g.live_flag for g in chunk)
            slices.append(
                AssayBatchSlice(
                    ordinal=len(slices),
                    policy_tag=self._policy.policy_tag,
                    records=chunk,
                    live_count=live_n,
                    offline_count=len(chunk) - live_n,
                )
            )
        return slices

    def _shift_fingerprint(self, gated: list[GatedAssay]) -> str:
        canonical_lines = sorted(
            f"{g.assay.stage_no}|{g.assay.vessel_tag}|{g.assay.assay_id}|{g.assay.captured_ts}|{g.assay.removal_pct:.10g}"
            for g in gated
            if g.live_flag == 1
        )
        digest = hashlib.sha256()
        digest.update(self._policy.policy_tag.encode("utf-8"))
        for row in canonical_lines:
            digest.update(b"\x1f")
            digest.update(row.encode("utf-8"))
        return digest.hexdigest()[:20]
