"""End-to-end orchestrator for zinc purification fixed-point gradient alignment."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from zinc_leach.cell_aggregate.service import FixedPointCellAggregator
from zinc_leach.cement_accum.contracts import CementModelSnapshot
from zinc_leach.cement_accum.service import CementGradientEngine
from zinc_leach.electrowin_store.contracts import PurifyPolicy
from zinc_leach.electrowin_store.service import ElectrowinRegistry
from zinc_leach.impurity_scale.contracts import ASSAY_METRICS
from zinc_leach.impurity_scale.service import ImpurityScaler
from zinc_leach.leach_intake.contracts import LeachAssay
from zinc_leach.leach_intake.service import LeachIntakeRouter
from zinc_leach.purity_reconcile.service import PurityReconciler
from zinc_leach.residue_gate.service import ResidueSafetyGate
from zinc_leach.retraction import (
    InFlightBatchTracker,
    RollbackDrainTimeoutError,
    RollbackScheduler,
    RollbackTimingDecision,
)


@dataclass(frozen=True, kw_only=True)
class _ShiftPlan:
    """Side-effect-free recomputation result plus the registry commit fields."""

    result: dict[str, Any]
    commit_kwargs: dict[str, Any]
    base_policy_version: int


class ZincPurifyOrchestrator:
    """Connects ElectrowinRegistry WAL store with fixed-point aggregation and gradient steps."""

    def __init__(
        self,
        db_location: str | Path = ":memory:",
        *,
        drain_timeout_s: float = 10.0,
    ) -> None:
        self._registry = ElectrowinRegistry(db_location)
        self._in_flight = InFlightBatchTracker()
        self._scheduler = RollbackScheduler(self._in_flight, drain_timeout_s=drain_timeout_s)
        self._drain_timeout_s = float(drain_timeout_s)

    @property
    def registry(self) -> ElectrowinRegistry:
        return self._registry

    @property
    def in_flight(self) -> InFlightBatchTracker:
        """Per-policy in-flight batch tracker used by the rollback timing decision."""
        return self._in_flight

    @property
    def rollback_scheduler(self) -> RollbackScheduler:
        return self._scheduler

    def close(self) -> None:
        self._registry.close()

    def save_policy(self, policy: PurifyPolicy) -> PurifyPolicy:
        return self._registry.upsert_policy(policy)

    def load_policy_json(self, path: str | Path) -> PurifyPolicy:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return self.save_policy(PurifyPolicy.deserialize(raw))

    def active_snapshot(self, policy_tag: str) -> CementModelSnapshot:
        wm = self._registry.current_watermark(policy_tag)
        if wm is None:
            return CementModelSnapshot(
                policy_tag=policy_tag,
                slopes=tuple(0.0 for _ in ASSAY_METRICS),
                offset_bias=0.0,
                epoch_step=0,
            )
        return CementModelSnapshot(
            policy_tag=wm.policy_tag,
            slopes=wm.slopes,
            offset_bias=wm.offset_bias,
            epoch_step=wm.epoch_step,
        )

    def snapshot_at_watermark(
        self, policy_tag: str, watermark_id: int | None
    ) -> CementModelSnapshot:
        """Model snapshot bound to a specific checkpoint (zero snapshot for id 0/None)."""
        if not watermark_id:
            # rewind_to_watermark=0 means "before the rule's first checkpoint".
            return CementModelSnapshot(
                policy_tag=policy_tag,
                slopes=tuple(0.0 for _ in ASSAY_METRICS),
                offset_bias=0.0,
                epoch_step=0,
            )
        wm = self._registry.watermark_by_id(int(watermark_id))
        if wm is None:
            raise ValueError(f"Watermark {watermark_id} not found for policy {policy_tag!r}")
        if wm.policy_tag != policy_tag:
            raise ValueError(
                f"Watermark {watermark_id} belongs to policy {wm.policy_tag!r}, "
                f"not {policy_tag!r}; single-set rollback must stay scoped."
            )
        return CementModelSnapshot(
            policy_tag=wm.policy_tag,
            slopes=wm.slopes,
            offset_bias=wm.offset_bias,
            epoch_step=wm.epoch_step,
        )

    def rollback_decision(self, policy_tag: str) -> RollbackTimingDecision:
        """Return the system's immediate-vs-deferred rollback decision with rationale."""
        return self._scheduler.decide(policy_tag)

    def _build_shift_plan(
        self,
        *,
        policy_tag: str,
        assays: Sequence[LeachAssay],
        shift_batch_id: str,
        batch_limit: int = 4,
        withdrawn_vessels: set[str] | None = None,
        withdrawn_assays: set[str] | None = None,
        prior_snapshot: CementModelSnapshot | None = None,
        replay_key: str | None = None,
    ) -> _ShiftPlan:
        """Run the full pure computation chain without writing any registry state."""
        policy = self._registry.load_policy(policy_tag)
        intake = LeachIntakeRouter(policy).route_assays(
            assays,
            batch_limit=batch_limit,
            withdrawn_vessels=withdrawn_vessels,
            withdrawn_assays=withdrawn_assays,
        )
        scaled = ImpurityScaler(policy).scale_all(intake.batches)
        reduced = FixedPointCellAggregator(policy_tag).aggregate_batches(scaled)
        gate_decision = ResidueSafetyGate(policy).evaluate_vessels(reduced)

        prior = prior_snapshot if prior_snapshot is not None else self.active_snapshot(policy_tag)
        grad_engine = CementGradientEngine(policy, snapshot=prior)
        grad_engine.fold_all(scaled, vessel_factors=gate_decision.factor_map())
        step_out = grad_engine.commit_step(reduced)

        safety = ResidueSafetyGate(policy).verify_plant_safety(gate_decision, step_out)
        delta_rep = PurityReconciler(policy).reconcile_purity_delta(scaled, gate_decision, step_out)

        base_policy_version, _ = self._registry.policy_state_head(policy_tag)

        result: dict[str, Any] = {
            "shift_batch_id": shift_batch_id,
            "policy_tag": policy_tag,
            "replayed_from_ledger": False,
            "live_assays": reduced.live_assays,
            "offline_assays": intake.offline_total,
            "future_blocked": intake.future_blocked,
            "vessel_count": reduced.vessel_count,
            "mean_removal_pct": reduced.mean_removal_pct,
            "variance_removal_pct": reduced.variance_removal_pct,
            "slopes": list(step_out.after_snapshot.slopes),
            "offset_bias": step_out.after_snapshot.offset_bias,
            "epoch_step": step_out.after_snapshot.epoch_step,
            "effective_eta": step_out.effective_eta,
            "weighted_mse": step_out.weighted_mse,
            "flagged_vessels": list(gate_decision.flagged_vessels),
            "high_cobalt_vessels": list(gate_decision.high_cobalt_vessels),
            "plant_compliant": safety.compliant,
            "safety_breaches": list(safety.breaches),
            "pre_mae": delta_rep.pre_mae,
            "post_mae": delta_rep.post_mae,
            "error_reduced": delta_rep.error_reduced,
            "shift_fingerprint": intake.shift_fingerprint,
        }
        commit_kwargs: dict[str, Any] = {
            "slopes": step_out.after_snapshot.slopes,
            "offset_bias": step_out.after_snapshot.offset_bias,
            "epoch_step": step_out.after_snapshot.epoch_step,
            "assay_count": reduced.live_assays,
            "mean_removal_pct": reduced.mean_removal_pct,
            "shift_fingerprint": intake.shift_fingerprint,
            "replay_key": replay_key,
            "shift_batch_id": shift_batch_id,
            "output_snapshot": result,
            "flagged_vessels": gate_decision.flagged_tuples(),
        }
        return _ShiftPlan(result=result, commit_kwargs=commit_kwargs, base_policy_version=base_policy_version)

    def execute_shift_batch(
        self,
        *,
        policy_tag: str,
        assays: Sequence[LeachAssay],
        shift_batch_id: str,
        batch_limit: int = 4,
        replay_key: str | None = None,
        expected_version: int | None = None,
        withdrawn_vessels: set[str] | None = None,
        withdrawn_assays: set[str] | None = None,
    ) -> dict[str, Any]:
        if replay_key:
            found = self._registry.find_replay(replay_key)
            if found is not None:
                dup = dict(found.cached_output)
                dup["replayed_from_ledger"] = True
                return dup

        # The slot makes the batch visible to the rollback timing scheduler for
        # the whole compute-and-commit critical section.
        with self._in_flight.slot(policy_tag):
            plan = self._build_shift_plan(
                policy_tag=policy_tag,
                assays=assays,
                shift_batch_id=shift_batch_id,
                batch_limit=batch_limit,
                withdrawn_vessels=withdrawn_vessels,
                withdrawn_assays=withdrawn_assays,
                replay_key=replay_key,
            )
            target_ver = (
                expected_version if expected_version is not None else plan.base_policy_version
            )
            wm = self._registry.advance_watermark(
                policy_tag=policy_tag,
                expected_version=target_ver,
                **plan.commit_kwargs,
            )

        result = plan.result
        result["watermark_id"] = wm.watermark_id
        result["version_no"] = wm.version_no
        return result

    def retract_shard_and_replay(
        self,
        *,
        policy_tag: str,
        rewind_to_watermark: int,
        assays: Sequence[LeachAssay],
        withdrawn_vessels: set[str] | None = None,
        withdrawn_assays: set[str] | None = None,
        shift_batch_id: str = "retracted-shift",
        batch_limit: int = 4,
        drain_timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Retract a late redissolution shard for ONE rule set and recompute.

        Timing is decided by :class:`RollbackScheduler`: immediate when the rule
        has no in-flight batch, otherwise deferred until those batches drain.
        The clean replacement is fully computed before any account is mutated and
        the scoped rollback + recompute commit are applied atomically by the
        registry. A recompute or commit failure leaves the original watermark,
        replay ledger and markers untouched.
        """
        timeout_s = self._drain_timeout_s if drain_timeout_s is None else float(drain_timeout_s)
        decision = self._scheduler.decide(policy_tag)
        if decision.action == "deferred":
            started = time.perf_counter()
            drained = self._in_flight.wait_drained(policy_tag, timeout_s)
            waited_ms = (time.perf_counter() - started) * 1000.0
            if not drained:
                raise RollbackDrainTimeoutError(
                    f"Policy {policy_tag!r} still has in-flight batches after {timeout_s:.1f}s; "
                    "deferred rollback aborted before mutation so the original reconciliation ledger "
                    "is preserved. Retry once the in-flight batches have drained."
                )
            decision = decision.with_drain_result(waited_ms=waited_ms, drained=True)
        decision_payload = decision.to_payload()

        target_id = int(rewind_to_watermark)
        prior_snapshot = self.snapshot_at_watermark(policy_tag, target_id)

        try:
            plan = self._build_shift_plan(
                policy_tag=policy_tag,
                assays=assays,
                shift_batch_id=shift_batch_id,
                batch_limit=batch_limit,
                withdrawn_vessels=withdrawn_vessels,
                withdrawn_assays=withdrawn_assays,
                prior_snapshot=prior_snapshot,
            )
            wm = self._registry.replace_policy_lineage(
                policy_tag=policy_tag,
                target_watermark_id=target_id,
                expected_version=None,
                note="late_redissolution_shard_retraction",
                decision=decision_payload,
                **plan.commit_kwargs,
            )
        except Exception as exc:
            # No partial rollback is possible: planning is side-effect free and
            # the lineage replacement is one transaction. Audit the interruption
            # and let the caller handle the failure; the original accounts stand.
            self._registry.record_rollback_failure(
                policy_tag=policy_tag,
                target_watermark_id=target_id,
                error=exc,
                decision=decision_payload,
            )
            raise

        rerun = plan.result
        rerun["watermark_id"] = wm.watermark_id
        rerun["version_no"] = wm.version_no
        rerun["rewound_to_watermark"] = target_id
        rerun["withdrawn_vessels"] = sorted(withdrawn_vessels or ())
        rerun["rollback_decision"] = decision_payload
        return rerun

    def check_equivalence(
        self,
        *,
        policy_tag: str,
        assays: Sequence[LeachAssay],
        micro_limit: int = 3,
    ) -> dict[str, Any]:
        policy = self._registry.load_policy(policy_tag)
        report = PurityReconciler(policy).check_five_modes(
            assays,
            initial_snapshot=self.active_snapshot(policy_tag),
            micro_limit=micro_limit,
        )
        return report.to_payload()

    def registry_overview(self) -> dict[str, Any]:
        ver_no, latest_wm, cur_pol = self._registry.state_head()
        wms = self._registry.all_watermarks()
        flagged = self._registry.flagged_cell_history()
        return {
            "journal_mode": self._registry.storage_journal_mode(),
            "version_no": ver_no,
            "latest_watermark_id": latest_wm,
            "current_policy_tag": cur_pol,
            "policies": self._registry.policy_tags(),
            "policy_heads": {
                tag: {"version_no": head_v, "latest_watermark_id": head_wm}
                for tag, (head_v, head_wm) in (
                    (tag, self._registry.policy_state_head(tag)) for tag in self._registry.policy_tags()
                )
            },
            "watermarks": [
                {
                    "watermark_id": w.watermark_id,
                    "policy_tag": w.policy_tag,
                    "version_no": w.version_no,
                    "epoch_step": w.epoch_step,
                    "assay_count": w.assay_count,
                    "mean_removal_pct": w.mean_removal_pct,
                    "slopes": list(w.slopes),
                    "offset_bias": w.offset_bias,
                }
                for w in wms
            ],
            "flagged_cells": [
                {
                    "vessel_key": f.vessel_key,
                    "policy_tag": f.policy_tag,
                    "watermark_id": f.watermark_id,
                    "applied_factor": f.applied_factor,
                    "diagnosis": f.diagnosis,
                }
                for f in flagged
            ],
        }
