"""End-to-end orchestrator for zinc purification fixed-point gradient alignment."""

from __future__ import annotations

import json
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


class ZincPurifyOrchestrator:
    """Connects ElectrowinRegistry WAL store with fixed-point aggregation and gradient steps."""

    def __init__(self, db_location: str | Path = ":memory:") -> None:
        self._registry = ElectrowinRegistry(db_location)

    @property
    def registry(self) -> ElectrowinRegistry:
        return self._registry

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

        prior_snap = self.active_snapshot(policy_tag)
        grad_engine = CementGradientEngine(policy, snapshot=prior_snap)
        grad_engine.fold_all(scaled, vessel_factors=gate_decision.factor_map())
        step_out = grad_engine.commit_step(reduced)

        safety = ResidueSafetyGate(policy).verify_plant_safety(gate_decision, step_out)
        delta_rep = PurityReconciler(policy).reconcile_purity_delta(scaled, gate_decision, step_out)

        cur_ver, _, _ = self._registry.state_head()
        target_ver = cur_ver if expected_version is None else expected_version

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

        wm = self._registry.advance_watermark(
            policy_tag=policy_tag,
            expected_version=target_ver,
            slopes=step_out.after_snapshot.slopes,
            offset_bias=step_out.after_snapshot.offset_bias,
            epoch_step=step_out.after_snapshot.epoch_step,
            assay_count=reduced.live_assays,
            mean_removal_pct=reduced.mean_removal_pct,
            shift_fingerprint=intake.shift_fingerprint,
            replay_key=replay_key,
            shift_batch_id=shift_batch_id,
            output_snapshot=result,
            flagged_vessels=gate_decision.flagged_tuples(),
        )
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
    ) -> dict[str, Any]:
        cur_ver, _, _ = self._registry.state_head()
        self._registry.rewind_watermark(
            rewind_to_watermark,
            expected_version=cur_ver,
            note="late_redissolution_shard_retraction",
        )
        rerun = self.execute_shift_batch(
            policy_tag=policy_tag,
            assays=assays,
            shift_batch_id=shift_batch_id,
            batch_limit=batch_limit,
            withdrawn_vessels=withdrawn_vessels,
            withdrawn_assays=withdrawn_assays,
        )
        rerun["rewound_to_watermark"] = rewind_to_watermark
        rerun["withdrawn_vessels"] = sorted(withdrawn_vessels or ())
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
