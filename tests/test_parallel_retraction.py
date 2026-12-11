"""Regression tests for policy-scoped parallel rollback, atomic replay, and timing.

Covers the task contract:
* rolling back one purification rule set preserves every other rule's watermarks,
  redissolution markers and replay ledger;
* published policy tags are immutable;
* a failed recompute keeps the original ledger, and a successful recompute matches
  a fault-free replay including the removal-rate reconciliation;
* the system decides immediate vs deferred rollback and records the reason;
* concurrent batches for distinct rule sets stay isolated and thread-safe;
* the O(N) benchmark budget stays in the same regime as the current version.
"""

from __future__ import annotations

import json
import threading
import time
import unittest
from dataclasses import replace as dc_replace
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from zinc_leach.cli import cmd_fault_replay
from zinc_leach.electrowin_store.contracts import (
    PublishedPolicyImmutableError,
    PurifyPolicy,
)
from zinc_leach.electrowin_store.service import ElectrowinRegistry
from zinc_leach.http_api import ZincLeachRouter
from zinc_leach.leach_intake.contracts import LeachAssay
from zinc_leach.pipeline import ZincPurifyOrchestrator
from zinc_leach.purity_reconcile.service import PurityReconciler
from zinc_leach.retraction import (
    ROLLBACK_DEFERRED,
    ROLLBACK_IMMEDIATE,
    RollbackDrainTimeoutError,
)

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
FIXTURE_TAG = "zn-purify-2026-v1"
REDISSOLVE_VESSEL = "S2:CELL-2B"


def _fixture() -> tuple[dict, dict, PurifyPolicy, list[LeachAssay]]:
    pol_dict = json.loads((DATA_ROOT / "zinc_policy.json").read_text(encoding="utf-8"))
    shift_dict = json.loads((DATA_ROOT / "zinc_batches.json").read_text(encoding="utf-8"))
    policy = PurifyPolicy.deserialize(pol_dict)
    assays = [LeachAssay.from_dict(r) for r in shift_dict["assays"]]
    return pol_dict, shift_dict, policy, assays


def _tagged_policy(base: PurifyPolicy, tag: str) -> PurifyPolicy:
    return dc_replace(base, policy_tag=tag)


def _store_policy(tag: str = "store-rule") -> PurifyPolicy:
    return PurifyPolicy(
        policy_tag=tag,
        window_open_ts=1732000000,
        window_close_ts=1732500000,
        assay_norms={
            "zinc_dust_g_l": {"ref": 4.2, "span": 0.9, "null_marker": -888.0},
            "cell_temp_c": {"ref": 78.0, "span": 5.0, "null_marker": -888.0},
            "ph_acidity": {"ref": 4.6, "span": 0.4, "null_marker": -888.0},
            "feed_co_ni_mg_l": {"ref": 26.0, "span": 8.0, "null_marker": -888.0},
        },
        eta_zero=0.032,
        decay_beta=0.15,
        reg_alpha=0.003,
        redissolve_co_limit=0.65,
        orp_redissolve_ceiling=-420.0,
        high_cobalt_feed_threshold=42.0,
        flagged_cell_weight_min=0.09,
    )


class TestScopedParallelRollback(unittest.TestCase):
    def test_interleaved_policy_commits_have_independent_versions(self) -> None:
        reg = ElectrowinRegistry(":memory:")
        try:
            reg.upsert_policy(_store_policy("rule-A"))
            reg.upsert_policy(_store_policy("rule-B"))
            # Both fresh rules may start at optimistic version 0 in parallel.
            a1 = reg.advance_watermark(
                policy_tag="rule-A", expected_version=0, slopes=(0.1,) * 4, offset_bias=1.0,
                epoch_step=1, assay_count=10, mean_removal_pct=93.0, shift_fingerprint="a1",
            )
            b1 = reg.advance_watermark(
                policy_tag="rule-B", expected_version=0, slopes=(0.2,) * 4, offset_bias=2.0,
                epoch_step=1, assay_count=20, mean_removal_pct=94.0, shift_fingerprint="b1",
            )
            a2 = reg.advance_watermark(
                policy_tag="rule-A", expected_version=1, slopes=(0.3,) * 4, offset_bias=3.0,
                epoch_step=2, assay_count=11, mean_removal_pct=93.5, shift_fingerprint="a2",
            )
            b2 = reg.advance_watermark(
                policy_tag="rule-B", expected_version=1, slopes=(0.4,) * 4, offset_bias=4.0,
                epoch_step=2, assay_count=21, mean_removal_pct=94.5, shift_fingerprint="b2",
            )
            self.assertEqual((a1.watermark_id, b1.watermark_id, a2.watermark_id, b2.watermark_id),
                             (1, 2, 3, 4))
            self.assertEqual(reg.policy_state_head("rule-A"), (2, 3))
            self.assertEqual(reg.policy_state_head("rule-B"), (2, 4))
        finally:
            reg.close()

    def test_scoped_rewind_preserves_other_rules_watermarks_markers_replays(self) -> None:
        reg = ElectrowinRegistry(":memory:")
        try:
            reg.upsert_policy(_store_policy("rule-A"))
            reg.upsert_policy(_store_policy("rule-B"))
            a1 = reg.advance_watermark(
                policy_tag="rule-A", expected_version=0, slopes=(0.1,) * 4, offset_bias=1.0,
                epoch_step=1, assay_count=10, mean_removal_pct=93.0, shift_fingerprint="a1",
                replay_key="rk-A1", shift_batch_id="A-s1",
                flagged_vessels=[("S2:CELL-2B", 0.12, "redissolution")],
            )
            reg.advance_watermark(
                policy_tag="rule-B", expected_version=0, slopes=(0.2,) * 4, offset_bias=2.0,
                epoch_step=1, assay_count=20, mean_removal_pct=94.0, shift_fingerprint="b1",
                replay_key="rk-B1", shift_batch_id="B-s1",
                flagged_vessels=[("S3:CELL-3A", 0.20, "co_redissolve")],
            )
            a2 = reg.advance_watermark(
                policy_tag="rule-A", expected_version=1, slopes=(0.3,) * 4, offset_bias=3.0,
                epoch_step=2, assay_count=11, mean_removal_pct=93.5, shift_fingerprint="a2",
                replay_key="rk-A2", shift_batch_id="A-s2",
                flagged_vessels=[("S2:CELL-2B", 0.15, "redissolution")],
            )
            b2 = reg.advance_watermark(
                policy_tag="rule-B", expected_version=1, slopes=(0.4,) * 4, offset_bias=4.0,
                epoch_step=2, assay_count=21, mean_removal_pct=94.5, shift_fingerprint="b2",
                replay_key="rk-B2", shift_batch_id="B-s2",
                flagged_vessels=[("S3:CELL-3A", 0.25, "co_redissolve")],
            )

            a_version = reg.policy_state_head("rule-A")[0]
            restored = reg.rewind_watermark(
                a1.watermark_id, expected_version=a_version, note="retract-A", policy_tag="rule-A"
            )
            self.assertIsNotNone(restored)
            self.assertEqual(restored.watermark_id, a1.watermark_id)

            # Rule A's future lineage is gone; its target checkpoint survives.
            self.assertEqual(reg.current_watermark("rule-A").watermark_id, a1.watermark_id)
            self.assertIsNone(reg.find_replay("rk-A2"))
            self.assertIsNotNone(reg.find_replay("rk-A1"))
            a_flags = [f for f in reg.flagged_cell_history() if f.policy_tag == "rule-A"]
            self.assertEqual([(f.vessel_key, f.watermark_id) for f in a_flags],
                             [("S2:CELL-2B", a1.watermark_id)])

            # Rule B is completely untouched despite higher interleaved ids.
            b_head = reg.current_watermark("rule-B")
            self.assertEqual(b_head.watermark_id, b2.watermark_id)
            self.assertEqual(b_head.epoch_step, 2)
            self.assertEqual(b_head.slopes, (0.4, 0.4, 0.4, 0.4))
            self.assertIsNotNone(reg.find_replay("rk-B1"))
            b_receipt = reg.find_replay("rk-B2")
            self.assertIsNotNone(b_receipt)
            self.assertEqual(b_receipt.watermark_id, b2.watermark_id)
            b_flags = sorted(
                (f.vessel_key, f.watermark_id, f.applied_factor)
                for f in reg.flagged_cell_history() if f.policy_tag == "rule-B"
            )
            self.assertEqual(
                b_flags,
                [("S3:CELL-3A", 2, 0.20), ("S3:CELL-3A", b2.watermark_id, 0.25)],
            )
            # The scoped rewind bumped only rule A's lock revision.
            self.assertEqual(reg.policy_state_head("rule-A")[0], 3)
            self.assertEqual(reg.policy_state_head("rule-B"), (2, b2.watermark_id))

            # A rewind target owned by another tag is rejected.
            with self.assertRaises(ValueError):
                reg.rewind_watermark(
                    b2.watermark_id, expected_version=3, note="bad-scope", policy_tag="rule-A"
                )
            # Stale per-policy lock still blocks.
            with self.assertRaises(Exception):
                reg.rewind_watermark(
                    a1.watermark_id, expected_version=1, note="stale", policy_tag="rule-A"
                )
        finally:
            reg.close()

    def test_scoped_rewind_to_zero_clears_only_that_rule(self) -> None:
        reg = ElectrowinRegistry(":memory:")
        try:
            reg.upsert_policy(_store_policy("A"))
            reg.upsert_policy(_store_policy("B"))
            reg.advance_watermark(
                policy_tag="A", expected_version=0, slopes=(0.1,) * 4, offset_bias=1.0,
                epoch_step=1, assay_count=3, mean_removal_pct=93.0, shift_fingerprint="a",
                replay_key="ra", flagged_vessels=[("V-A", 0.1, "x")],
            )
            reg.advance_watermark(
                policy_tag="B", expected_version=0, slopes=(0.2,) * 4, offset_bias=2.0,
                epoch_step=1, assay_count=4, mean_removal_pct=94.0, shift_fingerprint="b",
                replay_key="rb", flagged_vessels=[("V-B", 0.2, "y")],
            )
            v_a = reg.policy_state_head("A")[0]
            restored = reg.rewind_watermark(0, expected_version=v_a, note="reset-A", policy_tag="A")
            self.assertIsNone(restored)
            self.assertIsNone(reg.current_watermark("A"))
            self.assertIsNone(reg.find_replay("ra"))
            self.assertEqual([f.policy_tag for f in reg.flagged_cell_history()], ["B"])
            self.assertIsNotNone(reg.current_watermark("B"))
            self.assertIsNotNone(reg.find_replay("rb"))
        finally:
            reg.close()


class TestPublishedPolicyImmutability(unittest.TestCase):
    def test_same_body_republish_is_idempotent_but_changed_body_rejected(self) -> None:
        reg = ElectrowinRegistry(":memory:")
        try:
            policy = _store_policy("immutable-rule")
            reg.upsert_policy(policy)
            reg.upsert_policy(policy)  # identical re-publication must not raise
            revised = dc_replace(policy, eta_zero=0.999)
            with self.assertRaises(PublishedPolicyImmutableError):
                reg.upsert_policy(revised)
            self.assertEqual(reg.load_policy("immutable-rule").eta_zero, policy.eta_zero)
            self.assertEqual(reg.policy_tags(), ["immutable-rule"])
            # A revised rule may be published under a new tag.
            reg.upsert_policy(dc_replace(policy, policy_tag="immutable-rule-v2", eta_zero=0.999))
            self.assertEqual(reg.load_policy("immutable-rule-v2").eta_zero, 0.999)
            self.assertEqual(sorted(reg.policy_tags()), ["immutable-rule", "immutable-rule-v2"])
        finally:
            reg.close()

    def test_http_policy_overwrite_returns_409_and_keeps_original(self) -> None:
        pol_dict, _shift, policy, _assays = _fixture()
        orch = ZincPurifyOrchestrator(":memory:")
        try:
            router = ZincLeachRouter(orch)
            status, body = router.dispatch(
                "POST", "/zinc/v1/policies", json.dumps(pol_dict).encode("utf-8")
            )
            self.assertEqual(status, 201)
            revised = dict(pol_dict)
            revised["eta_zero"] = 0.777
            status, body = router.dispatch(
                "POST", "/zinc/v1/policies", json.dumps(revised).encode("utf-8")
            )
            self.assertEqual(status, 409)
            self.assertEqual(body["kind"], "published_policy_immutable")
            self.assertAlmostEqual(orch.registry.load_policy(FIXTURE_TAG).eta_zero, 0.032)
        finally:
            orch.close()


class TestAtomicReplayAndReconciliation(unittest.TestCase):
    def setUp(self) -> None:
        _pol_dict, _shift, self.policy, self.assays = _fixture()

    def _reference_clean(self, tag: str) -> tuple[ZincPurifyOrchestrator, dict]:
        ref = ZincPurifyOrchestrator(":memory:")
        ref.save_policy(_tagged_policy(self.policy, tag))
        clean = [a for a in self.assays if a.vessel_key() != REDISSOLVE_VESSEL]
        out = ref.execute_shift_batch(
            policy_tag=tag, assays=clean, shift_batch_id="fault-free-ref", batch_limit=3
        )
        return ref, out

    def test_failed_recompute_preserves_original_ledger_then_retry_matches(self) -> None:
        tag = "atomic-rule"
        orch = ZincPurifyOrchestrator(":memory:")
        ref, ref_out = self._reference_clean(tag)
        try:
            orch.save_policy(_tagged_policy(self.policy, tag))
            initial = orch.execute_shift_batch(
                policy_tag=tag, assays=self.assays, shift_batch_id="dirty",
                batch_limit=3, replay_key="atomic-key",
            )
            original_wm = initial["watermark_id"]
            original_flags = list(orch.registry.flagged_cell_history())
            original_receipt = orch.registry.find_replay("atomic-key")
            self.assertIsNotNone(original_receipt)

            original_plan = ZincPurifyOrchestrator._build_shift_plan

            def boom(**_kwargs):
                raise RuntimeError("replay interrupted mid-recompute")

            orch._build_shift_plan = boom  # type: ignore[method-assign]
            with self.assertRaisesRegex(RuntimeError, "replay interrupted"):
                orch.retract_shard_and_replay(
                    policy_tag=tag, rewind_to_watermark=0, assays=self.assays,
                    withdrawn_vessels={REDISSOLVE_VESSEL}, shift_batch_id="failed", batch_limit=3,
                )
            del orch._build_shift_plan

            # Original accounts are exactly the pre-failure accounts.
            self.assertEqual(orch.registry.current_watermark(tag).watermark_id, original_wm)
            receipt = orch.registry.find_replay("atomic-key")
            self.assertIsNotNone(receipt)
            self.assertEqual(receipt.watermark_id, original_wm)
            self.assertEqual(
                [(f.vessel_key, f.watermark_id) for f in orch.registry.flagged_cell_history()],
                [(f.vessel_key, f.watermark_id) for f in original_flags],
            )
            failed_events = [e for e in orch.registry.event_history()
                             if e.action == "retraction_replay_failed"]
            self.assertEqual(len(failed_events), 1)
            self.assertEqual(failed_events[0].info["error_type"], "RuntimeError")

            # Successful recompute is numerically identical to a fault-free replay,
            # including the removal-rate reconciliation figures.
            ret = orch.retract_shard_and_replay(
                policy_tag=tag, rewind_to_watermark=0, assays=self.assays,
                withdrawn_vessels={REDISSOLVE_VESSEL}, shift_batch_id="recomputed", batch_limit=3,
            )
            self.assertEqual(ret["offset_bias"], ref_out["offset_bias"])
            self.assertEqual(ret["slopes"], ref_out["slopes"])
            for key in ("mean_removal_pct", "pre_mae", "post_mae", "error_reduced",
                        "live_assays", "flagged_vessels"):
                self.assertEqual(ret[key], ref_out[key], msg=f"reconcile field {key} mismatch")
            self.assertEqual(ret["flagged_vessels"], [])
            decision = ret["rollback_decision"]
            self.assertEqual(decision["action"], ROLLBACK_IMMEDIATE)
            self.assertTrue(decision["reason"])
            # The rationale is persisted in the audit event.
            rewind_events = [e for e in orch.registry.event_history()
                             if e.action == "watermark_rewound" and e.policy_tag == tag]
            self.assertTrue(rewind_events)
            self.assertTrue(rewind_events[-1].info["rollback_decision"]["reason"])
        finally:
            orch.close()
            ref.close()

    def test_commit_phase_interruption_rolls_back_entire_lineage_replace(self) -> None:
        """A crash inside the atomic replace must undo the scoped rewind too."""
        tag = "atomic-commit-fail"
        orch = ZincPurifyOrchestrator(":memory:")
        ref, ref_out = self._reference_clean(tag)
        try:
            orch.save_policy(_tagged_policy(self.policy, tag))
            initial = orch.execute_shift_batch(
                policy_tag=tag, assays=self.assays, shift_batch_id="dirty",
                batch_limit=3, replay_key="commit-fail-key",
            )
            original_wm_id = initial["watermark_id"]
            original_flags = [
                (f.vessel_key, f.watermark_id, f.policy_tag)
                for f in orch.registry.flagged_cell_history()
            ]

            registry = orch.registry
            original_insert = registry._insert_watermark_locked

            def _interrupted_insert(*_args, **_kwargs):
                raise RuntimeError("storage interrupted during watermark insert")

            registry._insert_watermark_locked = _interrupted_insert  # type: ignore[method-assign]
            with self.assertRaisesRegex(RuntimeError, "storage interrupted"):
                orch.retract_shard_and_replay(
                    policy_tag=tag, rewind_to_watermark=0, assays=self.assays,
                    withdrawn_vessels={REDISSOLVE_VESSEL}, shift_batch_id="commit-failed",
                    batch_limit=3,
                )
            del registry._insert_watermark_locked
            # The scoped rewind statements were rolled back with the failed transaction.
            self.assertEqual(
                orch.registry.current_watermark(tag).watermark_id, original_wm_id
            )
            receipt = orch.registry.find_replay("commit-fail-key")
            self.assertIsNotNone(receipt)
            self.assertEqual(receipt.watermark_id, original_wm_id)
            self.assertEqual(
                [(f.vessel_key, f.watermark_id, f.policy_tag)
                 for f in orch.registry.flagged_cell_history()],
                original_flags,
            )

            # Recompute after the interruption succeeds and matches fault-free replay.
            ret = orch.retract_shard_and_replay(
                policy_tag=tag, rewind_to_watermark=0, assays=self.assays,
                withdrawn_vessels={REDISSOLVE_VESSEL}, shift_batch_id="commit-recovered",
                batch_limit=3,
            )
            self.assertEqual(ret["slopes"], ref_out["slopes"])
            self.assertEqual(ret["offset_bias"], ref_out["offset_bias"])
            self.assertEqual(ret["post_mae"], ref_out["post_mae"])
        finally:
            orch.close()
            ref.close()

    def test_parallel_orchestrator_retract_isolates_and_matches_reference(self) -> None:
        tag_a = "parallel-A"
        tag_b = "parallel-B"
        orch = ZincPurifyOrchestrator(":memory:")
        ref_a = ZincPurifyOrchestrator(":memory:")
        try:
            orch.save_policy(_tagged_policy(self.policy, tag_a))
            orch.save_policy(_tagged_policy(self.policy, tag_b))
            dirty_a = orch.execute_shift_batch(
                policy_tag=tag_a, assays=self.assays, shift_batch_id="A-dirty",
                batch_limit=3, replay_key="A-dirty-key",
            )
            dirty_b = orch.execute_shift_batch(
                policy_tag=tag_b, assays=self.assays, shift_batch_id="B-dirty",
                batch_limit=3, replay_key="B-dirty-key",
            )
            # A second B commit interleaves a newer B checkpoint.
            b_second = orch.execute_shift_batch(
                policy_tag=tag_b, assays=self.assays, shift_batch_id="B-second",
                batch_limit=3, replay_key="B-second-key",
            )

            ref_a.save_policy(_tagged_policy(self.policy, tag_a))
            clean = [a for a in self.assays if a.vessel_key() != REDISSOLVE_VESSEL]
            ref_out = ref_a.execute_shift_batch(
                policy_tag=tag_a, assays=clean, shift_batch_id="A-clean-ref", batch_limit=3
            )

            ret_a = orch.retract_shard_and_replay(
                policy_tag=tag_a, rewind_to_watermark=0, assays=self.assays,
                withdrawn_vessels={REDISSOLVE_VESSEL}, shift_batch_id="A-clean", batch_limit=3,
            )
            self.assertEqual(ret_a["slopes"], ref_out["slopes"])
            self.assertEqual(ret_a["offset_bias"], ref_out["offset_bias"])
            self.assertEqual(ret_a["pre_mae"], ref_out["pre_mae"])
            self.assertEqual(ret_a["post_mae"], ref_out["post_mae"])

            # Rule B's head, receipts and redissolution markers survive A's retract.
            b_head = orch.registry.current_watermark(tag_b)
            self.assertEqual(b_head.watermark_id, b_second["watermark_id"])
            self.assertEqual(b_head.epoch_step, 2)
            self.assertIsNotNone(orch.registry.find_replay("B-dirty-key"))
            self.assertEqual(
                orch.registry.find_replay("B-second-key").watermark_id,
                b_second["watermark_id"],
            )
            b_flags = {(f.vessel_key, f.watermark_id)
                       for f in orch.registry.flagged_cell_history() if f.policy_tag == tag_b}
            self.assertIn((REDISSOLVE_VESSEL, dirty_b["watermark_id"]), b_flags)
            self.assertIn((REDISSOLVE_VESSEL, b_second["watermark_id"]), b_flags)
            a_flags = [f for f in orch.registry.flagged_cell_history() if f.policy_tag == tag_a]
            self.assertEqual(a_flags, [])
            # Overview exposes per-policy heads.
            overview = orch.registry_overview()
            self.assertEqual(set(overview["policy_heads"]), {tag_a, tag_b})
            self.assertEqual(overview["policy_heads"][tag_b]["latest_watermark_id"],
                             b_second["watermark_id"])
        finally:
            orch.close()
            ref_a.close()


class TestRollbackScheduling(unittest.TestCase):
    def setUp(self) -> None:
        _pol_dict, _shift, self.policy, self.assays = _fixture()

    def test_decision_is_immediate_when_idle_and_deferred_with_reason_when_busy(self) -> None:
        orch = ZincPurifyOrchestrator(":memory:")
        try:
            tag = "schedule-rule"
            idle = orch.rollback_decision(tag)
            self.assertEqual(idle.action, ROLLBACK_IMMEDIATE)
            self.assertEqual(idle.in_flight_batches, 0)
            self.assertTrue(idle.reason)
            with orch.in_flight.slot(tag):
                busy = orch.rollback_decision(tag)
                self.assertEqual(busy.action, ROLLBACK_DEFERRED)
                self.assertEqual(busy.in_flight_batches, 1)
                self.assertIn("在途批次", busy.reason)
                payload = busy.to_payload()
                self.assertEqual(payload["action"], "deferred")
                self.assertIn("reason", payload)
            self.assertEqual(orch.rollback_decision(tag).action, ROLLBACK_IMMEDIATE)
        finally:
            orch.close()

    def test_deferred_retract_waits_for_in_flight_batch_then_commits(self) -> None:
        tag = "deferred-rule"
        orch = ZincPurifyOrchestrator(":memory:", drain_timeout_s=5.0)
        try:
            orch.save_policy(_tagged_policy(self.policy, tag))
            orch.execute_shift_batch(
                policy_tag=tag, assays=self.assays, shift_batch_id="dirty", batch_limit=3
            )

            entered = threading.Event()
            release = threading.Event()
            original_plan = ZincPurifyOrchestrator._build_shift_plan

            def gated_plan(**kwargs):
                entered.set()
                self.assertTrue(release.wait(timeout=5.0))
                return original_plan(orch, **kwargs)

            orch._build_shift_plan = gated_plan  # type: ignore[method-assign]
            worker_out: dict = {}

            def run_in_flight() -> None:
                worker_out["result"] = orch.execute_shift_batch(
                    policy_tag=tag, assays=self.assays,
                    shift_batch_id="in-flight-batch", batch_limit=3,
                )

            worker = threading.Thread(target=run_in_flight, daemon=True)
            worker.start()
            self.assertTrue(entered.wait(timeout=5.0))

            decision = orch.rollback_decision(tag)
            self.assertEqual(decision.action, ROLLBACK_DEFERRED)
            self.assertGreaterEqual(decision.in_flight_batches, 1)

            retract_out: dict = {}

            def run_retract() -> None:
                retract_out["result"] = orch.retract_shard_and_replay(
                    policy_tag=tag, rewind_to_watermark=0, assays=self.assays,
                    withdrawn_vessels={REDISSOLVE_VESSEL},
                    shift_batch_id="deferred-retract", batch_limit=3,
                )

            retract_thread = threading.Thread(target=run_retract, daemon=True)
            retract_thread.start()
            # Give the retraction time to observe the busy slot and enter drain wait.
            time.sleep(0.3)
            self.assertTrue(retract_thread.is_alive(), "retraction should defer while batch is in flight")

            release.set()
            worker.join(timeout=5.0)
            retract_thread.join(timeout=5.0)
            self.assertFalse(worker.is_alive())
            self.assertFalse(retract_thread.is_alive())
            self.assertIn("result", retract_out)

            decision_payload = retract_out["result"]["rollback_decision"]
            self.assertEqual(decision_payload["action"], ROLLBACK_DEFERRED)
            self.assertEqual(decision_payload["finalized_action"], "deferred_drained")
            self.assertGreaterEqual(decision_payload["waited_ms"], 0.0)
            self.assertTrue(decision_payload["reason"])

            ref = ZincPurifyOrchestrator(":memory:")
            try:
                ref.save_policy(_tagged_policy(self.policy, tag))
                clean = [a for a in self.assays if a.vessel_key() != REDISSOLVE_VESSEL]
                expected = ref.execute_shift_batch(
                    policy_tag=tag, assays=clean, shift_batch_id="ref", batch_limit=3
                )
                self.assertEqual(retract_out["result"]["slopes"], expected["slopes"])
                self.assertEqual(retract_out["result"]["offset_bias"], expected["offset_bias"])
            finally:
                ref.close()
        finally:
            orch.close()

    def test_drain_timeout_aborts_without_mutating_ledger(self) -> None:
        tag = "timeout-rule"
        orch = ZincPurifyOrchestrator(":memory:", drain_timeout_s=0.05)
        try:
            orch.save_policy(_tagged_policy(self.policy, tag))
            initial = orch.execute_shift_batch(
                policy_tag=tag, assays=self.assays, shift_batch_id="dirty",
                batch_limit=3, replay_key="timeout-key",
            )
            with orch.in_flight.slot(tag):
                with self.assertRaises(RollbackDrainTimeoutError):
                    orch.retract_shard_and_replay(
                        policy_tag=tag, rewind_to_watermark=0, assays=self.assays,
                        withdrawn_vessels={REDISSOLVE_VESSEL}, shift_batch_id="late",
                        batch_limit=3,
                    )
            # Nothing was rolled back: the original checkpoint and receipt remain.
            self.assertEqual(orch.registry.current_watermark(tag).watermark_id,
                             initial["watermark_id"])
            self.assertIsNotNone(orch.registry.find_replay("timeout-key"))
        finally:
            orch.close()

    def test_http_retract_reports_decision_and_supports_drain_timeout(self) -> None:
        pol_dict, shift_dict, _policy, _assays = _fixture()
        orch = ZincPurifyOrchestrator(":memory:")
        try:
            router = ZincLeachRouter(orch)
            status, _body = router.dispatch(
                "POST", "/zinc/v1/policies", json.dumps(pol_dict).encode()
            )
            self.assertEqual(status, 201)
            status, _run = router.dispatch(
                "POST", "/zinc/v1/leach/execute", json.dumps(shift_dict).encode()
            )
            self.assertEqual(status, 200)
            req = {**shift_dict, "rewind_to_watermark": 0,
                   "withdrawn_vessels": [REDISSOLVE_VESSEL]}
            status, body = router.dispatch(
                "POST", "/zinc/v1/leach/retract-shard", json.dumps(req).encode()
            )
            self.assertEqual(status, 200)
            self.assertEqual(body["flagged_vessels"], [])
            self.assertIn("rollback_decision", body)
            self.assertTrue(body["rollback_decision"]["reason"])
        finally:
            orch.close()


class TestParallelBatchesPerformanceAndCLI(unittest.TestCase):
    def test_concurrent_distinct_rule_batches_are_thread_safe_and_isolated(self) -> None:
        _pol_dict, _shift, base_policy, assays = _fixture()
        orch = ZincPurifyOrchestrator(":memory:")
        tags = [f"thread-rule-{i}" for i in range(4)]
        try:
            for tag in tags:
                orch.save_policy(_tagged_policy(base_policy, tag))

            def run_rule(tag: str) -> list[int]:
                ids = []
                for step in range(3):
                    out = orch.execute_shift_batch(
                        policy_tag=tag, assays=assays,
                        shift_batch_id=f"{tag}-shift-{step}", batch_limit=3,
                        replay_key=f"{tag}-rk-{step}",
                    )
                    ids.append(out["watermark_id"])
                return ids

            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(run_rule, tags))
            self.assertEqual(len(results), 4)
            for tag, ids in zip(tags, results):
                head = orch.registry.current_watermark(tag)
                self.assertEqual(head.epoch_step, 3)
                self.assertEqual(head.watermark_id, ids[-1])
                self.assertEqual(orch.registry.policy_state_head(tag), (3, ids[-1]))
                markers = [f for f in orch.registry.flagged_cell_history() if f.policy_tag == tag]
                self.assertEqual(len(markers), 3)
                self.assertTrue(all(f.vessel_key == REDISSOLVE_VESSEL for f in markers))
        finally:
            orch.close()

    def test_benchmark_stays_in_current_linear_budget(self) -> None:
        _pol_dict, _shift, policy, _assays = _fixture()
        res = PurityReconciler(policy).measure_linear_benchmark(items=160, batches=8)
        self.assertEqual(res.items, 160)
        self.assertGreater(res.assays_per_sec, 200.0)
        self.assertLess(res.wall_ms, 15_000.0)
        self.assertLess(res.peak_mem_kb, 2048.0)

    def test_cli_fault_replay_reports_all_parallel_guarantees(self) -> None:
        report = cmd_fault_replay()
        self.assertTrue(report["retraction_rollback"]["clean_equivalent"])
        parallel = report["parallel_rule_isolation"]
        self.assertTrue(parallel["scoped_rollback_preserves_other_rules"])
        self.assertTrue(parallel["full_retract_still_preserves_other_rules"])
        self.assertTrue(parallel["retract_clean_equivalent"])
        atomicity = report["replay_failure_atomicity"]
        self.assertTrue(atomicity["failed_replay_keeps_original_ledger"])
        self.assertTrue(atomicity["recompute_clean_equivalent"])
        self.assertTrue(atomicity["removal_rate_reconcile_matches_fault_free"])
        schedule = report["rollback_scheduling"]
        self.assertEqual(schedule["idle"]["action"], ROLLBACK_IMMEDIATE)
        self.assertEqual(schedule["with_in_flight_batch"]["action"], ROLLBACK_DEFERRED)


if __name__ == "__main__":
    unittest.main()
