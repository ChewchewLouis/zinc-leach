"""Integration tests for ZincPurifyOrchestrator, HTTP router, port-0 server, and CLI."""

from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen

from zinc_leach.cli import cmd_bench, cmd_demo, cmd_fault_replay
from zinc_leach.electrowin_store.contracts import ConcurrentVersionError, PurifyPolicy
from zinc_leach.http_api import ZincLeachRouter, start_zinc_http_server
from zinc_leach.leach_intake.contracts import LeachAssay
from zinc_leach.pipeline import ZincPurifyOrchestrator

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"


def _read_fixtures() -> tuple[dict, dict]:
    pol = json.loads((DATA_ROOT / "zinc_policy.json").read_text(encoding="utf-8"))
    shift = json.loads((DATA_ROOT / "zinc_batches.json").read_text(encoding="utf-8"))
    return pol, shift


class TestZincPipelineAndAPI(unittest.TestCase):
    def test_replay_key_is_idempotent_without_advancing_version(self) -> None:
        pol, shift = _read_fixtures()
        orch = ZincPurifyOrchestrator(":memory:")
        try:
            orch.save_policy(PurifyPolicy.deserialize(pol))
            assays = [LeachAssay.from_dict(r) for r in shift["assays"]]
            out1 = orch.execute_shift_batch(
                policy_tag=pol["policy_tag"],
                assays=assays,
                shift_batch_id=shift["shift_batch_id"],
                batch_limit=3,
                replay_key="zn-idem-1306",
            )
            out2 = orch.execute_shift_batch(
                policy_tag=pol["policy_tag"],
                assays=assays,
                shift_batch_id=shift["shift_batch_id"],
                batch_limit=3,
                replay_key="zn-idem-1306",
            )
            self.assertFalse(out1["replayed_from_ledger"])
            self.assertTrue(out2["replayed_from_ledger"])
            self.assertEqual(out1["watermark_id"], out2["watermark_id"])
            self.assertEqual(orch.registry.state_head()[0], 1)
        finally:
            orch.close()

    def test_concurrent_version_error_raised_on_stale_commit(self) -> None:
        pol, shift = _read_fixtures()
        orch = ZincPurifyOrchestrator(":memory:")
        try:
            orch.save_policy(PurifyPolicy.deserialize(pol))
            assays = [LeachAssay.from_dict(r) for r in shift["assays"]]
            orch.execute_shift_batch(
                policy_tag=pol["policy_tag"],
                assays=assays,
                shift_batch_id="s1",
                expected_version=0,
            )
            with self.assertRaises(ConcurrentVersionError):
                orch.execute_shift_batch(
                    policy_tag=pol["policy_tag"],
                    assays=assays,
                    shift_batch_id="s2",
                    expected_version=0,
                )
        finally:
            orch.close()

    def test_retract_shard_and_replay_equals_fresh_clean_shift(self) -> None:
        pol, shift = _read_fixtures()
        assays = [LeachAssay.from_dict(r) for r in shift["assays"]]
        policy_obj = PurifyPolicy.deserialize(pol)
        orch = ZincPurifyOrchestrator(":memory:")
        ref = ZincPurifyOrchestrator(":memory:")
        try:
            orch.save_policy(policy_obj)
            ref.save_policy(policy_obj)

            orch.execute_shift_batch(policy_tag=policy_obj.policy_tag, assays=assays, shift_batch_id="dirty", batch_limit=3)
            rewound = orch.retract_shard_and_replay(
                policy_tag=policy_obj.policy_tag,
                rewind_to_watermark=0,
                assays=assays,
                withdrawn_vessels={"S2:CELL-2B"},
                shift_batch_id="replayed",
                batch_limit=3,
            )
            clean_rows = [a for a in assays if a.vessel_key() != "S2:CELL-2B"]
            expected = ref.execute_shift_batch(
                policy_tag=policy_obj.policy_tag,
                assays=clean_rows,
                shift_batch_id="clean",
                batch_limit=3,
            )
            self.assertEqual(rewound["offset_bias"], expected["offset_bias"])
            self.assertEqual(rewound["slopes"], expected["slopes"])
        finally:
            orch.close()
            ref.close()

    def test_http_router_exercises_all_zinc_endpoints(self) -> None:
        pol, shift = _read_fixtures()
        orch = ZincPurifyOrchestrator(":memory:")
        router = ZincLeachRouter(orch)
        try:
            st, health = router.dispatch("GET", "/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(health["component"], "zinc_leach")

            st, routes = router.dispatch("GET", "/routes")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(len(routes["routes"]), 5)

            st, _ = router.dispatch("POST", "/zinc/v1/policies", json.dumps(pol).encode("utf-8"))
            self.assertEqual(st, 201)

            st, run_res = router.dispatch("POST", "/zinc/v1/leach/execute", json.dumps(shift).encode("utf-8"))
            self.assertEqual(st, 200)
            self.assertEqual(run_res["watermark_id"], 1)

            st, wms = router.dispatch("GET", "/zinc/v1/leach/watermarks")
            self.assertEqual(st, 200)
            self.assertEqual(len(wms["watermarks"]), 1)

            st, eq = router.dispatch("POST", "/zinc/v1/leach/equivalence", json.dumps(shift).encode("utf-8"))
            self.assertEqual(st, 200)
            self.assertTrue(eq["equivalent"])

            st_conflict, _ = router.dispatch(
                "POST",
                "/zinc/v1/leach/execute",
                json.dumps({**shift, "expected_version": 0}).encode("utf-8"),
            )
            self.assertEqual(st_conflict, 409)
        finally:
            orch.close()

    def test_ephemeral_port_zero_server_smoke(self) -> None:
        pol, _ = _read_fixtures()
        orch = ZincPurifyOrchestrator(":memory:")
        orch.save_policy(PurifyPolicy.deserialize(pol))
        srv = start_zinc_http_server(orch, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        bg = threading.Thread(target=srv.serve_forever, daemon=True)
        bg.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["current_policy_tag"], pol["policy_tag"])
        finally:
            srv.shutdown()
            srv.server_close()
            bg.join(timeout=2.0)
            orch.close()

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        demo = cmd_demo(":memory:")
        self.assertTrue(demo["five_mode_equivalence"]["equivalent"])
        self.assertEqual(demo["shift_execution"]["watermark_id"], 1)

        bench = cmd_bench(items=28, batches=4)
        self.assertEqual(bench["linear_benchmark"]["items"], 28)
        self.assertGreater(bench["linear_benchmark"]["assays_per_sec"], 0.0)

        fault = cmd_fault_replay()
        self.assertTrue(fault["five_mode_equivalence"]["equivalent"])
        self.assertTrue(fault["fixed_point_offset_check"]["exact_stable"])
        self.assertTrue(fault["retraction_rollback"]["clean_equivalent"])

    def test_http_retract_shard_endpoint_clears_flagged_vessel(self) -> None:
        pol, shift = _read_fixtures()
        orch = ZincPurifyOrchestrator(":memory:")
        router = ZincLeachRouter(orch)
        try:
            router.dispatch("POST", "/zinc/v1/policies", json.dumps(pol).encode("utf-8"))
            router.dispatch("POST", "/zinc/v1/leach/execute", json.dumps(shift).encode("utf-8"))
            req = {**shift, "rewind_to_watermark": 0, "withdrawn_vessels": ["S2:CELL-2B"]}
            st, body = router.dispatch("POST", "/zinc/v1/leach/retract-shard", json.dumps(req).encode("utf-8"))
            self.assertEqual(st, 200)
            self.assertEqual(body["withdrawn_vessels"], ["S2:CELL-2B"])
            self.assertEqual(body["flagged_vessels"], [])
        finally:
            orch.close()


if __name__ == "__main__":
    unittest.main()
