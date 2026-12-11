"""CLI runner for zinc_leach demo, benchmark, fault-replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from zinc_leach.cell_aggregate.service import FixedPointCellAggregator
from zinc_leach.electrowin_store.contracts import PurifyPolicy
from zinc_leach.http_api import start_zinc_http_server
from zinc_leach.leach_intake.contracts import LeachAssay
from zinc_leach.pipeline import ZincPurifyOrchestrator
from zinc_leach.purity_reconcile.service import PurityReconciler


def _base_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_bundle() -> tuple[PurifyPolicy, list[LeachAssay], str]:
    data_root = _base_dir() / "data"
    pol_dict = json.loads((data_root / "zinc_policy.json").read_text(encoding="utf-8"))
    shift_dict = json.loads((data_root / "zinc_batches.json").read_text(encoding="utf-8"))
    policy = PurifyPolicy.deserialize(pol_dict)
    assays = [LeachAssay.from_dict(item) for item in shift_dict["assays"]]
    return policy, assays, str(shift_dict["shift_batch_id"])


def cmd_demo(db_path: str = ":memory:") -> dict[str, Any]:
    policy, assays, shift_id = _load_bundle()
    orch = ZincPurifyOrchestrator(db_path)
    try:
        orch.save_policy(policy)
        run_out = orch.execute_shift_batch(
            policy_tag=policy.policy_tag,
            assays=assays,
            shift_batch_id=shift_id,
            batch_limit=3,
            replay_key=f"demo-{shift_id}",
        )
        eq_out = orch.check_equivalence(policy_tag=policy.policy_tag, assays=assays, micro_limit=3)
        return {"shift_execution": run_out, "five_mode_equivalence": eq_out}
    finally:
        orch.close()


def cmd_bench(items: int, batches: int) -> dict[str, Any]:
    policy, _, _ = _load_bundle()
    res = PurityReconciler(policy).measure_linear_benchmark(items=items, batches=batches)
    return {"linear_benchmark": res.to_payload()}


def cmd_fault_replay() -> dict[str, Any]:
    policy, assays, shift_id = _load_bundle()
    eq = PurityReconciler(policy).check_five_modes(assays, micro_limit=3)

    clean_vals = [91.25, 93.75, 95.5, 92.5, 94.0]
    huge_vals = [1e9 + x for x in clean_vals]
    _, base_var = FixedPointCellAggregator.scalar_fixed_stats(clean_vals)
    huge_mean, huge_var = FixedPointCellAggregator.scalar_fixed_stats(huge_vals)
    var_diff = abs(huge_var - base_var)

    orch = ZincPurifyOrchestrator(":memory:")
    ref_orch = ZincPurifyOrchestrator(":memory:")
    try:
        orch.save_policy(policy)
        ref_orch.save_policy(policy)

        first = orch.execute_shift_batch(
            policy_tag=policy.policy_tag,
            assays=assays,
            shift_batch_id=shift_id,
            batch_limit=3,
            replay_key="fault-initial",
        )
        rewound = orch.retract_shard_and_replay(
            policy_tag=policy.policy_tag,
            rewind_to_watermark=0,
            assays=assays,
            withdrawn_vessels={"S2:CELL-2B"},
            shift_batch_id=f"{shift_id}-clean",
            batch_limit=3,
        )
        clean_assays = [a for a in assays if a.vessel_key() != "S2:CELL-2B"]
        ref_out = ref_orch.execute_shift_batch(
            policy_tag=policy.policy_tag,
            assays=clean_assays,
            shift_batch_id=f"{shift_id}-ref",
            batch_limit=3,
        )

        max_drift = abs(rewound["offset_bias"] - ref_out["offset_bias"])
        for a, b in zip(rewound["slopes"], ref_out["slopes"]):
            max_drift = max(max_drift, abs(a - b))

        return {
            "five_mode_equivalence": eq.to_payload(),
            "fixed_point_offset_check": {
                "shifted_mean": huge_mean,
                "base_variance": base_var,
                "shifted_variance": huge_var,
                "variance_abs_diff": var_diff,
                "exact_stable": var_diff <= 1e-12,
            },
            "retraction_rollback": {
                "initial_watermark_id": first["watermark_id"],
                "replayed_watermark_id": rewound["watermark_id"],
                "withdrawn_vessels": rewound["withdrawn_vessels"],
                "max_dirty_drift": max_drift,
                "clean_equivalent": max_drift <= 1e-12,
            },
        }
    finally:
        orch.close()
        ref_orch.close()


def _create_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="zinc_leach.cli", description="Zinc purification fixed-point alignment CLI")
    sub = p.add_subparsers(dest="action", required=True)

    p_demo = sub.add_parser("demo", help="Run built-in purification shift demo")
    p_demo.add_argument("--db", default=":memory:")

    p_bench = sub.add_parser("bench", help="Run O(N) fixed-point pipeline benchmark")
    p_bench.add_argument("--items", type=int, default=320)
    p_bench.add_argument("--batches", type=int, default=8)

    sub.add_parser("fault-replay", help="Run five-mode equivalence, offset stability, and retraction replay")

    p_srv = sub.add_parser("serve", help="Launch stdlib HTTP API server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--db", default=os.environ.get("ZINC_LEACH_DB", ":memory:"))
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ns = _create_parser().parse_args(argv)
    if ns.action == "demo":
        print(json.dumps(cmd_demo(ns.db), ensure_ascii=False, indent=2))
        return 0
    if ns.action == "bench":
        print(json.dumps(cmd_bench(ns.items, ns.batches), ensure_ascii=False, indent=2))
        return 0
    if ns.action == "fault-replay":
        print(json.dumps(cmd_fault_replay(), ensure_ascii=False, indent=2))
        return 0
    if ns.action == "serve":
        policy, _, _ = _load_bundle()
        orch = ZincPurifyOrchestrator(ns.db)
        orch.save_policy(policy)
        srv = start_zinc_http_server(orch, host=ns.host, port=ns.port)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
            orch.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
