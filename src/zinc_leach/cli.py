"""CLI runner for zinc_leach demo, benchmark, fault-replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace as replace_dataclass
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


def _max_parameter_drift(left: dict[str, Any], right: dict[str, Any]) -> float:
    drift = abs(left["offset_bias"] - right["offset_bias"])
    for a, b in zip(left["slopes"], right["slopes"]):
        drift = max(drift, abs(a - b))
    return drift


def _clean_assays(assays: Sequence[LeachAssay], withdrawn_vessel: str) -> list[LeachAssay]:
    return [a for a in assays if a.vessel_key() != withdrawn_vessel]


def _parallel_rule_isolation_check(
    base_policy: PurifyPolicy, assays: Sequence[LeachAssay], shift_id: str
) -> dict[str, Any]:
    """Two rule sets commit interleaved lineages; rolling one back keeps the other intact."""
    tag_a = "zn-parallel-rule-A"
    tag_b = "zn-parallel-rule-B"
    pol_a = replace_dataclass(base_policy, policy_tag=tag_a)
    pol_b = replace_dataclass(base_policy, policy_tag=tag_b)
    orch = ZincPurifyOrchestrator(":memory:")
    ref = ZincPurifyOrchestrator(":memory:")
    try:
        orch.save_policy(pol_a)
        orch.save_policy(pol_b)
        out_a1 = orch.execute_shift_batch(
            policy_tag=tag_a, assays=assays, shift_batch_id=f"{shift_id}-A1",
            batch_limit=3, replay_key="par-A1",
        )
        out_b1 = orch.execute_shift_batch(
            policy_tag=tag_b, assays=assays, shift_batch_id=f"{shift_id}-B1",
            batch_limit=3, replay_key="par-B1",
        )
        out_a2 = orch.execute_shift_batch(
            policy_tag=tag_a, assays=assays, shift_batch_id=f"{shift_id}-A2", batch_limit=3,
            replay_key="par-A2",
        )
        out_b2 = orch.execute_shift_batch(
            policy_tag=tag_b, assays=assays, shift_batch_id=f"{shift_id}-B2", batch_limit=3,
            replay_key="par-B2",
        )

        b_head_before = orch.registry.current_watermark(tag_b)
        b_flags_before = {
            (f.vessel_key, f.watermark_id)
            for f in orch.registry.flagged_cell_history()
            if f.policy_tag == tag_b
        }
        assert b_head_before is not None

        # Existing rollback entry, now scoped to a single rule set.
        a_version = orch.registry.policy_state_head(tag_a)[0]
        orch.registry.rewind_watermark(
            out_a1["watermark_id"],
            expected_version=a_version,
            note="parallel_single_rule_retract",
            policy_tag=tag_a,
        )

        b_head_after_scoped = orch.registry.current_watermark(tag_b)
        b_replay_b2 = orch.registry.find_replay("par-B2")
        b_flags_after_scoped = {
            (f.vessel_key, f.watermark_id)
            for f in orch.registry.flagged_cell_history()
            if f.policy_tag == tag_b
        }
        scoped_preserved = (
            b_head_after_scoped is not None
            and b_head_after_scoped.watermark_id == b_head_before.watermark_id
            and b_replay_b2 is not None
            and b_replay_b2.watermark_id == out_b2["watermark_id"]
            and orch.registry.find_replay("par-B1") is not None
            and b_flags_after_scoped == b_flags_before
        )

        # Orchestrator entry: safe compute-first retract of A to zero checkpoints.
        ret = orch.retract_shard_and_replay(
            policy_tag=tag_a,
            rewind_to_watermark=0,
            assays=assays,
            withdrawn_vessels={"S2:CELL-2B"},
            shift_batch_id=f"{shift_id}-A-clean",
            batch_limit=3,
        )
        ref.save_policy(pol_a)
        ref_out = ref.execute_shift_batch(
            policy_tag=tag_a,
            assays=_clean_assays(assays, "S2:CELL-2B"),
            shift_batch_id=f"{shift_id}-A-ref",
            batch_limit=3,
        )
        drift = _max_parameter_drift(ret, ref_out)

        b_head_final = orch.registry.current_watermark(tag_b)
        b_flags_final = sorted({
            f.vessel_key for f in orch.registry.flagged_cell_history() if f.policy_tag == tag_b
        })
        other_intact_after_full_retract = (
            b_head_final is not None
            and b_head_final.watermark_id == out_b2["watermark_id"]
            and orch.registry.find_replay("par-B2") is not None
            and b_flags_final == ["S2:CELL-2B"]
        )
        return {
            "rule_a": tag_a,
            "rule_b": tag_b,
            "rolled_back_rule": tag_a,
            "preserved_rule": tag_b,
            "interleaved_watermark_ids": [
                out_a1["watermark_id"], out_b1["watermark_id"],
                out_a2["watermark_id"], out_b2["watermark_id"],
            ],
            "other_rule_head_watermark_id": b_head_final.watermark_id if b_head_final else None,
            "other_rule_epoch_step": b_head_final.epoch_step if b_head_final else None,
            "other_rule_flagged_vessels": b_flags_final,
            "other_rule_replay_keys_preserved": {
                key: (orch.registry.find_replay(key) is not None)
                for key in ("par-B1", "par-B2")
            },
            "scoped_rollback_preserves_other_rules": bool(scoped_preserved),
            "full_retract_still_preserves_other_rules": bool(other_intact_after_full_retract),
            "retract_clean_equivalent": drift <= 1e-12,
            "max_clean_drift": drift,
            "rollback_decision": ret["rollback_decision"],
        }
    finally:
        orch.close()
        ref.close()


def _replay_failure_atomicity_check(
    base_policy: PurifyPolicy, assays: Sequence[LeachAssay], shift_id: str
) -> dict[str, Any]:
    """A failed recompute keeps the original ledger; a later success matches a clean replay."""
    tag = "zn-fault-atomic"
    pol = replace_dataclass(base_policy, policy_tag=tag)
    orch = ZincPurifyOrchestrator(":memory:")
    ref = ZincPurifyOrchestrator(":memory:")
    try:
        orch.save_policy(pol)
        ref.save_policy(pol)
        initial = orch.execute_shift_batch(
            policy_tag=tag,
            assays=assays,
            shift_batch_id=f"{shift_id}-dirty",
            batch_limit=3,
            replay_key="atomic-initial",
        )
        original_wm_id = initial["watermark_id"]
        original_receipt = orch.registry.find_replay("atomic-initial")
        original_flag_count = len(orch.registry.flagged_cell_history())
        assert original_receipt is not None

        # Inject an interruption inside the side-effect-free recompute plan, i.e.
        # after the destructive rollback used to be committed in the old flow.
        original_plan = ZincPurifyOrchestrator._build_shift_plan

        def _interrupted_plan(**_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("injected replay interruption")

        orch._build_shift_plan = _interrupted_plan  # type: ignore[method-assign]
        failure_message: str | None = None
        try:
            orch.retract_shard_and_replay(
                policy_tag=tag,
                rewind_to_watermark=0,
                assays=assays,
                withdrawn_vessels={"S2:CELL-2B"},
                shift_batch_id=f"{shift_id}-failed",
                batch_limit=3,
            )
        except RuntimeError as exc:
            failure_message = str(exc)
        finally:
            del orch._build_shift_plan  # restore the class method

        surviving_wm = orch.registry.current_watermark(tag)
        surviving_receipt = orch.registry.find_replay("atomic-initial")
        surviving_flags = orch.registry.flagged_cell_history()
        original_ledger_preserved = (
            failure_message is not None
            and surviving_wm is not None
            and surviving_wm.watermark_id == original_wm_id
            and surviving_receipt is not None
            and surviving_receipt.watermark_id == original_wm_id
            and len(surviving_flags) == original_flag_count
        )

        ret = orch.retract_shard_and_replay(
            policy_tag=tag,
            rewind_to_watermark=0,
            assays=assays,
            withdrawn_vessels={"S2:CELL-2B"},
            shift_batch_id=f"{shift_id}-recomputed",
            batch_limit=3,
        )
        ref_out = ref.execute_shift_batch(
            policy_tag=tag,
            assays=_clean_assays(assays, "S2:CELL-2B"),
            shift_batch_id=f"{shift_id}-faultfree-ref",
            batch_limit=3,
        )
        drift = _max_parameter_drift(ret, ref_out)
        reconcile_fields = ("mean_removal_pct", "pre_mae", "post_mae", "error_reduced")
        reconcile_match = all(ret[k] == ref_out[k] for k in reconcile_fields)
        return {
            "injected_failure": failure_message,
            "original_watermark_id": original_wm_id,
            "failed_replay_keeps_original_ledger": bool(original_ledger_preserved),
            "surviving_watermark_id_after_failure": surviving_wm.watermark_id if surviving_wm else None,
            "surviving_flag_count_after_failure": len(surviving_flags),
            "recompute_clean_equivalent": drift <= 1e-12,
            "max_clean_drift": drift,
            "removal_rate_reconcile_matches_fault_free": bool(reconcile_match),
            "reconcile": {
                key: {"retract": ret[key], "fault_free": ref_out[key]} for key in reconcile_fields
            },
            "rollback_decision": ret["rollback_decision"],
        }
    finally:
        orch.close()
        ref.close()


def _rollback_schedule_check() -> dict[str, Any]:
    """Show the system's timing decision under idle and in-flight conditions."""
    tag = "zn-rollback-schedule"
    orch = ZincPurifyOrchestrator(":memory:")
    try:
        idle_decision = orch.rollback_decision(tag)
        with orch.in_flight.slot(tag):
            in_flight_decision = orch.rollback_decision(tag)
        drained_decision = orch.rollback_decision(tag)
        return {
            "idle": idle_decision.to_payload(),
            "with_in_flight_batch": in_flight_decision.to_payload(),
            "after_drain": drained_decision.to_payload(),
            "policy": (
                "无在途批次->immediate 立即原子回退；存在同规则在途批次->deferred 等待排空后提交；"
                "超过 drain_timeout 仍未排空->RollbackDrainTimeoutError 中止且不改动原版账。"
            ),
        }
    finally:
        orch.close()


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

        max_drift = _max_parameter_drift(rewound, ref_out)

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
                "rollback_decision": rewound["rollback_decision"],
            },
            "parallel_rule_isolation": _parallel_rule_isolation_check(policy, assays, shift_id),
            "replay_failure_atomicity": _replay_failure_atomicity_check(policy, assays, shift_id),
            "rollback_scheduling": _rollback_schedule_check(),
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
