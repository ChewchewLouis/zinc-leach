"""Unit tests for purity_reconcile five-mode equivalence, MAE delta, and O(N) benchmark."""

from __future__ import annotations

import unittest

from zinc_leach.cell_aggregate.service import FixedPointCellAggregator
from zinc_leach.cement_accum.service import CementGradientEngine
from zinc_leach.electrowin_store.contracts import PurifyPolicy
from zinc_leach.impurity_scale.service import ImpurityScaler
from zinc_leach.leach_intake.contracts import LeachAssay
from zinc_leach.leach_intake.service import LeachIntakeRouter
from zinc_leach.purity_reconcile.service import PurityReconciler
from zinc_leach.residue_gate.service import ResidueSafetyGate


def _policy() -> PurifyPolicy:
    return PurifyPolicy(
        policy_tag="zn-rec-1",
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


def _assays() -> list[LeachAssay]:
    return [
        LeachAssay(assay_id="p1", stage_no=1, vessel_tag="CELL-1A", captured_ts=1732010000, zinc_dust_g_l=4.4, cell_temp_c=79.2, ph_acidity=4.55, feed_co_ni_mg_l=24.5, redissolve_co_mg_l=0.18, orp_mv=-540.0, removal_pct=94.2),
        LeachAssay(assay_id="p2", stage_no=1, vessel_tag="CELL-1B", captured_ts=1732040000, zinc_dust_g_l=5.3, cell_temp_c=82.4, ph_acidity=4.45, feed_co_ni_mg_l=47.8, redissolve_co_mg_l=0.34, orp_mv=-532.0, removal_pct=96.1),
        LeachAssay(assay_id="p3", stage_no=2, vessel_tag="CELL-2A", captured_ts=1732070000, zinc_dust_g_l=3.8, cell_temp_c=75.5, ph_acidity=4.78, feed_co_ni_mg_l=21.0, redissolve_co_mg_l=0.24, orp_mv=-512.0, removal_pct=91.6),
        LeachAssay(assay_id="p4", stage_no=2, vessel_tag="CELL-2B", captured_ts=1732100000, zinc_dust_g_l=3.1, cell_temp_c=70.2, ph_acidity=5.25, feed_co_ni_mg_l=29.4, redissolve_co_mg_l=1.42, orp_mv=-365.0, removal_pct=76.4),
        LeachAssay(assay_id="p5", stage_no=3, vessel_tag="CELL-3A", captured_ts=1732130000, zinc_dust_g_l=4.1, cell_temp_c=77.8, ph_acidity=4.62, feed_co_ni_mg_l=23.4, redissolve_co_mg_l=0.19, orp_mv=-528.0, removal_pct=93.4),
        LeachAssay(assay_id="p6", stage_no=3, vessel_tag="CELL-3B", captured_ts=1732160000, zinc_dust_g_l=4.3, cell_temp_c=78.5, ph_acidity=4.58, feed_co_ni_mg_l=24.1, redissolve_co_mg_l=0.17, orp_mv=-533.0, removal_pct=94.0),
    ]


class TestPurityReconcile(unittest.TestCase):
    def test_five_mode_equivalence_aligns_exactly(self) -> None:
        pol = _policy()
        rep = PurityReconciler(pol).check_five_modes(_assays(), micro_limit=2, tol=1e-12)
        self.assertTrue(rep.equivalent)
        self.assertEqual(len(rep.snapshots), 5)
        self.assertEqual(rep.max_mean_gap, 0.0)
        self.assertEqual(rep.max_var_gap, 0.0)
        self.assertEqual(rep.max_slope_gap, 0.0)
        self.assertEqual(rep.max_bias_gap, 0.0)

    def test_all_five_modes_flag_same_redissolution_vessel(self) -> None:
        pol = _policy()
        rep = PurityReconciler(pol).check_five_modes(_assays(), micro_limit=3)
        flagged_sets = {s.flagged_vessels for s in rep.snapshots}
        self.assertEqual(flagged_sets, {("S2:CELL-2B",)})

    def test_reconcile_purity_delta_confirms_mae_reduction(self) -> None:
        pol = _policy()
        intake = LeachIntakeRouter(pol).route_assays(_assays(), batch_limit=3)
        scaled = ImpurityScaler(pol).scale_all(intake.batches)
        red = FixedPointCellAggregator(pol.policy_tag).aggregate_batches(scaled)
        dec = ResidueSafetyGate(pol).evaluate_vessels(red)
        eng = CementGradientEngine(pol)
        eng.fold_all(scaled, vessel_factors=dec.factor_map())
        step = eng.commit_step(red)

        delta = PurityReconciler(pol).reconcile_purity_delta(scaled, dec, step)
        self.assertEqual(delta.live_assays, 6)
        self.assertTrue(delta.error_reduced)
        self.assertLess(delta.post_mae, delta.pre_mae)

    def test_linear_benchmark_emits_throughput_and_memory(self) -> None:
        pol = _policy()
        res = PurityReconciler(pol).measure_linear_benchmark(items=32, batches=4, seed=7)
        self.assertEqual(res.items, 32)
        self.assertEqual(res.batches, 4)
        self.assertGreater(res.assays_per_sec, 0.0)
        self.assertGreater(res.peak_mem_kb, 0.0)

    def test_linear_benchmark_rejects_non_positive_inputs(self) -> None:
        rec = PurityReconciler(_policy())
        with self.assertRaises(ValueError):
            rec.measure_linear_benchmark(items=0, batches=2)
        with self.assertRaises(ValueError):
            rec.measure_linear_benchmark(items=10, batches=0)

    def test_equivalence_report_payload_contains_five_labels(self) -> None:
        rep = PurityReconciler(_policy()).check_five_modes(_assays(), micro_limit=2)
        payload = rep.to_payload()
        self.assertEqual(payload["policy_tag"], "zn-rec-1")
        self.assertTrue(payload["equivalent"])
        self.assertEqual(len(payload["labels"]), 5)


if __name__ == "__main__":
    unittest.main()
