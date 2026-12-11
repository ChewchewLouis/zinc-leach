"""Unit tests for residue_gate redissolution downweighting and high-cobalt feed protection."""

from __future__ import annotations

import unittest

from zinc_leach.cell_aggregate.service import FixedPointCellAggregator
from zinc_leach.cement_accum.contracts import CementModelSnapshot, CementStepSummary
from zinc_leach.electrowin_store.contracts import PurifyPolicy
from zinc_leach.impurity_scale.service import ImpurityScaler
from zinc_leach.leach_intake.contracts import LeachAssay
from zinc_leach.leach_intake.service import LeachIntakeRouter
from zinc_leach.residue_gate.service import ResidueSafetyGate


def _policy() -> PurifyPolicy:
    return PurifyPolicy(
        policy_tag="zn-gate-1",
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


def _reduce(pol: PurifyPolicy, assays: list[LeachAssay]):
    intake = LeachIntakeRouter(pol).route_assays(assays, batch_limit=3)
    scaled = ImpurityScaler(pol).scale_all(intake.batches)
    return FixedPointCellAggregator(pol.policy_tag).aggregate_batches(scaled)


class TestResidueGate(unittest.TestCase):
    def test_redissolving_vessel_is_flagged_and_downweighted(self) -> None:
        pol = _policy()
        assays = [
            LeachAssay(assay_id="ok", stage_no=1, vessel_tag="CELL-1A", captured_ts=1732010000, zinc_dust_g_l=4.4, cell_temp_c=79.0, ph_acidity=4.55, feed_co_ni_mg_l=24.0, redissolve_co_mg_l=0.18, orp_mv=-540.0, removal_pct=94.5),
            LeachAssay(assay_id="bad", stage_no=2, vessel_tag="CELL-2B", captured_ts=1732020000, zinc_dust_g_l=3.1, cell_temp_c=70.2, ph_acidity=5.25, feed_co_ni_mg_l=29.0, redissolve_co_mg_l=1.40, orp_mv=-360.0, removal_pct=76.5),
        ]
        dec = ResidueSafetyGate(pol).evaluate_vessels(_reduce(pol, assays))
        self.assertEqual(dec.flagged_vessels, ("S2:CELL-2B",))
        factors = dec.factor_map()
        self.assertEqual(factors["S1:CELL-1A"], 1.0)
        self.assertGreaterEqual(factors["S2:CELL-2B"], pol.flagged_cell_weight_min)
        self.assertLess(factors["S2:CELL-2B"], 0.35)

    def test_high_cobalt_tough_ore_vessel_retains_full_weight(self) -> None:
        pol = _policy()
        assays = [
            LeachAssay(assay_id="std", stage_no=1, vessel_tag="CELL-1A", captured_ts=1732010000, zinc_dust_g_l=4.4, cell_temp_c=79.0, ph_acidity=4.55, feed_co_ni_mg_l=24.0, redissolve_co_mg_l=0.18, orp_mv=-540.0, removal_pct=94.5),
            LeachAssay(assay_id="hc", stage_no=1, vessel_tag="CELL-1B", captured_ts=1732020000, zinc_dust_g_l=5.4, cell_temp_c=82.5, ph_acidity=4.44, feed_co_ni_mg_l=49.0, redissolve_co_mg_l=0.33, orp_mv=-534.0, removal_pct=96.4),
        ]
        dec = ResidueSafetyGate(pol).evaluate_vessels(_reduce(pol, assays))
        self.assertEqual(dec.flagged_vessels, ())
        self.assertEqual(dec.high_cobalt_vessels, ("S1:CELL-1B",))
        self.assertEqual(dec.factor_map()["S1:CELL-1B"], 1.0)

    def test_high_cobalt_mild_co_excursion_with_high_removal_is_protected(self) -> None:
        pol = _policy()
        assays = [
            LeachAssay(assay_id="hc2", stage_no=1, vessel_tag="CELL-1C", captured_ts=1732020000, zinc_dust_g_l=5.5, cell_temp_c=83.0, ph_acidity=4.42, feed_co_ni_mg_l=52.0, redissolve_co_mg_l=0.70, orp_mv=-510.0, removal_pct=95.2),
        ]
        dec = ResidueSafetyGate(pol).evaluate_vessels(_reduce(pol, assays))
        self.assertEqual(dec.flagged_vessels, ())
        self.assertEqual(dec.high_cobalt_vessels, ("S1:CELL-1C",))
        self.assertEqual(dec.factor_map()["S1:CELL-1C"], 1.0)

    def test_single_orp_breach_on_normal_feed_gets_downweighted(self) -> None:
        pol = _policy()
        assays = [
            LeachAssay(assay_id="orp", stage_no=2, vessel_tag="CELL-2C", captured_ts=1732020000, zinc_dust_g_l=3.6, cell_temp_c=74.0, ph_acidity=4.85, feed_co_ni_mg_l=24.0, redissolve_co_mg_l=0.45, orp_mv=-395.0, removal_pct=87.0),
        ]
        dec = ResidueSafetyGate(pol).evaluate_vessels(_reduce(pol, assays))
        self.assertEqual(dec.flagged_vessels, ("S2:CELL-2C",))
        self.assertAlmostEqual(dec.factor_map()["S2:CELL-2C"], 0.32, places=6)

    def test_plant_safety_detects_slope_norm_and_flagged_ratio_breaches(self) -> None:
        pol = _policy()
        assays = [
            LeachAssay(assay_id="b1", stage_no=1, vessel_tag="CELL-1X", captured_ts=1732010000, zinc_dust_g_l=3.0, cell_temp_c=70.0, ph_acidity=5.3, feed_co_ni_mg_l=28.0, redissolve_co_mg_l=1.5, orp_mv=-350.0, removal_pct=75.0),
            LeachAssay(assay_id="b2", stage_no=2, vessel_tag="CELL-2X", captured_ts=1732020000, zinc_dust_g_l=3.0, cell_temp_c=70.0, ph_acidity=5.3, feed_co_ni_mg_l=28.0, redissolve_co_mg_l=1.5, orp_mv=-350.0, removal_pct=75.0),
        ]
        dec = ResidueSafetyGate(pol).evaluate_vessels(_reduce(pol, assays))
        step = CementStepSummary(
            policy_tag=pol.policy_tag,
            before_snapshot=CementModelSnapshot(policy_tag=pol.policy_tag, slopes=(0.0, 0.0, 0.0, 0.0), offset_bias=0.0, epoch_step=0),
            after_snapshot=CementModelSnapshot(policy_tag=pol.policy_tag, slopes=(50.0, 0.0, 0.0, 0.0), offset_bias=2.0, epoch_step=1),
            effective_eta=0.032,
            mean_grad_slopes=(1.0, 0.0, 0.0, 0.0),
            mean_grad_bias=0.2,
            weighted_mse=10.0,
            assay_count=2,
            total_weight=0.2,
        )
        rep = ResidueSafetyGate(pol).verify_plant_safety(dec, step, max_slope_norm=30.0)
        self.assertFalse(rep.compliant)
        self.assertEqual(len(rep.breaches), 2)

    def test_gate_rejects_mismatched_policy_summary(self) -> None:
        p1 = _policy()
        p2 = PurifyPolicy.deserialize({**p1.serialize(), "policy_tag": "zn-gate-2"})
        with self.assertRaises(ValueError):
            ResidueSafetyGate(p2).evaluate_vessels(_reduce(p1, []))


if __name__ == "__main__":
    unittest.main()
