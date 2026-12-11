"""Unit tests for impurity_scale versioned scaling, sentinel masking, and scale guards."""

from __future__ import annotations

import math
import unittest

from zinc_leach.electrowin_store.contracts import PurifyPolicy
from zinc_leach.impurity_scale.service import ImpurityScaler
from zinc_leach.leach_intake.contracts import LeachAssay
from zinc_leach.leach_intake.service import LeachIntakeRouter


def _policy(temp_span: float = 5.0) -> PurifyPolicy:
    return PurifyPolicy(
        policy_tag="zn-sc-1",
        window_open_ts=1732000000,
        window_close_ts=1732500000,
        assay_norms={
            "zinc_dust_g_l": {"ref": 4.2, "span": 0.9, "null_marker": -888.0},
            "cell_temp_c": {"ref": 78.0, "span": temp_span, "null_marker": -888.0},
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


class TestImpurityScale(unittest.TestCase):
    def test_null_markers_and_nan_are_isolated_with_zero_metric_mask(self) -> None:
        pol = _policy()
        assay = LeachAssay(
            assay_id="m1",
            stage_no=1,
            vessel_tag="CELL-1A",
            captured_ts=1732100000,
            zinc_dust_g_l=-888.0,
            cell_temp_c=78.0,
            ph_acidity=float("nan"),
            feed_co_ni_mg_l=26.0,
            redissolve_co_mg_l=0.2,
            orp_mv=-530.0,
            removal_pct=93.5,
        )
        intake = LeachIntakeRouter(pol).route_assays([assay], batch_limit=1)
        scaled = ImpurityScaler(pol).scale_batch(intake.batches[0])
        row = scaled.assays[0]
        self.assertEqual(row.metric_masks, (0, 1, 0, 1))
        self.assertEqual(row.scaled_vec[0], 0.0)
        self.assertEqual(row.scaled_vec[2], 0.0)
        self.assertEqual(scaled.telemetry.null_marker_hits, 2)

    def test_flat_zero_span_metric_outputs_zero_without_error(self) -> None:
        pol = _policy(temp_span=0.0)
        assay = LeachAssay(
            assay_id="f1",
            stage_no=1,
            vessel_tag="CELL-1A",
            captured_ts=1732100000,
            zinc_dust_g_l=5.1,
            cell_temp_c=85.0,
            ph_acidity=4.6,
            feed_co_ni_mg_l=26.0,
            redissolve_co_mg_l=0.2,
            orp_mv=-530.0,
            removal_pct=94.0,
        )
        intake = LeachIntakeRouter(pol).route_assays([assay], batch_limit=1)
        scaled = ImpurityScaler(pol).scale_batch(intake.batches[0])
        self.assertIn("cell_temp_c", scaled.telemetry.flat_span_metrics)
        self.assertEqual(scaled.assays[0].scaled_vec[1], 0.0)
        self.assertAlmostEqual(scaled.assays[0].scaled_vec[0], 1.0, places=12)

    def test_extreme_1e120_and_1e_minus_120_values_stay_bounded_and_finite(self) -> None:
        pol = _policy()
        assays = [
            LeachAssay(
                assay_id="hi", stage_no=1, vessel_tag="CELL-1A", captured_ts=1732100000,
                zinc_dust_g_l=1e120, cell_temp_c=78.0, ph_acidity=1e-120, feed_co_ni_mg_l=26.0,
                redissolve_co_mg_l=0.2, orp_mv=-530.0, removal_pct=93.0,
            ),
            LeachAssay(
                assay_id="lo", stage_no=1, vessel_tag="CELL-1B", captured_ts=1732100100,
                zinc_dust_g_l=-1e120, cell_temp_c=78.0, ph_acidity=4.6, feed_co_ni_mg_l=26.0,
                redissolve_co_mg_l=0.2, orp_mv=-530.0, removal_pct=93.0,
            ),
        ]
        intake = LeachIntakeRouter(pol).route_assays(assays, batch_limit=2)
        scaled = ImpurityScaler(pol).scale_batch(intake.batches[0])
        for row in scaled.assays:
            self.assertTrue(all(math.isfinite(x) for x in row.scaled_vec))
        self.assertGreater(scaled.assays[0].scaled_vec[0], 0.0)
        self.assertLess(scaled.assays[1].scaled_vec[0], 0.0)

    def test_offline_cell_scales_to_all_zeros(self) -> None:
        pol = _policy()
        off = LeachAssay(
            assay_id="off", stage_no=0, vessel_tag="CELL-OFFLINE", captured_ts=1732100000,
            zinc_dust_g_l=99.0, cell_temp_c=200.0, ph_acidity=10.0, feed_co_ni_mg_l=500.0,
            redissolve_co_mg_l=10.0, orp_mv=0.0, removal_pct=99.0, cell_offline=True,
        )
        intake = LeachIntakeRouter(pol).route_assays([off], batch_limit=1)
        scaled = ImpurityScaler(pol).scale_batch(intake.batches[0])
        self.assertEqual(scaled.assays[0].live_flag, 0)
        self.assertEqual(scaled.assays[0].scaled_vec, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(scaled.assays[0].removal_pct, 0.0)

    def test_policy_mismatch_between_batch_and_scaler_raises(self) -> None:
        pol1 = _policy()
        pol2 = PurifyPolicy.deserialize({**pol1.serialize(), "policy_tag": "zn-sc-2"})
        a = LeachAssay(
            assay_id="a1", stage_no=1, vessel_tag="CELL-1A", captured_ts=1732100000,
            zinc_dust_g_l=4.2, cell_temp_c=78.0, ph_acidity=4.6, feed_co_ni_mg_l=26.0,
            redissolve_co_mg_l=0.2, orp_mv=-530.0, removal_pct=93.0,
        )
        batch = LeachIntakeRouter(pol1).route_assays([a], batch_limit=1).batches[0]
        with self.assertRaises(ValueError):
            ImpurityScaler(pol2).scale_batch(batch)

    def test_exact_offset_moments_preserves_variance_at_1e9(self) -> None:
        vals = [1e9 + v for v in (1.0, 2.0, 3.0, 4.0)]
        mean_v, var_v = ImpurityScaler.exact_offset_moments(vals)
        self.assertAlmostEqual(mean_v, 1e9 + 2.5, places=6)
        self.assertAlmostEqual(var_v, 1.25, places=12)


if __name__ == "__main__":
    unittest.main()
