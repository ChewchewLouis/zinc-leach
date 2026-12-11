"""Unit tests for cell_aggregate 10^9 fixed-point integer reduction and shard merging."""

from __future__ import annotations

import random
import unittest

from zinc_leach.cell_aggregate.service import FixedPointCellAggregator
from zinc_leach.electrowin_store.contracts import PurifyPolicy
from zinc_leach.impurity_scale.service import ImpurityScaler
from zinc_leach.leach_intake.contracts import LeachAssay
from zinc_leach.leach_intake.service import LeachIntakeRouter


def _policy() -> PurifyPolicy:
    return PurifyPolicy(
        policy_tag="zn-agg-1",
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
        LeachAssay(assay_id="a1", stage_no=2, vessel_tag="CELL-2A", captured_ts=1732010000, zinc_dust_g_l=3.9, cell_temp_c=76.0, ph_acidity=4.74, feed_co_ni_mg_l=21.5, redissolve_co_mg_l=0.22, orp_mv=-518.0, removal_pct=91.8),
        LeachAssay(assay_id="a2", stage_no=1, vessel_tag="CELL-1A", captured_ts=1732020000, zinc_dust_g_l=4.4, cell_temp_c=79.2, ph_acidity=4.55, feed_co_ni_mg_l=24.5, redissolve_co_mg_l=0.18, orp_mv=-540.0, removal_pct=94.2),
        LeachAssay(assay_id="a3", stage_no=1, vessel_tag="CELL-1B", captured_ts=1732030000, zinc_dust_g_l=5.3, cell_temp_c=82.4, ph_acidity=4.45, feed_co_ni_mg_l=48.0, redissolve_co_mg_l=0.32, orp_mv=-534.0, removal_pct=96.2),
        LeachAssay(assay_id="a4", stage_no=3, vessel_tag="CELL-3A", captured_ts=1732040000, zinc_dust_g_l=4.1, cell_temp_c=77.8, ph_acidity=4.62, feed_co_ni_mg_l=23.4, redissolve_co_mg_l=0.19, orp_mv=-528.0, removal_pct=93.5),
        LeachAssay(assay_id="a5", stage_no=1, vessel_tag="CELL-1A", captured_ts=1732050000, zinc_dust_g_l=4.5, cell_temp_c=79.6, ph_acidity=4.52, feed_co_ni_mg_l=25.1, redissolve_co_mg_l=0.16, orp_mv=-548.0, removal_pct=94.8),
    ]


class TestCellAggregate(unittest.TestCase):
    def test_sorted_vessel_order_and_moments_invariant_to_permutation(self) -> None:
        pol = _policy()
        base = _assays()
        permuted = list(base)
        random.Random(55).shuffle(permuted)

        router = LeachIntakeRouter(pol)
        scaler = ImpurityScaler(pol)
        agg = FixedPointCellAggregator(pol.policy_tag)

        s1 = agg.aggregate_batches(scaler.scale_all(router.route_assays(base, batch_limit=5).batches))
        s2 = agg.aggregate_batches(scaler.scale_all(router.route_assays(permuted, batch_limit=2).batches))
        self.assertEqual(s1.ordered_vessels, ("S1:CELL-1A", "S1:CELL-1B", "S2:CELL-2A", "S3:CELL-3A"))
        self.assertEqual(s1.ordered_vessels, s2.ordered_vessels)
        self.assertAlmostEqual(s1.mean_removal_pct, s2.mean_removal_pct, places=14)
        self.assertAlmostEqual(s1.variance_removal_pct, s2.variance_removal_pct, places=14)

    def test_fixed_point_integer_accumulator_defeats_1e9_offset_cancellation(self) -> None:
        base = [0.25, 0.5, 0.75, 1.0, 1.25]
        shifted = [1e9 + v for v in base]
        _, var_base = FixedPointCellAggregator.scalar_fixed_stats(base)
        mean_sh, var_sh = FixedPointCellAggregator.scalar_fixed_stats(shifted)
        self.assertAlmostEqual(mean_sh, 1e9 + 0.75, places=6)
        self.assertAlmostEqual(var_sh, var_base, places=13)

    def test_offline_padded_slots_contribute_strictly_zero(self) -> None:
        pol = _policy()
        base = _assays()
        router = LeachIntakeRouter(pol)
        padded = router.inject_offline_padding(base, 5)
        scaler = ImpurityScaler(pol)
        agg = FixedPointCellAggregator(pol.policy_tag)

        r1 = agg.aggregate_batches(scaler.scale_all(router.route_assays(base, batch_limit=1).batches))
        r2 = agg.aggregate_batches(scaler.scale_all(router.route_assays(padded, batch_limit=3).batches))
        self.assertEqual(r1.live_assays, r2.live_assays)
        self.assertAlmostEqual(r1.mean_removal_pct, r2.mean_removal_pct, places=15)
        self.assertAlmostEqual(r1.variance_removal_pct, r2.variance_removal_pct, places=15)

    def test_reversed_shard_merge_equals_forward_merge_exactly(self) -> None:
        pol = _policy()
        router = LeachIntakeRouter(pol)
        scaler = ImpurityScaler(pol)
        agg = FixedPointCellAggregator(pol.policy_tag)

        shards = agg.build_vessel_shards(scaler.scale_all(router.route_assays(_assays(), batch_limit=2).batches))
        fwd = agg.merge_vessel_shards(shards)
        rev = agg.merge_vessel_shards(list(reversed(shards)))
        self.assertAlmostEqual(fwd.mean_removal_pct, rev.mean_removal_pct, places=15)
        self.assertAlmostEqual(fwd.variance_removal_pct, rev.variance_removal_pct, places=15)

    def test_empty_input_yields_zero_reduction(self) -> None:
        agg = FixedPointCellAggregator("zn-agg-1")
        out = agg.aggregate_batches([])
        self.assertEqual(out.live_assays, 0)
        self.assertEqual(out.mean_removal_pct, 0.0)
        self.assertEqual(out.variance_removal_pct, 0.0)

    def test_mismatched_policy_slice_raises_value_error(self) -> None:
        pol = _policy()
        scaled = ImpurityScaler(pol).scale_all(LeachIntakeRouter(pol).route_assays(_assays(), batch_limit=5).batches)
        with self.assertRaises(ValueError):
            FixedPointCellAggregator("zn-other").aggregate_batches(scaled)


if __name__ == "__main__":
    unittest.main()
