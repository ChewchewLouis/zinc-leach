"""Unit tests for cement_accum fixed-point integer gradient engine and policy binding."""

from __future__ import annotations

import random
import unittest

from zinc_leach.cement_accum.contracts import PolicySnapshotMismatchError
from zinc_leach.cement_accum.service import CementGradientEngine
from zinc_leach.electrowin_store.contracts import PurifyPolicy
from zinc_leach.impurity_scale.service import ImpurityScaler
from zinc_leach.leach_intake.contracts import LeachAssay
from zinc_leach.leach_intake.service import LeachIntakeRouter


def _policy(tag: str = "zn-grad-1") -> PurifyPolicy:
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
        decay_beta=0.25,
        reg_alpha=0.003,
        redissolve_co_limit=0.65,
        orp_redissolve_ceiling=-420.0,
        high_cobalt_feed_threshold=42.0,
        flagged_cell_weight_min=0.09,
    )


def _assays() -> list[LeachAssay]:
    return [
        LeachAssay(assay_id="c1", stage_no=1, vessel_tag="CELL-1A", captured_ts=1732010000, zinc_dust_g_l=4.4, cell_temp_c=79.2, ph_acidity=4.55, feed_co_ni_mg_l=24.5, redissolve_co_mg_l=0.18, orp_mv=-540.0, removal_pct=94.2),
        LeachAssay(assay_id="c2", stage_no=1, vessel_tag="CELL-1B", captured_ts=1732020000, zinc_dust_g_l=5.3, cell_temp_c=82.4, ph_acidity=4.45, feed_co_ni_mg_l=48.0, redissolve_co_mg_l=0.31, orp_mv=-536.0, removal_pct=96.4),
        LeachAssay(assay_id="c3", stage_no=2, vessel_tag="CELL-2A", captured_ts=1732030000, zinc_dust_g_l=3.8, cell_temp_c=75.5, ph_acidity=4.78, feed_co_ni_mg_l=21.0, redissolve_co_mg_l=0.24, orp_mv=-512.0, removal_pct=91.6),
        LeachAssay(assay_id="c4", stage_no=3, vessel_tag="CELL-3A", captured_ts=1732040000, zinc_dust_g_l=4.2, cell_temp_c=78.1, ph_acidity=4.60, feed_co_ni_mg_l=23.8, redissolve_co_mg_l=0.17, orp_mv=-531.0, removal_pct=93.9),
        LeachAssay(assay_id="c5", stage_no=1, vessel_tag="CELL-1A", captured_ts=1732050000, zinc_dust_g_l=4.5, cell_temp_c=79.6, ph_acidity=4.52, feed_co_ni_mg_l=25.1, redissolve_co_mg_l=0.16, orp_mv=-548.0, removal_pct=94.8),
    ]


class TestCementAccum(unittest.TestCase):
    def test_single_micro_full_and_permuted_steps_are_bit_identical(self) -> None:
        pol = _policy()
        base = _assays()
        permuted = list(base)
        random.Random(91).shuffle(permuted)

        router = LeachIntakeRouter(pol)
        scaler = ImpurityScaler(pol)

        def step_with(rows: list[LeachAssay], lim: int):
            scaled = scaler.scale_all(router.route_assays(rows, batch_limit=lim).batches)
            eng = CementGradientEngine(pol)
            eng.fold_all(scaled)
            return eng.commit_step()

        r1 = step_with(base, 1)
        r2 = step_with(base, 2)
        r3 = step_with(base, 5)
        r4 = step_with(permuted, 2)

        for other in (r2, r3, r4):
            self.assertEqual(r1.after_snapshot.offset_bias, other.after_snapshot.offset_bias)
            self.assertEqual(r1.after_snapshot.slopes, other.after_snapshot.slopes)

    def test_offline_padding_slots_have_zero_gradient_contribution(self) -> None:
        pol = _policy()
        base = _assays()
        router = LeachIntakeRouter(pol)
        scaler = ImpurityScaler(pol)
        padded = router.inject_offline_padding(base, 4)

        e1 = CementGradientEngine(pol)
        e1.fold_all(scaler.scale_all(router.route_assays(base, batch_limit=2).batches))
        s1 = e1.commit_step()

        e2 = CementGradientEngine(pol)
        e2.fold_all(scaler.scale_all(router.route_assays(padded, batch_limit=3).batches))
        s2 = e2.commit_step()

        self.assertEqual(s1.assay_count, s2.assay_count)
        self.assertEqual(s1.after_snapshot.offset_bias, s2.after_snapshot.offset_bias)
        self.assertEqual(s1.after_snapshot.slopes, s2.after_snapshot.slopes)

    def test_foreign_policy_batch_raises_snapshot_mismatch(self) -> None:
        pol_a = _policy("zn-a")
        pol_b = _policy("zn-b")
        scaled_a = ImpurityScaler(pol_a).scale_all(LeachIntakeRouter(pol_a).route_assays(_assays(), batch_limit=2).batches)
        eng_b = CementGradientEngine(pol_b)
        with self.assertRaises(PolicySnapshotMismatchError):
            eng_b.fold_batch(scaled_a[0])

    def test_transition_policy_flushes_old_integer_buffers(self) -> None:
        pol_a = _policy("zn-a")
        pol_b = _policy("zn-b")
        scaled_a = ImpurityScaler(pol_a).scale_all(LeachIntakeRouter(pol_a).route_assays(_assays(), batch_limit=2).batches)
        eng = CementGradientEngine(pol_a)
        eng.fold_batch(scaled_a[0])
        self.assertGreater(eng.accumulator_state().assay_count, 0)

        eng.transition_policy(pol_b, retain_slopes=False)
        st = eng.accumulator_state()
        self.assertEqual(st.policy_tag, "zn-b")
        self.assertEqual(st.assay_count, 0)
        self.assertEqual(st.grad_bias_micro, 0)

    def test_hyperbolic_decay_decreases_eta_per_epoch(self) -> None:
        pol = _policy()
        eng = CementGradientEngine(pol)
        scaled = ImpurityScaler(pol).scale_all(LeachIntakeRouter(pol).route_assays(_assays(), batch_limit=5).batches)
        eng.fold_all(scaled)
        s0 = eng.commit_step()
        eng.fold_all(scaled)
        s1 = eng.commit_step()
        self.assertAlmostEqual(s0.effective_eta, 0.032, places=12)
        self.assertAlmostEqual(s1.effective_eta, 0.032 / 1.25, places=12)
        self.assertEqual(s1.after_snapshot.epoch_step, 2)

    def test_rewind_snapshot_drops_uncommitted_dirty_gradients(self) -> None:
        pol = _policy()
        scaled = ImpurityScaler(pol).scale_all(LeachIntakeRouter(pol).route_assays(_assays(), batch_limit=2).batches)
        eng = CementGradientEngine(pol)
        clean = eng.snapshot
        eng.fold_batch(scaled[0])
        self.assertGreater(eng.accumulator_state().assay_count, 0)
        eng.rewind_snapshot(clean)
        self.assertEqual(eng.accumulator_state().assay_count, 0)
        self.assertEqual(eng.accumulator_state().grad_bias_micro, 0)


if __name__ == "__main__":
    unittest.main()
