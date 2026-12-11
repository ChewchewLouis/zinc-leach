"""Unit tests for leach_intake multi-stage routing, offline masking, and window checks."""

from __future__ import annotations

import unittest

from zinc_leach.electrowin_store.contracts import PurifyPolicy
from zinc_leach.leach_intake.contracts import LeachAssay
from zinc_leach.leach_intake.service import LeachIntakeRouter


def _policy() -> PurifyPolicy:
    return PurifyPolicy(
        policy_tag="zn-in-1",
        window_open_ts=1732000000,
        window_close_ts=1732500000,
        assay_norms={},
        eta_zero=0.03,
        decay_beta=0.1,
        reg_alpha=0.002,
        redissolve_co_limit=0.65,
        orp_redissolve_ceiling=-420.0,
        high_cobalt_feed_threshold=42.0,
        flagged_cell_weight_min=0.09,
    )


def _assay(aid: str, stage: int, vessel: str, ts: int, rem: float = 93.5, off: bool = False) -> LeachAssay:
    return LeachAssay(
        assay_id=aid,
        stage_no=stage,
        vessel_tag=vessel,
        captured_ts=ts,
        zinc_dust_g_l=4.3,
        cell_temp_c=78.5,
        ph_acidity=4.58,
        feed_co_ni_mg_l=24.0,
        redissolve_co_mg_l=0.18,
        orp_mv=-530.0,
        removal_pct=rem,
        cell_offline=off,
    )


class TestLeachIntake(unittest.TestCase):
    def test_future_timestamp_leakage_and_expired_records_are_excluded(self) -> None:
        router = LeachIntakeRouter(_policy())
        rep = router.route_assays(
            [
                _assay("ok-1", 1, "CELL-1A", 1732100000),
                _assay("fut-1", 1, "CELL-1B", 1732500001),
                _assay("old-1", 2, "CELL-2A", 1731999999),
            ],
            batch_limit=2,
        )
        self.assertEqual(rep.live_total, 1)
        self.assertEqual(rep.future_blocked, 1)
        self.assertEqual(rep.expired_blocked, 1)
        codes = {e.assay_id: e.code for e in rep.exclusions}
        self.assertEqual(codes["fut-1"], "future_window_leak")
        self.assertEqual(codes["old-1"], "before_window_open")

    def test_offline_cells_and_zero_stage_receive_zero_live_flag(self) -> None:
        router = LeachIntakeRouter(_policy())
        rep = router.route_assays(
            [
                _assay("live", 1, "CELL-1A", 1732100000),
                _assay("off1", 1, "CELL-OFFLINE", 1732100000),
                _assay("off2", 0, "CELL-1B", 1732100000),
                _assay("off3", 2, "CELL-2A", 1732100000, off=True),
            ],
            batch_limit=4,
        )
        self.assertEqual(rep.live_total, 1)
        self.assertEqual(rep.offline_total, 3)
        self.assertEqual([g.live_flag for g in rep.batches[0].records], [1, 0, 0, 0])

    def test_shift_fingerprint_is_invariant_to_order_slicing_and_offline_padding(self) -> None:
        router = LeachIntakeRouter(_policy())
        base = [
            _assay("a1", 1, "CELL-1A", 1732010000, 94.0),
            _assay("a2", 2, "CELL-2A", 1732020000, 91.5),
            _assay("a3", 3, "CELL-3A", 1732030000, 93.2),
        ]
        reordered = [base[2], base[0], base[1]]
        padded = router.inject_offline_padding(reordered, 4)
        fp1 = router.route_assays(base, batch_limit=1).shift_fingerprint
        fp2 = router.route_assays(reordered, batch_limit=2).shift_fingerprint
        fp3 = router.route_assays(padded, batch_limit=4).shift_fingerprint
        self.assertEqual(fp1, fp2)
        self.assertEqual(fp2, fp3)

    def test_withdrawn_vessels_are_masked_as_offline(self) -> None:
        router = LeachIntakeRouter(_policy())
        rep = router.route_assays(
            [_assay("a1", 1, "CELL-1A", 1732100000), _assay("a2", 2, "CELL-2B", 1732100100)],
            withdrawn_vessels={"S2:CELL-2B"},
        )
        self.assertEqual(rep.live_total, 1)
        self.assertEqual(rep.batches[0].records[1].gate_reason, "withdrawn_shard")

    def test_non_finite_removal_is_excluded(self) -> None:
        router = LeachIntakeRouter(_policy())
        rep = router.route_assays([_assay("bad", 1, "CELL-1A", 1732100000, float("inf"))])
        self.assertEqual(rep.live_total, 0)
        self.assertEqual(rep.exclusions[0].code, "non_finite_removal")

    def test_invalid_batch_limit_raises_value_error(self) -> None:
        router = LeachIntakeRouter(_policy())
        with self.assertRaises(ValueError):
            router.route_assays([], batch_limit=0)


if __name__ == "__main__":
    unittest.main()
