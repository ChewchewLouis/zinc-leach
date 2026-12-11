"""Unit tests for electrowin_store SQLite WAL registry, replay ledger, and optimistic locks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from zinc_leach.electrowin_store.contracts import (
    ConcurrentVersionError,
    PolicyAbsentError,
    PurifyPolicy,
)
from zinc_leach.electrowin_store.service import ElectrowinRegistry


def _policy(tag: str = "zn-pol-1") -> PurifyPolicy:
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


class TestElectrowinStore(unittest.TestCase):
    def test_file_backed_registry_enables_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = ElectrowinRegistry(Path(tmp) / "electrowin.sqlite3")
            try:
                self.assertEqual(reg.storage_journal_mode(), "wal")
                reg.upsert_policy(_policy("zn-wal-1"))
                fetched = reg.load_policy("zn-wal-1")
                self.assertEqual(fetched.policy_tag, "zn-wal-1")
            finally:
                reg.close()

    def test_absent_policy_raises_policy_absent_error(self) -> None:
        reg = ElectrowinRegistry(":memory:")
        try:
            with self.assertRaises(PolicyAbsentError):
                reg.load_policy("missing-policy")
        finally:
            reg.close()

    def test_advance_watermark_persists_replay_receipt_and_flagged_cells(self) -> None:
        reg = ElectrowinRegistry(":memory:")
        try:
            reg.upsert_policy(_policy("zn-1"))
            wm = reg.advance_watermark(
                policy_tag="zn-1",
                expected_version=0,
                slopes=(0.2, 0.3, -0.1, 0.4),
                offset_bias=5.0,
                epoch_step=1,
                assay_count=10,
                mean_removal_pct=93.2,
                shift_fingerprint="fp-100",
                replay_key="rk-100",
                shift_batch_id="shift-1",
                output_snapshot={"shift_batch_id": "shift-1"},
                flagged_vessels=[("S2:CELL-2B", 0.12, "redissolution")],
            )
            self.assertEqual(wm.watermark_id, 1)
            self.assertEqual(wm.version_no, 1)
            receipt = reg.find_replay("rk-100")
            self.assertIsNotNone(receipt)
            self.assertEqual(receipt.watermark_id, 1)
            self.assertEqual(len(reg.flagged_cell_history()), 1)
        finally:
            reg.close()

    def test_optimistic_lock_blocks_stale_watermark_advance(self) -> None:
        reg = ElectrowinRegistry(":memory:")
        try:
            reg.upsert_policy(_policy("zn-lock"))
            reg.advance_watermark(
                policy_tag="zn-lock",
                expected_version=0,
                slopes=(0.0, 0.0, 0.0, 0.0),
                offset_bias=1.0,
                epoch_step=1,
                assay_count=4,
                mean_removal_pct=92.0,
                shift_fingerprint="fp1",
            )
            with self.assertRaises(ConcurrentVersionError):
                reg.advance_watermark(
                    policy_tag="zn-lock",
                    expected_version=0,
                    slopes=(0.5, 0.0, 0.0, 0.0),
                    offset_bias=2.0,
                    epoch_step=2,
                    assay_count=4,
                    mean_removal_pct=94.0,
                    shift_fingerprint="fp2",
                )
        finally:
            reg.close()

    def test_rewind_watermark_supersedes_future_commits_and_clears_replays(self) -> None:
        reg = ElectrowinRegistry(":memory:")
        try:
            reg.upsert_policy(_policy("zn-rw"))
            w1 = reg.advance_watermark(
                policy_tag="zn-rw",
                expected_version=0,
                slopes=(0.1, 0.0, 0.0, 0.0),
                offset_bias=2.0,
                epoch_step=1,
                assay_count=5,
                mean_removal_pct=93.0,
                shift_fingerprint="f1",
                replay_key="r1",
                shift_batch_id="s1",
            )
            reg.advance_watermark(
                policy_tag="zn-rw",
                expected_version=1,
                slopes=(1.2, 1.2, 1.2, 1.2),
                offset_bias=9.0,
                epoch_step=2,
                assay_count=6,
                mean_removal_pct=88.0,
                shift_fingerprint="f2",
                replay_key="r2",
                shift_batch_id="s2",
                flagged_vessels=[("S2:CELL-2B", 0.09, "co_redissolve")],
            )
            restored = reg.rewind_watermark(w1.watermark_id, expected_version=2, note="retract_shard")
            self.assertIsNotNone(restored)
            self.assertEqual(restored.watermark_id, w1.watermark_id)
            self.assertEqual(len(reg.all_watermarks()), 1)
            self.assertIsNone(reg.find_replay("r2"))
            self.assertEqual(reg.flagged_cell_history(), [])
            self.assertEqual(reg.state_head()[0], 3)
        finally:
            reg.close()

    def test_plant_event_history_logs_policy_commit_and_rewind(self) -> None:
        reg = ElectrowinRegistry(":memory:")
        try:
            reg.upsert_policy(_policy("zn-ev"))
            reg.advance_watermark(
                policy_tag="zn-ev",
                expected_version=0,
                slopes=(0.0, 0.0, 0.0, 0.0),
                offset_bias=0.0,
                epoch_step=1,
                assay_count=3,
                mean_removal_pct=94.0,
                shift_fingerprint="fev",
            )
            reg.rewind_watermark(0, expected_version=1, note="zero_reset")
            actions = [ev.action for ev in reg.event_history()]
            self.assertEqual(actions, ["policy_upserted", "watermark_committed", "watermark_rewound"])
        finally:
            reg.close()


if __name__ == "__main__":
    unittest.main()
