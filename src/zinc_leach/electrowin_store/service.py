"""SQLite WAL registry for zinc purification policies, watermarks, and retractions."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from zinc_leach.electrowin_store.contracts import (
    CellWatermark,
    ConcurrentVersionError,
    FlaggedCellEntry,
    PlantEventRecord,
    PolicyAbsentError,
    PurifyPolicy,
    ReplayReceipt,
)

REGISTRY_DDL = """
CREATE TABLE IF NOT EXISTS purify_policies (
    policy_tag TEXT PRIMARY KEY,
    body_json TEXT NOT NULL,
    saved_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS registry_state (
    slot INTEGER PRIMARY KEY CHECK (slot = 1),
    version_no INTEGER NOT NULL,
    latest_watermark_id INTEGER NOT NULL,
    current_policy_tag TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cell_watermarks (
    watermark_id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_tag TEXT NOT NULL,
    version_no INTEGER NOT NULL,
    slopes_json TEXT NOT NULL,
    offset_bias REAL NOT NULL,
    epoch_step INTEGER NOT NULL,
    assay_count INTEGER NOT NULL,
    mean_removal_pct REAL NOT NULL,
    shift_fingerprint TEXT NOT NULL,
    committed_at TEXT NOT NULL,
    superseded INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS replay_ledger (
    replay_key TEXT PRIMARY KEY,
    shift_batch_id TEXT NOT NULL,
    policy_tag TEXT NOT NULL,
    watermark_id INTEGER NOT NULL,
    output_json TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS flagged_cells (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    vessel_key TEXT NOT NULL,
    policy_tag TEXT NOT NULL,
    watermark_id INTEGER NOT NULL,
    applied_factor REAL NOT NULL,
    diagnosis TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS plant_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    action TEXT NOT NULL,
    policy_tag TEXT NOT NULL,
    watermark_id INTEGER NOT NULL,
    info_json TEXT NOT NULL,
    logged_at TEXT NOT NULL
);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ElectrowinRegistry:
    """SQLite WAL store handling purification policies, optimistic locks, and rollbacks."""

    def __init__(self, storage_path: str | Path = ":memory:") -> None:
        self._storage = str(storage_path)
        self._cx = sqlite3.connect(self._storage, check_same_thread=False)
        self._cx.row_factory = sqlite3.Row
        if self._storage != ":memory:":
            self._cx.execute("PRAGMA journal_mode=WAL;")
        self._cx.execute("PRAGMA synchronous=NORMAL;")
        self._cx.executescript(REGISTRY_DDL)
        self._cx.execute("INSERT OR IGNORE INTO registry_state VALUES (1, 0, 0, '')")
        self._cx.commit()

    def close(self) -> None:
        self._cx.close()

    def storage_journal_mode(self) -> str:
        row = self._cx.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else "unknown"

    def upsert_policy(self, policy: PurifyPolicy) -> PurifyPolicy:
        ts = _now_iso()
        with self._cx:
            self._cx.execute(
                "INSERT OR REPLACE INTO purify_policies VALUES (?, ?, ?)",
                (policy.policy_tag, json.dumps(policy.serialize(), sort_keys=True), ts),
            )
            self._cx.execute(
                "UPDATE registry_state SET current_policy_tag = ? WHERE slot = 1",
                (policy.policy_tag,),
            )
            self._record_event("policy_upserted", policy.policy_tag, 0, {"policy_tag": policy.policy_tag})
        return policy

    def load_policy(self, policy_tag: str) -> PurifyPolicy:
        row = self._cx.execute(
            "SELECT body_json FROM purify_policies WHERE policy_tag = ?", (policy_tag,)
        ).fetchone()
        if row is None:
            raise PolicyAbsentError(f"Purification policy absent: {policy_tag}")
        return PurifyPolicy.deserialize(json.loads(row["body_json"]))

    def policy_tags(self) -> list[str]:
        rows = self._cx.execute("SELECT policy_tag FROM purify_policies ORDER BY policy_tag ASC").fetchall()
        return [str(r["policy_tag"]) for r in rows]

    def state_head(self) -> tuple[int, int, str]:
        row = self._cx.execute(
            "SELECT version_no, latest_watermark_id, current_policy_tag FROM registry_state WHERE slot = 1"
        ).fetchone()
        return int(row["version_no"]), int(row["latest_watermark_id"]), str(row["current_policy_tag"])

    def find_replay(self, replay_key: str) -> ReplayReceipt | None:
        row = self._cx.execute(
            "SELECT * FROM replay_ledger WHERE replay_key = ?", (replay_key,)
        ).fetchone()
        if row is None:
            return None
        return ReplayReceipt(
            replay_key=str(row["replay_key"]),
            shift_batch_id=str(row["shift_batch_id"]),
            policy_tag=str(row["policy_tag"]),
            watermark_id=int(row["watermark_id"]),
            cached_output=json.loads(row["output_json"]),
        )

    def advance_watermark(
        self,
        *,
        policy_tag: str,
        expected_version: int,
        slopes: tuple[float, ...],
        offset_bias: float,
        epoch_step: int,
        assay_count: int,
        mean_removal_pct: float,
        shift_fingerprint: str,
        replay_key: str | None = None,
        shift_batch_id: str = "",
        output_snapshot: dict[str, Any] | None = None,
        flagged_vessels: Iterable[tuple[str, float, str]] = (),
    ) -> CellWatermark:
        ts = _now_iso()
        with self._cx:
            cur_v, _, _ = self.state_head()
            if cur_v != expected_version:
                raise ConcurrentVersionError(
                    f"Version conflict: expected {expected_version}, stored {cur_v}"
                )
            next_v = cur_v + 1
            cur = self._cx.execute(
                """INSERT INTO cell_watermarks (
                    policy_tag, version_no, slopes_json, offset_bias, epoch_step,
                    assay_count, mean_removal_pct, shift_fingerprint, committed_at, superseded
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)""",
                (
                    policy_tag, next_v, json.dumps(list(slopes)), float(offset_bias),
                    int(epoch_step), int(assay_count), float(mean_removal_pct), shift_fingerprint, ts,
                ),
            )
            wid = int(cur.lastrowid)
            for vkey, factor, diag in flagged_vessels:
                self._cx.execute(
                    "INSERT INTO flagged_cells (vessel_key, policy_tag, watermark_id, applied_factor, diagnosis, recorded_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (vkey, policy_tag, wid, float(factor), diag, ts),
                )
            if replay_key:
                stored = {**(output_snapshot or {}), "watermark_id": wid, "version_no": next_v}
                self._cx.execute(
                    "INSERT OR REPLACE INTO replay_ledger VALUES (?, ?, ?, ?, ?, ?)",
                    (replay_key, shift_batch_id, policy_tag, wid, json.dumps(stored, sort_keys=True), ts),
                )
            self._cx.execute(
                "UPDATE registry_state SET version_no = ?, latest_watermark_id = ?, current_policy_tag = ? WHERE slot = 1",
                (next_v, wid, policy_tag),
            )
            self._record_event("watermark_committed", policy_tag, wid, {"version_no": next_v})

        return CellWatermark(
            watermark_id=wid, policy_tag=policy_tag, version_no=next_v,
            slopes=tuple(float(s) for s in slopes), offset_bias=float(offset_bias),
            epoch_step=int(epoch_step), assay_count=int(assay_count),
            mean_removal_pct=float(mean_removal_pct), shift_fingerprint=shift_fingerprint,
            committed_at=ts,
        )

    def current_watermark(self, policy_tag: str | None = None) -> CellWatermark | None:
        if policy_tag:
            row = self._cx.execute(
                "SELECT * FROM cell_watermarks WHERE policy_tag = ? AND superseded = 0 ORDER BY watermark_id DESC LIMIT 1",
                (policy_tag,),
            ).fetchone()
        else:
            row = self._cx.execute(
                "SELECT * FROM cell_watermarks WHERE superseded = 0 ORDER BY watermark_id DESC LIMIT 1"
            ).fetchone()
        return self._to_watermark(row) if row is not None else None

    def all_watermarks(self) -> list[CellWatermark]:
        rows = self._cx.execute(
            "SELECT * FROM cell_watermarks WHERE superseded = 0 ORDER BY watermark_id ASC"
        ).fetchall()
        return [self._to_watermark(r) for r in rows]

    def rewind_watermark(
        self,
        target_watermark_id: int,
        *,
        expected_version: int,
        note: str,
    ) -> CellWatermark | None:
        with self._cx:
            cur_v, _, cur_pol = self.state_head()
            if cur_v != expected_version:
                raise ConcurrentVersionError(
                    f"Rewind lock conflict: expected {expected_version}, stored {cur_v}"
                )
            self._cx.execute("UPDATE cell_watermarks SET superseded = 1 WHERE watermark_id > ?", (target_watermark_id,))
            self._cx.execute("DELETE FROM flagged_cells WHERE watermark_id > ?", (target_watermark_id,))
            self._cx.execute("DELETE FROM replay_ledger WHERE watermark_id > ?", (target_watermark_id,))
            target = self._cx.execute(
                "SELECT * FROM cell_watermarks WHERE watermark_id = ? AND superseded = 0",
                (target_watermark_id,),
            ).fetchone()
            next_v = cur_v + 1
            pol = str(target["policy_tag"]) if target else cur_pol
            self._cx.execute(
                "UPDATE registry_state SET version_no = ?, latest_watermark_id = ?, current_policy_tag = ? WHERE slot = 1",
                (next_v, target_watermark_id if target else 0, pol),
            )
            self._record_event("watermark_rewound", pol, target_watermark_id, {"note": note, "version_no": next_v})
        return self._to_watermark(target) if target else None

    def flagged_cell_history(self) -> list[FlaggedCellEntry]:
        rows = self._cx.execute("SELECT * FROM flagged_cells ORDER BY watermark_id ASC, vessel_key ASC").fetchall()
        return [
            FlaggedCellEntry(
                vessel_key=str(r["vessel_key"]), policy_tag=str(r["policy_tag"]),
                watermark_id=int(r["watermark_id"]), applied_factor=float(r["applied_factor"]),
                diagnosis=str(r["diagnosis"]),
            )
            for r in rows
        ]

    def event_history(self) -> list[PlantEventRecord]:
        rows = self._cx.execute("SELECT * FROM plant_events ORDER BY event_id ASC").fetchall()
        return [
            PlantEventRecord(
                event_id=int(r["event_id"]), action=str(r["action"]), policy_tag=str(r["policy_tag"]),
                watermark_id=int(r["watermark_id"]), info=json.loads(r["info_json"]), logged_at=str(r["logged_at"]),
            )
            for r in rows
        ]

    def _record_event(self, action: str, policy_tag: str, watermark_id: int, info: dict[str, Any]) -> None:
        self._cx.execute(
            "INSERT INTO plant_events (action, policy_tag, watermark_id, info_json, logged_at) VALUES (?, ?, ?, ?, ?)",
            (action, policy_tag, watermark_id, json.dumps(info, sort_keys=True), _now_iso()),
        )

    @staticmethod
    def _to_watermark(row: sqlite3.Row) -> CellWatermark:
        return CellWatermark(
            watermark_id=int(row["watermark_id"]), policy_tag=str(row["policy_tag"]),
            version_no=int(row["version_no"]), slopes=tuple(float(v) for v in json.loads(row["slopes_json"])),
            offset_bias=float(row["offset_bias"]), epoch_step=int(row["epoch_step"]),
            assay_count=int(row["assay_count"]), mean_removal_pct=float(row["mean_removal_pct"]),
            shift_fingerprint=str(row["shift_fingerprint"]), committed_at=str(row["committed_at"]),
        )
