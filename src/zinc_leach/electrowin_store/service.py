"""SQLite WAL registry for zinc purification policies, watermarks, and retractions.

Concurrency model
-----------------
* ``registry_state`` keeps a process-wide monotonic revision used by the legacy
  global optimistic-lock entry point and by ``state_head()`` diagnostics.
* ``policy_state`` keeps an independent optimistic-lock version and head
  watermark per ``policy_tag``. Parallel purification rules therefore commit and
  roll back independently: a single-rule rewind is scoped to that tag and never
  supersedes or deletes another rule's watermarks, redissolution markers, or
  replay receipts.
* A re-entrant lock serializes all access to the shared SQLite connection so the
  ThreadingHTTPServer and worker-thread batches can share one registry safely.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from zinc_leach.electrowin_store.contracts import (
    CellWatermark,
    ConcurrentVersionError,
    FlaggedCellEntry,
    PlantEventRecord,
    PolicyAbsentError,
    PublishedPolicyImmutableError,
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
CREATE TABLE IF NOT EXISTS policy_state (
    policy_tag TEXT PRIMARY KEY,
    version_no INTEGER NOT NULL DEFAULT 0,
    latest_watermark_id INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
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
CREATE INDEX IF NOT EXISTS idx_cell_watermarks_policy ON cell_watermarks(policy_tag, watermark_id);
CREATE INDEX IF NOT EXISTS idx_flagged_cells_policy ON flagged_cells(policy_tag, watermark_id);
CREATE INDEX IF NOT EXISTS idx_replay_ledger_policy ON replay_ledger(policy_tag, watermark_id);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ElectrowinRegistry:
    """SQLite WAL store handling purification policies, optimistic locks, and rollbacks."""

    def __init__(self, storage_path: str | Path = ":memory:") -> None:
        self._storage = str(storage_path)
        self._cx = sqlite3.connect(self._storage, check_same_thread=False)
        self._cx.row_factory = sqlite3.Row
        # Serializes use of the shared connection across HTTP/worker threads.
        self._cx_lock = threading.RLock()
        if self._storage != ":memory:":
            self._cx.execute("PRAGMA journal_mode=WAL;")
        self._cx.execute("PRAGMA synchronous=NORMAL;")
        self._cx.executescript(REGISTRY_DDL)
        self._cx.execute("INSERT OR IGNORE INTO registry_state VALUES (1, 0, 0, '')")
        self._cx.commit()

    def close(self) -> None:
        with self._cx_lock:
            self._cx.close()

    def storage_journal_mode(self) -> str:
        with self._cx_lock:
            row = self._cx.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else "unknown"

    def upsert_policy(self, policy: PurifyPolicy) -> PurifyPolicy:
        """Publish a rule version.

        A ``policy_tag`` is an immutable published rule identity: re-publishing the
        exact same body is an idempotent no-op, while a different body for an
        existing tag raises :class:`PublishedPolicyImmutableError` and leaves the
        published record untouched. New rule content must be published under a new
        tag.
        """
        ts = _now_iso()
        canonical = json.dumps(policy.serialize(), sort_keys=True)
        with self._cx_lock, self._cx:
            row = self._cx.execute(
                "SELECT body_json FROM purify_policies WHERE policy_tag = ?",
                (policy.policy_tag,),
            ).fetchone()
            if row is not None:
                if str(row["body_json"]) != canonical:
                    raise PublishedPolicyImmutableError(
                        f"Published policy {policy.policy_tag!r} is immutable; "
                        "publish the revised rule under a new policy_tag instead of rewriting it."
                    )
                # Identical re-publication: keep the original saved_at and body.
                return policy
            self._cx.execute(
                "INSERT INTO purify_policies (policy_tag, body_json, saved_at) VALUES (?, ?, ?)",
                (policy.policy_tag, canonical, ts),
            )
            self._cx.execute(
                "UPDATE registry_state SET current_policy_tag = ? WHERE slot = 1",
                (policy.policy_tag,),
            )
            self._record_event("policy_upserted", policy.policy_tag, 0, {"policy_tag": policy.policy_tag})
        return policy

    def load_policy(self, policy_tag: str) -> PurifyPolicy:
        with self._cx_lock:
            row = self._cx.execute(
                "SELECT body_json FROM purify_policies WHERE policy_tag = ?", (policy_tag,)
            ).fetchone()
        if row is None:
            raise PolicyAbsentError(f"Purification policy absent: {policy_tag}")
        return PurifyPolicy.deserialize(json.loads(row["body_json"]))

    def policy_tags(self) -> list[str]:
        with self._cx_lock:
            rows = self._cx.execute(
                "SELECT policy_tag FROM purify_policies ORDER BY policy_tag ASC"
            ).fetchall()
        return [str(r["policy_tag"]) for r in rows]

    def state_head(self) -> tuple[int, int, str]:
        with self._cx_lock:
            row = self._cx.execute(
                "SELECT version_no, latest_watermark_id, current_policy_tag FROM registry_state WHERE slot = 1"
            ).fetchone()
        return int(row["version_no"]), int(row["latest_watermark_id"]), str(row["current_policy_tag"])

    def policy_state_head(self, policy_tag: str) -> tuple[int, int]:
        """Return ``(optimistic_version, latest_watermark_id)`` for one rule set."""
        with self._cx_lock:
            row = self._cx.execute(
                "SELECT version_no, latest_watermark_id FROM policy_state WHERE policy_tag = ?",
                (policy_tag,),
            ).fetchone()
            if row is None:
                return 0, 0
            return int(row["version_no"]), int(row["latest_watermark_id"])

    def find_replay(self, replay_key: str) -> ReplayReceipt | None:
        with self._cx_lock:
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

    def watermark_by_id(self, watermark_id: int) -> CellWatermark | None:
        with self._cx_lock:
            row = self._cx.execute(
                "SELECT * FROM cell_watermarks WHERE watermark_id = ?", (int(watermark_id),)
            ).fetchone()
        return self._to_watermark(row) if row is not None else None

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
        with self._cx_lock, self._cx:
            cur_v, _ = self._ensure_policy_state_locked(policy_tag, ts)
            if cur_v != expected_version:
                raise ConcurrentVersionError(
                    f"Policy version conflict for {policy_tag!r}: expected {expected_version}, stored {cur_v}"
                )
            next_v = cur_v + 1
            wid = self._insert_watermark_locked(
                policy_tag=policy_tag,
                version_no=next_v,
                slopes=slopes,
                offset_bias=offset_bias,
                epoch_step=epoch_step,
                assay_count=assay_count,
                mean_removal_pct=mean_removal_pct,
                shift_fingerprint=shift_fingerprint,
                ts=ts,
                replay_key=replay_key,
                shift_batch_id=shift_batch_id,
                output_snapshot=output_snapshot,
                flagged_vessels=flagged_vessels,
            )
            self._upsert_policy_state_locked(policy_tag, next_v, wid, ts)
            self._bump_global_head_locked(wid, policy_tag)
            self._record_event("watermark_committed", policy_tag, wid, {"version_no": next_v})

        return CellWatermark(
            watermark_id=wid, policy_tag=policy_tag, version_no=next_v,
            slopes=tuple(float(s) for s in slopes), offset_bias=float(offset_bias),
            epoch_step=int(epoch_step), assay_count=int(assay_count),
            mean_removal_pct=float(mean_removal_pct), shift_fingerprint=shift_fingerprint,
            committed_at=ts,
        )

    def current_watermark(self, policy_tag: str | None = None) -> CellWatermark | None:
        with self._cx_lock:
            if policy_tag:
                row = self._cx.execute(
                    "SELECT * FROM cell_watermarks WHERE policy_tag = ? AND superseded = 0 "
                    "ORDER BY watermark_id DESC LIMIT 1",
                    (policy_tag,),
                ).fetchone()
            else:
                row = self._cx.execute(
                    "SELECT * FROM cell_watermarks WHERE superseded = 0 ORDER BY watermark_id DESC LIMIT 1"
                ).fetchone()
            return self._to_watermark(row) if row is not None else None

    def all_watermarks(self) -> list[CellWatermark]:
        with self._cx_lock:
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
        policy_tag: str | None = None,
    ) -> CellWatermark | None:
        """Rewind a watermark lineage.

        When ``policy_tag`` is supplied the rollback is strictly scoped to that
        rule set: only its own future checkpoints, redissolution markers and
        replay receipts are removed. Other rules' watermarks and markers are
        preserved even when their autoincrement ids interleave.

        With ``policy_tag=None`` the legacy global rollback semantics are kept
        (all rows newer than the target across every tag) for backward
        compatibility with the original entry-point contract.
        """
        ts = _now_iso()
        with self._cx_lock, self._cx:
            global_v, _, global_pol = self._state_head_locked()
            if policy_tag is not None:
                pver, _ = self._ensure_policy_state_locked(policy_tag, ts)
                if pver != expected_version:
                    raise ConcurrentVersionError(
                        f"Rewind lock conflict for policy {policy_tag!r}: "
                        f"expected {expected_version}, stored {pver}"
                    )
                target_row = self._scoped_rewind_locked(policy_tag, target_watermark_id)
                next_rev = pver + 1
                self._upsert_policy_state_locked(
                    policy_tag,
                    next_rev,
                    target_watermark_id if target_row is not None else 0,
                    ts,
                )
                self._bump_global_revision_locked(policy_tag, target_watermark_id)
                rolled_tag = policy_tag
                revision = next_rev
                scope = "policy"
            else:
                if global_v != expected_version:
                    raise ConcurrentVersionError(
                        f"Rewind lock conflict: expected {expected_version}, stored {global_v}"
                    )
                self._cx.execute(
                    "UPDATE cell_watermarks SET superseded = 1 WHERE watermark_id > ?",
                    (target_watermark_id,),
                )
                self._cx.execute(
                    "DELETE FROM flagged_cells WHERE watermark_id > ?",
                    (target_watermark_id,),
                )
                self._cx.execute(
                    "DELETE FROM replay_ledger WHERE watermark_id > ?",
                    (target_watermark_id,),
                )
                target_row = self._cx.execute(
                    "SELECT * FROM cell_watermarks WHERE watermark_id = ? AND superseded = 0",
                    (target_watermark_id,),
                ).fetchone()
                next_rev = global_v + 1
                rolled_tag = str(target_row["policy_tag"]) if target_row is not None else global_pol
                self._cx.execute(
                    "UPDATE registry_state SET version_no = ?, latest_watermark_id = ?, current_policy_tag = ? WHERE slot = 1",
                    (next_rev, target_watermark_id if target_row is not None else 0, rolled_tag),
                )
                self._upsert_policy_state_locked(
                    rolled_tag,
                    next_rev,
                    target_watermark_id if target_row is not None else 0,
                    ts,
                )
                revision = next_rev
                scope = "global"
            self._record_event(
                "watermark_rewound",
                rolled_tag,
                target_watermark_id,
                {"note": note, "version_no": revision, "scope": scope},
            )
        return self._to_watermark(target_row) if target_row is not None else None

    def replace_policy_lineage(
        self,
        *,
        policy_tag: str,
        target_watermark_id: int,
        expected_version: int | None,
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
        note: str = "late_redissolution_shard_retraction",
        decision: dict[str, Any] | None = None,
    ) -> CellWatermark:
        """Atomically replace one policy's rolled-back lineage with a recomputed commit.

        The scoped rewind and the new watermark/flag/ledger commit happen in a
        single SQLite transaction. The caller must have computed the replacement
        result before calling this method (compute is side-effect free); if this
        transaction fails every original account for the policy remains intact.
        """
        ts = _now_iso()
        with self._cx_lock, self._cx:
            pver, _ = self._ensure_policy_state_locked(policy_tag, ts)
            if expected_version is not None and pver != expected_version:
                raise ConcurrentVersionError(
                    f"Lineage replacement lock conflict for policy {policy_tag!r}: "
                    f"expected {expected_version}, stored {pver}"
                )
            # Validates the target belongs to this rule set and removes the
            # policy-scoped future lineage (checkpoints, markers, receipts).
            target_row = self._scoped_rewind_locked(policy_tag, target_watermark_id)
            next_v = pver + 1
            wid = self._insert_watermark_locked(
                policy_tag=policy_tag,
                version_no=next_v,
                slopes=slopes,
                offset_bias=offset_bias,
                epoch_step=epoch_step,
                assay_count=assay_count,
                mean_removal_pct=mean_removal_pct,
                shift_fingerprint=shift_fingerprint,
                ts=ts,
                replay_key=replay_key,
                shift_batch_id=shift_batch_id,
                output_snapshot=output_snapshot,
                flagged_vessels=flagged_vessels,
            )
            self._upsert_policy_state_locked(policy_tag, next_v, wid, ts)
            self._bump_global_head_locked(wid, policy_tag)
            self._record_event(
                "watermark_rewound",
                policy_tag,
                target_watermark_id,
                {
                    "note": note,
                    "scope": "policy",
                    "replaced_lineage": True,
                    "from_policy_version": pver,
                    "target_had_checkpoint": target_row is not None,
                    "rollback_decision": decision or {},
                },
            )
            self._record_event(
                "watermark_committed",
                policy_tag,
                wid,
                {"version_no": next_v, "retraction_replay": True},
            )

        return CellWatermark(
            watermark_id=wid, policy_tag=policy_tag, version_no=next_v,
            slopes=tuple(float(s) for s in slopes), offset_bias=float(offset_bias),
            epoch_step=int(epoch_step), assay_count=int(assay_count),
            mean_removal_pct=float(mean_removal_pct), shift_fingerprint=shift_fingerprint,
            committed_at=ts,
        )

    def record_rollback_failure(
        self,
        *,
        policy_tag: str,
        target_watermark_id: int,
        error: BaseException,
        decision: dict[str, Any] | None = None,
    ) -> None:
        """Audit a failed retraction replay without changing any watermark account."""
        try:
            with self._cx_lock, self._cx:
                self._record_event(
                    "retraction_replay_failed",
                    policy_tag,
                    int(target_watermark_id or 0),
                    {
                        "error_type": type(error).__name__,
                        "error": str(error)[:500],
                        "rollback_decision": decision or {},
                    },
                )
        except Exception:
            # Audit recording must never mask the original replay failure.
            pass

    def flagged_cell_history(self) -> list[FlaggedCellEntry]:
        with self._cx_lock:
            rows = self._cx.execute(
                "SELECT * FROM flagged_cells ORDER BY watermark_id ASC, vessel_key ASC"
            ).fetchall()
        return [
            FlaggedCellEntry(
                vessel_key=str(r["vessel_key"]), policy_tag=str(r["policy_tag"]),
                watermark_id=int(r["watermark_id"]), applied_factor=float(r["applied_factor"]),
                diagnosis=str(r["diagnosis"]),
            )
            for r in rows
        ]

    def event_history(self) -> list[PlantEventRecord]:
        with self._cx_lock:
            rows = self._cx.execute("SELECT * FROM plant_events ORDER BY event_id ASC").fetchall()
        return [
            PlantEventRecord(
                event_id=int(r["event_id"]), action=str(r["action"]), policy_tag=str(r["policy_tag"]),
                watermark_id=int(r["watermark_id"]), info=json.loads(r["info_json"]), logged_at=str(r["logged_at"]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------ internals

    def _state_head_locked(self) -> tuple[int, int, str]:
        row = self._cx.execute(
            "SELECT version_no, latest_watermark_id, current_policy_tag FROM registry_state WHERE slot = 1"
        ).fetchone()
        return int(row["version_no"]), int(row["latest_watermark_id"]), str(row["current_policy_tag"])

    def _ensure_policy_state_locked(self, policy_tag: str, ts: str) -> tuple[int, int]:
        self._cx.execute(
            "INSERT OR IGNORE INTO policy_state (policy_tag, version_no, latest_watermark_id, updated_at) "
            "VALUES (?, 0, 0, ?)",
            (policy_tag, ts),
        )
        row = self._cx.execute(
            "SELECT version_no, latest_watermark_id FROM policy_state WHERE policy_tag = ?",
            (policy_tag,),
        ).fetchone()
        return int(row["version_no"]), int(row["latest_watermark_id"])

    def _upsert_policy_state_locked(
        self, policy_tag: str, version_no: int, latest_watermark_id: int, ts: str
    ) -> None:
        self._cx.execute(
            "INSERT INTO policy_state (policy_tag, version_no, latest_watermark_id, updated_at) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(policy_tag) DO UPDATE SET version_no = excluded.version_no, "
            "latest_watermark_id = excluded.latest_watermark_id, updated_at = excluded.updated_at",
            (policy_tag, int(version_no), int(latest_watermark_id), ts),
        )

    def _bump_global_head_locked(self, watermark_id: int, policy_tag: str) -> None:
        self._cx.execute(
            "UPDATE registry_state SET version_no = version_no + 1, latest_watermark_id = ?, "
            "current_policy_tag = ? WHERE slot = 1",
            (int(watermark_id), policy_tag),
        )

    def _bump_global_revision_locked(self, policy_tag: str, latest_watermark_id: int) -> None:
        self._cx.execute(
            "UPDATE registry_state SET version_no = version_no + 1, latest_watermark_id = ?, "
            "current_policy_tag = ? WHERE slot = 1",
            (int(latest_watermark_id), policy_tag),
        )

    def _scoped_rewind_locked(self, policy_tag: str, target_watermark_id: int) -> sqlite3.Row | None:
        """Remove only ``policy_tag``'s lineage newer than the target checkpoint."""
        target_id = int(target_watermark_id)
        if target_id > 0:
            target = self._cx.execute(
                "SELECT * FROM cell_watermarks WHERE watermark_id = ? AND policy_tag = ?",
                (target_id, policy_tag),
            ).fetchone()
            if target is None:
                raise ValueError(
                    f"Rewind target watermark {target_id} does not belong to policy {policy_tag!r}"
                )
        else:
            target = None
        self._cx.execute(
            "UPDATE cell_watermarks SET superseded = 1 WHERE policy_tag = ? AND watermark_id > ?",
            (policy_tag, target_id),
        )
        self._cx.execute(
            "DELETE FROM flagged_cells WHERE policy_tag = ? AND watermark_id > ?",
            (policy_tag, target_id),
        )
        self._cx.execute(
            "DELETE FROM replay_ledger WHERE policy_tag = ? AND watermark_id > ?",
            (policy_tag, target_id),
        )
        if target_id == 0:
            return None
        return self._cx.execute(
            "SELECT * FROM cell_watermarks WHERE watermark_id = ? AND policy_tag = ? AND superseded = 0",
            (target_id, policy_tag),
        ).fetchone()

    def _insert_watermark_locked(
        self,
        *,
        policy_tag: str,
        version_no: int,
        slopes: tuple[float, ...],
        offset_bias: float,
        epoch_step: int,
        assay_count: int,
        mean_removal_pct: float,
        shift_fingerprint: str,
        ts: str,
        replay_key: str | None,
        shift_batch_id: str,
        output_snapshot: dict[str, Any] | None,
        flagged_vessels: Iterable[tuple[str, float, str]],
    ) -> int:
        cur = self._cx.execute(
            """INSERT INTO cell_watermarks (
                policy_tag, version_no, slopes_json, offset_bias, epoch_step,
                assay_count, mean_removal_pct, shift_fingerprint, committed_at, superseded
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)""",
            (
                policy_tag, int(version_no), json.dumps(list(slopes)), float(offset_bias),
                int(epoch_step), int(assay_count), float(mean_removal_pct),
                shift_fingerprint, ts,
            ),
        )
        wid = int(cur.lastrowid)
        for vkey, factor, diag in flagged_vessels:
            self._cx.execute(
                "INSERT INTO flagged_cells (vessel_key, policy_tag, watermark_id, applied_factor, diagnosis, recorded_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (vkey, policy_tag, wid, float(factor), diag, ts),
            )
        if replay_key:
            stored = {**(output_snapshot or {}), "watermark_id": wid, "version_no": version_no}
            self._cx.execute(
                "INSERT OR REPLACE INTO replay_ledger VALUES (?, ?, ?, ?, ?, ?)",
                (replay_key, shift_batch_id, policy_tag, wid, json.dumps(stored, sort_keys=True), ts),
            )
        return wid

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
