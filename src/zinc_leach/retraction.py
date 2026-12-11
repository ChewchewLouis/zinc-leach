"""Rollback timing coordination for policy-scoped retractions under parallel batches.

The store now isolates watermarks, redissolution markers and replay ledgers by
``policy_tag``, so a single-rule rollback never touches another rule's accounts.
This module decides *when* that scoped rollback may commit:

* ``immediate`` -- the target rule has no in-flight batch execution, so rolling
  back now cannot interrupt a running batch and the wrong reconciliation is
  corrected immediately.
* ``deferred`` -- one or more batches for the same rule are still in flight.
  Committing the rollback immediately would either yank the lineage the running
  batch computed from (its optimistic commit would fail) or let it commit onto
  the rewound lineage. The retraction therefore waits for those batches to drain
  within a bounded budget and then performs the compute-first atomic replacement.
  If the drain budget expires the rollback is aborted before any account is
  mutated, so the original ledger stays intact and the caller can retry.

Every decision carries a human-readable ``reason`` (also persisted in the plant
event audit trail) so the system can explain its timing choice.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Iterator

ROLLBACK_IMMEDIATE = "immediate"
ROLLBACK_DEFERRED = "deferred"
ROLLBACK_DEFERRED_DRAINED = "deferred_drained"


class RollbackDrainTimeoutError(RuntimeError):
    """Raised when in-flight batches do not drain before the rollback budget elapses."""


@dataclass(frozen=True, kw_only=True)
class RollbackTimingDecision:
    """The system's rollback timing choice for one policy-scoped retraction."""

    policy_tag: str
    action: str
    reason: str
    in_flight_batches: int
    decided_at_iso: str
    drain_timeout_s: float
    waited_ms: float = 0.0
    finalized_action: str | None = None

    def with_drain_result(self, *, waited_ms: float, drained: bool) -> "RollbackTimingDecision":
        if not drained:
            return replace(self, waited_ms=round(waited_ms, 3))
        return replace(
            self,
            waited_ms=round(waited_ms, 3),
            finalized_action=ROLLBACK_DEFERRED_DRAINED,
            reason=(
                f"{self.reason} 已等待在途批次排空（{waited_ms:.1f} ms），"
                "随后在单一事务内完成单套回退与重算提交；其余规则的水位与返溶标记不受影响。"
            ),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "policy_tag": self.policy_tag,
            "action": self.action,
            "finalized_action": self.finalized_action or self.action,
            "in_flight_batches": self.in_flight_batches,
            "reason": self.reason,
            "decided_at_iso": self.decided_at_iso,
            "drain_timeout_s": self.drain_timeout_s,
            "waited_ms": round(self.waited_ms, 3),
        }


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class InFlightBatchTracker:
    """Thread-safe per-policy counter of batch executions currently in flight."""

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.Lock())
        self._in_flight: dict[str, int] = {}

    @contextmanager
    def slot(self, policy_tag: str) -> Iterator[None]:
        """Mark one ``execute_shift_batch`` call for ``policy_tag`` as in flight."""
        with self._condition:
            self._in_flight[policy_tag] = self._in_flight.get(policy_tag, 0) + 1
        try:
            yield
        finally:
            with self._condition:
                remaining = self._in_flight.get(policy_tag, 1) - 1
                if remaining <= 0:
                    self._in_flight.pop(policy_tag, None)
                else:
                    self._in_flight[policy_tag] = remaining
                self._condition.notify_all()

    def count(self, policy_tag: str) -> int:
        with self._condition:
            return self._in_flight.get(policy_tag, 0)

    def snapshot(self) -> dict[str, int]:
        with self._condition:
            return dict(self._in_flight)

    def wait_drained(self, policy_tag: str, timeout_s: float) -> bool:
        """Block until the policy has no in-flight batches or ``timeout_s`` elapses."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._condition:
            if self._in_flight.get(policy_tag, 0) == 0:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._condition.wait(timeout=remaining)
            return self._in_flight.get(policy_tag, 0) == 0


class RollbackScheduler:
    """Chooses immediate vs deferred rollback timing from in-flight batch state."""

    def __init__(
        self,
        tracker: InFlightBatchTracker | None = None,
        *,
        drain_timeout_s: float = 10.0,
    ) -> None:
        self._tracker = tracker or InFlightBatchTracker()
        self._drain_timeout_s = float(drain_timeout_s)

    @property
    def tracker(self) -> InFlightBatchTracker:
        return self._tracker

    @property
    def drain_timeout_s(self) -> float:
        return self._drain_timeout_s

    def decide(self, policy_tag: str) -> RollbackTimingDecision:
        in_flight = self._tracker.count(policy_tag)
        if in_flight == 0:
            return RollbackTimingDecision(
                policy_tag=policy_tag,
                action=ROLLBACK_IMMEDIATE,
                in_flight_batches=0,
                decided_at_iso=_now_iso(),
                drain_timeout_s=self._drain_timeout_s,
                reason=(
                    f"规则 {policy_tag} 当前无在途批次：立即执行单套回退不会打断任何批次，"
                    "可在重算成功后于同一事务内替换该规则谱系，错账即时更正，且不触及其他规则的水位与返溶标记。"
                ),
            )
        return RollbackTimingDecision(
            policy_tag=policy_tag,
            action=ROLLBACK_DEFERRED,
            in_flight_batches=in_flight,
            decided_at_iso=_now_iso(),
            drain_timeout_s=self._drain_timeout_s,
            reason=(
                f"规则 {policy_tag} 有 {in_flight} 个在途批次：立即回退会打断在途批次"
                "（使其基于旧水位的乐观锁提交失败）或让其提交到已回退谱系之上，"
                f"故延后至在途批次排空（上限 {self._drain_timeout_s:.1f}s）后再原子回退重算；"
                "超时则中止且不改动原版账。"
            ),
        )
