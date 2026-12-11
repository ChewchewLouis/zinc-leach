"""Data contracts for zinc purification policies, watermarks, and replay receipts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict


class ConcurrentVersionError(RuntimeError):
    """Raised when a watermark commit or rollback fails optimistic lock validation."""


class PublishedPolicyImmutableError(RuntimeError, ValueError):
    """Raised when an already published ``policy_tag`` is re-submitted with a different body.

    Published purification rule versions are append-only audit records: changing a rule
    requires publishing a new ``policy_tag`` rather than rewriting the existing one.
    """


class PolicyAbsentError(KeyError):
    """Raised when a referenced purification policy tag does not exist."""


class AssayNormSpec(TypedDict):
    ref: float
    span: float
    null_marker: float


@dataclass(kw_only=True)
class PurifyPolicy:
    """Versioned zinc purification process rule and threshold bundle."""

    policy_tag: str
    window_open_ts: int
    window_close_ts: int
    assay_norms: dict[str, AssayNormSpec]
    eta_zero: float
    decay_beta: float
    reg_alpha: float
    redissolve_co_limit: float
    orp_redissolve_ceiling: float
    high_cobalt_feed_threshold: float
    flagged_cell_weight_min: float

    def serialize(self) -> dict[str, Any]:
        return {
            "policy_tag": self.policy_tag,
            "window_open_ts": self.window_open_ts,
            "window_close_ts": self.window_close_ts,
            "assay_norms": self.assay_norms,
            "eta_zero": self.eta_zero,
            "decay_beta": self.decay_beta,
            "reg_alpha": self.reg_alpha,
            "redissolve_co_limit": self.redissolve_co_limit,
            "orp_redissolve_ceiling": self.orp_redissolve_ceiling,
            "high_cobalt_feed_threshold": self.high_cobalt_feed_threshold,
            "flagged_cell_weight_min": self.flagged_cell_weight_min,
        }

    @classmethod
    def deserialize(cls, obj: dict[str, Any]) -> PurifyPolicy:
        norms: dict[str, AssayNormSpec] = {}
        for metric, spec in obj["assay_norms"].items():
            norms[str(metric)] = {
                "ref": float(spec["ref"]),
                "span": float(spec["span"]),
                "null_marker": float(spec["null_marker"]),
            }
        return cls(
            policy_tag=str(obj["policy_tag"]),
            window_open_ts=int(obj["window_open_ts"]),
            window_close_ts=int(obj["window_close_ts"]),
            assay_norms=norms,
            eta_zero=float(obj["eta_zero"]),
            decay_beta=float(obj["decay_beta"]),
            reg_alpha=float(obj["reg_alpha"]),
            redissolve_co_limit=float(obj["redissolve_co_limit"]),
            orp_redissolve_ceiling=float(obj["orp_redissolve_ceiling"]),
            high_cobalt_feed_threshold=float(obj["high_cobalt_feed_threshold"]),
            flagged_cell_weight_min=float(obj["flagged_cell_weight_min"]),
        )


@dataclass(kw_only=True)
class CellWatermark:
    """Committed purification model checkpoint watermark."""

    watermark_id: int
    policy_tag: str
    version_no: int
    slopes: tuple[float, ...]
    offset_bias: float
    epoch_step: int
    assay_count: int
    mean_removal_pct: float
    shift_fingerprint: str
    committed_at: str


@dataclass(kw_only=True)
class ReplayReceipt:
    """Persisted idempotency receipt preventing double-counted shift updates."""

    replay_key: str
    shift_batch_id: str
    policy_tag: str
    watermark_id: int
    cached_output: dict[str, Any]


@dataclass(kw_only=True)
class FlaggedCellEntry:
    """Persisted redissolution alert attached to a committed watermark."""

    vessel_key: str
    policy_tag: str
    watermark_id: int
    applied_factor: float
    diagnosis: str


@dataclass(kw_only=True)
class PlantEventRecord:
    """Audit trail record for policy changes, commits, and retractions."""

    event_id: int
    action: str
    policy_tag: str
    watermark_id: int
    info: dict[str, Any]
    logged_at: str
