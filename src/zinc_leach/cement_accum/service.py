"""Fixed-point 10^9 micro-unit integer gradient engine with hyperbolic step decay."""

from __future__ import annotations

from fractions import Fraction
from typing import Iterable, Mapping

from zinc_leach.cell_aggregate.contracts import MICRO_SCALE, PlantReductionSummary
from zinc_leach.cement_accum.contracts import (
    CementModelSnapshot,
    CementStepSummary,
    FixedGradAccumulatorState,
    PolicySnapshotMismatchError,
)
from zinc_leach.electrowin_store.contracts import PurifyPolicy
from zinc_leach.impurity_scale.contracts import ASSAY_METRICS, ScaledBatchSlice

_GRAD_SCALE = MICRO_SCALE * 1000


def _quantize_grad(val: Fraction) -> int:
    return int(round(val * _GRAD_SCALE))


class CementGradientEngine:
    """Accumulates micro-batch gradients as exact integers for permutation invariance."""

    def __init__(
        self,
        policy: PurifyPolicy,
        snapshot: CementModelSnapshot | None = None,
    ) -> None:
        self._policy = policy
        self._dim = len(ASSAY_METRICS)
        if snapshot is None:
            self._snapshot = CementModelSnapshot(
                policy_tag=policy.policy_tag,
                slopes=tuple(0.0 for _ in range(self._dim)),
                offset_bias=0.0,
                epoch_step=0,
            )
        else:
            if snapshot.policy_tag != policy.policy_tag:
                raise PolicySnapshotMismatchError(
                    f"Snapshot policy {snapshot.policy_tag} mismatches engine policy {policy.policy_tag}"
                )
            if len(snapshot.slopes) != self._dim:
                raise ValueError(f"Expected {self._dim} slopes, got {len(snapshot.slopes)}")
            self._snapshot = snapshot

        self._grad_slopes_q = [0] * self._dim
        self._grad_bias_q = 0
        self._loss_q = 0
        self._weight_q = 0
        self._assay_count = 0
        self._batches_folded = 0

    @property
    def policy_tag(self) -> str:
        return self._policy.policy_tag

    @property
    def snapshot(self) -> CementModelSnapshot:
        return self._snapshot

    def flush_accumulators(self) -> None:
        self._grad_slopes_q = [0] * self._dim
        self._grad_bias_q = 0
        self._loss_q = 0
        self._weight_q = 0
        self._assay_count = 0
        self._batches_folded = 0

    def transition_policy(
        self,
        new_policy: PurifyPolicy,
        *,
        retain_slopes: bool = False,
    ) -> CementModelSnapshot:
        """Rebind engine to a new purification policy while purging old integer buffers."""
        self._policy = new_policy
        slopes = self._snapshot.slopes if retain_slopes else tuple(0.0 for _ in range(self._dim))
        bias = self._snapshot.offset_bias if retain_slopes else 0.0
        self._snapshot = CementModelSnapshot(
            policy_tag=new_policy.policy_tag,
            slopes=slopes,
            offset_bias=bias,
            epoch_step=0,
        )
        self.flush_accumulators()
        return self._snapshot

    def rewind_snapshot(self, clean_snapshot: CementModelSnapshot) -> None:
        """Restore committed model snapshot and purge any uncommitted dirty integer gradients."""
        if clean_snapshot.policy_tag != self._policy.policy_tag:
            raise PolicySnapshotMismatchError(
                f"Cannot rewind to policy {clean_snapshot.policy_tag} under {self._policy.policy_tag}"
            )
        self._snapshot = clean_snapshot
        self.flush_accumulators()

    def fold_batch(
        self,
        batch: ScaledBatchSlice,
        *,
        vessel_factors: Mapping[str, float] | None = None,
    ) -> FixedGradAccumulatorState:
        if batch.policy_tag != self._policy.policy_tag:
            raise PolicySnapshotMismatchError(
                f"Batch policy {batch.policy_tag} rejected by engine bound to {self._policy.policy_tag}"
            )
        factors = vessel_factors or {}
        w_fracs = [Fraction(w) for w in self._snapshot.slopes]
        b_frac = Fraction(self._snapshot.offset_bias)

        for row in batch.assays:
            if row.live_flag == 0:
                continue
            raw_f = float(factors.get(row.vessel_key, 1.0))
            if raw_f <= 0.0:
                continue
            wt_f = Fraction(raw_f)
            pred = b_frac
            x_fracs: list[Fraction] = []
            for idx in range(self._dim):
                xv = Fraction(row.scaled_vec[idx]) if row.metric_masks[idx] == 1 else Fraction(0)
                x_fracs.append(xv)
                pred += w_fracs[idx] * xv

            err = pred - Fraction(row.removal_pct)
            two_w_err = 2 * wt_f * err
            for idx in range(self._dim):
                if row.metric_masks[idx] == 1:
                    self._grad_slopes_q[idx] += _quantize_grad(two_w_err * x_fracs[idx])
            self._grad_bias_q += _quantize_grad(two_w_err)
            self._loss_q += _quantize_grad(wt_f * err * err)
            self._weight_q += int(round(wt_f * MICRO_SCALE))
            self._assay_count += 1

        self._batches_folded += 1
        return self.accumulator_state()

    def fold_all(
        self,
        batches: Iterable[ScaledBatchSlice],
        *,
        vessel_factors: Mapping[str, float] | None = None,
    ) -> FixedGradAccumulatorState:
        for slc in batches:
            self.fold_batch(slc, vessel_factors=vessel_factors)
        return self.accumulator_state()

    def accumulator_state(self) -> FixedGradAccumulatorState:
        return FixedGradAccumulatorState(
            policy_tag=self._policy.policy_tag,
            assay_count=self._assay_count,
            batches_folded=self._batches_folded,
            weight_sum_micro=self._weight_q,
            grad_slopes_micro=tuple(self._grad_slopes_q),
            grad_bias_micro=self._grad_bias_q,
            loss_sum_micro=self._loss_q,
        )

    def hyperbolic_eta(self, epoch_step: int | None = None) -> float:
        ep = self._snapshot.epoch_step if epoch_step is None else epoch_step
        return self._policy.eta_zero / (1.0 + self._policy.decay_beta * ep)

    def commit_step(self, reduction: PlantReductionSummary | None = None) -> CementStepSummary:
        if reduction is not None and reduction.policy_tag != self._policy.policy_tag:
            raise PolicySnapshotMismatchError(
                f"Reduction policy {reduction.policy_tag} mismatches {self._policy.policy_tag}"
            )
        before = self._snapshot
        eta = self.hyperbolic_eta(before.epoch_step)

        if self._assay_count == 0 or self._weight_q <= 0:
            self.flush_accumulators()
            return CementStepSummary(
                policy_tag=self._policy.policy_tag,
                before_snapshot=before,
                after_snapshot=before,
                effective_eta=eta,
                mean_grad_slopes=tuple(0.0 for _ in range(self._dim)),
                mean_grad_bias=0.0,
                weighted_mse=0.0,
                assay_count=0,
                total_weight=0.0,
            )

        wt_total = Fraction(self._weight_q, MICRO_SCALE)
        eta_f = Fraction(eta)
        reg_f = Fraction(self._policy.reg_alpha)

        mean_gs: list[float] = []
        new_slopes: list[float] = []
        for idx in range(self._dim):
            g_raw = Fraction(self._grad_slopes_q[idx], _GRAD_SCALE) / wt_total
            w_old = Fraction(before.slopes[idx])
            g_reg = g_raw + reg_f * w_old
            mean_gs.append(float(g_reg))
            new_slopes.append(float(w_old - eta_f * g_reg))

        g_bias = Fraction(self._grad_bias_q, _GRAD_SCALE) / wt_total
        new_bias = float(Fraction(before.offset_bias) - eta_f * g_bias)
        mse = float(Fraction(self._loss_q, _GRAD_SCALE) / wt_total)

        after = CementModelSnapshot(
            policy_tag=self._policy.policy_tag,
            slopes=tuple(new_slopes),
            offset_bias=new_bias,
            epoch_step=before.epoch_step + 1,
        )
        summary = CementStepSummary(
            policy_tag=self._policy.policy_tag,
            before_snapshot=before,
            after_snapshot=after,
            effective_eta=eta,
            mean_grad_slopes=tuple(mean_gs),
            mean_grad_bias=float(g_bias),
            weighted_mse=mse,
            assay_count=self._assay_count,
            total_weight=float(wt_total),
        )
        self._snapshot = after
        self.flush_accumulators()
        return summary
