"""Five-mode fixed-point equivalence verifier, purity reconciliation, and O(N) benchmark."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from zinc_leach.cell_aggregate.service import FixedPointCellAggregator
from zinc_leach.cement_accum.contracts import CementModelSnapshot, CementStepSummary
from zinc_leach.cement_accum.service import CementGradientEngine
from zinc_leach.electrowin_store.contracts import PurifyPolicy
from zinc_leach.impurity_scale.contracts import ScaledBatchSlice
from zinc_leach.impurity_scale.service import ImpurityScaler
from zinc_leach.leach_intake.contracts import LeachAssay
from zinc_leach.leach_intake.service import LeachIntakeRouter
from zinc_leach.purity_reconcile.contracts import (
    EquivalenceMatrixReport,
    ExecutionModeSnapshot,
    LinearBenchResult,
    PurityDeltaReport,
)
from zinc_leach.residue_gate.contracts import ResidueGateDecision
from zinc_leach.residue_gate.service import ResidueSafetyGate


class PurityReconciler:
    """Validates five-mode equivalence, removal accuracy deltas, and linear throughput."""

    def __init__(self, policy: PurifyPolicy) -> None:
        self._policy = policy

    def check_five_modes(
        self,
        assays: Sequence[LeachAssay],
        *,
        initial_snapshot: CementModelSnapshot | None = None,
        micro_limit: int = 3,
        seed: int = 1306,
        tol: float = 1e-12,
    ) -> EquivalenceMatrixReport:
        base_rows = list(assays)
        shuffled = list(base_rows)
        random.Random(seed).shuffle(shuffled)
        padded = LeachIntakeRouter(self._policy).inject_offline_padding(base_rows, extra_slots=max(3, micro_limit))

        matrix = (
            ("single_assay", base_rows, 1),
            ("micro_slice", base_rows, micro_limit),
            ("full_shift", base_rows, max(1, len(base_rows))),
            ("permuted_shift", shuffled, micro_limit),
            ("offline_padded", padded, micro_limit),
        )
        snaps = tuple(
            self._run_mode(label, rows, lim, initial_snapshot)
            for label, rows, lim in matrix
        )
        ref = snaps[0]
        mean_gap = 0.0
        var_gap = 0.0
        slope_gap = 0.0
        bias_gap = 0.0
        same_counts = True

        for cur in snaps[1:]:
            if cur.live_assays != ref.live_assays:
                same_counts = False
            mean_gap = max(mean_gap, abs(cur.mean_removal_pct - ref.mean_removal_pct))
            var_gap = max(var_gap, abs(cur.variance_removal_pct - ref.variance_removal_pct))
            bias_gap = max(bias_gap, abs(cur.offset_bias - ref.offset_bias))
            for a, b in zip(ref.slopes, cur.slopes):
                slope_gap = max(slope_gap, abs(b - a))

        eq = (
            same_counts
            and mean_gap <= tol
            and var_gap <= tol
            and slope_gap <= tol
            and bias_gap <= tol
        )
        return EquivalenceMatrixReport(
            policy_tag=self._policy.policy_tag,
            tol=tol,
            equivalent=eq,
            max_mean_gap=mean_gap,
            max_var_gap=var_gap,
            max_slope_gap=slope_gap,
            max_bias_gap=bias_gap,
            snapshots=snaps,
        )

    def reconcile_purity_delta(
        self,
        batches: Sequence[ScaledBatchSlice],
        gate_decision: ResidueGateDecision,
        step_summary: CementStepSummary,
    ) -> PurityDeltaReport:
        live = 0
        obs_total = 0.0
        pre_abs = 0.0
        post_abs = 0.0
        for slc in batches:
            for item in slc.assays:
                if item.live_flag == 0:
                    continue
                live += 1
                obs_total += item.removal_pct
                p_before = step_summary.before_snapshot.estimate_removal(item.scaled_vec, item.metric_masks)
                p_after = step_summary.after_snapshot.estimate_removal(item.scaled_vec, item.metric_masks)
                pre_abs += abs(p_before - item.removal_pct)
                post_abs += abs(p_after - item.removal_pct)

        mean_obs = obs_total / live if live > 0 else 0.0
        pre_mae = pre_abs / live if live > 0 else 0.0
        post_mae = post_abs / live if live > 0 else 0.0
        return PurityDeltaReport(
            policy_tag=self._policy.policy_tag,
            live_assays=live,
            mean_removal_pct=mean_obs,
            pre_mae=pre_mae,
            post_mae=post_mae,
            error_reduced=post_mae <= pre_mae + 1e-12,
            flagged_vessels=gate_decision.flagged_vessels,
            high_cobalt_vessels=gate_decision.high_cobalt_vessels,
        )

    def measure_linear_benchmark(
        self,
        *,
        items: int = 320,
        batches: int = 8,
        seed: int = 1306,
    ) -> LinearBenchResult:
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive")
        synth = self._build_synthetic_assays(items, seed=seed)
        per_run = max(1, math.ceil(items / batches))

        tracemalloc.start()
        t_begin = time.perf_counter()
        latencies: list[float] = []
        for idx in range(0, len(synth), per_run):
            seg = synth[idx : idx + per_run]
            t0 = time.perf_counter()
            self._run_mode(f"b-{idx}", seg, max(1, len(seg) // 4), None)
            latencies.append((time.perf_counter() - t0) * 1000.0)
        wall_s = max(1e-9, time.perf_counter() - t_begin)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies.sort()
        p95_idx = min(len(latencies) - 1, max(0, int(math.ceil(0.95 * len(latencies))) - 1))
        return LinearBenchResult(
            items=len(synth),
            batches=len(latencies),
            wall_ms=wall_s * 1000.0,
            assays_per_sec=len(synth) / wall_s,
            p95_batch_ms=latencies[p95_idx],
            peak_mem_kb=peak_bytes / 1024.0,
        )

    def _run_mode(
        self,
        label: str,
        assays: Sequence[LeachAssay],
        batch_limit: int,
        initial_snapshot: CementModelSnapshot | None,
    ) -> ExecutionModeSnapshot:
        intake = LeachIntakeRouter(self._policy).route_assays(assays, batch_limit=batch_limit)
        scaled = ImpurityScaler(self._policy).scale_all(intake.batches)
        reduced = FixedPointCellAggregator(self._policy.policy_tag).aggregate_batches(scaled)
        decision = ResidueSafetyGate(self._policy).evaluate_vessels(reduced)
        engine = CementGradientEngine(self._policy, snapshot=initial_snapshot)
        engine.fold_all(scaled, vessel_factors=decision.factor_map())
        step = engine.commit_step(reduced)
        return ExecutionModeSnapshot(
            label=label,
            live_assays=reduced.live_assays,
            mean_removal_pct=reduced.mean_removal_pct,
            variance_removal_pct=reduced.variance_removal_pct,
            slopes=step.after_snapshot.slopes,
            offset_bias=step.after_snapshot.offset_bias,
            weighted_mse=step.weighted_mse,
            flagged_vessels=decision.flagged_vessels,
        )

    def _build_synthetic_assays(self, count: int, *, seed: int) -> list[LeachAssay]:
        rng = random.Random(seed)
        span = max(1, self._policy.window_close_ts - self._policy.window_open_ts)
        rows: list[LeachAssay] = []
        for idx in range(count):
            stage = (idx % 3) + 1
            vessel = f"CELL-{stage}{chr(65 + (idx % 4))}"
            dust = 3.7 + rng.uniform(0.0, 1.5)
            temp = 74.0 + rng.uniform(0.0, 9.0)
            ph = 4.3 + rng.uniform(0.0, 0.7)
            feed = 18.0 + rng.uniform(0.0, 26.0)
            rem = 89.0 + 1.8 * (dust - 4.0) + 0.35 * (temp - 76.0) - 2.1 * (ph - 4.6) + rng.uniform(-0.5, 0.5)
            rows.append(
                LeachAssay(
                    assay_id=f"syn-{idx:05d}",
                    stage_no=stage,
                    vessel_tag=vessel,
                    captured_ts=self._policy.window_open_ts + (idx * 83) % span,
                    zinc_dust_g_l=dust,
                    cell_temp_c=temp,
                    ph_acidity=ph,
                    feed_co_ni_mg_l=feed,
                    redissolve_co_mg_l=0.15 + rng.uniform(0.0, 0.25),
                    orp_mv=-540.0 + rng.uniform(-15.0, 35.0),
                    removal_pct=rem,
                    cell_offline=False,
                )
            )
        return rows
