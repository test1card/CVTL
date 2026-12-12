"""M6 — Paired Speed–Accuracy Benchmark Runner for OED2.

Compares all load strategies across TWO tracks on identical paired scenarios from
`make_benchmark_scenarios()`:
  Track A (Shared M2 Bayesian Estimator — isolates load program & adaptive replanning):
    - `B0_stationary_with_m2_bayes`
    - `B1_free_with_m2_bayes`
    - `B2_cvtl_with_m2_bayes`
    - `B2_preopt` (strong pre-optimized open-loop VirtualBody + cold shelves with the
      EXACT same M2 estimator and stopping rule as `B3_oed2`)
    - `B3_oed2` (`Oed2Planner`)
    - `B3_oed2_fixed_window` (when `--include-ablations`: OED2 with fixed 60 s window)
  Track B (Native Estimator Pipelines):
    - `B0_stationary`
    - `B1_free`
    - `B2_cvtl`
    - `B3_oed2`

Writes full reproducible artifacts into `--output <dir>`:
  `manifest.json`, `outcomes.csv`, `outcomes.json`, `pareto.json`,
  `summary.json`, `report.html`, `report.md`.

CLI:
    python -m formal.adaptive_oed.benchmark --output <dir> \
        [--mode smoke|dev|full] [--target-sd-grid 0.30,0.20,0.12] [--include-ablations]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .baselines import (
    B0StationaryController,
    B1FreeCooldownController,
    B2CvtlController,
    SnodgrassDerivController,
)
from .contracts import (
    BeliefSnapshot,
    BenchmarkOutcome,
    BenchmarkScenario,
    ControlAction,
    ControllerProtocol,
    InputEvent,
    LifecyclePhase,
    ObservationLedger,
    PlantConfig,
    PlantState,
    SettlementWitness,
    StoppingDecision,
)
from .evaluator import (
    DEFAULT_DEADLINE_MS,
    EXT_CERT_MIN_CONTINUOUS_COV_FRAC,
    EXT_CERT_MIN_LEDGER_T2_SAMPLES,
    compute_knot_mask_continuous_coverage,
    outcome_to_flat_dict,
    run_closed_loop,
    run_closed_loop_with_oracle_bound,
    run_gauge_shift_counterexample,
)
from .inference import (
    IDX_CP_SCALE,
    IDX_LN_RAD,
    N_ASSEMBLY_PARAMS,
    SIGMA_SB,
    NoiseModelConfig,
    SequentialBayesianEstimator,
    UnifiedCartridgeState,
    _forward_window_channels,
    build_prior_from_assembly,
    copper_cp_j_per_kg_k,
    predict_information_gain,
    ss304_cp_j_per_kg_k,
)
from .planner import (
    B3FrozenPlanner,
    Oed2Planner,
    PlannerConfig,
    _check_block_density_and_gaps,
    _interp_q2_and_sd,
    _ou_block_diff_se_k,
    evaluate_stopping_rule,
)
from .plant import make_benchmark_scenarios
from .replay import save_trace_bundle
from .report import generate_reports
from .windows import WindowPhysicsConfig

# Methods whose open-loop control trajectory does NOT depend on `config.target_sd_w`
_NON_ADAPTIVE_TARGET_SD_METHODS: frozenset[str] = frozenset(
    {
        "B0_stationary",
        "B1_free",
        "B2_cvtl",
        "Snodgrass_deriv",
        "B0_stationary_with_m2_bayes",
        "B1_free_with_m2_bayes",
        "B2_cvtl_with_m2_bayes",
    }
)


def _init_worker() -> None:
    """Pin BLAS/OpenMP thread pools to 1 inside worker processes to prevent oversubscription."""
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


METHOD_ROLES: dict[str, str] = {
    "B0_stationary": "Native Track: classical stationary shelves + native enthalpy estimator",
    "B1_free": "Native Track: zero-heater free cooldown + native enthalpy estimator",
    "B2_cvtl": "Native Track: default CVTL VirtualBody + ColdConfirm + native estimator",
    "Snodgrass_deriv": "Native Track: Snodgrass (2024) continuous derivative virtual-mass + native estimator",
    "B0_stationary_with_m2_bayes": "Shared-M2 Track / Ablation: stationary shelves + M2 Bayes estimator",
    "B1_free_with_m2_bayes": "Shared-M2 Track / Ablation: free cooldown + M2 Bayes estimator",
    "B2_cvtl_with_m2_bayes": "Shared-M2 Track / Ablation: default CVTL VirtualBody + M2 Bayes estimator",
    "Snodgrass_deriv_with_m2_bayes": "Shared-M2 Track: Snodgrass (2024) continuous derivative + M2 Bayes + B3 stopping rule",
    "B2_preopt": "Shared-M2 Track: pre-optimized open-loop VirtualBody + M2 Bayes + B3 stopping rule",
    "B3_frozen": "Shared-M2 Ablation: OED2 continuous planner with frozen prior belief (isolates online posterior adaptation)",
    "B3_oed2_fixed_window": "Ablation: OED2 planner + M2 Bayes + fixed 60 s window (no adaptive windows)",
    "B3_oed2": "Full OED2 (joint_assembly_adaptive_oed2): joint inference + adaptive window & heating",
    "fixed_assembly_prior": "Addendum Track 1: frozen assembly prior (retaining prior SD in Q2 bands) + fixed program",
    "joint_assembly_fixed_prog": "Addendum Track 2: joint assembly + Q2 inference on same fixed program",
    "joint_assembly_adaptive_oed2": "Addendum Track 3: joint assembly + Q2 inference + adaptive OED2 (B3_oed2)",
    "oracle_known_assembly": "Addendum Track 4 (EVALUATOR-ONLY DIAGNOSTIC): exact assembly upper bound, never in policy",
}


class FrozenAssemblyPriorEstimator:
    """Estimator freezing assembly parameters at prior while propagating prior uncertainty into Q2 bands.

    Used strictly for Addendum Track 1 (`fixed_assembly_prior`): uses the exact same multi-node
    observation channels (`_forward_window_channels` + `UnifiedCartridgeState`) as Track 2
    (`joint_assembly_fixed_prog`), never collapses assembly uncertainty by plugging in point
    nominals, and computes exact marginalized Q2 covariance:
        Sigma_{Q,frozen} = P_Q^{-1} + S_{Q,eta} Sigma_{eta,0} S_{Q,eta}^T.
    """

    def __init__(self, config: PlantConfig) -> None:
        self._config = config
        self._inner = SequentialBayesianEstimator(
            config,
            prior=build_prior_from_assembly(config.assembly_prior),
            noise=NoiseModelConfig(target_window_span_k=config.target_resolution_k),
        )
        self._last_n_windows: int = 0
        self._cov_frozen: np.ndarray = self._inner.prior.cov.copy()
        self._cached_snap: BeliefSnapshot = self._build_frozen_snapshot(self._inner.snapshot())

    def reset(self, config: PlantConfig | None = None) -> None:
        if config is not None:
            self._config = config
        self._inner = SequentialBayesianEstimator(
            self._config,
            prior=build_prior_from_assembly(self._config.assembly_prior),
            noise=NoiseModelConfig(target_window_span_k=self._config.target_resolution_k),
        )
        self._last_n_windows = 0
        self._cov_frozen = self._inner.prior.cov.copy()
        self._cached_snap = self._build_frozen_snapshot(self._inner.snapshot())

    @property
    def prior(self):
        return self._inner.prior

    @property
    def noise(self):
        return self._inner.noise

    @property
    def windows(self):
        return self._inner.windows

    @property
    def posterior_cov(self) -> np.ndarray:
        return self._cov_frozen.copy()

    def snapshot(self) -> BeliefSnapshot:
        return self._cached_snap

    def _build_frozen_snapshot(self, base_snap: BeliefSnapshot) -> BeliefSnapshot:
        prior = self._inner.prior
        n_q2 = prior.n_knots
        dim = prior.dim
        windows = self._inner.windows

        if not windows:
            self._cov_frozen = prior.cov.copy()
            return base_snap

        sigma_q0 = prior.cov[:n_q2, :n_q2]
        sigma_eta0 = prior.cov[n_q2:, n_q2:]
        prec_q0 = np.linalg.inv(sigma_q0)
        theta0 = prior.mean.copy()
        sigma_th0 = float(self._config.assembly_prior.initial_heater_temp_sd_k)
        cart_state = UnifiedCartridgeState()

        jq_rows: list[np.ndarray] = []
        jeta_rows: list[np.ndarray] = []
        y_tilde: list[float] = []
        for w in windows:
            channels = _forward_window_channels(
                theta0,
                w,
                n_q2,
                cart_state,
                sigma_th0_k=sigma_th0,
            )
            for _tag, y_obs, y_pred, jac, var_ind, var_corr in channels:
                sig = math.sqrt(max(float(var_ind) + float(var_corr), 1e-8))
                jq_rows.append(jac[:n_q2] / sig)
                jeta_rows.append(jac[n_q2:] / sig)
                y_tilde.append((float(y_obs) - float(y_pred)) / sig)

        if not jq_rows:
            self._cov_frozen = prior.cov.copy()
            return base_snap

        jq = np.vstack(jq_rows)
        jeta = np.vstack(jeta_rows)
        yt = np.asarray(y_tilde, dtype=np.float64)

        prec_q = prec_q0 + jq.T @ jq
        cov_q_cond = np.linalg.inv(prec_q)
        delta_q = cov_q_cond @ (jq.T @ yt)
        q2_mean_vec = theta0[:n_q2] + delta_q

        # Exact propagation of frozen assembly prior uncertainty Sigma_{eta,0} into Q2
        s_q_eta = -cov_q_cond @ (jq.T @ jeta)
        cov_q_marg = cov_q_cond + s_q_eta @ sigma_eta0 @ s_q_eta.T
        cov_q_marg = 0.5 * (cov_q_marg + cov_q_marg.T)

        cov_full = np.zeros((dim, dim), dtype=np.float64)
        cov_full[:n_q2, :n_q2] = cov_q_marg
        cov_full[n_q2:, n_q2:] = sigma_eta0
        cov_cross = s_q_eta @ sigma_eta0
        cov_full[:n_q2, n_q2:] = cov_cross
        cov_full[n_q2:, :n_q2] = cov_cross.T
        self._cov_frozen = 0.5 * (cov_full + cov_full.T)

        raw_sd = np.sqrt(np.maximum(np.diag(cov_q_marg), 1e-12))
        q2_sd = tuple(
            float(raw_sd[i]) if base_snap.visited_mask[i] else float(max(raw_sd[i], prior.q2_prior_sd[i]))
            for i in range(n_q2)
        )
        return replace(
            base_snap,
            q2_mean_w=tuple(float(x) for x in q2_mean_vec),
            q2_sd_w=q2_sd,
            background_mean_w=float(theta0[n_q2]),
            background_sd_w=float(math.sqrt(max(sigma_eta0[0, 0], 1e-12))),
        )

    def update(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> BeliefSnapshot:
        base_snap = self._inner.update(state, new_events, ledger)
        if len(self._inner.windows) != self._last_n_windows:
            self._last_n_windows = len(self._inner.windows)
            self._cached_snap = self._build_frozen_snapshot(base_snap)
        elif new_events:
            self._cached_snap = replace(
                self._cached_snap,
                now_s=base_snap.now_s,
                unique_conversions=base_snap.unique_conversions,
                visited_mask=base_snap.visited_mask,
            )
        return self._cached_snap


def _is_comparator_thermal_trip(state: PlantState, config: PlantConfig) -> bool:
    """True when causal heater or stage/fixture temperature reaches the hard safety trip ceiling."""
    if str(getattr(state, "actuator_mode", "TRACK")) == "TRIP":
        return True
    t_htr = state.heater_temp_est_k
    if (
        t_htr is not None
        and math.isfinite(t_htr)
        and float(t_htr) >= float(config.t_heater_max_safe_k) - 3.0
    ):
        return True
    for t_val in (
        state.t2_latest_k,
        state.tf_top_latest_k,
        state.tf_mid_latest_k,
        state.tf_bot_latest_k,
    ):
        if t_val is not None and math.isfinite(t_val) and float(t_val) >= float(config.t_max_safe_k):
            return True
    return False


class _TerminalZeroLoadSettleFSM:
    """Shared terminal smooth ramp-down + zero-load settle tracker for comparator controllers.

    Used by `B2PreoptController` and `SnodgrassM2Controller` when `enable_terminal_settle=True`
    (e.g. Astra's Step-3 paired screen) so comparator controllers execute the exact same
    `TERMINAL_RAMP_DOWN -> ZERO_LOAD_COOLDOWN_SETTLE -> BASE_SETTLED -> RUN_COMPLETE`
    lifecycle and the exact same 60–300 s two-block 5 mK drift + correlated OU uncertainty
    + 5 mK environmental displacement verification (fail-closed on missing/stale `T_screen`/`T1`)
    as `Oed2Planner`.
    """

    def __init__(
        self,
        *,
        planner_config: PlannerConfig | None = None,
        off_threshold_w: float = 1e-6,
    ) -> None:
        self._planner_cfg = planner_config if planner_config is not None else PlannerConfig()
        self._off_threshold_w = max(float(off_threshold_w), 1e-9)
        self.reset()

    def reset(self) -> None:
        self.phase: LifecyclePhase = "PRE_ENGAGE"
        self.frozen_stopping: StoppingDecision | None = None
        self.ramp_power_w: float = 0.0
        self.zero_confirmed_at_s: float | None = None
        self._t2_raw_min_k: float = math.inf
        self._zl_t2: list[tuple[float, float]] = []
        self._zl_t1: list[tuple[float, float]] = []
        self._zl_tscr: list[tuple[float, float]] = []
        self._zl_tf_top: list[tuple[float, float]] = []
        self._zl_seen_ids: set[tuple[str, int]] = set()
        self.witness: SettlementWitness | None = None
        self.done: bool = False
        self.tripped: bool = False
        self.trip_time_s: float | None = None
        self.trip_count: int = 0

    def check_and_latch_trip(self, state: PlantState, config: PlantConfig) -> bool:
        """Check hard thermal safety trip ceiling and latch unconditionally (never unlatches)."""
        if self.tripped or _is_comparator_thermal_trip(state, config):
            if not self.tripped:
                self.trip_time_s = float(state.now_s)
            self.tripped = True
            self.trip_count += 1
            self.ramp_power_w = 0.0
            return True
        return False

    def build_trip_action(
        self,
        *,
        state: PlantState,
        ledger: ObservationLedger,
        config: PlantConfig,
        live_belief: BeliefSnapshot,
        prefix: str,
    ) -> ControlAction:
        """Emit latched `TRIP` cutoff (`0.0 W`, `actuator_mode='TRIP'`, never `target_reached`)."""
        branch_a_off = math.isfinite(state.power_a_w) and abs(float(state.power_a_w)) <= self._off_threshold_w
        branch_b_off = math.isfinite(state.power_b_w) and abs(float(state.power_b_w)) <= self._off_threshold_w
        self.witness = self._build_unresolved(
            state, ledger, branch_a_off, branch_b_off, "heater_thermal_trip_latched"
        )
        sds = [float(s) for s in live_belief.q2_sd_w]
        max_sd = max(sds) if sds else math.inf
        rms_sd = float(math.sqrt(sum(s * s for s in sds) / len(sds))) if sds else math.inf
        cov_frac = (
            float(sum(1 for v in live_belief.visited_mask if v) / len(live_belief.visited_mask))
            if live_belief.visited_mask
            else 0.0
        )
        trip_stop = StoppingDecision(
            status="incomplete",
            reason="heater_thermal_trip_latched",
            achieved_max_sd_w=max_sd,
            achieved_rms_sd_w=rms_sd,
            target_sd_w=float(config.target_sd_w),
            domain_coverage_frac=cov_frac,
            marginal_gain_w_per_hr=0.0,
        )
        self.frozen_stopping = trip_stop
        self.phase = "RUN_COMPLETE"
        self.done = True
        return ControlAction(
            power_w=0.0,
            mode="stop",
            reason=f"{prefix}_heater_thermal_trip_latched",
            menu_id="trip",
            stopping_decision=trip_stop,
            evidence_event_count=ledger.unique_count,
            actuator_mode="TRIP",
            lifecycle_phase="RUN_COMPLETE",
            settlement_witness=self.witness,
        )

    def observe_events(self, new_events: list[InputEvent]) -> None:
        """Track raw minimum `T2` throughout the run (and zero-load buffers once settled-wait starts)."""
        for ev in new_events:
            if ev.quality != "good" or not math.isfinite(ev.value):
                continue
            if ev.channel == "T2" and float(ev.value) < self._t2_raw_min_k:
                self._t2_raw_min_k = float(ev.value)
        if self.phase == "ZERO_LOAD_COOLDOWN_SETTLE":
            self._ingest_zl_events(new_events)

    def _clear_zl_buffers(self) -> None:
        self._zl_t2.clear()
        self._zl_t1.clear()
        self._zl_tscr.clear()
        self._zl_tf_top.clear()
        self._zl_seen_ids.clear()

    def _ingest_zl_events(self, new_events: list[InputEvent]) -> None:
        for ev in new_events:
            if ev.quality != "good" or not math.isfinite(ev.value) or not math.isfinite(ev.sample_time_s):
                continue
            key = (str(ev.channel), int(ev.conversion_id))
            if key in self._zl_seen_ids:
                continue
            self._zl_seen_ids.add(key)
            pair = (float(ev.sample_time_s), float(ev.value))
            if ev.channel == "T2":
                self._zl_t2.append(pair)
            elif ev.channel == "T1":
                self._zl_t1.append(pair)
            elif ev.channel == "T_screen":
                self._zl_tscr.append(pair)
            elif ev.channel == "Tf_top":
                self._zl_tf_top.append(pair)

    def observe_active(self, power_w: float) -> LifecyclePhase:
        if self.phase == "PRE_ENGAGE" and power_w >= 0.05:
            self.phase = "ACTIVE_CONTINUOUS_HEATING"
        return self.phase

    def start_terminal_ramp(
        self,
        *,
        state: PlantState,
        stopping_decision: StoppingDecision,
    ) -> None:
        if self.frozen_stopping is None:
            self.frozen_stopping = stopping_decision
        self.ramp_power_w = max(0.0, float(state.last_applied_power_w))
        branch_a_off = math.isfinite(state.power_a_w) and abs(float(state.power_a_w)) <= self._off_threshold_w
        branch_b_off = math.isfinite(state.power_b_w) and abs(float(state.power_b_w)) <= self._off_threshold_w
        if self.ramp_power_w <= self._off_threshold_w and branch_a_off and branch_b_off:
            self.ramp_power_w = 0.0
            self.phase = "ZERO_LOAD_COOLDOWN_SETTLE"
            self.zero_confirmed_at_s = float(state.now_s)
            self._clear_zl_buffers()
        else:
            self.phase = "TERMINAL_RAMP_DOWN"

    @staticmethod
    def _local_updated_capacity_j_per_k(
        temp_k: float,
        belief: BeliefSnapshot,
        config: PlantConfig,
    ) -> float:
        """Match `Oed2Planner._local_updated_capacity_j_per_k` identically."""
        s_cp = (
            max(float(belief.param_post_mean[IDX_CP_SCALE]), 0.25)
            if len(belief.param_post_mean) == N_ASSEMBLY_PARAMS
            else max(float(config.assembly_prior.cu_cp_scale_mean), 0.25)
        )
        m_s2 = (
            max(float(belief.stage2_mass_post_mean_kg), 0.02)
            if belief.stage2_mass_post_mean_kg is not None
            else max(float(config.assembly_prior.stage2_mass_cu_kg_mean), 0.02)
        )
        m_fix = max(float(config.assembly_prior.fixture_mass_cu_kg_mean), 0.05)
        cp_cu = copper_cp_j_per_kg_k(temp_k)
        cp_ss = ss304_cp_j_per_kg_k(temp_k)
        return max((s_cp * m_fix + m_s2) * cp_cu + s_cp * 0.10 * cp_ss, 0.08)

    @staticmethod
    def _recompute_terminal_stopping(
        *,
        state: PlantState,
        live_belief: BeliefSnapshot,
        config: PlantConfig,
        planner_cfg: PlannerConfig,
        estimator: Any,
    ) -> StoppingDecision:
        """Recompute post-settlement terminal stopping status on live belief (never stale pre-ramp verdict)."""
        obs_cool_rate = float(getattr(estimator, "latest_cooling_rate_k_per_s", 0.0) or 0.0)
        stop_dec = evaluate_stopping_rule(
            state=state,
            belief=live_belief,
            config=config,
            planner_cfg=planner_cfg,
            best_marginal_gain_w_per_hr=0.0,
            has_improving_action=False,
            observed_cooling_rate_k_per_s=obs_cool_rate,
        )
        if stop_dec.status == "continue":
            stop_dec = evaluate_stopping_rule(
                state=replace(state, done=True),
                belief=live_belief,
                config=config,
                planner_cfg=planner_cfg,
                best_marginal_gain_w_per_hr=0.0,
                has_improving_action=False,
                observed_cooling_rate_k_per_s=obs_cool_rate,
            )
        return stop_dec

    def step_terminal(
        self,
        *,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
        config: PlantConfig,
        live_belief: BeliefSnapshot,
        estimator: Any,
        planner_cfg: PlannerConfig | None = None,
        prefix: str,
    ) -> ControlAction:
        cfg_plan = planner_cfg if planner_cfg is not None else self._planner_cfg
        now_s = float(state.now_s)
        # 0. Hard thermal TRIP guard unconditionally overrides every terminal phase and latches
        if self.check_and_latch_trip(state, config):
            return self.build_trip_action(
                state=state,
                ledger=ledger,
                config=config,
                live_belief=live_belief,
                prefix=prefix,
            )

        branch_a_off = math.isfinite(state.power_a_w) and abs(float(state.power_a_w)) <= self._off_threshold_w
        branch_b_off = math.isfinite(state.power_b_w) and abs(float(state.power_b_w)) <= self._off_threshold_w
        both_off = branch_a_off and branch_b_off

        # 1. Explicit BASE_SETTLED -> RUN_COMPLETE transition with recomputed post-settlement verdict
        if self.phase == "BASE_SETTLED":
            stop_dec = self._recompute_terminal_stopping(
                state=state,
                live_belief=live_belief,
                config=config,
                planner_cfg=cfg_plan,
                estimator=estimator,
            )
            self.frozen_stopping = stop_dec
            self.phase = "RUN_COMPLETE"
            self.done = True
            return ControlAction(
                power_w=0.0,
                mode="stop",
                reason=(
                    f"{prefix}_run_complete:"
                    f"{self.witness.status if self.witness else 'settled'}:{stop_dec.status}"
                ),
                menu_id=f"{prefix}_run_complete",
                stopping_decision=stop_dec,
                evidence_event_count=ledger.unique_count,
                actuator_mode="TRACK",
                lifecycle_phase="RUN_COMPLETE",
                settlement_witness=self.witness,
            )

        # 2. TERMINAL_RAMP_DOWN -> smooth ramp to confirmed A/B OFF
        if self.phase == "TERMINAL_RAMP_DOWN":
            max_step = max(float(config.slew_down_w_per_s) * float(config.dt_control_s), 1e-3)
            self.ramp_power_w = max(0.0, self.ramp_power_w - 0.8 * max_step)
            if self.ramp_power_w <= self._off_threshold_w:
                self.ramp_power_w = 0.0
            if self.ramp_power_w <= self._off_threshold_w and both_off:
                self.ramp_power_w = 0.0
                self.phase = "ZERO_LOAD_COOLDOWN_SETTLE"
                self.zero_confirmed_at_s = now_s
                self._clear_zl_buffers()
                self._ingest_zl_events(new_events)
                return ControlAction(
                    power_w=0.0,
                    mode="zero_load_settle",
                    reason=f"{prefix}_zero_load_settle_entered",
                    menu_id=f"{prefix}_zero_load_settle",
                    stopping_decision=None,
                    evidence_event_count=ledger.unique_count,
                    actuator_mode="TRACK",
                    lifecycle_phase="ZERO_LOAD_COOLDOWN_SETTLE",
                )
            if state.done or now_s >= float(config.max_horizon_s) - float(config.dt_control_s):
                self.witness = self._build_unresolved(
                    state, ledger, branch_a_off, branch_b_off, "horizon_during_ramp"
                )
                stop_dec = self._recompute_terminal_stopping(
                    state=state,
                    live_belief=live_belief,
                    config=config,
                    planner_cfg=cfg_plan,
                    estimator=estimator,
                )
                self.frozen_stopping = stop_dec
                self.phase = "RUN_COMPLETE"
                self.done = True
                return ControlAction(
                    power_w=0.0,
                    mode="stop",
                    reason=f"{prefix}_unresolved_ramp:{stop_dec.status}",
                    menu_id=f"{prefix}_terminal_unresolved",
                    stopping_decision=stop_dec,
                    evidence_event_count=ledger.unique_count,
                    actuator_mode="TRACK",
                    lifecycle_phase="RUN_COMPLETE",
                    settlement_witness=self.witness,
                )
            return ControlAction(
                power_w=self.ramp_power_w,
                mode="terminal_ramp",
                reason=f"{prefix}_terminal_ramp_down",
                menu_id=f"{prefix}_terminal_ramp",
                stopping_decision=None,
                evidence_event_count=ledger.unique_count,
                actuator_mode="TRACK",
                lifecycle_phase="TERMINAL_RAMP_DOWN",
            )

        # 3. ZERO_LOAD_COOLDOWN_SETTLE -> identical 60–300 s two-block 5 mK + env displacement check
        if self.zero_confirmed_at_s is None and both_off:
            self.zero_confirmed_at_s = now_s
            self._clear_zl_buffers()
        self._ingest_zl_events(new_events)

        witness = self._evaluate_zero_load_settlement(
            state=state,
            live_belief=live_belief,
            config=config,
            estimator=estimator,
            planner_cfg=cfg_plan,
        )
        zero_dur = (
            max(0.0, now_s - self.zero_confirmed_at_s)
            if self.zero_confirmed_at_s is not None
            else 0.0
        )
        hit_cap = (
            zero_dur >= float(cfg_plan.max_settle_s)
            or state.done
            or now_s >= float(config.max_horizon_s) - float(config.dt_control_s)
        )
        if witness.settled:
            self.witness = witness
            self.phase = "BASE_SETTLED"
            return ControlAction(
                power_w=0.0,
                mode="zero_load_settle",
                reason=f"{prefix}_base_settled:{witness.reason}",
                menu_id=f"{prefix}_base_settled",
                stopping_decision=None,
                evidence_event_count=ledger.unique_count,
                actuator_mode="TRACK",
                lifecycle_phase="BASE_SETTLED",
                settlement_witness=witness,
            )

        if hit_cap:
            cap_witness = replace(
                witness,
                settled=False,
                status="unresolved_settlement",
                reason=f"settle_cap_or_horizon_reached:{witness.reason}",
            )
            self.witness = cap_witness
            stop_dec = self._recompute_terminal_stopping(
                state=state,
                live_belief=live_belief,
                config=config,
                planner_cfg=cfg_plan,
                estimator=estimator,
            )
            self.frozen_stopping = stop_dec
            self.phase = "RUN_COMPLETE"
            self.done = True
            return ControlAction(
                power_w=0.0,
                mode="stop",
                reason=f"{prefix}_unresolved_settle:{cap_witness.reason}",
                menu_id=f"{prefix}_unresolved_settle",
                stopping_decision=stop_dec,
                evidence_event_count=ledger.unique_count,
                actuator_mode="TRACK",
                lifecycle_phase="RUN_COMPLETE",
                settlement_witness=cap_witness,
            )

        return ControlAction(
            power_w=0.0,
            mode="zero_load_settle",
            reason=f"{prefix}_zero_load_settle:{witness.reason}",
            menu_id=f"{prefix}_zero_load_settle",
            stopping_decision=None,
            evidence_event_count=ledger.unique_count,
            actuator_mode="TRACK",
            lifecycle_phase="ZERO_LOAD_COOLDOWN_SETTLE",
        )

    def _evaluate_zero_load_settlement(
        self,
        *,
        state: PlantState,
        live_belief: BeliefSnapshot,
        config: PlantConfig,
        estimator: Any,
        planner_cfg: PlannerConfig,
    ) -> SettlementWitness:
        """Exact parity with `Oed2Planner._evaluate_zero_load_settlement` (60–300 s, 5 mK drift + env)."""
        zero_load_dur = (
            max(0.0, float(state.now_s) - self.zero_confirmed_at_s)
            if self.zero_confirmed_at_s is not None
            else 0.0
        )
        branch_a_off = math.isfinite(state.power_a_w) and abs(float(state.power_a_w)) <= self._off_threshold_w
        branch_b_off = math.isfinite(state.power_b_w) and abs(float(state.power_b_w)) <= self._off_threshold_w
        t_now = float(state.now_s)
        t_raw_min = float(self._t2_raw_min_k) if math.isfinite(self._t2_raw_min_k) else None
        t1_sorted = sorted(
            (
                (float(ts), float(v))
                for ts, v in self._zl_t1
                if ts <= t_now + 1e-9 and math.isfinite(ts) and math.isfinite(v)
            ),
            key=lambda p: p[0],
        )
        tscr_sorted = sorted(
            (
                (float(ts), float(v))
                for ts, v in self._zl_tscr
                if ts <= t_now + 1e-9 and math.isfinite(ts) and math.isfinite(v)
            ),
            key=lambda p: p[0],
        )
        t1_val = (
            float(np.mean([v for _, v in t1_sorted[-30:]]))
            if t1_sorted
            else (float(state.t1_latest_k) if state.t1_latest_k is not None else None)
        )
        tscr_val = (
            float(np.mean([v for _, v in tscr_sorted[-30:]]))
            if tscr_sorted
            else (float(state.t_screen_latest_k) if state.t_screen_latest_k is not None else None)
        )

        min_block_s = max(float(planner_cfg.settle_block_s), 60.0)
        max_gap_s = max(2.0, 4.0 * float(config.ls218_poll_interval_s))
        env_stale_limit_s = 60.0

        def _unresolved(
            reason: str,
            *,
            status: Literal["not_reached", "unresolved_settlement"] = "unresolved_settlement",
            t_min_init_val: float | None = None,
            t_min_sd_val: float | None = None,
            block_drift_val: float | None = None,
            drift_u95_val: float | None = None,
            env_u_val: float | None = None,
        ) -> SettlementWitness:
            return SettlementWitness(
                settled=False,
                status=status,
                t_min_initial_k=t_min_init_val,
                t_min_initial_sd_k=t_min_sd_val,
                t_raw_min_k=float(t_raw_min) if t_raw_min is not None else None,
                block_drift_k=block_drift_val,
                block_drift_upper_95_k=drift_u95_val,
                env_displacement_upper_k=env_u_val,
                zero_load_duration_s=zero_load_dur,
                branch_a_off_confirmed=branch_a_off,
                branch_b_off_confirmed=branch_b_off,
                t1_at_settle_k=t1_val,
                t_screen_at_settle_k=tscr_val,
                reason=reason,
            )

        if not (branch_a_off and branch_b_off):
            return _unresolved("branches_not_confirmed_off")

        b_eff = min(0.5 * zero_load_dur, 300.0)
        if b_eff < min_block_s - 1e-6:
            return _unresolved(
                f"insufficient_zero_load_duration:dur={zero_load_dur:.1f}s",
                status="not_reached",
            )

        b1_start = t_now - 2.0 * b_eff
        b1_end = t_now - b_eff
        b2_start = b1_end
        b2_end = t_now

        b1_raw = [
            (ts, v)
            for ts, v in self._zl_t2
            if (b1_start - 1e-9) <= ts < (b1_end - 1e-9)
        ]
        b2_raw = [
            (ts, v)
            for ts, v in self._zl_t2
            if (b2_start - 1e-9) <= ts <= (b2_end + 1e-9)
        ]
        b1_ok, b1_gap, b1_s = _check_block_density_and_gaps(
            b1_raw,
            start_s=b1_start,
            end_s=b1_end,
            max_gap_s=max_gap_s,
            min_samples=10,
        )
        b2_ok, b2_gap, b2_s = _check_block_density_and_gaps(
            b2_raw,
            start_s=b2_start,
            end_s=b2_end,
            max_gap_s=max_gap_s,
            min_samples=10,
        )
        fresh_t2 = bool(b2_s) and ((t_now - b2_s[-1][0]) <= max_gap_s + 1e-9)

        if not (b1_ok and b2_ok and fresh_t2):
            return _unresolved(
                f"t2_block_gap_or_sparsity_violation:"
                f"n1={len(b1_s)}_gap1={b1_gap:.2f}s_n2={len(b2_s)}_gap2={b2_gap:.2f}s_"
                f"max_gap={max_gap_s:.2f}s"
            )

        m1 = float(np.mean([v for _, v in b1_s]))
        m2 = float(np.mean([v for _, v in b2_s]))
        block_drift = abs(m2 - m1)
        noise = getattr(estimator, "noise", None)
        if not isinstance(noise, NoiseModelConfig):
            noise = NoiseModelConfig(target_window_span_k=config.target_resolution_k)
        se_diff, se_2b = _ou_block_diff_se_k(
            block_dur_s=b_eff,
            b1_samples=b1_s,
            b2_samples=b2_s,
            ou_k=noise.ou_k,
            ou_tau_s=noise.ou_tau_s,
            white_k=noise.white_k,
        )
        drift_u95 = block_drift + 1.6448536269514722 * se_diff
        t_min_init = 0.5 * (m1 + m2)
        t_min_sd = se_2b

        # Fail-closed environmental settlement evidence: never treat missing/stale T_screen or T1 as 0 mK
        scr_recent = sorted(
            (
                (float(ts), float(v))
                for ts, v in self._zl_tscr
                if (t_now - env_stale_limit_s - 1e-9) <= ts <= (t_now + 1e-9)
                and math.isfinite(ts)
                and math.isfinite(v)
            ),
            key=lambda p: p[0],
        )
        has_valid_tscr = (
            len(scr_recent) >= 4
            and (scr_recent[-1][0] - scr_recent[0][0]) >= 5.0
            and (t_now - scr_recent[-1][0]) <= env_stale_limit_s + 1e-9
        )

        t1_recent = sorted(
            (
                (float(ts), float(v))
                for ts, v in self._zl_t1
                if (t_now - env_stale_limit_s - 1e-9) <= ts <= (t_now + 1e-9)
                and math.isfinite(ts)
                and math.isfinite(v)
            ),
            key=lambda p: p[0],
        )
        has_valid_t1 = (
            len(t1_recent) >= 4
            and (t1_recent[-1][0] - t1_recent[0][0]) >= 5.0
            and (t_now - t1_recent[-1][0]) <= env_stale_limit_s + 1e-9
        )

        if not has_valid_tscr or not has_valid_t1:
            return _unresolved(
                "missing_environmental_settlement_evidence",
                t_min_init_val=t_min_init,
                t_min_sd_val=t_min_sd,
                block_drift_val=block_drift,
                drift_u95_val=drift_u95,
                env_u_val=None,
            )

        eps_a = (
            math.exp(float(np.clip(live_belief.param_post_mean[IDX_LN_RAD], -14.0, 0.0)))
            if len(live_belief.param_post_mean) == N_ASSEMBLY_PARAMS
            else float(config.assembly_prior.rad_eps_a_m2_mean)
        )
        dt_scr_s = scr_recent[-1][0] - scr_recent[0][0]
        scr_cool_rate = max(0.0, (scr_recent[0][1] - scr_recent[-1][1]) / dt_scr_s)
        t_scr_mean = float(np.mean([v for _, v in scr_recent]))
        dt_scr_rem = min(25.0, scr_cool_rate * 180.0)
        dq_rad_rem = eps_a * SIGMA_SB * 4.0 * (max(t_scr_mean, 20.0) ** 3) * dt_scr_rem

        dq_t1_rem = 0.0
        if has_valid_t1:
            dt_t1_s = t1_recent[-1][0] - t1_recent[0][0]
            t1_cool_rate = max(0.0, (t1_recent[0][1] - t1_recent[-1][1]) / dt_t1_s)
            dq_t1_rem = 0.002 * min(10.0, t1_cool_rate * 120.0)

        dq_tail_rem = 0.0
        tf_recent = sorted(
            (
                (float(ts), float(v))
                for ts, v in self._zl_tf_top
                if (t_now - env_stale_limit_s - 1e-9) <= ts <= (t_now + 1e-9)
                and math.isfinite(ts)
                and math.isfinite(v)
            ),
            key=lambda p: p[0],
        )
        if len(tf_recent) >= 6 and (tf_recent[-1][0] - tf_recent[0][0]) >= 10.0:
            tf_head = float(np.mean([v for _, v in tf_recent[: len(tf_recent) // 2]]))
            tf_tail = float(np.mean([v for _, v in tf_recent[len(tf_recent) // 2 :]]))
            dt_tf_s = max(0.5 * (tf_recent[-1][0] - tf_recent[0][0]), 5.0)
            tf_cool_rate = max(0.0, (tf_head - tf_tail) / dt_tf_s)
            c_fix_cold = self._local_updated_capacity_j_per_k(
                max(t_min_init, 2.5), live_belief, config
            )
            dq_tail_rem = c_fix_cold * tf_cool_rate

        q2_4p5, _ = _interp_q2_and_sd(4.5, live_belief)
        s_cold = max(
            0.5,
            max(q2_4p5 - max(live_belief.background_mean_w, 0.0), 0.5)
            / max(4.5 - t_min_init, 0.5),
        )
        env_u_k = (dq_rad_rem + dq_t1_rem + dq_tail_rem) / s_cold

        if (
            block_drift <= planner_cfg.settle_drift_tol_k
            and drift_u95 <= planner_cfg.settle_drift_tol_k
            and env_u_k <= planner_cfg.settle_env_tol_k
        ):
            return SettlementWitness(
                settled=True,
                status="settled",
                t_min_initial_k=t_min_init,
                t_min_initial_sd_k=t_min_sd,
                t_raw_min_k=float(t_raw_min) if t_raw_min is not None else None,
                block_drift_k=block_drift,
                block_drift_upper_95_k=drift_u95,
                env_displacement_upper_k=env_u_k,
                zero_load_duration_s=zero_load_dur,
                branch_a_off_confirmed=True,
                branch_b_off_confirmed=True,
                t1_at_settle_k=t1_val,
                t_screen_at_settle_k=tscr_val,
                reason=(
                    f"settled_within_bounds:drift={block_drift * 1e3:.2f}mK_"
                    f"drift_u95={drift_u95 * 1e3:.2f}mK_"
                    f"env_u={env_u_k * 1e3:.2f}mK_dur={zero_load_dur:.0f}s"
                ),
            )

        return _unresolved(
            f"bounds_exceed_tolerance:drift={block_drift * 1e3:.2f}mK_"
            f"drift_u95={drift_u95 * 1e3:.2f}mK_env_u={env_u_k * 1e3:.2f}mK",
            t_min_init_val=t_min_init,
            t_min_sd_val=t_min_sd,
            block_drift_val=block_drift,
            drift_u95_val=drift_u95,
            env_u_val=env_u_k,
        )

    def _build_unresolved(
        self,
        state: PlantState,
        ledger: ObservationLedger,
        branch_a_off: bool,
        branch_b_off: bool,
        reason: str,
    ) -> SettlementWitness:
        raw_t2 = [
            float(ev.value)
            for ev in ledger.channel_series("T2")
            if ev.quality == "good" and math.isfinite(ev.value)
        ]
        t_raw_min = float(min(raw_t2)) if raw_t2 else state.t2_latest_k
        zero_dur = (
            max(0.0, float(state.now_s) - self.zero_confirmed_at_s)
            if self.zero_confirmed_at_s is not None
            else 0.0
        )
        return SettlementWitness(
            settled=False,
            status="unresolved_settlement",
            t_min_initial_k=None,
            t_min_initial_sd_k=None,
            t_raw_min_k=t_raw_min,
            block_drift_k=None,
            block_drift_upper_95_k=None,
            env_displacement_upper_k=None,
            zero_load_duration_s=zero_dur,
            branch_a_off_confirmed=branch_a_off,
            branch_b_off_confirmed=branch_b_off,
            t1_at_settle_k=state.t1_latest_k,
            t_screen_at_settle_k=state.t_screen_latest_k,
            reason=reason,
        )


class B2PreoptController(ControllerProtocol):
    """Strong pre-optimized open-loop VirtualBody + cold shelves using B3's exact M2 estimator & stopping rule.

    Provides an honest, non-strawman open-loop control to test whether online adaptive
    OED2 replanning beats a well-tuned fixed program under the exact same estimator and
    stopping rule.
    """

    name: str = "B2_preopt"

    def __init__(
        self,
        *,
        planner_config: PlannerConfig | None = None,
        body_mass_kg: float = 0.55,
        bridge_g_w_per_k: float = 1.5,
        min_heat_capacity_j_per_k: float = 18.0,
        p_max_w: float = 24.0,
        t_engage_k: float = 160.0,
        cold_entry_k: float = 6.5,
        cold_confirm_points_w: tuple[float, ...] = (1.2, 0.0),
        freeze_assembly_prior: bool = False,
        controller_name: str | None = None,
        enable_terminal_settle: bool = False,
    ) -> None:
        self._planner_cfg = planner_config if planner_config is not None else PlannerConfig()
        self._body_mass_kg = float(body_mass_kg)
        self._bridge_g = float(bridge_g_w_per_k)
        self._min_c = float(min_heat_capacity_j_per_k)
        self._p_max_w = float(p_max_w)
        self._t_engage_k = float(t_engage_k)
        self._cold_entry_k = float(cold_entry_k)
        self._cold_confirm_points_w = cold_confirm_points_w
        self._freeze_assembly_prior = bool(freeze_assembly_prior)
        self._enable_terminal_settle = bool(enable_terminal_settle)
        self._settle_fsm = _TerminalZeroLoadSettleFSM(planner_config=self._planner_cfg)
        self.protocol_profile: str = (
            "comparator_with_terminal_settle"
            if self._enable_terminal_settle
            else "legacy_or_comparator"
        )
        if controller_name is not None:
            self.name = controller_name

        self._config = PlantConfig()
        self._estimator: Any = (
            FrozenAssemblyPriorEstimator(self._config)
            if self._freeze_assembly_prior
            else SequentialBayesianEstimator(self._config)
        )
        self._inner = B2CvtlController(
            body_mass_kg=self._body_mass_kg,
            bridge_g_w_per_k=self._bridge_g,
            min_heat_capacity_j_per_k=self._min_c,
            p_max_w=self._p_max_w,
            t_engage_k=self._t_engage_k,
            cold_entry_k=self._cold_entry_k,
            cold_confirm_points_w=self._cold_confirm_points_w,
            estimator=self._estimator,
        )
        self._last_check_s: float = -math.inf
        self._last_window_count: int = 0
        self._active_stopping: StoppingDecision | None = None
        self._stopped: bool = False

    def reset(self, config: PlantConfig) -> None:
        self._config = config
        self._estimator = (
            FrozenAssemblyPriorEstimator(config)
            if self._freeze_assembly_prior
            else SequentialBayesianEstimator(
                config,
                prior=build_prior_from_assembly(config.assembly_prior),
                noise=NoiseModelConfig(target_window_span_k=config.target_resolution_k),
            )
        )
        self._inner = B2CvtlController(
            body_mass_kg=self._body_mass_kg,
            bridge_g_w_per_k=self._bridge_g,
            min_heat_capacity_j_per_k=self._min_c,
            p_max_w=self._p_max_w,
            t_engage_k=self._t_engage_k,
            cold_entry_k=self._cold_entry_k,
            cold_confirm_points_w=self._cold_confirm_points_w,
            estimator=self._estimator,
        )
        self._inner.reset(config)
        self._last_check_s = -math.inf
        self._last_window_count = 0
        self._active_stopping = None
        self._stopped = False
        self._settle_fsm.reset()

    def belief(self) -> BeliefSnapshot:
        return self._estimator.snapshot()

    def step(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> ControlAction:
        self._settle_fsm.observe_events(new_events)
        if self._settle_fsm.check_and_latch_trip(state, self._config):
            self._estimator.update(state, new_events, ledger)
            live_belief = self._estimator.snapshot()
            trip_action = self._settle_fsm.build_trip_action(
                state=state,
                ledger=ledger,
                config=self._config,
                live_belief=live_belief,
                prefix="b2_preopt",
            )
            self._active_stopping = trip_action.stopping_decision
            self._stopped = True
            return trip_action

        if self._enable_terminal_settle and self._settle_fsm.phase in (
            "TERMINAL_RAMP_DOWN",
            "ZERO_LOAD_COOLDOWN_SETTLE",
            "BASE_SETTLED",
        ):
            self._estimator.update(state, new_events, ledger)
            live_belief = self._estimator.snapshot()
            action = self._settle_fsm.step_terminal(
                state=state,
                new_events=new_events,
                ledger=ledger,
                config=self._config,
                live_belief=live_belief,
                estimator=self._estimator,
                planner_cfg=self._planner_cfg,
                prefix="b2_preopt",
            )
            if self._settle_fsm.done:
                self._active_stopping = action.stopping_decision
                self._stopped = True
            return action

        # Advance the fixed open-loop VirtualBody + ColdConfirm program & M2 estimator
        inner_action = self._inner.step(state, new_events, ledger)
        belief = self._estimator.snapshot()
        if str(getattr(inner_action, "actuator_mode", "TRACK")) == "TRIP":
            self._settle_fsm.tripped = True
            if self._settle_fsm.trip_time_s is None:
                self._settle_fsm.trip_time_s = float(state.now_s)
            self._settle_fsm.trip_count += 1
            trip_action = self._settle_fsm.build_trip_action(
                state=state,
                ledger=ledger,
                config=self._config,
                live_belief=belief,
                prefix="b2_preopt",
            )
            self._active_stopping = trip_action.stopping_decision
            self._stopped = True
            return trip_action
        active_phase = self._settle_fsm.observe_active(inner_action.power_w)

        if self._stopped:
            return ControlAction(
                power_w=0.0,
                mode="stop",
                reason=f"b2_preopt_stopped:{self._active_stopping.reason if self._active_stopping else ''}",
                menu_id="b2_preopt_stop",
                stopping_decision=self._active_stopping,
                evidence_event_count=ledger.unique_count,
                lifecycle_phase="RUN_COMPLETE" if self._enable_terminal_settle else active_phase,
                settlement_witness=self._settle_fsm.witness,
            )

        n_windows = len(self._estimator.windows)
        need_check = (
            self._active_stopping is None
            or n_windows > self._last_window_count
            or (state.now_s - self._last_check_s) >= self._planner_cfg.decision_period_s - 1e-9
            or state.done
            or state.now_s >= self._config.max_horizon_s - self._config.dt_control_s
            or (
                inner_action.stopping_decision is not None
                and inner_action.stopping_decision.status != "continue"
            )
        )

        if need_check:
            rem_h = max(self._config.max_horizon_s - state.now_s, self._config.dt_control_s)
            horizon_s = min(self._planner_cfg.plan_horizon_s, rem_h)
            prev_dh = (
                self._estimator.windows[-1].dh_nom_rate_w
                if self._estimator.windows
                else None
            )
            gain = predict_information_gain(
                belief=belief,
                candidate_power_w=inner_action.power_w,
                horizon_s=horizon_s,
                local_state=state,
                config=self._config,
                posterior_cov=self._estimator.posterior_cov,
                prior=self._estimator.prior,
                noise_params=self._estimator.noise,
                prev_dh_rate_w=prev_dh,
            )
            marg_gain = gain.sd_reduction_rms_w / max(horizon_s / 3600.0, 1e-6)
            has_improving = gain.sd_reduction_rms_w > 1e-7 or gain.predicted_span_k > 1e-4

            stop_dec = evaluate_stopping_rule(
                state=state,
                belief=belief,
                config=self._config,
                planner_cfg=self._planner_cfg,
                best_marginal_gain_w_per_hr=marg_gain,
                has_improving_action=has_improving,
            )
            # If the open-loop program finished all cold shelves while still "continue", finalize cleanly
            if (
                stop_dec.status == "continue"
                and inner_action.stopping_decision is not None
                and inner_action.stopping_decision.status != "continue"
            ):
                stop_dec = evaluate_stopping_rule(
                    state=replace(state, done=True),
                    belief=belief,
                    config=self._config,
                    planner_cfg=self._planner_cfg,
                    best_marginal_gain_w_per_hr=marg_gain,
                    has_improving_action=False,
                )

            self._active_stopping = stop_dec
            self._last_check_s = float(state.now_s)
            self._last_window_count = n_windows

            if stop_dec.status != "continue":
                if self._enable_terminal_settle:
                    self._settle_fsm.start_terminal_ramp(
                        state=state,
                        stopping_decision=stop_dec,
                    )
                    action = self._settle_fsm.step_terminal(
                        state=state,
                        new_events=new_events,
                        ledger=ledger,
                        config=self._config,
                        live_belief=belief,
                        estimator=self._estimator,
                        planner_cfg=self._planner_cfg,
                        prefix="b2_preopt",
                    )
                    if self._settle_fsm.done:
                        self._active_stopping = action.stopping_decision
                        self._stopped = True
                    return action
                self._stopped = True
                return ControlAction(
                    power_w=0.0,
                    mode="stop",
                    reason=f"b2_preopt_stop:{stop_dec.status}:{stop_dec.reason}",
                    menu_id="b2_preopt_stop",
                    no_reversal_capped=inner_action.no_reversal_capped,
                    stopping_decision=stop_dec,
                    evidence_event_count=ledger.unique_count,
                )

        return ControlAction(
            power_w=inner_action.power_w,
            mode=inner_action.mode,
            reason=f"b2_preopt:{inner_action.reason}",
            menu_id=f"b2_preopt_{inner_action.mode}",
            no_reversal_capped=inner_action.no_reversal_capped,
            stopping_decision=self._active_stopping,
            evidence_event_count=ledger.unique_count,
            lifecycle_phase=active_phase,
        )


class SnodgrassM2Controller(ControllerProtocol):
    """Published Snodgrass (2024) continuous derivative virtual-mass + M2 Bayes + B3 stopping rule."""

    name: str = "Snodgrass_deriv_with_m2_bayes"

    def __init__(
        self,
        *,
        planner_config: PlannerConfig | None = None,
        enable_terminal_settle: bool = False,
    ) -> None:
        self._planner_cfg = planner_config if planner_config is not None else PlannerConfig()
        self._enable_terminal_settle = bool(enable_terminal_settle)
        self._settle_fsm = _TerminalZeroLoadSettleFSM(planner_config=self._planner_cfg)
        self.protocol_profile: str = (
            "comparator_with_terminal_settle"
            if self._enable_terminal_settle
            else "legacy_or_comparator"
        )
        self._config = PlantConfig()
        self._estimator = SequentialBayesianEstimator(
            self._config,
            prior=build_prior_from_assembly(self._config.assembly_prior),
            noise=NoiseModelConfig(target_window_span_k=self._config.target_resolution_k),
        )
        self._inner = SnodgrassDerivController(estimator=self._estimator)
        self._last_check_s: float = -math.inf
        self._last_window_count: int = 0
        self._active_stopping: StoppingDecision | None = None
        self._stopped: bool = False

    def reset(self, config: PlantConfig) -> None:
        self._config = config
        self._estimator = SequentialBayesianEstimator(
            config,
            prior=build_prior_from_assembly(config.assembly_prior),
            noise=NoiseModelConfig(target_window_span_k=config.target_resolution_k),
        )
        self._inner = SnodgrassDerivController(estimator=self._estimator)
        self._inner.reset(config)
        self._last_check_s = -math.inf
        self._last_window_count = 0
        self._active_stopping = None
        self._stopped = False
        self._settle_fsm.reset()

    def belief(self) -> BeliefSnapshot:
        return self._estimator.snapshot()

    def step(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> ControlAction:
        self._settle_fsm.observe_events(new_events)
        if self._settle_fsm.check_and_latch_trip(state, self._config):
            self._estimator.update(state, new_events, ledger)
            live_belief = self._estimator.snapshot()
            trip_action = self._settle_fsm.build_trip_action(
                state=state,
                ledger=ledger,
                config=self._config,
                live_belief=live_belief,
                prefix="snodgrass_m2",
            )
            self._active_stopping = trip_action.stopping_decision
            self._stopped = True
            return trip_action

        if self._enable_terminal_settle and self._settle_fsm.phase in (
            "TERMINAL_RAMP_DOWN",
            "ZERO_LOAD_COOLDOWN_SETTLE",
            "BASE_SETTLED",
        ):
            self._estimator.update(state, new_events, ledger)
            live_belief = self._estimator.snapshot()
            action = self._settle_fsm.step_terminal(
                state=state,
                new_events=new_events,
                ledger=ledger,
                config=self._config,
                live_belief=live_belief,
                estimator=self._estimator,
                planner_cfg=self._planner_cfg,
                prefix="snodgrass_m2",
            )
            if self._settle_fsm.done:
                self._active_stopping = action.stopping_decision
                self._stopped = True
            return action

        inner_action = self._inner.step(state, new_events, ledger)
        belief = self._estimator.snapshot()
        if str(getattr(inner_action, "actuator_mode", "TRACK")) == "TRIP":
            self._settle_fsm.tripped = True
            if self._settle_fsm.trip_time_s is None:
                self._settle_fsm.trip_time_s = float(state.now_s)
            self._settle_fsm.trip_count += 1
            trip_action = self._settle_fsm.build_trip_action(
                state=state,
                ledger=ledger,
                config=self._config,
                live_belief=belief,
                prefix="snodgrass_m2",
            )
            self._active_stopping = trip_action.stopping_decision
            self._stopped = True
            return trip_action
        active_phase = self._settle_fsm.observe_active(inner_action.power_w)

        if self._stopped:
            return ControlAction(
                power_w=0.0,
                mode="stop",
                reason=f"snodgrass_m2_stopped:{self._active_stopping.reason if self._active_stopping else ''}",
                menu_id="snodgrass_m2_stop",
                stopping_decision=self._active_stopping,
                evidence_event_count=ledger.unique_count,
                actuator_mode=inner_action.actuator_mode,
                lifecycle_phase="RUN_COMPLETE" if self._enable_terminal_settle else active_phase,
                settlement_witness=self._settle_fsm.witness,
            )

        n_windows = len(self._estimator.windows)
        need_check = (
            self._active_stopping is None
            or n_windows > self._last_window_count
            or (state.now_s - self._last_check_s) >= self._planner_cfg.decision_period_s - 1e-9
            or state.done
            or state.now_s >= self._config.max_horizon_s - self._config.dt_control_s
            or (
                inner_action.stopping_decision is not None
                and inner_action.stopping_decision.status != "continue"
            )
        )

        if need_check:
            rem_h = max(self._config.max_horizon_s - state.now_s, self._config.dt_control_s)
            horizon_s = min(self._planner_cfg.plan_horizon_s, rem_h)
            prev_dh = (
                self._estimator.windows[-1].dh_nom_rate_w
                if self._estimator.windows
                else None
            )
            gain = predict_information_gain(
                belief=belief,
                candidate_power_w=inner_action.power_w,
                horizon_s=horizon_s,
                local_state=state,
                config=self._config,
                posterior_cov=self._estimator.posterior_cov,
                prior=self._estimator.prior,
                noise_params=self._estimator.noise,
                prev_dh_rate_w=prev_dh,
            )
            marg_gain = gain.sd_reduction_rms_w / max(horizon_s / 3600.0, 1e-6)
            has_improving = gain.sd_reduction_rms_w > 1e-7 or gain.predicted_span_k > 1e-4

            stop_dec = evaluate_stopping_rule(
                state=state,
                belief=belief,
                config=self._config,
                planner_cfg=self._planner_cfg,
                best_marginal_gain_w_per_hr=marg_gain,
                has_improving_action=has_improving,
            )
            if (
                stop_dec.status == "continue"
                and inner_action.stopping_decision is not None
                and inner_action.stopping_decision.status != "continue"
            ):
                stop_dec = evaluate_stopping_rule(
                    state=replace(state, done=True),
                    belief=belief,
                    config=self._config,
                    planner_cfg=self._planner_cfg,
                    best_marginal_gain_w_per_hr=marg_gain,
                    has_improving_action=False,
                )

            self._active_stopping = stop_dec
            self._last_check_s = float(state.now_s)
            self._last_window_count = n_windows

            if stop_dec.status != "continue":
                if self._enable_terminal_settle:
                    self._settle_fsm.start_terminal_ramp(
                        state=state,
                        stopping_decision=stop_dec,
                    )
                    action = self._settle_fsm.step_terminal(
                        state=state,
                        new_events=new_events,
                        ledger=ledger,
                        config=self._config,
                        live_belief=belief,
                        estimator=self._estimator,
                        planner_cfg=self._planner_cfg,
                        prefix="snodgrass_m2",
                    )
                    if self._settle_fsm.done:
                        self._active_stopping = action.stopping_decision
                        self._stopped = True
                    return action
                self._stopped = True
                return ControlAction(
                    power_w=0.0,
                    mode="stop",
                    reason=f"snodgrass_m2_stop:{stop_dec.status}:{stop_dec.reason}",
                    menu_id="snodgrass_m2_stop",
                    no_reversal_capped=inner_action.no_reversal_capped,
                    stopping_decision=stop_dec,
                    evidence_event_count=ledger.unique_count,
                    actuator_mode=inner_action.actuator_mode,
                )

        return ControlAction(
            power_w=inner_action.power_w,
            mode=inner_action.mode,
            reason=f"snodgrass_m2:{inner_action.reason}",
            menu_id=f"snodgrass_m2_{inner_action.mode}",
            no_reversal_capped=inner_action.no_reversal_capped,
            stopping_decision=self._active_stopping,
            evidence_event_count=ledger.unique_count,
            actuator_mode=inner_action.actuator_mode,
            lifecycle_phase=active_phase,
        )


def _build_b3_frozen_planner(config: PlantConfig) -> ControllerProtocol:
    prior = build_prior_from_assembly(config.assembly_prior)
    return B3FrozenPlanner(prior=prior)


class FixedWindowOed2Planner(Oed2Planner):
    """OED2 planner ablation locked to a fixed 60 s enthalpy window (no adaptive windowing)."""

    name: str = "B3_oed2_fixed_window"

    def __init__(self, *, fixed_window_s: float = 60.0) -> None:
        self._fixed_window_s = float(fixed_window_s)
        super().__init__()

    def reset(self, config: PlantConfig) -> None:
        cadence = max(config.ls218_poll_interval_s, 0.05)
        min_conv = max(4, round(self._fixed_window_s / cadence) + 1)
        self._prior_init = build_prior_from_assembly(config.assembly_prior)
        self._noise_init = NoiseModelConfig(
            min_window_s=self._fixed_window_s,
            max_window_s=self._fixed_window_s,
            target_window_span_k=1e6,
        )
        self._win_phys_init = WindowPhysicsConfig(
            min_unique_conversions=min_conv,
            quantum_s=cadence,
            max_window_s=self._fixed_window_s,
        )
        super().reset(config)


def build_controller(
    method: str,
    config: PlantConfig,
    *,
    enable_terminal_settle: bool = False,
) -> ControllerProtocol:
    """Instantiate a fresh controller for the given benchmark method identifier."""
    prior = build_prior_from_assembly(config.assembly_prior)
    noise = NoiseModelConfig(target_window_span_k=config.target_resolution_k)
    if method == "B0_stationary":
        return B0StationaryController()
    if method == "B1_free":
        return B1FreeCooldownController()
    if method == "B2_cvtl":
        return B2CvtlController()
    if method == "Snodgrass_deriv":
        return SnodgrassDerivController()
    if method == "B0_stationary_with_m2_bayes":
        est = SequentialBayesianEstimator(config, prior=prior, noise=noise)
        ctrl = B0StationaryController(estimator=est)
        ctrl.name = "B0_stationary_with_m2_bayes"
        return ctrl
    if method == "B1_free_with_m2_bayes":
        est = SequentialBayesianEstimator(config, prior=prior, noise=noise)
        ctrl = B1FreeCooldownController(estimator=est)
        ctrl.name = "B1_free_with_m2_bayes"
        return ctrl
    if method == "B2_cvtl_with_m2_bayes":
        est = SequentialBayesianEstimator(config, prior=prior, noise=noise)
        ctrl = B2CvtlController(estimator=est)
        ctrl.name = "B2_cvtl_with_m2_bayes"
        return ctrl
    if method == "Snodgrass_deriv_with_m2_bayes":
        return SnodgrassM2Controller(enable_terminal_settle=enable_terminal_settle)
    if method == "B2_preopt":
        return B2PreoptController(enable_terminal_settle=enable_terminal_settle)
    if method == "fixed_assembly_prior":
        return B2PreoptController(
            freeze_assembly_prior=True,
            controller_name="fixed_assembly_prior",
            enable_terminal_settle=enable_terminal_settle,
        )
    if method == "joint_assembly_fixed_prog":
        return B2PreoptController(
            freeze_assembly_prior=False,
            controller_name="joint_assembly_fixed_prog",
            enable_terminal_settle=enable_terminal_settle,
        )
    if method == "B3_frozen":
        return _build_b3_frozen_planner(config)
    if method == "B3_oed2_fixed_window":
        return FixedWindowOed2Planner(fixed_window_s=60.0)
    if method in ("B3_oed2", "joint_assembly_adaptive_oed2"):
        ctrl = Oed2Planner(prior=prior)
        ctrl.name = method
        return ctrl
    raise ValueError(f"Unknown benchmark method: {method}")


def build_paired_screen_controllers(
    config: PlantConfig,
    *,
    enable_terminal_settle: bool = True,
) -> dict[str, ControllerProtocol]:
    """Build Astra Step-3 paired screen controllers with shared terminal zero-load settle."""
    return {
        m: build_controller(m, config, enable_terminal_settle=enable_terminal_settle)
        for m in (
            "B2_preopt",
            "Snodgrass_deriv_with_m2_bayes",
            "B3_frozen",
            "B3_oed2",
        )
    }


def select_scenarios_for_mode(mode: str) -> list[BenchmarkScenario]:
    """Select deterministic paired scenario list for `smoke`, `dev`, or `full` mode."""
    all_sc = make_benchmark_scenarios()
    if mode == "full":
        return all_sc
    if mode == "dev":
        dev = [s for s in all_sc if s.split == "dev"]
        stress = [s for s in all_sc if s.split == "stress"][:2]
        return dev + stress
    if mode == "smoke":
        dev = [s for s in all_sc if s.split == "dev"][:1]
        ho = [s for s in all_sc if s.split == "held_out"][:1]
        stress = [s for s in all_sc if s.split == "stress"][:1]
        return dev + ho + stress
    raise ValueError(f"Unsupported mode {mode!r}; expected 'smoke', 'dev', or 'full'")


def select_methods(
    *,
    include_ablations: bool = False,
    tracks: str = "both",
    include_addendum: bool = True,
) -> list[str]:
    """Return ordered list of benchmark methods across requested tracks, ablations, and addendum."""
    methods: list[str] = []
    if tracks in ("both", "native"):
        methods.extend(["B0_stationary", "B1_free", "B2_cvtl", "Snodgrass_deriv"])
    if tracks in ("both", "shared_m2") or include_ablations:
        methods.extend(
            [
                "B0_stationary_with_m2_bayes",
                "B1_free_with_m2_bayes",
                "B2_cvtl_with_m2_bayes",
                "Snodgrass_deriv_with_m2_bayes",
                "B2_preopt",
                "B3_frozen",
            ]
        )
    if include_addendum or include_ablations:
        methods.extend(["fixed_assembly_prior", "joint_assembly_fixed_prog"])
    if include_ablations:
        methods.append("B3_oed2_fixed_window")
    methods.append("B3_oed2")
    # Deduplicate preserving order
    return list(dict.fromkeys(methods))


def _reevaluate_non_adaptive_for_target_sd(
    base_outcome: BenchmarkOutcome,
    target_sd_w: float,
    *,
    program_completed: bool,
) -> BenchmarkOutcome:
    """Re-evaluate a non-adaptive baseline's finalized belief/truth at a new `target_sd_w`.

    Because `B0/B1/B2` trajectories do not depend on `target_sd_w` online, re-applying the
    exact baseline stopping threshold + identical external certification rule yields bit-for-bit
    identical outcomes across `target_sd_grid` without redundant plant re-integration.
    """
    extra = dict(base_outcome.extra)
    t_sd = float(target_sd_w)
    extra["target_sd_w"] = t_sd

    acc_rows = extra.get("accuracy_by_temperature", [])
    n_knots = max(len(acc_rows), 1)
    q2_recovered_knots: list[float] = []
    updated_acc: list[dict[str, Any]] = []
    t_grid_k = tuple(float(row["t_k"]) for row in acc_rows)
    supported_belief_mask: list[bool] = []
    q2_recovered_mask: list[bool] = []
    for row in acc_rows:
        obs_vis = bool(row.get("visited_obs", row.get("visited_truth", False)))
        bel_vis = bool(row.get("visited_belief", False))
        supported_belief_mask.append(bool(obs_vis and bel_vis))
        rec = bool(obs_vis and bel_vis and float(row["q2_sd_w"]) <= t_sd + 1e-12)
        q2_recovered_mask.append(rec)
        new_row = dict(row)
        new_row["q2_recovered"] = rec
        updated_acc.append(new_row)
        if rec:
            q2_recovered_knots.append(float(row["t_k"]))

    t_dom_min = float(extra.get("t_domain_min_k", 4.5))
    t_dom_max = float(extra.get("t_domain_max_k", 280.0))
    min_dom_cov = float(extra.get("min_domain_coverage_req", EXT_CERT_MIN_CONTINUOUS_COV_FRAC))
    bel_cov = compute_knot_mask_continuous_coverage(
        t_grid_k,
        tuple(supported_belief_mask),
        t_domain_min_k=t_dom_min,
        t_domain_max_k=t_dom_max,
    )
    q2_rec_cov = compute_knot_mask_continuous_coverage(
        t_grid_k,
        tuple(q2_recovered_mask),
        t_domain_min_k=t_dom_min,
        t_domain_max_k=t_dom_max,
    )

    extra["accuracy_by_temperature"] = updated_acc
    extra["q2_recovered_knots_k"] = q2_recovered_knots
    extra["q2_recovered_range_k"] = (
        [min(q2_recovered_knots), max(q2_recovered_knots)] if q2_recovered_knots else None
    )
    extra["q2_recovered_frac"] = float(len(q2_recovered_knots)) / float(n_knots)
    extra["belief_visited_domain_coverage_frac"] = float(bel_cov["continuous_cov_frac"])
    extra["belief_visited_linear_cov_frac"] = float(bel_cov["linear_cov_frac"])
    extra["belief_visited_log_cov_frac"] = float(bel_cov["log_cov_frac"])
    extra["belief_visited_max_interior_gap_k"] = float(bel_cov["max_interior_gap_k"])
    extra["q2_recovered_domain_coverage_frac"] = float(q2_rec_cov["continuous_cov_frac"])
    extra["q2_recovered_linear_cov_frac"] = float(q2_rec_cov["linear_cov_frac"])
    extra["q2_recovered_log_cov_frac"] = float(q2_rec_cov["log_cov_frac"])
    extra["q2_recovered_max_interior_gap_k"] = float(q2_rec_cov["max_interior_gap_k"])

    cold_phys = bool(extra.get("cold_end_physically_reached", False))
    warm_phys = bool(extra.get("warm_end_physically_reached", False))
    cold_rec = bool(updated_acc[0]["q2_recovered"]) if updated_acc else False
    warm_rec = bool(updated_acc[-1]["q2_recovered"]) if updated_acc else False
    cold_cov = bool(cold_phys and cold_rec)
    warm_cov = bool(warm_phys and warm_rec)
    extra["cold_end_q2_recovered"] = cold_rec
    extra["warm_end_q2_recovered"] = warm_rec
    extra["cold_end_covered"] = cold_cov
    extra["warm_end_covered"] = warm_cov

    belief_cov_frac = float(extra.get("belief_visited_frac", 0.0))
    miscal = bool(extra.get("miscalibration_flag", False))
    obs_t2_count = int(extra.get("obs_t2_sample_count", base_outcome.unique_conversions))
    belief_unique = int(extra.get("belief_unique_conversions", base_outcome.unique_conversions))
    belief_ext_vis = bool(extra.get("belief_extremes_visited", False))
    target_res_k = float(extra.get("target_resolution_k", 5.0))

    # Match baselines._make_stopping_decision exact logic for non-adaptive controllers
    if program_completed and belief_cov_frac >= 0.85 and base_outcome.max_sd_q2_w <= t_sd and not miscal:
        new_stop: Any = "target_reached"
    else:
        new_stop = "incomplete"

    cert_failures: list[str] = []
    if (
        base_outcome.unique_conversions < EXT_CERT_MIN_LEDGER_T2_SAMPLES
        or obs_t2_count < EXT_CERT_MIN_LEDGER_T2_SAMPLES
        or belief_unique <= 0
    ):
        cert_failures.append("empty_ledger_observations")
    if not belief_ext_vis:
        cert_failures.append("belief_extremes_unvisited")
    if base_outcome.temp_resolution_k > target_res_k + 1e-9:
        cert_failures.append("temp_resolution_exceeds_target")
    if not cold_phys:
        cert_failures.append("cold_end_not_reached")
    if not cold_rec:
        cert_failures.append("cold_end_q2_not_recovered")
    if not warm_phys:
        cert_failures.append("warm_end_not_reached")
    if not warm_rec:
        cert_failures.append("warm_end_q2_not_recovered")
    if base_outcome.domain_coverage_frac < min_dom_cov:
        cert_failures.append("continuous_domain_coverage_below_0.95")
    if float(bel_cov["continuous_cov_frac"]) < min_dom_cov:
        cert_failures.append("belief_visited_coverage_below_threshold")
    if float(q2_rec_cov["continuous_cov_frac"]) < min_dom_cov:
        cert_failures.append("q2_recovered_coverage_below_threshold")
    if bool(q2_rec_cov["has_interior_gap"]):
        cert_failures.append("q2_interior_unrecovered_gap")
    if base_outcome.max_sd_q2_w > t_sd + 1e-12:
        cert_failures.append("max_sd_exceeds_target")
    if miscal:
        cert_failures.append("miscalibration_flag_active")
    if base_outcome.rmse_q2_w > 1.5 * t_sd:
        cert_failures.append("rmse_exceeds_1.5x_target")
    if base_outcome.coverage_90_pointwise < 0.70:
        cert_failures.append("coverage_90_below_0.70")

    ext_cert = len(cert_failures) == 0
    extra["external_certified"] = ext_cert
    extra["certification_failures"] = cert_failures

    false_conf = bool(new_stop == "target_reached" and not ext_cert)
    succeeded = bool(new_stop == "target_reached" and ext_cert and not false_conf)

    return replace(
        base_outcome,
        stopping_status=new_stop,
        succeeded=succeeded,
        false_confidence=false_conf,
        extra=extra,
    )


def _worker_run_job(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Top-level picklable worker executing one simulation (re-evaluating non-adaptive across grid)."""
    scenario: BenchmarkScenario = job["scenario"]
    base_config: PlantConfig = job["base_config"]
    method: str = job["method"]
    target_sd_list: list[float] = job["target_sd_list"]
    record_trace: bool = bool(job.get("record_trace", False))
    include_oracle_bound: bool = bool(job.get("include_oracle_bound", False))
    enable_terminal_settle: bool = bool(job.get("enable_terminal_settle", False))

    cfg0 = replace(base_config, target_sd_w=float(target_sd_list[0]))
    ctrl = build_controller(
        method,
        cfg0,
        enable_terminal_settle=enable_terminal_settle,
    )
    if include_oracle_bound:
        outcome0, oracle_out, trace0 = run_closed_loop_with_oracle_bound(
            scenario,
            cfg0,
            ctrl,
            record_trace=record_trace,
            deadline_ms=DEFAULT_DEADLINE_MS,
        )
        results: list[dict[str, Any]] = [
            {"target_sd_w": float(target_sd_list[0]), "outcome": outcome0, "trace": trace0},
            {"target_sd_w": float(target_sd_list[0]), "outcome": oracle_out, "trace": []},
        ]
    else:
        outcome0, trace0 = run_closed_loop(
            scenario,
            cfg0,
            ctrl,
            record_trace=record_trace,
            deadline_ms=DEFAULT_DEADLINE_MS,
        )
        results = [
            {"target_sd_w": float(target_sd_list[0]), "outcome": outcome0, "trace": trace0}
        ]
    if len(target_sd_list) > 1 and method in _NON_ADAPTIVE_TARGET_SD_METHODS:
        stop_reason = str(outcome0.extra.get("stopping_reason", ""))
        program_completed = not stop_reason.startswith("horizon_reached:")
        for t_sd in target_sd_list[1:]:
            re_out = _reevaluate_non_adaptive_for_target_sd(
                outcome0,
                float(t_sd),
                program_completed=program_completed,
            )
            results.append({"target_sd_w": float(t_sd), "outcome": re_out, "trace": []})
    return results


def _bootstrap_median_ci(
    values: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 20260412,
) -> tuple[float | None, float | None, float | None, str]:
    """Deterministic percentile bootstrap 95% CI for the median of paired ratios."""
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return None, None, None, "censored"
    arr = np.asarray(finite, dtype=np.float64)
    med = float(np.median(arr))
    if arr.size < 2:
        return med, med, med, "insufficient_replicates"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_meds = np.median(arr[idx], axis=1)
    lo, hi = [float(x) for x in np.percentile(boot_meds, [2.5, 97.5])]
    return med, lo, hi, "ok"


def _rmse_at_time(outcome: BenchmarkOutcome, t_query_s: float) -> float | None:
    """Lookup post-hoc RMSE(t) at or immediately before `t_query_s` from `error_vs_time`."""
    curve = outcome.extra.get("error_vs_time", [])
    if not curve:
        return float(outcome.rmse_q2_w)
    best: float | None = None
    for pt in curve:
        if float(pt["t_s"]) <= t_query_s + 1e-6:
            best = float(pt["rmse_q2_w"])
        else:
            break
    if best is None:
        return float(curve[0]["rmse_q2_w"])
    return best


def _aggregate_group(outcomes: list[BenchmarkOutcome]) -> dict[str, Any]:
    """Aggregate M6 metrics over a list of outcomes keeping ALL runs in the denominator."""
    n = len(outcomes)
    if n == 0:
        return {"n_scenarios": 0}

    n_succ = sum(1 for o in outcomes if o.succeeded)
    n_ext_cert = sum(1 for o in outcomes if bool(o.extra.get("external_certified", False)))
    n_tr = sum(1 for o in outcomes if o.stopping_status == "target_reached")
    n_dr = sum(1 for o in outcomes if o.stopping_status == "diminishing_returns")
    n_inc = sum(1 for o in outcomes if o.stopping_status == "incomplete")
    n_fc = sum(1 for o in outcomes if o.false_confidence)

    times = np.asarray([o.total_time_s for o in outcomes], dtype=np.float64)
    succ_times = np.asarray([o.total_time_s for o in outcomes if o.succeeded], dtype=np.float64)
    rmtc_vals = [
        float(o.total_time_s) if o.succeeded else float(o.extra.get("max_horizon_s", 28_800.0))
        for o in outcomes
    ]
    rmtc_settle_vals = [
        float(o.total_time_s)
        if (o.succeeded and o.extra.get("settlement_status") == "settled")
        else float(o.extra.get("max_horizon_s", 28_800.0))
        for o in outcomes
    ]
    t_min_init_vals = [
        float(o.extra["t_min_initial_k"])
        for o in outcomes
        if o.extra.get("t_min_initial_k") is not None
    ]
    settled_flags = [
        o.extra.get("settlement_status") == "settled"
        for o in outcomes
    ]
    higher_base_count = sum(1 for o in outcomes if bool(o.extra.get("higher_base_censored")))
    prot_flags = [
        bool(o.extra["protocol_adherence"]["passed"])
        for o in outcomes
        if isinstance(o.extra.get("protocol_adherence"), dict)
    ]
    cont_flags = [
        bool(o.extra["continuity_audit"]["strictly_continuous_positive"])
        for o in outcomes
        if isinstance(o.extra.get("continuity_audit"), dict)
    ]
    path_rmses = [
        float(o.extra["regime_split"]["rmse_vs_path_q2_w"])
        for o in outcomes
        if isinstance(o.extra.get("regime_split"), dict)
        and o.extra["regime_split"].get("rmse_vs_path_q2_w") is not None
    ]
    dep_rmses = [
        float(o.extra["regime_split"]["physical_regime_departure_rms_w"])
        for o in outcomes
        if isinstance(o.extra.get("regime_split"), dict)
        and o.extra["regime_split"].get("physical_regime_departure_rms_w") is not None
    ]
    min_t2s = [float(o.extra["min_t2_k"]) for o in outcomes if o.extra.get("min_t2_k") is not None]
    rec_ranges = [
        o.extra["q2_recovered_range_k"]
        for o in outcomes
        if isinstance(o.extra.get("q2_recovered_range_k"), list)
        and len(o.extra["q2_recovered_range_k"]) == 2
    ]
    rec_range_agg = (
        [
            float(np.median([r[0] for r in rec_ranges])),
            float(np.median([r[1] for r in rec_ranges])),
        ]
        if rec_ranges
        else None
    )

    replan_vals = [
        float(o.extra["decision_period_s"])
        for o in outcomes
        if o.extra.get("decision_period_s") is not None
    ]
    dt_vals = [float(o.extra.get("dt_control_s", 0.2)) for o in outcomes]
    rtf_vals = [float(o.extra.get("real_time_factor", 0.0)) for o in outcomes]

    return {
        "method": outcomes[0].method,
        "target_sd_w": outcomes[0].extra.get("target_sd_w"),
        "n_scenarios": n,
        "n_succeeded": n_succ,
        "success_rate": float(n_succ / n),
        "n_external_certified": n_ext_cert,
        "external_certified_rate": float(n_ext_cert / n),
        "n_target_reached": n_tr,
        "n_diminishing_returns": n_dr,
        "n_incomplete": n_inc,
        "n_false_confidence": n_fc,
        "false_confidence_rate": float(n_fc / n),
        "median_time_s": float(np.median(times)),
        "mean_time_s": float(np.mean(times)),
        "restricted_mean_time_s": float(np.mean(rmtc_vals)),
        "restricted_mean_time_through_settle_s": float(np.mean(rmtc_settle_vals)),
        "p90_time_s": float(np.percentile(times, 90.0)),
        "median_time_succeeded_s": float(np.median(succ_times)) if succ_times.size > 0 else None,
        "strictly_continuous_positive_rate": float(np.mean(cont_flags)) if cont_flags else None,
        "protocol_adherence_rate": float(np.mean(prot_flags)) if prot_flags else None,
        "median_t_min_initial_k": float(np.median(t_min_init_vals)) if t_min_init_vals else None,
        "settled_rate": float(np.mean(settled_flags)),
        "higher_base_censored_count": int(higher_base_count),
        "mean_mae_q2_w": float(np.mean([o.mae_q2_w for o in outcomes])),
        "mean_rmse_q2_w": float(np.mean([o.rmse_q2_w for o in outcomes])),
        "mean_rmse_vs_path_q2_w": float(np.mean(path_rmses)) if path_rmses else None,
        "mean_physical_regime_departure_rms_w": float(np.mean(dep_rmses)) if dep_rmses else None,
        "median_rmse_q2_w": float(np.median([o.rmse_q2_w for o in outcomes])),
        "max_err_q2_w": float(np.max([o.max_err_q2_w for o in outcomes])),
        "mean_bias_q2_w": float(np.mean([o.mean_bias_q2_w for o in outcomes])),
        "mean_sd_q2_w": float(np.mean([o.mean_sd_q2_w for o in outcomes])),
        "mean_max_sd_q2_w": float(np.mean([o.max_sd_q2_w for o in outcomes])),
        "mean_coverage_68": float(np.mean([o.coverage_68_pointwise for o in outcomes])),
        "mean_coverage_90": float(np.mean([o.coverage_90_pointwise for o in outcomes])),
        "simultaneous_coverage_90_rate": float(
            np.mean([1.0 if o.coverage_90_simultaneous else 0.0 for o in outcomes])
        ),
        "mean_domain_coverage_frac": float(np.mean([o.domain_coverage_frac for o in outcomes])),
        "mean_temp_resolution_k": float(np.mean([o.temp_resolution_k for o in outcomes])),
        "median_min_t2_k": float(np.median(min_t2s)) if min_t2s else None,
        "cold_end_covered_rate": float(
            np.mean([1.0 if o.extra.get("cold_end_covered") else 0.0 for o in outcomes])
        ),
        "q2_recovered_range_k": rec_range_agg,
        "max_energy_ledger_uW": float(np.max([o.energy_ledger_max_uW for o in outcomes])),
        "dt_control_s": float(np.median(dt_vals)),
        "decision_period_s": float(np.median(replan_vals)) if replan_vals else None,
        "tick_latency_p50_ms": float(np.median([o.tick_latency_p50_ms for o in outcomes])),
        "tick_latency_p95_ms": float(np.median([o.tick_latency_p95_ms for o in outcomes])),
        "tick_latency_p99_ms": float(np.max([o.tick_latency_p99_ms for o in outcomes])),
        "tick_latency_max_ms": float(np.max([o.tick_latency_max_ms for o in outcomes])),
        "total_deadline_misses": int(sum(o.deadline_miss_count for o in outcomes)),
        "total_fallbacks": int(sum(o.fallback_count for o in outcomes)),
        "mean_real_time_factor": float(np.mean(rtf_vals)) if rtf_vals else 0.0,
    }


def _mark_pareto_frontier(method_rows: list[dict[str, Any]]) -> None:
    """Flag non-dominated points in `(mean_time_s, mean_rmse_q2_w)` (requiring comparable validity)."""
    for i, a in enumerate(method_rows):
        dominated = False
        ta = float(a["mean_time_s"])
        ra = float(a["mean_rmse_q2_w"])
        sa = float(a["success_rate"])
        for j, b in enumerate(method_rows):
            if i == j:
                continue
            tb = float(b["mean_time_s"])
            rb = float(b["mean_rmse_q2_w"])
            sb = float(b["success_rate"])
            # b dominates a only if b is at least as successful, faster/equal, lower/equal RMSE,
            # and strictly better on at least one axis!
            if sb >= sa - 1e-9 and tb <= ta + 1e-9 and rb <= ra + 1e-9 and (tb < ta - 1e-9 or rb < ra - 1e-9):
                dominated = True
                break
        a["on_pareto_frontier"] = not dominated


def _aggregate_assembly_params(outcomes: list[BenchmarkOutcome]) -> dict[str, Any]:
    """Aggregate Prior vs Posterior physical assembly parameter summary for researcher report."""
    # Prefer B3_oed2 runs (or any shared-M2 run with populated param_names), else graceful fallback
    preferred = [
        o
        for o in outcomes
        if o.method == "B3_oed2"
        and o.extra.get("prior_vs_posterior_assembly", {}).get("has_full_assembly_params")
    ]
    if not preferred:
        preferred = [
            o
            for o in outcomes
            if o.extra.get("prior_vs_posterior_assembly", {}).get("has_full_assembly_params")
        ]
    if not preferred:
        # Graceful fallback when only native baseline estimators are present
        fallback_src = [o for o in outcomes if o.method == "B3_oed2"] or outcomes[:1]
        if not fallback_src:
            return {
                "has_full_assembly_params": False,
                "source_note": "No runs available.",
                "parameters": [],
                "param_corr_top": [],
                "unidentifiable_params": [],
            }
        asm0 = fallback_src[0].extra.get("prior_vs_posterior_assembly", {})
        return {
            "has_full_assembly_params": False,
            "source_note": (
                f"Fallback summary from {fallback_src[0].method} "
                "(estimator did not populate full physical assembly parameter vectors)."
            ),
            "parameters": asm0.get("parameters", []),
            "q2_conditional_sd_gain_by_group_mw": asm0.get("q2_conditional_sd_gain_by_group_mw", {}),
            "schur_gain_non_additive_note": asm0.get(
                "schur_gain_non_additive_note",
                "Schur conditional SD gains overlap across correlated groups and are NOT additive.",
            ),
            "param_corr_top": asm0.get("param_corr_top", []),
            "unidentifiable_params": asm0.get("unidentifiable_params", []),
        }

    # Aggregate median across scenarios for each assembly parameter
    param_order: list[str] = []
    buckets: dict[str, list[dict[str, Any]]] = {}
    unident_counts: dict[str, int] = {}
    corr_buckets: dict[tuple[str, str], list[float]] = {}
    schur_buckets: dict[str, list[float]] = {}

    for o in preferred:
        asm = o.extra.get("prior_vs_posterior_assembly", {})
        for row in asm.get("parameters", []):
            pname = str(row["name"])
            if pname not in buckets:
                param_order.append(pname)
                buckets[pname] = []
            buckets[pname].append(row)
        for u in asm.get("unidentifiable_params", []):
            unident_counts[str(u)] = unident_counts.get(str(u), 0) + 1
        for c in asm.get("param_corr_top", []):
            key = (str(c["param_a"]), str(c["param_b"]))
            if c.get("corr") is not None:
                corr_buckets.setdefault(key, []).append(float(c["corr"]))
        for gname, gval in (asm.get("q2_conditional_sd_gain_by_group_mw") or {}).items():
            if gval is not None and math.isfinite(float(gval)):
                schur_buckets.setdefault(str(gname), []).append(float(gval))

    n_ref = len(preferred)
    agg_params: list[dict[str, Any]] = []
    for pname in param_order:
        rows = buckets[pname]
        pr_m = [r["prior_mean"] for r in rows if r.get("prior_mean") is not None]
        pr_s = [r["prior_sd"] for r in rows if r.get("prior_sd") is not None]
        po_m = [r["post_mean"] for r in rows if r.get("post_mean") is not None]
        po_s = [r["post_sd"] for r in rows if r.get("post_sd") is not None]
        rat = [r["sd_ratio"] for r in rows if r.get("sd_ratio") is not None]
        sens = [r["q2_sensitivity_w_per_sd"] for r in rows if r.get("q2_sensitivity_w_per_sd") is not None]
        u_frac = float(np.mean([1.0 if r.get("unidentifiable") else 0.0 for r in rows]))
        agg_params.append(
            {
                "name": pname,
                "prior_mean": float(np.median(pr_m)) if pr_m else None,
                "prior_sd": float(np.median(pr_s)) if pr_s else None,
                "post_mean": float(np.median(po_m)) if po_m else None,
                "post_sd": float(np.median(po_s)) if po_s else None,
                "sd_ratio": float(np.median(rat)) if rat else None,
                "q2_sensitivity_w_per_sd": float(np.median(sens)) if sens else None,
                "unidentifiable": u_frac >= 0.5,
                "unidentifiable_frac": u_frac,
            }
        )

    top_corrs = sorted(
        (
            {
                "param_a": k[0],
                "param_b": k[1],
                "corr": float(np.median(vs)),
            }
            for k, vs in corr_buckets.items()
        ),
        key=lambda x: abs(float(x["corr"])),
        reverse=True,
    )[:10]

    unident_params = sorted(
        [p for p, cnt in unident_counts.items() if cnt >= max(1, n_ref // 2)]
    )

    schur_agg = {
        gname: float(np.median(vals))
        for gname, vals in sorted(schur_buckets.items())
        if vals
    }

    return {
        "has_full_assembly_params": True,
        "source_note": (
            f"Median Prior vs Posterior across {n_ref} {preferred[0].method} runs "
            "(all scenarios, exact final BeliefSnapshot)."
        ),
        "n_runs": n_ref,
        "parameters": agg_params,
        "q2_conditional_sd_gain_by_group_mw": schur_agg,
        "schur_gain_non_additive_note": (
            "Schur conditional SD gains overlap across correlated parameter groups "
            "and MUST NOT be summed as an additive error budget."
        ),
        "param_corr_top": top_corrs,
        "unidentifiable_params": unident_params,
    }


def _collect_negative_findings(
    outcomes: list[BenchmarkOutcome],
    paired_comparisons: list[dict[str, Any]],
    *,
    n_unique_scenarios: int,
) -> list[dict[str, Any]]:
    """Build an honest, concrete list of failures, censoring events, and caveats."""
    findings: list[dict[str, Any]] = []

    if n_unique_scenarios < 20:
        findings.append(
            {
                "category": "statistical_power",
                "message": (
                    f"Only {n_unique_scenarios} scenarios evaluated in this run (< 20); "
                    "small-sample results are diagnostic only and do NOT prove population coverage."
                ),
            }
        )

    b3_runs = [o for o in outcomes if o.method == "B3_oed2"]
    for o in b3_runs:
        t_sd = o.extra.get("target_sd_w")
        if o.false_confidence:
            findings.append(
                {
                    "category": "false_confidence",
                    "message": (
                        f"B3_oed2 false confidence on {o.scenario_id} (target_sd={t_sd} W): "
                        f"claimed target_reached but RMSE={o.rmse_q2_w:.3f} W, "
                        f"cov90={100.0 * o.coverage_90_pointwise:.1f}%, "
                        f"cold_end_covered={o.extra.get('cold_end_covered')}."
                    ),
                }
            )
        if not o.succeeded:
            reasons = ", ".join(o.extra.get("certification_failures", [])) or o.stopping_status
            findings.append(
                {
                    "category": "b3_not_certified",
                    "message": (
                        f"B3_oed2 did not certify on {o.scenario_id} ({o.split}, target_sd={t_sd} W): "
                        f"status={o.stopping_status}, RMSE={o.rmse_q2_w:.3f} W, "
                        f"max_sd={o.max_sd_q2_w:.3f} W, failures=[{reasons}]."
                    ),
                }
            )
        if o.coverage_90_pointwise < 0.80:
            findings.append(
                {
                    "category": "under_coverage",
                    "message": (
                        f"B3_oed2 under-coverage on {o.scenario_id} ({o.split}, target_sd={t_sd} W): "
                        f"empirical 90% coverage={100.0 * o.coverage_90_pointwise:.1f}% "
                        f"(RMSE={o.rmse_q2_w:.3f} W, mean_sd={o.mean_sd_q2_w:.3f} W)."
                    ),
                }
            )
        if o.deadline_miss_count > 0 or o.fallback_count > 0:
            findings.append(
                {
                    "category": "realtime_deadline",
                    "message": (
                        f"B3_oed2 hit {o.deadline_miss_count} deadline misses (>200 ms) and "
                        f"{o.fallback_count} fallbacks on {o.scenario_id} (max={o.tick_latency_max_ms:.1f} ms)."
                    ),
                }
            )

    # Highlight any case where B3 is slower or less accurate than a baseline (especially B2_preopt!)
    for p in paired_comparisons:
        base = str(p["baseline_method"])
        t_sd = p["target_sd_w"]
        if p.get("n_b3_censored_or_infeasible", 0) > 0:
            findings.append(
                {
                    "category": "baseline_beat_b3_certification",
                    "message": (
                        f"At target_sd={t_sd} W, {base} certified on {p['n_b3_censored_or_infeasible']} "
                        f"scenario(s) where B3_oed2 did NOT certify."
                    ),
                }
            )
        cert_ratio = p.get("certified_time_ratio_median")
        if cert_ratio is not None and float(cert_ratio) >= 1.0:
            findings.append(
                {
                    "category": "no_speedup_over_baseline",
                    "message": (
                        f"At target_sd={t_sd} W, B3_oed2 was NOT faster than {base} "
                        f"(median certified T(B3)/T({base}) = {float(cert_ratio):.3f})."
                    ),
                }
            )
        eq_ratio = p.get("equal_time_rmse_ratio_median")
        if eq_ratio is not None and float(eq_ratio) > 1.0:
            findings.append(
                {
                    "category": "higher_equal_time_error",
                    "message": (
                        f"At target_sd={t_sd} W, B3_oed2 had higher equal-time RMSE than {base} "
                        f"(median RMSE_eq(B3)/RMSE_eq({base}) = {float(eq_ratio):.3f})."
                    ),
                }
            )

    # Energy ledger gate check across ALL runs
    worst_energy = max((o.energy_ledger_max_uW for o in outcomes), default=0.0)
    if worst_energy > 1.0:
        findings.append(
            {
                "category": "energy_balance_gate",
                "message": f"Worst energy ledger residual {worst_energy:.4f} µW exceeded 1.0 µW gate.",
            }
        )

    return findings


def _git_info() -> dict[str, Any]:
    """Read git SHA, branch, and dirty state without raising if git is unavailable."""
    info: dict[str, Any] = {"git_sha": "unknown", "git_branch": "unknown", "git_dirty": None}
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        info["git_sha"] = sha
        info["git_branch"] = branch
        info["git_dirty"] = bool(status)
    except (OSError, subprocess.SubprocessError):
        return info
    return info


def _aggregate_achievability_map(outcomes: list[BenchmarkOutcome]) -> dict[str, Any]:
    """Aggregate median achievability map by temperature band across primary B3_oed2 runs."""
    preferred = [
        o for o in outcomes if o.method == "B3_oed2" and isinstance(o.extra.get("achievability_map"), dict)
    ]
    if not preferred:
        preferred = [o for o in outcomes if isinstance(o.extra.get("achievability_map"), dict)]
    if not preferred:
        return {"source_method": None, "n_runs": 0, "bands": []}

    band_order: list[str] = []
    buckets: dict[str, list[dict[str, Any]]] = {}
    for o in preferred:
        amap = o.extra["achievability_map"]
        for b in amap.get("bands", []):
            name = str(b["band"])
            if name not in buckets:
                band_order.append(name)
                buckets[name] = []
            buckets[name].append(b)

    agg_bands: list[dict[str, Any]] = []
    for name in band_order:
        rows = buckets[name]
        def _med(key: str, rows_in: list[dict[str, Any]] = rows) -> float | None:
            vals = [float(r[key]) for r in rows_in if r.get(key) is not None and math.isfinite(float(r[key]))]
            return float(np.median(vals)) if vals else None

        gain_keys = ("gain_0.25pct_mw", "gain_0.50pct_mw", "gain_1.00pct_mw")
        gain_bounds: dict[str, float | None] = {}
        for gk in gain_keys:
            gvals = [
                float(r["watt_ref_gain_sd_bounds_mw"][gk])
                for r in rows
                if isinstance(r.get("watt_ref_gain_sd_bounds_mw"), dict)
                and r["watt_ref_gain_sd_bounds_mw"].get(gk) is not None
            ]
            gain_bounds[gk] = float(np.median(gvals)) if gvals else None

        agg_bands.append(
            {
                "band": name,
                "t_min_k": rows[0]["t_min_k"],
                "t_max_k": rows[0]["t_max_k"],
                "n_knots": rows[0]["n_knots"],
                "mean_sd_mw": _med("mean_sd_mw"),
                "max_sd_mw": _med("max_sd_mw"),
                "rel_sd_pct": _med("rel_sd_pct"),
                "rmse_mw": _med("rmse_mw"),
                "visited_knot_frac": _med("visited_knot_frac"),
                "local_temp_resolution_k": _med("local_temp_resolution_k"),
                "watt_ref_gain_sd_bounds_mw": gain_bounds,
            }
        )

    return {
        "source_method": preferred[0].method,
        "n_runs": len(preferred),
        "target_sd_mw": preferred[0].extra["achievability_map"].get("target_sd_mw"),
        "bands": agg_bands,
    }


def build_benchmark_analytics(
    outcomes: list[BenchmarkOutcome],
    target_sd_grid: list[float],
    *,
    bootstrap_samples: int = 2000,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build `pareto` and `summary` dictionaries from raw `BenchmarkOutcome` records."""
    by_target_sd: list[dict[str, Any]] = []
    paired_comparisons: list[dict[str, Any]] = []

    for t_sd in target_sd_grid:
        sub = [
            o for o in outcomes if abs(float(o.extra.get("target_sd_w", -1.0)) - float(t_sd)) <= 1e-9
        ]
        methods_here = sorted({o.method for o in sub})
        method_rows = [
            _aggregate_group([o for o in sub if o.method == m])
            for m in methods_here
        ]
        _mark_pareto_frontier(method_rows)
        by_target_sd.append({"target_sd_w": float(t_sd), "methods": method_rows})

        # Paired comparisons: B3_oed2 vs every other method on identical scenarios
        b3_by_sc = {o.scenario_id: o for o in sub if o.method == "B3_oed2"}
        if b3_by_sc:
            for base_m in methods_here:
                if base_m == "B3_oed2":
                    continue
                bi_by_sc = {o.scenario_id: o for o in sub if o.method == base_m}
                common_ids = sorted(set(b3_by_sc.keys()) & set(bi_by_sc.keys()))
                cert_ratios: list[float] = []
                all_time_ratios: list[float] = []
                eq_rmse_ratios: list[float] = []
                n_both = 0
                n_bi_cens = 0
                n_b3_cens = 0
                n_neither = 0
                for sid in common_ids:
                    ob3 = b3_by_sc[sid]
                    obi = bi_by_sc[sid]
                    if obi.total_time_s > 0.0:
                        all_time_ratios.append(ob3.total_time_s / obi.total_time_s)
                    t_eq = min(ob3.total_time_s, obi.total_time_s)
                    r3_eq = _rmse_at_time(ob3, t_eq)
                    ri_eq = _rmse_at_time(obi, t_eq)
                    if r3_eq is not None and ri_eq is not None and ri_eq > 1e-9:
                        eq_rmse_ratios.append(r3_eq / ri_eq)

                    if ob3.succeeded and obi.succeeded:
                        n_both += 1
                        if obi.total_time_s > 0.0:
                            cert_ratios.append(ob3.total_time_s / obi.total_time_s)
                    elif ob3.succeeded and not obi.succeeded:
                        n_bi_cens += 1
                    elif not ob3.succeeded and obi.succeeded:
                        n_b3_cens += 1
                    else:
                        n_neither += 1

                c_med, c_lo, c_hi, c_stat = _bootstrap_median_ci(
                    cert_ratios, n_boot=bootstrap_samples, seed=20260412
                )
                if n_both == 0:
                    c_stat = "infeasible" if n_neither == len(common_ids) else "censored"
                a_med, a_lo, a_hi, _ = _bootstrap_median_ci(
                    all_time_ratios, n_boot=bootstrap_samples, seed=20260413
                )
                e_med, e_lo, e_hi, e_stat = _bootstrap_median_ci(
                    eq_rmse_ratios, n_boot=bootstrap_samples, seed=20260414
                )
                paired_comparisons.append(
                    {
                        "target_sd_w": float(t_sd),
                        "baseline_method": base_m,
                        "n_pairs": len(common_ids),
                        "n_both_succeeded": n_both,
                        "n_bi_censored_or_infeasible": n_bi_cens,
                        "n_b3_censored_or_infeasible": n_b3_cens,
                        "n_neither_succeeded": n_neither,
                        "certified_time_ratio_median": c_med,
                        "certified_time_ratio_ci95_low": c_lo,
                        "certified_time_ratio_ci95_high": c_hi,
                        "certified_status": c_stat,
                        "all_runs_time_ratio_median": a_med,
                        "all_runs_time_ratio_ci95_low": a_lo,
                        "all_runs_time_ratio_ci95_high": a_hi,
                        "equal_time_rmse_ratio_median": e_med,
                        "equal_time_rmse_ratio_ci95_low": e_lo,
                        "equal_time_rmse_ratio_ci95_high": e_hi,
                        "equal_time_status": e_stat,
                    }
                )

    pareto = {
        "target_sd_grid": [float(x) for x in target_sd_grid],
        "by_target_sd": by_target_sd,
        "paired_comparisons": paired_comparisons,
    }

    # Build three-track summary tables across all target_sd levels:
    # Track A (Shared M2), Track B (Native), Track C (Joint-Assembly Addendum 4-way comparison)
    native_set = {"B0_stationary", "B1_free", "B2_cvtl", "Snodgrass_deriv", "B3_oed2"}
    shared_m2_set = {
        "B0_stationary_with_m2_bayes",
        "B1_free_with_m2_bayes",
        "B2_cvtl_with_m2_bayes",
        "Snodgrass_deriv_with_m2_bayes",
        "B2_preopt",
        "B3_frozen",
        "B3_oed2_fixed_window",
        "B3_oed2",
    }
    addendum_set = {
        "fixed_assembly_prior",
        "joint_assembly_fixed_prog",
        "B3_oed2",
        "joint_assembly_adaptive_oed2",
        "oracle_known_assembly",
    }
    native_entries: list[dict[str, Any]] = []
    shared_m2_entries: list[dict[str, Any]] = []
    addendum_entries: list[dict[str, Any]] = []
    for entry in by_target_sd:
        for row in entry["methods"]:
            if row["method"] in native_set:
                native_entries.append(row)
            if row["method"] in shared_m2_set:
                shared_m2_entries.append(row)
            if row["method"] in addendum_set:
                add_row = dict(row)
                if add_row["method"] == "B3_oed2":
                    add_row["addendum_label"] = "joint_assembly_adaptive_oed2 (B3_oed2)"
                else:
                    add_row["addendum_label"] = add_row["method"]
                addendum_entries.append(add_row)

    # Split breakdown (at primary/first target_sd_w so splits are clean and comparable)
    primary_sd = float(target_sd_grid[0])
    primary_outcomes = [
        o for o in outcomes if abs(float(o.extra.get("target_sd_w", -1.0)) - primary_sd) <= 1e-9
    ]
    by_split_and_method: dict[str, dict[str, Any]] = {}
    for sp in ("dev", "held_out", "stress"):
        sp_sub = [o for o in primary_outcomes if o.split == sp]
        if not sp_sub:
            continue
        by_split_and_method[sp] = {}
        for m in sorted({o.method for o in sp_sub}):
            by_split_and_method[sp][m] = _aggregate_group([o for o in sp_sub if o.method == m])

    # Ablation summary (at primary_sd)
    ablations: list[dict[str, Any]] = []
    for m in sorted({o.method for o in primary_outcomes}):
        agg = _aggregate_group([o for o in primary_outcomes if o.method == m])
        agg["role"] = METHOD_ROLES.get(m, "Custom method")
        ablations.append(agg)

    # Latency summary across all outcomes per method
    latency_rows: list[dict[str, Any]] = []
    for m in sorted({o.method for o in outcomes}):
        latency_rows.append(_aggregate_group([o for o in outcomes if o.method == m]))

    n_unique_scenarios = len({o.scenario_id for o in outcomes})
    negative_findings = _collect_negative_findings(
        outcomes,
        paired_comparisons,
        n_unique_scenarios=n_unique_scenarios,
    )
    assembly_summary = _aggregate_assembly_params(primary_outcomes)
    achievability_summary = _aggregate_achievability_map(primary_outcomes)
    gauge_counterexample = run_gauge_shift_counterexample(
        PlantConfig(target_sd_w=primary_sd),
        shift_w=0.50,
    )

    summary = {
        "primary_target_sd_w": primary_sd,
        "n_unique_scenarios": n_unique_scenarios,
        "total_outcome_records": len(outcomes),
        "tracks": {
            "shared_m2_estimator": shared_m2_entries,
            "native_estimator": native_entries,
            "joint_assembly_addendum": addendum_entries,
        },
        "by_split_and_method": by_split_and_method,
        "ablations": ablations,
        "latency": latency_rows,
        "prior_vs_posterior_assembly": assembly_summary,
        "achievability_map": achievability_summary,
        "gauge_counterexample": gauge_counterexample,
        "negative_findings": negative_findings,
    }
    return pareto, summary


def run_benchmark(
    output_dir: str | Path,
    *,
    mode: str = "smoke",
    target_sd_grid: list[float] | tuple[float, ...] = (0.30, 0.20, 0.12),
    include_ablations: bool = False,
    tracks: str = "both",
    include_addendum: bool = True,
    scenarios: list[BenchmarkScenario] | None = None,
    methods: list[str] | None = None,
    base_config: PlantConfig | None = None,
    workers: int = 1,
    bootstrap_samples: int = 2000,
    record_sample_trace: bool = False,
    enable_terminal_settle: bool = False,
    cli_command: str = "",
) -> dict[str, Any]:
    """Execute paired M6 benchmark and write manifest, CSV/JSON outcomes, pareto, summary & reports."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    sc_list = list(scenarios) if scenarios is not None else select_scenarios_for_mode(mode)
    sd_grid = [float(x) for x in target_sd_grid]
    if not sd_grid:
        raise ValueError("target_sd_grid must be non-empty")
    method_list = (
        list(methods)
        if methods is not None
        else select_methods(
            include_ablations=include_ablations,
            tracks=tracks,
            include_addendum=include_addendum,
        )
    )
    cfg_base = base_config if base_config is not None else PlantConfig()

    # Build deterministic job queue:
    # - Non-adaptive baselines run ONCE per scenario and re-evaluate across `sd_grid`
    # - Adaptive controllers (`B3_oed2`, `B3_oed2_fixed_window`, `B2_preopt`) run fresh for every `t_sd`
    jobs: list[dict[str, Any]] = []
    sample_trace_assigned = False
    for sc in sc_list:
        for m in method_list:
            if m in _NON_ADAPTIVE_TARGET_SD_METHODS:
                jobs.append(
                    {
                        "scenario": sc,
                        "base_config": cfg_base,
                        "method": m,
                        "target_sd_list": list(sd_grid),
                        "record_trace": False,
                        "enable_terminal_settle": bool(enable_terminal_settle),
                    }
                )
            else:
                for t_sd in sd_grid:
                    rec_tr = bool(
                        record_sample_trace and not sample_trace_assigned and m == "B3_oed2"
                    )
                    if rec_tr:
                        sample_trace_assigned = True
                    jobs.append(
                        {
                            "scenario": sc,
                            "base_config": cfg_base,
                            "method": m,
                            "target_sd_list": [float(t_sd)],
                            "record_trace": rec_tr,
                            "include_oracle_bound": bool(include_addendum and m == "B3_oed2"),
                            "enable_terminal_settle": bool(enable_terminal_settle),
                        }
                    )

    raw_results: list[dict[str, Any]] = []
    n_workers = max(1, int(workers))
    if n_workers == 1 or len(jobs) <= 1:
        for job in jobs:
            raw_results.extend(_worker_run_job(job))
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
        ) as pool:
            for chunk in pool.map(_worker_run_job, jobs):
                raw_results.extend(chunk)

    # Save sample trace if requested
    sample_trace_path: Path | None = None
    for item in raw_results:
        if item.get("trace"):
            o: BenchmarkOutcome = item["outcome"]
            sample_trace_path = save_trace_bundle(
                out / "sample_b3_trace.json",
                config=replace(cfg_base, target_sd_w=float(item["target_sd_w"])),
                trace=item["trace"],
                scenario_id=o.scenario_id,
                controller_name=o.method,
            )
            break

    # Deterministic sort by (target_sd_w, scenario_id, method)
    raw_results.sort(
        key=lambda r: (
            -float(r["target_sd_w"]),
            str(r["outcome"].scenario_id),
            str(r["outcome"].method),
        )
    )
    outcomes: list[BenchmarkOutcome] = [r["outcome"] for r in raw_results]

    pareto, summary = build_benchmark_analytics(
        outcomes,
        sd_grid,
        bootstrap_samples=bootstrap_samples,
    )

    git_meta = _git_info()
    manifest: dict[str, Any] = {
        "schema_version": "oed2_m6_benchmark_v1",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": git_meta["git_sha"],
        "git_branch": git_meta["git_branch"],
        "git_dirty": git_meta["git_dirty"],
        "mode": mode,
        "tracks": tracks,
        "include_ablations": bool(include_ablations),
        "scenario_parameters_qualification": "test_only",
        "target_sd_grid": sd_grid,
        "methods": method_list,
        "scenarios": [
            {
                "scenario_id": s.scenario_id,
                "split": s.split,
                "seed": int(s.seed),
                "is_out_of_model": bool(s.is_out_of_model),
                "origin": str(getattr(s, "origin", "test_only")),
            }
            for s in sc_list
        ],
        "base_config": asdict(cfg_base),
        "bootstrap_samples": int(bootstrap_samples),
        "workers": n_workers,
        "cli_command": cli_command,
        "sample_trace_file": sample_trace_path.name if sample_trace_path is not None else None,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
    }

    # Write manifest.json
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Write outcomes.csv (flattened rows)
    flat_rows = [outcome_to_flat_dict(o) for o in outcomes]
    if flat_rows:
        fieldnames = list(flat_rows[0].keys())
        with (out / "outcomes.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_rows)
    else:
        (out / "outcomes.csv").write_text("", encoding="utf-8")

    # Write outcomes.json, pareto.json, summary.json
    (out / "outcomes.json").write_text(
        json.dumps([asdict(o) for o in outcomes], indent=2),
        encoding="utf-8",
    )
    (out / "pareto.json").write_text(json.dumps(pareto, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write report.html & report.md
    html_path, md_path = generate_reports(out, manifest=manifest, summary=summary, pareto=pareto)

    return {
        "output_dir": str(out),
        "manifest": manifest,
        "outcomes": outcomes,
        "pareto": pareto,
        "summary": summary,
        "report_html": str(html_path),
        "report_md": str(md_path),
    }


def _parse_float_grid(raw: str) -> list[float]:
    vals = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals or any(not math.isfinite(v) or v <= 0.0 for v in vals):
        raise argparse.ArgumentTypeError(f"Invalid positive float grid: {raw!r}")
    return vals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run OED2 M6 paired speed-accuracy benchmark and generate HTML/MD/JSON/CSV artifacts."
    )
    parser.add_argument("--output", type=Path, required=True, help="Output directory for artifacts")
    parser.add_argument(
        "--mode",
        choices=("smoke", "dev", "full"),
        default="smoke",
        help="Scenario suite preset (default: smoke)",
    )
    parser.add_argument(
        "--target-sd-grid",
        type=_parse_float_grid,
        default=[0.30, 0.20, 0.12],
        help="Comma-separated target_sd_w grid in Watts (default: 0.30,0.20,0.12)",
    )
    parser.add_argument(
        "--include-ablations",
        action="store_true",
        help="Include shared-M2 ablations and B3_oed2_fixed_window ablation",
    )
    parser.add_argument(
        "--tracks",
        choices=("both", "native", "shared_m2"),
        default="both",
        help="Benchmark tracks to execute (default: both)",
    )
    parser.add_argument(
        "--dt-control-s",
        type=float,
        default=0.2,
        help="Control loop tick interval in seconds (default: 0.2 s = 5 Hz)",
    )
    parser.add_argument(
        "--max-horizon-s",
        type=float,
        default=28_800.0,
        help="Maximum simulated experiment horizon in seconds (default: 28800 s = 8 h)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes (default: 1)",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Bootstrap resamples for paired ratio 95%% CIs (default: 2000)",
    )
    parser.add_argument(
        "--record-sample-trace",
        action="store_true",
        help="Record one B3_oed2 trace bundle for replay verification",
    )
    parser.add_argument(
        "--terminal-settle",
        action="store_true",
        help="Enable shared terminal smooth ramp-down + zero-load settle on B2_preopt and Snodgrass_deriv_with_m2_bayes",
    )
    args = parser.parse_args(argv)

    cfg = PlantConfig(
        dt_control_s=float(args.dt_control_s),
        max_horizon_s=float(args.max_horizon_s),
    )
    cli_cmd = " ".join(["python -m formal.adaptive_oed.benchmark", *(argv or sys.argv[1:])])
    res = run_benchmark(
        args.output,
        mode=args.mode,
        target_sd_grid=args.target_sd_grid,
        include_ablations=args.include_ablations,
        tracks=args.tracks,
        base_config=cfg,
        workers=args.workers,
        bootstrap_samples=args.bootstrap_samples,
        record_sample_trace=args.record_sample_trace,
        enable_terminal_settle=args.terminal_settle,
        cli_command=cli_cmd,
    )
    print(
        f"Benchmark complete ({len(res['outcomes'])} outcomes). "
        f"Artifacts written to {res['output_dir']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "METHOD_ROLES",
    "B2PreoptController",
    "FixedWindowOed2Planner",
    "FrozenAssemblyPriorEstimator",
    "SnodgrassM2Controller",
    "build_benchmark_analytics",
    "build_controller",
    "build_paired_screen_controllers",
    "main",
    "run_benchmark",
    "select_methods",
    "select_scenarios_for_mode",
]
