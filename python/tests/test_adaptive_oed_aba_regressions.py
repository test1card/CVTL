"""Independent regression suite for Consultation #9 A-B-A return equivalence & frozen joint covariance.

Covers:
1. All 4 `aba74.py` counterexamples (cold-start T1 drift, +150 mK shift, zero post-T2 samples,
   and stale mid-dwell post-T2 halt).
2. Matched-environment A-B-A controls (positive equivalence control, negative +150 mK shift
   control with neutral attribution, and missing T1 / T_screen during `0_post`).
3. Frozen joint spline + background + Watt-gain covariance & signed radiation regressions
   (rank-one `(Q2 + c, B0 + c)` gauge invariance off-knot, non-local off-grid cubic spline SD,
   `frozen_cov=None`, missing `T_screen`, non-clamped signed radiation, and bit-for-bit
   `frozen_descent` immutability).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from formal.adaptive_oed.contracts import (
    BeliefSnapshot,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
    SettlementWitness,
)
from formal.adaptive_oed.evaluator import (
    _interp_frozen_q2_and_sd,
    _predict_frozen_contrast_and_sd,
    _predict_frozen_net_cooling_and_sd,
    _signed_three_zone_rad_drive,
    run_terminal_stationary_shelves_post_freeze,
)
from formal.adaptive_oed.inference import (
    IDX_B0,
    N_ASSEMBLY_PARAMS,
    SequentialBayesianEstimator,
)
from formal.adaptive_oed.physics import DEFAULT_T_GRID_K, SIGMA_SB
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios


class _AbaPlantProxy:
    """Deterministic wrapper around `CoupledCryoPlant` for A-B-A & telemetry fault injection."""

    def __init__(
        self,
        plant: CoupledCryoPlant,
        *,
        shift_post_t2_k: float = 0.0,
        post_t2_gap_after_s: float | None = None,
        match_env_t1_k: float | None = None,
        match_env_t_screen_k: float | None = None,
        drop_post_channels: tuple[str, ...] = (),
        drop_all_channels: tuple[str, ...] = (),
    ) -> None:
        self._plant = plant
        self._shift_post_t2_k = float(shift_post_t2_k)
        self._post_t2_gap_after_s = post_t2_gap_after_s
        self._match_env_t1_k = match_env_t1_k
        self._match_env_t_screen_k = match_env_t_screen_k
        self._drop_post_channels = frozenset(drop_post_channels)
        self._drop_all_channels = frozenset(drop_all_channels)
        self._heated = False
        self._post_start_s: float | None = None
        self.last_post_t2_sample_s: float | None = None

    def state(self) -> PlantState:
        return self._plant.state()

    def advance(self, power_w: float, **kwargs: Any) -> PlantState:
        if float(power_w) > 0.0:
            self._heated = True
        if self._heated and float(power_w) == 0.0 and self._post_start_s is None:
            self._post_start_s = float(self._plant.state().now_s)
        return self._plant.advance(power_w, **kwargs)

    def observe(self) -> list[InputEvent]:
        events = list(self._plant.observe())
        now_s = float(self._plant.state().now_s)
        in_post = self._post_start_s is not None

        out: list[InputEvent] = []
        for ev in events:
            if ev.channel in self._drop_all_channels:
                continue
            if in_post and ev.channel in self._drop_post_channels:
                continue
            if (
                in_post
                and ev.channel == "T2"
                and self._post_t2_gap_after_s is not None
                and now_s >= float(self._post_start_s) + float(self._post_t2_gap_after_s)
            ):
                continue

            val = float(ev.value)
            if ev.channel == "T1" and self._match_env_t1_k is not None:
                val = float(self._match_env_t1_k)
            elif ev.channel == "T_screen" and self._match_env_t_screen_k is not None:
                val = float(self._match_env_t_screen_k)
            elif in_post and ev.channel == "T2" and ev.sample_time_s >= float(self._post_start_s):
                self.last_post_t2_sample_s = float(ev.sample_time_s)
                val = val + self._shift_post_t2_k

            out.append(replace(ev, value=val) if val != ev.value else ev)
        return out


def _prepare_aba74_cold_fixture(
    *,
    warmup_ticks: int = 300,
    mark_all_visited: bool = True,
) -> tuple[PlantConfig, CoupledCryoPlant, ObservationLedger, SequentialBayesianEstimator]:
    """Build the exact cold-start (`t_init_k=3.2 K`) fixture used by `aba74.py`."""
    cfg = PlantConfig(t_init_k=3.2, dt_control_s=0.2, max_horizon_s=2000.0)
    plant = CoupledCryoPlant()
    st = plant.reset(make_benchmark_scenarios()[0], cfg)
    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg)
    for _ in range(warmup_ticks):
        new_ev = ledger.ingest(plant.observe(), st.now_s)
        est.update(st, new_ev, ledger)
        st = plant.advance(0.0, dt_s=cfg.dt_control_s)
    if mark_all_visited:
        est._cached_snapshot = replace(
            est.snapshot(),
            visited_mask=(True,) * len(DEFAULT_T_GRID_K),
        )
    return cfg, plant, ledger, est


def _snapshot_canonical_digest(snap: BeliefSnapshot) -> str:
    """Compute canonical SHA-256 digest of a `BeliefSnapshot`'s full numerical payload."""
    raw = json.dumps(asdict(snap), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ===========================================================================
# 1. All 4 `aba74.py` counterexamples
# ===========================================================================


def test_aba74_case1_unshifted_cold_start_unresolved_by_t1_drift() -> None:
    """aba74 (shift=0.0, gap=None): +4.88 K T1 drift forces `unresolved`, no initial witness -> None."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    proxy = _AbaPlantProxy(raw_plant, shift_post_t2_k=0.0, post_t2_gap_after_s=None)

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        require_initial_settlement=False,
    )
    ctrl = result["terminal_stationary_controls"]
    aba = ctrl["aba_return_check"]
    temp = ctrl["temp_return_check"]

    assert aba["status"] == "unresolved"
    assert aba["env_comparable"] is False
    assert temp["env_comparable"] is False
    assert temp["delta_t1_k"] is not None and temp["delta_t1_k"] > 4.0
    assert temp["raw_shift_detected"] is False
    assert result["t_min_initial_k"] is None
    assert result["delta_t_min_hysteresis_k"] is None
    assert isinstance(result["t_min_post_heat_k"], float)
    assert 2.75 <= result["t_min_post_heat_k"] <= 2.95


def test_aba74_case2_shifted_150mk_never_consistent_and_raw_shift_detected() -> None:
    """aba74 (shift=+0.15, gap=None): MUST NOT claim consistent/equivalent; flags raw shift > 0.14 K."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    proxy = _AbaPlantProxy(raw_plant, shift_post_t2_k=0.15, post_t2_gap_after_s=None)

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        require_initial_settlement=False,
    )
    ctrl = result["terminal_stationary_controls"]
    aba = ctrl["aba_return_check"]
    temp = ctrl["temp_return_check"]

    assert aba["return_consistent"] is not True
    assert aba["status"] not in ("consistent", "equivalent")
    assert temp["raw_shift_detected"] is True
    assert temp["delta_t2_k"] is not None and temp["delta_t2_k"] > 0.14


def test_aba74_case3_zero_post_t2_samples_prevents_pre_leakage() -> None:
    """aba74 (shift=+0.15, gap=0.0): zero T2 in `0_post` -> unsettled, None minima, zero `0_pre` leak."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    proxy = _AbaPlantProxy(raw_plant, shift_post_t2_k=0.15, post_t2_gap_after_s=0.0)

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        require_initial_settlement=False,
    )
    ctrl = result["terminal_stationary_controls"]
    aba = ctrl["aba_return_check"]

    assert aba["post_settled"] is False
    assert aba["status"] == "unresolved"
    assert result["t_min_post_heat_k"] is None
    assert result["t_min_post_heat_observed_k"] is None
    assert result["delta_t_min_hysteresis_k"] is None


def test_aba74_case4_stale_post_t2_mid_dwell_never_advances_settlement() -> None:
    """aba74 (shift=+0.15, gap=40.0): stale T2 halt mid-dwell -> `post_settled=False`, `t_min_post_heat_k=None`."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    proxy = _AbaPlantProxy(raw_plant, shift_post_t2_k=0.15, post_t2_gap_after_s=40.0)

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        require_initial_settlement=False,
    )
    ctrl = result["terminal_stationary_controls"]
    aba = ctrl["aba_return_check"]

    assert aba["post_settled"] is False
    assert aba["status"] == "unresolved"
    assert result["t_min_post_heat_k"] is None


def test_default_require_initial_settlement_blocks_positive_power_shelves() -> None:
    """Default `require_initial_settlement=True` blocks heating when `settlement_witness` is None."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    proxy = _AbaPlantProxy(
        raw_plant,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
    )
    ctrl = result["terminal_stationary_controls"]
    aba = ctrl["aba_return_check"]

    assert ctrl["control_heating_allowed"] is False
    assert ctrl["shelves"] == []
    assert proxy._heated is False
    assert aba["status"] == "unresolved"
    assert aba["return_consistent"] is None
    assert result["t_min_initial_k"] is None
    assert result["t_min_post_heat_k"] is None
    assert result["delta_t_min_hysteresis_k"] is None


# ===========================================================================
# 2. Matched-environment A-B-A controls (`b_env_k <= 0.005 K`)
# ===========================================================================


def _make_settled_initial_witness(t_min_k: float) -> SettlementWitness:
    return SettlementWitness(
        settled=True,
        status="settled",
        t_min_initial_k=float(t_min_k),
        t_min_initial_sd_k=0.0015,
        t_raw_min_k=float(t_min_k - 0.002),
        block_drift_k=0.0005,
        block_drift_upper_95_k=0.002,
        env_displacement_upper_k=0.0005,
        zero_load_duration_s=120.0,
        branch_a_off_confirmed=True,
        branch_b_off_confirmed=True,
        reason="matched_env_settled_witness",
    )


def test_aba_matched_env_positive_control_equivalent() -> None:
    """Matched T1 & T_screen (`b_env <= 5 mK`), shift=0.0, valid witness -> `equivalent` & small hysteresis."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    t_init_est = float(raw_plant.state().t2_latest_k or 2.85)
    witness = _make_settled_initial_witness(t_init_est)
    proxy = _AbaPlantProxy(
        raw_plant,
        shift_post_t2_k=0.0,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
    )
    ctrl = result["terminal_stationary_controls"]
    temp = ctrl["temp_return_check"]
    aba = ctrl["aba_return_check"]

    assert temp["env_comparable"] is True
    assert temp["b_env_k"] is not None and temp["b_env_k"] <= 0.005
    assert temp["status"] == "equivalent"
    assert aba["status"] == "equivalent"
    assert aba["return_consistent"] is True
    assert isinstance(result["t_min_initial_k"], float)
    assert isinstance(result["t_min_post_heat_k"], float)
    assert result["delta_t_min_hysteresis_k"] is not None
    assert abs(result["delta_t_min_hysteresis_k"]) < 0.020


def test_aba_matched_env_negative_control_shift_detected_neutral_label() -> None:
    """Matched T1 & T_screen, shift=+0.15 K -> `shift_detected`, `return_consistent=False`, neutral label."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    witness = _make_settled_initial_witness(float(raw_plant.state().t2_latest_k or 2.85))
    proxy = _AbaPlantProxy(
        raw_plant,
        shift_post_t2_k=0.15,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
    )
    ctrl = result["terminal_stationary_controls"]
    temp = ctrl["temp_return_check"]
    aba = ctrl["aba_return_check"]

    assert temp["env_comparable"] is True
    assert temp["b_env_k"] is not None and temp["b_env_k"] <= 0.005
    assert temp["status"] == "shift_detected"
    assert aba["status"] == "shift_detected"
    assert aba["return_consistent"] is False
    # Neutral attribution: must NOT claim regenerator-only cause
    combined_labels = f"{temp['status']} {temp['reason']} {aba['status']}".lower()
    assert "regenerator" not in combined_labels


@pytest.mark.parametrize("missing_channel", ["T1", "T_screen"])
def test_aba_matched_env_missing_env_channel_during_post_unresolved(
    missing_channel: str,
) -> None:
    """Missing T1 or T_screen during `0_post` -> `env_comparable=False`, `unresolved`, `return_consistent=None`."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    witness = _make_settled_initial_witness(float(raw_plant.state().t2_latest_k or 2.85))
    proxy = _AbaPlantProxy(
        raw_plant,
        shift_post_t2_k=0.0,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
        drop_post_channels=(missing_channel,),
    )

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
    )
    ctrl = result["terminal_stationary_controls"]
    temp = ctrl["temp_return_check"]
    aba = ctrl["aba_return_check"]

    assert temp["env_comparable"] is False
    assert aba["env_comparable"] is False
    assert aba["status"] == "unresolved"
    assert aba["return_consistent"] is None
    assert temp["reason"] == "missing_environmental_evidence"


# ===========================================================================
# 3. Frozen joint spline + background + Watt-gain covariance & signed radiation
# ===========================================================================


def test_frozen_joint_cov_rank_one_gauge_invariance_off_knot() -> None:
    """Adding `lam * v v^T` with `v_Q2=1, v_B0=1, lam=100` leaves `N` & contrast SD invariant to < 1e-6 W."""
    cfg = PlantConfig(t_init_k=30.0, dt_control_s=0.2, max_horizon_s=2000.0)
    plant = CoupledCryoPlant()
    st = plant.reset(make_benchmark_scenarios()[0], cfg)
    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg)
    for _ in range(150):
        new_ev = ledger.ingest(plant.observe(), st.now_s)
        est.update(st, new_ev, ledger)
        st = plant.advance(1.0, dt_s=cfg.dt_control_s)

    frozen = est.snapshot()
    cov_base = est.posterior_cov.copy()
    n = len(frozen.t_grid_k)
    assert cov_base.shape == (n + N_ASSEMBLY_PARAMS, n + N_ASSEMBLY_PARAMS)

    # Off-knot temperature strictly between 10.0 K and 14.0 K
    t_off_knot = 12.0
    assert t_off_knot not in frozen.t_grid_k

    v = np.zeros(cov_base.shape[0], dtype=np.float64)
    v[:n] = 1.0
    v[n + IDX_B0] = 1.0
    lam = 100.0
    cov_gauge = cov_base + lam * np.outer(v, v)

    # Sanity: marginal Q2(12 K) SD genuinely inflates by ~sqrt(100) = 10 W
    _, q2_sd_base = _interp_frozen_q2_and_sd(frozen, t_off_knot, frozen_cov=cov_base)
    _, q2_sd_gauge = _interp_frozen_q2_and_sd(frozen, t_off_knot, frozen_cov=cov_gauge)
    assert q2_sd_gauge - q2_sd_base > 8.0

    # Joint net cooling prediction N = Q2(12 K) - B0 - Q_rad is exact gauge-invariant
    n_base, n_sd_base, _ = _predict_frozen_net_cooling_and_sd(
        frozen, t_off_knot, 45.0, cfg, frozen_cov=cov_base
    )
    n_gauge, n_sd_gauge, _ = _predict_frozen_net_cooling_and_sd(
        frozen, t_off_knot, 45.0, cfg, frozen_cov=cov_gauge
    )
    assert abs(n_gauge - n_base) < 1e-12
    assert abs(n_sd_gauge - n_sd_base) < 1e-6

    # Joint contrast D = N_pred - g_P * P_bar + dH/dt is equally exact gauge-invariant
    _, cn_sd_base, _, d_base, d_sd_base = _predict_frozen_contrast_and_sd(
        frozen, t_off_knot, 45.0, 2.0, -0.01, cfg, frozen_cov=cov_base
    )
    _, cn_sd_gauge, _, d_gauge, d_sd_gauge = _predict_frozen_contrast_and_sd(
        frozen, t_off_knot, 45.0, 2.0, -0.01, cfg, frozen_cov=cov_gauge
    )
    assert abs(d_gauge - d_base) < 1e-12
    assert abs(cn_sd_gauge - cn_sd_base) < 1e-6
    assert abs(d_sd_gauge - d_sd_base) < 1e-6


def test_frozen_off_grid_spline_covariance_nonlocal_knot_influence() -> None:
    """Diagonal `(4.5, 9.0, 18.0) K` with SDs `(0.01, 0.01, 1.0) W` at `sqrt(4.5*9.0) K` gives SD >= 0.09 W."""
    grid = (4.5, 9.0, 18.0)
    sds = (0.01, 0.01, 1.0)
    n = len(grid)
    dim = n + N_ASSEMBLY_PARAMS
    cov = np.zeros((dim, dim), dtype=np.float64)
    for idx, sd in enumerate(sds):
        cov[idx, idx] = sd**2

    base_snap = SequentialBayesianEstimator(PlantConfig()).snapshot()
    snap = replace(
        base_snap,
        now_s=100.0,
        t_grid_k=grid,
        q2_mean_w=(1.5, 6.0, 18.0),
        q2_sd_w=sds,
        visited_mask=(True, True, True),
        background_mean_w=0.05,
        background_sd_w=0.0,
        param_post_mean=tuple(0.0 for _ in range(N_ASSEMBLY_PARAMS)),
        param_post_sd=tuple(0.0 for _ in range(N_ASSEMBLY_PARAMS)),
    )
    t_mid = math.sqrt(4.5 * 9.0)
    _, q2_sd = _interp_frozen_q2_and_sd(snap, t_mid, frozen_cov=cov)
    _, n_sd, _ = _predict_frozen_net_cooling_and_sd(
        snap, t_mid, 50.0, PlantConfig(), frozen_cov=cov
    )

    assert q2_sd >= 0.09
    assert n_sd >= 0.09


def test_missing_frozen_cov_forces_unresolved_missing_joint_covariance() -> None:
    """`frozen_cov=None` on an in-support shelf forces `verdict='unresolved'` + `missing_joint_covariance`."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    witness = _make_settled_initial_witness(float(raw_plant.state().t2_latest_k or 2.85))
    proxy = _AbaPlantProxy(
        raw_plant,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        aba_return_check=False,
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
        frozen_cov=None,
    )
    shelves = result["terminal_stationary_controls"]["shelves"]
    assert len(shelves) == 1
    shelf = shelves[0]
    assert shelf["in_descent_support"] is True
    assert shelf["verdict"] == "unresolved"
    assert shelf["unresolved_reason"] == "missing_joint_covariance"
    assert shelf["n_descent_frozen_sd_w"] is None
    assert shelf["contrast_sd_w"] is None


def test_missing_screen_temperature_forces_unresolved() -> None:
    """Missing `T_screen` on an in-support shelf forces `verdict='unresolved'` + `missing_screen_temperature`."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    witness = _make_settled_initial_witness(float(raw_plant.state().t2_latest_k or 2.85))
    proxy = _AbaPlantProxy(
        raw_plant,
        match_env_t1_k=40.0,
        drop_all_channels=("T_screen",),
    )

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        aba_return_check=False,
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
    )
    shelves = result["terminal_stationary_controls"]["shelves"]
    assert len(shelves) == 1
    shelf = shelves[0]
    assert shelf["in_descent_support"] is True
    assert shelf["t_screen_settled_k"] is None
    assert shelf["verdict"] == "unresolved"
    assert shelf["unresolved_reason"] == "missing_screen_temperature"


def test_signed_radiation_not_clamped_when_screen_colder_than_fixture() -> None:
    """`T_screen < T_fix` yields negative radiative drive (NO positive clamp) in both 1-zone & 3-zone."""
    t_scr = 40.0
    t2 = 80.0
    expected_1z = SIGMA_SB * (t_scr**4 - t2**4)
    drive_1z = _signed_three_zone_rad_drive(t_scr, t2)
    assert drive_1z < 0.0
    assert math.isclose(drive_1z, expected_1z, rel_tol=1e-12, abs_tol=0.0)

    tf_top, tf_mid, tf_bot = 85.0, 80.0, 75.0
    expected_3z = SIGMA_SB * (
        0.25 * (t_scr**4 - tf_top**4)
        + 0.50 * (t_scr**4 - tf_mid**4)
        + 0.25 * (t_scr**4 - tf_bot**4)
    )
    drive_3z = _signed_three_zone_rad_drive(
        t_scr, t2, tf_top_k=tf_top, tf_mid_k=tf_mid, tf_bot_k=tf_bot
    )
    assert drive_3z < 0.0
    assert math.isclose(drive_3z, expected_3z, rel_tol=1e-12, abs_tol=0.0)

    # Full prediction helper also preserves negative Q_rad (increases net cooling N = Q2 - B0 - Q_rad)
    cfg = PlantConfig()
    est = SequentialBayesianEstimator(cfg)
    snap = est.snapshot()
    cov = est.posterior_cov.copy()
    n_cold_scr, _, q_rad_cold = _predict_frozen_net_cooling_and_sd(
        snap,
        t2,
        t_scr,
        cfg,
        frozen_cov=cov,
        tf_top_k=tf_top,
        tf_mid_k=tf_mid,
        tf_bot_k=tf_bot,
    )
    n_eq_scr, _, q_rad_eq = _predict_frozen_net_cooling_and_sd(
        snap,
        t2,
        t2,
        cfg,
        frozen_cov=cov,
        tf_top_k=t2,
        tf_mid_k=t2,
        tf_bot_k=t2,
    )
    assert q_rad_cold < 0.0
    assert math.isclose(q_rad_eq, 0.0, abs_tol=1e-15)
    assert n_cold_scr > n_eq_scr


def test_frozen_descent_curve_bit_for_bit_immutable_after_shelves() -> None:
    """`frozen_descent` mean, SD, and SHA-256 digest before vs after shelves are bit-for-bit identical."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    witness = _make_settled_initial_witness(float(raw_plant.state().t2_latest_k or 2.85))
    snap_before = est.snapshot()
    q2_mean_before = tuple(snap_before.q2_mean_w)
    q2_sd_before = tuple(snap_before.q2_sd_w)
    digest_before = _snapshot_canonical_digest(snap_before)

    proxy = _AbaPlantProxy(
        raw_plant,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )
    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
    )

    frozen_after = result["frozen_descent"]
    refined_after = result["post_shelf_refined_posterior"]

    assert tuple(frozen_after.q2_mean_w) == q2_mean_before
    assert tuple(frozen_after.q2_sd_w) == q2_sd_before
    assert _snapshot_canonical_digest(frozen_after) == digest_before
    # Confirm shelves actually refined the separate post-shelf posterior (non-vacuous check)
    assert _snapshot_canonical_digest(refined_after) != digest_before
