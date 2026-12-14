"""M1 predictive coupled cryogenic thermal plant and deterministic scenario suite.

Implements a 4-node coupled fixture (`T_heater`, `T_cu_top`, `T_cu_mid`, `T_cu_bot`) +
Stage-2 cold head (`T2`) + Stage-1 (`T1`) + radiation screen (`T_screen`) + thermal memory (`z`)
integrated in enthalpy coordinates using an L-stable 2nd-order SDIRK2 tridiagonal Newton solver
with exact signed energy ledger (`energy_ledger_max_residual_w <= 1e-6 W`).

Anti-leakage boundary:
- `PlantState` and `InputEvent` expose ONLY causal, noisy, delayed instrument observations and
  public hardware telemetry.
- `TruthReference` is ONLY accessible via `truth_for_evaluator()` for the independent evaluator.
"""

from __future__ import annotations

import math
import uuid
from bisect import bisect_right
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pride import PridePair

import numpy as np

from .contracts import (
    ActuatorMode,
    BenchmarkScenario,
    InputEvent,
    PlantConfig,
    PlantState,
    QualityFlag,
    TruthReference,
)
from .physics import (
    DEFAULT_T_GRID_K,
    SIGMA_SB,
    T_MAX_K,
    T_MIN_K,
    allocate_ab_equal_current,
    copper_conductivity_w_m_k,
    specific_enthalpy_j_kg,
    specific_heat_j_kg_k,
    true_q2_curve_w,
    validate_t_grid_k,
)

# Alexander 2-stage L-stable SDIRK2 parameter: gamma = 1 - sqrt(2) / 2
_SDIRK2_GAMMA: float = 1.0 - math.sqrt(2.0) / 2.0

# Scaled log-temperature equilibrium map constants (matching cvtl_v2.ude.UdeCoupledModel)
_LOG_MID: float = 0.5 * (math.log(4.0) + math.log(300.0))
_LOG_HALF_SPAN: float = 0.5 * (math.log(300.0) - math.log(4.0))

# Nominal public heater contact used ONLY for causal `PlantState.heater_temp_est_k` (no truth leakage)
_PUBLIC_NOMINAL_HEATER_G_W_PER_K: float = 0.85

# Radiative effective emissivity-area on the 3 copper fixture zones (m^2)
_RAD_EPS_A_M2: tuple[float, float, float] = (1.0e-3, 2.0e-3, 1.0e-3)  # sum = 4.0e-3 m^2
_RAD_ZONE_WEIGHTS: tuple[float, float, float] = (0.25, 0.50, 0.25)

# 8-point Gauss-Legendre nodes/weights on [0, 1] for exact bumped-cp enthalpy integration
_GL8_X: tuple[float, ...] = (
    0.019_855_071_751_231_884,
    0.101_666_761_293_186_63,
    0.237_233_795_041_835_5,
    0.408_282_678_752_175_1,
    0.591_717_321_247_825,
    0.762_766_204_958_164_5,
    0.898_333_238_706_813_4,
    0.980_144_928_248_768_1,
)
_GL8_W: tuple[float, ...] = (
    0.050_614_268_145_188_13,
    0.111_190_517_226_687_24,
    0.156_853_322_938_943_64,
    0.181_341_891_689_181,
    0.181_341_891_689_181,
    0.156_853_322_938_943_64,
    0.111_190_517_226_687_24,
    0.050_614_268_145_188_13,
)

# Channel metadata: (name, unit, is_temp, stagger_s, aperture_s, delay_s, ripple_weight, source_id, cal_id)
_CHANNEL_SPECS: tuple[tuple[str, str, bool, float, float, float, float, str, str], ...] = (
    ("T2", "K", True, 0.00, 0.05, 0.02, 1.00, "ls218", "nominal_dt670"),
    ("T1", "K", True, 0.05, 0.05, 0.02, 0.50, "ls218", "nominal_dt670"),
    ("Tf_top", "K", True, 0.10, 0.05, 0.02, 0.20, "ls218", "nominal_dt670"),
    ("Tf_mid", "K", True, 0.15, 0.05, 0.02, 0.35, "ls218", "nominal_dt670"),
    ("Tf_bot", "K", True, 0.20, 0.05, 0.02, 0.60, "ls218", "nominal_dt670"),
    ("T_screen", "K", True, 0.25, 0.05, 0.02, 0.10, "ls218", "nominal_dt670"),
    ("P_a", "W", False, 0.00, 0.02, 0.01, 0.0, "keithley2604b", "keithley_2604b"),
    ("P_b", "W", False, 0.02, 0.02, 0.01, 0.0, "keithley2604b", "keithley_2604b"),
)


def _z_eq(t2_k: float) -> float:
    t = min(max(float(t2_k), 2.0), 320.0)
    return (math.log(t) - _LOG_MID) / _LOG_HALF_SPAN


def _solve_tridiag_5(
    sub: list[float],
    diag: list[float],
    sup: list[float],
    rhs: list[float],
) -> list[float]:
    """Exact 5-node Thomas tridiagonal solver (zero allocations beyond tiny lists)."""
    c = [0.0, 0.0, 0.0, 0.0, 0.0]
    d = [0.0, 0.0, 0.0, 0.0, 0.0]
    inv = 1.0 / diag[0]
    c[0] = sup[0] * inv
    d[0] = rhs[0] * inv
    for i in range(1, 5):
        denom = diag[i] - sub[i] * c[i - 1]
        inv = 1.0 / denom
        c[i] = sup[i] * inv if i < 4 else 0.0
        d[i] = (rhs[i] - sub[i] * d[i - 1]) * inv
    x = [0.0, 0.0, 0.0, 0.0, 0.0]
    x[4] = d[4]
    for i in range(3, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


class CoupledCryoPlant:
    """High-fidelity coupled cryogenic plant with independent truth and realistic delayed sensors."""

    def __init__(
        self,
        scenario: BenchmarkScenario | None = None,
        config: PlantConfig | None = None,
        *,
        pride: PridePair | None = None,
    ) -> None:
        self._pride = pride
        self._scenario: BenchmarkScenario | None = None
        self._config: PlantConfig = config if config is not None else PlantConfig()
        # 5 thermal nodes: [T_heater, T_cu_top, T_cu_mid, T_cu_bot, T2]
        self._temps: list[float] = [self._config.t_init_k] * 5
        self._enthalpies: list[float] = [0.0] * 5
        self._m_cu: list[float] = [0.0] * 5
        self._m_ss: list[float] = [0.0] * 5
        self._t1_k: float = self._config.t_init_k
        self._t_screen_k: float = self._config.t_init_k
        self._z_mem: float = _z_eq(self._config.t_init_k)

        self._now_s: float = 0.0
        self._last_applied_power_w: float = 0.0
        self._power_a_w: float = 0.0
        self._power_b_w: float = 0.0
        self._energy_delivered_j: float = 0.0
        self._tripped: bool = False
        self._plant_run_id: str = ""
        self._plant_step_index: int = 0

        # Optional per-scenario bumped Cu enthalpy quadrature cache (used only when cp_bump_amp != 0)
        self._cu_bump_amp: float = 0.0
        self._cu_bump_log_t: float = math.log(9.0)
        self._cu_bump_sigma_ln: float = 0.45
        self._cu_bump_knots: tuple[float, ...] | None = None
        self._cu_bump_cum_h: tuple[float, ...] = ()

        # Exact signed energy ledger accumulators
        self._h_init_total_j: float = 0.0
        self._cum_e_in_j: float = 0.0
        self._cum_e_bg_j: float = 0.0
        self._cum_e_cool_j: float = 0.0
        self._energy_ledger_max_residual_w: float = 0.0

        # Truth history buffers (evaluator-only)
        self._hist_t_s: list[float] = []
        self._hist_t2_k: list[float] = []
        self._hist_qc_w: list[float] = []
        self._hist_q2_w: list[float] = []
        self._hist_bg_w: list[float] = []
        self._last_hist_record_s: float = -math.inf

        # Measurement synthesis state
        self._rngs: dict[str, np.random.Generator] = {}
        self._ou_state: dict[str, float] = {}
        self._ou_time_s: dict[str, float] = {}
        self._ripple_phase: dict[str, float] = {}
        self._conv_id: dict[str, int] = {}
        self._next_sample_s: dict[str, float] = {}
        self._latest_event: dict[str, InputEvent] = {}
        self._pending_events: dict[str, list[InputEvent]] = {}
        self._delivery_queue: dict[str, list[InputEvent]] = {}
        self._ap_integral: dict[str, float] = {}
        self._ap_duration: dict[str, float] = {}
        self._latest_good_value: dict[str, float | None] = {}

        if scenario is not None:
            self.reset(scenario, self._config)

    def reset(
        self,
        scenario: BenchmarkScenario,
        config: PlantConfig | None = None,
    ) -> PlantState:
        """Reset thermal states, energy ledger, and independent per-channel sensor generators."""
        if self._pride is not None and scenario.t1_coupling_w_per_k != 0:
            raise ValueError("PRIDE replaces the linear T1 term")
        self._scenario = scenario
        if config is not None:
            self._config = config
        cfg = self._config

        # Build true physical node masses scaled by scenario.cp_scale (unknown to estimator!)
        scale = max(float(scenario.cp_scale), 0.2)
        m_fix = max(float(cfg.nominal_fixture_mass_cu_kg), 0.05)
        fix_fracs = (0.052 / 0.972, 0.120 / 0.972, 0.620 / 0.972, 0.180 / 0.972)
        m_s2_cu = (
            cfg.nominal_stage2_mass_cu_kg
            if scenario.stage2_mass_cu_kg_override is None
            else scenario.stage2_mass_cu_kg_override
        )
        m_ss_fasteners = (
            0.0
            if scenario.ss304_fasteners_kg_override is None
            else max(0.0, float(scenario.ss304_fasteners_kg_override))
        )
        m_ss_s2 = (
            0.080
            if scenario.ss304_stage2_kg_override is None
            else max(0.0, float(scenario.ss304_stage2_kg_override))
        )
        self._m_cu = [
            m_fix * fix_fracs[0] * scale,
            m_fix * fix_fracs[1] * scale,
            m_fix * fix_fracs[2] * scale,
            m_fix * fix_fracs[3] * scale,
            max(float(m_s2_cu), 0.05) * scale,
        ]
        self._m_ss = [
            0.020 * scale,  # heater cartridge sheath & clamp fasteners
            0.0,
            m_ss_fasteners * scale,  # optional BOM SS304 fasteners attached to mid zone Node 2
            0.0,
            m_ss_s2 * scale,  # Stage-2 flange / regenerator stainless housing
        ]

        # Build exact matching GL8 enthalpy cache if scenario specifies a Cu cp bump
        self._cu_bump_amp = float(scenario.cp_bump_amp)
        self._cu_bump_log_t = math.log(min(max(float(scenario.cp_bump_t_k), T_MIN_K), T_MAX_K))
        self._cu_bump_sigma_ln = max(float(scenario.cp_bump_sigma_ln), 1e-3)
        if self._cu_bump_amp != 0.0:
            self._build_cu_bump_enthalpy_cache()
        else:
            self._cu_bump_knots = None
            self._cu_bump_cum_h = ()

        t0 = min(max(float(cfg.t_init_k), T_MIN_K + 0.5), T_MAX_K - 0.5)
        self._temps = [t0] * 5
        self._enthalpies = [self._node_enthalpy_j(i, t0) for i in range(5)]
        self._t1_k = t0
        self._t_screen_k = (
            min(max(float(scenario.screen_init_k), T_MIN_K + 0.5), T_MAX_K - 0.5)
            if scenario.screen_init_k is not None
            else t0
        )
        self._z_mem = _z_eq(t0)

        self._now_s = 0.0
        self._last_applied_power_w = 0.0
        self._power_a_w = 0.0
        self._power_b_w = 0.0
        self._energy_delivered_j = 0.0
        self._tripped = False
        self._plant_run_id = f"plant_run_{uuid.uuid4().hex}"
        self._plant_step_index = 0

        self._h_init_total_j = sum(self._enthalpies)
        self._cum_e_in_j = 0.0
        self._cum_e_bg_j = 0.0
        self._cum_e_cool_j = 0.0
        self._energy_ledger_max_residual_w = 0.0

        # Reset truth history
        qc0, q2_0, bg0 = self._instantaneous_diagnostics(
            self._temps, self._t1_k, self._t_screen_k, self._z_mem
        )
        self._hist_t_s = [0.0]
        self._hist_t2_k = [t0]
        self._hist_qc_w = [qc0]
        self._hist_q2_w = [q2_0]
        self._hist_bg_w = [bg0]
        self._last_hist_record_s = 0.0

        # Initialize independent per-channel RNG streams from scenario.seed
        seed_seq = np.random.SeedSequence(int(scenario.seed))
        child_seeds = seed_seq.spawn(len(_CHANNEL_SPECS))
        self._rngs = {}
        self._ou_state = {}
        self._ou_time_s = {}
        self._ripple_phase = {}
        self._conv_id = {}
        self._next_sample_s = {}
        self._latest_event = {}
        self._pending_events = {}
        self._delivery_queue = {}
        self._ap_integral = {}
        self._ap_duration = {}
        self._latest_good_value = {}

        for (ch, unit, is_temp, stagger_s, _ap, _delay, _rw, src_id, cal_id), cseed in zip(
            _CHANNEL_SPECS, child_seeds
        ):
            rng = np.random.default_rng(cseed)
            self._rngs[ch] = rng
            self._ou_state[ch] = float(rng.normal(0.0, scenario.ou_noise_k)) if is_temp else 0.0
            self._ou_time_s[ch] = 0.0
            self._ripple_phase[ch] = float(rng.uniform(0.0, 2.0 * math.pi))
            self._conv_id[ch] = 0
            temp_interval = (
                float(scenario.ls218_poll_interval_override_s)
                if scenario.ls218_poll_interval_override_s is not None
                else cfg.ls218_poll_interval_s
            )
            interval = temp_interval if is_temp else cfg.keithley_poll_interval_s
            self._next_sample_s[ch] = interval + stagger_s

            # Initial conversion #0 at t=0.0 (always good so startup telemetry is valid)
            val0 = self._synthesize_channel_value(
                ch=ch,
                is_temp=is_temp,
                true_val=self._true_channel_value(ch, self._temps, self._t1_k, self._t_screen_k, 0.0, 0.0),
                sample_time_s=0.0,
                ripple_weight=_rw,
            )
            ev0 = InputEvent(
                channel=ch,
                conversion_id=0,
                sample_time_s=0.0,
                available_time_s=0.0,
                aperture_s=0.0,
                value=val0,
                unit=unit,
                quality="good",
                calibration_id=cal_id,
                source_id=src_id,
            )
            self._latest_event[ch] = ev0
            self._pending_events[ch] = [ev0]
            self._delivery_queue[ch] = []
            self._ap_integral[ch] = 0.0
            self._ap_duration[ch] = 0.0
            self._latest_good_value[ch] = val0

        return self.state()

    def _require_scenario(self) -> BenchmarkScenario:
        if self._scenario is None:
            raise RuntimeError("CoupledCryoPlant.reset(scenario, config) must be called first")
        return self._scenario

    def _cu_specific_heat_j_kg_k(self, temp_k: float) -> float:
        cp = specific_heat_j_kg_k("copper_ofhc", temp_k)
        if self._cu_bump_amp == 0.0:
            return cp
        t = min(max(float(temp_k), T_MIN_K), T_MAX_K)
        z = (math.log(t) - self._cu_bump_log_t) / self._cu_bump_sigma_ln
        mult = max(0.1, 1.0 + self._cu_bump_amp * math.exp(-0.5 * z * z))
        return cp * mult

    def _gl8_cu_bumped(self, a: float, b: float) -> float:
        if b <= a:
            return 0.0
        span = b - a
        seg = 0.0
        for x, w in zip(_GL8_X, _GL8_W):
            seg += w * self._cu_specific_heat_j_kg_k(a + span * x)
        return span * seg

    def _build_cu_bump_enthalpy_cache(self) -> None:
        log_lo = math.log(T_MIN_K)
        log_hi = math.log(T_MAX_K)
        raw_knots = [
            math.exp(log_lo + (log_hi - log_lo) * i / 36) for i in range(37)
        ] + [T_MIN_K, 4.0, 300.0, T_MAX_K]
        knots_sorted = sorted({round(min(max(k, T_MIN_K), T_MAX_K), 12) for k in raw_knots})
        cum = [0.0]
        total = 0.0
        for idx in range(len(knots_sorted) - 1):
            total += self._gl8_cu_bumped(knots_sorted[idx], knots_sorted[idx + 1])
            cum.append(total)
        self._cu_bump_knots = tuple(knots_sorted)
        self._cu_bump_cum_h = tuple(cum)

    def _cu_specific_enthalpy_j_kg(self, temp_k: float) -> float:
        if self._cu_bump_knots is None:
            return specific_enthalpy_j_kg("copper_ofhc", temp_k)
        t_hi = T_MIN_K if temp_k < T_MIN_K else (T_MAX_K if temp_k > T_MAX_K else float(temp_k))
        if t_hi <= T_MIN_K:
            return 0.0
        if t_hi >= T_MAX_K:
            return self._cu_bump_cum_h[-1]
        knots = self._cu_bump_knots
        seg_idx = bisect_right(knots, t_hi) - 1
        if seg_idx >= len(knots) - 1:
            seg_idx = len(knots) - 2
        return self._cu_bump_cum_h[seg_idx] + self._gl8_cu_bumped(knots[seg_idx], t_hi)

    def _node_enthalpy_j(self, idx: int, temp_k: float) -> float:
        h = self._m_cu[idx] * self._cu_specific_enthalpy_j_kg(temp_k)
        if self._m_ss[idx] > 0.0:
            h += self._m_ss[idx] * specific_enthalpy_j_kg("ss304", temp_k)
        return h

    def _node_cp_j_per_k(self, idx: int, temp_k: float) -> float:
        c = self._m_cu[idx] * self._cu_specific_heat_j_kg_k(temp_k)
        if self._m_ss[idx] > 0.0:
            c += self._m_ss[idx] * specific_heat_j_kg_k("ss304", temp_k)
        return max(c, 1e-9)

    def _link_conductances(self, temps: list[float], sc: BenchmarkScenario) -> tuple[float, float, float, float]:
        t01 = min(max(0.5 * (temps[0] + temps[1]), T_MIN_K), T_MAX_K)
        t12 = min(max(0.5 * (temps[1] + temps[2]), T_MIN_K), T_MAX_K)
        t23 = min(max(0.5 * (temps[2] + temps[3]), T_MIN_K), T_MAX_K)
        t34 = min(max(0.5 * (temps[3] + temps[4]), T_MIN_K), T_MAX_K)

        g01 = max(0.05, sc.heater_contact_w_per_k) * (0.70 + 0.30 * ((t01 / 200.0) ** 0.25))
        g12 = 0.014 * copper_conductivity_w_m_k(t12, rrr=100.0)
        g23 = 0.016 * copper_conductivity_w_m_k(t23, rrr=100.0)
        g20 = max(0.05, sc.contact_g20_w_per_k)
        if sc.contact_exp_cold is None and sc.contact_exp_warm is None:
            g34 = g20 * ((t34 / 20.0) ** 0.35)
        else:
            exp_cold = 0.35 if sc.contact_exp_cold is None else float(sc.contact_exp_cold)
            exp_warm = 0.35 if sc.contact_exp_warm is None else float(sc.contact_exp_warm)
            t_cross = min(max(float(sc.contact_crossover_k), T_MIN_K), T_MAX_K)
            if t_cross >= 20.0:
                g_at_cross = g20 * ((t_cross / 20.0) ** exp_cold)
            else:
                g_at_cross = g20 * ((t_cross / 20.0) ** exp_warm)
            exp_eff = exp_cold if t34 < t_cross else exp_warm
            g34 = g_at_cross * ((t34 / t_cross) ** exp_eff)
        return (g01, g12, g23, g34)

    def _q2_effective(
        self, t2_k: float, t1_k: float, z_val: float, sc: BenchmarkScenario
    ) -> float:
        q_ref = true_q2_curve_w(t2_k, sc)
        if self._pride is not None:
            q_ref = self._pride.cooling(t1_k, t2_k, q_ref)
        if q_ref <= 0.0:
            return 0.0
        # Smooth thermodynamic roll-off so memory and T1 coupling vanish as Q2_ref -> 0 at base T
        mem_gate = q_ref / (q_ref + 0.5)
        q_mem = (
            sc.memory_strength_w * mem_gate * (z_val - _z_eq(t2_k))
            if sc.memory_strength_w != 0.0
            else 0.0
        )
        # Direct Stage-1 T1 influence on Stage-2 cooling capacity (warmer T1 reduces Q2)
        q_t1 = (
            -sc.t1_coupling_w_per_k * mem_gate * (t1_k - 50.0)
            if sc.t1_coupling_w_per_k != 0.0
            else 0.0
        )
        return max(0.0, q_ref + q_mem + q_t1)

    def _rhs_thermal(
        self,
        temps: list[float],
        t1_k: float,
        t_screen_k: float,
        z_val: float,
        p_applied_w: float,
        sc: BenchmarkScenario,
    ) -> tuple[list[float], float, float, float]:
        """Compute node dH/dt vector, total background heat, effective cooling Q2, and contact qc."""
        g01, g12, g23, g34 = self._link_conductances(temps, sc)
        q01 = g01 * (temps[0] - temps[1])
        q12 = g12 * (temps[1] - temps[2])
        q23 = g23 * (temps[2] - temps[3])
        q34 = g34 * (temps[3] - temps[4])

        b0 = sc.background_b0_w
        f_fix = min(max(float(sc.background_fix_frac), 0.0), 1.0)
        b_fix = f_fix * b0
        ts4 = t_screen_k**4
        rad1 = _RAD_EPS_A_M2[0] * SIGMA_SB * (ts4 - temps[1] ** 4)
        rad2 = _RAD_EPS_A_M2[1] * SIGMA_SB * (ts4 - temps[2] ** 4)
        rad3 = _RAD_EPS_A_M2[2] * SIGMA_SB * (ts4 - temps[3] ** 4)
        eps_leak = max(0.0, float(sc.warm_rad_leak_eps_a_m2))
        if eps_leak > 0.0:
            t300_4 = 300.0**4
            rad1 += (eps_leak * _RAD_ZONE_WEIGHTS[0]) * SIGMA_SB * (t300_4 - temps[1] ** 4)
            rad2 += (eps_leak * _RAD_ZONE_WEIGHTS[1]) * SIGMA_SB * (t300_4 - temps[2] ** 4)
            rad3 += (eps_leak * _RAD_ZONE_WEIGHTS[2]) * SIGMA_SB * (t300_4 - temps[3] ** 4)

        bg1 = (1.0 / 3.0) * b_fix + rad1
        bg2 = (4.0 / 9.0) * b_fix + rad2
        bg3 = (2.0 / 9.0) * b_fix + rad3
        bg4 = (1.0 - f_fix) * b0
        q_bg_total = bg1 + bg2 + bg3 + bg4

        q_cool = self._q2_effective(temps[4], t1_k, z_val, sc)

        f = [
            p_applied_w - q01,
            q01 - q12 + bg1,
            q12 - q23 + bg2,
            q23 - q34 + bg3,
            q34 + bg4 - q_cool,
        ]
        return f, q_bg_total, q_cool, q34

    def _instantaneous_diagnostics(
        self,
        temps: list[float],
        t1_k: float,
        t_screen_k: float,
        z_val: float,
    ) -> tuple[float, float, float]:
        sc = self._require_scenario()
        _, q_bg, q_cool, qc = self._rhs_thermal(temps, t1_k, t_screen_k, z_val, 0.0, sc)
        return qc, q_cool, q_bg

    def _solve_sdirk2_stage(
        self,
        h_base: list[float],
        t_guess: list[float],
        t1_stage: float,
        t_screen_stage: float,
        z_base: float,
        z_coeff: float,
        gamma_h: float,
        p_applied_w: float,
        sc: BenchmarkScenario,
        head_base: float | None = None,
    ) -> tuple[list[float], list[float], float, float, float, float]:
        """Solve implicit SDIRK2 stage H(T) - h_base - gamma_h * f(T) == 0 via tridiagonal Newton."""
        t = list(t_guess)
        tau_mem = max(sc.memory_tau_s, 1.0)
        z_denom = 1.0 + gamma_h / tau_mem

        def stage_z(t2_k: float) -> float:
            if sc.memory_strength_w == 0.0:
                return _z_eq(t2_k)
            return (z_base + z_coeff + (gamma_h / tau_mem) * _z_eq(t2_k)) / z_denom

        for _ in range(14):
            # Enthalpy correction for the first head inside the existing thermal Newton loop.
            head_error_per_kg = 0.0
            if head_base is not None and self._pride is not None:
                delta_h = (
                    head_base
                    - self._pride.enthalpy(t1_stage)
                    + gamma_h * self._pride.balance(t1_stage, t[4])
                )
                head_error_per_kg = abs(delta_h) / max(1.0, self._pride.equivalent_cu_kg)
                t1_stage += delta_h / self._pride.capacity(t1_stage)
            z_cur = stage_z(t[4])
            f, q_bg, q_cool, _ = self._rhs_thermal(
                t, t1_stage, t_screen_stage, z_cur, p_applied_w, sc
            )
            res = [self._node_enthalpy_j(i, t[i]) - h_base[i] - gamma_h * f[i] for i in range(5)]
            max_res = max(abs(r) for r in res)
            # Scale the absolute energy tolerance by mass for large heads.
            # Both ledgers are checked in W independently of this solver tolerance.
            if max_res <= 1e-11 and head_error_per_kg <= 1e-10:
                return t, f, z_cur, q_bg, q_cool, t1_stage

            g01, g12, g23, g34 = self._link_conductances(t, sc)
            # Numerical derivative of Q2_eff(T2, T1, stage_z(T2)) w.r.t. T2 for fast quadratic convergence
            eps_t = 1e-4
            t2_p = min(T_MAX_K, t[4] + eps_t)
            t2_m = max(T_MIN_K, t[4] - eps_t)
            dq2_dt = (
                self._q2_effective(t2_p, t1_stage, stage_z(t2_p), sc)
                - self._q2_effective(t2_m, t1_stage, stage_z(t2_m), sc)
            ) / max(t2_p - t2_m, 1e-9)

            eps_leak = max(0.0, float(sc.warm_rad_leak_eps_a_m2))
            drad1 = 4.0 * (_RAD_EPS_A_M2[0] + eps_leak * _RAD_ZONE_WEIGHTS[0]) * SIGMA_SB * (t[1] ** 3)
            drad2 = 4.0 * (_RAD_EPS_A_M2[1] + eps_leak * _RAD_ZONE_WEIGHTS[1]) * SIGMA_SB * (t[2] ** 3)
            drad3 = 4.0 * (_RAD_EPS_A_M2[2] + eps_leak * _RAD_ZONE_WEIGHTS[2]) * SIGMA_SB * (t[3] ** 3)

            c0 = self._node_cp_j_per_k(0, t[0])
            c1 = self._node_cp_j_per_k(1, t[1])
            c2 = self._node_cp_j_per_k(2, t[2])
            c3 = self._node_cp_j_per_k(3, t[3])
            c4 = self._node_cp_j_per_k(4, t[4])

            sub = [0.0, -gamma_h * g01, -gamma_h * g12, -gamma_h * g23, -gamma_h * g34]
            sup = [-gamma_h * g01, -gamma_h * g12, -gamma_h * g23, -gamma_h * g34, 0.0]
            diag = [
                c0 + gamma_h * g01,
                c1 + gamma_h * (g01 + g12 + drad1),
                c2 + gamma_h * (g12 + g23 + drad2),
                c3 + gamma_h * (g23 + g34 + drad3),
                c4 + gamma_h * (g34 + max(dq2_dt, 0.0)),
            ]
            rhs = [-r for r in res]
            dt_step = _solve_tridiag_5(sub, diag, sup, rhs)

            # Damping to keep temperatures inside valid [T_MIN_K, T_MAX_K] support
            alpha = 1.0
            for i in range(5):
                if t[i] + alpha * dt_step[i] < T_MIN_K + 0.05:
                    alpha = min(alpha, max(0.05, (t[i] - (T_MIN_K + 0.05)) / max(-dt_step[i], 1e-12)))
                elif t[i] + alpha * dt_step[i] > T_MAX_K - 0.05:
                    alpha = min(alpha, max(0.05, ((T_MAX_K - 0.05) - t[i]) / max(dt_step[i], 1e-12)))
            for i in range(5):
                t[i] = min(max(t[i] + alpha * dt_step[i], T_MIN_K + 0.02), T_MAX_K - 0.02)

            if head_base is None and max(abs(alpha * d) for d in dt_step) <= 1e-12:
                break

        z_cur = stage_z(t[4])
        f, q_bg, q_cool, _ = self._rhs_thermal(
            t, t1_stage, t_screen_stage, z_cur, p_applied_w, sc
        )
        if head_base is not None:
            raise ArithmeticError(f"PRIDE stage failed at {t[4]} K: residuals {max_res}, {head_error_per_kg} (scaled J)")
        return t, f, z_cur, q_bg, q_cool, t1_stage

    def _integrate_substep(self, dt_sub: float, p_applied_w: float, sc: BenchmarkScenario) -> None:
        """Advance coupled thermal + Stage-1 + screen + memory states by one SDIRK2 substep."""
        gamma = _SDIRK2_GAMMA
        g_h = gamma * dt_sub
        w1 = 1.0 - gamma
        w2 = gamma

        # Auxiliary Stage-1 and radiation screen evolution (smooth first-order ODEs)
        tau1 = self._pride.warm_tau_s if self._pride is not None else 750.0
        tau_scr = 1050.0
        t1_eq_base = 48.0 + 0.04 * max(0.0, self._temps[4] - 4.2)
        t1_stage1 = (self._t1_k + g_h * t1_eq_base / tau1) / (1.0 + g_h / tau1)
        t1_end = (self._t1_k + dt_sub * t1_eq_base / tau1) / (1.0 + dt_sub / tau1)

        scr_cap = (
            self._config.t_init_k
            if sc.screen_init_k is None
            else min(self._config.t_init_k, float(sc.screen_init_k))
        )
        scr_offset = max(0.0, sc.screen_final_k - 48.0)
        scr_eq_1 = min(scr_cap, max(sc.screen_final_k, t1_stage1 + scr_offset))
        scr_eq_2 = min(scr_cap, max(sc.screen_final_k, t1_end + scr_offset))
        t_scr_1 = (self._t_screen_k + g_h * scr_eq_1 / tau_scr) / (1.0 + g_h / tau_scr)
        t_scr_2 = (self._t_screen_k + dt_sub * scr_eq_2 / tau_scr) / (1.0 + dt_sub / tau_scr)

        h_old = list(self._enthalpies)
        z_old = self._z_mem
        tau_mem = max(sc.memory_tau_s, 1.0)

        # Stage 1
        coupled = self._pride is not None and self._temps[4] <= self._pride.warm_k + 2.0
        t1_nodes, f1, z1, q_bg_1, q_cool_1, t1_stage1 = self._solve_sdirk2_stage(
            head_base=self._pride.enthalpy(self._t1_k) if coupled else None,
            h_base=h_old,
            t_guess=self._temps,
            t1_stage=t1_stage1,
            t_screen_stage=t_scr_1,
            z_base=z_old,
            z_coeff=0.0,
            gamma_h=g_h,
            p_applied_w=p_applied_w,
            sc=sc,
        )

        # Stage 2
        h_base_2 = [h_old[i] + w1 * dt_sub * f1[i] for i in range(5)]
        z_coeff_2 = w1 * dt_sub * (_z_eq(t1_nodes[4]) - z1) / tau_mem
        head_base = None
        if coupled:
            rate1 = self._pride.balance(t1_stage1, t1_nodes[4])
            head_base = self._pride.enthalpy(self._t1_k) + w1 * dt_sub * rate1
        t2_nodes, _f2, z2, q_bg_2, q_cool_2, t1_end = self._solve_sdirk2_stage(
            head_base=head_base,
            h_base=h_base_2,
            t_guess=t1_nodes,
            t1_stage=t1_end,
            t_screen_stage=t_scr_2,
            z_base=z_old,
            z_coeff=z_coeff_2,
            gamma_h=g_h,
            p_applied_w=p_applied_w,
            sc=sc,
        )

        h_new = [self._node_enthalpy_j(i, t2_nodes[i]) for i in range(5)]
        dh_step = sum(h_new) - sum(h_old)
        e_in_step = dt_sub * p_applied_w
        e_bg_step = dt_sub * (w1 * q_bg_1 + w2 * q_bg_2)
        e_cool_step = dt_sub * (w1 * q_cool_1 + w2 * q_cool_2)

        step_resid_w = abs((e_in_step + e_bg_step - e_cool_step) - dh_step) / max(dt_sub, 1e-12)

        if coupled:
            rate2 = self._pride.balance(t1_end, t2_nodes[4])
            head_resid_w = abs(
                (self._pride.enthalpy(t1_end) - self._pride.enthalpy(self._t1_k)) / dt_sub
                - w1 * rate1
                - w2 * rate2
            )
            step_resid_w = max(step_resid_w, head_resid_w)

        self._temps = t2_nodes
        self._enthalpies = h_new
        self._t1_k = t1_end
        self._t_screen_k = t_scr_2
        self._z_mem = z2

        self._cum_e_in_j += e_in_step
        self._cum_e_bg_j += e_bg_step
        self._cum_e_cool_j += e_cool_step
        cum_dh = sum(self._enthalpies) - self._h_init_total_j
        cum_resid_w = abs((self._cum_e_in_j + self._cum_e_bg_j - self._cum_e_cool_j) - cum_dh) / max(
            self._now_s + dt_sub, dt_sub
        )
        self._energy_ledger_max_residual_w = max(
            self._energy_ledger_max_residual_w, step_resid_w, cum_resid_w
        )

    def _apply_hardware_constraints(
        self,
        power_cmd_w: float,
        dt_s: float,
        actuator_mode: ActuatorMode = "TRACK",
    ) -> tuple[float, float, float]:
        """Enforce explicit TRIP latch, slew limits, thermal safety cut, and Keithley 2604B envelope."""
        cfg = self._config
        if actuator_mode == "TRIP":
            self._tripped = True
            return 0.0, 0.0, 0.0
        if self._tripped:
            return 0.0, 0.0, 0.0

        req = float(power_cmd_w) if math.isfinite(power_cmd_w) and power_cmd_w > 0.0 else 0.0

        # Hard physical thermal safety trip (aligned with planner thermal ceiling, bypasses slew_down)
        t_heater = self._temps[0]
        t_max_node = max(self._temps)
        if t_heater >= cfg.t_heater_max_safe_k - 3.0 or t_max_node >= cfg.t_max_safe_k - 3.0:
            return 0.0, 0.0, 0.0

        # Public thermal-ceiling alignment: if the causal heater estimate or Tf_top is already at/above
        # the planner's thermal ceiling and the caller commands a reduction, bypass slew_down so the
        # plant never applies power above the planner's thermal ceiling. At safe temperatures, normal
        # TRACK zero requests still obey slew_down (never inferring TRIP from power_cmd_w == 0).
        tf_top_pub = self._latest_good_value.get("Tf_top")
        t_heater_est_pub = (
            None
            if tf_top_pub is None
            else tf_top_pub + self._last_applied_power_w / _PUBLIC_NOMINAL_HEATER_G_W_PER_K
        )
        at_planner_thermal_ceiling = (
            (t_heater_est_pub is not None and t_heater_est_pub >= cfg.t_heater_max_safe_k - 3.0)
            or (tf_top_pub is not None and tf_top_pub >= cfg.t_heater_max_safe_k - 5.0)
        )

        # Slew-rate limits
        p_lo = (
            0.0
            if (at_planner_thermal_ceiling and req < self._last_applied_power_w)
            else max(0.0, self._last_applied_power_w - cfg.slew_down_w_per_s * dt_s)
        )
        p_hi = self._last_applied_power_w + cfg.slew_up_w_per_s * dt_s
        p_safe = min(max(req, p_lo), p_hi)

        p_capped = min(p_safe, cfg.p_max_w)
        p_a, p_b = allocate_ab_equal_current(
            p_capped,
            r_a=cfg.r_branch_a_ohm,
            r_b=cfg.r_branch_b_ohm,
            k_v=cfg.k_v,
            k_i=cfg.k_i,
        )
        return p_a + p_b, p_a, p_b

    def _true_channel_value(
        self,
        ch: str,
        temps: list[float],
        t1_k: float,
        t_screen_k: float,
        p_a_w: float,
        p_b_w: float,
    ) -> float:
        if ch == "T2":
            return temps[4]
        if ch == "T1":
            return t1_k
        if ch == "Tf_top":
            return temps[1]
        if ch == "Tf_mid":
            return temps[2]
        if ch == "Tf_bot":
            return temps[3]
        if ch == "T_screen":
            return t_screen_k
        if ch == "P_a":
            return p_a_w
        if ch == "P_b":
            return p_b_w
        raise KeyError(ch)

    def _synthesize_channel_value(
        self,
        ch: str,
        is_temp: bool,
        true_val: float,
        sample_time_s: float,
        ripple_weight: float,
    ) -> float:
        sc = self._require_scenario()
        rng = self._rngs[ch]
        if is_temp:
            dt_ou = max(0.0, sample_time_s - self._ou_time_s[ch])
            if dt_ou > 0.0 and sc.ou_noise_k > 0.0:
                tau = max(sc.ou_tau_s, 1e-3)
                phi = math.exp(-dt_ou / tau)
                std = sc.ou_noise_k * math.sqrt(max(0.0, 1.0 - phi * phi))
                self._ou_state[ch] = phi * self._ou_state[ch] + float(rng.normal(0.0, std))
                self._ou_time_s[ch] = sample_time_s
            ripple = (
                ripple_weight
                * sc.gm_ripple_amp_k
                * math.sin(2.0 * math.pi * sc.gm_ripple_hz * sample_time_s + self._ripple_phase[ch])
            )
            white = float(rng.normal(0.0, sc.white_noise_k)) if sc.white_noise_k > 0.0 else 0.0
            return max(0.5, true_val + sc.sensor_offset_common_k + self._ou_state[ch] + ripple + white)
        # Keithley 2604B power readback noise (very small, non-negative)
        sigma_p = 1e-4 * abs(true_val) + 1e-5
        return max(0.0, true_val + float(rng.normal(0.0, sigma_p)))

    def _accumulate_apertures(
        self,
        t_a: float,
        t_b: float,
        temps_a: list[float],
        temps_b: list[float],
        t1_a: float,
        t1_b: float,
        scr_a: float,
        scr_b: float,
        p_a_w: float,
        p_b_w: float,
    ) -> None:
        """Integrate each channel strictly over its aperture [t_sample - ap/2, t_sample + ap/2]
        and freeze the InputEvent as soon as the aperture closes, BEFORE transport delivery.

        Guarantees strict causality: any control change after aperture closure CANNOT affect
        an event that is still in transport delay (`[ap_end, available_time_s]`).
        """
        sc = self._require_scenario()
        cfg = self._config
        span = max(t_b - t_a, 1e-15)

        temp_interval = (
            float(sc.ls218_poll_interval_override_s)
            if sc.ls218_poll_interval_override_s is not None
            else cfg.ls218_poll_interval_s
        )
        for ch, unit, is_temp, _stagger, aperture_s, delay_s, ripple_weight, src_id, cal_id in _CHANNEL_SPECS:
            interval = temp_interval if is_temp else cfg.keithley_poll_interval_s
            while True:
                t_sample = self._next_sample_s[ch]
                ap_start = t_sample - 0.5 * aperture_s
                ap_end = t_sample + 0.5 * aperture_s
                if aperture_s <= 0.0:
                    if t_sample > t_b + 1e-12:
                        break
                    alpha = min(max((t_sample - t_a) / span, 0.0), 1.0)
                    interp_t = [temps_a[i] + alpha * (temps_b[i] - temps_a[i]) for i in range(5)]
                    true_val = self._true_channel_value(
                        ch,
                        interp_t,
                        t1_a + alpha * (t1_b - t1_a),
                        scr_a + alpha * (scr_b - scr_a),
                        p_a_w,
                        p_b_w,
                    )
                    closed = True
                else:
                    if ap_start >= t_b - 1e-12:
                        break
                    ov_a = max(t_a, ap_start)
                    ov_b = min(t_b, ap_end)
                    if ov_b > ov_a:
                        ov_dt = ov_b - ov_a
                        t_mid = 0.5 * (ov_a + ov_b)
                        alpha = min(max((t_mid - t_a) / span, 0.0), 1.0)
                        interp_t = [temps_a[i] + alpha * (temps_b[i] - temps_a[i]) for i in range(5)]
                        val_mid = self._true_channel_value(
                            ch,
                            interp_t,
                            t1_a + alpha * (t1_b - t1_a),
                            scr_a + alpha * (scr_b - scr_a),
                            p_a_w,
                            p_b_w,
                        )
                        self._ap_integral[ch] += val_mid * ov_dt
                        self._ap_duration[ch] += ov_dt
                    closed = t_b >= ap_end - 1e-12
                    if not closed:
                        break
                    true_val = (
                        self._ap_integral[ch] / self._ap_duration[ch]
                        if self._ap_duration[ch] > 0.0
                        else self._true_channel_value(ch, temps_b, t1_b, scr_b, p_a_w, p_b_w)
                    )
                    self._ap_integral[ch] = 0.0
                    self._ap_duration[ch] = 0.0

                self._conv_id[ch] += 1
                rng = self._rngs[ch]
                dropped = is_temp and sc.dropout_prob > 0.0 and float(rng.random()) < sc.dropout_prob
                if dropped:
                    quality: QualityFlag = "bad"
                    val = float("nan")
                else:
                    quality = "good"
                    val = self._synthesize_channel_value(
                        ch=ch,
                        is_temp=is_temp,
                        true_val=true_val,
                        sample_time_s=t_sample,
                        ripple_weight=ripple_weight,
                    )
                t_avail = max(t_sample, ap_end + delay_s)
                ev = InputEvent(
                    channel=ch,
                    conversion_id=self._conv_id[ch],
                    sample_time_s=t_sample,
                    available_time_s=t_avail,
                    aperture_s=aperture_s,
                    value=val,
                    unit=unit,
                    quality=quality,
                    calibration_id=cal_id,
                    source_id=src_id,
                )
                self._delivery_queue[ch].append(ev)
                self._next_sample_s[ch] += interval

    def _release_ready_events(self, t_now_s: float) -> None:
        """Deliver frozen events whose available_time_s <= t_now_s without recomputing values."""
        for ch, *_ in _CHANNEL_SPECS:
            q = self._delivery_queue[ch]
            if not q:
                continue
            still_in_flight: list[InputEvent] = []
            for ev in q:
                if ev.available_time_s <= t_now_s:
                    self._latest_event[ch] = ev
                    self._pending_events[ch].append(ev)
                    if ev.quality == "good" and math.isfinite(ev.value):
                        self._latest_good_value[ch] = ev.value
                else:
                    still_in_flight.append(ev)
            self._delivery_queue[ch] = still_in_flight

    def advance(
        self,
        power_cmd_w: float,
        dt_s: float | None = None,
        actuator_mode: ActuatorMode = "TRACK",
    ) -> PlantState:
        """Advance coupled thermal plant by dt_s under hardware constraints and release causal events."""
        sc = self._require_scenario()
        cfg = self._config
        step_dt = float(cfg.dt_control_s if dt_s is None else dt_s)
        if not math.isfinite(step_dt) or step_dt <= 0.0:
            raise ValueError(f"dt_s must be positive and finite, got {step_dt}")

        t_prev = self._now_s
        p_applied, p_a, p_b = self._apply_hardware_constraints(
            power_cmd_w, step_dt, actuator_mode=actuator_mode
        )
        p_thermal_w = p_applied * max(0.1, float(sc.power_gain_true))

        # Sub-step to maintain high 2nd-order accuracy across arbitrary dt_s while freezing
        # aperture integrals strictly inside each substep [t_sub_a, t_sub_b].
        max_sub = 0.5 if self._temps[4] <= 20.0 else 1.0
        if self._pride is not None and self._temps[4] <= 30:
            max_sub = min(max_sub, self._pride.max_cold_step_s)
        n_sub = max(1, math.ceil(step_dt / max_sub))
        dt_sub = step_dt / n_sub
        t_cursor = t_prev
        for _ in range(n_sub):
            temps_a = list(self._temps)
            t1_a = self._t1_k
            scr_a = self._t_screen_k
            self._integrate_substep(dt_sub, p_thermal_w, sc)
            t_next = t_cursor + dt_sub
            self._accumulate_apertures(
                t_cursor, t_next, temps_a, self._temps, t1_a, self._t1_k, scr_a, self._t_screen_k, p_a, p_b
            )
            t_cursor = t_next

        self._now_s = t_prev + step_dt
        self._last_applied_power_w = p_applied
        self._power_a_w = p_a
        self._power_b_w = p_b
        self._energy_delivered_j += p_applied * step_dt
        self._plant_step_index += 1

        # Deliver frozen events whose available_time_s <= now_s
        self._release_ready_events(self._now_s)

        # Record evaluator-only truth history at ~1 s resolution (plus horizon end)
        if self._now_s - self._last_hist_record_s >= 1.0 - 1e-9 or self._now_s >= cfg.max_horizon_s:
            qc, q2_eff, bg = self._instantaneous_diagnostics(
                self._temps, self._t1_k, self._t_screen_k, self._z_mem
            )
            self._hist_t_s.append(self._now_s)
            self._hist_t2_k.append(self._temps[4])
            self._hist_qc_w.append(qc)
            self._hist_q2_w.append(q2_eff)
            self._hist_bg_w.append(bg)
            self._last_hist_record_s = self._now_s

        return self.state()

    def effective_power_gain(self) -> float:
        """Auditor-only effective thermal power gain (`dE_absorbed / dE_AB`) from generator config."""
        sc = self._require_scenario()
        return max(0.1, float(sc.power_gain_true))

    def observe(self) -> list[InputEvent]:
        """Return currently observable instrument events.

        Emits all newly released ADC conversions since the previous `observe()` call, and repeats
        the previous `conversion_id` for channels that have not produced a new conversion yet so
        `ObservationLedger` exercises strict deduplication.
        """
        self._require_scenario()
        out: list[InputEvent] = []
        for ch, *_ in _CHANNEL_SPECS:
            pending = self._pending_events.get(ch)
            if pending:
                out.extend(pending)
                pending.clear()
            elif ch in self._latest_event:
                out.append(self._latest_event[ch])
        return out

    @property
    def tripped(self) -> bool:
        """Public latched hardware-trip status (never infer from private attributes)."""
        return bool(self._tripped)

    @property
    def actuator_mode(self) -> ActuatorMode:
        """Public latched actuator mode (`TRIP` once tripped, `TRACK` otherwise)."""
        return "TRIP" if self._tripped else "TRACK"

    def state(self) -> PlantState:
        """Return publicly observable telemetry snapshot (strictly zero hidden truth)."""
        cfg = self._config
        tf_top = self._latest_good_value.get("Tf_top")
        heater_est = (
            None
            if tf_top is None
            else tf_top + self._last_applied_power_w / _PUBLIC_NOMINAL_HEATER_G_W_PER_K
        )
        return PlantState(
            now_s=self._now_s,
            last_applied_power_w=self._last_applied_power_w,
            power_a_w=self._power_a_w,
            power_b_w=self._power_b_w,
            t2_latest_k=self._latest_good_value.get("T2"),
            t1_latest_k=self._latest_good_value.get("T1"),
            tf_top_latest_k=tf_top,
            tf_mid_latest_k=self._latest_good_value.get("Tf_mid"),
            tf_bot_latest_k=self._latest_good_value.get("Tf_bot"),
            t_screen_latest_k=self._latest_good_value.get("T_screen"),
            heater_temp_est_k=heater_est,
            virtual_body_t_k=None,
            energy_delivered_j=self._energy_delivered_j,
            done=self._now_s >= cfg.max_horizon_s - 1e-9,
            actuator_mode="TRIP" if self._tripped else "TRACK",
            tripped=bool(self._tripped),
        )

    def truth_for_evaluator(
        self,
        t_grid_k: Sequence[float] | None = None,
    ) -> TruthReference:
        """Return evaluator-only hidden ground truth and exact signed energy ledger residual."""
        sc = self._require_scenario()
        grid = DEFAULT_T_GRID_K if t_grid_k is None else validate_t_grid_k(t_grid_k)
        # Nominal stationary slice at T1 = 50 K. Path truth uses actual T1 in history_q2_w.
        q2_true = tuple(
            self._pride.cooling(50.0, t, true_q2_curve_w(t, sc))
            if self._pride is not None
            else true_q2_curve_w(t, sc)
            for t in grid
        )
        rad_cold = sum(_RAD_EPS_A_M2) * SIGMA_SB * (sc.screen_final_k**4 - 4.5**4)
        rad_leak_cold = max(0.0, float(sc.warm_rad_leak_eps_a_m2)) * SIGMA_SB * (300.0**4 - 4.5**4)
        return TruthReference(
            scenario_id=sc.scenario_id,
            t_grid_k=grid,
            q2_true_w=q2_true,
            background_true_w=sc.background_b0_w + rad_cold + rad_leak_cold,
            contact_g20_w_per_k=sc.contact_g20_w_per_k,
            heater_contact_w_per_k=sc.heater_contact_w_per_k,
            cp_scale_true=sc.cp_scale,
            memory_strength_w=sc.memory_strength_w,
            memory_tau_s=sc.memory_tau_s,
            screen_final_k=sc.screen_final_k,
            gm_ripple_amp_k=sc.gm_ripple_amp_k,
            is_out_of_model=sc.is_out_of_model,
            energy_ledger_max_residual_w=self._energy_ledger_max_residual_w,
            history_t_s=tuple(self._hist_t_s),
            history_t2_k=tuple(self._hist_t2_k),
            history_qc_w=tuple(self._hist_qc_w),
            history_q2_w=tuple(self._hist_q2_w),
            history_background_w=tuple(self._hist_bg_w),
        )


def make_benchmark_scenarios() -> list[BenchmarkScenario]:
    """Return deterministic paired benchmark suite: 8 dev, 12 held_out, and 16 out-of-model stress scenarios."""
    scenarios: list[BenchmarkScenario] = []

    # --- 8 Development scenarios (deterministic, in-model prior predictive spread) ---
    dev_specs = [
        # (id, seed, scale, tilt, b0, scr, g20, gh, ripple, white, ou, offset)
        ("dev_01_nominal", 1001, 1.00, 0.00, 0.06, 82.0, 1.15, 0.85, 0.025, 0.0020, 0.005, 0.000),
        ("dev_02_strong_cooler", 1002, 1.12, 0.05, 0.05, 76.0, 1.35, 0.95, 0.020, 0.0018, 0.004, 0.010),
        ("dev_03_weak_cooler", 1003, 0.88, -0.06, 0.09, 88.0, 0.95, 0.78, 0.030, 0.0025, 0.006, -0.010),
        ("dev_04_positive_tilt", 1004, 1.03, 0.12, 0.07, 80.0, 1.25, 0.90, 0.022, 0.0020, 0.005, 0.015),
        ("dev_05_negative_tilt", 1005, 0.96, -0.12, 0.08, 86.0, 1.05, 0.82, 0.028, 0.0022, 0.006, -0.015),
        ("dev_06_low_contact", 1006, 1.01, 0.03, 0.06, 84.0, 0.78, 0.72, 0.032, 0.0025, 0.007, 0.005),
        ("dev_07_high_contact", 1007, 0.94, -0.04, 0.04, 72.0, 1.60, 1.10, 0.018, 0.0015, 0.003, -0.005),
        ("dev_08_elevated_bg", 1008, 1.06, -0.08, 0.13, 94.0, 1.10, 0.85, 0.035, 0.0030, 0.007, 0.020),
    ]
    for sid, seed, sc_s, tilt, b0, scr, g20, gh, rip, wn, ou, off in dev_specs:
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                seed=seed,
                split="dev",
                cooler_scale=sc_s,
                cooler_tilt=tilt,
                background_b0_w=b0,
                screen_final_k=scr,
                contact_g20_w_per_k=g20,
                heater_contact_w_per_k=gh,
                cp_scale=1.0,
                memory_strength_w=0.0,
                memory_tau_s=45.0,
                gm_ripple_amp_k=rip,
                gm_ripple_hz=1.2,
                white_noise_k=wn,
                ou_noise_k=ou,
                ou_tau_s=20.0,
                sensor_offset_common_k=off,
                dropout_prob=0.0,
                is_out_of_model=False,
            )
        )

    # --- 12 Held-out scenarios (independent deterministic draws from prior predictive family) ---
    rng_ho = np.random.default_rng(20260412)
    for idx in range(1, 13):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=f"held_out_{idx:02d}",
                seed=2000 + idx,
                split="held_out",
                cooler_scale=float(np.clip(rng_ho.normal(1.0, 0.075), 0.82, 1.18)),
                cooler_tilt=float(np.clip(rng_ho.normal(0.0, 0.085), -0.18, 0.18)),
                background_b0_w=float(np.clip(rng_ho.uniform(0.03, 0.14), 0.02, 0.18)),
                screen_final_k=float(rng_ho.uniform(68.0, 96.0)),
                contact_g20_w_per_k=float(rng_ho.uniform(0.75, 1.65)),
                heater_contact_w_per_k=float(rng_ho.uniform(0.65, 1.15)),
                cp_scale=1.0,
                memory_strength_w=0.0,
                memory_tau_s=45.0,
                gm_ripple_amp_k=float(rng_ho.uniform(0.015, 0.042)),
                gm_ripple_hz=1.2,
                white_noise_k=float(rng_ho.uniform(0.0015, 0.0035)),
                ou_noise_k=float(rng_ho.uniform(0.003, 0.008)),
                ou_tau_s=float(rng_ho.uniform(15.0, 30.0)),
                sensor_offset_common_k=float(rng_ho.uniform(-0.025, 0.025)),
                dropout_prob=0.0,
                is_out_of_model=False,
            )
        )

    # --- 6 Out-of-model Stress scenarios ---
    scenarios.extend(
        [
            BenchmarkScenario(
                scenario_id="stress_01_cp_scale_high",
                seed=3001,
                split="stress",
                cooler_scale=1.02,
                cooler_tilt=0.04,
                background_b0_w=0.07,
                screen_final_k=84.0,
                contact_g20_w_per_k=1.10,
                heater_contact_w_per_k=0.85,
                cp_scale=1.12,
                memory_strength_w=0.0,
                memory_tau_s=45.0,
                gm_ripple_amp_k=0.028,
                sensor_offset_common_k=0.01,
                is_out_of_model=True,
            ),
            BenchmarkScenario(
                scenario_id="stress_02_cp_scale_low",
                seed=3002,
                split="stress",
                cooler_scale=0.95,
                cooler_tilt=-0.05,
                background_b0_w=0.06,
                screen_final_k=80.0,
                contact_g20_w_per_k=1.20,
                heater_contact_w_per_k=0.85,
                cp_scale=0.88,
                memory_strength_w=0.0,
                memory_tau_s=45.0,
                gm_ripple_amp_k=0.025,
                sensor_offset_common_k=-0.01,
                is_out_of_model=True,
            ),
            BenchmarkScenario(
                scenario_id="stress_03_bare_amg6_165k",
                seed=3003,
                split="stress",
                cooler_scale=0.98,
                cooler_tilt=-0.03,
                background_b0_w=0.14,
                screen_final_k=165.0,
                contact_g20_w_per_k=1.05,
                heater_contact_w_per_k=0.80,
                cp_scale=1.00,
                memory_strength_w=0.10,
                memory_tau_s=60.0,
                gm_ripple_amp_k=0.030,
                is_out_of_model=True,
            ),
            BenchmarkScenario(
                scenario_id="stress_04_strong_memory",
                seed=3004,
                split="stress",
                cooler_scale=1.04,
                cooler_tilt=0.06,
                background_b0_w=0.07,
                screen_final_k=84.0,
                contact_g20_w_per_k=1.15,
                heater_contact_w_per_k=0.85,
                cp_scale=1.00,
                memory_strength_w=0.85,
                memory_tau_s=90.0,
                gm_ripple_amp_k=0.025,
                is_out_of_model=True,
            ),
            BenchmarkScenario(
                scenario_id="stress_05_high_ripple_dropout",
                seed=3005,
                split="stress",
                cooler_scale=0.97,
                cooler_tilt=0.05,
                background_b0_w=0.08,
                screen_final_k=86.0,
                contact_g20_w_per_k=1.00,
                heater_contact_w_per_k=0.82,
                cp_scale=1.02,
                memory_strength_w=0.15,
                memory_tau_s=50.0,
                gm_ripple_amp_k=0.090,
                white_noise_k=0.006,
                ou_noise_k=0.015,
                ou_tau_s=25.0,
                dropout_prob=0.12,
                is_out_of_model=True,
            ),
            BenchmarkScenario(
                scenario_id="stress_06_weak_heater_contact",
                seed=3006,
                split="stress",
                cooler_scale=0.92,
                cooler_tilt=-0.07,
                background_b0_w=0.09,
                screen_final_k=90.0,
                contact_g20_w_per_k=0.60,
                heater_contact_w_per_k=0.35,
                cp_scale=1.03,
                memory_strength_w=0.35,
                memory_tau_s=75.0,
                gm_ripple_amp_k=0.035,
                sensor_offset_common_k=0.04,
                is_out_of_model=True,
            ),
            BenchmarkScenario(
                scenario_id="stress_07_t1_direct_coupling",
                seed=3007,
                split="stress",
                cooler_scale=1.00,
                cooler_tilt=0.00,
                background_b0_w=0.08,
                screen_final_k=95.0,
                contact_g20_w_per_k=1.10,
                heater_contact_w_per_k=0.85,
                cp_scale=1.00,
                memory_strength_w=0.25,
                memory_tau_s=65.0,
                gm_ripple_amp_k=0.030,
                t1_coupling_w_per_k=0.018,
                is_out_of_model=True,
            ),
            # --- 9 Isolated generator-only stress scenarios (paired to dev_01_nominal, seed=1001) ---
            BenchmarkScenario(
                scenario_id="stress_08_bg_split_85_15",
                seed=1001,
                split="stress",
                background_b0_w=0.180,
                background_fix_frac=0.85,
                is_out_of_model=True,
                q2_shape_distortion=False,
                origin="test_only",
            ),
            BenchmarkScenario(
                scenario_id="stress_09_heavy_stage2_095kg",
                seed=1001,
                split="stress",
                stage2_mass_cu_kg_override=0.950,
                is_out_of_model=True,
                q2_shape_distortion=False,
                origin="test_only",
            ),
            BenchmarkScenario(
                scenario_id="stress_10_cp_bump_9k",
                seed=1001,
                split="stress",
                cp_bump_amp=0.08,
                cp_bump_t_k=9.0,
                cp_bump_sigma_ln=0.45,
                is_out_of_model=True,
                q2_shape_distortion=False,
                origin="test_only",
            ),
            BenchmarkScenario(
                scenario_id="stress_11_contact_crossover",
                seed=1001,
                split="stress",
                contact_g20_w_per_k=1.15,
                contact_exp_cold=0.80,
                contact_exp_warm=0.35,
                contact_crossover_k=20.0,
                is_out_of_model=True,
                q2_shape_distortion=False,
                origin="test_only",
            ),
            BenchmarkScenario(
                scenario_id="stress_11b_adr0020_contact",
                seed=1001,
                split="stress",
                contact_g20_w_per_k=1.47,
                contact_exp_cold=1.10,
                contact_exp_warm=1.10,
                screen_init_k=78.0,
                screen_final_k=78.0,
                is_out_of_model=True,
                q2_shape_distortion=False,
                origin="test_only",
            ),
            BenchmarkScenario(
                scenario_id="stress_12_warm_rad_leak",
                seed=1001,
                split="stress",
                warm_rad_leak_eps_a_m2=2.0e-4,
                is_out_of_model=True,
                q2_shape_distortion=False,
                origin="test_only",
            ),
            BenchmarkScenario(
                scenario_id="stress_13_weak_heater_memory",
                seed=1001,
                split="stress",
                heater_contact_w_per_k=0.35,
                memory_strength_w=0.85,
                memory_tau_s=90.0,
                is_out_of_model=True,
                q2_shape_distortion=False,
                origin="test_only",
            ),
            BenchmarkScenario(
                scenario_id="stress_14_ss304_bom_cold",
                seed=1001,
                split="stress",
                ss304_fasteners_kg_override=0.0856,
                ss304_stage2_kg_override=0.120,
                is_out_of_model=True,
                q2_shape_distortion=False,
                origin="test_only",
            ),
            BenchmarkScenario(
                scenario_id="stress_15_ripple_1hz_150mk",
                seed=1001,
                split="stress",
                gm_ripple_hz=1.0,
                gm_ripple_amp_k=0.150,
                screen_init_k=78.0,
                screen_final_k=78.0,
                is_out_of_model=True,
                q2_shape_distortion=False,
                origin="test_only",
            ),
        ]
    )

    return scenarios


__all__ = [
    "CoupledCryoPlant",
    "make_benchmark_scenarios",
]
