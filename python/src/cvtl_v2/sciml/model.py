"""Forward cryogenic calorimeter ODE model, GP prior Cholesky kernels, and target evaluation."""

from __future__ import annotations

import itertools
import math

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

from .. import _oed_thermal as oed
from ..materials import _segment
from ..thermal import SIGMA
from .observation import (
    _build_obs_event_schedule,
    _innovations,
    _multivariate_innovations,
    correlated_ar1_loglik_jax,
)
from .physics import (
    _GL8_W,
    _GL8_X,
    _T_EXT_MAX,
    _T_EXT_MIN,
    _ZERO_POWER_NOISE_TOL_W,
    _cp_nist_smooth,
    _cp_ss304_smooth,
    _enthalpy_ops,
    _heater_enthalpy_ops,
    _k_diff,
    _pchip_coeffs,
    _softplus_floor,
)


def _clamp_jump_step(jumps_tuple: tuple[float, ...], t0, args, made_jump):
    """Clamp right-held power interval to the active segment and invalidate FSAL at jump knots."""
    if not jumps_tuple:
        return args, made_jump
    t0_val = jax.lax.stop_gradient(t0)
    jumps = jnp.asarray((*jumps_tuple, np.inf), dtype=jnp.float64)
    left_limits = jnp.asarray((*np.nextafter(jumps_tuple, -np.inf), np.inf))
    i = jnp.searchsorted(jumps, t0_val, side="right")
    at_jump = jnp.any(jnp.abs(jumps[:-1] - t0_val) <= 1e-12)
    return (args[0], left_limits[i]), (made_jump | at_jump)


class _JumpKvaerno3(dfx.Kvaerno3):
    """L-stable 3rd-order ESDIRK solver clamping right-held power signals and FSAL at power-jump knots."""

    jumps: tuple[float, ...] = eqx.field(static=True, default=())

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        args, made_jump = _clamp_jump_step(self.jumps, t0, args, made_jump)
        return super().step(terms, t0, t1, y0, args, solver_state, made_jump)


class _JumpKvaerno5Fixed(dfx.Kvaerno5):
    """L-stable 5th-order ESDIRK solver clamping right-held power signals and FSAL at power-jump knots."""

    jumps: tuple[float, ...] = eqx.field(static=True, default=())

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        args, made_jump = _clamp_jump_step(self.jumps, t0, args, made_jump)
        return super().step(terms, t0, t1, y0, args, solver_state, made_jump)


def _build_graded_step_grid(
    times: np.ndarray,
    jumps: np.ndarray,
    *,
    max_dt_s: float,
    n_sub_jump: int,
) -> np.ndarray:
    """Build deterministic fixed step grid hitting all knots/jumps with geometric boundary layers.

    Eliminates PIDController step-switching discontinuities under AD/FD/L-BFGS/NUTS while
    resolving stiff millisecond heater transients after t0 and every power jump.
    """
    t_arr = np.asarray(times, dtype=float)
    pts: list[np.ndarray] = [t_arr]
    anchors = np.unique(np.r_[t_arr[0], np.asarray(jumps, dtype=float)])
    for t_a in anchors:
        idx = int(np.searchsorted(t_arr, t_a, side="right"))
        if idx >= len(t_arr):
            continue
        seg_len = float(t_arr[idx] - t_a)
        if seg_len > 1e-6 and n_sub_jump > 0:
            dt_lo = min(2e-3, 0.02 * seg_len)
            dt_hi = min(0.5 * seg_len, 5.0)
            if dt_hi > dt_lo * 1.1:
                pts.append(t_a + np.geomspace(dt_lo, dt_hi, n_sub_jump))
    base = np.unique(np.concatenate(pts))
    extra: list[np.ndarray] = []
    for a, b in itertools.pairwise(base):
        if b - a > max_dt_s:
            n_seg = math.ceil((b - a) / max_dt_s)
            extra.append(np.linspace(a, b, n_seg + 1)[1:-1])
    if extra:
        base = np.unique(np.concatenate([base, *extra]))
    # Coalesce near-duplicate floating-point points (< 1e-12 s) while keeping exact endpoints
    cleaned = [float(t_arr[0])]
    t_end = float(t_arr[-1])
    for tv in base[1:]:
        tf = float(tv)
        if tf >= t_end - 1e-12:
            break
        if tf - cleaned[-1] >= 1e-12:
            cleaned.append(tf)
    if t_end - cleaned[-1] < 1e-12 and len(cleaned) > 1:
        cleaned[-1] = t_end
    else:
        cleaned.append(t_end)
    return np.asarray(cleaned, dtype=float)


def build_gp_prior_cholesky(
    knots_k: tuple[float, ...],
    *,
    alpha_sd: float = 0.05,
    beta_sd: float = 0.80,
    alpha_length_scale_lnt: float = 1.5,
    beta_length_scale_lnt: float = 1.5,
    kernel: str = "matern32",
    other_sds: np.ndarray | list[float],
    jitter: float = 1e-10,
) -> np.ndarray:
    """Build lower-triangular prior Cholesky factor with GP correlation across ln(T) knots.

    Parameter ordering matches ``BayesV2Model``:
    ``[alpha_1..K, beta_1..K, *other_sds]``.
    """
    if kernel not in {"matern12", "matern32", "rbf", "diagonal"}:
        raise ValueError(f"unsupported GP kernel: {kernel}")
    ln_t = np.log(np.asarray(knots_k, dtype=float))
    dist = np.abs(ln_t[:, None] - ln_t[None, :])

    def cov_block(sd: float, ell: float) -> np.ndarray:
        if kernel == "diagonal" or len(ln_t) == 1:
            return np.eye(len(ln_t)) * (sd**2)
        r = dist / max(ell, 1e-6)
        if kernel == "matern12":
            kmat = np.exp(-r)
        elif kernel == "matern32":
            s3 = math.sqrt(3.0) * r
            kmat = (1.0 + s3) * np.exp(-s3)
        else:
            kmat = np.exp(-0.5 * r * r)
        return (sd**2) * kmat + jitter * np.eye(len(ln_t))

    other = np.asarray(other_sds, dtype=float)
    if other.ndim != 1 or np.any(other <= 0) or not np.isfinite(other).all():
        raise ValueError("other_sds must be 1D finite positive values")
    k = len(ln_t)
    dim = 2 * k + other.size
    cov = np.zeros((dim, dim), dtype=float)
    cov[:k, :k] = cov_block(alpha_sd, alpha_length_scale_lnt)
    cov[k : 2 * k, k : 2 * k] = cov_block(beta_sd, beta_length_scale_lnt)
    cov[2 * k :, 2 * k :] = np.diag(other**2)
    return np.linalg.cholesky(cov)

class BayesV2Model:
    """Smooth-gradient 4-node cryogenic calorimeter ODE model with correlated noise and topology support."""

    def __init__(
        self,
        times_s,
        forcing,
        assembly_si,
        initial_k,
        sensor_nodes,
        windows_s,
        theta0,
        prior_cholesky,
        white_sd: float,
        corr_sd: float,
        tau_s: float,
        *,
        rtol: float = 1e-8,
        knots_k=oed.KNOTS_K,
        fit_eta: bool = True,
        fit_rrr: bool = False,
        background_unknown: bool = False,
        adjoint: str = "direct",
        max_steps: int | None = None,
        smooth_forcing: bool = True,
        heater_cp_table: tuple[np.ndarray, np.ndarray] | None = None,
        ss304_mass_by_node: tuple[float, float, float] = (0.0, 0.0, 0.0),
        topology: str = "serial",
        rad_fractions: tuple[float, float, float] = (0.25, 0.55, 0.20),
        channel_corr: float = 0.0,
        eta_min: float = 0.0,
        obs_times_s: np.ndarray | None = None,
        solver: str = "kvaerno5",
        step_mode: str = "fixed",
        max_dt_s: float | None = None,
        n_sub_jump: int | None = None,
        cold_lead_loss_fraction: float = 0.0,
        r_cold_lead_ohm: float = 0.0,
        r_heater_ohm: float | None = None,
        g_mli_w_per_k: float = 0.0,
    ):
        """Initialize the 4-node cryogenic calorimeter ODE model.

        Notes on optional parasitic terms:
        - ``r_heater_ohm`` defaults to ``None`` (no silent stand resistance assumption). Whenever
          ``r_cold_lead_ohm > 0``, callers (including CLI/config adapters) must explicitly provide
          a finite positive ``r_heater_ohm`` matching the actual powered heater resistance at the
          four-wire ``heater_sense`` boundary, or supply ``cold_lead_loss_fraction`` directly.
        - ``q_lead = cold_lead_frac * P`` deposits uniform-wire Joule heat onto ``cu_hot`` under
          constant-property 50/50 split; it does not apply to arbitrary thermal anchors or ``R(T)``.
        - ``g_mli_w_per_k`` adds a local linear MLI spacer conductance distributed by ``rad_fractions``.
        """
        self.times_s = np.asarray(times_s, dtype=float)
        self.forcing = np.asarray(forcing, dtype=float)
        self.assembly = np.asarray(assembly_si, dtype=float)
        self.initial_k = np.asarray(initial_k, dtype=float)
        self.sensor_nodes = tuple(map(int, sensor_nodes))
        self.windows_s = np.asarray(windows_s, dtype=float)
        self.theta0 = np.asarray(theta0, dtype=float)
        self.prior_cholesky = np.asarray(prior_cholesky, dtype=float)
        self.white_sd = float(white_sd)
        self.corr_sd = float(corr_sd)
        self.tau_s = float(tau_s)
        if not (math.isfinite(self.white_sd) and math.isfinite(self.corr_sd) and math.isfinite(self.tau_s)):
            raise ValueError("white_sd, corr_sd, and tau_s must be finite")
        if self.white_sd < 0.0 or self.corr_sd < 0.0 or (self.white_sd + self.corr_sd) <= 0.0:
            raise ValueError("white_sd and corr_sd must be nonnegative with white_sd + corr_sd > 0")
        if self.tau_s <= 0.0:
            raise ValueError("tau_s must be strictly positive")
        self.rtol = float(rtol)
        self.knots_k = tuple(map(float, knots_k))
        self.fit_eta = bool(fit_eta)
        self.fit_rrr = bool(fit_rrr)
        self.background_unknown = bool(background_unknown)
        self.adjoint = str(adjoint)
        self.smooth_forcing = bool(smooth_forcing)
        self.heater_cp_table = (
            (np.asarray(heater_cp_table[0], dtype=float), np.asarray(heater_cp_table[1], dtype=float))
            if heater_cp_table is not None
            else None
        )
        self.ss304_mass_by_node = np.asarray(ss304_mass_by_node, dtype=float)
        if self.ss304_mass_by_node.shape != (3,) or np.any(self.ss304_mass_by_node < 0) or not np.isfinite(self.ss304_mass_by_node).all():
            raise ValueError("ss304_mass_by_node must be 3 finite nonnegative masses [kg]")
        if topology not in {"serial", "c1_t_branch"}:
            raise ValueError(f"unsupported topology: {topology!r} (expected 'serial' or 'c1_t_branch')")
        self.topology = topology
        self.rad_fractions = np.asarray(rad_fractions, dtype=float)
        if self.rad_fractions.shape != (3,) or np.any(self.rad_fractions < 0) or not math.isclose(float(self.rad_fractions.sum()), 1.0, abs_tol=1e-6):
            raise ValueError("rad_fractions must be 3 nonnegative floats summing to 1.0")
        self.channel_corr = float(channel_corr)
        if not (0.0 <= self.channel_corr < 0.98):
            raise ValueError("channel_corr must lie in [0.0, 0.98)")
        self.eta_min = float(eta_min)
        if self.eta_min < 0.0:
            raise ValueError("eta_min must be nonnegative")
        self.cold_lead_loss_fraction = float(cold_lead_loss_fraction)
        self.r_cold_lead_ohm = float(r_cold_lead_ohm)
        self.r_heater_ohm = None if r_heater_ohm is None else float(r_heater_ohm)
        self.g_mli_w_per_k = float(g_mli_w_per_k)
        if not (
            math.isfinite(self.cold_lead_loss_fraction)
            and math.isfinite(self.r_cold_lead_ohm)
            and math.isfinite(self.g_mli_w_per_k)
            and (self.r_heater_ohm is None or math.isfinite(self.r_heater_ohm))
        ):
            raise ValueError("cold_lead_loss_fraction, r_cold_lead_ohm, r_heater_ohm, and g_mli_w_per_k must be finite")
        if self.cold_lead_loss_fraction < 0.0 or self.r_cold_lead_ohm < 0.0 or self.g_mli_w_per_k < 0.0:
            raise ValueError("cold_lead_loss_fraction, r_cold_lead_ohm, and g_mli_w_per_k must be nonnegative")
        if self.r_heater_ohm is not None and self.r_heater_ohm <= 0.0:
            raise ValueError("r_heater_ohm must be strictly positive")
        if self.cold_lead_loss_fraction > 0.0 and self.r_cold_lead_ohm > 0.0:
            raise ValueError("specify at most one of cold_lead_loss_fraction or r_cold_lead_ohm")
        if self.r_cold_lead_ohm > 0.0 and self.r_heater_ohm is None:
            raise ValueError("r_heater_ohm must be explicitly provided and strictly positive when r_cold_lead_ohm > 0")
        if self.cold_lead_loss_fraction > 0.0:
            self.effective_cold_lead_fraction = self.cold_lead_loss_fraction
        elif self.r_cold_lead_ohm > 0.0:
            assert self.r_heater_ohm is not None
            self.effective_cold_lead_fraction = 0.5 * self.r_cold_lead_ohm / self.r_heater_ohm
        else:
            self.effective_cold_lead_fraction = 0.0
        if solver not in {"kvaerno3", "kvaerno5"}:
            raise ValueError(f"unsupported solver: {solver!r} (expected 'kvaerno3' or 'kvaerno5')")
        self.solver = str(solver)
        if step_mode not in {"fixed", "adaptive"}:
            raise ValueError(f"unsupported step_mode: {step_mode!r} (expected 'fixed' or 'adaptive')")
        self.step_mode = str(step_mode)
        if max_dt_s is not None:
            max_dt_val = float(max_dt_s)
            if not math.isfinite(max_dt_val) or max_dt_val <= 0.0:
                raise ValueError("max_dt_s must be finite and strictly positive")
            self.max_dt_s: float | None = max_dt_val
        else:
            self.max_dt_s = None
        if n_sub_jump is not None:
            if not isinstance(n_sub_jump, int) or n_sub_jump < 0:
                raise ValueError("n_sub_jump must be a nonnegative integer")
            self.n_sub_jump: int | None = int(n_sub_jump)
        else:
            self.n_sub_jump = None
        self.obs_times_s = None if obs_times_s is None else np.asarray(obs_times_s, dtype=float)
        if self.obs_times_s is not None:
            if self.obs_times_s.shape != (len(self.times_s), len(self.sensor_nodes)):
                raise ValueError("obs_times_s must have shape (len(times_s), len(sensor_nodes))")
            if not np.all(np.isfinite(self.obs_times_s)):
                raise ValueError("obs_times_s must contain only finite timestamps")
            self._obs_event_schedule = _build_obs_event_schedule(self.obs_times_s)
            self._obs_event_schedule_j = (
                jnp.asarray(self._obs_event_schedule[0], dtype=jnp.float64),
                jnp.asarray(self._obs_event_schedule[1], dtype=jnp.int32),
                jnp.asarray(self._obs_event_schedule[2], dtype=bool),
            )
        else:
            self._obs_event_schedule = None
            self._obs_event_schedule_j = None

        k = len(self.knots_k)
        n = len(self.sensor_nodes)
        if self.times_s.ndim != 1 or len(self.times_s) < 2 or np.any(np.diff(self.times_s) <= 0):
            raise ValueError("times_s must be strictly increasing with >= 2 points")
        if self.forcing.shape != (len(self.times_s), 4) or not np.isfinite(self.forcing).all():
            raise ValueError("forcing must be finite (N, 4): [T2, T_screen, T_intercept, P_h]")
        if np.any(self.forcing[:, 3] < -_ZERO_POWER_NOISE_TOL_W):
            raise ValueError(
                "forcing heater power must be >= -0.5 mW ADC zero-offset tolerance "
                "(negative dissipative heater power rejected fail-closed)"
            )
        if self.assembly.shape != (6,) or np.any(self.assembly <= 0):
            raise ValueError("assembly_si must be 6 positive floats: [m_top, m_mid, m_bot, C_heater, A/L_1, A/L_2]")
        if self.initial_k.shape != (4,) or np.any((self.initial_k < 2.2) | (self.initial_k > 325.0)):
            raise ValueError("initial_k must be 4 temperatures in [2.2, 325.0] K")
        if self.windows_s.ndim != 2 or self.windows_s.shape[1] != 2:
            raise ValueError("windows_s must have shape (M, 2)")
        idx = np.searchsorted(self.times_s, self.windows_s)
        if np.any(idx >= len(self.times_s)) or not np.array_equal(self.times_s[idx], self.windows_s):
            raise ValueError("window endpoints must lie on times_s grid")
        self._indices = idx

        p = self.theta0.size
        base = 2 * k + 9 + n + int(self.fit_rrr) + int(self.fit_eta)
        self._has_common = p == base + 1
        if p not in (base, base + 1):
            raise ValueError(f"theta0 length {p} incompatible with expected {base} (or {base + 1} with common offset)")
        if self.prior_cholesky.shape != (p, p) or not np.allclose(self.prior_cholesky, np.tril(self.prior_cholesky)):
            raise ValueError("prior_cholesky must be lower-triangular (p, p)")
        if np.any(np.diag(self.prior_cholesky) <= 0):
            raise ValueError("prior_cholesky diagonal must be strictly positive")

        self.dimension = p
        self._rrr_idx = (p - 1 - int(self.fit_eta)) if self.fit_rrr else None
        self.parameter_names = (
            *(f"alpha_{i + 1}" for i in range(k)),
            *(f"beta_{i + 1}" for i in range(k)),
            "ln_G_hf",
            "ln_k_Cu",
            "ln_eps_A",
            "ln_G_wire",
            "B0_W",
            "delta_T_screen_K",
            "delta_T_intercept_K",
            "delta_T2_K",
            "delta_P_fraction",
            *(f"delta_T_sensor_{i}_K" for i in self.sensor_nodes),
            *(("delta_T_common_K",) if self._has_common else ()),
            *(("ln_RRR",) if self.fit_rrr else ()),
            *(("ln_eta",) if self.fit_eta else ()),
        )
        self._pchip = _pchip_coeffs(self.times_s, self.forcing[:, :3])
        self._max_steps = max_steps
        self.effective_max_dt_s: float | None = None
        self.effective_n_sub_jump: int | None = None
        self._simulate, self._simulate_with_diag = self._build(self.adjoint, max_steps)
        self._simulate_jvp, _ = self._build("forward", max_steps)

    def theta(self, z):
        return jnp.asarray(self.theta0) + jnp.asarray(self.prior_cholesky) @ z

    def _build(self, adjoint: str, max_steps: int | None):
        kind = {
            "checkpoint": dfx.RecursiveCheckpointAdjoint,
            "direct": dfx.DirectAdjoint,
            "forward": dfx.ForwardMode,
        }
        if adjoint not in kind:
            raise ValueError(f"unsupported adjoint: {adjoint}")

        times = self.times_s
        f_arr = self.forcing
        pchip_j = jnp.asarray(self._pchip)
        grid_j = jnp.asarray(times)
        f_j = jnp.asarray(f_arr)
        assembly_j = jnp.asarray(self.assembly)
        ss_mass_np = self.ss304_mass_by_node
        ss_mass_j = jnp.asarray(ss_mass_np)
        has_ss304 = bool(np.any(ss_mass_np > 0.0))
        rad_f_j = jnp.asarray(self.rad_fractions)
        is_t_branch = self.topology == "c1_t_branch"
        cold_lead_frac = float(self.effective_cold_lead_fraction)
        g_mli = float(self.g_mli_w_per_k)
        init_j = jnp.asarray(self.initial_k)
        k = len(self.knots_k)
        n_sens = len(self.sensor_nodes)
        sensor_nodes_tuple = self.sensor_nodes
        has_common = self._has_common
        smooth_forcing = self.smooth_forcing
        gl8_x = jnp.asarray(_GL8_X)
        gl8_w = jnp.asarray(_GL8_W)
        qc_edges = jnp.asarray(
            np.unique(np.r_[_T_EXT_MIN, np.asarray(self.knots_k, dtype=float), _T_EXT_MAX]),
            dtype=jnp.float64,
        )

        # Place every power-change interior knot in jump_ts so _JumpKvaerno* holds t_eff inside the
        # active interval even at overshoot stages; paired with exact right-held interval power
        # f_j[j, 3], this conserves heater energy to ~1e-8 uW across steps, ramps, and noisy plateaus!
        p_int_arr = f_arr[:-1, 3]
        dp = np.abs(np.diff(p_int_arr))
        jump = times[1:-1][dp > 0.0] if len(times) > 2 else np.empty(0, dtype=float)

        # Physically scaled per-state atol matched to rtol (~10 nK * C_i(4 K) at rtol=1e-8)
        cp_cu_4k = float(_cp_nist_smooth(jnp.asarray(4.0)))
        cp_ss_4k = float(_cp_ss304_smooth(jnp.asarray(4.0)))
        if self.heater_cp_table is not None:
            c_h_4k = float(np.interp(4.0, self.heater_cp_table[0], self.heater_cp_table[1]))
        else:
            c_h_4k = float(self.assembly[3])
        c_nodes_4k = np.array(
            [c_h_4k, *(self.assembly[:3] * cp_cu_4k + ss_mass_np * cp_ss_4k)],
            dtype=float,
        )
        temp_atol_k = min(max(self.rtol, 1e-8), 1e-6)  # 10 nK at rtol=1e-8, 100 nK at rtol=1e-7
        atol_nodes = np.maximum(temp_atol_k * np.maximum(c_nodes_4k, 1e-3), 1e-12)
        atol_energy = max(self.rtol * 1e-2, 1e-10)
        atol_vec = jnp.asarray([*atol_nodes, atol_energy, atol_energy, atol_energy], dtype=jnp.float64)

        if self.step_mode == "fixed":
            grid_dt = float(np.median(np.diff(times)))
            rtol_ratio = max(self.rtol, 1e-12) / 1e-8
            order = 3.0 if self.solver == "kvaerno3" else 5.0
            base_dt = min(5.0, 0.2 * grid_dt)
            eff_max_dt = (
                float(self.max_dt_s)
                if self.max_dt_s is not None
                else float(np.clip(base_dt * (rtol_ratio ** (1.0 / order)), 0.5, 40.0))
            )
            base_sub = 6
            eff_n_sub = (
                int(self.n_sub_jump)
                if self.n_sub_jump is not None
                else int(np.clip(round(base_sub - 2.0 * math.log10(rtol_ratio)), 4, 18))
            )
            self.effective_max_dt_s = eff_max_dt
            self.effective_n_sub_jump = eff_n_sub
            step_grid = _build_graded_step_grid(times, jump, max_dt_s=eff_max_dt, n_sub_jump=eff_n_sub)
            controller = dfx.StepTo(ts=jnp.asarray(step_grid, dtype=jnp.float64))
            dt0_arg: float | None = None
            budget = max_steps or max(len(step_grid) + 16, 256)
        else:
            controller = dfx.ClipStepSizeController(
                dfx.PIDController(rtol=self.rtol, atol=atol_vec, pcoeff=0.4, icoeff=0.3),
                jump_ts=jump if jump.size else None,
                step_ts=times,
            )
            dt0_arg = min(0.01, float(times[1] - times[0]))
            budget = max_steps or max(16384 if self.rtol <= 1e-8 else 8192, 40 * len(times))

        # Roundoff-safe Newton tolerance on implicit stage increments (avoids float64 cancellation
        # rejections when total enthalpy H ~ 100-1000 J while stage increment k_i ~ 1e-3 J).
        rf_rtol = max(min(self.rtol * 0.1, 1e-8), 1e-9)
        rf_atol = max(min(float(np.min(atol_nodes)) * 0.1, 1e-10), 1e-11)
        solver_cls = _JumpKvaerno3 if self.solver == "kvaerno3" else _JumpKvaerno5Fixed
        solver = solver_cls(
            jumps=tuple(map(float, jump)),
            root_finder=optx.Newton(rtol=rf_rtol, atol=rf_atol),
            root_find_max_steps=16,
        )
        spline, prefix_fn, enthalpy, decode_cu = _enthalpy_ops(self.knots_k)
        prefix_ss = enthalpy.prefix_ss  # type: ignore[attr-defined]
        if self.heater_cp_table is not None:
            enthalpy_h, decode_h, hi_heater = _heater_enthalpy_ops(*self.heater_cp_table)
        else:
            enthalpy_h, decode_h, hi_heater = None, None, None

        def decode(h, alpha, prefix, lo, hi):
            # Do not hard-clamp h to [lo, hi] inside implicit RK stages: decode_cu/decode_h
            # apply exact C1 linear tangent continuation outside [lo, hi] so Newton never stalls
            # on a zero-slope wall; final saved states still enforce (h >= lo) & (h <= hi).
            safe = jnp.where(jnp.isfinite(h), h, lo)
            if decode_h is not None:
                t_heater = decode_h(safe[..., :1])
            else:
                t_heater = _T_EXT_MIN + safe[..., :1] / assembly_j[3]
            if has_ss304:
                t_cu = jax.vmap(
                    decode_cu.mixed,  # type: ignore[attr-defined]
                    in_axes=(-1, 0, 0, None, None),
                    out_axes=-1,
                )(safe[..., 1:], assembly_j[:3], ss_mass_j, alpha, prefix)
            else:
                spec = safe[..., 1:] / assembly_j[:3]
                t_cu = decode_cu(spec, alpha, prefix)
            return jnp.concatenate((t_heater, t_cu), axis=-1)

        rrr_idx = self._rrr_idx

        def rhs(t, state, args):
            (offsets_3, power_scale, alpha, beta, coef, b0, rrr, prefix, lo, hi), held = args
            # Evaluate continuous boundary signals (T2, T_screen, T_intercept) at TRUE time t
            # (with C1 tangent extension past grid_j[-1] for Kvaerno5's c2=1.2303 stage);
            # apply held clamping ONLY to right-held piecewise-constant heater power!
            j_t = _segment(grid_j, t)
            seg_dt = grid_j[j_t + 1] - grid_j[j_t]
            dt_raw = t - grid_j[j_t]
            if smooth_forcing:
                c = pchip_j[j_t]  # (4, 3)
                dt_in = jnp.clip(dt_raw, 0.0, seg_dt)
                val_in = ((c[0] * dt_in + c[1]) * dt_in + c[2]) * dt_in + c[3]
                val_end = ((c[0] * seg_dt + c[1]) * seg_dt + c[2]) * seg_dt + c[3]
                slope_end = (3.0 * c[0] * seg_dt + 2.0 * c[1]) * seg_dt + c[2]
                base_3 = jnp.where(dt_raw > seg_dt, val_end + slope_end * (dt_raw - seg_dt), val_in)
            else:
                frac = dt_raw / seg_dt
                base_3 = f_j[j_t, :3] + frac * (f_j[j_t + 1, :3] - f_j[j_t, :3])
            t2 = _softplus_floor(base_3[0] + offsets_3[0], _T_EXT_MIN, 0.05)
            screen = _softplus_floor(base_3[1] + offsets_3[1], _T_EXT_MIN, 0.05)
            intercept = _softplus_floor(base_3[2] + offsets_3[2], _T_EXT_MIN, 0.05)
            # Exact right-held interval power (clamped via held ONLY -> ~1e-8 uW conservation!)
            j_p = _segment(grid_j, jnp.minimum(t, held))
            p_base = f_j[j_p, 3]
            power = p_base * power_scale

            temp = decode(state[:4], alpha, prefix, lo, hi)
            th, top, mid, bot = temp
            ghf, k_scale, eps_a, gwire = coef
            ht = ghf * (th - top)
            tm, mb = k_scale * assembly_j[4:] * _k_diff(temp[1:3], temp[2:4], rrr)
            # Exact composite 8-point Gauss-Legendre integral int_{T2}^{T_contact} G_c(T) dT
            # split at every spline knot in self.knots_k so each panel is C-infinity (<1e-11 W error),
            # with C1 linear tangent tails outside [2, 330] K so implicit RK Newton stays monotone.
            t_contact = mid if is_t_branch else bot
            lo_t = jnp.minimum(t2, t_contact)
            hi_t = jnp.maximum(t2, t_contact)
            sgn_t = jnp.where(t_contact >= t2, 1.0, -1.0)
            a_p = jnp.clip(qc_edges[:-1], lo_t, hi_t)
            b_p = jnp.clip(qc_edges[1:], lo_t, hi_t)
            w_p = b_p - a_p
            qc_pts = a_p[:, None] + w_p[:, None] * gl8_x[None, :]
            qc_int = sgn_t * jnp.sum(w_p * jnp.sum(jnp.exp(spline(beta, qc_pts)) * gl8_w[None, :], axis=-1))
            g_lo = jnp.exp(spline(beta, jnp.asarray(_T_EXT_MIN)))
            g_hi = jnp.exp(spline(beta, jnp.asarray(_T_EXT_MAX)))
            qc_lo_tail = g_lo * (jnp.minimum(t_contact, _T_EXT_MIN) - jnp.minimum(t2, _T_EXT_MIN))
            qc_hi_tail = g_hi * (jnp.maximum(t_contact, _T_EXT_MAX) - jnp.maximum(t2, _T_EXT_MAX))
            qc = qc_int + qc_lo_tail + qc_hi_tail
            # Distributed radiation + optional linear MLI spacer conductance across copper zones
            # (top, mid, bot); clip T^4 to [2, 330] K so transient negative-T guesses never flip d(rad)/dT.
            t_rad = jnp.clip(temp[1:], _T_EXT_MIN, _T_EXT_MAX)
            rad_nodes = rad_f_j * eps_a * SIGMA * (screen - t_rad) * (screen + t_rad) * (
                screen**2 + t_rad**2
            )
            bg_nodes = rad_nodes + rad_f_j * g_mli * (screen - temp[1:]) if g_mli > 0.0 else rad_nodes
            rad_tot = jnp.sum(bg_nodes)
            wire = gwire * (intercept - th)
            # Optional cold-lead Joule heating (0.5 * I^2 * R_cold_lead = fraction * max(P_heater, 0))
            # injected onto cu_hot and tracked in cumulative background channel E_B for exact conservation.
            # Statically skipped when cold_lead_frac == 0.0 so the default JAX graph is unchanged.
            if cold_lead_frac > 0.0:
                q_lead = cold_lead_frac * jnp.maximum(power, 0.0)
                cu_hot_in = bg_nodes[0] + q_lead
                bg_rate = rad_tot + wire + q_lead + b0
            else:
                cu_hot_in = bg_nodes[0]
                bg_rate = rad_tot + wire + b0
            if is_t_branch:
                # Real C1 CAD T-branch topology: heater -> cu_hot -> cu_mid <-> T2, cu_tail is dead-end stub off cu_mid
                return jnp.stack(
                    (
                        power + wire - ht,
                        ht + cu_hot_in - tm,
                        tm + bg_nodes[1] - mb + b0 - qc,
                        mb + bg_nodes[2],
                        power,
                        bg_rate,
                        qc,
                    )
                )
            return jnp.stack(
                (
                    power + wire - ht,
                    ht + cu_hot_in - tm,
                    tm + bg_nodes[1] - mb,
                    mb + bg_nodes[2] + b0 - qc,
                    power,
                    bg_rate,
                    qc,
                )
            )

        def _simulate_core(theta):
            finite = jnp.all(jnp.isfinite(theta))
            valid = finite & jnp.all(jnp.abs(theta[: 2 * k + 4]) <= 30.0)
            safe = jnp.where(valid, theta, jnp.asarray(self.theta0))
            alpha, beta = safe[:k], safe[k : 2 * k]
            phys = safe[2 * k : 2 * k + 9]
            coef = jnp.exp(phys[:4])
            b0 = phys[4]
            offsets_3 = jnp.stack((phys[7], phys[5], phys[6]))  # (dT2, dT_screen, dT_intercept)
            power_scale = _softplus_floor(1.0 + phys[8], 0.0, 0.02)
            rrr = jnp.exp(jnp.clip(safe[rrr_idx], math.log(5.0), math.log(1000.0))) if rrr_idx is not None else None

            # Subtract sensor calibration offsets from initial_k so _predict does not double-count delta_T_sensor!
            sens_base = 2 * k + 9
            common_off = safe[sens_base + n_sens] if has_common else jnp.asarray(0.0)
            init_offsets = jnp.zeros(4, dtype=jnp.float64)
            for idx_pos, node_idx in enumerate(sensor_nodes_tuple):
                init_offsets = init_offsets.at[node_idx].set(safe[sens_base + idx_pos] + common_off)
            if 0 not in sensor_nodes_tuple and 1 in sensor_nodes_tuple:
                # Heater initial_k[0] = initial_k[1] + P0/3.5 inherits sensor 1's offset
                init_offsets = init_offsets.at[0].set(init_offsets[1])
            init_phys = jnp.clip(_softplus_floor(init_j - init_offsets, _T_EXT_MIN + 0.1, 0.05), _T_EXT_MIN + 0.1, _T_EXT_MAX - 1.0)

            prefix = prefix_fn(alpha)
            lo = jnp.r_[0.0, assembly_j[:3] * prefix[0] + ss_mass_j * prefix_ss[0]]
            cu_hi = assembly_j[:3] * prefix[-1] + ss_mass_j * prefix_ss[-1]
            cu_h0 = assembly_j[:3] * enthalpy(init_phys[1:], alpha, prefix) + ss_mass_j * enthalpy.ss304(init_phys[1:])  # type: ignore[attr-defined]
            if enthalpy_h is not None:
                hi = jnp.r_[hi_heater, cu_hi]
                h0 = jnp.r_[enthalpy_h(init_phys[0]), cu_h0]
            else:
                hi = jnp.r_[(_T_EXT_MAX - _T_EXT_MIN) * assembly_j[3], cu_hi]
                h0 = jnp.r_[assembly_j[3] * (init_phys[0] - _T_EXT_MIN), cu_h0]
            result = dfx.diffeqsolve(
                dfx.ODETerm(rhs),
                solver,
                t0=times[0],
                t1=times[-1],
                dt0=dt0_arg,
                y0=jnp.r_[h0, 0.0, 0.0, 0.0],
                args=((offsets_3, power_scale, alpha, beta, coef, b0, rrr, prefix, lo, hi), jnp.inf),
                saveat=dfx.SaveAt(ts=grid_j),
                stepsize_controller=controller,
                adjoint=kind[adjoint](),
                max_steps=budget,
                throw=False,
            )
            state = result.ys
            h = state[:, :4]
            all_finite = jnp.all(jnp.isfinite(state))
            in_bounds = jnp.all((h >= lo) & (h <= hi))
            dfx_ok = result.result == dfx.RESULTS.successful
            ok = valid & dfx_ok & all_finite & in_bounds
            temp = decode(h, alpha, prefix, lo, hi).at[0].set(init_phys)
            state_rel = jnp.where(jnp.isfinite(state), state, 0.0).at[:, :4].add(-lo)
            run = oed.ThermalRun(
                temp,
                state_rel,
                ok,
                result.stats["num_accepted_steps"],
                result.stats["num_rejected_steps"],
            )
            diag = (valid, dfx_ok, all_finite, in_bounds, result.result._value)
            return run, diag

        def simulate(theta):
            return _simulate_core(theta)[0]

        return simulate, _simulate_core

    def forward(self, z):
        run = self._simulate(self.theta(z))
        return run._replace(
            temperatures_k=jnp.where(run.ok, run.temperatures_k, jnp.nan),
            states_j=jnp.where(run.ok, run.states_j, jnp.nan),
        )

    def diagnose_forward(self, z) -> dict:
        """Run forward solve and report exact Diffrax/bounds failure reason if ``ok`` is False."""
        run, diag = self._simulate_with_diag(self.theta(jnp.asarray(z, dtype=jnp.float64)))
        valid_b, dfx_ok_b, finite_b, bounds_b, res_code = (
            bool(diag[0]),
            bool(diag[1]),
            bool(diag[2]),
            bool(diag[3]),
            int(diag[4]),
        )
        ok_b = bool(run.ok)
        reason: str | None = None
        if not ok_b:
            if not valid_b:
                reason = "invalid_or_out_of_range_theta"
            elif not dfx_ok_b:
                reason = f"diffrax_error:{dfx.RESULTS[res_code]}"
            elif not finite_b:
                reason = "nonfinite_ode_state"
            elif not bounds_b:
                reason = "enthalpy_out_of_physical_bounds"
            else:
                reason = "unknown_solver_failure"
        return {
            "ok": ok_b,
            "failure_reason": reason,
            "dfx_result_code": res_code,
            "valid_theta": valid_b,
            "dfx_ok": dfx_ok_b,
            "all_finite": finite_b,
            "in_bounds": bounds_b,
            "accepted_steps": int(run.accepted),
            "rejected_steps": int(run.rejected),
            "solver": self.solver,
            "step_mode": self.step_mode,
            "max_dt_s": self.effective_max_dt_s,
            "n_sub_jump": self.effective_n_sub_jump,
        }

    def _predict(self, run, theta):
        base = 2 * len(self.knots_k) + 9
        n = len(self.sensor_nodes)
        offsets = theta[base : base + n] + (theta[base + n] if self._has_common else 0.0)
        raw_t = run.temperatures_k[:, jnp.asarray(self.sensor_nodes)]
        if self.obs_times_s is not None:
            grid_j = jnp.asarray(self.times_s)
            obs_t_j = jnp.asarray(self.obs_times_s)
            raw_t = jnp.column_stack(
                [jnp.interp(obs_t_j[:, c], grid_j, raw_t[:, c]) for c in range(n)]
            )
        return raw_t + offsets

    def predict(self, z):
        return self._predict(self.forward(z), self.theta(z))

    def _eta_from_theta(self, theta):
        if not self.fit_eta:
            return jnp.asarray(1.0, dtype=jnp.float64)
        raw_eta = jnp.exp(jnp.clip(theta[-1], -5.0, 5.0))
        return _softplus_floor(raw_eta, self.eta_min, 0.05) if self.eta_min > 0.0 else raw_eta

    def noise_params(self, theta):
        eta = self._eta_from_theta(theta)
        return self.white_sd * eta, self.corr_sd * eta, jnp.asarray(self.tau_s)

    def window_energies(self, z):
        i, j = self._indices.T
        states = self.forward(z).states_j
        return (states[j] - states[i]) / np.diff(self.windows_s, axis=1)

    def targets(self, z):
        """Return (M, 2) window averages: [q_c_W, q_c_minus_B_W]."""
        _, background, contact = self.window_energies(z)[:, 4:].T
        return jnp.column_stack((contact, contact - background))

    def log_likelihood(self, z, observations, mask):
        theta = self.theta(z)
        run = self._simulate(theta)
        pred = self._predict(run, theta)
        use = jnp.asarray(mask, dtype=bool)
        valid = (
            jnp.all(jnp.isfinite(z))
            & run.ok
            & jnp.all(jnp.isfinite(pred))
            & jnp.all(jnp.where(use, jnp.isfinite(observations), True))
        )
        if self.fit_eta:
            valid &= jnp.abs(theta[-1]) < 5.0

        def eval_ll(_):
            safe_pred = jnp.where(jnp.isfinite(pred), pred, 0.0)
            residual = jnp.where(use & jnp.isfinite(observations), observations, 0.0) - safe_pred
            sw, sc, tau = self.noise_params(theta)
            ll_times = jnp.asarray(self.obs_times_s) if self.obs_times_s is not None else jnp.asarray(self.times_s)
            return correlated_ar1_loglik_jax(
                residual,
                ll_times,
                sw,
                sc,
                tau,
                use,
                self.channel_corr,
                event_schedule=self._obs_event_schedule_j,
            )

        return jax.lax.cond(valid, eval_ll, lambda _: jnp.asarray(-jnp.inf, dtype=jnp.float64), None)

    def log_prior(self, z, prior_power: float = 1.0):
        return -0.5 * prior_power * jnp.sum(z**2)

    def log_posterior(self, z, observations, mask, prior_power: float = 1.0):
        ll = self.log_likelihood(z, observations, mask)
        return ll + self.log_prior(z, prior_power)

    def gn_jacobian(self, z, mask):
        """Forward-mode JVP of whitened innovations wrt z + exact analytical Fisher row for ln_eta."""
        theta = self.theta(z)
        sw, sc, tau = self.noise_params(theta)
        times_j = jnp.asarray(self.obs_times_s) if self.obs_times_s is not None else jnp.asarray(self.times_s)
        use = jnp.asarray(mask, dtype=bool)
        corr = self.channel_corr
        ev_sched_j = self._obs_event_schedule_j

        def transformed(val):
            th = self.theta(val)
            preds = self._predict(self._simulate_jvp(th), th)
            if corr > 0.0 and preds.shape[1] > 1:
                if ev_sched_j is not None:
                    ev_t, ev_rows, ev_valid = ev_sched_j
                    cols = jnp.arange(preds.shape[1])[None, :]
                    white_vs, _ = _multivariate_innovations(
                        preds[ev_rows, cols], ev_t, sw, sc, tau, ev_valid & use[ev_rows, cols], corr
                    )
                else:
                    white_vs, _ = _multivariate_innovations(preds, times_j, sw, sc, tau, use, corr)
                return white_vs.ravel()
            if times_j.ndim == 2:
                innovs = jax.vmap(
                    lambda x, t, m: _innovations(x, t, sw, sc, tau, m)[0],
                    in_axes=(1, 1, 1),
                )(preds, times_j, use)
            else:
                innovs = jax.vmap(
                    lambda x, m: _innovations(x, times_j, sw, sc, tau, m)[0],
                    in_axes=(1, 1),
                )(preds, use)
            return innovs.ravel()

        jac = jax.lax.map(
            lambda basis: jax.jvp(transformed, (z,), (basis,))[1],
            jnp.eye(self.dimension, dtype=jnp.float64),
        ).T
        if self.fit_eta:
            # Exact expected Fisher curvature for scale parameter ln_eta: I(eta) = 2 * N_obs * (d ln eta / d z)^2
            n_obs = jnp.sum(use).astype(jnp.float64)
            d_ln_eta_d_theta = jax.grad(lambda th: jnp.log(self._eta_from_theta(th)))(theta)
            d_ln_eta_d_z = jnp.asarray(self.prior_cholesky).T @ d_ln_eta_d_theta
            fisher_row = jnp.sqrt(2.0 * n_obs) * d_ln_eta_d_z[None, :]
            jac = jnp.vstack((jac, fisher_row))
        return jac

def evaluate_targets_batch(model: BayesV2Model, z_draws: np.ndarray) -> np.ndarray:
    """Evaluate (N, M, 2) window targets [q_c_W, q_c_minus_B_W] across posterior draws."""
    fn = jax.jit(lambda zs: jax.lax.map(model.targets, zs))
    return np.asarray(fn(jnp.asarray(z_draws, dtype=jnp.float64)), dtype=float)
