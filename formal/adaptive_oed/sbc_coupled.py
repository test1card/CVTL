"""Coupled 5-Node Simulation-Based Calibration (SBC) Engine for OED2.

Implements exact matched 5-node prior-predictive Simulation-Based Calibration
(Talts et al. 2018; Modrak et al. 2023) over the full joint Bayesian posterior
`theta = [q2_knots (13), assembly_params (9+)]`:

- Draws full joint parameter vectors `theta_true ~ N(mu_0, Sigma_0)` directly
  from `build_prior_from_assembly(config.assembly_prior)` (full 13-D correlated
  Matern-3/2 GP spline `Q2(T)` + all assembly/background parameters, treating
  `background_b0_w` explicitly as an untruncated signed differential offset
  `Delta_B = B - B_ref` with 0.0% truncation, and dynamically supporting
  optional `bg_fix_frac` and `power_gain` / `ln_power_gain` if present).
- Integrates the exact 5-node coupled thermal ODE (`T_heater`, `T_cu_top`,
  `T_cu_mid`, `T_cu_bot`, `T2`, plus `T1`, `T_screen`, and sensor apertures /
  delays / white + OU + GM ripple noise) using common random numbers across
  policies (`free`, `continuous_vb`, `snodgrass_deriv`, `b3_oed2`).
- Strict anti-leakage boundary: `theta_true` is NEVER passed to any controller
  or estimator; all SBC ranks, coverage CIs, and Mahalanobis chi-squared tests
  are computed strictly post-hoc at both a fixed checkpoint time and stopping
  time, counting 1 trial = 1 independent replicate.

CLI:
    PYTHONPATH=".:python/src" OPENBLAS_NUM_THREADS=1 python -m formal.adaptive_oed.sbc_coupled \
        --n-trials 200 --workers 16 --policy continuous_vb --output <dir>
"""

from __future__ import annotations

import os

for _env_k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import argparse
import copy
import csv
import json
import math
import subprocess
import sys
import time
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from numbers import Real
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import erfcx, log_ndtr, logsumexp, ndtr, ndtri, ndtri_exp
from scipy.stats import beta as beta_dist
from scipy.stats import chi2 as chi2_dist
from scipy.stats import chisquare, kstest
from scipy.stats import norm as norm_dist

from . import confirmation_dispatcher
from .baselines import B1FreeCooldownController
from .contracts import (
    ActionMode,
    AssemblyPriorSpec,
    BeliefSnapshot,
    BenchmarkScenario,
    ControlAction,
    ControllerProtocol,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
    StoppingDecision,
)
from .inference import (
    NoiseModelConfig,
    PriorSpec,
    QuadratureMixtureComponents,
    SequentialBayesianEstimator,
    WindowSummary,
    build_prior_from_assembly,
    predict_information_gain,
    q2_basis_weights,
    solve_map_laplace,
)
from .physics import (
    B2A_NAT17_MID_T_GRID_K,
    DEFAULT_T_GRID_K,
    SIGMA_SB,
    T_MAX_K,
    T_MIN_K,
    BridgeModel,
    VirtualBody,
    copper_conductivity_w_m_k,
    effective_heat_capacity_j_per_k,
)
from .planner import (
    Oed2Planner,
    PlannerConfig,
    apply_physical_guards,
    evaluate_stopping_rule,
)
from .plant import CoupledCryoPlant

Z_90: float = float(norm_dist.ppf(0.95))
VALID_POLICIES: tuple[str, ...] = ("free", "continuous_vb", "snodgrass_deriv", "b3_oed2")
_SCREEN_REF_K: float = 82.0
_OPEN_SEED_BASE = 1001
_COMPLETED_STOP_STATUSES = frozenset({"target_reached", "diminishing_returns"})


def _init_worker() -> None:
    """Force single-threaded BLAS/OpenMP inside every worker process."""
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"


# ---------------------------------------------------------------------------
# Prior-Predictive Parameter Draw & Exact Matched 5-Node Coupled Plant
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PriorDrawRecord:
    """One draw `theta_true ~ N(mu_0, Sigma_0)` with explicit truncation accounting."""

    theta_true: np.ndarray
    param_names: tuple[str, ...]
    q2_knots_w: tuple[float, ...]
    background_b0_w: float
    rad_eps_a_m2: float
    cu_cp_scale: float
    stage2_mass_cu_kg: float
    contact_g20_w_per_k: float
    contact_exp: float
    cu_k_scale: float
    cu_rrr: float
    heater_contact_w_per_k: float
    bg_fix_frac: float
    power_gain: float
    b0_truncated: bool
    any_physical_clipped: bool
    clipped_fields: tuple[str, ...]
    n_rejected_draws: int = 0
    bg_fix_frac_saturated: bool = False


def _param_index(names: tuple[str, ...], *candidates: str) -> int | None:
    for cand in candidates:
        if cand in names:
            return names.index(cand)
    return None


def draw_prior_theta(
    prior: PriorSpec,
    rng: np.random.Generator,
) -> PriorDrawRecord:
    """Draw unconstrained `theta_true ~ N(mu_0, Sigma_0)` from `prior`.

    `background_b0_w` is treated strictly as an untruncated signed differential
    offset `Delta_B = B - B_ref` (0.0% truncation). Physical-positivity guards
    for ODE integration (if extreme >4-sigma tail draws occur) are tracked
    explicitly in `clipped_fields` without mutating `theta_true`.
    """
    raw = rng.multivariate_normal(prior.mean, prior.cov)
    n = prior.n_knots
    names = tuple(prior.param_names)
    asm = raw[n:]

    def _get(default: float, *candidates: str) -> float:
        idx = _param_index(names, *candidates)
        return float(asm[idx]) if idx is not None else float(default)

    clipped: list[str] = []

    b0_val = _get(0.08, "background_b0_w")
    ln_rad = _get(math.log(0.008), "ln_rad_eps_a")
    rad_eps_a = math.exp(float(np.clip(ln_rad, -14.0, 0.0)))
    if not (-14.0 <= ln_rad <= 0.0):
        clipped.append("ln_rad_eps_a")

    cp_raw = _get(1.0, "cu_cp_scale")
    cp_scale = max(cp_raw, 0.25)
    if cp_raw < 0.25:
        clipped.append("cu_cp_scale")

    m_s2_raw = _get(0.65, "stage2_mass_cu_kg")
    m_s2 = max(m_s2_raw, 0.05)
    if m_s2_raw < 0.05:
        clipped.append("stage2_mass_cu_kg")

    ln_g20 = _get(math.log(1.15), "ln_contact_g20")
    g20 = math.exp(float(np.clip(ln_g20, -4.0, 4.0)))
    if not (-4.0 <= ln_g20 <= 4.0):
        clipped.append("ln_contact_g20")

    c_exp_raw = _get(0.35, "contact_exp")
    c_exp = float(np.clip(c_exp_raw, -0.5, 2.5))
    if not (-0.5 <= c_exp_raw <= 2.5):
        clipped.append("contact_exp")

    ln_k_scale = _get(0.0, "ln_cu_k_scale")
    k_scale = math.exp(float(np.clip(ln_k_scale, -3.0, 3.0)))
    if not (-3.0 <= ln_k_scale <= 3.0):
        clipped.append("ln_cu_k_scale")

    rrr_raw = _get(100.0, "cu_rrr")
    rrr = float(np.clip(rrr_raw, 10.0, 500.0))
    if not (10.0 <= rrr_raw <= 500.0):
        clipped.append("cu_rrr")

    ln_gh = _get(math.log(0.85), "ln_heater_contact")
    gh = math.exp(float(np.clip(ln_gh, -4.0, 4.0)))
    if not (-4.0 <= ln_gh <= 4.0):
        clipped.append("ln_heater_contact")

    # Dynamically honor optional Worker B parameters if present in PriorSpec
    bg_fix_raw = _get(0.45, "bg_fix_frac", "background_fix_frac")
    bg_fix_frac = float(np.clip(bg_fix_raw, 0.05, 0.95))
    bg_fix_sat = bool(
        _param_index(names, "bg_fix_frac", "background_fix_frac") is not None
        and not (0.05 <= bg_fix_raw <= 0.95)
    )
    if bg_fix_sat:
        clipped.append("bg_fix_frac")

    if _param_index(names, "ln_power_gain") is not None:
        ln_pg = _get(0.0, "ln_power_gain")
        power_gain = math.exp(float(np.clip(ln_pg, -0.10, 0.10)))
        if not (-0.10 <= ln_pg <= 0.10):
            clipped.append("ln_power_gain")
    else:
        pg_raw = _get(1.0, "power_gain")
        power_gain = float(np.clip(pg_raw, 0.5, 1.5))
        if _param_index(names, "power_gain") is not None and not (0.5 <= pg_raw <= 1.5):
            clipped.append("power_gain")

    q2_knots = tuple(float(x) for x in raw[:n])
    if any(x < 0.05 for x in q2_knots):
        clipped.append("q2_knots_cold_floor")

    return PriorDrawRecord(
        theta_true=raw.astype(np.float64),
        param_names=names,
        q2_knots_w=q2_knots,
        background_b0_w=b0_val,
        rad_eps_a_m2=rad_eps_a,
        cu_cp_scale=cp_scale,
        stage2_mass_cu_kg=m_s2,
        contact_g20_w_per_k=g20,
        contact_exp=c_exp,
        cu_k_scale=k_scale,
        cu_rrr=rrr,
        heater_contact_w_per_k=gh,
        bg_fix_frac=bg_fix_frac,
        power_gain=power_gain,
        b0_truncated=False,
        any_physical_clipped=bool(clipped),
        clipped_fields=tuple(clipped),
        n_rejected_draws=0,
        bg_fix_frac_saturated=bg_fix_sat,
    )


def build_matched_sbc_configs(
    t_grid_k: Sequence[float] = DEFAULT_T_GRID_K,
    *,
    dt_control_s: float = 0.2,
    max_horizon_s: float = 28_800.0,
    target_sd_w: float = 0.15,
    with_ripple: bool = False,
) -> tuple[PlantConfig, PriorSpec, NoiseModelConfig]:
    """Build exact generator-matched `(PlantConfig, PriorSpec, NoiseModelConfig)` for Track D-matched SBC.

    Leaves all production defaults in `contracts.py` and `inference.py` untouched while aligning:
      - `power_noise_w = 1e-5 / 0.7071` (so each branch A/B matches `plant.py`'s `1e-5 W`),
      - `power_rel_noise = 1e-4` (matching `plant.py`),
      - `corr_residual_w = 0.0`, `grad_model_floor_k = 0.0`,
      - `initial_heater_temp_sd_k = 0.0`, `fixture_weighing_sd_kg = 0.0`.
    """
    ap_matched = replace(
        AssemblyPriorSpec(),
        initial_heater_temp_sd_k=0.0,
        fixture_weighing_sd_kg=0.0,
    )
    cfg = PlantConfig(
        dt_control_s=float(dt_control_s),
        max_horizon_s=float(max_horizon_s),
        target_sd_w=float(target_sd_w),
        assembly_prior=ap_matched,
    )
    prior = build_prior_from_assembly(ap_matched, t_grid_k=tuple(float(t) for t in t_grid_k))
    noise = NoiseModelConfig(
        target_window_span_k=cfg.target_resolution_k,
        gm_ripple_k=0.025 if with_ripple else 0.0,
        power_noise_w=1e-5 / 0.7071,
        power_rel_noise=1e-4,
        corr_residual_w=0.0,
        grad_model_floor_k=0.0,
    )
    return cfg, prior, noise


def draw_prior_theta_matched(
    prior: PriorSpec,
    seed: int,
    *,
    max_rejections: int = 256,
) -> tuple[PriorDrawRecord, int]:
    """Draw a matched SBC parameter vector with split-RNG pairing & exact domain rejection.

    Rules (aligned with `inference.py` on `ac36b11` / `E1a` / `E1b`):
      1. `bg_fix_frac` is drawn unconstrained `N(0.45, 0.15^2)` into `theta_true` and passed
         through the identical forward clip `clip(f_bg, 0.05, 0.95)` (`TV = 0.0`); it is NEVER
         rejected and NEVER flagged as a `physical_clip` violation.
      2. Deterministic rejection sampling from the prior child RNG streams is applied ONLY to
         `{cu_rrr not in [10.0, 500.0], any(q2_knots < 0.05), stage2_mass_cu_kg < 0.02}` (total
         exact rejection probability ~0.69%), recording exact `n_rejected_draws`.
      3. Decoupled `SeedSequence` streams keep `obs_seed_int`, the 11-D assembly draw, and the
         13 canonical core `Q2` knots invariant between 13-knot and 17-knot grids (whenever no
         extra knot triggers rejection).
    """
    ss = np.random.SeedSequence(int(seed))
    asm_ss, q2_core_ss, q2_ext_ss, obs_ss = ss.spawn(4)
    asm_rng = np.random.default_rng(asm_ss)
    q2_core_rng = np.random.default_rng(q2_core_ss)
    q2_ext_rng = np.random.default_rng(q2_ext_ss)
    obs_seed_int = int(obs_ss.generate_state(1, dtype=np.uint32)[0])

    n = int(prior.n_knots)
    dim = int(prior.dim)
    names = tuple(prior.param_names)
    t_grid = [float(x) for x in prior.t_grid_k]
    core_idx = [
        i for i, tk in enumerate(t_grid) if any(abs(tk - c) <= 1e-6 for c in DEFAULT_T_GRID_K)
    ]
    if not core_idx:
        core_idx = list(range(n))
    ext_idx = [i for i in range(n) if i not in core_idx]

    asm_mean = np.asarray(prior.mean[n:], dtype=np.float64)
    asm_cov = np.asarray(prior.cov[n:, n:], dtype=np.float64)
    q2_mean_base = np.asarray(prior.mean[:n], dtype=np.float64)
    q2_cov_base = np.asarray(prior.cov[:n, :n], dtype=np.float64)
    cross_cov = np.asarray(prior.cov[:n, n:], dtype=np.float64)
    has_cross = float(np.max(np.abs(cross_cov))) > 1e-12
    fac_aa = (
        cho_factor(0.5 * (asm_cov + asm_cov.T) + 1e-12 * np.eye(dim - n), lower=True)
        if has_cross
        else None
    )
    gain_qa = cho_solve(fac_aa, cross_cov.T).T if fac_aa is not None else None

    def _get_asm(asm_vec: np.ndarray, default: float, *candidates: str) -> float:
        idx = _param_index(names, *candidates)
        return float(asm_vec[idx]) if idx is not None else float(default)

    n_rejected = 0
    for _attempt in range(max(int(max_rejections), 0) + 1):
        asm = asm_rng.multivariate_normal(asm_mean, asm_cov)
        if gain_qa is not None:
            q2_mean = q2_mean_base + gain_qa @ (asm - asm_mean)
            q2_cov = q2_cov_base - gain_qa @ cross_cov.T
            q2_cov = 0.5 * (q2_cov + q2_cov.T)
        else:
            q2_mean = q2_mean_base
            q2_cov = q2_cov_base

        mu_c = q2_mean[core_idx]
        cov_cc = q2_cov[np.ix_(core_idx, core_idx)]
        q2_core = q2_core_rng.multivariate_normal(mu_c, cov_cc)

        raw = np.empty(dim, dtype=np.float64)
        raw[core_idx] = q2_core
        if ext_idx:
            mu_e = q2_mean[ext_idx]
            cov_ee = q2_cov[np.ix_(ext_idx, ext_idx)]
            cov_ec = q2_cov[np.ix_(ext_idx, core_idx)]
            fac_cc = cho_factor(
                0.5 * (cov_cc + cov_cc.T) + 1e-12 * np.eye(len(core_idx)), lower=True
            )
            gain_ec = cho_solve(fac_cc, cov_ec.T).T
            mu_e_cond = mu_e + gain_ec @ (q2_core - mu_c)
            cov_ee_cond = cov_ee - gain_ec @ cov_ec.T
            cov_ee_cond = 0.5 * (cov_ee_cond + cov_ee_cond.T) + 1e-12 * np.eye(len(ext_idx))
            raw[ext_idx] = q2_ext_rng.multivariate_normal(mu_e_cond, cov_ee_cond)
        raw[n:] = asm

        rrr_raw = _get_asm(asm, 100.0, "cu_rrr")
        m_s2_raw = _get_asm(asm, 0.65, "stage2_mass_cu_kg")
        q2_knots = tuple(float(x) for x in raw[:n])
        if (
            not (10.0 <= rrr_raw <= 500.0)
            or m_s2_raw < 0.02
            or any(x < 0.05 for x in q2_knots)
        ):
            n_rejected += 1
            continue

        clipped: list[str] = []
        b0_val = _get_asm(asm, 0.08, "background_b0_w")
        ln_rad = _get_asm(asm, math.log(0.008), "ln_rad_eps_a")
        rad_eps_a = math.exp(float(np.clip(ln_rad, -14.0, 0.0)))
        if not (-14.0 <= ln_rad <= 0.0):
            clipped.append("ln_rad_eps_a")

        cp_raw = _get_asm(asm, 1.0, "cu_cp_scale")
        cp_scale = max(cp_raw, 0.25)
        if cp_raw < 0.25:
            clipped.append("cu_cp_scale")

        ln_g20 = _get_asm(asm, math.log(1.15), "ln_contact_g20")
        g20 = math.exp(float(np.clip(ln_g20, -4.0, 4.0)))
        if not (-4.0 <= ln_g20 <= 4.0):
            clipped.append("ln_contact_g20")

        c_exp_raw = _get_asm(asm, 0.35, "contact_exp")
        c_exp = float(np.clip(c_exp_raw, -0.5, 2.5))
        if not (-0.5 <= c_exp_raw <= 2.5):
            clipped.append("contact_exp")

        ln_k_scale = _get_asm(asm, 0.0, "ln_cu_k_scale")
        k_scale = math.exp(float(np.clip(ln_k_scale, -3.0, 3.0)))
        if not (-3.0 <= ln_k_scale <= 3.0):
            clipped.append("ln_cu_k_scale")

        ln_gh = _get_asm(asm, math.log(0.85), "ln_heater_contact")
        gh = math.exp(float(np.clip(ln_gh, -4.0, 4.0)))
        if not (-4.0 <= ln_gh <= 4.0):
            clipped.append("ln_heater_contact")

        # Matched unconstrained bg_fix_frac with identical forward clip [0.05, 0.95] (NOT a clip violation!)
        bg_fix_raw = _get_asm(asm, 0.45, "bg_fix_frac", "background_fix_frac")
        bg_fix_frac = float(np.clip(bg_fix_raw, 0.05, 0.95))
        bg_fix_sat = bool(
            _param_index(names, "bg_fix_frac", "background_fix_frac") is not None
            and not (0.05 <= bg_fix_raw <= 0.95)
        )

        if _param_index(names, "ln_power_gain") is not None:
            ln_pg = _get_asm(asm, 0.0, "ln_power_gain")
            power_gain = math.exp(float(np.clip(ln_pg, -0.10, 0.10)))
            if not (-0.10 <= ln_pg <= 0.10):
                clipped.append("ln_power_gain")
        else:
            pg_raw = _get_asm(asm, 1.0, "power_gain")
            power_gain = float(np.clip(pg_raw, 0.5, 1.5))
            if _param_index(names, "power_gain") is not None and not (0.5 <= pg_raw <= 1.5):
                clipped.append("power_gain")

        rec = PriorDrawRecord(
            theta_true=raw.astype(np.float64),
            param_names=names,
            q2_knots_w=q2_knots,
            background_b0_w=b0_val,
            rad_eps_a_m2=rad_eps_a,
            cu_cp_scale=cp_scale,
            stage2_mass_cu_kg=m_s2_raw,
            contact_g20_w_per_k=g20,
            contact_exp=c_exp,
            cu_k_scale=k_scale,
            cu_rrr=rrr_raw,
            heater_contact_w_per_k=gh,
            bg_fix_frac=bg_fix_frac,
            power_gain=power_gain,
            b0_truncated=False,
            any_physical_clipped=bool(clipped),
            clipped_fields=tuple(clipped),
            n_rejected_draws=n_rejected,
            bg_fix_frac_saturated=bg_fix_sat,
        )
        return rec, obs_seed_int

    raise RuntimeError(
        f"draw_prior_theta_matched exceeded max_rejections={max_rejections} for seed={seed}"
    )


def _neg_b0_fixture_taper(temp_k: float) -> float:
    """Smooth C^1 roll-off in [0, 1] for negative differential B0 below 3.5 K on Nodes 1-3.

    Identically 1.0 for all T >= 3.5 K (leaving the entire [4.5, 280] K inference domain
    bit-for-bit unchanged) and never invoked when B0 >= 0. Prevents negative fixture heat
    extraction from driving Nodes 0-3 into the T_MIN_K = 2.02 K ODE clamp during terminal
    zero-load settlement, keeping 5-node enthalpy conservation <= 1.0 uW.
    """
    if temp_k >= 3.5:
        return 1.0
    if temp_k <= 2.3:
        return 0.0
    u = (temp_k - 2.3) / (3.5 - 2.3)
    return u * u * (3.0 - 2.0 * u)


class PriorPredictivePlant(CoupledCryoPlant):
    """Exact 5-node coupled thermal plant driven directly by a full prior draw `theta_true`.

    Matches `SequentialBayesianEstimator`'s 5-node physical parameterization identically:
    - Arbitrary 13-knot cubic-spline `Q2(T2)` from `theta_true[:n_knots]` via
      `q2_basis_weights` inside `[4.5, 280] K` with smooth roll-off below `4.5 K` to `2.8 K`.
    - Fixture masses scaled by `cu_cp_scale` (`0.972 kg Cu + 0.020 kg SS304`);
      Stage-2 copper mass set independently to `stage2_mass_cu_kg` (with `0.080 kg SS304`
      scaled by `cu_cp_scale`, matching `inference.py`).
    - Exact 3-zone radiation `(0.25, 0.50, 0.25) * rad_eps_a_m2 * SIGMA_SB * (T_scr^4 - Tf^4)`.
    - Untruncated signed `background_b0_w` split `(bg_fix_frac, 1 - bg_fix_frac)`.
    - Conductances `(g01, g12, g23, g34)` using drawn `(heater_contact, cu_k_scale, cu_rrr,
      contact_g20, contact_exp)`.
    - Optional `power_gain` scaling delivered heater power at Node 0 relative to telemetry.
    """

    def __init__(
        self,
        draw: PriorDrawRecord,
        scenario: BenchmarkScenario,
        config: PlantConfig,
        t_grid_k: tuple[float, ...] = DEFAULT_T_GRID_K,
    ) -> None:
        self._draw = draw
        self._t_grid_k = tuple(float(t) for t in t_grid_k)
        self._q2_knots_arr = np.asarray(draw.q2_knots_w, dtype=np.float64)
        super().__init__(scenario=scenario, config=config)

    def reset(
        self,
        scenario: BenchmarkScenario,
        config: PlantConfig | None = None,
    ) -> PlantState:
        state = super().reset(scenario, config)
        cfg = self._config
        d = self._draw

        # Override masses to match `inference.py`'s exact joint parameterization:
        # fixture Cu + SS scale by cu_cp_scale; Stage-2 Cu mass is independent parameter!
        m_fix = max(float(cfg.nominal_fixture_mass_cu_kg), 0.05)
        fix_fracs = (0.052 / 0.972, 0.120 / 0.972, 0.620 / 0.972, 0.180 / 0.972)
        self._m_cu = [
            m_fix * fix_fracs[0] * d.cu_cp_scale,
            m_fix * fix_fracs[1] * d.cu_cp_scale,
            m_fix * fix_fracs[2] * d.cu_cp_scale,
            m_fix * fix_fracs[3] * d.cu_cp_scale,
            d.stage2_mass_cu_kg,
        ]
        self._m_ss = [
            0.020 * d.cu_cp_scale,
            0.0,
            0.0,
            0.0,
            0.080 * d.cu_cp_scale,
        ]
        t0 = self._temps[0]
        self._enthalpies = [self._node_enthalpy_j(i, t0) for i in range(5)]
        self._h_init_total_j = sum(self._enthalpies)
        return state

    def _link_conductances(
        self, temps: list[float], sc: BenchmarkScenario
    ) -> tuple[float, float, float, float]:
        _ = sc
        d = self._draw
        t01 = min(max(0.5 * (temps[0] + temps[1]), T_MIN_K), T_MAX_K)
        t12 = min(max(0.5 * (temps[1] + temps[2]), T_MIN_K), T_MAX_K)
        t23 = min(max(0.5 * (temps[2] + temps[3]), T_MIN_K), T_MAX_K)
        t34 = min(max(0.5 * (temps[3] + temps[4]), T_MIN_K), T_MAX_K)

        g01 = max(0.05, d.heater_contact_w_per_k) * (0.70 + 0.30 * ((t01 / 200.0) ** 0.25))
        g12 = 0.014 * d.cu_k_scale * copper_conductivity_w_m_k(t12, rrr=d.cu_rrr)
        g23 = 0.016 * d.cu_k_scale * copper_conductivity_w_m_k(t23, rrr=d.cu_rrr)
        g34 = max(0.05, d.contact_g20_w_per_k) * ((t34 / 20.0) ** d.contact_exp)
        return (g01, g12, g23, g34)

    def _q2_effective(
        self, t2_k: float, t1_k: float, z_val: float, sc: BenchmarkScenario
    ) -> float:
        _ = (t1_k, z_val, sc)
        t = float(t2_k)
        t_lo = self._t_grid_k[0]
        if t < t_lo:
            # Below 4.5 K (outside the inference domain), continue linearly through the
            # 2.8 K no-load equilibrium without hard-clamping at 0 W: if a signed
            # differential background draw `b0 < 0` occurs, the cold head acts as a
            # thermal sink/source around 2.8 K so temperatures never hit the 2.02 K ODE
            # clamp and the 5-node enthalpy ledger remains exact (<= 1 uW).
            q_lo = max(0.05, float(self._q2_knots_arr[0]))
            slope = max(q_lo / max(t_lo - 2.8, 1e-6), 1.0)
            return q_lo + slope * (t - t_lo)
        phi = q2_basis_weights(t, self._t_grid_k)
        q_val = float(np.dot(phi, self._q2_knots_arr))
        return max(0.0, q_val)

    def effective_power_gain(self) -> float:
        """Auditor-only effective thermal power gain (`dE_absorbed / dE_AB`) including prior draw."""
        return super().effective_power_gain() * float(self._draw.power_gain)

    def _integrate_substep(self, dt_sub: float, p_applied_w: float, sc: BenchmarkScenario) -> None:
        # Scale absorbed physical power at Node 0 by `power_gain` while leaving Keithley
        # P_a / P_b telemetry at indicated `p_applied_w`; keeps the plant enthalpy ledger exact.
        super()._integrate_substep(dt_sub, self._draw.power_gain * p_applied_w, sc)

    def _rhs_thermal(
        self,
        temps: list[float],
        t1_k: float,
        t_screen_k: float,
        z_val: float,
        p_applied_w: float,
        sc: BenchmarkScenario,
    ) -> tuple[list[float], float, float, float]:
        d = self._draw
        g01, g12, g23, g34 = self._link_conductances(temps, sc)
        q01 = g01 * (temps[0] - temps[1])
        q12 = g12 * (temps[1] - temps[2])
        q23 = g23 * (temps[2] - temps[3])
        q34 = g34 * (temps[3] - temps[4])

        ts4 = t_screen_k**4
        ea = d.rad_eps_a_m2
        rad1 = (0.25 * ea) * SIGMA_SB * (ts4 - temps[1] ** 4)
        rad2 = (0.50 * ea) * SIGMA_SB * (ts4 - temps[2] ** 4)
        rad3 = (0.25 * ea) * SIGMA_SB * (ts4 - temps[3] ** 4)

        b0 = d.background_b0_w
        f_fix = d.bg_fix_frac
        f_s2 = 1.0 - f_fix
        if b0 < 0.0:
            b0_1 = b0 * _neg_b0_fixture_taper(temps[1])
            b0_2 = b0 * _neg_b0_fixture_taper(temps[2])
            b0_3 = b0 * _neg_b0_fixture_taper(temps[3])
        else:
            b0_1 = b0_2 = b0_3 = b0
        bg1 = f_fix * (15.0 / 45.0) * b0_1 + rad1
        bg2 = f_fix * (20.0 / 45.0) * b0_2 + rad2
        bg3 = f_fix * (10.0 / 45.0) * b0_3 + rad3
        bg4 = f_s2 * b0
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


class MatchedPriorPredictivePlant(PriorPredictivePlant):
    """Exact forward-matched 5-node plant for Track D-matched SBC.

    Matches `inference.py` identically inside `[t_grid[0], t_grid[-1]]`:
      - Unclamped linear cubic-spline `phi @ q2_knots` inside `[t_grid[0], t_grid[-1]]`
        (matching `inference.py:4404, 7025`); smooth sub-`t_grid[0]` roll-off below `t_grid[0]`.
      - Supports `stage2_mass_cu_kg >= 0.02` (`inference.py:4389, 7014`).
      - Inherits smooth C^1 negative-`B0` fixture taper below 3.5 K (`<= 1.0 uW` energy ledger).
    """

    def _q2_effective(
        self, t2_k: float, t1_k: float, z_val: float, sc: BenchmarkScenario
    ) -> float:
        _ = (t1_k, z_val, sc)
        t = float(t2_k)
        t_lo = self._t_grid_k[0]
        if t < t_lo:
            q_lo = max(0.05, float(self._q2_knots_arr[0]))
            slope = max(q_lo / max(t_lo - 2.8, 1e-6), 1.0)
            return q_lo + slope * (t - t_lo)
        phi = q2_basis_weights(t, self._t_grid_k)
        return float(np.dot(phi, self._q2_knots_arr))


# ---------------------------------------------------------------------------
# Policies (Shared M2 Estimator, Zero Truth Leakage)
# ---------------------------------------------------------------------------


def _shared_stopping_check(
    *,
    state: PlantState,
    belief: BeliefSnapshot,
    estimator: SequentialBayesianEstimator,
    config: PlantConfig,
    planner_cfg: PlannerConfig,
    candidate_power_w: float,
    inner_finished: bool,
) -> StoppingDecision:
    rem_h = max(config.max_horizon_s - state.now_s, config.dt_control_s)
    horizon_s = min(planner_cfg.plan_horizon_s, rem_h)
    prev_dh = estimator.windows[-1].dh_nom_rate_w if estimator.windows else None
    gain = predict_information_gain(
        belief=belief,
        candidate_power_w=candidate_power_w,
        horizon_s=horizon_s,
        local_state=state,
        config=config,
        posterior_cov=estimator.posterior_cov,
        posterior_mean=estimator.posterior_mean,
        prior=estimator.prior,
        noise_params=estimator.noise,
        prev_dh_rate_w=prev_dh,
    )
    marg_gain = gain.sd_reduction_rms_w / max(horizon_s / 3600.0, 1e-6)
    has_improving = gain.sd_reduction_rms_w > 1e-7 or gain.predicted_span_k > 1e-4

    stop_dec = evaluate_stopping_rule(
        state=state,
        belief=belief,
        config=config,
        planner_cfg=planner_cfg,
        best_marginal_gain_w_per_hr=marg_gain,
        has_improving_action=has_improving,
        observed_cooling_rate_k_per_s=estimator.latest_cooling_rate_k_per_s,
    )
    if stop_dec.status == "continue" and inner_finished:
        stop_dec = evaluate_stopping_rule(
            state=replace(state, done=True),
            belief=belief,
            config=config,
            planner_cfg=planner_cfg,
            best_marginal_gain_w_per_hr=marg_gain,
            has_improving_action=False,
            observed_cooling_rate_k_per_s=estimator.latest_cooling_rate_k_per_s,
        )
    return stop_dec


class _FreeCooldownPolicy(ControllerProtocol):
    name: str = "free"

    def __init__(
        self,
        noise: NoiseModelConfig,
        planner_cfg: PlannerConfig,
        *,
        prior: PriorSpec | None = None,
    ) -> None:
        self._noise = noise
        self._planner_cfg = planner_cfg
        self._prior_init = prior
        self._config = PlantConfig()
        self._estimator = SequentialBayesianEstimator(self._config, prior=prior, noise=noise)
        self._inner = B1FreeCooldownController(estimator=self._estimator)
        self._last_check_s = -math.inf
        self._last_win = 0
        self._stop: StoppingDecision | None = None
        self._stopped = False

    def reset(self, config: PlantConfig) -> None:
        self._config = config
        self._estimator = SequentialBayesianEstimator(
            config,
            prior=(
                self._prior_init
                if self._prior_init is not None
                else build_prior_from_assembly(config.assembly_prior)
            ),
            noise=self._noise,
        )
        self._inner = B1FreeCooldownController(estimator=self._estimator)
        self._inner.reset(config)
        self._last_check_s = -math.inf
        self._last_win = 0
        self._stop = None
        self._stopped = False

    def belief(self) -> BeliefSnapshot:
        return self._estimator.snapshot()

    def step(
        self, state: PlantState, new_events: list[InputEvent], ledger: ObservationLedger
    ) -> ControlAction:
        inner_act = self._inner.step(state, new_events, ledger)
        belief = self._estimator.snapshot()
        if self._stopped:
            return ControlAction(
                power_w=0.0,
                mode="stop",
                reason="free_stopped",
                menu_id="free_stop",
                stopping_decision=self._stop,
                evidence_event_count=ledger.unique_count,
            )
        inner_done = (
            inner_act.stopping_decision is not None
            and inner_act.stopping_decision.status != "continue"
        )
        n_win = len(self._estimator.windows)
        if (
            self._stop is None
            or n_win > self._last_win
            or (state.now_s - self._last_check_s) >= self._planner_cfg.decision_period_s - 1e-9
            or state.done
            or inner_done
        ):
            self._stop = _shared_stopping_check(
                state=state,
                belief=belief,
                estimator=self._estimator,
                config=self._config,
                planner_cfg=self._planner_cfg,
                candidate_power_w=0.0,
                inner_finished=inner_done,
            )
            self._last_check_s = float(state.now_s)
            self._last_win = n_win
            if self._stop.status != "continue":
                self._stopped = True
                return ControlAction(
                    power_w=0.0,
                    mode="stop",
                    reason=f"free_stop:{self._stop.status}",
                    menu_id="free_stop",
                    stopping_decision=self._stop,
                    evidence_event_count=ledger.unique_count,
                )
        return ControlAction(
            power_w=0.0,
            mode="free",
            reason="free_cooldown",
            menu_id="free",
            stopping_decision=self._stop,
            evidence_event_count=ledger.unique_count,
        )


class _ContinuousVirtualBodyPolicy(ControllerProtocol):
    """Smooth continuous VirtualBody heating (no pulses, no steps, no discrete shelves)."""

    name: str = "continuous_vb"

    def __init__(
        self,
        noise: NoiseModelConfig,
        planner_cfg: PlannerConfig,
        *,
        body_mass_kg: float = 0.55,
        bridge_g_w_per_k: float = 1.5,
        min_c_j_per_k: float = 18.0,
        t_engage_k: float = 195.0,
        p_max_w: float = 24.0,
        prior: PriorSpec | None = None,
    ) -> None:
        self._noise = noise
        self._planner_cfg = planner_cfg
        self._prior_init = prior
        self._mass_kg = float(body_mass_kg)
        self._bridge_g = float(bridge_g_w_per_k)
        self._min_c = float(min_c_j_per_k)
        self._t_engage_k = float(t_engage_k)
        self._p_max_w = float(p_max_w)
        self._config = PlantConfig()
        self._estimator = SequentialBayesianEstimator(self._config, prior=prior, noise=noise)
        self._vb: VirtualBody | None = None
        self._last_step_s = 0.0
        self._last_check_s = -math.inf
        self._last_win = 0
        self._cold_settle_s = 0.0
        self._stop: StoppingDecision | None = None
        self._stopped = False

    def reset(self, config: PlantConfig) -> None:
        self._config = config
        self._estimator = SequentialBayesianEstimator(
            config,
            prior=(
                self._prior_init
                if self._prior_init is not None
                else build_prior_from_assembly(config.assembly_prior)
            ),
            noise=self._noise,
        )
        self._vb = None
        self._last_step_s = 0.0
        self._last_check_s = -math.inf
        self._last_win = 0
        self._cold_settle_s = 0.0
        self._stop = None
        self._stopped = False

    def belief(self) -> BeliefSnapshot:
        return self._estimator.snapshot()

    def step(
        self, state: PlantState, new_events: list[InputEvent], ledger: ObservationLedger
    ) -> ControlAction:
        belief = self._estimator.update(state, new_events, ledger)
        dt_s = max(state.now_s - self._last_step_s, self._config.dt_control_s)
        self._last_step_s = float(state.now_s)

        if self._stopped:
            return ControlAction(
                power_w=0.0,
                mode="stop",
                reason="continuous_vb_stopped",
                menu_id="continuous_vb_stop",
                stopping_decision=self._stop,
                evidence_event_count=ledger.unique_count,
            )

        t2 = state.t2_latest_k
        raw_p = 0.0
        mode: ActionMode = "free"
        if t2 is not None and math.isfinite(t2):
            if self._vb is None and t2 <= self._t_engage_k:
                self._vb = VirtualBody(
                    material="copper_ofhc",
                    mass_kg=self._mass_kg,
                    body_heat_w=0.0,
                    bridge=BridgeModel.constant(self._bridge_g),
                    initial_temp_k=t2,
                    min_heat_capacity_j_per_k=self._min_c,
                )
            if self._vb is not None:
                mode = "virtual_body"
                raw_p = self._vb.step_bounded(t2, dt_s, q_min_w=0.0, q_max_w=self._p_max_w)
            if t2 <= self._config.t_domain_min_k + 0.3 and abs(
                self._estimator.latest_cooling_rate_k_per_s
            ) <= 0.002:
                self._cold_settle_s += dt_s
            else:
                self._cold_settle_s = 0.0

        guard = apply_physical_guards(
            raw_power_w=raw_p,
            state=state,
            belief=belief,
            config=self._config,
            mode=mode,
            dt_s=dt_s,
            observed_cooling_rate_k_per_s=self._estimator.latest_cooling_rate_k_per_s,
            no_reversal_safety_factor=self._planner_cfg.no_reversal_safety_factor,
            no_reversal_sigma_mult=self._planner_cfg.no_reversal_sigma_mult,
        )
        p_cmd = guard.power_w
        inner_done = self._cold_settle_s >= 120.0
        n_win = len(self._estimator.windows)
        if (
            self._stop is None
            or n_win > self._last_win
            or (state.now_s - self._last_check_s) >= self._planner_cfg.decision_period_s - 1e-9
            or state.done
            or inner_done
        ):
            self._stop = _shared_stopping_check(
                state=state,
                belief=belief,
                estimator=self._estimator,
                config=self._config,
                planner_cfg=self._planner_cfg,
                candidate_power_w=p_cmd,
                inner_finished=inner_done,
            )
            self._last_check_s = float(state.now_s)
            self._last_win = n_win
            if self._stop.status != "continue":
                self._stopped = True
                return ControlAction(
                    power_w=0.0,
                    mode="stop",
                    reason=f"continuous_vb_stop:{self._stop.status}",
                    menu_id="continuous_vb_stop",
                    no_reversal_capped=guard.no_reversal_capped,
                    stopping_decision=self._stop,
                    evidence_event_count=ledger.unique_count,
                )
        return ControlAction(
            power_w=p_cmd,
            mode=mode,
            reason=f"continuous_vb:{guard.reason}",
            menu_id="continuous_vb",
            no_reversal_capped=guard.no_reversal_capped,
            stopping_decision=self._stop,
            evidence_event_count=ledger.unique_count,
        )


class _SnodgrassDerivPolicy(ControllerProtocol):
    """Smooth continuous Snodgrass et al. (2024) Eq. S14 derivative virtual Cu mass."""

    name: str = "snodgrass_deriv"

    def __init__(
        self,
        noise: NoiseModelConfig,
        planner_cfg: PlannerConfig,
        *,
        virtual_mass_kg: float = 0.55,
        min_c_j_per_k: float = 18.0,
        update_period_s: float = 2.0,
        ols_window_s: float = 10.0,
        t_engage_k: float = 195.0,
        p_max_w: float = 24.0,
        prior: PriorSpec | None = None,
    ) -> None:
        self._noise = noise
        self._planner_cfg = planner_cfg
        self._prior_init = prior
        self._m_v = float(virtual_mass_kg)
        self._min_c = float(min_c_j_per_k)
        self._update_period_s = float(update_period_s)
        self._ols_window_s = float(ols_window_s)
        self._t_engage_k = float(t_engage_k)
        self._p_max_w = float(p_max_w)
        self._config = PlantConfig()
        self._estimator = SequentialBayesianEstimator(self._config, prior=prior, noise=noise)
        self._t2_ring: deque[tuple[float, float]] = deque()
        self._last_t2_s = -math.inf
        self._engaged = False
        self._last_upd_s = -math.inf
        self._held_p = 0.0
        self._prev_t_k: float | None = None
        self._last_step_s = 0.0
        self._last_check_s = -math.inf
        self._last_win = 0
        self._cold_settle_s = 0.0
        self._stop: StoppingDecision | None = None
        self._stopped = False

    def reset(self, config: PlantConfig) -> None:
        self._config = config
        self._estimator = SequentialBayesianEstimator(
            config,
            prior=(
                self._prior_init
                if self._prior_init is not None
                else build_prior_from_assembly(config.assembly_prior)
            ),
            noise=self._noise,
        )
        self._t2_ring = deque()
        self._last_t2_s = -math.inf
        self._engaged = False
        self._last_upd_s = -math.inf
        self._held_p = 0.0
        self._prev_t_k = None
        self._last_step_s = 0.0
        self._last_check_s = -math.inf
        self._last_win = 0
        self._cold_settle_s = 0.0
        self._stop = None
        self._stopped = False

    def belief(self) -> BeliefSnapshot:
        return self._estimator.snapshot()

    def _causal_slope(self, now_s: float) -> float:
        pts = [(t, v) for t, v in self._t2_ring if t >= now_s - self._ols_window_s - 1e-9]
        if len(pts) < 3:
            pts = list(self._t2_ring)[-3:]
        if len(pts) < 2 or (pts[-1][0] - pts[0][0]) <= 1e-6:
            return 0.0
        t0 = pts[0][0]
        n = float(len(pts))
        sx = sy = sxx = sxy = 0.0
        for t, y in pts:
            x = t - t0
            sx += x
            sy += y
            sxx += x * x
            sxy += x * y
        denom = n * sxx - sx * sx
        return (n * sxy - sx * sy) / denom if denom > 1e-12 else 0.0

    def step(
        self, state: PlantState, new_events: list[InputEvent], ledger: ObservationLedger
    ) -> ControlAction:
        for ev in sorted(
            (e for e in new_events if e.channel == "T2" and e.quality == "good" and math.isfinite(e.value)),
            key=lambda e: (e.sample_time_s, e.conversion_id),
        ):
            if ev.sample_time_s > self._last_t2_s + 1e-12:
                self._last_t2_s = ev.sample_time_s
                self._t2_ring.append((float(ev.sample_time_s), float(ev.value)))
        if self._t2_ring:
            cutoff = self._t2_ring[-1][0] - (self._ols_window_s + 5.0)
            while len(self._t2_ring) > 4 and self._t2_ring[0][0] < cutoff:
                self._t2_ring.popleft()

        belief = self._estimator.update(state, new_events, ledger)
        dt_s = max(state.now_s - self._last_step_s, self._config.dt_control_s)
        self._last_step_s = float(state.now_s)

        if self._stopped:
            return ControlAction(
                power_w=0.0,
                mode="stop",
                reason="snodgrass_stopped",
                menu_id="snodgrass_stop",
                stopping_decision=self._stop,
                evidence_event_count=ledger.unique_count,
            )

        t2 = state.t2_latest_k
        raw_p = 0.0
        mode: ActionMode = "free"
        if t2 is not None and math.isfinite(t2):
            if not self._engaged and t2 <= self._t_engage_k:
                self._engaged = True
                self._prev_t_k = float(t2)
            if self._engaged:
                mode = "virtual_body"
                if (state.now_s - self._last_upd_s) >= self._update_period_s - 1e-9:
                    slope = self._causal_slope(state.now_s)
                    t_ref = self._prev_t_k if self._prev_t_k is not None else float(t2)
                    c_eff = effective_heat_capacity_j_per_k("copper_ofhc", self._m_v, self._min_c, t_ref)
                    self._held_p = min(max(0.0, -c_eff * slope), self._p_max_w)
                    self._prev_t_k = float(t2)
                    self._last_upd_s = float(state.now_s)
                raw_p = self._held_p
            if t2 <= self._config.t_domain_min_k + 0.3 and abs(
                self._estimator.latest_cooling_rate_k_per_s
            ) <= 0.002:
                self._cold_settle_s += dt_s
            else:
                self._cold_settle_s = 0.0

        guard = apply_physical_guards(
            raw_power_w=raw_p,
            state=state,
            belief=belief,
            config=self._config,
            mode=mode,
            dt_s=dt_s,
            observed_cooling_rate_k_per_s=self._estimator.latest_cooling_rate_k_per_s,
            no_reversal_safety_factor=self._planner_cfg.no_reversal_safety_factor,
            no_reversal_sigma_mult=self._planner_cfg.no_reversal_sigma_mult,
        )
        p_cmd = guard.power_w
        inner_done = self._cold_settle_s >= 120.0
        n_win = len(self._estimator.windows)
        if (
            self._stop is None
            or n_win > self._last_win
            or (state.now_s - self._last_check_s) >= self._planner_cfg.decision_period_s - 1e-9
            or state.done
            or inner_done
        ):
            self._stop = _shared_stopping_check(
                state=state,
                belief=belief,
                estimator=self._estimator,
                config=self._config,
                planner_cfg=self._planner_cfg,
                candidate_power_w=p_cmd,
                inner_finished=inner_done,
            )
            self._last_check_s = float(state.now_s)
            self._last_win = n_win
            if self._stop.status != "continue":
                self._stopped = True
                return ControlAction(
                    power_w=0.0,
                    mode="stop",
                    reason=f"snodgrass_stop:{self._stop.status}",
                    menu_id="snodgrass_stop",
                    no_reversal_capped=guard.no_reversal_capped,
                    stopping_decision=self._stop,
                    evidence_event_count=ledger.unique_count,
                )
        return ControlAction(
            power_w=p_cmd,
            mode=mode,
            reason=f"snodgrass_deriv:{guard.reason}",
            menu_id="snodgrass_deriv",
            no_reversal_capped=guard.no_reversal_capped,
            stopping_decision=self._stop,
            evidence_event_count=ledger.unique_count,
        )


def _make_controller(
    policy: str,
    noise: NoiseModelConfig,
    planner_cfg: PlannerConfig,
    *,
    prior: PriorSpec | None = None,
) -> ControllerProtocol:
    if policy == "free":
        return _FreeCooldownPolicy(noise=noise, planner_cfg=planner_cfg, prior=prior)
    if policy == "continuous_vb":
        return _ContinuousVirtualBodyPolicy(noise=noise, planner_cfg=planner_cfg, prior=prior)
    if policy == "snodgrass_deriv":
        return _SnodgrassDerivPolicy(noise=noise, planner_cfg=planner_cfg, prior=prior)
    if policy == "b3_oed2":
        return Oed2Planner(
            planner_config=planner_cfg,
            prior=prior,
            noise_config=noise,
            clock_fn=lambda: 0.0,
        )
    raise ValueError(f"Unsupported policy {policy!r}; expected one of {VALID_POLICIES}")


# ---------------------------------------------------------------------------
# Post-Hoc Exact SBC Statistics Helpers (Zero Truth Leakage)
# ---------------------------------------------------------------------------


def clopper_pearson_ci95(k: int, n: int) -> tuple[float, float]:
    """Exact two-sided 95% Clopper-Pearson binomial confidence interval."""
    if n <= 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k <= 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return (lo, hi)


def _checked_covariance(cov: np.ndarray, dim: int, *, positive_definite: bool = False) -> np.ndarray:
    """Validate covariance symmetry and require SPD for free density coordinates."""
    cov = np.asarray(cov)
    if (
        cov.ndim < 2 or cov.shape[-2:] != (dim, dim)
        or not np.issubdtype(cov.dtype, np.number) or np.iscomplexobj(cov)
        or not np.isfinite(cov).all()
    ):
        raise ValueError(f"SBC covariance must be finite and have shape (..., {dim}, {dim})")
    if dim == 0:
        return cov
    cov = np.asarray(cov, dtype=np.float64)
    if not np.isfinite(cov).all():
        raise ValueError("SBC covariance exceeds float64 range")
    transposed = np.swapaxes(cov, -1, -2)
    tolerance = 1e-12 * np.max(np.abs(cov), axis=(-2, -1), keepdims=True)
    if np.any(np.abs(cov - transposed) > tolerance):
        raise ValueError("SBC covariance must be symmetric")
    sym = 0.5 * cov + 0.5 * transposed
    minimum_eigenvalue = np.linalg.eigvalsh(sym)[..., 0]
    if np.any(minimum_eigenvalue < -tolerance[..., 0, 0]):
        raise ValueError("SBC covariance must be positive semidefinite")
    if positive_definite and np.any(minimum_eigenvalue <= 0.0):
        raise ValueError("SBC covariance of free coordinates must be positive definite")
    return sym


def _mahalanobis_chi2_rank(
    diff: np.ndarray,
    cov: np.ndarray,
) -> tuple[float, float, int]:
    """Compute Mahalanobis d^2 = diff^T cov^{-1} diff and exact chi^2_df CDF rank."""
    df = int(diff.size)
    sym = _checked_covariance(cov, df, positive_definite=True)
    if df == 0:
        return (float("nan"), float("nan"), 0)
    factor, _ = cho_factor(sym, lower=True)
    whitened = solve_triangular(factor, diff, lower=True)
    d2 = float(whitened @ whitened)
    return (d2, float(chi2_dist.cdf(d2, df=df)), df)


MATCHED_TAPER_SAFE_TF_MIN_K = 3.6


def _window_min_observed_temp_k(win: WindowSummary) -> float:
    """Strictly causal lower bound of observed fixture & Stage-2 temperatures in `win`."""
    vals = [
        float(win.tf_top_mid_k),
        float(win.tf_mid_k),
        float(win.tf_bot_mid_k),
        float(win.t2_start_k),
        float(win.t2_end_k),
        float(win.t2_mid_k),
    ]
    if win.tf_top_start_k > 0.0:
        vals.append(float(win.tf_top_start_k))
    if win.tf_top_end_k > 0.0:
        vals.append(float(win.tf_top_end_k))
    if win.contact_t2_temps is not None and win.contact_t2_temps.size > 0:
        vals.append(float(np.min(win.contact_t2_temps)))
    return min(vals)


def filter_matched_taper_safe_windows(
    windows: Sequence[WindowSummary],
    *,
    min_tf_k: float = MATCHED_TAPER_SAFE_TF_MIN_K,
) -> list[WindowSummary]:
    """Causally exclude windows below `min_tf_k` (3.6 K > 3.5 K negative-B0 taper onset).

    Depends strictly on observed window temperatures (zero truth or parameter dependence),
    preventing untapered `fix`/`grad` residuals below 3.5 K from mismatching the energy-conserving
    fixture floor taper in `PriorPredictivePlant` when `B0 < 0`.
    """
    thresh = float(min_tf_k)
    return [w for w in windows if _window_min_observed_temp_k(w) >= thresh]


def relinearize_matched_estimator(
    est: SequentialBayesianEstimator,
    *,
    now_s: float,
    t_screen_ref_k: float = _SCREEN_REF_K,
    min_tf_k: float = MATCHED_TAPER_SAFE_TF_MIN_K,
) -> tuple[BeliefSnapshot, np.ndarray, np.ndarray, QuadratureMixtureComponents | None, int]:
    """Run freeze-grid MAP/Laplace + 1D mixture export on causally taper-safe matched windows.

    Returns `(snapshot, theta_map, cov, mixture_components, n_filtered_windows)`.
    """
    all_wins = est.windows
    safe_wins = filter_matched_taper_safe_windows(all_wins, min_tf_k=min_tf_k)
    n_filtered = len(all_wins) - len(safe_wins)
    if not safe_wins:
        return (
            est.snapshot(now_s=now_s),
            est.posterior_mean.copy(),
            est.posterior_cov.copy(),
            None,
            n_filtered,
        )
    res = solve_map_laplace(
        windows=safe_wins,
        prior=est.prior,
        noise=est._noise,
        t2_samples_k=est._builder.all_t2_values,
        target_resolution_k=est._config.target_resolution_k,
        now_s=float(now_s),
        unique_conversions=est._unique_count,
        theta_init=None,
        max_iters=12,
        tol=1e-6,
        n_outer_var_iters=4,
        grid_profile="freeze",
        compute_mixture_summary=True,
        t_screen_ref_k=t_screen_ref_k,
        return_mixture_components=True,
    )
    return (
        res.snapshot,
        res.theta_map.copy(),
        res.cov.copy(),
        res.mixture_components,
        n_filtered,
    )


def _fit_edge_tail_params(
    h1: float,
    h2: float | None,
    l0: float,
    l1: float,
    l2: float | None,
) -> tuple[float, float, float]:
    """Fit outward log-density `q(u) = l0 - g * u - 0.5 * a * u^2` (`u >= 0`) from inward nodes."""
    d1 = (l1 - l0) / h1
    if h2 is not None and l2 is not None and h2 > 1e-12:
        d2 = (l2 - l1) / h2
        a = -2.0 * (d2 - d1) / (h1 + h2)
        if a > 1e-12:
            g = d1 + 0.5 * a * h1
            return (l0, g, a)
    return (l0, d1, 0.0)


def _tail_log_integral(u0: float, params: tuple[float, float, float]) -> float:
    """Exact log of `int_{u0}^{inf} exp(l0 - g*u - 0.5*a*u^2) du` with zero overflow/cancellation."""
    l0, g, a = params
    if a > 1e-12:
        sqrt_a = math.sqrt(a)
        sigma = 1.0 / sqrt_a
        z = -(u0 * sqrt_a + g / sqrt_a)
        if z <= 0.0:
            erfcx_val = float(erfcx(-z / math.sqrt(2.0)))
            if erfcx_val <= 0.0 or not math.isfinite(erfcx_val):
                return float("-inf")
            return (
                l0
                - g * u0
                - 0.5 * a * u0 * u0
                + 0.5 * math.log(0.5 * math.pi)
                + math.log(sigma)
                + math.log(erfcx_val)
            )
        return (
            l0
            + 0.5 * (g * g) / a
            + 0.5 * math.log(2.0 * math.pi)
            + math.log(sigma)
            + float(log_ndtr(z))
        )
    if g > 1e-12:
        return l0 - g * u0 - math.log(g)
    return float("-inf")


def _split_common13_and_extra_indices(
    t_grid_k: Sequence[float],
) -> tuple[list[int], list[int]]:
    """Return the two additional SBC blocks only when both really exist."""
    common13 = [
        i
        for i, tk in enumerate(t_grid_k)
        if any(abs(float(tk) - tc) <= 1e-6 for tc in DEFAULT_T_GRID_K)
    ]
    c_set = set(common13)
    extra = [i for i in range(len(t_grid_k)) if i not in c_set]
    return (common13, extra) if len(common13) == 13 and len(extra) == 4 else ([], [])


def _conditional_gaussian_moments(
    x_b: np.ndarray,
    mu_a: np.ndarray,
    mu_b: np.ndarray,
    cov_aa: np.ndarray,
    cov_bb: np.ndarray,
    cov_ab: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Schur-complement conditional Gaussian moments `(mu_{a|b}, cov_{a|b})`."""
    d_b = int(mu_b.size)
    sym_aa = _checked_covariance(cov_aa, mu_a.size, positive_definite=True)
    if d_b == 0:
        return mu_a.copy(), sym_aa
    sym_bb = _checked_covariance(cov_bb, d_b, positive_definite=True)
    rhs = np.column_stack((cov_ab.T, x_b - mu_b))
    factor, _ = cho_factor(sym_bb, lower=True)
    whitened = solve_triangular(factor, rhs, lower=True)
    # Form the Schur term as a Gram matrix. A second triangular solve followed
    # by gain @ cov_ab.T can lose symmetry when the conditioning block is ill-conditioned.
    cross = whitened[:, :-1]
    mu_cond = mu_a + cross.T @ whitened[:, -1]
    cov_cond = _checked_covariance(sym_aa - cross.T @ cross, mu_a.size, positive_definite=True)
    return mu_cond, cov_cond


def _cov_requires_eig_projection(cov: np.ndarray) -> bool:
    """Return True if symmetric `cov` has any eigenvalue below relative PSD floor `1e-12 * max`."""
    if cov.size == 0:
        return False
    sym = 0.5 * (cov + cov.T)
    eigvals = np.linalg.eigvalsh(sym)
    max_eig = float(np.max(eigvals))
    if not math.isfinite(max_eig) or max_eig <= 0.0:
        return True
    floor = max(1e-12 * max_eig, 1e-15)
    return bool(float(np.min(eigvals)) < floor)


def _hpd_mc_se(rank_val: float, n_draws: int) -> float:
    """Binomial Monte Carlo standard error `sqrt(p * (1 - p) / N_mc)` of an HPD rank."""
    if not math.isfinite(rank_val) or n_draws <= 0:
        return float("nan")
    p = min(max(float(rank_val), 0.0), 1.0)
    return float(math.sqrt(max(p * (1.0 - p), 0.0) / float(n_draws)))


def _f_bg_trapezoidal_cdf_and_z(
    f_val: float,
    f_nodes: np.ndarray,
    log_dens_arr: np.ndarray,
) -> tuple[float, float]:
    """Continuous piecewise-linear trapezoidal CDF + exact Gaussian/exponential tail continuation.

    Integrates BOTH left and right interior segments directly in log-space (`logsumexp`) without
    subtracting `int_area - a_left_int`, eliminating catastrophic right-tail cancellation while
    keeping `z_f = Phi^{-1}(cdf)` strictly monotonic and mirror-symmetric across `(-inf, +inf)`.
    """
    f_all = np.asarray(f_nodes, dtype=np.float64)
    ld_all = np.asarray(log_dens_arr, dtype=np.float64)
    finite = np.isfinite(ld_all)
    if np.count_nonzero(finite) < 2:
        return (0.5, 0.0)
    f = f_all[finite]
    ld = ld_all[finite]
    ml = float(np.max(ld))
    log_p = ld - ml
    dx = np.diff(f)
    if np.any(dx <= 0.0):
        valid_seg = dx > 0.0
        log_seg = np.where(
            valid_seg,
            np.log(0.5 * np.where(valid_seg, dx, 1.0)) + np.logaddexp(log_p[:-1], log_p[1:]),
            float("-inf"),
        )
    else:
        log_seg = np.log(0.5 * dx) + np.logaddexp(log_p[:-1], log_p[1:])
    if not np.any(np.isfinite(log_seg)):
        return (0.5, 0.0)

    h1_l = float(f[1] - f[0])
    h2_l = float(f[2] - f[1]) if f.size >= 3 else None
    left_params = _fit_edge_tail_params(
        h1_l,
        h2_l,
        float(log_p[0]),
        float(log_p[1]),
        float(log_p[2]) if f.size >= 3 else None,
    )
    h1_r = float(f[-1] - f[-2])
    h2_r = float(f[-2] - f[-3]) if f.size >= 3 else None
    right_params = _fit_edge_tail_params(
        h1_r,
        h2_r,
        float(log_p[-1]),
        float(log_p[-2]),
        float(log_p[-3]) if f.size >= 3 else None,
    )
    log_mass_l = _tail_log_integral(0.0, left_params)
    log_mass_r = _tail_log_integral(0.0, right_params)
    log_mass_int = float(logsumexp(log_seg))
    log_tot = float(logsumexp(np.array([log_mass_l, log_mass_int, log_mass_r], dtype=np.float64)))

    if f_val <= float(f[0]):
        log_cdf = _tail_log_integral(float(f[0]) - float(f_val), left_params) - log_tot
        if not math.isfinite(log_cdf):
            return (0.0, float(ndtri(1e-15)))
        log_cdf = min(log_cdf, -1e-16)
        return (float(math.exp(log_cdf)), float(ndtri_exp(log_cdf)))

    if f_val >= float(f[-1]):
        log_sf = _tail_log_integral(float(f_val) - float(f[-1]), right_params) - log_tot
        if not math.isfinite(log_sf):
            return (1.0, float(-ndtri(1e-15)))
        log_sf = min(log_sf, -1e-16)
        return (float(-math.expm1(log_sf)), float(-ndtri_exp(log_sf)))

    idx = int(np.searchsorted(f, f_val, side="right")) - 1
    idx = max(0, min(idx, f.size - 2))
    d_seg = float(f[idx + 1] - f[idx])
    l0 = float(log_p[idx])
    l1 = float(log_p[idx + 1])
    if d_seg <= 1e-18:
        log_part_l = float("-inf")
        log_part_r = float("-inf")
    else:
        w_l = max(float(f_val) - float(f[idx]), 0.0)
        w_r = max(float(f[idx + 1]) - float(f_val), 0.0)
        frac = min(max(w_l / d_seg, 0.0), 1.0)
        if frac <= 0.0:
            log_p_at = l0
        elif frac >= 1.0:
            log_p_at = l1
        else:
            log_p_at = float(np.logaddexp(math.log1p(-frac) + l0, math.log(frac) + l1))
        log_part_l = (
            math.log(0.5 * w_l) + float(np.logaddexp(l0, log_p_at))
            if w_l > 0.0
            else float("-inf")
        )
        log_part_r = (
            math.log(0.5 * w_r) + float(np.logaddexp(log_p_at, l1))
            if w_r > 0.0
            else float("-inf")
        )

    left_terms: list[float] = [log_mass_l, log_part_l]
    if idx > 0:
        left_terms.append(float(logsumexp(log_seg[:idx])))
    right_terms: list[float] = [log_part_r, log_mass_r]
    if idx + 1 < log_seg.size:
        right_terms.append(float(logsumexp(log_seg[idx + 1 :])))

    log_cdf = float(logsumexp(np.array(left_terms, dtype=np.float64))) - log_tot
    log_sf = float(logsumexp(np.array(right_terms, dtype=np.float64))) - log_tot
    if log_cdf <= log_sf:
        log_cdf = min(log_cdf, -1e-16)
        return (float(math.exp(log_cdf)), float(ndtri_exp(log_cdf)))
    log_sf = min(log_sf, -1e-16)
    return (float(-math.expm1(log_sf)), float(-ndtri_exp(log_sf)))


def _f_bg_trapezoidal_cdf(
    f_val: float,
    f_nodes: np.ndarray,
    log_dens_arr: np.ndarray,
) -> float:
    """Exact continuous piecewise-linear trapezoidal CDF with analytic tail continuation."""
    cdf, _ = _f_bg_trapezoidal_cdf_and_z(f_val, f_nodes, log_dens_arr)
    return cdf


def _hpd_seed_sequence(
    seed: int,
    t_grid_k: Sequence[float],
    *,
    snapshot: Literal["standalone", "checkpoint", "stop"],
    block: Literal["q2", "common13", "extra_given_common"],
) -> np.random.SeedSequence:
    """Address HPD Monte Carlo independently by trial, grid, snapshot and block.

    Trials with the same address may intentionally share random numbers in paired
    accuracy comparisons. Workers and evaluation order are outside the address.
    """
    snapshot_id = ("standalone", "checkpoint", "stop").index(snapshot)
    block_id = ("q2", "common13", "extra_given_common").index(block)
    grid_words = np.ascontiguousarray(t_grid_k, dtype="<f8").view("<u4").tolist()
    # Purpose tag followed by exact, ordered binary64 grid coordinates.
    return np.random.SeedSequence(
        int(seed), spawn_key=(0x485044, snapshot_id, block_id, len(grid_words), *grid_words)
    )


def _hpd_mc_rngs(seed: int | np.random.SeedSequence) -> tuple[np.random.Generator, np.random.Generator]:
    """Component-selection and Gaussian-noise streams at fixed role coordinates."""
    root = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    selection, noise = (
        np.random.default_rng(np.random.SeedSequence(
            root.entropy, spawn_key=(*root.spawn_key, role), pool_size=root.pool_size,
        ))
        for role in (0, 1)
    )
    return selection, noise


def _mixture_hpd_rank_with_se(
    x_true: np.ndarray,
    w_norm: np.ndarray,
    mu_sub: np.ndarray,
    cov_sub_batch: np.ndarray,
    *,
    seed: int | np.random.SeedSequence = 0,
    n_draws: int = 1500,
) -> tuple[float, float]:
    """Exact HPD rank `P_{X ~ p_mix}(log p_mix(X) >= log p_mix(x_true))` and MC standard error.

    For a single-component Gaussian (`k_cnt == 1`), evaluates the exact chi^2 CDF with `mc_se = 0.0`.
    """
    d_sub, _n_q = mu_sub.shape
    w = np.asarray(w_norm, dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-30)
    keep = w > 1e-12
    w_k = w[keep]
    w_k = w_k / max(float(np.sum(w_k)), 1e-30)
    mu_k = mu_sub[:, keep]
    cov_k = _checked_covariance(cov_sub_batch[keep], d_sub, positive_definite=True)
    k_cnt = int(w_k.size)
    if k_cnt == 0 or d_sub == 0:
        return (float("nan"), float("nan"))

    if k_cnt == 1:
        _d2, rank_exact, _df = _mahalanobis_chi2_rank(x_true - mu_k[:, 0], cov_k[0])
        return (rank_exact, 0.0)

    L_k = np.linalg.cholesky(cov_k)
    logdet_k = 2.0 * np.sum(
        np.log(np.maximum(np.diagonal(L_k, axis1=1, axis2=2), 1e-30)), axis=1
    )
    log_w_k = np.log(np.maximum(w_k, 1e-300))
    const = -0.5 * d_sub * math.log(2.0 * math.pi)

    selection_rng, noise_rng = _hpd_mc_rngs(seed)
    comp_ids = selection_rng.choice(k_cnt, size=n_draws, p=w_k)
    z_std = noise_rng.standard_normal((n_draws, d_sub))
    samples = mu_k[:, comp_ids].T + np.einsum("mij,mj->mi", L_k[comp_ids], z_std)

    def _log_pmix(pts: np.ndarray) -> np.ndarray:
        m_pts = pts.shape[0]
        log_terms = np.empty((m_pts, k_cnt), dtype=np.float64)
        for j in range(k_cnt):
            diff = (pts - mu_k[:, j][None, :]).T
            sol = np.linalg.solve(L_k[j], diff)
            q2_val = np.sum(sol * sol, axis=0)
            log_terms[:, j] = log_w_k[j] + const - 0.5 * logdet_k[j] - 0.5 * q2_val
        return logsumexp(log_terms, axis=1)

    lp_true = float(_log_pmix(x_true[None, :])[0])
    lp_samp = _log_pmix(samples)
    rank = float(np.mean(lp_samp >= lp_true))
    return (rank, _hpd_mc_se(rank, n_draws))


def _mixture_hpd_rank_subspace(
    x_true: np.ndarray,
    w_norm: np.ndarray,
    mu_sub: np.ndarray,
    cov_sub_batch: np.ndarray,
    *,
    seed: int | np.random.SeedSequence = 0,
    n_draws: int = 1500,
) -> float:
    """Exact HPD rank `P_{X ~ p_mix}(log p_mix(X) >= log p_mix(x_true))` in `d_sub` dimensions."""
    rank, _se = _mixture_hpd_rank_with_se(
        x_true, w_norm, mu_sub, cov_sub_batch, seed=seed, n_draws=n_draws
    )
    return rank


def _conditional_mixture_hpd_rank_with_se(
    x_a: np.ndarray,
    x_b: np.ndarray,
    w_norm: np.ndarray,
    mu_a_mat: np.ndarray,
    mu_b_mat: np.ndarray,
    cov_aa_batch: np.ndarray,
    cov_bb_batch: np.ndarray,
    cov_ab_batch: np.ndarray,
    *,
    seed: int | np.random.SeedSequence = 0,
    n_draws: int = 1500,
) -> tuple[float, float]:
    """Exact conditional Gaussian-mixture HPD rank for `p(X_a | X_b = x_b)` via Bayesian reweighting.

    Retains ALL positive-weight prior components (`w > 0`) through log-space Bayesian reweighting
    so a strongly favored low-prior-weight component is never discarded prematurely; negligible-weight
    pruning (`<= 1e-12`) is applied strictly AFTER normalizing the conditional weights `w_post`.
    """
    d_a = int(x_a.size)
    d_b = int(x_b.size)
    if d_a == 0:
        return (float("nan"), float("nan"))
    w_raw = np.asarray(w_norm, dtype=np.float64)
    pos_idx = np.flatnonzero(np.isfinite(w_raw) & (w_raw > 0.0))
    if pos_idx.size == 0:
        return (float("nan"), float("nan"))

    k_pos = int(pos_idx.size)
    log_w_post = np.empty(k_pos, dtype=np.float64)
    const_b = -0.5 * d_b * math.log(2.0 * math.pi)

    for out_i, src_i in enumerate(pos_idx.tolist()):
        mu_b_k = mu_b_mat[:, src_i]
        cov_bb_k = cov_bb_batch[src_i]
        if d_b == 0:
            log_lik_b = 0.0
        else:
            sym_bb = _checked_covariance(cov_bb_k, d_b, positive_definite=True)
            L_b = np.linalg.cholesky(sym_bb)
            logdet_b = float(2.0 * np.sum(np.log(np.diag(L_b))))
            whitened_b = solve_triangular(L_b, x_b - mu_b_k, lower=True)
            quad_b = float(whitened_b @ whitened_b)
            log_lik_b = const_b - 0.5 * logdet_b - 0.5 * quad_b
        log_w_post[out_i] = math.log(float(w_raw[src_i])) + log_lik_b

    log_norm = float(logsumexp(log_w_post))
    if not math.isfinite(log_norm):
        return (float("nan"), float("nan"))
    w_post_all = np.exp(np.clip(log_w_post - log_norm, -700.0, 0.0))
    w_post_all = w_post_all / max(float(np.sum(w_post_all)), 1e-30)

    keep_post = np.flatnonzero(w_post_all > 1e-12)
    if keep_post.size == 0:
        keep_post = np.array([int(np.argmax(log_w_post))], dtype=int)
    w_post = w_post_all[keep_post]
    w_post = w_post / max(float(np.sum(w_post)), 1e-30)

    k_keep = int(keep_post.size)
    mu_cond_mat = np.empty((d_a, k_keep), dtype=np.float64)
    cov_cond_batch = np.empty((k_keep, d_a, d_a), dtype=np.float64)
    for out_j, pos_j in enumerate(keep_post.tolist()):
        src_i = int(pos_idx[pos_j])
        mu_c, cov_c = _conditional_gaussian_moments(
            x_b,
            mu_a_mat[:, src_i],
            mu_b_mat[:, src_i],
            cov_aa_batch[src_i],
            cov_bb_batch[src_i],
            cov_ab_batch[src_i],
        )
        mu_cond_mat[:, out_j] = mu_c
        cov_cond_batch[out_j] = cov_c

    return _mixture_hpd_rank_with_se(
        x_a,
        w_post,
        mu_cond_mat,
        cov_cond_batch,
        seed=seed,
        n_draws=n_draws,
    )


def evaluate_mixture_sbc_diagnostics(
    *,
    draw: PriorDrawRecord,
    components: QuadratureMixtureComponents,
    t_grid_k: Sequence[float],
    hpd_seed: int = 0,
    hpd_snapshot: Literal["standalone", "checkpoint", "stop"] = "standalone",
    hpd_draws: int = 1500,
) -> dict[str, Any]:
    """Compute exact 1D-quadrature mixture PITs, all 5 conditional/joint blocks, and HPD MC SE.

    Uses only the public `QuadratureMixtureComponents` interface (zero private `_quad_stats` access).
    Works identically for both 13-knot (24-D) and 17-knot (28-D) grids.
    """
    n = len(t_grid_k)
    theta_true = np.asarray(draw.theta_true, dtype=np.float64)
    dim = int(theta_true.size)
    f_idx = int(components.f_idx)
    b0_loc = int(components.b0_loc)
    eta_idx = np.asarray(components.eta_idx, dtype=int)
    eta_pos = {int(full_i): loc_i for loc_i, full_i in enumerate(eta_idx.tolist())}
    w_n = np.asarray(components.w_norm, dtype=np.float64)
    mu_m = np.asarray(components.mu_mat, dtype=np.float64)
    cov_b = _checked_covariance(components.cov_eta_batch, eta_idx.size, positive_definite=True)
    n_q = components.f_nodes.size
    if (
        w_n.shape != (n_q,) or mu_m.shape != (dim, n_q) or cov_b.shape != (n_q, dim - 1, dim - 1)
        or not np.isfinite(w_n).all() or np.any(w_n < 0) or not np.isfinite(mu_m).all()
        or not math.isclose(math.fsum(w_n), 1.0, rel_tol=0.0, abs_tol=1e-12)
        or sorted([*eta_idx.tolist(), f_idx]) != list(range(dim))
    ):
        raise ValueError("Invalid SBC mixture coordinates, moments, or weights")

    # 1. Exact marginal mixture PITs for all coordinates
    pit_mix = np.empty(dim, dtype=np.float64)
    cdf_f, z_f = _f_bg_trapezoidal_cdf_and_z(
        float(theta_true[f_idx]), components.f_nodes, components.log_dens_arr
    )
    pit_mix[f_idx] = cdf_f
    for full_i in eta_idx.tolist():
        loc_i = eta_pos[full_i]
        sds_q = np.sqrt(cov_b[:, loc_i, loc_i])
        pit_mix[full_i] = float(
            np.dot(w_n, ndtr((float(theta_true[full_i]) - mu_m[full_i, :]) / sds_q))
        )

    q2_rank_mix = pit_mix[:n]
    q2_hit90_mix = (q2_rank_mix >= 0.05) & (q2_rank_mix <= 0.95)
    asm_rank_mix = pit_mix[n:]
    asm_hit90_mix = (asm_rank_mix >= 0.05) & (asm_rank_mix <= 0.95)

    # 2. Exact Rosenblatt joint & conditional blocks given f_true:
    #    - full: Z_f^2 + D^2(eta | f_true)
    #    - assembly11: Z_f^2 + D^2(asm_excl_f | f_true)
    #    - q_given_assembly: exact Schur complement Q | (f_true, asm_excl_f_true)
    #      satisfying exact algebraic decomposition D^2_full == D^2_asm11 + D^2_{Q|A}
    mu_eta_at_f, cov_eta_at_f = components.conditional_eta(float(theta_true[f_idx]))
    diff_eta = theta_true[eta_idx] - mu_eta_at_f

    d2_eta_cond, _r_eta, _ = _mahalanobis_chi2_rank(diff_eta, cov_eta_at_f)
    d2_full_mix = z_f * z_f + d2_eta_cond
    r_full_mix = float(chi2_dist.cdf(d2_full_mix, df=dim))

    q2_locs = [eta_pos[k] for k in range(n)]
    asm_eta_locs = [eta_pos[k] for k in range(n, dim) if k != f_idx]
    d2_asm_cond, _, _ = _mahalanobis_chi2_rank(
        diff_eta[asm_eta_locs], cov_eta_at_f[np.ix_(asm_eta_locs, asm_eta_locs)]
    )
    df_asm = dim - n
    d2_asm_mix = z_f * z_f + d2_asm_cond
    r_asm_mix = float(chi2_dist.cdf(d2_asm_mix, df=df_asm))

    mu_q_given_asm, cov_q_given_asm = _conditional_gaussian_moments(
        theta_true[eta_idx[asm_eta_locs]],
        mu_eta_at_f[q2_locs],
        mu_eta_at_f[asm_eta_locs],
        cov_eta_at_f[np.ix_(q2_locs, q2_locs)],
        cov_eta_at_f[np.ix_(asm_eta_locs, asm_eta_locs)],
        cov_eta_at_f[np.ix_(q2_locs, asm_eta_locs)],
    )
    d2_q_given_asm, r_q_given_asm, df_q_given_asm = _mahalanobis_chi2_rank(
        theta_true[:n] - mu_q_given_asm, cov_q_given_asm
    )

    z_b0_cond = float(diff_eta[b0_loc]) / math.sqrt(
        max(float(cov_eta_at_f[b0_loc, b0_loc]), 1e-18)
    )
    d2_bf_mix = z_f * z_f + z_b0_cond * z_b0_cond
    r_bf_mix = float(chi2_dist.cdf(d2_bf_mix, df=2))

    # 3. Exact marginal & conditional Gaussian-mixture HPD ranks with explicit MC SE
    q_arr = np.arange(n_q)
    r_q2_hpd, se_q2_hpd = _mixture_hpd_rank_with_se(
        theta_true[:n],
        w_n,
        mu_m[:n, :],
        cov_b[np.ix_(q_arr, q2_locs, q2_locs)],
        seed=_hpd_seed_sequence(hpd_seed, t_grid_k, snapshot=hpd_snapshot, block="q2"),
        n_draws=hpd_draws,
    )
    mc_se_at_90 = float(math.sqrt(0.9 * 0.1 / float(hpd_draws))) if hpd_draws > 0 else float("nan")

    common13_idx, extra4_idx = _split_common13_and_extra_indices(t_grid_k)

    out: dict[str, Any] = {
        "grid_profile": components.grid_profile,
        "ess_q": float(components.ess_q),
        "n_quad_nodes": n_q,
        "q2_rank_mix": q2_rank_mix.tolist(),
        "q2_hit90_mix": [bool(x) for x in q2_hit90_mix],
        "asm_rank_mix": asm_rank_mix.tolist(),
        "asm_hit90_mix": [bool(x) for x in asm_hit90_mix],
        "maha_full_mix_d2": float(d2_full_mix),
        "maha_full_mix_df": dim,
        "maha_full_mix_rank": r_full_mix,
        "maha_full_mix_hit90": bool(math.isfinite(r_full_mix) and r_full_mix <= 0.90),
        "maha_asm11_mix_d2": float(d2_asm_mix),
        "maha_asm11_mix_df": df_asm,
        "maha_asm11_mix_rank": r_asm_mix,
        "maha_asm11_mix_hit90": bool(math.isfinite(r_asm_mix) and r_asm_mix <= 0.90),
        "q_given_assembly_mix_d2": float(d2_q_given_asm),
        "q_given_assembly_mix_df": df_q_given_asm,
        "q_given_assembly_mix_rank": r_q_given_asm,
        "q_given_assembly_mix_hit90": bool(
            math.isfinite(r_q_given_asm) and r_q_given_asm <= 0.90
        ),
        "maha_b0_fbg_2d_mix_d2": float(d2_bf_mix),
        "maha_b0_fbg_2d_mix_df": 2,
        "maha_b0_fbg_2d_mix_rank": r_bf_mix,
        "maha_b0_fbg_2d_mix_hit90": bool(math.isfinite(r_bf_mix) and r_bf_mix <= 0.90),
        "q2_mix_hpd_df": n,
        "q2_mix_hpd_rank": r_q2_hpd,
        "q2_mix_hpd_hit90": bool(math.isfinite(r_q2_hpd) and r_q2_hpd <= 0.90),
        "q2_mix_hpd_n_mc": int(hpd_draws),
        "q2_mix_hpd_mc_se": se_q2_hpd,
        "q2_mix_hpd_mc_se_at_90": mc_se_at_90,
    }
    if extra4_idx and common13_idx:
        c13_locs = [eta_pos[k] for k in common13_idx]
        e4_locs = [eta_pos[k] for k in extra4_idx]
        r_c13_hpd, se_c13_hpd = _mixture_hpd_rank_with_se(
            theta_true[common13_idx],
            w_n,
            mu_m[common13_idx, :],
            cov_b[np.ix_(q_arr, c13_locs, c13_locs)],
            seed=_hpd_seed_sequence(hpd_seed, t_grid_k, snapshot=hpd_snapshot, block="common13"),
            n_draws=hpd_draws,
        )
        r_e4_hpd, se_e4_hpd = _conditional_mixture_hpd_rank_with_se(
            theta_true[extra4_idx],
            theta_true[common13_idx],
            w_n,
            mu_m[extra4_idx, :],
            mu_m[common13_idx, :],
            cov_b[np.ix_(q_arr, e4_locs, e4_locs)],
            cov_b[np.ix_(q_arr, c13_locs, c13_locs)],
            cov_b[np.ix_(q_arr, e4_locs, c13_locs)],
            seed=_hpd_seed_sequence(hpd_seed, t_grid_k, snapshot=hpd_snapshot, block="extra_given_common"),
            n_draws=hpd_draws,
        )
        out.update(
            {
                "common13_mix_hpd_df": len(common13_idx),
                "common13_mix_hpd_rank": r_c13_hpd,
                "common13_mix_hpd_hit90": bool(math.isfinite(r_c13_hpd) and r_c13_hpd <= 0.90),
                "common13_mix_hpd_n_mc": int(hpd_draws),
                "common13_mix_hpd_mc_se": se_c13_hpd,
                "common13_mix_hpd_mc_se_at_90": mc_se_at_90,
                "extra4_given_13_mix_hpd_df": len(extra4_idx),
                "extra4_given_13_mix_hpd_rank": r_e4_hpd,
                "extra4_given_13_mix_hpd_hit90": bool(
                    math.isfinite(r_e4_hpd) and r_e4_hpd <= 0.90
                ),
                "extra4_given_13_mix_hpd_n_mc": int(hpd_draws),
                "extra4_given_13_mix_hpd_mc_se": se_e4_hpd,
                "extra4_given_13_mix_hpd_mc_se_at_90": mc_se_at_90,
            }
        )
    return out


def _evaluate_snapshot_sbc(
    *,
    draw: PriorDrawRecord,
    belief: BeliefSnapshot,
    post_mean: np.ndarray,
    post_cov: np.ndarray,
    t_grid_k: tuple[float, ...],
    mixture_components: QuadratureMixtureComponents | None = None,
    hpd_seed: int = 0,
    hpd_snapshot: Literal["standalone", "checkpoint", "stop"] = "standalone",
) -> dict[str, Any]:
    """Compute all post-hoc SBC ranks, z-scores, errors, and ellipsoids for one belief snapshot."""
    n = len(t_grid_k)
    dim = int(draw.theta_true.size)
    theta_true = draw.theta_true
    names = draw.param_names

    # Q2 knot marginal diagnostics (strictly using belief.q2_mean_w and belief.q2_sd_w)
    q2_true = theta_true[:n]
    q2_mean = np.asarray(belief.q2_mean_w, dtype=np.float64)
    q2_sd = np.asarray(belief.q2_sd_w, dtype=np.float64)
    if (
        q2_mean.shape != (n,) or q2_sd.shape != (n,) or not np.isfinite(q2_mean).all()
        or not np.isfinite(q2_sd).all() or np.any(q2_sd <= 0)
    ):
        raise ValueError("Invalid SBC Q2 posterior mean or standard deviation")
    q2_err = q2_mean - q2_true
    q2_z = (q2_true - q2_mean) / q2_sd
    q2_rank = norm_dist.cdf(q2_z)
    q2_hit90 = (q2_rank >= 0.05) & (q2_rank <= 0.95)
    visited = tuple(bool(v) for v in belief.visited_mask)

    # Net cooling power N(T_k) = Q2(T_k) - B0 - eps_A * SIGMA_SB * (T_scr_ref^4 - T_k^4)
    idx_b0 = _param_index(names, "background_b0_w")
    idx_ln_rad = _param_index(names, "ln_rad_eps_a")
    b0_post = float(post_mean[n + idx_b0]) if idx_b0 is not None else float(belief.background_mean_w)
    ln_rad_post = (
        float(np.clip(post_mean[n + idx_ln_rad], -14.0, 0.0))
        if idx_ln_rad is not None
        else math.log(0.008)
    )
    eps_a_post = math.exp(ln_rad_post)
    ts4_ref = _SCREEN_REF_K**4

    net_true = np.empty(n, dtype=np.float64)
    net_mean = np.empty(n, dtype=np.float64)
    net_sd = np.empty(n, dtype=np.float64)
    for i, tk in enumerate(t_grid_k):
        rad_drive = SIGMA_SB * (ts4_ref - float(tk) ** 4)
        net_true[i] = float(q2_true[i]) - draw.background_b0_w - draw.rad_eps_a_m2 * rad_drive
        q_rad_p = eps_a_post * rad_drive
        net_mean[i] = float(post_mean[i]) - b0_post - q_rad_p
        g_vec = np.zeros(dim, dtype=np.float64)
        g_vec[i] = 1.0
        if idx_b0 is not None:
            g_vec[n + idx_b0] = -1.0
        if idx_ln_rad is not None:
            g_vec[n + idx_ln_rad] = -q_rad_p
        net_sd[i] = math.sqrt(max(float(g_vec @ (post_cov @ g_vec)), 1e-16))
    net_z = (net_true - net_mean) / net_sd
    net_rank = norm_dist.cdf(net_z)
    net_hit90 = (net_rank >= 0.05) & (net_rank <= 0.95)

    # Assembly parameters marginal diagnostics (exact posterior_mean & diag(posterior_cov))
    asm_true = theta_true[n:]
    asm_mean = post_mean[n:]
    asm_sd = np.sqrt(np.maximum(np.diag(post_cov[n:, n:]), 1e-16))
    asm_z = (asm_true - asm_mean) / asm_sd
    asm_rank = norm_dist.cdf(asm_z)
    asm_hit90 = (asm_rank >= 0.05) & (asm_rank <= 0.95)

    # Multivariate Mahalanobis chi^2 ellipsoids (1 trial = 1 independent replicate!)
    d2_q2, rank_q2_maha, df_q2 = _mahalanobis_chi2_rank(
        q2_true - post_mean[:n], post_cov[:n, :n]
    )
    vis_idx = [i for i, v in enumerate(visited) if v]
    if vis_idx:
        d2_q2_vis, rank_q2_vis_maha, df_q2_vis = _mahalanobis_chi2_rank(
            q2_true[vis_idx] - post_mean[vis_idx],
            post_cov[np.ix_(vis_idx, vis_idx)],
        )
    else:
        d2_q2_vis, rank_q2_vis_maha, df_q2_vis = (float("nan"), float("nan"), 0)
    d2_full, rank_full_maha, df_full = _mahalanobis_chi2_rank(
        theta_true - post_mean, post_cov
    )
    d2_asm11, rank_asm11_maha, df_asm11 = _mahalanobis_chi2_rank(
        asm_true - asm_mean, post_cov[n:, n:]
    )
    mu_q_given_asm_g, cov_q_given_asm_g = _conditional_gaussian_moments(
        asm_true,
        post_mean[:n],
        post_mean[n:],
        post_cov[:n, :n],
        post_cov[n:, n:],
        post_cov[:n, n:],
    )
    d2_q_given_asm_g, rank_q_given_asm_g, df_q_given_asm_g = _mahalanobis_chi2_rank(
        q2_true - mu_q_given_asm_g, cov_q_given_asm_g
    )
    common13_idx, extra4_idx = _split_common13_and_extra_indices(t_grid_k)
    if extra4_idx and common13_idx:
        d2_c13, rank_c13, df_c13 = _mahalanobis_chi2_rank(
            q2_true[common13_idx] - post_mean[common13_idx],
            post_cov[np.ix_(common13_idx, common13_idx)],
        )
        mu_e4_g, cov_e4_g = _conditional_gaussian_moments(
            q2_true[common13_idx],
            post_mean[extra4_idx],
            post_mean[common13_idx],
            post_cov[np.ix_(extra4_idx, extra4_idx)],
            post_cov[np.ix_(common13_idx, common13_idx)],
            post_cov[np.ix_(extra4_idx, common13_idx)],
        )
        d2_e4_g, rank_e4_g, df_e4_g = _mahalanobis_chi2_rank(
            q2_true[extra4_idx] - mu_e4_g, cov_e4_g
        )

    cov_projected = _cov_requires_eig_projection(post_cov)

    out_snap: dict[str, Any] = {
        "now_s": float(belief.now_s),
        "visited_mask": list(visited),
        "visited_count": len(vis_idx),
        "visited_4p5": bool(visited[0]),
        "cov_projected": bool(cov_projected),
        "q2_err": q2_err.tolist(),
        "q2_sd": q2_sd.tolist(),
        "q2_z": q2_z.tolist(),
        "q2_rank": q2_rank.tolist(),
        "q2_hit90": [bool(x) for x in q2_hit90],
        "q2_rmse_w": float(np.sqrt(np.mean(q2_err * q2_err))),
        "q2_bias_w": float(np.mean(q2_err)),
        "q2_mean_sd_w": float(np.mean(q2_sd)),
        "q2_max_sd_w": float(np.max(q2_sd)),
        "net_err": (net_mean - net_true).tolist(),
        "net_sd": net_sd.tolist(),
        "net_z": net_z.tolist(),
        "net_rank": net_rank.tolist(),
        "net_hit90": [bool(x) for x in net_hit90],
        "asm_err": (asm_mean - asm_true).tolist(),
        "asm_sd": asm_sd.tolist(),
        "asm_z": asm_z.tolist(),
        "asm_rank": asm_rank.tolist(),
        "asm_hit90": [bool(x) for x in asm_hit90],
        "maha_q2_d2": d2_q2,
        "maha_q2_rank": rank_q2_maha,
        "maha_q2_df": df_q2,
        "maha_q2_hit90": bool(math.isfinite(rank_q2_maha) and rank_q2_maha <= 0.90),
        "maha_q2_vis_d2": d2_q2_vis,
        "maha_q2_vis_rank": rank_q2_vis_maha,
        "maha_q2_vis_df": df_q2_vis,
        "maha_q2_vis_hit90": bool(math.isfinite(rank_q2_vis_maha) and rank_q2_vis_maha <= 0.90),
        "maha_full_d2": d2_full,
        "maha_full_rank": rank_full_maha,
        "maha_full_df": df_full,
        "maha_full_hit90": bool(math.isfinite(rank_full_maha) and rank_full_maha <= 0.90),
        "maha_asm11_d2": d2_asm11,
        "maha_asm11_rank": rank_asm11_maha,
        "maha_asm11_df": df_asm11,
        "maha_asm11_hit90": bool(math.isfinite(rank_asm11_maha) and rank_asm11_maha <= 0.90),
        "maha_q_given_asm_d2": d2_q_given_asm_g,
        "maha_q_given_asm_rank": rank_q_given_asm_g,
        "maha_q_given_asm_df": df_q_given_asm_g,
        "maha_q_given_asm_hit90": bool(
            math.isfinite(rank_q_given_asm_g) and rank_q_given_asm_g <= 0.90
        ),
        "nis_chi2": float(belief.nis_chi2),
        "miscalibrated": bool(belief.miscalibration_flag),
    }
    if extra4_idx and common13_idx:
        out_snap.update(
            {
                "maha_common13_d2": d2_c13,
                "maha_common13_rank": rank_c13,
                "maha_common13_df": df_c13,
                "maha_common13_hit90": bool(math.isfinite(rank_c13) and rank_c13 <= 0.90),
                "maha_extra4_given_13_d2": d2_e4_g,
                "maha_extra4_given_13_rank": rank_e4_g,
                "maha_extra4_given_13_df": df_e4_g,
                "maha_extra4_given_13_hit90": bool(math.isfinite(rank_e4_g) and rank_e4_g <= 0.90),
            }
        )
    if mixture_components is not None:
        mix_diag = evaluate_mixture_sbc_diagnostics(
            draw=draw,
            components=mixture_components,
            t_grid_k=t_grid_k,
            hpd_seed=hpd_seed,
            hpd_snapshot=hpd_snapshot,
        )
        out_snap["mixture_diagnostics"] = mix_diag
        for k_mix, v_mix in mix_diag.items():
            if k_mix not in ("grid_profile", "ess_q", "n_quad_nodes"):
                out_snap[k_mix] = v_mix
    return out_snap


# ---------------------------------------------------------------------------
# Single-Trial Worker Execution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrialSpec:
    trial_idx: int
    seed: int
    policy: str
    checkpoint_s: float
    max_horizon_s: float
    dt_control_s: float
    target_sd_w: float
    with_ripple: bool
    mode: Literal["production", "matched"] = "production"
    t_grid_k: tuple[float, ...] = DEFAULT_T_GRID_K
    relinearize_snapshots: bool = False


def _run_single_trial(spec: TrialSpec) -> dict[str, Any]:
    confirmation_dispatcher.enforce_confirmation_lock(panel="open", planned_seeds=(spec.seed,))
    if spec.mode not in ("matched", "production"):
        raise ValueError(f"Unsupported open diagnostic trial mode {spec.mode!r}")
    t0 = time.perf_counter()
    t_grid_k = tuple(float(t) for t in spec.t_grid_k)
    if spec.mode == "matched":
        cfg, prior, noise = build_matched_sbc_configs(
            t_grid_k=t_grid_k,
            dt_control_s=spec.dt_control_s,
            max_horizon_s=spec.max_horizon_s,
            target_sd_w=spec.target_sd_w,
            with_ripple=spec.with_ripple,
        )
        draw, obs_seed_int = draw_prior_theta_matched(prior, spec.seed)
    else:
        cfg = PlantConfig(
            dt_control_s=spec.dt_control_s,
            max_horizon_s=spec.max_horizon_s,
            target_sd_w=spec.target_sd_w,
        )
        prior = build_prior_from_assembly(cfg.assembly_prior, t_grid_k=t_grid_k)
        noise = NoiseModelConfig(
            target_window_span_k=cfg.target_resolution_k,
            gm_ripple_k=0.025 if spec.with_ripple else 0.0,
        )
        ss = np.random.SeedSequence(spec.seed)
        prior_seed, obs_seed = ss.spawn(2)
        prior_rng = np.random.default_rng(prior_seed)
        obs_seed_int = int(obs_seed.generate_state(1, dtype=np.uint32)[0])
        draw = draw_prior_theta(prior, prior_rng)

    planner_cfg = PlannerConfig()
    scenario = BenchmarkScenario(
        scenario_id=f"sbc_{spec.policy}_{spec.trial_idx:04d}",
        seed=obs_seed_int,
        split="held_out",
        background_b0_w=draw.background_b0_w,
        screen_final_k=_SCREEN_REF_K,
        contact_g20_w_per_k=draw.contact_g20_w_per_k,
        heater_contact_w_per_k=draw.heater_contact_w_per_k,
        cp_scale=draw.cu_cp_scale,
        memory_strength_w=0.0,
        gm_ripple_amp_k=noise.gm_ripple_k,
        gm_ripple_hz=noise.gm_ripple_hz,
        white_noise_k=noise.white_k,
        ou_noise_k=noise.ou_k,
        ou_tau_s=noise.ou_tau_s,
        origin="test_only",
    )

    plant: PriorPredictivePlant = (
        MatchedPriorPredictivePlant(draw=draw, scenario=scenario, config=cfg, t_grid_k=prior.t_grid_k)
        if spec.mode == "matched"
        else PriorPredictivePlant(draw=draw, scenario=scenario, config=cfg, t_grid_k=prior.t_grid_k)
    )
    ledger = ObservationLedger()
    controller = _make_controller(spec.policy, noise=noise, planner_cfg=planner_cfg, prior=prior)
    controller.reset(cfg)
    est: SequentialBayesianEstimator = controller._estimator  # type: ignore[attr-defined]

    state = plant.state()
    max_ticks = math.ceil(cfg.max_horizon_s / cfg.dt_control_s) + 1
    checkpoint_snap: tuple[
        BeliefSnapshot, np.ndarray, np.ndarray, QuadratureMixtureComponents | None
    ] | None = None
    checkpoint_evidence = None
    checkpoint_tick = math.ceil(spec.checkpoint_s / cfg.dt_control_s)
    stop_status = "incomplete"
    stop_reason = "max_horizon"
    do_relin = bool(spec.relinearize_snapshots or spec.mode == "matched")

    for tick in range(max_ticks):
        raw_events = plant.observe()
        new_events = ledger.ingest(raw_events, state.now_s)
        action = controller.step(state, new_events, ledger)

        if tick == checkpoint_tick:
            digest, accepted, bad, conflicts = ledger.canonical_prefix_digest(state.now_s)
            checkpoint_evidence = {
                "tick_index": tick, "t_s": state.now_s, "dt_s": cfg.dt_control_s,
                "journal_prefix_sha256": digest, "accepted_count": accepted,
                "bad_count": bad, "conflict_count": conflicts,
            }
            if spec.mode == "matched" and est.windows:
                ckpt_b, ckpt_m, ckpt_c, ckpt_comp, _ = relinearize_matched_estimator(
                    est, now_s=state.now_s, t_screen_ref_k=_SCREEN_REF_K
                )
                checkpoint_snap = (ckpt_b, ckpt_m, ckpt_c, ckpt_comp)
            elif do_relin and est.windows:
                est_ckpt = copy.deepcopy(est)
                ckpt_belief = est_ckpt.relinearize(
                    now_s=state.now_s,
                    compute_mixture_summary=True,
                    t_screen_ref_k=_SCREEN_REF_K,
                    return_mixture_components=True,
                )
                checkpoint_snap = (
                    ckpt_belief,
                    est_ckpt.posterior_mean.copy(),
                    est_ckpt.posterior_cov.copy(),
                    est_ckpt.latest_mixture_components,
                )
            elif not do_relin:
                checkpoint_snap = (
                    copy.deepcopy(controller.belief()),
                    est.posterior_mean.copy(),
                    est.posterior_cov.copy(),
                    None,
                )
            if checkpoint_snap is not None:
                checkpoint_evidence["belief_time_s"] = checkpoint_snap[0].now_s

        if action.stopping_decision is not None and action.stopping_decision.status != "continue":
            stop_status = str(action.stopping_decision.status)
            stop_reason = str(action.stopping_decision.reason)
            break
        if state.done or state.now_s >= cfg.max_horizon_s - 1e-9:
            break
        next_state = plant.advance(action.power_w, cfg.dt_control_s, actuator_mode=action.actuator_mode)
        if next_state.now_s != state.now_s + cfg.dt_control_s:
            raise ValueError(f"SBC clock discontinuity after tick {tick}")
        state = next_state

    wall_s = time.perf_counter() - t0
    stop_mix_comp: QuadratureMixtureComponents | None = None
    n_taper_filtered = 0
    if spec.mode == "matched" and est.windows:
        final_belief, final_mean, final_cov, stop_mix_comp, n_taper_filtered = (
            relinearize_matched_estimator(
                est, now_s=state.now_s, t_screen_ref_k=_SCREEN_REF_K
            )
        )
    elif do_relin and est.windows:
        final_belief = est.relinearize(
            now_s=state.now_s,
            compute_mixture_summary=True,
            t_screen_ref_k=_SCREEN_REF_K,
            return_mixture_components=True,
        )
        stop_mix_comp = est.latest_mixture_components
        final_mean = est.posterior_mean.copy()
        final_cov = est.posterior_cov.copy()
    elif not do_relin:
        final_belief = controller.belief()
        final_mean = est.posterior_mean.copy()
        final_cov = est.posterior_cov.copy()

    # Strictly post-hoc SBC evaluation (zero truth exposure inside the loop!).
    # NEVER backfill an unreached fixed checkpoint with the early-stop final snapshot.
    eval_ckpt: dict[str, Any] | None = (
        _evaluate_snapshot_sbc(
            draw=draw,
            belief=checkpoint_snap[0],
            post_mean=checkpoint_snap[1],
            post_cov=checkpoint_snap[2],
            t_grid_k=prior.t_grid_k,
            mixture_components=checkpoint_snap[3],
            hpd_seed=spec.seed,
            hpd_snapshot="checkpoint",
        )
        if checkpoint_snap is not None and (not do_relin or checkpoint_snap[3] is not None)
        else None
    )
    eval_stop = (
        _evaluate_snapshot_sbc(
            draw=draw,
            belief=final_belief,
            post_mean=final_mean,
            post_cov=final_cov,
            t_grid_k=prior.t_grid_k,
            mixture_components=stop_mix_comp,
            hpd_seed=spec.seed,
            hpd_snapshot="stop",
        )
        if not do_relin or stop_mix_comp is not None
        else None
    )

    truth = plant.truth_for_evaluator()
    return {
        "trial_idx": spec.trial_idx,
        "seed": spec.seed,
        "policy": spec.policy,
        "mode": spec.mode,
        "role": "legacy_diagnostic",
        "qualification_status": "HOLD",
        "param_names": list(draw.param_names),
        "t_grid_k": list(prior.t_grid_k),
        "b0_truncated": draw.b0_truncated,
        "any_physical_clipped": draw.any_physical_clipped,
        "clipped_fields": list(draw.clipped_fields),
        "n_rejected_draws": int(draw.n_rejected_draws),
        "bg_fix_frac_saturated": bool(draw.bg_fix_frac_saturated),
        "stop_status": stop_status,
        "stop_reason": stop_reason,
        "total_time_s": float(state.now_s),
        "heater_energy_j": float(state.energy_delivered_j),
        "checkpoint_s": float(spec.checkpoint_s),
        "reached_checkpoint": checkpoint_evidence is not None,
        "checkpoint_evidence": checkpoint_evidence,
        "checkpoint_status": (
            "DIAGNOSTIC" if eval_ckpt is not None else
            "MISSING_MIXTURE" if checkpoint_evidence is not None else "UNREACHED"
        ),
        "reached_2400s": tick >= math.ceil(2400.0 / cfg.dt_control_s),
        "energy_ledger_max_uW": float(truth.energy_ledger_max_residual_w * 1e6),
        "n_windows": len(est.windows),
        "n_taper_filtered_windows": int(n_taper_filtered),
        "unique_conversions": ledger.unique_count,
        "wall_time_s": float(wall_s),
        "checkpoint": eval_ckpt,
        "stop": eval_stop,
        "final_at_stop": eval_stop,
        "terminal": None,
    }


# ---------------------------------------------------------------------------
# Aggregate SBC Uniformity & Clopper-Pearson Statistics
# ---------------------------------------------------------------------------


def _checked_rank(value: object, key: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"SBC rank {key!r} must be a real number")
    rank = float(value)
    if not math.isfinite(rank):
        raise ValueError(f"Non-finite SBC rank in {key!r}: {rank!r}")
    if not 0.0 <= rank <= 1.0:
        raise ValueError(f"SBC rank {key!r} must lie in [0, 1]: {rank!r}")
    return rank


def _checked_hit(value: object, key: str, rank: float, *, central_pit: bool = False) -> bool:
    if type(value) is not bool:
        raise TypeError(f"SBC hit {key!r} must be a bool")
    expected = 0.05 <= rank <= 0.95 if central_pit else rank <= 0.90
    if value != expected:
        raise ValueError(f"SBC hit {key!r} disagrees with rank {rank!r}")
    return value


def _descriptive_rank_hist(ranks: Sequence[float], n_bins: int = 10) -> dict[str, Any]:
    """Descriptive 10-bin rank histogram ONLY for correlated pooled cross-knot arrays.

    Never computes i.i.d. KS or chi-squared p-values across knots drawn from the same trial.
    """
    arr = np.asarray([_checked_rank(r, "histogram") for r in ranks], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        hist_list = [0] * n_bins
    else:
        clipped = np.clip(arr, 1e-12, 1.0 - 1e-12)
        hist, _ = np.histogram(clipped, bins=np.linspace(0.0, 1.0, n_bins + 1))
        hist_list = [int(x) for x in hist]
    return {
        "n": n,
        "hist_10": hist_list,
        "ks_stat": None,
        "ks_pvalue": None,
        "ks_p_value": None,
        "chi2_stat": None,
        "chi2_pvalue": None,
        "chi2_p_value": None,
        "independence_note": "descriptive_only_within_trial_knot_correlation",
    }


def _holm_bonferroni_min_p(pvalues: Sequence[float | None]) -> float | None:
    """Holm-Bonferroni adjusted minimum p-value across m correlated marginal tests.

    In step-down Holm-Bonferroni, the smallest adjusted p-value is `min(1.0, m * min_i p_i)`
    and controls family-wise error rate without assuming independence across knots.
    """
    valid = [float(p) for p in pvalues if p is not None and math.isfinite(p)]
    if not valid:
        return None
    return float(min(1.0, len(valid) * min(valid)))


def _rank_uniformity_stats(ranks: Sequence[float], n_bins: int = 10) -> dict[str, Any]:
    arr = np.asarray([_checked_rank(r, "histogram") for r in ranks], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "hist_10": [0] * n_bins,
            "ks_stat": None,
            "ks_pvalue": None,
            "chi2_stat": None,
            "chi2_pvalue": None,
        }
    clipped = np.clip(arr, 1e-12, 1.0 - 1e-12)
    hist, _ = np.histogram(clipped, bins=np.linspace(0.0, 1.0, n_bins + 1))
    ks = kstest(clipped, "uniform")
    expected = np.full(n_bins, n / float(n_bins), dtype=np.float64)
    c2 = chisquare(hist, f_exp=expected)
    return {
        "n": n,
        "hist_10": [int(x) for x in hist],
        "ks_stat": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "chi2_stat": float(c2.statistic),
        "chi2_pvalue": float(c2.pvalue),
    }


def _safe_mean(vals: Sequence[float]) -> float | None:
    return float(np.mean(vals)) if vals else None


def _safe_median(vals: Sequence[float]) -> float | None:
    return float(np.median(vals)) if vals else None


def _safe_rmse(vals: Sequence[float]) -> float | None:
    return float(np.sqrt(np.mean(np.square(vals)))) if vals else None


def _build_q2_marginal_summary(
    valid_trials: list[dict[str, Any]],
    stage_key: str,
    t_grid: tuple[float, ...],
    *,
    rank_key: str,
    hit_key: str,
) -> dict[str, Any]:
    """Build per-knot Q2 marginal SBC summary and descriptive pooled histograms from `(rank_key, hit_key)`."""
    n_trials = len(valid_trials)
    per_knot_q2: list[dict[str, Any]] = []
    all_q2_hits = 0
    all_q2_den = 0
    vis_q2_hits = 0
    vis_q2_den = 0
    all_q2_ranks: list[float] = []
    vis_q2_ranks: list[float] = []

    for i, tk in enumerate(t_grid):
        errs = [float(tr[stage_key]["q2_err"][i]) for tr in valid_trials]
        sds = [float(tr[stage_key]["q2_sd"][i]) for tr in valid_trials]
        ranks = [_checked_rank(tr[stage_key][rank_key][i], rank_key) for tr in valid_trials]
        hits = [
            _checked_hit(tr[stage_key][hit_key][i], hit_key, rank, central_pit=True)
            for tr, rank in zip(valid_trials, ranks, strict=True)
        ]
        vis = [bool(tr[stage_key]["visited_mask"][i]) for tr in valid_trials]

        k_all = sum(hits)
        ci_all = clopper_pearson_ci95(k_all, n_trials)
        all_q2_hits += k_all
        all_q2_den += n_trials
        all_q2_ranks.extend(ranks)

        vis_indices = [idx for idx, v in enumerate(vis) if v]
        n_vis = len(vis_indices)
        k_vis = sum(hits[idx] for idx in vis_indices)
        ci_vis = clopper_pearson_ci95(k_vis, n_vis)
        vis_q2_hits += k_vis
        vis_q2_den += n_vis
        vis_ranks_i = [ranks[idx] for idx in vis_indices]
        vis_q2_ranks.extend(vis_ranks_i)

        per_knot_q2.append(
            {
                "t_k": tk,
                "visit_count": n_vis,
                "visit_rate": float(n_vis / n_trials) if n_trials > 0 else None,
                "mean_bias_w": _safe_mean(errs),
                "rmse_w": _safe_rmse(errs),
                "mean_sd_w": _safe_mean(sds),
                "cov90_all": float(k_all / n_trials) if n_trials > 0 else None,
                "cov90_all_k": k_all,
                "cov90_all_n": n_trials,
                "cov90_all_ci95": [ci_all[0], ci_all[1]] if n_trials > 0 else [None, None],
                "cov90_visited": float(k_vis / n_vis) if n_vis > 0 else None,
                "cov90_visited_k": k_vis,
                "cov90_visited_n": n_vis,
                "cov90_visited_ci95": [ci_vis[0], ci_vis[1]] if n_vis > 0 else [None, None],
                "rank_all": _rank_uniformity_stats(ranks),
                "rank_visited": _rank_uniformity_stats(vis_ranks_i),
            }
        )

    pooled_all_desc = _descriptive_rank_hist(all_q2_ranks)
    pooled_vis_desc = _descriptive_rank_hist(vis_q2_ranks)
    min_ks_p_holm = _holm_bonferroni_min_p(
        [row["rank_all"]["ks_pvalue"] for row in per_knot_q2]
    )
    min_vis_ks_p_holm = _holm_bonferroni_min_p(
        [row["rank_visited"]["ks_pvalue"] for row in per_knot_q2]
    )
    return {
        "per_knot_q2": per_knot_q2,
        "all_hits": all_q2_hits,
        "all_denom": all_q2_den,
        "all_cov90": float(all_q2_hits / all_q2_den) if all_q2_den > 0 else None,
        "vis_hits": vis_q2_hits,
        "vis_denom": vis_q2_den,
        "vis_cov90": float(vis_q2_hits / vis_q2_den) if vis_q2_den > 0 else None,
        "pooled_all_desc": pooled_all_desc,
        "pooled_vis_desc": pooled_vis_desc,
        "min_knot_ks_p_holm": min_ks_p_holm,
        "min_knot_visited_ks_p_holm": min_vis_ks_p_holm,
    }


def _build_asm_marginal_summary(
    valid_trials: list[dict[str, Any]],
    stage_key: str,
    names: tuple[str, ...],
    prior_asm_sd: np.ndarray,
    *,
    rank_key: str,
    hit_key: str,
) -> tuple[list[dict[str, Any]], float | None]:
    """Build per-parameter assembly SBC table and Holm min KS p-value from `(rank_key, hit_key)`."""
    n_trials = len(valid_trials)
    asm_table: list[dict[str, Any]] = []
    for j, nm in enumerate(names):
        errs = [float(tr[stage_key]["asm_err"][j]) for tr in valid_trials]
        sds = [float(tr[stage_key]["asm_sd"][j]) for tr in valid_trials]
        ranks = [_checked_rank(tr[stage_key][rank_key][j], rank_key) for tr in valid_trials]
        hits = [
            _checked_hit(tr[stage_key][hit_key][j], hit_key, rank, central_pit=True)
            for tr, rank in zip(valid_trials, ranks, strict=True)
        ]
        k_j = sum(hits)
        ci_j = clopper_pearson_ci95(k_j, n_trials)
        mean_sd = _safe_mean(sds)
        asm_table.append(
            {
                "name": nm,
                "prior_sd": float(prior_asm_sd[j]),
                "mean_post_sd": mean_sd,
                "sd_compression_ratio": (
                    float(mean_sd / max(float(prior_asm_sd[j]), 1e-12))
                    if mean_sd is not None
                    else None
                ),
                "mean_bias": _safe_mean(errs),
                "rmse": _safe_rmse(errs),
                "cov90": float(k_j / n_trials) if n_trials > 0 else None,
                "cov90_k": k_j,
                "cov90_n": n_trials,
                "cov90_ci95": [ci_j[0], ci_j[1]] if n_trials > 0 else [None, None],
                "rank": _rank_uniformity_stats(ranks),
            }
        )
    min_asm_p = _holm_bonferroni_min_p([row["rank"]["ks_pvalue"] for row in asm_table])
    return (asm_table, min_asm_p)


def _aggregate_block_strict(
    valid_trials: list[dict[str, Any]],
    stage_key: str,
    *,
    block_name: str,
    rank_key: str,
    hit_key: str,
    df_val: int,
    hpd_mc_se_key: str | None = None,
    hpd_n_mc_key: str | None = None,
) -> dict[str, Any]:
    """Fail-closed block aggregator: rejects any reached trial missing `rank_key`/`hit_key` or non-finite."""
    n_trials = len(valid_trials)
    if n_trials == 0:
        empty_out: dict[str, Any] = {
            "df": int(df_val),
            "n_trials": 0,
            "cov90": None,
            "cov90_k": 0,
            "cov90_ci95": [None, None],
            "rank": _rank_uniformity_stats([]),
        }
        if hpd_mc_se_key is not None:
            empty_out.update(
                {
                    "hpd_n_mc": None,
                    "hpd_mc_se_at_90": None,
                    "hpd_mean_mc_se": None,
                    "hpd_max_mc_se": None,
                }
            )
        return empty_out

    ranks: list[float] = []
    hits = 0
    mc_ses: list[float] = []
    n_mcs: list[int] = []
    for idx_t, tr in enumerate(valid_trials):
        st = tr[stage_key]
        if rank_key not in st or hit_key not in st:
            raise ValueError(
                f"Missing required SBC block '{block_name}' ({rank_key}/{hit_key}) "
                f"in stage '{stage_key}' trial index {idx_t}"
            )
        rank = _checked_rank(st[rank_key], rank_key)
        hits += _checked_hit(st[hit_key], hit_key, rank)
        ranks.append(rank)
        if hpd_mc_se_key is not None:
            if hpd_mc_se_key in st and math.isfinite(float(st[hpd_mc_se_key])):
                mc_ses.append(float(st[hpd_mc_se_key]))
            if hpd_n_mc_key is not None and hpd_n_mc_key in st:
                n_mcs.append(int(st[hpd_n_mc_key]))

    ci = clopper_pearson_ci95(hits, n_trials)
    out: dict[str, Any] = {
        "df": int(df_val),
        "n_trials": n_trials,
        "cov90": float(hits / n_trials),
        "cov90_k": hits,
        "cov90_ci95": [ci[0], ci[1]],
        "rank": _rank_uniformity_stats(ranks),
    }
    if hpd_mc_se_key is not None:
        n_mc_val = int(n_mcs[0]) if n_mcs else 1500
        out.update(
            {
                "hpd_n_mc": n_mc_val,
                "hpd_mc_se_at_90": float(math.sqrt(0.9 * 0.1 / float(n_mc_val))),
                "hpd_mean_mc_se": _safe_mean(mc_ses),
                "hpd_max_mc_se": float(max(mc_ses)) if mc_ses else None,
            }
        )
    return out


def _verified_checkpoint(trial: dict[str, Any]) -> bool:
    """Check the recorded tick witness before scoring a diagnostic checkpoint."""
    evidence = trial.get("checkpoint_evidence")
    if trial.get("reached_checkpoint") is not True or not isinstance(evidence, dict):
        return False
    tick = evidence.get("tick_index")
    dt = evidence.get("dt_s")
    t_s = evidence.get("t_s")
    requested = trial.get("checkpoint_s")
    stopped = trial.get("total_time_s")
    if (
        type(tick) is not int or tick < 0
        or not all(confirmation_dispatcher._is_finite_snapshot_number(v) for v in (dt, t_s, requested, stopped))
        or dt <= 0 or requested < 0 or not 0 <= t_s <= stopped
    ):
        return False
    requested_ticks = requested / dt
    if not math.isfinite(requested_ticks) or tick != math.ceil(requested_ticks):
        return False
    roundoff = (tick + 2) * 2.0**-53
    ideal_time = tick * dt
    digest = evidence.get("journal_prefix_sha256")
    snap = trial.get("checkpoint")
    belief_time = evidence.get("belief_time_s")
    return (
        roundoff < 1 and math.isfinite(ideal_time)
        and abs(t_s - ideal_time) <= roundoff / (1 - roundoff) * max(1.0, ideal_time)
        and isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
        and type(evidence.get("accepted_count")) is int and evidence["accepted_count"] > 0
        and type(evidence.get("bad_count")) is int and evidence["bad_count"] >= 0
        and type(evidence.get("conflict_count")) is int and evidence["conflict_count"] == 0
        and (snap is None or (
            isinstance(snap, dict) and confirmation_dispatcher._is_finite_snapshot_number(belief_time)
            and confirmation_dispatcher._is_finite_snapshot_number(snap.get("now_s"))
            and 0 <= belief_time <= t_s and snap.get("now_s") == belief_time
        ))
    )


def _aggregate_stage(
    trials: list[dict[str, Any]],
    stage_key: str,
    prior: PriorSpec,
    *,
    require_mixture: bool = False,
    completed_only: bool = False,
) -> dict[str, Any]:
    n_total = len(trials)
    n_completed = sum(tr.get("stop_status") in _COMPLETED_STOP_STATUSES for tr in trials)
    reached_trials = [tr for tr in trials if _verified_checkpoint(tr)]
    if stage_key == "checkpoint":
        valid_trials = [tr for tr in reached_trials if tr.get(stage_key) is not None]
    else:
        valid_trials = [
            tr for tr in trials
            if tr.get(stage_key) is not None
            and (not completed_only or tr.get("stop_status") in _COMPLETED_STOP_STATUSES)
        ]
    n_trials = len(valid_trials)
    n_missing = n_total - n_trials

    t_grid = tuple(float(t) for t in prior.t_grid_k)
    n_knots = len(t_grid)
    names = tuple(prior.param_names)
    n_asm = len(names)
    prior_cov = _checked_covariance(prior.cov, prior.dim)
    prior_asm_sd = np.sqrt(np.maximum(np.diag(prior_cov[n_knots:, n_knots:]), 1e-16))
    common13_idx, extra4_idx = _split_common13_and_extra_indices(t_grid)
    has_extra4 = bool(extra4_idx and common13_idx)

    # Denominator accounting across ALL assigned trials (never silently score a subset as N!)
    total_rejected_draws = sum(int(tr.get("n_rejected_draws", 0)) for tr in trials)
    trials_with_rejected_draws = sum(
        1 for tr in trials if int(tr.get("n_rejected_draws", 0)) > 0
    )
    b0_trunc_count = sum(1 for tr in trials if bool(tr.get("b0_truncated", False)))
    clipped_count = sum(1 for tr in trials if bool(tr.get("any_physical_clipped", False)))
    bg_sat_count = sum(1 for tr in trials if bool(tr.get("bg_fix_frac_saturated", False)))
    cov_proj_count = sum(
        1 for tr in valid_trials if bool(tr[stage_key].get("cov_projected", False))
    )
    projected_count = sum(
        1
        for tr in trials
        if bool(tr.get("bg_fix_frac_saturated", False))
        or (
            tr.get(stage_key) is not None
            and (stage_key != "checkpoint" or _verified_checkpoint(tr))
            and bool(tr[stage_key].get("cov_projected", False))
        )
    )
    denominators = {
        "launched": n_total,
        "reached_checkpoint": len(reached_trials),
        "completed": n_completed,
        "aborted": n_total - n_completed,
        "assigned": n_total,
        "reached": n_trials,
        "missing": n_missing,
        "rejected_draws": total_rejected_draws,
        "trials_with_rejected_draws": trials_with_rejected_draws,
        "projected": projected_count,
        "bg_fix_frac_saturated": bg_sat_count,
        "cov_projected": cov_proj_count,
        "clipped": clipped_count,
        "b0_truncated": b0_trunc_count,
    }

    # Detect exact-mixture availability & fail closed on partial/missing mixture blocks
    mix_present_flags = [
        ("q2_rank_mix" in tr[stage_key] or "maha_full_mix_rank" in tr[stage_key])
        for tr in valid_trials
    ]
    n_mix_present = sum(1 for fl in mix_present_flags if fl)
    if n_trials > 0 and 0 < n_mix_present < n_trials:
        raise ValueError(
            f"Incomplete mixture SBC blocks in stage '{stage_key}': "
            f"{n_mix_present}/{n_trials} reached trials have mixture diagnostics"
        )
    if require_mixture and n_trials > 0 and n_mix_present != n_trials:
        raise ValueError(
            f"Mixture SBC blocks required in stage '{stage_key}' but missing "
            f"({n_mix_present}/{n_trials} reached trials)"
        )
    use_mixture = bool(n_trials > 0 and n_mix_present == n_trials)
    scoring_source = "exact_mixture" if require_mixture or use_mixture else "gaussian_moment_matched"

    if use_mixture:
        for idx_t, tr in enumerate(valid_trials):
            st = tr[stage_key]
            for arr_k, exp_len in (
                ("q2_rank_mix", n_knots),
                ("q2_hit90_mix", n_knots),
                ("asm_rank_mix", n_asm),
                ("asm_hit90_mix", n_asm),
            ):
                if arr_k not in st or len(st[arr_k]) != exp_len:
                    raise ValueError(
                        f"Missing or malformed mixture marginal array '{arr_k}' "
                        f"in stage '{stage_key}' trial index {idx_t}"
                    )

    # 1. Per-knot Q2(T_k) & assembly marginals:
    #    - Gaussian moment-matched ALWAYS computed explicitly as separate diagnostic
    #    - Primary fields use exact mixture PITs/hits whenever mixture data is present
    q2_gauss = _build_q2_marginal_summary(
        valid_trials, stage_key, t_grid, rank_key="q2_rank", hit_key="q2_hit90"
    )
    asm_gauss, min_asm_ks_p_holm_gauss = _build_asm_marginal_summary(
        valid_trials,
        stage_key,
        names,
        prior_asm_sd,
        rank_key="asm_rank",
        hit_key="asm_hit90",
    )

    if use_mixture:
        q2_primary = _build_q2_marginal_summary(
            valid_trials, stage_key, t_grid, rank_key="q2_rank_mix", hit_key="q2_hit90_mix"
        )
        asm_primary, min_asm_ks_p_holm = _build_asm_marginal_summary(
            valid_trials,
            stage_key,
            names,
            prior_asm_sd,
            rank_key="asm_rank_mix",
            hit_key="asm_hit90_mix",
        )
    else:
        q2_primary = q2_gauss
        asm_primary = asm_gauss
        min_asm_ks_p_holm = min_asm_ks_p_holm_gauss

    per_knot_q2 = q2_primary["per_knot_q2"]
    asm_table = asm_primary

    # 2. Net cooling power N(T_k) per-knot table
    per_knot_net: list[dict[str, Any]] = []
    all_net_hits = 0
    all_net_den = 0
    vis_net_hits = 0
    vis_net_den = 0
    all_net_ranks: list[float] = []
    vis_net_ranks: list[float] = []
    for i, tk in enumerate(t_grid):
        errs = [float(tr[stage_key]["net_err"][i]) for tr in valid_trials]
        sds = [float(tr[stage_key]["net_sd"][i]) for tr in valid_trials]
        ranks = [_checked_rank(tr[stage_key]["net_rank"][i], "net_rank") for tr in valid_trials]
        hits = [
            _checked_hit(tr[stage_key]["net_hit90"][i], "net_hit90", rank, central_pit=True)
            for tr, rank in zip(valid_trials, ranks, strict=True)
        ]
        vis = [bool(tr[stage_key]["visited_mask"][i]) for tr in valid_trials]
        k_net = sum(hits)
        ci_net = clopper_pearson_ci95(k_net, n_trials)
        all_net_hits += k_net
        all_net_den += n_trials
        all_net_ranks.extend(ranks)

        vis_indices = [idx for idx, v in enumerate(vis) if v]
        n_vis = len(vis_indices)
        k_net_vis = sum(hits[idx] for idx in vis_indices)
        vis_net_hits += k_net_vis
        vis_net_den += n_vis
        vis_net_ranks.extend(ranks[idx] for idx in vis_indices)

        per_knot_net.append(
            {
                "t_k": tk,
                "mean_bias_w": _safe_mean(errs),
                "rmse_w": _safe_rmse(errs),
                "mean_sd_w": _safe_mean(sds),
                "cov90": float(k_net / n_trials) if n_trials > 0 else None,
                "cov90_k": k_net,
                "cov90_n": n_trials,
                "cov90_ci95": [ci_net[0], ci_net[1]] if n_trials > 0 else [None, None],
                "rank": _rank_uniformity_stats(ranks),
            }
        )

    # 3. Multivariate & conditional blocks (strict fail-closed; honest knot-count key naming!)
    q2_block_key = f"q2_{n_knots}d"
    maha_q2_block = _aggregate_block_strict(
        valid_trials,
        stage_key,
        block_name=q2_block_key,
        rank_key="maha_q2_rank",
        hit_key="maha_q2_hit90",
        df_val=n_knots,
    )
    maha_vis_valid = [tr for tr in valid_trials if tr[stage_key]["maha_q2_vis_df"] > 0]
    maha_vis_ranks = [
        _checked_rank(tr[stage_key]["maha_q2_vis_rank"], "maha_q2_vis_rank") for tr in maha_vis_valid
    ]
    maha_vis_hits = sum(
        _checked_hit(tr[stage_key]["maha_q2_vis_hit90"], "maha_q2_vis_hit90", rank)
        for tr, rank in zip(maha_vis_valid, maha_vis_ranks, strict=True)
    )
    maha_vis_ci = clopper_pearson_ci95(maha_vis_hits, len(maha_vis_valid))

    maha_full_block = _aggregate_block_strict(
        valid_trials,
        stage_key,
        block_name="full_joint",
        rank_key="maha_full_rank",
        hit_key="maha_full_hit90",
        df_val=prior.dim,
    )
    maha_asm11_block = _aggregate_block_strict(
        valid_trials,
        stage_key,
        block_name="assembly11",
        rank_key="maha_asm11_rank",
        hit_key="maha_asm11_hit90",
        df_val=n_asm,
    )
    maha_q_given_asm_block = _aggregate_block_strict(
        valid_trials,
        stage_key,
        block_name="q_given_assembly",
        rank_key="maha_q_given_asm_rank",
        hit_key="maha_q_given_asm_hit90",
        df_val=n_knots,
    )
    multivariate_chi2: dict[str, Any] = {
        q2_block_key: maha_q2_block,
        "q2_all_knots": maha_q2_block,
        "q2_visited_subspace": {
            "n_trials": len(maha_vis_valid),
            "cov90": float(maha_vis_hits / len(maha_vis_valid)) if maha_vis_valid else None,
            "cov90_k": maha_vis_hits,
            "cov90_ci95": [maha_vis_ci[0], maha_vis_ci[1]] if maha_vis_valid else [None, None],
            "rank": _rank_uniformity_stats(maha_vis_ranks),
        },
        "full_joint": maha_full_block,
        "assembly11": maha_asm11_block,
        "q_given_assembly": maha_q_given_asm_block,
    }
    gaussian_blocks: dict[str, Any] = {
        "full": maha_full_block,
        "assembly11": maha_asm11_block,
        "q_given_assembly": maha_q_given_asm_block,
    }
    if has_extra4:
        for key, n_coords in (("common13", len(common13_idx)), ("extra4_given_13", len(extra4_idx))):
            block = _aggregate_block_strict(
                valid_trials, stage_key, block_name=key,
                rank_key=f"maha_{key}_rank", hit_key=f"maha_{key}_hit90", df_val=n_coords,
            )
            gaussian_blocks[key] = multivariate_chi2[key] = block

    # Exact 1D-quadrature mixture blocks (fail-closed on EVERY required block!)
    mix_blocks: dict[str, Any] = {}
    if use_mixture:
        mix_specs: list[tuple[str, str, str, int, str | None, str | None]] = [
            ("full_mix_rosenblatt", "maha_full_mix_rank", "maha_full_mix_hit90", prior.dim, None, None),
            ("asm11_mix_rosenblatt", "maha_asm11_mix_rank", "maha_asm11_mix_hit90", n_asm, None, None),
            (
                "q_given_assembly_mix_rosenblatt",
                "q_given_assembly_mix_rank",
                "q_given_assembly_mix_hit90",
                n_knots,
                None,
                None,
            ),
            (
                "b0_fbg_2d_mix_rosenblatt",
                "maha_b0_fbg_2d_mix_rank",
                "maha_b0_fbg_2d_mix_hit90",
                2,
                None,
                None,
            ),
            (
                "q2_mix_hpd",
                "q2_mix_hpd_rank",
                "q2_mix_hpd_hit90",
                n_knots,
                "q2_mix_hpd_mc_se",
                "q2_mix_hpd_n_mc",
            ),
        ]
        if has_extra4:
            for block_name, n_coords in (("common13", len(common13_idx)), ("extra4_given_13", len(extra4_idx))):
                prefix = f"{block_name}_mix_hpd"
                mix_specs.append((prefix, f"{prefix}_rank", f"{prefix}_hit90", n_coords,
                                  f"{prefix}_mc_se", f"{prefix}_n_mc"))
        for b_out, r_key, h_key, df_val, se_key, nmc_key in mix_specs:
            mix_blocks[b_out] = _aggregate_block_strict(
                valid_trials,
                stage_key,
                block_name=b_out,
                rank_key=r_key,
                hit_key=h_key,
                df_val=df_val,
                hpd_mc_se_key=se_key,
                hpd_n_mc_key=nmc_key,
            )
        multivariate_chi2.update(mix_blocks)
        primary_blocks: dict[str, Any] = {
            "full": mix_blocks["full_mix_rosenblatt"],
            "assembly11": mix_blocks["asm11_mix_rosenblatt"],
            "q_given_assembly": mix_blocks["q_given_assembly_mix_rosenblatt"],
            "q2_hpd": mix_blocks["q2_mix_hpd"],
        }
        if has_extra4:
            for block_name in ("common13", "extra4_given_13"):
                primary_blocks[block_name] = mix_blocks[f"{block_name}_mix_hpd"]
    else:
        primary_blocks = dict(gaussian_blocks)

    # 4. Per-trial scalar summary (counting 1 trial = 1 unit for trial-mean metrics)
    trial_rmses = [float(tr[stage_key]["q2_rmse_w"]) for tr in valid_trials]
    trial_biases = [float(tr[stage_key]["q2_bias_w"]) for tr in valid_trials]
    trial_mean_sds = [float(tr[stage_key]["q2_mean_sd_w"]) for tr in valid_trials]
    trial_max_sds = [float(tr[stage_key]["q2_max_sd_w"]) for tr in valid_trials]
    trial_nis = [float(tr[stage_key]["nis_chi2"]) for tr in valid_trials]
    miscal_count = sum(1 for tr in valid_trials if tr[stage_key]["miscalibrated"])
    visit_4p5_count = sum(1 for tr in valid_trials if tr[stage_key]["visited_4p5"])
    visited_counts = [float(tr[stage_key]["visited_count"]) for tr in valid_trials]

    q2_pooled_all_desc = q2_primary["pooled_all_desc"]
    q2_pooled_vis_desc = q2_primary["pooled_vis_desc"]
    n_pooled_all_desc = _descriptive_rank_hist(all_net_ranks)
    n_pooled_vis_desc = _descriptive_rank_hist(vis_net_ranks)

    min_knot_ks_p_holm = q2_primary["min_knot_ks_p_holm"]
    min_knot_vis_ks_p_holm = q2_primary["min_knot_visited_ks_p_holm"]
    min_marginal_ks_p_holm = _holm_bonferroni_min_p(
        [row["rank_all"]["ks_pvalue"] for row in per_knot_q2]
        + [row["rank"]["ks_pvalue"] for row in asm_table]
    )
    net_min_knot_ks_p_holm = _holm_bonferroni_min_p(
        [row["rank"]["ks_pvalue"] for row in per_knot_net]
    )

    scope = "checkpoint" if stage_key == "checkpoint" else "final_snapshot_diagnostic"
    if completed_only:
        scope = "completed_stop"
    return {
        "scoring_source": scoring_source,
        "scoring_scope": scope,
        "complete": bool(n_missing == 0 and n_total > 0),
        "incomplete_reason": "missing_trials_for_stage" if n_missing > 0 else None,
        "denominators": denominators,
        "n_knots": n_knots,
        "n_trials": n_trials,
        "n_reached": n_trials,
        "n_total": n_total,
        "n_missing": n_missing,
        "reached_rate": float(n_trials / n_total) if n_total > 0 else None,
        "visit_4p5_count": visit_4p5_count,
        "visit_4p5_rate": float(visit_4p5_count / n_trials) if n_trials > 0 else None,
        "mean_visited_knots": _safe_mean(visited_counts),
        "mean_q2_rmse_w": _safe_mean(trial_rmses),
        "median_q2_rmse_w": _safe_median(trial_rmses),
        "mean_q2_bias_w": _safe_mean(trial_biases),
        "mean_q2_sd_w": _safe_mean(trial_mean_sds),
        "mean_q2_max_sd_w": _safe_mean(trial_max_sds),
        "mean_nis_chi2": _safe_mean(trial_nis),
        "median_nis_chi2": _safe_median(trial_nis),
        "miscalibration_count": miscal_count,
        "miscalibration_rate": float(miscal_count / n_trials) if n_trials > 0 else None,
        "min_knot_ks_p_holm": min_knot_ks_p_holm,
        "min_knot_visited_ks_p_holm": min_knot_vis_ks_p_holm,
        "min_asm_ks_p_holm": min_asm_ks_p_holm,
        "min_marginal_ks_p_holm": min_marginal_ks_p_holm,
        "net_min_knot_ks_p_holm": net_min_knot_ks_p_holm,
        "q2_pooled_all_knots_cov90": q2_primary["all_cov90"],
        "q2_pooled_all_knots_denom": q2_primary["all_denom"],
        "q2_pooled_visited_knots_cov90": q2_primary["vis_cov90"],
        "q2_pooled_visited_knots_denom": q2_primary["vis_denom"],
        "n_pooled_all_knots_cov90": float(all_net_hits / all_net_den) if all_net_den > 0 else None,
        "n_pooled_all_knots_denom": all_net_den,
        "n_pooled_visited_knots_cov90": (
            float(vis_net_hits / vis_net_den) if vis_net_den > 0 else None
        ),
        "n_pooled_visited_knots_denom": vis_net_den,
        "q2_pooled_all_rank": q2_pooled_all_desc,
        "q2_pooled_visited_rank": q2_pooled_vis_desc,
        "n_pooled_all_rank": n_pooled_all_desc,
        "n_pooled_visited_rank": n_pooled_vis_desc,
        "pooled_descriptive": {
            "q2_pooled_all": {
                "cov90": q2_primary["all_cov90"],
                "denom": q2_primary["all_denom"],
                **q2_pooled_all_desc,
            },
            "q2_pooled_visited": {
                "cov90": q2_primary["vis_cov90"],
                "denom": q2_primary["vis_denom"],
                **q2_pooled_vis_desc,
            },
            "n_pooled_all": {
                "cov90": float(all_net_hits / all_net_den) if all_net_den > 0 else None,
                "denom": all_net_den,
                **n_pooled_all_desc,
            },
            "n_pooled_visited": {
                "cov90": float(vis_net_hits / vis_net_den) if vis_net_den > 0 else None,
                "denom": vis_net_den,
                **n_pooled_vis_desc,
            },
        },
        "gaussian_moment_matched_min_knot_ks_p_holm": q2_gauss["min_knot_ks_p_holm"],
        "gaussian_moment_matched_min_knot_visited_ks_p_holm": q2_gauss[
            "min_knot_visited_ks_p_holm"
        ],
        "gaussian_moment_matched_min_asm_ks_p_holm": min_asm_ks_p_holm_gauss,
        "gaussian_moment_matched_q2_pooled_all_knots_cov90": q2_gauss["all_cov90"],
        "gaussian_moment_matched_q2_pooled_visited_knots_cov90": q2_gauss["vis_cov90"],
        "gaussian_moment_matched_per_knot_q2": q2_gauss["per_knot_q2"],
        "gaussian_moment_matched_assembly_params": asm_gauss,
        "blocks": primary_blocks,
        "gaussian_moment_matched_blocks": gaussian_blocks,
        "multivariate_chi2": multivariate_chi2,
        "per_knot_q2": per_knot_q2,
        "per_knot_net_n": per_knot_net,
        "assembly_params": asm_table,
    }


# ---------------------------------------------------------------------------
# Report & Artifact Writers
# ---------------------------------------------------------------------------


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _fmt_pct(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{100.0 * val:.1f}%"


def _fmt_ci(ci: list[float | None]) -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return "—"
    if not (math.isfinite(ci[0]) and math.isfinite(ci[1])):
        return "—"
    return f"[{100.0 * ci[0]:.1f}%, {100.0 * ci[1]:.1f}%]"


def _fmt_p(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:.3f}"


def _fmt_num(val: float | None, fmt: str = ".4f") -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return format(val, fmt)


def _render_markdown(summary: dict[str, Any]) -> str:
    n_reached_ckpt = int(summary.get("n_reached_checkpoint", summary["stages"]["checkpoint"]["n_trials"]))
    n_total_all = int(summary.get("n_total", summary["n_trials"]))
    den = summary["denominators"]
    lines: list[str] = [
        f"# Coupled 5-Node SBC Report (`policy={summary['policy']}`)",
        "",
        "- **Scope:** `legacy_diagnostic`. Panel D qualification remains `HOLD`.",
        f"- **Timestamp (UTC):** {summary['timestamp_utc']}",
        f"- **Git SHA:** `{summary['git_sha']}`",
        f"- **Policy:** `{summary['policy']}` | **Trials (independent replicates):** `{summary['n_trials']}` | **Workers:** `{summary['workers']}`",
        f"- **Seed base:** `{summary['seed_base']}` | **Checkpoint:** `{summary['checkpoint_s']:.0f} s` (`reached {n_reached_ckpt}/{n_total_all}`, unreached omitted — never backfilled) | **GM ripple:** `{summary['with_ripple']}`",
        f"- **Outcomes:** launched `{den['launched']}`, reached checkpoint `{den['reached_checkpoint']}`, completed `{den['completed']}`, aborted `{den['aborted']}`.",
        f"- **Wall time:** `{summary['wall_time_s']:.2f} s` (`{summary['wall_time_s'] / max(summary['n_trials'], 1):.2f} s/trial` effective)",
        f"- **Signed `background_b0_w` truncation rate:** `{_fmt_pct(summary['b0_truncation_rate'])}` (`{summary['b0_truncated_count']}/{summary['n_trials']}`)",
        f"- **Tail physical-positivity clip rate (all other params):** `{_fmt_pct(summary['physical_clip_rate'])}` (`{summary['physical_clipped_count']}/{summary['n_trials']}`)",
        f"- **Max plant energy ledger residual:** `{summary['max_energy_ledger_uW']:.4f} uW` (gate `<= 1.0 uW`)",
        f"- **Mean total sim time:** `{summary['mean_total_time_s']:.1f} s` | **Mean heater energy:** `{summary['mean_heater_energy_j']:.1f} J`",
        "",
    ]

    for stage_label, stage_key in (
        ("Completed Stopping Time", "completed_stop"),
        (f"Fixed Checkpoint ({summary['checkpoint_s']:.0f} s)", "checkpoint"),
    ):
        st = summary["stages"][stage_key]
        n_st = int(st["n_trials"])
        n_st_tot = int(st.get("n_total", summary["n_trials"]))
        n_st_miss = int(st.get("n_missing", max(0, n_st_tot - n_st)))
        lines.extend(
            [
                f"## {stage_label}",
                "",
                f"- **Denominator:** `{n_st}/{n_st_tot}` trials (`{n_st_miss}` omitted)",
            ]
        )
        if n_st == 0:
            lines.extend(
                [
                    f"- **Status:** No trials qualified for this stage. Statistics are `None` (`0/{n_st_tot}`).",
                    "",
                ]
            )
            continue
        n_st_knots = int(st.get("n_knots", len(summary.get("t_grid_k", DEFAULT_T_GRID_K))))
        q2_bkey = f"q2_{n_st_knots}d"
        lines.extend(
            [
                f"- **Scoring source:** `{st.get('scoring_source', 'gaussian_moment_matched')}` | **4.5 K visit rate:** `{st['visit_4p5_count']}/{n_st}` (`{_fmt_pct(st['visit_4p5_rate'])}`), mean visited knots: `{_fmt_num(st['mean_visited_knots'], '.2f')}/{n_st_knots}`",
                f"- **Q2 accuracy:** mean RMSE `{_fmt_num(st['mean_q2_rmse_w'])} W` (median `{_fmt_num(st['median_q2_rmse_w'])} W`), mean bias `{_fmt_num(st['mean_q2_bias_w'], '+.4f')} W`, mean SD `{_fmt_num(st['mean_q2_sd_w'])} W`, mean maxSD `{_fmt_num(st['mean_q2_max_sd_w'])} W`",
                f"- **Trial-level Holm-Bonferroni min per-knot KS p:** `min_knot_ks_p_holm = {_fmt_p(st['min_knot_ks_p_holm'])}` (Q2 all-knot), `{_fmt_p(st['min_knot_visited_ks_p_holm'])}` (Q2 visited), `{_fmt_p(st['net_min_knot_ks_p_holm'])}` (Net N all-knot)",
                f"- **NIS chi^2:** mean `{_fmt_num(st['mean_nis_chi2'], '.3f')}`, median `{_fmt_num(st['median_nis_chi2'], '.3f')}`, miscalibration rate `{st['miscalibration_count']}/{n_st}` (`{_fmt_pct(st['miscalibration_rate'])}`)",
                "",
                "### Pooled Cross-Knot Summary (Descriptive Only — Within-Trial Knot Correlation)",
                "",
                "| Pooled Array | 90% Cov (Descriptive) | Denom | KS p | $\\chi^2_{10}$ p | 10-Bin Rank Hist |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for p_label, p_key in (
            ("`q2_pooled_all`", "q2_pooled_all"),
            ("`q2_pooled_visited`", "q2_pooled_visited"),
            ("`n_pooled_all`", "n_pooled_all"),
            ("`n_pooled_visited`", "n_pooled_visited"),
        ):
            pd = st["pooled_descriptive"][p_key]
            lines.append(
                f"| {p_label} | {_fmt_pct(pd['cov90'])} | {pd['denom']} | "
                f"— (corr.) | — (corr.) | `{pd['hist_10']}` |"
            )

        lines.extend(
            [
                "",
                "### Multivariate Mahalanobis $\\chi^2$ SBC (1 Trial = 1 Independent Replicate)",
                "",
                "| Ellipsoid | df | 90% Containment | Clopper-Pearson 95% CI | KS p | $\\chi^2_{10}$ p | 10-Bin Rank Hist |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        maha_rows: list[tuple[str, str]] = [
            (f"Q2 ({n_st_knots}-D all knots, Gaussian)", q2_bkey),
            ("Q2 (visited subspace, Gaussian)", "q2_visited_subspace"),
            ("Full joint (Q2 + assembly, Gaussian)", "full_joint"),
            ("Assembly 11 (Gaussian)", "assembly11"),
            ("Q2 | Assembly (Gaussian)", "q_given_assembly"),
        ]
        for label, key in (("Common 13 knots (Gaussian)", "common13"),
                           ("Extra 4 | Common 13 (Gaussian)", "extra4_given_13")):
            if key in st["multivariate_chi2"]:
                maha_rows.append((label, key))
        for mix_lbl, mix_k in (
            ("Full joint (Exact Mixture Rosenblatt)", "full_mix_rosenblatt"),
            ("Common 13 (Exact Mixture HPD)", "common13_mix_hpd"),
            ("Extra 4 | Common 13 (Exact Mixture HPD)", "extra4_given_13_mix_hpd"),
            ("Assembly 11 (Exact Mixture Rosenblatt)", "asm11_mix_rosenblatt"),
            ("Q2 | Assembly (Exact Mixture Rosenblatt)", "q_given_assembly_mix_rosenblatt"),
            ("Q2 all knots (Exact Mixture HPD)", "q2_mix_hpd"),
        ):
            if mix_k in st["multivariate_chi2"]:
                maha_rows.append((mix_lbl, mix_k))
        for label, key in maha_rows:
            m = st["multivariate_chi2"][key]
            df_str = str(m.get("df", "var"))
            lines.append(
                f"| {label} | {df_str} | {_fmt_pct(m['cov90'])} ({m['cov90_k']}/{m['n_trials']}) | "
                f"{_fmt_ci(m['cov90_ci95'])} | {_fmt_p(m['rank']['ks_pvalue'])} | "
                f"{_fmt_p(m['rank']['chi2_pvalue'])} | `{m['rank']['hist_10']}` |"
            )

        lines.extend(
            [
                "",
                "### Per-Knot $Q_2(T_k)$ Marginal SBC (Each Knot = $N$ Independent Trials)",
                "",
                "| $T_k$ [K] | Visited | Bias [W] | RMSE [W] | Mean SD [W] | 90% Cov (All) [95% CI] | 90% Cov (Visited) [95% CI] | KS p (All) | $\\chi^2$ p (All) |",
                "|---:|---:|---:|---:|---:|---|---|---:|---:|",
            ]
        )
        for row in st["per_knot_q2"]:
            lines.append(
                f"| {row['t_k']:g} | {row['visit_count']}/{row['cov90_all_n']} ({_fmt_pct(row['visit_rate'])}) | "
                f"{row['mean_bias_w']:+.4f} | {row['rmse_w']:.4f} | {row['mean_sd_w']:.4f} | "
                f"{_fmt_pct(row['cov90_all'])} {_fmt_ci(row['cov90_all_ci95'])} | "
                f"{_fmt_pct(row['cov90_visited'])} {_fmt_ci(row['cov90_visited_ci95'])} | "
                f"{_fmt_p(row['rank_all']['ks_pvalue'])} | {_fmt_p(row['rank_all']['chi2_pvalue'])} |"
            )

        lines.extend(
            [
                "",
                f"### Net Cooling Power $N(T_k) = Q_2(T_k) - B_0 - Q_{{\\text{{rad}}}}(T_{{\\text{{scr}}}}={_SCREEN_REF_K:g}\\,\\text{{K}})$ SBC",
                "",
                "| $T_k$ [K] | Bias [W] | RMSE [W] | Mean SD [W] | 90% Cov [95% CI] | KS p | $\\chi^2$ p |",
                "|---:|---:|---:|---:|---|---:|---:|",
            ]
        )
        for row in st["per_knot_net_n"]:
            lines.append(
                f"| {row['t_k']:g} | {row['mean_bias_w']:+.4f} | {row['rmse_w']:.4f} | "
                f"{row['mean_sd_w']:.4f} | {_fmt_pct(row['cov90'])} {_fmt_ci(row['cov90_ci95'])} | "
                f"{_fmt_p(row['rank']['ks_pvalue'])} | {_fmt_p(row['rank']['chi2_pvalue'])} |"
            )

        lines.extend(
            [
                "",
                "### Assembly & Background Parameters SBC",
                "",
                "| Parameter | Prior SD | Post SD | Ratio | Bias | RMSE | 90% Cov [95% CI] | KS p | $\\chi^2$ p | 10-Bin Rank Hist |",
                "|---|---:|---:|---:|---:|---:|---|---:|---:|---|",
            ]
        )
        for row in st["assembly_params"]:
            lines.append(
                f"| `{row['name']}` | {row['prior_sd']:.4f} | {row['mean_post_sd']:.4f} | "
                f"{row['sd_compression_ratio']:.3f} | {row['mean_bias']:+.4f} | {row['rmse']:.4f} | "
                f"{_fmt_pct(row['cov90'])} {_fmt_ci(row['cov90_ci95'])} | "
                f"{_fmt_p(row['rank']['ks_pvalue'])} | {_fmt_p(row['rank']['chi2_pvalue'])} | "
                f"`{row['rank']['hist_10']}` |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def _write_trials_csv(path: Path, trials: list[dict[str, Any]]) -> None:
    if not trials:
        return
    names = trials[0]["param_names"]
    headers = [
        "trial_idx",
        "seed",
        "policy",
        "stop_status",
        "total_time_s",
        "heater_energy_j",
        "reached_checkpoint",
        "b0_truncated",
        "any_physical_clipped",
        "energy_ledger_max_uW",
        "n_windows",
        "unique_conversions",
        "wall_time_s",
        "stop_visited_count",
        "stop_visited_4p5",
        "stop_q2_rmse_w",
        "stop_q2_bias_w",
        "stop_q2_mean_sd_w",
        "stop_q2_max_sd_w",
        "stop_nis_chi2",
        "stop_miscalibrated",
        "stop_maha_q2_rank",
        "stop_maha_q2_hit90",
        "stop_maha_full_rank",
        "stop_maha_full_hit90",
        "ckpt_visited_count",
        "ckpt_visited_4p5",
        "ckpt_q2_rmse_w",
        "ckpt_q2_bias_w",
        "ckpt_q2_mean_sd_w",
        "ckpt_maha_q2_rank",
        "ckpt_maha_full_rank",
        *[f"stop_rank_{nm}" for nm in names],
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        for tr in trials:
            st = tr["stop"]
            reached = _verified_checkpoint(tr)
            ck = tr["checkpoint"] if reached else None
            row: dict[str, Any] = {
                "trial_idx": tr["trial_idx"],
                "seed": tr["seed"],
                "policy": tr["policy"],
                "stop_status": tr["stop_status"],
                "total_time_s": round(tr["total_time_s"], 3),
                "heater_energy_j": round(tr["heater_energy_j"], 3),
                "reached_checkpoint": reached,
                "b0_truncated": tr["b0_truncated"],
                "any_physical_clipped": tr["any_physical_clipped"],
                "energy_ledger_max_uW": round(tr["energy_ledger_max_uW"], 6),
                "n_windows": tr["n_windows"],
                "unique_conversions": tr["unique_conversions"],
                "wall_time_s": round(tr["wall_time_s"], 3),
                "ckpt_visited_count": ck["visited_count"] if ck is not None else "",
                "ckpt_visited_4p5": ck["visited_4p5"] if ck is not None else "",
                "ckpt_q2_rmse_w": round(ck["q2_rmse_w"], 5) if ck is not None else "",
                "ckpt_q2_bias_w": round(ck["q2_bias_w"], 5) if ck is not None else "",
                "ckpt_q2_mean_sd_w": round(ck["q2_mean_sd_w"], 5) if ck is not None else "",
                "ckpt_maha_q2_rank": round(ck["maha_q2_rank"], 6) if ck is not None else "",
                "ckpt_maha_full_rank": round(ck["maha_full_rank"], 6) if ck is not None else "",
            }
            if st is not None:
                row.update(
                    stop_visited_count=st["visited_count"], stop_visited_4p5=st["visited_4p5"],
                    stop_q2_rmse_w=round(st["q2_rmse_w"], 5),
                    stop_q2_bias_w=round(st["q2_bias_w"], 5),
                    stop_q2_mean_sd_w=round(st["q2_mean_sd_w"], 5),
                    stop_q2_max_sd_w=round(st["q2_max_sd_w"], 5),
                    stop_nis_chi2=round(st["nis_chi2"], 4), stop_miscalibrated=st["miscalibrated"],
                    stop_maha_q2_rank=round(st["maha_q2_rank"], 6),
                    stop_maha_q2_hit90=st["maha_q2_hit90"],
                    stop_maha_full_rank=round(st["maha_full_rank"], 6),
                    stop_maha_full_hit90=st["maha_full_hit90"],
                )
                row.update({f"stop_rank_{nm}": round(float(st["asm_rank"][j]), 6) for j, nm in enumerate(names)})
            writer.writerow(row)


def panel_d_hold(
    *, seeds: Sequence[int], policy: str, mode: str, t_grid_k: Sequence[float], gain_status: str,
) -> dict[str, Any]:
    """Record assignments after the caller's lock check, before any work launches."""
    grid = tuple(t_grid_k)
    if grid not in (DEFAULT_T_GRID_K, B2A_NAT17_MID_T_GRID_K):
        raise ValueError("Panel D requires the registered 13- or 17-knot grid")
    if gain_status not in ("known", "unknown"):
        raise ValueError("Panel D gain_status must be 'known' or 'unknown'")
    matched_mode = "matched/free" if policy == "free" else "matched/heated"
    if mode == "matched":
        mode = matched_mode
    if policy not in VALID_POLICIES or mode not in ("production", matched_mode):
        raise ValueError("Panel D mode and policy are incompatible")
    n_assembly = 11 if gain_status == "unknown" else 10
    reason = "QUALIFIED_POSTERIOR_UNAVAILABLE"
    return {
        "status": "HOLD", "reason": reason, "policy": policy, "mode": mode,
        "gain_status": gain_status, "t_grid_k": list(grid),
        "n_knots": len(grid), "free_dimension": len(grid) + n_assembly,
        "requested_role": "scientific_release", "posterior_version": None,
        "slices": {
            kind: {
                "status": "HOLD", "reason": reason,
                "denominators": {
                    "assigned": len(seeds), "launched": 0, "reached": 0,
                    "completed": 0, "calculated": 0, "numerically_valid": 0,
                    "released": 0, "covered": 0,
                },
                "conditional_coverage": None, "released_and_covered_rate": 0.0,
            }
            for kind in ("2400s", "terminal")
        },
        "assigned_seeds": list(seeds),
    }


def run_sbc_campaign(
    *,
    n_trials: int,
    workers: int,
    policy: str,
    output_dir: str | Path,
    seed_base: int = _OPEN_SEED_BASE,
    checkpoint_s: float = 2400.0,
    max_horizon_s: float = 28_800.0,
    dt_control_s: float = 0.2,
    target_sd_w: float = 0.15,
    with_ripple: bool = True,
    mode: Literal["production", "matched", "matched/free", "matched/heated"] = "production",
    t_grid_k: Sequence[float] = DEFAULT_T_GRID_K,
    relinearize_snapshots: bool = False,
    cli_command: str = "",
    qualify_panel_d: bool = False,
    gain_status: Literal["known", "unknown"] = "unknown",
) -> dict[str, Any]:
    """Write open diagnostics or a fail-closed Panel D assignment report."""
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unsupported policy {policy!r}; expected one of {VALID_POLICIES}")
    if mode not in ("production", "matched", "matched/free", "matched/heated"):
        raise ValueError(f"Unsupported mode {mode!r}")
    if type(qualify_panel_d) is not bool:
        raise ValueError("qualify_panel_d must be boolean")
    if type(n_trials) is not int or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    if type(seed_base) is not int:
        raise confirmation_dispatcher.ConfirmationLockError("SBC seed_base must be an integer")
    seeds = confirmation_dispatcher.enforce_confirmation_lock(
        panel="open", planned_seeds=range(seed_base, seed_base + n_trials)
    )
    grid_tuple = tuple(float(t) for t in t_grid_k)
    if qualify_panel_d or mode in ("matched/free", "matched/heated"):
        if checkpoint_s != 2400.0 or dt_control_s != 0.2:
            raise ValueError("Panel D requires the 2400 s checkpoint on the 0.2 s clock")
        summary = panel_d_hold(
            seeds=seeds, policy=policy, mode=mode, t_grid_k=grid_tuple, gain_status=gain_status,
        )
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "sbc_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    if gain_status != "unknown":
        raise ValueError("Legacy SBC diagnostics use the unknown-gain prior")
    workers_eff = max(1, min(int(workers), int(n_trials)))

    t_start = time.perf_counter()
    if mode == "matched":
        cfg, prior, _ = build_matched_sbc_configs(
            t_grid_k=grid_tuple,
            dt_control_s=dt_control_s,
            max_horizon_s=max_horizon_s,
            target_sd_w=target_sd_w,
            with_ripple=with_ripple,
        )
    else:
        cfg = PlantConfig(
            dt_control_s=dt_control_s,
            max_horizon_s=max_horizon_s,
            target_sd_w=target_sd_w,
        )
        prior = build_prior_from_assembly(cfg.assembly_prior, t_grid_k=grid_tuple)

    specs = [
        TrialSpec(
            trial_idx=r,
            seed=seed,
            policy=policy,
            checkpoint_s=float(checkpoint_s),
            max_horizon_s=float(max_horizon_s),
            dt_control_s=float(dt_control_s),
            target_sd_w=float(target_sd_w),
            with_ripple=bool(with_ripple),
            mode=mode,
            t_grid_k=grid_tuple,
            relinearize_snapshots=bool(relinearize_snapshots or mode == "matched"),
        )
        for r, seed in enumerate(seeds)
    ]

    if workers_eff == 1:
        trials = [_run_single_trial(sp) for sp in specs]
    else:
        with ProcessPoolExecutor(max_workers=workers_eff, initializer=_init_worker) as pool:
            trials = list(pool.map(_run_single_trial, specs))

    trials.sort(key=lambda tr: int(tr["trial_idx"]))
    wall_s = time.perf_counter() - t_start

    b0_trunc = sum(1 for tr in trials if tr["b0_truncated"])
    phys_clip = sum(1 for tr in trials if tr["any_physical_clipped"])
    total_rejected = sum(int(tr.get("n_rejected_draws", 0)) for tr in trials)
    n_reached_ckpt = sum(_verified_checkpoint(tr) for tr in trials)
    n_reached_2400s = n_reached_ckpt if checkpoint_s == 2400.0 else sum(
        tr.get("reached_2400s") is True for tr in trials
    )
    require_mixture = mode == "matched" or relinearize_snapshots
    ckpt_stage = _aggregate_stage(trials, "checkpoint", prior, require_mixture=require_mixture)
    completed_stage = _aggregate_stage(
        trials, "stop", prior, require_mixture=require_mixture, completed_only=True
    )
    # Preserve the production diagnostic for existing report readers. Primary
    # reporting and all exact-mixture campaigns score completed stops only.
    stop_stage = completed_stage if require_mixture else _aggregate_stage(trials, "stop", prior)
    summary: dict[str, Any] = {
        "schema_version": "oed2_sbc_coupled_v1",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "cli_command": cli_command,
        "policy": policy,
        "mode": mode,
        "role": "legacy_diagnostic",
        "qualification_status": "HOLD",
        "panel_d_mode": ("matched/free" if policy == "free" else "matched/heated") if mode == "matched" else mode,
        "gain_status": gain_status,
        "free_dimension": prior.dim,
        "require_mixture": require_mixture,
        "t_grid_k": list(grid_tuple),
        "n_trials": n_trials,
        "n_total": n_trials,
        "n_reached_checkpoint": n_reached_ckpt,
        "n_missing_checkpoint": n_trials - n_reached_ckpt,
        "reached_checkpoint_rate": float(n_reached_ckpt / n_trials),
        "n_reached_2400s": n_reached_2400s,
        "workers": workers_eff,
        "seed_base": int(seed_base),
        "checkpoint_s": float(checkpoint_s),
        "with_ripple": bool(with_ripple),
        "config": asdict(cfg),
        "wall_time_s": float(wall_s),
        "b0_truncated_count": b0_trunc,
        "b0_truncation_rate": float(b0_trunc / n_trials),
        "physical_clipped_count": phys_clip,
        "physical_clip_rate": float(phys_clip / n_trials),
        "total_rejected_draws": total_rejected,
        "denominators": completed_stage["denominators"],
        "checkpoint_denominators": ckpt_stage["denominators"],
        "max_energy_ledger_uW": float(max(tr["energy_ledger_max_uW"] for tr in trials)),
        "mean_total_time_s": float(np.mean([tr["total_time_s"] for tr in trials])),
        "mean_heater_energy_j": float(np.mean([tr["heater_energy_j"] for tr in trials])),
        "stages": {
            "checkpoint": ckpt_stage,
            "completed_stop": completed_stage,
            "stop": stop_stage,
            "final_at_stop": stop_stage,
        },
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sbc_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_trials_csv(out / "sbc_trials.csv", trials)
    (out / "sbc_report.md").write_text(_render_markdown(summary), encoding="utf-8")
    return summary


def _compact_policy_summary(summary: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    if summary.get("status") == "HOLD":
        return {**summary, "output_dir": str(out_dir)}
    st = summary["stages"]["completed_stop"]
    q2_block = st["multivariate_chi2"]["q2_all_knots"]
    full_block = st["blocks"]["full"]
    return {
        "policy": summary["policy"],
        "role": summary["role"],
        "qualification_status": summary["qualification_status"],
        "n_trials": summary["n_trials"],
        "denominators": summary["denominators"],
        "wall_time_s": round(summary["wall_time_s"], 2),
        "b0_truncation_rate": summary["b0_truncation_rate"],
        "physical_clip_rate": summary["physical_clip_rate"],
        "max_energy_ledger_uW": round(summary["max_energy_ledger_uW"], 4),
        "stop_visit_4p5_rate": st["visit_4p5_rate"],
        "stop_mean_q2_rmse_w": round(st["mean_q2_rmse_w"], 4) if st["mean_q2_rmse_w"] is not None else None,
        "stop_mean_q2_bias_w": round(st["mean_q2_bias_w"], 4) if st["mean_q2_bias_w"] is not None else None,
        "stop_mean_nis_chi2": round(st["mean_nis_chi2"], 3) if st["mean_nis_chi2"] is not None else None,
        "stop_min_knot_ks_p_holm": st["min_knot_ks_p_holm"],
        "stop_maha_q2_cov90": q2_block["cov90"],
        "stop_maha_full_cov90": full_block["cov90"],
        "output_dir": str(out_dir),
    }


def _render_comparison_markdown(summaries: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        "# Coupled 5-Node SBC Multi-Policy Comparison",
        "",
        "| Policy | Completed / launched | Wall [s] | B0 Trunc | Max Ledger [uW] | 4.5 K Visit | Q2 RMSE [W] | Q2 Bias [W] | Pooled Cov90 (All / Vis, desc.) | Min Knot KS p (Holm) | Maha Q2 90% [CI] | Maha Full 90% [CI] | NIS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---:|",
    ]
    for s in summaries:
        if s.get("status") == "HOLD":
            lines.append(f"| `{s['policy']}` | HOLD | | | | | | | | | | | |")
            continue
        st = s["stages"]["completed_stop"]
        mq2 = st["multivariate_chi2"]["q2_all_knots"]
        mfull = st["blocks"]["full"]
        lines.append(
            f"| `{s['policy']}` | {st['n_trials']} / {s['n_trials']} | {s['wall_time_s']:.1f} | "
            f"{_fmt_pct(s['b0_truncation_rate'])} | {s['max_energy_ledger_uW']:.4f} | "
            f"{_fmt_pct(st['visit_4p5_rate'])} | {_fmt_num(st['mean_q2_rmse_w'])} | "
            f"{_fmt_num(st['mean_q2_bias_w'], '+.4f')} | {_fmt_pct(st['q2_pooled_all_knots_cov90'])} / "
            f"{_fmt_pct(st['q2_pooled_visited_knots_cov90'])} | "
            f"{_fmt_p(st['min_knot_ks_p_holm'])} | "
            f"{_fmt_pct(mq2['cov90'])} {_fmt_ci(mq2['cov90_ci95'])} | "
            f"{_fmt_pct(mfull['cov90'])} {_fmt_ci(mfull['cov90_ci95'])} | "
            f"{_fmt_num(st['mean_nis_chi2'], '.3f')} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run parallel coupled 5-node Simulation-Based Calibration (SBC) for OED2."
    )
    parser.add_argument("--n-trials", type=int, default=32, help="Number of independent SBC trials")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    parser.add_argument(
        "--policy",
        choices=VALID_POLICIES,
        default="continuous_vb",
        help="Single control policy to calibrate (ignored when --policies is provided)",
    )
    parser.add_argument(
        "--policies",
        type=str,
        default=None,
        help="Comma-separated list of policies to run with common random numbers (e.g. free,continuous_vb,snodgrass_deriv)",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output directory for SBC artifacts")
    parser.add_argument(
        "--seed-base",
        "--seed",
        dest="seed_base",
        type=int,
        default=_OPEN_SEED_BASE,
        help="Deterministic base seed for an open SBC campaign",
    )
    parser.add_argument("--checkpoint-s", type=float, default=2400.0, help="Fixed checkpoint time [s]")
    parser.add_argument("--max-horizon-s", type=float, default=28_800.0, help="Max sim horizon [s]")
    parser.add_argument("--dt-control-s", type=float, default=0.2, help="Control tick dt [s]")
    parser.add_argument("--target-sd-w", type=float, default=0.15, help="Target Q2 SD [W]")
    parser.add_argument(
        "--with-ripple",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include 1.2 Hz GM thermal ripple matched to NoiseModelConfig (default: true)",
    )
    parser.add_argument(
        "--mode",
        choices=("production", "matched", "matched/free", "matched/heated"),
        default="production",
        help="Legacy diagnostic mode or a registered Panel D matched law",
    )
    parser.add_argument(
        "--grid",
        choices=("13", "17"),
        default="13",
        help="Q2 spline grid: '13' (DEFAULT_T_GRID_K) or '17' (B2A_NAT17_MID_T_GRID_K)",
    )
    parser.add_argument(
        "--relinearize-snapshots",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run freeze-grid relinearize() + exact mixture diagnostics at checkpoint and stop",
    )
    parser.add_argument("--qualify-panel-d", action="store_true", help="Request the Panel D publication")
    parser.add_argument("--gain-status", choices=("known", "unknown"), default="unknown")
    args = parser.parse_args(argv)
    cli_str = " ".join(sys.argv)
    grid_sel = B2A_NAT17_MID_T_GRID_K if args.grid == "17" else DEFAULT_T_GRID_K

    if args.policies is not None:
        policy_list = [p.strip() for p in args.policies.split(",") if p.strip()]
        if not policy_list:
            parser.error("--policies must list at least one valid policy")
        for p in policy_list:
            if p not in VALID_POLICIES:
                parser.error(f"Unsupported policy {p!r}; expected one of {VALID_POLICIES}")
    else:
        policy_list = [args.policy]

    if len(policy_list) == 1:
        summary = run_sbc_campaign(
            n_trials=args.n_trials,
            workers=args.workers,
            policy=policy_list[0],
            output_dir=args.output,
            seed_base=args.seed_base,
            checkpoint_s=args.checkpoint_s,
            max_horizon_s=args.max_horizon_s,
            dt_control_s=args.dt_control_s,
            target_sd_w=args.target_sd_w,
            with_ripple=args.with_ripple,
            mode=args.mode,
            t_grid_k=grid_sel,
            relinearize_snapshots=args.relinearize_snapshots,
            cli_command=cli_str,
            qualify_panel_d=args.qualify_panel_d,
            gain_status=args.gain_status,
        )
        print(json.dumps(_compact_policy_summary(summary, args.output), indent=2))
        return 0

    summaries: list[dict[str, Any]] = []
    compact_rows: list[dict[str, Any]] = []
    for pol in policy_list:
        pol_dir = args.output / pol
        summary = run_sbc_campaign(
            n_trials=args.n_trials,
            workers=args.workers,
            policy=pol,
            output_dir=pol_dir,
            seed_base=args.seed_base,
            checkpoint_s=args.checkpoint_s,
            max_horizon_s=args.max_horizon_s,
            dt_control_s=args.dt_control_s,
            target_sd_w=args.target_sd_w,
            with_ripple=args.with_ripple,
            mode=args.mode,
            t_grid_k=grid_sel,
            relinearize_snapshots=args.relinearize_snapshots,
            cli_command=cli_str,
            qualify_panel_d=args.qualify_panel_d,
            gain_status=args.gain_status,
        )
        summaries.append(summary)
        compact_rows.append(_compact_policy_summary(summary, pol_dir))

    (args.output / "sbc_comparison.json").write_text(
        json.dumps({"policies": compact_rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (args.output / "sbc_comparison.md").write_text(
        _render_comparison_markdown(summaries), encoding="utf-8"
    )
    print(json.dumps({"policies": compact_rows, "output_dir": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "MATCHED_TAPER_SAFE_TF_MIN_K",
    "VALID_POLICIES",
    "MatchedPriorPredictivePlant",
    "PriorDrawRecord",
    "PriorPredictivePlant",
    "TrialSpec",
    "build_matched_sbc_configs",
    "clopper_pearson_ci95",
    "draw_prior_theta",
    "draw_prior_theta_matched",
    "evaluate_mixture_sbc_diagnostics",
    "filter_matched_taper_safe_windows",
    "main",
    "panel_d_hold",
    "relinearize_matched_estimator",
    "run_sbc_campaign",
]
