"""Frozen, synthetic-only stage-4b thermal-memory campaign; run via ``python -m``.

Output checklist: protocol.json; atomic cells/<variant>--<architecture>.json
and geometry_cells/<variant>--<architecture>--<mass>-<H:D>.json;
observations/<variant>--<run>.csv (time, forcing and measured channels); blind
scores in blind_evaluation.json and transfer.csv (variant/architecture); frozen
C2 forecasts in c2_predictions.csv (variant/architecture/time); mass_design.csv
(variant/mass/H:D/model pair); post-freeze truth/, truth_audit.json and independent_flux.csv; and five
numbered Russian figures in PNG and PDF. Temperatures are K, times s, masses kg,
powers W and integrated energies J. Missing inapplicable uncertainty is blank.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from functools import cache, lru_cache
from importlib.metadata import version
from itertools import combinations, pairwise, product
from pathlib import Path

for _setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_setting] = "1"

import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import expit

from . import thermal
from .materials import _linear_curve, from_passport, load_nist

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / ".local" / "output" / "ude-4b-study"
CATALOG = ROOT / "data" / "materials" / "nist.csv"
CASES = ("O0", "O1", "O2", "O3", "O4", "O5")
MASS_GRID = (0.5, 1.0, 2.0, 3.0)
ASPECTS = (0.5, 1.0)
COPPER_DENSITY_KG_M3, LID_MASS_KG, LID_CONTACT_W_K = 8960.0, 0.061, 0.22
INDEPENDENT_C1_MASS_KG = 1.060
INDEPENDENT_C1_MASS_SD_KG = 0.002
INITIAL_C1_K = (300.0, 300.0)
INITIAL_C2_K = (300.0, 285.0)
C1_MASS_KG, COLD_MASS_KG = 1.0, 0.30
G_CONTACT, B_OBJECT, B_STAGE2 = 1.8, 0.30, 0.48
OBS_STEP_S = 10
BASE_SIGMA_K, RHO = 0.03, 0.72
SIGMA_LEVELS, PHI_LEVELS = (0.01, 0.03, 0.10), (0.2, 0.6, 1.5)
FLUX_SIGMA_W = 0.035
PLATEAU_S = 120
COOLED_BELOW_K = 10.0
GRADIENT_CRITERION_K = 0.50
SIGNAL_FLOOR_W, GAIN_FRACTION = 0.10, 0.15
RESOLVED_MIN_FRACTION = 0.05
CONF90 = 1.644854
SOLVER = {"rtol": 1e-5, "atol": 1e-7, "max_steps": 2048, "dt0": 0.1}
C2_MAX_STEPS = 4096
ORACLE = {"method": "Radau", "rtol": 2e-11, "atol": 3e-11}
AUDIT_BALANCE_W = 1e-6
AUDIT_PLATEAU_STORAGE_W = 0.030
AUDIT_PLATEAU_DISTANCE_K = 0.08
FIT = {"static_sigma": (0.4, 0.35), "sigma_log_tau": 0.75}
TAU_MEDIAN_S = {"static": 90., "linear_lag": 90., "ude_1d": 90., "ude_2d": (30., 160.)}
OBJECT_SIGMA = (0.10, 0.18, 0.15, 0.055)
ARCHITECTURES = ("static", "linear_lag", "ude_1d", "ude_2d")


@dataclass(frozen=True)
class Schedule:
    initial_k: tuple[float, float]
    heater: tuple[tuple[float, float], ...]  # (right-held start, W)
    stage1: tuple[tuple[float, float], ...]  # (time, K); linear interpolation
    stop_s: int
    shelves_start_s: int | None = None

    @property
    def times(self):
        return np.arange(0, self.stop_s + OBS_STEP_S, OBS_STEP_S, dtype=np.float64)

    def phases(self, t):
        return np.searchsorted(np.asarray(self.heater)[:, 0], t, side="right") - 1

    @property
    def plateau(self):
        # Last 120 s of each prescribed dwell, excluding the next heater jump.
        t = self.times
        if self.shelves_start_s is None:
            return np.zeros(len(t), dtype=bool)
        phase = self.phases(t)
        end = np.r_[np.asarray(self.heater)[1:, 0], self.stop_s]
        return (t >= self.shelves_start_s) & (t >= end[phase] - PLATEAU_S) & (t < end[phase])

    def inputs(self, times):
        ht, hp = np.asarray(self.heater, dtype=float).T
        t1t, t1k = np.asarray(self.stage1, dtype=float).T
        powers = hp[self.phases(times)]
        durations = np.diff(np.r_[ht, self.stop_s])
        overlaps = np.clip(np.asarray(times)[..., None] - ht, 0.0, durations)
        return powers, np.interp(times, t1t, t1k), overlaps @ hp


C1_COOLDOWN = Schedule(
    INITIAL_C1_K, ((0, 0.0),), ((0, 290.0), (750, 65.0), (1500, 49.0), (7200, 49.0)), 7200,
)
C1_STEPS = replace(C1_COOLDOWN, heater=((0, 0.0), (660, 15.0), (830, 0.0),
                                         (1190, 12.0), (1340, 0.0)))
C1 = replace(
    C1_STEPS,
    heater=(*C1_STEPS.heater, (3000, 0.45), (3840, 0.90), (4680, 1.45),
            (5520, 2.00), (6360, 2.65)), shelves_start_s=3000,
)
C1_SCHEDULES = {"cooldown": C1_COOLDOWN, "steps": C1_STEPS, "shelves": C1}
C2 = Schedule(
    INITIAL_C2_K,
    ((0, 0.0), (1060, 9.0), (1290, 0.0), (2110, 13.0), (2370, 0.0),
     (6180, 1.80), (7230, 0.65), (8130, 2.45), (9300, 1.10), (10320, 2.05)),
    ((0, 270.0), (630, 85.0), (1740, 52.0), (2760, 45.0), (11400, 45.0)),
    11400, 6180,
)


@dataclass(frozen=True)
class TruthCase:
    description: str
    c1_mass_kg: float = C1_MASS_KG


# Only the forward-data generator/auditor uses truth labels or assumptions.
TRUTH_CASES = {
    "O0": TruthCase("Null: nominal static cooling, no memory"),
    "O1": TruthCase("Positive linear 90 s lag; normalized lag gain 0.5–2 W at 10–60 K"),
    "O2": TruthCase("Transferable memory: nonlinear, state-dependent relaxation"),
    "O3": TruthCase("Two opposing lag modes at 15 and 150 s"),
    "O4": TruthCase("Mass confounding: C1 copper mass is 60 g above nominal", c1_mass_kg=1.060),
    "O5": TruthCase("No stage memory; four copper cells and a hidden 61 g lid at finite KTC"),
}


def _static_lift(xp, t1, t2):
    x = t2 - 3.4
    # Warm saturation atop a positive slope; a modest known stage-1 coupling.
    return (0.10*x + 20*xp.tanh(x/32) + 17*xp.tanh(x/48)) * (
        1.0 + 0.12*xp.tanh((50.0-t1)/12.0)
    )


def _cold_bump(xp, t2):
    u = xp.clip((t2 - 4.0) / 4.0, 0.0, 1.0)
    return (4.0 * u * (1.0 - u))**2


def _cooling_w(t1, t2):
    return _static_lift(jnp, t1, t2)


def _static_features(t1, t2):
    # Coefficients in watts; normalization gives each a cold-scale interpretation.
    return jnp.stack((_cooling_w(t1, t2) / 3.0, _cold_bump(jnp, t2)))


def _equilibrium_1d(_t1, t2):
    return jnp.stack((jnp.tanh((t2 - 24.0) / 8.0),))


def _equilibrium_2d(t1, t2):
    return jnp.stack((_equilibrium_1d(t1, t2)[0], jnp.tanh((t2 + .08*(t1-50) - 21)/12)))


@lru_cache(maxsize=1)
def _cp_coefficients():
    with CATALOG.open(encoding="utf-8", newline="") as handle:
        return next(np.array(row[5:], dtype=float) for row in csv.reader(handle)
                    if row[:2] == ["ofhc_rrr100", "cp"])


def _oracle_cp(t):
    """Positive copper cp; smooth catalog law on [4,300] K.

    The tabular fitter can trial slightly outside this range. Below 4 K extend
    with a positive electronic-plus-Debye term; above 300 K hold cp constant.
    Only the simulator evaluates the catalog polynomial directly in its RHS.
    """
    coeff = _cp_coefficients()
    t = np.asarray(t)
    cp = 10**np.polynomial.polynomial.polyval(np.log10(np.clip(t, 4.0, 300.0)), coeff)
    ratio = np.maximum(t, 1e-6) / 4.0
    return np.where(t < 4.0, cp*(0.6*ratio + 0.4*ratio**3), cp)


@lru_cache(maxsize=1)
def _fit_material():
    # A separate, finely tabulated representation for H and its inverse.
    knots = np.linspace(2.0, 320.0, 3181)
    return from_passport({"kind": "cp_table", "T_K": knots,
                          "cp_J_kg_K": _oracle_cp(knots)})


def _cylinder(mass, aspect):
    diameter = (4*mass/(COPPER_DENSITY_KG_M3*np.pi*aspect))**(1/3)
    height = aspect*diameter
    return diameter, height, np.pi*diameter**2/4


@cache
def _fit_link_material():
    nist = load_nist("ofhc_rrr100")
    knots = np.arange(2.0, 320.01, 0.1)
    values = np.asarray(nist.conductivity(np.clip(knots, 4.0, 300.0)))
    # Numerical-domain continuation for the warm-start overshoot and Newton
    # stages; below/above NIST support extend k with the positive endpoint value.
    return replace(_fit_material(), _k=_linear_curve(knots, values, step=0.1))


@cache
def _thermal(schedule, copper_nodes=1, geometry_mass=1.0, aspect=0.5):
    # End knot carries the last level without introducing another heater jump.
    held = (*schedule.heater, (schedule.stop_s, schedule.heater[-1][1]))
    heater_times, power = zip(*held, strict=True)
    warm_times, warm_k = zip(*schedule.stage1, strict=True)
    mat = _fit_material()
    links = ()
    if copper_nodes > 1:
        _, h, a = _cylinder(geometry_mass, aspect)
        link = thermal.Link(_fit_link_material(), a*copper_nodes/h)
        links = (link,) * (copper_nodes-1)
    return thermal.Model(
        materials=(mat,)*copper_nodes, mass_fractions=(1/copper_nodes,)*copper_nodes, links=links,
        heater_w=thermal.Signal(heater_times, power, previous=True),
        mode=thermal.COUPLED_STAGE2, stage2_material=_fit_material(),
        stage2_mass_kg=COLD_MASS_KG, stage1_k=thermal.Signal(warm_times, warm_k),
        cooling_w=_cooling_w, stage2_background_w=B_STAGE2,
    )


@lru_cache(maxsize=1)
def _quadrature():
    return np.polynomial.legendre.leggauss(64)


def _oracle_h(t):
    """Quadrature of the independent smooth cp, split at source-support knots."""
    gx, gw = _quadrature()

    def integrate(lo, hi):
        width = (hi - lo) / 2
        return width * (_oracle_cp(lo[..., None] + width[..., None]*(gx + 1)) @ gw)

    t = np.asarray(t)
    k4 = np.full_like(t, 4.0)
    k300 = np.full_like(t, 300.0)
    return (integrate(k4, np.clip(t, 4.0, 300.0))
            + integrate(k4, np.minimum(t, 4.0)) + integrate(k300, np.maximum(t, 300.0)))


def _memory(label, t1, t2, memory):
    """Independent oracle dynamics; outputs (dimensionless rate / s, added lift W)."""
    if label == "O1":
        target = np.tanh((t2 - 24.0) / 8.0)
        offset = memory[0] - target
        # Smooth positive gain on the prescribed heat-lift window. The actual
        # delta is this W-scale times the signed, dimensionless lag departure.
        gain = np.clip(0.5 + 1.5*(t2 - 10.0)/50.0, 0.5, 2.0)
        support = expit((t2 - 9.0)/0.85)*expit((61.0 - t2)/2.0)
        return np.array([-offset/90.0, 0.0]), gain*support*offset
    if label == "O2":
        target = expit((t2 - 10.5) / 2.6)
        offset = memory[0] - target
        tau = 85.0 + 145.0*expit((18.0 - t2)/5.5)
        gate = expit((37.0 - t2)/6.0)
        return np.array([-offset/tau, 0.0]), -2.0*gate*np.tanh(2.0*offset)
    if label == "O3":
        target = np.stack((expit((t2 - 9.5)/2.3),
                           expit((t2 + 0.09*(t1 - 50.0) - 15.0)/4.3)))
        offsets = memory - target
        amplitudes = np.array([-2.2, 1.35])
        gate = expit((43.0 - t2)/6.5)
        return -offsets / np.array([15.0, 150.0]), gate * (amplitudes @ offsets)
    return np.zeros(2), 0.0


@dataclass(frozen=True)
class Truth:
    temperatures: np.ndarray
    temperature_rate: np.ndarray
    enthalpy: np.ndarray
    enthalpy_rate: np.ndarray
    latent: np.ndarray
    contact_w: np.ndarray
    static_lift_w: np.ndarray
    memory_lift_w: np.ndarray
    oracle_lift_w: np.ndarray
    memory_from_derivative_w: np.ndarray
    energy_j: np.ndarray  # heater, contact, lift
    balance_error_w: np.ndarray  # object/stage, adjacent sample intervals
    actual_mass_kg: float


@lru_cache(maxsize=1)
def _conductivity_primitive():
    with CATALOG.open(encoding="utf-8", newline="") as handle:
        c = next(np.array(row[5:], dtype=float) for row in csv.reader(handle)
                 if row[:2] == ["ofhc_rrr100", "k"])
    t = np.linspace(4.0, 300.0, 2961)
    s = np.sqrt(t)
    # Catalog alternates numerator and denominator coefficients in powers of √T.
    log_k = np.polynomial.polynomial.polyval(s, c[::2]) / (
        1 + s*np.polynomial.polynomial.polyval(s, c[1::2]))
    k = 10**log_k
    primitive = CubicSpline(t, k).antiderivative()

    def evaluate(temp):
        bounded = np.clip(temp, t[0], t[-1])
        return primitive(bounded) + (temp-bounded)*np.where(temp < t[0], k[0], k[-1])

    return evaluate


@cache
def _simulate(label, schedule, mass_kg, *, copper_nodes=None, aspect=0.5):
    """Radau on T rather than H; restart at all heater and stage-1 knots."""
    t_obs = schedule.times
    n_cu = (4 if label == "O5" else 1) if copper_nodes is None else copper_nodes
    has_lid = label == "O5" and schedule != C2
    masses = np.r_[[mass_kg/n_cu]*n_cu, COLD_MASS_KG, [LID_MASS_KG] if has_lid else []]
    cold_index, n_temp = n_cu, len(masses)
    t1t, t1k = np.asarray(schedule.stage1, dtype=float).T
    _, height, area = _cylinder(mass_kg, aspect)
    primitive = _conductivity_primitive() if n_cu > 1 else None

    def powers(t1, y, p):
        tc = y[cold_index]
        dz, dq = _memory(label, t1, tc, y[n_temp:n_temp+2])
        qstatic = _static_lift(np, t1, tc)
        qc = G_CONTACT * (y[n_cu-1] - tc)
        lift = qstatic + dq
        dhdt = np.zeros(n_temp)
        dhdt[0] = p + B_OBJECT
        dhdt[n_cu-1] -= qc
        dhdt[cold_index] = qc + B_STAGE2 - lift
        if n_cu > 1:
            axial = -(area*n_cu/height) * np.diff(primitive(y[:n_cu]))
            dhdt[:n_cu-1] -= axial
            dhdt[1:n_cu] += axial
        if has_lid:
            q_lid = LID_CONTACT_W_K * (y[1] - y[n_temp-1])  # lid branch at Cu cell 2
            dhdt[1] -= q_lid
            dhdt[-1] += q_lid
        return dz, dq, qstatic, qc, lift, dhdt

    def rhs(t, y, p):
        dz, _, _, qc, lift, dhdt = powers(np.interp(t, t1t, t1k), y, p)
        return np.r_[dhdt / (masses * _oracle_cp(y[:n_temp])), dz, qc, lift]

    t0_rates, _ = _memory(label, t1k[0], schedule.initial_k[1], np.zeros(2))
    t0_tau = {"O1": (90., 1.), "O2": (85. + 145.*expit((18.-schedule.initial_k[1])/5.5), 1.),
              "O3": (15., 150.)}.get(label, (1., 1.))
    initial = np.r_[[schedule.initial_k[0]]*n_cu, schedule.initial_k[1],
                    [schedule.initial_k[0]] if has_lid else []]
    y = np.r_[initial, t0_rates*np.asarray(t0_tau), 0.0, 0.0]
    cuts = sorted({*t1t, *np.asarray(schedule.heater)[:, 0], schedule.stop_s})
    states = np.empty((len(t_obs), n_temp+4))
    states[0] = y
    for left, right in pairwise(cuts):
        on_segment = (t_obs > left) & (t_obs <= right)
        p, _, _ = schedule.inputs(left)
        sol = solve_ivp(rhs, (left, right), y, args=(p,), dense_output=True, **ORACLE)
        if not sol.success:
            raise RuntimeError(f"{label}, m={mass_kg:g}, t={left:g}: {sol.message}")
        states[on_segment] = sol.sol(t_obs[on_segment]).T
        y = sol.y[:, -1]
    temp = states[:, :n_temp]
    if not np.all(np.isfinite(states)) or np.any(temp < 2.0) or np.any(temp > 320.0):
        raise ValueError(f"{label}: oracle trajectory left simulation support")
    heater, t1, heater_energy = schedule.inputs(t_obs)
    point = [powers(warm, y, p) for warm, y, p in zip(t1, states, heater, strict=True)]
    _, diff, static, contact, lift, dhdt = map(np.asarray, zip(*point, strict=True))
    dtdt = np.array([rhs(t, y, p)[:n_temp] for t, y, p in zip(t_obs, states, heater, strict=True)])
    h = _oracle_h(temp) * masses
    oracle_from_derivative = heater + B_OBJECT + B_STAGE2 - np.sum(
        _oracle_cp(temp)*masses*dtdt, axis=1
    )
    dh = np.column_stack((np.diff(h.sum(axis=1)-h[:, cold_index]), np.diff(h[:, cold_index])))
    eq_w = (dh - np.column_stack((np.diff(heater_energy - states[:, -2]),
                                 np.diff(states[:, -2] - states[:, -1])))) / OBS_STEP_S
    eq_w -= np.array([B_OBJECT, B_STAGE2])
    return Truth(temp, dtdt, h, dhdt, states[:, n_temp:n_temp+2], contact, static, diff, lift,
                 oracle_from_derivative - static, np.column_stack((heater_energy, states[:, -2:])),
                 eq_w, float(mass_kg))


@dataclass(frozen=True)
class Variant:
    name: str
    case: str
    program: str = "shelves"
    sigma_k: float = BASE_SIGMA_K
    phi_sigma: float = 0.6
    mass_mode: str = "nominal"
    sensor_count: int = 1

    @property
    def indices(self):
        return (0, 1) if self.case != "O5" else ((0, 4) if self.sensor_count == 1 else (0, 1, 3, 4))


def _variants(cases, main_only):
    for label in cases:
        yield Variant(label, label)
        if main_only:
            continue
        if label == "O0":
            for sigma, phi in product(SIGMA_LEVELS, PHI_LEVELS):
                if (sigma, phi) != (BASE_SIGMA_K, 0.6):
                    yield Variant(f"O0_noise{sigma:g}_phi{phi:g}", label, sigma_k=sigma, phi_sigma=phi)
        if label in {"O1", "O2"}:
            for program in ("cooldown", "steps"):
                yield Variant(f"{label}_{program}", label, program=program)
        if label == "O4":
            for mode in ("inferred", "weighed"):
                yield Variant(f"{label}_{mode}", label, mass_mode=mode)
        if label == "O5":
            yield Variant("O5_three", label, sensor_count=3)


def _selected_variants(args):
    grid = tuple(_variants(args.cases, args.main_only))
    if args.variants is None:
        return grid
    requested = set(args.variants)
    if not requested.issubset({v.name for v in grid}):
        raise ValueError(f"unknown variants for selected cases: {sorted(requested-{v.name for v in grid})}")
    return tuple(v for v in grid if v.name in requested)


def _observe(truth, seed, variant, phase):
    rng = np.random.default_rng(np.random.SeedSequence([seed, CASES.index(variant.case), phase]))
    # Same underlying random numbers across paired ablations and sensor subsets.
    eps = rng.standard_normal(truth.temperatures.shape)
    eps[0] *= variant.sigma_k
    sigma = variant.sigma_k*np.sqrt(1.0 - RHO**2)
    for i in range(1, len(eps)):
        eps[i] = RHO*eps[i-1] + sigma*eps[i]
    return (truth.temperatures + eps)[:, variant.indices]


def _set_experiment(model, experiment_cls, schedule, mass, indices, sigma, observations=None,
                    flux=None):
    n_cu = model.thermal.n_object
    return experiment_cls(
        model, (schedule.initial_k[0],)*n_cu + (schedule.initial_k[1],), schedule.times,
        (mass, G_CONTACT, 1.0, B_OBJECT), sensor_indices=indices,
        observed_k=observations, sigma_k=(sigma,)*len(indices), rho=RHO,
        plateau_mask=schedule.plateau, observed_delta_q_w=flux,
        **(SOLVER | ({"max_steps": C2_MAX_STEPS} if schedule == C2 else {})),
    )


def _model(model_cls, schedule, architecture, width, depth, *, n_cu=1, mass=1.0, aspect=0.5):
    d = 2 if architecture == "ude_2d" else 1
    return model_cls(_thermal(schedule, n_cu, mass, aspect), d=d, width=width, depth=depth,
                     family="linear_lag" if architecture == "linear_lag" else "ude",
                     equilibrium=_equilibrium_2d if d == 2 else _equilibrium_1d,
                     static_features=_static_features, correction_scale_w=1.0)


def _rmse(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))


def _whiten(array, sigma):
    scaled = np.asarray(array, dtype=float) / sigma
    return np.vstack((scaled[0], (scaled[1:] - RHO*scaled[:-1]) / np.sqrt(1-RHO**2)))


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(val) for key, val in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(val) for val in value]
    if value is not None and not isinstance(value, (str, bool, int, float)):
        return _jsonable(np.asarray(value).tolist())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_json(path, payload):
    data = (json.dumps(_jsonable(payload), allow_nan=False, sort_keys=True, indent=2)+"\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"resume would change existing {path.name}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.link(handle.name, path)
    Path(handle.name).unlink()


def _write_csv(path, rows):
    rows = iter(rows)
    first = next(rows, None)
    if first is None or path.exists():
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False,
                                     mode="w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.link(handle.name, path)
    Path(handle.name).unlink()


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _protocol(args):
    src = Path(__file__).resolve().parent
    sources = [*(src / name for name in ("run_ude_study.py", "ude.py", "thermal.py", "materials.py")),
               ROOT / "python" / "uv.lock", CATALOG]
    return {"schema_version": 2, "origin": "test_only", "cases": args.cases,
            "variants": [asdict(v) for v in _selected_variants(args)],
            "architectures": args.architectures,
            "seed": args.seed, "noise_seed_rule": "[seed, case index, phase]",
            "C1": {key: asdict(value) for key, value in C1_SCHEDULES.items()},
            "C2": asdict(C2), "C1_mass_kg": C1_MASS_KG,
            "C2_main_passport_mass_kg": args.c2_mass, "C2_sweep_masses_kg": (
                () if args.main_only else MASS_GRID), "fit_controls": FIT, "design_HD": ASPECTS,
            "tau_median_prior_s_by_architecture": TAU_MEDIAN_S,
            "design_copper_density_kg_m3": COPPER_DENSITY_KG_M3,
            "design_gradient_criterion_K": GRADIENT_CRITERION_K,
            "solver": SOLVER, "C2_max_steps": C2_MAX_STEPS, "object_sigma_SI": OBJECT_SIGMA,
            "width": args.width, "depth": args.depth,
            "stage2_mass_kg": COLD_MASS_KG, "nominal_contact_W_K": G_CONTACT,
            "background_object_W": B_OBJECT, "background_stage2_W": B_STAGE2,
            "correction_scale_W": 1.0, "starts": args.starts, "maxiter": args.maxiter,
            "noise_sigma_K": SIGMA_LEVELS, "noise_rho": RHO, "observation_step_s": OBS_STEP_S,
            "plateau_last_s_excluding_right_edge": PLATEAU_S,
            "cooled_prediction_eligibility": {"T_obj_below_K": COOLED_BELOW_K,
                                               "samples_before_first_shelf": 3},
            "transfer_thresholds": {"signal_floor_W": SIGNAL_FLOOR_W,
                                    "gain_fraction": GAIN_FRACTION,
                                    "resolved_min_fraction": RESOLVED_MIN_FRACTION},
            "truth_audit_thresholds": {"balance_W": AUDIT_BALANCE_W,
                                       "plateau_storage_W_per_node": AUDIT_PLATEAU_STORAGE_W,
                                       "plateau_distance_to_equilibrium_K": AUDIT_PLATEAU_DISTANCE_K},
            "pointwise_90_z": CONF90, "band": "local fitted covariance; no observation noise",
            "O5": {"geometry_HD": 0.5, "copper_cells": 4, "fit_omits_lid": True,
                   "single_and_three_Cu_sensor_sets": ((0, 4), (0, 1, 3, 4))},
            "O4_C1_independent_weighing_kg": INDEPENDENT_C1_MASS_KG,
            "O4_C1_weighing_sd_kg": INDEPENDENT_C1_MASS_SD_KG,
            "independent_flux_sigma_W": FLUX_SIGMA_W,
            "fit_object": {"nominal": (False, True, False, True),
                           "mass": (True, True, False, True)},
            "fit_object_order": ("mass_kg", "G_contact_W_K", "k_scale", "B_object_W"),
            "all_C2_predictions_use_passport_mass": True,
            "design_criterion": "pairwise L2 distance of AR(1) innovations on the same C2 clock",
            "python": sys.version.split()[0], "versions": {p: version(p) for p in
                ("jax", "numpy", "scipy", "diffrax", "equinox", "matplotlib", "cvtl-v2")},
            "source_sha256": {str(p.relative_to(ROOT)): _sha(p) for p in sources}}


def _obs_rows(variant, phase, schedule, obs):
    t = schedule.times
    p, t1, eh = schedule.inputs(t)
    phases, plateau = schedule.phases(t), schedule.plateau
    for i in range(len(t)):
        yield {"variant": variant.name, "case": variant.case, "run": phase,
               "t_s": t[i], "phase_index": phases[i],
               "plateau": bool(plateau[i]), "heater_W": p[i], "heater_J": eh[i],
               "T1_K": t1[i], "T2_obs_K": obs[i, -1],
               **{f"T_Cu_{k+1}_obs_K": obs[i,j] for j,k in enumerate(variant.indices[:-1])}}


def _pred_arrays(pred):
    temp = np.asarray(pred.temperatures_k)
    q = np.asarray(pred.delta_q_w)
    sd = (np.full(q.shape, np.nan) if pred.delta_std_w is None
          else np.asarray(pred.delta_std_w))
    return temp, q, sd


def _pred_rows(cells):
    for (name, architecture), cell in cells.items():
        curve = cell["c2_prediction"]
        for i, t in enumerate(C2.times):
            row, q, sd = [curve[key][i] for key in ("temperatures_k", "delta_w", "sd_w")]
            width = CONF90 * sd if sd is not None and sd >= 0 else None
            yield {"variant": name, "architecture": architecture, "t_s": t,
                   "T_Cu_1_pred_K": row[0], "T_Cu_2_pred_K": row[1] if len(row)>2 else None,
                   "T_Cu_3_pred_K": row[2] if len(row)>2 else None,
                   "T_Cu_4_pred_K": row[3] if len(row)>2 else None,
                   "T2_pred_K": row[-1], "delta_Q_fit_W": q, "delta_Q_sd_W": sd,
                   "delta_Q_lo90_W": q-width if width is not None else None,
                   "delta_Q_hi90_W": q+width if width is not None else None}


def _fit_summary(fit):
    return {"theta": fit.theta, "object_parameters": fit.object_parameters,
            "static_coefficients": fit.static_coefficients, "tau_s": fit.tau_s,
            "phi": fit.phi, "cost": fit.cost, "converged": fit.converged,
            "covariance": fit.covariance, "optimizer_messages": fit.optimizer_messages}


def _score(variant, architecture, pred, obs_c2, c1_pred, obs_c1, fit):
    t, q, sd = _pred_arrays(pred)
    if architecture == "static":
        sd = np.full_like(q, np.nan)
    idx = np.array(variant.indices)
    r = t[:, idx] - obs_c2
    train = np.asarray(c1_pred.temperatures_k)[:, idx] - obs_c1
    if r.shape != obs_c2.shape or q.shape != (len(r),) or sd.shape != q.shape:
        raise ValueError(f"unexpected shapes: {variant.name}/{architecture}")
    if not np.isfinite(r).all() or not np.isfinite(q).all():
        raise ValueError(f"nonfinite C2 prediction: {variant.name}/{architecture}")
    return {"variant": variant.name, "case": variant.case, "architecture": architecture,
            "program": variant.program, "sigma_K": variant.sigma_k, "sigma_phi": variant.phi_sigma,
            "C1_mass_mode": variant.mass_mode, "n_Cu_sensors": variant.sensor_count,
            "C1_mass_fit_kg": float(fit.object_parameters[0]), "fit_converged": bool(fit.converged),
            "C1_AR1_RMSE": _rmse(_whiten(train, variant.sigma_k)),
            "C2_AR1_RMSE": _rmse(_whiten(r, variant.sigma_k)), "C2_RMSE_K": _rmse(r),
            "C2_T2_RMSE_K": _rmse(r[:, -1]), "C2_plateau_RMSE_K": _rmse(r[C2.plateau]),
            "C2_delta_RMS_W": _rmse(q), "n_times": len(q), "n_channels": len(idx),
            "n_plateau_times": int(C2.plateau.sum()),
            "n_banded": int(np.count_nonzero(np.isfinite(sd) & (sd >= 0))),
            "n_resolved": int(np.count_nonzero((np.abs(q) >= SIGNAL_FLOOR_W) &
                np.isfinite(sd) & (sd >= 0) & (np.abs(q) > CONF90*sd)))}


def _truth_rows(label, phase, schedule, truth):
    t = schedule.times
    cold = 4 if label == "O5" else 1
    for i in range(len(t)):
        yield {"case": label, "run": phase, "t_s": t[i], "mass_truth_kg": truth.actual_mass_kg,
               "T_obj_truth_K": truth.temperatures[i, 0], "T2_truth_K": truth.temperatures[i, cold],
               "T_Cu_2_truth_K": truth.temperatures[i, 1] if cold == 4 else None,
               "T_Cu_3_truth_K": truth.temperatures[i, 2] if cold == 4 else None,
               "T_Cu_4_truth_K": truth.temperatures[i, 3] if cold == 4 else None,
               "T_lid_truth_K": truth.temperatures[i, 5] if truth.temperatures.shape[1] == 6 else None,
               "dT_obj_dt_K_s": truth.temperature_rate[i, 0], "dT2_dt_K_s": (
                   truth.temperature_rate[i, cold]),
               "H_obj_J": truth.enthalpy[i].sum() - truth.enthalpy[i, cold],
               "H2_J": truth.enthalpy[i, cold],
               "dH_obj_dt_W": truth.enthalpy_rate[i].sum() - truth.enthalpy_rate[i, cold],
               "dH2_dt_W": truth.enthalpy_rate[i, cold], "latent_1": truth.latent[i, 0],
               "latent_2": truth.latent[i, 1], "q_contact_W": truth.contact_w[i],
               "Q2_static_truth_W": truth.static_lift_w[i], "Q2_total_truth_W": (
                   truth.oracle_lift_w[i]), "delta_Q_truth_W": truth.memory_lift_w[i],
               "delta_Q_derivative_oracle_W": truth.memory_from_derivative_w[i],
               "heater_J": truth.energy_j[i, 0], "contact_J": truth.energy_j[i, 1],
               "lift_J": truth.energy_j[i, 2], "balance_obj_W_from_previous": (
                   truth.balance_error_w[i-1, 0] if i else None),
               "balance_stage2_W_from_previous": truth.balance_error_w[i-1, 1] if i else None}


def _audit_one(label, schedule, truth):
    h_dot = truth.enthalpy_rate
    balance = float(np.max(np.abs(truth.balance_error_w)))
    plateau = float(np.max(np.abs(h_dot[schedule.plateau]), initial=0.0))
    oracle = float(np.max(np.abs(truth.memory_lift_w - truth.memory_from_derivative_w)))
    phases = schedule.phases(schedule.times)
    windows = []
    cold = 4 if label == "O5" else 1
    for i, (_, heater_w) in enumerate(schedule.heater[1:], 1):
        mask = schedule.plateau & (phases == i)
        if not mask.any():
            continue
        _, warm, _ = schedule.inputs(schedule.times[mask])
        if not np.all(warm == warm[0]):
            raise ValueError("a plateau has no samples at constant prescribed stage-1 temperature")

        def net_lift(t2, warm_k, power_w):
            return _static_lift(np, warm_k, t2) - power_w - B_OBJECT - B_STAGE2

        equilibrium_t2 = brentq(net_lift, 2.0, 20.0, args=(warm[0], heater_w))
        equilibrium = np.array([equilibrium_t2 + (heater_w+B_OBJECT)/G_CONTACT, equilibrium_t2])
        windows.append({"phase_index": i, "n": int(mask.sum()),
                         "T_obj_mean_K": float(truth.temperatures[mask, 0].mean()),
                         "T2_mean_K": float(truth.temperatures[mask, cold].mean()),
                         "T_obj_equilibrium_K": equilibrium[0], "T2_equilibrium_K": equilibrium[1],
                         "max_storage_W": float(np.max(np.abs(h_dot[mask]))),
                         "max_distance_to_equilibrium_K": float(np.max(np.abs(
                            truth.temperatures[mask][:, [cold-1, cold]] - equilibrium)))})
    max_plateau_distance = max((w["max_distance_to_equilibrium_K"] for w in windows), default=None)
    return {"adjacent_sample_intervals": len(truth.balance_error_w),
            "max_balance_error_W": balance, "within_balance_tolerance": balance <= AUDIT_BALANCE_W,
            "max_plateau_storage_W_per_node": plateau if windows else None,
            "plateaus_within_storage_tolerance": plateau <= AUDIT_PLATEAU_STORAGE_W if windows else None,
            "max_plateau_distance_to_equilibrium_K": max_plateau_distance,
            "plateaus_within_equilibrium_tolerance": (max_plateau_distance <= AUDIT_PLATEAU_DISTANCE_K
                                                       if windows else None),
            "max_derivative_vs_direct_delta_W": oracle,
            "T_obj_range_K": (float(truth.temperatures[:, 0].min()),
                              float(truth.temperatures[:, 0].max())),
            "T2_range_K": (float(truth.temperatures[:, cold].min()),
                           float(truth.temperatures[:, cold].max())),
            "Q2_total_range_W": (float(truth.oracle_lift_w.min()), float(truth.oracle_lift_w.max())),
            "delta_Q_range_W": (float(truth.memory_lift_w.min()), float(truth.memory_lift_w.max())),
            "plateau_windows": windows}


def _truth_scores(truth, curve, witness):
    q, sd = (np.asarray(curve[k], dtype=float) for k in ("delta_w", "sd_w"))
    oracle = truth.memory_from_derivative_w
    usable = np.isfinite(sd) & (sd >= 0.0)
    signal = np.abs(oracle) >= SIGNAL_FLOOR_W
    covered = usable & (np.abs(q-oracle) <= CONF90*sd)
    return {"true_delta_rms_W": _rmse(oracle), "delta_rmse_to_truth_W": _rmse(q-oracle),
            "delta_rmse_to_heldout_witness_W": _rmse(q-witness),
            "witness_standardized_rmse": _rmse((q-witness)/FLUX_SIGMA_W),
            "n_total": len(q), "n_signal": int(signal.sum()), "n_banded": int(usable.sum()),
            "n_covered": int(covered.sum()), "n_signal_banded": int((usable & signal).sum()),
            "n_signal_covered": int((covered & signal).sum()),
            "pointwise_cover_fraction": float(covered.sum()/usable.sum()) if usable.any() else None,
            "signal_pointwise_cover_fraction": (float((covered & signal).sum()/(usable & signal).sum())
                                                if (usable & signal).any() else None)}


def _fit_cell(core, args, variant, architecture, schedule, obs_c1, obs_c2):
    n_cu = 4 if variant.case == "O5" else 1
    mass = INDEPENDENT_C1_MASS_KG if variant.mass_mode == "weighed" else C1_MASS_KG

    def experiment(program, m, obs=None, *, n=n_cu, hd=0.5, sensors=variant.indices):
        model = _model(core.UdeCoupledModel, program, architecture, args.width, args.depth,
                       n_cu=n, mass=m, aspect=hd)
        return _set_experiment(model, core.UdeExperiment, program, m, sensors, variant.sigma_k, obs)

    c1 = experiment(schedule, mass, obs_c1)
    fit = core.fit_ude_map(c1, enable_ude=architecture != "static", sigma_phi=variant.phi_sigma,
                           fit_object=(variant.mass_mode == "inferred", True, False, True),
                           object_sigma=OBJECT_SIGMA, starts=args.starts, seed=args.seed,
                           maxiter=args.maxiter, tau_median_s=TAU_MEDIAN_S[architecture], **FIT)
    train = fit.predict(c1, band=False, transfer_mass=False)
    c2 = experiment(C2, args.c2_mass)
    forecast = fit.predict(c2, band=architecture != "static", transfer_mass=True)
    t, q, sd = _pred_arrays(forecast)
    return {"schema_version": 1, "variant": asdict(variant), "architecture": architecture,
            "fit": _fit_summary(fit), "blind": _score(variant, architecture, forecast, obs_c2,
                                                       train, obs_c1, fit),
            "c1_prediction_k": np.asarray(train.temperatures_k),
            "c1_delta_w": np.asarray(train.delta_q_w),
            "c2_prediction": {"temperatures_k": t, "delta_w": q,
                              "sd_w": np.full_like(q, np.nan) if architecture == "static" else sd}}


def _geometry_key(mass, aspect):
    return f"m={mass:g},H/D={aspect:g}"


def _geometry_cell(core, args, variant, arch, cell, checkpoint_dir):
    for mass, aspect in product(MASS_GRID, ASPECTS):
        key = _geometry_key(mass, aspect)
        path = checkpoint_dir/f"{variant.name}--{arch}--{mass:g}-{aspect:g}.json"
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["geometry"] != key:
                raise ValueError(f"geometry checkpoint does not match protocol: {path}")
        else:
            model = _model(core.UdeCoupledModel, C2, arch, args.width, args.depth,
                           n_cu=4, mass=mass, aspect=aspect)
            expt = _set_experiment(model, core.UdeExperiment, C2, mass, (0, 4), variant.sigma_k)
            fit = cell["fit"]
            active = arch != "static"
            frozen = core.UdeFit.frozen(model, fit["object_parameters"], fit["static_coefficients"],
                                        fit["phi"], np.log(fit["tau_s"]), enable_ude=active)
            try:
                result = frozen.predict(expt, band=False, transfer_mass=True)
                record = {"geometry": key, "temperatures_k": result.temperatures_k, "error": None}
            except ValueError as exc:
                if str(exc) != "frozen prediction failed":
                    raise
                record = {"geometry": key, "temperatures_k": None, "error": str(exc)}
            _write_json(path, record)
        yield key, record


def _geometry_rows(geometries):

    before_shelf = C2.times < C2.shelves_start_s
    names = (*CASES, "O4_inferred")
    for mass, aspect in product(MASS_GRID, ASPECTS):
        key = _geometry_key(mass, aspect)
        d, h, area = _cylinder(mass, aspect)
        for name in names:
            curves = {arch: geometries[name, arch][key] for arch in ARCHITECTURES
                      if (name, arch) in geometries}
            for a, b in combinations(curves, 2):
                common = {"variant": name, "geometry": key, "mass_kg": mass, "H_D": aspect,
                          "density_kg_m3": COPPER_DENSITY_KG_M3, "diameter_m": d, "height_m": h,
                          "area_m2": area, "model_a": a, "model_b": b, "n_times": len(C2.times),
                          "duration_s": C2.stop_s, "error_a": curves[a]["error"],
                          "error_b": curves[b]["error"]}
                if common["error_a"] or common["error_b"]:
                    yield {**common, **dict.fromkeys(("AR1_L2", "n_10_to_60_K_times", "max_axial_delta_K",
                          "max_axial_delta_10_to_60_K", "cooldown_to_10K_s", "cold_for_shelves",
                          "max_axial_delta_shelves_K", "shelves_gradient_eligible"))}
                    continue
                ta, tb = (np.asarray(curves[key]["temperatures_k"], dtype=float) for key in (a, b))
                grad = np.maximum(np.ptp(ta[:, :4], axis=1), np.ptp(tb[:, :4], axis=1))
                cold = np.maximum(ta[:, :4].max(axis=1), tb[:, :4].max(axis=1))
                # First observed 30 s run of <=10 K before shelves, if reached.
                eligible = (cold <= COOLED_BELOW_K) & before_shelf
                runs = np.flatnonzero(np.convolve(eligible.astype(int), np.ones(3, dtype=int),
                                                  mode="valid") == 3)
                lift_window = (np.minimum(ta[:, -1], tb[:, -1]) >= 10) & (
                    np.maximum(ta[:, -1], tb[:, -1]) <= 60)
                z = _whiten(ta[:, [0, -1]] - tb[:, [0, -1]], BASE_SIGMA_K)
                yield {**common, "AR1_L2": float(np.linalg.norm(z)),
                       "n_10_to_60_K_times": int(lift_window.sum()),
                       "max_axial_delta_K": float(grad.max()),
                       "max_axial_delta_10_to_60_K": float(grad[lift_window].max()) if lift_window.any() else None,
                       "cooldown_to_10K_s": float(C2.times[runs[0]]) if len(runs) else None,
                       "cold_for_shelves": bool(eligible[before_shelf][-3:].all()),
                       "max_axial_delta_shelves_K": float(grad[C2.plateau].max()),
                       "shelves_gradient_eligible": bool(grad[C2.plateau].max() <= GRADIENT_CRITERION_K)}


def _design_contrast(geometries, seed):
    """Independent geometry observations, scored only after freezing C1 fits."""
    for mass, aspect in product(MASS_GRID, ASPECTS):
        key = _geometry_key(mass, aspect)
        scores = {}
        fronts = np.asarray(C2.heater)[1:, 0]
        # Report early axial response to upward test pulses, separate from cooldown gradient.
        step_mask = np.any((C2.times[:, None] >= fronts) & (C2.times[:, None] <= fronts+60), axis=1)
        accepted = []
        for label in ("O2", "O4"):
            truth = _simulate(label, C2, mass, copper_nodes=4, aspect=aspect)
            rng = np.random.default_rng(np.random.SeedSequence([seed, CASES.index(label), 4]))
            target = truth.temperatures[:, [0, 4]].copy()
            innovations = rng.standard_normal(target.shape)
            innovations[0] *= BASE_SIGMA_K
            for i in range(1, len(innovations)):
                innovations[i] = RHO*innovations[i-1] + BASE_SIGMA_K*np.sqrt(1-RHO**2)*innovations[i]
            target += innovations
            accepted.append(truth.temperatures)
            for arch in ("static", "linear_lag", "ude_1d", "ude_2d"):
                record = geometries.get((label, arch), {}).get(key, {})
                temp = record.get("temperatures_k")
                if temp is not None:
                    scores[label, arch] = _rmse((np.asarray(temp)[:, [0, 4]]-target)[~C2.plateau])
        a = np.stack(accepted)
        copper = a[:, :, :4]
        peak = np.max(np.ptp(copper, axis=2), axis=0)
        ready = (np.max(copper, axis=(0, 2)) <= COOLED_BELOW_K) & (C2.times < C2.shelves_start_s)
        hit = np.flatnonzero(np.convolve(ready.astype(int), np.ones(3, dtype=int), mode="valid") == 3)
        d, h, _ = _cylinder(mass, aspect)
        for arch in ARCHITECTURES if geometries else ("oracle_only",):
            o2, o4 = scores.get(("O2", arch)), scores.get(("O4", arch))
            if o2 is None and o4 is None and geometries:
                continue
            yield {"mass_kg": mass, "H_D": aspect, "architecture": arch,
                   "diameter_mm": 1000*d, "height_mm": 1000*h, "O2_C2_RMSE_K": o2,
                   "O4_C2_RMSE_K": o4, "O4_minus_O2_RMSE_K": o4-o2 if o2 is not None and o4 is not None else None,
                   "cooldown_to_10K_s": float(C2.times[hit[0]]) if hit.size else None,
                   "cold_for_shelves": bool(ready[C2.times < C2.shelves_start_s][-3:].all()),
                   "max_step_axial_delta_K": float(peak[step_mask].max()),
                   "max_axial_delta_shelves_K": float(peak[C2.plateau].max()),
                   "n_transient_times": int(np.count_nonzero(~C2.plateau))}


def _comparison_rows(cells):
    for (name, arch), cell in cells.items():
        row = dict(cell["blind"])
        static = cells.get((name, "static"))
        base = static["blind"]["C2_AR1_RMSE"] if static else None
        gain = 1 - row["C2_AR1_RMSE"]/base if base else None
        resolved_fraction = row["n_resolved"]/row["n_times"]
        # A predictive improvement is not identification; independent flux is audited later.
        row.update(AR1_gain_over_static=gain, resolved_fraction=resolved_fraction,
                   predictive_gain_pass=bool(gain is not None and gain >= GAIN_FRACTION),
                   nonzero_resolved=bool(row["C2_delta_RMS_W"] >= SIGNAL_FLOOR_W and
                                         resolved_fraction >= RESOLVED_MIN_FRACTION))
        yield row


def _audit(out, variants, truths, cells, seed):
    audit = {"oracle_solver": ORACLE, "blind_evaluation_sha256": _sha(out/"blind_evaluation.json"),
             "lid_mass_kg": LID_MASS_KG, "lid_contact_W_K": LID_CONTACT_W_K, "variants": {}}
    witnesses, flux_rows = {}, []
    truth_dir = out/"truth"
    truth_dir.mkdir(exist_ok=True)
    for variant in variants:
        name, label = variant.name, variant.case
        t1, t2 = truths[name]
        _write_csv(truth_dir/f"{name}--C1.csv", _truth_rows(label, "C1", C1_SCHEDULES[variant.program], t1))
        if label not in witnesses:
            _write_csv(truth_dir/f"{label}--C2.csv", _truth_rows(label, "C2", C2, t2))
            rng = np.random.default_rng(np.random.SeedSequence([seed, CASES.index(label), 3]))
            # Separate synthetic witness of incremental lift, never supplied to MAP or blind score.
            witness = t2.memory_lift_w + rng.normal(0.0, FLUX_SIGMA_W, len(C2.times))
            witnesses[label] = witness
            flux_rows.extend({"case": label, "t_s": time, "delta_Q_direct_W": t2.memory_lift_w[i],
                              "delta_Q_derivative_W": t2.memory_from_derivative_w[i],
                              "delta_Q_witness_W": witness[i], "witness_sigma_W": FLUX_SIGMA_W}
                             for i, time in enumerate(C2.times))
        validated = {arch: _truth_scores(t2, cells[name, arch]["c2_prediction"], witnesses[label])
                     for arch in ARCHITECTURES if (name, arch) in cells}
        if "static" in validated:
            base = validated["static"]["delta_rmse_to_heldout_witness_W"]
            for record in validated.values():
                record["witness_gain_over_static"] = 1 - record["delta_rmse_to_heldout_witness_W"]/base
        audit["variants"][name] = {"mechanism": asdict(TRUTH_CASES[label]),
                                  "C1": _audit_one(label, C1_SCHEDULES[variant.program], t1),
                                  "C2": _audit_one(label, C2, t2),
                                  "C2_flux_validation": validated}
    _write_csv(out/"independent_flux.csv", flux_rows)
    _write_json(out/"truth_audit.json", audit)
    return audit


def _detector_rows(core, args, variants, truths, cells):
    for variant in variants:
        name, label = variant.name, variant.case
        static = cells.get((name, "static"))
        if static is None:
            continue
        t1, t2 = truths[name]
        obs1 = _observe(t1, args.seed, variant, 1)
        obs2 = _observe(t2, args.seed, variant, 2)
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, CASES.index(label), 3]))
        witness = t2.memory_lift_w + rng.normal(0., FLUX_SIGMA_W, len(C2.times))
        model = _model(core.UdeCoupledModel, C2, "static", args.width, args.depth,
                       n_cu=4 if label == "O5" else 1, mass=args.c2_mass)
        c2 = _set_experiment(model, core.UdeExperiment, C2, args.c2_mass, variant.indices,
                             variant.sigma_k, obs2, witness)
        reference = core.UdeFit.frozen(model, c2.object_parameters, np.zeros(2), [], [], enable_ude=False)

        def prediction(cell):
            curve = cell["c2_prediction"]
            q = np.asarray(curve["delta_w"], dtype=float)
            uncertainty = np.asarray(curve["sd_w"], dtype=float)
            if cell["architecture"] == "static":
                uncertainty = np.zeros_like(q)
            return core.UdePrediction(np.asarray(curve["temperatures_k"]), q, uncertainty)

        baseline_pred = prediction(static)
        base1 = _rmse(np.asarray(static["c1_prediction_k"])[:, variant.indices]-obs1)
        transition = ~C2.plateau
        for arch in ARCHITECTURES:
            cell = cells.get((name, arch))
            if cell is None:
                continue
            train = _rmse(np.asarray(cell["c1_prediction_k"])[:, variant.indices] - obs1)
            transfer = core.evaluate_ude_transfer(
                reference, reference, c2, gain_fraction=GAIN_FRACTION, signal_floor_w=SIGNAL_FLOOR_W,
                resolved_fraction=RESOLVED_MIN_FRACTION, training_gain_fraction=1-train/base1,
                prediction=prediction(cell), baseline_prediction=baseline_pred,
            )
            validated = _truth_scores(t2, cell["c2_prediction"], witness)
            delta = np.asarray(cell["c2_prediction"]["delta_w"], dtype=float)
            yield {"variant": name, "case": label, "architecture": arch, **asdict(transfer),
                   "C1_RMSE_K": train, "C1_static_RMSE_K": base1,
                   "C1_delta_RMS_W": _rmse(cell["c1_delta_w"]),
                   "n_transient_times": int(transition.sum()),
                   "C2_transient_true_delta_RMS_W": _rmse(t2.memory_lift_w[transition]),
                   "C2_transient_delta_RMSE_to_truth_W": _rmse((delta-t2.memory_lift_w)[transition]),
                   "C2_full_true_delta_RMS_W": _rmse(t2.memory_lift_w),
                   "C2_full_delta_RMSE_to_truth_W": validated["delta_rmse_to_truth_W"],
                   "C2_signal_n": validated["n_signal"],
                   "C2_signal_covered_n": validated["n_signal_covered"]}


def _o5_common_sensors(cells, truths, seed):
    """Use exactly the same two held-out channels for both O5 sensor choices."""
    if "O5" not in truths:
        return
    observed = _observe(truths["O5"][1], seed, Variant("O5", "O5"), 2)
    valid = ~C2.plateau
    for arch in ARCHITECTURES:
        for name in ("O5", "O5_three"):
            cell = cells.get((name, arch))
            if cell is None:
                continue
            curve = cell["c2_prediction"]
            error = (np.asarray(curve["temperatures_k"])[:, [0, 4]] - observed)[valid]
            yield {"variant": name, "architecture": arch, "n_Cu_training_sensors": cell["variant"]["sensor_count"],
                   "n_C2_scored_channels": 2, "n_transient_times": int(valid.sum()),
                   "C2_common_RMSE_K": _rmse(error),
                   "C2_delta_RMS_W": _rmse(np.asarray(curve["delta_w"])[valid]),
                   "C1_delta_RMS_W": _rmse(cell["c1_delta_w"])}


def _figure_backend():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300})
    return plt


def _save_figure(plt, fig, out, name):
    for extension in ("pdf", "png"):
        path = out / f"{name}.{extension}"
        if path.exists():
            continue
        metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else None
        with tempfile.NamedTemporaryFile(dir=out, suffix=f".{extension}", delete=False) as handle:
            fig.savefig(handle, format=extension, metadata=metadata)
        os.link(handle.name, path)
        Path(handle.name).unlink()
    plt.close(fig)


def _plot_oracle_geometry(out, rows):
    plt = _figure_backend()
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.8), layout="constrained")
    fields = (("cooldown_to_10K_s", "Время до 10 К, мин", 1/60),
              ("max_step_axial_delta_K", "Перепад после фронта, К", 1.),
              ("max_axial_delta_shelves_K", "Перепад на полке, К", 1.))
    for ax, (field, label, factor) in zip(axes, fields, strict=True):
        for aspect, style, color in zip(ASPECTS, ("o-", "s--"), ("#0072B2", "#D55E00"), strict=True):
            rs = [r for r in rows if r["H_D"] == aspect]
            ax.plot([r["mass_kg"] for r in rs], [np.nan if r[field] is None else r[field]*factor for r in rs],
                    style, color=color, lw=1, ms=4, label=f"H/D = {aspect:g}")
        ax.set(xlabel="Масса меди, кг", ylabel=label, xticks=MASS_GRID)
        ax.set_ylim(bottom=0.)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    _save_figure(plt, fig, out, "05_c2_monolith_feasibility")


def _plots(out, truths, cells, design):
    plt = _figure_backend()
    colors = ("#666666", "#D55E00", "#0072B2", "#009E73")
    names = ("Статика", "Линейный лаг", "UDE, 1 состояние", "UDE, 2 состояния")
    styles = (":", "--", "-", "-.")
    labels = [label for label in CASES if label in truths]
    def save(fig, name):
        _save_figure(plt, fig, out, name)

    t_min = C2.times / 60.0
    scope = min(95, C2.shelves_start_s/60)
    fig, axes = plt.subplots(3, 2, figsize=(6.75, 5.8), sharex=True, sharey=True, layout="constrained")
    for ax, label in zip(axes.flat, CASES, strict=True):
        if label not in labels:
            ax.set_visible(False)
            continue
        ax.axhline(0, lw=0.5, color="0.7")
        ax.plot(t_min, truths[label][1].memory_from_derivative_w, color="#222222", lw=1.3,
                label="Эталон ΔQ")
        for i in (1, 2, 3):
            cell = cells.get((label, ARCHITECTURES[i]))
            if not cell:
                continue
            curve = cell["c2_prediction"]
            q, sd = (np.asarray(curve[key], dtype=float) for key in ("delta_w", "sd_w"))
            ax.plot(t_min, q, color=colors[i], ls=styles[i], lw=0.9, label=names[i])
            if i in (2, 3):
                ax.fill_between(t_min, q-CONF90*sd, q+CONF90*sd, color=colors[i],
                                alpha=.17 if i == 2 else .11, label=f"90 % поточечно: UDE-{i-1}D")
        ax.set_xlim(0, scope)
        ax.text(.96, .93, label, transform=ax.transAxes, ha="right", va="top")
        ax.tick_params(labelbottom=True)
    handles = {}
    for ax in axes.flat:
        h, names_here = ax.get_legend_handles_labels()
        handles.update(zip(names_here, h, strict=True))
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="outside upper center", ncol=3, frameon=False, fontsize=7)
        fig.supxlabel("Время C2, мин (показано охлаждение)")
        fig.supylabel("Поправка холодопроизводительности ΔQ, Вт")
        save(fig, "01_ude_opponents_recovery")
    else:
        plt.close(fig)

    def grouped(ax, keys, tick, field, ylabel):
        x = np.arange(len(keys))
        for i, arch in enumerate(ARCHITECTURES):
            def value(key, method=arch):
                cell = cells.get((key, method))
                if cell is None:
                    return np.nan
                if field == "C1_delta_RMS_W":
                    return _rmse(cell["c1_delta_w"])
                if field == "C2_flux_RMSE_W":
                    mask = ~C2.plateau
                    return _rmse((np.asarray(cell["c2_prediction"]["delta_w"]) -
                                 truths[key][1].memory_from_derivative_w)[mask])
                return cell["blind"][field]

            values = np.array([value(k) for k in keys])
            good = np.isfinite(values)
            if not np.any(good):
                continue
            ax.bar(x[good]+(i-1.5)*.19, values[good], .17, label=names[i], color=colors[i],
                   hatch=("", "//", "", "..")[i], edgecolor="0.2", linewidth=.35)
        ax.set(xticks=x, xticklabels=tick, ylabel=ylabel, ylim=(0, None))

    fig, ax = plt.subplots(figsize=(6.75, 3.4), layout="constrained")
    keys = labels + (["O5_three"] if "O5_three" in truths else [])
    if keys:
        grouped(ax, keys, ["O5: 3 датч." if k == "O5_three" else k for k in keys],
                "C2_AR1_RMSE", "СКО C2 после учёта AR(1), безразм.")
        ymin = min(bar.get_height() for bar in ax.patches)
        ymax = max(bar.get_height() for bar in ax.patches)
        if ymin > 0 and ymax > 10*ymin:
            ax.set(yscale="log", ylim=(0.8*ymin, 1.3*ymax))
            ax.axhline(1., lw=.6, color=".5", zorder=0)
        ax.set_xlabel("Сценарий; O5 без метки: один датчик меди")
        ax.legend(ncol=2, frameon=False, fontsize=7)
        ax.margins(y=.34)
        save(fig, "02_linear_vs_ude1d_vs_ude2d")
    else:
        plt.close(fig)

    if any(key in truths for key in ("O4", "O4_inferred", "O4_weighed")):
        fig, (left, middle, right) = plt.subplots(1, 3, figsize=(6.75, 3.1), layout="constrained")
        keys = [k for k in ("O4", "O4_inferred", "O4_weighed") if k in truths]
        mass_labels = {"O4": "Паспорт", "O4_inferred": "Оценка", "O4_weighed": "Весы"}
        ticks = [mass_labels[k] for k in keys]
        grouped(left, keys, ticks, "C1_delta_RMS_W", "RMS поправки на C1, Вт")
        grouped(middle, keys, ticks, "C2_AR1_RMSE", "СКО C2 в единицах шума")
        for i, arch in enumerate(ARCHITECTURES):
            x = [j+(i-1.5)*0.12 for j,k in enumerate(keys) if (k,arch) in cells]
            y = [cells[k,arch]["blind"]["C1_mass_fit_kg"] for k in keys if (k,arch) in cells]
            right.scatter(x, y, color=colors[i], marker=("o", "s", "^", "D")[i], s=18)
        right.axhspan(INDEPENDENT_C1_MASS_KG-CONF90*INDEPENDENT_C1_MASS_SD_KG,
                      INDEPENDENT_C1_MASS_KG+CONF90*INDEPENDENT_C1_MASS_SD_KG, color=".5", alpha=.2,
                      label="Взвешивание: 90 %")
        right.set(xticks=np.arange(len(keys)), xticklabels=ticks, ylabel="Масса меди C1, кг")
        right.legend(frameon=False, fontsize=7)
        fig.legend(*left.get_legend_handles_labels(), loc="outside upper center", ncol=2,
                   frameon=False, fontsize=7)
        fig.supxlabel("Указание массы в C1; в C2 всегда паспортная масса")
        save(fig, "03_confounding_mass_60g_vs_c2")

    if any(key.startswith(("O1_", "O2_")) for key in truths):
        fig, axes = plt.subplots(2, 2, figsize=(6.75, 4.35), sharex="col", sharey="row", layout="constrained")
        for i, label in enumerate(("O1", "O2")):
            keys = [k for k in (f"{label}_cooldown", f"{label}_steps", label) if k in truths]
            ticks = ["Охлаждение" if k.endswith("cooldown") else
                     "4 фронта" if k.endswith("steps") else "Ступени\nи полки" for k in keys]
            for ax, (field, y) in zip(axes[:, i], (("C2_AR1_RMSE", "СКО T на C2, ед. шума"),
                    ("C2_flux_RMSE_W", "СКО ΔQ на C2, Вт")), strict=True):
                grouped(ax, keys, ticks, field, y if i == 0 else None)
                ax.text(.97, .97, label, transform=ax.transAxes, ha="right", va="top")
        for row in axes:
            peak = max((bar.get_height() for ax in row for bar in ax.patches), default=0.)
            if peak > 0:
                row[0].set_ylim(0, peak*1.17)
        handles = {}
        for ax in axes.flat:
            h, names_here = ax.get_legend_handles_labels()
            handles.update(zip(names_here, h, strict=True))
        fig.legend(handles.values(), handles.keys(), loc="outside upper center", ncol=2,
                   frameon=False, fontsize=7)
        fig.supxlabel("Программа возбуждения C1")
        save(fig, "04_protocol_ablation_plateaus")

    if design:
        fig, axes = plt.subplots(1, 3, figsize=(6.75, 3.1), layout="constrained")
        rows = [r for r in design if r["architecture"] == "ude_1d"]
        if not rows:
            rows = [r for r in design if r["architecture"] == design[0]["architecture"]]
        for i, hd in enumerate(ASPECTS):
            rs = [r for r in rows if r["H_D"] == hd]
            x = [r["mass_kg"] for r in rs]
            for ax, field in zip(axes, ("O4_minus_O2_RMSE_K", "max_step_axial_delta_K", "cooldown_to_10K_s"),
                                 strict=True):
                vals = [np.nan if r[field] is None else r[field]/(60 if field.endswith("_s") else 1)
                        for r in rs]
                ax.plot(x, vals, ("o-", "s--")[i], color=colors[i+1], lw=1, ms=3, label=f"H/D = {hd:g}")
                for xi, y, row in zip(x, vals, rs, strict=True):
                    if np.isfinite(y) and not (row["cold_for_shelves"] and
                                               row["max_axial_delta_shelves_K"] <= GRADIENT_CRITERION_K):
                        ax.plot(xi, y, marker="x", color="0.1", ms=5)
                    elif not np.isfinite(y):
                        ax.annotate("не достигнуто", (xi, .025), xycoords=("data", "axes fraction"),
                                    ha="center", rotation=90, fontsize=6)
        for ax, ylabel in zip(axes, ("Разность СКО O4 − O2, К", "Перепад после фронта, К",
                                     "Время до 10 К, мин"), strict=True):
            ax.set(xlabel="Масса меди, кг", ylabel=ylabel, xticks=MASS_GRID)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2,
                   frameon=False, fontsize=7)
        save(fig, "05_c2_monolith_mass_design")


def _snapshot_checkpoints(args, root):
    """Audit finished cells without writing to a live campaign or changing its verdicts."""
    sources = [path.resolve() for path in args.snapshot_checkpoints]
    if any(path.parent != root or not (path/"protocol.json").is_file() for path in sources):
        raise ValueError("snapshot inputs must be campaign run directories under the output root")
    protocols = [json.loads((path/"protocol.json").read_bytes()) for path in sources]
    keys = ("seed", "starts", "maxiter", "C2_main_passport_mass_kg", "width", "depth",
            "transfer_thresholds", "solver", "C2_max_steps", "C1", "C2", "noise_rho")
    if not args.snapshot_cross_revision:
        keys += ("source_sha256",)
    for key in keys:
        if any(p[key] != protocols[0][key] for p in protocols[1:]):
            raise ValueError(f"cannot mix checkpoints across different {key}")
    if args.snapshot_cross_revision:
        reference = protocols[0]["source_sha256"]
        local = {"python/src/cvtl_v2/ude.py", "python/src/cvtl_v2/run_ude_study.py"}
        if any({k: v for k, v in p["source_sha256"].items() if k not in local} !=
               {k: v for k, v in reference.items() if k not in local} for p in protocols[1:]):
            raise ValueError("cross-revision snapshot requires identical materials, lock and thermal model")
    out = Path(tempfile.mkdtemp(prefix="snapshot-", dir=root))
    plots = out/"figures"
    plots.mkdir()
    cells, inventory = {}, {}
    for path in sources:
        inventory[f"{path.name}/protocol.json"] = _sha(path/"protocol.json")
        for f in sorted((path/"cells").glob("*.json")):
            rec = json.loads(f.read_bytes())
            key = rec["variant"]["name"], rec["architecture"]
            if key in cells and cells[key] != rec:
                # The first listed run is authoritative for duplicate cells. A
                # cross-revision snapshot records the handling for provenance.
                if not args.snapshot_cross_revision:
                    raise ValueError(f"conflicting checkpoints for {key}")
                continue
            cells[key] = rec
            inventory[f"{path.name}/cells/{f.name}"] = _sha(f)
    if not cells:
        raise ValueError("no completed checkpoint to audit")
    variants = {key[0]: Variant(**cell["variant"]) for key, cell in cells.items()}
    args.seed = protocols[0]["seed"]
    args.width = protocols[0]["width"]
    args.depth = protocols[0]["depth"]
    args.c2_mass = protocols[0]["C2_main_passport_mass_kg"]
    truths = {name: (_simulate(v.case, C1_SCHEDULES[v.program], TRUTH_CASES[v.case].c1_mass_kg),
                     _simulate(v.case, C2, args.c2_mass)) for name, v in variants.items()}
    # Score the immutable temperature checkpoint first, then open the separate flux witness.
    from . import ude

    _write_csv(out/"transfer.csv", _comparison_rows(cells))
    _write_json(out/"blind_evaluation.json", {"complete_campaign": False, "input_sha256": inventory,
        "cross_revision": args.snapshot_cross_revision, "duplicate_precedence": "first source",
        "source_order": [p.name for p in sources]})
    _write_csv(out/"detector.csv", _detector_rows(ude, args, variants.values(), truths, cells))
    _write_csv(out/"o5_common_sensors.csv", _o5_common_sensors(cells, truths, args.seed))
    if not args.no_plots:
        _plots(plots, truths, cells, [])
    _write_json(out/"manifest.json", {"files_sha256": {str(p.relative_to(out)): _sha(p)
        for p in sorted(out.rglob("*")) if p.is_file()}})
    print(f"Snapshot: {len(cells)} completed fit cells in {out}", flush=True)
    return 0


def main(argv=None):
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=CASES, choices=CASES)
    parser.add_argument("--architectures", nargs="+", default=ARCHITECTURES, choices=ARCHITECTURES)
    parser.add_argument("--c2-mass", type=float, default=2.0, choices=(0.5, 2.0, 3.0))
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--starts", type=int, default=2)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--main-only", action="store_true", help="debug: skip ablations and geometry")
    parser.add_argument("--variants", nargs="+", help="run a subset of named protocol variants")
    parser.add_argument("--no-plots", action="store_true", help="debug: only numeric output")
    parser.add_argument("--resume", type=Path, help="resume an existing run with identical fit options")
    parser.add_argument("--design-oracle-only", action="store_true", help="compare geometric feasibility without fitting")
    parser.add_argument("--snapshot-checkpoints", type=Path, nargs="+",
                        help="report completed checkpoints from matching runs, explicitly incomplete")
    parser.add_argument("--snapshot-cross-revision", action="store_true",
                        help="combine matched protocols across implementation revisions, recording source hashes")
    parser.add_argument("--output-root", type=Path, default=OUTPUT,
                        help="campaign root (for an isolated checkout of CVTL)")
    args = parser.parse_args(argv)
    if (len(args.cases) != len(set(args.cases)) or len(args.architectures) != len(set(args.architectures))
            or min(args.starts, args.maxiter, args.width, args.depth) < 1 or args.seed < 0):
        parser.error("cases and architectures must be unique; fit controls positive and seed nonnegative")

    from . import ude

    root = args.output_root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    if args.snapshot_checkpoints:
        return _snapshot_checkpoints(args, root)
    out = args.resume.resolve() if args.resume is not None else Path(tempfile.mkdtemp(prefix="run-", dir=root))
    if args.resume is not None and (out.parent != root or not (out/"protocol.json").is_file()):
        parser.error("--resume must name an existing campaign run under the output root")
    print(f"Offline UDE campaign output: {out}", flush=True)
    if args.design_oracle_only:
        _write_json(out/"protocol.json", _protocol(args) | {"design_oracle_only": True})
        rows = list(_design_contrast({}, args.seed))
        _write_csv(out/"mass_contrast.csv", rows)
        if not args.no_plots:
            figures = out/"figures"
            figures.mkdir(exist_ok=True)
            _plot_oracle_geometry(figures, rows)
        _write_json(out/"manifest.json", {"elapsed_s_this_invocation": time.perf_counter()-start,
            "files_sha256": {str(p.relative_to(out)): _sha(p)
                             for p in sorted(out.rglob("*")) if p.is_file()}})
        return 0
    _write_json(out/"protocol.json", _protocol(args))
    checkpoint_dir, obs_dir = out/"cells", out/"observations"
    checkpoint_dir.mkdir(exist_ok=True)
    obs_dir.mkdir(exist_ok=True)
    variants = _selected_variants(args)
    truths, cells = {}, {}
    for variant in variants:
        name, label = variant.name, variant.case
        schedule = C1_SCHEDULES[variant.program]
        t1 = _simulate(label, schedule, TRUTH_CASES[label].c1_mass_kg)
        t2 = _simulate(label, C2, args.c2_mass)
        truths[name] = t1, t2
        obs_c1, obs_c2 = (_observe(truth, args.seed, variant, phase)
                          for phase, truth in enumerate((t1, t2), 1))
        for phase, program, obs in (("C1", schedule, obs_c1), ("C2", C2, obs_c2)):
            _write_csv(obs_dir/f"{name}--{phase}.csv", _obs_rows(variant, phase, program, obs))
        for arch in args.architectures:
            path = checkpoint_dir/f"{name}--{arch}.json"
            if path.is_file():
                cell = json.loads(path.read_text(encoding="utf-8"))
                if cell["variant"] != _jsonable(asdict(variant)) or cell["architecture"] != arch:
                    raise ValueError(f"checkpoint does not match campaign protocol: {path}")
            else:
                print(f"{name}/{arch}: fit C1 and freeze C2 predictions", flush=True)
                cell = _fit_cell(ude, args, variant, arch, schedule, obs_c1, obs_c2)
                _write_json(path, cell)
                cell = _jsonable(cell)
            cells[name, arch] = cell

    geometry_dir = out/"geometry_cells"
    geometries = {}
    if not args.main_only:
        geometry_dir.mkdir(exist_ok=True)
        for variant in variants:
            if variant.name not in {"O2", "O4"}:
                continue
            for arch in args.architectures:
                key = variant.name, arch
                geometries[key] = dict(_geometry_cell(ude, args, variant, arch, cells[key], geometry_dir))
    design = list(_geometry_rows(geometries))
    rows = list(_comparison_rows(cells))
    _write_csv(out/"mass_design.csv", design)
    _write_csv(out/"transfer.csv", rows)
    _write_csv(out/"c2_predictions.csv", _pred_rows(cells))
    inputs = [out/"protocol.json", *checkpoint_dir.glob("*.json"), *obs_dir.glob("*.csv"),
              *geometry_dir.glob("*.json")]
    _write_json(out/"blind_evaluation.json", {"cells": rows, "input_sha256": {
        str(p.relative_to(out)): _sha(p) for p in sorted(inputs)}})
    audit = _audit(out, variants, truths, cells, args.seed)
    _write_csv(out/"detector.csv", _detector_rows(ude, args, variants, truths, cells))
    _write_csv(out/"o5_common_sensors.csv", _o5_common_sensors(cells, truths, args.seed))
    contrast = list(_design_contrast(geometries, args.seed)) if geometries else []
    _write_csv(out/"mass_contrast.csv", contrast)
    if not args.no_plots:
        figures = out/"figures"
        figures.mkdir(exist_ok=True)
        _plots(figures, truths, cells, contrast)
        if (set(args.cases) == set(CASES) and set(args.architectures) == set(ARCHITECTURES)
                and not args.main_only and args.variants is None):
            published = root/"figures"
            published.mkdir(exist_ok=True)
            for figure in figures.iterdir():
                if not (published/figure.name).exists():
                    os.link(figure, published/figure.name)
    manifest = out/"manifest.json"
    if not manifest.exists():
        _write_json(manifest, {"elapsed_s_this_invocation": time.perf_counter()-start,
                              "files_sha256": {str(p.relative_to(out)): _sha(p)
                                               for p in sorted(out.rglob("*")) if p.is_file()}})
    violations = [f"{case}/{run}" for case, entry in audit["variants"].items() for run in ("C1", "C2")
                  if not entry[run]["within_balance_tolerance"] or
                  entry[run]["plateaus_within_storage_tolerance"] is False or
                  entry[run]["plateaus_within_equilibrium_tolerance"] is False]
    if violations:
        print(f"Truth audit failed for {', '.join(violations)}; see {out/'truth_audit.json'}",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
