"""Synthetic, temperature-coordinate checks of the offline coupled UDE."""

from dataclasses import dataclass, replace
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from cvtl_v2.materials import from_passport
from cvtl_v2.thermal import COUPLED_STAGE2, Link, Model, Signal
from cvtl_v2.ude import (
    UdeCoupledModel,
    UdeExperiment,
    UdeFit,
    _enthalpy_start,
    evaluate_ude_transfer,
    fit_ude_map,
    solve_ude,
)

CP_OBJ, CP_HEAD, HEAD_MASS = 4.0, 2.5, 0.8  # J/(kg K), J/(kg K), kg
B2 = 0.24  # W
TAU = 5.4  # s
LAG_GAIN_W = 1.15
PARAMETERS = (0.9, 0.7, 1.0, 0.13)  # kg, W/K, 1, W
TIGHT = {"rtol": 8e-12, "atol": 8e-13, "max_steps": 1024, "dt0": 0.07}
LINK_K = 1.6  # W/K; used only with two object nodes
FRACTIONS = (0.45, 0.55)


@dataclass(frozen=True)
class Schedule:
    heater: tuple[tuple[float, float], ...]
    stage1: tuple[tuple[float, float], ...]
    initial_k: tuple[float, ...]

    @property
    def end(self):
        return self.heater[-1][0]


TRAIN = Schedule(
    ((0.0, 0.30), (0.83, 3.20), (2.76, 0.15), (4.38, 1.20), (9.0, 0.20)),
    ((0.0, 50.0), (1.15, 62.0), (3.65, 48.0), (5.85, 54.0), (9.0, 46.0)),
    (13.7, 11.6),
)
C2 = Schedule(
    ((0.0, 0.12), (1.33, 2.1), (3.03, 0.10), (6.6, 0.45), (9.0, 0.10)),
    ((0.0, 52.0), (0.57, 61.0), (3.89, 46.0), (5.72, 53.0), (9.0, 48.0)),
    (14.4, 12.1),
)
BALANCE = Schedule(
    (*TRAIN.heater[:-1], (9.0, 0.20), (12.52, 2.8), (17.7, 0.0), (28.0, 0.6)),
    (*TRAIN.stage1[:-1], (9.0, 46.0), (13.81, 57.0), (20.37, 51.0), (28.0, 47.0)),
    TRAIN.initial_k,
)
WINDOWS = (
    (0.0, 1.15), (0.0, 2.76), (0.0, 3.65), (0.0, 5.85), (0.0, 28.0),
    (0.61, 1.0), (1.0, 1.47), (2.21, 3.19), (3.19, 3.98), (26.63, 28.0),
    (0.0, 6.0), (3.19, 9.19), (22.0, 28.0),
    (0.0, 12.0), (3.19, 15.19), (16.0, 28.0),
    (0.0, 24.0), (1.47, 25.47), (4.0, 28.0),
)


def _material(cp):
    return from_passport({"kind": "constant_cp", "cp_J_kg_K": cp, "T_min_K": 4, "T_max_K": 300})


def _eq(t1, _t2):
    return jnp.stack(((t1 - 50.0) / 8.0,))


def _eq2(t1, t2):
    return jnp.stack((jnp.sin(t1 / 19), (t2 - t1) / 300))


class _ConstantConductivity:
    t_min = 4.0
    conductivity_bounds = (4.0, 300.0)

    @staticmethod
    def conductivity_integral(temperature):
        return LINK_K * temperature

    @staticmethod
    def conductivity_difference(left, right):
        return LINK_K * (left - right)


def _model(schedule=TRAIN, *, d=1, width=3, equilibrium=_eq, static_features=None, **options):
    def held(knots):
        times, values = zip(*knots, strict=True)
        return Signal(times, values, previous=True)

    n_object = len(schedule.initial_k) - 1
    fractions = (1.0,) if n_object == 1 else FRACTIONS
    links = () if n_object == 1 else (Link(_ConstantConductivity(), 1.0),)
    thermal = Model(
        (_material(CP_OBJ),) * n_object, fractions, links, held(schedule.heater), COUPLED_STAGE2,
        stage2_material=_material(CP_HEAD), stage2_mass_kg=HEAD_MASS,
        stage1_k=held(schedule.stage1), stage2_background_w=B2,
        cooling_w=lambda t1, t2: 0.3 + 0.28 * (t2 - 10.0) + 0.06 * (t1 - 50.0),
    )
    if static_features is not None:
        options["static_features"] = static_features
    return UdeCoupledModel(thermal, d=d, width=width, equilibrium=equilibrium, **options)


def _phi(model):
    # Do not let a zero-initialized head make the equilibrium or gradient test vacuous.
    shape = model.initial_phi(seed=31).shape
    return jnp.asarray(np.random.default_rng(42).normal(0, 0.5, size=shape))


def _experiment(model, schedule, times, parameters=PARAMETERS, observed=None, **options):
    return UdeExperiment(
        model, schedule.initial_k, times, parameters, observed_k=observed,
        **(TIGHT | options),
    )


def _heater_overlap(schedule, a, b):
    # Independent integral of the schedule, also valid when b is exactly an OFF front.
    return sum(power * max(0.0, min(b, right) - max(a, left))
               for (left, power), (right, _) in pairwise(schedule.heater))


def _oracle(schedule, times, mass, correction, *, static_w=0.0):
    """DOP853 in K, analytic memory, quadratures for contact, static lift and lag."""
    heater = dict(schedule.heater)
    stage1 = dict(schedule.stage1)
    power, t1 = heater[0.0], stage1[0.0]
    z0 = (t1 - 50.0) / 8.0
    n_object = len(schedule.initial_k) - 1
    capacities = mass * CP_OBJ * np.asarray((1.0,) if n_object == 1 else FRACTIONS)
    head_capacity = HEAD_MASS * CP_HEAD
    state = np.array([*schedule.initial_k, 0.0, 0.0, 0.0])
    out = np.empty((len(times), state.size))
    out[0] = state
    for left, right in pairwise(sorted(heater.keys() | stage1.keys())):
        power, t1 = heater.get(left, power), stage1.get(left, t1)
        equilibrium = (t1 - 50.0) / 8.0

        def rhs(time, y, lag0, left_s, t1, equilibrium, power):
            head = y[n_object]
            lag = lag0 * np.exp(-(time - left_s) / TAU)
            contact = 0.7 * (y[n_object - 1] - head)
            static = 0.3 + 0.28 * (head - 10.0) + 0.06 * (t1 - 50.0) + static_w
            delta = correction(lag, equilibrium, t1, head)
            if n_object == 1:
                object_powers = (power + 0.13 - contact,)
            else:
                internal = LINK_K * (y[0] - y[1])
                object_powers = (power + 0.13 - internal, internal - contact)
            return (*np.divide(object_powers, capacities),
                    (contact + B2 - static - delta) / head_capacity, contact, static, delta)

        result = solve_ivp(rhs, (left, right), state, method="DOP853",
                           rtol=2e-13, atol=2e-14, dense_output=True,
                           args=(z0 - equilibrium, left, t1, equilibrium, power))
        assert result.success, result.message
        select = (left < times) & (times <= right)
        if np.any(select):
            out[select] = result.sol(times[select]).T
        state = result.y[:, -1]
        z0 = equilibrium + (z0 - equilibrium) * np.exp(-(right - left) / TAU)
    return out


def _null(_lag, _equilibrium, _t1, _head):
    return 0.0


@pytest.mark.parametrize("dimension,linear", [(1, False), (2, False), (1, True)],
                         ids=["d1", "d2", "linear_lag"])
def test_ude_exact_equilibrium_zero(dimension, linear):
    options = {"family": "linear_lag"} if linear else {}
    model = _model(d=dimension, equilibrium=_eq2 if dimension == 2 else None, **options)
    # Include endpoints, logarithmic spacing for the cold part, and all cross pairs.
    grid = jnp.asarray(np.unique(np.r_[np.geomspace(4.0, 300.0, 15), 15.0, 50.0, 77.0]))
    t1, t2 = (x.reshape(-1) for x in jnp.meshgrid(grid, grid))
    z = jax.vmap(model.z_eq)(t1, t2)
    assert z.shape == (t1.size, dimension) and np.isfinite(z).all()
    for phi in (_phi(model), -1.7 * _phi(model) + 0.3):
        delta = jax.vmap(model.delta_q, in_axes=(0, 0, 0, None))
        np.testing.assert_array_equal(delta(t1, t2, z, phi), np.zeros(t1.size))
        off_equilibrium = np.asarray(delta(t1, t2, z + 0.7, phi))
        assert np.isfinite(off_equilibrium).all()
        assert np.max(np.abs(off_equilibrium)) > 1e-3


def test_ude_grad_matches_central_difference_across_fronts():
    def equilibrium(t1, _t2):
        return jnp.stack(((t1 - 50.0) / 8.0, (t1 - 50.0) / 10.0))

    model = _model(width=2, d=2, equilibrium=equilibrium)
    times = np.array([0.0, 0.52, 1.15, 1.36, 2.15, 2.76, 3.02, 3.65, 4.16, 5.41, 6.30, 8.72])
    experiment = _experiment(model, TRAIN, times)
    # These are physical ordered log time constants, not an unconstrained gap.
    x = jnp.r_[_phi(model), np.log([5.7, 12.4])]
    targets = _oracle(TRAIN, times, PARAMETERS[0], _null)[:, :2]
    weights = jnp.linspace(0.3, 1.3, len(times))[:, None]
    # Use a fixed offset from the independent null trajectory to avoid an optimum.
    targets = jnp.asarray(targets) + jnp.array([0.21, -0.32])

    def loss(vector):
        run = solve_ude(experiment, jnp.asarray(PARAMETERS), jnp.empty(0), vector[:-2], vector[-2:])
        return jnp.mean(weights * (run.temperatures_k - targets)**2)

    evaluate = jax.jit(loss)
    analytic = np.asarray(jax.jit(jax.grad(loss))(x))
    # Plain second-order central differences, checked at two scales for a plateau.
    fd = []
    for step in (2e-4, 1e-4):
        offsets = step * np.eye(x.size)
        fd.append(np.array([float(evaluate(x + dx) - evaluate(x - dx)) / (2 * step)
                            for dx in offsets]))
    assert np.isfinite(analytic).all() and np.isfinite(fd).all()
    for name, block in (("phi", slice(None, -2)), ("ln(tau1)", slice(-2, -1)),
                        ("ln(tau2)", slice(-1, None))):
        norm = np.linalg.norm(fd[1][block])
        assert 1e-5 < norm < 10, (name, norm)
        relative = np.linalg.norm(analytic[block] - fd[1][block]) / norm
        refinement = np.linalg.norm(fd[0][block] - fd[1][block]) / norm
        print(f"UDE {name}: FD norm={norm:.9g}, relative error={relative:.9g}, "
              f"FD refinement={refinement:.9g}")
        assert refinement < 1e-5
        assert relative < 1e-5


def _lag(lag, _equilibrium, _t1, _head):
    return LAG_GAIN_W * lag


def _lag_phi(model):
    phi = np.zeros(model.initial_phi(seed=0).shape)
    # Zero hidden weights and biases with a fixed final bias: the d=1 UDE
    # multiplies this constant gain by the departure from equilibrium.
    phi[-1] = LAG_GAIN_W
    return jnp.asarray(phi)


def _held_memory(schedule, times):
    # A sum of decaying step responses gives both the continuous memory and
    # the discontinuous departure from equilibrium at an exact T1 front.
    t1 = np.full(times.shape, schedule.stage1[0][1])
    lag = np.zeros(times.shape)
    for (_, before), (front, after) in pairwise(schedule.stage1):
        on = times >= front
        t1[on] = after
        lag[on] += (before - after) / 8.0 * np.exp(-(times[on] - front) / TAU)
    return t1, (t1 - 50.0) / 8.0, lag


@pytest.mark.parametrize("n_object", [1, 2])
def test_ude_cumulative_balances_across_held_fronts(n_object):
    schedule = BALANCE
    if n_object == 2:
        schedule = Schedule(BALANCE.heater, BALANCE.stage1, (13.7, 13.1, 11.6))
    model = _model(schedule, width=1, static_features=lambda _t1, _t2: jnp.ones(1))
    times = np.unique(np.r_[np.asarray(WINDOWS).ravel(), np.linspace(0.0, schedule.end, 57),
                           [t for t, _ in schedule.heater], [t for t, _ in schedule.stage1]])
    static_w = 0.26
    ref = _oracle(schedule, times, PARAMETERS[0], _lag, static_w=static_w)
    experiment = _experiment(model, schedule, times)
    run = solve_ude(experiment, jnp.asarray(PARAMETERS), jnp.array([static_w]),
                    _lag_phi(model), np.log(TAU))
    state = np.asarray(run.states)
    n_temps = n_object + 1
    idx_z = n_object + 6
    assert state.shape == (times.size, idx_z + 3)
    np.testing.assert_allclose(run.temperatures_k, ref[:, :n_temps], atol=2e-7, rtol=0)
    t1, equilibrium, lag = _held_memory(schedule, times)
    np.testing.assert_allclose(state[:, idx_z], equilibrium + lag, atol=2e-8, rtol=0)
    np.testing.assert_allclose(run.delta_q_w, _lag(lag, equilibrium, t1, ref[:, n_object]),
                               atol=2e-8, rtol=0)
    ends = np.asarray(WINDOWS)
    start, stop = np.searchsorted(times, ends).T
    np.testing.assert_array_equal(times[np.column_stack((start, stop))], ends)
    lengths = ends[:, 1] - ends[:, 0]
    change = state[stop] - state[start]
    dh_obj = change[:, :n_object].sum(axis=1)
    dh_head, e_h_ode, e_bf, e_contact, e_b2, e_cooling = change[:, n_object:idx_z].T
    e_static, e_delta = change[:, idx_z + 1:].T
    e_h = np.array([_heater_overlap(schedule, a, b) for a, b in WINDOWS])
    e_contact_ref, e_static_ref, e_delta_ref = (ref[stop, n_temps:] - ref[start, n_temps:]).T
    e_cooling_ref = e_static_ref + e_delta_ref
    e_bf_ref = PARAMETERS[3] * lengths
    e_b2_ref = B2 * lengths
    dtemp = np.asarray(run.temperatures_k)[stop] - np.asarray(run.temperatures_k)[start]
    fractions = (1.0,) if n_object == 1 else FRACTIONS
    h_from_temp = dtemp * [*(CP_OBJ * PARAMETERS[0] * np.asarray(fractions)), CP_HEAD * HEAD_MASS]
    errors_j = {
        "heater": e_h_ode - e_h,
        "object": e_h + e_bf_ref - dh_obj - e_contact,
        "contact": e_contact - e_contact_ref,
        "total": e_h + e_bf_ref + e_b2_ref - e_cooling - dh_obj - dh_head,
        "head": e_contact_ref + e_b2_ref - e_cooling - dh_head,
        "cooling": e_cooling - e_cooling_ref,
        "cooling ledger closure": e_cooling - e_static - e_delta,
        "static cooling": e_static - e_static_ref,
        "lag cooling": e_delta - e_delta_ref,
        "object background": e_bf - e_bf_ref,
        "head background": e_b2 - e_b2_ref,
        "object enthalpy": np.max(np.abs(change[:, :n_object] - h_from_temp[:, :n_object]), axis=1),
        "head enthalpy": dh_head - h_from_temp[:, n_object],
    }
    maximum_uw = {label: float(np.max(np.abs(residual / lengths))) * 1e6
                  for label, residual in errors_j.items()}
    print(f"UDE {n_object}-node object: max absolute window residuals (µW): {maximum_uw}")
    assert max(maximum_uw.values()) <= 1.0
    accepted = np.asarray(run.accepted_times_s)
    accepted = accepted[np.isfinite(accepted)]
    for front, _ in (*schedule.heater[1:], *schedule.stage1[1:]):
        # A clipped step may end one floating-point number before the jump.
        assert np.min(np.abs(accepted - front)) <= np.spacing(front), front


@pytest.fixture(scope="module")
def c2_frozen():
    model = _model(width=1)
    second_parameters = (1.7, *PARAMETERS[1:])
    times = np.linspace(0.0, C2.end, 37)
    # Fixed, small model discrepancy avoids basing the detector test on a
    # division by an exactly zero baseline RMSE.
    discrepancy = np.column_stack((0.002 * np.sin(times), -0.003 * np.sin(2 * times)))
    obs_lag = _oracle(C2, times, second_parameters[0], _lag)[:, :2] + discrepancy
    obs_null = _oracle(C2, times, second_parameters[0], _null)[:, :2] + discrepancy
    t1, equilibrium, lag = _held_memory(C2, times)
    flux = _lag(lag, equilibrium, t1, obs_lag[:, 1])
    c2 = _experiment(_model(C2, width=1), C2, times, parameters=second_parameters,
                     observed=obs_lag, observed_delta_q_w=flux, plateau_mask=times < 0.57)
    phi = _lag_phi(model)
    fitted = UdeFit.frozen(model, PARAMETERS, jnp.empty(0), phi, np.log(TAU))
    null = UdeFit.frozen(model, PARAMETERS, jnp.empty(0), jnp.zeros_like(phi), np.log(TAU))
    baseline = UdeFit.frozen(model, PARAMETERS, jnp.empty(0), jnp.zeros_like(phi),
                             np.log(TAU), enable_ude=False)
    return c2, obs_null, discrepancy, fitted, null, baseline, fitted.predict(c2), baseline.predict(c2)


def test_ude_frozen_transfer_detects_lag_and_uses_second_mass(c2_frozen):
    c2, _, discrepancy, fitted, _, baseline, prediction, baseline_prediction = c2_frozen
    result = evaluate_ude_transfer(fitted, baseline, c2, signal_floor_w=0.1, gain_fraction=0.15,
                                   prediction=prediction, baseline_prediction=baseline_prediction)
    print(f"UDE C2 lag: {result}")
    expected_rmse = np.sqrt(np.mean(discrepancy[~c2.plateau_mask]**2))
    assert result.ude_rmse_k == pytest.approx(expected_rmse, abs=1e-7)
    wrong_mass = fitted.predict(c2, band=False, transfer_mass=False).temperatures_k
    wrong_mass_ref = _oracle(C2, c2.times_s, PARAMETERS[0], _lag)[:, :2]
    np.testing.assert_allclose(wrong_mass, wrong_mass_ref, atol=2e-7, rtol=0)
    wrong_rmse = np.sqrt(np.mean((wrong_mass - c2.observed_k)**2))
    print(f"UDE C2 wrong-mass RMSE: {wrong_rmse:.8g} K")
    assert wrong_rmse > 0.1
    assert result.plateau_rmse_k < 0.004
    assert result.verdict == "detected"
    assert result.baseline_rmse_k > 0.08
    assert result.gain_fraction > 0.9
    assert result.signal_rms_w > 0.2
    assert result.resolved_fraction > 0.5
    assert result.baseline_flux_rmse_w == pytest.approx(result.signal_rms_w, abs=2e-8)
    assert result.ude_flux_rmse_w < 2e-8

    # The same temperature evidence cannot establish transfer when independent
    # held-out flux contradicts it. A positive C1 gain flags generic confounding.
    contradicted = replace(c2, observed_delta_q_w=np.zeros_like(c2.times_s))
    no_flux_transfer = evaluate_ude_transfer(
        fitted, baseline, contradicted, training_gain_fraction=0.25,
        prediction=prediction, baseline_prediction=baseline_prediction,
    )
    assert no_flux_transfer.gain_fraction == result.gain_fraction
    assert no_flux_transfer.baseline_flux_rmse_w == 0.0
    assert no_flux_transfer.ude_flux_rmse_w > 0.2
    assert no_flux_transfer.verdict == "confounded"


def test_ude_frozen_null_and_failed_c1_transfer_verdicts(c2_frozen):
    c2, obs_null, _, fitted, null, baseline, lag_prediction, baseline_prediction = c2_frozen
    c2 = replace(c2, observed_k=obs_null, observed_delta_q_w=None)
    result = evaluate_ude_transfer(null, baseline, c2, baseline_prediction=baseline_prediction)
    assert result.verdict == "negligible"
    assert result.baseline_rmse_k == pytest.approx(result.ude_rmse_k, abs=1e-7)
    assert result.signal_rms_w == 0.0
    assert result.ude_flux_rmse_w is None

    result = evaluate_ude_transfer(
        fitted, baseline, c2, training_gain_fraction=0.25, prediction=lag_prediction,
        baseline_prediction=baseline_prediction,
    )
    print(f"UDE C2 failed transfer after C1 gain: {result}")
    assert result.verdict == "confounded"
    assert result.training_gain_fraction == 0.25
    assert result.gain_fraction < 0.0
    assert result.mass_rmse_k is None  # generic confounding does not imply mass causality


def test_ude_map_single_start_smoke():
    # One learned static feature gives a well-controlled improvement in just a
    # few MAP iterations. The lag/C2 decision never uses this optimization.
    model = _model(width=1, static_features=lambda _t1, _t2: jnp.ones(1))
    times = np.array([0.0, 0.55, 1.35, 2.2, 3.7, 5.1, 7.0])
    observed = _oracle(TRAIN, times, PARAMETERS[0], _null, static_w=0.26)[:, :2]
    experiment = _experiment(model, TRAIN, times, observed=observed, rtol=1e-8, atol=1e-10)
    initial = solve_ude(experiment, jnp.asarray(PARAMETERS), jnp.zeros(1),
                        model.initial_phi(seed=17), np.log(TAU), enable_ude=False)
    fitted = fit_ude_map(experiment, enable_ude=False, static_sigma=(0.5,),
                         fit_object=(False,) * 4, starts=1, seed=17, maxiter=5,
                         compute_covariance=False)
    prediction = fitted.predict(experiment, band=False)
    initial_rmse = np.sqrt(np.mean((initial.temperatures_k - observed)**2))
    predicted_rmse = np.sqrt(np.mean((prediction.temperatures_k - observed)**2))
    print(f"UDE MAP smoke: RMSE {initial_rmse:.8g} -> {predicted_rmse:.8g} K")
    assert np.isfinite(predicted_rmse) and predicted_rmse < 0.05 * initial_rmse


def test_c1_enthalpy_start_recovers_unlisted_mass_without_stage_lift():
    actual_mass = PARAMETERS[0] + .06
    times = np.linspace(0., TRAIN.end, 401)
    observed = _oracle(TRAIN, times, actual_mass, _lag, static_w=.26)[:, :2]
    exp = _experiment(_model(), TRAIN, times, observed=observed)
    seed = _enthalpy_start(exp, np.array([0, 1, 3]))
    assert seed[0] == pytest.approx(actual_mass, abs=.002)
    assert seed[1] == pytest.approx(PARAMETERS[1], abs=.002)
    assert seed[3] == pytest.approx(PARAMETERS[3], abs=.002)
    assert exp.object_parameters[0] == PARAMETERS[0]
