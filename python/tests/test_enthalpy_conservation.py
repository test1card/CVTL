import jax
import numpy as np
import pytest

from cvtl_v2.balance import solve_windows, window_balance
from cvtl_v2.thermal import solve


def residual_report(bench, run, attribute):
    result = window_balance(bench.model, run, bench.windows_s)
    residual = np.abs(np.asarray(getattr(result, attribute)))
    lengths = np.asarray(result.length_s)
    maxima = [float(max(residual[lengths == length])) * 1e6 for length in (6, 12, 24)]
    print(f"{attribute} in µW (6/12/24/full): {maxima + [float(residual[-1]) * 1e6]}")
    assert residual.max() <= 1e-6
    np.testing.assert_allclose(result.e_h_j / result.length_s,
                               result.e_h_ode_j / result.length_s, atol=1e-6, rtol=0)
    return result


def test_closed_form_step_and_off(bench_a, a_tight):
    result = residual_report(bench_a, a_tight, "object_residual_w")
    t = bench_a.times_s
    expected = np.empty_like(t)
    initial = 22.0
    for a, b, power in ((0, 11, 0), (11, 29, 2), (29, 48, 0)):
        equilibrium = 15 + (power + 0.2) / 0.6
        mask = (a <= t) & (t <= b)
        expected[mask] = equilibrium + (initial - equilibrium) * np.exp(-0.06 * (t[mask] - a))
        initial = equilibrium + (initial - equilibrium) * np.exp(-0.06 * (b - a))
    max_k = np.max(np.abs(np.asarray(a_tight.temperatures_k[:, 0]) - expected))
    print(f"closed form max temperature error K: {max_k:.9g}")
    assert max_k < 1e-7
    assert result.n_w is None and result.q2_w is None


def test_stiff_cooldown_balance_and_tolerance(bench_b, b_tight):
    tight = residual_report(bench_b, b_tight, "object_residual_w")
    loose_run = bench_b.solve(rtol=1e-8, atol=1e-10)
    loose = residual_report(bench_b, loose_run, "object_residual_w")
    temp = np.asarray(b_tight.temperatures_k[:, :3])
    assert temp[-1].max() < 4.01 and temp[0, 0] == 300
    cold = (temp[:, 0] <= 15) & (temp[:, 0] >= 4)
    assert np.count_nonzero(cold) >= 24
    i, j = np.searchsorted(bench_b.times_s, bench_b.windows_s).T
    cold_window = np.array([np.all((4 <= temp[a:b + 1]) & (temp[a:b + 1] <= 15))
                            for a, b in zip(i, j, strict=True)])
    a, b = bench_b.windows_s.T
    jump = np.asarray(bench_b.model.heater_w.jump_ts)
    assert jump.size == 5
    assert np.count_nonzero(np.asarray(bench_b.model.heater_w.values) > 0) == 4
    assert bench_b.model.heater_w.values[-1] == 0
    fronts = ((a[:, None] < jump) & (jump < b[:, None])).any(axis=1)
    fronts[-1] = False  # keep the all-run check separate
    for label, selection in (("4–15 K", cold_window), ("crossing fronts", fronts)):
        residual_w = np.abs(np.asarray(tight.object_residual_w)[selection])
        assert residual_w.size and residual_w.max() <= 1e-6
        print(f"B {label}: {residual_w.size} windows, max residual {residual_w.max()*1e6:.9g} µW")
    delta_temp = np.max(np.abs(b_tight.temperatures_k - loose_run.temperatures_k))
    delta_q = np.max(np.abs(tight.qc_w - loose.qc_w))
    print(f"cooldown final K: {temp[-1].tolist()}, dT K: {delta_temp:.9g}, dq µW: {delta_q*1e6:.9g}")
    assert delta_temp < 1e-4 and delta_q < 1e-4
    # Count accepted intervals through the k/cp knot region, distinct from the OFF plateau.
    # Crossing 20 -> 5 K has 1500 material grid cells per node; it must not require a
    # separate step per cell even at the tight tolerance.
    for label, run in [("loose", loose_run), ("tight", b_tight)]:
        ats = np.asarray(run.accepted_times_s)
        stats = {k: int(run.stats[k]) for k in ("num_steps", "num_accepted_steps", "num_rejected_steps")}
        # First passage of the heater node from 20 to 5 K, including the scheduled fronts.
        cold20 = np.flatnonzero(temp[:, 0] <= 20)[0]
        cold5 = np.flatnonzero(temp[:, 0] <= 5)[0]
        start, end = bench_b.times_s[[cold20 - 1, cold5]]
        local = ats[(start <= ats) & (ats <= end)]
        plateau = np.count_nonzero((ats >= 300) & (ats <= 450))
        print(f"{label} {stats}; accepted in [{start:g},{end:g}] s: {len(local)}; "
              f"accepted on OFF plateau [300,450] s: {plateau}")
        assert len(local) < 1500
        assert stats["num_rejected_steps"] < stats["num_accepted_steps"]


def test_coupled_object_stage_and_net_distinct(bench_c, c_tight):
    obj = residual_report(bench_c, c_tight, "object_residual_w")
    residual_report(bench_c, c_tight, "total_residual_w")
    bu = (obj.e_b_object_j + obj.e_b2_j) / obj.length_s
    np.testing.assert_allclose(obj.n_w, obj.q2_w - bu, atol=1e-6, rtol=0)
    i = np.flatnonzero(np.all(bench_c.windows_s == [9, 15], axis=1))[0]
    values = np.array([obj.qc_w[i], obj.n_w[i], obj.q2_w[i]])
    print(f"transient [9,15] s q_c, N, Q_2 (W): {values.tolist()}")
    assert min(abs(values[0]-values[1]), abs(values[0]-values[2]), abs(values[1]-values[2])) > 0.01


def test_support_fails_eager_and_returns_nan_at_trial(bench_a):
    model, p = bench_a.model, bench_a.parameters
    with pytest.raises(ValueError, match="initial temperature"):
        solve(model, p, (300.01,), (0, 1))
    invalid = np.array([-1.0, 0, 0, 0])
    with pytest.raises(ValueError, match="RHS input"):
        model.vector_field(0.0, invalid, p)
    out = jax.jit(model.vector_field)(0.0, invalid, p)
    assert np.all(np.isnan(out))
    with pytest.raises(ValueError, match="integration failed"):
        solve(model, p, (22,), (0, 48), max_steps=1)


def test_window_requires_supported_endpoints(bench_a, a_tight):
    with pytest.raises(ValueError, match="window endpoints"):
        window_balance(bench_a.model, a_tight, [(0.1, 6.2)])


def test_arbitrary_windows_and_terminal_jump(bench_a):
    # End the run exactly at the OFF front; power after that instant has no measure.
    run, budget = solve_windows(bench_a.model, bench_a.parameters, bench_a.initial_k,
                                (0, 29), [(0.125, 29), (10.75, 12.25)],
                                rtol=1e-11, atol=1e-13)
    assert run.temperatures_k.dtype == run.states_j.dtype == np.float64
    np.testing.assert_array_equal(budget.e_h_j, [36.0, 2.5])
    np.testing.assert_allclose(budget.e_h_ode_j, budget.e_h_j, atol=1e-10, rtol=0)
    np.testing.assert_allclose(budget.object_residual_w, 0, atol=1e-6, rtol=0)
