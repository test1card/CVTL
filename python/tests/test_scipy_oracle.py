"""Independent temperature-coordinate reference for the Bench B cooldown."""

import csv
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp


def _copper_curves():
    catalog = Path(__file__).resolve().parents[2] / "data" / "materials" / "nist.csv"
    curves = {}
    with catalog.open(encoding="utf-8", newline="") as source:
        for row in csv.reader(source):
            if not row or row[0] != "ofhc_rrr100":
                continue
            prop = row[1]
            lo, hi = map(float, row[2:4])
            count = round((hi - lo) * 100)
            knots = np.linspace(lo, hi, count + 1)
            coefficients = np.array(row[5:], dtype=float)
            if prop == "cp":
                log_value = np.polyval(coefficients[::-1], np.log10(knots))
            else:
                # NIST RRR=100 k is a rational polynomial in sqrt(T), in log10 units.
                root = np.sqrt(knots)
                log_value = np.polyval(coefficients[::2][::-1], root) / np.polyval(
                    np.r_[coefficients[1::2][::-1], 1.0], root
                )
            curves[prop] = (knots, 10.0**log_value)

    cp_grid, cp_values = curves["cp"]
    k_grid, k_values = curves["k"]
    widths = np.diff(k_grid)
    slopes = np.diff(k_values) / widths
    # Exact primitive at the knots, then a quadratic within each linear k segment.
    segment_area = widths * (k_values[:-1] + k_values[1:]) / 2
    primitive_at_knots = np.r_[0.0, np.cumsum(segment_area)]

    def cp(temperature_k):
        return np.interp(temperature_k, cp_grid, cp_values)

    def conductivity_primitive(temperature_k):
        segment = np.searchsorted(k_grid, temperature_k, side="right") - 1
        segment = np.clip(segment, 0, len(k_grid) - 2)
        offset = temperature_k - k_grid[segment]
        mean_k = k_values[segment] + offset * slopes[segment] / 2
        return primitive_at_knots[segment] + offset * mean_k

    return cp, conductivity_primitive


def _radau_reference(bench):
    model = bench.model
    assert model.mode == "stage2_boundary"
    assert np.all(np.asarray(model.stage2_k.values) == 4.0)
    assert model.contact_shape is None and not model.background_paths
    assert model.heater_w.previous and len(model.links) == 2

    mass_kg, contact_w_k, k_scale, background_w = bench.parameters
    masses_kg = mass_kg * np.asarray(model.mass_fractions)
    fixed_masses_kg = getattr(model, "fixed_masses_kg", None)
    if fixed_masses_kg is not None:
        masses_kg += np.asarray(fixed_masses_kg)
    background_by_node_w = background_w * np.asarray(model.background_fractions)
    link_geometry_m = np.array([link.area_over_length_m for link in model.links])
    cp, conductivity_primitive = _copper_curves()

    def rhs(_time_s, state, heater_w):
        temperature_k = state[:3]
        delta_k_integral = -np.diff(conductivity_primitive(temperature_k))
        q01_w, q12_w = k_scale * link_geometry_m * delta_k_integral
        qc_w = contact_w_k * (temperature_k[2] - 4.0)
        net_w = background_by_node_w + np.array(
            [heater_w - q01_w, q01_w - q12_w, q12_w - qc_w]
        )
        # The fourth state integrates the contact flux directly, in joules.
        return np.r_[net_w / (masses_kg * cp(temperature_k)), qc_w]

    times_s = np.asarray(bench.times_s)
    heater_times_s = np.asarray(model.heater_w.times_s)
    heater_values_w = np.asarray(model.heater_w.values)
    jumps_s = heater_times_s[1:][np.diff(heater_values_w) != 0.0]
    interior_jumps_s = jumps_s[(times_s[0] < jumps_s) & (jumps_s < times_s[-1])]
    cuts_s = np.r_[times_s[0], interior_jumps_s, times_s[-1]]
    state = np.r_[bench.initial_k, 0.0]
    samples = np.empty((times_s.size, 4))
    samples[0] = state
    for left_s, right_s in pairwise(cuts_s):
        index = max(0, np.searchsorted(heater_times_s, left_s, side="right") - 1)
        # Hold this power through the end of this solve, including its final Radau stage.
        # Start the next solve from the continuous state at that same time.
        solution = solve_ivp(
            rhs,
            (left_s, right_s),
            state,
            method="Radau",
            rtol=1e-10,
            atol=1e-12,
            args=(heater_values_w[index],),
            dense_output=True,
        )
        assert solution.success, solution.message
        assert np.all((4.0 <= solution.y[:3]) & (solution.y[:3] <= 300.0))
        requested = (left_s < times_s) & (times_s <= right_s)
        if np.any(requested):
            samples[requested] = solution.sol(times_s[requested]).T
        state = solution.y[:, -1]

    temperatures_k = np.column_stack((samples[:, :3], np.full(times_s.shape, 4.0)))
    windows_s = np.asarray(bench.windows_s)
    endpoints = np.searchsorted(times_s, windows_s)
    np.testing.assert_array_equal(times_s[endpoints], windows_s)
    start, end = endpoints.T
    window_energy_j = samples[end, 3] - samples[start, 3]
    qc_mean_w = window_energy_j / (windows_s[:, 1] - windows_s[:, 0])
    return temperatures_k, qc_mean_w


def test_bench_b_matches_scipy_radau(bench_b, b_tight):
    from cvtl_v2.balance import window_balance

    reference_k, reference_qc_w = _radau_reference(bench_b)
    candidate_k = np.asarray(b_tight.temperatures_k)
    balance = window_balance(bench_b.model, b_tight, bench_b.windows_s)
    candidate_qc_w = np.asarray(balance.qc_w)
    np.testing.assert_array_equal(b_tight.times_s, bench_b.times_s)
    assert candidate_k.shape == reference_k.shape
    assert candidate_qc_w.shape == reference_qc_w.shape
    max_error_k = np.max(np.abs(candidate_k - reference_k))
    max_error_w = np.max(np.abs(candidate_qc_w - reference_qc_w))
    print(
        f"Bench B SciPy Radau: max |ΔT| = {max_error_k:.12g} K; "
        f"max |Δq_c| = {max_error_w:.12g} W"
    )
    assert max_error_k < 1e-5
    assert max_error_w < 10e-6
