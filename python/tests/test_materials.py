import csv
import importlib.util
import math
from pathlib import Path

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cvtl_v2.materials import from_passport, load_nist

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "data" / "materials" / "nist.csv"
COPPER = "ofhc_rrr100"


@pytest.fixture(scope="module")
def copper():
    return load_nist(COPPER)


@pytest.fixture(scope="module")
def contact_flow_enthalpy():
    spec = importlib.util.spec_from_file_location(
        "contact_flow_analyze", ROOT / "tools" / "contact_flow" / "analyze.py"
    )
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    return oracle.enthalpy


def _nist_reference(material, prop, temperatures):
    """Evaluate scalar power sums and integrate the clipped chords by midpoint.

    Fit coefficients come from the repository catalog. This uses neither the
    implementation's vectorized Horner evaluation nor its cumulative primitive.
    """
    with CATALOG.open(newline="", encoding="utf-8") as f:
        row = next(r for r in csv.reader(f) if r[:2] == [material, prop])
    lo, hi = map(float, row[2:4])
    c = list(map(float, row[5:]))
    grid = np.array([lo + i / 100.0 for i in range(round((hi - lo) * 100) + 1)])

    def fit(t):
        if material == COPPER and prop == "k":
            s = math.sqrt(t)
            top = math.fsum(c[2 * i] * s**i for i in range(5))
            bottom = 1.0 + math.fsum(c[2 * i - 1] * s**i for i in range(1, 5))
            return 10.0 ** (top / bottom)
        x = math.log10(t)
        return 10.0 ** math.fsum(a * x**i for i, a in enumerate(c))

    values = np.array([fit(t) for t in grid])
    integrals = []
    for t in temperatures:
        widths = np.maximum(0.0, np.minimum(grid[1:], t) - grid[:-1])
        midpoints = grid[:-1] + 0.5 * widths
        integrals.append(math.fsum(widths * np.interp(midpoints, grid, values)))
    return np.interp(temperatures, grid, values), np.array(integrals)


@pytest.mark.parametrize("material", [COPPER, "al6061_t6", "ss304"])
def test_nist_values_and_primitives(material):
    m = load_nist(material, CATALOG)
    assert type(m.t_min) is float and m.t_min == 4.0
    assert type(m.t_max) is float and m.t_max == 300.0
    temperatures = np.array(
        [4.0, 4.0067, 10.0, 20.0, 46.2721, 77.0, 150.0, 299.9997, 300.0]
    )
    for prop, value, integral in [
        ("cp", m.specific_heat, m.specific_enthalpy),
        ("k", m.conductivity, m.conductivity_integral),
    ]:
        expected_value, expected_integral = _nist_reference(
            material, prop, temperatures
        )
        np.testing.assert_allclose(
            value(temperatures), expected_value, rtol=5e-10, atol=1e-12
        )
        np.testing.assert_allclose(
            integral(temperatures), expected_integral, rtol=5e-10, atol=1e-12
        )


def test_nist_round_trip_x64_and_jit(copper):
    assert jax.config.jax_enable_x64 is True
    assert load_nist(COPPER, CATALOG) is copper
    grid = 4.0 + np.arange(29601) / 100.0
    random = np.random.default_rng(20260303).uniform(4.0, 300.0, size=8192)
    t = np.concatenate(
        [grid, np.nextafter(grid[1:], 0), np.nextafter(grid[:-1], 300), random]
    )
    h = jax.jit(copper.specific_enthalpy)(t)
    actual = jax.jit(copper.temperature_from_specific_enthalpy)(h)
    assert h.dtype == actual.dtype == jnp.float64
    error = np.max(np.abs(np.asarray(actual) - t))
    print(f"OFHC: {t.size} points, worst absolute round-trip error {error:.17g} K")
    assert error < 1e-11, f"worst absolute error: {error:.17g} K"
    assert actual[0] == 4.0
    assert actual[len(grid) - 1] == 300.0


def test_ofhc_against_rust_curves_at_six_temperatures(copper):
    # Snapshots from unmodified cvtl_materials nist_heat_capacity/nist_conductivity;
    # value(T) and integral(Kelvin(4), T). Columns: cp, h, k, K (SI).
    rust = np.array([
        [0.09944090395343065, 0.0, 642.2969607429585, 0.0],
        [0.8566038066102084, 2.279150958857235, 1539.915575566909, 6520.646937346712],
        [7.506072904506055, 35.98391651137828, 2422.510264536503, 27397.58764478574],
        [195.9208752033265, 5374.836851174025, 547.1996980793672, 100540.0405806955],
        [324.1122028087649, 25336.19986826893, 418.0938989920347, 133631.6741668946],
        [389.4015113966424, 80336.93895976584, 396.3239590150121, 194330.6322789519],
    ])
    t = np.array([4.0, 10.0, 20.0, 77.0, 150.0, 300.0])
    actual = np.column_stack([copper.specific_heat(t), copper.specific_enthalpy(t),
                              copper.conductivity(t), copper.conductivity_integral(t)])
    absolute = np.max(np.abs(actual - rust), axis=0)
    relative = np.max(np.abs(actual - rust) / np.where(rust != 0, np.abs(rust), 1.0), axis=0)
    print(f"Rust OFHC max abs [cp,h,k,K] {absolute.tolist()}; max relative {relative.tolist()}")
    np.testing.assert_allclose(actual, rust, rtol=5e-12, atol=1e-13)


def _finite_difference(f, x, step, edge):
    # Fourth-order centered / one-sided stencils. Offset the function first,
    # avoiding cancellation against a large enthalpy reference in the sum.
    if edge:
        offsets, weights, normalizer = [1, 2, 3, 4], [48, -36, 16, -3], 12 * edge
    else:
        offsets, weights, normalizer = [-2, -1, 1, 2], [1, -8, 8, -1], 12
    points = x + (edge or 1) * step * np.asarray(offsets)
    increments = np.asarray(f(points)) - float(f(x))
    return float(np.dot(weights, increments)) / (normalizer * step)


def _assert_derivatives(f, x, expected, finite_step, edge):
    finite = _finite_difference(f, x, finite_step, edge)
    _, tangent = jax.jvp(jax.jit(f), (x,), (2.0,))
    reverse = jax.jit(jax.grad(f))(x)
    assert tangent == pytest.approx(2.0 * expected, rel=2e-13)
    assert reverse == pytest.approx(expected, rel=2e-13)
    assert reverse == pytest.approx(finite, rel=2e-7)


@pytest.mark.parametrize(
    ("t", "edge"), [(4.0, 1), (20.0, 0), (77.0, 0), (77.0037, 0), (300.0, -1)]
)
def test_nist_jvp_and_grad(copper, t, edge):
    cp = float(copper.specific_heat(t))
    k = float(copper.conductivity(t))
    h = float(copper.specific_enthalpy(t))
    step_k = 0.00005 if t in (20.0, 77.0) else 0.0005
    _assert_derivatives(copper.specific_enthalpy, t, cp, step_k, edge)
    _assert_derivatives(copper.conductivity_integral, t, k, step_k, edge)
    _assert_derivatives(
        copper.temperature_from_specific_enthalpy, h, 1.0 / cp, step_k * cp, edge
    )


@pytest.mark.parametrize(
    ("model", "temperatures"),
    [
        (
            {"kind": "constant_cp", "cp_J_kg_K": 4.7, "T_min_K": 4.7, "T_max_K": 26.1},
            [4.7, 6.231, 9.0, 26.1],
        ),
        (
            {
                "kind": "cp_table",
                "T_K": [4.0, 6.1, 8.9, 12.0],
                "cp_J_kg_K": [1.0, 9.0, 9.0, 3.0],
            },
            [4.0, 4.4, 6.1, 6.4, 8.9, 11.8, 12.0],
        ),
        (
            {
                "kind": "H_table",
                "T_K": [4.0, 5.1, 6.9, 12.0],
                "H_J_kg": [-9.0, -3.0, 20.5, 23.0],
            },
            [4.0, 4.9, 5.1, 5.9, 6.9, 9.5, 12.0],
        ),
    ],
)
def test_passport_matches_contact_flow(contact_flow_enthalpy, model, temperatures):
    m = from_passport(model)
    t = np.asarray(temperatures)
    expected_h = contact_flow_enthalpy(model, t)
    h = jax.jit(m.specific_enthalpy)(t)
    np.testing.assert_allclose(h, expected_h, rtol=2e-15, atol=2e-14)
    np.testing.assert_allclose(
        jax.jit(m.temperature_from_specific_enthalpy)(h), t, rtol=0, atol=1e-11
    )


def test_passport_constant_defaults_and_one_override():
    model = {"kind": "constant_cp", "cp_J_kg_K": 5.0}
    default = from_passport(model)
    assert (default.t_min, default.t_max) == (4.0, 300.0)
    assert default.specific_enthalpy(4.0) == 20.0
    narrowed = from_passport(model | {"T_max_K": 77.0})
    assert (narrowed.t_min, narrowed.t_max) == (4.0, 77.0)
    assert narrowed.temperature_from_specific_enthalpy(385.0) == 77.0


def test_enthalpy_table_derivative_at_and_around_knots():
    m = from_passport(
        {"kind": "H_table", "T_K": [4, 6, 9, 10], "H_J_kg": [12, 18, 24, 36]}
    )
    knots = np.array([4.0, 6.0, 9.0, 10.0])
    slopes = np.array([3.0, 2.0, 12.0, 12.0])
    np.testing.assert_array_equal(m.specific_heat(knots), slopes)
    np.testing.assert_array_equal(
        m.specific_heat(np.nextafter(knots[1:-1], 0)), [3.0, 2.0]
    )
    for t, cp, edge in zip(knots, slopes, [1, 1, 1, -1], strict=True):
        h = float(m.specific_enthalpy(t))
        _assert_derivatives(m.specific_enthalpy, float(t), cp, 0.001, edge)
        _assert_derivatives(
            m.temperature_from_specific_enthalpy, h, 1.0 / cp, 0.001 * cp, edge
        )


@pytest.mark.parametrize(
    "heats", [[1e-12, 1e12, 2e12], [1e12, 1e-12, 2e12], [1e300] * 3]
)
def test_stable_inverse_on_steep_and_flat_passport_segments(heats):
    m = from_passport({"kind": "cp_table", "T_K": [4, 5.3, 77], "cp_J_kg_K": heats})
    t = np.r_[4.0, 4.0 + np.geomspace(1e-13, 1.3, 100), np.linspace(5.3, 77.0, 100)]
    h = jax.jit(m.specific_enthalpy)(t)
    actual = jax.jit(m.temperature_from_specific_enthalpy)(h)
    np.testing.assert_allclose(actual, t, rtol=0, atol=1e-11)


def test_eager_invalid_and_traced_nan(copper):
    h_max = float(copper.specific_enthalpy(300.0))
    cases = [
        (copper.specific_enthalpy, 4.0, [3.99, 300.01]),
        (copper.specific_heat, 4.0, [3.99, 300.01]),
        (copper.conductivity, 4.0, [3.99, 300.01]),
        (copper.conductivity_integral, 4.0, [3.99, 300.01]),
        (copper.temperature_from_specific_enthalpy, 0.0, [-1.0, h_max + 1.0]),
    ]
    for f, good, bad in cases:
        x = np.array([good, *bad, np.nan, np.inf, -np.inf])
        for invalid in x[1:]:
            with pytest.raises(ValueError, match="outside"):
                f(invalid)
        with pytest.raises(ValueError, match="outside"):
            f(x)
        actual = jax.jit(f)(x)
        assert actual[0] == f(good)
        assert np.isnan(actual[1:]).all()


def test_unverified_properties_and_native_conductivity_domains():
    al1100 = load_nist("al1100")
    g10 = load_nist("g10_cr")
    for f in [
        al1100.specific_heat,
        al1100.specific_enthalpy,
        al1100.temperature_from_specific_enthalpy,
        g10.conductivity,
        g10.conductivity_integral,
        from_passport({"kind": "constant_cp", "cp_J_kg_K": 3}).conductivity,
    ]:
        with pytest.raises(ValueError, match="unverified"):
            f(20.0)
        assert np.isnan(jax.jit(f)(20.0))
    # Independent 20 K checkpoints from the Rust oracle's crates/cvtl-materials/tests/curves.rs.
    assert al1100.conductivity(20.0) == pytest.approx(282.62328058, rel=2e-5)
    assert g10.specific_heat(20.0) == pytest.approx(47.17138783, rel=2e-5)
    for material, lo in [
        ("al6061_t6", 1.0),
        ("ss304", 1.0),
        ("g10_cr_normal", 10.0),
        ("g10_cr_warp", 12.0),
    ]:
        m = load_nist(material)
        assert m.conductivity_integral(lo) == 0.0
        assert m.conductivity(lo) > 0.0
        with pytest.raises(ValueError, match="outside"):
            m.conductivity(lo - 0.001)
    with pytest.raises(ValueError, match="unknown"):
        load_nist("unlisted")


def test_nist_archived_catalog_reuses_data_and_rejects_duplicates(tmp_path):
    path = tmp_path / "catalog.csv"
    row = "ofhc_rrr100,cp,4,300,0,1,0,0,0,0,0,0,0,0\n"
    path.write_text(row, encoding="utf-8")
    assert load_nist(COPPER, path).specific_heat(77.045) == 10.0
    path.write_text(row + row, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_nist(COPPER, path)


@pytest.mark.parametrize(
    "model",
    [
        None,
        {"kind": "constant_cp", "cp_J_kg_K": 0.0},
        {"kind": "constant_cp", "cp_J_kg_K": 1.0, "T_max_K": 3.0},
        {"kind": "cp_table", "T_K": [4, 4], "cp_J_kg_K": [1, 2]},
        {"kind": "cp_table", "T_K": [4, 5], "cp_J_kg_K": [1, np.inf]},
        {"kind": "cp_table", "T_K": [4, 5], "cp_J_kg_K": [1]},
        {"kind": "H_table", "T_K": [4, 5], "H_J_kg": [10, 10]},
    ],
)
def test_rejects_invalid_passports(model):
    with pytest.raises(ValueError):
        from_passport(model)


def test_dense_material_inside_jitted_diffrax_solve(copper):
    # For dH/dt=cp(T)*rate, T(t) is exactly the specified linear ramp.
    # Both the RHS and SaveAt callback exercise the dense tables under nested JIT.
    t0, rate = 77.001, 0.024
    saved_times = jnp.linspace(0.0, 1.0, 6)

    def rhs(time, h, args):
        return rate * copper.specific_heat(copper.temperature_from_specific_enthalpy(h))

    def save(time, h, args):
        t = copper.temperature_from_specific_enthalpy(h)
        return t, copper.conductivity(t), copper.conductivity_integral(t)

    @jax.jit
    def solve(h0):
        return diffrax.diffeqsolve(
            diffrax.ODETerm(rhs),
            diffrax.Tsit5(),
            t0=0.0,
            t1=1.0,
            dt0=0.02,
            y0=h0,
            saveat=diffrax.SaveAt(ts=saved_times, fn=save),
            stepsize_controller=diffrax.PIDController(rtol=1e-10, atol=1e-12),
        ).ys

    t, k, integral = solve(copper.specific_enthalpy(t0))
    expected_t = t0 + rate * saved_times
    expected_k, expected_integral = _nist_reference(COPPER, "k", np.asarray(expected_t))
    np.testing.assert_allclose(t, expected_t, rtol=0, atol=1e-8)
    np.testing.assert_allclose(k, expected_k, rtol=5e-10)
    np.testing.assert_allclose(integral, expected_integral, rtol=5e-10)
