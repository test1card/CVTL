"""Exact synthetic checks for the Bench B residual-primitive certificate."""

from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def bench_b_checker(monkeypatch):
    checker = Path(__file__).resolve().parents[2] / "formal/bench_b"
    monkeypatch.syspath_prepend(str(checker))
    import enclosure
    import windows

    return enclosure, windows


def make_model(enclosure, *, cp=(2, 2, 2), k=(1, 1, 1), background=0.5):
    table = enclosure.CopperTable(
        {"knots": (4, 10, 300), "cp": cp, "k": k, "karea": (0, 0, 0)}
    )
    return enclosure.Model(
        {
            "pvec": (1, 0.125, 1, background),
            "masses": (1, 1, 1),
            "geom": (0.0625, 0.0625),
        },
        table,
    )


def test_zero_mean_defect_reduces_the_step_budget(bench_b_checker):
    enclosure, _ = bench_b_checker
    model = make_model(enclosure, background=2.5625)
    temperatures = [
        enclosure.Polynomial((F("8.5"),)),
        enclosure.Polynomial((F("8.5"),)),
        enclosure.Polynomial((F(8), F(1))),
    ]
    # The only nonzero residuals are (1/16)*(1/2-t) and (3/16)*(t-1/2).
    rough, flux_integral, flux_radius = model.defect_step(temperatures, F(1), F(0))
    assert rough == F(1, 8)
    assert flux_radius == 0
    assert flux_integral == model.enthalpy_change(temperatures) == (0, 0, 2)
    assert model.corrected_step(temperatures, F(1), rough, F(0)) == (
        F(1, 128),
        F(1, 16),
    )


def test_signed_flux_integrals_cancel_at_a_material_knot(bench_b_checker):
    enclosure, _ = bench_b_checker
    model = make_model(enclosure, cp=(2, 4, 4), k=(1, 3, 3))
    temperatures = [
        enclosure.Polynomial((F(9), F(2))),
        enclosure.Polynomial((F(10),)),
        enclosure.Polynomial((F(9),)),
    ]
    # For T0=9+2t the mean primitive relative to K(10) is 1/36.
    # Choose the heater so that the initial and final enthalpy difference
    # exactly equals total net input, despite a nonzero signed defect inside.
    heater = F(47, 6) + model.geometry[0] / 36
    expected_flux = (
        F(47, 6),
        model.geometry[0] / 36 - model.geometry[1] * F(17, 6),
        model.background + model.geometry[1] * F(17, 6) - 5 * model.contact,
    )
    _, flux, remainder = model.defect_step(temperatures, F(1), heater)
    assert (
        sum(abs(a - b) for a, b in zip(flux, expected_flux, strict=True)) <= remainder
    )
    left, right = (
        model.defect_step(
            [enclosure.restrict(p, start, F(1, 2)) for p in temperatures],
            F(1, 2),
            heater,
        )
        for start in (F(0), F(1, 2))
    )
    assert left[2] == right[2] == 0
    assert tuple(a + b for a, b in zip(left[1], right[1], strict=True)) == expected_flux
    enthalpy = model.enthalpy_change(temperatures)
    assert enthalpy[0] == expected_flux[0]
    middle_enthalpy = model.masses[0] * (
        model.table.enthalpy(F(10)) - model.table.enthalpy(F(9))
    )
    before_knot = middle_enthalpy - left[1][0]
    after_knot = enthalpy[0] - middle_enthalpy - right[1][0]
    assert before_knot < 0 < after_knot
    assert before_knot + after_knot == 0


@pytest.mark.parametrize("endpoint", [4, 300])
def test_correction_falls_back_at_a_material_boundary(bench_b_checker, endpoint):
    enclosure, _ = bench_b_checker
    model = make_model(enclosure)
    temperatures = [enclosure.Polynomial((F(x),)) for x in (endpoint, 8, 8)]
    assert model.corrected_step(temperatures, F(1), F(1, 8), F(0)) == (F(1, 8), 0)


def test_window_and_temperature_charges_for_partial_steps(bench_b_checker):
    enclosure, windows = bench_b_checker
    model = make_model(enclosure)
    # At (8,8,8) the 1/2 W background exactly compensates the contact.
    # A nonzero correction allowance on the first step is conservative for
    # this constant solution. This isolates restoration from solver error.
    data = {
        "start": np.array([0.0, 1.0]),
        "stop": np.array([1.0, 2.0]),
        "h": np.ones(2),
        "y": np.full((2, 3), 8.0),
        "Q": np.zeros((2, 3, 3)),
    }
    times = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
    candidate = {
        "times": times,
        "temps": np.tile([8.0, 8.0, 8.0, 4.0], (len(times), 1)),
        "windows": np.array([[0.25, 0.75], [0.5, 1.5], [1.0, 2.0]]),
        "qc": np.full(3, 0.5),
    }
    steps = [enclosure.StepEnclosure(0, F(1, 16)), enclosure.StepEnclosure(0, 0)]
    rows, trajectory = windows.window_budgets(data, candidate, model, steps, F(0))
    expected = [F(1, 256), F(1, 512), F(0)]  # (G / C) * radius * covered fraction
    for column in (
        "centered_readout_bound_W",
        "sensitivity_bound_W",
        "sink_bound_W",
        "absolute_error_bound_W",
    ):
        assert [row[column] for row in rows] == expected
    for row in trajectory:
        charge = F(1, 32) if 0 < row["time_s"] < 1 else F(0)
        assert row["absolute_error_bound_K"] == [charge, charge, charge, 0]
