from fractions import Fraction
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from formal.holdout.cooldown_coverage import coverage


def test_connected_thermometry_separate_power_and_temperature_gaps():
    points = [
        {
            "window_s": (0, 3),
            "T2_support_K": (7, 302),
            "T2_visited_K": (85, 302),
            "status": "qualified",
            "Q2_status": "unresolved",
        },
        {"window_s": (3, 5), "T2_support_K": (20, 100), "T2_visited_K": (50, 90)},
        {
            "window_s": (5, 6),
            "T2_support_K": (3, 60),
            "T2_visited_K": (3, 20),
            "status": "qualified",
            "Q2_status": "qualified",
        },
    ]
    result = coverage((0, 6), (4, 300), [points[2], points[0], points[1], points[0]])
    therm, net, ref = (result[key] for key in ("thermometry", "N", "Q2"))
    assert therm["time_gaps_s"] == [] and therm["covered_time_s"] == [(0, 6)]
    assert therm["temperature_gaps_K"] == [(20, 50)]
    assert therm["visited_temperature_K"] == [(4, 20), (50, 300)]
    assert therm["temperature_fraction"] == Fraction(266, 296)
    assert net["time_gaps_s"] == [(3, 5)] and net["time_fraction"] == Fraction(2, 3)
    assert net["temperature_gaps_K"] == [(20, 85)]
    assert ref["covered_time_s"] == [(5, 6)] and ref["covered_duration_s"] == 1
    assert ref["visited_temperature_K"] == [(4, 20)] and ref["visited_span_K"] == 16


def test_clipped_time_cannot_reuse_whole_window_visit():
    point = {
        "window_s": (-1, 2),
        "T2_support_K": (4, 300),
        "T2_visited_K": (4, 300),
        "status": "qualified",
    }
    report = coverage((0, 5), (4, 300), [point, point | {"window_s": (6, 8)}])
    assert "Q2" not in report
    assert report["N"]["covered_time_s"] == [(0, 2)]
    assert report["N"]["time_gaps_s"] == [(2, 5)]
    assert report["thermometry"]["temperature_gaps_K"] == [(4, 300)]
    assert report["N"]["temperature_fraction"] == 0


def test_singleton_visit_and_no_interpolation_through_unmeasured_time():
    points = [
        {
            "window_s": ("1/3", "2/3"),
            "T2_support_K": (4, 300),
            "T2_visited_K": (30, 30),
        },
        {
            "window_s": (1, 2),
            "T2_support_K": (4, 300),
            "T2_visited_K": None,
            "Q2_status": "unresolved",
        },
    ]
    report = coverage((0, Fraction(2)), (4, 300), points)
    assert report["thermometry"]["time_gaps_s"] == [
        (0, Fraction(1, 3)),
        (Fraction(2, 3), 1),
    ]
    assert report["thermometry"]["visited_temperature_K"] == [(30, 30)]
    assert report["thermometry"]["temperature_gaps_K"] == [(4, 30), (30, 300)]
    assert report["thermometry"]["temperature_fraction"] == 0
    assert report["N"]["covered_time_s"] == [] and report["Q2"]["time_gaps_s"] == [
        (0, 2)
    ]
    assert coverage((0, 2), (4, 300), [])["thermometry"]["time_gaps_s"] == [(0, 2)]


def test_consistency_and_exact_numbers():
    with pytest.raises(ValueError, match="certified T2 support"):
        coverage(
            (0, 2),
            (4, 300),
            [{"window_s": (0, 1), "T2_support_K": (4, 50), "T2_visited_K": (4, 51)}],
        )
    with pytest.raises(ValueError, match="certified T2 support"):
        coverage((0, 2), (4, 300), [{"window_s": (0, 1), "T2_visited_K": (4, 30)}])
    with pytest.raises(ValueError, match="exact rational"):
        coverage((0, 0.1), (4, 300), [])
    with pytest.raises(ValueError, match="order"):
        coverage((0, 2), (300, 4), [])


def test_300_to_3_kelvin_keeps_unvisited_last_kelvin_open():
    report = coverage(
        (0, 100),
        (3, 300),
        [
            {
                "window_s": (0, 100),
                "T2_support_K": (3, 300),
                "T2_visited_K": (4, 300),
                "status": "qualified",
                "Q2_status": "unresolved",
            }
        ],
    )
    for role in ("thermometry", "N"):
        assert report[role]["time_fraction"] == 1
        assert report[role]["temperature_gaps_K"] == [(3, 4)]
        assert report[role]["temperature_fraction"] == Fraction(296, 297)
    assert report["Q2"]["temperature_gaps_K"] == [(3, 300)]
