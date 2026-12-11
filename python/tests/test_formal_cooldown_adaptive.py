"""Rate-driven window selection and replay regressions."""

import json
from fractions import Fraction as F
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from formal.holdout.cooldown_adaptive import (
        Budget,
        adaptive_plan,
        choose_duration,
        main,
        parse_policy,
    )


def band():
    return {
        "temperature_band_K": [3, 300],
        "maximum_span_K": 1,
        "endpoint_error_J": 4,
        "timing_coefficient_J_s_per_K": 0,
        "power_floor_W": 0,
        "capacity_error_J_per_K": 0,
        "drift_W_per_s": 0,
        "curve_slope_W_per_K": 0,
    }


def policy():
    return {
        "minimum_s": 2,
        "maximum_s": 8,
        "quantum_s": 1,
        "lookback_s": 4,
        "rate_margin_K_per_s": 0,
        "bands": [band()],
    }


def record(t, value, *, delivery=None, quality="good", channel="T2"):
    return {
        "t_s": t,
        "available_at_s": t if delivery is None else delivery,
        "channel": channel,
        "value": value,
        "quality": quality,
    }


def test_slow_region_allows_precision_and_fast_region_is_kept_as_diagnostic():
    parsed = parse_policy(policy(), (3, 300))
    budget = parsed.bands[0].budget
    assert choose_duration(parsed, budget, F(1, 10), 1, 1) == (4, "within_model_budget")
    assert choose_duration(parsed, budget, F(1, 3), 1, 1) == (3, "budget_unreachable")
    assert choose_duration(parsed, budget, F(1), 1, 1) == (2, "span_unreachable")
    # Uncertain heat capacity makes the power target fail even at qualified span.
    budget = Budget(4, 0, 0, 10, 0, 0)
    assert choose_duration(parsed, budget, F(1, 10), 1, 1) == (8, "budget_unreachable")


def test_exact_search_matches_exhaustive_search_with_rate_and_drift():
    parsed = parse_policy(policy(), (3, 300))
    for budget in (Budget(0, 0, 0, 0, 0, 0), Budget(4, 3, 2, 1, F(1, 7), 2)):
        for rate in map(F, ("0", "1/10", "1/4", "1/2", "1")):
            for target in map(F, ("0", "2", "4", "10")):
                options = [F(n) for n in range(2, 9) if n * rate <= 1]
                chosen, status = choose_duration(parsed, budget, rate, 1, target)
                qualified = [n for n in options if budget.at(n, rate) <= target]
                if qualified:
                    assert (chosen, status) == (min(qualified), "within_model_budget")
                elif options:
                    assert (chosen, status) == (
                        min(options, key=lambda n: budget.at(n, rate)),
                        "budget_unreachable",
                    )
                else:
                    assert (chosen, status) == (2, "span_unreachable")


def test_replay_uses_only_delivered_primary_values_and_keeps_bad_edges():
    protocol = {
        "temperature_coordinate": "T2",
        "plan_settings": {"temperature_domain_K": [3, 300]},
        "window_defaults": {
            "maximum_span_K": 2,
            "maximum_capacity_half_width_W": 1,
        },
        "adaptive_window_policy": policy(),
    }
    rows = [
        record(0, None, quality="bad"),
        record(1, "20.1"),
        record(2, "20"),
        record(3, "19", delivery=7),
        record(5, "17", delivery=8),
        record(6, "17"),
        record(7, "17"),
        record(8, "16", channel="external"),
        record(9, None, quality="bad"),
    ]
    plan, forecast = adaptive_plan(protocol, {"records": rows})
    assert [w["window_s"] for w in plan["windows"]] == [
        ["0", "2"],
        ["2", "6"],
        ["6", "8"],
        ["8", "9"],
    ]
    assert [d["planning_status"] for d in forecast] == [
        "rate_unavailable",
        "within_model_budget",
        "span_unreachable",
        "short_terminal_window",
    ]
    assert forecast[1]["planning_rate_K_per_s"] == F(1, 10)
    assert forecast[1]["planning_half_width_W"] == 1
    # Nominal time 5 is not used at start 6 because delivery is stamped 8.
    assert forecast[2]["planning_rate_K_per_s"] == F(3, 4)


def test_rate_stops_driving_the_selector_when_measurements_are_stale():
    config = policy()
    config["lookback_s"] = "1.5"
    protocol = {
        "temperature_coordinate": "T2",
        "plan_settings": {"temperature_domain_K": [3, 300]},
        "window_defaults": {"maximum_span_K": 1, "maximum_capacity_half_width_W": 1},
        "adaptive_window_policy": config,
    }
    _, forecast = adaptive_plan(
        protocol,
        {
            "records": [
                record(0, 20),
                record(1, 20),
                record(8, 19),
            ]
        },
    )
    assert len(forecast) == 4
    assert all(row["planning_rate_K_per_s"] is None for row in forecast)


def test_cli_serializes_an_exact_noninteger_rate(tmp_path, capsys):
    protocol = tmp_path / "policy.json"
    protocol.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "temperature_coordinate": "T2",
                "plan_settings": {"temperature_domain_K": [3, 300]},
                "window_defaults": {
                    "maximum_span_K": 1,
                    "maximum_capacity_half_width_W": 1,
                },
                "adaptive_window_policy": policy(),
            }
        )
    )
    journal = tmp_path / "journal.json"
    journal.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "records": [
                    record(0, "20.1"),
                    record(1, 20),
                    record(6, None, quality="bad"),
                ],
            }
        )
    )
    main([str(protocol), str(journal)])
    result = json.loads(capsys.readouterr().out)
    assert result["window_forecast"][1]["planning_rate_K_per_s"] == "1/10"
    assert result["windows"][1]["window_s"] == ["2", "6"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"quantum_s": 0},
        {"lookback_s": True},
        {"bands": [band() | {"timing_coefficient_J_s_per_K": -1}]},
        {"bands": [band() | {"temperature_band_K": [4, 300]}]},
        {
            "bands": [
                band() | {"temperature_band_K": [3, 100]},
                band() | {"temperature_band_K": [110, 300]},
            ]
        },
    ],
)
def test_malformed_policies_are_rejected(overrides):
    with pytest.raises(ValueError):
        parse_policy(policy() | overrides, (3, 300))
