"""PRIDE cold-stage closure (synthetic diagnostics only)."""

import csv
import itertools
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from formal.adaptive_oed.plant import (
    CoupledCryoPlant,
    PlantConfig,
    make_benchmark_scenarios,
)
from formal.adaptive_oed.pride import PridePair, loads
from formal.adaptive_oed.pride_pair import policy


def test_recover_nodes_and_cell_interiors():
    with (ROOT / "formal/adaptive_oed/pride_map.csv").open() as f:
        data = {
            (float(r["P1_W"]), float(r["P2_W"])): (float(r["T1_K"]), float(r["T2_K"]))
            for r in csv.DictReader(f)
        }
    assert len(data) == 30
    for powers, node in data.items():
        assert loads(*node) == pytest.approx(powers, rel=0, abs=1e-10)
    for p in (0, 20, 40, 60):
        for lo, hi in itertools.pairwise((0, 2.5, 5, 10, 15, 20)):
            a, b, c, d = [
                data[k] for k in ((p, lo), (p + 20, lo), (p, hi), (p + 20, hi))
            ]
            for u, v in itertools.product((0.0, 0.3, 0.7, 1.0), repeat=2):
                du, dv, t = [], [], []
                for x, y, z, w in zip(a, b, c, d):
                    du.append((1 - v) * (y - x) + v * (w - z))
                    dv.append((1 - u) * (z - x) + u * (w - y))
                    t.append(
                        (1 - v) * ((1 - u) * x + u * y) + v * ((1 - u) * z + u * w)
                    )
                assert du[0] * dv[1] - du[1] * dv[0] > 0
                assert loads(*t) == pytest.approx(
                    (p + 20 * u, lo + v * (hi - lo)), rel=0, abs=1e-9
                )


def test_no_extrapolation_or_double_count():
    for t in ((29, 15), (55, 22), (55, 1), (90, 19), (float("nan"), 10)):
        with pytest.raises(ValueError):
            loads(*t)
    pair = PridePair(1, 0)
    with pytest.raises(ValueError):
        CoupledCryoPlant(
            replace(make_benchmark_scenarios()[0], t1_coupling_w_per_k=0.01), pride=pair
        )
    assert pair.cooling(300, 300, 65) == 65
    assert (
        pair.cooling(35, 10, 99) < pair.cooling(50, 10, 99) > pair.cooling(70, 10, 99)
    )
    assert pair.balance(52.5, 9.02) == pytest.approx(-40.0)
    assert pair.balance(28.58, 9.42) == pytest.approx(0.0, abs=1e-10)
    assert pair.balance(50, 10) != pair.balance(50, 15)


def test_policy_is_paired():
    for t in (None, 300, 255, 170, 20, 10, 4.5, 3):
        assert policy(t, 2) == 2 * policy(t, 1)
    assert policy(4.5, 1) == policy(255, 1) == 0


def test_sdirk_coupling_and_balance():
    pair = PridePair(1.0, 0.0)
    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(t_init_k=50.0)
    plant = CoupledCryoPlant(sc, config=cfg, pride=pair)
    # Set only the thermal stack cold for a short isolated integrator test.
    plant._temps = [15.0] * 5
    plant._enthalpies = [plant._node_enthalpy_j(i, 15.0) for i in range(5)]
    plant._h_init_total_j = sum(plant._enthalpies)
    h0 = pair.enthalpy(50.0)
    plant._integrate_substep(0.01, 2.0, sc)
    assert plant._energy_ledger_max_residual_w < 1e-6
    assert (pair.enthalpy(plant._t1_k) - h0) / 0.01 == pytest.approx(
        pair.balance(50.0, 15.0), rel=0.005
    )
    assert plant._temps[4] < 15


def test_heavy_head_at_warm_join():
    plant = CoupledCryoPlant(
        make_benchmark_scenarios()[0],
        PlantConfig(t_init_k=52.0),
        pride=PridePair(3.0, 0.0),
    )
    plant._temps = [22.3] * 5
    plant._enthalpies = [plant._node_enthalpy_j(i, 22.3) for i in range(5)]
    plant._h_init_total_j = sum(plant._enthalpies)
    for _ in range(10):
        plant._integrate_substep(0.02, 3.0, plant._require_scenario())
    assert plant._energy_ledger_max_residual_w < 1e-6


def test_fixed_reference_and_smooth_join():
    base = PridePair(1.0, 0.0)
    fixed = replace(base, fixed_t1_for_q2=50.0)
    assert fixed.cooling(40, 8, 7) == fixed.cooling(55, 8, 7)
    for y in (18.0, 21.0, 40.0):
        q = base.cooling(50.0, y, 16.0)
        assert abs(base.cooling(50.0, y + 1e-6, 16.0) - q) < 2e-6
        assert abs(base.cooling(50.0, y - 1e-6, 16.0) - q) < 2e-6
