from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.bench_a.check_mesh import (
        MESH,
        MESH_SHA256,
        accepted_steps,
        certify,
        load,
    )


def test_fixed_bench_a_mesh_error_budget():
    bounds = certify(load(MESH, MESH_SHA256))
    assert 0 < bounds["execution_temperature_atto_K"] <= 7_393
    assert 0 < bounds["execution_contact_atto_W"] <= 4_733
    assert 0 < bounds["mesh_temperature_atto_K"] <= 17_471_000_000
    assert 0 < bounds["mesh_contact_atto_W"] <= 22_453_000_000


def test_bench_a_clipped_endpoint_is_distinct_from_next_start():
    mesh = load(MESH, MESH_SHA256)
    steps = {attempt: (start, stop) for attempt, start, stop in accepted_steps(mesh)}
    assert steps[29][1] < 11 < steps[30][0]
    assert steps[45][1] < 29 < steps[47][0]
    assert 46 not in steps

    mesh["attempts"][29][1] = mesh["attempts"][29][3]
    with pytest.raises(ValueError, match="unclipped heater jump"):
        accepted_steps(mesh)
