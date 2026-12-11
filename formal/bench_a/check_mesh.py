"""Check the archived Bench A trace and separate exact-tableau/traced execution errors."""

import hashlib
import json
from fractions import Fraction as F
from math import inf, nextafter
from pathlib import Path

from formal.bench_a.check import binary64, ceil_atto, cumulative

ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent
FRONTS = (11, 29)
MESH_COLUMNS = ["t0", "t1", "accepted", "next_t0", "made_jump"]
MESH = BENCH / "mesh-inputs.json"
MESH_SHA256 = "2b2be5bde460a203a9076da264142323b6a6f48fb236de5f5bf092ea3c817bc0"


def load(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected frozen bytes in {path.name}")
    return json.loads(raw)


def frozen_inputs():
    ledger = load(
        BENCH / "state-inputs.json",
        "69b2dced9bc9d1c2b88604349ff7eeb3d039e17a80d4016955c67fca866510ee",
    )
    grid = load(BENCH / "grid.json", ledger["grid_sha256"])
    archive = load(BENCH / "window-inputs.json", ledger["window_archive_sha256"])
    table = load(
        ROOT / "formal/inference/forward/kernel-inputs.json",
        "d9ff3e05d4b4cd5183db3ef4a21cc6b1d450c552910d6551fecf4830058ae26e",
    )
    return ledger, grid, archive, table


def accepted_steps(trace):
    if trace["columns"] != MESH_COLUMNS:
        raise ValueError("unexpected trace layout")
    expected_start = F(0)
    accepted = []
    jumps = []
    before = {F(nextafter(t, -inf)): F(nextafter(t, inf)) for t in FRONTS}
    for i, (start_hex, stop_hex, keep, next_hex, made_jump) in enumerate(
        trace["attempts"]
    ):
        start, stop, next_start = map(binary64, (start_hex, stop_hex, next_hex))
        if type(keep) is not bool or type(made_jump) is not bool:
            raise ValueError(f"invalid controller flag at attempt {i}")
        if start != expected_start or not 0 <= start < stop <= 48:
            raise ValueError(f"discontinuous trace at attempt {i}")
        if any(start <= front <= stop for front in FRONTS):
            raise ValueError(f"unclipped heater jump at attempt {i}")
        if made_jump != (keep and stop in before):
            raise ValueError(f"unexpected jump flag at attempt {i}")
        if keep:
            if next_start != before.get(stop, stop):
                raise ValueError("unexpected accepted step transition")
            accepted.append((i, start, stop))
            if made_jump:
                jumps.append(i)
        elif next_start != start:
            raise ValueError("a rejected trial changed the initial time")
        expected_start = next_start
    if (len(trace["attempts"]), len(accepted), expected_start, jumps) != (
        75,
        74,
        48,
        [29, 45],
    ):
        raise ValueError("incomplete accepted trace")
    return accepted


def hermite(start, stop, start_increment, end_increment, theta):
    gap = stop - start
    return start + theta * (
        start_increment
        + theta
        * (
            3 * gap
            - 2 * start_increment
            - end_increment
            + theta * (-2 * gap + start_increment + end_increment)
        )
    )


def replay(steps, table, conductance, background):
    rows = ((), *(tuple(map(F, row)) for row in table["tableau_lower"]))
    diagonal = tuple(map(F, table["tableau_diagonal"]))
    weights = tuple(map(F, table["tableau_output"]))
    abscissae = tuple(map(F, table["stage_abscissae"]))
    if (
        tuple(map(len, rows)) != tuple(range(7))
        or len(diagonal) != 7
        or weights != rows[-1] + diagonal[-1:]
    ):
        raise ValueError("unexpected Kvaerno5 tableau")
    if not (diagonal[0] == 0 and min(diagonal[1:]) > 0):
        raise ValueError("unexpected Kvaerno5 diagonals")
    state = (F(220), F(0), F(0), F(0))
    saved, fronts = [], {}
    overshoots = []
    front_limits = {t: F(nextafter(t, -inf)) for t in FRONTS}
    for attempt, start, stop in steps:
        h = stop - start
        power = 2 if FRONTS[0] < start < FRONTS[1] else 0
        next_front = next((t for t in FRONTS if t > start), None)
        stage = []
        for i, (row, gamma, c) in enumerate(
            zip(rows, diagonal, abscissae, strict=True)
        ):
            stage_time = start + c * h
            held_time = stage_time
            if next_front is not None:
                held_time = min(stage_time, front_limits[next_front])
                if stage_time >= next_front:
                    overshoots.append((attempt, i))
            if (FRONTS[0] <= held_time < FRONTS[1]) != (power == 2):
                raise ValueError("implicit stage used the wrong heater segment")
            base = state[0] + sum(
                weight * inc[0] for weight, inc in zip(row, stage, strict=True)
            )
            denominator = 1 + h * conductance * gamma / 10
            if denominator <= 0:
                raise ValueError("nonpositive implicit stage denominator")
            inc_h = (
                h * (power + background - conductance * (base / 10 - 15)) / denominator
            )
            stage_h = base + gamma * inc_h
            if not 4 < stage_h / 10 < 300:
                raise ValueError("stage outside the affine material segment")
            inc_contact = h * conductance * (stage_h / 10 - 15)
            stage.append((inc_h, h * power, h * background, inc_contact))
        end = tuple(
            v + sum(w * inc[j] for w, inc in zip(weights, stage, strict=True))
            for j, v in enumerate(state)
        )
        if sum((end[1], end[2], -end[3])) != end[0] - 220:
            raise ValueError("exact stagewise energy closure failed")
        while len(saved) <= stop:
            t = len(saved)
            theta = (t - start) / h
            if (theta < 0) != (t in FRONTS):
                raise ValueError("only a heater front uses the outgoing extrapolation")
            saved.append(
                tuple(
                    hermite(x, y, k0, k1, theta)
                    for x, y, k0, k1 in zip(
                        state, end, stage[0], stage[-1], strict=True
                    )
                )
            )
            if t in FRONTS:
                fronts[t] = attempt
        state = end
    if fronts != {11: 30, 29: 47} or len(saved) != 49:
        raise ValueError("unexpected ownership of an observation")
    if overshoots != [(28, 2), (29, 2), (45, 2)]:
        raise ValueError("unexpected set of stage times crossing a heater front")
    if any(h != 220 + p + bg - q for h, p, bg, q in saved):
        raise ValueError("exact observation energy closure failed")
    return saved


def certify(mesh):
    ledger, grid, archive, table = frozen_inputs()
    _, g, _, bg = map(binary64, archive["parameters"])
    saved = replay(accepted_steps(mesh), table, g, bg)
    analytic = [cumulative(t, g, bg) for t in range(49)]
    for rows in (grid["temperatures"], ledger["states"]):
        if [binary64(row[0]) for row in rows] != list(range(49)):
            raise ValueError("unexpected returned observation grid")
    if len(grid["windows"]) != 26 or [row[:2] for row in grid["windows"]] != [
        row[:2] for row in archive["rows"]
    ]:
        raise ValueError("unexpected returned windows")
    temp = max(
        abs(y[0] / 10 - binary64(row[1]))
        for y, row in zip(saved, grid["temperatures"], strict=True)
    )
    discretization_temp = max(
        x[0].error_bound(y[0]) / 10 for x, y in zip(analytic, saved, strict=True)
    )
    flow = []
    discretization_flow = []
    for left, right, power in grid["windows"]:
        a, b = map(binary64, (left, right))
        if not (a.denominator == b.denominator == 1 and 0 <= a < b <= 48):
            raise ValueError("unexpected window endpoint")
        a, b = int(a), int(b)
        integrated = saved[b][3] - saved[a][3]
        flow.append(abs(integrated / (b - a) - binary64(power)))
        discretization_flow.append(
            (analytic[b][2] - analytic[a][2]).error_bound(integrated) / (b - a)
        )
    return {
        "execution_temperature_atto_K": ceil_atto(temp),
        "execution_contact_atto_W": ceil_atto(max(flow)),
        "mesh_temperature_atto_K": ceil_atto(discretization_temp),
        "mesh_contact_atto_W": ceil_atto(max(discretization_flow)),
    }


def main():
    bounds = certify(load(MESH, MESH_SHA256))
    print(json.dumps(bounds, indent=2))


if __name__ == "__main__":
    main()
