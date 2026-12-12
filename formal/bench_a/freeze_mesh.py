"""Reproduce the fixed CPU fixture and capture the controller's attempted steps."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from formal.bench_a.check_mesh import MESH_COLUMNS, ROOT, accepted_steps, frozen_inputs

CONTROLLER_SOURCES = {
    "diffrax._integrate": "12bdbfacd7211afd0317c695429f8338a164b553d3abac4934971b844a7913d0",
    "diffrax._step_size_controller.clip": "5a0e6ebb6da7e5d54420b19e5461c85601e4f9b6b60710e993363e0998cf9774",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ledger, grid, archive, table = frozen_inputs()
    for name, digest in ledger["source_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"source differs from the frozen fixture: {name}")
    for name, expected in (
        archive["versions"] | table["execution_dependency_versions"]
    ).items():
        if importlib.metadata.version(name) != expected:
            raise ValueError(f"dependency version differs from the freeze: {name}")

    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path[:0] = [str(ROOT / "python/tests"), str(ROOT / "python/src")]
    import conftest
    import diffrax
    import jax
    import numpy as np
    from cvtl_v2.balance import window_balance

    sources = CONTROLLER_SOURCES | table["execution_sources_sha256"]
    for name, digest in sources.items():
        path = Path(importlib.import_module(name).__file__)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"dependency source differs from the freeze: {name}")
    tableau = diffrax.Kvaerno5.tableau
    if (
        [row.tolist() for row in tableau.a_lower] != table["tableau_lower"]
        or tableau.a_diagonal.tolist() != table["tableau_diagonal"]
        or tableau.b_sol.tolist() != table["tableau_output"]
        or tableau.c.tolist() != table["stage_abscissae"][1:]
        or not tableau.fsal
        or tableau.ssal
    ):
        raise ValueError("unexpected runtime Kvaerno5 tableau")

    def hexf(value):
        return float(value).hex()

    bench = conftest.bench_a.__wrapped__()
    if [hexf(x) for x in bench.parameters] != archive["parameters"]:
        raise ValueError("unexpected Bench A parameters")

    stock = conftest.a_tight.__wrapped__(bench)
    stock.states_j.block_until_ready()
    attempted = []
    adapt = diffrax.ClipStepSizeController.adapt_step_size

    def record(t0, t1, keep, next_t0, made_jump):
        attempted.append(
            [hexf(t0), hexf(t1), bool(keep), hexf(next_t0), bool(made_jump)]
        )

    def capture(self, t0, t1, *args, **kwargs):
        result = adapt(self, t0, t1, *args, **kwargs)
        jax.debug.callback(record, t0, t1, *result[:2], result[3], ordered=True)
        return result

    jax.clear_caches()
    with patch.object(diffrax.ClipStepSizeController, "adapt_step_size", capture):
        traced = conftest.a_tight.__wrapped__(bench)
        traced.states_j.block_until_ready()
        jax.effects_barrier()

    mesh = {"columns": MESH_COLUMNS, "attempts": attempted}
    accepted_steps(mesh)
    for key in ("times_s", "states_j", "temperatures_k", "accepted_times_s"):
        plain, captured = (np.asarray(getattr(run, key)) for run in (stock, traced))
        if (
            plain.shape != captured.shape
            or plain.dtype != captured.dtype
            or plain.tobytes() != captured.tobytes()
        ):
            raise ValueError(f"enabling capture changed {key}")
    if jax.default_backend() != "cpu" or stock.states_j.dtype != np.float64:
        raise ValueError("expected the CPU binary64 run")
    finite_times = np.asarray(stock.accepted_times_s)
    finite_times = finite_times[np.isfinite(finite_times)]
    if [row[3] for row in attempted if row[2]] != [hexf(x) for x in finite_times]:
        raise ValueError("captured accepted times mismatch stock solver diagnostics")
    states = [
        [hexf(t), *(hexf(state[k]) for k in (0, 2, 3))]
        for t, state in zip(stock.times_s, stock.states_j, strict=True)
    ]
    temperatures = [
        [hexf(x) for x in row]
        for row in zip(stock.times_s, *stock.temperatures_k.T, strict=True)
    ]
    readout = window_balance(bench.model, stock, bench.windows_s).qc_w
    windows = [
        [hexf(a), hexf(b), hexf(q)]
        for (a, b), q in zip(bench.windows_s, readout, strict=True)
    ]
    if (states, temperatures, windows) != (
        ledger["states"],
        grid["temperatures"],
        grid["windows"],
    ):
        raise ValueError("reproduced outputs differ from the frozen states or readout")
    args.output.write_text(json.dumps(mesh, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
