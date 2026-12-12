"""Reproduce the fixed CPU run and certify its displayed Bench C values."""

import json
from contextlib import redirect_stdout
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch

import compare
import numpy as np
from defect import Material, defect_budget
from scipy.integrate import solve_ivp
from window_certificate import window_budgets

HERE = Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(reconstruction_path, candidate_path):
    bench = compare.bench_c.__wrapped__()
    m = bench.model
    if not (
        m.mode == "coupled_stage2"
        and m.stage2_mass_kg == 0.8
        and m.stage2_background_w == 0.14
        and tuple(m.stage1_k.values) == (51,)
        and tuple(m.fixed_masses_kg) == (0, 0, 0)
        and tuple(m.background_fractions) == (0.25, 0.5, 0.25)
        and tuple(bench.initial_k) == (11, 10, 9, 8)
    ):
        raise ValueError("fixture data mismatch")
    r, c = m.background_paths
    if not (
        r.node == 1
        and r.emissivity_area_m2 == 0.008
        and r.conductance_w_k == 0
        and tuple(r.source_k.values) == (77,)
        and c.node == 2
        and c.conductance_w_k == 0.002
        and c.emissivity_area_m2 == 0
        and tuple(c.source_k.values) == (45,)
        and m.stage2_material._cp.constant_from_zero
        and np.all(m.stage2_material._cp.y == 18)
    ):
        raise ValueError("background or stage heat capacity mismatch")
    segments = []

    def record(*args, **kwargs):
        sol = solve_ivp(*args, **kwargs)
        if not sol.success:
            raise ValueError(sol.message)
        if kwargs["rtol"] != 1e-12:
            return sol
        for out in sol.sol.interpolants:
            if out.Q.shape != (8, 3) or out.y_old.shape != (8,):
                raise ValueError("unexpected Radau dense output")
            segments.append(
                (
                    out.t_old,
                    out.t,
                    out.h,
                    out.y_old.copy(),
                    out.Q.copy(),
                    kwargs["args"][0],
                )
            )
        return sol

    with (
        patch.object(compare, "solve_ivp", side_effect=record),
        candidate_path.open("w") as stream,
        redirect_stdout(stream),
    ):
        compare.main()
    start, stop, h, y, Q, p = map(np.array, zip(*segments, strict=True))
    cu = bench.model.materials[0]
    if not all(c is cu for c in bench.model.materials):
        raise ValueError("Bench C requires one copper material")
    cp = cu._cp
    k = cu._k
    if not (cp.linear and k.linear and np.array_equal(cp.t, k.t)):
        raise ValueError("Bench C requires a common linear material grid")
    np.savez(
        reconstruction_path,
        start=start,
        stop=stop,
        h=h,
        y=y,
        Q=Q,
        p=p,
        knots=cp.t,
        cp=cp.y,
        k=k.y,
        karea=k.area,
        pvec=bench.parameters,
        masses=np.array(bench.model.mass_fractions),
        geom=np.array([v.area_over_length_m for v in bench.model.links]),
        bsplit=np.array(bench.model.background_fractions),
    )


def candidate_digest(run):
    """Fixed order and little-endian float64 encoding of all displayed target inputs."""
    rows = run["per_window"]
    arrays = [
        run["trajectory"]["times_s"],
        run["trajectory"]["diffrax_K"],
        [row["window_s"] for row in rows],
        [[row["diffrax_W"][name] for name in compare.TARGETS] for row in rows],
    ]
    blocks = [np.asarray(a, dtype="<f8") for a in arrays]
    if [a.shape for a in blocks] != [(55,), (55, 4), (26, 2), (26, 4)]:
        raise ValueError("unexpected Bench C dimensions")
    return sha256(b"".join(a.tobytes(order="C") for a in blocks)).hexdigest()


def main():
    frozen = json.loads((HERE / "certificate-inputs.json").read_text())
    sources = {name: compare.ROOT / name for name in frozen["source_sha256"]}
    source_hashes = {name: digest(path) for name, path in sources.items()}
    if source_hashes != frozen["source_sha256"]:
        changed = [
            name
            for name in sources
            if source_hashes[name] != frozen["source_sha256"][name]
        ]
        raise ValueError(
            f"source differs from the frozen Bench C inputs: {', '.join(changed)}"
        )
    checkers = {
        name: HERE / name
        for name in (
            "certify.py",
            "defect.py",
            "window_certificate.py",
            "certificate-inputs.json",
        )
    }
    stability = HERE.parent / "numerics/ThermalStability.lean"
    checker_hashes = {name: digest(path) for name, path in checkers.items()}
    stability_hash = digest(stability)
    base = compare.ROOT / ".local/formal/bench_c"
    base.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="certificate.", dir=base))
    reconstruction_path = directory / "reconstruction.npz"
    candidate_path = directory / "candidate.json"
    freeze(reconstruction_path, candidate_path)
    run = json.loads(candidate_path.read_text())
    provenance = {
        "source_sha256": run["sha256"],
        "versions": run["versions"],
        "backend": run["backend"],
        "candidate_sha256": candidate_digest(run),
        "reconstruction_sha256": digest(reconstruction_path),
    }
    for key in (
        "source_sha256",
        "backend",
        "versions",
        "candidate_sha256",
        "reconstruction_sha256",
    ):
        if provenance[key] != frozen[key]:
            raise ValueError(
                f"frozen Bench C mismatch in {key}, details saved in {directory}"
            )
    with np.load(reconstruction_path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    if len(data["start"]) != frozen["radau_steps"]:
        raise ValueError("incomplete Radau trajectory")

    material = Material(data)
    defect = defect_budget(data, material)
    targets = window_budgets(data, material, defect, run)
    if max(targets["max_candidate_error_W"]) > Fraction(1, 10**6):
        raise ValueError("at least one certified mean error exceeds one microwatt")
    snapshots = {**sources, **checkers, "ThermalStability.lean": stability}
    before = {
        **source_hashes,
        **checker_hashes,
        "ThermalStability.lean": stability_hash,
    }
    if {name: digest(path) for name, path in snapshots.items()} != before:
        raise ValueError("Bench C sources changed while the certificate was running")
    provenance["checker_sha256"] = checker_hashes
    provenance["stability_lean_sha256"] = stability_hash
    report = {
        "status": "VALIDATED_NUMERIC_BOUND",
        "model": "continuous real ODE of the frozen piecewise-linear binary64 material tables",
        "mathematical_basis": "piecewise enthalpy L1 contraction and the supported IVP in CERTIFICATE.md",
        "provenance": provenance,
        "defect": defect,
        "window_budgets": targets,
    }
    path = directory / "certificate.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False, default=str) + "\n")
    for name, bound in zip(
        compare.TARGETS, targets["max_candidate_error_W"], strict=True
    ):
        print(f"{name}: {float(bound * 10**6):.9f} microW (rounded display)")
    print(f"Exact certificate: {path}")


if __name__ == "__main__":
    main()
