"""Run the frozen offline OED-1 matrix and write reproducible CSV/JSON evidence."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from time import perf_counter

for _thread_setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                        "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_thread_setting, "1")

import jax
import jax.numpy as jnp
import numpy as np

from . import oed
from ._oed_parity import (
    HEATER_MASS_KG,
    ROOT,
    compare_frozen,
    estimate_layouts,
    part_map,
)
from ._oed_stats import (
    channel_factors,
    posterior_from_factors,
    target_uncertainty,
)
from ._oed_thermal import make_forward

SOLVER = {"rtol": 1e-8, "atol": 1e-10, "max_steps": 8192}


def _json(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _describe(values):
    return [float(v) for v in np.quantile(values, [0, 0.5, 1])]


def _csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _source_hashes():
    paths = [*sorted((ROOT / "python/src/cvtl_v2").glob("*.py")),
             ROOT / "python/uv.lock", ROOT / "data/materials/nist.csv",
             ROOT / "tools/contact_flow/analyze.py"]
    return {str(p.relative_to(ROOT)): _sha(p.read_bytes()) for p in paths}


def _protocol(assemblies):
    return {
        "schema_version": 1, "origin": "test_only", "boundary_mode": "stage2_boundary",
        "parameter_names": oed.PARAMETERS, "prior_sd": oed.PRIOR_SD, "blocks": oed.BLOCKS,
        "noise": oed.NOISE, "layouts": oed.LAYOUTS, "external": oed.EXTERNAL,
        "part_maps": {label: part_map(layout) for label, layout in oed.LAYOUTS.items()},
        "nominal_heater_mass_kg_for_passport": HEATER_MASS_KG,
        "scenario_assemblies": [asdict(x) for x in assemblies],
        "second_stage_ramp_s": oed.SPEEDS, "excitation_programs": oed.EXCITATIONS,
        "pulses_s_W": oed.PULSES, "obs_step_s": 3, "bias_window_step_s": 24,
        "times_s": oed.TIMES_S.tolist(), "windows_s": oed.WINDOWS.tolist(),
        "band_limits_K": oed.BOUNDARIES, "solver": SOLVER,
        "forcing": {f"{speed}:{mode}": oed.forcing_for(speed, mode).tolist()
                    for speed in oed.SPEEDS for mode in oed.EXCITATIONS},
    }


def _stat_matrix(scenario, jac_obs, jac_targets, forcing):
    bands = oed.window_bands(forcing[:, 0])
    prior = np.array(oed.PRIOR_SD)
    groups = oed.BLOCKS
    rows, spectra, block_rows = [], [], []
    min_ordering_witness, min_eig_change = 0.0, 0.0
    nested_checks = 0
    for noise, settings in oed.NOISE.items():
        f = channel_factors(jac_obs, oed.TIMES_S[oed.OBS_IDX], prior, **settings)
        posteriors = {}
        for layout, names in oed.LAYOUTS.items():
            for external, extra in oed.EXTERNAL.items():
                indices = [oed.OBSERVATIONS.index(n) for n in (*names, *extra)]
                fit = posterior_from_factors(f[indices], prior)
                posteriors[frozenset(indices)] = (fit.posterior, fit.eig)
                sig, variance = target_uncertainty(jac_targets, fit.posterior, groups)
                eig = np.asarray(fit.eigenvalues) - 1.0  # data-only, excluding unit prior
                key = {**scenario, "noise": noise, "layout": layout, "external": external}
                spectra.append({**key, "EIG_nats": float(fit.eig), "fisher_eigenvalues": eig.tolist(),
                                "whitened_eigenvectors_columns": fit.eigenvectors.tolist(),
                                "sd_post_over_prior": (np.sqrt(np.diag(fit.posterior)) / prior).tolist()})
                for band in oed.BANDS:
                    selected = bands == band
                    net_le_abs = int(np.count_nonzero(sig[selected, 0] <= sig[selected, 1]))
                    for col_index, target in enumerate(("qc_minus_background", "qc")):
                        vals = sig[selected, col_index] * 1000
                        low, mid, high = _describe(vals)
                        rows.append({**key, "band_K": band, "target": target, "windows": int(sum(selected)),
                                     "net_sd_le_abs_windows": net_le_abs,
                                     "min_mW": low, "median_mW": mid, "max_mW": high,
                                     "EIG_nats": float(fit.eig), "fisher_rank_above_1": int(sum(eig > 1))})
                        for block, values in variance.items():
                            block_rows.append({**key, "band_K": band, "target": target, "block": block,
                                               "mean_signed_mW2": float(values[selected, col_index].mean()*1e6),
                                               "total_mean_mW2": float((vals**2).mean())})
        for added, (p_added, e_added) in posteriors.items():
            for base, (p_base, e_base) in posteriors.items():
                if base < added:
                    nested_checks += 1
                    min_eig_change = min(min_eig_change, float(e_added - e_base))
                    min_ordering_witness = min(min_ordering_witness,
                                               float(np.linalg.eigvalsh(p_base - p_added)[0]))
    return rows, spectra, block_rows, {
        "nested_checks": nested_checks, "min_posterior_difference_lambda": min_ordering_witness,
        "min_eig_increase_nats_or_zero": min_eig_change,
    }


def _paired(rows, spectra):
    paired, block_pairs = [], []
    lookup = {}
    keys = ("assembly", "speed", "noise", "layout", "external", "band_K", "target")
    for row in rows:
        k = tuple(row[name] for name in keys)
        if row["excitation"] == "E0_free":
            lookup[k] = row
        else:
            base = lookup[k]
            if row["windows"] != base["windows"]:
                raise ValueError("different paired window counts")
            paired.append({**dict(zip(keys, k, strict=True)), "windows": row["windows"],
                           "free_median_mW": base["median_mW"], "probe_median_mW": row["median_mW"],
                           "probe_minus_free_mW": row["median_mW"] - base["median_mW"]})
    lookup = {}
    keys = keys[:-2]
    for row in spectra:
        k = tuple(row[name] for name in keys)
        sd = np.array(row["sd_post_over_prior"])
        if row["excitation"] == "E0_free":
            lookup[k] = sd
        else:
            for block, idx in oed.BLOCKS.items():
                # Geometric-mean marginal SD ratio, not a determinant of a block.
                ratio = np.exp(np.mean(np.log(sd[list(idx)] / lookup[k][list(idx)])))
                block_pairs.append({**dict(zip(keys, k, strict=True)), "block": block,
                                    "probe_to_free_sd_ratio": float(ratio)})
    return paired, block_pairs


def _layout_pairs(rows):
    # Primary noise hypothesis and no extra channels; secondary factorial cells
    # are available at the same matched resolution in uncertainty.csv.
    keys = ("assembly", "speed", "excitation", "band_K", "target")
    groups = {}
    for row in rows:
        if row["noise"] == "ar1" and row["external"] == "none":
            key = tuple(row[name] for name in keys)
            groups.setdefault(key, {})[row["layout"]] = row
    for key, by_layout in groups.items():
        for a, b in combinations(oed.LAYOUTS, 2):
            left, right = by_layout[a], by_layout[b]
            if left["windows"] != right["windows"]:
                raise ValueError("different counts in matched layout comparison")
            yield {**dict(zip(keys, key, strict=True)), "a": a, "b": b, "windows": left["windows"],
                   "median_b_minus_a_mW": right["median_mW"] - left["median_mW"],
                   "eig_b_minus_a_nats": right["EIG_nats"] - left["EIG_nats"]}


def _load_calibration(path):
    """Explicit, owner-prepared parameter bridge; no automatic reuse of held-out signals."""
    record = json.loads(path.read_bytes())
    if set(record) != {"name", "nodes", "center", "cae_report_sha256"}:
        raise ValueError("calibration requires name, nodes, center, cae_report_sha256")
    name = record["name"]
    sha = record["cae_report_sha256"]
    if (not isinstance(name, str) or not name or not name.isascii()
            or not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)):
        raise ValueError("invalid calibration name or SHA-256")
    nodes, center = np.asarray(record["nodes"], dtype=float), np.asarray(record["center"], dtype=float)
    if (nodes.shape != (6,) or not np.isfinite(nodes).all() or np.any(nodes <= 0)
            or abs(nodes[:3].sum() - 0.972) > 1e-12 or center.shape != (len(oed.PARAMETERS),)
            or not np.isfinite(center).all() or np.any(center[13:] != 0)):
        raise ValueError("invalid calibration: fixed copper mass, valid nodes and zero offset/gain centers required")
    # Spatial baseline uses the declared nominal copper passport. Reject unrepresented
    # enthalpy changes instead of reporting them as spatial bias.
    if np.any(center[:4] != 0):
        raise ValueError("calibration must retain nominal NIST cp for the spatial parity baseline")
    return (oed.Assembly(name, "cae_calibrated", "cae_calibrated", tuple(nodes), tuple(center)),), sha


def run(output, calibration=None):
    start = perf_counter()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite an existing run: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if calibration is None:
        assemblies, cae_sha = tuple(oed.assemblies()), None
    else:
        assemblies, cae_sha = _load_calibration(Path(calibration))
    protocol = {**_protocol(assemblies), "cae_report_sha256": cae_sha}
    forward = make_forward(oed.TIMES_S, oed.JUMPS_S, **SOLVER)

    def with_aux(theta, nodes, forcing):
        obs_targets, run_result = oed.design_outputs(forward, theta, nodes, forcing)
        return obs_targets, run_result

    differentiate = jax.jit(jax.jacfwd(with_aux, has_aux=True), backend="cpu")
    all_rows, spectra, blocks, bias, case_stats = [], [], [], [], []
    # Stage beside the final destination; publish the directory only after every gate.
    with tempfile.TemporaryDirectory(prefix=".oed1-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        (stage / "protocol.json").write_bytes(_json(protocol))
        for case in assemblies:
            for speed in oed.SPEEDS:
                for excitation in oed.EXCITATIONS:
                    scenario = {"assembly": case.name, "geometry": case.geometry, "contrast": case.contrast,
                                "speed": speed, "excitation": excitation}
                    forcing = oed.forcing_for(speed, excitation)
                    (jy, jq), sim = jax.device_get(differentiate(jnp.array(case.center), jnp.array(case.nodes),
                                                                jnp.array(forcing)))
                    if not sim.ok or not (np.isfinite(jy).all() and np.isfinite(jq).all()):
                        raise ValueError(f"invalid trajectory or sensitivities: {scenario}")
                    if perf_counter() - start > 180:
                        raise RuntimeError(f"OED-1 hit the CPU runtime limit before {scenario}")
                    resid = sim.states_j[:, 4] + sim.states_j[:, 5] - sim.states_j[:, 6]
                    resid -= (sim.states_j[:, :4] - sim.states_j[:1, :4]).sum(axis=1)
                    a, b = oed.WINDOWS.T
                    max_w = max(float(np.max(np.abs(resid[b] - resid[a]) / (b - a))),
                                abs(float(resid[-1])) / oed.TIMES_S[-1])
                    if max_w > 1e-6:
                        raise ValueError(f"energy gate failed ({max_w} W): {scenario}")
                    rows, spec, terms, nesting = _stat_matrix(scenario, jy, jq, forcing)
                    if (nesting["min_posterior_difference_lambda"] < -1e-12
                            or nesting["min_eig_increase_nats_or_zero"] < -1e-12):
                        raise ValueError(f"nested design information gate failed: {scenario}, {nesting}")
                    case_stats.append({**scenario, "accepted": int(sim.accepted), "rejected": int(sim.rejected),
                                       "balance_max_uW": 1000000 * max_w, **nesting,
                                       "final_k": sim.temperatures_k[-1].tolist()})
                    all_rows += rows
                    spectra += spec
                    blocks += terms
                    label = f"{case.name}:{speed}:{excitation}"
                    estimates = estimate_layouts(oed.TIMES_S, sim.temperatures_k, forcing[:, 0], forcing[:, 3],
                                                 case.nodes, label, oed.LAYOUTS)
                    # The checker has a different input path and cannot provide truth to the estimator.
                    estimate_path = Path(tmp) / "estimates.json"
                    truth_path = Path(tmp) / "checker" / "truth-reference.json"
                    truth_path.parent.mkdir(exist_ok=True)
                    estimate_path.write_bytes(_json(estimates))
                    truth_path.write_bytes(_json({"times_s": oed.TIMES_S.tolist(),
                                                  "E_B_J": sim.states_j[:, 5].tolist(),
                                                  "E_qc_J": sim.states_j[:, 6].tolist()}))
                    jumps = oed.JUMPS_S if excitation != "E0_free" else ()
                    for row in compare_frozen(estimate_path, truth_path, jumps):
                        band = oed.temperature_band(np.clip(row["T2_mean_K"], 4, 300))
                        bias.append({**scenario, **row, "band_K": band})
        paired, block_pairs = _paired(all_rows, spectra)
        for name, rows in (("uncertainty", all_rows), ("variance_blocks", blocks), ("spatial_bias", bias),
                           ("paired_excitation", paired), ("paired_block_compression", block_pairs),
                           ("paired_layout", list(_layout_pairs(all_rows)))):
            _csv(stage / f"{name}.csv", rows)
        (stage / "spectra.json").write_bytes(_json(spectra))
        (stage / "scenarios.json").write_bytes(_json(case_stats))
        file_sha = {p.name: _sha(p.read_bytes()) for p in sorted(stage.iterdir())}
        sources = _source_hashes()
        elapsed = perf_counter() - start
        receipt = {"schema_version": 1, "origin": "test_only", "elapsed_s": elapsed,
                   "scenario_count": len(case_stats), "out_sha256": file_sha, "source_sha256": sources,
                   "code_sha256": _sha(_json(sources)), "parameters_sha256": file_sha["protocol.json"],
                   "jax_backend": "cpu", "versions": {p: version(p) for p in ("jax", "diffrax", "numpy")}}
        (stage / "receipt.json").write_bytes(_json(receipt))
        if elapsed > 180:
            raise RuntimeError(f"OED-1 exceeded the CPU runtime gate: {elapsed:.3f}s")
        stage.rename(output)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, help="optional owner-prepared CAE parameter bridge JSON")
    args = parser.parse_args(argv)
    receipt = run(args.output, args.calibration)
    print(f"OED-1 test_only: {receipt['scenario_count']} paired scenarios, {receipt['elapsed_s']:.3f} s")


if __name__ == "__main__":
    main()
