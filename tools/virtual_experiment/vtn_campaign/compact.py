"""Restore the full v3 window tables from immutable primary journals."""

import hashlib
import json

from tools.virtual_experiment.vtn_v3 import windows


pilot = windows.pilot
SCHEMA = "cvtl-vtn-v3-compact-window-seal-1"


def _signatures(arrays):
    return {
        name: {"dtype": array.dtype.str, "shape": list(array.shape),
               "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest()}
        for name, array in arrays.items()
    }


def _seal(path, arrays, sources, *, write):
    seal = {"schema": SCHEMA, "sources_sha256": sources, "arrays": _signatures(arrays)}
    if write:
        if path.exists():
            raise FileExistsError(path)
        pilot.json_file(path, seal)
    elif json.loads(path.read_text(encoding="utf-8")) != seal:
        raise ValueError(f"Не совпала сигнатура окон: {path}")


def _estimate_table(run_dir, calibration, *, write):
    observations = run_dir / "observations.npz"
    theta = run_dir / "theta_estimator.json"
    estimate_sources = {
        "observations.npz": pilot.file_hash(observations),
        "theta_estimator.json": pilot.file_hash(theta),
        "calibration_values": hashlib.sha256(
            json.dumps(calibration, sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest(),
    }
    estimated = windows.estimate(pilot.load_arrays(observations), calibration)
    _seal(run_dir / "derived" / "estimate-seal.json", estimated, estimate_sources, write=write)
    return estimated


def _window_tables(run_dir, calibration, *, write):
    # The estimate seal must exist and match on replay before the truth journal is opened.
    estimated = _estimate_table(run_dir, calibration, write=write)
    derived = run_dir / "derived"
    states = run_dir / "truth-private" / "states.npz"
    comparison_sources = {
        "derived/estimate-seal.json": pilot.file_hash(derived / "estimate-seal.json"),
        "truth-private/states.npz": pilot.file_hash(states),
    }
    compared = windows.comparison(estimated, pilot.load_arrays(states))
    _seal(derived / "comparison-seal.json", compared, comparison_sources, write=write)
    return estimated, compared


def write_windows(run_partial, calibration):
    """Seal every window field in an unpublished run after writing the primary journals."""
    (run_partial / "derived").mkdir(exist_ok=True)
    return _window_tables(run_partial, calibration, write=True)


def restore_windows(run_dir, calibration):
    """Return both complete window tables only after verifying their source and array hashes."""
    return _window_tables(run_dir, calibration, write=False)


def restore_estimate(run_dir, calibration):
    """Return the verified public window table without accessing the truth journal."""
    return _estimate_table(run_dir, calibration, write=False)
