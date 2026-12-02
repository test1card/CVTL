"""Inventory explicitly selected local development inputs; never fit Q or read truth values."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import zipfile

import numpy as np


CHANNELS = {
    "stage1_k": ("stage1_valid", "stage1_k_reason_code", "K"),
    "stage2_k": ("stage2_valid", "stage2_k_reason_code", "K"),
    "fixture_k": ("fixture_valid", "fixture_k_reason_code", "K"),
    "voltage_v": ("voltage_v_valid", "voltage_v_reason_code", "V"),
    "current_a": ("current_a_valid", "current_a_reason_code", "A"),
}
TIME_FIELDS = ["time_s", "temperature_delivery_s", "iv_delivery_s"] + [
    f"{kind}_{event}_s" for kind in ("temperature", "iv")
    for event in ("measurement_start", "measurement_end", "read_start", "read_end")
]
REQUIRED = set(TIME_FIELDS + ["sample_id", "iv_valid"])
for channel, (valid, reason, _) in CHANNELS.items():
    REQUIRED.update((channel, valid, reason))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inside(root, relative):
    """Resolve references without allowing traversal or a symlink escape."""
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes its declared root: {relative}")
    return path


def unit(name):
    for suffix, value in (("_s", "s"), ("_k", "K"), ("_j", "J"),
                          ("_w", "W"), ("_v", "V"), ("_a", "A")):
        if name.endswith(suffix):
            return value
    return "1 (index, flag or code; inferred from archive interface)"


def npz_headers(path):
    """Only NPY headers are decoded; truth/window array payloads remain unread."""
    result = {}
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            if not entry.filename.endswith(".npy"):
                raise ValueError("Unexpected non-NPY member")
            name = entry.filename[:-4]
            if name in result:
                raise ValueError("Duplicate array name")
            with archive.open(entry) as handle:
                version = np.lib.format.read_magic(handle)
                readers = {(1, 0): np.lib.format.read_array_header_1_0,
                           (2, 0): np.lib.format.read_array_header_2_0}
                if version not in readers:
                    raise ValueError(f"Unsupported NPY header version {version}")
                shape, fortran, dtype = readers[version](handle)
            if dtype.hasobject:
                raise ValueError("Object arrays are not accepted")
            result[name] = {"dtype": str(dtype), "shape": list(shape),
                            "fortran_order": bool(fortran), "unit": unit(name)}
    return result


def read_observations(path, schema):
    missing = sorted(REQUIRED - schema.keys())
    problems = [f"missing_observation_field:{key}" for key in missing]
    if missing:
        return {}, problems
    nshape = schema["time_s"]["shape"]
    if len(nshape) != 1 or nshape[0] < 2:
        return {}, ["observations_not_a_nonempty_vector"]
    n = nshape[0]
    if any(schema[key]["shape"] != [n] for key in REQUIRED):
        return {}, ["observation_array_length_mismatch"]
    for key in REQUIRED:
        dtype = np.dtype(schema[key]["dtype"])
        expected = "b" if key.endswith("_valid") else (
            "iu" if key.endswith("reason_code") or key == "sample_id" else "fiu")
        if dtype.kind not in expected:
            problems.append(f"observation_dtype:{key}")
    if problems:
        return {}, problems
    with np.load(path, allow_pickle=False) as z:
        # Positive allow-list: an extra array can never become an estimator input.
        a = {key: z[key] for key in REQUIRED}
    t = a["time_s"]
    if not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        return {}, ["nonfinite_or_nonmonotone_time"]
    if not (np.diff(a["sample_id"]) > 0).all():
        problems.append("nonmonotone_sample_id")
    for key in TIME_FIELDS:
        if not np.isfinite(a[key]).all():
            problems.append(f"nonfinite_timestamp:{key}")
    for kind in ("temperature", "iv"):
        if (np.any(a[f"{kind}_measurement_start_s"] > a[f"{kind}_measurement_end_s"])
                or np.any(a[f"{kind}_measurement_end_s"] > a[f"{kind}_delivery_s"])
                or np.any(a[f"{kind}_read_start_s"] > a[f"{kind}_read_end_s"])
                or np.any(a[f"{kind}_read_end_s"] > a[f"{kind}_delivery_s"])):
            problems.append(f"timestamp_order:{kind}")
    channels = {}
    joint = a["iv_valid"].copy()
    for key, (valid, reason, units) in CHANNELS.items():
        values = a[key]
        mask = a[valid] & np.isfinite(values)
        if key in ("voltage_v", "current_a"):
            mask &= a["iv_valid"] & (values >= 0)
        joint &= mask
        if np.any(a[valid] & (a[reason] != 0)):
            problems.append(f"valid_flag_reason_conflict:{key}")
        stats = {"unit": units, "valid_count": int(mask.sum()),
                 "unusable_count": int(n - mask.sum()),
                 "flagged_invalid_count": int((~a[valid]).sum())}
        if mask.sum() >= 2:
            stats.update(min=float(values[mask].min()), max=float(values[mask].max()),
                         first_sample_s=float(t[mask][0]), last_sample_s=float(t[mask][-1]),
                         max_valid_sample_gap_s=float(np.diff(t[mask]).max()))
        else:
            problems.append(f"insufficient_valid_observations:{key}")
        channels[key] = stats
    if joint.sum() < 2:
        problems.append("insufficient_joint_temperature_iv_samples")
    t2ok = a["stage2_valid"] & np.isfinite(a["stage2_k"])
    summary = {"rows": n, "time_unit": "s", "time_begin_s": float(t[0]),
               "time_end_s": float(t[-1]), "joint_valid_count": int(joint.sum()),
               "channels": channels, "range_is_not_continuous_coverage": True,
               "observed_at_or_below_4_k": bool(np.any(a["stage2_k"][t2ok] <= 4)),
               "decoded_value_fields": sorted(REQUIRED),
               "extra_fields_not_decoded": sorted(schema.keys() - REQUIRED)}
    return summary, problems


def literal_constant(path, name):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Constant not found: {name}")


def build_manifest(project, selection_path):
    project = project.resolve()
    selection_path = inside(project, selection_path)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("schema_version") != 1 or selection.get("data_role") != "development":
        raise ValueError("Only schema 1 with an explicit development role is accepted")
    source = inside(project, selection["source_root"])
    files, runs = {}, {}

    def record(path, role):
        path = inside(project, path)
        relative = str(path.relative_to(project))
        if relative in files:
            if files[relative]["role"] != role:
                raise ValueError(f"Conflicting file roles: {relative}")
            return files[relative]
        item = {"path": relative, "role": role, "exists": path.is_file()}
        files[relative] = item
        if not item["exists"]:
            item.update(status="missing", reason="selected_local_file_unavailable")
            return item
        try:
            item.update(sha256=digest(path), size_bytes=path.stat().st_size,
                        format=path.suffix.lstrip("."))
            if path.suffix == ".npz":
                item["schema"] = npz_headers(path)
                if role == "observations":
                    item["observed_summary"], item["problems"] = read_observations(path, item["schema"])
            elif path.suffix == ".json":
                data = json.loads(path.read_text(encoding="utf-8"))
                item["schema"] = {"type": type(data).__name__, "keys": sorted(data) if isinstance(data, dict) else []}
            else:
                item["schema"] = {"encoding": "utf-8", "type": "source_text"}
            item["status"] = "readable" if not item.get("problems") else "invalid_observations"
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
            item.update(status="unreadable", reason=f"{type(exc).__name__}: {exc}")
        return item

    nominal_paths = [inside(project, p) for p in selection["nominal_code"]]
    for path in nominal_paths:
        record(path, "nominal_source")
    calibration_path = inside(source, selection["calibration"])
    cal_record = record(calibration_path, "assumed_calibration")
    nominal, common_problems = {}, []
    if cal_record.get("status") != "readable":
        common_problems.append("assumed_calibration_unavailable")
    if any(files[str(p.relative_to(project))].get("status") != "readable" for p in nominal_paths):
        common_problems.append("nominal_source_unavailable")
    if not common_problems:
        try:
            calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
            if calibration["profile"] != "test_only":
                raise ValueError("calibration.profile is not test_only")
            fixture_source = inside(project, "tools/virtual_experiment/coupled_cooldown/mass_steady.py")
            window_source = inside(project, "tools/virtual_experiment/vtn_v3/windows.py")
            if fixture_source not in nominal_paths or window_source not in nominal_paths:
                raise ValueError("Effective nominal sources are not in the selection")
            fixture_mass = float(literal_constant(fixture_source, "FIXTURE_KG"))
            fixture_area = float(literal_constant(window_source, "FIXTURE_AREA_MAX_M2"))
            mass2 = float(calibration["mass_kg"]["stage2"])
            extra = float(calibration["stage2_extra_capacity_j_k"])
            area2 = float(calibration["cases"]["loaded"]["stage2_area_m2"])
            if not (np.isfinite([fixture_mass, fixture_area, mass2, extra, area2]).all()
                    and fixture_mass > 0 and mass2 > 0 and min(fixture_area, extra, area2) >= 0):
                raise ValueError("Invalid nominal parameter")
            text = window_source.read_text(encoding="utf-8")
            expressions = ["q2_j = q_contact_j + stage2_bg - h2",
                           'fixture_bg = np.where(np.isfinite(stats["fixture"]["radiation"]), 0., np.nan)',
                           'stage2_bg = area2 * stats["stage2"]["radiation"]']
            if not all(expression in text for expression in expressions):
                raise ValueError("Nominal balance definitions changed; require a new interface review")
            nominal = {
                "profile": calibration["profile"], "effective_fixture_mass_kg": fixture_mass,
                "legacy_calibration_fixture_mass_kg": calibration["mass_kg"]["fixture"],
                "stage2_mass_kg": mass2, "stage2_extra_capacity_j_k": extra,
                "stage2_delta_background_area_m2": area2, "fixture_area_upper_m2": fixture_area,
                "mass_rule": "Use public code FIXTURE_KG for H_f, not legacy calibration.mass_kg.fixture",
                "H_f": "FIXTURE_KG * copper.enthalpy(T_f_observed); EqualContacts from existing source",
                "H_2": "mass2 * continued_storage(copper,mass2,extra).enthalpy(T2_observed)",
                "E_f": "Central fixture_bg=0; interval correction from fixture area [0,FIXTURE_AREA_MAX_M2] and observed radiation integral",
                "E_delta_B2": "area2 * integral(sigma * (300 K**4 - T2_observed**4), dt), as implemented in windows.py",
                "uncertainty": "Per-run public theta_estimator; existing physical boxes are not newly calibrated probability intervals",
                "physical_boundary": "stage2 + fixture", "absolute_cooling": "unidentified",
                "definition_source": str(window_source.relative_to(project)),
                "code_executed": False,
            }
        except (OSError, ValueError, KeyError, TypeError, SyntaxError) as exc:
            common_problems.append(f"nominal_definition_unavailable:{exc}")

    for group, role in (("observations", "observations"), ("window_tables", "mixed_windows")):
        if len(selection[group]) != len(set(selection[group])):
            raise ValueError(f"Duplicate selected path in {group}")
        for relative in sorted(selection[group]):
            path = inside(source, relative)
            run_id = path.parent.name
            series = "N2" if run_id.startswith("N2-") else "MECHANISM" if run_id.startswith("N-") else "unknown"
            if series == "unknown":
                raise ValueError(f"Unrecognised run identity: {run_id}")
            key = f"{source.name}/{series}/{run_id}"
            run = runs.setdefault(key, {"key": key, "source_snapshot": source.name,
                                        "series": series, "run_id": run_id, "data_role": "development",
                                        "file_refs": {}, "fit_inputs": []})
            if role in run["file_refs"]:
                raise ValueError(f"Ambiguous multiple sources for {key}/{role}")
            item = record(path, role)
            run["file_refs"][role] = item["path"]
            if role == "observations":
                for rel, metadata_role in (("theta_estimator.json", "assumed_theta"),
                                           ("derived/estimate-seal.json", "estimate_provenance"),
                                           ("truth-private/states.npz", "score_only_truth")):
                    meta = record(path.parent / rel, metadata_role)
                    run["file_refs"][metadata_role] = meta["path"]
            else:
                meta = record(path.parent / "analysis-replay-receipt.json", "replay_provenance")
                run["file_refs"]["replay_provenance"] = meta["path"]

    for run in runs.values():
        problems = list(common_problems)
        refs = run["file_refs"]
        run["file_refs"]["assumed_calibration"] = cal_record["path"]
        raw = files.get(refs.get("observations", ""))
        theta = files.get(refs.get("assumed_theta", ""))
        if raw is None:
            problems.append("no_selected_raw_observations; stored_windows_do_not_replace_raw")
        elif raw.get("status") != "readable":
            problems.extend(raw.get("problems", ["raw_observations_unavailable_or_unreadable"]))
        if theta is None or theta.get("status") != "readable":
            problems.append("public_assumed_theta_unavailable")
        else:
            assumed = json.loads((project / theta["path"]).read_text(encoding="utf-8"))
            expected = {"theta_estimator_id", "fixture_area_m2", "enthalpy_scale_stage2", "enthalpy_scale_fixture", "absolute_cooling"}
            if not expected.issubset(assumed):
                problems.append("public_assumed_theta_missing_fields")
            run["assumed_theta"] = assumed
        if raw is not None:
            run["fit_inputs"] = [refs["observations"], cal_record["path"]] + [str(p.relative_to(project)) for p in nominal_paths]
            if theta is not None:
                run["fit_inputs"].append(theta["path"])
        run["integral_fit_ready"] = not problems
        run["blocking_reasons"] = sorted(set(problems))
        run["readiness_meaning"] = "raw-input sufficiency only; not physical identifiability, coverage or accuracy"
        run["input_class"] = "raw_observations" if raw is not None else "windows_only"

    rows = sorted(runs.values(), key=lambda r: r["key"])
    return {
        "schema_version": 1, "purpose": "P0 local input readiness for blind integral Q2 reconstruction",
        "source_root": str(source.relative_to(project)), "data_role": "development",
        "selection_path": str(selection_path.relative_to(project)), "selection_sha256": digest(selection_path),
        "producer_path": str(Path(__file__).resolve().relative_to(project)),
        "producer_sha256": digest(Path(__file__)),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "thread_environment": {k: os.environ.get(k, "unset") for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}},
        "nominal_estimator": nominal, "runs": rows, "files": sorted(files.values(), key=lambda f: f["path"]),
        "readiness": {"selected_runs": len(rows), "raw_selected_runs": sum("observations" in r["file_refs"] for r in rows),
                      "windows_selected_runs": sum("mixed_windows" in r["file_refs"] for r in rows),
                      "integral_fit_ready_runs": sum(r["integral_fit_ready"] for r in rows),
                      "blocked_runs": sum(not r["integral_fit_ready"] for r in rows), "untouched_holdout_runs": 0},
        "limitations": [
            "All selected runs are already studied development data; this is not a new holdout.",
            "Observed extrema are not evidence of continuous 300-to-4 K coverage or accuracy.",
            "Mixed window arrays are inventoried by headers only and excluded from fit_inputs.",
            "Truth array payloads, true parameters and applied-model configurations are not decoded.",
            "Effective fixture mass comes from the public estimator code, not the legacy calibration mass field.",
            "No integral estimator, Q accuracy calculation, new physical model or new trajectory was run.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    project = args.project_root.resolve()
    output = inside(project, args.output)
    if output.exists():
        parser.error("Output directory already exists; choose a new output, never overwrite a result")
    manifest = build_manifest(project, args.selection)
    output.mkdir(parents=True, exist_ok=False)
    target = output / "p0-input-manifest.json"
    temporary = output / ".p0-input-manifest.json.tmp"
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.rename(target)
    print(json.dumps({"manifest": str(target.relative_to(project)), **manifest["readiness"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
