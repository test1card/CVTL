#!/usr/bin/env python3
"""C-CVTL first-trial pilot: four full v3 trajectories on one frozen input set.

The pilot is deliberately small and reuses the existing generator
``tools.virtual_experiment.vtn_v3.dynamics.simulate``.  It does not contain a
new thermal model, estimator, or job launcher.

Contract (see .local/output/cvtl-first-trial-20261124/):
  * one assembly (S003), one explicitly declared test_only mode (dry default);
  * two paired instrument-error seeds (202611241, 202611242), unseen DEV;
  * two existing laws at the same physical case: free cooling ``F`` and the
    10 kg / G293 = 1 W/K virtual copper law ``U1-base``;
  * four full trajectories, 300 K -> 4 K -> steady detector, with the old
    finite 36 h model horizon as a safety cap and no internal wall timeout;
  * truth is written only under ``truth-private/``; the estimator-facing
    ``public/journal.json`` + ``public/passport.json`` pair contains no truth.

CLI:
  pilot.py --plan PLAN.json [--output NEW]       full four-case pilot
  pilot.py --inputs PLAN.json --output NEW       same (--inputs is an alias)
  pilot.py --plan PLAN.json --dry-run            validate and print cases
  pilot.py --plan PLAN.json --verify             short seed/start/interface checks
  pilot.py --plan PLAN.json --smoke              two <=16 model-second cost probes

Full execution is intentionally not performed by the worker; the lead runs it
only after the RUN gate.  ``--smoke`` is a cost measurement, not a scientific
result and never a substitute for the full four trajectories.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLAN = ROOT / ".local/output/cvtl-first-trial-20261124/pilot-plan.json"
TICK_S = 2.0
FORBIDDEN_PUBLIC = ("truth", "private", "scenario_private", "contact_energy", "qc_[REDACTED]")
REQUIRED_TOP_KEYS = ("planned", "completed", "unusable", "scientific_valid", "cases")
ESTIMATOR = {
    "theta_estimator_id": "nominal-weak-v3",
    "stage1_area_m2_factor": [0.0, 1.0, 2.0],
    "stage2_area_m2_factor": [0.0, 1.0, 2.0],
    "fixture_area_m2": [0.0, 0.0, 1.09e-4],
    "enthalpy_scale_stage2": [0.9, 1.0, 1.1],
    "enthalpy_scale_fixture": [0.9, 1.0, 1.1],
    "absolute_cooling": "absolute_cooling_unidentified",
}


class PlanError(ValueError):
    """The plan, its hashes, or the frozen generator do not match."""


# --------------------------------------------------------------------------- #
# small, dependency-free helpers (so --help and --dry-run work before NumPy)
# --------------------------------------------------------------------------- #

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_value(value):
    return sha256_bytes(canonical_json(value))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonable(value):
    """Convert NumPy scalars/arrays to JSON types and reject non-finite floats."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (str, bytes, bool)) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("refusing to write non-finite JSON value")
        return value
    item = getattr(value, "item", None)
    if callable(item):
        try:
            converted = value.item()
        except (ValueError, TypeError):
            converted = None
        if converted is not None:
            return jsonable(converted)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return jsonable(tolist())
    raise TypeError("cannot serialise %r to JSON" % (type(value),))


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def write_json(path, value, compact=False):
    payload = jsonable(value)
    if compact:
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":"))
    else:
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
    write_bytes(path, (text + "\n").encode("utf-8"))
    return sha256_file(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def peak_rss_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def disk_free_bytes(path):
    return int(shutil.disk_usage(str(path)).free)


def directory_bytes(path):
    return sum(item.stat().st_size for item in Path(path).rglob("*") if item.is_file())


def finite_float(value, name):
    number = float(value)
    if not math.isfinite(number):
        raise PlanError("non-finite %s" % name)
    return number


def scan_public(value, where="public"):
    """Reject truth/private markers anywhere in the estimator-facing pair."""
    if isinstance(value, dict):
        for key, item in value.items():
            lowered = str(key).lower()
            if any(word in lowered for word in FORBIDDEN_PUBLIC):
                raise PlanError("%s: forbidden key %r" % (where, key))
            scan_public(item, where + "." + str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            scan_public(item, "%s[%d]" % (where, index))
    elif isinstance(value, str):
        lowered = value.lower()
        if any(word in lowered for word in FORBIDDEN_PUBLIC):
            raise PlanError("%s: forbidden text %r" % (where, value[:80]))


# --------------------------------------------------------------------------- #
# plan loading and hash verification
# --------------------------------------------------------------------------- #

def input_set_projection(plan):
    """The frozen part of the plan covered by input_set_sha256."""
    return {
        "assembly": plan["assembly"],
        "generator": plan["generator"],
        "inputs": plan["inputs"],
        "seeds": plan["seeds"],
        "cases": plan["cases"],
        "analysis": plan.get("analysis", {}),
        "power_cap_w": plan["generator"]["power_cap_w"],
        "horizon_s": plan["generator"]["horizon_s"],
    }


def load_plan(path):
    path = Path(path)
    if not path.is_file():
        raise PlanError("plan file is absent: %s" % path)
    try:
        plan = read_json(path)
    except Exception as error:  # noqa: BLE001 - reported as a plan error
        raise PlanError("plan is not valid JSON: %s" % error) from error
    for key in ("plan_version", "plan_id", "assembly", "generator", "inputs",
                "seeds", "cases", "input_set_sha256"):
        if key not in plan:
            raise PlanError("plan misses %r" % key)
    return plan


def verify_plan(plan, plan_path):
    if plan["plan_version"] != 1:
        raise PlanError("unsupported plan_version")
    assembly = plan["assembly"]
    if assembly.get("assembly_id") != "S003":
        raise PlanError("this pilot is restricted to assembly S003")
    if assembly.get("test_only") is not True:
        raise PlanError("assembly must be marked test_only")
    if assembly.get("environment") not in ("dry", "LN2"):
        raise PlanError("environment must be dry or LN2")
    if assembly.get("environment") == "LN2" and assembly.get("test_only") is not True:
        raise PlanError("LN2 geometry must remain test_only")
    generator = plan["generator"]
    if finite_float(generator.get("start_k"), "start_k") != 300.0:
        raise PlanError("start_k must be 300.0 K")
    horizon = finite_float(generator.get("horizon_s"), "horizon_s")
    if horizon != 129600.0 or finite_float(generator.get("max_horizon_s"), "max_horizon_s") != horizon:
        raise PlanError("the old finite 36 h horizon (129600 s) is required")
    if generator.get("stop_at_plateau") is not True:
        raise PlanError("stop_at_plateau must be true")
    if finite_float(generator.get("power_cap_w"), "power_cap_w") != 30.0:
        raise PlanError("existing v3 default power cap 30 W is required")
    calibration = plan["inputs"]["calibration"]
    if calibration.get("profile") != "test_only":
        raise PlanError("calibration profile must be test_only")
    if sha256_value(calibration) != plan["inputs"]["calibration_canonical_sha256"]:
        raise PlanError("embedded calibration hash does not match")
    for law_id, law in plan["inputs"]["laws"].items():
        if sha256_value(law) != plan["inputs"]["laws_sha256"][law_id]:
            raise PlanError("embedded law hash does not match: %s" % law_id)
    if sha256_value(plan["inputs"]["scenario"]) != plan["inputs"]["scenario_sha256"]:
        raise PlanError("embedded scenario hash does not match")
    if plan["seeds"] != [202611241, 202611242]:
        raise PlanError("the two declared unseen DEV seeds must be [202611241, 202611242]")
    cases = plan["cases"]
    if len(cases) != 4:
        raise PlanError("exactly four full trajectories are planned")
    seen = set()
    for case in cases:
        key = (case.get("seed"), case.get("law_id"))
        if key in seen:
            raise PlanError("duplicate case %r" % (key,))
        seen.add(key)
        if case.get("law_id") not in ("F", "U1-base"):
            raise PlanError("only existing laws F and U1-base are allowed")
        if case.get("seed") not in plan["seeds"]:
            raise PlanError("case seed was not declared")
        if case.get("scenario_id") != assembly.get("scenario_id"):
            raise PlanError("all cases must share the S003 physical case")
    expected = {(seed, law) for seed in plan["seeds"] for law in ("F", "U1-base")}
    if seen != expected:
        raise PlanError("cases must be the full 2 seeds x 2 laws pairing")
    if sha256_value(input_set_projection(plan)) != plan["input_set_sha256"]:
        raise PlanError("input_set_sha256 does not match the frozen projection")
    for relative, expected_hash in plan["inputs"]["module_sha256"].items():
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise PlanError("module path escapes root: %s" % relative)
        path = ROOT / candidate
        if not path.is_file():
            raise PlanError("frozen module is absent: %s" % relative)
        if sha256_file(path) != expected_hash:
            raise PlanError("frozen module changed: %s" % relative)
    return sha256_file(plan_path), plan["input_set_sha256"]


def case_config_hash(plan_sha, input_sha, case, mode, horizon_s, stop_at_plateau):
    return sha256_value({
        "plan_sha256": plan_sha,
        "input_set_sha256": input_sha,
        "case": case,
        "mode": mode,
        "horizon_s": horizon_s,
        "stop_at_plateau": bool(stop_at_plateau),
        "power_cap_w": 30.0,
    })


# --------------------------------------------------------------------------- #
# generator import and CPU control
# --------------------------------------------------------------------------- #

def import_generator():
    import types
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import numpy as np
    import scipy
    import matplotlib
    from tools.virtual_experiment.vtn_v3 import dynamics
    from tools.contact_flow import analyze
    return types.SimpleNamespace(np=np, scipy=scipy, matplotlib=matplotlib,
                                 dynamics=dynamics, pilot=dynamics.pilot, analyze=analyze)


def pin_cpu(cpu):
    if sys.platform.startswith("linux") and hasattr(os, "sched_setaffinity"):
        try:
            allowed = sorted(os.sched_getaffinity(0))
            target = allowed[max(0, min(len(allowed) - 1, cpu - 1))]
            os.sched_setaffinity(0, {target})
            return sorted(os.sched_getaffinity(0))
        except OSError:
            return None
    return None


def set_single_thread_env():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"


# --------------------------------------------------------------------------- #
# public journal + passport (nominal calibration only, never truth)
# --------------------------------------------------------------------------- #

def journal_records(observations, np):
    channels = {
        "T1": {"unit": "K", "location": "stage1", "reconstruction": "linear",
               "max_gap_s": 0.6, "aperture_model": "effective_midpoint"},
        "T2": {"unit": "K", "location": "stage2", "reconstruction": "linear",
               "max_gap_s": 0.6, "aperture_model": "effective_midpoint"},
        "Tf": {"unit": "K", "location": "fixture", "reconstruction": "linear",
               "max_gap_s": 0.6, "aperture_model": "effective_midpoint"},
        "U_A": {"unit": "V", "location": "heater_sense", "reconstruction": "linear",
                "max_gap_s": 0.6, "aperture_model": "effective_midpoint"},
        "I_A": {"unit": "A", "location": "heater_sense", "reconstruction": "linear",
                "max_gap_s": 0.6, "aperture_model": "effective_midpoint"},
    }
    pairs = (
        ("T1", "stage1_k", "temperature_delivery_s"),
        ("T2", "stage2_k", "temperature_delivery_s"),
        ("Tf", "fixture_k", "temperature_delivery_s"),
        ("U_A", "voltage_v", "iv_delivery_s"),
        ("I_A", "current_a", "iv_delivery_s"),
    )
    time_s = np.asarray(observations["time_s"], dtype=float)
    records = []
    for channel, key, delivery_key in pairs:
        values = np.asarray(observations[key], dtype=float)
        valid = np.asarray(observations.get(key + "_valid",
                                            np.isfinite(values)), dtype=bool)
        valid &= np.isfinite(values)
        delivery = np.asarray(observations[delivery_key], dtype=float)
        for index in range(len(time_s)):
            stream='temperature' if channel.startswith('T') else 'iv'
            left=float(observations[stream+'_measurement_start_s'][index]);right=float(observations[stream+'_measurement_end_s'][index])
            t_s = (left+right)/2
            records.append({
                "channel": channel,
                "t_s": t_s,
                "aperture_start_s": left,
                "aperture_end_s": right,
                "available_at_s": float(delivery[index]),
                "value": float(values[index]) if bool(valid[index]) else None,
                "quality": "good" if bool(valid[index]) else "bad",
            })
    channels['Warm_enclosure']={'unit':'K','location':'declared synthetic dry enclosure','reconstruction':'linear','max_gap_s':0.6,'aperture_model':'point'}
    for r in list(records):
        if r['channel']=='Tf':records.append({**r,'channel':'Warm_enclosure','aperture_start_s':r['t_s'],'aperture_end_s':r['t_s'],'value':300.,'quality':'good'})
    return channels, records


def journal_commands(commands, observations):
    rows = []
    delivered=sorted((float(t),j) for j,t in enumerate(observations['iv_delivery_s']) if bool(observations['iv_valid'][j]))
    delivery_times=[v[0] for v in delivered]
    times = commands.get("command_time_s", [])
    requested = commands.get("request_w", [])
    applied = commands.get("applied_w", [])
    for index in range(len(times)):
        request = float(requested[index])
        actual = float(applied[index])
        position=bisect.bisect_right(delivery_times,float(times[index]))-1
        measured_index=delivered[position][1] if position>=0 else None
        rows.append({
            "t_s": float(times[index]),
            "requested_W": request,
            "limited_W": actual,
            "applied_W": actual,
            "measured_W":None if measured_index is None else float(observations['voltage_v'][measured_index]*observations['current_a'][measured_index]),
            "measured_at_s":None if measured_index is None else float((observations['iv_measurement_start_s'][measured_index]+observations['iv_measurement_end_s'][measured_index])/2),
            "measurement_available_at_s":None if measured_index is None else float(observations['iv_delivery_s'][measured_index]),
            "saturated": bool(actual + 1e-9 < request),
        })
    return rows


def build_journal(case, assembly, observations, commands, np, versions, pilot_sha):
    channels, records = journal_records(observations, np)
    return {
        "schema_version": 1,
        "run_id": case["id"],
        "assembly_id": assembly["assembly_id"],
        "origin": {
            "kind": "test_only",
            "description": "S003 dry synthetic pilot from the frozen v3 generator; no hardware",
        },
        "snapshot": {
            "assembly": assembly["assembly_id"],
            "scheme": "v3-O0-point",
            "calibration": {
                "profile": "test_only",
                "aperture_assumption": "Known synthetic 100ms thermometer and21ms electrical averages represented at their measured midpoints; conditional reconstruction",
                "enclosure_supplement": "300K fixed dry enclosure is a declared synthetic boundary, not an observed nitrogen screen",
            },
            "software": {
                "pilot_sha256": pilot_sha,
                "generator": "tools/virtual_experiment/vtn_v3/dynamics.py",
                "rng_scheme": versions["rng_scheme"],
                "python": versions["python"],
                "numpy": versions["numpy"],
                "scipy": versions["scipy"],
            },
            "clock": "model time; available_at_s includes the generated delivery delay",
        },
        "channels": channels,
        "records": records,
        "commands": journal_commands(commands,observations),
    }


def build_passport(case, assembly, calibration, pilot, stop_s, analysis):
    copper = pilot.EqualContacts()
    grid = copper.grid_k
    step_s = float(analysis.get("step_s", 12.0))
    if not math.isfinite(step_s) or step_s <= 0.0:
        raise PlanError("analysis.step_s must be positive")
    end_s = math.floor(float(stop_s) / step_s) * step_s
    if end_s <= 0.0:
        end_s = step_s
    parts = [
        {
            "id": "fixture",
            "mass_kg": float(pilot.FIXTURE_KG),
            "temperature_channel": "Tf",
            "model": {
                "kind": "H_table",
                "T_K": grid.tolist(),
                "H_J_kg": copper.enthalpy.tolist(),
            },
            "source": "existing pilot.FIXTURE_KG + existing copper table",
        },
    ]
    return {
        "schema_version": 1,
        "assembly_id": assembly["assembly_id"],
        "status": "test_only",
        "boundary": "object_to_stage2",
        "parts": parts,
        "branches": [{
            "id": "heater",
            "voltage_channel": "U_A",
            "current_channel": "I_A",
            "current_sign": 1,
            "physical_boundary": "heater_sense",
        }],
        "temperatures": {"Tf": "Tf", "T2": "T2", "T1": "T1", "screens": ["Warm_enclosure"]},
        "background": {
            "status": "known",
            "constant_W": 0.0,
            "radiation": [{"screen":"Warm_enclosure","coefficient_W_K4":5.670374419e-8*1.09e-4/2}],
            "conduction": [],
            "source": "Frozen nominal-weak-v3 public object-area scenario0..1.09e-4m2 at300K; no fitted case parameters",
        },
        "field_correction": {
            "status": "test_only",
            "constant_W": 0.0,
            "source": "no transient field model; explicit test-only zero",
        },
        "uncertainty": {
            "kind": "scenario",
            "parameters": [{"name":"object_cp","target":"cp:fixture","half_width":.1,"source":"frozen nominal weak prior±10percent"},
                           {"name":"object_area","target":"radiation:0","half_width":5.670374419e-8*1.09e-4/2,"source":"frozen weak area0..1.09e-4m2"},
                           {"name":"common_Tf_offset","target":"offset:Tf","half_width":.01,"source":"declared test-only calibration scenario"},
                           {"name":"electrical_gain","targets":["gain:U_A","gain:I_A"],"half_width":.005,"source":"declared common electrical-scale scenario"}],
            "samples": 512,
            "seed": 20261124,
            "coverage": 0.95,
        },
        "window_lengths_s": list(analysis.get("window_lengths_s", [6, 12, 24])),
        "step_s": step_s,
        "start_s": 0.0,
        "end_s": float(end_s),
    }


# --------------------------------------------------------------------------- #
# case execution
# --------------------------------------------------------------------------- #

def flags_for(trajectory, observations, truth, case, law, public_ok, isolated, np):
    start_ok = all(
        abs(float(truth[key][0]) - 300.0) <= 1e-9
        for key in ("stage1_k", "stage2_k", "fixture_k")
        if key in truth
    )
    finite_truth = all(
        bool(np.isfinite(np.asarray(truth[key], dtype=float)).all())
        for key in ("time_s", "stage1_k", "stage2_k", "fixture_k")
        if key in truth
    )
    finite_obs = bool(np.isfinite(np.asarray(observations["time_s"], dtype=float)).all())
    for key in ("stage1_k", "stage2_k", "fixture_k", "voltage_v", "current_a"):
        values = np.asarray(observations[key], dtype=float)
        valid = np.asarray(observations.get(key + "_valid", np.isfinite(values)), bool)
        finite_obs = finite_obs and bool(np.isfinite(values[valid]).all())
    counters = trajectory.get("energy_counters_j", {}) or {}
    scale = max([abs(float(value)) for value in counters.values()] + [1.0])
    tolerance = 1e-6 + 1e-10 * scale
    energy_ok = all(abs(float(value)) <= tolerance
                    for value in trajectory.get("energy_check_j", []))
    terminal = str(trajectory.get("terminal_reason"))
    terminal_ok = terminal in ("steady", "horizon")
    profile = trajectory.get("observation_profile", {}) or {}
    flags = {
        "start_300k": bool(start_ok),
        "finite_truth": bool(finite_truth),
        "finite_observations": bool(finite_obs),
        "energy_check": bool(energy_ok),
        "terminal_ok": bool(terminal_ok),
        "target4_reached": bool(trajectory.get("target4_reached")),
        "observed_target4": bool(trajectory.get("target4_observed")),
        "steady": bool(terminal == "steady" and trajectory.get("full_plateau") is not None),
        "seed_match": int(profile.get("seed", -1)) == int(case["seed"]),
        "law_match": law.law_id == case["law_id"],
        "public_pair_valid": bool(public_ok),
        "public_isolated": bool(isolated),
    }
    flags["scientific_valid"] = bool(
        flags["start_300k"] and flags["finite_truth"] and flags["finite_observations"]
        and flags["energy_check"] and flags["terminal_ok"] and flags["target4_reached"]
        and flags["seed_match"] and flags["law_match"]
        and flags["public_pair_valid"] and flags["public_isolated"]
    )
    return flags, tolerance


def run_case(out_root, plan, plan_sha, input_sha, case, gen, *, horizon_s,
             stop_at_plateau, scientific, mode):
    case_id = case["id"]
    config_hash = case_config_hash(plan_sha, input_sha, case, mode, horizon_s, stop_at_plateau)
    final = Path(out_root) / "runs" / case_id
    if (final / "case.json").is_file():
        previous = read_json(final / "case.json")
        if previous.get("config_hash") != config_hash:
            raise PlanError("case directory exists with a different config: %s" % case_id)
        previous["reused"] = True
        return previous
    if final.exists():
        raise PlanError("case directory exists without case.json: %s" % case_id)

    partial = Path(out_root) / "runs" / (".partial-%s-%s" % (case_id, uuid.uuid4().hex[:8]))
    (partial / "public").mkdir(parents=True)
    (partial / "truth-private").mkdir()
    start_wall, start_cpu = time.monotonic(), time.process_time()
    try:
        law = gen.dynamics.resolve_law(case["_law"], refined=False)
        observations, commands, truth, trajectory = gen.dynamics.simulate(
            case["_calibration"], case["_scenario"], case["_law"], int(case["seed"]),
            horizon_s=float(horizon_s), max_horizon_s=float(horizon_s),
            stop_at_plateau=bool(stop_at_plateau),
        )
        resolved_model = trajectory.pop("resolved_model")
        stop_s = float(trajectory.get("stop_time_s", observations["time_s"][-1]))

        gen.pilot.save_arrays(partial / "observations.npz", observations)
        gen.pilot.save_arrays(partial / "commands.npz", commands)
        gen.pilot.save_arrays(partial / "truth-private" / "states.npz", truth)
        write_json(partial / "truth-private" / "resolved_model.json", resolved_model)
        write_json(partial / "truth-private" / "scenario.json", case["_scenario"])
        write_json(partial / "truth-private" / "trajectory-summary.json", trajectory)
        write_json(partial / "law.json", {
            "parameters": case["_law"], "law_id": law.law_id, "tail_policy": "natural",
        })
        write_json(partial / "theta_estimator.json", ESTIMATOR)
        versions = {
            "python": ".".join(map(str, sys.version_info[:3])),
            "numpy": gen.np.__version__,
            "scipy": gen.scipy.__version__,
            "matplotlib": gen.matplotlib.__version__,
            "platform": platform.platform(),
            "rng_scheme": gen.dynamics.RNG_SCHEME,
        }
        write_json(partial / "config.snapshot.json", {
            "plan_sha256": plan_sha,
            "input_set_sha256": input_sha,
            "case_id": case_id,
            "assembly_id": plan["assembly"]["assembly_id"],
            "environment": plan["assembly"]["environment"],
            "test_only": True,
            "law_id": case["law_id"],
            "seed": int(case["seed"]),
            "horizon_s": float(horizon_s),
            "stop_at_plateau": bool(stop_at_plateau),
            "power_cap_w": 30.0,
            "profile": "test_only",
            "model": "M0-coupled-Wirths-existing-continuations",
            "calibration_canonical_sha256": plan["inputs"]["calibration_canonical_sha256"],
            "versions": versions,
        })

        journal = build_journal(case, plan["assembly"], observations, commands, gen.np,
                                versions, plan["inputs"]["module_sha256"]["tools/contact_flow/pilot.py"])
        passport = build_passport(case, plan["assembly"], case["_calibration"], gen.pilot,
                                  stop_s, plan.get("analysis", {}))
        public_ok, public_error = True, None
        try:
            scan_public(journal)
            scan_public(passport)
            gen.analyze.validate(journal, passport)
            isolated = True
        except Exception as error:  # noqa: BLE001 - recorded on the case
            public_ok, isolated = False, False
            public_error = "%s: %s" % (type(error).__name__, error)
            write_bytes(partial / "public" / "REJECTED.txt",
                        (public_error + "\n").encode("utf-8"))
        if public_ok:
            write_json(partial / "public" / "journal.json", journal, compact=True)
            write_json(partial / "public" / "passport.json", passport, compact=True)
            command=[sys.executable,'-B','-m','tools.contact_flow.analyze',
                     str(partial/'public/journal.json'),str(partial/'public/passport.json'),
                     '--output',str(partial/'public-analysis')]
            executed=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
            write_json(partial/'analysis-command.json',{'argv':command,'exit_code':executed.returncode,
                                                       'stdout':executed.stdout,'stderr':executed.stderr})
            if executed.returncode:raise RuntimeError('public journal analysis failed: '+executed.stderr[-500:])
            sealed_sha=sha256_file(partial/'public-analysis/windows.json')
            estimates=read_json(partial/'public-analysis/windows.json')
            times=gen.np.asarray(truth['time_s']);energy=gen.np.asarray(truth['contact_energy_j'])
            comparison=[]
            for estimate in estimates:
                a,b,L=estimate['a_s'],estimate['b_s'],estimate['L_s']
                ia,ib=[int(gen.np.argmin(abs(times-t))) for t in (a,b)]
                supported=abs(times[ia]-a)<1e-8 and abs(times[ib]-b)<1e-8
                qref=float((energy[ib]-energy[ia])/L) if supported else None
                valid=estimate['qc_W'] is not None and supported
                comparison.append({'window_id':estimate['window_id'],'a_s':a,'b_s':b,'L_s':L,
                   'qc_true_W':qref,'qc_est_W':estimate['qc_W'],
                   'error_W':estimate['qc_W']-qref if valid else None,
                   'scenario_contains_reference':estimate['lower_W']<=qref<=estimate['upper_W'] if valid else None,
                   'status':estimate['status'],'reasons':';'.join(estimate['reasons'])})
            with (partial/'truth-private/window-comparison.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(comparison[0]));writer.writeheader();writer.writerows(comparison)
            if sealed_sha!=sha256_file(partial/'public-analysis/windows.json'):raise RuntimeError('Estimator changed during oracle check')
            write_json(partial/'truth-private/window-check.json',{'estimator_sha256_before_oracle':sealed_sha,
                'windows':len(estimates),'valid_estimates':sum(v['error_W'] is not None for v in comparison),
                'scope':'integral contact energy on the same exact sample boundaries; scenario containment is not probability coverage'})

        flags, energy_tolerance = flags_for(trajectory, observations, truth, case, law,
                                            public_ok, isolated, gen.np)
        if not scientific:
            flags["scientific_valid"] = False
            flags["smoke_only"] = True
        wall_s = time.monotonic() - start_wall
        cpu_s = time.process_time() - start_cpu
        payload_bytes = directory_bytes(partial)
        record = {
            "id": case_id,
            "config_hash": config_hash,
            "plan_sha256": plan_sha,
            "input_set_sha256": input_sha,
            "mode": mode,
            "status": "completed" if flags["scientific_valid"] else ("smoke" if not scientific else "invalid"),
            "horizon_s": float(horizon_s),
            "stop_time_s": stop_s,
            "terminal_reason": trajectory.get("terminal_reason"),
            "flags": flags,
            "energy_tolerance_j": energy_tolerance,
            "public_error": public_error,
            "public_pair": "public/journal.json" if public_ok else None,
            "truth_private": "truth-private/",
            "wall_s": wall_s,
            "cpu_s": cpu_s,
            "peak_rss_bytes": peak_rss_bytes(),
            "peak_rss_scope": "process_cumulative_max",
            "bytes": payload_bytes,
            "bytes_scope": "payload_before_checksums",
            "created_utc": utc_now(),
        }
        write_json(partial / "case.json", record)
        checksums = []
        for path in sorted(item for item in partial.rglob("*") if item.is_file()):
            checksums.append("%s  %s" % (sha256_file(path), path.relative_to(partial).as_posix()))
        write_bytes(partial / "checksums.sha256", ("\n".join(checksums) + "\n").encode("utf-8"))
        partial.rename(final)
        return record
    except Exception as error:
        failed = Path(out_root) / "runs" / (case_id + ".failed-" + uuid.uuid4().hex[:8])
        try:
            partial.rename(failed)
        except OSError:
            failed = partial
        failure = {
            "id": case_id,
            "status": "unusable",
            "error": "%s: %s" % (type(error).__name__, error),
            "wall_s": time.monotonic() - start_wall,
            "cpu_s": time.process_time() - start_cpu,
            "peak_rss_bytes": peak_rss_bytes(),
            "created_utc": utc_now(),
            "artifact": failed.relative_to(out_root).as_posix() if failed.exists() else None,
        }
        write_json(failed / "failure.json", failure)
        return failure


def case_public_record(record):
    return {
        "id": record["id"],
        "status": record.get("status"),
        "flags": record.get("flags", {}),
        "wall_s": record.get("wall_s"),
        "cpu_s": record.get("cpu_s"),
        "peak_rss_bytes": record.get("peak_rss_bytes"),
        "peak_rss_scope": record.get("peak_rss_scope"),
        "bytes": record.get("bytes"),
        "bytes_scope": record.get("bytes_scope"),
        "stop_time_s": record.get("stop_time_s"),
        "terminal_reason": record.get("terminal_reason"),
        "public_pair": record.get("public_pair"),
        "reused": bool(record.get("reused", False)),
    }


def build_case_inputs(plan, case):
    law_id = case["law_id"]
    return {
        **case,
        "_law": plan["inputs"]["laws"][law_id],
        "_scenario": plan["inputs"]["scenario"],
        "_calibration": plan["inputs"]["calibration"],
    }


def top_summary(plan, plan_sha, input_sha, records, started, state="completed"):
    completed = sum(1 for record in records if record.get("status") in ("completed", "invalid", "smoke"))
    unusable = sum(1 for record in records if record.get("status") == "unusable")
    scientific_valid = sum(1 for record in records
                           if record.get("flags", {}).get("scientific_valid") is True)
    return {
        "schema_version": 1,
        "plan_id": plan["plan_id"],
        "plan_sha256": plan_sha,
        "input_set_sha256": input_sha,
        "state": state,
        "mode": "full",
        "created_utc": utc_now(),
        "started_utc": started,
        "planned": len(plan["cases"]),
        "completed": completed,
        "unusable": unusable,
        "scientific_valid": scientific_valid,
        "cases": [case_public_record(record) for record in records],
        "resources": {
            "wall_s": sum(float(record.get("wall_s") or 0.0) for record in records),
            "cpu_s": sum(float(record.get("cpu_s") or 0.0) for record in records),
            "peak_rss_bytes": peak_rss_bytes(),
            "peak_rss_scope": "process_cumulative_max",
        },
        "claim": "no_estimator_accuracy_implication",
        "meaning": {
            "completed": "trajectory executed and its artifacts were written",
            "unusable": "trajectory raised and is not counted as completed",
            "scientific_valid": "completed trajectory passed start/finite/energy/terminal/target4/seed/law/public-pair checks",
            "not_a_result": "no estimator accuracy or hardware claim follows from this summary",
        },
        "public_pair": "per-case public/journal.json + public/passport.json",
        "truth_private": "per-case truth-private/",
        "stop_policy": {
            "internal_wall_timeout_s": None,
            "model_horizon_s": plan["generator"]["horizon_s"],
            "max_cases": 4,
            "outer_job": "not started by the pilot; lead owns the RUN gate",
        },
    }


def build_manifest(out_dir, plan, plan_sha, input_sha, records, started, mode):
    files = {}
    for path in sorted(item for item in Path(out_dir).rglob("*") if item.is_file()):
        relative = path.relative_to(out_dir).as_posix()
        if relative in ("manifest.json", "manifest.sha256"):
            continue
        files[relative] = sha256_file(path)
    versions = None
    for record in records:
        snapshot_path = Path(out_dir) / "runs" / record["id"] / "config.snapshot.json"
        if snapshot_path.is_file():
            versions = read_json(snapshot_path).get("versions")
            break
    return {
        "schema_version": 1,
        "plan_id": plan["plan_id"],
        "plan_sha256": plan_sha,
        "input_set_sha256": input_sha,
        "created_utc": utc_now(),
        "started_utc": started,
        "mode": mode,
        "assembly": plan["assembly"],
        "generator": plan["generator"],
        "power_cap_w": 30.0,
        "power_cap_note": plan["generator"].get("power_cap_note"),
        "seeds": plan["seeds"],
        "inputs": {
            "calibration_canonical_sha256": plan["inputs"]["calibration_canonical_sha256"],
            "calibration_file_sha256": plan["inputs"].get("calibration_file_sha256"),
            "laws_sha256": plan["inputs"]["laws_sha256"],
            "scenario_sha256": plan["inputs"]["scenario_sha256"],
            "module_sha256": plan["inputs"]["module_sha256"],
            "source_provenance": plan["inputs"].get("source_provenance", {}),
        },
        "versions": versions,
        "cases": [{
            "id": record["id"],
            "status": record.get("status"),
            "config_hash": record.get("config_hash"),
            "seed": record.get("seed", _seed_of(plan, record["id"])),
            "flags": record.get("flags", {}),
            "public_pair": record.get("public_pair"),
            "bytes": record.get("bytes"),
        } for record in records],
        "resources": {
            "wall_s": sum(float(record.get("wall_s") or 0.0) for record in records),
            "cpu_s": sum(float(record.get("cpu_s") or 0.0) for record in records),
            "peak_rss_bytes": peak_rss_bytes(),
            "disk_bytes": directory_bytes(out_dir),
            "disk_free_bytes": disk_free_bytes(out_dir),
        },
        "public_private_separation": {
            "estimator_inputs": ["runs/*/public/journal.json", "runs/*/public/passport.json"],
            "private_artifacts": ["runs/*/truth-private/"],
            "note": "the public pair is validated by tools.contact_flow.analyze.validate; truth is never read by that validator",
        },
        "stop_policy": {
            "internal_wall_timeout_s": None,
            "model_horizon_s": plan["generator"]["horizon_s"],
            "outer_job": "lead",
        },
        "files_sha256": files,
    }


def _seed_of(plan, case_id):
    for case in plan["cases"]:
        if case["id"] == case_id:
            return case["seed"]
    return None


# --------------------------------------------------------------------------- #
# modes
# --------------------------------------------------------------------------- #

def mode_dry_run(plan, plan_sha, input_sha):
    cases = []
    for case in plan["cases"]:
        cases.append({
            "id": case["id"], "seed": case["seed"], "law_id": case["law_id"],
            "scenario_id": case["scenario_id"],
            "horizon_s": plan["generator"]["horizon_s"],
            "stop_at_plateau": True,
            "power_cap_w": 30.0,
            "config_hash": case_config_hash(plan_sha, input_sha, case, "full",
                                            plan["generator"]["horizon_s"], True),
        })
    print(json.dumps(jsonable({
        "plan_id": plan["plan_id"],
        "plan_sha256": plan_sha,
        "input_set_sha256": input_sha,
        "assembly": plan["assembly"],
        "seeds": plan["seeds"],
        "cases": cases,
        "full_run_performed": False,
        "run_gate": plan.get("authority", {}).get("run_gate"),
    }), ensure_ascii=False, indent=2))
    return 0


def mode_full(plan, plan_sha, input_sha, output):
    out_dir = Path(output)
    summary_path = out_dir / "summary.json"
    if summary_path.is_file():
        previous = read_json(summary_path)
        if (previous.get("plan_sha256") == plan_sha
                and previous.get("input_set_sha256") == input_sha):
            print("pilot already completed for this plan: %s" % summary_path)
            return 0
        raise PlanError("output belongs to a different plan; choose a NEW output")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise PlanError("output is not empty and has no matching summary; choose a NEW output")
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = import_generator()
    started = utc_now()
    records = []
    for case in plan["cases"]:
        prepared = build_case_inputs(plan, case)
        record = run_case(out_dir, plan, plan_sha, input_sha, prepared, gen,
                          horizon_s=plan["generator"]["horizon_s"],
                          stop_at_plateau=True, scientific=True, mode="full")
        records.append(record)
        write_json(out_dir / "summary.json",
                   top_summary(plan, plan_sha, input_sha, records, started, state="running"))
        print("case %-28s %-10s wall=%7.1fs bytes=%9d"
              % (record["id"], record.get("status"), record.get("wall_s") or 0.0,
                 record.get("bytes") or 0))
    summary = top_summary(plan, plan_sha, input_sha, records, started, state="completed")
    write_json(out_dir / "summary.json", summary)
    manifest = build_manifest(out_dir, plan, plan_sha, input_sha, records, started, "full")
    write_json(out_dir / "manifest.json", manifest)
    write_bytes(out_dir / "manifest.sha256",
                (sha256_file(out_dir / "manifest.json") + "\n").encode("utf-8"))
    print(json.dumps(jsonable({key: summary[key] for key in REQUIRED_TOP_KEYS}),
                     ensure_ascii=False, indent=2))
    return 0 if summary["completed"] > 0 else 1


def mode_smoke(plan, plan_sha, input_sha, output, seconds):
    if seconds <= 0.0 or seconds > 16.0 or seconds % TICK_S:
        raise PlanError("--smoke-seconds must be a positive multiple of 2 s and <= 16 s")
    pin_cpu(1)
    out_dir = Path(output)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise PlanError("smoke output is not empty; choose a NEW directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = import_generator()
    started = utc_now()
    # One free-cooling and one virtual-copper probe: 2 x <=16 model seconds.
    probes = [case for case in plan["cases"]
              if case["seed"] == plan["seeds"][0]]
    records = []
    for case in probes:
        prepared = build_case_inputs(plan, case)
        record = run_case(out_dir, plan, plan_sha, input_sha, prepared, gen,
                          horizon_s=seconds, stop_at_plateau=False,
                          scientific=False, mode="smoke")
        records.append(record)
    thermal_model_s = seconds * len(records)
    wall_s = sum(float(record.get("wall_s") or 0.0) for record in records)
    cpu_s = sum(float(record.get("cpu_s") or 0.0) for record in records)
    payload = sum(int(record.get("bytes") or 0) for record in records)
    summary = {
        "schema_version": 1,
        "mode": "smoke",
        "not_counted": True,
        "scientific_claim": False,
        "plan_sha256": plan_sha,
        "input_set_sha256": input_sha,
        "created_utc": utc_now(),
        "started_utc": started,
        "thermal_model_s": thermal_model_s,
        "cases": [case_public_record(record) for record in records],
        "resources": {
            "wall_s": wall_s,
            "cpu_s": cpu_s,
            "peak_rss_bytes": peak_rss_bytes(),
            "peak_rss_scope": "process_cumulative_max",
            "payload_bytes": payload,
        },
        "throughput": {
            "model_s_per_wall_s": thermal_model_s / wall_s if wall_s > 0 else None,
            "wall_s_per_model_s": wall_s / thermal_model_s if thermal_model_s > 0 else None,
            "payload_bytes_per_model_s": payload / thermal_model_s if thermal_model_s > 0 else None,
        },
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "claim": "cost_probe_only_no_scientific_result",
    }
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(jsonable(summary), ensure_ascii=False, indent=2))
    return 0


def _tape_hash(seed, horizon_s, dynamics, np):
    obs, noise_t, noise_iv, missing = dynamics.observation_frame(int(seed), float(horizon_s))
    digest = hashlib.sha256()
    for array in (noise_t, noise_iv, np.asarray(missing, dtype=np.uint8)):
        block = np.ascontiguousarray(array)
        digest.update(str(block.shape).encode("ascii"))
        digest.update(block.tobytes())
    return digest.hexdigest()


def mode_verify(plan, plan_sha, input_sha, output):
    out_dir = Path(output)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise PlanError("verify output is not empty; choose a NEW directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = import_generator()
    np = gen.np
    horizon = 4.0
    seed_a, seed_b = plan["seeds"]
    tapes = {seed: _tape_hash(seed, horizon, gen.dynamics, np) for seed in (seed_a, seed_b)}
    case_f = next(case for case in plan["cases"] if case["law_id"] == "F" and case["seed"] == seed_a)
    case_f2 = next(case for case in plan["cases"] if case["law_id"] == "F" and case["seed"] == seed_b)
    case_u = next(case for case in plan["cases"] if case["law_id"] == "U1-base" and case["seed"] == seed_a)
    runs = {}
    for label, case in (("F_a", case_f), ("F_b", case_f2), ("U_a", case_u)):
        prepared = build_case_inputs(plan, case)
        obs, _, truth, trajectory = gen.dynamics.simulate(
            prepared["_calibration"], prepared["_scenario"], prepared["_law"],
            int(case["seed"]), horizon_s=horizon, max_horizon_s=horizon,
            stop_at_plateau=False)
        runs[label] = (obs, truth, trajectory)
    truth_equal = all(
        np.array_equal(runs["F_a"][1][key], runs["F_b"][1][key])
        for key in ("stage1_k", "stage2_k", "fixture_k")
    )
    same_tape_across_laws = all(
        np.isclose(runs["F_a"][0][key][0], runs["U_a"][0][key][0], rtol=0.0, atol=0.0)
        for key in ("stage1_k", "stage2_k", "fixture_k")
    )
    start_ok = all(abs(float(runs["F_a"][1][key][0]) - 300.0) <= 1e-9
                   for key in ("stage1_k", "stage2_k", "fixture_k"))
    passed_seed = runs["F_a"][2]["observation_profile"]["seed"] == seed_a
    passed_horizon = all(abs(float(run[2]["stop_time_s"]) - horizon) <= 1e-9
                         for run in runs.values())
    checks = {
        "start_300k": bool(start_ok),
        "declared_seed_used": bool(passed_seed),
        "passed_horizon_used": bool(passed_horizon),
        "truth_independent_of_tape_on_free_law": bool(truth_equal),
        "same_seed_tape_shared_by_F_and_U1_at_t0": bool(same_tape_across_laws),
        "tapes_differ_between_declared_seeds": bool(tapes[seed_a] != tapes[seed_b]),
    }
    result = {
        "schema_version": 1,
        "mode": "verify",
        "plan_sha256": plan_sha,
        "input_set_sha256": input_sha,
        "created_utc": utc_now(),
        "horizon_s": horizon,
        "seeds": plan["seeds"],
        "tape_sha256": tapes,
        "checks": checks,
        "all_passed": all(checks.values()),
        "note": "U1 truth is expected to depend on its seed because the controller consumes the noisy inputs; the tape itself is shared across laws for a given seed.",
    }
    write_json(out_dir / "verify.json", result)
    print(json.dumps(jsonable(result), ensure_ascii=False, indent=2))
    return 0 if result["all_passed"] else 1


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser():
    parser = argparse.ArgumentParser(
        description="C-CVTL first-trial pilot (S003, two seeds, free + U1-base).",
    )
    parser.add_argument("--plan", "--inputs", dest="plan", default=str(DEFAULT_PLAN),
                        help="frozen pilot-plan.json (alias: --inputs)")
    parser.add_argument("--output", default=None,
                        help="new output directory (default: <root>/output/pilot)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true",
                       help="validate the plan and print the four cases; no simulation")
    modes.add_argument("--verify", action="store_true",
                       help="short start/seed/tape checks; no full run")
    modes.add_argument("--smoke", action="store_true",
                       help="two <=16 model-second cost probes; not a scientific result")
    parser.add_argument("--smoke-seconds", type=float, default=16.0,
                        help="per-probe model seconds for --smoke (<=16; total <=32)")
    parser.add_argument("--cpu", type=int, default=1,
                        help="CPU index for --smoke affinity on Linux (default 1)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    set_single_thread_env()
    plan_path = Path(args.plan).expanduser()
    if not plan_path.is_absolute():
        plan_path = (Path.cwd() / plan_path).resolve()
    try:
        plan = load_plan(plan_path)
        plan_sha, input_sha = verify_plan(plan, plan_path)
        if args.dry_run:
            return mode_dry_run(plan, plan_sha, input_sha)
        if args.verify:
            output = Path(args.output) if args.output else ROOT / "output" / "pilot-verify"
            return mode_verify(plan, plan_sha, input_sha, output)
        if args.smoke:
            pin_cpu(args.cpu)
            output = Path(args.output) if args.output else ROOT / "output" / "pilot-smoke"
            return mode_smoke(plan, plan_sha, input_sha, output, args.smoke_seconds)
        output = Path(args.output) if args.output else ROOT / "output" / "pilot"
        return mode_full(plan, plan_sha, input_sha, output)
    except PlanError as error:
        print("pilot plan/interface error: %s" % error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
