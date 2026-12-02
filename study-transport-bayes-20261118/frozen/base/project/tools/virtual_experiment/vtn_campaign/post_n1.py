"""Run the post-N1 simulation phases only after their recorded dependencies pass."""

import argparse
from collections import defaultdict
import fcntl
import os
from pathlib import Path
import time

import numpy as np

from tools.virtual_experiment.vtn_campaign import compact, n1, post_models, post_select, rate_rescue
from tools.virtual_experiment.vtn_v3 import dynamics, run

HORIZON_S = 36 * 3600
SCHEMA = "cvtl-vtn-v3-post-n1"
TICK_S = 2
PHASES = ("N2", "N3", "DOBS", "DSTRUCT", "HOLDOUT", "NUMERIC")
CAPS = dict(zip(PHASES, (36864, 34816, 640, 640, 16384, 256), strict=True))
CONTROLS = ("F", "T06", "T24", "R06-OLS24-K32", "R24-OLS24-K64", "P_A", "P_B", "U1-base")
OBSERVATIONS = post_models.OBSERVATIONS
STRUCTURES = post_models.STRUCTURES[1:]
SEEDS = {"N2": range(6301, 6305), "N3": range(6401, 6405), "HOLDOUT": range(6501, 6509),
         "DOBS": range(6601, 6603), "DSTRUCT": range(6601, 6603)}
SCREEN_SHA = "5f996f8a1d9010f9cea93e0f8dba29a7acae42da59e7a95e0da03b0f8a2de0c8"
REPLACEMENT_SHA = "b27a7358a0c5831bac95992e0646ccd9db542e01372e1bdc64ccb6cb31b51f3a"
M1_EVIDENCE_SHA = "b6c07480536fbf183c72503acc16d0f2291c67fe799ed27ba1ddbed0cfa94df1"
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def atomic_record(path, value):
    if path.is_file():
        if run.read_json(path) != value:
            raise ValueError(f"Сохранённый состав изменился: {path}")
    else:
        run.pilot.json_file(path, value)
    return run.digest(path)


def status(path, phase, state, detail=None):
    run.pilot.json_file(path, {"phase": phase, "state": state, "detail": detail,
                               "updated_utc": run.utc()})


resolve = post_models.resolve_law


def execute(output, calibration, source_hash, job, horizon, series_hash):
    return run.archive_run(output, calibration, source_hash, job, horizon, series_hash, resolve=resolve,
                           simulate_run=post_models.simulate, window_writer=compact.write_windows,
                           selection_metrics=n1.metrics_for_selection)


def complete_series(path, expected_count=None, expected_sha=None):
    """Read published, immutable block indexes and bind them to all jobs of a finished series."""
    state = run.read_json(path / "status.json")
    manifest_path = path / "series-manifest.json"
    sha = run.digest(manifest_path)
    manifest = run.read_json(manifest_path)
    if (state["state"] != "finished" or state["failed"] or state["manifest_sha256"] != sha
            or (expected_sha is not None and sha != expected_sha)
            or manifest["profile"] != "test_only" or manifest["hardware_enabled"] is not False):
        raise ValueError(f"Серия/хэш/исход не подтверждены: {path}")
    jobs = manifest["jobs"]
    if (expected_count is not None and len(jobs) != expected_count) or state["completed"] != len(jobs):
        raise ValueError(f"Неверное число прогонов: {path}")
    expected_groups = run.blocks(jobs)
    if set(state["published_complete_blocks"]) != set(expected_groups):
        raise ValueError(f"Неполные опубликованные группы: {path}")
    records = []
    for block_id, group in expected_groups.items():
        block = run.read_json(path / "blocks" / f"{block_id}.json")
        ids = [j["run_id"] for j in group]
        if not block["complete"] or block["block"] != block_id or block["runs"] != ids:
            raise ValueError(f"Расхождение состава: {path}/{block_id}")
        rows = block["summaries"]
        if [row["run_id"] for row in rows] != ids:
            raise ValueError(f"Расхождение опубликованных результатов: {path}/{block_id}")
        for job, row in zip(group, rows, strict=True):
            scenario = job["scenario_private"]
            if row["law_id"] != job["law"]["law_id"]:
                raise ValueError(f"Расхождение law_id: {row['run_id']}")
            # Bind the summary itself and all immutable scientific files before ranking.
            run_dir = path / "runs" / row["run_id"]
            archived = run.checked_result(run_dir, run.digest_value({"series_hash": sha, "job": job}))
            if archived is None or (row["target4_reached"], row["selection_metrics"], row["metric_12s"]) != (
                    archived["target4_reached"], archived["selection_metrics"], archived["metrics"]["12"]):
                raise ValueError(f"Результат опубликованного прогона не совпал: {row['run_id']}")
            records.append(dict(row, physics_id=scenario.get("physics_id", scenario["scenario_id"]),
                                model=scenario.get("model", "M0"), seed=job["seed"]))
    return sha, manifest, records


def training(path, replacements, functional):
    a, ma, rows = complete_series(path, 8580, SCREEN_SHA)
    b, mb, replacement_rows = complete_series(replacements, 60, REPLACEMENT_SHA)
    cases = {(row["physics_id"], row["seed"]) for row in rows}
    if (len(cases) != 30 or len(mb["intended_blocks"]) != 30
            or {(r["physics_id"], r["seed"]) for r in replacement_rows} != cases
            or {r["law_id"] for r in replacement_rows} != set(CONTROLS[3:5])
            or ma["identity"]["functional_laws_sha256"] != functional):
        raise ValueError("Исходный N1 и замена R-контролей не образуют заданную матрицу")
    for manifest, rows_, width in ((ma, rows, 286), (mb, replacement_rows, 2)):
        by_group = defaultdict(set)
        for row in rows_:
            by_group[row["physics_id"], row["seed"]].add(row["law_id"])
        expected_laws = {j["law"]["law_id"] for j in manifest["jobs"]}
        if len(expected_laws) != width or any(v != expected_laws for v in by_group.values()):
            raise ValueError("Законы должны совпадать во всех физических группах")
    return {"screen": a, "replacements": b}, rows, {(case, "M0", seed) for case, seed in cases}


def split_rows(path, expected_tag, expected_sha):
    if run.digest(path) != expected_sha:
        raise ValueError(f"Не совпал SHA физического шарда: {expected_tag}")
    rows = run.csv_rows(path)
    counts = {"N2": 64, "N3": 32, "HOLDOUT": 64}
    if (len(rows) != counts[expected_tag] or {r["stage"] for r in rows} != {expected_tag}
            or len({r["scenario_id"] for r in rows}) != len(rows)):
        raise ValueError(f"Не совпал состав {expected_tag}")
    return rows


def diagnostic_physics():
    coords = [(1., 1., 1.), (2./3., 1., 1.), (1., 1., 1.25), (1.5, 1.25, .75)]
    return [dict(scenario_id=f"D{i}", Gc_factor=c, A1_factor=a1, A2_factor=a2,
                 H2_scale=1., Hf_scale=1., Af_m2=0.) for i, (c, a1, a2) in enumerate(coords)]


def scenarios(phase, physics):
    models = ("M0", "M1") if phase in ("N2", "N3", "HOLDOUT") else ("M0",)
    observations = OBSERVATIONS if phase == "DOBS" else ("O0",)
    structures = STRUCTURES if phase == "DSTRUCT" else ("nominal",)
    return [dict(row, physics_id=row["scenario_id"],
                 scenario_id=f'{row["scenario_id"]}-{m}-{o}-{s}',
                 model=m, observation=o, structure=s)
            for row in physics for m in models for o in observations for s in structures]


def jobs_for(phase, law_rows, physics):
    jobs = [
        {"run_id": f'{case["scenario_id"]}-{seed}-{law["law_id"]}-base', "law": law,
         "scenario_private": case, "seed": seed, "refined": False,
         "plot": False}
        for case in scenarios(phase, physics) for seed in SEEDS[phase] for law in law_rows
    ]
    if not jobs or len(jobs) > CAPS[phase] or len({j["run_id"] for j in jobs}) != len(jobs):
        raise ValueError(f"Неверный состав {phase}")
    return jobs


def qualification_jobs(jobs, phase):
    """One frozen representative for each generator/profile/structure, using extreme cold energy."""
    by_variant = {}
    for job in jobs:
        sc, law = job["scenario_private"], job["law"]
        if "energy_300_to_4_j" not in law:
            continue
        key = (sc["model"], sc["observation"], sc["structure"])
        score = float(law["energy_300_to_4_j"]) * float(law["fraction_cold"])
        if key not in by_variant or score > by_variant[key][0]:
            by_variant[key] = (score, job)
    if not by_variant:
        raise ValueError(f"Нет квалификационных кандидатов {phase}")
    return [dict(job, refined=fine, plot=True, run_id=job["run_id"][:-4] + ("fine" if fine else "base"))
            for _, job in by_variant.values() for fine in (False, True)]


def materialized_series(path, stage, jobs, calibration, cfg, evidence_sha=None, *, executor=execute):
    path.mkdir(parents=True, exist_ok=True)
    (path / "runs").mkdir(exist_ok=True)
    groups = run.blocks(jobs)
    with (path / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sha = run.lock_manifest(path, {"schema": SCHEMA, "profile": "test_only", "hardware_enabled": False,
                                       "stage": stage,"identity": cfg["identity"], "horizon_s": HORIZON_S,
                                       "qualification_sha256": evidence_sha,
                                       "estimator_hash": run.digest_value(run.ESTIMATOR),
                                       "intended_blocks": {name: len(group) for name, group in groups.items()},
                                       "jobs": jobs})
        slots = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        workers = min(len(jobs), slots or 1)
        end = run.run_queue(path, jobs, calibration, cfg["calibration_sha"], HORIZON_S,
                            sha, workers, cfg["per_disk"], execute=executor, publish=n1.publish)
        if end:
            raise RuntimeError(f"Отказы выполнения в {stage}: {path}")
    return sha


def qualify(path, phase, jobs, calibration, cfg):
    chosen = qualification_jobs(jobs, phase)
    sha = materialized_series(path, f"{phase}-qualification", chosen, calibration, cfg)
    evidence = []
    sizes = []
    for i in range(0, len(chosen), 2):
        pair = []
        for job in chosen[i:i+2]:
            folder = path / "runs" / job["run_id"]
            row = run.checked_result(folder, run.digest_value({"series_hash": sha, "job": job}))
            pair.append((folder, row))
            sizes.append(row["resources"]["export_bytes"])
        evidence.append(numeric_pair(*pair, calibration))
    report = {"passed": all(row["passed"] for row in evidence), "pairs": evidence,
              "phase": phase, "series_sha256": sha, "maximum_export_bytes": max(sizes),
              "acceptance": run.BUDGET, "identity": cfg["identity"]}
    digest = atomic_record(path / "qualification.json", report)
    if not report["passed"]:
        raise RuntimeError(f"Не пройдена численная квалификация {phase}: {path}")
    return digest, max(sizes)


def numeric_pair(first, second, calibration):
    proof = rate_rescue.pair_result(first, second, calibration)
    left, right = (run.pilot.load_arrays(item[0] / "truth-private/states.npz") for item in (first, second))
    n = min(len(left["time_s"]), len(right["time_s"]))
    for name in ("vtn_k", "hidden_k"):
        a, b = left.get(name), right.get(name)
        active_a = a is not None and np.isfinite(a[0])
        active_b = b is not None and np.isfinite(b[0])
        if active_a != active_b:
            raise ValueError(f"Численные пары имеют разные активные узлы: {name}")
        if active_a:
            difference = float(np.max(np.abs(a[:n] - b[:n])))
            proof["max_temperature_change_k"] = max(proof["max_temperature_change_k"], difference)
    proof["passed"] &= proof["max_temperature_change_k"] <= run.BUDGET["max_temperature_change_k"]
    return proof

SHARD_HASHES = {
    "N2": "ae1b154e2e3b88099a9b5c53532183e225e5161359204a4c9e46669cd5173eb1",
    "N3": "fca252e9171b21249177e006787cb880acc1668f76f0d56951cd722ace57b9e9",
    "HOLDOUT": "98c15c1d1a8c734bd351b4ac86d027dcefdabfb8bd95102b8a7616011533d205",
}


def crossings(trace, sample_time):
    return dynamics._crossings(sample_time, trace)[0]


def compatibility(calibration, history, output, identity):
    evidence = run.read_json(history)
    if run.digest(history) != M1_EVIDENCE_SHA or not evidence:
        raise ValueError("Не подтверждена архивная опора M1")
    accepted = [r for r in evidence if r["hidden"] == [.1, 10.]]
    if len(accepted) != 20 or not all(r["compatible"] for r in accepted):
        raise ValueError("Архивная M1 не принята")
    if output.is_file():
        report = run.read_json(output)
        if report["identity"] != identity or not report["passed"]:
            raise ValueError("Снимок или результат опоры M1 отличается")
        return run.digest(output)
    # Reproduce the archived, nominal F anchor on identical zero applied power.
    horizon = 5940
    schedule = (np.arange(0., horizon, TICK_S), np.zeros(horizon // TICK_S))
    f = resolve({"law_id": "F"})
    traces = []
    for model in ("M0", "M1"):
        _, commands, truth, summary = post_models.simulate(
            calibration, {"scenario_id": "archive-tune-nominal-free", "model": model},
            f, 6201, horizon_s=horizon, replay=schedule, stop_at_plateau=False)
        if summary["stop_time_s"] != horizon or not np.array_equal(commands["applied_w"], schedule[1]):
            raise ValueError(f"{model} не воспроизвела опорную подачу")
        traces.append(truth)
    a, b = traces
    if not np.array_equal(a["time_s"], b["time_s"]):
        raise ValueError("Сетка опор M1 не совпала")
    time_1s = np.arange(0., horizon + 1.)
    thermal = [{key: np.interp(time_1s, x["time_s"], x[key]) for key in
                ("stage1_k", "stage2_k", "fixture_k")} for x in traces]
    ref_t2 = thermal[0]["stage2_k"]
    zone_masks = {f"{hi / 10:g}–{lo / 10:g}": (ref_t2 > lo / 10) & (ref_t2 <= hi / 10)
                  for hi, lo, _ in dynamics.pilot.BANDS}
    zone_masks["tail"] = time_1s >= horizon - 600
    modes = [x["map_extended"][np.searchsorted(x["time_s"], time_1s, side="right") - 1] for x in traces]
    supports = all(set(modes[0][m]) == set(modes[1][m]) for m in zone_masks.values())
    differences = {key: thermal[1][key] - thermal[0][key] for key in thermal[0]}
    rms = {zone: {key: float(np.sqrt(np.mean(d[mask]**2))) for key, d in differences.items()}
           for zone, mask in zone_masks.items() if np.any(mask)}
    a_cross, b_cross = [crossings(r["stage2_k"], time_1s) for r in thermal]
    limits = all((t is None and b_cross[k] is None)
                 or (t is not None and b_cross[k] is not None and abs(t - b_cross[k]) <= max(5., .02*t))
                 for k, t in a_cross.items())
    old_n = next(r for r in accepted if r["scenario"] == "tune-nominal" and r["protocol"] == "free")
    old_times_agree = all((old["reference_s"] is None and a_cross[f'{old["level_k"]:g}'] is None)
                          or (old["reference_s"] is not None and a_cross[f'{old["level_k"]:g}'] is not None
                              and abs(old["reference_s"] - a_cross[f'{old["level_k"]:g}']) <= 2)
                          for old in old_n["events"])
    report = {
        "identity": identity, "past_evidence_sha256": M1_EVIDENCE_SHA, "anchor": "tune-nominal/free",
        "alpha": .1, "tau_s": 10., "passed": supports and limits and old_times_agree
        and max(v for zone in rms.values() for v in zone.values()) <= .1,
        "same_support": supports, "old_reference_times_pass": old_times_agree, "rms_k": rms,
        "crossings_s": {"M0": a_cross, "M1": b_cross},
    }
    digest = atomic_record(output, report)
    if not report["passed"]:
        raise ValueError(f"Опора M1 не прошла проверку: {output}")
    return digest


def wait_input(path, state_path):
    while True:
        candidate = path / "status.json"
        if candidate.is_file():
            reading = run.read_json(candidate)
            if reading["state"] == "finished":
                return
            if reading["state"] == "finished_with_errors":
                raise RuntimeError(f"N1 завершился с ошибками: {path}")
            detail = {k: reading.get(k) for k in ("state", "completed", "active", "total", "queued")}
        else:
            detail = {"path": str(path)}
        status(state_path, "N1", "waiting_input", detail)
        time.sleep(60)


def expected_cases(phase, physics):
    return {(sc["physics_id"], sc["model"], seed)
            for sc in scenarios(phase, physics) for seed in SEEDS[phase]}


def freeze_select(path, candidates, records, count, cohort, source_shas, cfg):
    selection = post_select.selection_evidence(candidates, records, count, expected=cohort)
    freeze = {
        **selection, "source_manifests": source_shas, "identity": cfg["identity"],
        "estimator_hash": run.digest_value(run.ESTIMATOR),
        "control_law_hashes": {x["law_id"]: run.digest_value(x) for x in cfg["controls"]},
        "law_hashes": {x["law_id"]: post_select.behavioral_hash(x) for x in selection["laws"]},
    }
    return selection["laws"], atomic_record(path, freeze)


def full_phase(output, phase, law_rows, physics, calibration, cfg, state_path):
    path = output / phase
    jobs = jobs_for(phase, law_rows, physics)
    status(state_path, phase, "qualifying", {"jobs": len(jobs)})
    evidence_sha, max_bytes = qualify(output / f"{phase}-qualification", phase, jobs, calibration, cfg)
    status(state_path, phase, "running", {"jobs": len(jobs), "qualification_sha256": evidence_sha})
    stage_cfg = dict(cfg, per_disk=max(cfg["per_disk"], 2 * max_bytes))
    sha = materialized_series(path, phase, jobs, calibration, stage_cfg, evidence_sha)
    status(state_path, phase, "finished", {"jobs": len(jobs), "manifest_sha256": sha})
    return path


def numeric_design(path, selected, output):
    """Predeclare a finite independent audit from N3 before opening HOLDOUT."""
    sha = run.digest(path / "series-manifest.json")
    manifest = run.read_json(path / "series-manifest.json")
    selected_ids = {law["law_id"] for law in selected}
    # Comparable, fixed physical-case/seed/model pairs versus U1. Pick a
    # nominal proxy and the weakest-contact, highest-background and lowest
    # background points, deterministic ties. Up to 32 pairs (192 added runs).
    cases = {job["scenario_private"]["physics_id"]: job["scenario_private"] for job in manifest["jobs"]}
    keys = [
        min(cases, key=lambda k: (abs(float(cases[k]["Gc_factor"]) - 1) +
                                  abs(float(cases[k]["A1_factor"]) - 1) +
                                  abs(float(cases[k]["A2_factor"]) - 1), k)),
        min(cases, key=lambda k: (float(cases[k]["Gc_factor"]), k)),
        min(cases, key=lambda k: (-float(cases[k]["A2_factor"]), k)),
        min(cases, key=lambda k: (float(cases[k]["A2_factor"]), k)),
    ]
    eligible = [job for job in manifest["jobs"] if job["scenario_private"]["physics_id"] in keys
                and job["scenario_private"]["model"] == "M0" and job["seed"] == 6401]
    grouped = defaultdict(dict)
    for job in eligible:
        if job["law"]["law_id"] in selected_ids | {"U1-base"}:
            grouped[job["scenario_private"]["physics_id"]][job["law"]["law_id"]] = job
    bundle = []
    seen = set()
    train_anchors = []
    for case in dict.fromkeys(keys):
        group = grouped[case]
        for law_id in sorted(selected_ids):
            if law_id not in group or "U1-base" not in group:
                continue
            refs = [group[law_id], group["U1-base"]]
            train_anchors.append([j["run_id"] for j in refs])
            for j in refs:
                if j["run_id"] in seen:
                    continue
                seen.add(j["run_id"])
                reference = path / "runs" / j["run_id"]
                commands = reference / "commands.npz"
                duration = run.read_json(reference / "summary.json")["stop_time_s"]
                bundle.append(dict(j, refined=True, plot=True, run_id=j["run_id"] + "-numeric-closed-fine"))
                if duration >= 24:
                    sc = dict(j["scenario_private"], numeric_replay_file=str(commands),
                              numeric_replay_sha256=run.digest(commands), numeric_replay_duration_s=duration)
                    for fine in (False, True):
                        bundle.append(dict(j, refined=fine, plot=True, scenario_private=sc,
                                           run_id=j["run_id"] + ("-numeric-fixed-fine" if fine else "-numeric-fixed-base")))
    if not bundle or len(bundle) > CAPS["NUMERIC"]:
        raise ValueError("Неверный бюджет NUMERIC")
    atomic_record(output, {"anchors": train_anchors, "jobs": bundle,
                           "selection_before_holdout": True, "source": str(path),
                           "source_manifest_sha256": sha})
    return bundle


def numeric_simulate(calibration, scenario, law, seed, *, horizon_s, refined):
    file = scenario.get("numeric_replay_file")
    if file is None:
        return post_models.simulate(calibration, scenario, law, seed, horizon_s=horizon_s, refined=refined)
    path = Path(file)
    if run.digest(path) != scenario["numeric_replay_sha256"]:
        raise ValueError("Запись подачи NUMERIC изменилась")
    data = run.pilot.load_arrays(path)
    end = scenario["numeric_replay_duration_s"]
    return post_models.simulate(calibration, scenario, law, seed, horizon_s=end, refined=refined,
                                replay=(data["command_time_s"], data["applied_w"]), stop_at_plateau=False)


def numeric_execute(output, calibration, source_hash, job, horizon, series_hash):
    actual = job["scenario_private"].get("numeric_replay_duration_s", horizon)
    return run.archive_run(output, calibration, source_hash, job, actual, series_hash, resolve=resolve,
                           simulate_run=numeric_simulate, window_writer=compact.write_windows,
                           selection_metrics=n1.metrics_for_selection)


def numeric_report(path, source, jobs, calibration, sha):
    evidence = []
    for job in jobs:
        key = job["run_id"]
        if key.endswith("-numeric-fixed-base"):
            right_id = key.removesuffix("base") + "fine"
            first = path / "runs" / key
            second = path / "runs" / right_id
            mode = "fixed"
        elif key.endswith("-numeric-closed-fine"):
            first = source / "runs" / key.removesuffix("-numeric-closed-fine")
            second = path / "runs" / key
            mode = "closed"
        else:
            continue
        row = numeric_pair((first, run.read_json(first / "summary.json")),
                           (second, run.read_json(second / "summary.json")), calibration)
        evidence.append(dict(row, mode=mode, base_id=first.name, refined_id=second.name))
    return {"passed": bool(evidence) and all(r["passed"] for r in evidence),
            "pairs": evidence, "acceptance": run.BUDGET, "series_sha256": sha}


def ready_queue(args, calibration, cfg, candidates, functional):
    out = args.output
    state_path = out / "campaign-status.json"
    atomic_record(out / "queue.json", {
        "profile": "test_only", "hardware_enabled": False, "caps": CAPS,
        "stages": [
            {"phase": "N2", "wait_for": ["N1 Screen", "60 replacements", "M1", "N2 qualification"]},
            {"phase": "N3", "wait_for": ["N2", "parent freeze", "N3 qualification"]},
            {"phase": "DOBS", "wait_for": ["N3", "finalist freeze", "DOBS qualification"]},
            {"phase": "DSTRUCT", "wait_for": ["DOBS", "DSTRUCT qualification"]},
            {"phase": "HOLDOUT", "wait_for": ["DSTRUCT", "finalist freeze", "HOLDOUT qualification"]},
            {"phase": "NUMERIC", "wait_for": ["HOLDOUT", "training-side audit freeze"]},
        ],
        "identity": cfg["identity"], "screen_manifest": SCREEN_SHA, "replacement_manifest": REPLACEMENT_SHA,
        "controls": list(CONTROLS),
        "horizon_s": HORIZON_S,
        "disk_reserve_gib": 30,
        "archive": "compact_replay_v3",
    })
    phase = "M1"
    try:
        status(state_path, phase, "qualifying")
        m1_sha = compatibility(calibration, args.m1_audit, out / "m1-compatibility.json", cfg["identity"])
        phase = "N1"
        wait_input(args.screen, state_path)
        wait_input(args.replacements, state_path)
        status(state_path, phase, "validating_input")
        sources, index, seeds = training(args.screen, args.replacements, functional)
        chosen, n2_freeze = freeze_select(out / "N2-selection.json", candidates, index, 64, seeds,
                                          {**sources, "m1": m1_sha}, cfg)
        del index

        phase = "N2"
        physics2 = split_rows(args.n2, phase, SHARD_HASHES[phase])
        p2 = full_phase(out, phase, chosen + cfg["controls"], physics2, calibration, cfg, state_path)
        sha2, _, rows2 = complete_series(p2)
        parents, n3_freeze = freeze_select(out / "N3-parents.json", chosen, rows2, 16,
                                            expected_cases(phase, physics2), {phase: sha2, "selection": n2_freeze}, cfg)
        del rows2

        phase = "N3"
        neighbors = post_select.neighbors(parents)
        physics3 = split_rows(args.n3, phase, SHARD_HASHES[phase])
        p3 = full_phase(out, phase, neighbors + cfg["controls"], physics3, calibration, cfg, state_path)
        sha3, _, rows3 = complete_series(p3)
        finalists, final_freeze = freeze_select(out / "finalists.json", neighbors, rows3, 8,
                                                expected_cases(phase, physics3),
                                                {phase: sha3, "parents": n3_freeze}, cfg)
        del rows3
        numerics = numeric_design(p3, finalists, out / "numeric-selection.json")
        lineup = finalists + cfg["controls"]
        phase = "DOBS"
        p_obs = full_phase(out, phase, lineup, diagnostic_physics(), calibration, cfg, state_path)
        # Only publish a reference in DSTRUCT: baseline O0 is already recorded with the
        # same case/seed/law in DOBS. Do not make a second baseline trajectory.
        phase = "DSTRUCT"
        atomic_record(out / "DSTRUCT-o0-baseline.json", {"source_manifest_sha256":
                      run.digest(p_obs / "series-manifest.json"), "source": str(p_obs),
                      "profile": "O0", "model": "M0", "structure": "nominal"})
        full_phase(out, phase, lineup, diagnostic_physics(), calibration, cfg, state_path)

        phase = "HOLDOUT"
        if run.digest(out / "finalists.json") != final_freeze:
            raise ValueError("Заморозка финалистов изменилась")
        atomic_record(out / "HOLDOUT-release.json", {
            "finalists_sha256": final_freeze, "estimator_hash": run.digest_value(run.ESTIMATOR),
            "identity": cfg["identity"], "numeric_selection_sha256": run.digest(out / "numeric-selection.json"),
            "holdout_shard_sha256": SHARD_HASHES[phase],
        })
        # This is the first read of the held-out shard. No selection follows the holdout.
        held = split_rows(args.holdout, phase, SHARD_HASHES[phase])
        # Never choose a probe based on the results of the held-out run.
        full_phase(out, phase, lineup, held, calibration, cfg, state_path)
        phase = "NUMERIC"
        path = out / phase
        status(state_path, phase, "running", {"jobs": len(numerics)})
        sha = materialized_series(path, phase, numerics, calibration, cfg,
                                  run.digest(out / "numeric-selection.json"), executor=numeric_execute)
        report = numeric_report(path, p3, numerics, calibration, sha)
        atomic_record(path / "report.json", report)
        status(state_path, phase, "finished" if report["passed"] else "finished_with_sensitivity", {
            "jobs": len(numerics), "manifest_sha256": sha,
            "numeric_pairs_passed": sum(r["passed"] for r in report["pairs"]),
            "numeric_pairs_total": len(report["pairs"]),
        })
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        status(state_path, phase, "blocked", str(error))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--functional", type=Path, required=True)
    p.add_argument("--screen", required=True, type=Path)
    p.add_argument("--replacements", required=True, type=Path)
    p.add_argument("--m1-audit", required=True, type=Path)
    p.add_argument("--n2", required=True, type=Path)
    p.add_argument("--n3", required=True, type=Path)
    p.add_argument("--holdout", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--m1-only", action="store_true")
    args = p.parse_args()
    if any(os.environ.get(k) != "1" for k in THREADS):
        p.error("Численным библиотекам нужен один поток на траекторию")
    calibration, _, law_rows, functional = n1.read_design(args.inputs, args.functional)
    by_id = {law["law_id"]: law for law in law_rows}
    by_id.update({name: {"law_id": name, "amplitude_w": values[0], "gain_cap_w_per_k_s": values[1]}
                  for name, values in rate_rescue.CONTROLLERS.items()})
    candidates = [law for law in law_rows if "energy_300_to_4_j" in law]
    package = dict(n1.identity(args.inputs, functional), post_n1={
        str(Path(module.__file__).name): run.digest(Path(module.__file__))
        for module in (post_models, post_select, rate_rescue)
    })
    package["post_n1"]["dispatcher"] = run.digest(Path(__file__))
    config = {"identity": package, "controls": [by_id[key] for key in CONTROLS],
              "calibration_sha": run.digest(args.inputs / "calibration.json"), "per_disk": 64 * 1024**2}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.m1_only:
            print(compatibility(calibration, args.m1_audit, args.output / "m1-compatibility.json", package))
        else:
            ready_queue(args, calibration, config, candidates, functional)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
