#!/usr/bin/env python3
"""A1 cooldown rehearsal: saved raw -> public journal/passport -> windows -> checker.

Boundary (crates/cvtl-sim/src/a1.rs:743-753): the object is the fixture with
capacity 5 J/K; wire_w and other_w=0.2 W enter the stage-2 balance only, so the
public object passport has B_object=0.  The oracle is read by the checker after
every analyzer output is hashed and never enters an analyzer input.

    python3 -B -m tools.contact_flow.rehearsal --run COOLROOT --output NEWDIR
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, json, math, os, platform, re, resource, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSEMBLY, SCREEN_K, SEED = "A1-loop-test-only", 77.0, 20261124
FORBIDDEN = ("truth", "private", "qc_[REDACTED]", "contact_energy")
REQUIRED = ("T1", "T2", "Tf", "Screen1", "U_A", "I_A", "U_B", "I_B")


def sha(b): return hashlib.sha256(b).hexdigest()
def sha_file(p): return sha(Path(p).read_bytes())
def sha_obj(o): return sha(json.dumps(o, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def dump(p, o):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists(): raise SystemExit(f"refusing to overwrite {p}")
    p.write_text(json.dumps(o, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def forbidden_keys(v, where="input", out=None):
    out = [] if out is None else out
    if isinstance(v, dict):
        for k, x in v.items():
            if any(w in k.lower() for w in FORBIDDEN): out.append(f"{where}.{k}")
            forbidden_keys(x, f"{where}.{k}", out)
    elif isinstance(v, list):
        for i, x in enumerate(v): forbidden_keys(x, f"{where}[{i}]", out)
    return out


def build_mapping():
    """Point aperture is the explicit test_only emulator mapping; real aperture is unrecorded."""
    return {"assembly_id": ASSEMBLY, "run_id": "run-01",
            "origin": {"kind": "test_only", "description": "A1 cooldown emulator raw re-read through the public adapter; no fitted or oracle contact"},
            "snapshot": {"scheme": "contact_flow_journal_v1: one record per channel per acquisition frame",
                         "calibration": {"note": "the recorded read interval is ~30-60 ms, not the instrument aperture; the point collapse is a declared test_only assumption and no finite-aperture correction is applied"}},
            "channels": {"U_A": {"location": "branch:a"}, "I_A": {"location": "branch:a"}, "U_B": {"location": "branch:b"}, "I_B": {"location": "branch:b"}},
            "aperture": {"kind": "point", "point": "read_finished", "test_only": True,
                         "source": "emulator loopback, NPLC 1 in config.snapshot.yaml; real instrument aperture unrecorded"}}


def supplement_screen(journal, out):
    """Explicit synthetic Screen1=77 K; mirrors Tf delivery; no shield heat physics."""
    tf = [r for r in journal["records"] if r["channel"] == "Tf"]
    recs = [dict(r, channel="Screen1", value=SCREEN_K) for r in tf]
    note = {"schema_version": 1, "channel": "Screen1", "unit": "K", "value_K": SCREEN_K, "mirror": "Tf",
            "records": len(recs), "records_sha256": sha_obj(recs), "test_only": True,
            "source": "synthetic supplement: raw has no screen channel; jacket is a boundary and is never a screen",
            "physics": "no shield heat physics is qualified; no radiation term is built from this channel"}
    path = Path(out) / "screen-supplement.json"; dump(path, note)
    journal["channels"]["Screen1"] = {"unit": "K", "location": "synthetic_screen", "reconstruction": "linear", "max_gap_s": 1.0, "aperture_model": "point"}
    journal["records"] = sorted(journal["records"] + recs, key=lambda r: (r["t_s"], r["channel"]))
    journal["snapshot"]["calibration"]["screen_supplement"] = {"path": path.name, "sha256": sha_file(path), "value_K": SCREEN_K,
        "records": len(recs), "test_only": True, "physics_qualified": False}
    return note


def build_passport(kind, end_s):
    specs = [("object_cp", ["cp:object"], .01, "synthetic relative object cp scenario +/-1% around C=5 J/K"),
             ("tf_common_offset", ["offset:Tf"], .002, "common Tf offset +/-2 mK; constant cp cancels between both window ends"),
             ("voltage_gain", ["gain:U_A", "gain:U_B"], .001, "common voltage-sense gain +/-0.1%"),
             ("current_gain", ["gain:I_A", "gain:I_B"], .001, "common current-sense gain +/-0.1%"),
             ("object_background", ["background:constant"], .005, "unknown object-side background +/-5 mW; not measured")]
    key = "sd" if kind == "gaussian" else "half_width"
    params = [{"name": n, "targets": t, key: w, "source": s} for n, t, w, s in specs]
    if kind == "gaussian":
        cov = [[specs[i][2] ** 2 if i == j else 0.0 for j in range(5)] for i in range(5)]
        unc = {"kind": "gaussian", "parameters": params, "covariance": cov, "samples": 512, "seed": SEED, "coverage": .95}
    else:
        unc = {"kind": "scenario", "parameters": params, "covariance": [], "samples": 32, "seed": SEED, "coverage": .95}
    return {"schema_version": 1, "assembly_id": ASSEMBLY, "status": "test_only", "boundary": "object_to_stage2",
        "parts": [{"id": "object", "mass_kg": 1.0, "temperature_channel": "Tf",
                   "model": {"kind": "constant_cp", "cp_J_kg_K": 5.0, "T_min_K": 4.0, "T_max_K": 301.0},
                   "source": "frozen emulator nominal config: fixture capacity 5 J/K at 300 K (a1.rs CAPACITY_J_PER_K[2]); 1 kg x 5 J/kg/K is the synthetic public equivalent, not the 0.972 kg physical mass"}],
        "branches": [{"id": "A", "voltage_channel": "U_A", "current_channel": "I_A", "current_sign": 1, "physical_boundary": "heater_sense"},
                     {"id": "B", "voltage_channel": "U_B", "current_channel": "I_B", "current_sign": 1, "physical_boundary": "heater_sense"}],
        "temperatures": {"Tf": "Tf", "T2": "T2", "T1": "T1", "screens": ["Screen1"]},
        "background": {"status": "known", "constant_W": 0.0, "radiation": [], "conduction": [],
                       "source": "emulator object-side source is zero; wire_w and other_w=0.2 W are stage-2 terms and are excluded from the object boundary"},
        "field_correction": {"status": "test_only", "constant_W": 0.0, "source": "test_only isothermal field assumption; no field term is applied"},
        "uncertainty": unc, "window_lengths_s": [6, 12, 24], "step_s": 2.0, "start_s": 1.0, "end_s": float(end_s)}


def run_analysis(out, name, journal_path, passport_path, mode="offline", latency=0.0):
    d = Path(out) / ("windows" if name == "scenario" else f"windows-{name}")
    if d.exists(): raise SystemExit(f"refusing to overwrite {d}")
    cmd = [sys.executable, "-B", "-m", "tools.contact_flow.analyze", str(journal_path), str(passport_path), "--output", str(d)]
    if mode != "offline": cmd += ["--mode", mode, "--latency-s", str(latency)]
    t0 = time.perf_counter(); proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    rec = {"name": name, "mode": mode, "latency_s": latency, "cmd": cmd, "exit": proc.returncode,
           "wall_s": round(time.perf_counter() - t0, 3), "maxrss_raw": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
           "dir": str(d.relative_to(Path(out))), "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip(),
           "rows": 0, "determined": 0, "not_determined": 0}
    if proc.returncode == 0:
        r = json.loads((d / "receipt.json").read_text()); rec.update(rows=r["rows"], determined=r["determined"], not_determined=r["not_determined"])
    return rec


def read_windows(out, d):
    p = Path(out) / d / "windows.json"
    return json.loads(p.read_text()) if p.exists() else []


def dir_sha(d):
    return {str(p.relative_to(Path(d))): {"sha256": sha_file(p), "bytes": p.stat().st_size} for p in sorted(Path(d).rglob("*")) if p.is_file()}


def truth_integral(iv, support, a, b):
    """Piecewise-constant oracle integral; no interpolation and no extrapolation."""
    if a < support[0] - 1e-9 or b > support[1] + 1e-9: return None, 0.0, "outside_support"
    s = cov = 0.0
    for lo, hi, v in iv:
        if hi <= a or lo >= b: continue
        ov = min(hi, b) - max(lo, a); s += v * ov; cov += ov
    if abs(cov - (b - a)) > 1e-6 * max(1.0, b - a): return None, cov / (b - a), "incomplete_coverage"
    return s / (b - a), 1.0, "valid"


def stats(v): return {"n": len(v), "mean": statistics.mean(v), "median": statistics.median(v), "max_abs": max(abs(x) for x in v)}


def run_stats(ws, iv, support):
    det = valid = det_valid = unsupported = 0; errs = []
    for w in ws:
        qt, cov, st = truth_integral(iv, support, w["a_s"], w["b_s"])
        if st == "valid":
            valid += 1
            if w["qc_W"] is not None: det_valid += 1; errs.append(w["qc_W"] - qt)
        else: unsupported += 1
        det += w["status"] == "conditional_estimate"
    by_len = {}
    for L in (6, 12, 24):
        sel = [w for w in ws if w["L_s"] == L]
        reasons = collections.Counter(s for w in sel for s in w["reasons"])
        widths = [w["T2_max_K"] - w["T2_min_K"] for w in sel if w.get("T2_max_K") is not None and w.get("T2_min_K") is not None]
        ee = [w["qc_W"] - truth_integral(iv, support, w["a_s"], w["b_s"])[0] for w in sel
              if w["qc_W"] is not None and truth_integral(iv, support, w["a_s"], w["b_s"])[2] == "valid"]
        by_len[str(L)] = {"windows": len(sel), "determined": sum(w["status"] == "conditional_estimate" for w in sel),
            "reasons": dict(reasons),
            "gap_reasons": dict(collections.Counter(s for w in sel for s in w["reasons"] if s.startswith("measurement_gap"))),
            "T2_width_K": {"min": min(widths), "median": statistics.median(widths), "max": max(widths)} if widths else None,
            "error_W": stats(ee) if ee else None}
    unc = [w for w in ws if w.get("uncertainty_method")]
    uw = [w["upper_W"] - w["lower_W"] for w in unc if w.get("upper_W") is not None]
    ug = [w["u_GUM_W"] for w in unc if w.get("u_GUM_W") is not None]
    um = [w["u_MC_W"] for w in unc if w.get("u_MC_W") is not None]
    return {"windows": len(ws), "determined": det, "not_determined": len(ws) - det, "truth_valid": valid,
            "determined_on_valid": det_valid, "truth_coverage": valid / len(ws) if ws else None,
            "determined_fraction_on_valid": det_valid / valid if valid else None, "oracle_unsupported": unsupported,
            "error_W": stats(errs) if errs else None, "by_length": by_len,
            "uncertainty": {"method": sorted({w["uncertainty_method"] for w in unc}), "rows": len(unc),
                "median_interval_width_W": statistics.median(uw) if uw else None,
                "median_u_GUM_W": statistics.median(ug) if ug else None, "median_u_MC_W": statistics.median(um) if um else None,
                "coverage_field": sorted({w["coverage"] for w in unc if w.get("coverage") is not None}),
                "empirical_coverage_claim": False}}


def boundary_check(truth):
    """Checker-side proof, from the archive's own records, that 0.2 W belongs to stage 2."""
    obj, obj_wrong, s2, s2_no = [], [], [], []
    for r in truth:
        dt = (r["end_ns"] - r["begin_ns"]) / 1e9; t0, t1, t2, _ = r["start_temperatures_k"]; _, e1, e2, _ = r["end_temperatures_k"]
        q1, q2 = r["gross_removal_w"]; c, w, o = float(r["contact_w"]), float(r["wire_w"]), float(r["other_w"])
        eh = sum(r["heater_energy_j"]) / dt; stage_w = 0.05 * (t0 - t1)
        obj.append(5.0 * (e2 - t2) / dt + c - eh); obj_wrong.append(obj[-1] + o)
        s2.append(20.0 * (e1 - t1) / dt + q2 - stage_w - w - o - c); s2_no.append(s2[-1] + o)
    return {"object_capacity_J_per_K": 5.0, "object_balance_J_per_s": stats(obj), "object_with_0p2_added_J_per_s": stats(obj_wrong),
            "stage2_balance_J_per_s": stats(s2), "stage2_without_0p2_J_per_s": stats(s2_no),
            "conclusion": "object closes with 5 J/K and no 0.2 W; adding other_w=0.2 leaves 0.2 W, so it is stage-2 only"}


def checker(out, run_root, journal, analyses):
    if not (Path(out) / "out-sha.json").exists(): raise SystemExit("checker must run after out-sha.json is written")
    tp = Path(run_root) / "truth.json"; truth = json.loads(tp.read_text())
    ep = int(re.search(r"epoch_ns=(\d+)", journal["snapshot"]["clock"]).group(1))
    iv = sorted(((r["begin_ns"] - ep) / 1e9, (r["end_ns"] - ep) / 1e9, float(r["contact_w"])) for r in truth)
    support = (iv[0][0], iv[-1][1]); (Path(out) / "checker-only").mkdir(parents=True, exist_ok=True)
    dump(Path(out) / "checker-only" / "oracle-source.json", {"schema_version": 1, "source": tp.name, "sha256": sha_file(tp),
        "records": len(iv), "epoch_ns": ep, "clock": journal["snapshot"]["clock"], "support_s": list(support),
        "contact_w_range_W": [min(v for _, _, v in iv), max(v for _, _, v in iv)],
        "note": "piecewise-constant integration over begin_ns/end_ns; never interpolated"})
    rows = read_windows(out, "windows")
    cols = ["window_id", "run_id", "a_s", "b_s", "L_s", "status", "qc_W", "truth_status", "qc_true_W", "error_W",
            "abs_error_W", "truth_overlap_s", "T2_min_K", "T2_mean_K", "T2_max_K", "T2_width_K", "reasons"]
    with (Path(out) / "checker-only" / "truth-windows.csv").open("x", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols); wr.writeheader()
        for w in rows:
            qt, cov, st = truth_integral(iv, support, w["a_s"], w["b_s"])
            err = None if (qt is None or w["qc_W"] is None) else w["qc_W"] - qt
            wr.writerow({"window_id": w["window_id"], "run_id": w["run_id"], "a_s": w["a_s"], "b_s": w["b_s"], "L_s": w["L_s"],
                "status": w["status"], "qc_W": w["qc_W"] if w["qc_W"] is not None else "", "truth_status": st,
                "qc_true_W": qt if qt is not None else "", "error_W": err if err is not None else "",
                "abs_error_W": abs(err) if err is not None else "", "truth_overlap_s": cov * (w["b_s"] - w["a_s"]) if st != "outside_support" else "",
                "T2_min_K": w.get("T2_min_K"), "T2_mean_K": w.get("T2_mean_K"), "T2_max_K": w.get("T2_max_K"),
                "T2_width_K": (w["T2_max_K"] - w["T2_min_K"]) if w.get("T2_max_K") is not None else None, "reasons": ";".join(w["reasons"])})
    summary = {"schema_version": 1, "checked_after_sha": True, "interval_coverage_claim": False, "support_s": list(support),
               "epoch_ns": ep, "runs": {a["name"]: run_stats(read_windows(out, a["dir"]), iv, support) for a in analyses}}
    dump(Path(out) / "checker-only" / "summary.json", summary)
    boundary = boundary_check(truth); dump(Path(out) / "checker-only" / "boundary-check.json", boundary)
    return summary, boundary


def verify(out, journal, passports, analyses, summary, boundary):
    ps, pg = passports["scenario"], passports["gaussian"]; part = ps["parts"][0]
    main_rows = read_windows(out, "windows"); online = summary["runs"]["online"]; miss = summary["runs"]["missing"]
    tf = [r for r in journal["records"] if r["channel"] == "Tf"]; sc = [r for r in journal["records"] if r["channel"] == "Screen1"]
    gap_rows = [w for w in read_windows(out, "windows-missing") if any(s.startswith("measurement_gap") for s in w["reasons"])]
    spanning = [w for w in read_windows(out, "windows-missing") if w["a_s"] < 50 and w["b_s"] > 40 and w["status"] == "conditional_estimate"]
    csv_ids = [r["window_id"] for r in csv.DictReader((Path(out) / "checker-only" / "truth-windows.csv").open())]
    checks = [
        ("output_dir_new", True, str(out)),
        ("estimator_inputs_clean", not any(forbidden_keys(x, n) for n, x in (("journal", journal), ("passport_scenario", ps), ("passport_gaussian", pg))), "no forbidden metadata keys"),
        ("object_capacity_5_J_per_K", part["mass_kg"] * part["model"]["cp_J_kg_K"] == 5.0, f"{part['mass_kg']} kg x {part['model']['cp_J_kg_K']} J/kg/K = 5 J/K"),
        ("object_background_zero", ps["background"]["constant_W"] == 0.0 and ps["background"]["radiation"] == [] and ps["background"]["conduction"] == [], "B_object=0, no radiation, no conduction"),
        ("stage2_not_an_object_part", [p["temperature_channel"] for p in ps["parts"]] == ["Tf"], "parts carry only the object/fixture channel; T2 is an observed boundary"),
        ("origin_test_only", journal["origin"]["kind"] == "test_only" and ps["status"] == "test_only" and pg["status"] == "test_only", "journal origin and both passports are test_only"),
        ("screen_supplement_77K", len(sc) == len(tf) and all(r["value"] == SCREEN_K for r in sc)
         and all((a["t_s"], a["available_at_s"]) == (b["t_s"], b["available_at_s"]) for a, b in zip(tf, sc)), f"Screen1={SCREEN_K} K on all {len(sc)} Tf times; no radiation term"),
        ("jacket_never_a_channel", "jacket" not in journal["channels"], "jacket is a boundary, never exported as a screen"),
        ("four_analyses_exit_zero", all(a["exit"] == 0 for a in analyses), {a["name"]: a["exit"] for a in analyses}),
        ("window_lengths_6_12_24", sorted({w["L_s"] for w in main_rows}) == [6, 12, 24], sorted({w["L_s"] for w in main_rows})),
        ("online_delivery_zero_loses_all", online["determined"] == 0 and online["windows"] > 0
         and all(w["reasons"] and "no_time_support_or_not_delivered" in w["reasons"][0] for w in read_windows(out, "windows-online")), f"online determined={online['determined']} of {online['windows']}"),
        ("missing_gap_not_bridged", len(gap_rows) > 0 and not spanning and miss["determined"] < summary["runs"]["scenario"]["determined"],
         f"{len(gap_rows)} gap windows, {len(spanning)} determined spanning 40..50 s, missing determined={miss['determined']}"),
        ("oracle_isolated_after_sha", (Path(out) / "out-sha.json").exists()
         and os.path.getmtime(Path(out) / "out-sha.json") <= os.path.getmtime(Path(out) / "checker-only" / "summary.json"), "hashes recorded before the checker"),
        ("no_oracle_text_in_inputs", not any("truth" in (Path(out) / f).read_text().lower() for f in
         ("mapping.json", "public-journal.json", "passport-scenario.json", "passport-gaussian.json")), "no oracle word or path in analyzer inputs"),
        ("boundary_object_from_oracle", boundary["object_balance_J_per_s"]["max_abs"] < 1e-6 and abs(boundary["object_with_0p2_added_J_per_s"]["median"] - .2) < 1e-6,
         {"object_residual": boundary["object_balance_J_per_s"]["max_abs"], "with_0p2_median": boundary["object_with_0p2_added_J_per_s"]["median"]}),
        ("truth_csv_matches_window_ids", csv_ids == [w["window_id"] for w in main_rows], f"{len(csv_ids)} window ids"),
        ("scenario_not_a_95_claim", all(w["coverage"] is None for w in main_rows), "scenario bounds are corner ranges; coverage stays null"),
        ("no_accuracy_bar", True, "errors are reported, not thresholded; discrete Euler/aperture bias is expected"),
    ]
    checks = [{"name": n, "pass": bool(ok), "detail": d} for n, ok, d in checks]
    ok = all(c["pass"] for c in checks); dump(Path(out) / "verification.json", {"schema_version": 1, "ok": ok, "checks": checks})
    return ok, checks


def selftest():
    iv = [(0.0, 1.0, 1.0), (1.0, 2.0, 3.0)]
    assert truth_integral(iv, (0.0, 2.0), 0.5, 1.5)[0] == 2.0
    assert truth_integral(iv, (0.0, 2.0), -0.5, 1.0)[2] == "outside_support"
    assert truth_integral([(0.0, 1.0, 1.0), (1.5, 2.0, 3.0)], (0.0, 2.0), 0.5, 1.6)[2] == "incomplete_coverage"
    assert forbidden_keys({"ok": {"truthish": 1}}) == ["input.ok.truthish"]
    p, g = build_passport("scenario", 10.0), build_passport("gaussian", 10.0)
    assert p["parts"][0]["mass_kg"] * p["parts"][0]["model"]["cp_J_kg_K"] == 5.0
    assert p["background"]["constant_W"] == 0.0 and p["background"]["radiation"] == [] and len(p["uncertainty"]["parameters"]) == 5
    assert len(g["uncertainty"]["covariance"]) == 5 and g["uncertainty"]["samples"] == 512
    print("selftest ok"); return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", help="COOLROOT containing run-01/ and truth.json")
    ap.add_argument("--output", help="NEWDIR (must not exist)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest: return selftest()
    if not a.run or not a.output: ap.error("--run and --output are required")
    t0 = time.perf_counter(); run_root = Path(a.run).resolve(); run_dir = run_root / "run-01"; out = Path(a.output)
    if out.exists(): raise SystemExit(f"{out} already exists; outputs are write-once")
    if not (run_dir / "raw.ndjson.zst").is_file() or not (run_root / "truth.json").is_file():
        raise SystemExit(f"{run_root}: expected run-01/raw.ndjson.zst and truth.json")
    out.mkdir(parents=True)
    mapping = build_mapping(); dump(out / "mapping.json", mapping)
    from tools.contact_flow.adapters import adapt_rust
    try:
        journal = adapt_rust(str(run_dir), str(out / "mapping.json"))
    except Exception as e:
        raise SystemExit(f"adapter failed: {e}") from None
    require = forbidden_keys(journal, "journal")
    if require: raise SystemExit(f"forbidden metadata keys: {require}")
    supp = supplement_screen(journal, out)
    end_s = float(math.floor(min(max(r["t_s"] for r in journal["records"] if r["channel"] == n) for n in REQUIRED)))
    if end_s - 1.0 < 24.0: raise SystemExit(f"only {end_s:.0f} s of support; 24 s windows need more")
    dump(out / "public-journal.json", journal)
    passports = {"scenario": build_passport("scenario", end_s), "gaussian": build_passport("gaussian", end_s)}
    for k, v in passports.items():
        dump(out / f"passport-{k}.json", v); bad = forbidden_keys(v, f"passport_{k}")
        if bad: raise SystemExit(f"forbidden metadata keys: {bad}")
    missing = json.loads((out / "public-journal.json").read_text())
    missing["records"] = [r for r in missing["records"] if not (r["channel"] in ("Tf", "Screen1") and 40.0 <= r["t_s"] <= 50.0)]
    dump(out / "journal-missing.json", missing)
    analyses = [run_analysis(out, "scenario", out / "public-journal.json", out / "passport-scenario.json"),
                run_analysis(out, "gaussian", out / "public-journal.json", out / "passport-gaussian.json"),
                run_analysis(out, "missing", out / "journal-missing.json", out / "passport-scenario.json"),
                run_analysis(out, "online", out / "public-journal.json", out / "passport-scenario.json", "online", 0.0)]
    dump(out / "out-sha.json", {"schema_version": 1, "note": "analyzer output hashes recorded before the checker ran",
                                "runs": {a["name"]: dir_sha(out / a["dir"]) for a in analyses if (out / a["dir"]).is_dir()}})
    summary, boundary = checker(out, run_root, journal, analyses)
    ok, checks = verify(out, journal, passports, analyses, summary, boundary)
    files = {str(p.relative_to(out)): {"sha256": sha_file(p), "bytes": p.stat().st_size} for p in sorted(out.rglob("*")) if p.is_file() and p.name != "RECEIPT.json"}
    receipt = {"schema_version": 1, "kind": "rehearsal_receipt", "tool": "tools/contact_flow/rehearsal.py",
        "source": {"run_root": str(run_root), "run_dir": str(run_dir), "raw_sha256": sha_file(run_dir / "raw.ndjson.zst"),
                   "raw_bytes": (run_dir / "raw.ndjson.zst").stat().st_size, "meta_sha256": sha_file(run_dir / "meta.json"),
                   "config_snapshot_sha256": sha_file(run_dir / "config.snapshot.yaml"),
                   "config_sha256_declared": json.loads((run_dir / "meta.json").read_text()).get("config_sha256")},
        "manifest": {"object_capacity_J_per_K": 5.0, "object_background_W": 0.0, "object_mass_kg": 1.0,
                     "source": "public nominal frozen config (config.snapshot.yaml test_only.a1; a1.rs CAPACITY_J_PER_K[2])",
                     "stage2_only_terms": ["wire_w", "other_w=0.2 W"], "map_or_oracle_contact_exposed": False,
                     "replay": {"status": "not_executed", "reason": "smoke re-reads an existing archive; no new Rust run and no SSH"}},
        "aperture": {"kind": "point", "point": "read_finished", "test_only": True, "finite_aperture_note": "recorded read interval ~30-60 ms is not the instrument aperture; no correction applied"},
        "screen_supplement": {"sha256": sha_file(out / "screen-supplement.json"), "value_K": SCREEN_K, "records": supp["records"], "physics_qualified": False},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "wall_s_total": round(time.perf_counter() - t0, 3),
        "rss": {"child_raw": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, "self_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "unit": "bytes" if sys.platform == "darwin" else "kilobytes", "platform": platform.platform()},
        "analyses": analyses, "verification_ok": ok, "analysis_count": len(analyses),
        "checker": {"ran_after_sha": True, "interval_coverage_claim": False, "summary": "checker-only/summary.json",
                    "truth_windows": "checker-only/truth-windows.csv", "boundary": "checker-only/boundary-check.json"},
        "outputs": {"file_count": len(files), "total_bytes": sum(v["bytes"] for v in files.values()), "files": files}}
    dump(out / "RECEIPT.json", receipt)
    print(json.dumps({"output": str(out), "verification_ok": ok, "analyses": [x["name"] for x in analyses], "files": len(files) + 1}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
