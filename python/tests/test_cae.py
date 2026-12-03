import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cvtl_v2 import cae


def _csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def _meta(root, mutate=None):
    path = root / "meta.json"
    meta = json.loads(path.read_bytes())
    if mutate is not None:
        mutate(meta)
        path.write_text(json.dumps(meta), encoding="utf-8")
    return meta


def _rewrite(root, name, mutate, mutate_header=None):
    path = root / name
    with path.open(newline="", encoding="utf-8") as stream:
        header, *rows = csv.reader(stream)
    mutate(rows)
    if mutate_header is not None:
        mutate_header(header)
    _csv(path, header, rows)
    _meta(root, lambda meta: meta["sha256"].update({name: hashlib.sha256(path.read_bytes()).hexdigest()}))


class _KnownConductivity:
    def conductivity_difference(self, a, b):
        return 5.0 * (a - b)


def _fixture(root, *, dt=1.0, held_offset=0.0, off_grid=False, bg_mode=None,
             adiabatic=False, include_background=True, include_t1=True, temperature_offset=0):
    """Independent implicit-midpoint linear network: three masses + external T2."""
    root.mkdir()
    t = np.arange(0, 48 + dt / 2, dt)
    front = 4.25 if off_grid else 4.0
    if off_grid:
        t = np.sort(np.r_[t, front])
    power = np.select([(t >= front) & (t < 10), (t >= 10) & (t < 30)], [0.18, 0.055], 0.0)
    t2 = 4.7 + 1.1 * np.maximum(1 - t / 9, 0) + temperature_offset
    bg = np.full(len(t), 0.0 if adiabatic else 0.005)
    if bg_mode is not None:
        bg += 0.0001 * t
    # h–f, f–c, c–T2 [W/K]. f–c = (A/L = .02 m) * (k = 5 W/m/K).
    hf, fc, ct = 0.15, 0.10, 0.12
    network = np.array([[-hf, hf, 0], [hf, -hf - fc, fc], [0, fc, -fc - ct]])
    masses = np.array([0.023, 0.065, 0.038])
    capacity = np.diag(10 * masses)
    temp = np.zeros((len(t), 3))
    temp[0] = np.array([5.2, 5.1, 5.05]) + temperature_offset
    for i, p in enumerate(power[:-1]):
        width = t[i + 1] - t[i]
        b = (bg[i] + bg[i + 1]) / 2 if bg_mode == "linear" else bg[i]
        source = [p, 0, b + ct * (t2[i] + t2[i + 1]) / 2]
        temp[i + 1] = np.linalg.solve(capacity - width / 2 * network,
                                      (capacity + width / 2 * network) @ temp[i] + width * np.asarray(source))
    q = ct * (temp[:, 2] - t2)
    eq = np.r_[0, np.cumsum(np.diff(t) * (q[:-1] + q[1:]) / 2)]
    h = (temp - 4.0) * (10 * masses)
    names = ("h", "f", "c")
    sid = ("Th", "Tf", "Tc", "check_only", "stage2", "screen80")
    roles = ("heater", "object", "object", "object", "T2", "screen")
    s = (temp, 0.6 * temp[:, 0] + 0.4 * temp[:, 1] + held_offset, t2, np.full(len(t), 79.0))
    if include_t1:
        sid += ("stage1",)
        roles += ("T1",)
        s += (np.full(len(t), 51.0),)
    extra = ("B_object_W",) if include_background else ()
    _csv(root / "sensors.csv", ("t_s", *(f"T_{n}_K" for n in sid), "P_heater_W", *extra),
         np.column_stack((t, *s, power, *((bg,) if include_background else ()))))
    _csv(root / "enthalpy.csv", ("t_s", "H_total_J", *(f"H_{n}_J" for n in names)),
         np.column_stack((t, h.sum(axis=1), h)))
    _csv(root / "contact_flux.csv", ("t_s", "qc_instant_W", "E_qc_cum_J"), zip(t, q, eq))
    model = {"kind": "constant_cp", "cp_J_kg_K": 10.0, "T_min_K": 4.0, "T_max_K": 300.0}
    meta = {
        "schema_version": 1, "case_id": "linear-4-node-fixture", "assembly_id": "test-assembly",
        "solver": {"name": "independent midpoint", "version": "1"},
        "cad": {"revision": "synthetic-network", "sha256": hashlib.sha256(b"synthetic topology").hexdigest()},
        "units": {"time": "s", "length": "m", "mass": "kg", "temperature": "K", "power": "W",
                  "energy": "J", "resistance": "K/W"},
        "boundary": "object_to_stage2",
        "contact": {"surface_id": "c", "normal": "object_to_stage2", "area_m2": 1e-4,
                    "R_c_K_W": 1.0 / ct, "source": "fixture input"},
        "heater_contact": "fixture G = 0.15 W/K", "mesh": {"id": "4 nodes", "element_count": 4},
        "step_s": dt, "solver_max_step_s": dt, "fronts_s": [front, 10, 30],
        "parts": [{"id": n, "mass_kg": m, "material": {"id": "analytic cp", "source": "test only", "model": model}}
                  for n, m in zip(names, masses.tolist())],
        "sensors": [{"id": n, "role": role, "unit": "K", "xyz_m": [i * 1e-3, 0, 0],
                     "location": n, "orientation": [0, 0, 1], "held_out": n == "check_only"}
                     for i, (n, role) in enumerate(zip(sid, roles))],
        "background": {"status": "known", "constant_W": 0.005, "source": "test only"},
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()},
    }
    if bg_mode is not None:
        meta["background_reconstruction"] = bg_mode
    if adiabatic:
        meta["background_adiabatic"] = True
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


@pytest.fixture
def export(tmp_path):
    return _fixture(tmp_path / "export")


MULTI = {"sensor_by_part": {"h": "Th", "f": "Tf", "c": "Tc"}, "Tf": "Tf"}
SINGLE = {"sensor_by_part": dict.fromkeys(MULTI["sensor_by_part"], "Th"), "Tf": "Th"}


def test_signed_field_correction_and_recovery(export):
    multi = cae.evaluate_cae_sensor_layout(export, MULTI)
    single = cae.evaluate_cae_sensor_layout(export, SINGLE)
    expected_count = sum((48 - length) // 3 + 1 for length in (6, 12, 24))
    assert multi["window_count"] == multi["determined_count"] == single["determined_count"] == expected_count
    multi_max = max(abs(row["delta_q_W"]) for row in multi["windows"])
    single_max = max(abs(row["delta_q_W"]) for row in single["windows"])
    assert multi_max < 1e-13
    assert single_max > 1e-2
    assert min(row["delta_q_W"] for row in single["windows"]) < -1e-2
    assert max(row["delta_q_W"] for row in single["windows"]) > 1e-2
    assert single["energy_balance"]["min_contact_W"] < 0 < single["energy_balance"]["max_contact_W"]
    assert multi["run_digest"] != single["run_digest"]
    for row in single["windows"]:
        assert row["field_only_correction_W"] == pytest.approx(row["delta_q_W"], abs=1e-13)
        assert row["delta_q_mW"] == pytest.approx(1000 * row["delta_q_W"])
        assert row["unexplained_delta_q_W"] == pytest.approx(0, abs=1e-13)
    assert sum(group["window_count"] for group in single["window_groups"]) == expected_count
    assert {(g["T2_band_K"], g["contains_front"]) for g in single["window_groups"]} == {
        ("[0,10)", False), ("[0,10)", True)}
    print(f"{expected_count} windows, max |truth - estimate| W multi={multi_max:.12g}, one={single_max:.12g}; "
          f"energy {multi['energy_balance']}")


def test_delta_background_not_attributed_to_field(export):
    _meta(export, lambda m: m["background"].update(constant_W=0.003))
    report = cae.evaluate_cae_sensor_layout(export, MULTI)
    for row in report["windows"]:
        assert row["field_only_correction_W"] == pytest.approx(0, abs=1e-13)
        assert row["delta_q_W"] == pytest.approx(0.002, abs=1e-13)
        assert row["delta_background_J"] == pytest.approx(0.002 * row["L_s"], abs=1e-13)
        assert row["unexplained_delta_q_W"] == pytest.approx(0, abs=1e-13)


def test_unknown_background_preserved(export):
    _meta(export, lambda m: m["background"].update(status="unknown", constant_W=None))
    result = cae.evaluate_cae_sensor_layout(export, MULTI)
    assert result["determined_count"] == 0
    for row in result["windows"]:
        assert row["q_estimator_W"] is row["delta_q_W"] is None
        assert row["q_minus_B_estimator_W"] == pytest.approx(row["q_minus_B_truth_W"], abs=1e-13)
        assert row["field_only_correction_W"] == pytest.approx(0, abs=1e-13)
        assert "unknown_object_background" in row["reasons"]


def test_estimator_privacy_and_freeze_order(export, tmp_path, monkeypatch):
    out = tmp_path / "checked"
    original_estimate = cae.estimate_sensor_layout
    original_read = Path.read_bytes
    events = []

    def estimate(journal, passport, output_directory=None):
        encoded = json.dumps([journal, passport])
        assert "check_only" not in encoded and "contact_flux.csv" not in encoded and "enthalpy.csv" not in encoded
        assert "B_object_W" not in encoded
        assert "Th" not in journal["channels"] and "Tc" not in journal["channels"]
        for n in ("cae_encoded_voltage", "cae_encoded_current"):
            assert journal["channels"][n]["reconstruction"] == "previous"
            assert journal["channels"][n]["provenance"] == "synthetic encoding of P_heater_W"
        result = original_estimate(journal, passport, output_directory)
        events.append("estimated")
        return result

    def audited_read(path):
        if path.parent == export and path.name in ("contact_flux.csv", "enthalpy.csv"):
            assert events[0] == "estimated"
            assert (out / "frozen-estimate.json").is_file()
            events.append(path.name)
        return original_read(path)

    monkeypatch.setattr(cae, "estimate_sensor_layout", estimate)
    monkeypatch.setattr(Path, "read_bytes", audited_read)
    just_body = {"sensor_by_part": dict.fromkeys(MULTI["sensor_by_part"], "Tf"), "Tf": "Tf"}
    result = cae.evaluate_cae_sensor_layout(export, just_body, out)
    assert events == ["estimated", "enthalpy.csv", "contact_flux.csv"]
    assert result["held_out_sensor_ids"] == ["check_only"]
    assert hashlib.sha256((out / "frozen-estimate.json").read_bytes()).hexdigest() == result["frozen_estimate_sha256"]
    assert json.loads((out / "cae-report.json").read_bytes()) == result
    assert result["input_sha256"] == {p.name: hashlib.sha256(p.open("rb").read()).hexdigest() for p in export.iterdir()}
    other = _fixture(tmp_path / "perturbed", held_offset=8)
    alternate = cae.evaluate_cae_sensor_layout(other, just_body)
    assert alternate["frozen_estimate_sha256"] == result["frozen_estimate_sha256"]
    assert alternate["windows"] == result["windows"]
    assert alternate["run_digest"] != result["run_digest"]
    # Keep every selected public input byte-value identical; only alter the independent
    # checker background and allow the resulting known 0.0048 W mismatch in this audit.
    def perturb_background(rows):
        for r in rows:
            r[-1] = str(0.005 + 0.0001 * float(r[0]))

    _rewrite(other, "sensors.csv", perturb_background)
    b_alternate = cae.evaluate_cae_sensor_layout(other, just_body, tolerance_W=0.005)
    assert b_alternate["frozen_estimate_sha256"] == result["frozen_estimate_sha256"]
    assert b_alternate["energy_balance"]["max_abs_closure_W"] > 0.004
    with pytest.raises(cae.ContractError, match="public object sensor"):
        cae.evaluate_cae_sensor_layout(export, {**MULTI, "Tf": "check_only"})


def test_off_grid_front_partial_window_and_absent_t1(tmp_path):
    root = _fixture(tmp_path / "off-grid", off_grid=True, include_t1=False)
    out = tmp_path / "checked"
    layout = {**MULTI, "start_s": 3.8, "end_s": 5.2, "window_lengths_s": [1.4]}
    report = cae.evaluate_cae_sensor_layout(root, layout, out)
    row, = report["windows"]
    assert row["fronts_s"] == [4.25]
    assert row["delta_q_W"] == pytest.approx(0, abs=1e-13)
    assert report["energy_balance"]["intervals"] == 49
    estimate, = json.loads((out / "frozen-estimate.json").read_bytes())["windows"]
    assert estimate["E_h_J"] == pytest.approx((5.2 - 4.25) * 0.18, abs=1e-13)
    assert estimate["T1_mean_K"] is None
    journal = json.loads((out / "normalized-journal.json").read_bytes())
    assert "stage1" not in journal["channels"]


@pytest.mark.parametrize("mode", ["previous", "linear"])
def test_background_reconstruction_with_partial_interval(tmp_path, mode):
    root = _fixture(tmp_path / "ramp", bg_mode=mode)
    layout = {**MULTI, "start_s": 0.25, "end_s": 2.75, "window_lengths_s": [2.5]}
    report = cae.evaluate_cae_sensor_layout(root, layout)
    row, = report["windows"]
    expected = 0.005 * 2.5 + 0.0001 * (0.75 * 0 + 1 * 1 + 0.75 * 2)
    if mode == "linear":
        expected = 0.005 * 2.5 + 0.0001 * (2.75**2 - 0.25**2) / 2
    assert row["E_background_field_J"] == pytest.approx(expected, abs=1e-14)
    assert report["energy_balance"]["status"] == "passed"
    _meta(root, lambda meta: meta.update(background_reconstruction="linear" if mode == "previous" else "previous"))
    with pytest.raises(cae.ContractError, match="energy balance failed"):
        cae.evaluate_cae_sensor_layout(root, layout)


@pytest.mark.parametrize("adiabatic", [False, True])
def test_background_absent_needs_explicit_declaration(tmp_path, adiabatic):
    root = _fixture(tmp_path / "no-background", include_background=False, adiabatic=adiabatic)
    _meta(root, lambda meta: meta["background"].update(constant_W=0))  # Just the estimator assumption.
    report = cae.evaluate_cae_sensor_layout(root, MULTI)
    expected = "passed" if adiabatic else "undetermined"
    assert report["energy_balance"]["status"] == expected
    if adiabatic:
        assert report["energy_balance"]["max_abs_closure_W"] < 1e-13
        assert all(w["E_background_field_J"] == 0 for w in report["windows"])
    else:
        assert report["energy_balance"]["max_abs_closure_W"] is None
        assert all(w["E_background_field_J"] is None and w["q_minus_B_truth_W"] is None for w in report["windows"])
    print(f"B_object_W absent, adiabatic={adiabatic}: energy closure {expected}")


@pytest.mark.parametrize(("offset_K", "band"), [(15, "[10,40)"), (75, "[40,∞)")])
def test_temperature_grouping_uses_t2_not_screen_temperature(tmp_path, offset_K, band):
    root = _fixture(tmp_path / "temperature-shift", temperature_offset=offset_K)
    report = cae.evaluate_cae_sensor_layout(root, MULTI)
    assert {(g["T2_band_K"], g["contains_front"]) for g in report["window_groups"]} == {(band, False), (band, True)}


@pytest.mark.parametrize("dt", [1.0, 0.5])
def test_effective_links_recover_physical_values(tmp_path, dt):
    fixture = _fixture(tmp_path / "export", dt=dt)
    case = cae.load_cae_export(fixture)
    inputs = {"heater_parts": ("h",), "body_parts": ("f",), "sensors": ("Th", "Tf", "Tc"),
              "material": _KnownConductivity(), "fit_start_s": 4, "fit_end_s": 26, "background_fractions": (0, 0)}
    fit = cae.fit_4node_from_cae(case, **inputs)
    assert fit["G_h_f_W_K"] == pytest.approx(0.15, abs=1e-13)
    assert fit["A_over_L_f_c_m"] == pytest.approx(0.02, abs=1e-13)
    assert fit["h_f"]["rms_residual_W"] < 1e-13
    assert fit["f_c"]["rms_residual_W"] < 1e-13
    assert fit["h_f"]["n_intervals"] >= 20
    print(f"dt={dt} s: G_h-f={fit['G_h_f_W_K']:.12g} W/K, A/L={fit['A_over_L_f_c_m']:.12g} m; "
          f"RMS residuals {fit['h_f']['rms_residual_W']:.3g}, {fit['f_c']['rms_residual_W']:.3g} W")
    with pytest.raises(cae.ContractError, match="insufficient resolved thermal gradient"):
        cae.fit_4node_from_cae(case, **inputs, minimum_gradient_K=50)


@pytest.mark.parametrize(("mutation", "match"), [
    (lambda root: _meta(root, lambda m: m["parts"][0].pop("mass_kg")), r"parts\[0\].*required"),
    (lambda root: _meta(root, lambda m: m["contact"].update(normal="stage2_to_object")), r"contact.normal.*const"),
    (lambda root: _meta(root, lambda m: m.update(fronts_s=[4, 10.01, 30])), "exact P_heater_W change times"),
    (lambda root: _meta(root, lambda m: m.update(step_s=2)), r"step_s.*maximum"),
    (lambda root: (root / "intruder.txt").touch(), "exactly four regular files"),
    (lambda root: (root / "contact_flux.csv").write_text("changed"), "SHA-256 mismatch: contact_flux.csv"),
    (lambda root: _rewrite(root, "sensors.csv", lambda rows: rows[0].__setitem__(2, "nan")), "invalid decimal"),
    (lambda root: _rewrite(root, "sensors.csv", lambda rows: rows[1].__setitem__(0, "0")), "strictly increase"),
    (lambda root: _rewrite(root, "sensors.csv", lambda rows: rows.pop(1)), "maximum gap"),
    (lambda root: _rewrite(root, "sensors.csv", lambda rows: rows[0].__setitem__(-2, "-1")), "must be nonnegative"),
    (lambda root: _rewrite(root, "sensors.csv", lambda rows: None,
                           lambda header: header.__setitem__(slice(1, 3), header[2:0:-1])), "CSV header mismatch"),
    (lambda root: _rewrite(root, "sensors.csv", lambda rows: None,
                           lambda header: header.remove("P_heater_W")), "CSV header mismatch"),
    (lambda root: _rewrite(root, "enthalpy.csv", lambda rows: None,
                           lambda header: header.reverse()), "CSV header mismatch"),
    (lambda root: _rewrite(root, "enthalpy.csv", lambda rows: rows.pop(0)), "times do not match"),
    (lambda root: _rewrite(root, "enthalpy.csv", lambda rows: rows[3].__setitem__(2, "1")), "sum of all parts"),
    (lambda root: _rewrite(root, "contact_flux.csv", lambda rows: rows[1].__setitem__(0, "1.1")), "times do not match"),
    (lambda root: _rewrite(root, "contact_flux.csv", lambda rows: None,
                           lambda header: header.append("E_background_J")), "CSV header mismatch"),
])
def test_bad_exports_are_rejected(export, mutation, match):
    mutation(export)
    with pytest.raises(cae.ContractError, match=match):
        cae.load_cae_export(export)


@pytest.mark.parametrize(("columns", "error"), [((1,), "instantaneous/cumulative"), ((1, 2), "energy balance failed")])
def test_sign_inversion_fails_independent_checks(export, columns, error):
    def invert(rows):
        for row in rows:
            for col in columns:
                row[col] = str(-float(row[col]))

    _rewrite(export, "contact_flux.csv", invert)
    with pytest.raises(cae.ContractError, match=error):
        cae.check_cae_energy_balance(cae.load_cae_export(export))


def test_default_cli_fresh_process(export, tmp_path):
    layout_path, out = tmp_path / "layout.json", tmp_path / "out"
    layout_path.write_text(json.dumps(MULTI), encoding="utf-8")
    args = [sys.executable, "-B", "-m", "cvtl_v2.cae", str(export), "--layout", str(layout_path), "--output", str(out)]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(args, cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr.decode()
    report = json.loads((out / "cae-report.json").read_bytes())
    assert report["run_digest"] == json.loads(proc.stdout)["run_digest"]
    assert len(report["run_digest"]) == 64
    assert {p.name for p in (out / "estimate").iterdir()} == {"receipt.json", "windows.json", "windows.csv", "budget.csv"}
    assert json.loads((out / "estimate" / "windows.json").read_bytes()) == json.loads(
        (out / "frozen-estimate.json").read_bytes())["windows"]
    duplicate = subprocess.run(args, cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, check=False)
    assert duplicate.returncode == 2
    assert b"File exists" in duplicate.stderr
