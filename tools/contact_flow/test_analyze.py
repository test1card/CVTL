"""Independent fixtures, schema checks and closed-form tests for the analyzer.

Run from the repository root:
    python3 -B -m unittest tools.contact_flow.test_analyze -v

Every expected number below comes from the closed-form model in examples.py
(C dTf/dt = P + B - qc, piecewise-linear Tf), not from analyze.py.
"""
from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.contact_flow import analyze as core   # noqa: E402
from tools.contact_flow import examples as gen   # noqa: E402

TOL = 1e-9
HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# minimal JSON-Schema validator (stdlib only; primary validator for the tests)
# ---------------------------------------------------------------------------
class SchemaError(AssertionError):
    pass


def _is(value, name):
    if name == "null":
        return value is None
    if name == "boolean":
        return isinstance(value, bool)
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if name == "string":
        return isinstance(value, str)
    if name == "array":
        return isinstance(value, list)
    if name == "object":
        return isinstance(value, dict)
    raise SchemaError("unknown schema type " + name)


def validate(value, schema, root, path="$"):
    if "$ref" in schema:
        target = root
        for part in schema["$ref"][2:].split("/"):
            target = target[part]
        return validate(value, target, root, path)
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is(value, t) for t in types):
            raise SchemaError(f"{path}: expected {types}, got {value!r}")
    if "const" in schema and value != schema["const"]:
        raise SchemaError(f"{path}: const {schema['const']!r} != {value!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaError(f"{path}: {value!r} not in {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaError(f"{path}: {value} < minimum {schema['minimum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise SchemaError(f"{path}: {value} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaError(f"{path}: {value} > maximum {schema['maximum']}")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            raise SchemaError(f"{path}: {value} >= exclusiveMaximum {schema['exclusiveMaximum']}")
    if isinstance(value, str) and len(value) < schema.get("minLength", 0):
        raise SchemaError(f"{path}: shorter than minLength")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", len(value)):
            raise SchemaError(f"{path}: array length {len(value)} outside bounds")
        if "items" in schema:
            for i, item in enumerate(value):
                validate(item, schema["items"], root, f"{path}[{i}]")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                raise SchemaError(f"{path}: missing required {key}")
        if len(value) < schema.get("minProperties", 0):
            raise SchemaError(f"{path}: fewer than minProperties")
        props = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in props:
                validate(item, props[key], root, f"{path}.{key}")
            elif extra is False:
                raise SchemaError(f"{path}: unexpected property {key}")
            elif isinstance(extra, dict):
                validate(item, extra, root, f"{path}.{key}")
    if "oneOf" in schema:
        passed = 0
        for sub in schema["oneOf"]:
            try:
                validate(value, sub, root, path)
                passed += 1
            except SchemaError:
                pass
        if passed != 1:
            raise SchemaError(f"{path}: oneOf matched {passed} branches")
    if "required" in schema and isinstance(value, dict) and "properties" not in schema:
        for key in schema["required"]:
            if key not in value:
                raise SchemaError(f"{path}: missing required {key}")


def _schema(name):
    return json.loads((HERE / name).read_text())


def _check(obj, schema_name):
    schema = _schema(schema_name)
    validate(obj, schema, schema)
    return True


# ---------------------------------------------------------------------------
class Fixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples, cls.truth = gen.build_bundle()

    def run_analysis(self, journal, passport, **kw):
        return core.analyze(copy.deepcopy(journal), copy.deepcopy(passport), **kw)

    def by_id(self, result):
        return {w["window_id"]: w for w in result["windows"]}

    # 1 ------------------------------------------------------------------
    def test_schema_accepts_examples_and_nulls(self):
        for name, obj in self.examples.items():
            schema = "journal.schema.json" if name.endswith("journal.json") else "passport.schema.json"
            self.assertTrue(_check(obj, schema), name)
        self.assertIsNone(self.examples["unknown-passport.json"]["background"]["constant_W"])
        nulls = copy.deepcopy(self.examples["analytic-passport.json"])
        nulls["parts"][0]["mass_kg"] = None
        nulls["parts"][0]["model"] = None
        self.assertTrue(_check(nulls, "passport.schema.json"))

    # 2 ------------------------------------------------------------------
    def test_schema_rejects_placeholders_and_extras(self):
        passport = copy.deepcopy(self.examples["analytic-passport.json"])
        zeros = copy.deepcopy(passport)
        zeros["parts"][0]["mass_kg"] = 0.0
        with self.assertRaises(SchemaError):
            _check(zeros, "passport.schema.json")
        leak = copy.deepcopy(passport)
        leak["truth"] = {}
        with self.assertRaises(SchemaError):
            _check(leak, "passport.schema.json")
        known_null = copy.deepcopy(passport)
        known_null["background"]["constant_W"] = None
        with self.assertRaises(SchemaError):
            _check(known_null, "passport.schema.json")
        journal = copy.deepcopy(self.examples["analytic-journal.json"])
        broken = copy.deepcopy(journal)
        del broken["records"][0]["available_at_s"]
        with self.assertRaises(SchemaError):
            _check(broken, "journal.schema.json")
        unit = copy.deepcopy(journal)
        unit["channels"]["Tf"]["unit"] = "C"
        with self.assertRaises(SchemaError):
            _check(unit, "journal.schema.json")
        no_sd = copy.deepcopy(passport)
        no_sd["uncertainty"] = {"kind": "gaussian", "parameters": [{"name": "x", "source": "s"}],
                                "covariance": [[1.0]], "samples": 512, "coverage": 0.95}
        with self.assertRaises(SchemaError):
            _check(no_sd, "passport.schema.json")

    # 3 ------------------------------------------------------------------
    def test_analytic_case_closed_form(self):
        j, p = gen.analytic_case()
        result = self.run_analysis(j, p)
        rows = self.by_id(result)
        self.assertEqual(len(rows), 14)
        self.assertEqual(result["receipt"]["determined"], 14)
        for wid, row in rows.items():
            self.assertEqual(row["status"], "conditional_estimate", wid)
            self.assertAlmostEqual(row["qc_W"], 1.2, delta=TOL, msg=wid)
            truth = self.truth["cases"]["analytic"]["windows"][wid]
            self.assertAlmostEqual(row["E_h_J"], truth["E_h_J"], delta=1e-9)
            self.assertAlmostEqual(row["E_B_J"], truth["E_B_J"], delta=1e-9)
            self.assertAlmostEqual(row["delta_H_object_J"], truth["delta_H_object_J"], delta=1e-9)
        full = rows["24s-000002"]                     # [12, 36] s
        self.assertAlmostEqual(full["E_h_J"], 48.0, delta=1e-9)      # 2 W * 24 s
        self.assertAlmostEqual(full["E_B_J"], 4.8, delta=1e-9)       # 0.2 W * 24 s
        self.assertAlmostEqual(full["delta_H_object_J"], 24.0, delta=1e-9)  # 10 J/K * 2.4 K
        self.assertAlmostEqual(full["measurable_combination_W"], 1.0, delta=TOL)

    # 4 ------------------------------------------------------------------
    def test_step_front_and_current_sign(self):
        j, p = gen.analytic_case()
        rows = self.by_id(self.run_analysis(j, p))
        before = rows["6s-000001"]                    # [6, 12], heater still off
        self.assertAlmostEqual(before["E_h_J"], 0.0, delta=1e-12)
        self.assertLess(before["delta_H_object_J"], 0.0)          # cooling
        self.assertAlmostEqual(before["qc_W"], 1.2, delta=TOL)    # leak + heat capacity
        self.assertAlmostEqual(rows["6s-000002"]["E_h_J"], 12.0, delta=1e-12)  # 2 W * 6 s
        # U steps at exactly 12 s with `previous` reconstruction and I is offset:
        # a window starting after 30 s still sees the full 2 W.
        self.assertAlmostEqual(rows["6s-000005"]["E_h_J"], 12.0, delta=1e-12)
        # Negative measured current with passport current_sign=-1 must not flip q.
        sj, sp = gen.sign_case()
        signed = self.by_id(self.run_analysis(sj, sp))
        self.assertAlmostEqual(signed["24s-000002"]["qc_W"], 1.2, delta=TOL)
        # Keeping +1 on a negative current would make dissipative power negative
        # whenever the heater is on: the analyzer must fail closed, not average it in.
        wrong = copy.deepcopy(sp)
        wrong["branches"][0]["current_sign"] = 1
        wrong_rows = self.by_id(self.run_analysis(sj, wrong))
        self.assertEqual(wrong_rows["24s-000002"]["status"], "not_determined")
        self.assertIsNone(wrong_rows["24s-000002"]["qc_W"])
        self.assertTrue(any(s.startswith("negative_dissipative_heater_power")
                            for s in wrong_rows["24s-000002"]["reasons"]))
        self.assertEqual(wrong_rows["6s-000001"]["status"], "conditional_estimate")

    # 5 ------------------------------------------------------------------
    def test_missing_gap_is_not_interpolated(self):
        j, p = gen.missing_case()
        rows = self.by_id(self.run_analysis(j, p))
        expected = self.truth["cases"]["missing"]["expected"]
        for wid, exp in expected.items():
            self.assertEqual(rows[wid]["status"], exp["status"], wid)
            if exp["status"] == "not_determined":
                self.assertIsNone(rows[wid]["qc_W"], wid)
                self.assertTrue(any(r.startswith("measurement_gap:Tf") for r in rows[wid]["reasons"]), wid)
            else:
                self.assertAlmostEqual(rows[wid]["qc_W"], 1.2, delta=TOL, msg=wid)

    # 6 ------------------------------------------------------------------
    def test_unknown_background_null_center(self):
        j, p = gen.unknown_case()
        self.assertIsNone(p["background"]["constant_W"])
        rows = self.by_id(self.run_analysis(j, p))
        for wid, row in rows.items():
            self.assertEqual(row["status"], "not_determined", wid)
            self.assertIsNone(row["qc_W"], wid)       # never reported as 0 W
            self.assertIsNone(row["E_B_J"], wid)
            self.assertIn("unknown_object_background", row["reasons"], wid)
            self.assertAlmostEqual(row["measurable_combination_W"], 1.0, delta=TOL, msg=wid)

    # 7 ------------------------------------------------------------------
    def test_unknown_field_correction_null_center(self):
        j, p = gen.analytic_case()
        p = copy.deepcopy(p)
        p["field_correction"] = {"status": "unknown", "constant_W": None, "source": "no ANSYS model"}
        rows = self.by_id(self.run_analysis(j, p))
        for wid, row in rows.items():
            self.assertEqual(row["status"], "not_determined", wid)
            self.assertIsNone(row["qc_W"], wid)
            self.assertIsNone(row["delta_H_object_J"], wid)
            self.assertIn("unknown_transient_field_correction", row["reasons"], wid)

    # 8 ------------------------------------------------------------------
    def test_unknown_mass_and_enthalpy_model(self):
        j, p = gen.analytic_case()
        no_mass = copy.deepcopy(p)
        no_mass["parts"][0]["mass_kg"] = None
        rows = self.by_id(self.run_analysis(j, no_mass))
        self.assertTrue(all(r["status"] == "not_determined" and r["qc_W"] is None for r in rows.values()))
        self.assertTrue(all(any(s.startswith("unknown_object_mass") for s in r["reasons"]) for r in rows.values()))
        no_model = copy.deepcopy(p)
        no_model["parts"][0]["model"] = None
        rows = self.by_id(self.run_analysis(j, no_model))
        self.assertTrue(all(r["status"] == "not_determined" and r["qc_W"] is None for r in rows.values()))
        self.assertTrue(all(any(s.startswith("unknown_object_enthalpy_model") for s in r["reasons"])
                            for r in rows.values()))

    # 9 ------------------------------------------------------------------
    def test_online_late_delivery(self):
        j, p = gen.online_case()
        offline = self.by_id(self.run_analysis(j, p))
        online = self.by_id(self.run_analysis(j, p, mode="online", latency_s=0.0))
        for wid in ("6s-000005", "12s-000004", "24s-000002"):
            self.assertEqual(offline[wid]["status"], "conditional_estimate", wid)
            self.assertEqual(online[wid]["status"], "not_determined", wid)
            self.assertTrue(any(s.startswith("no_time_support_or_not_delivered:Tf")
                                for s in online[wid]["reasons"]), wid)
        for wid in ("6s-000004", "12s-000003", "24s-000001"):
            self.assertEqual(online[wid]["status"], "conditional_estimate", wid)

    # 10 -----------------------------------------------------------------
    def test_determinism_and_fail_closed(self):
        j, p = gen.analytic_case()
        first = self.run_analysis(j, p)
        second = self.run_analysis(j, p)
        self.assertEqual(json.dumps(first["windows"], sort_keys=True),
                         json.dumps(second["windows"], sort_keys=True))
        self.assertGreaterEqual(first["receipt"]["rows"], 1)
        leak = copy.deepcopy(p)
        leak["background"]["qc_true_W"] = 1.2
        with self.assertRaises(core.InputError):
            core.analyze(copy.deepcopy(j), leak)
        bad_cov = copy.deepcopy(p)
        bad_cov["uncertainty"] = {
            "kind": "gaussian",
            "parameters": [{"name": "a", "targets": ["background:constant"], "sd": 1.0, "source": "s"},
                           {"name": "b", "targets": ["cp:object"], "sd": 1.0, "source": "s"}],
            "covariance": [[1.0, 2.0], [2.0, 1.0]], "samples": 512, "coverage": 0.95,
        }
        with self.assertRaises(core.InputError):
            core.analyze(copy.deepcopy(j), bad_cov)

    # 11 -----------------------------------------------------------------
    def test_gum_vs_mc_and_shared_offset(self):
        j, p = gen.gaussian_case()
        rows = self.by_id(self.run_analysis(j, p))
        for wid, row in rows.items():
            self.assertEqual(row["status"], "conditional_estimate", wid)
            L = row["L_s"]
            expected = math.sqrt(0.03 ** 2 + (row["delta_H_object_J"] / L * 0.01) ** 2)
            self.assertAlmostEqual(row["u_GUM_W"], expected, delta=1e-6, msg=wid)
            self.assertAlmostEqual(row["qc_W"], 1.2, delta=TOL, msg=wid)
            self.assertLess(abs(row["u_MC_W"] - row["u_GUM_W"]) / row["u_GUM_W"], 0.10, wid)
            self.assertLessEqual(row["lower_W"], row["qc_W"])
            self.assertGreaterEqual(row["upper_W"], row["qc_W"])
        # Empirical coverage of this fixture (14/14 windows), reported as a count,
        # not as a guarantee: the truth here is the fixture's own closed form.
        covered = sum(1 for r in rows.values() if r["lower_W"] <= 1.2 <= r["upper_W"])
        self.assertEqual(covered, len(rows))
        # One common offset on Tf cancels in delta_H when cp is constant.
        sj, sp = gen.shared_offset_case()
        w = self.by_id(self.run_analysis(sj, sp))["24s-000002"]
        self.assertLess(w["u_GUM_W"], 1e-6)
        self.assertLess(w["upper_W"] - w["lower_W"], 1e-3)

    def test_radiative_coefficient_has_SI_scaled_sensitivity(self):
        journal, passport = gen.radiation_case()
        coefficient=passport['background']['radiation'][0]['coefficient_W_K4']
        passport['uncertainty']={'kind':'scenario','parameters':[{'name':'emitting_area','target':'radiation:0',
            'half_width':coefficient/2,'source':'independent half-area test scenario'}]}
        row=core.analyze(journal,passport)['windows'][0]
        self.assertEqual(row['status'],'conditional_estimate')
        # B is linear in its radiative coefficient for a fixed recorded history.
        center_B=row['E_B_J']/row['L_s']
        self.assertAlmostEqual(row['upper_W']-row['lower_W'],center_B,places=10)
        self.assertAlmostEqual(row['budget'][0]['contribution_mW'],500*center_B,places=6)

    def test_same_cli_direct_phase_b_adapter(self):
        _,passport=gen.analytic_case()
        passport['branches']=[{'id':n,'voltage_channel':'U_'+n,'current_channel':'I_'+n,'current_sign':1,'physical_boundary':'heater_sense'} for n in ['A','B']]
        mapping={'assembly_id':passport['assembly_id'],'origin':{'kind':'test_only','description':'existing phaseB table format regression'},
                 'aperture':{'kind':'point','point':'read_finished','source':'synthetic table-only point approximation','test_only':True}}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'passport.json').write_text(json.dumps(passport));(root/'map.json').write_text(json.dumps(mapping))
            command=[sys.executable,'-B','-m','tools.contact_flow.analyze',str(ROOT/'tools/phase_b/example-meta.json'),str(root/'passport.json'),
                     '--format','phase-b','--mapping',str(root/'map.json'),'--ticks',str(ROOT/'tools/phase_b/example-ticks.csv'),'--output',str(root/'out')]
            run=subprocess.run(command,cwd=ROOT,capture_output=True,text=True);self.assertEqual(run.returncode,0,run.stderr)
            rows=json.loads((root/'out/windows.json').read_text());self.assertTrue(rows)
            self.assertTrue(all(r['status']=='not_determined' and r['qc_W'] is None for r in rows))

    # 12 -----------------------------------------------------------------
    def test_cli_writes_documented_outputs(self):
        import contextlib, io
        with tempfile.TemporaryDirectory() as tmp:
            fixtures = Path(tmp) / "fixtures"
            with contextlib.redirect_stdout(io.StringIO()):
                gen.main(["--output", str(fixtures)])
            out = Path(tmp) / "run"
            cp = subprocess.run(
                [sys.executable, "-B", "-m", "tools.contact_flow.analyze",
                 str(fixtures / "examples/analytic-journal.json"),
                 str(fixtures / "examples/analytic-passport.json"),
                 "--output", str(out)],
                cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(cp.returncode, 0, cp.stderr)
            for name in ("windows.json", "windows.csv", "receipt.json", "budget.csv"):
                self.assertTrue((out / name).exists(), name)
            rows = json.loads((out / "windows.json").read_text())
            self.assertEqual(len(rows), 14)
            self.assertTrue(all(abs(r["qc_W"] - 1.2) < TOL for r in rows))


if __name__ == "__main__":
    unittest.main(verbosity=2)
