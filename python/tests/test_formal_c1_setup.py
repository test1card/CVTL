"""Synthetic source-to-journal rehearsal of the C1 mounting cross-check."""

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

from cvtl_v2._c1_cryodaq_v1 import adapt_cryodaq_v1_to_journal

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from formal.c1_setup import check as c1


@pytest.fixture
def bundle(tmp_path):
    plan, _ = c1.read(c1.PROFILE)
    setup = c1.template()
    setup.update(
        run_id="rehearsal",
        assembly_id="synthetic",
        evidence_id="fixture-demo",
        weighing_id="scale-demo",
        jumper_A_spec_id="jumper-demo",
        jumper_A_length_m=0.04,
        jumper_A_area_mm2=0.12,
        anchor_spec_id="anchor-demo",
        radiation_config_id="screen-demo",
        shield={
            "aperture": "open",
            "radial_gap_min_mm": 1.8,
            "radial_gap_max_mm": 2.2,
            "axial_overlap_mm": 8.4,
            "survey_K": 296,
            "collar_axial_gap_mm": None,
            "surface_spec_id": "surface-demo",
            "joint_spec_id": "joint-demo",
            "lead_anchor_site": "screen-flange-demo",
        },
        observed=plan["target"],
    )
    ids = setup["instrument_ids"]
    for key in ids:
        ids[key] = "demo-" + key
    counters = dict.fromkeys(ids, 0)
    for role, expected in plan["temperature_roles"].items():
        monitor = expected["monitor"]
        counters[monitor] += 1
        setup["sensors"][role] = dict(
            expected,
            input=expected["input"] or counters[monitor],
            sensor_id=role,
            pin_map_id=role,
            curve_id="demo-4",
            lead_spec_id="demo-sensor-wire",
        )
    for name, lead in setup["leads"].items():
        lead.update(plan["owner_report"]["force_order"])
        if "_Sense_" in name:
            lead.update(type="demo-sense", material="demo-alloy", nominal_area_mm2=0.02)
        lead.update(
            thermal_to="fixture",
            post_anchor_length_m=0,
            R_lead_ambient_ohm=0.2,
            length_uncertainty_m=0.002,
            measurement_K=295,
            evidence_id=name,
        )
        lead["lengths_m"] = dict(zip(lead["lengths_m"], [0.26, 0.1, 0.25, 0.1, 0.30]))

    mapping = {
        "assembly_id": setup["assembly_id"],
        "run_id": setup["run_id"],
        "snapshot": {
            "assembly": "synthetic",
            "scheme": "new_50_25_ln2",
            "clock": "UTC",
            "software": "demo",
            "calibration": {"aperture": "point"},
        },
        "origin": {
            "kind": "external",
            "description": "synthetic adapter rehearsal only",
        },
        "channels": {},
    }
    csv = ["timestamp,instrument_id,channel,value,unit,status"]
    for role, src in setup["sources"].items():
        ch = "raw_" + role
        monitor = setup["sensors"].get(role, {}).get("monitor", "smu")
        src.update(channel=ch, source_channel="src_" + role)
        unit = c1.POWER.get(role, "K")
        mapping["channels"][ch] = {
            "instrument_id": ids[monitor],
            "source_channel": src["source_channel"],
            "unit": unit,
            "location": role,
            "max_gap_s": 2,
            "reconstruction": "linear",
            "aperture_model": "point",
            "aperture_s": 0,
        }
        csv.append(f"2026-01-01T00:00:00Z,{ids[monitor]},src_{role},1,{unit},ok")
    mapping["snapshot"]["c1_ports"] = {
        "demo-LS1": {"CH1": "src_T2_primary", "CH5": "src_T2_opp"},
        "demo-LS2": {"CH1": "src_Tf_hot", "CH2": "src_Tf_mid", "CH3": "src_Tf_tail"},
        "demo-LS3": {
            "CH1": "src_Tf_check",
            "CH2": "src_T1",
            "CH3": "src_T2_60",
            "CH4": "src_T_heater",
            "CH5": "src_T_screen",
            "CH6": "src_T_screen_flange",
            "CH7": "src_T_tank_plate",
        },
        "demo-smu": {
            "A.U": "src_smua_U",
            "A.I": "src_smua_I",
            "B.U": "src_smub_U",
            "B.I": "src_smub_I",
        },
    }
    source = tmp_path / "demo.csv"
    source.write_text("\n".join(csv))
    digest = hashlib.sha256(json.dumps(setup).encode()).hexdigest()
    mapping["snapshot"]["c1_setup_sha256"] = digest
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps(mapping))
    journal = adapt_cryodaq_v1_to_journal(source, path)
    passport, _ = c1.read(c1.PROFILE.with_name("c1-fixture-passport.template.json"))
    passport.update(
        status="owner_accepted",
        assembly_id="synthetic",
        temperatures={
            "T1": "raw_T1",
            "T2": "raw_T2_primary",
            "Tf": "raw_Tf_mid",
            "screens": ["raw_T_screen"],
        },
        branches=[
            {
                "id": "branch_" + b,
                "voltage_channel": f"raw_smu{b}_U",
                "current_channel": f"raw_smu{b}_I",
                "current_sign": 1,
                "physical_boundary": "heater_sense",
            }
            for b in "ab"
        ],
    )
    for part in passport["parts"]:
        part["temperature_channel"] = "raw_" + part["temperature_channel"]
    return setup, mapping, journal, passport


def run(bundle):
    return c1.check(*bundle, setup_sha256=bundle[1]["snapshot"]["c1_setup_sha256"])


def test_configured_input(bundle, tmp_path, monkeypatch, capsys):
    report = run(bundle)
    assert report["status"] == "CONFIG_MATCH_ONLY"
    assert report["lengths_m"]["A_Force_HI"] == pytest.approx(1.01)
    assert report["holdout"] == "raw_Tf_check"
    files = [tmp_path / f"{i}.json" for i in range(4)]
    for path, obj in zip(files, bundle):
        path.write_text(json.dumps(obj))
    monkeypatch.setattr(sys, "argv", ["check", *map(str, files)])
    assert c1.main() == 0
    assert "sha256" in json.loads(capsys.readouterr().out)
    files[0].write_text(files[0].read_text() + " ")
    assert c1.main() == 1
    assert "setup_sha256" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("i", "path", "value"),
    [
        (0, "observed.branches.A.nominal_ohm", 44),
        (0, "shield.aperture", "collar"),
        (0, "shield.aperture", None),
        (0, "shield.collar_axial_gap_mm", 2),
        (0, "shield.radial_gap_min_mm", None),
        (0, "shield.radial_gap_max_mm", 1.5),
        (0, "shield.lead_anchor_site", "unknown"),
        (0, "jumper_A_length_m", 0),
        (0, "anchor_spec_id", None),
        (0, "observed.branches.A.sense", "H1_only"),
        (0, "sensors.T_screen_flange.input", 5),
        (0, "sensors.T_tank_plate.site", "screen_flange"),
        (0, "sensors.T2_primary.input", 5),
        (0, "sensors.T2_primary.input", True),
        (0, "sensors.Tf_mid.input", 1),
        (0, "sensors.Tf_check.sensor_id", "T2_opp"),
        (0, "leads.A_Force_HI.nominal_area_mm2", 0.35),
        (0, "leads.B_Force_LO.lengths_m.screen_to_stage1", None),
        (0, "leads.B_Sense_LO.lengths_m.in_screen_clamp", True),
        (0, "leads.B_Sense_LO.thermal_to", "stage2"),
        (0, "profile_sha256", "0" * 64),
        (1, "channels.raw_T2_primary.source_channel", "src_T2_opp"),
        (1, "channels.raw_smua_I.scale", 2),
        (2, "assembly_id", "other"),
        (2, "origin.kind", "test_only"),
        (2, "records.0.quality", "bad"),
        (3, "branches.0.current_channel", "raw_smub_I"),
        (3, "parts.0.temperature_channel", "raw_Tf_check"),
        (3, "temperatures.T2", "raw_T2_opp"),
    ],
)
def test_mismatch(bundle, i, path, value):
    doc = copy.deepcopy(bundle[i])
    obj = doc
    keys = path.split(".")
    for key in keys[:-1]:
        obj = obj[int(key)] if isinstance(obj, list) else obj[key]
    obj[keys[-1]] = value
    with pytest.raises(ValueError):
        run((*bundle[:i], doc, *bundle[i + 1 :]))


def test_project_is_not_as_built(tmp_path):
    plan, _ = c1.read(c1.PROFILE)
    assert not any(plan["as_built"].values())
    assert plan["owner_report"]["force_order"]["nominal_area_mm2"] == 0.12
    assert sum(plan["route_candidate"]["lengths_m"]) == pytest.approx(1.0)
    assert c1.template()["leads"]["A_Force_HI"]["lengths_m"]["stage1_to_load"] is None
    path = tmp_path / "duplicate.json"
    path.write_text('{"run_id":"A","run_id":"B"}')
    with pytest.raises(ValueError):
        c1.read(path)


def test_no_stationary_or_bath_substitution(bundle):
    for aperture, gap in (("open", None), ("collar", 2.3)):
        bundle[0]["shield"].update(aperture=aperture, collar_axial_gap_mm=gap)
        shield = run(bundle)["shield"]
        assert shield["aperture"] == aperture
        assert shield["thermometry"] == "RAW_DIAGNOSTIC"
        assert shield["complete_triples"] == 1
        assert shield["last_complete"]["top_minus_flange_K"] == 0
        assert shield["last_complete"]["flange_minus_tank_K"] == 0
        assert shield["external_radiation_W"] is None


@pytest.mark.parametrize("kind", ["radiation", "conduction"])
def test_holdout_cannot_enter_background(bundle, kind):
    term = (
        {"screen": "raw_Tf_check", "coefficient_W_K4": 1e-12}
        if kind == "radiation"
        else {"warm_channel": "raw_Tf_check", "conductance_W_K": 0.1}
    )
    bundle[3]["background"].update(status="known", constant_W=0, **{kind: [term]})
    with pytest.raises(ValueError, match=kind + " source"):
        run(bundle)


def test_swapped_distinct_ports(bundle):
    sensors = bundle[0]["sensors"]
    sensors["Tf_hot"]["input"], sensors["Tf_mid"]["input"] = 2, 1
    with pytest.raises(ValueError, match="physical port"):
        run(bundle)


def test_consistently_crossed_smu_currents(bundle):
    sources = bundle[0]["sources"]
    sources["smua_I"], sources["smub_I"] = sources["smub_I"], sources["smua_I"]
    a, b = bundle[3]["branches"]
    a["current_channel"], b["current_channel"] = "raw_smub_I", "raw_smua_I"
    with pytest.raises(ValueError, match="physical port"):
        run(bundle)


def test_adapter_clock_diagnostics_preserved(bundle, tmp_path):
    source = tmp_path / "demo.csv"
    source.write_text(source.read_text() + "\n" + source.read_text().splitlines()[-1])
    journal = adapt_cryodaq_v1_to_journal(source, tmp_path / "mapping.json")
    docs = (*bundle[:2], journal, bundle[3])
    assert run(docs)["clock_anomalies"]["dropped_nonmonotonic_records"] == 1
    journal["snapshot"]["software"] = "changed"
    with pytest.raises(ValueError, match="snapshot"):
        run(docs)


def test_shield_temperatures_and_csv(bundle, tmp_path, monkeypatch, capsys):
    values = {
        "raw_T_screen": 103.86,
        "raw_T_screen_flange": 79.58,
        "raw_T_tank_plate": 77.66,
    }
    for r in bundle[2]["records"]:
        if r["channel"] in values:
            r["value"] = values[r["channel"]]
    report = run(bundle)
    assert len(bundle[0]["sensors"]) == 12
    assert report["shield"]["last_complete"]["top_minus_flange_K"] == pytest.approx(
        24.28
    )
    assert report["shield"]["last_complete"]["flange_minus_tank_K"] == pytest.approx(
        1.92
    )
    out = tmp_path / "shield.csv"
    paths = [tmp_path / f"doc{i}.json" for i in range(4)]
    for path, obj in zip(paths, bundle):
        path.write_text(json.dumps(obj))
    monkeypatch.setattr(
        sys, "argv", ["check", "--shield-csv", str(out), *map(str, paths)]
    )
    assert c1.main() == 0
    assert json.loads(capsys.readouterr().out)["shield"] == report["shield"]
    assert out.read_text().splitlines()[1].split(",")[1:4] == [
        "103.86",
        "79.58",
        "77.66",
    ]
    assert c1.main() == 1  # never overwrite an existing export


def test_shield_non_simultaneous_conversions_and_holes(bundle):
    journal = bundle[2]
    roles = ("T_screen", "T_screen_flange", "T_tank_plate")
    ch = {r: "raw_" + r for r in roles}

    def record(role, t, value):
        return {
            "channel": ch[role],
            "t_s": t,
            "value": value,
            "quality": "good" if value else "bad",
        }

    journal["records"] = [
        record(roles[0], t, v) for t, v in ((0, 86), (2, 84), (3, None), (4, 82))
    ]
    journal["records"] += [record(roles[2], t, 78) for t in (0, 2, 6)]
    journal["records"] += [record(roles[1], t, 77.9) for t in (1, 2.5, 4, 7)]
    a, b, c, d = c1.shield_rows(journal, ch)
    assert a["top_minus_flange_K"] == pytest.approx(7.1)
    assert a["flange_minus_tank_K"] == pytest.approx(-0.1)
    assert b["top_K"] is None and c["tank_K"] is None
    assert d["top_K"] is None and d["tank_K"] is None
    journal["channels"][ch[roles[0]]]["reconstruction"] = "previous"
    assert c1.shield_summary(journal, ch)["thermometry"] == "NO_COMMON_SUPPORT"


def test_v2_missing_plate_cannot_pass_v3(bundle):
    del bundle[0]["sensors"]["T_tank_plate"]
    with pytest.raises(ValueError, match="sensors"):
        run(bundle)
