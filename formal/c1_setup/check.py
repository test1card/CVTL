"""Offline cross-check of C1 wiring, source mapping and v1 documents. No device I/O."""

import argparse
import csv
import hashlib
import json
import math
from bisect import bisect_left
from pathlib import Path

from cvtl_v2.contracts import validate_journal, validate_pair, validate_passport

from formal.holdout.assess_family import invalid_constant, unique_object

PROFILE = Path(__file__).resolve().parents[2] / "docs/bench/c1-setup.json"
POWER = {"smua_U": "V", "smua_I": "A", "smub_U": "V", "smub_I": "A"}
SMU_PORTS = {"smua_U": "A.U", "smua_I": "A.I", "smub_U": "B.U", "smub_I": "B.I"}
ZONES = {"cu_hot_zone": "Tf_hot", "cu_mid_zone": "Tf_mid", "cu_tail_zone": "Tf_tail"}


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(
        raw, object_pairs_hook=unique_object, parse_constant=invalid_constant
    ), hashlib.sha256(raw).hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(label)


def blank(value):
    """Render the expected structure without copying design values as observations."""
    if isinstance(value, dict):
        return {key: blank(child) for key, child in value.items()}
    if isinstance(value, list):
        return [None] * len(value)
    return None


def template():
    plan, digest = read(PROFILE)
    return {
        "profile_sha256": digest,
        "run_id": None,
        "assembly_id": None,
        "evidence_id": None,
        "observed": blank(plan["target"]),
        "instrument_ids": dict.fromkeys([*plan["target"]["monitors"], "smu"]),
        "sensors": {
            role: dict.fromkeys(
                [
                    "monitor",
                    "input",
                    "site",
                    "sensor_id",
                    "curve_id",
                    "pin_map_id",
                    "lead_spec_id",
                ]
            )
            for role in plan["temperature_roles"]
        },
        "sources": {
            role: {"channel": None, "source_channel": None}
            for role in [*plan["temperature_roles"], *POWER]
        },
        "leads": {
            f"{branch}_{kind}_{pole}": {
                "type": None,
                "material": None,
                "nominal_area_mm2": None,
                "lengths_m": dict.fromkeys(plan["route_candidate"]["segment_order"]),
                "length_uncertainty_m": None,
                "thermal_to": None,
                "post_anchor_length_m": None,
                "R_lead_ambient_ohm": None,
                "measurement_K": None,
                "evidence_id": None,
            }
            for branch in ("A", "B")
            for kind in ("Force", "Sense")
            for pole in ("HI", "LO")
        },
        "jumper_A_spec_id": None,
        "jumper_A_length_m": None,
        "jumper_A_area_mm2": None,
        "anchor_spec_id": None,
        "radiation_config_id": None,
        "shield": {
            "aperture": None,
            "radial_gap_min_mm": None,
            "radial_gap_max_mm": None,
            "axial_overlap_mm": None,
            "survey_K": None,
            "collar_axial_gap_mm": None,
            "surface_spec_id": None,
            "joint_spec_id": None,
            "lead_anchor_site": None,
        },
        "weighing_id": None,
    }


def label(value):
    return (
        isinstance(value, str)
        and value.strip() == value
        and value.lower() not in {"", "unknown", "null", "tbd", "none", "unconfirmed"}
        and not value.lower().startswith("unconfirmed_")
    )


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def check_leads(plan, leads):
    route = plan["route_candidate"]
    totals = {}
    for wire, row in leads.items():
        require(all(label(row[k]) for k in ("type", "material", "evidence_id")), wire)
        for k in (
            "nominal_area_mm2",
            "length_uncertainty_m",
            "R_lead_ambient_ohm",
            "measurement_K",
        ):
            require(positive(row[k]), f"{wire}.{k}")
        if "_Force_" in wire:
            for k, expected in plan["owner_report"]["force_order"].items():
                require(row[k] == expected, f"{wire}.{k}")
        spans = row["lengths_m"]
        require(
            set(spans) == set(route["segment_order"])
            and all(map(positive, spans.values())),
            wire,
        )
        tail = row["post_anchor_length_m"]
        if row["thermal_to"] == "stage2":
            require(positive(tail), f"{wire}.stage2 tail")
        else:
            require(
                row["thermal_to"] == "fixture"
                and type(tail) in (int, float)
                and tail == 0,
                wire,
            )
        totals[wire] = math.fsum(spans.values()) + tail
        require(math.isfinite(totals[wire]), wire)
    return totals


def check_shield(shield):
    """Check surveyed geometry independently of the temperature series."""
    for k in ("radial_gap_min_mm", "radial_gap_max_mm", "axial_overlap_mm", "survey_K"):
        require(positive(shield[k]), f"shield.{k}")
    require(
        shield["radial_gap_min_mm"] <= shield["radial_gap_max_mm"], "shield gap order"
    )
    for k in ("surface_spec_id", "joint_spec_id", "lead_anchor_site"):
        require(label(shield[k]), f"shield.{k}")
    gap = shield["collar_axial_gap_mm"]
    require(
        (shield["aperture"] == "open" and gap is None)
        or (shield["aperture"] == "collar" and positive(gap)),
        "shield aperture",
    )
    return {"aperture": shield["aperture"], "external_radiation_W": None}


def shield_rows(journal, channels):
    """Align the top and tank to flange timestamps for offline diagnostics only."""
    top, flange, tank = (
        channels[k] for k in ("T_screen", "T_screen_flange", "T_tank_plate")
    )
    series = {key: [] for key in (top, flange, tank)}
    for row in journal["records"]:
        key = row["channel"]
        if key in series:
            value = (
                row["value"]
                if row["quality"] == "good" and positive(row["value"])
                else None
            )
            series[key].append((row["t_s"], value))

    def aligned(key, t):
        points = series[key]
        i = bisect_left(points, (t,))
        if i < len(points) and points[i][0] == t:
            return points[i][1]
        spec = journal["channels"][key]
        if not 0 < i < len(points) or spec["reconstruction"] != "linear":
            return None
        a, x = points[i - 1]
        b, y = points[i]
        if x is None or y is None or b - a > spec["max_gap_s"]:
            return None
        return x + (y - x) * ((t - a) / (b - a))

    for t, f in series[flange]:
        u, b = aligned(top, t), aligned(tank, t)
        yield {
            "t_s": t,
            "top_K": u,
            "flange_K": f,
            "tank_K": b,
            "top_minus_flange_K": None if u is None or f is None else u - f,
            "flange_minus_tank_K": None if f is None or b is None else f - b,
        }


def shield_summary(journal, channels, stream=None):
    writer = None
    n = paired = 0
    last = None
    for row in shield_rows(journal, channels):
        n += 1
        if None not in row.values():
            paired += 1
            last = row
        if stream is not None:
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    return {
        "thermometry": "RAW_DIAGNOSTIC" if paired else "NO_COMMON_SUPPORT",
        "flange_records": n,
        "complete_triples": paired,
        "last_complete": last,
    }


def check(setup, mapping, journal, passport, *, setup_sha256):
    plan, digest = read(PROFILE)
    draft = template()
    require(set(setup) == set(draft) and setup["profile_sha256"] == digest, "profile")
    for k in (
        "run_id",
        "assembly_id",
        "evidence_id",
        "jumper_A_spec_id",
        "anchor_spec_id",
        "radiation_config_id",
        "weighing_id",
    ):
        require(label(setup[k]), k)
    for k in ("instrument_ids", "sources", "sensors", "leads"):
        require(isinstance(setup[k], dict) and set(setup[k]) == set(draft[k]), k)
        if k != "instrument_ids":
            for name, row in setup[k].items():
                require(isinstance(row, dict) and set(row) == set(draft[k][name]), name)
    # Strict JSON comparison distinguishes False from a numeric zero.
    require(
        json.dumps(setup["observed"], sort_keys=True)
        == json.dumps(plan["target"], sort_keys=True),
        "observed",
    )
    for key in ("jumper_A_length_m", "jumper_A_area_mm2"):
        require(positive(setup[key]), key)
    require(
        isinstance(setup["shield"], dict)
        and set(setup["shield"]) == set(draft["shield"]),
        "shield",
    )
    shield = check_shield(setup["shield"])
    totals = check_leads(plan, setup["leads"])
    ids = setup["instrument_ids"]
    require(
        all(map(label, ids.values())) and len(set(ids.values())) == len(ids),
        "instrument_ids",
    )
    ports, sensors = set(), set()
    for role, expected in plan["temperature_roles"].items():
        sensor = setup["sensors"][role]
        port = sensor["input"]
        require(type(port) is int and 1 <= port <= 8, role)
        require(all(sensor[k] == v for k, v in expected.items() if v is not None), role)
        require(
            all(
                label(sensor[k])
                for k in ("sensor_id", "curve_id", "pin_map_id", "lead_spec_id")
            ),
            role,
        )
        ports.add((sensor["monitor"], port))
        sensors.add(sensor["sensor_id"])
    require(
        len(ports) == len(sensors) == len(setup["sensors"]), "duplicate sensor/input"
    )

    validate_journal(journal)
    validate_passport(passport)
    validate_pair(journal, passport)
    require(
        journal["origin"]["kind"] == mapping["origin"]["kind"] == "external", "origin"
    )
    require(passport["status"] == "owner_accepted", "passport.status")
    for k in ("run_id", "assembly_id"):
        require(setup[k] == mapping[k] == journal[k], k)
    # Only the adapter may append clock diagnostics. Preserve them in the receipt.
    snapshot = journal["snapshot"].copy()
    anomalies = snapshot.pop("clock_anomalies", None)
    require(mapping["snapshot"] == snapshot, "snapshot")
    ports_by_id = snapshot["c1_ports"]
    require(set(ports_by_id) == set(ids.values()), "c1_ports")
    expected_ports = {instrument: set() for instrument in ids.values()}
    require(mapping["origin"] == journal["origin"], "origin")
    require(journal["snapshot"]["c1_setup_sha256"] == setup_sha256, "setup_sha256")
    require(journal["snapshot"]["scheme"] == plan["target"]["scheme"], "scheme")
    require(set(mapping["channels"]) == set(journal["channels"]), "channels")
    channels, physical = {}, set()
    recorded = {r["channel"] for r in journal["records"] if r["quality"] == "good"}
    for role, src in setup["sources"].items():
        ch = src["channel"]
        require(label(ch) and label(src["source_channel"]) and ch in recorded, role)
        mapped = mapping["channels"][ch]
        monitor = "smu" if role in POWER else setup["sensors"][role]["monitor"]
        port = (
            SMU_PORTS[role] if role in POWER else f"CH{setup['sensors'][role]['input']}"
        )
        expected_ports[ids[monitor]].add(port)
        require(
            ports_by_id[ids[monitor]].get(port) == src["source_channel"],
            f"physical port {role}",
        )
        pair = (ids[monitor], src["source_channel"])
        require(pair == (mapped["instrument_id"], mapped["source_channel"]), role)
        require(
            mapped["unit"] == journal["channels"][ch]["unit"] == POWER.get(role, "K"),
            role,
        )
        require(
            mapped.get("source_unit", mapped["unit"]) == mapped["unit"]
            and positive(mapped.get("scale", 1))
            and mapped.get("scale", 1) == 1,
            role,
        )
        for key in ("location", "reconstruction", "aperture_model", "max_gap_s"):
            require(mapped[key] == journal["channels"][ch][key], role)
        require(
            pair not in physical and ch not in channels.values(), "duplicate source"
        )
        channels[role] = ch
        physical.add(pair)
    for instrument, required in expected_ports.items():
        require(set(ports_by_id[instrument]) == required, "port mask")
    for ch, spec in mapping["channels"].items():
        if ch not in channels.values():
            require(label(spec["instrument_id"]) and label(spec["source_channel"]), ch)
            require(
                (spec["instrument_id"], spec["source_channel"]) not in physical,
                "source alias",
            )
            require(
                spec["instrument_id"] not in ids.values() or spec["unit"] != "K",
                "extra temperature",
            )
    require(
        passport["temperatures"]
        == {
            "Tf": channels["Tf_mid"],
            "T2": channels["T2_primary"],
            "T1": channels["T1"],
            "screens": [channels["T_screen"]],
        },
        "temperatures",
    )
    for term in passport["background"].get("radiation", []):
        require(term["screen"] == channels["T_screen"], "radiation source")
    for term in passport["background"].get("conduction", []):
        require(
            term["warm_channel"] in (channels["T1"], channels["T_screen"]),
            "conduction source",
        )
    parts = {p["id"]: p["temperature_channel"] for p in passport["parts"]}
    require(
        len(parts) == len(passport["parts"])
        and channels[plan["holdout"]] not in parts.values(),
        "parts",
    )
    require(all(parts.get(k) == channels[r] for k, r in ZONES.items()), "fixture zones")
    require(
        set(parts.values()) <= {channels[r] for r in (*ZONES.values(), "T_heater")},
        "part source",
    )
    branches = {b["id"]: b for b in passport["branches"]}
    require(len(branches) == len(passport["branches"]) == 2, "branches")
    for b in ("a", "b"):
        row = branches[f"branch_{b}"]
        require(
            row["voltage_channel"] == channels[f"smu{b}_U"]
            and row["current_channel"] == channels[f"smu{b}_I"]
            and row["current_sign"] == 1
            and row["physical_boundary"] == "heater_sense",
            row["id"],
        )
    shield.update(shield_summary(journal, channels))
    return {
        "status": "CONFIG_MATCH_ONLY",
        "shield": shield,
        "clock_anomalies": anomalies,
        "profile_sha256": digest,
        "lengths_m": totals,
        "channel_role_map": {v: k for k, v in channels.items()},
        "holdout": channels[plan["holdout"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", action="store_true")
    parser.add_argument(
        "--shield-csv", type=Path, help="write raw shield differences to a new CSV"
    )
    parser.add_argument(
        "files",
        nargs="*",
        metavar="JSON",
        help="setup mapping journal passport (in order)",
    )
    args = parser.parse_args()
    if args.template and not args.files and not args.shield_csv:
        print(json.dumps(template(), indent=2))
        return 0
    if args.template or len(args.files) != 4:
        parser.error("use --template or pass setup mapping journal passport")
    try:
        docs, digests = zip(*(read(path) for path in args.files))
        report = check(*docs, setup_sha256=digests[0])
        report["sha256"] = dict(
            zip(("setup", "mapping", "journal", "passport"), digests)
        )
        if args.shield_csv:
            channels = {role: ch for ch, role in report["channel_role_map"].items()}
            with args.shield_csv.open("x", encoding="utf-8", newline="") as stream:
                shield_summary(docs[2], channels, stream)
        print(json.dumps(report, indent=2))
        return 0
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OSError,
        OverflowError,
    ) as error:
        print(json.dumps({"status": "INCOMPLETE_OR_MISMATCH", "reason": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
