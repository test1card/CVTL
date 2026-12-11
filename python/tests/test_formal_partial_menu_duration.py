import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.partial_menu_duration import audit


def write(path, document):
    raw = json.dumps(document).encode()
    path.write_bytes(raw)
    return {"path": path.name, "sha256": hashlib.sha256(raw).hexdigest()}


def fixture(directory, rows, *, recorded=False):
    menu_path = directory / "menu.json"
    evidence_path = directory / "evidence.json"
    programme_design = {"window_duration_s": 12, "campaign_plan_sha256": "b" * 64}
    menu = {
        "schema_version": 1,
        "origin": "test_only",
        "time_basis": "recorded_campaigns" if recorded else "prospective_programmes",
        "full_time_scope": {
            "start_event": "preparation_start",
            "end_event": "restoration_complete",
            "includes": [
                "preparation",
                "cooldown",
                "stabilization",
                "calibration",
                "measurement",
                "recovery",
            ],
        },
        "criteria": [
            {
                "id": "performance",
                "requirement": "specified common flux error, span and risk",
            },
            {
                "id": "admission",
                "requirement": "facility approval for the particular configuration",
            },
        ],
        "programmes": [
            {
                "id": identifier,
                "repeats": 1,
                "design": programme_design | {"campaign_id": identifier},
            }
            for identifier, *_ in rows
        ],
    }
    menu_sha = write(menu_path, menu)["sha256"]
    bindings = {key: menu[key] for key in ("origin", "time_basis")} | {
        "menu_sha256": menu_sha
    }
    programmes = []
    for identifier, decision, band in rows:
        if decision is None:
            assert band is None
            continue
        source = write(
            directory / f"{identifier}-source.json", {"test_only": identifier}
        )
        claims = [
            {
                "id": "performance",
                "status": decision,
                "reason": "sufficient test not established"
                if decision == "unresolved"
                else "test evidence",
                "evidence": source,
            }
        ]
        if decision == "met":
            claims.append(
                {
                    "id": "admission",
                    "status": "met",
                    "reason": "test admission",
                    "evidence": source,
                }
            )
        duration = None
        if recorded and band is not None:
            estimates = write(
                directory / f"{identifier}-estimates.json",
                {
                    "schema_version": 1,
                    "plan_sha256": programme_design["campaign_plan_sha256"],
                },
            )
            clock = write(
                directory / f"{identifier}-clock.json",
                {
                    "schema_version": 1,
                    "campaign_id": identifier,
                    "plan_sha256": programme_design["campaign_plan_sha256"],
                    "estimates_sha256": estimates["sha256"],
                    "clock_id": "test-clock",
                    "clock_evidence_id": "test-clock-calibration",
                    "events_s": {
                        "preparation_start": band[0],
                        "restoration_complete": band[1],
                    },
                },
            )
            duration = {"clock_receipt": clock, "campaign_estimates": estimates}
        elif band is not None:
            duration = {"lower_s": band[0], "upper_s": band[1], "evidence": source}
        receipt = write(
            directory / f"{identifier}.json",
            {
                "schema_version": 1,
                **bindings,
                "programme_id": identifier,
                "criteria": claims,
                "full_duration": duration,
            },
        )
        programmes.append({"id": identifier, "receipt": receipt})
    write(evidence_path, {"schema_version": 1, **bindings, "programmes": programmes})
    return menu_path, evidence_path


@pytest.mark.parametrize(
    ("floor", "weak", "strict"),
    [
        (None, [], []),
        (25, [], []),
        (31, ["A"], []),
        (32, ["A"], ["A"]),
    ],
)
def test_unresolved_rival_remains_possible_and_lower_floor_controls_winner(
    tmp_path, floor, weak, strict
):
    paths = fixture(
        tmp_path,
        [
            ("A", "met", (29, 31)),
            ("B", "met", (39, 41)),
            ("C", "unresolved", (floor, 35)),
        ],
    )
    report = audit(*paths)
    assert report["confirmed_programmes"] == ["A", "B"]
    assert report["possible_programmes"] == ["A", "B", "C"]
    assert report["minimum_full_duration_s"] == (min(29, floor or 0), 31)
    assert report["upper_bound_witnesses"] == ["A"]
    assert report["certified_minimizers"] == weak
    assert report["certified_unique_minimizers"] == strict
    assert (
        report["programmes"][2]["criteria"][0]["reason"]
        == "sufficient test not established"
    )


def test_exact_equal_durations_are_joint_minimizers(tmp_path):
    report = audit(*fixture(tmp_path, [("A", "met", (6, 6)), ("B", "met", (6, 6))]))
    assert report["minimum_full_duration_s"] == (6, 6)
    assert report["certified_minimizers"] == ["A", "B"]
    assert report["certified_unique_minimizers"] == []


@pytest.mark.parametrize(
    ("variants", "status", "bounds", "strict_winner"),
    [
        (
            [("A", "violated", None), ("B", "violated", None)],
            "excluded_for_entire_menu",
            (None, None),
            [],
        ),
        ([("A", None, None), ("B", "violated", None)], "unresolved", (0, None), []),
        ([("A", "unresolved", (5, 6))], "unresolved", (5, None), []),
        (
            [("A", "met", (4, None)), ("B", "violated", None)],
            "confirmed",
            (4, None),
            ["A"],
        ),
        ([("A", "met", (4, None)), ("B", None, None)], "confirmed", (0, None), []),
    ],
)
def test_one_sided_optimum_bounds_respect_existence_and_identity(
    tmp_path, variants, status, bounds, strict_winner
):
    report = audit(*fixture(tmp_path, variants))
    assert report["feasible_existence"] == status
    assert report["minimum_full_duration_s"] == bounds
    assert report["certified_unique_minimizers"] == strict_winner


def test_recorded_campaigns_use_bound_clock_events_not_window_durations(tmp_path):
    paths = fixture(
        tmp_path,
        [
            ("A", "met", ([0, 1], [30, 31])),
            ("B", "met", ([3, 4], [43, 44])),
            ("C", "unresolved", ([0, 0], None)),
        ],
        recorded=True,
    )
    result = json.loads(
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "formal.holdout.partial_menu_duration",
                *paths,
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout
    )
    assert result["origin"] == "test_only"
    assert result["time_basis"] == "recorded_campaigns"
    assert result["minimum_full_duration_s"] == ["0", "31"]
    assert [
        row["full_duration"]["certified_interval_s"] for row in result["programmes"]
    ] == [
        ["29", "31"],
        ["39", "41"],
        [None, None],
    ]
    assert (
        result["programmes"][2]["full_duration"]["evidence"]["status"]
        == "timing_event_missing"
    )
    assert result["certified_minimizers"] == []


def test_prospective_rational_bounds_are_exact(tmp_path):
    report = audit(
        *fixture(
            tmp_path,
            [("A", "met", ("3/10", "0.31")), ("B", "unresolved", ("31/100", None))],
        )
    )
    assert report["minimum_full_duration_s"] == (Fraction(3, 10), Fraction(31, 100))
    assert report["certified_minimizers"] == ["A"]
    assert report["certified_unique_minimizers"] == []


def test_recorded_clock_rejects_impossible_chronology(tmp_path):
    paths = fixture(tmp_path, [("A", "met", ([10, 11], [8, 9]))], recorded=True)
    with pytest.raises(
        ValueError, match="timing intervals do not allow chronological events"
    ):
        audit(*paths)


def test_recorded_clock_needs_estimate_freeze_for_the_planned_campaign(tmp_path):
    paths = fixture(tmp_path, [("A", "met", ([0, 1], [30, 31]))], recorded=True)
    estimate = write(
        tmp_path / "A-estimates.json",
        {"schema_version": 1, "plan_sha256": "c" * 64},
    )
    receipt = json.loads((tmp_path / "A.json").read_bytes())
    receipt["full_duration"]["campaign_estimates"] = estimate
    evidence = json.loads(paths[1].read_bytes())
    evidence["programmes"][0]["receipt"] = write(tmp_path / "A.json", receipt)
    write(paths[1], evidence)
    with pytest.raises(ValueError, match="estimate freeze binds a different plan"):
        audit(*paths)


def test_recorded_menu_cannot_count_one_campaign_as_two_programmes(tmp_path):
    paths = fixture(
        tmp_path, [("A", "met", ([0, 1], [30, 31])), ("B", None, None)], recorded=True
    )
    menu = json.loads(paths[0].read_bytes())
    menu["programmes"][1]["design"]["campaign_id"] = "A"
    write(paths[0], menu)
    with pytest.raises(ValueError, match="duplicate key: A"):
        audit(*paths)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("artifact", "SHA-256 mismatch"),
        ("scope", "receipt scope differs"),
        ("foreign-claim", "criterion not in frozen scope"),
        ("inverted", "bounds are inverted"),
        ("missing-proof", "decisive qualification"),
    ],
)
def test_rejects_bad_evidence_before_using_for_exclusion_or_time_order(
    tmp_path, case, message
):
    paths = fixture(tmp_path, [("A", "met", (29, 31)), ("B", "violated", None)])
    if case == "artifact":
        source = tmp_path / "B-source.json"
        source.write_bytes(source.read_bytes() + b"\n")
    else:
        receipt_path = tmp_path / "A.json"
        receipt = json.loads(receipt_path.read_bytes())
        if case == "scope":
            receipt["time_basis"] = "recorded_campaigns"
        elif case == "foreign-claim":
            receipt["criteria"][0]["id"] = "other-condition"
        elif case == "inverted":
            receipt["full_duration"]["lower_s"] = 32
        else:
            receipt["criteria"][0].pop("evidence")
        outer = json.loads(paths[1].read_bytes())
        outer["programmes"][0]["receipt"] = write(receipt_path, receipt)
        write(paths[1], outer)
    with pytest.raises(ValueError, match=message):
        audit(*paths)
