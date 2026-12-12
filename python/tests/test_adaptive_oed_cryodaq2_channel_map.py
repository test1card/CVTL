"""Regression suite for CryoDAQ2 channel-role mapping & alias-aware `Tf_check` quarantine (Mini-PR #42).

Covers:
1. CryoDAQ2 default `T1..T6` aliases (`T3/T4/T5 = hot/mid/tail`, `T6 = check`, `temperatures.Tf = T4`):
   - End-to-end `run_journal_shadow_replay_objects` via explicit `channel_role_map` (raw->role & role->raw)
     AND via `journal.channels[*].location` (`fixture_hot`/`fixture_mid`/`fixture_tail`/`fixture_check`);
   - All 3 fixture zones reach the estimator (`T3 -> Tf_top`, `T4 -> Tf_mid`, `T5 -> Tf_bot`);
   - Poisoned `T6` records (out-of-range values, non-Kelvin unit) are quarantined & dropped BEFORE
     thermal validation, `ObservationLedger`, and `contact_flow`;
   - Raw `journal v1` and `passport v1` inputs are NEVER mutated.
2. Extended passport role sources (`sensor_wiring`, `channel_roles`, `channel_role_map`,
   `temperatures.Tf_hot/Tf_mid/Tf_tail/Tf_check`, `conduction`, `tf_check_channel`, `quarantined_channels`).
3. Positive control (`T6 = Tf_tail`, `T7 = Tf_check`) proving ZERO hardcoding of `T6 = check`.
4. Fail-closed rejection of zone loss, unmapped fixture-zone parts, missing mapped journal channels,
   case-insensitive raw-channel collisions, unique-role conflicts, swapped zone wiring, ambiguous
   orientations, unknown roles, and journal channel case collisions.
5. Fail-closed rejection of `Tf_check` leakage via `T6`, case variant `"t6"`, and arbitrary alias
   `"X_CHK_9"` / `"x_chk_9"` across `temperatures.{Tf,T2,T1,screens}`, `parts`, `branches`,
   `background`, `conduction`, `uncertainty`, and `channel_role_map`.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "python" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from formal.adaptive_oed.physics import specific_heat_j_kg_k
from formal.adaptive_oed.replay import (
    _build_channel_map,
    _check_passport_forbids_tf_check,
    run_journal_shadow_replay,
    run_journal_shadow_replay_objects,
)
from formal.adaptive_oed.replay import (
    main as replay_main,
)

from cvtl_v2.contracts import ContractError


def _nist_cp_model(material: str) -> dict[str, Any]:
    t_dense = [float(x) for x in np.linspace(3.0, 315.0, 625)]
    return {
        "kind": "cp_table",
        "T_K": t_dense,
        "cp_J_kg_K": [float(specific_heat_j_kg_k(material, t)) for t in t_dense],
    }


def _build_cryodaq2_bundle(
    *,
    duration_s: float = 36.0,
    dt_s: float = 1.0,
    hot_ch: str = "T3",
    mid_ch: str = "T4",
    tail_ch: str = "T5",
    check_ch: str = "T6",
    use_semantic_locations: bool = True,
    poison_check_records: bool = True,
    check_unit: str = "V",
    p_a_w: float = 1.6,
    p_b_w: float = 0.8,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Build a schema-valid CryoDAQ2 `journal v1` + `passport v1` + explicit `channel_role_map`."""
    cu_model = _nist_cp_model("copper_ofhc")
    ss_model = _nist_cp_model("ss304")

    loc_hot = "fixture_hot" if use_semantic_locations else "ls218_2_ch1"
    loc_mid = "fixture_mid" if use_semantic_locations else "ls218_2_ch2"
    loc_tail = "fixture_tail" if use_semantic_locations else "ls218_2_ch3"
    loc_check = "fixture_check" if use_semantic_locations else "ls218_2_ch4"

    channels: dict[str, Any] = {
        "T1": {"unit": "K", "location": "stage1", "reconstruction": "linear", "max_gap_s": 5.0, "aperture_model": "point"},
        "T2": {"unit": "K", "location": "stage2", "reconstruction": "linear", "max_gap_s": 5.0, "aperture_model": "point"},
        "T2_opp": {"unit": "K", "location": "stage2_opp", "reconstruction": "linear", "max_gap_s": 5.0, "aperture_model": "point"},
        hot_ch: {"unit": "K", "location": loc_hot, "reconstruction": "linear", "max_gap_s": 5.0, "aperture_model": "point"},
        mid_ch: {"unit": "K", "location": loc_mid, "reconstruction": "linear", "max_gap_s": 5.0, "aperture_model": "point"},
        tail_ch: {"unit": "K", "location": loc_tail, "reconstruction": "linear", "max_gap_s": 5.0, "aperture_model": "point"},
        check_ch: {"unit": check_unit, "location": loc_check, "reconstruction": "linear", "max_gap_s": 5.0, "aperture_model": "point"},
        "T_env": {"unit": "K", "location": "ln2_screen", "reconstruction": "linear", "max_gap_s": 5.0, "aperture_model": "point"},
        "T_heater": {"unit": "K", "location": "heater_block", "reconstruction": "linear", "max_gap_s": 5.0, "aperture_model": "point"},
        "smua_U": {"unit": "V", "location": "heater_a_sense", "reconstruction": "previous", "max_gap_s": 5.0, "aperture_model": "point"},
        "smua_I": {"unit": "A", "location": "heater_a_sense", "reconstruction": "previous", "max_gap_s": 5.0, "aperture_model": "point"},
        "smub_U": {"unit": "V", "location": "heater_b_sense", "reconstruction": "previous", "max_gap_s": 5.0, "aperture_model": "point"},
        "smub_I": {"unit": "A", "location": "heater_b_sense", "reconstruction": "previous", "max_gap_s": 5.0, "aperture_model": "point"},
    }

    i_a = math.sqrt(p_a_w / 50.0)
    u_a = 50.0 * i_a
    i_b = math.sqrt(p_b_w / 25.0)
    u_b = 25.0 * i_b

    records: list[dict[str, Any]] = []
    n_steps = round(duration_s / dt_s) + 1
    for k in range(n_steps):
        tk = float(k * dt_s)
        vals = {
            "T_heater": 42.0 - 0.30 * tk,
            hot_ch: 34.0 - 0.18 * tk,
            mid_ch: 30.0 - 0.12 * tk,
            tail_ch: 27.0 - 0.08 * tk,
            "T2": 22.0 - 0.08 * tk,
            "T2_opp": 22.01 - 0.08 * tk,
            "T1": 75.0 - 0.04 * tk,
            "T_env": 84.0,
            check_ch: (9999.0 if k % 2 == 0 else -50.0) if poison_check_records else (30.01 - 0.12 * tk),
            "smua_U": u_a,
            "smua_I": i_a,
            "smub_U": u_b,
            "smub_I": i_b,
        }
        for ch, val in vals.items():
            records.append(
                {
                    "channel": ch,
                    "t_s": tk,
                    "aperture_start_s": tk,
                    "aperture_end_s": tk,
                    "available_at_s": tk,
                    "value": float(val),
                    "quality": "good",
                }
            )

    journal: dict[str, Any] = {
        "schema_version": 1,
        "run_id": f"cryodaq2_{hot_ch}_{mid_ch}_{tail_ch}_{check_ch}",
        "assembly_id": "C1_CRYODAQ2_3ZONE_TEST",
        "origin": {"kind": "test_only", "description": "Synthetic CryoDAQ2 channel-role regression bundle"},
        "snapshot": {
            "assembly": "C1_CRYODAQ2_3ZONE_TEST",
            "scheme": "new_50_25_ln2",
            "calibration": {"aperture": "point"},
            "software": "cryodaq2-test",
            "clock": {"epoch": "0", "unit": "s", "monotonic": True},
        },
        "channels": channels,
        "records": records,
        "commands": [],
    }

    passport: dict[str, Any] = {
        "schema_version": 1,
        "assembly_id": "C1_CRYODAQ2_3ZONE_TEST",
        "status": "test_only",
        "boundary": "object_to_stage2",
        "parts": [
            {"id": "htr_cu", "mass_kg": 0.052, "temperature_channel": "T_heater", "model": cu_model, "source": "pytest"},
            {"id": "cu_hot_zone", "mass_kg": 0.120, "temperature_channel": hot_ch, "model": cu_model, "source": "pytest"},
            {"id": "cu_mid_zone", "mass_kg": 0.620, "temperature_channel": mid_ch, "model": cu_model, "source": "pytest"},
            {"id": "cu_tail_zone", "mass_kg": 0.180, "temperature_channel": tail_ch, "model": cu_model, "source": "pytest"},
            {"id": "ss_fasteners_mid", "mass_kg": 0.0485, "temperature_channel": mid_ch, "model": ss_model, "source": "pytest"},
        ],
        "branches": [
            {"id": "branch_a", "voltage_channel": "smua_U", "current_channel": "smua_I", "current_sign": 1, "physical_boundary": "heater_sense"},
            {"id": "branch_b", "voltage_channel": "smub_U", "current_channel": "smub_I", "current_sign": 1, "physical_boundary": "heater_sense"},
        ],
        "temperatures": {"Tf": mid_ch, "T2": "T2", "T1": "T1", "screens": ["T_env"]},
        "background": {"status": "unknown", "constant_W": None, "source": "test_only"},
        "field_correction": {"status": "test_only", "constant_W": 0.0, "source": "test_only"},
        "uncertainty": {"kind": "unknown", "parameters": []},
        "window_lengths_s": [10],
        "step_s": 10,
        "start_s": 0,
        "end_s": duration_s,
    }

    role_map = {
        "T1": "T1",
        "T2": "T2_primary",
        "T2_opp": "T2_opp",
        hot_ch: "Tf_hot",
        mid_ch: "Tf_mid",
        tail_ch: "Tf_tail",
        check_ch: "Tf_check",
        "T_env": "T_screen",
        "T_heater": "T_heater",
        "smua_U": "smua_U",
        "smua_I": "smua_I",
        "smub_U": "smub_U",
        "smub_I": "smub_I",
    }
    return journal, passport, role_map


def test_cryodaq2_t1_t6_three_zones_and_quarantine_end_to_end(tmp_path: Path) -> None:
    """T1..T6 CryoDAQ2 bundle maps all 3 zones (T3/T4/T5), quarantines poisoned T6, and preserves immutability."""
    # Mode A: neutral journal locations + explicit raw->role channel_role_map
    j_neutral, p_neutral, role_map = _build_cryodaq2_bundle(
        use_semantic_locations=False,
        poison_check_records=True,
        check_unit="V",
    )
    j_snap = copy.deepcopy(j_neutral)
    p_snap = copy.deepcopy(p_neutral)

    summary_a = run_journal_shadow_replay_objects(
        j_neutral,
        p_neutral,
        tmp_path / "mode_a",
        target_window_s=10.0,
        channel_role_map=role_map,
    )
    assert j_neutral == j_snap, "raw journal v1 must never be mutated"
    assert p_neutral == p_snap, "raw passport v1 must never be mutated"

    cmap_a = summary_a["channel_map"]
    assert cmap_a["T3"] == "Tf_top"
    assert cmap_a["T4"] == "Tf_mid"
    assert cmap_a["T5"] == "Tf_bot"
    assert cmap_a["T2"] == "T2"
    assert cmap_a["T1"] == "T1"
    assert cmap_a["T_env"] == "T_screen"
    assert "T6" not in cmap_a
    assert "t6" in summary_a["quarantined_channels"]
    assert summary_a["quarantined_tf_check_records"] == 37
    assert summary_a["windows_sealed"] >= 2
    assert summary_a["ss304_node0_kg"] == pytest.approx(0.0)
    assert summary_a["ss304_mass_by_zone"]["Tf_mid"] == pytest.approx(0.0485)
    req_a = set(summary_a["support_validation"]["required_channels"])
    assert {"T3", "T4", "T5", "T2"}.issubset(req_a)
    assert "T6" not in req_a
    assert summary_a["contact_flow_comparison"]["status"] == "resolved"
    assert summary_a["contact_flow_comparison"]["median_abs_diff_measurable_comb_w"] < 1e-3

    # Mode B: journal.channels[*].location drives mapping & T6 quarantine with channel_role_map=None
    j_loc, p_loc, _ = _build_cryodaq2_bundle(
        use_semantic_locations=True,
        poison_check_records=True,
        check_unit="V",
    )
    summary_b = run_journal_shadow_replay_objects(
        j_loc,
        p_loc,
        tmp_path / "mode_b",
        target_window_s=10.0,
    )
    assert summary_b["channel_map"] == cmap_a
    assert summary_b["quarantined_channels"] == summary_a["quarantined_channels"]
    assert summary_b["quarantined_tf_check_records"] == 37
    assert summary_b["contact_flow_comparison"]["median_abs_diff_measurable_comb_w"] == pytest.approx(
        summary_a["contact_flow_comparison"]["median_abs_diff_measurable_comb_w"],
        abs=1e-12,
    )

    # Mode C: role->raw orientation in channel_role_map on neutral-location journal
    role_to_raw = {
        "T1": "T1",
        "T2": "T2",
        "Tf_hot": "T3",
        "Tf_mid": "T4",
        "Tf_tail": "T5",
        "Tf_check": "T6",
        "T_screen": "T_env",
    }
    summary_c = run_journal_shadow_replay_objects(
        j_neutral,
        p_neutral,
        tmp_path / "mode_c",
        target_window_s=10.0,
        channel_role_map=role_to_raw,
    )
    assert summary_c["channel_map"] == cmap_a
    assert summary_c["quarantined_tf_check_records"] == 37


def test_extended_passport_role_sources_map_all_three_zones() -> None:
    """Direct `_build_channel_map` reads passport `sensor_wiring`, `channel_roles`, `temperatures.Tf_*`, `conduction`."""
    j_neutral, p_base, _ = _build_cryodaq2_bundle(use_semantic_locations=False)

    # 1. passport.sensor_wiring (role -> raw)
    p_sw = copy.deepcopy(p_base)
    p_sw["sensor_wiring"] = {
        "Tf_hot": "T3",
        "Tf_mid": "T4",
        "Tf_tail": "T5",
        "Tf_check": "T6",
    }
    cmap_sw = _build_channel_map(p_sw, j_neutral)
    assert cmap_sw["T3"] == "Tf_top"
    assert cmap_sw["T4"] == "Tf_mid"
    assert cmap_sw["T5"] == "Tf_bot"
    assert "T6" not in cmap_sw

    # 2. passport.channel_roles (raw -> role)
    p_cr = copy.deepcopy(p_base)
    p_cr["channel_roles"] = {
        "T3": "Tf_top",
        "T4": "Tf_mid",
        "T5": "Tf_bot",
        "T6": "Tf_check",
    }
    cmap_cr = _build_channel_map(p_cr, j_neutral)
    assert cmap_cr == cmap_sw

    # 3. passport.temperatures with Tf_hot / Tf_mid / Tf_tail / Tf_check
    p_temp = copy.deepcopy(p_base)
    p_temp["temperatures"]["Tf_hot"] = "T3"
    p_temp["temperatures"]["Tf_tail"] = "T5"
    p_temp["temperatures"]["Tf_check"] = "T6"
    cmap_temp = _build_channel_map(p_temp, j_neutral)
    assert cmap_temp == cmap_sw

    # 4. passport.conduction mapping (role -> raw)
    p_cond = copy.deepcopy(p_base)
    p_cond["conduction"] = {
        "Tf_hot": "T3",
        "Tf_mid": "T4",
        "Tf_tail": "T5",
        "Tf_check": "T6",
    }
    cmap_cond = _build_channel_map(p_cond, j_neutral)
    assert cmap_cond == cmap_sw


def test_positive_control_t6_is_tf_tail_and_t7_is_tf_check_no_hardcoding(tmp_path: Path) -> None:
    """Positive control: T6 as active Tf_tail and T7 as Tf_check PASSES (proves ZERO T6 hardcoding)."""
    # Via explicit channel_role_map on neutral-location journal
    j_neut, p_neut, role_map = _build_cryodaq2_bundle(
        tail_ch="T6",
        check_ch="T7",
        use_semantic_locations=False,
        poison_check_records=True,
        check_unit="V",
    )
    summary_map = run_journal_shadow_replay_objects(
        j_neut,
        p_neut,
        tmp_path / "pos_map",
        target_window_s=10.0,
        channel_role_map=role_map,
    )
    assert summary_map["channel_map"]["T3"] == "Tf_top"
    assert summary_map["channel_map"]["T4"] == "Tf_mid"
    assert summary_map["channel_map"]["T6"] == "Tf_bot"
    assert "T7" not in summary_map["channel_map"]
    assert "t6" not in summary_map["quarantined_channels"]
    assert "t7" in summary_map["quarantined_channels"]
    assert summary_map["quarantined_tf_check_records"] == 37
    assert summary_map["windows_sealed"] >= 2
    req_pos = set(summary_map["support_validation"]["required_channels"])
    assert {"T3", "T4", "T6", "T2"}.issubset(req_pos)
    assert "T7" not in req_pos
    assert summary_map["contact_flow_comparison"]["status"] == "resolved"
    assert summary_map["contact_flow_comparison"]["median_abs_diff_measurable_comb_w"] < 1e-3

    # Via journal.channels[*].location with channel_role_map=None
    j_loc, p_loc, _ = _build_cryodaq2_bundle(
        tail_ch="T6",
        check_ch="T7",
        use_semantic_locations=True,
        poison_check_records=True,
        check_unit="V",
    )
    summary_loc = run_journal_shadow_replay_objects(
        j_loc,
        p_loc,
        tmp_path / "pos_loc",
        target_window_s=10.0,
    )
    assert summary_loc["channel_map"]["T6"] == "Tf_bot"
    assert "t6" not in summary_loc["quarantined_channels"]
    assert "t7" in summary_loc["quarantined_channels"]
    assert summary_loc["quarantined_tf_check_records"] == 37


def test_fail_closed_zone_loss_missing_channel_collisions_conflicts_and_swaps() -> None:
    """Missing zones, unmapped parts, missing journal channels, collisions, conflicts, and swaps MUST fail closed."""
    j_neut, p_base, role_map = _build_cryodaq2_bundle(use_semantic_locations=False)

    # 1. Zone loss: T3 omitted from role_map (only T4=mid, T5=tail)
    rm_no_hot = {k: v for k, v in role_map.items() if k != "T3"}
    with pytest.raises(ValueError, match="missing_fixture_zone_roles"):
        _build_channel_map(p_base, j_neut, channel_role_map=rm_no_hot)

    # 2. Zone loss: T5 omitted from role_map (only T3=hot, T4=mid)
    rm_no_tail = {k: v for k, v in role_map.items() if k != "T5"}
    with pytest.raises(ValueError, match="missing_fixture_zone_roles"):
        _build_channel_map(p_base, j_neut, channel_role_map=rm_no_tail)

    # 3. Silent zone loss guard: no role map + neutral locations -> passport parts on T3/T5 unmapped!
    with pytest.raises(ValueError, match="unmapped_fixture_zone_channel"):
        _build_channel_map(p_base, j_neut)

    # 4. Mapped channel absent from journal.channels
    j_missing_t3 = copy.deepcopy(j_neut)
    j_missing_t3["channels"].pop("T3")
    with pytest.raises(ValueError, match="missing_mapped_channel_in_journal"):
        _build_channel_map(p_base, j_missing_t3, channel_role_map=role_map)

    # 5. Raw-channel collision (case-insensitive duplicate key inside role_map)
    rm_dup_key = dict(role_map)
    rm_dup_key["t4"] = "Tf_bot"
    with pytest.raises(ValueError, match="channel_role_collision"):
        _build_channel_map(p_base, j_neut, channel_role_map=rm_dup_key)

    # 6. Raw-channel collision across sources:
    #    (a) T2 declared both T2 and representative Tf; (b) T3 declared Tf_hot in role_map AND Tf_mid in sensor_wiring
    p_collide_t2 = copy.deepcopy(p_base)
    p_collide_t2["temperatures"]["Tf"] = "T2"
    with pytest.raises(ValueError, match="channel_role_collision"):
        _build_channel_map(p_collide_t2, j_neut, channel_role_map=role_map)

    p_collide_sw = copy.deepcopy(p_base)
    p_collide_sw["sensor_wiring"] = {"Tf_mid": "T3"}
    with pytest.raises(ValueError, match="channel_role_collision"):
        _build_channel_map(p_collide_sw, j_neut, channel_role_map=role_map)

    # 7. Unique-role conflict: two distinct raw channels assigned to Tf_mid
    rm_two_mids = dict(role_map)
    rm_two_mids["T5"] = "Tf_mid"
    with pytest.raises(ValueError, match="channel_role_conflict"):
        _build_channel_map(p_base, j_neut, channel_role_map=rm_two_mids)

    # 8. Unique-role conflict across passport.sensor_wiring vs passport.temperatures.Tf (T9 unbound != Tf_mid T4)
    j_extra = copy.deepcopy(j_neut)
    j_extra["channels"]["T9"] = dict(j_extra["channels"]["T4"])
    p_sw_conflict = copy.deepcopy(p_base)
    p_sw_conflict["sensor_wiring"] = {"Tf_hot": "T3", "Tf_mid": "T4", "Tf_tail": "T5", "Tf_check": "T6"}
    p_sw_conflict["temperatures"]["Tf"] = "T9"
    with pytest.raises(ValueError, match="channel_role_conflict"):
        _build_channel_map(p_sw_conflict, j_extra)

    # 9. Swapped zone wiring against passport.parts (`T3` wired as tail, `T5` wired as hot)
    rm_swapped = dict(role_map)
    rm_swapped["T3"] = "Tf_tail"
    rm_swapped["T5"] = "Tf_hot"
    with pytest.raises(ValueError, match="channel_role_swap_mismatch"):
        _build_channel_map(p_base, j_neut, channel_role_map=rm_swapped)

    # 10. Ambiguous mixed orientation in channel_role_map
    with pytest.raises(ValueError, match="ambiguous_channel_role_mapping"):
        _build_channel_map(
            p_base,
            j_neut,
            channel_role_map={"T3": "Tf_hot", "Tf_tail": "T5"},
        )

    # 11. Unknown role token
    with pytest.raises(ValueError, match="unknown_channel_role"):
        _build_channel_map(
            p_base,
            j_neut,
            channel_role_map={"T3": "totally_unknown_role"},
        )

    # 12. Case collision inside journal.channels
    j_case_dup = copy.deepcopy(j_neut)
    j_case_dup["channels"]["t4"] = dict(j_case_dup["channels"]["T4"])
    with pytest.raises(ValueError, match="channel_case_collision_in_journal"):
        _build_channel_map(p_base, j_case_dup, channel_role_map=role_map)


@pytest.mark.parametrize(
    ("check_alias", "leak_token"),
    [
        ("T6", "T6"),
        ("T6", "t6"),
        ("X_CHK_9", "X_CHK_9"),
        ("X_CHK_9", "x_chk_9"),
    ],
)
def test_fail_closed_tf_check_leakage_across_aliases_and_cases(
    tmp_path: Path,
    check_alias: str,
    leak_token: str,
) -> None:
    """Quarantined check channel under ANY alias or case variant MUST be rejected in EVERY active slot."""
    j_loc, p_base, role_map = _build_cryodaq2_bundle(
        check_ch=check_alias,
        use_semantic_locations=True,
    )
    j_neut, _, _ = _build_cryodaq2_bundle(
        check_ch=check_alias,
        use_semantic_locations=False,
    )

    # 1. Exact CryoDAQ2 counterexample: temperatures.Tf = check_alias / lowercase variant
    p_tf = copy.deepcopy(p_base)
    p_tf["temperatures"]["Tf"] = leak_token
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _check_passport_forbids_tf_check(p_tf, journal=j_loc)
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _check_passport_forbids_tf_check(p_tf, journal=j_neut, channel_role_map=role_map)
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        run_journal_shadow_replay_objects(
            j_loc, p_tf, tmp_path / f"leak_{check_alias}_{leak_token}", target_window_s=10.0
        )

    # 2. temperatures.T2, temperatures.T1, temperatures.screens
    for slot in ("T2", "T1"):
        p_slot = copy.deepcopy(p_base)
        p_slot["temperatures"][slot] = leak_token
        with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
            _check_passport_forbids_tf_check(p_slot, journal=j_loc)

    p_scr = copy.deepcopy(p_base)
    p_scr["temperatures"]["screens"] = [leak_token]
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _check_passport_forbids_tf_check(p_scr, journal=j_loc)

    # 3. parts[*].temperature_channel
    p_part = copy.deepcopy(p_base)
    p_part["parts"][1]["temperature_channel"] = leak_token
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _check_passport_forbids_tf_check(p_part, journal=j_loc)

    # 4. branches[*].voltage_channel / current_channel
    p_br = copy.deepcopy(p_base)
    p_br["branches"][0]["voltage_channel"] = leak_token
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _check_passport_forbids_tf_check(p_br, journal=j_loc)

    # 5. background.radiation / background.conduction
    p_bg_rad = copy.deepcopy(p_base)
    p_bg_rad["background"] = {"status": "known", "radiation": [{"screen": leak_token}]}
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _check_passport_forbids_tf_check(p_bg_rad, journal=j_loc)

    p_bg_cond = copy.deepcopy(p_base)
    p_bg_cond["background"] = {"status": "known", "conduction": [{"warm_channel": leak_token}]}
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _check_passport_forbids_tf_check(p_bg_cond, journal=j_loc)

    # 6. top-level passport.conduction (both dict and list forms)
    p_cond_dict = copy.deepcopy(p_base)
    p_cond_dict["conduction"] = {"Tf_mid": leak_token}
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _check_passport_forbids_tf_check(p_cond_dict, journal=j_loc)

    p_cond_list = copy.deepcopy(p_base)
    p_cond_list["conduction"] = [{"warm_channel": leak_token}]
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _check_passport_forbids_tf_check(p_cond_list, journal=j_loc)

    # 7. uncertainty.parameters[*].targets (colon, dot, and slash separators)
    for target_expr in (
        f"sensor:{leak_token}",
        f"{leak_token}.offset",
        f"calib/{leak_token}/gain",
    ):
        p_unc = copy.deepcopy(p_base)
        p_unc["uncertainty"] = {
            "kind": "known",
            "parameters": [{"name": "p_leak", "targets": [target_expr]}],
        }
        with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
            _check_passport_forbids_tf_check(p_unc, journal=j_loc)

    # 8. Active role mapping contradicting quarantined journal fixture_check (active thermal OR non-thermal)
    rm_leak_thermal = dict(role_map)
    rm_leak_thermal[check_alias] = "Tf_bot"
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _build_channel_map(p_base, j_loc, channel_role_map=rm_leak_thermal)

    rm_leak_non_thermal = dict(role_map)
    rm_leak_non_thermal[check_alias] = "smua_U"
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _check_passport_forbids_tf_check(p_base, journal=j_loc, channel_role_map=rm_leak_non_thermal)

    # 9. Quarantine declared via passport.tf_check_channel, passport.quarantined_channels, or journal.role
    p_via_tfc = copy.deepcopy(p_base)
    p_via_tfc["tf_check_channel"] = check_alias
    p_via_tfc["temperatures"]["Tf"] = leak_token
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _check_passport_forbids_tf_check(p_via_tfc, journal=j_neut)

    p_via_qc = copy.deepcopy(p_base)
    p_via_qc["quarantined_channels"] = [check_alias]
    p_via_qc["temperatures"]["Tf"] = leak_token
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _check_passport_forbids_tf_check(p_via_qc, journal=j_neut)

    j_role = copy.deepcopy(j_neut)
    j_role["channels"][check_alias]["role"] = "Tf_check"
    p_via_jrole = copy.deepcopy(p_base)
    p_via_jrole["temperatures"]["Tf"] = leak_token
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        _check_passport_forbids_tf_check(p_via_jrole, journal=j_role)


def test_cli_channel_role_map_and_representative_tf_hot_compatibility(tmp_path: Path) -> None:
    """CLI `--channel-role-map` works on CryoDAQ2 files without mutating them, and legacy `Tf=Tf_hot` stays valid."""
    j_neut, p_neut, role_map = _build_cryodaq2_bundle(
        use_semantic_locations=False,
        poison_check_records=True,
        check_unit="V",
    )
    j_path = tmp_path / "journal.json"
    p_path = tmp_path / "passport.json"
    crm_path = tmp_path / "roles.json"
    out_dir = tmp_path / "cli_out"
    j_bytes = json.dumps(j_neut).encode("utf-8")
    p_bytes = json.dumps(p_neut).encode("utf-8")
    j_path.write_bytes(j_bytes)
    p_path.write_bytes(p_bytes)
    crm_path.write_text(json.dumps(role_map), encoding="utf-8")

    rc = replay_main(
        [
            "--journal",
            str(j_path),
            "--passport",
            str(p_path),
            "--channel-role-map",
            str(crm_path),
            "--target-window-s",
            "10.0",
            "--output",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert j_path.read_bytes() == j_bytes
    assert p_path.read_bytes() == p_bytes
    summary = json.loads((out_dir / "shadow_summary.json").read_text(encoding="utf-8"))
    assert summary["channel_map"]["T3"] == "Tf_top"
    assert summary["channel_map"]["T4"] == "Tf_mid"
    assert summary["channel_map"]["T5"] == "Tf_bot"
    assert "T6" not in summary["channel_map"]
    assert summary["quarantined_tf_check_records"] == 37

    # Legacy C1 rehearsal pattern: `temperatures.Tf = "Tf_hot"` with literal `Tf_hot`/`Tf_mid`/`Tf_tail`
    j_lit, p_lit, _ = _build_cryodaq2_bundle(
        hot_ch="Tf_hot",
        mid_ch="Tf_mid",
        tail_ch="Tf_tail",
        check_ch="Tf_check",
        use_semantic_locations=False,
    )
    p_lit["temperatures"]["Tf"] = "Tf_hot"
    cmap_lit = _build_channel_map(p_lit, j_lit)
    assert cmap_lit["Tf_hot"] == "Tf_top"
    assert cmap_lit["Tf_mid"] == "Tf_mid"
    assert cmap_lit["Tf_tail"] == "Tf_bot"
    assert "Tf_check" not in cmap_lit


def test_codex_p2_1_extended_passport_fields_end_to_end_and_strict_schema_preservation(
    tmp_path: Path,
) -> None:
    """Codex P2-1: Extended OED2 role fields pass end-to-end shadow replay while unknown/private keys still fail."""
    j_neut, p_base, _ = _build_cryodaq2_bundle(
        use_semantic_locations=False,
        poison_check_records=True,
        check_unit="V",
    )

    # 1. Extended passport with sensor_wiring + temperatures.Tf_{hot,tail,check} (in-memory & on-disk)
    p_ext = copy.deepcopy(p_base)
    p_ext["sensor_wiring"] = {
        "Tf_hot": "T3",
        "Tf_mid": "T4",
        "Tf_tail": "T5",
        "Tf_check": "T6",
    }
    p_ext["temperatures"]["Tf_hot"] = "T3"
    p_ext["temperatures"]["Tf_tail"] = "T5"
    p_ext["temperatures"]["Tf_check"] = "T6"
    p_ext_snap = copy.deepcopy(p_ext)

    summary_mem = run_journal_shadow_replay_objects(
        j_neut,
        p_ext,
        tmp_path / "ext_mem",
        target_window_s=10.0,
    )
    assert p_ext == p_ext_snap, "extended passport must never be mutated"
    assert summary_mem["channel_map"]["T3"] == "Tf_top"
    assert summary_mem["channel_map"]["T4"] == "Tf_mid"
    assert summary_mem["channel_map"]["T5"] == "Tf_bot"
    assert "T6" not in summary_mem["channel_map"]
    assert "t6" in summary_mem["quarantined_channels"]
    assert summary_mem["quarantined_tf_check_records"] == 37
    assert summary_mem["contact_flow_comparison"]["status"] == "resolved"
    assert summary_mem["contact_flow_comparison"]["median_abs_diff_measurable_comb_w"] < 1e-3

    # Also verify disk-backed run_journal_shadow_replay with extended passport file
    j_path = tmp_path / "journal_ext.json"
    p_path = tmp_path / "passport_ext.json"
    j_path.write_text(json.dumps(j_neut), encoding="utf-8")
    p_path.write_text(json.dumps(p_ext), encoding="utf-8")
    summary_disk = run_journal_shadow_replay(
        j_path,
        p_path,
        tmp_path / "ext_disk",
        target_window_s=10.0,
    )
    assert summary_disk["channel_map"] == summary_mem["channel_map"]
    assert summary_disk["quarantined_tf_check_records"] == 37

    # 2. Strict additionalProperties: false MUST still reject unknown top-level & temperature keys
    p_junk_top = copy.deepcopy(p_ext)
    p_junk_top["unexpected_garbage_field"] = 123
    with pytest.raises(ContractError, match="additionalProperties"):
        run_journal_shadow_replay_objects(j_neut, p_junk_top, tmp_path / "junk_top")

    p_junk_temp = copy.deepcopy(p_ext)
    p_junk_temp["temperatures"]["Tf_bogus"] = "T3"
    with pytest.raises(ContractError, match="additionalProperties"):
        run_journal_shadow_replay_objects(j_neut, p_junk_temp, tmp_path / "junk_temp")

    # 3. Anti-leakage MUST still reject forbidden truth/private keys inside role extensions
    p_leak_ext = copy.deepcopy(p_ext)
    p_leak_ext["sensor_wiring"]["truth_channel"] = "T3"
    with pytest.raises(ContractError, match="private_or_truth_field"):
        run_journal_shadow_replay_objects(j_neut, p_leak_ext, tmp_path / "leak_ext")


def test_codex_p2_2_t_heater_alias_routes_ss304_to_node0_and_diagnostics(tmp_path: Path) -> None:
    """Codex P2-2: Explicit `H9 -> T_heater` alias attaches SS304 to Node0 and feeds Node0 diagnostics only."""
    j_neut, p_base, role_map = _build_cryodaq2_bundle(
        use_semantic_locations=False,
        poison_check_records=True,
        check_unit="V",
    )
    # Rename `T_heater` -> `H9` across journal channels, records, passport parts, and role_map
    j_h9 = copy.deepcopy(j_neut)
    j_h9["channels"]["H9"] = j_h9["channels"].pop("T_heater")
    for rec in j_h9["records"]:
        if rec["channel"] == "T_heater":
            rec["channel"] = "H9"

    p_h9 = copy.deepcopy(p_base)
    for part in p_h9["parts"]:
        if part["temperature_channel"] == "T_heater":
            part["temperature_channel"] = "H9"
    p_h9["parts"].append(
        {
            "id": "htr_ss_sleeve",
            "mass_kg": 0.020,
            "temperature_channel": "H9",
            "model": _nist_cp_model("ss304"),
            "source": "pytest",
        }
    )

    rm_h9 = {k: v for k, v in role_map.items() if k != "T_heater"}
    rm_h9["H9"] = "T_heater"

    summary = run_journal_shadow_replay_objects(
        j_h9,
        p_h9,
        tmp_path / "h9_out",
        target_window_s=10.0,
        channel_role_map=rm_h9,
    )
    assert summary["channel_map"]["H9"] == "T_heater"
    assert summary["ss304_node0_kg"] == pytest.approx(0.020)
    assert summary["effective_ss304_node0_kg"] == pytest.approx(0.020)
    assert summary["ss304_mass_by_zone"]["Tf_mid"] == pytest.approx(0.0485)
    assert "H9" not in summary["support_validation"]["required_channels"]
    assert summary["contact_flow_comparison"]["status"] == "resolved"
    assert summary["contact_flow_comparison"]["direct_measured_node0_windows"] >= 2
    assert summary["contact_flow_comparison"]["median_abs_diff_measurable_comb_w"] < 1e-3

    # Verify H9 records were NOT injected into ObservationLedger as extra estimator observations
    j_no_h9_count = sum(
        1
        for r in j_h9["records"]
        if r["channel"] in ("T1", "T2", "T3", "T4", "T5", "T_env")
    )
    # Ledger includes T1/T2/T3/T4/T5/T_env + reconstructed P_a/P_b (37 each), NOT H9 (37)
    assert summary["ledger_unique_conversions"] == j_no_h9_count + 2 * 37


def test_codex_p2_3_cli_long_inline_json_channel_role_map_no_enametoolong(tmp_path: Path) -> None:
    """Codex P2-3: Long >300-char inline JSON `--channel-role-map` parses via json.loads before Path.is_file()."""
    j_neut, p_neut, role_map = _build_cryodaq2_bundle(
        use_semantic_locations=False,
        poison_check_records=True,
        check_unit="V",
    )
    j_path = tmp_path / "journal_inline.json"
    p_path = tmp_path / "passport_inline.json"
    j_path.write_text(json.dumps(j_neut), encoding="utf-8")
    p_path.write_text(json.dumps(p_neut), encoding="utf-8")

    # Pretty-printed inline JSON guaranteed > 300 chars (> Linux 255-byte single path component limit)
    long_inline_json = json.dumps(role_map, indent=8)
    assert len(long_inline_json) > 300

    out_dir = tmp_path / "cli_long_inline_out"
    rc = replay_main(
        [
            "--journal",
            str(j_path),
            "--passport",
            str(p_path),
            "--channel-role-map",
            long_inline_json,
            "--target-window-s",
            "10.0",
            "--output",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "shadow_summary.json").read_text(encoding="utf-8"))
    assert summary["channel_map"]["T3"] == "Tf_top"
    assert summary["channel_map"]["T4"] == "Tf_mid"
    assert summary["channel_map"]["T5"] == "Tf_bot"
    assert summary["quarantined_tf_check_records"] == 37

    # Also verify >300-char malformed string raises clean ValueError (not OSError ENAMETOOLONG)
    bad_long_str = "{" + ("x" * 350)
    with pytest.raises(ValueError, match="invalid_channel_role_map_cli"):
        replay_main(
            [
                "--journal",
                str(j_path),
                "--passport",
                str(p_path),
                "--channel-role-map",
                bad_long_str,
                "--output",
                str(tmp_path / "cli_bad_long_out"),
            ]
        )

