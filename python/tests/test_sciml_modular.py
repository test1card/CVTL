"""Tests for modular cvtl_v2.sciml architecture, suitability gate, and offline CLI receipts."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from cvtl_v2 import bayes_v2, sciml
from cvtl_v2.contracts import ContractError, load_passport
from cvtl_v2.sciml import assess_inference_suitability, run_sciml_offline


def test_facade_reexports_match_modular_package_identity():
    for name in sciml.__all__:
        assert getattr(bayes_v2, name) is getattr(sciml, name), f"Facade drift on {name}"


def test_assess_inference_suitability_separates_comp_ident_and_metrology():
    good_map = SimpleNamespace(converged=True, min_hessian_eig=1.5)
    good_is = {"is_valid": True, "invalid_reasons": []}
    good_meta = {
        "scale_identifiable": True,
        "n_usable_obs": 40,
        "pure_cooldown_zero_power": False,
        "screen_fallback_to_t1": False,
        "t1_fallback_to_t2": False,
    }
    good_ppc = {"ppc_rmse_p_value": 0.48, "max_abs_acf_lag1": 0.15}

    ok = assess_inference_suitability(
        map_res=good_map, is_res=good_is, ppc_res=good_ppc, adapter_meta=good_meta
    )
    assert ok["overall_status"] == "suitable"
    assert ok["computational_ok"] and ok["identifiability_ok"] and ok["metrological_ok"]

    # Invalid PSIS-IS -> rejected (fail-closed)
    bad_is = assess_inference_suitability(
        map_res=good_map,
        is_res={"is_valid": False, "invalid_reasons": ["pareto_k>=0.7"]},
        ppc_res=good_ppc,
        adapter_meta=good_meta,
    )
    assert bad_is["overall_status"] == "rejected"
    assert not bad_is["computational_ok"]
    assert any("psis_is_invalid" in r for r in bad_is["computational_reasons"])

    # Bad NUTS (NaN R-hat / divergences) -> rejected
    bad_nuts = assess_inference_suitability(
        map_res=good_map,
        nuts_res={
            "max_rhat": float("nan"),
            "min_ess_bulk": 50.0,
            "min_ess_tail": 40.0,
            "n_divergences": 2,
            "diagnostic_invalid_coords": [0],
        },
        ppc_res=good_ppc,
        adapter_meta=good_meta,
    )
    assert bad_nuts["overall_status"] == "rejected"
    assert len(bad_nuts["computational_reasons"]) >= 4

    # Pure cooldown / unidentifiable scale -> diagnostic_only (NOT suitable)
    unident = assess_inference_suitability(
        map_res=good_map,
        is_res=good_is,
        ppc_res=good_ppc,
        adapter_meta={**good_meta, "scale_identifiable": False, "pure_cooldown_zero_power": True},
    )
    assert unident["overall_status"] == "diagnostic_only"
    assert unident["computational_ok"] and not unident["identifiability_ok"]

    # Extreme PPC p-value or strong autocorrelation -> diagnostic_only
    bad_ppc = assess_inference_suitability(
        map_res=good_map,
        is_res=good_is,
        ppc_res={"ppc_rmse_p_value": 0.005, "max_abs_acf_lag1": 0.75},
        adapter_meta=good_meta,
    )
    assert bad_ppc["overall_status"] == "diagnostic_only"
    assert not bad_ppc["metrological_ok"]


def test_sciml_offline_cli_receipt_boundary_gate_and_tf_check_invariance(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    passport = load_passport(root / "docs/bench/c1-fixture-passport.template.json")
    masses = {
        "cu_hot_zone": 0.118,
        "cu_mid_zone": 0.705,
        "cu_tail_zone": 0.152,
        "ss_fasteners": 0.045,
        "heaters_body": 0.025,
    }
    for part in passport["parts"]:
        part["mass_kg"] = masses[part["id"]]
    passport["assembly_id"] = "C1_CLI_TEST"
    passport["status"] = "owner_accepted"
    passport["branches"] = [
        {
            "id": "A",
            "voltage_channel": "U_A",
            "current_channel": "I_A",
            "current_sign": 1,
            "physical_boundary": "heater_sense",
        }
    ]
    passport["temperatures"]["screens"] = ["T_screen_1"]
    passport["start_s"], passport["end_s"] = 0.0, 180.0

    def _write_case(case_dir: Path, tf_check_val: float, target_qty: str = "q_c") -> tuple[Path, Path, Path]:
        case_dir.mkdir(parents=True, exist_ok=True)
        ts = np.arange(0.0, 181.0, 10.0)
        channels = {
            ch: {"unit": "K", "location": ch, "reconstruction": "linear", "aperture_model": "point", "max_gap_s": 30.0}
            for ch in ("T1", "T2", "T_screen_1", "Tf_hot", "Tf_mid", "Tf_tail", "Tf_check")
        }
        channels["U_A"] = {"unit": "V", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 30.0}
        channels["I_A"] = {"unit": "A", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 30.0}
        records = []
        for t in ts:
            tf = float(t)
            for ch, val in (
                ("T1", 32.0),
                ("T2", 12.0),
                ("T_screen_1", 32.0),
                ("Tf_hot", 12.6),
                ("Tf_mid", 12.5),
                ("Tf_tail", 12.45),
                ("Tf_check", tf_check_val),
                ("U_A", 5.0),
                ("I_A", 1.0),
            ):
                records.append(
                    {
                        "channel": ch,
                        "t_s": tf,
                        "value": float(val),
                        "quality": "good",
                        "aperture_start_s": tf,
                        "aperture_end_s": tf,
                        "available_at_s": tf,
                    }
                )
        journal = {
            "schema_version": 1,
            "run_id": "cli-test-run",
            "assembly_id": "C1_CLI_TEST",
            "origin": {"kind": "external"},
            "snapshot": {
                "assembly": "C1",
                "scheme": "s",
                "calibration": {"aperture": "point"},
                "software": "v1",
                "clock": "s",
            },
            "channels": channels,
            "records": records,
            "commands": [],
        }
        j_path = case_dir / "journal.json"
        p_path = case_dir / "passport.json"
        j_bytes = json.dumps(journal, indent=2).encode("utf-8")
        p_bytes = json.dumps(copy.deepcopy(passport), indent=2).encode("utf-8")
        j_path.write_bytes(j_bytes)
        p_path.write_bytes(p_bytes)
        cfg = {
            "schema_version": 1,
            "target_quantity": target_qty,
            "model": {
                "node_count": 4,
                "boundary_mode": "stage2_boundary",
                "parameters": {"white_sd_k": 0.015, "corr_sd_k": 0.020, "tau_s": 25.0},
                "spline_nodes": [4.0, 15.0, 60.0, 300.0],
            },
            "noise_model": "ar1",
            "windows": {"lengths_s": [60.0], "step_s": 60.0},
            "seed": 7,
            "holdout_policy": {"exclude_holdout_sections": True, "exclude_c2": True},
            "journal_ref": {"path": "journal.json", "sha256": hashlib.sha256(j_bytes).hexdigest()},
            "passport_ref": {"path": "passport.json", "sha256": hashlib.sha256(p_bytes).hexdigest()},
        }
        c_path = case_dir / "inference-config.yaml"
        c_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return j_path, p_path, c_path

    # Unsupported target_quantity ('Q_2') must fail closed
    j_q2, p_q2, c_q2 = _write_case(tmp_path / "bad_q2", tf_check_val=12.5, target_qty="Q_2")
    with pytest.raises(ContractError, match="target_quantity == 'q_c'"):
        run_sciml_offline(j_q2, p_q2, c_q2, output_dir=tmp_path / "out_q2", starts=1, is_draws=32)

    # Two identical runs differing ONLY in held-out Tf_check (12.5 K vs 199.0 K) must give identical estimates
    j1, p1, c1 = _write_case(tmp_path / "run1", tf_check_val=12.5)
    j2, p2, c2 = _write_case(tmp_path / "run2", tf_check_val=199.0)
    r1 = run_sciml_offline(
        j1,
        p1,
        c1,
        output_dir=tmp_path / "out1",
        grid_step_s=30.0,
        starts=1,
        lbfgs_maxiter=15,
        newton_steps=0,
        compute_exact_hessian=False,
        is_draws=32,
    )
    r2 = run_sciml_offline(
        j2,
        p2,
        c2,
        output_dir=tmp_path / "out2",
        grid_step_s=30.0,
        starts=1,
        lbfgs_maxiter=15,
        newton_steps=0,
        compute_exact_hessian=False,
        is_draws=32,
    )

    assert (tmp_path / "out1" / "receipt.json").exists()
    assert (tmp_path / "out1" / "sciml_report.json").exists()
    assert r1["windows"] == r2["windows"]
    assert r1["map_summary"] == r2["map_summary"]
    assert "Tf_check" not in r1["adapter_meta"]["sensor_names"]
