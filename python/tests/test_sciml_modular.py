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

    # Omitted evidence must fail closed (NEVER return 'suitable')
    omitted = assess_inference_suitability(is_res={"is_valid": True})
    assert omitted["overall_status"] == "rejected"
    assert not omitted["computational_ok"]
    assert not omitted["identifiability_ok"]
    assert not omitted["metrological_ok"]
    assert "missing_map_result" in omitted["computational_reasons"]
    assert "missing_adapter_metadata" in omitted["identifiability_reasons"]
    assert "missing_ppc_diagnostics" in omitted["metrological_reasons"]

    # Bad NUTS with exact sample_preconditioned_nuts() key 'divergences' -> rejected even with good Rhat/ESS
    div_only_nuts = assess_inference_suitability(
        map_res=good_map,
        nuts_res={
            "max_rhat": 1.01,
            "min_ess_bulk": 400.0,
            "min_ess_tail": 350.0,
            "divergences": 2,
            "diagnostic_invalid_coords": [],
        },
        ppc_res=good_ppc,
        adapter_meta=good_meta,
    )
    assert div_only_nuts["overall_status"] == "rejected"
    assert "nuts_divergences:2" in div_only_nuts["computational_reasons"]

    # Bad NUTS (NaN R-hat / low ESS / divergences / invalid coords) -> rejected
    bad_nuts = assess_inference_suitability(
        map_res=good_map,
        nuts_res={
            "max_rhat": float("nan"),
            "min_ess_bulk": 50.0,
            "min_ess_tail": 40.0,
            "divergences": 2,
            "diagnostic_invalid_coords": ["alpha_0"],
        },
        ppc_res=good_ppc,
        adapter_meta=good_meta,
    )
    assert bad_nuts["overall_status"] == "rejected"
    assert len(bad_nuts["computational_reasons"]) >= 5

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


def test_r2_p1_3a_suitability_strict_profile_nan_equality_and_missing_fields():
    """Round-2 P1-3a: strict cae-thermal-vv profile default, NaN/missing fail-closed, boundary equality."""
    good_map = SimpleNamespace(converged=True, min_hessian_eig=1.5)
    good_meta = {
        "scale_identifiable": True,
        "n_usable_obs": 40,
        "pure_cooldown_zero_power": False,
        "screen_fallback_to_t1": False,
        "t1_fallback_to_t2": False,
    }
    good_ppc = {"ppc_rmse_p_value": 0.50, "max_abs_acf_lag1": 0.15}
    strict_nuts = {
        "max_rhat": 1.005,
        "min_ess_bulk": 520.0,
        "min_ess_tail": 480.0,
        "divergences": 0,
        "min_ebfmi": 0.75,
        "diagnostic_invalid_coords": [],
    }

    # 1) Strict profile passes when all strict cae-thermal-vv gates hold and records profile + thresholds
    ok = assess_inference_suitability(
        map_res=good_map, nuts_res=strict_nuts, ppc_res=good_ppc, adapter_meta=good_meta
    )
    assert ok["overall_status"] == "suitable"
    assert ok["profile"] == "strict"
    assert ok["thresholds"]["rhat_max_limit"] == pytest.approx(1.01)
    assert ok["thresholds"]["rhat_op"] == "<"
    assert ok["thresholds"]["ess_min_limit"] == pytest.approx(400.0)
    assert ok["thresholds"]["ess_op"] == ">"
    assert ok["thresholds"]["ebfmi_min_limit"] == pytest.approx(0.3)

    # 2) Exact Round-2 repro: max_abs_acf_lag1=NaN with rhat=1.04, ess=101, ppc_p=0.5 MUST NEVER be suitable!
    repro = assess_inference_suitability(
        map_res=good_map,
        nuts_res={
            "max_rhat": 1.04,
            "min_ess_bulk": 101.0,
            "min_ess_tail": 101.0,
            "divergences": 0,
            "min_ebfmi": 0.6,
            "diagnostic_invalid_coords": [],
        },
        ppc_res={"ppc_rmse_p_value": 0.50, "max_abs_acf_lag1": float("nan")},
        adapter_meta=good_meta,
    )
    assert repro["overall_status"] == "rejected"
    assert "max_abs_acf_lag1_nonfinite" in repro["metrological_reasons"]
    assert any("nuts_rhat_exceeds_limit" in r for r in repro["computational_reasons"])
    assert any("nuts_ess_bulk_below_limit" in r for r in repro["computational_reasons"])

    # Even under exploratory profile or with strict NUTS, NaN max_abs_acf_lag1 MUST downgrade to diagnostic_only
    nan_acf = assess_inference_suitability(
        map_res=good_map,
        nuts_res=strict_nuts,
        ppc_res={"ppc_rmse_p_value": 0.50, "max_abs_acf_lag1": float("nan")},
        adapter_meta=good_meta,
    )
    assert nan_acf["overall_status"] == "diagnostic_only"
    assert not nan_acf["metrological_ok"]
    assert "max_abs_acf_lag1_nonfinite" in nan_acf["metrological_reasons"]

    # Missing max_abs_acf_lag1 or ppc_rmse_p_value -> diagnostic_only
    missing_acf = assess_inference_suitability(
        map_res=good_map,
        nuts_res=strict_nuts,
        ppc_res={"ppc_rmse_p_value": 0.50},
        adapter_meta=good_meta,
    )
    assert missing_acf["overall_status"] == "diagnostic_only"
    assert "max_abs_acf_lag1_missing" in missing_acf["metrological_reasons"]

    # 3) Strict threshold equality MUST FAIL (rhat == 1.01, ess_bulk == 400, ess_tail == 400)
    eq_rhat = assess_inference_suitability(
        map_res=good_map,
        nuts_res={**strict_nuts, "max_rhat": 1.01},
        ppc_res=good_ppc,
        adapter_meta=good_meta,
    )
    assert eq_rhat["overall_status"] == "rejected"
    assert any("nuts_rhat_exceeds_limit" in r for r in eq_rhat["computational_reasons"])

    eq_ess_b = assess_inference_suitability(
        map_res=good_map,
        nuts_res={**strict_nuts, "min_ess_bulk": 400.0},
        ppc_res=good_ppc,
        adapter_meta=good_meta,
    )
    assert eq_ess_b["overall_status"] == "rejected"
    assert any("nuts_ess_bulk_below_limit" in r for r in eq_ess_b["computational_reasons"])

    eq_ess_t = assess_inference_suitability(
        map_res=good_map,
        nuts_res={**strict_nuts, "min_ess_tail": 400.0},
        ppc_res=good_ppc,
        adapter_meta=good_meta,
    )
    assert eq_ess_t["overall_status"] == "rejected"
    assert any("nuts_ess_tail_below_limit" in r for r in eq_ess_t["computational_reasons"])

    # 4) E-BFMI boundary (< 0.3 rejected, == 0.3 accepted, NaN/missing rejected)
    low_ebfmi = assess_inference_suitability(
        map_res=good_map,
        nuts_res={**strict_nuts, "min_ebfmi": 0.29},
        ppc_res=good_ppc,
        adapter_meta=good_meta,
    )
    assert low_ebfmi["overall_status"] == "rejected"
    assert any("nuts_ebfmi_below_limit" in r for r in low_ebfmi["computational_reasons"])

    eq_ebfmi = assess_inference_suitability(
        map_res=good_map,
        nuts_res={**strict_nuts, "min_ebfmi": 0.30},
        ppc_res=good_ppc,
        adapter_meta=good_meta,
    )
    assert eq_ebfmi["overall_status"] == "suitable"

    for bad_key in ("max_rhat", "min_ess_bulk", "min_ess_tail", "divergences", "min_ebfmi"):
        nuts_missing = {k: v for k, v in strict_nuts.items() if k != bad_key}
        res_m = assess_inference_suitability(
            map_res=good_map, nuts_res=nuts_missing, ppc_res=good_ppc, adapter_meta=good_meta
        )
        assert res_m["overall_status"] == "rejected", f"missing {bad_key} should reject"

        nuts_nan = {**strict_nuts, bad_key: float("nan")}
        res_n = assess_inference_suitability(
            map_res=good_map, nuts_res=nuts_nan, ppc_res=good_ppc, adapter_meta=good_meta
        )
        assert res_n["overall_status"] == "rejected", f"NaN {bad_key} should reject"

    # 5) Exploratory profile explicitly records looser bounds and still rejects NaN
    exp_ok = assess_inference_suitability(
        map_res=good_map,
        nuts_res={**strict_nuts, "max_rhat": 1.04, "min_ess_bulk": 150.0, "min_ess_tail": 150.0},
        ppc_res=good_ppc,
        adapter_meta=good_meta,
        profile="exploratory",
    )
    assert exp_ok["overall_status"] == "suitable"
    assert exp_ok["profile"] == "exploratory"
    assert exp_ok["thresholds"]["rhat_max_limit"] == pytest.approx(1.05)

    with pytest.raises(ValueError, match="unsupported suitability profile"):
        assess_inference_suitability(
            map_res=good_map, nuts_res=strict_nuts, ppc_res=good_ppc, adapter_meta=good_meta, profile="bogus"
        )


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

    def _write_case(
        case_dir: Path,
        tf_check_val: float,
        target_qty: str = "q_c",
        node_count: int = 4,
    ) -> tuple[Path, Path, Path]:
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
                "node_count": node_count,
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

    # Unsupported target_quantity ('Q_2') or node_count (!= 4) must fail closed before writing receipt
    j_q2, p_q2, c_q2 = _write_case(tmp_path / "bad_q2", tf_check_val=12.5, target_qty="Q_2")
    with pytest.raises(ContractError, match="target_quantity == 'q_c'"):
        run_sciml_offline(j_q2, p_q2, c_q2, output_dir=tmp_path / "out_q2", starts=1, is_draws=32)
    assert not (tmp_path / "out_q2" / "receipt.json").exists()

    j_n1, p_n1, c_n1 = _write_case(tmp_path / "bad_n1", tf_check_val=12.5, node_count=1)
    with pytest.raises(ContractError, match="node_count == 4"):
        run_sciml_offline(j_n1, p_n1, c_n1, output_dir=tmp_path / "out_n1", starts=1, is_draws=32)
    assert not (tmp_path / "out_n1" / "receipt.json").exists()

    # Two identical runs differing ONLY in held-out Tf_check (12.5 K vs 199.0 K) must give identical estimates
    j1, p1, c1 = _write_case(tmp_path / "run1", tf_check_val=12.5)
    j2, p2, c2 = _write_case(tmp_path / "run2", tf_check_val=199.0)
    r1 = run_sciml_offline(
        j1,
        p1,
        c1,
        output_dir=tmp_path / "out1",
        command=["python", "-m", "cvtl_v2.sciml", "journal.json", "passport.json"],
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
        command=["python", "-m", "cvtl_v2.sciml", "journal.json", "passport.json"],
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
    assert r1["effective_run_options"]["grid_step_s"] == 30.0
    assert r1["effective_run_options"]["compute_exact_hessian"] is False
    assert r1["effective_run_options"]["node_count"] == 4
    assert r1["command"].startswith("python -m cvtl_v2.sciml")


def test_sciml_offline_cli_handles_collapsed_zero_weights_without_crash(tmp_path: Path, monkeypatch):
    from cvtl_v2.sciml import cli as sciml_cli

    root = Path(__file__).resolve().parents[2]
    passport = load_passport(root / "docs/bench/c1-fixture-passport.template.json")
    for part, m in zip(passport["parts"], (0.118, 0.705, 0.152, 0.045, 0.025), strict=True):
        part["mass_kg"] = m
    passport["assembly_id"] = "C1_ZERO_W"
    passport["status"] = "owner_accepted"
    passport["branches"] = [
        {"id": "A", "voltage_channel": "U_A", "current_channel": "I_A", "current_sign": 1, "physical_boundary": "heater_sense"}
    ]
    passport["temperatures"]["screens"] = ["T_screen_1"]
    passport["start_s"], passport["end_s"] = 0.0, 120.0
    ts = np.arange(0.0, 121.0, 30.0)
    channels = {
        ch: {"unit": "K", "location": ch, "reconstruction": "linear", "aperture_model": "point", "max_gap_s": 60.0}
        for ch in ("T1", "T2", "T_screen_1", "Tf_hot", "Tf_mid", "Tf_tail")
    }
    channels["U_A"] = {"unit": "V", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 60.0}
    channels["I_A"] = {"unit": "A", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 60.0}
    records = [
        {
            "channel": ch,
            "t_s": float(t),
            "value": float(val),
            "quality": "good",
            "aperture_start_s": float(t),
            "aperture_end_s": float(t),
            "available_at_s": float(t),
        }
        for t in ts
        for ch, val in (("T1", 32.0), ("T2", 12.0), ("T_screen_1", 32.0), ("Tf_hot", 12.6), ("Tf_mid", 12.5), ("Tf_tail", 12.45), ("U_A", 2.0), ("I_A", 0.5))
    ]
    journal = {
        "schema_version": 1,
        "run_id": "zero-w-run",
        "assembly_id": "C1_ZERO_W",
        "origin": {"kind": "external"},
        "snapshot": {"assembly": "C1", "scheme": "s", "calibration": {"aperture": "point"}, "software": "v1", "clock": "s"},
        "channels": channels,
        "records": records,
        "commands": [],
    }
    j_path, p_path = tmp_path / "journal.json", tmp_path / "passport.json"
    j_bytes = json.dumps(journal).encode("utf-8")
    p_bytes = json.dumps(passport).encode("utf-8")
    j_path.write_bytes(j_bytes)
    p_path.write_bytes(p_bytes)
    cfg = {
        "schema_version": 1,
        "target_quantity": "q_c",
        "model": {
            "node_count": 4,
            "boundary_mode": "stage2_boundary",
            "parameters": {"white_sd_k": 0.015, "corr_sd_k": 0.020, "tau_s": 25.0},
            "spline_nodes": [4.0, 15.0, 60.0, 300.0],
        },
        "noise_model": "ar1",
        "windows": {"lengths_s": [60.0], "step_s": 60.0},
        "seed": 3,
        "holdout_policy": {"exclude_holdout_sections": True, "exclude_c2": True},
        "journal_ref": {"path": "journal.json", "sha256": hashlib.sha256(j_bytes).hexdigest()},
        "passport_ref": {"path": "passport.json", "sha256": hashlib.sha256(p_bytes).hexdigest()},
    }
    c_path = tmp_path / "inference-config.yaml"
    c_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    fake_map = SimpleNamespace(
        position=np.zeros(22),
        cholesky=np.eye(22),
        converged=False,
        log_prob=float("-inf"),
        gradient_norm=float("nan"),
        newton_decrement=float("nan"),
        min_hessian_eig=float("nan"),
        n_distinct_modes=1,
    )
    monkeypatch.setattr(sciml_cli, "fit_map_laplace_v2", lambda *a, **kw: fake_map)
    monkeypatch.setattr(
        sciml_cli,
        "laplace_student_t_is",
        lambda *a, **kw: {
            "samples": np.zeros((4, 22)),
            "weights": np.zeros(4),
            "pareto_k": float("inf"),
            "vehtari_khat_limit": 0.7,
            "ess": 0.0,
            "is_valid": False,
            "invalid_reasons": ["all_log_weights_nonfinite"],
        },
    )
    out_dir = tmp_path / "out_collapsed"
    rep = run_sciml_offline(j_path, p_path, c_path, output_dir=out_dir, grid_step_s=30.0, starts=1, is_draws=4)
    assert (out_dir / "receipt.json").exists()
    assert (out_dir / "sciml_report.json").exists()
    assert rep["suitability"]["overall_status"] == "rejected"
    assert rep["omitted_reason"] == "collapsed_posterior_zero_weights"
    assert rep["windows"] == []
    assert rep["ppc_summary"] is None
    # Verify persisted JSON is strictly valid RFC-8259 JSON (no NaN/Inf tokens)
    parsed = json.loads((out_dir / "sciml_report.json").read_text(encoding="utf-8"))
    assert parsed["suitability"]["overall_status"] == "rejected"


def test_resample_forcing_antialiased_gm_ripple_and_linear_ramp():
    from cvtl_v2.sciml.adapter import (
        _resample_forcing_antialiased,
        from_journal_and_passport,
    )

    # Target 10 s grid including endpoints and non-uniform pulse-edge knots
    times = np.unique(np.r_[np.arange(0.0, 200.1, 10.0), 62.3, 62.5])

    for fs in (4.0, 10.0):
        raw_t = np.arange(0.0, 200.0 + 1e-9, 1.0 / fs)

        # 1. Astra Ultra 2.5 counterexample: 35 mK 1.00 Hz GM ripple -> naive interp gives +35 mK DC bias
        raw_1hz_cos = 5.0 + 0.035 * np.cos(2.0 * np.pi * 1.00 * raw_t)
        naive_1hz = np.interp(np.arange(0.0, 200.1, 10.0), raw_t, raw_1hz_cos)
        assert float(np.mean(naive_1hz) - 5.0) == pytest.approx(0.035, abs=1e-9)

        est_1hz_cos = _resample_forcing_antialiased(times, raw_t, raw_1hz_cos)
        assert float(np.max(np.abs(est_1hz_cos - 5.0))) < 1.0e-3

        raw_1hz_sin = 5.0 + 0.035 * np.sin(2.0 * np.pi * 1.00 * raw_t)
        est_1hz_sin = _resample_forcing_antialiased(times, raw_t, raw_1hz_sin)
        assert float(np.max(np.abs(est_1hz_sin - 5.0))) < 1.0e-3

        # 2. Near-integer 1.01 Hz 35 mK ripple -> no fake 100 s oscillation
        for fn in (np.cos, np.sin):
            raw_101 = 5.0 + 0.035 * fn(2.0 * np.pi * 1.01 * raw_t)
            est_101 = _resample_forcing_antialiased(times, raw_t, raw_101)
            assert float(np.max(np.abs(est_101 - 5.0))) < 2.0e-3

        # 3. Pure linear ramp (exact to < 1e-12 K even at endpoints and asymmetric step knots)
        raw_ramp = 30.0 - 0.05 * raw_t
        est_ramp = _resample_forcing_antialiased(times, raw_t, raw_ramp)
        assert float(np.max(np.abs(est_ramp - (30.0 - 0.05 * times)))) < 1e-12

    # 4. Coarse raw data falls back cleanly to exact np.interp
    coarse_t = np.arange(0.0, 200.1, 10.0)
    coarse_y = 4.5 + 6.0 * np.exp(-coarse_t / 40.0)
    assert np.array_equal(
        _resample_forcing_antialiased(times, coarse_t, coarse_y),
        np.interp(times, coarse_t, coarse_y),
    )

    # 4b. Endpoint aperture MUST NOT reach outside validated [a_s, b_s] across an unchecked gap
    sub_times = np.arange(100.0, 200.1, 10.0)
    raw_with_out_of_domain = np.concatenate(([0.0], np.arange(100.0, 200.0 + 1e-9, 0.25), [300.0]))
    val_with_out_of_domain = np.concatenate(([100.0], np.full(401, 5.0), [100.0]))
    est_sub = _resample_forcing_antialiased(sub_times, raw_with_out_of_domain, val_with_out_of_domain)
    assert float(np.max(np.abs(est_sub - 5.0))) < 1e-12

    # 5. End-to-end adapter check with 4 Hz GM ripple on T2
    root = Path(__file__).resolve().parents[2]
    passport = load_passport(root / "docs/bench/c1-fixture-passport.template.json")
    for part, m in zip(passport["parts"], (0.118, 0.705, 0.152, 0.045, 0.025), strict=True):
        part["mass_kg"] = m
    passport["assembly_id"] = "C1_ANTIALIAS"
    passport["status"] = "owner_accepted"
    passport["branches"] = [
        {"id": "A", "voltage_channel": "U_A", "current_channel": "I_A", "current_sign": 1, "physical_boundary": "heater_sense"}
    ]
    passport["temperatures"]["screens"] = ["T_screen_1"]
    passport["start_s"], passport["end_s"] = 0.0, 120.0
    ts_fast = np.arange(0.0, 120.0 + 1e-9, 0.25)
    ts_slow = np.arange(0.0, 120.0 + 1e-9, 10.0)
    channels = {
        ch: {"unit": "K", "location": ch, "reconstruction": "linear", "aperture_model": "point", "max_gap_s": 20.0}
        for ch in ("T1", "T2", "T_screen_1", "Tf_hot", "Tf_mid", "Tf_tail")
    }
    channels["U_A"] = {"unit": "V", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 20.0}
    channels["I_A"] = {"unit": "A", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 20.0}
    records = [
        {
            "channel": "T2",
            "t_s": float(t),
            "value": float(5.0 + 0.035 * np.cos(2.0 * np.pi * 1.00 * t)),
            "quality": "good",
            "aperture_start_s": float(t),
            "aperture_end_s": float(t),
            "available_at_s": float(t),
        }
        for t in ts_fast
    ]
    records.extend(
        {
            "channel": ch,
            "t_s": float(t),
            "value": float(val),
            "quality": "good",
            "aperture_start_s": float(t),
            "aperture_end_s": float(t),
            "available_at_s": float(t),
        }
        for t in ts_slow
        for ch, val in (("T1", 32.0), ("T_screen_1", 32.0), ("Tf_hot", 5.6), ("Tf_mid", 5.5), ("Tf_tail", 5.45), ("U_A", 2.0), ("I_A", 0.5))
    )
    journal = {
        "schema_version": 1,
        "run_id": "antialias-run",
        "assembly_id": "C1_ANTIALIAS",
        "origin": {"kind": "external"},
        "snapshot": {"assembly": "C1", "scheme": "s", "calibration": {"aperture": "point"}, "software": "v1", "clock": "s"},
        "channels": channels,
        "records": records,
        "commands": [],
    }
    model, _, _, _ = from_journal_and_passport(
        journal, passport, grid_step_s=10.0, window_lengths_s=(60.0,), window_step_s=60.0
    )
    assert float(np.max(np.abs(model.forcing[:, 0] - 5.0))) < 1.0e-3


def test_posterior_sbc_computes_physical_theta_ranks_not_whitened_z(monkeypatch):
    import jax.numpy as jnp

    from cvtl_v2.sciml import diagnostics as sciml_diag

    # Exact Astra Ultra 2.6 counterexample: theta_2 = 0.9 * z_1 + sqrt(0.19) * z_2
    # With z* = (0, 0) and draws (-10, 1), (-9, 2):
    #   z_2 rank == 0.0 (both 1, 2 > 0)
    #   theta_2 rank == 1.0 (both -9 + sqrt(0.19) and -8.1 + 2*sqrt(0.19) < 0)
    chol = np.array([[1.0, 0.0], [0.9, float(np.sqrt(0.19))]], dtype=float)
    theta0 = np.array([0.0, 0.0], dtype=float)

    class _CorrelatedPriorModel:
        dimension = 2
        parameter_names = ("beta_1", "beta_2")

        def theta(self, z):
            return jnp.asarray(theta0) + jnp.asarray(chol) @ z

        def log_likelihood(self, z, obs, mask):
            return -0.5 * jnp.sum(z**2)

        def targets(self, z):
            return jnp.array([[0.0, z[0]], [0.0, z[1]]], dtype=jnp.float64)

    model = _CorrelatedPriorModel()
    mask = np.ones((2, 1), dtype=bool)
    y_obs = np.zeros((2, 1), dtype=float)
    z_pool = np.array([[0.0, 0.0]], dtype=float)

    monkeypatch.setattr(sciml_diag, "_simulate_ar1_obs", lambda m, z, mk, rng: np.zeros((2, 1), dtype=float))
    monkeypatch.setattr(
        sciml_diag,
        "fit_map_laplace_v2",
        lambda *a, **kw: SimpleNamespace(converged=True),
    )

    # Rep 0: exact Astra Ultra counterexample (r_theta[1] = 1.0, r_z[1] = 0.0)
    # Rep 1: z_samples give r_z[1] = 0.0 (outside 90% CI) while r_theta[1] = 0.5 (inside 90% CI)
    rep_draws = [
        (np.array([[-10.0, 1.0], [-9.0, 2.0]], dtype=float), np.array([0.5, 0.5], dtype=float)),
        (np.array([[-10.0, 1.0], [10.0, 2.0]], dtype=float), np.array([0.5, 0.5], dtype=float)),
    ]
    call_idx = {"i": 0}

    def _fake_is(*args, **kwargs):
        samples, weights = rep_draws[call_idx["i"]]
        call_idx["i"] += 1
        return {
            "samples": samples,
            "weights": weights,
            "pareto_k": 0.2,
            "ess": 200.0,
            "is_valid": True,
            "invalid_reasons": [],
        }

    monkeypatch.setattr(sciml_diag, "laplace_student_t_is", _fake_is)
    monkeypatch.setattr(
        sciml_diag,
        "evaluate_targets_batch",
        lambda m, zs: np.zeros((len(zs), 2, 2), dtype=float),
    )

    sbc = sciml_diag.posterior_sbc(
        model,
        z_pool,
        mask,
        observations_obs=y_obs,
        n_reps=2,
        is_draws=2,
        seed=0,
    )

    # Rep 0: exact counterexample verification
    assert sbc["ranks_param"][0][0] == pytest.approx(1.0)
    assert sbc["ranks_param"][0][1] == pytest.approx(1.0)
    assert sbc["ranks_z"][0][0] == pytest.approx(1.0)
    assert sbc["ranks_z"][0][1] == pytest.approx(0.0)

    # Rep 1: theta_2 draws are [-9 + sqrt(0.19) < 0, +9 + 2*sqrt(0.19) > 0] -> r_theta[1] = 0.5 (covered)
    # while z_2 draws are [1, 2] > 0 -> r_z[1] = 0.0 (uncovered)
    assert sbc["ranks_param"][1][1] == pytest.approx(0.5)
    assert sbc["ranks_z"][1][1] == pytest.approx(0.0)
    assert sbc["param_cov90_by_name"] == {"beta_1": pytest.approx(0.5), "beta_2": pytest.approx(0.5)}
    assert sbc["z_cov90_by_index"] == {"z_0": pytest.approx(0.5), "z_1": pytest.approx(0.0)}
    assert sbc["param_cov90_mean"] == pytest.approx(0.5)
    assert sbc["z_cov90_mean"] == pytest.approx(0.25)

    # Valid-only mirrors physical theta and whitened z keys cleanly
    vo = sbc["valid_only"]
    assert vo["n_valid_reps"] == 2
    assert vo["ranks_param"] == sbc["ranks_param"]
    assert vo["ranks_z"] == sbc["ranks_z"]
    assert vo["param_cov90_by_name"] == sbc["param_cov90_by_name"]
    assert vo["z_cov90_by_index"] == sbc["z_cov90_by_index"]


def test_sciml_default_is_draws_budget_is_2048(monkeypatch):
    import inspect

    from cvtl_v2.sciml import cli as sciml_cli
    from cvtl_v2.sciml.cli import run_sciml_offline
    from cvtl_v2.sciml.diagnostics import posterior_sbc, prior_sensitivity_audit
    from cvtl_v2.sciml.inference import laplace_student_t_is

    assert inspect.signature(run_sciml_offline).parameters["is_draws"].default == 2048
    assert inspect.signature(laplace_student_t_is).parameters["draws"].default == 2048
    assert inspect.signature(posterior_sbc).parameters["is_draws"].default == 2048
    assert inspect.signature(prior_sensitivity_audit).parameters["is_draws"].default == 2048

    captured = {}

    def _fake_run(*args, **kwargs):
        captured["is_draws"] = kwargs["is_draws"]
        return {"suitability": {"overall_status": "accepted"}, "windows": []}

    monkeypatch.setattr(sciml_cli, "run_sciml_offline", _fake_run)
    rc = sciml_cli.main(["j.json", "p.json", "--config", "c.yaml", "--output", "out"])
    assert rc == 0
    assert captured["is_draws"] == 2048
