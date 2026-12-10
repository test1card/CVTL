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
    assert sbc["khat_threshold"] == pytest.approx(sciml_diag.vehtari_khat_threshold(2))
    assert all("khat_threshold" in row for row in sbc["replicate_status"])
    assert sbc["cdf_diagnostic_meta"]["estimator"] == "importance_weighted_empirical_cdf"
    assert sbc["cdf_diagnostic_meta"]["conditional_on_valid_is"] is False
    assert sbc["cdf_diagnostic_meta"]["talts_exact_finite_sample_ranks"] is False
    assert sbc["weighted_ecdf_log_prior"] == pytest.approx([1.0, 1.0])
    assert sbc["log_prior_weighted_ecdf_cov90"] == pytest.approx(0.0)
    assert vo["conditional_on_valid_is"] is True
    assert vo["cdf_diagnostic_meta"]["conditional_on_valid_is"] is True
    assert vo["weighted_ecdf_log_prior"] == pytest.approx([1.0, 1.0])
    assert vo["log_prior_weighted_ecdf_cov90"] == pytest.approx(0.0)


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
        captured["auto_escalate_nuts"] = kwargs["auto_escalate_nuts"]
        captured["unshielded_ambient_k"] = kwargs["unshielded_ambient_k"]
        return {"suitability": {"overall_status": "accepted"}, "windows": []}

    monkeypatch.setattr(sciml_cli, "run_sciml_offline", _fake_run)
    rc = sciml_cli.main(["j.json", "p.json", "--config", "c.yaml", "--output", "out"])
    assert rc == 0
    assert captured["is_draws"] == 2048
    assert captured["auto_escalate_nuts"] is False
    assert captured["unshielded_ambient_k"] is None


def _make_c1_fixture_files(
    tmp_path: Path,
    *,
    assembly_id: str,
    screens: list[str],
    t1_val: float = 45.0,
) -> tuple[dict, dict, Path, Path, Path]:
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
    passport["assembly_id"] = assembly_id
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
    passport["temperatures"]["screens"] = list(screens)
    passport["start_s"], passport["end_s"] = 0.0, 120.0

    ts = np.arange(0.0, 121.0, 20.0)
    ch_names = ["T1", "T2", "Tf_hot", "Tf_mid", "Tf_tail", *screens]
    channels = {
        ch: {"unit": "K", "location": ch, "reconstruction": "linear", "aperture_model": "point", "max_gap_s": 40.0}
        for ch in ch_names
    }
    channels["U_A"] = {"unit": "V", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 40.0}
    channels["I_A"] = {"unit": "A", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 40.0}
    base_vals = [
        ("T1", t1_val),
        ("T2", 4.5),
        ("Tf_hot", 5.5),
        ("Tf_mid", 5.2),
        ("Tf_tail", 5.1),
        ("U_A", 2.0),
        ("I_A", 0.5),
        *[(s, 32.0) for s in screens],
    ]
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
        for ch, val in base_vals
    ]
    journal = {
        "schema_version": 1,
        "run_id": f"run-{assembly_id}",
        "assembly_id": assembly_id,
        "origin": {"kind": "external"},
        "snapshot": {"assembly": "C1", "scheme": "s", "calibration": {"aperture": "point"}, "software": "v1", "clock": "s"},
        "channels": channels,
        "records": records,
        "commands": [],
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    j_path = tmp_path / "journal.json"
    p_path = tmp_path / "passport.json"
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
        "seed": 11,
        "holdout_policy": {"exclude_holdout_sections": True, "exclude_c2": True},
        "journal_ref": {"path": "journal.json", "sha256": hashlib.sha256(j_bytes).hexdigest()},
        "passport_ref": {"path": "passport.json", "sha256": hashlib.sha256(p_bytes).hexdigest()},
    }
    c_path = tmp_path / "inference-config.yaml"
    c_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return journal, passport, j_path, p_path, c_path


def test_unshielded_ambient_300k_screen_and_legacy_t1_fallback(tmp_path: Path):
    import jax.numpy as jnp

    from cvtl_v2.sciml.adapter import from_journal_and_passport

    # 1. Explicit unshielded ambient 300 K resolves T_screen = 300.0 K (NOT T1 = 45 K)
    journal, passport, j_path, p_path, c_path = _make_c1_fixture_files(
        tmp_path / "unshielded", assembly_id="C1_UNSHIELDED", screens=[], t1_val=45.0
    )
    m_300, _, _, meta_300 = from_journal_and_passport(
        journal,
        passport,
        grid_step_s=20.0,
        window_lengths_s=(60.0,),
        window_step_s=60.0,
        unshielded_ambient_k=300.0,
    )
    assert np.allclose(m_300.forcing[:, 1], 300.0)
    assert meta_300["screen_fallback_to_t1"] is False
    assert meta_300["screen_mode"] == "unshielded_ambient"
    assert meta_300["unshielded_ambient_k"] == pytest.approx(300.0)
    run_300 = m_300.forward(jnp.zeros(m_300.dimension))
    assert bool(run_300.ok)
    h_300 = np.asarray(run_300.states_j, dtype=float)
    dh_300 = h_300 - h_300[0]
    closure_res_w = np.max(np.abs(dh_300[:, :4].sum(axis=1) - dh_300[:, 4] - dh_300[:, 5] + dh_300[:, 6])) / 120.0
    assert closure_res_w < 1e-6

    # 2. Legacy no-screens fallback without unshielded_ambient_k still uses T1 and flags fallback
    m_leg, _, _, meta_leg = from_journal_and_passport(
        journal,
        passport,
        grid_step_s=20.0,
        window_lengths_s=(60.0,),
        window_step_s=60.0,
    )
    assert np.allclose(m_leg.forcing[:, 1], 45.0)
    assert meta_leg["screen_fallback_to_t1"] is True
    assert meta_leg["screen_mode"] == "t1_fallback"
    assert meta_leg["unshielded_ambient_k"] is None
    run_leg = m_leg.forward(jnp.zeros(m_leg.dimension))
    assert bool(run_leg.ok)
    # 300 K ambient boundary adds substantial radiative background energy compared to 45 K T1 fallback
    bg_energy_300 = float(run_300.states_j[-1, 5])
    bg_energy_45 = float(run_leg.states_j[-1, 5])
    assert bg_energy_300 - bg_energy_45 > 80.0

    # 3. Reject conflicting unshielded_ambient_k with declared screens or out-of-range values
    for bad_ambient in (1.5, 400.0, float("nan")):
        with pytest.raises(ContractError, match="unshielded_ambient_k"):
            from_journal_and_passport(journal, passport, unshielded_ambient_k=bad_ambient)

    j_sh, p_sh, _, _, _ = _make_c1_fixture_files(
        tmp_path / "shielded", assembly_id="C1_SHIELDED", screens=["T_screen_1"], t1_val=45.0
    )
    with pytest.raises(ContractError, match="unshielded_ambient_k cannot be set"):
        from_journal_and_passport(j_sh, p_sh, unshielded_ambient_k=300.0)

    # 4. Offline CLI propagates unshielded_ambient_k into metadata and fails closed on smoke budget
    rep = run_sciml_offline(
        j_path,
        p_path,
        c_path,
        output_dir=tmp_path / "out_unshielded",
        grid_step_s=30.0,
        starts=1,
        lbfgs_maxiter=10,
        newton_steps=0,
        compute_exact_hessian=False,
        is_draws=16,
        unshielded_ambient_k=300.0,
    )
    assert rep["adapter_meta"]["screen_mode"] == "unshielded_ambient"
    assert rep["adapter_meta"]["unshielded_ambient_k"] == pytest.approx(300.0)
    assert rep["adapter_meta"]["screen_fallback_to_t1"] is False
    assert rep["adapter_meta"]["eta_min"] == pytest.approx(0.95)
    assert rep["effective_run_options"]["unshielded_ambient_k"] == pytest.approx(300.0)
    assert rep["package_versions"]["jax"] is not None
    # Intentionally tiny smoke-test budget (1 start, 10 L-BFGS steps, 16 IS draws) must fail closed
    assert rep["suitability"]["overall_status"] == "rejected"
    assert rep["suitability"]["computational_ok"] is False
    assert "screen_temperature_fallback_to_t1" not in rep["suitability"]["metrological_reasons"]


def test_physical_beta_prior_and_eta_min_defaults(tmp_path: Path):
    from cvtl_v2.sciml import prior_predictive_check
    from cvtl_v2.sciml.adapter import from_journal_and_passport

    journal, passport, _, _, _ = _make_c1_fixture_files(
        tmp_path / "priors", assembly_id="C1_PRIORS", screens=[], t1_val=45.0
    )
    model, _, _, meta = from_journal_and_passport(
        journal,
        passport,
        grid_step_s=20.0,
        window_lengths_s=(60.0,),
        window_step_s=60.0,
        unshielded_ambient_k=300.0,
    )
    assert model.eta_min == pytest.approx(0.95)
    assert meta["eta_min"] == pytest.approx(0.95)
    assert meta["beta_prior_kind"] == "weakly_informative_engineering_gp_log_conductance"
    assert meta["beta_prior_sd"] == pytest.approx(1.05)
    assert meta["beta_prior_monotonic_per_draw"] is False
    assert "does not establish a single universal" in meta["beta_prior_note"]

    k = len(model.knots_k)
    gc_knots = np.exp(model.theta0[k : 2 * k])
    assert float(gc_knots[0]) == pytest.approx(0.25, rel=1e-3)
    assert float(gc_knots[-1] / gc_knots[0]) >= 80.0
    assert np.all(np.diff(gc_knots) > 0.0)

    ppc = prior_predictive_check(model, draws=16, seed=0)
    assert ppc["valid_fraction"] >= 0.75


def test_vehtari_khat_threshold_and_is_validity_uses_finite_sample_limit(monkeypatch):
    import math

    import jax.numpy as jnp

    from cvtl_v2.sciml import diagnostics as sciml_diag
    from cvtl_v2.sciml import inference as sciml_inf

    assert sciml_diag.vehtari_khat_threshold is sciml_inf.vehtari_khat_threshold
    assert sciml_diag.vehtari_khat_threshold(10) == pytest.approx(0.0)
    assert sciml_diag.vehtari_khat_threshold(512) == pytest.approx(1.0 - 1.0 / math.log10(512.0), abs=1e-6)
    assert sciml_diag.vehtari_khat_threshold(2048) == pytest.approx(1.0 - 1.0 / math.log10(2048.0), abs=1e-6)
    assert sciml_diag.vehtari_khat_threshold(10_000) == pytest.approx(0.7)

    class _DummyModel:
        dimension = 2

        def log_posterior(self, z, obs, mask, prior_power=1.0):
            return -0.5 * jnp.sum(z**2)

    fit = sciml_inf.MapLaplaceV2(
        position=np.zeros(2),
        covariance=np.eye(2),
        cholesky=np.eye(2),
        log_prob=0.0,
        gradient_norm=0.0,
        newton_decrement=0.0,
        converged=True,
        cond_hessian=1.0,
        min_hessian_eig=1.0,
        jitter_used=0.0,
        hessian_source="test",
        starts_summary=[],
        n_distinct_modes=1,
    )
    monkeypatch.setattr(
        sciml_inf,
        "_psis_khat",
        lambda lw: (np.full(len(lw), 1.0 / len(lw), dtype=float), 0.66),
    )

    res_512 = sciml_inf.laplace_student_t_is(
        _DummyModel(), fit, np.zeros((2, 1)), np.ones((2, 1), dtype=bool), draws=512, seed=0
    )
    assert res_512["khat_threshold"] == pytest.approx(sciml_inf.vehtari_khat_threshold(512))
    assert res_512["is_valid"] is False
    assert any("pareto_k_exceeds_" in r for r in res_512["invalid_reasons"])

    res_2048 = sciml_inf.laplace_student_t_is(
        _DummyModel(), fit, np.zeros((2, 1)), np.ones((2, 1), dtype=bool), draws=2048, seed=0
    )
    assert res_2048["khat_threshold"] == pytest.approx(sciml_inf.vehtari_khat_threshold(2048))
    assert res_2048["is_valid"] is True


def test_sciml_auto_escalate_nuts_opt_in_and_strict_default(tmp_path: Path, monkeypatch):
    from cvtl_v2.sciml import cli as sciml_cli

    _, _, j_path, p_path, c_path = _make_c1_fixture_files(
        tmp_path / "escalate", assembly_id="C1_ESC", screens=["T_screen_1"], t1_val=45.0
    )
    fake_map = SimpleNamespace(
        position=np.zeros(22),
        cholesky=np.eye(22),
        converged=True,
        log_prob=-10.0,
        gradient_norm=1e-6,
        newton_decrement=1e-7,
        min_hessian_eig=2.0,
        n_distinct_modes=1,
    )
    is_state = {"is_valid": True, "ess": 350.0, "reasons": []}
    nuts_calls = {"count": 0}

    def _fake_is(*args, **kwargs):
        return {
            "samples": np.zeros((8, 22)),
            "weights": np.full(8, 0.125),
            "pareto_k": 0.42,
            "khat_threshold": 0.698,
            "vehtari_khat_limit": 0.698,
            "ess": is_state["ess"],
            "is_valid": is_state["is_valid"],
            "invalid_reasons": list(is_state["reasons"]),
        }

    def _fake_nuts(*args, **kwargs):
        nuts_calls["count"] += 1
        return {
            "samples_flat": np.zeros((16, 22)),
            "max_rhat": 1.003,
            "min_ess_bulk": 520.0,
            "min_ess_tail": 480.0,
            "divergences": 0,
            "min_ebfmi": 0.85,
            "treedepth_saturated_frac": 0.0,
            "diagnostic_invalid_coords": [],
        }

    monkeypatch.setattr(sciml_cli, "fit_map_laplace_v2", lambda *a, **kw: fake_map)
    monkeypatch.setattr(sciml_cli, "laplace_student_t_is", _fake_is)
    monkeypatch.setattr(sciml_cli, "sample_preconditioned_nuts", _fake_nuts)
    monkeypatch.setattr(
        sciml_cli,
        "evaluate_targets_batch",
        lambda m, zs: np.ones((len(zs), len(m.windows_s), 2), dtype=float),
    )
    monkeypatch.setattr(
        sciml_cli,
        "residual_and_ppc_diagnostics",
        lambda *a, **kw: {
            "raw_rmse_K": 0.01,
            "ppc_rmse_p_value": 0.50,
            "max_abs_acf_lag1": 0.10,
            "whitened_innov_sd": 1.0,
            "eta_posterior": {"q05": 0.8, "median": 1.0, "q95": 1.2},
        },
    )

    # 1. Default auto_escalate_nuts=False: low ESS / invalid IS does NOT escalate
    is_state.update(is_valid=False, ess=90.0, reasons=["ess_below_200.0(90.0)"])
    rep_default = run_sciml_offline(
        j_path, p_path, c_path, output_dir=tmp_path / "out_default", grid_step_s=30.0, is_draws=2048
    )
    assert nuts_calls["count"] == 0
    assert rep_default["sampler"] == "laplace_student_t_is"
    assert rep_default["escalated_to_nuts"] is False
    assert rep_default["suitability"]["overall_status"] == "rejected"
    assert rep_default["effective_run_options"]["nuts_settings"] is None
    assert rep_default["effective_run_options"]["requested_nuts_settings"] is None

    # 2. Opt-in auto_escalate_nuts=True escalates when is_valid=True but ESS < 400
    is_state.update(is_valid=True, ess=350.0, reasons=[])
    rep_esc_ess = run_sciml_offline(
        j_path,
        p_path,
        c_path,
        output_dir=tmp_path / "out_esc_ess",
        grid_step_s=30.0,
        is_draws=2048,
        auto_escalate_nuts=True,
    )
    assert nuts_calls["count"] == 1
    assert rep_esc_ess["sampler"] == "preconditioned_nuts"
    assert rep_esc_ess["escalated_to_nuts"] is True
    assert any("ess_below_400" in r for r in rep_esc_ess["escalation_reasons"])
    assert rep_esc_ess["nuts_summary"] is not None
    assert rep_esc_ess["is_summary"]["khat_threshold"] == pytest.approx(0.698)
    assert rep_esc_ess["suitability"]["overall_status"] == "suitable"
    nuts_cfg = rep_esc_ess["effective_run_options"]["nuts_settings"]
    assert nuts_cfg == {
        "chains": 4,
        "warmup": 200,
        "samples": 200,
        "max_depth": 8,
        "target_accept": 0.85,
        "prior_power": 1.0,
        "init_scale": 1.2,
        "seed": 213,
        "init_rng_seed": 230,
        "mass_matrix": "diagonal_laplace_preconditioned",
        "initial_step_size": 0.6,
        "adaptation": "blackjax.window_adaptation",
    }
    assert rep_esc_ess["nuts_summary"]["effective_settings"] == nuts_cfg
    assert set(rep_esc_ess["package_versions"]) >= {
        "python",
        "platform",
        "cvtl_v2",
        "jax",
        "jaxlib",
        "diffrax",
        "equinox",
        "numpy",
        "scipy",
        "blackjax",
    }
    assert rep_esc_ess["nuts_summary"]["package_versions"]["jax"] == rep_esc_ess["package_versions"]["jax"]

    # 3. Opt-in auto_escalate_nuts=True does NOT escalate when is_valid=True and ESS >= 400
    is_state.update(is_valid=True, ess=450.0, reasons=[])
    rep_no_esc = run_sciml_offline(
        j_path,
        p_path,
        c_path,
        output_dir=tmp_path / "out_no_esc",
        grid_step_s=30.0,
        is_draws=2048,
        auto_escalate_nuts=True,
    )
    assert nuts_calls["count"] == 1
    assert rep_no_esc["sampler"] == "laplace_student_t_is"
    assert rep_no_esc["escalated_to_nuts"] is False
    assert rep_no_esc["effective_run_options"]["nuts_settings"] is None
    assert rep_no_esc["effective_run_options"]["requested_nuts_settings"] is not None
    assert rep_no_esc["effective_run_options"]["auto_escalate_ess_threshold"] == pytest.approx(400.0)

    # 4. CLI main() forwards --auto-escalate-nuts
    is_state.update(is_valid=False, ess=120.0, reasons=["pareto_k_exceeds_0.698(0.750)"])
    rc = sciml_cli.main(
        [
            str(j_path),
            str(p_path),
            "--config",
            str(c_path),
            "--output",
            str(tmp_path / "out_cli_esc"),
            "--auto-escalate-nuts",
        ]
    )
    assert rc == 0
    assert nuts_calls["count"] == 2


def test_posterior_sbc_survives_zero_weight_collapse_one_weight_and_map_failure(monkeypatch):
    import math
    import warnings

    import jax.numpy as jnp

    from cvtl_v2.sciml import diagnostics as sciml_diag

    class _AtomModel:
        dimension = 1
        parameter_names = ("theta_0",)

        def theta(self, z):
            return z

        def log_likelihood(self, z, obs, mask):
            return -0.5 * jnp.sum(z**2)

        def log_prior(self, z, prior_power=1.0):
            return -0.5 * prior_power * jnp.sum(z**2)

        def targets(self, z):
            return jnp.array([[0.0, z[0]]], dtype=jnp.float64)

    model = _AtomModel()
    mask = np.ones((2, 1), dtype=bool)
    z_pool = np.array([[1.0]], dtype=float)

    monkeypatch.setattr(sciml_diag, "_simulate_ar1_obs", lambda m, z, mk, rng: np.zeros((2, 1), dtype=float))
    monkeypatch.setattr(
        sciml_diag,
        "evaluate_targets_batch",
        lambda m, zs: np.stack((np.zeros((len(zs), 1)), np.asarray(zs)[:, :1]), axis=-1),
    )

    # 1. Exact sequence from R4 02 §2: success -> all-zero weights (ESS=0) -> success
    monkeypatch.setattr(sciml_diag, "fit_map_laplace_v2", lambda *a, **kw: SimpleNamespace(converged=True))
    seq_draws = [
        {
            "samples": np.array([[-2.0], [1.0], [1.0], [2.0]], dtype=float),
            "weights": np.array([0.25, 0.25, 0.25, 0.25], dtype=float),
            "pareto_k": 0.1,
            "ess": 4.0,
            "is_valid": True,
            "invalid_reasons": [],
        },
        {
            "samples": np.zeros((4, 1), dtype=float),
            "weights": np.zeros(4, dtype=float),
            "pareto_k": float("inf"),
            "ess": 0.0,
            "is_valid": False,
            "invalid_reasons": ["ess_below_1.0(0.0)"],
        },
        {
            "samples": np.array([[0.0], [1.0], [1.0], [3.0]], dtype=float),
            "weights": np.array([0.25, 0.25, 0.25, 0.25], dtype=float),
            "pareto_k": 0.2,
            "ess": 4.0,
            "is_valid": True,
            "invalid_reasons": [],
        },
    ]
    idx = {"k": 0}

    def _seq_is(*args, **kwargs):
        out = seq_draws[idx["k"]]
        idx["k"] += 1
        return out

    monkeypatch.setattr(sciml_diag, "laplace_student_t_is", _seq_is)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sbc = sciml_diag.posterior_sbc(
            model,
            z_pool,
            mask,
            observations_obs=None,
            n_reps=3,
            is_draws=4,
            seed=7,
        )
    assert any(
        "joint posterior p(z | y_obs, y*)" in str(w.message)
        and "do not guarantee exact discrete Talts rank uniformity" in str(w.message)
        for w in caught
    )
    assert sbc["n_reps"] == 3
    assert sbc["n_requested_reps"] == 3
    assert sbc["n_attempted_reps"] == 3
    assert sbc["n_computable_reps"] == 2
    assert sbc["valid_is_reps"] == 2
    assert sbc["denominators"] == {
        "requested": 3,
        "attempted": 3,
        "map_converged": 3,
        "computable": 2,
        "valid": 2,
        "comb_total": 2,
        "param_total": 2,
        "z_total": 2,
        "loglik_total": 2,
        "log_prior_total": 2,
    }
    assert sbc["replicate_status"][1]["computable"] is False
    assert sbc["replicate_status"][1]["status"] == "collapsed_zero_weights"
    assert sbc["replicate_status"][1]["failure_reason"] == "collapsed_zero_weights"
    # Denominator is strictly computable=2 (never 3 with collapsed rep counted as a miss!)
    assert sbc["comb_hits"] == 2
    assert sbc["comb_total"] == 2
    assert sbc["comb_cov90"] == pytest.approx(1.0)
    assert sbc["param_cov90_mean"] == pytest.approx(1.0)
    assert sbc["valid_only"]["n_valid_reps"] == 2
    assert sbc["valid_only"]["n_computable_reps"] == 2
    assert sbc["valid_only"]["valid_fraction"] == pytest.approx(2.0 / 3.0)
    assert sbc["valid_only"]["cdf_diagnostic_meta"]["conditional_on_valid_is"] is True
    assert sbc["cdf_diagnostic_meta"]["conditional_on_valid_is"] is False

    # 2. Mixed failure sequence: MAP exception -> 1 finite weight (khat=NaN, ESS=1) -> all-zero weights (ESS=0)
    map_idx = {"k": 0}

    def _mixed_map(*args, **kwargs):
        cur = map_idx["k"]
        map_idx["k"] += 1
        if cur == 0:
            raise ValueError("all MAP starts were infeasible")
        return SimpleNamespace(converged=True)

    is_idx = {"k": 0}
    mixed_is_draws = [
        {
            "samples": np.array([[1.0], [2.0], [3.0], [4.0]], dtype=float),
            "weights": np.array([1.0, 0.0, 0.0, 0.0], dtype=float),
            "pareto_k": float("nan"),
            "ess": 1.0,
            "is_valid": False,
            "invalid_reasons": ["pareto_k_exceeds_0.7(nan)", "ess_below_1.0(1.0)"],
        },
        {
            "samples": np.zeros((4, 1), dtype=float),
            "weights": np.zeros(4, dtype=float),
            "pareto_k": float("inf"),
            "ess": 0.0,
            "is_valid": False,
            "invalid_reasons": ["ess_below_1.0(0.0)"],
        },
    ]

    def _mixed_is(*args, **kwargs):
        out = mixed_is_draws[is_idx["k"]]
        is_idx["k"] += 1
        return out

    monkeypatch.setattr(sciml_diag, "fit_map_laplace_v2", _mixed_map)
    monkeypatch.setattr(sciml_diag, "laplace_student_t_is", _mixed_is)

    sbc_mixed = sciml_diag.posterior_sbc(
        model,
        z_pool,
        mask,
        observations_obs=np.zeros((2, 1), dtype=float),
        n_reps=3,
        is_draws=4,
        seed=9,
    )
    assert sbc_mixed["denominators"] == {
        "requested": 3,
        "attempted": 3,
        "map_converged": 2,
        "computable": 1,
        "valid": 0,
        "comb_total": 1,
        "param_total": 1,
        "z_total": 1,
        "loglik_total": 1,
        "log_prior_total": 1,
    }
    assert sbc_mixed["replicate_status"][0]["status"] == "map_failed"
    assert "map_exception:ValueError" in sbc_mixed["replicate_status"][0]["failure_reason"]
    assert sbc_mixed["replicate_status"][1]["status"] == "invalid_is"
    assert sbc_mixed["replicate_status"][1]["computable"] is True
    assert sbc_mixed["replicate_status"][2]["status"] == "collapsed_zero_weights"
    assert sbc_mixed["comb_hits"] == 1
    assert sbc_mixed["comb_total"] == 1
    # Valid-only has 0 valid reps: coverage MUST remain NaN (never 0 or miss)
    assert sbc_mixed["valid_only"]["comb_total"] == 0
    assert math.isnan(sbc_mixed["valid_only"]["comb_cov90"])
    assert math.isnan(sbc_mixed["valid_only"]["param_cov90_mean"])

    # 3. Exact tie atom ([1, 1, 1, 1]): strict lower ECDF is 0.0 while seeded randomized PIT is in (0, 1)
    monkeypatch.setattr(sciml_diag, "fit_map_laplace_v2", lambda *a, **kw: SimpleNamespace(converged=True))
    monkeypatch.setattr(
        sciml_diag,
        "laplace_student_t_is",
        lambda *a, **kw: {
            "samples": np.ones((4, 1), dtype=float),
            "weights": np.full(4, 0.25, dtype=float),
            "pareto_k": 0.0,
            "ess": 4.0,
            "is_valid": True,
            "invalid_reasons": [],
        },
    )
    sbc_ties = sciml_diag.posterior_sbc(
        model,
        z_pool,
        mask,
        observations_obs=np.zeros((2, 1), dtype=float),
        n_reps=1,
        is_draws=4,
        seed=13,
    )
    assert sbc_ties["ranks_param"][0][0] == pytest.approx(0.0)
    expected_u = float(np.random.default_rng(13 + 50_000).uniform(0.0, 1.0))
    assert sbc_ties["randomized_pit_param"][0][0] == pytest.approx(expected_u)
    assert sbc_ties["cdf_diagnostic_meta"]["interval_coverage_definition"] == "closed_weighted_quantile_interval_[q05,q95]"
    assert sbc_ties["cdf_diagnostic_meta"]["ecdf_coverage_definition"] == "central_lower_ecdf_band_[0.05,0.95]"


def test_nuts_actual_seed_spy_prior_power_guard_and_backend_import_error(tmp_path: Path, monkeypatch):
    import builtins
    import sys
    import types

    import jax
    import jax.numpy as jnp

    from cvtl_v2.sciml import cli as sciml_cli
    from cvtl_v2.sciml import inference as sciml_inf

    _, _, j_path, p_path, c_path = _make_c1_fixture_files(
        tmp_path / "nuts_guards", assembly_id="C1_GUARDS", screens=["T_screen_1"], t1_val=45.0
    )
    fake_map = SimpleNamespace(
        position=np.zeros(22),
        cholesky=np.eye(22),
        converged=True,
        log_prob=-10.0,
        gradient_norm=1e-6,
        newton_decrement=1e-7,
        min_hessian_eig=2.0,
        n_distinct_modes=1,
    )

    # 1. Non-circular spy verifying base seed=11 -> sampler key seed=213 and init_rng_seed=230
    monkeypatch.setattr(sciml_cli, "fit_map_laplace_v2", lambda *a, **kw: fake_map)
    monkeypatch.setattr(
        sciml_cli,
        "laplace_student_t_is",
        lambda *a, **kw: {
            "samples": np.zeros((8, 22)),
            "weights": np.full(8, 0.125),
            "pareto_k": 0.25,
            "khat_threshold": 0.698,
            "vehtari_khat_limit": 0.698,
            "ess": 500.0,
            "is_valid": True,
            "invalid_reasons": [],
        },
    )
    monkeypatch.setattr(
        sciml_cli,
        "evaluate_targets_batch",
        lambda m, zs: np.ones((len(zs), len(m.windows_s), 2), dtype=float),
    )
    monkeypatch.setattr(
        sciml_cli,
        "residual_and_ppc_diagnostics",
        lambda *a, **kw: {
            "raw_rmse_K": 0.01,
            "ppc_rmse_p_value": 0.50,
            "max_abs_acf_lag1": 0.10,
            "whitened_innov_sd": 1.0,
            "eta_posterior": {"q05": 0.8, "median": 1.0, "q95": 1.2},
        },
    )

    observed_rng_seeds: list[int] = []
    observed_jax_seeds: list[int] = []
    real_jax_key = jax.random.key
    real_default_rng = np.random.default_rng

    def _spy_jax_key(s, *args, **kwargs):
        observed_jax_seeds.append(int(s))
        return real_jax_key(s, *args, **kwargs)

    def _spy_default_rng(s=None, *args, **kwargs):
        if isinstance(s, (int, np.integer)):
            observed_rng_seeds.append(int(s))
        return real_default_rng(s, *args, **kwargs)

    from collections import namedtuple

    FakeState = namedtuple("FakeState", ["position"])
    FakeInfo = namedtuple("FakeInfo", ["is_divergent", "energy", "acceptance_rate", "num_integration_steps"])
    fake_blackjax = types.ModuleType("blackjax")

    def _fake_window_adaptation(sampler_cls, log_density_fn, **kwargs):
        def _run(wkey, u0, num_steps=10):
            return (FakeState(position=jnp.asarray(u0, dtype=jnp.float64)), {}), ()

        return SimpleNamespace(run=_run)

    def _fake_nuts(log_density_fn, **params):
        def _step(k, st):
            info = FakeInfo(
                is_divergent=jnp.array(False),
                energy=jnp.array(1.0),
                acceptance_rate=jnp.array(0.9),
                num_integration_steps=jnp.array(3),
            )
            return FakeState(position=st.position + 0.01), info

        return SimpleNamespace(step=_step)

    fake_blackjax.window_adaptation = _fake_window_adaptation
    fake_blackjax.nuts = _fake_nuts

    monkeypatch.setitem(sys.modules, "blackjax", fake_blackjax)
    monkeypatch.setattr(sciml_inf.jax.random, "key", _spy_jax_key)
    monkeypatch.setattr(sciml_inf.np.random, "default_rng", _spy_default_rng)

    rep_spy = run_sciml_offline(
        j_path,
        p_path,
        c_path,
        output_dir=tmp_path / "out_spy",
        grid_step_s=30.0,
        use_nuts=True,
        nuts_chains=2,
        nuts_warmup=4,
        nuts_samples=6,
    )
    assert 213 in observed_jax_seeds
    assert 230 in observed_rng_seeds
    assert rep_spy["nuts_summary"]["effective_settings"]["seed"] == 213
    assert rep_spy["nuts_summary"]["effective_settings"]["init_rng_seed"] == 230
    assert rep_spy["effective_run_options"]["nuts_settings"]["seed"] == 213
    assert rep_spy["effective_run_options"]["nuts_settings"]["init_rng_seed"] == 230

    # 2. Enforce nuts_prior_power == 1.0 before writing receipt
    with pytest.raises(ContractError, match="nuts_prior_power"):
        run_sciml_offline(
            j_path,
            p_path,
            c_path,
            output_dir=tmp_path / "out_bad_pow",
            use_nuts=True,
            nuts_prior_power=0.82,
        )
    assert not (tmp_path / "out_bad_pow" / "receipt.json").exists()

    # 3. Backend ImportError during NUTS writes fail-closed sciml_report.json (never receipt-only!)
    monkeypatch.delitem(sys.modules, "blackjax", raising=False)
    real_import = builtins.__import__

    def _no_blackjax_import(name, *args, **kwargs):
        if name == "blackjax" or name.startswith("blackjax."):
            raise ImportError("simulated missing optional blackjax backend")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_blackjax_import)

    out_imp = tmp_path / "out_imp_err"
    rc = sciml_cli.main(
        [
            str(j_path),
            str(p_path),
            "--config",
            str(c_path),
            "--output",
            str(out_imp),
            "--nuts",
        ]
    )
    assert rc == 2
    assert (out_imp / "receipt.json").exists()
    assert (out_imp / "sciml_report.json").exists()
    rep_err = json.loads((out_imp / "sciml_report.json").read_text(encoding="utf-8"))
    assert rep_err["suitability"]["overall_status"] == "rejected"
    assert rep_err["suitability"]["computational_ok"] is False
    assert any("nuts_backend_failed:ImportError" in r for r in rep_err["suitability"]["computational_reasons"])
    assert "ImportError" in rep_err["nuts_error"]
    assert rep_err["omitted_reason"].startswith("nuts_backend_failed:ImportError")
    assert rep_err["windows"] == []
    assert rep_err["map_summary"]["converged"] is True
    assert rep_err["is_summary"]["ess"] == pytest.approx(500.0)
    assert rep_err["effective_run_options"]["requested_nuts_settings"]["init_rng_seed"] == 230

    # 4. Auto-escalation (is_valid=True, ess=350 < 400) when NUTS fails MUST ALSO reject (never fall back to IS!)
    monkeypatch.setattr(
        sciml_cli,
        "laplace_student_t_is",
        lambda *a, **kw: {
            "samples": np.zeros((8, 22)),
            "weights": np.full(8, 0.125),
            "pareto_k": 0.25,
            "khat_threshold": 0.698,
            "vehtari_khat_limit": 0.698,
            "ess": 350.0,
            "is_valid": True,
            "invalid_reasons": [],
        },
    )
    out_auto_err = tmp_path / "out_auto_imp_err"
    rc_auto = sciml_cli.main(
        [
            str(j_path),
            str(p_path),
            "--config",
            str(c_path),
            "--output",
            str(out_auto_err),
            "--auto-escalate-nuts",
        ]
    )
    assert rc_auto == 2
    assert (out_auto_err / "receipt.json").exists()
    assert (out_auto_err / "sciml_report.json").exists()
    rep_auto_err = json.loads((out_auto_err / "sciml_report.json").read_text(encoding="utf-8"))
    assert rep_auto_err["escalated_to_nuts"] is True
    assert rep_auto_err["suitability"]["overall_status"] == "rejected"
    assert any("nuts_backend_failed:ImportError" in r for r in rep_auto_err["suitability"]["computational_reasons"])

    # 5. Single-read immutable bytes consistency: receipt + validation read each input path once
    read_counts: dict[Path, int] = {}
    orig_read_bytes = Path.read_bytes

    def _counting_read_bytes(self: Path) -> bytes:
        resolved = self.resolve()
        if resolved in {j_path.resolve(), p_path.resolve(), c_path.resolve()}:
            read_counts[resolved] = read_counts.get(resolved, 0) + 1
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _counting_read_bytes)
    run_sciml_offline(
        j_path,
        p_path,
        c_path,
        output_dir=tmp_path / "out_single_read",
        grid_step_s=30.0,
        is_draws=2048,
    )
    assert read_counts == {
        j_path.resolve(): 1,
        p_path.resolve(): 1,
        c_path.resolve(): 1,
    }
