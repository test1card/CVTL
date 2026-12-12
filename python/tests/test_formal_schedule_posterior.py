"""Regression checks for the exact-rational FORM-07 certificate and its inputs."""

import gzip
import json
import os
import subprocess
import sys
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
INFERENCE = ROOT / "formal/inference"
ARCHIVES = INFERENCE / "fixtures"


@pytest.fixture
def certificate(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.inference import certify_schedule_posterior

    return certify_schedule_posterior


def unpack_archive(directory, name):
    archive = ARCHIVES / f"form07-{name}.json.gz"
    path = directory / f"certified-{name}.json"
    path.write_bytes(gzip.decompress(archive.read_bytes()))
    return path


def assert_fixture_reproduced(fresh, frozen):
    for key in frozen["metadata"].keys() - {"python", "versions"}:
        assert fresh["metadata"][key] == frozen["metadata"][key]
    for mode in ("stress", "control"):
        for observed, expected in zip(
            fresh[mode]["experiments"], frozen[mode]["experiments"], strict=True
        ):
            for key in expected.keys() - {"hypotheses"}:
                assert observed[key] == expected[key]
            for actual, baseline in zip(
                observed["hypotheses"], expected["hypotheses"], strict=True
            ):
                for key in ("G_W_K", "eta", "white_sd_K", "corr_sd_K"):
                    assert actual[key] == baseline[key]
                np.testing.assert_allclose(
                    actual["prediction_K"],
                    baseline["prediction_K"],
                    rtol=0,
                    atol=1e-7,
                    equal_nan=False,
                    strict=True,
                )
                assert actual["targets_W"].keys() == baseline["targets_W"].keys()
                assert actual["targets_W"] == pytest.approx(
                    baseline["targets_W"], rel=0, abs=1e-8
                )


def assert_kernel_inputs_reproduced(kernel_inputs):
    archived = (INFERENCE / "forward/kernel-inputs.json").read_bytes()
    assert sha256(archived).hexdigest() == (
        "d9ff3e05d4b4cd5183db3ef4a21cc6b1d450c552910d6551fecf4830058ae26e"
    )
    frozen = json.loads(archived)
    prefix = kernel_inputs["decoder_prefix"]
    assert prefix.keys() == frozen["decoder_prefix"].keys()
    assert len(bytes.fromhex(prefix["weighted_cp_sha256"])) == 32
    assert kernel_inputs | {"decoder_prefix": frozen["decoder_prefix"]} == frozen

    # Host arithmetic can change the captured prefix bits. Reapply the same
    # exact decoder and RHS bounds to the live prefix before replaying the archive.
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(ROOT))
        from formal.inference.forward.floating_kernels import certify_rhs_prerequisites
        from formal.inference.forward.material import bounds

        contract = certify_rhs_prerequisites(kernel_inputs, bounds())
    assert contract["decoder"]["decoder_error_bound_K"] < F("2.48e-14")
    assert contract["conditional_rhs_error_l1_W"] < F("17.9e-12")


def test_innovations_enclose_binary64_inputs_and_reject_reversed_times(certificate):
    residual = F.from_float(0.1)
    enclosed = certificate.half_quadratic(
        [F(0)], [residual], [F(0)], F(1), F(1), F(0), F(1)
    )
    assert enclosed.lo <= residual**2 / 2 <= enclosed.hi
    assert not enclosed.lo <= F("0.1") ** 2 / 2 <= enclosed.hi
    with pytest.raises(ValueError, match="negative decay exponent"):
        certificate.half_quadratic(
            [F(1), F(0)], [F(0), F(0)], [F(0), F(0)], F(1), F(1), F(1), F(1)
        )


def test_fixed_determinants_cancel_but_eta_to_the_negative_count_remains(certificate):
    etas = (0.5, 1.0, 2.0)
    hypotheses = [
        {
            "G_W_K": g,
            "eta": eta,
            "prediction_K": [0.0] * 3,
            "targets_W": {"q_c": eta / 1024},
        }
        for g, eta in product((1.0, 2.0, 3.0), etas)
    ]
    dt = 2.0**-31
    raw = [1.0 + dt, 1.0 + 2 * dt, 2.0]
    experiment = {
        "hypotheses": hypotheses,
        "raw_times_s": raw,
        "event_times_s": [1.0, raw[1], raw[2]],
        "raw_times_by_slot_s": [[0.0, 0.0], *[[t, 1.0] for t in raw]],
        "mask": [[False, False], *[[True, False]] * 3],
        "retained_observations_K": [0.0] * 3,
        "base_white_sd_K": 0.5,
        "base_corr_sd_K": 0.5,
        "tau_s": dt,
    }
    # The different calendars give different covariance determinants but zero
    # residual quadratic in both cases. The six retained observations give
    # relative eta weights 64 : 1 : 1/64 independently of G.
    exact = [F(x, 3 * 4161) for x in (4096, 64, 1)] * 3
    approximate = list(map(float, exact))
    report = certificate.certify(
        {
            "experiments": [experiment, experiment],
            "target_posteriors": [{"q_c": {"threshold_W": 0.5 / 1024}}] * 2,
            "weights": {"public": approximate, "event": approximate},
        }
    )
    assert report["total_variation"] == [0, 0]
    assert report["uniform_event_probability_error_upper"] == 0
    target = report["targets"]["1:q_c"]
    for mode in ("raw", "event"):
        assert target["above_threshold"][mode] == [F(65, 4161)] * 2
        assert target["q95_W"][mode] == (F(1, 2048), F(1, 2048))


def test_form07_fixture_and_adapter_reproduce_in_standard_pytest(tmp_path):
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT)}

    def run(script, *args):
        try:
            return subprocess.run(
                [sys.executable, "-O", str(INFERENCE / script), *map(str, args)],
                cwd=ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        except subprocess.CalledProcessError as error:
            error.add_note(error.stderr)
            raise

    generated_fixture = tmp_path / "fixture.json"
    run("reproduce_posterior_fixture.py", generated_fixture)
    fixture_path = unpack_archive(tmp_path, "fixture")
    assert_fixture_reproduced(
        json.loads(generated_fixture.read_bytes()),
        json.loads(fixture_path.read_bytes()),
    )
    report = json.loads(run("certify_schedule_posterior.py", generated_fixture))
    for row in report["stress"]["targets"].values():
        assert F(row["above_threshold"]["raw"][0]) > F(1, 20)
        assert F(row["above_threshold"]["event"][1]) < F(1, 20)
        assert F(row["q95_W"]["raw"][0]) - F(row["q95_W"]["event"][1]) > F(3, 1000)
    for row in report["control"]["targets"].values():
        assert row["q05_W"]["raw"] == row["q05_W"]["event"]
        assert row["q95_W"]["raw"] == row["q95_W"]["event"]
    continuous = json.loads(run("certify_continuous_posterior.py", fixture_path))
    stress, control = continuous["stress"], continuous["control"]
    tv_lower, tv_upper = map(F, stress["marginal_G_total_variation"])
    assert F(2, 100) < tv_lower <= tv_upper < F(25, 1000)
    assert F(control["uniform_target_cdf_difference_upper"]) < F(1, 10**9)
    assert all(
        F(t["uniform_quantile_shift_upper_W"]) < F(11, 10**12)
        for t in control["targets"].values()
    )
    for case in (stress, control):
        assert all(
            F(bound) < F(21, 10**21)
            for bound in case["guard_tail_upper_by_schedule"].values()
        )
        for target in case["targets"].values():
            assert all(
                F(error) < F(1, 10**21)
                for error in target["quantile_shift_from_eta_guard_upper_W"].values()
            )
    assert len(stress["targets"]) == 6
    for row in stress["targets"].values():
        assert F(row["above_threshold_event_minus_raw"][1]) < 0
        assert F(row["q95_W"]["event"][1]) < F(row["q95_W"]["raw"][0])

    generated_forward = tmp_path / "continuous-forward.json"
    run("reproduce_continuous_posterior.py", generated_forward)
    reference = json.loads(generated_forward.read_bytes())
    reference_path = unpack_archive(tmp_path, "forward")
    frozen_forward = json.loads(reference_path.read_bytes())
    for key in ("common_G_W_K", "target_order", "sources"):
        assert reference[key] == frozen_forward[key]
    for key, limit in (("retained_prediction_K", 1e-7), ("target_W", 1e-8)):
        np.testing.assert_allclose(
            reference[key],
            frozen_forward[key],
            rtol=0,
            atol=limit,
            equal_nan=False,
            strict=True,
        )
    assert reference["distinct_forward_inputs"] == 324
    assert reference["failed_forwards"] == 0
    assert reference["offgrid_prediction_error_K"] < 1e-7
    assert reference["offgrid_target_error_W"] < 1e-8
    for label, (minimum, maximum) in {
        "continuous_gamma": (100e-6, 150e-6),
        "continuous_three_eta": (350e-6, 410e-6),
        "discrete_three_eta": (3.8e-3, 4.2e-3),
    }.items():
        raw = reference["factorial"]["stress"][label]["raw"]
        event = reference["factorial"]["stress"][label]["event"]
        for r, e in zip(raw, event, strict=True):
            assert all(
                minimum < a - b < maximum for a, b in zip(r[-1], e[-1], strict=True)
            )
    no_shift = reference["factorial"]["stress"]["discrete_gamma"]
    assert [r[-1] for r in no_shift["raw"]] == [r[-1] for r in no_shift["event"]]
    refined = json.loads(
        run(
            "certify_continuous_posterior.py",
            fixture_path,
            "--forward-archive",
            reference_path,
        )
    )
    assert refined["conductance_knots"] == 162
    for target in refined["stress"]["targets"].values():
        lo, hi = map(F, target["q95_raw_minus_event_W"])
        assert F(119, 10**6) < lo <= hi < F(128, 10**6)
        assert hi - lo < F(12, 10**9)
        lo, hi = map(F, target["conditional_q95_raw_minus_event_W"])
        assert F(80, 10**6) < lo <= hi < F(169, 10**6)
    transfer = refined["stress"]["conditional_transfer"]
    assert F(transfer["assumed_uniform_temperature_error_K"]) == F(2, 10**6)
    assert F(transfer["assumed_uniform_target_error_W"]) == F(1, 10**6)
    assert F(transfer["marginal_event_probability_error_upper"]) < F(125, 10**5)
    for target in refined["control"]["targets"].values():
        assert F(target["uniform_quantile_shift_upper_W"]) < F(15, 10**12)
        lo, hi = map(F, target["conditional_q95_raw_minus_event_W"])
        assert -F(30, 10**6) < lo <= 0 <= hi < F(30, 10**6)
    kernel_inputs = json.loads(run("forward/kernel_inputs.py"))
    assert_kernel_inputs_reproduced(kernel_inputs)
    tableau_path = tmp_path / "tableau.json"
    tableau_path.write_text(run("forward/certify_tableau.py"))
    tableau = json.loads(tableau_path.read_text())
    steps = tableau["step_bounds"]
    assert steps["conductance_cells"] == 30
    assert steps["temperature_cells"] == 32
    assert len(steps["steps"]) == 20
    assert F(steps["steps"][-1]["end_s"]) == 30
    assert F(steps["global_initial_error_gain"]) < F("1.074")
    assert F(steps["global_uniform_stage_defect_weight"]) < 67
    assert F(steps["global_uniform_output_defect_weight"]) < 21
    accepted = tableau["accepted_execution_contract"]
    assert F(accepted["rhs_allowance_W"]) == F("5e-11")
    assert F(accepted["initial_difference_after_rebasing_J"]) == 0
    assert F(accepted["temperature_decoder_readout_bound_K"]) < F("2.5e-14")
    assert F(accepted["effective_newton_atol_W"]) == F("1.19330e-11")
    assert F(accepted["assembly_bound_J"]) == F("1e-13")
    primitive = tableau["rhs_primitive_contract"]
    assert F(primitive["conductivity_integral_error_W_m"]) < F("3.77e-10")
    assert F(primitive["contact_conductance_error_bound_W_K"]) < F("3.76e-15")
    assert F(primitive["coefficient_and_rate_assembly_error_l1_bound_W"]) < F("1.4e-13")
    assert F(primitive["conditional_rhs_error_l1_W"]) == F(
        accepted["conditional_rhs_error_bound_W"]
    )
    assert F(accepted["conditional_rhs_error_bound_W"]) < F(accepted["rhs_allowance_W"])
    assert F(accepted["conditional_rhs_error_bound_W"]) < F("17.9e-12")
    thermal_derivatives = tableau["thermal_derivative_contract"]
    assert F(
        thermal_derivatives["conductivity_endpoint_quadrature_jvp_error_W_m_K"]
    ) < F("3.8e-14")
    assert all(
        F(bound) <= limit
        for bound, limit in zip(
            thermal_derivatives["thermal_enthalpy_hessian_l1_bound_W_J2"],
            (0, 5793, 775, 13997),
            strict=True,
        )
    )
    matrix = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                "-m",
                "formal.inference.forward.cpu.certify_newton_matrix",
            ],
            cwd=ROOT,
            env=env,
            text=True,
        )
    )
    assert 0 < F(matrix["A_error"]) < F("1.014e-8")
    predictors = json.loads(run("forward/certify_predictors.py", tableau_path))
    assert [len(case) for case in predictors] == [120, 120]
    for rows, radius, fraction in zip(
        predictors, (F("1.09e-4"), F("4.9e-5")), (F(".048"), F(".083")), strict=True
    ):
        assert min(F(row["predictor_contact_margin_J"]) for row in rows) > F("1.2e-7")
        assert min(F(row["predictor_min_K"]) for row in rows) > F("7.95")
        assert max(F(row["predictor_max_K"]) for row in rows) < F("8.2")
        assert min(F(row["joint_around_trial_radius_W"]) for row in rows) > radius
        assert 1 <= rows[0]["initial_explicit_max_iterations"] <= 3
        for row in rows:
            allowed = F(row["joint_around_trial_radius_W"])
            invariant = F(row["newton_invariant_W"])
            assert 0 < F(row["first_newton_error_W"]) < invariant < fraction * allowed
            assert 0 < F(row["next_newton_error_W"]) < F(".55") * invariant
            assert F(row["newton_rate_equation_defect_W"]) < F("3.59e-10")
            assert 1 <= row["newton_max_iterations"] <= 5
            assert 0 < F(row["final_residual_bound_W"]) < F("11.920e-12")
            assert 0 < F(row["final_correction_bound_W"]) < F("11.920e-12")
    assert len(accepted["results"]) == 2
    for result in accepted["results"]:
        assert len(result["steps"]) == 20
        assert F(result["temperature_bound_K"]) < F("0.360e-6")
        assert F(result["window_power_bound_W"]) < F("1.06e-9")
        assert F(result["absolute_step_output_norm_bound_J"]) < 36
        assert max(F(row["ideal_rate_at_witness_l1_W"]) for row in result["steps"]) < F(
            ".087"
        )

    assert len(tableau["discretization"]) == 2
    for solution in tableau["discretization"]:
        lo, hi = map(F, solution["temperature_trial_range_K"])
        assert F("7.95") < lo <= hi < F("8.2")
        assert F(solution["counter_trial_abs_bound_J"]) < 10
        assert F(solution["max_trial_stage_defect_J"]) < F("5e-14")
        assert F(solution["max_stage_error_J"]) < F("25e-12")
        assert sorted(solution["saved_errors_J"]) == ["10", "20", "30"]
        assert F(solution["discretization_temperature_error_K"]) < F("106e-9")
        assert max(map(F, solution["discretization_window_error_W"].values())) < F(
            "3.05e-9"
        )
    thermal = json.loads(run("forward/certify.py", fixture_path, reference_path))
    kernels = thermal["real_kernel"]
    assert F(kernels["gl8_precomputed_cell_error_J_kg"]) < F("3.3e-17")
    assert F(kernels["decoder_abs_error_K"]) <= F("1.003e-16")
    assert F(kernels["nominal_real_rhs_l1_error_W"]) < F("4e-14")
    lo, hi = map(F, kernels["real_kvaerno5_stage_time_range_s"])
    assert lo == 0 and F("30.46") < hi < F("30.461")
    assert thermal["conductance_cells"] == 161
    assert len(thermal["results"]) == 2
    for result in thermal["results"]:
        low, high = map(F, result["temperature_K"])
        assert F("7.95") < low <= high < F("8.2")
        assert F(result["defect_and_join_J"]) < F(4, 10**9)
        assert len(result["cells"]) == 16
        assert F(result["cells"][-1]["end_s"]) == 30
        assert max(map(F, result["smooth_temperature_error_K"])) < F(1529, 10**9)
        assert max(map(F, result["smooth_power_error_W"].values())) < F(328, 10**9)
        assert max(map(F, result["nominal_kernel_temperature_error_K"])) < F(
            1529, 10**9
        )
        assert max(map(F, result["nominal_kernel_power_error_W"].values())) < F(
            328, 10**9
        )

    for ode, rk, cpu in zip(
        thermal["results"], tableau["discretization"], accepted["results"], strict=True
    ):
        temperature = (
            max(map(F, ode["smooth_temperature_error_K"]))
            + F(rk["discretization_temperature_error_K"])
            + F(cpu["temperature_bound_K"])
        )
        assert temperature < F("1.958e-6")
        for target, bound in rk["discretization_window_error_W"].items():
            flow = (
                F(ode["smooth_power_error_W"][target])
                + F(bound)
                + F(cpu["window_power_bound_W"])
            )
            assert flow < F(".333e-6")

    screen = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                "-m",
                "formal.inference.forward.screen_offset",
                str(fixture_path),
                str(reference_path),
            ],
            cwd=ROOT,
            env=env,
            text=True,
        )
    )
    for mode in ("stress", "control"):
        [offset] = screen[mode]
        assert F(offset["screen_offset_sd_K"]) == 1
        assert F(offset["posterior_tail_probability_upper"]) < F("3.072e-13")
        assert F(offset["core_observed_temperature_change_K"]) < F("18e-6")
        assert len(offset["targets"]) == 6
        for target in offset["targets"].values():
            lo, hi = map(F, target["q95_raw_minus_event_W"])
            if mode == "stress":
                assert F("116.6e-6") < lo <= hi < F("130.2e-6")
            else:
                assert -F("2.571e-6") < lo <= 0 <= hi < F("2.571e-6")

    tampered_fixture = tmp_path / "modified-fixture.json"
    tampered_fixture.write_bytes(fixture_path.read_bytes() + b"\n")
    with pytest.raises(subprocess.CalledProcessError) as failure:
        run("certify_continuous_posterior.py", tampered_fixture)
    assert "expected the frozen FORM-07 fixture archive" in failure.value.stderr

    frozen_forward["retained_prediction_K"][0][0][0] += 1e-6
    tampered_forward = tmp_path / "modified-forward.json"
    tampered_forward.write_text(json.dumps(frozen_forward))
    with pytest.raises(subprocess.CalledProcessError) as failure:
        run(
            "certify_continuous_posterior.py",
            fixture_path,
            "--forward-archive",
            tampered_forward,
        )
    assert "expected the frozen thermal forward arrays" in failure.value.stderr

    audit = json.loads(run("reproduce_schedule_masks.py"))
    assert all(c["shifted"] == 0 for c in audit["nominal_journal"]["channels"])
    assert sum(c["shifted"] for c in audit["perturbed_clock_journal"]["channels"]) == 1
    assert F(audit["direct_hidden_anchor"][0]["max_shift_s"]) == F(
        56295, 70368744177664
    )
