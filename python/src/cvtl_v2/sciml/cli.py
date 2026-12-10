"""Offline CLI for validated CVTL v2 SciML estimation with cryptographic receipts and suitability gates."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

from .. import __version__ as _CVTL_V2_VERSION
from ..contracts import (
    ContractError,
    prepare_receipt_inputs,
    write_receipt,
)
from .adapter import from_journal_and_passport
from .diagnostics import assess_inference_suitability, residual_and_ppc_diagnostics
from .inference import (
    fit_map_laplace_v2,
    laplace_student_t_is,
    sample_preconditioned_nuts,
    weighted_quantiles,
)
from .model import evaluate_targets_batch


def _resolve_git_sha() -> str | None:
    repo_root = Path(__file__).resolve().parents[3]
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else None


def _collect_package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_sha": _resolve_git_sha(),
    }
    for key, dist_name in (
        ("cvtl_v2", "cvtl-v2"),
        ("jax", "jax"),
        ("jaxlib", "jaxlib"),
        ("diffrax", "diffrax"),
        ("equinox", "equinox"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("blackjax", "blackjax"),
    ):
        try:
            versions[key] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = _CVTL_V2_VERSION if key == "cvtl_v2" else None
    return versions


def _json_safe(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def run_sciml_offline(
    journal_path: str | Path,
    passport_path: str | Path,
    config_path: str | Path,
    *,
    output_dir: str | Path,
    code_version: str = "cvtl-v2-sciml",
    command: list[str] | str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    grid_step_s: float = 10.0,
    starts: int = 3,
    lbfgs_maxiter: int = 120,
    newton_steps: int = 10,
    compute_exact_hessian: bool = True,
    solver: str = "kvaerno5",
    step_mode: str = "fixed",
    is_draws: int = 2048,
    use_nuts: bool = False,
    auto_escalate_nuts: bool = False,
    nuts_chains: int = 4,
    nuts_warmup: int = 200,
    nuts_samples: int = 200,
    nuts_max_depth: int = 8,
    nuts_target_accept: float = 0.85,
    nuts_init_scale: float = 1.2,
    nuts_prior_power: float = 1.0,
    unshielded_ambient_k: float | None = None,
    cold_lead_loss_fraction: float | None = None,
    r_cold_lead_ohm: float | None = None,
    r_heater_ohm: float | None = None,
    g_mli_w_per_k: float | None = None,
) -> dict:
    """Run validated offline SciML inference from canonical journal v1 + passport v1 + inference-config v1.

    Strictly isolates held-out channels (Tf_check), writes a cryptographic receipt binding
    input SHA-256 hashes, persists effective run options and invocation metadata, and enforces
    an explicit fail-closed computational/identifiability/metrological suitability decision record.

    Defaults to ``is_draws=2048`` because 22D Student-t Laplace importance sampling typically
    exhibits weight variance ``CV_w^2 ~ 3`` and requires ``>= 2048`` draws to clear the strict
    fail-closed ``ESS >= 128`` (and ``min(200, 0.25 * draws)``) validity gate without weakening
    the threshold.
    """
    journal, passport, config, receipt = prepare_receipt_inputs(
        journal_path,
        passport_path,
        config_path,
        code_version,
    )

    target_qty = config["target_quantity"]
    model_cfg = config["model"]
    boundary_mode = model_cfg["boundary_mode"]
    node_count = int(model_cfg["node_count"])
    if target_qty != "q_c" or boundary_mode != "stage2_boundary":
        raise ContractError(
            "BayesV2Model supports target_quantity == 'q_c' with boundary_mode == 'stage2_boundary' only; "
            f"got target_quantity={target_qty!r}, boundary_mode={boundary_mode!r}"
        )
    if node_count != 4:
        raise ContractError(
            f"BayesV2Model supports model.node_count == 4 only; got node_count={node_count!r}"
        )
    if not math.isfinite(float(nuts_prior_power)) or float(nuts_prior_power) != 1.0:
        raise ContractError(
            "nuts_prior_power must equal 1.0 so NUTS samples the exact same posterior target as MAP/IS; "
            f"got nuts_prior_power={nuts_prior_power!r}"
        )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    write_receipt(receipt, out_path)

    seed = int(config["seed"])
    win_cfg = config["windows"]
    lengths_s = tuple(float(x) for x in win_cfg["lengths_s"])
    step_s = float(win_cfg["step_s"])
    params_cfg = model_cfg.get("parameters", {})
    supported_params = {
        "white_sd_k",
        "corr_sd_k",
        "tau_s",
        "unshielded_ambient_k",
        "cold_lead_loss_fraction",
        "r_cold_lead_ohm",
        "r_heater_ohm",
        "g_mli_w_per_k",
        "rad_fractions",
    }
    unsupported_params = sorted(set(params_cfg.keys()) - supported_params)
    if unsupported_params:
        raise ContractError(
            f"unsupported model.parameters keys for BayesV2Model: {unsupported_params}"
        )

    def _resolve_scalar(name: str, override: float | None, default: float | None) -> float | None:
        if override is not None:
            if isinstance(override, bool) or not isinstance(override, (int, float)):
                raise ContractError(f"{name} must be a scalar number, got {override!r}")
            return float(override)
        if name in params_cfg:
            raw_v = params_cfg[name]
            if isinstance(raw_v, (list, bool)) or not isinstance(raw_v, (int, float)):
                raise ContractError(f"model.parameters.{name} must be a scalar number, got {raw_v!r}")
            return float(raw_v)
        return default

    knots_k = (
        tuple(float(x) for x in model_cfg["spline_nodes"])
        if "spline_nodes" in model_cfg
        else (4.0, 15.0, 60.0, 300.0)
    )
    white_sd = float(_resolve_scalar("white_sd_k", None, 0.015))  # type: ignore[arg-type]
    corr_sd = 0.0 if config["noise_model"] == "white" else float(_resolve_scalar("corr_sd_k", None, 0.020))  # type: ignore[arg-type]
    tau_s = float(_resolve_scalar("tau_s", None, 25.0))  # type: ignore[arg-type]
    eff_unshielded_ambient_k = _resolve_scalar("unshielded_ambient_k", unshielded_ambient_k, None)
    eff_cold_lead_loss_fraction = float(_resolve_scalar("cold_lead_loss_fraction", cold_lead_loss_fraction, 0.0))  # type: ignore[arg-type]
    eff_r_cold_lead_ohm = float(_resolve_scalar("r_cold_lead_ohm", r_cold_lead_ohm, 0.0))  # type: ignore[arg-type]
    eff_r_heater_ohm = _resolve_scalar("r_heater_ohm", r_heater_ohm, None)
    eff_g_mli_w_per_k = float(_resolve_scalar("g_mli_w_per_k", g_mli_w_per_k, 0.0))  # type: ignore[arg-type]
    if "rad_fractions" in params_cfg:
        raw_rf = params_cfg["rad_fractions"]
        if not isinstance(raw_rf, list) or len(raw_rf) != 3:
            raise ContractError(f"model.parameters.rad_fractions must be a 3-element list, got {raw_rf!r}")
        eff_rad_fractions = (float(raw_rf[0]), float(raw_rf[1]), float(raw_rf[2]))
    else:
        eff_rad_fractions = (0.25, 0.55, 0.20)

    package_versions = _collect_package_versions()
    nuts_seed = int(seed + 202)
    nuts_init_rng_seed = int(nuts_seed + 17)
    configured_nuts_settings = (
        {
            "chains": int(nuts_chains),
            "warmup": int(nuts_warmup),
            "samples": int(nuts_samples),
            "max_depth": int(nuts_max_depth),
            "target_accept": float(nuts_target_accept),
            "prior_power": float(nuts_prior_power),
            "init_scale": float(nuts_init_scale),
            "seed": nuts_seed,
            "init_rng_seed": nuts_init_rng_seed,
            "mass_matrix": "diagonal_laplace_preconditioned",
            "initial_step_size": 0.6,
            "adaptation": "blackjax.window_adaptation",
        }
        if (use_nuts or auto_escalate_nuts)
        else None
    )
    effective_run_options = {
        "code_version": code_version,
        "git_sha": package_versions["git_sha"],
        "node_count": node_count,
        "seed": seed,
        "start_s": start_s,
        "end_s": end_s,
        "grid_step_s": float(grid_step_s),
        "window_lengths_s": list(lengths_s),
        "window_step_s": step_s,
        "knots_k": list(knots_k),
        "white_sd": white_sd,
        "corr_sd": corr_sd,
        "tau_s": tau_s,
        "unshielded_ambient_k": eff_unshielded_ambient_k,
        "cold_lead_loss_fraction": eff_cold_lead_loss_fraction,
        "r_cold_lead_ohm": eff_r_cold_lead_ohm,
        "r_heater_ohm": eff_r_heater_ohm,
        "g_mli_w_per_k": eff_g_mli_w_per_k,
        "rad_fractions": list(eff_rad_fractions),
        "starts": int(starts),
        "lbfgs_maxiter": int(lbfgs_maxiter),
        "newton_steps": int(newton_steps),
        "compute_exact_hessian": bool(compute_exact_hessian),
        "solver": str(solver),
        "step_mode": str(step_mode),
        "is_draws": int(is_draws),
        "use_nuts": bool(use_nuts),
        "auto_escalate_nuts": bool(auto_escalate_nuts),
        "auto_escalate_ess_threshold": 400.0 if auto_escalate_nuts else None,
        "nuts_prior_power": float(nuts_prior_power),
        "nuts_chains": int(nuts_chains) if use_nuts else None,
        "nuts_warmup": int(nuts_warmup) if use_nuts else None,
        "nuts_samples": int(nuts_samples) if use_nuts else None,
        "requested_nuts_settings": configured_nuts_settings,
        "nuts_settings": dict(configured_nuts_settings) if (use_nuts and configured_nuts_settings is not None) else None,
    }
    if command is None:
        command_str = "python_api:cvtl_v2.sciml.run_sciml_offline"
    elif isinstance(command, str):
        command_str = command
    else:
        command_str = shlex.join([str(arg) for arg in command])

    model, y_obs, mask, meta = from_journal_and_passport(
        journal,
        passport,
        start_s=start_s,
        end_s=end_s,
        grid_step_s=grid_step_s,
        window_lengths_s=lengths_s,
        window_step_s=step_s,
        knots_k=knots_k,
        white_sd=white_sd,
        corr_sd=corr_sd,
        tau_s=tau_s,
        solver=solver,
        step_mode=step_mode,
        rad_fractions=eff_rad_fractions,
        unshielded_ambient_k=eff_unshielded_ambient_k,
        cold_lead_loss_fraction=eff_cold_lead_loss_fraction,
        r_cold_lead_ohm=eff_r_cold_lead_ohm,
        r_heater_ohm=eff_r_heater_ohm,
        g_mli_w_per_k=eff_g_mli_w_per_k,
    )
    effective_run_options["eta_min"] = float(meta["eta_min"])
    effective_run_options["beta_sd"] = float(meta["beta_prior_sd"])
    effective_run_options["beta_prior_center_log_w_k"] = list(meta["beta_prior_center_log_w_k"])
    effective_run_options["effective_cold_lead_fraction"] = float(meta["effective_cold_lead_fraction"])

    map_res = fit_map_laplace_v2(
        model,
        y_obs,
        mask,
        seed=seed,
        starts=starts,
        lbfgs_maxiter=lbfgs_maxiter,
        newton_steps=newton_steps,
        compute_exact_hessian=compute_exact_hessian,
    )
    is_res = laplace_student_t_is(
        model,
        map_res,
        y_obs,
        mask,
        draws=is_draws,
        seed=seed + 101,
    )

    is_ess = float(is_res["ess"])
    escalation_reasons: list[str] = []
    if not bool(is_res["is_valid"]):
        escalation_reasons.extend(str(r) for r in is_res.get("invalid_reasons", ()))
    if not math.isfinite(is_ess) or is_ess < 400.0:
        escalation_reasons.append(f"ess_below_400({is_ess:.1f})")
    escalated_to_nuts = bool(not use_nuts and auto_escalate_nuts and len(escalation_reasons) > 0)
    run_nuts = bool(use_nuts or escalated_to_nuts)
    if run_nuts:
        effective_run_options["nuts_chains"] = int(nuts_chains)
        effective_run_options["nuts_warmup"] = int(nuts_warmup)
        effective_run_options["nuts_samples"] = int(nuts_samples)
        effective_run_options["nuts_settings"] = dict(configured_nuts_settings or {})

    nuts_res = None
    nuts_error: str | None = None
    if run_nuts:
        try:
            nuts_res = sample_preconditioned_nuts(
                model,
                map_res,
                y_obs,
                mask,
                chains=nuts_chains,
                warmup=nuts_warmup,
                draws=nuts_samples,
                max_depth=nuts_max_depth,
                target_accept=nuts_target_accept,
                prior_power=float(nuts_prior_power),
                init_scale=nuts_init_scale,
                seed=nuts_seed,
            )
            draws_z = np.asarray(nuts_res["samples_flat"], dtype=float)
            draw_w = np.full(len(draws_z), 1.0 / len(draws_z), dtype=float) if len(draws_z) else np.empty(0, dtype=float)
            sampler_used = "preconditioned_nuts"
            actual_nuts_settings = nuts_res.get("effective_settings")
            if isinstance(actual_nuts_settings, dict):
                effective_run_options["nuts_settings"] = dict(actual_nuts_settings)
        except (ImportError, RuntimeError, ValueError, TypeError, ArithmeticError, LookupError) as exc:
            nuts_error = f"{type(exc).__name__}: {exc}"
            draws_z = np.empty((0, model.dimension), dtype=float)
            draw_w = np.empty(0, dtype=float)
            sampler_used = "preconditioned_nuts_failed"
    else:
        draws_z = np.asarray(is_res["samples"], dtype=float)
        draw_w = np.asarray(is_res["weights"], dtype=float)
        sampler_used = "laplace_student_t_is"

    weight_sum = float(np.sum(draw_w)) if draw_w.size else 0.0
    weights_valid = bool(
        draws_z.size > 0
        and draw_w.size == len(draws_z)
        and np.all(np.isfinite(draw_w))
        and np.all(draw_w >= 0.0)
        and math.isfinite(weight_sum)
        and weight_sum > 0.0
    )

    windows_out: list[dict] = []
    omitted_reason: str | None = None
    if weights_valid:
        targs = evaluate_targets_batch(model, draws_z)
        qc_qs = weighted_quantiles(targs[:, :, 0], draw_w, (0.05, 0.50, 0.95))
        comb_qs = weighted_quantiles(targs[:, :, 1], draw_w, (0.05, 0.50, 0.95))
        ppc_res = residual_and_ppc_diagnostics(
            model,
            draws_z,
            y_obs,
            mask,
            weights=draw_w,
            ppc_draws=min(32, len(draws_z)),
            seed=seed + 303,
        )
        for idx, (wa, wb) in enumerate(model.windows_s.tolist()):
            windows_out.append(
                {
                    "a_s": float(wa),
                    "b_s": float(wb),
                    "L_s": float(wb - wa),
                    "q_c_q05_W": float(qc_qs[0, idx]),
                    "q_c_q50_W": float(qc_qs[1, idx]),
                    "q_c_q95_W": float(qc_qs[2, idx]),
                    "q_c_minus_B_q05_W": float(comb_qs[0, idx]),
                    "q_c_minus_B_q50_W": float(comb_qs[1, idx]),
                    "q_c_minus_B_q95_W": float(comb_qs[2, idx]),
                }
            )
    else:
        ppc_res = None
        omitted_reason = (
            f"nuts_backend_failed:{nuts_error}"
            if nuts_error is not None
            else "collapsed_posterior_zero_weights"
        )

    suitability = assess_inference_suitability(
        map_res=map_res,
        is_res=None if run_nuts else is_res,
        nuts_res=nuts_res,
        ppc_res=ppc_res,
        adapter_meta=meta,
        nuts_error=nuts_error,
    )

    report = {
        "schema_version": 1,
        "kind": "cvtl_v2_sciml_offline_report",
        "boundary": passport["boundary"],
        "target_quantity": target_qty,
        "sampler": sampler_used,
        "escalated_to_nuts": escalated_to_nuts,
        "escalation_reasons": escalation_reasons if escalated_to_nuts else [],
        "nuts_error": nuts_error,
        "command": command_str,
        "effective_run_options": effective_run_options,
        "package_versions": package_versions,
        "receipt": receipt,
        "omitted_reason": omitted_reason,
        "adapter_meta": {
            "sensor_names": meta["sensor_names"],
            "sensor_nodes": meta["sensor_nodes"],
            "topology": meta["topology"],
            "n_usable_obs": int(meta["n_usable_obs"]),
            "has_watt_excitation": bool(meta["has_watt_excitation"]),
            "scale_identifiable": bool(meta["scale_identifiable"]),
            "pure_cooldown_zero_power": bool(meta["pure_cooldown_zero_power"]),
            "exact_energy_total_J": float(meta["exact_energy_total_J"]),
            "eta_min": float(meta["eta_min"]),
            "beta_prior_kind": meta["beta_prior_kind"],
            "beta_prior_center_log_w_k": list(meta["beta_prior_center_log_w_k"]),
            "beta_prior_sd": float(meta["beta_prior_sd"]),
            "beta_prior_monotonic_per_draw": bool(meta["beta_prior_monotonic_per_draw"]),
            "beta_prior_note": meta["beta_prior_note"],
            "screen_mode": meta["screen_mode"],
            "unshielded_ambient_k": meta["unshielded_ambient_k"],
            "screen_fallback_to_t1": bool(meta["screen_fallback_to_t1"]),
            "t1_fallback_to_t2": bool(meta["t1_fallback_to_t2"]),
            "cold_lead_loss_fraction": float(meta["cold_lead_loss_fraction"]),
            "r_cold_lead_ohm": float(meta["r_cold_lead_ohm"]),
            "r_heater_ohm": meta["r_heater_ohm"],
            "effective_cold_lead_fraction": float(meta["effective_cold_lead_fraction"]),
            "g_mli_w_per_k": float(meta["g_mli_w_per_k"]),
            "rad_fractions": list(meta["rad_fractions"]),
        },
        "map_summary": {
            "converged": bool(map_res.converged),
            "log_prob": float(map_res.log_prob),
            "gradient_norm": float(map_res.gradient_norm),
            "newton_decrement": float(map_res.newton_decrement),
            "min_hessian_eig": float(map_res.min_hessian_eig),
            "n_distinct_modes": int(map_res.n_distinct_modes),
        },
        "is_summary": {
            "pareto_k": float(is_res["pareto_k"]),
            "khat_threshold": float(is_res.get("khat_threshold", is_res["vehtari_khat_limit"])),
            "vehtari_khat_limit": float(is_res["vehtari_khat_limit"]),
            "ess": float(is_res["ess"]),
            "is_valid": bool(is_res["is_valid"]),
            "invalid_reasons": list(is_res.get("invalid_reasons", ())),
        },
        "nuts_summary": (
            None
            if nuts_res is None
            else {
                "max_rhat": float(nuts_res["max_rhat"]),
                "min_ess_bulk": float(nuts_res["min_ess_bulk"]),
                "min_ess_tail": float(nuts_res["min_ess_tail"]),
                "divergences": int(nuts_res["divergences"]),
                "min_ebfmi": float(nuts_res["min_ebfmi"]),
                "treedepth_saturated_frac": float(nuts_res["treedepth_saturated_frac"]),
                "diagnostic_invalid_coords": list(nuts_res.get("diagnostic_invalid_coords", ())),
                "effective_settings": dict(effective_run_options["nuts_settings"] or {}),
                "package_versions": {
                    "python": package_versions["python"],
                    "cvtl_v2": package_versions["cvtl_v2"],
                    "jax": package_versions["jax"],
                    "jaxlib": package_versions["jaxlib"],
                    "diffrax": package_versions["diffrax"],
                    "equinox": package_versions["equinox"],
                    "blackjax": package_versions["blackjax"],
                },
            }
        ),
        "ppc_summary": (
            None
            if ppc_res is None
            else {
                "raw_rmse_K": float(ppc_res["raw_rmse_K"]),
                "ppc_rmse_p_value": float(ppc_res["ppc_rmse_p_value"]),
                "max_abs_acf_lag1": float(ppc_res["max_abs_acf_lag1"]),
                "whitened_innov_sd": float(ppc_res["whitened_innov_sd"]),
                "eta_posterior": ppc_res["eta_posterior"],
            }
        ),
        "suitability": suitability,
        "windows": windows_out,
    }
    report_safe = _json_safe(report)
    (out_path / "sciml_report.json").write_text(
        json.dumps(report_safe, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report_safe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run validated offline CVTL v2 SciML estimation.")
    parser.add_argument("journal", type=Path, help="Path to normalized journal v1 JSON")
    parser.add_argument("passport", type=Path, help="Path to assembly passport v1 JSON")
    parser.add_argument("--config", type=Path, required=True, help="Path to inference-config v1 YAML/JSON")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for receipt.json and sciml_report.json")
    parser.add_argument("--start-s", type=float, default=None)
    parser.add_argument("--end-s", type=float, default=None)
    parser.add_argument("--grid-step-s", type=float, default=10.0)
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--lbfgs-maxiter", type=int, default=120)
    parser.add_argument("--newton-steps", type=int, default=10)
    parser.add_argument("--no-exact-hessian", action="store_true")
    parser.add_argument("--solver", type=str, choices=("kvaerno3", "kvaerno5"), default="kvaerno5")
    parser.add_argument("--step-mode", type=str, choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument(
        "--is-draws",
        type=int,
        default=2048,
        help="Student-t Laplace IS draw count (default 2048; 22D posteriors need >=2048 draws for ESS >= 128)",
    )
    parser.add_argument("--nuts", action="store_true", help="Run preconditioned BlackJAX NUTS after MAP")
    parser.add_argument(
        "--auto-escalate-nuts",
        action="store_true",
        help="Opt-in: escalate to preconditioned BlackJAX NUTS if Laplace/IS fails is_valid or ess < 400",
    )
    parser.add_argument("--nuts-chains", type=int, default=4)
    parser.add_argument("--nuts-warmup", type=int, default=200)
    parser.add_argument("--nuts-samples", type=int, default=200)
    parser.add_argument("--nuts-max-depth", type=int, default=8)
    parser.add_argument("--nuts-target-accept", type=float, default=0.85)
    parser.add_argument("--nuts-init-scale", type=float, default=1.2)
    parser.add_argument(
        "--unshielded-ambient-k",
        type=float,
        default=None,
        help="Explicit ambient radiation temperature [K] (e.g. 300.0) when passport.temperatures.screens is empty",
    )
    parser.add_argument(
        "--cold-lead-loss-fraction",
        type=float,
        default=None,
        help="Direct parasitic cold-lead loss fraction (mutually exclusive with r_cold_lead_ohm > 0)",
    )
    parser.add_argument(
        "--r-cold-lead-ohm",
        type=float,
        default=None,
        help="Total cold-lead resistance between 4-wire sense boundary and thermal anchor [Ohm]",
    )
    parser.add_argument(
        "--r-heater-ohm",
        type=float,
        default=None,
        help="Measured powered heater resistance [Ohm] (required > 0 when r_cold_lead_ohm > 0)",
    )
    parser.add_argument(
        "--g-mli-w-per-k",
        type=float,
        default=None,
        help="Linear MLI spacer conductance [W/K] distributed across copper zones by rad_fractions",
    )
    parser.add_argument("--code-version", type=str, default="cvtl-v2-sciml")
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    args = parser.parse_args(raw_argv)

    report = run_sciml_offline(
        args.journal,
        args.passport,
        args.config,
        output_dir=args.output,
        code_version=args.code_version,
        command=["python", "-m", "cvtl_v2.sciml", *raw_argv],
        start_s=args.start_s,
        end_s=args.end_s,
        grid_step_s=args.grid_step_s,
        starts=args.starts,
        lbfgs_maxiter=args.lbfgs_maxiter,
        newton_steps=args.newton_steps,
        compute_exact_hessian=not args.no_exact_hessian,
        solver=args.solver,
        step_mode=args.step_mode,
        is_draws=args.is_draws,
        use_nuts=args.nuts,
        auto_escalate_nuts=args.auto_escalate_nuts,
        nuts_chains=args.nuts_chains,
        nuts_warmup=args.nuts_warmup,
        nuts_samples=args.nuts_samples,
        nuts_max_depth=args.nuts_max_depth,
        nuts_target_accept=args.nuts_target_accept,
        nuts_init_scale=args.nuts_init_scale,
        unshielded_ambient_k=args.unshielded_ambient_k,
        cold_lead_loss_fraction=args.cold_lead_loss_fraction,
        r_cold_lead_ohm=args.r_cold_lead_ohm,
        r_heater_ohm=args.r_heater_ohm,
        g_mli_w_per_k=args.g_mli_w_per_k,
    )
    print(
        json.dumps(
            {
                "overall_status": report["suitability"]["overall_status"],
                "n_windows": len(report["windows"]),
                "output_dir": str(args.output),
            },
            ensure_ascii=False,
        )
    )
    return 0 if report["suitability"]["overall_status"] != "rejected" else 2
