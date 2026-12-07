"""Offline CLI for validated CVTL v2 SciML estimation with cryptographic receipts and suitability gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..contracts import (
    ContractError,
    build_receipt,
    load_inference_config,
    load_journal,
    load_passport,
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


def run_sciml_offline(
    journal_path: str | Path,
    passport_path: str | Path,
    config_path: str | Path,
    *,
    output_dir: str | Path,
    code_version: str = "cvtl-v2-sciml",
    start_s: float | None = None,
    end_s: float | None = None,
    grid_step_s: float = 10.0,
    starts: int = 3,
    lbfgs_maxiter: int = 80,
    newton_steps: int = 10,
    compute_exact_hessian: bool = True,
    is_draws: int = 512,
    use_nuts: bool = False,
    nuts_chains: int = 4,
    nuts_warmup: int = 200,
    nuts_samples: int = 200,
) -> dict:
    """Run validated offline SciML inference from canonical journal v1 + passport v1 + inference-config v1.

    Strictly isolates held-out channels (Tf_check), writes a cryptographic receipt binding
    input SHA-256 hashes, and enforces an explicit computational/identifiability/metrological
    suitability decision record.
    """
    journal = load_journal(journal_path)
    passport = load_passport(passport_path)
    config = load_inference_config(config_path)

    target_qty = config["target_quantity"]
    boundary_mode = config["model"]["boundary_mode"]
    if target_qty != "q_c" or boundary_mode != "stage2_boundary":
        raise ContractError(
            "BayesV2Model supports target_quantity == 'q_c' with boundary_mode == 'stage2_boundary' only; "
            f"got target_quantity={target_qty!r}, boundary_mode={boundary_mode!r}"
        )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    receipt = build_receipt(
        journal_path,
        passport_path,
        config_path,
        code_version,
        output_dir=out_path,
    )

    seed = int(config["seed"])
    win_cfg = config["windows"]
    lengths_s = tuple(float(x) for x in win_cfg["lengths_s"])
    step_s = float(win_cfg["step_s"])
    model_cfg = config["model"]
    params_cfg = model_cfg.get("parameters", {})
    knots_k = tuple(float(x) for x in model_cfg["spline_nodes"]) if "spline_nodes" in model_cfg else (4.0, 15.0, 60.0, 300.0)
    corr_sd = 0.0 if config["noise_model"] == "white" else float(params_cfg.get("corr_sd_k", 0.020))
    white_sd = float(params_cfg.get("white_sd_k", 0.015))
    tau_s = float(params_cfg.get("tau_s", 25.0))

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
    )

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

    nuts_res = None
    if use_nuts:
        nuts_res = sample_preconditioned_nuts(
            model,
            map_res,
            y_obs,
            mask,
            n_chains=nuts_chains,
            n_warmup=nuts_warmup,
            n_samples=nuts_samples,
            seed=seed + 202,
        )
        draws_z = nuts_res["samples"].reshape(-1, model.dimension)
        draw_w = np.full(len(draws_z), 1.0 / len(draws_z), dtype=float)
        sampler_used = "preconditioned_nuts"
    else:
        draws_z = np.asarray(is_res["samples"], dtype=float)
        draw_w = np.asarray(is_res["weights"], dtype=float)
        sampler_used = "laplace_student_t_is"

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
    suitability = assess_inference_suitability(
        map_res=map_res,
        is_res=is_res if not use_nuts else None,
        nuts_res=nuts_res,
        ppc_res=ppc_res,
        adapter_meta=meta,
    )

    windows_out = []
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

    report = {
        "schema_version": 1,
        "kind": "cvtl_v2_sciml_offline_report",
        "boundary": passport["boundary"],
        "target_quantity": target_qty,
        "sampler": sampler_used,
        "receipt": receipt,
        "adapter_meta": {
            "sensor_names": meta["sensor_names"],
            "sensor_nodes": meta["sensor_nodes"],
            "topology": meta["topology"],
            "n_usable_obs": int(meta["n_usable_obs"]),
            "has_watt_excitation": bool(meta["has_watt_excitation"]),
            "scale_identifiable": bool(meta["scale_identifiable"]),
            "pure_cooldown_zero_power": bool(meta["pure_cooldown_zero_power"]),
            "exact_energy_total_J": float(meta["exact_energy_total_J"]),
            "screen_fallback_to_t1": bool(meta["screen_fallback_to_t1"]),
            "t1_fallback_to_t2": bool(meta["t1_fallback_to_t2"]),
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
                "n_divergences": int(nuts_res["n_divergences"]),
                "diagnostic_invalid_coords": list(nuts_res.get("diagnostic_invalid_coords", ())),
            }
        ),
        "ppc_summary": {
            "raw_rmse_K": float(ppc_res["raw_rmse_K"]),
            "ppc_rmse_p_value": float(ppc_res["ppc_rmse_p_value"]),
            "max_abs_acf_lag1": float(ppc_res["max_abs_acf_lag1"]),
            "whitened_innov_sd": float(ppc_res["whitened_innov_sd"]),
            "eta_posterior": ppc_res["eta_posterior"],
        },
        "suitability": suitability,
        "windows": windows_out,
    }
    (out_path / "sciml_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    return report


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
    parser.add_argument("--is-draws", type=int, default=512)
    parser.add_argument("--nuts", action="store_true", help="Run preconditioned BlackJAX NUTS after MAP")
    parser.add_argument("--code-version", type=str, default="cvtl-v2-sciml")
    args = parser.parse_args(argv)

    report = run_sciml_offline(
        args.journal,
        args.passport,
        args.config,
        output_dir=args.output,
        code_version=args.code_version,
        start_s=args.start_s,
        end_s=args.end_s,
        grid_step_s=args.grid_step_s,
        starts=args.starts,
        is_draws=args.is_draws,
        use_nuts=args.nuts,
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
