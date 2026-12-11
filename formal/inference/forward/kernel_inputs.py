"""Read the nominal FORM-07 quadrature and forcing data from the SciML fixture."""

import hashlib
import inspect
import json
import sys
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "python/src")]

import diffrax
import numpy as np
import optimistix
from cvtl_v2.sciml import physics
from cvtl_v2.sciml.model import _build_graded_step_grid
from diffrax import _local_interpolation
from diffrax._solver import runge_kutta
from optimistix import _misc
from reproduce_posterior_fixture import GRID, STAGE_B, STAGE_C, WINDOW, setup


def execution_options(model):
    closure = inspect.getclosurevars(model._simulate_with_diag).nonlocals
    solver = closure["solver"]
    root = solver.root_finder
    return {
        "controller": type(closure["controller"]).__name__,
        "solver": type(solver).__name__,
        "root_finder": type(root).__name__,
        "root_atol": root.atol,
        "root_rtol": root.rtol,
        "root_iterations_limit": solver.root_find_max_steps,
        "root_norm": root.norm.__name__,
        "cauchy_termination": root.cauchy_termination,
        "fsal": solver.tableau.fsal,
        "ssal": solver.tableau.ssal,
        "interpolation": solver.interpolation_cls.__qualname__,
    }


def decoder_prefix_snapshot(model, index):
    # These are the captured host doubles passed as weighted-cp data to the
    # compiled solver. The in-solver reduction and cumsum round separately.
    simulate = inspect.getclosurevars(model._simulate_with_diag).nonlocals
    prefix = inspect.getclosurevars(simulate["prefix_fn"]).nonlocals
    weighted = np.asarray(prefix["quad_w_cp"], dtype=np.float64)
    if not np.all(np.isfinite(weighted)) or not np.all(weighted > 0):
        raise ValueError("unexpected nominal prefix terms")
    sums = [sum(map(Fraction, row)) for row in weighted]
    return {
        "weighted_cp_shape": list(weighted.shape),
        "weighted_cp_sha256": hashlib.sha256(
            weighted.astype("<f8").tobytes()
        ).hexdigest(),
        "min_cell_sum_J_kg": str(min(sums)),
        "all_cell_sum_J_kg": str(sum(sums)),
        "before_active_cell_sum_J_kg": str(sum(sums[:index])),
        "through_active_cell_sum_J_kg": str(sum(sums[: index + 1])),
    }


def freeze():
    models = [setup(index, 0.5e-9) for index in range(2)]
    if not all(
        model.solver == "kvaerno5"
        and model.step_mode == "fixed"
        and model.smooth_forcing
        and not model.fit_rrr
        and not model.background_unknown
        and model.heater_cp_table is None
        and np.all(model.initial_k == 8.0)
        and np.all(model.ss304_mass_by_node == 0.0)
        and np.array_equal(model.assembly[:4], [0.12, 0.70, 0.15, 5.0])
        and np.array_equal(model.assembly[4:], [0.010, 0.045])
        and np.array_equal(model.rad_fractions, [0.25, 0.55, 0.20])
        and model.topology == "serial"
        and model.effective_cold_lead_fraction == model.g_mli_w_per_k == 0.0
        and np.all(model.theta0[:8] == 0.0)
        and np.all(model.theta0[12:] == 0.0)
        and np.array_equal(model.prior_cholesky, np.eye(len(model.theta0)))
        and np.all(model.forcing[:, 3] == model.forcing[0, 3])
        for model in models
    ):
        raise ValueError("unexpected FORM-07 model options")
    # Same construction as _enthalpy_ops, which closes over its local grid.
    grid = np.unique(
        np.r_[
            np.geomspace(physics._T_EXT_MIN, physics._T_EXT_MAX, physics._H_GRID_N + 1),
            np.asarray(models[0].knots_k, dtype=float),
            4.0,
            300.0,
        ]
    )
    i = np.searchsorted(grid, 8.0, side="right") - 1
    lo, hi = grid[i : i + 2]
    width = hi - lo
    step_grid = _build_graded_step_grid(
        GRID,
        np.empty(0),
        max_dt_s=models[0].effective_max_dt_s,
        n_sub_jump=models[0].effective_n_sub_jump,
    )
    options = [execution_options(model) for model in models]
    if options[0] != options[1]:
        raise ValueError("the two FORM-07 cases require the same execution settings")
    prefixes = [decoder_prefix_snapshot(model, i) for model in models]
    if prefixes[0] != prefixes[1]:
        raise ValueError("the two FORM-07 cases have different nominal prefix inputs")
    knots = (4.0, 15.0, 60.0, 300.0)
    if not all(tuple(model.knots_k) == knots for model in models):
        raise ValueError("unexpected FORM-07 contact knots")
    if not np.array_equal(models[0].theta0[8:12], models[1].theta0[8:12]):
        raise ValueError("the two FORM-07 cases have different thermal coefficients")
    spline_basis, log_knots = physics._natural_cubic_basis(knots)
    sources = {
        module.__name__: hashlib.sha256(
            Path(inspect.getsourcefile(module)).read_bytes()
        ).hexdigest()
        for module in (
            runge_kutta,
            _local_interpolation,
            _misc,
            inspect.getmodule(optimistix.Newton),
        )
    }
    return {
        "execution_options": options[0],
        "execution_dependency_versions": {
            name: version(name)
            for name in ("diffrax", "optimistix", "lineax", "jax", "jaxlib")
        },
        "execution_sources_sha256": sources,
        "step_grid_s": step_grid.tolist(),
        "stage_abscissae": [0.0, *diffrax.Kvaerno5.tableau.c.tolist()],
        "tableau_lower": [row.tolist() for row in diffrax.Kvaerno5.tableau.a_lower],
        "tableau_diagonal": diffrax.Kvaerno5.tableau.a_diagonal.tolist(),
        "tableau_output": diffrax.Kvaerno5.tableau.b_sol.tolist(),
        "tableau_predictor": [
            row.tolist() for row in diffrax.Kvaerno5.tableau.a_predictor
        ],
        "decoder_cell_K": [float(lo), float(hi)],
        "decoder_prefix": prefixes[0],
        "prefix_cell_nodes_K": (lo + width * physics._GL8_X).tolist(),
        "prefix_cell_weights_K": (width * physics._GL8_W).tolist(),
        "gl5_nodes": physics._GL5_X.tolist(),
        "gl5_weights": physics._GL5_W.tolist(),
        "gl8_nodes": physics._GL8_X.tolist(),
        "gl8_weights": physics._GL8_W.tolist(),
        "conductivity_panels": physics._PANEL4_FRACS.tolist(),
        "contact_spline_basis": spline_basis.tolist(),
        "contact_spline_log_knots": log_knots.tolist(),
        "source_log_coefficients": models[0].theta0[8:12].tolist(),
        "forcing_grid_s": GRID.tolist(),
        "forcing_coefficients": [model._pchip.tolist() for model in models],
        "target_window_s": WINDOW[0],
        "stage_capacity_J_K": STAGE_C,
        "stage_background_W": STAGE_B,
        "stage_forcing_K": [model.forcing[:, 0].tolist() for model in models],
        "heater_power_W": [float(model.forcing[0, 3]) for model in models],
    }


if __name__ == "__main__":
    print(json.dumps(freeze(), indent=2, allow_nan=False))
