"""Read the nominal FORM-07 quadrature and forcing data from the SciML fixture."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "python/src")]

import diffrax
import numpy as np
from cvtl_v2.sciml import physics
from cvtl_v2.sciml.model import _build_graded_step_grid
from reproduce_posterior_fixture import GRID, setup


def freeze():
    models = [setup(index, 0.5e-9) for index in range(2)]
    if not all(
        model.solver == "kvaerno5"
        and model.step_mode == "fixed"
        and model.smooth_forcing
        and not model.fit_rrr
        and not model.background_unknown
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
    return {
        "step_grid_s": step_grid.tolist(),
        "stage_abscissae": [0.0, *diffrax.Kvaerno5.tableau.c.tolist()],
        "tableau_lower": [row.tolist() for row in diffrax.Kvaerno5.tableau.a_lower],
        "tableau_diagonal": diffrax.Kvaerno5.tableau.a_diagonal.tolist(),
        "tableau_output": diffrax.Kvaerno5.tableau.b_sol.tolist(),
        "decoder_cell_K": [float(lo), float(hi)],
        "prefix_cell_nodes_K": (lo + width * physics._GL8_X).tolist(),
        "prefix_cell_weights_K": (width * physics._GL8_W).tolist(),
        "gl5_nodes": physics._GL5_X.tolist(),
        "gl5_weights": physics._GL5_W.tolist(),
        "gl8_nodes": physics._GL8_X.tolist(),
        "gl8_weights": physics._GL8_W.tolist(),
        "conductivity_panels": physics._PANEL4_FRACS.tolist(),
        "forcing_grid_s": GRID.tolist(),
        "forcing_coefficients": [model._pchip.tolist() for model in models],
    }


if __name__ == "__main__":
    print(json.dumps(freeze(), indent=2, allow_nan=False))
