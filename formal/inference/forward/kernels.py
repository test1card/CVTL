"""Exact-real quadrature, copper decoder and right-hand-side bounds for FORM-07."""

import hashlib
import json
from fractions import Fraction as F
from itertools import pairwise
from math import comb
from pathlib import Path

from .defect import EXPERIMENTS, RADIATION

KERNEL_INPUTS = Path(__file__).with_name("kernel-inputs.json")
TEMPERATURE_SUPPORT = F("7.95"), F("8.2")
TIME_END = F(31)  # includes the latest overshooting Kvaerno5 stage
DECODER_ERROR = F("1.003e-16")


def moment_error(series, nodes, weights, width, *, moment_offset=0):
    """Bound the normalized quadrature error, optionally weighted by u^offset."""
    if (
        moment_offset < 0
        or len(nodes) != len(weights)
        or not nodes
        or any(
            not 0 <= node <= 1 or weight < 0
            for node, weight in zip(nodes, weights, strict=True)
        )
    ):
        raise ValueError("invalid normalized quadrature samples")
    moments = [
        abs(F(1, k + 1) - sum(w * x**k for w, x in zip(weights, nodes, strict=True)))
        for k in range(moment_offset, moment_offset + len(series.a))
    ]
    # Substitute x=2(T-8)=A+B*u, |A|<=1, |B|<=2*width.
    polynomial = sum(
        abs(coefficient)
        * sum(comb(j, k) * (2 * width) ** k * moments[k] for k in range(j + 1))
        for j, coefficient in enumerate(series.a)
    )
    return polynomial + series.e * (1 + sum(weights))


def boundary_error(grid, tables):
    """Enclose the frozen PCHIP curves and their tangent tails through TIME_END."""
    worst = F(0)
    if grid != [0, 10, 20, 30]:
        raise ValueError("unexpected forcing grid")
    for cells, (_, slope) in zip(tables, EXPERIMENTS, strict=True):
        for (start, stop), matrix in zip(pairwise(grid), cells, strict=True):
            width = stop - start
            for i, column in enumerate(zip(*matrix, strict=True)):
                ramp = slope if i == 0 else F(0)
                c3, c2, c1, c0 = map(F, column)
                terms = [c0 - (8 + ramp * start), c1 - ramp, c2, c3]
                error = sum(abs(c) * width**k for k, c in enumerate(terms))
                if stop == grid[-1]:
                    derivative_error = sum(
                        abs(c) * k * width ** (k - 1) for k, c in enumerate(terms) if k
                    )
                    error += (TIME_END - stop) * derivative_error
                worst = max(worst, error)
    # For T >= 7.9 K, softplus adds at most 0.05 exp(-118) <= 0.05 / 2^118.
    if 8 - TIME_END * F(".003") - worst < F("7.9"):
        raise ValueError("boundary trace leaves the verified softplus region")
    return worst + F(".05") / 2**118


def certify(material):
    raw = KERNEL_INPUTS.read_bytes()
    data = json.loads(raw)
    step_grid = list(map(F, data["step_grid_s"]))
    stage_coordinates = list(map(F, data["stage_abscissae"]))
    if (
        len(step_grid) != 21
        or step_grid[0] != 0
        or step_grid[-1] != 30
        or any(a >= b for a, b in pairwise(step_grid))
        or len(stage_coordinates) != 7
    ):
        raise ValueError("unexpected fixed Kvaerno5 tableau or grid")
    stage_times = [
        a + c * (b - a) for a, b in pairwise(step_grid) for c in stage_coordinates
    ]
    if min(stage_times) < 0 or max(stage_times) > TIME_END:
        raise ValueError("fixed stage times leave the verified forcing interval")
    lo, hi = map(F, data["decoder_cell_K"])
    low, high = TEMPERATURE_SUPPORT
    width = hi - lo
    if not F("7.763") <= lo < low <= high < hi or not (
        lo <= F("7.764") and F("8.408") <= hi <= F("8.409") and width <= F("0.644741")
    ):
        raise ValueError("anchor cell does not meet the decoder theorem")
    nodes5 = list(map(F, data["gl5_nodes"]))
    weights5 = list(map(F, data["gl5_weights"]))
    nodes8 = list(map(F, data["gl8_nodes"]))
    weights8 = list(map(F, data["gl8_weights"]))
    prefix_nodes = [(F(t) - lo) / width for t in data["prefix_cell_nodes_K"]]
    prefix_weights = [F(w) / width for w in data["prefix_cell_weights_K"]]
    if list(map(F, data["conductivity_panels"])) != [F(i, 4) for i in range(5)]:
        raise ValueError("unexpected conductivity panel layout")

    cp = material.capacity
    gl5_error = moment_error(cp, nodes5, weights5, width)
    gl8_error = moment_error(cp, nodes8, weights8, width)
    prefix_error = width * moment_error(cp, prefix_nodes, prefix_weights, width)
    # Initialization also applies the 2.1 K softplus floor at 8 K.
    initial_floor = F(".05") / 2**118
    initial_error = (8 - lo + initial_floor) * gl8_error + cp.norm() * initial_floor
    if not (
        gl5_error <= F("5.288e-17")
        and initial_error <= F("4.1e-18")
        and prefix_error <= F("3.274e-17")
        and material.capacity_lower >= F(".383397")
        and material.capacity_lipschitz <= F(".195555")
        and (8 - low) * cp.norm() <= F(".03")
        and (high - 8) * cp.norm() <= F(".12")
    ):
        raise ValueError(
            "the material and quadrature bounds do not meet the decoder theorem"
        )

    k_error = moment_error(material.conductivity, nodes8, weights8, F(1))
    boundary = boundary_error(
        list(map(F, data["forcing_grid_s"])), data["forcing_coefficients"]
    )
    # All endpoint temperatures are inside [7.5,8.5]. Each internal transfer
    # appears with opposite signs in two coordinates, including the counters.
    contact = F("1.05") * (DECODER_ERROR + boundary + abs(1 - sum(weights8)))
    heat_a = F("3.5") * (initial_floor + DECODER_ERROR)
    copper = F(".055") * (2 * material.conductivity.norm() * DECODER_ERROR + k_error)
    wire = F(".002") * (initial_floor + boundary)
    radiation = sum(RADIATION) * 4 * F("8.5") ** 3 * (DECODER_ERROR + boundary)
    heater = F(".07") * F(".02") / 2**50  # positive softplus offset at input 1
    gap = heater + 2 * (contact + heat_a + copper + wire + radiation)
    return {
        "kernel_inputs_sha256": hashlib.sha256(raw).hexdigest(),
        "state_temperature_support_K": TEMPERATURE_SUPPORT,
        "time_support_s": [F(0), TIME_END],
        "real_kvaerno5_stage_time_range_s": [min(stage_times), max(stage_times)],
        "decoder_cell_K": [lo, hi],
        "gl5_cp_error_per_K_J_kg_K": gl5_error,
        "gl8_cp_error_per_K_J_kg_K": gl8_error,
        "gl8_precomputed_cell_error_J_kg": prefix_error,
        "gl8_initial_error_J_kg": initial_error,
        "capacity_lipschitz_J_kg_K2": material.capacity_lipschitz,
        "decoder_abs_error_K": DECODER_ERROR,
        "gl8_conductivity_error_per_K_W_m_K": k_error,
        "forcing_abs_error_K": boundary,
        "nominal_real_rhs_l1_error_W": gap,
        "nominal_real_rhs_error_by_flux_W": {
            "contact": contact,
            "heater_to_copper": heat_a,
            "within_copper": copper,
            "wire": wire,
            "radiation": radiation,
            "heater_source": heater,
        },
    }
