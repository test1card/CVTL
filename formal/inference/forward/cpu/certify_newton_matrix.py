"""Absolute induced 1-norm error for actual seven-state FORM-07 residual matrix."""

import itertools
import json
from fractions import Fraction as F

from formal.inference.forward.accepted_execution import (
    ABS_ROUNDING,
    STORED_ENERGY_NORM_J,
    STORED_RATE_NORM_W,
    gamma,
    upward,
)
from formal.inference.forward.certify_steps import read_tableau
from formal.inference.forward.cpu.certify_log import B, I
from formal.inference.forward.defect import MASSES, RADIATION
from formal.inference.forward.floating_decoder import certify_decoder
from formal.inference.forward.floating_kernels import (
    forcing_rounding,
    geometric_edge_rounding,
)
from formal.inference.forward.floating_rates import (
    THERMAL_COEFFICIENTS,
    contact_conductance,
)
from formal.inference.forward.kernels import KERNEL_INPUTS
from formal.inference.forward.material import bounds
from formal.inference.forward.newton_derivatives import exact_derivative_bounds

from .copper_jvp import copper_jvp_bound, exact, minus, mul, neg, plus, pt


def contact_jvp_bound(data):
    weights = list(map(F, data["gl8_weights"]))
    nodes = list(map(F, data["gl8_nodes"]))
    assert (
        len(weights) == len(nodes) == 8
        and all(0 < x < 1 for x in nodes)
        and min(weights) > 0
    )
    mass = F(".15")
    cpmin = F(".383397")
    cp_err = F("8.881e-15") + F(".195555") * F("2.48e-14")
    dt = (1 + gamma(8)) / (mass * (cpmin - cp_err))
    # beta is independent of every state and every stage-rate tangent.
    # Frozen spline and support checks are shared with the verified rate path.
    point_err = contact_conductance(data)
    assert point_err < F("3.76e-15")
    c = []
    for raw_row in data["contact_spline_basis"][0][:-1]:
        row = list(map(F, raw_row))
        c.append(
            F(".801") * (abs(sum(row)) + gamma(4) * sum(map(abs, row)))
            + 8 * ABS_ROUNDING
        )
    dx = F(".74")
    derivative = ((3 * c[0] * dx + 2 * c[1]) * dx + c[2]) * (1 + gamma(16)) + F(
        2
    ) ** -900
    cvar = F("1.051") * derivative / F("7.8") * (1 + gamma(16)) + F(2) ** -900
    # In a strict order, only [4,15] has nonzero width or width tangent.
    # Inactive clip/constant tangent edges are exact. Active sampled abscissa tangent
    # is either x * dt or (1-x) * dt. Unit-temperature normalization below
    # bounds split formation dt+(−dt)*x allowing 2u absolute slack.
    span = F(".301")
    g = F("1.05")
    WS = sum(weights)
    # Normalize by positive decoded temperature tangent. Contraction-safe roundoff
    # for the products of tangents, quadrature reduction and both product rule terms;
    # all addition input magnitudes sum to <= (1+2u)*G + span*cvar*(1+2u).
    coeff_err = (point_err + span * cvar * (1 + gamma(4))) * WS + abs(WS - 1) * g
    coeff_err += (
        gamma(32) * WS * (g + point_err + span * cvar * (1 + gamma(4))) + F(2) ** -900
    )
    # Included actual mass encoding, one inverse / calculation and multiplier.
    dterr = (F(1) / (mass * cpmin)) * (
        gamma(8) + cp_err / (cpmin - cp_err) * (1 + gamma(8))
    ) + F(2) ** -900
    contact_h_err = dt * coeff_err + g * dterr
    assert coeff_err < F("8e-15") and contact_h_err < F("1e-12")
    return contact_h_err


def matrix_error_budget(data):
    m = bounds()
    decoder = certify_decoder(data, m)
    assert decoder["decoder_error_bound_K"] < F("2.48e-14")
    assert decoder["cp_error_J_kg_K"] < F("8.881e-15")
    assert geometric_edge_rounding() < F("2e-14")
    assert forcing_rounding(data) < F("1e-14")
    grid, _, A = read_tableau(data)
    ds = [b - a for a, b in itertools.pairwise(grid)]
    q = max(dt * row[i] for dt in ds for i, row in enumerate(A))
    assert q <= F(".521")
    # Nonzero tangent seeds are bounded away from underflow. The 2^-900
    # floor in the normalized JVP arithmetic dominates subnormal roundoff
    # after division by q*(dT/dH), for every nonzero dual direction.
    assert min(dt * row[i] for dt in ds for i, row in enumerate(A) if row[i]) > F(
        ".00051"
    )
    # Thermal coordinate bound only. Ep does not enter f and has zero derivative.
    asum = max(sum(map(abs, row)) for row in A)
    psum = max(sum(abs(F(x)) for x in row) for row in data["tableau_predictor"])
    prior = STORED_RATE_NORM_W
    absolute = STORED_ENERGY_NORM_J
    amax = max(row[i] for i, row in enumerate(A))
    # For each component on a stage with accepted prior rates, |k| <= 1+psum*prior:
    # includes initial predictor and all previously established radii <=1 W.
    fp = (
        gamma(32) * (absolute + max(ds) * (asum * prior + amax * (psum * prior + 1)))
        + 2**20 * ABS_ROUNDING
    )
    assert fp < F("2e-13")
    stage = F("2e-13")
    cpmin = F(".383397")
    cplip = F(".195555")
    assert m.capacity_lower >= cpmin and m.capacity_lipschitz <= cplip
    assert m.conductivity.norm() < 1320 and m.conductivity_derivative.norm() < 156
    assert stage / (min(MASSES) * cpmin) < F("5e-12")
    # The entire segment from rounded H to B+qk is in [7.5,8.5] K even if the
    # latter lies 5e-12 K beyond the strict predicate's nominal support.
    hs = []
    amp = []
    for mass, linear, geom, rad in zip(
        MASSES,
        [F("3.5"), F(0), F("1.05")],
        [F(".010"), F(".055"), F(".045")],
        RADIATION,
    ):
        slope = linear + geom * 1320 + 4 * rad * F("8.5") ** 3
        curvature = geom * 156 + 12 * rad * F("8.5") ** 2
        hs.append(2 * (curvature / cpmin**2 + slope * cplip / cpmin**3) / mass**2)
        amp.append(2 * slope / (mass * cpmin))
    hess = max(hs)
    jmag = max(amp + [2 * (F("3.5") + F(".002")) / 5])
    state = hess * stage
    copper = copper_jvp_bound(data)
    real = exact_derivative_bounds(data, m)[
        "conductivity_endpoint_quadrature_jvp_error_W_m_K"
    ]
    copper_quad = (
        max(
            2 * g / (mass * cpmin)
            for g, mass in zip([F(".010"), F(".055"), F(".045")], MASSES)
        )
        * real
    )
    contact_gap = 2 * contact_jvp_bound(data)  # bottom thermal loss, qc cumulative gain
    ghf, scale, area, wire = THERMAL_COEFFICIENTS
    assert ghf == F("3.5") and scale == 1
    assert abs(wire - F(".002")) <= gamma(4) * F(".002")
    assert abs(area - F(".0015")) <= gamma(8) * F(".0015")
    # Bounds linear and radiative JVP vs ideal at the represented old energies.
    terr = F("2.48e-14")
    dcp = F("8.881e-15") + cplip * terr
    dtr = dcp / (cpmin - dcp) * (1 + gamma(8)) + gamma(8)
    dmax = 1 / (min(MASSES) * cpmin)
    linear = 2 * ((F("3.5") + F(".002")) * dmax * (dtr + gamma(8)) + F(2) ** -900)
    # The JVP HLO uses -R*Tdot*(S+T)+R*(S-T)*Tdot before multiplying by S²+T²,
    # then adds R*(S-T)*(S+T)*(2T)*Tdot. The exact derivative is -4RT³*Tdot
    # independently of S; wide screen/temperature boxes avoid relying on cancellation.
    screen = B(I(F("7.8"), F("8.3")), F("1e-14"))
    temp = B(I(F("7.95"), F("8.2")), terr)
    rad_gap = F(0)
    for r, mass in zip(RADIATION, MASSES):
        coef = B(pt(r), r * gamma(16) + F(2) ** -900)
        dt = B(pt(1), dtr)
        diff = minus(screen, temp)
        add = plus(screen, temp)
        part_rad = mul(coef, diff)
        left = plus(mul(mul(coef, neg(dt)), add), mul(part_rad, dt))
        right = mul(mul(part_rad, add), mul(mul(exact(2), temp), dt))
        sq = plus(mul(screen, screen), mul(temp, temp))
        rj = plus(mul(left, sq), right)
        rad_gap = max(rad_gap, 2 * rj.e / (mass * cpmin))
    primitives = copper + copper_quad + contact_gap + linear + rad_gap
    # The exact block incidence has 2 entries (+/-) for every affected transfer,
    # including the background and contact counter rows. Sum arithmetic allows
    # up to 64 rounded ops on any path from a transfer to the residual output.
    # Convert qhat*J to q*J; q derives from a step subtraction then diagonal multiply.
    assembly = (
        gamma(64) * (1 + (1 + gamma(4)) * q * (jmag + primitives))
        + 2**30 * ABS_ROUNDING
    )
    qgap = q * gamma(4) * (jmag + primitives)
    result = q * (primitives + state) + qgap + assembly
    assert result < F("1.014e-8")
    return {
        k: upward(v)
        for k, v in {
            "qmax": q,
            "jmag": jmag,
            "hessian": hess,
            "stage_precursor": fp,
            "stage_state_J": stage,
            "J_state_displacement": state,
            "J_copper": copper,
            "J_realGL": copper_quad,
            "J_contact": contact_gap,
            "J_linear": linear,
            "J_radiation": rad_gap,
            "J_primitive_total": primitives,
            "A_assembly": assembly,
            "A_q": qgap,
            "A_error": result,
        }.items()
    }


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run the Newton matrix certificate without Python -O")
    print(
        json.dumps(
            {
                key: str(v)
                for key, v in matrix_error_budget(
                    json.loads(KERNEL_INPUTS.read_text())
                ).items()
            },
            indent=2,
        )
    )
