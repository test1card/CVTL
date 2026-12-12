"""One-stage inexact Newton enclosure in the six rebased energies plus heater counter."""

from fractions import Fraction as F

from .accepted_execution import ABS_ROUNDING, UNIT

JACOBIAN_DEFECT = F("1e-5")
RATE_EQUATION_DEFECT_W = F("1e-8")
SOLVE_RELATIVE_DEFECT = F("7e-10")
SOLVE_ABSOLUTE_DEFECT_W = F("1e-25")
NEWTON_COORDINATES = 7


def implicit_tableau_inverse(tableau):
    """Inverse of the six nonzero-diagonal rows, restricted to those columns."""
    inverse = []
    for i in range(1, len(tableau)):
        row = []
        for j in range(1, i + 1):
            previous = sum(tableau[i][k] * inverse[k - 1][j - 1] for k in range(j, i))
            row.append((F(i == j) - previous) / tableau[i][i])
        inverse.append(row)
    return inverse


def accepted_rate_from_tableau(
    inverse_row,
    A,
    dt,
    incoming_error,
    fsal_rate_error,
    old_error,
    assembly_error,
    q_correction,
    trial_defects,
):
    # The upper-triangular entries of this inverse are identically zero.
    # Common incoming enthalpy and the single FSAL rate occur in every row.
    w = inverse_row
    c0 = sum(v * A[j][0] for j, v in enumerate(w, 1))
    row_error = sum(
        abs(v) * (old_error + assembly_error + q_correction + trial_defects[j])
        for j, v in enumerate(w, 1)
    )
    return (row_error + abs(sum(w)) * incoming_error) / dt + abs(c0) * fsal_rate_error


def taylor_bound(curvatures, component_errors, shared_error):
    terms = list(zip(curvatures, component_errors, strict=True))
    # Coordinate errors are <= d_j + e_j with sum e_j <= shared. All three are
    # nonnegative. Maximize the separable convex quadratic at simplex vertices.
    return sum(m * x * x / 2 for m, x in terms) + max(
        m * (x * shared_error + shared_error**2 / 2) for m, x in terms
    )


def enclose_updates(
    curvatures,
    predictor_errors,
    shared_predictor,
    base_error,
    q,
    lipschitz,
    predictor_rate_gap,
    *,
    trial_rate_norm,
    rhs_error,
):
    # The ideal preconditioned Jacobian times the base discrepancy has
    # l1-to-linfty norm <= min(L,1/q).
    beta = min(lipschitz, 1 / q) * base_error
    matrix_norm = 1 + q * lipschitz + JACOBIAN_DEFECT

    def advance(energy_offsets, shared, gap):
        remainder = taylor_bound(curvatures, energy_offsets[1:], shared)
        old_rate_norm = trial_rate_norm + gap
        evaluated_norm = trial_rate_norm + lipschitz * (sum(energy_offsets) + shared)
        floor = NEWTON_COORDINATES * ABS_ROUNDING
        residual_error = (
            rhs_error + UNIT * (old_rate_norm + evaluated_norm + rhs_error) + floor
        )
        if (
            1 - JACOBIAN_DEFECT < F(".9")
            or matrix_norm > 2000
            or old_rate_norm + evaluated_norm + residual_error > 50
        ):
            raise ValueError("the Newton linear system exceeds the CPU solve contract")
        # Bound the unrounded correction before charging the rounded update.
        # The same ideal inverse has induced 1-norm one, and ||q S J||_1 <= 2.
        correction = (
            gap
            + remainder
            + min(lipschitz, 2 / q) * base_error
            + residual_error
            + SOLVE_ABSOLUTE_DEFECT_W
        ) / (1 - JACOBIAN_DEFECT - SOLVE_RELATIVE_DEFECT)
        equation_defect = (
            residual_error
            + SOLVE_ABSOLUTE_DEFECT_W
            + SOLVE_RELATIVE_DEFECT * correction
            + matrix_norm * (UNIT * (old_rate_norm + correction) + floor)
        )
        if equation_defect > RATE_EQUATION_DEFECT_W:
            raise ValueError("the correction equation exceeds its defect budget")
        # gap is a bound for the old minus trial rate in l1. Absorb the unknown
        # new minus trial rate via ||delta||_1 <= 7 ||delta||_infty.
        radius = (beta + remainder + RATE_EQUATION_DEFECT_W + JACOBIAN_DEFECT * gap) / (
            1 - NEWTON_COORDINATES * JACOBIAN_DEFECT
        )
        return radius, equation_defect

    first, first_defect = advance(
        predictor_errors, shared_predictor, predictor_rate_gap
    )
    radius = 2 * first
    following, following_defect = advance(
        [q * radius] * 4,
        base_error,
        NEWTON_COORDINATES * radius,
    )
    if following > radius:
        raise ValueError("Newton update may escape the proposed invariant")
    return first, radius, following, max(first_defect, following_defect)
