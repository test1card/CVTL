"""Exact-real derivative and Taylor bounds for the nominal FORM-07 field."""

from fractions import Fraction as F

from formal.bench_a.check import Interval

from .accepted_execution import upward
from .certify_steps import series_range
from .defect import MASSES, RADIATION
from .kernels import TEMPERATURE_SUPPORT, moment_error


def exact_derivative_bounds(data, material):
    nodes = list(map(F, data["gl8_nodes"]))
    weights = list(map(F, data["gl8_weights"]))
    if list(map(F, data["conductivity_panels"])) != [F(i, 4) for i in range(5)]:
        raise ValueError("unexpected geometric panels for the derivative certificate")
    low, high = TEMPERATURE_SUPPORT
    width = high - low
    if not 0 < width < low:
        raise ValueError("geometric panel tangents require a positive narrow range")
    k = material.conductivity
    derivative = material.conductivity_derivative

    # Along each endpoint direction the geometric edge tangent is
    # f*edge/a or (1-f)*edge/b. The logarithm of a/b has magnitude <1,
    # so these tangents increase and decrease with f respectively.
    # Absolute width tangents therefore sum to one. Node tangents are
    # affine in the quadrature coordinate u.
    k_error = moment_error(k, nodes, weights, width)
    dk_error = moment_error(derivative, nodes, weights, width)
    weighted_dk_error = moment_error(derivative, nodes, weights, width, moment_offset=1)
    endpoint_error = k_error + width * (high / low * dk_error + weighted_dk_error)

    # Each flux is a difference of potentials of separate node enthalpies.
    # For potential U(T) and heat capacity m*c(T), the second derivative in
    # energy is U''/(m*c)^2 − U'*c'/(m^2*c^3). A transfer enters two rates.
    cp_min = series_range(material.capacity, Interval(low, high)).lo
    if not 0 < cp_min:
        raise ValueError("enthalpy Hessian requires positive heat capacity")
    hessian = [F(0)]  # the heater has constant heat capacity and linear links
    for mass, linear, geometry, radiation in zip(
        MASSES,
        map(F, ("3.5", "0", "1.05")),
        map(F, (".010", ".055", ".045")),
        RADIATION,
        strict=True,
    ):
        slope = linear + geometry * k.norm() + 4 * radiation * high**3
        curvature = geometry * derivative.norm() + 12 * radiation * high**2
        hessian.append(
            upward(
                2
                * (
                    curvature / cp_min**2
                    + slope * material.capacity_lipschitz / cp_min**3
                )
                / mass**2
            )
        )
    return {
        "conductivity_endpoint_quadrature_jvp_error_W_m_K": upward(endpoint_error),
        "thermal_enthalpy_hessian_l1_bound_W_J2": hessian,
    }
