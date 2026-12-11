"""Transfer FORM-07 quantiles to an uncertain constant screen-temperature offset."""

import argparse
import json
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from math import isqrt
from pathlib import Path

from formal.inference.certify_schedule_posterior import (
    Interval,
    exp_negative,
    outward,
    point,
)

from .defect import RADIATION
from .screen_barrier import SHIFTS_K_W, verify_temperature_barrier

SCREEN_K = F(8)
CUTOFF = 8
SHELLS_PER_SIGMA = 8
CELLS_PER_SHELL = 4
PRIOR_RATE = F(2)
ARCHIVE_RATE_CEILING = F(6)


def radiation_difference(offset_K):
    """Total incoming power difference for either sign of a bounded offset."""
    # At screen temperatures >=8 K the smooth 2 K floor adds at most 1e-12 K.
    # For negative offsets the floor only reduces the cold-side difference.
    return sum(RADIATION) * ((SCREEN_K + offset_K + F("1e-12")) ** 4 - SCREEN_K**4)


@cache
def gaussian_mass(left, right):
    """Integral of exp(-z²/2) on a nonnegative shell, omitting normalization."""
    step = (right - left) / CELLS_PER_SHELL
    mass = point(0)
    for cell in range(CELLS_PER_SHELL):
        a = left + cell * step
        b = a + step
        fa = exp_negative(a**2 / 2)
        fb = exp_negative(b**2 / 2)
        midpoint = exp_negative(((a + b) / 2) ** 2 / 2)
        curvature = max(abs(a**2 - 1), abs(b**2 - 1)) * fa.hi
        error = curvature * step**2 / 24
        mass += point(step) * Interval(
            max(fb.lo, midpoint.lo - error), min(fa.hi, midpoint.hi + error)
        )
    return mass


def sqrt_upper(value):
    scale = 2**64
    return F(1 + isqrt(value * scale**2 // 1), scale)


@dataclass(frozen=True)
class ScreenEnvelope:
    sigma_K: F
    weighted_shells: tuple
    tail_weight: F

    def tail_probability(self):
        central_lower = sum(weight.lo for weight, _ in self.weighted_shells)
        return self.tail_weight / (self.tail_weight + central_lower)

    def report(self):
        source = radiation_difference(CUTOFF * self.sigma_K)
        return {
            "screen_offset_sd_K": self.sigma_K,
            "posterior_tail_probability_upper": self.tail_probability(),
            "core_radiative_power_change_W": source,
            "core_observed_temperature_change_K": SHIFTS_K_W[1] * source,
            "core_window_power_change_W": {
                "q_c": F(3, 2) * source,
                "N": source,
                "Q2": F(3, 2) * source,
            },
            "targets": {},
        }

    def quantile(self, nominal_cdf, support, experiment, target, level):
        shells = [
            (weight, errors[experiment][target])
            for weight, errors in self.weighted_shells
        ]

        def bracket(watts):
            in_lo = in_hi = out_lo = out_hi = F(0)
            for weight, error in shells:
                below = max(F(0), nominal_cdf(watts - error).lo)
                above = min(F(1), nominal_cdf(watts + error).hi)
                in_lo += weight.lo * below
                in_hi += weight.hi * above
                out_lo += weight.lo * (1 - above)
                out_hi += weight.hi * (1 - below)
            return Interval(
                in_lo / (in_lo + out_hi + self.tail_weight),
                (in_hi + self.tail_weight) / (in_hi + self.tail_weight + out_lo),
            )

        # A strict bracket is still available when target values in the tail
        # have no supplied bounds.
        extension = max(error for _, error in shells) + F("1e-12")
        domain = (support[0] - extension, support[1] + extension)
        start, stop = domain
        if not bracket(start).hi < level < bracket(stop).lo:
            raise ValueError(
                "the available tail allowance does not bracket the quantile"
            )
        for _ in range(24):
            midpoint = (start + stop) / 2
            if bracket(midpoint).hi < level:
                start = midpoint
            else:
                stop = midpoint
        lower = start
        start, stop = domain
        for _ in range(24):
            midpoint = (start + stop) / 2
            if bracket(midpoint).lo >= level:
                stop = midpoint
            else:
                start = midpoint
        return [lower, stop]


def build_envelope(sigma_K, case, thermal, capacity_floor):
    if not 0 <= sigma_K <= 1:
        raise ValueError("expected a nonnegative screen-offset scale up to 1 K")
    material_low, material_high = map(F, thermal["material_interval_K"])
    max_drift = 30 * radiation_difference(CUTOFF * sigma_K) / capacity_floor
    for ode in thermal["results"]:
        nominal_low, nominal_high = ode["temperature_K"]
        reconstruction = ode["defect_and_join_J"] / capacity_floor
        if not (
            material_low < nominal_low - reconstruction - max_drift
            and nominal_high + reconstruction + max_drift < material_high
        ):
            raise ValueError("screen forcing exhausts the material-cell clearance")

    shells = []
    for j in range(CUTOFF * SHELLS_PER_SIGMA):
        left, right = F(j, SHELLS_PER_SIGMA), F(j + 1, SHELLS_PER_SIGMA)
        source = radiation_difference(right * sigma_K)
        power_errors = []
        norm_squared = F(0)
        for exp, ode in zip(case["experiments"], thermal["results"], strict=True):
            for time, baseline in zip(
                exp["raw_times_s"], ode["smooth_temperature_error_K"], strict=True
            ):
                if not 0 <= time <= 30:
                    raise ValueError(
                        "screen estimate needs an interpolated in-range readout"
                    )
                # The retained thermometer reads the top copper node. Its
                # time interpolation preserves the same uniform barrier.
                error = baseline + SHIFTS_K_W[1] * source
                norm_squared += (error / F(exp["base_white_sd_K"])) ** 2
            power_errors.append(
                {
                    target: error + source * (1 if target == "N" else F(3, 2))
                    for target, error in ode["smooth_power_error_W"].items()
                }
            )
        # For w=(2+||r||²/2)^(-5), the log-weight is 5/2-Lipschitz in
        # whitened residual coordinates.
        ratio_lower = exp_negative(F(5, 2) * sqrt_upper(norm_squared)).lo
        if ratio_lower <= 0:
            raise ValueError("missing a positive likelihood-ratio lower bound")
        mass = gaussian_mass(left, right)
        shells.append(
            (
                outward(Interval(mass.lo * ratio_lower, mass.hi / ratio_lower)),
                tuple(power_errors),
            )
        )
    # Normalization of the symmetric Gaussian cancels. Beyond CUTOFF use
    # only the global likelihood ceiling and the archive's uniform floor.
    tail_mass = exp_negative(F(CUTOFF**2, 2)).hi / CUTOFF
    tail_weight = (ARCHIVE_RATE_CEILING / PRIOR_RATE) ** 5 * tail_mass
    return ScreenEnvelope(sigma_K, tuple(shells), tail_weight)


def main():
    from formal.inference.certify_continuous_posterior import (
        FIXTURE_SHA256,
        certify,
        read_fixture,
        read_forward_archive,
    )
    from formal.inference.forward.certify import (
        CAPACITY_FLOOR,
        HERE,
        TRAJECTORY_SHA256,
        read_trajectory,
    )
    from formal.inference.forward.certify import (
        certify as certify_ode,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_archive", type=Path)
    parser.add_argument("forward_archive", type=Path)
    parser.add_argument("--screen-sd-K", type=F, nargs="+", default=[F(1)])
    args = parser.parse_args()
    fixture = read_fixture(args.fixture_archive)
    forward, digest = read_forward_archive(args.forward_archive)
    trajectory = read_trajectory(HERE / "trajectory-v1.json.gz", TRAJECTORY_SHA256)
    stress, control = fixture["stress"], fixture["control"]
    if any(
        a["raw_times_s"] != b["raw_times_s"]
        for a, b in zip(stress["experiments"], control["experiments"], strict=True)
    ):
        raise ValueError("different thermal readouts across the two noise scenarios")
    thermal = certify_ode(trajectory, stress, forward)
    margins = verify_temperature_barrier(
        trajectory, thermal, CAPACITY_FLOOR, radiation_difference(CUTOFF)
    )
    result = {
        "fixture_sha256": FIXTURE_SHA256,
        "forward_archive_sha256": digest,
        "thermal_trajectory_sha256": TRAJECTORY_SHA256,
        "cutoff_in_prior_sd": CUTOFF,
        "temperature_barrier_K_W": SHIFTS_K_W,
        "barrier_rhs_margin_per_W": margins,
    }
    for name in ("stress", "control"):
        case = fixture[name]
        screens = tuple(
            build_envelope(s, case, thermal, CAPACITY_FLOOR) for s in args.screen_sd_K
        )
        report = certify(case, 32, forward, screen_envelopes=screens)
        result[name] = report["screen_offset_transfer"]
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
