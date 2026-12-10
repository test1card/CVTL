"""Propagate the Bench C enthalpy budget to the four displayed window averages."""

from bisect import bisect_left, bisect_right
from fractions import Fraction as F

from defect import Polynomial, dense_polynomials, exact, flows

NAMES = ("q_c_W", "q_c_minus_B_object_W", "N_W", "Q_2_W")


def window_budgets(data, mat, proof, run):
    if list(data["y"][0]) != [11, 10, 9, 8, 0, 0, 0, 0]:
        raise ValueError("incorrect initial state")
    times = list(map(exact, run["trajectory"]["times_s"]))
    if times != list(range(55)) or data["start"][0] != 0 or data["stop"][-1] != 54:
        raise ValueError("incorrect time grid")
    err = F(proof["sum_integrated_defect_J"]) + F(proof["sum_jump_H_J"])
    mass, conductance, _, b = map(exact, data["pvec"])
    masses = [mass * exact(v) for v in data["masses"]]
    split = [b * exact(v) for v in data["bsplit"]]
    sigma = exact(5.670374419e-8) * exact(0.008)
    total = [F(0)] * 6
    initial = [exact(v) for v in data["y"][0]]
    saved = {times[0]: (initial, tuple(total))}
    whole_bounds = [(v, v) for v in initial[:4]]
    for step in range(len(data["start"])):
        start, stop = (exact(data[key][step]) for key in ("start", "stop"))
        span = stop - start
        power = exact(data["p"][step])
        if any(start < front < stop for front in (12, 30)):
            raise ValueError("step crosses a heater change")
        if power != (exact(0.2) if start < 12 else exact(6.2) if start < 30 else 0):
            raise ValueError("incorrect held power")
        t = dense_polynomials(data, step, 8)
        for i, v in enumerate(t[:4]):
            lo, hi = v.bounds()
            l, r = whole_bounds[i]
            whole_bounds[i] = (min(l, lo), max(r, hi))
        background, qc, lift = flows(t[:4], conductance, split)
        back = sum(background)
        rates = [
            qc,
            qc - back,
            lift - back - exact(0.14),
            lift,
            back,
            Polynomial((power,)),
        ]
        for instant in times[bisect_right(times, start) : bisect_right(times, stop)]:
            x = (instant - start) / span
            saved[instant] = (
                [v.evaluate(x) for v in t],
                tuple(
                    v + span * p.integral(x) for v, p in zip(total, rates, strict=True)
                ),
            )
        total = [v + span * p.integral(F(1)) for v, p in zip(total, rates, strict=True)]
    if set(saved) != set(times):
        raise ValueError("missing observation")
    margin = F(1, 100)
    tube = [(lo - margin, hi + margin) for lo, hi in whole_bounds]
    if min(l for l, _ in tube) < 4 or max(r for _, r in tube) > 300:
        raise ValueError("tube support")
    cap = [
        m
        * min(
            mat.cp[
                max(0, bisect_right(mat.x, l) - 1) : min(
                    len(mat.x), bisect_left(mat.x, r) + 1
                )
            ]
        )
        for m, (l, r) in zip(masses, tube[:3], strict=True)
    ] + [exact(0.8) * 18]
    if not all(c * margin > err for c in cap):
        raise ValueError("tube cannot be closed")
    alpha = exact(0.01)
    B_rad = 4 * sigma * tube[1][1] ** 3 / cap[1]
    B_cond = exact(0.002) / cap[2]
    B = max(B_rad, B_cond)
    cool = exact(0.44) / cap[3]
    qhot = conductance * (1 - 4 * alpha + alpha * tube[2][1]) / cap[2]
    qcold = conductance * (1 - 4 * alpha + alpha * tube[3][1]) / cap[3]
    slope = [max(qhot, qcold), max(qhot + B_cond, qcold, B_rad), max(B, cool), cool]
    area = [F(0)]
    for i in range(len(mat.cp) - 1):
        area.append(
            area[-1] + (mat.cp[i] + mat.cp[i + 1]) * (mat.x[i + 1] - mat.x[i]) / 2
        )

    def enthalpy(i, t):
        j = min(len(mat.x) - 2, bisect_right(mat.x, t) - 1)
        dx = t - mat.x[j]
        return masses[i] * (
            area[j]
            + dx
            * (
                mat.cp[j]
                + dx * (mat.cp[j + 1] - mat.cp[j]) / (2 * (mat.x[j + 1] - mat.x[j]))
            )
        )

    certified = []
    for row in run["per_window"]:
        lo, hi = map(exact, row["window_s"])
        duration = hi - lo
        ltemp, lc = saved[lo]
        rtemp, rc = saved[hi]
        means = [(b - a) / duration for a, b in zip(lc, rc, strict=True)]
        ledger = [(b - a) / duration for a, b in zip(ltemp[4:], rtemp[4:], strict=True)]
        ledger_defects = [abs(a - b) for a, b in zip(ledger, means[:4], strict=True)]
        candidate = [exact(row["diffrax_W"][name]) for name in NAMES]
        direct = [
            abs(q - f) + lip * err
            for q, f, lip in zip(candidate, means[:4], slope, strict=True)
        ]
        d_obj = sum(enthalpy(i, rtemp[i]) - enthalpy(i, ltemp[i]) for i in range(3))
        endpoint_q_minus_B = means[5] - d_obj / duration
        # The approximation starts at the exact initial enthalpy at t=0.
        end_error = (err + (err if lo > 0 else 0)) / duration
        endpoint = [
            abs(candidate[0] - (endpoint_q_minus_B + means[4])) + end_error + B * err,
            abs(candidate[1] - endpoint_q_minus_B) + end_error,
        ]
        certified.append(
            {
                "window_s": [int(lo), int(hi)],
                "candidate_error_W": [
                    min(direct[0], endpoint[0]),
                    min(direct[1], endpoint[1]),
                    *direct[2:],
                ],
                "direct_W": direct,
                "balance_W": endpoint,
                "ledger_signed_defect_abs_W": ledger_defects,
            }
        )
    center_errors = [
        max(
            abs(exact(candidate[i]) - saved[t][0][i])
            for candidate, t in zip(run["trajectory"]["diffrax_K"], times, strict=True)
        )
        for i in range(4)
    ]
    return {
        "target_order": NAMES,
        "global_defect_plus_jumps_J": err,
        "trajectory_ranges_K": whole_bounds,
        "tube_margin_K": margin,
        "Cmin_J_per_K": cap,
        "Lipschitz_rates_W_per_J": slope,
        "background_Lipschitz_W_per_J": B,
        "n_windows": len(certified),
        "windows": certified,
        "max_candidate_temperature_error_K": [
            diff + err / c for diff, c in zip(center_errors, cap, strict=True)
        ],
        "max_candidate_error_W": [
            max(row["candidate_error_W"][i] for row in certified) for i in range(4)
        ],
        "max_ledger_signed_defect_abs_W": [
            max(row["ledger_signed_defect_abs_W"][i] for row in certified)
            for i in range(4)
        ],
    }
