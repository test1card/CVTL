"""Per-window contact energy error for the single-sink, three-node Bench B."""

from fractions import Fraction as F

from enclosure import dense_polynomials, exact, upward

WEIGHTS = (F("1.057"), F("1.04"), F(1))


def weighted_decay(model, temps, radii):
    """Bound all secant Jacobians between the exact and reconstructed enthalpies."""
    w0, w1, w2 = WEIGHTS
    g01, g12 = model.geometry
    left = g01 * (w0 - w1)
    right = g12 * (w1 - w2)
    rates = []
    capacity_min = []
    conductivity_rate_min = []
    conductivity_rate_max = []
    for j, (poly, radius) in enumerate(zip(temps, radii, strict=True)):
        spread = sum(abs(v) for v in poly[1:])
        low = max(F(4), poly[0] - spread - radius)
        high = min(F(300), poly[0] + spread + radius)
        cp_min, cp_max = model.table.extrema(model.table.cp, low, high)
        capacity_min.append(model.masses[j] * cp_min)
        k_min, k_max = model.table.extrema(model.table.k, low, high)
        conductivity_rate_min.append(k_min / (model.masses[j] * cp_max))
        conductivity_rate_max.append(k_max / capacity_min[j])
        numerators = (
            left * k_min,
            (right - left) * k_min,
            model.contact * w2 - right * k_max,
        )
        rates.append(numerators[j] / (model.masses[j] * WEIGHTS[j] * cp_max))
    gamma = min(rates)
    if gamma <= 0:
        raise ValueError("weighted column dissipation not established")
    c2_max = model.masses[2] * cp_max
    j0, j1, j2 = conductivity_rate_max
    beta = (g01 * j1 / w1, max(g01 * j0 / w0, g12 * j2 / w2), g12 * j1 / w1)
    j0, j1, j2 = conductivity_rate_min
    diagonal_loss = (g01 * j0, (g01 + g12) * j1, g12 * j2 + model.contact / c2_max)
    decay = [
        loss + w * b for loss, w, b in zip(diagonal_loss, WEIGHTS, beta, strict=True)
    ]
    return gamma, capacity_min, beta, decay


def component_bound(initial, source, decay, elapsed, weighted_peak, weight):
    """Three upper envelopes for U' ≤ -decay*U + source with U(0) ≤ initial."""
    equilibrium = source / decay
    return min(
        weighted_peak / weight,
        initial + source * elapsed,
        equilibrium + max(0, initial - equilibrium) / (1 + decay * elapsed),
    )


def window_budgets(data, candidate, model, steps, joins):
    windows = candidate["windows"]
    candidate_temps = {
        exact(t): tuple(map(exact, row))
        for t, row in zip(candidate["times"], candidate["temps"], strict=True)
    }
    endpoints = sorted({exact(t) for t in windows.ravel()} | candidate_temps.keys())
    endpoint_index = 0
    records = {}
    trajectory = []
    total = sum(step.defect_J for step in steps) + joins
    correction_energy = F(0)
    contact_energy = sensitivity = integrated_defect = weighted_error = F(0)
    component_errors = [F(0)] * 3
    previous = None
    for i, (budget, correction) in enumerate(steps):
        start, stop = exact(data["start"][i]), exact(data["stop"][i])
        duration = stop - start
        temps = dense_polynomials(data, i, 3)
        if previous is not None:
            for j, (tj, old) in enumerate(zip(temps, previous, strict=True)):
                lo, hi = sorted((tj[0], old))
                _, cp_max = model.table.extrema(model.table.cp, lo, hi)
                jump = model.masses[j] * cp_max * (hi - lo)
                weighted_error += WEIGHTS[j] * jump
                component_errors[j] += jump
        previous = [t.evaluate(F(1)) for t in temps]
        radii = [(total + correction) / (m * model.min_cp) for m in model.masses]
        gamma, capacity_min, beta, decay = weighted_decay(model, temps, radii)
        peak = weighted_error + WEIGHTS[0] * budget
        # budget/duration is uniform on the base step, including every refined leaf.
        sources = [b * peak + budget / duration for b in beta]
        end_components = [
            component_bound(initial, source, loss, duration, peak, w)
            for initial, source, loss, w in zip(
                component_errors, sources, decay, WEIGHTS, strict=True
            )
        ]
        # The exponential comparison moves monotonically toward equilibrium.
        # Its start and end bounds therefore enclose it throughout the step.
        bottom_peak = min(
            peak / WEIGHTS[2], max(component_errors[2], end_components[2])
        )
        contact_gain = model.contact / capacity_min[2]
        flux_error = contact_gain * bottom_peak
        readout_error = contact_gain * correction
        flux = model.contact * (temps[2] - 4)
        while endpoint_index < len(endpoints) and endpoints[endpoint_index] <= stop:
            t = endpoints[endpoint_index]
            elapsed = t - start
            if elapsed < 0:
                raise ValueError("missing window endpoint")
            peak_at_t = peak if t else F(0)
            if t in candidate_temps:
                displayed = candidate_temps[t]
                reconstructed = [poly.evaluate(elapsed / duration) for poly in temps]
                # The centered primitive is zero at both ends of a base step.
                readout_displacement = F(0) if elapsed in (0, duration) else correction
                errors = [
                    abs(displayed[j] - t_ref)
                    + (
                        readout_displacement
                        + component_bound(
                            component_errors[j],
                            sources[j],
                            decay[j],
                            elapsed,
                            peak,
                            WEIGHTS[j],
                        )
                    )
                    / capacity_min[j]
                    for j, t_ref in enumerate(reconstructed)
                ]
                trajectory.append(
                    {
                        "time_s": t,
                        "candidate_K": displayed,
                        "reconstructed_K": [*reconstructed, F(4)],
                        "absolute_error_bound_K": [*errors, abs(displayed[3] - 4)],
                    }
                )
            records[t] = (
                contact_energy + duration * flux.integral(elapsed / duration),
                sensitivity + elapsed * flux_error,
                integrated_defect + budget * elapsed / duration,
                peak_at_t,
                correction_energy + elapsed * readout_error,
            )
            endpoint_index += 1
        contact_energy += duration * flux.integral(F(1))
        # Rounding adds only nonnegative increments to prefix differences.
        sensitivity = upward(sensitivity + duration * flux_error)
        correction_energy = upward(correction_energy + duration * readout_error)
        integrated_defect += budget
        weighted_error = upward(
            weighted_error / (1 + gamma * duration) + WEIGHTS[0] * budget
        )
        component_errors = [
            min(weighted_error / w, upward(bound))
            for bound, w in zip(end_components, WEIGHTS, strict=True)
        ]
    if endpoint_index != len(endpoints):
        raise ValueError("incomplete coverage of requested windows")

    rows = []
    for (a, b), displayed in zip(windows, candidate["qc"], strict=True):
        a, b = exact(a), exact(b)
        qa, sa, da, error_a, ca = records[a]
        qb, sb, db, _, cb = records[b]
        mean = (qb - qa) / (b - a)
        difference = abs(exact(displayed) - mean)
        # Integrating D+ ||e||1 <= ||r||1 - |delta qc| gives the second bound.
        centered_readout = (cb - ca) / (b - a)
        sensitivity_bound = (sb - sa) / (b - a) + centered_readout
        sink_bound = (error_a + db - da + joins) / (b - a) + centered_readout
        rows.append(
            {
                "window_s": [a, b],
                "candidate_W": exact(displayed),
                "reconstructed_mean_W": mean,
                "sensitivity_bound_W": sensitivity_bound,
                "sink_bound_W": sink_bound,
                "centered_readout_bound_W": centered_readout,
                "absolute_error_bound_W": difference
                + min(sensitivity_bound, sink_bound),
            }
        )
    return rows, trajectory
