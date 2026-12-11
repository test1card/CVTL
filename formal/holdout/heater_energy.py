"""Enclose signed heater-terminal energy from calibrated electrical readings."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

from formal.holdout.assess_family import (
    SCIML_BOUNDARY,
    digest_text,
    interval,
    keyed,
    name,
    rational,
    read,
)
from formal.holdout.thermometer_support import (
    InconsistentBands,
    RateEnvelope,
    aperture_band,
)


def channel_envelope(entry, unit, window, transitions):
    if entry["unit"] != unit:
        raise ValueError(f"expected channel units {unit}")
    domain = interval(entry["rate_domain_s"])
    rate = rational(entry["rate_bound_per_s"])
    if rate < 0:
        raise ValueError("rate bound must be nonnegative")
    if domain[0] > window[0] or domain[1] < window[1]:
        raise ValueError("continuous segment outside measured channel rate domain")
    if any(max(domain[0], a) < min(domain[1], b) for a, b in transitions):
        raise ValueError("continuous channel rate domain overlaps a bounded transition")
    calibration = name(entry["calibration_id"])
    bands = [
        aperture_band(
            sample, rate, domain, value_field="reading", error_field="reading_error"
        )
        for sample in entry["samples"]
    ]
    path = RateEnvelope(((s["time_s"], *s["point_band"]) for s in bands), rate)
    return path, {
        "calibration_id": calibration,
        "unit": unit,
        "rate_domain_s": domain,
        "rate_bound_per_s": rate,
        "sample_bands": bands,
    }


def signed_product(voltage, current, sign):
    corners = [sign * u * i for u in voltage for i in current]
    return min(corners), max(corners)


def oriented_band(power, nonnegative):
    if nonnegative:
        if power[1] < 0:
            raise InconsistentBands(
                "power band contradicts qualified dissipative polarity"
            )
        return max(0, power[0]), power[1]
    return power


def cell_energy(voltage, current, a, b, sign, nonnegative):
    h = b - a
    u = voltage.window_extrema(a, b)
    i = current.window_extrema(a, b)
    all_times = oriented_band(signed_product(u, i, sign), nonnegative)
    mid = (a + b) / 2
    midpoint = oriented_band(
        signed_product(
            voltage.window_extrema(mid, mid), current.window_extrema(mid, mid), sign
        ),
        nonnegative,
    )
    power_rate = max(map(abs, u)) * current.rate + max(map(abs, i)) * voltage.rate
    allowance = power_rate * h**2 / 4
    energy = (
        max(h * all_times[0], h * midpoint[0] - allowance),
        min(h * all_times[1], h * midpoint[1] + allowance),
    )
    if energy[1] < energy[0]:
        raise InconsistentBands("cell energy enclosures do not intersect")
    return {
        "window_s": (a, b),
        "terminal_power_W": all_times,
        "midpoint_power_W": midpoint,
        "power_rate_upper_W_per_s": power_rate,
        "midpoint_allowance_J": allowance,
        "energy_J": energy,
    }


def sum_energy(records):
    return tuple(map(sum, zip(*(r["energy_J"] for r in records), strict=True)))


def branch_energy(branch, window):
    sign = branch["current_sign"]
    nonnegative = branch["nonnegative_terminal_power"]
    if type(sign) is not int or sign not in {-1, 1} or type(nonnegative) is not bool:
        raise ValueError(
            "expected current sign ±1 and explicit dissipative-power premise"
        )
    if branch["physical_boundary"] != "heater_sense":
        raise ValueError("electrical branch must be scoped to heater sense")
    u_name = name(branch["voltage_channel"])
    i_name = name(branch["current_channel"])
    if u_name == i_name:
        raise ValueError("voltage and current require distinct measured channels")
    segments = branch["segments"]
    spans = [interval(s["window_s"], strict=True) for s in segments]
    if (
        not spans
        or (spans[0][0], spans[-1][1]) != window
        or any(h[1] != k[0] for h, k in pairwise(spans))
    ):
        raise ValueError("branch segments must exactly partition the requested window")
    transitions = [
        span
        for span, s in zip(spans, segments, strict=True)
        if s["kind"] == "bounded_transition"
    ]
    results = []
    for (a, b), segment in zip(spans, segments, strict=True):
        if segment["kind"] == "bounded_transition":
            band = oriented_band(interval(segment["terminal_power_W"]), nonnegative)
            results.append(
                {
                    "kind": "bounded_transition",
                    "window_s": (a, b),
                    "bound_evidence_id": name(segment["bound_evidence_id"]),
                    "terminal_power_W": band,
                    "energy_J": tuple((b - a) * bound for bound in band),
                }
            )
        elif segment["kind"] == "continuous":
            if (
                segment["voltage"]["channel"] != u_name
                or segment["current"]["channel"] != i_name
            ):
                raise ValueError("continuous channels differ from the branch identity")
            voltage, voltage_receipt = channel_envelope(
                segment["voltage"], "V", (a, b), transitions
            )
            current, current_receipt = channel_envelope(
                segment["current"], "A", (a, b), transitions
            )
            edges = [rational(t) for t in segment["cell_edges_s"]]
            if (
                len(edges) < 2
                or (edges[0], edges[-1]) != (a, b)
                or any(x >= y for x, y in pairwise(edges))
            ):
                raise ValueError(
                    "time cells must exactly partition the continuous segment"
                )
            cells = [
                cell_energy(voltage, current, x, y, sign, nonnegative)
                for x, y in pairwise(edges)
            ]
            results.append(
                {
                    "kind": "continuous",
                    "window_s": (a, b),
                    "voltage": voltage_receipt,
                    "current": current_receipt,
                    "cells": cells,
                    "energy_J": sum_energy(cells),
                }
            )
        else:
            raise ValueError("unknown electrical segment kind")
    return {
        "id": branch["id"],
        "voltage_channel": u_name,
        "current_channel": i_name,
        "current_sign": sign,
        "nonnegative_terminal_power": nonnegative,
        "segments": results,
        "energy_J": sum_energy(results),
    }


def audit(path, expected=None):
    data, digest = read(path, expected)
    origin = data["origin"]
    if origin not in {"test_only", "physical"} or data["boundary"] != SCIML_BOUNDARY:
        raise ValueError("unknown origin or different object energy boundary")
    window = interval(data["window_s"], strict=True)
    inventory = keyed(data["branches"], lambda b: name(b["id"]))
    if not inventory:
        raise ValueError("heater branch inventory must be nonempty")
    keyed(
        inventory.values(),
        lambda b: (name(b["voltage_channel"]), name(b["current_channel"])),
    )
    receipt = {
        "schema_version": 1,
        "input_sha256": digest,
        "origin": origin,
        "boundary": SCIML_BOUNDARY,
        "source_journal_sha256": digest_text(data["source_journal_sha256"]),
        "evidence_id": name(data["evidence_id"]),
        "window_s": window,
    }
    results = []
    for branch in inventory.values():
        try:
            results.append(branch_energy(branch, window))
        except InconsistentBands as error:
            return {
                **receipt,
                "status": "unavailable",
                "reason": f"{branch['id']}: {error}",
            }
    return {
        **receipt,
        "status": "available",
        "branches": results,
        "heater_J": sum_energy(results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.input)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
