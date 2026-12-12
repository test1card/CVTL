"""Audit all fixed Bench B balance residuals and independently recompute calorimetric closure."""

import argparse
import hashlib
import io
import json
import math
from bisect import bisect_right
from fractions import Fraction as F
from pathlib import Path

import numpy as np

MANIFEST_SHA = "3144fb11c9ce49bea2ca8fa9d63e72a41b40519c9e3ec3479b11a918a914e109"
GATE = F(1, 10**6)


def pinned(path, expected):
    value = path.read_bytes()
    if hashlib.sha256(value).hexdigest() != expected:
        raise ValueError(f"unrecognized input: {path}")
    return value


def exact(value):
    return F.from_float(float(value))


def rounding_cell(value):
    """Closed hull of preimages under round-to-nearest binary64, including subnormals."""
    value = float(value)
    x = exact(value)
    return (
        (exact(math.nextafter(value, -math.inf)) + x) / 2,
        (x + exact(math.nextafter(value, math.inf))) / 2,
    )


def calorimetry(knots, capacities):
    x = list(map(exact, knots))
    cp = list(map(exact, capacities))
    if (x[0], x[-1]) != (4, 300) or len(cp) != len(x) or min(cp) <= 0:
        raise ValueError("unrecognized material domain or nonpositive heat capacity")
    area = [F(0)]
    for left, right, c0, c1 in zip(x[:-1], x[1:], cp[:-1], cp[1:], strict=True):
        if left >= right:
            raise ValueError("invalid material knots")
        area.append(area[-1] + (right - left) * (c0 + c1) / 2)

    def primitive(t):
        if not x[0] <= t <= x[-1]:
            raise ValueError("temperature outside calorimetric support")
        i = min(bisect_right(x, t) - 1, len(x) - 2)
        dx = t - x[i]
        return area[i] + dx * (
            cp[i] + dx * (cp[i + 1] - cp[i]) / (2 * (x[i + 1] - x[i]))
        )

    return primitive


def tabular_inverse_error(knots, capacities):
    """Translate a local enthalpy residual into kelvins with the endpoint minimum."""
    h = calorimetry(knots, capacities)
    x = list(map(exact, knots))
    cp = list(map(exact, capacities))

    def bound(shown, target):
        if not x[0] <= shown <= x[-1]:
            raise ValueError("displayed temperature outside material domain")
        k = min(bisect_right(x, shown) - 1, len(x) - 2)
        if k > 0 and shown == x[k] and target < h(x[k]):
            k -= 1
        if not h(x[k]) <= target <= h(x[k + 1]):
            raise ValueError("inverse and displayed temperature in different segments")
        return abs(h(shown) - target) / min(cp[k], cp[k + 1])

    return bound


def inverse_targets(energy, exact_mass):
    rounded = exact(exact_mass)
    specific = energy / rounded
    return {
        "rounded_mass": specific,
        "exact_mass": energy / exact_mass,
        "rounded_quotient": exact(specific),
    }


def check(root, directory):
    manifest = json.loads(pinned(root / "formal/bench_b/inputs.json", MANIFEST_SHA))
    for name, digest in manifest["source_sha256"].items():
        pinned(root / name, digest)
    data = {}
    keep = {
        "candidate.npz": ("times", "windows", "temps", "qc", "balance_residual"),
        "material.npz": ("knots", "cp"),
        "reconstruction.npz": ("start", "stop", "p", "masses", "pvec"),
    }
    for name, keys in keep.items():
        raw = pinned(directory / name, manifest["archive_sha256"][name])
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            for key in keys:
                v = archive[key]
                if v.dtype.str != "<f8" or not np.isfinite(v).all():
                    raise ValueError(f"{name}/{key}: expected finite binary64")
                data[key] = v

    start, stop, powers = (data[key] for key in ("start", "stop", "p"))
    if (
        len(start) != manifest["radau_steps"]
        or len(stop) != len(start)
        or len(powers) != len(start)
        or not np.array_equal(stop[:-1], start[1:])
        or not (stop > start).all()
    ):
        raise ValueError("piecewise constant power partition incomplete")
    jumps = np.flatnonzero(powers[1:] != powers[:-1]) + 1
    cuts = list(map(exact, start[np.r_[0, jumps]])) + [exact(stop[-1])]
    levels = list(map(exact, powers[np.r_[0, jumps]]))
    if cuts != [0, 12, 58, 165, 245, 275, 450] or levels != [0, 9, 1, 5, 4, 0]:
        raise ValueError("heater differs from the public bench_b fixture")
    windows = [tuple(map(exact, row)) for row in data["windows"]]
    standard = {(a, a + d) for d in (6, 12, 24) for a in range(0, 451 - d, 6)}
    crossing = {
        (t - d // 2, t + d // 2)
        for t in cuts[1:-1]
        for d in (6, 12, 24)
        if 0 <= t - d // 2 < t + d // 2 <= 450
    }
    if (
        windows != sorted(standard | crossing) + [(0, 450)]
        or len(windows) != manifest["windows"]
    ):
        raise ValueError("window coverage or ordering mismatch")
    if (
        data["temps"].shape != (451, 4)
        or not np.array_equal(data["times"], np.arange(451))
        or not np.all(data["temps"][:, 3] == 4)
    ):
        raise ValueError("unexpected time grid or stage boundary")
    h = calorimetry(data["knots"], data["cp"])
    masses = [exact(data["pvec"][0]) * exact(x) for x in data["masses"]]
    background = exact(data["pvec"][3])
    if len(masses) != 3 or min(masses) <= 0:
        raise ValueError("invalid object masses")

    stored = {}
    for t, temp in zip(data["times"], data["temps"], strict=True):
        lo = mid = hi = F(0)
        for mass, v in zip(masses, temp[:3], strict=True):
            left, right = rounding_cell(v)
            # Cover both the exact mass product and its rounded binary64 value.
            rounded_mass = exact(mass)
            lo += min(mass, rounded_mass) * h(max(4, left))
            mid += mass * h(exact(v))
            hi += max(mass, rounded_mass) * h(min(300, right))
        stored[exact(t)] = (lo, mid, hi)

    rows = []
    for (a, b), q, r in zip(windows, data["qc"], data["balance_residual"], strict=True):
        dt = b - a
        heat = sum(
            max(F(0), min(b, v) - max(a, u)) * p
            for u, v, p in zip(cuts[:-1], cuts[1:], levels, strict=True)
        )
        base = heat / dt + background
        qlo, qhi = rounding_cell(q)
        alo, amid, ahi = stored[a]
        blo, bmid, bhi = stored[b]
        mid = base - (bmid - amid) / dt - exact(q)
        lo = base - (bhi - alo) / dt - qhi
        hi = base - (blo - ahi) / dt - qlo
        rlo, rhi = rounding_cell(r)
        report = {
            "window_s": [int(a), int(b)],
            "returned_W": exact(r),
            "returned_final_rounding_hull_abs_W": max(abs(rlo), abs(rhi)),
            "independent_exact_calorimetric_W": mid,
            "independent_calorimetric_hull_W": [lo, hi],
            "independent_hull_abs_W": max(abs(lo), abs(hi)),
            "return_vs_calorimetry_abs_W": max(abs(rhi - lo), abs(rlo - hi)),
        }
        if (
            not lo <= mid <= hi
            or max(
                report["returned_final_rounding_hull_abs_W"],
                report["independent_hull_abs_W"],
                report["return_vs_calorimetry_abs_W"],
            )
            > GATE
        ):
            raise ValueError(f"budget exceeded in window {(a, b)}")
        rows.append(report)
    keys = (
        "returned_W",
        "returned_final_rounding_hull_abs_W",
        "independent_hull_abs_W",
        "return_vs_calorimetry_abs_W",
    )
    maximum = {}
    for key in keys:
        row = max(rows, key=lambda item: abs(item[key]))
        maximum[key] = {"abs_W": abs(row[key]), "window_s": row["window_s"]}
    return {
        "input_manifest_sha256": MANIFEST_SHA,
        "archive_sha256": manifest["archive_sha256"],
        "windows": len(rows),
        "maxima": maximum,
        "per_window": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_directory", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    root = next(
        p
        for p in Path(__file__).resolve().parents
        if (p / "formal/bench_b/inputs.json").is_file()
    )
    result = check(root, args.archive_directory)
    args.output_json.write_text(json.dumps(result, indent=2, default=str) + "\n")
    for key, row in result["maxima"].items():
        print(f"{key}: {float(row['abs_W']):.12g} W at {row['window_s']} s")
