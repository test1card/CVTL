"""Distinct time and guaranteed temperature coverage of a planned cooldown."""

from fractions import Fraction

from formal.holdout.assess_family import rational
from formal.holdout.programme_comparison import intersection


def _interval(values, *, strict=False):
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise ValueError("expected two interval endpoints")
    lo, hi = (v if isinstance(v, Fraction) else rational(v) for v in values)
    if lo > hi or (strict and lo == hi):
        raise ValueError("invalid interval endpoint order")
    return lo, hi


def _components(span, intervals):
    covered = intersection(intervals, [span])
    cursor = span[0]
    gaps = []
    for lo, hi in covered:
        if cursor < lo:
            gaps.append((cursor, lo))
        cursor = hi
    if cursor < span[1]:
        gaps.append((cursor, span[1]))
    length = sum((hi - lo for lo, hi in covered), Fraction(0))
    return covered, gaps, length, length / (span[1] - span[0])


def recorded_time(span, windows):
    """Report acquisition cadence coverage without using temperature envelopes."""
    covered, gaps, seconds, fraction = _components(span, windows)
    return {
        "covered_time_s": covered,
        "time_gaps_s": gaps,
        "covered_duration_s": seconds,
        "time_fraction": fraction,
    }


def coverage(planned_span, temperature_band, points):
    """Summarize certified windows of thermometry, actual load capacity N, and optional Q₂.

    Time coverage is the intersection of qualified windows with the plan. A visit
    is credited only if the entire witness window belongs to the plan. Temperature
    coverage describes the range visited during eligible windows, not a local power
    estimate at every temperature. Gap pairs delimit uncovered components; endpoints
    appearing in covered intervals are covered, including isolated point visits.
    """
    span = _interval(planned_span, strict=True)
    band = _interval(temperature_band, strict=True)
    if band[0] < 0:
        raise ValueError("negative planned temperature in kelvin")
    times = {"thermometry": [], "N": []}
    visits = {"thermometry": [], "N": []}
    for point in points:
        window = _interval(point["window_s"], strict=True)
        support = point.get("T2_support_K")
        visited = point.get("T2_visited_K")
        if support is not None:
            support = _interval(support)
        if visited is not None:
            visited = _interval(visited)
            if (
                support is None
                or not support[0] <= visited[0] <= visited[1] <= support[1]
            ):
                raise ValueError("guaranteed visits must lie in certified T2 support")
        roles = []
        if support is not None:
            roles.append("thermometry")
        if point.get("status") == "qualified":
            roles.append("N")
        if "Q2_status" in point:
            times.setdefault("Q2", [])
            visits.setdefault("Q2", [])
            if point["Q2_status"] == "qualified":
                roles.append("Q2")
        for role in roles:
            times[role].append(window)
            if visited is not None and span[0] <= window[0] and window[1] <= span[1]:
                visits[role].append(visited)

    result = {"planned_span_s": span, "temperature_band_K": band}
    for role, eligible_windows in times.items():
        windows, time_gaps, seconds, time_fraction = _components(span, eligible_windows)
        temperatures, temp_gaps, kelvin, temp_fraction = _components(band, visits[role])
        result[role] = {
            "covered_time_s": windows,
            "time_gaps_s": time_gaps,
            "covered_duration_s": seconds,
            "time_fraction": time_fraction,
            "visited_temperature_K": temperatures,
            "temperature_gaps_K": temp_gaps,
            "visited_span_K": kelvin,
            "temperature_fraction": temp_fraction,
        }
    return result
