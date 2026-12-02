"""Deterministic selection from checked training blocks and bounded N3 moves."""

from collections import defaultdict
import hashlib
import json
import math
from statistics import median

from tools.virtual_experiment.vtn_campaign.laws import GAIN_FIELDS


OBJECTIVES = ("missing_k", "mae_w", "cold_mae_w", "span_p95_k", "first_4k_s", "heater_energy_j")
_FRACTIONS = ("fraction_warm", "fraction_mid", "fraction_cold")
_FUNCTIONAL = ("energy_300_to_4_j", *_FRACTIONS, *GAIN_FIELDS)
_VISIBILITY = ("cold_missing_k", "startup_missing_k")
_EPS_K = 1e-9  # Floating-point sums of contiguous temperature intervals.


def _hash(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def behavioral_hash(law):
    """A functional law's numeric parameters, independent of its name and parent."""
    if "energy_300_to_4_j" in law:
        return _hash({**{field: float(law[field]) + 0. for field in _FUNCTIONAL},
                      "gain_interp": law["gain_interp"], "tail_policy": law["tail_policy"]})
    if "reference_mass_kg" in law and law["modifier"] == "none":
        return _hash({"reference_mass_kg": float(law["reference_mass_kg"]),
                      "reference_G293_w_k": float(law["reference_G293_w_k"]),
                      "modifier": law["modifier"], "tail_policy": law["tail_policy"]})
    return _hash({"tail_policy": "natural", **law})


def _objectives(record):
    values = record["selection_metrics"]
    result = {key: None if values.get(key) is None else float(values[key])
              for key in (*OBJECTIVES, "cold_missing_k")}
    if (result["missing_k"] is None or any(value is not None and (not math.isfinite(value) or value < 0.)
                                           for value in result.values())):
        raise ValueError("Invalid selection metrics in training record")
    if not record["target4_reached"]:
        result["first_4k_s"] = None
    coverage = record.get("metric_12s", record.get("metrics", {}).get("12", {}))
    gaps = coverage.get("missing_temperature_intervals_k")
    if gaps is None:
        result["startup_missing_k"] = None
        complete_coverage = result["missing_k"] <= _EPS_K
    else:
        startup = bool(gaps and abs(gaps[0][0] - 300.) <= _EPS_K and gaps[0][1] > 4.)
        startup_missing = float(gaps[0][0] - gaps[0][1]) if startup else 0.
        result["startup_missing_k"] = startup_missing
        complete_coverage = ((not gaps or (startup and len(gaps) == 1))
                             and abs(result["missing_k"] - startup_missing) <= _EPS_K)
    complete = (bool(record["target4_reached"]) and complete_coverage
                and all(result[key] is not None for key in OBJECTIVES))
    return result, complete


def _aggregate(records, law_id, law_hash):
    fields = (*OBJECTIVES, *_VISIBILITY)
    by_case = defaultdict(list)
    for cohort, record in records.items():
        by_case[cohort[:2]].append(_objectives(record))
    case_medians, observed_maximums = [], defaultdict(list)
    defined_records, complete = dict.fromkeys(fields, 0), True
    for rows in by_case.values():
        complete &= all(row[1] for row in rows)
        medians = {}
        for field in fields:
            values = [row[0][field] for row in rows]
            observed = [value for value in values if value is not None]
            defined_records[field] += len(observed)
            observed_maximums[field].extend(observed)
            medians[field] = median(values) if len(observed) == len(values) else None
        case_medians.append(medians)

    def worst(rows, field):
        values = [row[field] for row in rows]
        return None if None in values else max(values)

    return {
        "law_id": law_id, "law_hash": law_hash, "complete": complete,
        "vector": {field: worst(case_medians, field) for field in OBJECTIVES},
        "seed_maximum": {field: max(observed_maximums[field], default=None) for field in fields},
        "defined_records": defined_records,
        **{field: worst(case_medians, field) for field in _VISIBILITY},
    }


def _fronts(rows):
    """Non-dominated sorting over the currently comparable set; all objectives minimize."""
    vectors = [tuple(row["vector"][key] if row["vector"][key] is not None else math.inf
                     for key in OBJECTIVES) for row in rows]
    dominates = [[] for row in rows]
    incoming = [0] * len(rows)
    for left, first in enumerate(vectors):
        for right in range(left + 1, len(vectors)):
            second = vectors[right]
            if first == second:
                continue
            if all(a <= b for a, b in zip(first, second)):
                source, target = left, right
            elif all(b <= a for a, b in zip(first, second)):
                source, target = right, left
            else:
                continue
            dominates[source].append(target)
            incoming[target] += 1
    layer = [i for i, count in enumerate(incoming) if count == 0]
    while layer:
        yield [rows[i] for i in layer]
        successor = []
        for i in layer:
            for target in dominates[i]:
                incoming[target] -= 1
                if incoming[target] == 0:
                    successor.append(target)
        layer = successor


def _crowding(front, ranges):
    """NSGA-II crowding on finite nonconstant axes; equal values share distance."""
    distance = {row["law_id"]: 0. for row in front}
    for axis, scale in ranges.items():
        ties = defaultdict(list)
        for row in front:
            value = row["vector"][axis]
            if value is not None:
                ties[value].append(row["law_id"])
        values = sorted(ties)
        if len(values) < 2:
            continue
        for index, value in enumerate(values):
            increment = (math.inf if index in (0, len(values) - 1)
                         else (values[index + 1] - values[index - 1]) / scale)
            for law_id in ties[value]:
                distance[law_id] += increment
    return distance


def _rank(rows):
    ranges = {}
    for axis in OBJECTIVES:
        values = [row["vector"][axis] for row in rows if row["vector"][axis] is not None]
        if len(values) > 1 and max(values) > min(values):
            ranges[axis] = max(values) - min(values)
    strata = defaultdict(list)
    for row in rows:
        vector = row["vector"]
        missing_objectives = sum(value is None for value in vector.values())
        # Quality-qualified paths come first. Partial runs first compete on unmeasured kelvins.
        bracket = (not row["complete"], 0. if row["complete"] else vector["missing_k"], missing_objectives)
        strata[bracket].append(row)
    ranking = []
    for key in sorted(strata):
        for number, front in enumerate(_fronts(strata[key]), start=1):
            distances = _crowding(front, ranges)
            for row in sorted(front, key=lambda row: (-distances[row["law_id"]],
                                                       row["law_hash"], row["law_id"])):
                distance = distances[row["law_id"]]
                row.update(rank=len(ranking) + 1, front=number, crowding_boundary=math.isinf(distance),
                           crowding_distance=None if math.isinf(distance) else distance)
                ranking.append(row)
    return ranking


def selection_evidence(laws, records, limit, *, expected=None):
    """Return the shortlist and reproducible ranking using only explicit training records.

    `expected` is the common iterable of (physics_id, model, seed) triplets.
    Callers with a manifest must supply it to detect a wholly absent cohort.
    """
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("Selection limit must be a nonnegative integer")
    candidates = {}
    laws_by_id = {}
    for law in laws:
        if "energy_300_to_4_j" not in law:
            continue
        key = law["law_id"]
        if key in candidates:
            raise ValueError(f"Duplicate law: {key}")
        candidates[key] = behavioral_hash(law)
        laws_by_id[key] = law
    evidence = {"law_ids": [], "laws": [], "ranking": [], "cohort_count": 0,
                "seed_maximum_is_diagnostic": True}
    if not candidates:
        return evidence
    cohorts = None
    if expected is not None:
        expected = [tuple(cohort) for cohort in expected]
        cohorts = set(expected)
        if len(cohorts) != len(expected):
            raise ValueError("Duplicate expected training cohort")
    by_law = {key: {} for key in candidates}
    for record in records:
        key = record["law_id"]
        if key in by_law:
            cohort = record["physics_id"], record["model"], record["seed"]
            if cohort in by_law[key]:
                raise ValueError(f"Duplicate training cohort for {key}: {cohort}")
            by_law[key][cohort] = record
    if cohorts is None:
        cohorts = set().union(*(rows.keys() for rows in by_law.values()))
    if not cohorts:
        raise ValueError("Training cohorts are absent")
    for key, rows in by_law.items():
        if rows.keys() != cohorts:
            raise ValueError(f"Incomplete or unexpected training cohorts for {key}")
    ranking = _rank([_aggregate(by_law[key], key, law_hash) for key, law_hash in candidates.items()])
    seen = set()
    for row in ranking:
        key, law_hash = row["law_id"], row["law_hash"]
        selected = len(evidence["laws"]) < limit and law_hash not in seen
        row["selected"] = selected
        if selected:
            seen.add(law_hash)
            evidence["law_ids"].append(key)
            evidence["laws"].append(dict(laws_by_id[key]))
    evidence.update(ranking=ranking, cohort_count=len(cohorts))
    return evidence


def select(laws, records, limit, *, expected=None):
    return selection_evidence(laws, records, limit, expected=expected)["laws"]


def neighbors(parent_laws):
    """One ±log(sqrt(2)) move per coordinate. Clipped no-ops and aliases are omitted."""
    coefficients = (
        ("E", "energy_300_to_4_j", 1e4, 1e6),
        ("C", "fraction_cold", 0., .6),
        ("G20", "G293_at_T2_20K_w_k", .05, 100.),
        ("G6", "G293_at_T2_6K_w_k", .05, 100.),
    )
    parents = sorted(parent_laws, key=lambda row: (behavioral_hash(row), row["law_id"]))
    seen = set()
    result = []
    for parent in parents:
        parent_id = parent["law_id"]
        cold, mid = float(parent["fraction_cold"]), float(parent["fraction_mid"])
        mid_share = mid / (1. - cold)
        for name, key, low, high in coefficients:
            initial = float(parent[key])
            for direction, factor in (("down", 1. / math.sqrt(2.)), ("up", math.sqrt(2.))):
                if name == "C" and initial > 0.:
                    odds = initial / (1. - initial) * factor
                    value = odds / (1. + odds)
                elif name == "C":
                    value = .01 if direction == "up" else 0.
                else:
                    value = initial * factor
                value = min(high, max(low, value))
                if value == initial:
                    continue
                law = {**parent, key: value, "law_id": f"{parent_id}-{name}-{direction}",
                       "parent_law_id": parent_id}
                if name == "C":
                    law["fraction_mid"] = (1. - value) * mid_share
                    law["fraction_warm"] = 1. - value - law["fraction_mid"]
                digest = behavioral_hash(law)
                if digest not in seen:
                    seen.add(digest)
                    result.append(law)
    return result
