"""Quantify the mixed temperature contrast from a verified CPU receipt."""

import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

from contact_slope_enclosure import CHECKPOINTS, Box


def stage_contrast(world, horizon):
    (row,) = (
        row for row in world["short_independent_enclosures"] if F(row["h_s"]) == horizon
    )
    a, b = [Box(*map(F, limits)) for limits in row["stage_K"]]
    if a.lo > a.hi or b.lo > b.hi:
        raise ValueError("invalid stage interval")
    # Both starts are exactly 8 K. They drop out of the within-world contrast.
    return b - a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    raw = parser.parse_args().receipt.read_bytes()
    data = json.loads(raw)
    low, high = data["worlds"]
    gains = (F(low["gain"]), F(high["gain"]))
    features = list(map(F, low["initial_features"]))
    curvature = list(map(F, data["L_K_s2"]))
    capacity = F(data["stage_capacity_at_start_J_per_K"])
    if not (
        data["jax_backend"] == "cpu"
        and F(data["initial_stage_K"]) == 8
        and capacity == 8
        and curvature == [F(1, 20), F(3, 40)]
        and gains == (1, F(33, 32))
        and features == list(map(F, high["initial_features"]))
    ):
        raise ValueError("not a receipt for the matched source fixture")
    feature_a, feature_b = features
    separation = feature_b - feature_a
    gain_gap = gains[1] - gains[0]
    if not 0 < feature_a < feature_b:
        raise ValueError("unexpected sign of contact features")

    rows = []
    for h in CHECKPOINTS:
        drift = capacity * sum(curvature) * h
        diameter = drift / separation
        signal_floor = h * (gain_gap * separation - drift) / capacity
        contrast_gap = stage_contrast(high, h) - stage_contrast(low, h)
        if not 0 < signal_floor <= contrast_gap.lo <= contrast_gap.hi:
            raise ValueError("the interval does not certify separation")
        rows.append(
            {
                "h_s": h,
                "equal_mean_gain_diameter_W_K": diameter,
                "equal_mean_initial_q_diameters_W": [diameter * f for f in features],
                "population_contrast_lower_K": signal_floor,
                "validated_contrast_gap_K": list(contrast_gap),
            }
        )
    print(
        json.dumps(
            {
                "receipt_sha256": hashlib.sha256(raw).hexdigest(),
                "feature_contrast_K": separation,
                "gain_gap_W_K": gain_gap,
                "initial_q_gaps_W": [gain_gap * f for f in features],
                "rows": rows,
            },
            default=str,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
