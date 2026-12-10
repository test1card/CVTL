"""Exact synthetic comparison using one family-wide risk for 24 reported intervals."""

import itertools
from fractions import Fraction as F

rows = list(itertools.product(range(4), range(2), ("qc", "N", "Q2")))
for design in ("shared", "local"):
    local = design == "local"
    used = {
        row: (
            ({"object"} if row[2] in ("qc", "Q2") else set())
            | ({f"stage-{row[0]}" if local else "stage"} if row[2] == "Q2" else set())
        )
        for row in rows
    }
    active = set.union(*used.values())
    noise = {row[:2] for row in rows}
    risk_stage = F(1, 100) / (4 if local else 1)
    family_miss = len(noise) * F(3, 800) + sum(
        F(1, 100) if a == "object" else risk_stage for a in active
    )
    # E[(estimate - truth)^2] <= 1 mW² for each active stage measurement.
    # Markov: P(abs(error) > radius) <= 1 / radius^2 in these units.
    sampling_mw = 20 if local else 10
    max_distance_k = 1 if local else 6
    transport_mw = 3 * max_distance_k
    if F(1, sampling_mw**2) != risk_stage or family_miss != F(1, 20):
        raise ValueError("invalid stage radius or family risk")
    print(
        f"{design}: rows={len(rows)}, joint_noise_blocks={len(noise)}, "
        f"distinct_anchors={len(active)}, risk={family_miss}, "
        f"stage_measurement_mW={sampling_mw}, stage_transport_mW={transport_mw}, "
        f"stage_contribution_to_Q2_halfwidth_mW={sampling_mw + transport_mw}"
    )
