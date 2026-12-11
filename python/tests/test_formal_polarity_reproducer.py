import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from cvtl_v2.contracts import ContractError
from cvtl_v2.sciml.adapter import _branch_energy_and_steps

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.reproduce_polarity import reproduce


def test_contact_flow_polarity_depends_on_unrelated_thermometry_knot(tmp_path):
    output = tmp_path / "form10"
    result = reproduce(output)
    assert result["single_cell"]["status"] == "conditional_estimate"
    assert result["same_channels_extra_T2_knot"]["status"] == "not_determined"
    assert result["exact_signed_energy_J"] == Fraction(25, 192)
    assert result["negative_interval_energy_J"] == -Fraction(1, 384)
    assert result["minimum_W"] == -Fraction(1, 64)

    original = json.loads((output / "journal.json").read_bytes())
    subdivided = json.loads((output / "journal-subdivided.json").read_bytes())
    (extra,) = [
        row
        for row in subdivided["records"]
        if row["channel"] == "T2" and row["t_s"] == 0.25
    ]
    subdivided["records"].remove(extra)
    assert original == subdivided

    passport = json.loads((output / "polarity-passport.json").read_bytes())
    (branch,) = passport["branches"]

    def series(channel):
        readings = [row for row in original["records"] if row["channel"] == channel]
        return (
            np.asarray([row["t_s"] for row in readings]),
            np.asarray([row["value"] for row in readings]),
            original["channels"][channel]["reconstruction"],
        )

    electrical = (
        *series(branch["voltage_channel"]),
        *series(branch["current_channel"]),
        branch["current_sign"],
    )
    with pytest.raises(
        ContractError, match="negative dissipative heater power detected in journal"
    ):
        _branch_energy_and_steps([electrical], 0, 1)
