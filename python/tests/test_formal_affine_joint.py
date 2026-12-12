import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_affine_joint():
    # Keep the pilot's CPU backend and fixture import local to the child.
    root = Path(__file__).resolve().parents[2]
    script = root / "formal/inference/reproduce_affine_joint.py"
    output = subprocess.check_output([sys.executable, "-B", str(script)], text=True)
    data = json.loads(output)
    assert data["windows_s"] == [[0, 4], [4, 9]]
    assert data["order_per_window"] == ["qc", "N", "Q2"]
    assert len(data["sd_w"]) == 6 and min(data["sd_w"]) > 0
    assert min(data["singular_values_gradient"]) > 0.05
    assert data["coordinate_90_simultaneous_probability"] == pytest.approx(
        0.787450124962, abs=1e-9
    )
    assert data["joint_90_multiplier"] == pytest.approx(2.014143085993, abs=1e-9)
    bridge = data["production"]
    assert max(bridge["max_abs_centre_errors_w"]) < 2e-6
    assert bridge["max_abs_gradient_error_w"] < 2e-6
