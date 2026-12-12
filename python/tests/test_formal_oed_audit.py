"""Reproduce the independent derivative and paired OED-1 ranking checks."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def replay(script):
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "python/src"),
        "JAX_PLATFORMS": "cpu",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-B", str(ROOT / "formal/identifiability" / script)],
            cwd=ROOT,
            env=env,
            text=True,
        )
    )


def test_independent_screen_variation_matches_full_column_and_loss():
    report = replay("reproduce_oed_screen.py")
    assert report["entries"] == 84
    assert report["screen_loss_derivative_lsoda"] == pytest.approx(
        0.11455907345, rel=1e-6
    )
    assert report["column_jax_vs_lsoda_relative"] < 1e-6
    assert report["loss_jax_vs_lsoda_relative"] < 1e-6
    assert report["column_lsoda_refinement_relative"] < 1e-7


def test_paired_ranking_of_original_oed_scenarios():
    report = replay("reproduce_oed_ranking.py")
    assert report["scenarios"] == 24
    assert report["geometry_winner_changes"] == 0
    pairs = report["geometry_median_pairs"]
    assert pairs["count"] == 24 and pairs["sign_changes"] == 0
    assert pairs["min_base_gap_mW"] > 4
    assert pairs["max_gap_change_mW"] < 0.002
    assert report["median_paired_heating"]["sign_changes"] == 0
    assert report["eig_pair_sign_changes"] == 0
    assert report["raw_pairs"]["max_flipped_gap_mW"] < 1e-6
    assert report["max_observed_envelope_violation_W"] < 1e-10
