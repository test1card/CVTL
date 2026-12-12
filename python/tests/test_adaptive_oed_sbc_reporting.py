"""Unit tests for honest SBC checkpoint reporting and real denominators in `sbc_coupled.py`.

Verifies:
1. Early stop before `2400 s` NEVER backfills `checkpoint` with the final-at-stop posterior:
   `checkpoint is None`, `reached_checkpoint is False`, `reached_2400s is False`, while
   `stop` / `final_at_stop` remain populated and CSV/Markdown artifacts render cleanly.
2. Mixed reached/unreached trial sets aggregate `checkpoint` strictly over reached trials
   (`k / N` exact denominator: `n_reached`, `n_total`, `n_missing`) while `stop` / `final_at_stop`
   retain all `N` trials.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed.contracts import PlantConfig
from formal.adaptive_oed.inference import build_prior_from_assembly
from formal.adaptive_oed.sbc_coupled import (
    TrialSpec,
    _aggregate_stage,
    _run_single_trial,
    _write_trials_csv,
    run_sbc_campaign,
)


def test_sbc_early_stop_before_2400s_leaves_checkpoint_none_and_keeps_final_at_stop(
    tmp_path: Path,
) -> None:
    """Stopping before 2400 s leaves checkpoint=None / reached_2400s=False and preserves final_at_stop."""
    tr = _run_single_trial(
        TrialSpec(
            trial_idx=0,
            seed=6101,
            policy="free",
            checkpoint_s=2400.0,
            max_horizon_s=120.0,
            dt_control_s=2.0,
            target_sd_w=0.25,
            with_ripple=False,
        )
    )
    assert tr["total_time_s"] < 2400.0
    assert tr["reached_checkpoint"] is False
    assert tr["reached_2400s"] is False
    assert tr["checkpoint"] is None
    assert tr["stop"] is not None
    assert tr["final_at_stop"] == tr["stop"]

    summary = run_sbc_campaign(
        n_trials=2,
        workers=1,
        policy="free",
        output_dir=tmp_path,
        seed_base=6101,
        checkpoint_s=2400.0,
        max_horizon_s=120.0,
        dt_control_s=2.0,
        target_sd_w=0.25,
        with_ripple=False,
    )
    assert summary["n_total"] == 2
    assert summary["n_reached_checkpoint"] == 0
    assert summary["n_missing_checkpoint"] == 2
    assert summary["n_reached_2400s"] == 0
    assert summary["reached_checkpoint_rate"] == 0.0

    ck = summary["stages"]["checkpoint"]
    assert ck["n_trials"] == 0
    assert ck["n_reached"] == 0
    assert ck["n_total"] == 2
    assert ck["n_missing"] == 2
    assert ck["reached_rate"] == 0.0
    assert ck["mean_q2_rmse_w"] is None
    assert ck["q2_pooled_all_knots_cov90"] is None
    assert ck["q2_pooled_all_knots_denom"] == 0
    assert ck["multivariate_chi2"]["q2_13d"]["n_trials"] == 0
    assert ck["multivariate_chi2"]["q2_13d"]["cov90"] is None
    assert ck["multivariate_chi2"]["full_joint"]["n_trials"] == 0
    assert ck["multivariate_chi2"]["full_joint"]["cov90"] is None

    st = summary["stages"]["stop"]
    assert st["n_trials"] == 2
    assert st["n_reached"] == 2
    assert st["n_total"] == 2
    assert st["n_missing"] == 0
    assert st["mean_q2_rmse_w"] is not None and math.isfinite(float(st["mean_q2_rmse_w"]))
    assert summary["stages"]["final_at_stop"] == st

    # CSV and Markdown artifacts must handle None checkpoints without error or backfill
    with (tmp_path / "sbc_trials.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    for row in rows:
        assert row["reached_checkpoint"] == "False"
        assert row["ckpt_q2_rmse_w"] == ""
        assert row["ckpt_visited_count"] == ""
        assert row["stop_q2_rmse_w"] != ""

    report_md = (tmp_path / "sbc_report.md").read_text(encoding="utf-8")
    assert "0/2" in report_md
    assert "never backfilled" in report_md.lower()


def test_sbc_partial_checkpoint_aggregation_uses_exact_k_over_n_denominator() -> None:
    """Mixed reached/unreached trials report exact k/N denominators without backfilling unreached trials."""
    cfg = PlantConfig(dt_control_s=2.0, max_horizon_s=120.0, target_sd_w=0.25)
    prior = build_prior_from_assembly(cfg.assembly_prior)
    n_knots = len(prior.t_grid_k)

    reached_0 = _run_single_trial(
        TrialSpec(
            trial_idx=0,
            seed=6201,
            policy="free",
            checkpoint_s=60.0,
            max_horizon_s=120.0,
            dt_control_s=2.0,
            target_sd_w=0.25,
            with_ripple=False,
        )
    )
    reached_1 = _run_single_trial(
        TrialSpec(
            trial_idx=1,
            seed=6202,
            policy="free",
            checkpoint_s=60.0,
            max_horizon_s=120.0,
            dt_control_s=2.0,
            target_sd_w=0.25,
            with_ripple=False,
        )
    )
    unreached = _run_single_trial(
        TrialSpec(
            trial_idx=2,
            seed=6203,
            policy="free",
            checkpoint_s=2400.0,
            max_horizon_s=120.0,
            dt_control_s=2.0,
            target_sd_w=0.25,
            with_ripple=False,
        )
    )
    assert reached_0["reached_checkpoint"] is True and reached_0["checkpoint"] is not None
    assert reached_1["reached_checkpoint"] is True and reached_1["checkpoint"] is not None
    assert unreached["reached_checkpoint"] is False and unreached["checkpoint"] is None

    # Even if a synthetic caller attaches a stale dict while reached_checkpoint=False, exclude it
    unreached_stale = dict(unreached)
    unreached_stale["checkpoint"] = dict(unreached["stop"])

    for mixed in ([reached_0, reached_1, unreached], [reached_0, reached_1, unreached_stale]):
        agg_ck = _aggregate_stage(mixed, "checkpoint", prior)
        assert agg_ck["n_trials"] == 2
        assert agg_ck["n_reached"] == 2
        assert agg_ck["n_total"] == 3
        assert agg_ck["n_missing"] == 1
        assert agg_ck["reached_rate"] == pytest.approx(2.0 / 3.0)
        assert agg_ck["q2_pooled_all_knots_denom"] == 2 * n_knots
        assert agg_ck["multivariate_chi2"]["q2_13d"]["n_trials"] == 2
        assert agg_ck["multivariate_chi2"]["full_joint"]["n_trials"] == 2
        assert all(row["cov90_all_n"] == 2 for row in agg_ck["per_knot_q2"])
        assert all(row["cov90_n"] == 2 for row in agg_ck["assembly_params"])

        agg_st = _aggregate_stage(mixed, "stop", prior)
        assert agg_st["n_trials"] == 3
        assert agg_st["n_reached"] == 3
        assert agg_st["n_total"] == 3
        assert agg_st["n_missing"] == 0
        assert agg_st["q2_pooled_all_knots_denom"] == 3 * n_knots
        assert agg_st["multivariate_chi2"]["full_joint"]["n_trials"] == 3


def test_write_trials_csv_suppresses_legacy_checkpoint_when_reached_checkpoint_false(
    tmp_path: Path,
) -> None:
    """P2 #2: `_write_trials_csv` matches `_aggregate_stage` and omits `ckpt_*` when `reached_checkpoint=False`."""
    tr = _run_single_trial(
        TrialSpec(
            trial_idx=0,
            seed=6301,
            policy="free",
            checkpoint_s=2400.0,
            max_horizon_s=120.0,
            dt_control_s=2.0,
            target_sd_w=0.25,
            with_ripple=False,
        )
    )
    assert tr["reached_checkpoint"] is False
    # Attach a stale legacy checkpoint dict while reached_checkpoint stays False
    tr_legacy = dict(tr)
    tr_legacy["checkpoint"] = dict(tr["stop"])

    csv_path = tmp_path / "sbc_trials.csv"
    _write_trials_csv(csv_path, [tr_legacy])
    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    row = rows[0]
    assert row["reached_checkpoint"] == "False"
    for ck_col in (
        "ckpt_visited_count",
        "ckpt_visited_4p5",
        "ckpt_q2_rmse_w",
        "ckpt_q2_bias_w",
        "ckpt_q2_mean_sd_w",
        "ckpt_maha_q2_rank",
        "ckpt_maha_full_rank",
    ):
        assert row[ck_col] == "", f"stale checkpoint leaked into {ck_col}: {row[ck_col]!r}"
    assert row["stop_q2_rmse_w"] != ""
