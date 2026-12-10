"""Read the production schedule first, then compute exact rational costs for the retained rows."""

import json
import sys
import tempfile
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python/src"), str(ROOT / "formal/holdout")]
from cvtl_v2.contracts import prepare_receipt_inputs
from cvtl_v2.sciml.adapter import from_journal_and_passport
from cvtl_v2.sciml.observation import _build_obs_event_schedule
from reproduce import synthetic_inputs, write_json


def summarize(raw, use):
    if raw.ndim != 2 or raw.dtype != np.float64 or not np.isfinite(raw).all():
        raise ValueError("Expected finite binary64 timestamp matrix")
    if use.shape != raw.shape or use.dtype != np.bool_:
        raise ValueError("Expected shape-matched boolean mask")
    events, rows, valid = _build_obs_event_schedule(raw)
    assigned = {}
    for ev, col in zip(*np.nonzero(valid), strict=True):
        key = (int(rows[ev, col]), int(col))
        if key in assigned:
            raise ValueError("Duplicate scheduled slot")
        assigned[key] = Fraction.from_float(float(events[ev]))
    if len(assigned) != raw.size:
        raise ValueError("Missing scheduled slots")
    summaries = []
    for c in range(raw.shape[1]):
        active = [int(i) for i in np.flatnonzero(use[:, c])]
        times = [Fraction.from_float(float(raw[i, c])) for i in active]
        if any(t > u for t, u in pairwise(times)):
            raise ValueError(
                "Scalar input time reversal, separately covered by FORM-05"
            )
        shifts = [t - assigned[i, c] for i, t in zip(active, times, strict=True)]
        if any(d < 0 for d in shifts):
            raise ValueError("Non-one-sided shift")
        # Sum_j |d_i−d_j| is convex as a function of d_i. Its maximum is
        # reached by one of the extreme shifts; both costs are exact rationals.
        total = sum(shifts, Fraction())
        lo, hi = min(shifts, default=Fraction()), max(shifts, default=Fraction())
        cost = max(total - len(shifts) * lo, len(shifts) * hi - total)
        summaries.append(
            {
                "retained": len(active),
                "shifted": sum(d != 0 for d in shifts),
                "max_shift_s": str(hi),
                "max_abs_shift_difference_row_sum_s": str(cost),
            }
        )
    return summaries


def main():
    answers = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        paths, p, k = synthetic_inputs(folder)
        amended = json.loads(paths[0].read_text())
        for entry in amended["records"]:
            if entry["t_s"] == 30 and entry["channel"] == "Tf_mid":
                for field in (
                    "t_s",
                    "aperture_start_s",
                    "aperture_end_s",
                    "available_at_s",
                ):
                    entry[field] += 0.8e-9
        amended["records"].sort(key=lambda row: row["t_s"])
        perturbed = write_json(folder / "perturbed.json", amended)
        for name, path in [
            ("nominal_journal", paths[0]),
            ("perturbed_clock_journal", perturbed),
        ]:
            journal, passport, config, receipt = prepare_receipt_inputs(
                path, p, k, "coalescing"
            )
            model, _, mask, _ = from_journal_and_passport(
                journal,
                passport,
                grid_step_s=30.0,
                window_lengths_s=config["windows"]["lengths_s"],
                window_step_s=config["windows"]["step_s"],
            )
            if model.channel_corr != 0.5:
                raise ValueError(
                    "the multi-sensor adapter default differs from the checked path"
                )
            answers[name] = {
                "sha256": receipt["journal"]["sha256"],
                "channel_corr": model.channel_corr,
                "channels": summarize(model.obs_times_s, mask),
            }
    witness = np.repeat((np.arange(4, dtype=np.float64) * 10)[:, None], 3, axis=1)
    witness[:, 0] = [0, 10 + 0.8e-9, 10 + 1.2e-9, 30]
    use = np.zeros_like(witness, dtype=bool)
    use[1:, 0] = True
    answers["direct_hidden_anchor"] = summarize(witness, use)
    nominal = answers["nominal_journal"]["channels"]
    perturbed = answers["perturbed_clock_journal"]["channels"]
    if [v["retained"] for v in nominal] != [6, 6, 6] or any(
        v["shifted"] for v in nominal
    ):
        raise ValueError("Unexpected nominal calendar")
    if sum(v["shifted"] for v in perturbed) != 1:
        raise ValueError("Expected one retained time to move on journal path")
    if answers["direct_hidden_anchor"][0]["max_abs_shift_difference_row_sum_s"] == "0":
        raise ValueError("Retained time should move due to masked anchor")
    print(json.dumps(answers, indent=2))


if __name__ == "__main__":
    main()
