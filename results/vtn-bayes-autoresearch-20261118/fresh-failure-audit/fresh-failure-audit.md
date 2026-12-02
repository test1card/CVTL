# Fresh-bank baseline failure — read-only diagnosis

Run: `runs/baseline-fresh` (candidate_id `baseline-fresh`, bank `fresh`),
finished `finished`, 32/32 cases, 463 s wall.
Source hashes match `study-transport-bayes-20261118` (evaluate.py `8f549066c7892f28…`).
Not verified here: the live native study (untouched). The fresh bank was already viewed; this is not a holdout.

## Verdict

**invalid** — 1 of 16 cases per model fails the independent truth steady check
(`steady_false_positive`). Aggregate per model: n_valid 15/16, n_failed 1,
score `1001000` = `1000000 + 1000*1 = 1001000.0` (`scheduler_failure`, not an accuracy number).
Both models (M0, M1) fail on the **same physics and seed**: `fresh-03`, seed 202611200, rep 0.

## Exact failed tolerances (independent truth check, two 600 s windows)

| case | stop s | balance win0 | limit | excess | ratio | stage1 slope | slope ratio | stage1 span | span ratio |
|---|---|---|---|---|---|---|---|---|---|
| fresh-03-M0-0 | 20260 | 5.0158 mW | 5 mW | +0.0158 mW | 1.0032 | 0.910 mK/min | 0.910 | 9.754 mK | 0.975 |
| fresh-03-M1-0 | 20260 | 5.0402 mW | 5 mW | +0.0402 mW | 1.0080 | 0.915 mK/min | 0.915 | 9.809 mK | 0.981 |
| fresh-03-M0-1 (valid) | 20270 | 4.8090 mW | 5 mW | -0.1910 mW | 0.9618 | 0.872 mK/min | 0.872 | 9.350 mK | 0.935 |

The failing quantity is the **sum over physical nodes of |Δh|/590 s in window 0**:
5.0158 mW (M0) and 5.0402 mW (M1) against 5.000 mW —
over by 0.32% and 0.80%.
In M0 the stage-1 node alone still passes (4.993 mW) and only the
physical sum crosses (stage 2 adds 0.023 mW);
in M1 stage 1 itself fails (5.021 mW) and the sum fails with it.
Window 1 is already settled (0.413 mW), the slope is at
91% and the span at 98% of their limits.
`time_4k2_s` = 17540 s and `time_4k_s` = 17577.6 s: the plant reaches the
target; nothing here is a full-range or filter-domain failure.

## What each absent reason would have implied

- `not_full_range` — **absent in all 32 runs**; every case crossed 4.2 K and 4 K.
- `estimate_coverage` — absent; every stop is inside the estimator/truth support.
- `truth_timestamp_missing`, `terminal_not_observed_steady`, `tail_not_zero_load` — absent.
So the run's only defect is the steady verification, and it is a near-miss, not a broken case.

## Mechanism (observed, from observer summary vs truth)

Observer (`controllers.py`: |slope|≤1e-3, span≤1e-2, storage_residual≤5e-3 per 600 s block)
declared block 0 passed for both reps:

| rep | truth win0 | observer block0 | observer−truth | margin to 5 mW |
|---|---|---|---|---|
| rep 0 (invalid) | 5.0158 mW | 4.9089 mW | -2.13% | observer below, truth above |
| rep 1 (valid) | 4.8090 mW | 4.8922 mW | +1.73% | both below |

The stop rule uses the same numeric limits as the truth check, so the truth value at the stop
instant is bounded near the same limit rather than deep inside it (median 4.381 mW = 12% of the budget below the limit). Across all 32 runs the window-0
balance spans 3.651–5.0402 mW
(12/32 at ≥90% of the limit), the stage-1 slope
0.787–0.915 mK/min and the
span 8.70–9.81 mK.
A 10 s later stop lowers the window-0 balance from 5.0158 to
4.8090 mW, i.e. 0.04 mW per 2 s decision tick
(0.8% of the 5 mW budget). Validity is decided at tick
resolution by a ~2% low bias in the estimated enthalpy, not by control quality.

## Corner

`fresh-03` is the **maximum-A1** (1.907 of 2) of the 8 fresh scenarios and ranks third in Af
(9.62e-5 of 1.09e-4; fresh-06 1.030e-4, fresh-04 9.640e-5); A2 1.326 (rank 3), Gc 1.325.
What is measured is that the truth balance at the stop instant is largest here: 5.016–5.040 mW,
the maximum over all 32 runs, so the observer's ~2% low bias lands just past the limit at this
corner and not at the others. Eight scenarios cannot establish why the margin is thinnest here,
and the stop time is not monotone in A1 (fresh-04 stops later, 20430 s, and passes), so no plant
limit is being claimed.

## Can a dev improvement be generalised?

**No, not on this evidence.**
1. Fresh baseline invalid in both models ⇒ `joint = max(t/t_base, A/A_base)` is undefined for every
   arm; there is no authorised fresh-bank comparison.
2. The failure sits in the shared stop rule (identical limits in both arms), so it is not a
   controller-accuracy signal and cannot be cured by a better controller.
3. Dev = 4 scenarios, M0 only (8 runs); fresh = 8 scenarios + M1 and includes the failing corner.
4. The stop rule places the truth balance at 3.65–5.04 mW against a 5 mW limit (12/32 runs at
   ≥90% of it), and the truth check reuses the observer's own limits, so validity is a
   boundary/timing property of the protocol rather than a control-quality signal.

Invalidity is rare in this run but not a unique pathology: 2/32 runs, i.e. 1 of 16 independent
physical runs (Wilson 95% 1.1–28.3%). An indicative
per-arm all-valid probability is (15/16)^16 ≈ 0.36 (the two failures are one physical event, so
this is indicative only).

## No magic fix (future iteration, not this study)

Adding a safety dwell (one more 600 s block, or a dwell so the *earlier* window is also settled)
would clear this case, but it redefines the terminal stop and must be re-run on both arms on a bank
not used to pick the margin. Choosing that margin on `fresh-03` now would be tuning on the graded
bank. Recommended for the next iteration: keep the metric definition fixed, decide the dwell
off-bank, and report validity-aware aggregates. Do not retune inside this study.

## Reproduction

```
ssh -F <ssh_config> -p 14722 rrandy@127.0.0.1 \
  'cd .../code && python3 -' < margins_table.py > evidence/margins_table.csv
python3 audit_fresh_baseline.py
```
