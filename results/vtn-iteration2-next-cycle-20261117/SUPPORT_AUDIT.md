# Support-mechanism audit — iteration-2 P0/A, four known runs

Independent, read-only audit of the completed A stage. Inputs were the sealed `estimate-selected.npz` and `metrics.npz` of the four named runs, their raw `observations.npz`/`checksums.sha256`/`config.snapshot.json`/`commands.npz`, the published `resolution-profile.npz`, and the frozen estimator sources (78 files, all hash-matched, `windows.py` sha256 `e11ca44ad0ea4c93`). No simulation, no ODE, no controller or window-scheme regeneration. No truth array enters any mechanism computation: the truth-scaled `error_percent` mask was used only after verifying it is identical to the truth-free isfinite(`estimate_W`) projection mask (checked per run).

## Verdict

The lost support is not one failure. Measured on these four runs:

1. **Boundary artefact (all runs, 3 cells).** No window coordinate exceeds ~299.19 K, so the three grid cells above it are unreachable (2 outside the admissible envelope, 1 shadowed). The same occurs at 4.0 K in the copper run (1 cell). This is not run-specific.
2. **Derivative run — a transition with no admissible window (818 cells, 10.75–33.18 K).** Between 33.00 K and 10.96 K the coordinate moved 22.05 K in 450.4 s (0.049 K/s). In that hole 1,125 of 1,126 ticks had no admissible window at any duration: the shortest window (2 s) already spans 0.093 K there against a profile envelope of 0.079 K (ratio ~1.18 > 1.05). The record pair that must bridge the hole is rejected both for time (450.4 s > 12 s) and for 1,125 unselected tick rows between its endpoints. Only the far endpoint of the hole is admissible (minimum span ratio 0.947); no interior window can place the curve, so the 12 s bridge is not the only obstacle — the span envelope (the copper-profile cooling-rate regime) is the upstream cause.
3. **Adaptive runs — projection gaps at dwells (7 and 17 cells).** Almost every tick is admissible (99.98 % and 99.73 % selected, 0 ticks fail the span rule), yet isolated cells are lost where the coordinate stalls. At the lost cells the nearest rejected record pair advances the coordinate by 0.0074–0.0076 K over 18–26 s (100 % below one grid cell). In the 6.37 K band of run 15, 192 selected windows exist, the record advances 8e-5 K per 0.4 s tick and one cell is 0.017 K, so 39 record pairs advance less than a cell per 12 s. This is purely the 12 s record bridge.
4. **Invalid samples do not cost support in these four runs (0 cells).** The periodic dropout (every 97 ticks, 1.03 % of samples, all nodes and IV together) leaves a 0.8 s hole, exactly at the `max_gap_s` limit, while a 2 s window keeps 4 of 5 samples; the longest-valid-duration rule absorbs it. Only 13 of the derivative's 1289 unselected ticks and 0 of the adaptive 35 are dropouts. The derivative's 71 cells labelled `invalid_between_record_pair` come from 28 record pairs spanning 70 unselected ticks that are all **span**-rejected (0 dropouts).
5. **Duration changes move the coordinate but are not the proximal loss.** Every coordinate up-jump coincides with a duration increase (1,062/1,062, 1,142/1,142, 1,115/1,115, 1,381/1,381) and stalls the record for 0.4–11.6 s (total 0.7–2.8 ks). The mean-T coordinate is displaced by the window length (12 s vs 2 s: 0.053 K in copper, 24 s vs 2 s: 0.214 K in the derivative run, 384 s vs 2 s: 0.021 K in the adaptive runs), many grid cells wide. But every unfilled cell is bridged by a same-duration record pair: the lost-cell budget sits in `fixed_duration` pairs (derivative 889 cells, adaptive 7 and 16), not in changed-duration pairs (0 and 1).

## Per-run census

| run | ticks | selected | horizon ks | durations selected (s) | support / 3201 | legacy 12 s support |
|---|---:|---:|---:|---|---:|---:|
| copper-NIGHT-TEST-08-9501-base | 66606 | 66520 | 26.6 | 2,4,6,8,12 | 3197 | 3199 |
| derivative-1-NIGHT-TEST-08-9501-base | 33881 | 32592 | 13.6 | 2,4,6,8,12,24 | 2308 | 3199 |
| adaptive-5-NIGHT-TEST-08-9501-base | 161216 | 161181 | 64.5 | 2,4,6,8,12,24,48,96,192,384 | 3190 | 3198 |
| adaptive-5-NIGHT-TEST-15-9502-base | 163531 | 163087 | 65.4 | 2,4,6,8,12,24,48,96,192,384 | 3180 | 3196 |

The copper control is effectively fixed-duration (64,562 of 66,520 windows are 12 s); the derivative law selects between 2 and 24 s, and the adaptive law between 2 and 384 s (52,026 and 51,848 windows at 384 s).

| run | unfilled cells | gap>12 s | invalid between | record shadowed | outside envelope |
|---|---:|---:|---:|---:|---:|
| copper-NIGHT-TEST-08-9501-base | 4 | 0 | 0 | 2 | 2 |
| derivative-1-NIGHT-TEST-08-9501-base | 893 | 818 | 71 | 2 | 2 |
| adaptive-5-NIGHT-TEST-08-9501-base | 11 | 7 | 0 | 2 | 2 |
| adaptive-5-NIGHT-TEST-15-9502-base | 21 | 17 | 0 | 2 | 2 |

Unselected ticks and their cause (`all durations fail reason bits` / `reason ok but span or profile` / `reason and span ok, profile unsupported`):

| run | unselected | reason bits | span envelope | profile unsupported |
|---|---:|---:|---:|---:|
| copper-NIGHT-TEST-08-9501-base | 86 | 8 | 51 | 27 |
| derivative-1-NIGHT-TEST-08-9501-base | 1289 | 8 | 1246 | 35 |
| adaptive-5-NIGHT-TEST-08-9501-base | 35 | 8 | 0 | 27 |
| adaptive-5-NIGHT-TEST-15-9502-base | 444 | 5 | 0 | 439 |

## The derivative hole in detail

* **derivative-1-NIGHT-TEST-08-9501-base**: 33.0018 → 10.9559 K in 450.4 s (0.048947 K/s). Admissible ticks inside: 1 of 1126. Median observed span in the hole: 2 s 0.0932 K, 12 s 0.56226 K, 384 s 22.60671 K; profile width at the midpoint 0.07909 K, best span ratio 0.9468 against the 1.05 limit. Recorded applied power: 4.764 W in the band vs 31.97 W before it (observed command side only).
* **adaptive-5-NIGHT-TEST-08-9501-base**: 7.899 → 7.8857 K in 44.4 s (0.0003 K/s). Admissible ticks inside: 111 of 111. Median observed span in the hole: 2 s 0.00534 K, 12 s 0.00931 K, 384 s 0.1224 K; profile width at the midpoint 0.06279 K, best span ratio 0.0341 against the 1.05 limit. Recorded applied power: 5.837 W in the band vs 18.34 W before it (observed command side only).
* **adaptive-5-NIGHT-TEST-15-9502-base**: 6.3925 → 6.3817 K in 52.4 s (0.000208 K/s). Admissible ticks inside: 131 of 131. Median observed span in the hole: 2 s 0.00504 K, 12 s 0.00768 K, 384 s 0.08584 K; profile width at the midpoint 0.08285 K, best span ratio 0.007 against the 1.05 limit. Recorded applied power: 3.712 W in the band vs 15.33 W before it (observed command side only).

All 1126 ticks of the derivative hole carry a reason-valid 12 s window, which is why the legacy 12 s curve (reason bits only, support 3199 of 3201) fills this band; only 1 of 1126 ticks pass the span envelope. The difference between the legacy and the selected support in this run is therefore created by the span/profile filter, and the 12 s record bridge only seals it.

In the derivative hole the 2 s window is the scheme's floor and is 5 samples wide at 0.4 s; there even 5 samples span 1.18x the envelope at the midpoint, so no longer window can help and no shorter one exists in the design. The adaptive holes are the opposite case: every window is admissible and only the coordinate advance per 12 s is too small.

## Adaptive dwell gaps in detail

* **adaptive-5-NIGHT-TEST-08-9501-base**: 7 gap cells at 10.798, 10.768, 10.739, 10.682 K; the nearest rejected record pair moves the coordinate only 0.00741 K over 18.0 s, and in 100 % of cells that is below one grid cell. Longest stall: 7.899 → 7.886 K in 44.4 s with 111 of 111 ticks admissible and selected durations {'96': 1, '192': 110} inside it, i.e. the data exist and the bridge refuses them.
* **adaptive-5-NIGHT-TEST-15-9502-base**: 17 gap cells at 6.388, 6.345, 8.024, 7.917 K; the nearest rejected record pair moves the coordinate only 0.0076 K over 26.0 s, and in 100 % of cells that is below one grid cell. Longest stall: 6.393 → 6.382 K in 52.4 s with 131 of 131 ticks admissible and selected durations {'192': 1, '384': 130} inside it, i.e. the data exist and the bridge refuses them.

## Mean-coordinate algebra and sign convention

With `M_L(t) = L^-1 int_{t-L}^{t} T ds` and `Tdot = dT/dt`:

```
dM_L/dt = (T(t)-T(t-L))/L + (dL/dt)(T(t-L)-M_L)/L
        ~= Tdot (1 - Ldot/2)  =  -v - (dL/dt)*Tdot/2        (Tdot = -v, v > 0 in cooling)
M(L2)-M(L1) ~= -Tdot (L2-L1)/2 + T''(L2^2-L1^2)/24          (same end tick)
```

Sign: on a cooling segment `Tdot < 0`, so a *longer* window is *warmer* than a shorter one (a positive jump) and the mean coordinate lags the instantaneous temperature. Lengthening the window therefore raises the coordinate and pushes it up the T axis; shortening it drops the coordinate below the true temperature.

Direct check against the sealed windows (`algebra_jump`: observed vs predicted jump for every tick where two durations are both admissible; `algebra_fixed_L`: dM/dt at fixed 12 s windows vs the local Tdot):

| run | jump pairs | corr | ratio median | ratio p10–p90 | sign agreement | ΔL>24 s: n / median ratio / p10–p90 | fixed-L ratio |
|---|---:|---:|---:|---|---:|---|---:|
| copper-NIGHT-TEST-08-9501-base | 264073 | 0.9993 | 1.0006 | 0.9552–1.0452 | 1.0 | n/a | 1.0002 |
| derivative-1-NIGHT-TEST-08-9501-base | 76885 | 0.9988 | 0.9999 | 0.9728–1.0279 | 1.0 | n/a | 1.0 |
| adaptive-5-NIGHT-TEST-08-9501-base | 472230 | 0.9989 | 1.0003 | 0.7043–1.2938 | 0.978 | 20576 / 0.9968 / 0.9425–1.0532 | 1.0009 |
| adaptive-5-NIGHT-TEST-15-9502-base | 488344 | 0.9989 | 1.0005 | 0.6994–1.2987 | 0.9779 | 21100 / 0.9968 / 0.9422–1.0521 | 1.0009 |

The broad all-pairs p10–p90 in the adaptive rows is noise on tiny jumps (median predicted jump 0.0035–0.0037 K, comparable to the window-mean noise), not model disagreement: restricting to ΔL > 24 s, where the jump is resolvable, gives ratio 0.9968 with p10–p90 0.94–1.05 and sign agreement 1.0. Copper and derivative have no ΔL > 24 s pairs because long windows are never admissible there.

Measured coordinate offset of a window relative to the 2 s window at the same end tick (median, only where both are admissible — long windows are admissible only in slow segments, so these offsets are a lower bound on the fast-segment displacement):

| run | 4 s | 6 s | 8 s | 12 s | 24 s | 48 s | 96 s | 192 s | 384 s |
|---|---|---|---|---|---|---|---|---|---|
| copper-NIGHT-TEST-08-9501-base | 0.0105 | 0.021 | 0.0316 | 0.0533 | n/a | n/a | n/a | n/a | n/a |
| derivative-1-NIGHT-TEST-08-9501-base | 0.0193 | 0.0386 | 0.0576 | 0.1004 | 0.2144 | n/a | n/a | n/a | n/a |
| adaptive-5-NIGHT-TEST-08-9501-base | 0.0007 | 0.0011 | 0.0014 | 0.0019 | 0.0036 | 0.0059 | 0.0078 | 0.0127 | 0.021 |
| adaptive-5-NIGHT-TEST-15-9502-base | 0.0007 | 0.0011 | 0.0014 | 0.002 | 0.0038 | 0.0062 | 0.0079 | 0.0127 | 0.0209 |

## Duration-change stratification

| run | duration changes | up-jumps | up-jump stall median / total | coordinate up-jump median K |
|---|---:|---:|---|---:|
| copper-NIGHT-TEST-08-9501-base | 2758 | 1381 | 1.6 s / 2120 s | 0.00842 |
| derivative-1-NIGHT-TEST-08-9501-base | 2120 | 1062 | 0.4 s / 665.6 s | 0.01161 |
| adaptive-5-NIGHT-TEST-08-9501-base | 2275 | 1142 | 0.8 s / 2500 s | 0.01397 |
| adaptive-5-NIGHT-TEST-15-9502-base | 2221 | 1115 | 0.8 s / 2826 s | 0.01409 |

Record pairs split by whether the selected duration is the same at both endpoints:

| run | fixed-duration pairs | cells covered | attempted but unfilled | changed-duration pairs | cells covered | attempted but unfilled |
|---|---:|---:|---:|---:|---:|---:|
| copper-NIGHT-TEST-08-9501-base | 2780 | 2781 | 0 | 382 | 416 | 0 |
| derivative-1-NIGHT-TEST-08-9501-base | 2243 | 2223 | 889 | 73 | 85 | 0 |
| adaptive-5-NIGHT-TEST-08-9501-base | 3133 | 3126 | 7 | 62 | 64 | 0 |
| adaptive-5-NIGHT-TEST-15-9502-base | 3114 | 3099 | 16 | 81 | 81 | 1 |

## Invalid samples

* **copper-NIGHT-TEST-08-9501-base**: dropouts 1.030 % of samples (686 ticks), IV invalid 686, median spacing 97.0 ticks. Record pairs refused because unselected rows sit between the endpoints: 0, spanning 0 unselected ticks — reason bits 0, span 0, profile 0, of which sensor dropouts 0. Cells in that bucket: 0.
* **derivative-1-NIGHT-TEST-08-9501-base**: dropouts 1.030 % of samples (349 ticks), IV invalid 349, median spacing 97.0 ticks. Record pairs refused because unselected rows sit between the endpoints: 28, spanning 70 unselected ticks — reason bits 0, span 70, profile 0, of which sensor dropouts 0. Cells in that bucket: 71.
* **adaptive-5-NIGHT-TEST-08-9501-base**: dropouts 1.031 % of samples (1662 ticks), IV invalid 1662, median spacing 97.0 ticks. Record pairs refused because unselected rows sit between the endpoints: 0, spanning 0 unselected ticks — reason bits 0, span 0, profile 0, of which sensor dropouts 0. Cells in that bucket: 0.
* **adaptive-5-NIGHT-TEST-15-9502-base**: dropouts 1.030 % of samples (1685 ticks), IV invalid 1685, median spacing 97.0 ticks. Record pairs refused because unselected rows sit between the endpoints: 0, spanning 0 unselected ticks — reason bits 0, span 0, profile 0, of which sensor dropouts 0. Cells in that bucket: 0.

## Causal vs hypothesised

* **Causal (measured here).** Every unfilled cell is accounted for by one of four rules: outside the admissible coordinate envelope, shadowed by an earlier lower record, a record pair longer than 12 s, or a record pair spanning unselected (span-rejected) rows. The derivative band is one 22.05 K/450.4 s record hole whose interior is inadmissible by the span envelope at every duration; the adaptive gaps are record pairs of 0.007 K per 18–26 s against 0.017–0.03 K cells. The jump identity holds at ratio 1.000 (p10–p90 0.94–1.05 for ΔL > 24 s), and the measured offsets match its sign and scale.
* **Hypothesised (not tested here).** Why the derivative law allows 0.049 K/s at 11–33 K while the copper development envelope encodes a much slower regime, and why the adaptive law dwells at 6.4–10.8 K. The recorded applied power (4.764 W in the derivative hole vs 31.97 W before it) is consistent with commanded/actuator-limited cooling, but the controller was not modelled.
* **Not claimed.** No statement about the truth-side oracle error, Bayesian likelihood coverage, or feasibility of any alternative tolerance; the span envelope, `gamma_D` and `max_gap_s` were reproduced exactly as frozen.

## Reproduction

Inputs were copied read-only from serv2 into a session-local data root (no writes on the server); `OUT=/mnt/disk3/cvtl-iteration2-a-20261117-8d283852/output`, `RAW=/mnt/disk3/cvtl-autoresearch-night-20261117-452e6eba` (confirmation runs):

```
# derived (sealed outputs)
for f in estimate-selected.npz metrics.npz summary.json; do ssh serv2 "cat $OUT/runs/<run>/$f" > derived/<run>/$f; done
# raw + profile + manifest
ssh serv2 "cat ${RAW}/campaign/confirmation/runs/<run>/{observations.npz,checksums.sha256,config.snapshot.json,commands.npz}"
ssh serv2 "cat ${OUT}/{resolution-profile.npz,job-manifest.json}"
```

```
python3 support-audit.py --data-root <data-root> \
        --base .local/experiments/vtn-autoresearch-20261117/base \
        --out .local/output/vtn-iteration2-next-cycle-20261117
```

Exit code 0; elapsed 34.2 s; 78 frozen sources hash-matched against `source-hashes.json`; `resolution-profile.npz` matches `job-manifest.json`: True.

Reproduced from observations and the frozen estimator, bit-exactly: the selected-window mask (True), the selected coordinate/span/duration (max |Δ| = 0), and the projection support mask against `metrics.npz` (True). Artifact hashes match the run summaries and raw checksums (True).

## Limitations

* Four runs only, two laws plus the copper control; the numbers are those four records, not a population. Horizons differ (copper 26.6 ks, derivative 13.6 ks, adaptive 64.5 and 65.4 ks), so the runs are not like-for-like in duration; the mechanisms above are local to the named segments.
* The coordinate offsets are measurable only where two durations are simultaneously admissible; in fast segments the long window is inadmissible, so its displacement there is not measured.
* The algebra is first-order in L; the residual spread (p10–p90) is curvature (`T''L²/24`) and window-mean noise, not model disagreement.
* No ODE, controller, window-scheme or tolerance change was attempted; nothing on serv2 was written or modified.
