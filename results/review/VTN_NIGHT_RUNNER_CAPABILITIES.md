# VTN overnight runner capabilities

Read-only capability audit for the question: which **new** runs can use an idle server tonight for
(1) true-vs-instrument Q2 without temperature-bin selection and (2) optimization of `Cv(Tv)` and
`G293(T2)`. No server access, no new runs, no edits to runtime/docs. Evidence cutoff: local artifacts
of 2026-11-13 21:21 MSK plus source as of this checkout (2026-11-14).

Files read: `AGENTS.md` (19 lines), `tools/virtual_experiment/coupled_cooldown/run_weekend_matrix.py`
(404), `run_weekend_expansion.py` (339), `run_stationarity_continuation.py` (459),
`protocol_pilot.py` (1142), `apiezon_bridge.py`, `model.py`, `run.py`, `temperature_bridge.py`,
`docs/VIRTUAL_EXPERIMENT_WEEKEND_{MATRIX,EXPANSION}.md`,
`docs/VIRTUAL_EXPERIMENT_STATIONARITY_CONTINUATION.md`,
`.local/output/review/VTN_TRUE_AND_MEASURED.md`, `.local/output/review/VTN_NIGHT_FUNCTIONAL_LAWS.md`,
and the evidence directories named below.

## 0. Bottom line

- **The existing storage contract supports true-vs-instrument Q2 without bins for completed runs.**
  The planned design contains2300 trajectories, but the last locally verified snapshot has2005
  completed records. Matrix runs and designated expansion full-audit runs keep dense instrument Q2;
  each successfully completed run is designed to retain exact per-window Q2 in `window_reference.npz`
  and `observations.npz`, from which instrument Q2 can be recomputed. Server files must be checked
  before claiming availability for every planned run. No new simulation is required where those
  source files are present.
- **`Cv(Tv)` and `G293(T2)` optimization cannot be launched with the current interface.** The
  matrix/expansion runners operate from frozen manifests and reject other rows; continuation only
  extends frozen rows. `Protocol` carries only scalar
  mass/G293, the virtual heat capacity is fixed OFHC copper, and the bridge shape is fixed
  Apiezon-normalized.
- **With the server idle right now, only two jobs are executable under the existing interface:**
  resume the continuation if it is unfinished, and a read-only Q2 extraction over existing results.
  A duplicate matrix/expansion is executable but scientifically empty (same rows, same seeds).
- Any physics night queue needs an approved patch whose minimal surface is listed in section 8.

## 1. State at the last local snapshot (not live-checked)

From `.local/GRACE-VTN-WEEKEND-MATRIX/matrix-status.json` (18:07 MSK) and
`.local/output/review/vtn_visual_continuation_contract.md` (`captured = 2026-11-13T21:21:39+03:00`):

| Job | Server directory | Manifest | State in snapshot |
|---|---|---|---|
| `weekend.J7yzae46` | `/home/rrandy/.local/share/cvtl-pilots/weekend.J7yzae46` | `5a87ff6f...82f00` | finished, 500/500; stop counts steady 244, horizon 235, map_boundary 21 |
| `expand.uJ8dlFqJ` | `/home/rrandy/.local/share/cvtl-pilots/expand.uJ8dlFqJ` | `9816bd84...a659da` | running, 1505/1800, 55 active, 240 queued |
| `steady-cont.bc3KlWKi` | `/home/rrandy/.local/share/cvtl-pilots/steady-cont.bc3KlWKi` | n/a | `waiting_previous` at 18:21 UTC; PID 668197 |

The snapshot is not final; current completion has not been verified (local evidence only).
Continuation input at this snapshot is all `horizon` rows: 235 + 622 = 857 trajectories, of
which 622 are VTN (`vtn_visual_continuation_contract.md:39-40`).

## 2. Exact CLI (verified from `argparse`, not executed)

All runners are Linux-only in their batch path (`/proc/meminfo`, `os.sched_getaffinity`); none runs
on this macOS checkout. Numerical-library threads are pinned to 1 inside `run_weekend_matrix.py:25-27`
before NumPy import, so external `OMP_NUM_THREADS` is not required.

**Matrix (500 rows, frozen):**
```bash
python3 tools/virtual_experiment/coupled_cooldown/run_weekend_matrix.py \
  --input .local/GRACE-VTN-WEEKEND-MATRIX/stage1.csv \
  --calibration .local/GRACE-VTN-METHOD-AUDIT/public/fixed/calibration.json \
  --output NEW_OUTPUT --workers 128 --validate-only
```
Drop `--validate-only` to execute into a new empty directory. `--input` must hash to
`S1_SHA256=635bc3d4...88ddfa` (`run_weekend_matrix.py:34`); calibration must be named exactly
`calibration.json` (`:367-368`) and have `profile=="test_only"` (`:376`).

**Expansion (1,800 rows, frozen):**
```bash
python3 tools/virtual_experiment/coupled_cooldown/run_weekend_expansion.py \
  --calibration CALIBRATION_JSON --output NEW_OUTPUT --prior PRIOR_JOB_ROOT \
  --workers 128 --validate-only
```
`--prior` is a job root containing `results/`, `run.pid`, `exit.code`; it must be the completed 500
run with manifest `PRIOR_SHA=5a87ff6f...82f00` (`run_weekend_expansion.py:22,175-205`).
`--validate-only` also needs `tools/virtual_experiment/coupled_cooldown/stage1.csv`; **that file is
absent from this checkout** (`run_weekend_expansion.py:284`). The evidence copy
`.local/GRACE-VTN-WEEKEND-MATRIX/stage1.csv` has the correct SHA-256 `635bc3d4...`.

**Continuation (12-h segments of frozen horizon rows):**
```bash
python3 tools/virtual_experiment/coupled_cooldown/run_stationarity_continuation.py \
  --root /home/rrandy/.local/share/cvtl-pilots \
  --output /home/rrandy/.local/share/cvtl-pilots/steady-cont.bc3KlWKi/continuation \
  --calibration /home/rrandy/.local/share/cvtl-pilots/expand.uJ8dlFqJ/base/calibration.json \
  --workers 128
```
Self-test (no server needed): `python3 .../run_stationarity_continuation.py --self-test
--calibration CALIBRATION_JSON` (`:441-448`). Continuation hard-codes the two source job names and
hashes (`:23-26`) and requires every source `horizon` row to stop at exactly 43,200 s (`:271-275`).

**Original pilot (fixed design, not a law scanner):**
```bash
python3 tools/virtual_experiment/coupled_cooldown/protocol_pilot.py BASE_WITH_CALIBRATION.json NEW_OUTPUT --workers N
```
Runs the fixed TUNING x PROTOCOLS design plus replays/controls (`:1022-1080`); it does not accept
arbitrary scenarios or laws.

No command in local evidence contains the server wrapper. The approved plans require detached
execution, system Python, one numerical thread, and `nice 15`
(`.grace/changes/active/C-CVTL-VTN-WEEKEND-{MATRIX,EXPANSION}/plan.xml:32`); the wrapper itself is
only present on the server (`launch.sh`/`daemon.sh` are hashed in `source.sha256`, not archived
locally).

## 3. Exact manifest gates

**Matrix CSV:** 30 columns, exactly as in
`.local/GRACE-VTN-WEEKEND-MATRIX/stage1.csv`:
`stage,run_id,scenario_id,protocol_id,family,amplitude_w,m_virtual_kg,virtual_enthalpy,bridge_profile,G293_w_k,bridge_cold_factor,Gc_factor,Gc_shape,A1_factor,A2_factor,Af_m2,storage_variant,generator,map_variant,observations,seed,repeat,power_cap_w,command_step_w,command_period_s,observation_period_s,horizon_s,fixture_mass_kg,purpose,run_order`.

`build_matrix` (`run_weekend_matrix.py:108-170`) requires the exact header, exactly 140 S1 rows,
`stage=S1`, `run_id=S1-<case>-<proto>-<seed>`, `run_order` 1..140, the 7 cases x 10 protocols x
seeds `4101/4102`, and exact fixed values (`Gc_shape=nominal`, `Af_m2=0`, `storage_variant=nominal`,
`generator=M0`, `map_variant=nominal`, `observations=O0`, `repeat=1`, caps 30 W / 4 W / 2 s / 0.4 s,
horizon 43200 s, fixture 0.972 kg). VTN rows must have `virtual_enthalpy=OFHC`,
`bridge_profile=Apiezon_normalized`, `bridge_cold_factor=1`; non-VTN must have `none/none/""`
(`:127-133`). It then generates 160 S1J and 200 WIDE rows. **There is no flag to add rows or change
the grid.**

**Matrix manifest JSON:** `schema=1`, `design="fixed_screening_matrix"`, `profile`,
`stage_counts`, `input_sha256`, `calibration_sha256`, `runner_sha256`, `pilot_inputs_sha256`,
`truth`, `estimator`, `observation_model`, `runs[500]` (`:172-187`). `pilot_inputs_sha256` hashes
every `*.py` in the runner directory, `wirths-table-3.csv`, `uncertainty.json`, `nist.csv`, and
`base/calibration.json` (`protocol_pilot.py:1013-1019`).

**Expansion rows/manifest:** 640 CORNER + 600 WIDE_CORNER + 560 VALIDATION; row fields
`stage,scenario_id,protocol_id,seed,run_id,generator,full_audit,observations,Gc_factor,A1_factor,A2_factor,family,amplitude_w,m_virtual_kg,G293_w_k`
(`run_weekend_expansion.py:33-59`). Manifest adds `prior_manifest_sha256`, `horizon_s`, `cut_s`,
`initial_k=300`, `fixture_mass_kg`, caps, periods, `durations_s`, `temperature_guard_k`,
`runners_sha256`, `inputs_sha256`, `generators`, export/estimator descriptions (`:61-85`).
`full_audit` is `ordinal < 2` per stage, i.e. exactly 6 dense runs (`:49-56`).

**Continuation manifest:** `profile`, `source_manifests` (two names/counts/hashes), `segment_s`,
`calibration_sha256`, `source_sha256`, `runs` (source rows plus `source_job`,
`source_result_sha256`), frozen under `results/matrix-manifest.json` (`:295-315`). Output layout is
`results/<source_job>/<run_id>/<endpoint>/`.

## 4. What is actually parameterizable today

| Knob | Model layer | Current CLI/manifest | Evidence |
|---|---|---|---|
| Contact multiplier `Gc` | Arbitrary positive float; multiplies physical joint conductance | Approved values only: 0.5/1/2 (S1J, CORNER) or 0.7..1.6 (VALIDATION) | `protocol_pilot.py:84,129`; `run_weekend_matrix.py:36-70,136-154` |
| A1/A2 radiative multipliers | Independent; generator-only, estimator stays nominal | Approved grid {0,1,2} in S1/S1J/WIDE; {0,2} in CORNER; 7 fixed triples in VALIDATION | `run_weekend_matrix.py:73-99`; `run_weekend_expansion.py:24-28` |
| Storage multiplier | Arbitrary float via `Scenario.storage` | Fixed by row `storage_variant=nominal` | `protocol_pilot.py:51-58,86-87` |
| Fixture area `Af` | Arbitrary via `Scenario.fixture_area` | Fixed `Af_m2=0`; column inert | `protocol_pilot.py:89-93`; `run_weekend_matrix.py:59-70` |
| Virtual mass | Arbitrary positive float | 1/2/10/30/100 kg (WIDE); 1/5/10 in S1 | `protocol_pilot.py:98-103` |
| `G293` scalar gain | Arbitrary positive float | 1/5/20/50/100 W/K (WIDE); 1/40/80 in S1 | `protocol_pilot.py:85`; `run_weekend_matrix.py:47-58` |
| Seed, repeat, horizon | Seed arbitrary; repeat/horizon fixed | Frozen seed lists; `repeat=1`; horizon 43200 s | `run_weekend_matrix.py:59-70`; expansion seeds `4301-4308,4401-4404,4501-4504` |
| `Cv(Tv)` law | **No**: virtual node is `copper.heat_capacity` x mass (OFHC) | No field; `virtual_enthalpy` must be `OFHC` | `protocol_pilot.py:100-102,114` |
| Bridge temperature shape | **No**: fixed published Apiezon `G0(T)` integral | `bridge_profile` must be `Apiezon_normalized`; column never read by `protocol_from_row` | `apiezon_bridge.py:21-66`; `protocol_pilot.py:123-124`; `run_weekend_matrix.py:100-106` |
| 4 K OFF latch | **No**: request is stateless each 2 s tick | No field | `protocol_pilot.py:174-191` |

Independent A1/A2 is genuinely independent in the forward model and the estimator is deliberately
kept nominal: `ScaledPilotModel` multiplies only generator areas (`run_weekend_matrix.py:73-86`),
`score_job` builds the estimator from base `Scenario` (`protocol_pilot.py:866-867`), and
`validate_adapter` checks both the scaling and that estimator areas remain nominal (`:323-358`).

## 5. Raw windows, exports, timing

Per candidate window the estimator emits (`protocol_pilot.py:588-686`):
`begin_s, end_s, delivery_s, duration_s, cell, guarded, quality, strict, heat_w, fixture_bg_w,
stage2_bg_w, fixture_release_w, stage2_release_w, q_c, Q2, q_c_radius, Q2_radius,
energy_radius_w, fixture_temperature_radius_w, stage2_temperature_radius_w,
fixture_physics_radius_w, stage2_physics_radius_w`, plus 8 `<q_c|Q2>_<synthetic|supported>_eligible`
and `_first` masks.

Exact reference per candidate (`truth_windows`, `:692-716`): `cell, strict, extension_code, q_c, Q2`.
`Q2` reference is `d(cooling_energy_j)/dt` over the same begin/end; it is independent of the
estimator and of temperature bins. `cell` is assigned with zero guard, `guarded` with
`GUARD_K=0.0439 K`; `strict` is the map-support condition. Tolerance is
`max(0.20 W, 0.05*|Q2|)` (`:688-690`).

Files per run:
- matrix `score_job`: `observations.npz`, `truth.npz`, `estimates.npz`, `estimates.sha256`,
  `window_reference.npz`, `cells.csv`, `result.json` (`:853-881`; completeness `run_weekend_matrix.py:207-226`).
- expansion `execute_row`: `observations.npz`, `estimates.npz` **or** `representatives.npz`,
  `truth.npz` **or** `truth-compact.npz`, `window_reference.npz`, `estimates-dense.sha256`,
  `cells.csv`, `result.json` (`run_weekend_expansion.py:119-151`). `window_reference.npz` is always
  dense, even for compact runs; `begin_s/end_s` are added only by expansion (`:139`).
- continuation per segment: `observations.npz` (last ~610 s), `truth-compact.npz`, `cells.csv`,
  `segment-observations.npz`, `new-claims.json`, `result.json`; older checkpoints lose their dense
  `observations.npz`/`truth-compact.npz` (`run_stationarity_continuation.py:143-214`).

Timing: `OBS_STEP_S=0.4 s`, `TICK_S=2 s`, window durations 6/12/24 s, `CUT_S=9000 s`,
`HORIZON_S=43200 s`, steady window 600 s, command cap 30 W / slew 4 W per 2 s
(`protocol_pilot.py:26-37,493-495`). Observation delivery delay is 0.207 s normally and 0.373 s on
every 20th sample when `missing=True`; IV delay 0.021 s; every 97th sample is missing
(`:204-226`). A 12-h run has about 107,940 candidate windows per duration (about 324k total).

**Bin-free Q2 is available today.**
- 500 matrix + 6 expansion full-audit runs: `estimates.npz` has Q2 for every candidate; join to
  `window_reference.npz` by row order.
- Up to1794 planned compact expansion runs: instrument Q2 is not stored, but for completed runs it can be recomputed from
  `observations.npz` with the nominal model; the existing
  evidence script already does exactly this at
  `.local/GRACE-VTN-STATIONARITY-CONTINUATION/error-20261113/read_errors.py:30-55`, including the
  length/order assertion, then reduces to one 24-s window per cold cell. Removing only the per-cell
  reduction (`:52-54`) yields all-window, no-bin Q2.
- **Gap:** per-window true `T2` mean/min/max is not stored. Compact runs discarded dense truth; the
  exact Q2 is retained but true temperature covariates are not. Observed `T2` mean/min/max is
  recoverable from `observations.npz` at 0.4 s. `VTN_TRUE_AND_MEASURED.md:52-74` already specifies
  the missing export (observed and reference T1/T2/Tf means/min/max, virtual energy, radius
  components, flags, raw T/U/I).

## 6. Input provenance

- Local canonical calibration: `.local/GRACE-VTN-METHOD-AUDIT/public/fixed/calibration.json`,
  SHA-256 `e84dbacd...c52bdb`, `profile=test_only`; masses stage1 2.645417767 kg, stage2
  0.843546451 kg, vtn 5.0 kg, fixture 0.972 kg; `stage2_extra_capacity_j_k=392.518534`.
- Frozen matrix input: `.local/GRACE-VTN-WEEKEND-MATRIX/stage1.csv`, SHA-256 `635bc3d4...88ddfa`,
  140 rows + header.
- Provenance set: `.local/GRACE-VTN-WEEKEND-MATRIX/source.sha256` lists every coupled-cooldown
  `*.py` (including `protocol_pilot.py`, matrix/expansion/continuation runners), `wirths-table-3.csv`,
  `uncertainty.json`, `data/materials/nist.csv`, `base/calibration.json`, `launch.sh`, `daemon.sh`.
  The same set enters `pilot_inputs_sha256` via `available_files` (`protocol_pilot.py:1013-1019`).
- Server inputs: `/home/rrandy/.local/share/cvtl-pilots/{weekend.J7yzae46,expand.uJ8dlFqJ,steady-cont.bc3KlWKi}`,
  each with `base/calibration.json`, `results/matrix-manifest.json`, status, and `.lock`.
- Local checkout lacks `tools/virtual_experiment/coupled_cooldown/stage1.csv`; only expansion
  `--validate-only` needs it (`:284`). Restore the evidence copy there if that check is rerun.

## 7. Resume, workers, storage

- **Resume is hash-idempotent.** Matrix/expansion skip a run only if `result.json` identity, status,
  file set, and SHA-256 match (`run_weekend_matrix.py:207-226`; `run_weekend_expansion.py:153-173`).
  Partial directories are renamed `*.partial-N` before retry (`:228-236`); failed rows are retried on
  the next invocation; exit code is 1 if any failure remains. `freeze_manifest` refuses to reuse an
  output directory whose manifest/hash differs (`:189-205`). Continuation resumes per 12-h segment,
  verifies every file hash, and deletes only superseded checkpoint NPZ (`:143-214`).
- **Workers:** up to 128; `workers=min(--workers, affinity)`; spawn pool; `install_adapter` replaces
  `pilot.PilotModel` with `ScaledPilotModel` in every worker (`run_weekend_matrix.py:83-86`).
  Admission is `min(CPU, RAM slots, disk slots) - active` with 48 GiB RAM reserve and 2.5 GiB per
  matrix/expansion job (`:238-251`), 4 GiB per continuation segment (`run_stationarity_continuation.py:31-33,346-347`).
  On the observed server (290.82 GiB available) the RAM ceiling is about 95-97 matrix jobs; the
  snapshot peaked at 94 active. Continuation ceiling is 60. CPU 128 is not the binding limit.
- **Storage:** per-active-job reservation is 0.35 GiB and disk reserve is 30 GiB
  (`run_weekend_matrix.py:29-34`); this is admission control, not a per-run quota. Compact runs keep
  observations, compact truth, first-window representatives, and **dense exact** `window_reference`;
  approximate footprint in prior notes is "tens of MB" per12h block; this is not a fresh measurement.
  Full dense runs additionally keep dense truth and all candidate estimates and are larger.
  Different snapshots of free space and finished-run counts do not establish a per-run storage
  bound because cleanup, concurrent work and filesystem layout are unknown. The exact current
  free space and actual bytes per new-law run must be measured. Cumulative capacity is `free_now` divided by
  actual bytes, so **check `df` before sizing a queue**; with tens of MB/run, tens of GiB buy hundreds
  of compact runs, while dense full-audit runs buy roughly one per 0.1-0.35 GiB.

## 8. Ready now vs requires an approved patch

**Ready now, under the existing interface:**
1. **Finish/resume the continuation** if `expand.uJ8dlFqJ` and `weekend.J7yzae46` are complete and
   `continuation-status.json` is not terminal. The command in section 2 is idempotent; it processes
   the full final horizon cohort in12h segments;857 is only the last incomplete-snapshot count.
   Current concurrency must be admitted from measured free RAM, not assumed from the old snapshot.
2. **Read-only bin-free Q2 extraction over existing results.** No manifest, no simulation, no
   physics approval: recompute instrument Q2 from `observations.npz` with
   `pilot.estimate_windows`, join by row index to dense `window_reference.npz`, and ignore
   `cell/guarded/strict` unless reported separately. This applies to completed runs with verified source files; add observed
   T2 stats from `observations.npz`. Precedent: `read_errors.py:30-55`.
3. A duplicate matrix/expansion is executable into a new directory but reproduces the same frozen
   rows and seeds (deterministic); it is not a new experiment.

**Requires an approved patch (no current CLI accepts these):**
1. **Generic row/manifest driver** for arbitrary scalar combinations and seeds. The model layer
   already accepts arbitrary `MatrixScenario`/`Protocol` floats; only row generation and validation
   are fixed (`run_weekend_matrix.py:108-170,363-404`; `run_weekend_expansion.py:33-59`). A driver can
   reuse `execute_row`/queue logic, but stage counts and reporting are hard-coded (`:23,206-219`), so
   either parameterize them or write a separate loop.
2. **`Cv(Tv)` table hook.** `PilotModel` already solves in per-node enthalpy/capacity tables and
   inverts by interpolation (`protocol_pilot.py:70-124`). Insert a virtual capacity table at
   `:100-102` before the mass multiplication at `:114`; no integrator change is needed.
3. **`G293(T2)` gain hook.** `command_request` already has delivered observed `t2` and fixture in
   hand (`:174-191`); replace the scalar `model.bridge(...)` with
   `gain(t2)/G0(293) * integral`. The exact precedent is `run.py:138-139`
   (`requested *= bridge_multiplier(stage2_k)`) with `temperature_bridge.py:30-47`; that path is not
   wired into the pilot.
4. **4 K OFF latch.** `command_request` is stateless, so latching OFF after observed `T2+guard<=4 K`
   needs state in the `simulate_trajectory` tick loop (`:373-430`) or a stateful controller object.
5. **Per-window export schema.** Add true/observed T1/T2/Tf mean/min/max, virtual and heater energy,
   flags, and radius components to `truth_windows`/`validate_windows` output and to
   `execute_row`/`score_job` (`:692-716,718-826,853-881`), per the list in
   `VTN_TRUE_AND_MEASURED.md:52-74`. Version the new keys; old NPZ remain valid.
6. **Dense-export selection.** `full_audit` is hard-coded to 6 runs (`run_weekend_expansion.py:49-56,129`);
   expose it per row or as a CLI flag if all night runs must keep all candidate Q2 and true T stats.
7. **Law parameters in the manifest.** Add hashed per-row fields for the `Cv` family and the
   `G293(T2)` knots, and a parity/positivity validator. The current `virtual_enthalpy`,
   `bridge_profile`, `bridge_cold_factor` columns are validated but never consumed
   (`run_weekend_matrix.py:100-106,127-133`).

**Deployment hazard.** `pilot_inputs_sha256` and expansion/continuation `inputs_sha256` hash every
`*.py` in `tools/virtual_experiment/coupled_cooldown/` (`protocol_pilot.py:1013-1019`). Adding or
editing a file there changes the manifest payload, so `freeze_manifest` refuses to resume an existing
output (`run_weekend_matrix.py:189-205`; expansion `:61-85`; continuation `:307-315`). Patch only
after `expand.uJ8dlFqJ` and `steady-cont.bc3KlWKi` are terminal, or deploy the new law code in a
separate package/path that does not alter this directory.

## 9. Smallest useful next action

Do not launch a physics queue yet. On the server, check
`expand.uJ8dlFqJ/exit.code`, `steady-cont.bc3KlWKi/continuation/continuation-status.json`, and
`df -h` on the job filesystem. If continuation is unfinished, restart it with the verified command
(section 2). If it is finished, dispatch the read-only, no-bin Q2 extraction over completed runs with verified files
(section 8.2) to produce the true-vs-instrument curves and the observed-temperature axis; only
then decide whether a patched night manifest is worth the storage.
