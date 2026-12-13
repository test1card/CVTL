# OED2 Research Context — Mandatory Core Knowledge Pool

> **CRITICAL RULE (enforced in local `AGENTS.md`):** After EVERY context compaction, restart, or new worker onboarding on branch `OED2`, re-read this file and inspect the referenced primary documents before making any substantial scientific, physical, algorithmic, or formal decision. Keep this file synchronized with actual repository state.

---

## 1. Active Research Objective (Current `/goal`)

Autonomously bring **OED2** to a scientifically sound, working, reproducible demonstration of **with what uncertainty, temperature resolution, and minimum duration** the 2nd-stage cryocooler cooling-capacity curve $Q_2(T_2)$ of our **PRIDE KDE420SA** (with KDC6000V) can be reconstructed in **one continuous cooldown pass** from **300 K to the physically reachable minimum (~3–4 K)** under **free Stage-1 cooldown** (no added Stage-1 mass):

- **Experimental design constraints (strict):**
  - Researcher specifies priors on copper fixture properties, assembly inventory, and thermal contacts.
  - After cooldown begins, **virtual thermal load (CVTL)** engages based on the observed temperature drop (subject to hard warm-heater protections).
  - Thereafter, **smoothly and continuously regulate heating power $P_h(t) > 0$** on the active descent. Account for the effect of descent speed on information and temperature resolution.
  - **After load engagement, maintain continuous heating during the ACTIVE measurement descent (`ACTIVE_CONTINUOUS_HEATING`).** Exclude deliberate drops to `0 W`, rectangular steps, pulses, mid-descent shelves, and fixed measurement grids imposed on the active trajectory.
  - **Terminal Zero-Load Phase & Base-Temperature Settlement (Owner Clarification):**
    - The continuous positive-heating constraint applies to the **active measurement descent**. Final heater power MUST smoothly reach **confirmed `0.0 W` on BOTH branches** so the cryocooler reaches its true physically achievable minimum temperature under the existing assembly and parasitic heat loads.
    - The algorithm must autonomously choose the optimal onset of **nominal terminal ramp-down (`TERMINAL_RAMP_DOWN`)** and smoothly taper both branches to `0.0 W` while preserving maximum cold-region informativeness.
    - After confirmed zero power, continue recording temperatures and natural cooldown (**`ZERO_LOAD_COOLDOWN_SETTLE`**) until the settled **initial minimum temperature `T_min_initial`** (with uncertainty) is established.
    - Explicitly distinguish in both code and Lean 4: (1) premature zero-power drop during active measurement, (2) nominal terminal ramp-down to zero load, (3) emergency safety `TRIP`, (4) settled initial minimum temperature `T_min_initial`, and (5) completion of scientific estimation / curve release. Reaching `target_sd`, `diminishing_returns`, or passing the last spline knot is **NOT** sufficient reason to terminate the physical cooldown pass!
    - **Bonney hysteresis discipline:** Freeze `T_min_initial` (and the descent estimate) **BEFORE** any subsequent control heating/shelves, and store it strictly separately from any post-heating minimum temperature (`T_min_post_heat`).
  - Where a regime is physically unreachable, report the achievability boundary explicitly. Safety protections have unconditional priority.
  - Jointly refine $Q_2(T_2)$ and identifiable assembly parameters as data arrive; **determine whether natural smooth variations of actually delivered power $P_h(t)$ suffice to establish the absolute Watt scale of $Q_2$** (including Watt-reference gain uncertainty!). Preserve justified posterior knowledge for a subsequent pass accounting for assembly/mount changes and history.
- [PRIMARY_DOC] **Open hypothesis (#34385).** The owner approved studying separate trajectory control and selection of the final analysis windows from the recorded descent. Coupled and separate approaches remain candidates.
- **Main scientific question (for ongoing debate with GPT-6.3 Astra):**
  - Establish what CVTL actually measures at different cooldown rates: effects of free $T_1(t)$, regenerator thermal history, thermal relaxation, and possible persistent GM hysteresis (Bonney 2003).
  - Distinguish where a single $Q_2(T_2)$ is valid, where the estimand is trajectory-dependent $Q_{2,\mathrm{eff}}(T_2, T_1, z)$, and where without an independent background anchor only net cooling power $N = Q_2 - B$ is recoverable.
  - **Freeze the descent estimate BEFORE any control measurements.** Stationary shelves are permitted ONLY at the end in the region where the direct stationary method is justified; distinguish descent reconstruction error from genuine physical regime differences (transient vs stationary); store any shelf refinement strictly separately.
  - Propose a minimal diagnostic **C1** and an independent transfer validation on **C2** (second physical mass — strictly excluded from development and tuning!).
- **Hard boundaries:**
  - Research-only Python + Lean 4 (`formal/adaptive_oed/`, `python/tests/test_adaptive_oed*.py`, local research docs).
  - **NEVER** modify protected Rust crates (`cvtl-safety`, `cvtl-instruments`, `cvtl-envelope`, `cvtl-store`, `cvtl-control`), `config/simulator.yaml`, or connect to physical hardware / assign hardware permissions.
  - Separate Lean proofs, synthetic `test_only` results, and physical bench evidence. Negative results and proven limits are first-class scientific deliverables.
  - **GitHub PR & `@codex review` discipline (owner mandate, updated 2026-12-12):**
    - **Autonomous lifecycle INSIDE `OED2`:** permitted without extra confirmation to create/sync feature branches, open PRs, resolve review findings, and **merge into `OED2`** (including PR #25 and subsequent PRs) STRICTLY after green CI + `@codex review` of the latest revision + resolving all substantial findings.
    - **`main` is STRICTLY EXCLUDED from autonomous development:** ONLY the owner decides integration of `OED2 -> main`!
    - Keep `formal/STATUS.md` continuously updated with date, checked revision SHA, CI status, verified ranges, open gaps, and relative links; move substantial Astra/Neon findings from scratch into the repository (relative links, no secrets/private paths/temp blobs).
  - **End-to-end Lean 4 verification & 3-verdict separation (`OED2_GOAL_v2.md` §6, `review-06`):**
    - Maintain `formal/adaptive_oed/VERIFICATION.md` mapping every substantial claim -> formula/assumptions -> code location -> Lean theorem -> input provenance -> regression test -> revision -> open gaps (incl. binary64-to-rational rounding bounds).
    - Separate three explicit verdicts: (1) **Experiment Execution**, (2) **Descent Completion** (chronological cooling direction rejecting `review-06` warming counterexample `[4..300 K]`, terminal A/B OFF confirmation, base settlement, rejecting positive-power `5 W` stop & `TRIP`), (3) **Curve Validity** (journal/passport/prior -> balance -> update -> window/action -> recovered `Q2` coverage & interior gaps separate from visited `T2`, blind truth post-freeze).
    - Target a reproducible closed-loop `B3` run with a trace certificate from launch through terminal settlement. Record Python trace coverage and the scope of Lean kernel receipts separately.

---

## 2. Mandatory Core Reading Pool (Exact Paths in Branch `OED2`)

### A. Literature & Prior Cryogenic / Metrology Foundation
1. **Full Literature Review:** [`docs/KVTN_LITERATURE_REVIEW.md`](../../docs/KVTN_LITERATURE_REVIEW.md) — especially §§4–13:
   - **Snodgrass et al. (2024, 2022):** Direct cryogenic virtual copper mass ($P_v = -m_v c_{p,\mathrm{Cu}} \dot{T}$, 2 s update) and programmatic distributed load emulation → CVTL virtual mass alone is NOT novel; must compare against `Snodgrass_deriv` and isolate what posterior-dependent continuous modulation adds.
   - **Jagga, Holland & Vanapalli (2021):** Transient calorimetry (23 W / 15 s pulse for $C_{\text{eff}}$ + constant-power cooldowns + added `1.25 kg` Cu mass verification); transient vs stationary net cooling power via regenerator thermal profile.
   - **Lotze, Rietberg & ter Brake (2025):** OFF-state $C(T), G(T)$ via differential warmups with PID-matched $T_1(T_2)$ and screen radiation sensitivity.
   - **Wirths et al. (2020) & Authelet et al. (2026):** Coupled 2-stage load maps ($Q_2$ depends on $T_1$); parasitic background budget (`Authelet`: ~35 mW wiring vs ~0.5 mW radiation → never model bench background as purely radiative!).
   - **Sosso & Durandetto (2018):** GM dynamic response near 4 K (`0.084 s`, `6.54 s`), time vs frequency agreement.
   - **Bonney (2003):** Persistent 0.1–0.2 K non-transient 4 K hysteresis after temporary heating on GM heads → single-capacitor relaxation memory is insufficient to rule out multi-branch hysteresis.
   - **MacLeod et al. (2019), Sarker et al. (2023), Martin (1973), Salerno (1993), Gmelin (1999), Woodcraft (2001), NIST OFHC, JCGM 100/101.**
2. **Literature Inventory & Bibliography:** [`literature/README.md`](../../literature/README.md) and [`literature/bibliography.csv`](../../literature/bibliography.csv) (15 source records with DOIs and SHA-256 catalogued separately).

### B. CVTL v2 Architecture, Roadmaps, Reports & ADRs
3. **CVTL v2 Roadmap:** [`docs/ROADMAP_V2.md`](../../docs/ROADMAP_V2.md) — strict separation of `q_c`, `N`, `Q_2`; immutable `journal v1`, physical `passport v1`, `inference-config.yaml`; `<= 1 uW` enthalpy gate; `contact_flow` cross-check; C1 → C2 freeze discipline.
4. **OED-1 Report:** [`docs/OED1_REPORT.md`](../../docs/OED1_REPORT.md) — sensor placement (`Tf_top/mid/bot` + heater), spatial bias (`contact_flow`), external sensors (`EIG` +17 nats vs minimal target-flow SD gain → target QoI directly!), probe steps (`0.807x` capacity SD), `Tf_check` holdout discipline.
5. **UDE-4B Report:** [`docs/UDE_4B_REPORT.md`](../../docs/UDE_4B_REPORT.md) — synthetic transient head discrepancy (`O0–O5`: static vs `linear_lag` vs `ude_1d`/`ude_2d`), C1 → C2 transfer, `2.0 kg` OFHC Cu monolith C2 recommendation, uncalibrated bands under model error.
6. **Key ADRs:**
   - [`docs/adr/0010-v2-python-stack-and-enthalpy-core.md`](../../docs/adr/0010-v2-python-stack-and-enthalpy-core.md)
   - [`docs/adr/0011-three-contracts-and-inference-config.md`](../../docs/adr/0011-three-contracts-and-inference-config.md)
   - [`docs/adr/0012-oed1-sensor-placement-and-cae-bridge.md`](../../docs/adr/0012-oed1-sensor-placement-and-cae-bridge.md)
   - [`docs/adr/0015-ude-transient-discrepancy.md`](../../docs/adr/0015-ude-transient-discrepancy.md)
   - [`docs/adr/0016-c1-external-cryodaq-and-stationary-curve.md`](../../docs/adr/0016-c1-external-cryodaq-and-stationary-curve.md)
   - [`docs/adr/0019-sciml-solver-convergence.md`](../../docs/adr/0019-sciml-solver-convergence.md)
   - [`docs/adr/0020-sciml-physical-conductance-prior.md`](../../docs/adr/0020-sciml-physical-conductance-prior.md) (physical $G_c(T)$ prior `0.25 W/K @ 4 K -> 28.9 W/K @ 300 K`, $\eta_{\min} = 0.95$).

### C. Bench & Hardware Protocols (Read-Only Reference — Zero Hardware Access)
7. **C1 First Cryo Pass Protocol:** [`docs/bench/FIRST_CRYO_PASS.md`](../../docs/bench/FIRST_CRYO_PASS.md)
8. **KDE420SA Q1=0 Stationary Protocol:** [`docs/bench/KDE420SA_Q1_ZERO_PROTOCOL.md`](../../docs/bench/KDE420SA_Q1_ZERO_PROTOCOL.md)
9. **Operator Guide & Real Hardware Specs:** [`docs/OPERATOR_GUIDE_CVTL.md`](../../docs/OPERATOR_GUIDE_CVTL.md), [`docs/bench/FIXTURE_CAD_CHECKLIST.md`](../../docs/bench/FIXTURE_CAD_CHECKLIST.md), [`docs/bench/C1_OFFLINE_INPUTS.md`](../../docs/bench/C1_OFFLINE_INPUTS.md), [`docs/bench/c1-fixture-passport.template.json`](../../docs/bench/c1-fixture-passport.template.json).

### D. Formal Verification Program & OED2 Plans
10. **Formal Program Status & Coverage:** [`formal/STATUS.md`](../STATUS.md), [`formal/COVERAGE.md`](../COVERAGE.md), [`formal/ACHIEVABILITY.md`](../ACHIEVABILITY.md).
11. **OED2 Plans & Addenda:** [`formal/adaptive_oed/PLAN.md`](PLAN.md), [`formal/adaptive_oed/PLAN_JOINT_ASSEMBLY_ADDENDUM.md`](PLAN_JOINT_ASSEMBLY_ADDENDUM.md), [`formal/adaptive_oed/PLAN_REPEAT_PASS_ADDENDUM.md`](PLAN_REPEAT_PASS_ADDENDUM.md).
12. **Research record:** [RESEARCH_LOG.md](RESEARCH_LOG.md) and the historical [OED2 scientific report](OED2_SCIENTIFIC_REPORT.md).

---

## 3. Verified state at `5f0ef913` (2026-12-13)

[PRIMARY_DOC] `origin/OED2 = 5f0ef913f0723d0fdcd5ee726d287db2a85e7b99`. GitHub reported **26/26 successful checks for each of the 12 PRs #45–#56**. Eleven are merged into `OED2`. PR #48 is an open draft at `42ad3a0c` with the design-only `2/3/7` bench profile.

| Merged PR | Scope at this revision |
| --- | --- |
| #51 · `af1b9baf` | Stage Review #4 fixes for locks, conflict ledger, A–B–A power evidence, SBC admission, smoothness and strict replay. [Ledger contracts](contracts.py), [replay](replay.py) |
| #52 · `6e51f4f5` | Canonical `2/3/7` thermometry. Six active roles (`T1`, primary `T2`, three fixture zones, `T_screen`), five diagnostic roles (`T2_opp`, `T2_60`, `T_heater`, `T_screen_flange`, `T_tank_plate`) and quarantined `Tf_check`. [Role contract](contracts.py) |
| #53 · `c5246ab4` | Astra #53/#55 R4 v2.6. `cascade_cone@OFF` starts at the first causally confirmed dual OFF. The OLS window is 2400 s and the trailing shape check uses 1200 s. Looks occur at OFF+3200/3400/3600 s. R4 evidence is replayed from the canonical ledger. [R4](settlement_v2.py) |
| #54 · `4495194` | One immutable publish snapshot, verification from the primary trace and canonical ledger, Panel B/C/D evaluation tables and `#32019` Hermite-ramp validation of the first confirmed OFF. [Dispatcher](confirmation_dispatcher.py), [evaluator](evaluator.py) |
| #55 · `98cb3cd` | Propagates cartridge state across skipped fit windows and binds the calorimetry inputs via `calorimetry_inputs_digest`. [Inference](inference.py), [replay](replay.py) |
| #56 · `5f0ef91` | Direct CryoDAQ2 WAL/Journal v1 intake through `cvtl_v2.c1` to `stationary_cooling_capacity`. Fresh OFF evidence can establish coverage. Late or contradictory readbacks can revoke it, including an independently logged contradiction and a WAL output record with an invalid unit. The stationary budget incorporates repeated nominal loads. [C1 pipeline](../../python/src/cvtl_v2/c1.py), [plateau checks](../../python/src/cvtl_v2/_c1_plateaus.py) |

[LEAN_PROOF] [ClosedLoop.lean](ClosedLoop.lean) is unchanged, SHA-256 `4832fb3c448c09b22d31416ee854a4e4d5ead9cfeee12dcbb7cc5f4a2d045734`. `checkNominalDescent_sound`, `checkTerminalRelease_sound` and `checkChunkAssembly_implies_global` concern the declared certificate checks. Execution, descent completion and validity of the recovered curve have separate verdicts. See [VERIFICATION.md](VERIFICATION.md) for the residual trust assumptions.

[PRIMARY_DOC] `crates/` and [simulator.yaml](../../config/simulator.yaml) are unchanged across #45–#56. The simulator retains `hardware_enabled: false` and `run_permission: unapproved`. **Panel B, Panel C v2, Panel D v2 (sealed seeds `>= 810000`) and C2 (2.0 kg Cu) remain `LOCKED / HOLD`.**

## 4. Scientific conclusions and limits

[CALC_OR_SIM] Astra #54–#68 and the independent SR-61, HCR-67 R3 and HCR-20018 R2 reviews delimit the open evidence. All three reviews returned **PASS · Simplicity: PASS** for their stated offline scope. The local support map passed 28/28 tests, retained 574/574 `guard` windows, showed 0/1165 effective-time violations and 0/1000 direct-support expansions in a separate synthetic check. The map is diagnostic. The strict gates and R4 still apply.

- [CALC_OR_SIM] **Active heating and posterior updating.** SR-61 provided support throughout 4.5–280 K on 20/20 heated paths. At `P = 0`, crossing 6→4.5 K took 1.57–1.59 s, yielding zero interior windows at the 3 s request. In four S/D pairs, `B3_frozen` took 2.25–2.34 times the energy (on D, about 57.0 versus 24.4 kJ) and reached `t_curve` 717–763 s later than B3. B3 passed conditional 10 mK R4 in 4/4 by 7200 s. Frozen passed in 0/4 because its first scheduled look was already beyond the horizon.
- [CALC_OR_SIM] **Control comparison remains `UNRESOLVED`.** B3 reached `t_curve` 120–191 s earlier across eight pairs, including 161.0 and 190.8 s on D. The main gain was the 20→6 K segment (144–178 s across the eight). On D with native windows, Classic's 6–20 K $E_2(N_{\rm path})$ was lower by 6.5 and 4.6 mW, below the 10 mW effect threshold. In the decoupled study, Forecast's full energy fell by about 1.8% with similar `t_curve` (on D, −13.4/+21.6 s). `ClassicFeedback` is the simple reference. Forecast remains experimental pending evidence of a benefit.
- [CALC_OR_SIM] **Forecast noise check.** With `trend.noise_k` set to 0.003 K, Astra #68 found no change to the target or correction on 103,697 active ticks. The independent reviewer found 0 action changes across 205,626 recorded ticks, including those 103,697 active ticks.
- [CALC_OR_SIM] **Times and trajectory effects.** In SR-61, `t_curve` was about 3400–3600 s and marked the first delivered 4.5 K crossing with supported data for the fit. Conditional R4 confirmed settlement 3200–3400 s after OFF on the completed B3/Classic trajectories. The 10 mK result depends on the assumed tail remainder. Strict 5 mK is `HOLD`. At constant true $Q_2$, the extreme open paths differ in $N$ by 308–350 mW, with 243–292 mW attributed to the screen in the relevant contrast. Coupling to $T_1$ shifts $Q_2$ by about 358 mW in `stress07`. Memory accounts for model differences of 277–427 mW in `stress04/13`. The 8→12→8 K return shelf isolates memory in that model.

[CALC_OR_SIM] **Merge controls.** In the 123-window dev02/B3 ablation behind #55, retaining cartridge prehistory lowered NIS from 5.79 to 0.53. The #56 mixed native-format rehearsal gave three qualified shelves and conditional $u_P(A)=10.244$ mW, including the A–A′ repeat.

[CALC_OR_SIM] **Achievability by band.** $E_2$ uses a log-temperature measure. Values below are model errors or conditional interval diagnostics for the stated contrasts.

| Band | What the open results establish |
| --- | --- |
| 4.5–6 K | $E_2(N_{\rm path})$ about 5–9 mW on smooth S/D with B3 or Classic. The separate background SD is about 62 mW in the B3 mixed-posterior diagnostic. |
| 6–20 K | $E_2(N_{\rm path})$ about 14–31 mW on the same smooth paths. The OFHC Cu heat capacity at 6 K is 32.6 times smaller than at 20 K. For windows of at least 1 s at 8 Hz, the median fraction of tested levels allowing a raw span of at most 0.10 K was about 0.20% with GM ripple and 9.52% after removing the 1.2 Hz harmonic in the paired synthetic control. |
| 20–80 K | $E_2(N_{\rm path})$ 169–333 mW on smooth S/D under the stock prior on `main13`. |
| 80–280 K | The corresponding warm $E_2(N_{\rm path})$ is 550–994 mW. On `main13`, formal $Q_{2,\rm path}$ intervals contained truth at 0/2049 grid points in 14/16 B3/Classic cases (8/8 B3, 6/8 Classic across S/D/C/W). Those grid points are not independent repeats. |

- [CALC_OR_SIM] **Enthalpy and temperature resolution.** A 5.65 K cold feature shifts the 80–280 K estimate by 277–493 mW on 13 knots and 937–1733 mW on 17 through the shared effective stage enthalpy $H_2(T)$. A correctly centred 5 g Cu-equivalent prior (0.674% of the model's 80–280 K enthalpy increment) cuts the shift below 100 mW in 8/8 comparisons. Only 2/8 meet the combined $N$, $Q_2$ and shift limits. With 10 g prior SD, +20/+50 g centre errors yield zero warm $N$ coverage in 12/16 and 16/16 cases with $|\Delta\mathrm{NIS}|\le 0.0055$. A 5 K FWHM Gaussian at 137 K retains only 8.4%/21.9% of its height on 13/17 knots in the noise-free projection. The distinct, broad W feature (40 K FWHM) is recovered on 17 knots at 136.25–137.00 K and 98–101% of height in the paired $N$ search for both controllers. Uniform 5 K resolution remains unsubstantiated.
- [CALC_OR_SIM] **Cadence.** With shared noise and LS3 at 2 s, changing the whole `2/3/7` schedule from 8 Hz changes cold $N$ by 0.73–3.09 mW RMS. At LS3 10 s the corresponding range is 0.67–3.04 mW. In the separate LS3-only sensitivity test, with LS1/LS2, power and windows fixed, the modeled correction to $T_1=50$ K is at most 2.2 mW RMS below 80 K for LS3 up to 10 s. In both `2/3/7` closed-loop tests the 0.375 s LS1 step failed the standard 8 Hz R4 gate.
- [UNMEASURED_HW] Actual unique-conversion cadence, phases, gaps and timing uncertainty remain to be measured.

[PRIMARY_DOC] **PRIDE KDE420SA/KDC6000V, Astra #64.** The local manufacturer excerpt `pride-excerpt.md` has SHA-256 `61d94119200aee52a6883abb1366c9d12001e7f5839e47118f23a172d4c2e818`. PRIDE warns of reduced reliability during $T_2>T_1$ “for long time” and specifies no duration, temperature difference or mechanism. The recommended ranges are $T_1=25$–80 K and $T_2=2.5$–20 K. The reference map spans 25–90 K and 2.5–24 K. The factory check is at 50 K / 4.2 K.

[UNMEASURED_HW] The physical inversion limits on this bench remain open. A falling $T_2$ with $P_h>0$ leaves the inversion protection in force.

[UNMEASURED_HW] **23 December goal.** Obtain a measured cooling-capacity characteristic over the accessible range with justified uncertainty. The investigation retains three paths.

1. **Dynamic descent.** Reconstruct $N_{\rm path}$ from the recorded descent on supported ranges with a justified enthalpy balance and uncertainty.
2. **C1-free.** Use a free cooldown as a diagnostic of acquisition and thermal behavior under the existing [C1 protocol](../../docs/bench/FIRST_CRYO_PASS.md).
3. **Possible stationary series.** Estimate $P_{\rm useful}(T_2)$ via raw CryoDAQ2 WAL → C1 → `stationary_cooling_capacity` when suitable plateaus and metrological evidence are available. Keep total $Q_2$ with background separate from the stationary heater load and dynamic $N_{\rm path}$. [Stationary protocol](../../docs/bench/KDE420SA_Q1_ZERO_PROTOCOL.md)

[PRIMARY_DOC] **Wire inventory.** `МС 0,35` is in stock, with installation and grade unconfirmed. `МГТФ 0,12` has been ordered. The as-built wiring remains unverified.

[UNMEASURED_HW] Keep external evidence of ports, Sense, calibrations, masses, OFF and residual power. C2 is a blind transfer check of $H_2(T)$ on 2.0 kg Cu, excluded from development and tuning. [Offline inputs](../../docs/bench/C1_OFFLINE_INPUTS.md)
