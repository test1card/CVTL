# OED2 Research Context — Mandatory Core Knowledge Pool

> **CRITICAL RULE (enforced in local `AGENTS.md`):** After EVERY context compaction, restart, or new worker onboarding on branch `OED2`, re-read this file and inspect the referenced primary documents before making any substantial scientific, physical, algorithmic, or formal decision. Keep this file synchronized with actual repository state.

---

## 1. Active Research Objective (Current `/goal`)

Autonomously bring **OED2** to a scientifically sound, working, reproducible demonstration of **with what uncertainty, temperature resolution, and minimum duration** the 2nd-stage cryocooler cooling-capacity curve $Q_2(T_2)$ of our **PRIDE KDE420SA** (with KDC6000V) can be reconstructed in **one continuous cooldown pass** from **300 K to the physically reachable minimum (~3–4 K)** under **free Stage-1 cooldown** (no added Stage-1 mass):

- **Experimental design constraints (strict):**
  - Researcher specifies priors on copper fixture properties, assembly inventory, and thermal contacts.
  - After cooldown begins, **virtual thermal load (CVTL)** engages based on the observed temperature drop (subject to hard warm-heater protections).
  - Thereafter, **smoothly and continuously regulate heating power $P_h(t) > 0$ and measurement window duration $L^*(x_t, \Sigma_t, \varepsilon)$** based on predicted uncertainty of the final $Q_2(T_2)$ curve and temperature resolution at the current descent rate. Slow down *ahead of time* where information/resolution would otherwise be lost; accelerate smoothly when the uncertainty budget permits.
  - **After load engagement, maintain continuous heating during the ACTIVE measurement descent (`ACTIVE_CONTINUOUS_HEATING`).** Exclude deliberate drops to `0 W`, rectangular steps, pulses, mid-descent shelves, and fixed measurement grids during active descent.
  - **Terminal Zero-Load Phase & Base-Temperature Settlement (Owner Clarification):**
    - The continuous positive-heating constraint applies to the **active measurement descent**. Final heater power MUST smoothly reach **confirmed `0.0 W` on BOTH branches** so the cryocooler reaches its true physically achievable minimum temperature under the existing assembly and parasitic heat loads.
    - The algorithm must autonomously choose the optimal onset of **nominal terminal ramp-down (`TERMINAL_RAMP_DOWN`)** and smoothly taper both branches to `0.0 W` while preserving maximum cold-region informativeness.
    - After confirmed zero power, continue recording temperatures and natural cooldown (**`ZERO_LOAD_COOLDOWN_SETTLE`**) until the settled **initial minimum temperature `T_min_initial`** (with uncertainty) is established.
    - Explicitly distinguish in both code and Lean 4: (1) premature zero-power drop during active measurement, (2) nominal terminal ramp-down to zero load, (3) emergency safety `TRIP`, (4) settled initial minimum temperature `T_min_initial`, and (5) completion of scientific estimation / curve release. Reaching `target_sd`, `diminishing_returns`, or passing the last spline knot is **NOT** sufficient reason to terminate the physical cooldown pass!
    - **Bonney hysteresis discipline:** Freeze `T_min_initial` (and the descent estimate) **BEFORE** any subsequent control heating/shelves, and store it strictly separately from any post-heating minimum temperature (`T_min_post_heat`).
  - Where a regime is physically unreachable, report the achievability boundary explicitly. Safety protections have unconditional priority.
  - Jointly refine $Q_2(T_2)$ and identifiable assembly parameters as data arrive; **determine whether natural smooth variations of actually delivered power $P_h(t)$ suffice to establish the absolute Watt scale of $Q_2$** (including Watt-reference gain uncertainty!). Preserve justified posterior knowledge for a subsequent pass accounting for assembly/mount changes and history.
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
    - First joint milestone: ONE complete reproducible closed-loop `B3` run from launch through real positive-power adaptive decisions to terminal zero-load settlement exported through `certify_trace.py` and verified by Lean 4 `decide +kernel` with ZERO hand-coded candidates!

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
2. **Literature Inventory & Bibliography:** [`literature/README.md`](../../literature/README.md) and [`literature/bibliography.csv`](../../literature/bibliography.csv) (15 primary PDFs with verified DOIs and SHA-256).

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
12. **Live Research Log:** [`formal/adaptive_oed/RESEARCH_LOG.md`](RESEARCH_LOG.md).

---

## 3. Current Verified State & Latest Astra + Neon Findings (2026-12-12)

### Verified Code & Proof State (Stage 2A)
- **M0/M1 (`contracts.py`, `physics.py`, `plant.py`, `test_adaptive_oed_m1.py`) — STAGE 2A DONE:**
  - Unified 3-term Monograph 177 `copper_conductivity_w_m_k` + shared `copper_conductivity_and_drrr` (`< 2.14%` vs NIST); continuous Sommerfeld+Debye Cu and linear SS304 sub-4 K `c_p`; `q2_shape_distortion` decoupled from `is_out_of_model`.
  - Explicit `ActuatorMode = Literal["TRACK", "TRIP"]` with latched `TRIP` immediate cutoff (`0.0 W`) + thermal-ceiling cut (`review-04/applied.py` **PASS**: `0.0 W`).
  - `ObservationLedger.ingest()` quarantines `Tf_check` and logs `bad_events`; `AssemblyPriorSpec` adds `bg_fix_frac`, `power_gain`, `initial_heater_temp_sd_k`; `plant.py` fixes `T_screen` startup warming and adds 9 isolated stress scenarios (`stress_08..stress_15`, 36 total). **`18/18` M1 tests pass.**
- **M5 (`ClosedLoop.lean`, `certify_trace.py`, `test_adaptive_oed_certify.py`) — STAGE 2A DONE:**
  - 9/9 Lean 4 + Mathlib modules pass `verify_lean.sh` (`-DwarningAsError=true`, 0 `sorry`/axioms).
  - Closed ALL Astra `probes.py` & `discussion02/terminal.py` counterexamples: per-step checks in `checkTraceChain`, `PriorChainWitness`, `checkTerminalRelease` with exact rational sorted interior `T2` gap check (`<= 30 K`), Lean `ActuatorMode` (`Track|Trip`) + `pPrev` continuity + `Trip` latching proofs, mandatory `publication_binding_sha256` + `require_replay_verified`, CI-portable `_has_lean_mathlib()` guard. **`8/8` certify tests pass** (both with `OED2_REQUIRE_LEAN=1` and simulated CI without Lean).
- **M6 (`evaluator.py`, `replay.py`, `test_adaptive_oed_m6.py`) — STAGE 2A DONE:**
  - Closed `review-04/release.py` (`NaN` & fabricated prior rejection) AND tightened `verify_release_by_replay` to `tol_w = 1e-4 W`, `sd_rel_tol = 1e-3`, exact `visited_mask`, plus `evaluate_release_against_truth` (replay before truth).
  - Added offline `journal v1` + `passport v1` shadow-mode replay (`U*I*sign`, `Tf_check` quarantine, `--cooldown-end-s`/`--exclude-intervals`, `T_screen_1`, `mass_kg: null` refusal, side-by-side `contact_flow`). **`14/14` M6 tests pass.**
- **In Flight (Stage 2A final pieces):** Worker B (`inference.py`, `windows.py` — unified L-stable BE cartridge observer + 11 assembly params + full-window domain gating) and `sbc_coupled.py` (16-core parallel matched 5-node SBC engine).

### Critical Scientific Findings from Astra (Consultations #1–#3) & Neon Tracks 1–2
1. **What continuous CVTL actually measures (Astra Consultation #3, Radau-verified to `0.0092 mW`):**
   - Directly accessible: $\bar N_W = (E_h - \Delta H_{\rm fix} - \Delta H_2)/L$.
   - Over identical `4.25 -> 4.15 K` 10 s support, two smooth continuous loading histories differing ONLY in earlier warm loading gave **45.4 mW** (`0.25 W, 65 s`) and **32.1 mW** (`0.85 W, 90 s`) difference in mean $N$.
   - At `4.2 K`, slowing reduced the memory term (`+154.5 -> +59.7 mW`) while *increasing* absolute departure from settled free-stage stationary capacity (`+32.4 -> -51.3 mW`) because opposing $T_1$ and memory terms had previously cancelled!
   - **Mandatory Evaluator/Report split:** Score 3 quantities separately whenever memory or $T_1$ coupling is active: (a) reconstruction error vs true window-averaged $N_{\rm path}$, (b) physical departure of $Q_{\rm eff}$ from stationary reference, (c) total error of published reference curve.
   - **Provisional reporting bands:** `280–300 K` (startup-conditioned $N$), `20–280 K` (path-dependent $N$), `6–20 K` (test explicitly for rate/storage/regenerator-history dependence), `3–6 K` (history-conditioned net capacity + loaded equilibrium, with separate stationary validation).
2. **Exact scale symmetry (`P=0`), Watt-reference gain bound (`P>0`), and smooth continuous identifiability (Astra #1–#3):**
   - At $P=0$, scaling $(Q_2, B_0, \varepsilon A, C, G_c, G_h, k)$ leaves observations invariant to $7.1\times 10^{-15}$ (local SD floor `4.458%` = `2.726 W` at `280 K`).
   - At $P>0$ with absorbed-power gain SD $\sigma_{\log g}$, exact invariance gives $\sigma(Q_{280}) \ge 61.154/\sqrt{503.125 + \sigma_{\log g}^{-2}}$ (`153 / 304 / 597 mW` at `0.25% / 0.5% / 1%` gain SD; uniform `0.15 W` impossible above `258 / 45.4 / 19.1 K`!).
   - Smooth continuous heating breaks common-scale invariance when power is calibrated, **but** in single-node monotone descent $\delta C(T)$ trades off with $N'(T) = N(T) - \delta C(T)\dot{T}$ (and power norm orthogonal to spline basis drops `19.0%` at 13 knots -> `1.92%` at 97 knots). Must report nuisance-projected data-only scale information & flexibility sensitivity!
3. **Cold-region continuous braking feasibility (Astra #3):**
   - Effective storage in the `4.2 K` trailing window is **`1.80 J/K`** (vs `0.389 J/K` isothermal!) due to heater/fixture thermal tail (`9.76 K` / `6.85 K`).
   - Realizing `D = 0.1 K`, `L = 10 s` at `4.2 K` leaves only **~18 mW** net cooling margin (`P/N = 0.9906` at `4.2 K`, `~0.995` at `3.5 K`). The old `0.85 × lower-bound` guard CANNOT realize this — need predictive full-state no-reversal constraint + honest infeasibility reporting when $N_{\rm hi} - C_{\rm path} D/L > N_{\rm lo}$.
   - Assigning a `0.109 K` trailing window average to its endpoint creates `+78.44 mW` error even with perfect calorimetry -> always evaluate on true window support!
4. **Baselines & Decisive `B3` Ablation (Astra #3 recheck of Neon Track 2):**
   - Continuous smooth heating (`Snodgrass_deriv`, `B2_preopt`, ~16 kJ, zero pulses) breaks scale symmetry `4–5×` (`RMSE = 0.084–0.143 W`, beating `Jagga_pulse` `0.667 W`). Recheck corrected: `B2_preopt` won RMSE on `3/4` scenarios (Snodgrass won maxSD on `3/4`), and Snodgrass's `4.5 K` visits straddled `7.3 -> 4.1 K`.
   - **Decisive `B3` test:** `B3_oed2` vs `B3_frozen` (identical continuous controller, live estimation, window selection, safeguards — ONLY posterior information used for heating optimization frozen at prior) + separate window-adaptation ablation.
5. **Frozen descent vs end-of-run stationary shelves & C1/C2 discipline (Astra #3):**
   - Store **three separate products**: (1) frozen descent, (2) terminal stationary controls (prioritizing `0_pre -> warming -> 0_post` A-B-A return check with 3-way equivalence/exclusion/unresolved decision), (3) refined posterior.
   - C1 priority: independent weighing of Cu/SS304/cartridge/cover (`UDE-4B`: weighing cut O4 transfer error `5.81 K -> 0.0304 K`!), `8 Hz` `LS218S #1` (`Ch1+Ch5`, avoiding `167.6 mW` `0.5 Hz` aliasing of `1 Hz` GM ripple), `Tf_check` quarantine, `T_htr` if available. Blind C2 (`2.0 kg` monolith) strictly frozen; keep `ADR 0015` detector + preregistered transient-region metric + separate E1/C2 absolute-accuracy rules.

### In-Repository Audit & Verification Trail (Relative Links)
- End-to-end verification mapping & residual trust boundary: [VERIFICATION.md](VERIFICATION.md)
- Chronological research & Astra/Neon consultation log: [RESEARCH_LOG.md](RESEARCH_LOG.md)
- Live formal status dashboard: [../STATUS.md](../STATUS.md)
