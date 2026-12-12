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

### Verified Code & Proof State (`PR #26 → PR #25 → OED2`, `650e25d` → `df8d15e` + `next63` Closure)
- **Full Publication-Grade Synthesis:** [OED2_SCIENTIFIC_REPORT.md](OED2_SCIENTIFIC_REPORT.md) (GPT-6.3 Astra Consultation #7: **`CONDITIONAL PASS`**; Consultation #8: power-aware ramp-onset gate & 34-pair/68-run fresh-seed validation scoped to a separate follow-up PR).
- **M0/M1 (`contracts.py`, `physics.py`, `plant.py`, `baselines.py`) — DONE:** Monograph 177 Cu `k(T)` + shared `copper_conductivity_and_drrr`, Sommerfeld+Debye Cu / linear SS304 sub-4 K `c_p`, 6-phase `LifecyclePhase` + `SettlementWitness`, explicit `TRACK`/`TRIP` latching, `Tf_check` quarantine, `audit_probe` closure, 36 synthetic `test_only` scenarios.
- **M2–M4 (`inference.py`, `windows.py`, `planner.py`) — `df8d15e` (`0fbd6be6…` / `f79e7ce0…`):** 2nd-order SDIRK2 Node-0 cartridge observer (`0.5/1/2 s` adaptive profiles, `0.8650 mW` `20–80 K` / `2.9866 mW` `10–20 K` cartridge-flux RMS), unified `power_reconstruction` (`"trapezoidal"` default / `"zoh"` for stepped/regression traces, `< 1e-14 W` profile-to-window energy parity in both modes), `[t_a_eff, t_b_eff]` window weights, `4.40 K` flat-clip fix, adaptive prior+local `(B0, bg_fix_frac)` numerical quadrature (`ess >= 3.0`), 6-phase nominal descent with Hermite terminal ramp-down (`1e-6 W = 1 uW` simulated OFF check), slew-down `_deadline_fallback`, strict `B3FrozenPlanner` isolation, and `same_calibration=True` repeat transfer. *(Follow-up PRs: power-aware ramp-onset veto before `planner.py:1334–1337` shortcuts per Astra #8; joint 24-D SBC calibration `maha_full = 68.8% (22/32)`, `p = 0.00081`; `dev_08/s3001` warm outlier `308.3 -> 329.0 mW`.)*
- **M5 (`ClosedLoop.lean`, `certify_trace.py`) — POST-`df8d15e` (`995264d5…` / `dc250cc6…`):** `verify_lean.sh` **`9/9` PASS (`504` theorems + `744` defs)**, `-DwarningAsError=true`, `Lean.collectAxioms` = `[Quot.sound, Classical.choice, propext]`. **`splice43` CLOSED** (`checkChunkAssembly_implies_global`, `c₂.intervalStart = c₁.now` seam + global cross-chunk ID uniqueness rejecting `gap600`/`overlap1`/`dupID` in Python & Lean `decide +kernel`). **`replay54` + `next63` (`10/10` field-source/alias bypasses) CLOSED**: `certify_trace.py` binds canonical `chosen_mode_id` to `action.menu_id or action.mode`, fails closed (`ValueError`) on conflicting aliases/fields, adds `window_physics` forwarding on `TraceCertificateCollector`, and preserves honest equal-power overlapping-cost ties (`15/15` certify tests w/ Lean). Full 5 Hz `dev_01_nominal` (`22,059` ticks): `22,059/22,059` Python ticks PASS, `45/45` compositional chunks PASS, `10/10` Lean `decide +kernel` receipts PASS (NOT all `22,059` ticks in kernel), `44` wall-clock decision-replay mismatches preserved after `tick 16472`.
- **M6 (`evaluator.py`, `benchmark.py`, `replay.py`, `sbc_coupled.py`) — POST-`df8d15e` (`3c3edd30…` / `04b4698c…` / `f6635b96…`):** Exact key-set & deterministic value parity across all 16 `trace[i]["action"]` fields, all 31 `decision_record` keys (only `tick_ms` exempt from exact equality), and every `evaluated_candidates[*]` dict (`34/34` M6 tests, `10/10` `next63` probes rejected); zero exterior dilation on `4.5 K`, exact `0.0 mW` static regime split, cubic path scoring, profile-bound `protocol_adherence`, unified 60–300 s / 5 mK settlement across all comparators, `replay.py` **`CONDITIONAL GO`** (`25/25` `unittest`, `0.114 uW` direct Node-0 / `< 1 mW` model-assisted, `0` gap windows).

### Critical Scientific Findings from Astra (Consultations #1–#8) & Neon Tracks 1–2
1. **What continuous CVTL actually measures (Astra #3 & #7, Radau-verified to `0.0092 mW`):**
   - Directly accessible: $\bar N_W = (E_h - \Delta H_{\rm fix} - \Delta H_{\rm S2})/L$. Distinguish (1) $N_{\rm path}$, (2) $N_{\rm ref} = Q_2 - B_0 - Q_{\rm rad}(82\text{ K})$ vs $Q_2 - B_0$, and (3) gross $Q_2(T_2)$. Note `evaluator.py` scores spline $Q_2$ against instantaneous $Q_{2,\rm eff}$ on visited core support (not window-averaged $e_N$), so the three RMS metrics have different supports.
   - Over identical `4.25 -> 4.15 K` 10 s support, two smooth loading histories differing only earlier gave **45.4 mW** (`0.25 W, 65 s`) and **32.1 mW** (`0.85 W, 90 s`) difference in mean $N$; slowing reduced memory (`+154.5 -> +59.7 mW`) while *increasing* departure from settled stationary capacity (`+32.4 -> -51.3 mW`).
2. **Exact scale symmetry (`P=0`) & nominal local Watt-reference gain bound (`P>0`, Astra #1–#3, #7):**
   - At $P=0$, common scaling leaves observations invariant to $7.1\times 10^{-15}$ (local SD floor `4.458%` = `2.726 W` at `280 K`).
   - At $P>0$ under the specified nominal local scale model and priors, $\sigma(Q_{280}) \ge 61.154/\sqrt{503.125 + \sigma_{\log g}^{-2}}$ (`122 / 153 / 304 / 597 mW` at `0.2 / 0.25 / 0.5 / 1%` gain SD; at `0.20%` the bound *permits* `150 mW`, without guaranteeing attainability). On `dev_01_nominal`, `9/13` knots (`[4.5, 70.0] K`) satisfy nominal $\sigma(Q_2) \le 0.15\text{ W}$ (`110 K` actual SD = `150.053 mW`).
3. **Post-Patch Step 3 (`650e25d`, 48 runs), Corrected `dev_02/s3001` Attribution, & Astra #8:**
   - **Strongest established gain:** cold-region sampling resolution at `4.5 K` — observed trailing max–min 10 s span **`0.412 K`** (`11/12` wins vs `Snodgrass+M2` `0.893 K` [`0.456`] & `B2_preopt` `1.957 K` [`0.202`] on both observed & simulator truth at matched `~4187 s` elapsed time, `24.54` vs `15.83/16.25 kJ`).
   - **Corrected `dev_02/s3001` & Astra #8:** Clean archived `650e25d` and `df8d15e` (`trapezoidal`, `clock_fn=lambda:0.0`) both match `cold63.py` bit-for-bit (`t_ramp=2855.2 s, R=120 s, span_10s=0.1811 K` obs / `0.1871 K` truth, `SD=24.46 mW`, `visited=True`); the earlier `0`-deadline-miss skip (`2855.0 s, R=240 s, 7.629 K`) ran on intermediate pure-ZOH `inference.py` (reproducible via `power_reconstruction="zoh"`), while the Step 3 CSV `8.184 K` skip was triggered by `1` deadline miss (`239.16 ms`) crossing the same `planner.py:1334–1337` onset bifurcation. Astra #8 proved the mechanism at `0.25 W/s` slew (`7.751 K` -> `0.196 K` with power-aware veto delaying onset `4.4 s`), rejected rate-only gating (`0.187 -> 0.737 K`), and scoped the fix + 34-pair/68-run fresh-seed validation panel to a **separate follow-up PR**.
   - **Unestablished claims (follow-up PRs):** overall accuracy superiority (`7/12` knot-RMSE wins each, all 95% CIs include `1.0`; `B3_frozen` keeps best `path RMSE = 124.9` vs `139.3 mW`; `0/12` target-certified), joint 24-D SBC calibration (`68.8% (22/32)`, `p = 0.00081`; `seed_base = 20260601` overlaps indices `100–131` of 200-trial `free`/`continuous_vb` panels; disjoint `N=8` `20260701` confirms `ln_heater_contact = 8/8`), full-trace Lean kernel receipt, minimum duration, and physical KDE420SA transfer.
4. **Repeat-Pass Transfer & Frozen Descent / C1–C2 Discipline (Astra #3, #5, #7):**
   - `same_calibration=True` keeps `ln_power_gain` SD invariant over 3 no-data hops (`0.1998%`); `same_mount` gives `12.2×` RMSE ratio at `1200 s` on same mount (`1.429 -> 0.118 W`), fails irreversibly on remount (`NIS = 4,198`, `12.33 W`, pre-update conflict gate required), while `remount` recovers cleanly (`0.102 W`, `12/13`).
   - Store **three separate products** (`frozen descent`, `post-freeze A-B-A stationary controls`, `refined posterior`). C1 bench priorities: real independent weighing of Cu/SS304/cartridge/cover (`UDE-4B` O4 used synthetic weighing), `>= 8 Hz` `LS218S #1` (`Ch1+Ch5` = `T2`/`T2_opp` per `OPERATOR_GUIDE_CVTL.md#L193`, avoiding phase-locked `167.6 mW` `1 Hz` ripple alias), `Tf_check` holdout, `T_htr` if available. Blind C2 (`2.0 kg` monolith) strictly excluded from development and tuning.

### In-Repository Audit & Verification Trail (Relative Links)
- Unified publication-grade scientific report & Astra #7 verdict: [OED2_SCIENTIFIC_REPORT.md](OED2_SCIENTIFIC_REPORT.md)
- End-to-end verification mapping & residual trust boundary: [VERIFICATION.md](VERIFICATION.md)
- Chronological research & Astra/Neon consultation log: [RESEARCH_LOG.md](RESEARCH_LOG.md)
- Live formal status dashboard: [../STATUS.md](../STATUS.md)
