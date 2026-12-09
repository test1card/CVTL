# CryoDAQ2 CVTL Plugin Architecture

Self-contained integration package for running the Cryogenic Virtual Thermal Load (КВТН) on top of `cryodaq2` without modifying `cryodaq-core` or touching the protected Rust crates in `CVTL/crates/` ([`ADR 0018`](../../docs/adr/0018-cryodaq2-virtual-load-plugin.md)). For bench operation and operator procedures, see [`docs/OPERATOR_GUIDE_CVTL.md`](../../docs/OPERATOR_GUIDE_CVTL.md).

## Component Layout

```mermaid
flowchart LR
    subgraph Plugin["cryodaq-cvtl-virtual-load (Rust)"]
        PHY["physics.rs\nNIST Cu/SS304/Al6061\nVirtualBody::step_bounded\nallocate_ab_equal_current"]
        ENG["engine.rs\nCvtlEngine FSM\n3-zone H_C1 balance\nwindow-mean T2/T1\nColdConfirm calibration"]
        MAIN["main.rs\nIngress + HTTP loop\nStopDispatch preservation\n14 CVTL_1/* channels"]
        PHY --> ENG --> MAIN
    end

    subgraph Core["cryodaq-core"]
        ING["Ingress socket\n(measurements & CoreCommand)"]
        HTTP["HTTP API\n(/latest, /config, /alarms, /limits, /control)"]
    end

    subgraph UI["ui/cvtl/ (SolidJS)"]
        MOD["model.ts\nsnapshot parser, curve builder,\nArm validation & nonce"]
        TILE["CvtlCockpitTile.tsx\nArm / Stop-Takeover,\nlive q_c(T2) SVG, badges"]
        MOD --> TILE
    end

    MAIN <--> ING
    MAIN <--> HTTP
    TILE <--> HTTP
```

## Module Responsibilities

### 1. [`plugin/src/physics.rs`](plugin/src/physics.rs) — Deterministic Cryogenic Physics

Pure calculation module with zero I/O, zero global state, and O(1) memory per call:

- **NIST specific heat and enthalpy (`MaterialKind`):** `CopperOfhc`, `Ss304`, and `Aluminum6061` use 9-term NIST $\log_{10} c_p(\log_{10} T)$ polynomials on `[4, 300] K`, Debye $T^3$ continuation below `4 K`, and flat clamp above `300 K`. `specific_enthalpy_j_kg` integrates across 7 piecewise log-spaced segments (`[2, 4, 8, 16, 32, 64, 140, 320] K`) with 8-point Gauss–Legendre quadrature.
- **Cold-end heat-capacity floor (`effective_enthalpy_j`):** when `min_heat_capacity_j_per_k > 0`, `VirtualBody` uses $C_{\text{eff}}(T) = \max(m \cdot c_p(T), C_{\min})$. Whenever $m \cdot c_p(T)$ crosses $C_{\min}$ inside a segment, the integrator locates the exact crossover knot by 32-step bisection and splits the GL8 quadrature at the knot so $H_{\text{eff}}(T)$ remains $C^1$-smooth and strictly monotone.
- **Unconditionally stable implicit `VirtualBody::step_bounded`:** solves the backward-Euler enthalpy residual $H_{\text{eff}}(T) - H_{\text{old}} - \Delta t (P_{\text{body}} - \operatorname{clamp}(q_{\text{bridge}}(T, T_{\text{port}}), q_{\min}, q_{\max})) = 0$ by 48-step monotone bisection and returns the exact step-average flow $q_{\text{avg}} = P_{\text{body}} - (H_{\text{new}} - H_{\text{old}})/\Delta t$. Applying both lower (`slew_down`, unipolar `0 W`) and upper (`slew_up`, `p_max_w`, Keithley 2604B envelope) bounds inside the implicit step prevents virtual-body enthalpy drift and guarantees stability in stiff 5 K regimes.
- **3-zone C1 fixture inventory (`C1FixtureMasses`):** `0.117859 kg` hot Cu, `0.704568 kg` mid Cu, `0.152085 kg` tail Cu (`974.51 g` Cu total without the `61.4 g` bottom lid) plus `0.020 kg` SS304 fasteners at `Tf_mid`. Missing `Tf_hot` or `Tf_tail` falls back to `Tf_mid`; `Tf_check` never enters `enthalpy_j`.
- **Equal-current Keithley 2604B A/B allocator (`allocate_ab_equal_current`):** splits total requested power across Branch A (`44 Ω` default) and Branch B (`22 Ω` default) at equal cartridge current $I_A = I_B$, clamped inside both continuous DC regions (`6 V / 3 A` and `40 V / 1 A`) scaled by `k_v`, `k_i`. Enforces joint A/B cutoff: if either branch is `<= MIN_BRANCH_DRIVE_W` (`1e-6 W`), both collapse jointly to `(0.0, 0.0)` so one branch is never silently left holding an old setpoint.

### 2. [`plugin/src/engine.rs`](plugin/src/engine.rs) — State Machine, Balance & Calibration

Bounded-memory O(1) control and accounting loop (`MAX_BALANCE_RING = 3000`, `MAX_SLOPE_RING = 1800`, `TEMP_BIN_COUNT = 600` covering `3.0..303.0 K` in `0.5 K` bins):

- **States (`CvtlState`):** `Idle (0)`, `Armed (1)`, `Running (2)`, `ColdConfirm (3)`, `Done (4)`, `Fault (5)`. Re-arming is rejected while in `Running` or `ColdConfirm`.
- **Fail-closed guards:** any active state (`Armed`, `Running`, `ColdConfirm`) trips `Fault` on `source_fault_latched` or `T2 > t_max_k`, and reverts to `Idle` + `Stop` when `grant_valid` becomes `false`. Active heating (`Running`, `ColdConfirm`) trips `Fault` if `T2` is missing or older than `max_sensor_age_s` (`15 s` default), with no silent fallback to `Tf_mid`.
- **Windowed 3-zone balance (`window_balance`):** deduplicates repeated `/latest` polls using `t2_utc_us` freshness (`is_fresh_poll`), integrates measured electrical energy `smua_P + smub_P` (clamping `dt` to `10.0 s` and bumping `balance_gap_epoch` if `dt_raw_s > min(10.0 s, max_sensor_age_s)`), and computes `(dH_dt, q_c - B_obj, mean_T2, mean_T1)` over `60 s` and `90 s` windows using `3.0 s` edge-averaged `H_C1` (`n >= 6 && dt >= 12 s`) to suppress `1.0–1.2 Hz` GM ripple. Missing/stale `T2`, `Tf_mid`, `smua_P`, or `smub_P` bumps `balance_gap_epoch` and invalidates spanning windows. `T1` uses a separate `t1_gap_epoch` so a missing `T1` channel invalidates only `mean_T1`, never the Stage-2 heat balance.
- **Zero-lag curve registration & Stage-1 tracking:** during `Running`, dynamic bins accumulate `qc_minus_b_60s_w` and window-mean `T1` indexed by window-mean `T2` (`t2_win_mean_60s_k`) rather than endpoint `T2`.
- **Zero-reversal `ColdConfirm`:** `cold_confirm_points_w` is sorted strictly descending and bounded by `monotone_p_ceiling_w`. Shelves above the ceiling are skipped; `ColdConfirm` can only hold or step down. Each shelf requires `confirm_dwell_s = 300 s` of stability in commanded power, measured `smua_P + smub_P`, `|dT2/dt| <= 0.008 K/min`, `|dT1/dt| <= confirm_t1_slope_limit_k_per_min` (`0.02 K/min` default when fresh `T1` has sufficient OLS span, without deadlocking if `T1` is absent), and `|dH_C1/dt| <= 0.02 W` (across both `60 s` and `15 s` edge-averaged windows). Dwell accumulators (`confirm_p_meas_*`, `confirm_t2_*`, `confirm_t1_*`) are deduplicated on `is_fresh_poll`. When a shelf settles, the engine records `delta_resp_mw = 1000 * (q_dyn - p_shelf)` and `t1_mismatch_k = t1_dyn_k - t1_shelf_k`, raising a warning if `|t1_mismatch_k| > 2.0 K`.
- **Joint-cutoff rollback:** if `allocate_ab_equal_current` collapses below `MIN_BRANCH_DRIVE_W` during `Running`, the engine discards the candidate `VirtualBody` step and steps with `q_bridge = 0` so undelivered energy is not subtracted from the virtual body.

### 3. [`plugin/src/main.rs`](plugin/src/main.rs) — Ingress Loop, RPC Dispatch & Shutdown

- **Registration & telemetry:** registers as `plugin_type: "cvtl-virtual-load"` (`instrument_id: "CVTL_1"`) with 14 channels (`cvtl_state` through `cvtl_cal_t1_mismatch_k`). Accepts only `--socket`, `--http-url`, `--token`, `--id`, `--producer-id`, `--interval-ms` (default `200 ms`, clamped to `[100, 10_000] ms`).
- **Startup config fencing:** consumes the initial `/config` snapshot (`startup_config_synced`) before accepting any `command: "arm"`, so restarting the plugin cannot re-arm from a stale persisted config.
- **Target-preserving `StopDispatch`:** captures `(target_source, grant_id, was_heating)` at Stop time (`merge_stop`) and flushes any queued Stop to the original target before a subsequent re-arm can replace `cfg.target_source`.
- **Strict joint A/B RPC dispatch (`dispatch_drive_ab`):** either both `smua` and `smub` are `> MIN_BRANCH_DRIVE_W` and both receive `SetSetpoint`, or the plugin sends an explicit `Stop`. On partial A/B failure, it issues a best-effort `Stop` and latches `Fault`.
- **Honest Stop semantics:** sends `ControlOp::Stop` to `cryodaq-core` without attempting telemetry-based physical OFF confirmation. If the `Stop` RPC itself fails while `was_heating == true`, the plugin latches `Fault` and logs a directive to verify Keithley OFF directly; on ingress disconnect while heating, `attempt_shutdown_on_exit` sends a best-effort `Stop` before exiting.
- **Fail-closed `/alarms` polling:** HTTP or JSON parse failures on `/alarms` evaluate to `source_fault_latched = true`.

### 4. [`ui/cvtl/`](ui/cvtl/CvtlCockpitTile.tsx) & Profiles

- [`ui/cvtl/model.ts`](ui/cvtl/model.ts): pure, DOM-free domain module parsing the 14 `CVTL_1/*` channels plus `T2` and `smua_P`/`smub_P`, pairing `cvtl_qc_minus_b_60s_w` with `cvtl_t2_win_mean_60s_k` from client rings (`buildDynamicCurveFromRings`, strided evenly across the full ring history to `<= 240` points), flagging `|ΔT1| > 2.0 K`, validating draft parameters (including `body_heat_w` in `[0, 44] W` and `min_heat_capacity_j_per_k`), and generating a unique `arm_nonce`.
- [`ui/cvtl/CvtlCockpitTile.tsx`](ui/cvtl/CvtlCockpitTile.tsx): SolidJS cockpit tile rendering the state pill, live SVG curve against `KDE420SA_REFERENCE`, 8-tile readout grid, amber `ΔT1 > 2 K` badge, fault highlight on `|Tf_check − Tf_mid| > 200 + 15·P mK`, one-button `Взвести КВТН` (issues 12 h `grant` then writes `config.cvtl.run`), and `Стоп / Перехват` (sends `takeover`, direct `stop` to `keithley-1`, and `{ command: 'stop' }` to `config.cvtl.run`, displaying an explicit reminder that the operator verifies physical OFF).
- [`profiles/patch-cvtl.yaml`](profiles/patch-cvtl.yaml) & [`profiles/patch-cvtl-sim.yaml`](profiles/patch-cvtl-sim.yaml): opt-in `cryodaq-supervisor` patches for the live bench (port `7420`, `driver-keithley2604b --sense remote --interval-ms 230` non-harmonic against `1.0 Hz` GM, `cvtl-1 --interval-ms 200`) and isolated simulator testing (port `7430`, `driver-sim`). Exact `cryodaq2` wiring steps live in [`INTEGRATION_HANDOFF.md`](INTEGRATION_HANDOFF.md).
