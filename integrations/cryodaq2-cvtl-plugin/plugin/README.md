# `cryodaq-cvtl-virtual-load` (КВТН)

Independent CryoDAQ v2 plugin implementing the one-button **Cryogenic Virtual Thermal Load (`VirtualBody`)** for strictly non-stationary cryocooler cooldown measurements and optional cold-end dynamic-vs-stationary response calibration.

## State Machine (`IDLE → ARMED → RUNNING → COLD_CONFIRM → DONE / FAULT`)

1. **`IDLE`**: observes telemetry without energizing heaters.
2. **`ARMED`**: operator clicks **«Взвести КВТН»** in `/cvtl` (`Alt+7`), issuing a time- and power-bounded `Grant` on `keithley-1` and configuring `config.cvtl.run`. Heaters remain `OFF (0 W)` until cryocooler cooldown is detected (`ΔT ≥ trigger_drop_k` and rolling 60 s OLS `dT₂/dt ≤ −trigger_slope_k_per_min`).
3. **`RUNNING`**: integrates the NIST `VirtualBody` (`CopperOfhc` / `Ss304` / `Aluminum6061`, implicit backward-Euler with optional cold-end `min_heat_capacity_j_per_k` floor via exact monotone `H_eff(T)`) across `BridgeModel` (`Constant` or `CryogenicContact`), enforces Keithley 2604B DC envelope (`6 V / 3 A`, `40 V / 1 A`, `k_v = k_i = 0.9`) with equal-current `smua`/`smub` allocation for qualified `44/22 Ω` or `50/25 Ω` (`2:1`) fixtures and slew limits, integrates measured `smua_P + smub_P` across valid poll ticks, publishes deduplicated 3-zone C1 enthalpy balance `q_c − B_об` (`60 s` and `90 s`) across 16 channels, and monitors strictly held-out `Tf_check − Tf_mid` symmetry without feeding `Tf_check` into estimation.
4. **`COLD_CONFIRM`** *(optional, strictly descending powers, no upward reversal)*: holds short cold-end confirmation points, computes the response calibration residual `Δq_resp(T₂) = q_c_dyn(T₂) − P_h_shelf` (mW) where parasitic `B_об` cancels to first order, enforces fresh end-of-dwell completion and `T1` OLS confirmation (`require_t1_confirmation`, resetting `t1_ring` cleanly on gaps and never silently passing unconfirmed `T1`), and records worst/latest Stage-1 `T₁` consistency (`cal_t1_worst_mismatch_k`, `cal_t1_coverage_status`) with warnings whenever `|t1_dyn − t1_shelf| > 2.0 K` or `T1` is unconfirmed.
5. **Honest shutdown & fail-closed safety**: stale/lost `T₂` during active heating, `T > T_max`, source fault latch, or operator `Takeover`/`Stop` dispatches `Stop` to the source target and zeroes power. The plugin does **not** attempt telemetry-based physical OFF confirmation — verifying physical Keithley OFF is the operator's responsibility (Keithley front panel / Keithley tile).

## Usage

```bash
cryodaq-supervisor profiles/millimetron-stand.yaml --patch profiles/patch-cvtl.yaml
```
