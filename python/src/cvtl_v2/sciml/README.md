# Modular SciML Package (`python/src/cvtl_v2/sciml/`)

`cvtl_v2.sciml` is the offline Bayesian thermal-flux estimator for CVTL v2, refactored into a strict acyclic DAG of modules ([`ADR 0017`](../../../../docs/adr/0017-sciml-modular-architecture.md), [`ADR 0019`](../../../../docs/adr/0019-sciml-solver-convergence.md), [`ADR 0020`](../../../../docs/adr/0020-sciml-physical-conductance-prior.md)). `cvtl_v2.bayes_v2` remains a thin backwards-compatible facade.

`BayesV2Model` solves the **object-side inverse problem** (`target_quantity == "q_c"`, `boundary_mode == "stage2_boundary"`, `node_count == 4`) with prescribed Stage-2 boundary temperature `T2(t)` and estimates both `q_c` and the measurable combination `q_c − B_obj` over requested windows.

## Module DAG

```mermaid
flowchart TD
    PHY["physics.py\nC1 NIST cp/H/T, GL5 decode,\nHust-Lankford k(T;RRR), PCHIP"]
    OBS["observation.py\nContinuous OU + white Kalman,\nobs_times_s event schedule"]
    MOD["model.py\n4-node T-branch ODE,\nStepTo graded mesh,\nkvaerno3 / kvaerno5, GP prior"]
    INF["inference.py\nMAP (L-BFGS-B + Newton) +\nLaplace / PSIS-IS / BlackJAX NUTS"]
    DIA["diagnostics.py\nPPC, prior sensitivity, SBC,\nassess_inference_suitability()"]
    ADP["adapter.py\njournal v1 + passport v1 ->\nBayesV2Model (Tf_check isolated)"]
    CLI["cli.py / __main__.py\npython -m cvtl_v2.sciml,\nreceipt.json + sciml_report.json"]

    PHY --> MOD
    OBS --> MOD
    MOD --> INF
    OBS --> INF
    MOD --> DIA
    OBS --> DIA
    INF --> DIA
    PHY --> ADP
    MOD --> ADP
    ADP --> CLI
    INF --> CLI
    DIA --> CLI
```

## Module Breakdown

### 1. [`physics.py`](physics.py) — Smooth Cryogenic Thermodynamics
- Loads exact analytical NIST coefficients from the catalog for OFHC copper (`ofhc_rrr100`, $c_p$ and $k$) and austenitic steel (`ss304`, $c_p$) across `[2, 330] K` in `float64` (`jax_enable_x64 = True`).
- Extends $c_p(T)$ beyond `[4, 300] K` with tangent-matched log–log continuation (bounded Debye low-$T$ slope in `[0.5, 3.5]`, Dulong–Petit high-$T$ slope in `[0.0, 1.0]`), yielding $C^1$-smooth enthalpy $H(T)$ with `4 K` and `300 K` anchored in the quadrature mesh.
- Inverts enthalpy $H \to T$ (`decode`, `decode_mixed`, `decode_h`) using 4 Newton iterations paired with 5-point Gauss–Legendre quadrature (`_GL5`, `< 2.5e-12 K` round-trip accuracy), evaluating mixed Cu + SS304 nodes jointly.
- Provides Hust–Lankford (`Mono 177`) RRR-dependent copper conductivity $k_{\text{Cu}}(T; \text{RRR})$, PCHIP forcing interpolation, and natural cubic spline bases over temperature knots.

### 2. [`observation.py`](observation.py) — Continuous-Time Correlated Noise
- Evaluates exact continuous-time white + Ornstein–Uhlenbeck AR(1) Kalman innovations (`_innovations` for 1D, `_multivariate_innovations` for equicorrelated multi-channel `channel_corr in [0, 0.98)`), supporting arbitrary missing-data masks and exact per-sensor measurement timestamps `obs_times_s` via `_build_obs_event_schedule`.

### 3. [`model.py`](model.py) — 4-Node T-Branch ODE & Deterministic Graded `StepTo` Mesh
- Implements `BayesV2Model` for both `serial` and `c1_t_branch` 4-node calorimeter topologies (`[heater, top, mid, bot]` + cumulative energy channels `[E_h, E_B, E_qc]`), GP-correlated knot priors (`build_gp_prior_cholesky` with `matern32`, `matern12`, `rbf`, or `diagonal` kernels), and `DirectAdjoint` / `RecursiveCheckpointAdjoint` / `ForwardMode` differentiation.
- **Deterministic graded `StepTo` mesh (`step_mode="fixed"`, default):** `_build_graded_step_grid(times, jumps, max_dt_s, n_sub_jump)` hits all observation/window knots and power-jump timestamps, inserts geometric boundary layers (`2 ms` to `5 s`) after $t_0$ and each power jump to resolve stiff millisecond heater transients, and subdivides intervals larger than `max_dt_s` (auto-capped at `5.0 s` with `n_sub_jump = 6` at baseline `rtol = 1e-8`, or explicit override). Fixing the step sequence removes `PIDController` step-switching discontinuities under AD/FD, L-BFGS-B line search, and HMC/NUTS.
- **ESDIRK solvers (`solver="kvaerno5"` default, `solver="kvaerno3"` fast option):** `_JumpKvaerno5Fixed` and `_JumpKvaerno3` clamp right-held interval power and force FSAL resets (`made_jump |= at_jump`) at every jump knot using roundoff-safe `optx.Newton` tolerances, maintaining heater energy conservation `<= 0.01 uW` and enthalpy balance `<= 1 uW`. `step_mode="adaptive"` (`PIDController`) remains available for reference checks.

### 4. [`inference.py`](inference.py) — MAP+Laplace, PSIS-IS & Preconditioned NUTS
- `verify_gradient_ad_vs_fd`: cross-checks reverse-mode AD against both `ForwardMode` AD (`< 1e-7`) and central finite differences (`< 1e-5`).
- `fit_map_laplace_v2`: multi-start two-phase MAP (`L-BFGS-B` with clean restart -> modified-Newton Armijo polish with exact Hessian and SPD Gauss–Newton fallback) plus scale-invariant QR-Cholesky inverse covariance (`MapLaplaceV2`) and union-find basin counting (`n_distinct_modes`).
- `laplace_student_t_is`: Student-$t$ importance sampling with Pareto-smoothed importance weights (`_psis_khat`, Vehtari $\hat{k}$ threshold, ESS) and Hyndman–Fan type 2 `weighted_quantiles`.
- `sample_preconditioned_nuts`: optional preconditioned BlackJAX NUTS (install extra `nuts` -> `blackjax>=1.2`) returning split-rank $\hat{R}$, bulk/tail ESS, divergences, E-BFMI, and tree-depth saturation diagnostics.

### 5. [`diagnostics.py`](diagnostics.py) — Fail-Closed Suitability Gates
- Implements `prior_predictive_check`, `prior_sensitivity_audit` (power-scaling $\gamma \in \{0.25, 1.0, 4.0\}$), `residual_and_ppc_diagnostics` (Kalman whitened innovations, lag-1 ACF, pairwise cross-channel correlation, PPC RMSE $p$-value), and `posterior_sbc` (exact posterior SBC when `y_obs` is provided).
- **`assess_inference_suitability()`** separates three independent gates and maps them fail-closed to `overall_status`:
  - **`computational_ok`:** MAP converged, `min_hessian_eig > 0`, valid PSIS-IS (`is_valid == True`) when used, and for NUTS: finite `max_rhat <= 1.05`, `min_ess_bulk >= 100`, `min_ess_tail >= 100`, `divergences == 0`, zero invalid diagnostic coordinates. Any failure yields `overall_status = "rejected"` (CLI exit code `2`).
  - **`identifiability_ok`:** single MAP mode (`n_distinct_modes == 1`), `scale_identifiable == True`, `n_usable_obs > 0`, and non-zero watt excitation (`pure_cooldown_zero_power == False`).
  - **`metrological_ok`:** no temperature fallback (`screen_fallback_to_t1 == False`, `t1_fallback_to_t2 == False`), finite PPC $p$-value inside `[0.02, 0.98]`, and `max_abs_acf_lag1 <= 0.6`.
  - If `computational_ok` passes while either `identifiability_ok` or `metrological_ok` fails, `overall_status` degrades to `"diagnostic_only"` — never `"suitable"`.

### 6. [`adapter.py`](adapter.py) & [`cli.py`](cli.py) — Canonical Offline Entry Point
- `from_journal_and_passport()` validates `journal v1` and `passport v1`, checks forcing/electrical channel support against `max_gap_s`, integrates exact cumulative electrical energy $E_h(t)$ (ZOH for `previous` channels, exact quadratic Simpson integration for `linear` $V(t)\cdot I(t)$), matches raw sensor observations injectively onto exact timestamps `obs_times_s`, and excludes `Tf_check` completely from the model.
- `python -m cvtl_v2.sciml` enforces `target_quantity == "q_c"`, `boundary_mode == "stage2_boundary"`, and `node_count == 4`, writes `receipt.json` (SHA-256 hashes of inputs and config), runs inference + suitability gating, and writes `sciml_report.json`:

```sh
cd python
uv run --locked python -m cvtl_v2.sciml JOURNAL.json PASSPORT.json \
  --config inference-config.yaml \
  --output OUT_DIR \
  --solver kvaerno3 \
  --step-mode fixed \
  --is-draws 512
# Add --nuts --nuts-chains 4 --nuts-warmup 200 --nuts-samples 200 for BlackJAX NUTS
```

See [`../README.md`](../README.md) for the broader Python v2 pipeline and [`docs/ARCHITECTURE_V2.md`](../../../../docs/ARCHITECTURE_V2.md) for system-level contracts.
