# Python v2 Research Pipeline (`python/src/cvtl_v2/`)

`cvtl_v2` is the strictly offline scientific pipeline for CVTL v2 (Python 3.12, managed with `uv`). It validates recorded stand data and physical passports, runs C1 plateau and enthalpy-balance diagnostics in parity with `tools/contact_flow/`, supports OED and 3D CAE verification, and hosts the modular SciML Bayesian estimator in [`sciml/`](sciml/README.md).

`cvtl_v2` never communicates with instruments, never controls power sources, and never issues hardware admission permissions ([`docs/ROADMAP_V2.md`](../../../docs/ROADMAP_V2.md)).

## Module Map

| Module | Role |
|---|---|
| `contracts.py` | Strict Draft 2020-12 JSON Schema validation for `journal v1` ([`journal.schema.json`](../../../tools/contact_flow/journal.schema.json)), `passport v1` ([`passport.schema.json`](../../../tools/contact_flow/passport.schema.json)), and `inference-config.yaml` ([`inference-config.schema.json`](../../schemas/inference-config.schema.json)); duplicate-key and YAML 1.1 bool rejection; anti-leakage field scanner; SHA-256 `build_receipt()`. |
| `_c1_cryodaq_v1.py` | Direct offline normalizer converting CryoDAQ v1 long CSV or SQLite exports into canonical `journal v1` using a declared channel mapping (unit scaling, ISO-8601 timestamps, aperture and `max_gap_s` declarations). |
| `_c1_tabular.py` | Tabular CSV/TSV adapter for converting external test tables or CAE exports into `journal v1`. |
| `c1.py` | End-to-end offline C1 diagnostic CLI and runner (`run_c1_pipeline`): ingests `journal v1`, CryoDAQ v1, or Rust raw captures; runs `tools.contact_flow.analyze` parity; computes combination uncertainty intervals (`(E_h − ΔH)/L` without fabricating `E_B` or `q_c`); checks `Tf_hot − Tf_tail` and `Tf_check − Tf_mid`; writes JSON/CSV summaries and headless figures. |
| `_c1_plateaus.py` | Observational stationary plateau detector (`detect_stationary_plateaus`) and nominal object balance (`sensor_window_balance`). Computes continuous-time OLS slopes, multi-lag GM-ripple high-frequency noise tolerance (`_HF_MAX_LAG_S = 10 s`, `_LOCAL_SLOPE_NOISE_Z = 4.0`), rejected-plateau diagnostics, and aperture-limitation tracking. A detected plateau is a diagnostic on recorded channels, not a steady-state certificate. |
| `_c1_plots.py` | Deterministic headless Matplotlib (`Agg`) figures (`plot_capacity`, `plot_fixture`, `plot_stationary_capacity`) with no interpolation across unavailable windows. |
| `materials.py` | Deterministic NIST cryogenic material curves (`ofhc_rrr100`, `ss304`, etc.) and enthalpy integration primitives shared with the ODE layer. |
| `thermal.py` | Deterministic JAX/Diffrax enthalpy dynamics (`STAGE2_BOUNDARY` and `COUPLED_STAGE2`) with exact right-held `Signal.held_energy(a, b)` integration across power steps. |
| `balance.py` | Finite-window energy budgets (`solve_windows`, `window_balance`, `WindowBalance`) evaluated directly from integrated ODE state with zero sample-quadrature drift, separating `qc_w`, `object_residual_w`, `n_w`, `q2_w`, and `total_residual_w`. |
| `oed.py`, `_oed_thermal.py`, `_oed_stats.py`, `_oed_parity.py`, `run_oed1.py` | Optimal Experimental Design (OED-1) sensor-placement and excitation tradeoff studies, including 4-node thermal forward primitives reused by `sciml/`. |
| `cae.py` | Schema validation and parity adapter for 3D Ansys transient FEM fixture exports (`cae-export.schema.json`). |
| `ude.py`, `run_ude_study.py` | Separate UDE transient-discrepancy comparison study (kept decoupled from the primary C1 estimator). |
| `sciml/` & `bayes_v2.py` | Modular 4-node Bayesian SciML package ([`sciml/README.md`](sciml/README.md)); `bayes_v2.py` is preserved as a backwards-compatible re-export facade. |

## Pipeline Flow

```mermaid
flowchart LR
    RAW["CryoDAQ v1 CSV/SQLite\nor tabular export"] --> AD["_c1_cryodaq_v1.py /\n_c1_tabular.py"]
    AD --> J["journal v1"]
    J --> CON["contracts.py\nschema + anti-leakage\n+ SHA-256 receipt"]
    P["passport v1"] --> CON
    CFG["inference-config.yaml"] --> CON
    CON --> C1["c1.py + _c1_plateaus.py\n+ _c1_plots.py"]
    CON --> BAL["thermal.py + balance.py\n(<= 1 uW residual gate)"]
    CON --> SC["sciml/\n(4-node ODE + MAP/IS/NUTS)"]
    C1 <--> CF["tools/contact_flow\n(parity oracle)"]
```

## Contract Boundaries & Anti-Leakage Rules

- **Strict separation of inputs:** `journal v1` (immutable measurements), `passport v1` (physical inventory, boundary, `H(T)` models, known/unknown background), and `inference-config.yaml` (target quantity, model, noise hypothesis, windows, seed) are versioned independently and bound together per run by SHA-256 hashes in `receipt.json`.
- **Forbidden truth/holdout fields:** `contracts._check_json(..., public=True)` recursively rejects any key containing `truth`, `private`, `qc_true`, `contact_energy`, `holdout`, or `heldout` (outside the explicit `holdout_policy.exclude_holdout_sections` config block). Simulator ground truth is attached only by an external verifier after an estimate is frozen.
- **No silent `test_only` mixing:** `_validate_pair` rejects pairing a real-stand journal (`origin.kind != "test_only"`) with a `test_only` passport or `test_only` field correction, and enforces matching `assembly_id`.
- **Held-out sensor and C2 isolation:** `Tf_check` is never fed into `H_C1`, C1 window balances, or the SciML likelihood; it appears only in diagnostic asymmetry checks. Second-mass transfer data (C2) are excluded during development and model tuning — any post-unblinding retuning reclassifies a C2 record as development data ([`docs/bench/FIRST_CRYO_PASS.md`](../../../docs/bench/FIRST_CRYO_PASS.md), [`docs/bench/C1_OFFLINE_INPUTS.md`](../../../docs/bench/C1_OFFLINE_INPUTS.md)).

## Verification Commands

```sh
cd python
uv run --locked pytest -q
uv run --locked ruff check src tests
```

Scientific gates enforced by the test suite include enthalpy-balance residual `<= 1 uW` equivalent power on fixed numerical references, `contact_flow` parity on identical inputs/windows/units, and Simulation-Based Calibration (SBC) with fixed seeds and generative models.
