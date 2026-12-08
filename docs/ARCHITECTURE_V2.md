# CVTL v2 Architecture

CVTL v2 separates live stand execution, immutable data contracts, deterministic enthalpy accounting, and probabilistic inference so hardware admissions, physical inventory revisions, and statistical model changes do not cross-contaminate. The full scientific roadmap is in [`ROADMAP_V2.md`](ROADMAP_V2.md).

## End-to-End Data Flow

```mermaid
flowchart LR
    subgraph Live["Live Stand (CryoDAQ2)"]
        HW["Keithley 2604B + LakeShore 218/336"]
        CORE["cryodaq-core"]
        PLG["cryodaq-cvtl-virtual-load (CVTL_1)"]
        UI["CvtlCockpitTile (/cvtl)"]
        HW --> CORE
        CORE <--> PLG
        UI <--> CORE
    end

    subgraph Contracts["Versioned Offline Contracts"]
        J["journal v1 (JSON)"]
        P["passport v1 (JSON)"]
        IC["inference-config.yaml"]
    end

    subgraph Offline["Offline Research Pipeline (Python v2)"]
        AD["Adapters (CryoDAQ v1 / tabular / journal)"]
        C1["C1 Plateaus & 3-Zone Balance"]
        CF["contact_flow Oracle"]
        SC["cvtl_v2.sciml (4-Node ODE + MAP / IS / NUTS)"]
        REP["receipt.json + sciml_report.json"]
    end

    CORE -->|"export / CSV / SQLite"| AD
    AD --> J
    J --> C1
    P --> C1
    J --> CF
    P --> CF
    C1 <-->|"parity check"| CF
    J --> SC
    P --> SC
    IC --> SC
    SC --> REP
```

## Four Architectural Boundaries

1. **Live stand plugin ([`integrations/cryodaq2-cvtl-plugin/ARCHITECTURE.md`](../integrations/cryodaq2-cvtl-plugin/ARCHITECTURE.md)):** `cryodaq-cvtl-virtual-load` runs alongside `cryodaq-core` via ingress and HTTP. It executes the Stage-2 non-stationary `VirtualBody` cooldown pass, computes a real-time 3-zone enthalpy balance for operator feedback, and dispatches grant-gated `SetSetpoint`/`Stop` commands to `keithley-1`. It never certifies physical OFF from telemetry — physical OFF verification belongs to the operator ([`OPERATOR_GUIDE_CVTL.md`](OPERATOR_GUIDE_CVTL.md)).
2. **Rust core & safety workspace ([`crates/README.md`](../crates/README.md)):** holds the Phase A simulator, wire/envelope CLI (`cvtl-cli`), material curves, and the five review-gated safety/control/storage/instrument crates. Hardware admission follows [`M9_PHASE_B.md`](M9_PHASE_B.md) and [`bench/PHASE_B_PB01_09.md`](bench/PHASE_B_PB01_09.md), completely decoupled from the Python research stack.
3. **Three versioned offline contracts ([`ADR 0011`](adr/0011-three-contracts-and-inference-config.md)):**
   - [`journal.schema.json`](../tools/contact_flow/journal.schema.json) (`journal v1`) — immutable measurement records, channel reconstruction rules (`previous` vs `linear`), aperture bounds, gaps, and quality flags.
   - [`passport.schema.json`](../tools/contact_flow/passport.schema.json) (`passport v1`) — physical boundary declaration, mass inventory by part, sensor placement, `H(T)` models, background model, and uncertainty parameters. Versioned independently from recordings so fixture revisions never rewrite raw journals.
   - [`inference-config.schema.json`](../python/schemas/inference-config.schema.json) (`inference-config.yaml`) — estimator target (`q_c`, `N`, or `Q_2`), model family, noise hypothesis, window grid, seed, and holdout exclusion policy. Bound to the journal and passport via SHA-256 in `receipt.json`.
4. **Offline Python v2 & SciML ([`python/src/cvtl_v2/README.md`](../python/src/cvtl_v2/README.md), [`sciml/README.md`](../python/src/cvtl_v2/sciml/README.md)):** validates contracts, rejects truth/private/holdout leakage, runs C1 plateau and balance diagnostics in parity with `tools/contact_flow/`, and estimates continuous `q_c(t)` and `q_c − B_obj` with a 4-node T-branch enthalpy ODE (`BayesV2Model`) plus MAP+Laplace, PSIS importance sampling, or preconditioned BlackJAX NUTS behind fail-closed suitability gates.

## Separation of Thermal Quantities

Every offline pipeline preserves the distinction among three watt-scale quantities ([`ROADMAP_V2.md`](ROADMAP_V2.md)):

- **`q_c`** — contact heat flow from the instrumented object into `stage2`. Over window length $L$, $\bar{q}_c = (E_h + E_{B,\text{obj}} - \Delta H_{\text{obj}}) / L$. When parasitic background $B_{\text{obj}}$ is unknown, only the measurable combination $\bar{q}_c - E_{B,\text{obj}}/L = (E_h - \Delta H_{\text{obj}})/L$ is identifiable.
- **`N`** — net heat removal of the combined object + `stage2` boundary, eliminating the internal contact flux.
- **`Q_2`** — Stage-2 cooling capacity at a declared reference background and Stage-1 thermal state.

The held-out symmetry sensor `Tf_check` is isolated across every layer: it feeds live asymmetry alarms in the plugin and post-hoc diagnostic plots in C1, and is excluded by contract from `H_C1`, `q_c`, and the SciML likelihood.

## Design Notes for Future Two-Stage (Stage-1 + Stage-2) Extension

Current live control and `BayesV2Model` operate on Stage-2 (`boundary_mode == "stage2_boundary"`), while Stage-1 temperature `T1` is recorded as a boundary/diagnostic variable. The architecture already has clean insertion points for two-stage load-map runs (`Q_1 > 0`, coupled `T_1`/`T_2` sweeps):

- **Contracts (`journal v1` & `passport v1`):** `journal v1` already carries arbitrary named temperature, voltage, and current channels with independent `reconstruction` and `max_gap_s`. Extending to two stages adds Stage-1 heater sense channels (`U_1`, `I_1`) and Stage-1 fixture parts in a new `passport v1` revision without breaking Stage-2 journals or schemas.
- **CryoDAQ2 plugin (`integrations/cryodaq2-cvtl-plugin/`):** `CvtlEngine` already tracks window-mean `T1` independently of the Stage-2 balance epoch (`t1_gap_epoch`) and exposes `cvtl_cal_t1_mismatch_k`. Adding Stage-1 load control means adding a second `VirtualBody` or constant/stepped `Q_1` setpoint driver targeting a separate CryoDAQ2 power-source target and grant (`stage1_target_source`, `stage1_grant_id`), keeping `physics.rs` (`VirtualBody::step_bounded`, NIST `effective_enthalpy_j`) unchanged and reusing the same per-target `StopDispatch` tracking.
- **Deterministic & SciML Python models:** `cvtl_v2/thermal.py` already defines `COUPLED_STAGE2` alongside `STAGE2_BOUNDARY`, and `balance.py` handles coupled window budgets (`delta_h2_j`, `n_w`, `q2_w`). In `cvtl_v2/sciml/`, `BayesV2Model` explicitly gates `target_quantity == "q_c"` and `boundary_mode == "stage2_boundary"` at the CLI boundary (`cli.py`) so a future two-stage model can register as a distinct `boundary_mode` and node topology without silently altering Stage-2 inference behavior or breaking existing Stage-2 receipts.
- **Stand hardware & safety:** two-stage heating introduces a second physical power path and requires its own Phase B admission sheet, envelope calculation (`cvtl-envelope`), and independent hardware cutoff before bench execution.

## Key ADRs

- [`ADR 0010`](adr/0010-v2-python-stack-and-enthalpy-core.md) — Python v2 stack (`jax`, `diffrax`, `equinox`) and enthalpy core
- [`ADR 0011`](adr/0011-three-contracts-and-inference-config.md) — three offline contracts and `inference-config.yaml`
- [`ADR 0017`](adr/0017-sciml-modular-architecture.md) — modular `cvtl_v2.sciml` DAG and fail-closed suitability gates
- [`ADR 0018`](adr/0018-cryodaq2-virtual-load-plugin.md) — self-contained CryoDAQ2 CVTL plugin package
- [`ADR 0019`](adr/0019-sciml-solver-convergence.md) — deterministic graded `StepTo` mesh, `kvaerno3`/`kvaerno5`, and MAP/AD convergence
