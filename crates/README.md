# Rust Workspace Architecture (`crates/`)

The Cargo workspace in `crates/` contains 12 crates (Rust edition 2021, verified on `rustc 1.94.1`, target bench OS Ubuntu 22.04 LTS). It implements the standalone CVTL physics/wire/envelope tools, the Phase A simulator, verified archive recording/replay, and the five safety-critical hardware-boundary crates.

The CryoDAQ2 live plugin (`integrations/cryodaq2-cvtl-plugin/plugin/`) is intentionally **outside** this Cargo workspace because it depends on `cryodaq-contract` from the `cryodaq2` repository ([`ADR 0018`](../docs/adr/0018-cryodaq2-virtual-load-plugin.md)).

## Crate Map & Protection Boundaries

Crates marked **Protected** carry mandatory independent review and authorship gates defined in [`AGENTS.md`](../AGENTS.md).

| Crate | Protection | Role | Direct workspace dependencies |
|---|---|---|---|
| `cvtl-core` | Standard | Shared SI units (`Kelvin`, `Watts`, `Volts`, `Amperes`, `Ohms`, enthalpy/conductivity types), config parsing (`deny_unknown_fields`), and the Phase A startup gate (`hardware_enabled: false`, `run_permission: unapproved`). | — |
| `cvtl-materials` | Standard | Validated cryogenic `c_p(T)` and `k(T)` curves (NIST and LakeShore wire tables); specific enthalpy anchored at zero at lower bound. | `cvtl-core` |
| `cvtl-physics` | Standard | Hardware-independent enthalpy model, virtual body/bridge balances, scenario evaluation, and multi-segment wire heat-leak/Joule/radiation model ([`ADR 0006`](../docs/adr/0006-wire-and-envelope.md)). | `cvtl-core`, `cvtl-materials` |
| `cvtl-envelope` | **Protected** | Nominal continuous DC two-regime source envelope (`40 V / 1 A` and `6 V / 3 A` for Keithley 2604B) with `k_v`/`k_i` margins and heater candidate advisor. Estimates are never operating permissions. | `cvtl-core` |
| `cvtl-control` | **Protected** | Deterministic power controller (`controller`, `pi`, `allocation`), independent of instrument transport and wall-clock scheduling ([`ADR 0007`](../docs/adr/0007-power-control.md)). | `cvtl-core`, `cvtl-envelope` |
| `cvtl-safety` | **Protected** | Deterministic M5 protection logic (`machine`, `monitor`, `supervisor`). Returns commands/transitions; effects are applied by the caller. `Unknown` never permits heating ([`ADR 0008`](../docs/adr/0008-safety-supervisor.md)). | `cvtl-core`, `cvtl-control` |
| `cvtl-instruments` | **Protected** | Instrument protocol adapters (`keithley`, `lakeshore`, `maisheng`) and `MessageTransport`. Phase A ships loopback TCP only ([`ADR 0004`](../docs/adr/0004-keithley-transport.md)). | `cvtl-core` |
| `cvtl-store` | **Protected** | Phase A run journal recording, bounded ring writer (`rtrb` + `zstd` + SHA-256), session admission, and verified prefix recovery (`record`, `session`, `writer`, `recovery`). | `cvtl-safety` |
| `cvtl-analysis` | Standard | Offline Rust analysis: Stage-I historical transcription import (`stage_i`) and M8 cooling-power/slope/uncertainty estimation (`m8`). | `cvtl-core`, `cvtl-physics` |
| `cvtl-sim` | Standard | Local loopback instrument simulators (`keithley`, `lakeshore`, `maisheng`), deterministic plant, synthetic/historical cold head, A1 closed-loop scenario, and recording owner. | `cvtl-core`, `cvtl-materials`, `cvtl-physics`, `cvtl-envelope`, `cvtl-control`, `cvtl-safety`, `cvtl-instruments`, `cvtl-store` |
| `cvtl-cli` | Standard | Autonomous CLI: `wire`, `heater-advisor`, verified archive replay, M8 analysis, and CSV/Parquet/HTML export. | `cvtl-core`, `cvtl-materials`, `cvtl-physics`, `cvtl-envelope`, `cvtl-control`, `cvtl-safety`, `cvtl-store`, `cvtl-analysis`, `cvtl-sim` |
| `cvtl-daemon` | Standard | Config validation (`config/simulator.yaml`) and simulator-only local HTTP service for the prototype UI. | `cvtl-core`, `cvtl-materials`, `cvtl-physics`, `cvtl-envelope`, `cvtl-safety`, `cvtl-store`, `cvtl-sim`, `cvtl-cli` |

## Dependency Flow

```mermaid
flowchart TD
    CORE["cvtl-core"]
    MAT["cvtl-materials"]
    PHY["cvtl-physics"]
    ENV["cvtl-envelope (Protected)"]
    CTL["cvtl-control (Protected)"]
    SAF["cvtl-safety (Protected)"]
    INS["cvtl-instruments (Protected)"]
    STR["cvtl-store (Protected)"]
    ANA["cvtl-analysis"]
    SIM["cvtl-sim"]
    CLI["cvtl-cli"]
    DAE["cvtl-daemon"]

    CORE --> MAT --> PHY --> ANA
    CORE --> ENV --> CTL --> SAF --> STR
    CORE --> INS
    PHY --> SIM
    INS --> SIM
    STR --> SIM
    ANA --> CLI
    SIM --> CLI --> DAE
```

## Strict Rules for the Five Protected Crates

Per [`AGENTS.md`](../AGENTS.md), any change inside `cvtl-safety`, `cvtl-instruments`, `cvtl-envelope`, `cvtl-store`, or `cvtl-control` — or any change to their public boundaries — requires:

1. **Separate authorship and independent GPT-6 Astra review** of the exact staged diff or tree, with both overall `PASS` and `Simplicity: PASS` tied to the same bytes. Any subsequent edit invalidates the prior review.
2. **Offline-only execution in autonomous work:** zero access to physical VISA/GPIB/USB instruments (including probing or discovery). [`config/simulator.yaml`](../config/simulator.yaml) keeps `hardware_enabled: false`, `run_permission: unapproved`, and `null` for unspecified hardware limits; scenario numbers stay in `test_only`.
3. **Hardware admission is external to the workspace:** physical tract selection, single GPIB ownership, independent cutoff, and fresh A/B OFF criteria are approved by the bench lead under [`docs/M9_PHASE_B.md`](../docs/M9_PHASE_B.md). Transport success never means OFF, and `Unknown` never grants heating permission.

## Standard Workspace Verification

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```
