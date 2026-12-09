English | [Русский](README.ru.md)

# CVTL (Cryogenic Virtual Thermal Load)

CVTL models the heat flow from a cooling thermal mass and reproduces it with a resistive heater mounted on `stage2` (cold stage) of a cryocooler. The repository supports fast automated Stage-2 load-map characterization during a single cooldown — replacing multi-hour stationary plateaus with a non-stationary pass — and offline Bayesian/enthalpy estimation with explicit uncertainty and suitability gates. `stage1` denotes the warm stage and `stage2` denotes the cold stage.

The current implementation targets Stage-2 characterization (`Q_1 = 0` or tracked `T_1`) and is structured so Stage-1 coupling and two-stage load-map sweeps can plug into the same contracts and plugin architecture later without rewriting the data boundary.

## Three Layers

| Layer | Location | Responsibility | Hardware control? |
|---|---|---|---|
| 1. Rust core & safety workspace | [`crates/`](crates/README.md) | Deterministic units, NIST/LakeShore curves, wire/envelope calculations (`cvtl-cli`), Phase A safety/control/storage/sim crates, simulator daemon (`cvtl-daemon`). Target bench OS: Ubuntu 22.04 LTS. | Simulator-only (`hardware_enabled: false` in `config/simulator.yaml`). Bench admission is separate ([`docs/M9_PHASE_B.md`](docs/M9_PHASE_B.md)). |
| 2. CryoDAQ2 live plugin | [`integrations/cryodaq2-cvtl-plugin/`](integrations/cryodaq2-cvtl-plugin/ARCHITECTURE.md) | Self-contained `cryodaq-cvtl-virtual-load` binary and SolidJS `/cvtl` cockpit tile for live non-stationary `VirtualBody` cooldown runs on Keithley 2604B (`smua` + `smub`, 4-wire remote sense) and LakeShore 218/336. | Dispatches grant-gated `SetSetpoint`/`Stop` RPCs through `cryodaq-core`. Physical Keithley OFF verification stays the operator's responsibility. |
| 3. Python v2 & SciML offline pipeline | [`python/src/cvtl_v2/`](python/src/cvtl_v2/README.md) & [`sciml/`](python/src/cvtl_v2/sciml/README.md) | Contract validation (`journal v1`, `passport v1`, `inference-config.yaml`), C1 plateau/balance pipeline, `contact_flow` parity, 4-node T-branch ODE with MAP+Laplace / PSIS-IS / BlackJAX NUTS, and fail-closed suitability gates. | Strictly offline on saved journals and emulators; never drives instruments or issues bench permissions. |

## Honest Scope & Boundaries

- **Stage-2 only today:** active control (`VirtualBody`), the 3-zone C1 fixture balance, and `BayesV2Model` (`boundary_mode == "stage2_boundary"`) operate on Stage-2 (`T2`, `q_c`, `q_c − B_obj`). Stage-1 temperature `T1` is tracked for calibration-mismatch diagnostics (`|ΔT1| > 2 K`), not actively heated yet.
- **Physical OFF stays with the operator:** clicking `Stop` in the CryoDAQ2 `/cvtl` tile revokes the agent grant, sends a direct `Stop` command to `keithley-1`, and records `command: "stop"` in config. The plugin does not try to certify physical Keithley OFF from telemetry; verifying physical OFF on the instrument front panel, Keithley tile, or hardware cutoff is always the operator's job.
- **Bench admission is separate from code:** passing Rust, UI, or Python tests does not authorize physical heating on the stand. Physical wiring, single GPIB ownership, independent cutoff, and Phase B checks (`PB-01…09`) are signed off separately by the bench lead ([`docs/bench/PB01_ADMISSION.md`](docs/bench/PB01_ADMISSION.md), [`docs/bench/PHASE_B_PB01_09.md`](docs/bench/PHASE_B_PB01_09.md)).
- **Hardened Dec 2026 physical-stand rules:** before live `KDE420SA` runs, follow the verified assembly and protocol requirements in [`docs/OPERATOR_GUIDE_CVTL.md`](docs/OPERATOR_GUIDE_CVTL.md) and [`docs/bench/KDE420SA_Q1_ZERO_PROTOCOL.md`](docs/bench/KDE420SA_Q1_ZERO_PROTOCOL.md) — strictly vertical mounting, dry `30–35`-layer `EBK-2M` MLI with zero `300 K` line-of-sight gaps (no `Apiezon-N` on M3 screws/`DT-670`, nuts + Belleville washers on all 6 bolts, exact weighed fixture masses in `passport v1` and `C1FixtureMasses`), mandatory `>= +4 K` Bonney conditioning before the `0 W` baseline, non-harmonic polling (`230 ms`, never `500 ms` Nyquist) against the `1.0 Hz` GM cycle, and `30–60 min` `T1` stabilization (`|dT1/dt| <= 0.02 K/min`) on steady shelves (`>= 600–900 s`).
- **Three distinct watt quantities:** `q_c` (contact heat flow from object into Stage-2), `N` (net cooling power of the combined object + Stage-2 boundary), and `Q_2` (Stage-2 cooling capacity at a declared reference background) are never conflated. Unknown physical inputs remain unknown in contracts and reports ([`docs/ROADMAP_V2.md`](docs/ROADMAP_V2.md)).

## Quick Start & Verification

### Rust workspace (verified on Rust 1.94.1)

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo run --locked -p cvtl-daemon -- config/simulator.yaml
```

Autonomous M2 wire and heater-envelope calculations:

```sh
cargo run --locked -p cvtl-cli -- wire data/scenarios/m2-wire-copper.yaml
cargo run --locked -p cvtl-cli -- heater-advisor data/scenarios/m2-heater-candidates.yaml
```

### Python v2 & SciML pipeline (Python 3.12, `uv`)

```sh
cd python
uv run --locked pytest -q
uv run --locked ruff check src tests
```

Run the offline C1 diagnostic pipeline or validated SciML inference against a canonical `journal v1` and `passport v1`:

```sh
# Reference windowed contact-flow oracle
python3 -B -m tools.contact_flow.analyze JOURNAL.json PASSPORT.json --output OUT_DIR

# Offline SciML estimator (writes receipt.json + sciml_report.json)
cd python
uv run --locked python -m cvtl_v2.sciml JOURNAL.json PASSPORT.json \
  --config inference-config.yaml --output OUT_DIR --solver kvaerno3 --step-mode fixed
```

### Prototype GUI comparison (`ui/`, Node.js 22)

```sh
(cd ui && npm ci && npm run build)
python3 -m http.server 8000 --bind 127.0.0.1 --directory ui/dist/svelte-uplot
```

## Documentation & Repository Map

- **Operator handbook (Russian):** [`docs/OPERATOR_GUIDE_CVTL.md`](docs/OPERATOR_GUIDE_CVTL.md) — pre-flight checklist, parameter guide, `Idle → Armed → Running → ColdConfirm → Done / Fault` state machine, all 14 `CVTL_1/*` live channels, warning badges, stop rules, and troubleshooting.
- **System architecture (v2):** [`docs/ARCHITECTURE_V2.md`](docs/ARCHITECTURE_V2.md) — end-to-end data flow across live CryoDAQ2 capture, `journal v1`/`passport v1`, C1 balance, and SciML inference, plus planned 2-stage extension points.
- **Rust workspace guide:** [`crates/README.md`](crates/README.md) — crate map, dependency graph, and strict review/protection gates for `cvtl-safety`, `cvtl-instruments`, `cvtl-envelope`, `cvtl-store`, and `cvtl-control`.
- **CryoDAQ2 plugin architecture:** [`integrations/cryodaq2-cvtl-plugin/ARCHITECTURE.md`](integrations/cryodaq2-cvtl-plugin/ARCHITECTURE.md) — internal structure of `physics.rs`, `engine.rs`, `main.rs`, and `ui/cvtl/`.
- **Python v2 pipeline guide:** [`python/src/cvtl_v2/README.md`](python/src/cvtl_v2/README.md) — contracts, CryoDAQ v1/tabular adapters, C1 plateau detection, enthalpy balance, anti-leakage rules, and C2 holdout isolation.
- **SciML package guide:** [`python/src/cvtl_v2/sciml/README.md`](python/src/cvtl_v2/sciml/README.md) — $C^1$ NIST thermodynamics, 4-node T-branch ODE, graded `StepTo` mesh (`kvaerno3`/`kvaerno5`), MAP+Laplace / PSIS-IS / NUTS, and fail-closed suitability gates.
- **Roadmap & bench records:** [`docs/ROADMAP_V2.md`](docs/ROADMAP_V2.md), [`docs/bench/FIRST_CRYO_PASS.md`](docs/bench/FIRST_CRYO_PASS.md), [`docs/bench/PB01_ADMISSION.md`](docs/bench/PB01_ADMISSION.md), [`docs/bench/PHASE_B_PB01_09.md`](docs/bench/PHASE_B_PB01_09.md), [`docs/bench/CAE_FIXTURE_SPEC.md`](docs/bench/CAE_FIXTURE_SPEC.md), [`data/materials/README.md`](data/materials/README.md), [`literature/README.md`](literature/README.md).
- **Historical & governance records:** [`TZ.md`](TZ.md), [`AGENTS.md`](AGENTS.md), [`docs/PLAN.md`](docs/PLAN.md), [`docs/STATUS.md`](docs/STATUS.md), [`docs/OPEN_QUESTIONS.md`](docs/OPEN_QUESTIONS.md), [`docs/adr/`](docs/adr/0017-sciml-modular-architecture.md).

`legacy-v1` preserves M6–M9 history and GRACE records; `config/` holds tracked deployment templates while local configs and run outputs stay in `.local/` and `runs/`.
