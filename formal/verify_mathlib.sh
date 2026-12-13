#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/.."
root=$PWD
cache="$root/.local/formal"
mathlib="${MATHLIB_ROOT:-$cache/mathlib/mathlib4}"
lean_bin="${MATHLIB_LEAN_BIN:-$cache/mathlib/lean/bin}"
export PATH="$lean_bin:$PATH"
leancert="${LEANCERT_ROOT:-}"
if [[ -n "$leancert" ]]; then
    leancert=$(realpath -- "$leancert")
    if [[ $(git -C "$leancert" rev-parse HEAD) != 44b323a0d6af00211d5013f6e021432db032087c ]]; then
        printf 'Expected LeanCert 44b323a at %s\n' "$leancert" >&2
        exit 2
    fi
fi

if [[ $(git -C "$mathlib" rev-parse HEAD) != 56a005855ea17e0b0958f73ec801ae140b0a1679 ]]; then
    printf 'Expected Mathlib v4.35.0 at %s\n' "$mathlib" >&2
    exit 2
fi

mkdir -p "$cache/runs"
build=$(mktemp -d "$cache/runs/mathlib.XXXXXXXX")
"$lean_bin/lean" -DwarningAsError=true formal/adaptive_oed/AdaptiveGauge.lean
"$lean_bin/lean" -DwarningAsError=true -R formal/adaptive_oed -o "$build/DecisionCheck.olean" formal/adaptive_oed/DecisionCheck.lean
"${PYTHON_BIN:-python3}" -B -m formal.adaptive_oed.local_reference --lean "$build/LocalEvidence.lean" --report "$build/local.json"
LEAN_PATH="$build" "$lean_bin/lean" -DwarningAsError=true "$build/LocalEvidence.lean"
"$lean_bin/lean" -DwarningAsError=true -o "$build/MaterialEnthalpy.olean" formal/MaterialEnthalpy.lean
"$lean_bin/lean" -DwarningAsError=true -o "$build/WindowBalance.olean" formal/WindowBalance.lean
LEAN_PATH="$build" "$lean_bin/lean" -DwarningAsError=true -o "$build/MaterialTable.olean" formal/MaterialTable.lean
"$lean_bin/lean" -DwarningAsError=true -R formal/bench_a -o "$build/ExpEnclosure.olean" formal/bench_a/ExpEnclosure.lean
"${PYTHON_BIN:-python3}" -B -m formal.bench_a.check_mesh

cd -- "$mathlib"
"$lean_bin/lake" env bash -e -c '
    build=$1
    formal=$2
    export LEAN_PATH="$build:${LEAN_PATH:-}"
    for module in MaterialTableReal MaterialInverseReal MaterialBisectionReal; do
        lean -DwarningAsError=true -R "$formal" -o "$build/$module.olean" "$formal/$module.lean"
    done
    for module in BenchAReal BenchAODE BenchAWindow BenchAMeshBoundary BenchABinary64 BenchAResidual; do
        lean -DwarningAsError=true -R "$formal/bench_a" -o "$build/$module.olean" "$formal/bench_a/$module.lean"
    done
    "${PYTHON_BIN:-python3}" -B "$formal/bench_a/check_rounding.py" \
        "$build/bench-a-rounding.json" --lean "$build/BenchARoundingEvidence.lean"
    lean -DwarningAsError=true -R "$build" -o "$build/BenchARoundingEvidence.olean" "$build/BenchARoundingEvidence.lean"
    lean -DwarningAsError=true -R "$formal/bench_b" -o "$build/BenchBResidual.olean" "$formal/bench_b/BenchBResidual.lean"
    "${PYTHON_BIN:-python3}" -B "$formal/bench_b/audit_readout.py" \
        "$build/bench-b-rounding.json" --lean "$build/BenchBRoundingEvidence.lean"
    lean -DwarningAsError=true -R "$build" -o "$build/BenchBRoundingEvidence.olean" "$build/BenchBRoundingEvidence.lean"
    lean -DwarningAsError=true -R "$formal/bench_c" -o "$build/BenchCCoupled.olean" "$formal/bench_c/BenchCCoupled.lean"
    "${PYTHON_BIN:-python3}" -B "$formal/bench_c/audit_coupled_readout.py" \
        "$build/bench-c-rounding.json" --lean "$build/BenchCRoundingEvidence.lean"
    lean -DwarningAsError=true -R "$build" -o "$build/BenchCRoundingEvidence.olean" "$build/BenchCRoundingEvidence.lean"
    for module in RRRClip ColdSpline ColdPanels GlobalJacobian JacobianCells NoiseScale NoiseMoments \
        TargetGauges TargetBudget RadiativeBudget TargetDesign CoupledTargets NetRemovalMass NetRemovalNonlinear \
        CoupledContactGauge CoupledContactContrast ContactDuration ContactCalibration ContactTube \
        ContactSlope ContactSource ContactFieldIVP ContactPhysicalIVP ContactUnique ContactCPU \
        ContactMeanDiameter ContactFixtureLaws ContactFinite ThermalWindow EndpointEnthalpy CommonOffsetEnthalpy SignedStorage CapacityEnvelope PartialLedger RepairBudget ContactWidth IntervalEuler \
        NetRemovalFeatures NetRemovalDesign ReferenceAnchors ReferenceWindow IntervalPower \
        ContactAperture ContactFiniteAperture WindowTiming WindowTimingSharp WindowTimingReference ReferencePrior StationaryRepeat StationaryWindowMean \
        ContactRepeats SimultaneousTargets MenuDuration PartialMenuDuration OEDTargetSensitivity OEDSpectrum; do
        lean -DwarningAsError=true -R "$formal/identifiability" -o "$build/$module.olean" "$formal/identifiability/$module.lean"
    done
    lean -DwarningAsError=true -R "$formal/virtual_body" -o "$build/VirtualBodyStep.olean" "$formal/virtual_body/Step.lean"
    for module in ThermalStability WeightedStability ComponentStability StageExistence; do
        lean -DwarningAsError=true -R "$formal/numerics" -o "$build/$module.olean" "$formal/numerics/$module.lean"
    done
    lean -DwarningAsError=true -R "$formal/bench_b" -o "$build/PrimitiveCorrection.olean" "$formal/bench_b/PrimitiveCorrection.lean"
    lean -DwarningAsError=true -R "$formal/rust" -o "$build/CommandReal.olean" "$formal/rust/CommandReal.lean"
    for module in ValidationBounds CycleCoverage ReleasedReferenceRisk ConditionalCoverage MarginalCoverage PlannedFamily PlannedAccuracy PairedReference PassportScope ThermometerSupport ThermometerSegments ThermometerDifference OffsetCompatibility OffsetCellExtrema JointOffsetStorage VisitedTemperature PathFeasible WindowCorridor TemperatureUnion CooldownMinimum ReferenceReadiness ProgrammeComparison TransferFamily ReferenceCells StationaryPlotBands ReferenceMidpoint HeaterEnergy PeriodicHeater QuadraticCell DyadicCell; do
        lean -DwarningAsError=true -R "$formal/holdout" -o "$build/$module.olean" "$formal/holdout/$module.lean"
    done
    lean -DwarningAsError=true -R "$formal/identifiability" -o "$build/ContactMemory.olean" "$formal/identifiability/ContactMemory.lean"
    for module in OUOrder OUEquivalence OUEvent OUBlock OUFinite OUStationary OUStream OUSchedule ContactContrastVariance PosteriorOdds PosteriorTargets OUPrecision OUContinuousBounds \
        OUPrecisionGeometry OUMidpoint OUQuantileTransport OUReadoutTransport OUAugmentedStability OUTemperatureBudget OUChebyshev \
        OUClippedNewton OUPrefix QuadratureMoments TableauDifference OURKEnclosure OURKTransport OUFirstExit \
        OUSharpSeed OUAcceptedDefects OUFloatingKernels OUReadoutArithmetic OURoundedDecoder \
        OUNewtonStep OUThermalTail OUThermalWindow OUThermalBarrier; do
        lean -DwarningAsError=true -R "$formal/inference" -o "$build/$module.olean" "$formal/inference/$module.lean"
    done
' _ "$build" "$root/formal"
if [[ -n "$leancert" ]]; then
    "${PYTHON_BIN:-python3}" -B "$root/formal/bench_a/generate_archive_proof.py" \
        "$root/formal/bench_a/window-inputs.json" "$build/BenchAFrozenArchive.lean"
    "${PYTHON_BIN:-python3}" -B "$root/formal/bench_a/generate_grid.py" \
        "$root/formal/bench_a/window-inputs.json" "$root/formal/bench_a/grid.json" "$build/BenchAGrid.lean"
    cd -- "$leancert"
    "$lean_bin/lake" env bash -e -c '
        build=$1
        bench=$2
        export LEAN_PATH="$build:${LEAN_PATH:-}"
        for module in BenchAEndpoint BenchAArchive; do
            lean -DwarningAsError=true -R "$bench" -o "$build/$module.olean" "$bench/$module.lean"
        done
        lean -DwarningAsError=true -R "$build" -o "$build/BenchAFrozenArchive.olean" "$build/BenchAFrozenArchive.lean"
        if ! lean -DwarningAsError=true -R "$build" -o "$build/BenchAGrid.olean" "$build/BenchAGrid.lean" > "$build/BenchAGrid.log"; then
            cat "$build/BenchAGrid.log" >&2
            exit 1
        fi
    ' _ "$build" "$root/formal/bench_a"
fi
printf 'Lean Mathlib evidence directory: %s\n' "$build"
