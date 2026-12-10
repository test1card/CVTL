#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/.."
root=$PWD
cache="$root/.local/formal"
mathlib="${MATHLIB_ROOT:-$cache/mathlib/mathlib4}"
lean_bin="${MATHLIB_LEAN_BIN:-$cache/mathlib/lean/bin}"
export PATH="$lean_bin:$PATH"

if [[ $(git -C "$mathlib" rev-parse HEAD) != 56a005855ea17e0b0958f73ec801ae140b0a1679 ]]; then
    printf 'Expected Mathlib v4.35.0 at %s\n' "$mathlib" >&2
    exit 2
fi

mkdir -p "$cache/runs"
build=$(mktemp -d "$cache/runs/mathlib.XXXXXXXX")
"$lean_bin/lean" -DwarningAsError=true -o "$build/MaterialEnthalpy.olean" formal/MaterialEnthalpy.lean
LEAN_PATH="$build" "$lean_bin/lean" -DwarningAsError=true -o "$build/MaterialTable.olean" formal/MaterialTable.lean
"$lean_bin/lean" -DwarningAsError=true -R formal/bench_a -o "$build/ExpEnclosure.olean" formal/bench_a/ExpEnclosure.lean

cd -- "$mathlib"
"$lean_bin/lake" env bash -e -c '
    build=$1
    formal=$2
    export LEAN_PATH="$build:${LEAN_PATH:-}"
    for module in MaterialTableReal MaterialInverseReal MaterialBisectionReal; do
        lean -DwarningAsError=true -R "$formal" -o "$build/$module.olean" "$formal/$module.lean"
    done
    for module in BenchAReal BenchAODE BenchAWindow; do
        lean -DwarningAsError=true -R "$formal/bench_a" -o "$build/$module.olean" "$formal/bench_a/$module.lean"
    done
    for module in RRRClip ColdSpline ColdPanels GlobalJacobian JacobianCells NoiseScale NoiseMoments; do
        lean -DwarningAsError=true -R "$formal/identifiability" -o "$build/$module.olean" "$formal/identifiability/$module.lean"
    done
' _ "$build" "$root/formal"
printf 'Lean Mathlib evidence directory: %s\n' "$build"
