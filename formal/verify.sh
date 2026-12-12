#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/.."
cache="$PWD/.local/formal"
lean="${LEAN_BIN:-${MATHLIB_LEAN_BIN:-$cache/mathlib/lean/bin}/lean}"
suite=${1:-all}

case "$suite" in
    all|math|bench-a) ;;
    *) printf 'Usage: %s [all|math|bench-a]\n' "$0" >&2; exit 2 ;;
esac

if [[ "$suite" == all || "$suite" == math ]]; then
    (
        cd formal
        mkdir -p "$cache/runs"
        build=$(mktemp -d "$cache/runs/lean.XXXXXXXX")
        "$lean" -DwarningAsError=true -o "$build/WindowBalance.olean" WindowBalance.lean
        LEAN_PATH="$build" "$lean" -DwarningAsError=true Identifiability.lean
        LEAN_PATH="$build" "$lean" -DwarningAsError=true Residual.lean
        "$lean" -DwarningAsError=true InternalFlux.lean
        "$lean" -DwarningAsError=true -o "$build/MaterialEnthalpy.olean" MaterialEnthalpy.lean
        LEAN_PATH="$build" "$lean" -DwarningAsError=true MaterialTable.lean
        "$lean" -DwarningAsError=true CurrentPermit.lean
        "$lean" -DwarningAsError=true Generation.lean
        "$lean" -DwarningAsError=true bench_a/ExpEnclosure.lean
        "$lean" -DwarningAsError=true holdout/ChannelProjection.lean
        "$lean" -DwarningAsError=true identifiability/OffsetGauge.lean
    )
fi
if [[ "$suite" == all || "$suite" == bench-a ]]; then
    mkdir -p "$cache/runs"
    bench_run=$(mktemp -d "$cache/runs/bench-a.XXXXXXXX")
    "${PYTHON_BIN:-python3}" formal/bench_a/check.py formal/bench_a/window-inputs.json \
        "$bench_run/certificates.json"
    printf 'Bench A evidence directory: %s\n' "$bench_run"
fi
