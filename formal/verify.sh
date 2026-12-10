#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/.."
cache="$PWD/.local/formal"
export XDG_CACHE_HOME="$cache/cache"
lean="${LEAN_BIN:-$cache/toolchain/lean/bin/lean}"
anneal="${ANNEAL_BIN:-$cache/cli/bin/cargo-anneal}"
suite=${1:-all}

case "$suite" in
    all|math|bench-a|branch-index|parquet) ;;
    *) printf 'Usage: %s [all|math|bench-a|branch-index|parquet]\n' "$0" >&2; exit 2 ;;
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
if [[ "$suite" == all || "$suite" == branch-index ]]; then
    bash formal/branch_index/verify.sh
fi
if [[ "$suite" != all && "$suite" != parquet ]]; then
    exit 0
fi

if [[ $("$anneal" anneal --version) != 'cargo-anneal 0.2.0-alpha.17' ]]; then
    printf 'Expected cargo-anneal 0.2.0-alpha.17\n' >&2
    exit 2
fi

source=crates/cvtl-cli/src/export/table.rs
mkdir -p "$cache/runs"
run=$(mktemp -d "$cache/runs/parquet.XXXXXXXX")
# Keep the original text of this top-level function. The closing brace is at column one.
awk '
    /^fn parquet_unsigned\(/ { count++; copying = 1 }
    copying { print }
    copying && /^}$/ { copying = 0 }
    END { if (count != 1 || copying) exit 1 }
' "$source" > "$run/lib.rs"
sha256sum "$source" "$run/lib.rs" > "$run/inputs.sha256"
printf 'Evidence directory: %s\n' "$run"

"$anneal" anneal verify rustc "$run/lib.rs" \
    --crate-name cvtl_parquet --edition 2021 --select parquet_unsigned \
    --spec-file Spec=formal/Spec.lean --proof-file Proof=formal/Proof.lean \
    --artifacts "$run/artifacts" --receipt-out "$run/receipt.json"
"$anneal" anneal inspect "$run/receipt.json" --require-untainted --require-containment \
    --require-kernel-replay 1 --allowed-axioms=propext \
    --allow-anneal-unstable=capture_alpha,mir_ast,mir_semantics \
    --verify-artifacts "$run/artifacts" --require-exact-artifacts
