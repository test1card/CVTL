#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/.."
cache="$PWD/.local/formal"
export XDG_CACHE_HOME="$cache/cache"
lean="${LEAN_BIN:-$cache/toolchain/lean/bin/lean}"
anneal="${ANNEAL_BIN:-$cache/cli/bin/cargo-anneal}"

case "${1:-all}" in
    all|math|parquet) ;;
    *) printf 'Usage: %s [all|math|parquet]\n' "$0" >&2; exit 2 ;;
esac

if [[ "${1:-all}" != parquet ]]; then
    (
        cd formal
        mkdir -p "$cache/runs"
        build=$(mktemp -d "$cache/runs/lean.XXXXXXXX")
        "$lean" -DwarningAsError=true -o "$build/WindowBalance.olean" WindowBalance.lean
        LEAN_PATH="$build" "$lean" -DwarningAsError=true Identifiability.lean
        "$lean" -DwarningAsError=true InternalFlux.lean
        "$lean" -DwarningAsError=true OffEvidence.lean
    )
fi
if [[ "${1:-all}" == math ]]; then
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
