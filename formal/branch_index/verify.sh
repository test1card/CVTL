#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/../.."
cache="$PWD/.local/formal"
export XDG_CACHE_HOME="$cache/cache"
anneal="${ANNEAL_BIN:-$cache/cli/bin/cargo-anneal}"
if [[ $("$anneal" anneal --version) != 'cargo-anneal 0.2.0-alpha.17' ]]; then
    printf 'Expected cargo-anneal 0.2.0-alpha.17\n' >&2
    exit 2
fi

source=crates/cvtl-safety/src/lib.rs
mkdir -p "$cache/runs"
run=$(mktemp -d "$cache/runs/branch-index.XXXXXXXX")
printf 'Evidence directory: %s\n' "$run"
# Keep the original item bytes. The fieldless-enum model identifies variants by
# ordinal, so validate the source names and declaration order before capture.
"${PYTHON_BIN:-python3}" - "$source" "$run/lib.rs" <<'PY'
import re
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_bytes()
items = re.findall(
    rb"^#\[derive\(Clone, Copy, Debug, PartialEq, Eq\)\]\n"
    rb"pub enum Branch \{\n    A,\n    B,\n\}\n\n"
    rb"impl Branch \{\n.*?^\}\n",
    source, re.MULTILINE | re.DOTALL,
)
if len(items) != 1:
    raise SystemExit("Expected one Branch declaration with A, B and one adjacent impl")
Path(sys.argv[2]).write_bytes(items[0])
PY
sha256sum "$source" "$run/lib.rs" > "$run/inputs.sha256"

"$anneal" anneal verify rustc "$run/lib.rs" \
    --crate-name cvtl_safety --edition 2021 --select 'Branch::index' \
    --spec-file Spec=formal/branch_index/Spec.lean --proof-file Proof=formal/branch_index/Proof.lean \
    --artifacts "$run/artifacts" --receipt-out "$run/receipt.json"
"$anneal" anneal inspect "$run/receipt.json" --require-untainted --require-containment \
    --require-kernel-replay 1 --allowed-axioms=Quot.sound,propext \
    --allow-anneal-unstable=capture_alpha,mir_ast,mir_semantics \
    --verify-artifacts "$run/artifacts" --require-exact-artifacts
