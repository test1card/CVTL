#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)

# Resolve shared repository root (supports both normal checkouts and git worktrees).
common_root="$repo_root"
if git_common=$(git -C "$repo_root" rev-parse --git-common-dir 2>/dev/null); then
    if [[ "$git_common" != /* ]]; then
        git_common="$repo_root/$git_common"
    fi
    if [[ -d "$git_common" ]]; then
        common_root=$(cd -- "$git_common/.." && pwd)
    fi
fi

default_mathlib="$repo_root/.local/formal/mathlib/mathlib4"
if [[ ! -d "$default_mathlib" && -d "$common_root/.local/formal/mathlib/mathlib4" ]]; then
    default_mathlib="$common_root/.local/formal/mathlib/mathlib4"
fi

default_lean_bin="$repo_root/.local/formal/mathlib/lean/bin"
if [[ ! -d "$default_lean_bin" && -d "$common_root/.local/formal/mathlib/lean/bin" ]]; then
    default_lean_bin="$common_root/.local/formal/mathlib/lean/bin"
fi

mathlib="${MATHLIB_ROOT:-$default_mathlib}"
lean_bin="${MATHLIB_LEAN_BIN:-$default_lean_bin}"

if [[ ! -d "$mathlib" ]]; then
    printf 'ERROR: MATHLIB_ROOT directory not found: %s\n' "$mathlib" >&2
    exit 2
fi
if [[ ! -x "$lean_bin/lake" || ! -x "$lean_bin/lean" ]]; then
    printf 'ERROR: Lean/Lake binaries not found in MATHLIB_LEAN_BIN: %s\n' "$lean_bin" >&2
    exit 2
fi

modules=(
    ThermalState
    ObservationLedger
    PosteriorUpdate
    PredictiveRisk
    WindowOptimality
    ControlPolicy
    OptimalStopping
    ClosedLoop
    FastClosedLoop
    RepeatPass
)

# 1. Verify all expected Lean files exist and contain zero forbidden tokens.
for mod in "${modules[@]}"; do
    f="$script_dir/$mod.lean"
    if [[ ! -f "$f" ]]; then
        printf 'ERROR: Missing Lean module: %s\n' "$f" >&2
        exit 1
    fi
done

if grep -En '\b(sorry|admit)\b|^[[:space:]]*axiom[[:space:]]' "$script_dir"/*.lean; then
    printf 'ERROR: Forbidden sorry/admit/axiom declaration detected!\n' >&2
    exit 1
fi

# 2. Compile all 10 modules in dependency order with -DwarningAsError=true
#    and verify via Lean.collectAxioms that ZERO declarations depend on sorryAx,
#    Lean.ofReduceBool, Lean.trustCompiler (native_decide), or custom axioms.
build=$(mktemp -d "${TMPDIR:-/tmp}/cvtl-oed2-lean.XXXXXXXX")
trap 'rm -rf "$build"' EXIT

cd -- "$mathlib"
"$lean_bin/lake" env bash -e -c '
    build=$1
    src=$2
    shift 2
    export LEAN_PATH="$build:${LEAN_PATH:-}"
    for mod in "$@"; do
        printf "[VERIFY] Compiling %s.lean (-DwarningAsError=true)...\n" "$mod"
        lean -DwarningAsError=true -R "$src" -o "$build/$mod.olean" "$src/$mod.lean"
    done

    printf "[VERIFY] Checking kernel axioms via Lean.collectAxioms across all %d modules...\n" "$#"
    axiom_file="$build/_VerifyAxioms.lean"
    : > "$axiom_file"
    mod_list=""
    for mod in "$@"; do
        printf "import %s\n" "$mod" >> "$axiom_file"
        if [[ -n "$mod_list" ]]; then
            mod_list="$mod_list, \`$mod"
        else
            mod_list="\`$mod"
        fi
    done
    cat >> "$axiom_file" <<EOF
import Lean
open Lean Elab Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let targetMods : List Name := [$mod_list]
  let mut targetIdxs : Std.HashSet Nat := {}
  for m in targetMods do
    match env.getModuleIdx? m with
    | some idx => targetIdxs := targetIdxs.insert idx.toNat
    | none => throwError "verify_lean.sh: target module not loaded: {m}"
  let allowed : Std.HashSet Name := ({} : Std.HashSet Name)
    |>.insert \`propext
    |>.insert \`Classical.choice
    |>.insert \`Quot.sound
  let forbidden : Std.HashSet Name := ({} : Std.HashSet Name)
    |>.insert \`sorryAx
    |>.insert \`Lean.ofReduceBool
    |>.insert \`Lean.trustCompiler
  let mut checkedThms : Nat := 0
  let mut checkedDefs : Nat := 0
  let mut usedAxioms : Std.HashSet Name := {}
  let mut badEntries : Array String := #[]
  for (n, info) in env.constants.map₁.toList do
    match env.getModuleIdxFor? n with
    | some midx =>
      if targetIdxs.contains midx.toNat then
        match info with
        | .thmInfo _ | .defnInfo _ | .opaqueInfo _ =>
          if info.isTheorem then
            checkedThms := checkedThms + 1
          else
            checkedDefs := checkedDefs + 1
          let axs ← Lean.collectAxioms n
          for a in axs do
            usedAxioms := usedAxioms.insert a
            if forbidden.contains a || !allowed.contains a then
              badEntries := badEntries.push s!"{n} uses forbidden/extra axiom {a}"
        | .axiomInfo _ =>
          badEntries := badEntries.push s!"{n} is a custom axiom declaration"
        | _ => pure ()
    | none => pure ()
  if checkedThms == 0 then
    throwError "verify_lean.sh: zero theorems found across target modules!"
  if !badEntries.isEmpty then
    let preview := String.intercalate "\n  " (badEntries.toList.take 20)
    throwError "verify_lean.sh: forbidden/extra axioms detected ({badEntries.size}):\n  {preview}"
  IO.println s!"[AXIOMS] Checked {checkedThms} theorems + {checkedDefs} defs across {targetMods.length} modules; unique axioms = {usedAxioms.toList}"
EOF
    lean -DwarningAsError=true "$axiom_file"
' _ "$build" "$script_dir" "${modules[@]}"

# 3. Print clean verification receipt.
lean_ver=$("$lean_bin/lean" --version | head -n 1)
mathlib_sha=$(git -C "$mathlib" rev-parse --short HEAD 2>/dev/null || echo "unknown")
wt_sha=$(git -C "$repo_root" rev-parse --short HEAD 2>/dev/null || echo "unknown")

printf '\n============================================================\n'
printf 'OED2 M5 Formal Lean Verification Receipt: PASS\n'
printf '============================================================\n'
printf 'Toolchain  : %s\n' "$lean_ver"
printf 'Mathlib SHA: %s (%s)\n' "$mathlib_sha" "$mathlib"
printf 'Worktree   : %s (HEAD %s)\n' "$repo_root" "$wt_sha"
printf 'Flags      : -DwarningAsError=true\n'
printf 'Forbidden  : 0 sorry, 0 admit, 0 custom axioms (Lean.collectAxioms: 0 sorryAx/ofReduceBool/trustCompiler)\n'
printf 'Modules (%d):\n' "${#modules[@]}"
for mod in "${modules[@]}"; do
    printf '  [PASS] %s.lean\n' "$mod"
done
printf '============================================================\n'
