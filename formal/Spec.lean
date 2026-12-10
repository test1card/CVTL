module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def input (bits : BitVec 128) (mem : CallerMemory) : Query :=
  { args := [.scalar ⟨.i64, false, bits⟩], callerMem := mem }

def output (bits : BitVec 128) (mem : CallerMemory) : TerminalOut :=
  .returned ⟨.scalar ⟨.i64, true, bits⟩, mem⟩

/-- All 64-bit patterns return as the signed Parquet carrier with identical bits.
    Any valid caller memory is preserved. -/
noncomputable def preservesBits (program : Program) : Prop :=
  ∀ (bits : BitVec 128) (mem : CallerMemory),
    truncateBits .i64 bits = bits → validCallerMemory mem = true →
    let entry := entryProgForBody program 0
    let q := input bits mem
    let out := output bits mem
    WellFormedV2 entry q ∧ BehaviorV2 entry q out ∧
      ¬ DivergesV2 entry q ∧ SatisfiesPostV2 entry q (· = out)

noncomputable def specs : SpecsV2 := ⟨fun _ _ => True, preservesBits⟩
end Spec
