module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def input (ety : EnumTy) (idx : Nat) : Query := { args := [.enumVal ety idx] }

def result (idx : Nat) : TerminalOut :=
  .returned ⟨.scalar ⟨.isize, false, BitVec.ofNat 128 idx⟩, ⟨[]⟩⟩

noncomputable def returnsIndex (p : Program) (ety : EnumTy) (idx : Nat) : Prop :=
  let entry := entryProgForBody p 0
  let q := input ety idx
  WellFormed entry q ∧ Behavior entry q (result idx) ∧ ¬ Diverges entry q ∧
    SatisfiesPost entry q (· = result idx)

/-- The captured enum declares A first and B second. Both return their own slot. -/
noncomputable def property (p : Program) : Prop :=
  ∃ (ety : EnumTy) (body : Body), Trusted.MirSemantics.getElem? p.bodies 0 = some body ∧
    Trusted.MirSemantics.getElem? body.locals 1 = some (.enum ety) ∧
    ety.discriminants = [0, 1] ∧ returnsIndex p ety 0 ∧ returnsIndex p ety 1

noncomputable def specs : Specs := ⟨fun _ _ => True, property⟩

end Spec
