module
prelude
public import Expected
import Anneal.MirWp.Reflection
import Init.Data.UInt.Lemmas
import Init.Omega

public section

namespace Proof
open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp

private abbrev branchTy : EnumTy := by
  let captured : { e : EnumTy // Captured.ty_0 = .enum e } := ⟨_, rfl⟩
  exact captured.val

private theorem returns (idx : Nat) (branch : idx = 0 ∨ idx = 1) :
    Spec.returnsIndex Captured.program branchTy idx := by
  have ran : execProg (entryProgForBody Captured.program 0) 6
      (Spec.input branchTy idx) (· = Spec.result idx) := by
    cases branch with
    | inl h => subst idx; exact rfl
    | inr h => subst idx; exact rfl
  obtain ⟨wf, behavior, terminates, post⟩ := spec_and_behavior_of_wp_eq (wpProg_of_execProg ran)
  exact ⟨wf, behavior, terminates, post _ rfl⟩

theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, by decide, ?_, branchTy, Captured.body_0,
    rfl, rfl, rfl, returns 0 (.inl rfl), returns 1 (.inr rfl)⟩
  intro id body found
  cases id with
  | succ _ => cases found
  | zero =>
    change some Captured.body_0 = some body at found
    cases found
    refine ⟨rfl, by decide, ?_⟩
    intro args valid _
    change checkArgsMatch args [.enum branchTy] = true at valid
    obtain ⟨v, rest, argsEq, typed, tail⟩ := checkArgsMatch_cons_iff.mp valid
    obtain ⟨_, idx, hv⟩ := checkVal_enum_iff.mp typed
    have empty := checkArgsMatch_nil_iff.mp tail
    subst args; subst v; subst rest
    have bound : idx.val < 2 := idx.isLt
    have branch : idx.val = 0 ∨ idx.val = 1 := by omega
    exact (returns idx.val branch).1

end Proof
