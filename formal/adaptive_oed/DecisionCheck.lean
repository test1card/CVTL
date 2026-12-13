import Std

namespace AdaptiveOED

structure Candidate where
  id : Nat
  risk : Rat
deriving DecidableEq

/-- All risks are nonnegative, IDs are unique, and the chosen ID attains
the minimum. The witness of attainment also guarantees a nonempty menu. -/
def ValidDecision (menu : List Candidate) (chosen : Nat) : Prop :=
  (∀ a ∈ menu, 0 ≤ a.risk) ∧ (menu.map Candidate.id).Nodup ∧
  ∃ a ∈ menu, a.id = chosen ∧ ∀ b ∈ menu, a.risk ≤ b.risk

instance (menu : List Candidate) (chosen : Nat) :
    Decidable (ValidDecision menu chosen) := by
  unfold ValidDecision
  infer_instance

def checkDecision (menu : List Candidate) (chosen : Nat) : Bool :=
  decide (ValidDecision menu chosen)

theorem checkDecision_sound {menu : List Candidate} {chosen : Nat}
    (h : checkDecision menu chosen = true) : ValidDecision menu chosen :=
  of_decide_eq_true h

example : checkDecision [⟨0, 1 / 3⟩, ⟨1, 2 / 3⟩] 0 = true := by decide +kernel
example : checkDecision [⟨0, 1 / 3⟩, ⟨1, 2 / 6⟩] 1 = true := by decide +kernel
example : checkDecision [] 0 = false := by decide +kernel
example : checkDecision [⟨0, 1⟩, ⟨0, 1⟩] 0 = false := by decide +kernel
example : checkDecision [⟨0, 1⟩] 1 = false := by decide +kernel
example : checkDecision [⟨0, -1⟩] 0 = false := by decide +kernel
example : checkDecision [⟨0, 1 / 3⟩, ⟨1, 2 / 3⟩] 1 = false := by decide +kernel

end AdaptiveOED
