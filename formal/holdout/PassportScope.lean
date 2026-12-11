import Mathlib.Data.List.Basic

namespace CVTL.Holdout.PassportScope

variable {α ι : Type*}

/-- Collect the supplied digests, in order, for one planned cycle. -/
def supplied (planned report arm : Option α) : List α := [planned, report, arm].filterMap id

theorem memSupplied {planned report arm : Option α} {x : α} :
    x ∈ supplied planned report arm ↔ planned = some x ∨ report = some x ∨ arm = some x := by
  simp [supplied, List.mem_filterMap, eq_comm]

variable [DecidableEq α]

/-- Unknown, one agreed scope, or a hard conflict. -/
def reconcile : List α → Except Unit (Option α)
  | [] => .ok none
  | x :: xs => if ∀ y ∈ xs, y = x then .ok (some x) else .error ()

theorem unknownScope (xs : List α) : reconcile xs = .ok none ↔ xs = [] := by
  cases xs with
  | nil => simp [reconcile]
  | cons x xs => simp only [reconcile]; split <;> simp

theorem boundScope (xs : List α) (p : α) :
    reconcile xs = .ok (some p) ↔ p ∈ xs ∧ ∀ q ∈ xs, q = p := by
  cases xs with
  | nil => simp [reconcile]
  | cons x xs =>
    simp only [reconcile]
    split <;> simp <;> grind

/-- Acceptance has exactly the pairwise-agreement condition, with vacuous
agreement in the all-absent case. -/
theorem accepts (xs : List α) :
    (∃ scope, reconcile xs = .ok scope) ↔ ∀ p ∈ xs, ∀ q ∈ xs, p = q := by
  cases xs with
  | nil => simp [reconcile]
  | cons x xs =>
    simp only [reconcile]
    split <;> simp <;> grind

/-- Any supplied declaration pins the unique scope of an accepted cycle.
For a verified arm digest use memSupplied and the arm disjunct. -/
theorem scopeOfSupplied {xs : List α} {x : α} {scope : Option α} (member : x ∈ xs)
    (accepted : reconcile xs = .ok scope) : scope = some x := by
  cases scope with
  | none => have empty := (unknownScope xs).mp accepted; simp [empty] at member
  | some p => exact congrArg some (((boundScope xs p).mp accepted).2 x member).symm

/-- Checking a filtered inventory covers the entire frozen plan exactly when
the complementary cycles are checked as well. This applies to any scope rule. -/
theorem validateAll (cycles : List ι) (recorded : ι → Bool) (valid : ι → Prop) :
    (∀ i ∈ cycles, valid i) ↔
      (∀ i ∈ cycles.filter recorded, valid i) ∧ (∀ i ∈ cycles.filter (fun i => !(recorded i)), valid i) := by
  simp only [List.mem_filter, Bool.not_eq_true']
  constructor
  · intro all
    exact ⟨fun i hi => all i hi.1, fun i hi => all i hi.1⟩
  · rintro ⟨present, absent⟩ i hi
    cases h : recorded i
    · exact absent i ⟨hi,h⟩
    · exact present i ⟨hi,h⟩

example {planned report : Option String} {arm : String} {scope : Option String}
    (ok : reconcile (supplied planned report (some arm)) = .ok scope) : scope = some arm :=
  scopeOfSupplied (memSupplied.mpr (Or.inr (Or.inr rfl))) ok

example {α : Type*} [DecidableEq α] (plan report arm : Option α) :
    reconcile (supplied plan report arm) = .ok none ↔ plan = none ∧ report = none ∧ arm = none := by
  rw [unknownScope]
  cases plan <;> cases report <;> cases arm <;> simp [supplied]

/-- An absent report and an unrecorded journal cannot erase a contradictory
planned digest when the arm has an independently witnessed digest. -/
private def valid (recorded : Bool) :=
  ∃ s, reconcile (supplied (some (if recorded then 1 else 2)) none (some (1:ℕ))) = .ok s

example : (∀ i ∈ [true,false].filter id, valid i) ∧ ¬(∀ i ∈ [true,false], valid i) := by
  have good : valid true := ⟨some 1, rfl⟩
  have bad : ¬ valid false := by simp [valid, supplied, reconcile]
  simp [good, bad]

end CVTL.Holdout.PassportScope
