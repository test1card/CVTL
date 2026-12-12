import CycleCoverage

namespace CVTL.Holdout.PlannedFamily

open CycleCoverage

abbrev Band := ℝ × ℝ

/-- Apply the frozen suitability rule before using any numeric output. -/
def issued (suitable : Bool) (reported : Option Band) : Option Band :=
  if suitable then reported else none

/-- A confirmed pass or fail is some true or some false; none is unresolved.
    The missing-estimate case takes precedence over a missing reference. -/
noncomputable def assess : Option Band → Option Band → Option Bool
  | none, _ => some false
  | some _, none => none
  | some (lo, hi), some (a, b) =>
    if lo ≤ a ∧ b ≤ hi then some true
    else if b < lo ∨ hi < a then some false else none

def covers (estimate : Option Band) (truth : ℝ) : Prop :=
  ∃ e, estimate = some e ∧ e.1 ≤ truth ∧ truth ≤ e.2

theorem rowSound (estimate reference : Option Band) (truth : ℝ)
    (valid : ∀ b, reference = some b → b.1 ≤ truth ∧ truth ≤ b.2) :
    (assess estimate reference = some true → covers estimate truth) ∧
    (covers estimate truth → assess estimate reference ≠ some false) := by
  cases estimate with
  | none => simp [assess, covers]
  | some e =>
    obtain ⟨lo, hi⟩ := e
    cases reference with
    | none => simp [assess]
    | some band =>
      obtain ⟨a, b⟩ := band
      obtain ⟨hit, miss⟩ := referenceDecision (lo := lo) (hi := hi) (valid (a,b) rfl)
      dsimp at hit miss
      simp only [assess, covers, Option.some.injEq, exists_eq_left']
      split_ifs with inside disjoint
      · simp [hit inside]
      · simp [miss disjoint]
      · simp

/-- A planned cycle fails upon any failed required row, passes when all rows
    pass, and otherwise remains in the possible count. All cycles stay in n. -/
theorem plannedCounts {Cycle Row : Type*} (cycles : Finset Cycle) (rows : Cycle → Finset Row)
    (suitable : Cycle → Row → Bool) (reported reference : Cycle → Row → Option Band)
    (truth : Cycle → Row → ℝ)
    (valid : ∀ c ∈ cycles, ∀ i ∈ rows c, ∀ b, reference c i = some b →
      b.1 ≤ truth c i ∧ truth c i ≤ b.2) :
    haveI := Classical.propDecidable
    let e := fun c i => issued (suitable c i) (reported c i)
    let obs := fun c i => assess (e c i) (reference c i)
    let passed := (cycles.filter fun c => ∀ i ∈ rows c, obs c i = some true).card
    let latent := (cycles.filter fun c => ∀ i ∈ rows c, covers (e c i) (truth c i)).card
    let failed := (cycles.filter fun c => ∃ i ∈ rows c, obs c i = some false).card
    passed ≤ latent ∧ latent ≤ cycles.card-failed := by
  classical
  let := Classical.propDecidable
  dsimp only
  let e := fun c i => issued (suitable c i) (reported c i)
  let obs := fun c i => assess (e c i) (reference c i)
  obtain ⟨lower, upper⟩ := jointCounts cycles rows
    (fun c i => obs c i = some true) (fun c i => covers (e c i) (truth c i))
    (fun c i => obs c i ≠ some false) (fun c hc i hi =>
      rowSound (e c i) (reference c i) (truth c i) (valid c hc i hi))
  refine ⟨lower, upper.trans_eq ?_⟩
  let failed := fun c => ∃ i ∈ rows c, obs c i = some false
  apply Nat.eq_sub_of_add_eq'
  simpa only [failed, not_exists, not_and] using
    (Finset.card_filter_add_card_filter_not (s := cycles) failed)

end CVTL.Holdout.PlannedFamily
