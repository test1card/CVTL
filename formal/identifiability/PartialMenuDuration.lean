import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Order.Interval.Set.Basic
import MenuDuration

namespace CVTL.Identifiability.PartialMenuDuration
open Set

variable {ι β : Type*} [LinearOrder β]

/-- Minimize a lower time over a superset of possibilities. This one-sided
certificate also applies when no confirmed candidate has an upper time yet. -/
theorem minimumBound {small large : Finset ι} (included : small ⊆ large) (present : small.Nonempty)
    {lower upper : ι → β} (sound : ∀ i ∈ small, lower i ≤ upper i) :
    large.inf' (present.mono included) lower ≤ small.inf' present upper :=
  Finset.le_inf' _ _ fun i hi => (Finset.inf'_le _ (included hi)).trans (sound i hi)

/-- True optimum in a frozen finite menu. The possible set includes every
genuinely feasible programme. Timed contains confirmed feasible programmes
having certified upper full durations; the other candidates stay possible.
All time and feasibility certificates must hold simultaneously. -/
theorem optimumBand {possible feasible timed : Finset ι} (covers : feasible ⊆ possible)
    (confirmed : timed ⊆ feasible) (present : timed.Nonempty) {lo time hi : ι → β}
    (lower : ∀ i ∈ feasible, lo i ≤ time i) (upper : ∀ i ∈ timed, time i ≤ hi i) :
    feasible.inf' (present.mono confirmed) time ∈
      Icc (possible.inf' ((present.mono confirmed).mono covers) lo) (timed.inf' present hi) :=
  ⟨minimumBound covers (present.mono confirmed) lower, minimumBound confirmed present upper⟩

/-- A confirmed candidate minimizes true full duration if its upper bound
is no greater than the lower bound of every other nonexcluded candidate.
Equality permits ties. No lower bound is needed for the candidate itself. -/
theorem fastest {possible feasible : Finset ι} {winner : ι} {U : β} {lo time : ι → β}
    (covers : feasible ⊆ possible) (confirmed : winner ∈ feasible) (upper : time winner ≤ U)
    (lower : ∀ j ∈ feasible, j ≠ winner → lo j ≤ time j)
    (comparison : ∀ j ∈ possible, j ≠ winner → U ≤ lo j) :
    winner ∈ feasible ∧ ∀ j ∈ feasible, time winner ≤ time j := by
  refine ⟨confirmed, ?_⟩
  intro j hj
  by_cases same : j = winner
  · exact same ▸ le_rfl
  · exact upper.trans ((comparison j (covers hj) same).trans (lower j hj same))

/-- Strict separation certifies uniqueness among genuinely feasible rows. -/
theorem uniquelyFastest {possible feasible : Finset ι} {winner : ι} {U : β} {lo time : ι → β}
    (covers : feasible ⊆ possible) (confirmed : winner ∈ feasible) (upper : time winner ≤ U)
    (lower : ∀ j ∈ feasible, j ≠ winner → lo j ≤ time j)
    (comparison : ∀ j ∈ possible, j ≠ winner → U < lo j) :
    winner ∈ feasible ∧ ∀ j ∈ feasible, j ≠ winner → time winner < time j := by
  refine ⟨confirmed, ?_⟩
  intro j hj different
  exact upper.trans_lt ((comparison j (covers hj) different).trans_le (lower j hj different))

/-- Knowing the sole feasible identity needs no finite upper time bound. -/
theorem soleCandidate {possible feasible : Finset ι} {winner : ι}
    (covers : feasible ⊆ possible) (confirmed : winner ∈ feasible)
    (sole : ∀ j ∈ possible, j = winner) :
    winner ∈ feasible ∧ ∀ j ∈ feasible, j = winner :=
  ⟨confirmed, fun j hj => sole j (covers hj)⟩

/-- No feasible programme remains when every planned programme is excluded. -/
theorem noFeasible {possible feasible : Finset ι} (covers : feasible ⊆ possible)
    (empty : possible = ∅) : feasible = ∅ := by
  apply Finset.eq_empty_iff_forall_notMem.mpr
  intro j hj
  simpa [empty] using covers hj

/-- If a programme has no recorded lower time, the stated fallback still
needs its own evidence. Zero is suitable for a nonnegative full duration. -/
theorem lowerFallback {reading : Option β} {fallback time : β}
    (found : ∀ t, reading = some t → t ≤ time) (absent : reading = none → fallback ≤ time) :
    reading.getD fallback ≤ time := by
  cases h : reading with
  | none => exact absent h
  | some t => exact found t h

open CVTL.Identifiability.MenuDuration

private def seconds (other : ℕ) (row : Bool) := if row then other else 6

/-- Both actual feasibility sets fit the same observations: false is
confirmed, true is unresolved. A four-second alternative prevents naming
the six-second programme as the minimum in both worlds. -/
example :
    ({false} : Finset Bool).inf' (by decide) (seconds 4) = 6 ∧
    ({false,true} : Finset Bool).inf' (by decide) (seconds 4) = 4 := by decide

/-- A certified lower bound on the other programme suffices whether it
eventually proves feasible or impossible, including equality at six. -/
private theorem knownWinner (active : Finset Bool) (ok : false ∈ active)
    (time : Bool → ℕ) (own : time false ≤ 6) {otherLower : ℕ}
    (other : otherLower ≤ time true) (slower : 6 ≤ otherLower) :
    ∀ j ∈ active, time false ≤ time j := by
  refine (fastest (possible := Finset.univ) (winner := false) (U := 6)
    (lo := fun _ => otherLower) (Finset.subset_univ _) ok own ?_ ?_).2
  · intro j _ hj
    cases j
    · exact (hj rfl).elim
    · exact other
  · exact fun _ _ _ => slower

example (active : Finset Bool) (ok : false ∈ active) (time : Bool → ℕ)
    (own : time false ≤ 6) (other : 8 ≤ time true) : ∀ j ∈ active, time false ≤ time j :=
  knownWinner active ok time own other (by decide)

example : ∀ j ∈ ({false,true} : Finset Bool), seconds 6 false ≤ seconds 6 j :=
  knownWinner _ (by decide) (seconds 6) (by decide) (otherLower := 6) (by decide) le_rfl

/-- The existing setup-plus-cycles model justifies zero when a more
informative lower bound has not been supplied. -/
example (r : Row) (n : ℕ) (setup : 0 ≤ r.setup) (cycle : 0 ≤ r.cycle) :
    (none : Option ℚ).getD 0 ≤ cost r n :=
  lowerFallback (by simp) (fun _ => add_nonneg setup (mul_nonneg (Nat.cast_nonneg _) cycle))

end CVTL.Identifiability.PartialMenuDuration
