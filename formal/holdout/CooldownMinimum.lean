import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Topology.Order.Compact
import Mathlib.Tactic.Linarith

namespace CVTL.Holdout.CooldownMinimum
open Set

/-- Every window has a pointwise floor and one upper-bound witness within
    the plan. If the windows cover the plan, their smallest floor and smallest
    witnessed upper bound enclose the attained minimum of the continuous trace. -/
theorem minimumBand {ι : Type*} (windows : Finset ι) (present : windows.Nonempty)
    (start stop lo hi : ι → ℝ) (T : ℝ → ℝ) {a b : ℝ} (order : a ≤ b)
    (cont : ContinuousOn T (Icc a b))
    (cover : ∀ t ∈ Icc a b, ∃ i ∈ windows, t ∈ Icc (start i) (stop i))
    (floorBound : ∀ i ∈ windows, ∀ t ∈ Icc (start i) (stop i), lo i ≤ T t)
    (witness : ∀ i ∈ windows, ∃ t ∈ Icc a b ∩ Icc (start i) (stop i), T t ≤ hi i) :
    ∃ t ∈ Icc a b, IsMinOn T (Icc a b) t ∧
      T t ∈ Icc (windows.inf' present lo) (windows.inf' present hi) := by
  obtain ⟨m, hm, least⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr order) cont
  obtain ⟨i, hiw, within⟩ := cover m hm
  refine ⟨m, hm, least, (Finset.inf'_le lo hiw).trans (floorBound i hiw m within), ?_⟩
  apply Finset.le_inf'
  intro j hj
  obtain ⟨t, ht, upper⟩ := witness j hj
  exact (least ht.1).trans upper

/-- Two pointwise temperature bands at the same endpoint must overlap. -/
theorem sharedEndpoint {T : ℝ → ℝ} {edge l₀ u₀ l₁ u₁ : ℝ}
    (left : T edge ∈ Icc l₀ u₀) (right : T edge ∈ Icc l₁ u₁) :
    max l₀ l₁ ≤ min u₀ u₁ :=
  (max_le left.1 right.1).trans (le_min left.2 right.2)

/-- Carry an already restricted start band through the certified signed
    change of one window, intersecting it with that window's end band. -/
theorem propagateEndpoint {x y a b c d lo hi : ℝ}
    (startBand : x ∈ Icc a b) (changeBand : y - x ∈ Icc c d)
    (endBand : y ∈ Icc lo hi) :
    y ∈ Icc (max lo (a + c)) (min hi (b + d)) := by
  have lower : a + c ≤ y := by linarith only [startBand.1, changeBand.1]
  have upper : y ≤ b + d := by linarith only [startBand.2, changeBand.2]
  exact ⟨max_le endBand.1 lower, le_min endBand.2 upper⟩

end CVTL.Holdout.CooldownMinimum
