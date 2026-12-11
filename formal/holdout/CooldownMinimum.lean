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

/-- Endpoint band after a prefix of adjacent windows of one temperature coordinate. -/
def carriedBand (initial : ℝ × ℝ) (start stop change : ℕ → ℝ × ℝ) : ℕ → ℝ × ℝ
  | 0 => initial
  | i + 1 =>
    let prev := carriedBand initial start stop change i
    (max (stop i).1 (max (start i).1 prev.1 + (change i).1),
     min (stop i).2 (min (start i).2 prev.2 + (change i).2))

/-- Every compatible sequence belongs to the carried band at every prefix length.
    In particular a reversed pair of computed bounds excludes such a sequence. -/
theorem chainEndpoint (initial : ℝ × ℝ) (start stop change : ℕ → ℝ × ℝ)
    (x : ℕ → ℝ) (n : ℕ) (first : x 0 ∈ Icc initial.1 initial.2)
    (starts : ∀ i < n, x i ∈ Icc (start i).1 (start i).2)
    (ends : ∀ i < n, x (i + 1) ∈ Icc (stop i).1 (stop i).2)
    (changes : ∀ i < n, x (i + 1) - x i ∈ Icc (change i).1 (change i).2) :
    x n ∈ Icc (carriedBand initial start stop change n).1
      (carriedBand initial start stop change n).2 := by
  induction n with
  | zero => exact first
  | succ i ih =>
    have prev := ih (fun j hj => starts j (Nat.lt_succ_of_lt hj))
      (fun j hj => ends j (Nat.lt_succ_of_lt hj))
      (fun j hj => changes j (Nat.lt_succ_of_lt hj))
    have h := starts i (Nat.lt_succ_self i)
    exact propagateEndpoint ⟨max_le h.1 prev.1, le_min h.2 prev.2⟩
      (changes i (Nat.lt_succ_self i)) (ends i (Nat.lt_succ_self i))

end CVTL.Holdout.CooldownMinimum
