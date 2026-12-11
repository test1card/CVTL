import Mathlib.Basic.Real.Basic
import Mathlib.Order.Interval.Set.Basic
import Mathlib.Tactic.Linarith

namespace CVTL.Holdout.OffsetCompatibility

open Set

/-- The difference between points in two closed intervals fills its entire interval. -/
private theorem boxChange (al ah bl bh l u : ℝ) (change : l ≤ u) :
    (∃ s ∈ Icc al ah, ∃ t ∈ Icc bl bh, t - s ∈ Icc l u) ↔
    al ≤ ah ∧ bl ≤ bh ∧ bl - ah ≤ u ∧ l ≤ bh - al := by
  constructor
  · rintro ⟨s, ⟨hs₁, hs₂⟩, t, ⟨ht₁, ht₂⟩, ⟨hd₁, hd₂⟩⟩
    exact ⟨hs₁.trans hs₂, ht₁.trans ht₂, by linarith, by linarith⟩
  · rintro ⟨ha, hb, hlow, hhigh⟩
    let s := max al (bl - u)
    let t := max bl (s + l)
    have hs : s ≤ ah := max_le ha (by linarith)
    have hs' : s ≤ bh - l := max_le (by linarith) (by linarith)
    have ht : t ≤ s + u := max_le (by linarith only [show bl - u ≤ s from le_max_right ..])
      (by linarith only [change])
    exact ⟨s, ⟨le_max_left .., hs⟩, t, ⟨le_max_left .., max_le hb (by linarith)⟩,
      ⟨by linarith only [show s + l ≤ t from le_max_right ..], by linarith only [ht]⟩⟩

/-- Exact projection onto the common additive offset of two residual-adjusted
    nominal intervals, two endpoint observation bands and a signed change band. -/
theorem feasibleOffset (a A b B x X y Y l u dlo dhi δ : ℝ)
    (ha : a ≤ A) (hb : b ≤ B) (hx : x ≤ X) (hy : y ≤ Y) (change : l ≤ u) :
    (δ ∈ Icc dlo dhi ∧ ∃ s ∈ Icc (max x (a+δ)) (min X (A+δ)),
       ∃ t ∈ Icc (max y (b+δ)) (min Y (B+δ)), t - s ∈ Icc l u) ↔
    δ ∈ Icc dlo dhi ∧ y-X ≤ u ∧ l ≤ Y-x ∧ b-A ≤ u ∧ l ≤ B-a ∧
      δ ∈ Icc (x-A) (X-a) ∧ δ ∈ Icc (y-B) (Y-b) ∧
      δ ∈ Icc (y-A-u) (X+u-b) ∧ δ ∈ Icc (x+l-B) (Y-a-l) := by
  rw [boxChange _ _ _ _ l u change]
  simp only [Set.mem_Icc, sub_le_iff_le_add, le_sub_iff_add_le,
    add_min, add_max, max_le_iff, le_min_iff]
  grind

/-- At fixed calibration scope and offset, each node band projects exactly
the node-local constraints on its start and end temperatures. Their intersection
therefore projects the conjunction of these local constraints. The scope
band is retained even for an empty inventory. -/
theorem memSharedOffset {Scope Node : Type*}
    (scopeBand : Scope → Set ℝ) (nodeBand : Scope → Node → Set ℝ)
    (allowed : Scope → Node → ℝ → (ℝ × ℝ) → Prop)
    (exactBand : ∀ w i δ, δ ∈ nodeBand w i ↔ ∃ p, allowed w i δ p)
    (w : Scope) (δ : ℝ) :
    δ ∈ scopeBand w ∩ ⋂ i, nodeBand w i ↔
      δ ∈ scopeBand w ∧ ∃ p : Node → ℝ × ℝ, ∀ i, allowed w i δ (p i) := by
  constructor
  · rintro ⟨hscope, hnodes⟩
    choose p hp using fun i => (exactBand w i δ).mp (mem_iInter.mp hnodes i)
    exact ⟨hscope, p, hp⟩
  · rintro ⟨hscope, p, h⟩
    exact ⟨hscope, mem_iInter.mpr fun i => (exactBand w i δ).mpr ⟨p i, h i⟩⟩

end CVTL.Holdout.OffsetCompatibility
