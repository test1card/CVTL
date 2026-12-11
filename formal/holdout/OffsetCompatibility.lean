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

end CVTL.Holdout.OffsetCompatibility
