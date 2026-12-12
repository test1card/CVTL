import MaterialEnthalpy
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Exact real arithmetic for one selected segment. Python _Curve.inverse
(materials.py:76–97) orders a,b from the nearer enthalpy knot and divides
both by their positive maximum. Rust Curve::inverse (lib.rs:73–108) bisects
from the left. The normalized target is the fraction of total segment area.
These results concern the equations; none assumes IEEE-754 comparisons or
intermediates have exact real results.
-/
namespace CVTL.MaterialInverseReal

open Set CVTL.MaterialEnthalpy
noncomputable section

def area (a b f : ℝ) : ℝ := (2 * a * f + (b - a) * f ^ 2) / (a + b)

def rootFraction (a b q : ℝ) : ℝ :=
  q * (a + b) / (a + Real.sqrt ((1 - q) * a ^ 2 + q * b ^ 2))

theorem denominatorPositive {a b q : ℝ} (ha : 0 < a) :
    0 < a + Real.sqrt ((1 - q) * a ^ 2 + q * b ^ 2) :=
  add_pos_of_pos_of_nonneg ha (Real.sqrt_nonneg _)

theorem areaScale {a b k : ℝ} (ha : 0 < a) (hb : 0 < b) (hk : 0 < k) (f : ℝ) :
    area (a / k) (b / k) f = area a b f := by
  have scaled := add_pos (div_pos ha hk) (div_pos hb hk)
  unfold area
  field_simp [ne_of_gt hk, ne_of_gt (add_pos ha hb), ne_of_gt scaled]

theorem areaFromRight {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (f : ℝ) :
    area b a (1 - f) = 1 - area a b f := by
  unfold area
  field_simp [ne_of_gt (add_pos ha hb), ne_of_gt (add_pos hb ha)]
  ring

private theorem areaZero (a b : ℝ) : area a b 0 = 0 := by simp [area]

private theorem areaOne {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : area a b 1 = 1 := by
  unfold area
  field_simp [ne_of_gt (add_pos ha hb)]
  ring

theorem rootOfArea {a b f : ℝ} (ha : 0 < a) (hb : 0 < b) (hf : f ∈ Icc 0 1) :
    rootFraction a b (area a b f) = f := by
  have cap : 0 ≤ a + (b - a) * f := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hf.2) ha.le, mul_nonneg hf.1 hb.le]
  have disc : (1 - area a b f) * a ^ 2 + area a b f * b ^ 2 = (a + (b - a) * f) ^ 2 := by
    unfold area
    field_simp [ne_of_gt (add_pos ha hb)]
    ring
  unfold rootFraction
  rw [disc, Real.sqrt_sq cap]
  apply (div_eq_iff (ne_of_gt (add_pos_of_pos_of_nonneg ha cap))).2
  unfold area
  rw [div_mul_cancel₀ _ (ne_of_gt (add_pos ha hb))]
  ring

/-- Every target fraction, including either endpoint and constant cp, is solved
    by the rationalized expression. The numerical fallback denominator equals the
    positive-branch denominator in the real model (denominatorPositive). -/
theorem normalizedInverse {a b q : ℝ} (ha : 0 < a) (hb : 0 < b) (hq : q ∈ Icc 0 1) :
    rootFraction a b q ∈ Icc 0 1 ∧ area a b (rootFraction a b q) = q := by
  have cont : Continuous (area a b) := by unfold area; fun_prop
  obtain ⟨f, hf, he⟩ :=
    intermediate_value_Icc (show (0 : ℝ) ≤ 1 by norm_num) cont.continuousOn
      (show q ∈ Icc (area a b 0) (area a b 1) by rwa [areaZero, areaOne ha hb])
  subst q
  rw [rootOfArea ha hb hf]
  exact ⟨hf, rfl⟩

theorem atEndpoints {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    rootFraction a b 0 = 0 ∧ rootFraction a b 1 = 1 := by
  constructor
  · simpa only [areaZero] using rootOfArea (f := 0) ha hb ⟨by norm_num, by norm_num⟩
  · simpa only [areaOne ha hb] using rootOfArea (f := 1) ha hb ⟨by norm_num, by norm_num⟩

theorem constantCapacity {a : ℝ} (ha : 0 < a) (q : ℝ) : rootFraction a a q = q := by
  have disc : (1 - q) * a ^ 2 + q * a ^ 2 = a ^ 2 := by ring
  simp [rootFraction, disc, Real.sqrt_sq ha.le, ne_of_gt (add_pos ha ha)]

end
end CVTL.MaterialInverseReal
