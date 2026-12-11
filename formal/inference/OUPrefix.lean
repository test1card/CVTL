import OUClippedNewton
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.Deriv.MeanValue

namespace CVTL.OUDecoder
open Set

theorem specificTarget (p q d m : ℝ) (hm : m ≠ 0) :
    (m * (p + q) + d) / m - p = q + d / m := by
  field_simp
  ring

/-- All enthalpies are per copper mass. Guard on the specific increment.
The increment may have either sign. Cumulative prehistory p is arbitrary. -/
theorem guardedRoots {F c : ℝ → ℝ} {a b d q cell p : ℝ}
    (ha : a ≤ 7.764) (hb : 8.408 ≤ b)
    (derivative : ∀ t ∈ Icc a b, HasDerivAt F (c t) t)
    (floor : ∀ t ∈ Icc a b, 0.383397 ≤ c t)
    (origin : F a = 0)
    (initErr : |q-F 8| ≤ 0.0000000000000000041)
    (cellErr : F b - 0.001 ≤ cell)
    (dlo : -0.03 ≤ d) (dhi : d ≤ 0.12) :
    p < p+q+d ∧ p+q+d < p+cell ∧
    ∃ y ∈ Icc a b, ∃ z ∈ Icc a b,
      F y = q+d ∧ F z = F 8+d ∧ |y-z| ≤ 0.000000000000000011 := by
  have ab : a ≤ b := by linarith
  have mid : (8:ℝ) ∈ Icc a b := ⟨by linarith, by linarith⟩
  have cont : ContinuousOn F (Icc a b) := fun t ht =>
    (derivative t ht).continuousAt.continuousWithinAt
  have slope := (show Convex ℝ (Icc a b) from convex_Icc a b).mul_sub_le_image_sub_of_le_deriv cont
    (fun t ht => (derivative t (interior_subset ht)).differentiableAt.differentiableWithinAt)
    (fun t ht => (derivative t (interior_subset ht)).deriv.symm ▸ floor t (interior_subset ht))
  have left := slope a (left_mem_Icc.mpr ab) 8 mid mid.1
  have right := slope 8 mid b (right_mem_Icc.mpr ab) mid.2
  obtain ⟨qlo,qhi⟩ := abs_le.mp initErr
  obtain ⟨y,hy,ey⟩ := intermediate_value_Icc ab cont (show q+d ∈ Icc (F a) (F b) from
    ⟨by linarith, by linarith⟩)
  obtain ⟨z,hz,ez⟩ := intermediate_value_Icc ab cont (show F 8+d ∈ Icc (F a) (F b) from
    ⟨by linarith, by linarith⟩)
  refine ⟨by linarith, by linarith, y,hy,z,hz,ey,ez,?_⟩
  rcases le_total y z with h|h
  · rw [abs_of_nonpos (sub_nonpos.mpr h)]
    linarith [slope y hy z hz h]
  · rw [abs_of_nonneg (sub_nonneg.mpr h)]
    linarith [slope z hz y hy h]

/-- The GL8 defect at the initial 8 K call only spans [a,8]. -/
theorem partialInitialBias {a q exactValue : ℝ} (ha : 7.763 ≤ a)
    (bound : |q-exactValue| ≤ (8-a)*0.00000000000000001688) :
    |q-exactValue| ≤ 0.0000000000000000041 := by linarith

/-- GL5 approximates the primitive from the same left cell endpoint. -/
theorem decoderResidual {q target fx fy x a b : ℝ}
    (root : fy = target) (hx : x ≤ b) (width : b-a ≤ 0.644741)
    (bound : |q-fx| ≤ (x-a)*0.00000000000000005288) :
    |(q-target)-(fx-fy)| ≤ 0.0000000000000000342 := by
  rw [root, sub_sub_sub_cancel_right]
  linarith

theorem fourStepsWithInitialBias (x : ℕ → ℝ) {y z : ℝ}
    (bias : |y-z| ≤ 0.000000000000000011)
    (start : |x 0-y| ≤ 0.644741)
    (step : ∀ i < 4, |x (i+1)-y| ≤
      (0.195555/(2*0.383397))*|x i-y|^2 + 0.0000000000000000342/0.383397) :
    |x 4-z| ≤ 0.000000000001120011 := by
  have last := fourSteps (fun i => |x i-y|) (fun _ => abs_nonneg _) start step
  calc
    _ ≤ |x 4-y| + |y-z| := abs_sub_le _ _ _
    _ ≤ _ := by linarith
theorem interpolationInCell {a b : ℝ} (fraction : ℝ) (ha : 0 < a) (ab : a ≤ b) :
    a * (b/a) ^ ((projIcc 0 1 (by norm_num) fraction : ℝ)) ∈ Icc a b := by
  let f := projIcc (0:ℝ) 1 (by norm_num) fraction
  have ratio : 1 ≤ b/a := (one_le_div ha).2 ab
  have upper := Real.rpow_le_rpow_of_exponent_le ratio f.property.2
  rw [Real.rpow_one] at upper
  constructor
  · simpa only [mul_one] using mul_le_mul_of_nonneg_left (Real.one_le_rpow ratio f.property.1) ha.le
  · exact (mul_le_mul_of_nonneg_left upper ha.le).trans_eq (by field_simp)

/-- Composition on the source's four projected steps; the starting interpolation
only needs to land in the cell. -/
theorem projectedFour {F c Q : ℝ → ℝ} {a b target y z : ℝ} (x : ℕ → ℝ)
    (ab : a ≤ b) (width : b-a ≤ 0.644741) (x0 : x 0 ∈ Icc a b)
    (hy : y ∈ Icc a b) (root : F y = target)
    (bias : |y-z| ≤ 0.000000000000000011)
    (derivative : ∀ t ∈ Icc a b, HasDerivAt F (c t) t)
    (lip : ∀ t ∈ Icc a b, ∀ u ∈ Icc a b, |c t-c u| ≤ 0.195555*|t-u|)
    (floor : ∀ t ∈ Icc a b, 0.383397 ≤ c t)
    (quad : ∀ t ∈ Icc a b, |Q t-F t| ≤ (t-a)*0.00000000000000005288)
    (update : ∀ i < 4, x (i+1) =
      (projIcc a b ab (x i - (Q (x i)-target)/c (x i)) : ℝ)) :
    |x 4-z| ≤ 0.000000000001120011 := by
  have inside (i : ℕ) (hi : i ≤ 4) : x i ∈ Icc a b := by
    cases i with
    | zero => exact x0
    | succ i =>
      rw [update i (by omega)]
      exact Subtype.property _
  apply fourStepsWithInitialBias x bias
  · exact abs_le.mpr ⟨by linarith [x0.1,hy.2], by linarith [x0.2,hy.1]⟩
  · intro i hi
    have hx := inside i hi.le
    have h := clippedStep hx hy derivative (fun t ht => lip t ht (x i) hx)
      (floor _ hx) (by norm_num)
      (decoderResidual root hx.2 width (quad _ hx))
    rw [update i hi, sq_abs]
    convert h using 1
    ring

end CVTL.OUDecoder
