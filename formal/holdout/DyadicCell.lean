import QuadraticCell
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

namespace CVTL.QuadraticCell
open Set MeasureTheory

private theorem integratedDyadic (a b : ℝ) :
    (∫ t in a..b, (t-1/8)*(t-3/8)) =
      (b^3-a^3)/3-(b^2-a^2)/4+(b-a)*(3/64) := by
  have square : IntervalIntegrable (fun t : ℝ => t^2) volume a b :=
    (continuous_id.pow 2).intervalIntegrable a b
  have linear : IntervalIntegrable (fun t : ℝ => t/2) volume a b :=
    (continuous_id.div_const 2).intervalIntegrable a b
  have poly (t : ℝ) : (t-1/8)*(t-3/8) = (t^2-t/2)+3/64 := by ring
  simp_rw [poly]
  rw [intervalIntegral.integral_add (f := fun t : ℝ => t^2-t/2)
      (g := fun _ => 3/64) (square.sub linear) intervalIntegrable_const,
    intervalIntegral.integral_sub square linear, intervalIntegral.integral_const,
    intervalIntegral.integral_div, integral_id, integral_pow]
  simp only [smul_eq_mul]
  ring

/-- A dyadic affine-product example with a positive integral and negative
values throughout the open interval between its roots. -/
theorem dyadicCell :
    let p := fun t : ℝ => (t-1/8)*(t-3/8)
    0 < p 0 ∧ 0 < p 1 ∧ 0 < p ((1-Real.sqrt (3/5))/2) ∧
    0 < p (1/2) ∧ 0 < p ((1+Real.sqrt (3/5))/2) ∧
    (∀ t ∈ Ioo (1/8:ℝ) (3/8), p t < 0) ∧ p (1/4) = -(1/64) ∧
    (∫ t in (0:ℝ)..1, p t) = 25/192 := by
  dsimp only
  have root : 3/4 < Real.sqrt (3/5) :=
    (Real.lt_sqrt (by norm_num)).mpr (by norm_num)
  have below (t : ℝ) (ht : t < 1/8) : 0 < (t-1/8)*(t-3/8) :=
    mul_pos_of_neg_of_neg (sub_neg.mpr ht) (by linarith)
  have above (t : ℝ) (ht : 3/8 < t) : 0 < (t-1/8)*(t-3/8) :=
    mul_pos (by linarith) (sub_pos.mpr ht)
  refine ⟨by norm_num, by norm_num, below _ (by linarith), by norm_num, above _ (by linarith),
    fun t ht => mul_neg_of_pos_of_neg (sub_pos.mpr ht.1) (sub_neg.mpr ht.2), by norm_num, ?_⟩
  rw [integratedDyadic]
  norm_num

/-- Signed energy between the roots on a one-second cell. -/
theorem betweenRootsEnergy :
    (∫ t : ℝ in (1/8)..(3/8), (t-1/8)*(t-3/8)) = -(1/384) := by
  rw [integratedDyadic]
  norm_num

end CVTL.QuadraticCell
