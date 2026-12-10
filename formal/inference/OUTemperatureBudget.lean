import ThermalStability
import Mathlib.Analysis.Calculus.Deriv.MeanValue

namespace CVTL.OUAugmented
open ThermalStability Set

/-- On the certified material interval, the total six-coordinate energy
    budget controls the top-node temperature through the lower heat capacity
    of the 0.12 kg body. Both enthalpies use the same material datum. -/
theorem topTemperature {H cp : ℝ → ℝ} {a b T U B : ℝ} {x y : Fin 6 → ℝ}
    (hc : ContinuousOn H (Icc a b))
    (hd : ∀ t ∈ Ioo a b, HasDerivAt H (0.12 * cp t) t)
    (floor : ∀ t ∈ Ioo a b, 0.045 ≤ 0.12 * cp t)
    (hT : T ∈ Icc a b) (hU : U ∈ Icc a b)
    (hx : x 1 = H T) (hy : y 1 = H U)
    (bound : ∑ i, |x i - y i| ≤ B) : |T-U| ≤ B / 0.045 := by
  apply temperatureError (enthalpy := H) (by norm_num) hT hU
  · apply (convex_Icc a b).mul_sub_le_image_sub_of_le_deriv hc
    · rw [interior_Icc]
      exact fun t ht => (hd t ht).differentiableAt.differentiableWithinAt
    · rw [interior_Icc]
      exact fun t ht => (hd t ht).deriv.symm ▸ floor t ht
  · rw [← hx, ← hy]
    exact (Finset.single_le_sum (f := fun i => |x i-y i|)
      (fun i _ => abs_nonneg _) (Finset.mem_univ (1 : Fin 6))).trans bound

/-- The measured channel linearly interpolates two temperatures using the
    same timestamp fraction in both predictions. -/
theorem retainedInterpolation {a b c d w E : ℝ} (hw : w ∈ Icc 0 1)
    (first : |a-c| ≤ E) (last : |b-d| ≤ E) :
    |((1-w)*a+w*b)-((1-w)*c+w*d)| ≤ E := by
  rw [show ((1-w)*a+w*b)-((1-w)*c+w*d) = (1-w)*(a-c)+w*(b-d) by ring]
  apply (abs_add_le _ _).trans
  rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.mpr hw.2), abs_of_nonneg hw.1]
  linarith only [mul_le_mul_of_nonneg_left first (sub_nonneg.mpr hw.2),
    mul_le_mul_of_nonneg_left last hw.1]

/-- A common 5 nJ budget at all retained epochs and both ends of a
    20 s window suffices at the stated archive discrepancy bounds. -/
theorem archiveThresholds {B trueT probeT archiveT trueW probeW archiveW : ℝ}
    (budget : B ≤ 0.000000005)
    (temp : |trueT-probeT| ≤ B/0.045)
    (tableT : |probeT-archiveT| ≤ 0.000001442)
    (power : |trueW-probeW| ≤ (B+B)/20)
    (tableW : |probeW-archiveW| ≤ 0.000000327) :
    |trueT-archiveT| ≤ 0.000002 ∧ |trueW-archiveW| ≤ 0.000001 := by
  norm_num at budget temp tableT power tableW ⊢
  constructor
  · linarith only [abs_sub_le trueT probeT archiveT, temp, tableT, budget]
  · linarith only [abs_sub_le trueW probeW archiveW, power, tableW, budget]

end CVTL.OUAugmented
