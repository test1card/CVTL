import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CVTL.OUThermalBarrier

open Set

/-- Two differently shifted copper endpoint temperatures share one
    interpolation fraction in the exact potential difference. The shift p may
    have either sign or may vanish. -/
theorem edgeShift {U k : ℝ → ℝ} {a b d e p : ℝ}
    (hkA : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt U (k (a+t*(p*d))) (a+t*(p*d)))
    (hkB : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt U (k (b+t*(p*e))) (b+t*(p*e))) :
    ∃ t ∈ Ioo (0:ℝ) 1, (U (a+p*d)-U a) - (U (b+p*e)-U b) =
      p * (d*k (a+t*(p*d)) - e*k (b+t*(p*e))) := by
  let f t := U (a+t*(p*d)) - U (b+t*(p*e))
  let v t := k (a+t*(p*d))*(p*d) - k (b+t*(p*e))*(p*e)
  have derivative (t) (ht : t ∈ Icc (0:ℝ) 1) : HasDerivAt f (v t) t := by
    have ha : HasDerivAt (fun u : ℝ => a+u*(p*d)) (p*d) t := by
      simpa using (((hasDerivAt_id t).mul_const (p*d)).const_add a)
    have hb : HasDerivAt (fun u : ℝ => b+u*(p*e)) (p*e) t := by
      simpa using (((hasDerivAt_id t).mul_const (p*e)).const_add b)
    exact ((hkA t ht).comp t ha).sub ((hkB t ht).comp t hb)
  obtain ⟨t, ht, eq⟩ := exists_hasDerivAt_eq_slope f v (by norm_num : (0:ℝ)<1)
    (fun t ht => (derivative t ht).continuousAt.continuousWithinAt)
    (fun t ht => derivative t (Ioo_subset_Icc_self ht))
  refine ⟨t, ht, ?_⟩
  simp only [f, v, one_mul, zero_mul, add_zero, sub_zero, div_one] at eq
  linarith only [eq]

/-- The extra thermal flux comes from a strictly positive conductivity
    times the difference in offsets, with an endpoint-mismatch error. -/
theorem shiftedFluxRange {d e ka kb lo hi variation : ℝ}
    (ordered : e ≤ d) (nonneg : 0 ≤ e)
    (low : lo ≤ ka) (high : ka ≤ hi) (gap : |ka-kb| ≤ variation) :
    lo*(d-e) - e*variation ≤ d*ka-e*kb ∧
    d*ka-e*kb ≤ hi*(d-e) + e*variation := by
  obtain ⟨l,u⟩ := abs_le.mp gap
  constructor
  · linarith only [mul_le_mul_of_nonneg_right low (sub_nonneg.mpr ordered),
      mul_le_mul_of_nonneg_left l nonneg]
  · linarith only [mul_le_mul_of_nonneg_right high (sub_nonneg.mpr ordered),
      mul_le_mul_of_nonneg_left u nonneg]

end CVTL.OUThermalBarrier
