import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic

open scoped BigOperators

namespace CVTL.OUFloatingKernels

/-- Error before the final rounding of the conductivity quotient. -/
theorem quotientError (n d nHat dHat nError dError dFloor zBound : ℝ)
    (hd : 0 < d) (hdHat : 0 < dFloor) (hf : dFloor ≤ dHat)
    (hn : |nHat - n| ≤ nError) (hden : |dHat - d| ≤ dError)
    (hz : |n / d| ≤ zBound) :
    |nHat / dHat - n / d| ≤ (nError + zBound * dError) / dFloor := by
  have dp : 0 < dHat := lt_of_lt_of_le hdHat hf
  have eq : nHat / dHat - n / d = ((nHat - n) - (n / d) * (dHat - d)) / dHat := by
    field_simp [hd.ne', dp.ne']
    ring
  have he : 0 ≤ dError := (abs_nonneg _).trans hden
  have hz0 : 0 ≤ zBound := (abs_nonneg _).trans hz
  have hnum : |(nHat - n) - (n / d) * (dHat - d)| ≤ nError + zBound * dError := by
    calc
      _ ≤ |nHat - n| + |(n / d) * (dHat - d)| := abs_sub _ _
      _ ≤ _ := by
        rw [abs_mul]
        gcongr
  rw [eq, abs_div, abs_of_pos dp]
  exact (div_le_div_of_nonneg_right hnum dp.le).trans
    (div_le_div_of_nonneg_left ((abs_nonneg _).trans hnum) hdHat hf)

/-- Signed primitive differences telescope through any rounded panel endpoints. -/
theorem signedPanels (n : ℕ) (edge : ℕ → ℝ) (primitive : ℝ → ℝ) :
    ∑ i ∈ Finset.range n, (primitive (edge (i + 1)) - primitive (edge i)) =
      primitive (edge n) - primitive (edge 0) := by
  induction n with
  | zero => simp
  | succ n ih => rw [Finset.sum_range_succ, ih]; ring

/-- Each local error is charged to the absolute width. The integrals themselves use
    signed widths, so coincident, reversed or nonmonotone rounded edges are allowed. -/
theorem integralError (n : ℕ) (edge panel : ℕ → ℝ) (primitive : ℝ → ℝ)
    (a b perWidth endErrorA endErrorB : ℝ)
    (hpanel : ∀ i ∈ Finset.range n,
      |panel i - (primitive (edge (i + 1)) - primitive (edge i))| ≤
        |edge (i + 1) - edge i| * perWidth)
    (ha : |primitive (edge 0) - primitive a| ≤ endErrorA)
    (hb : |primitive (edge n) - primitive b| ≤ endErrorB) :
    |(∑ i ∈ Finset.range n, panel i) - (primitive b - primitive a)| ≤
      (∑ i ∈ Finset.range n, |edge (i + 1) - edge i|) * perWidth + endErrorB + endErrorA := by
  have hsum : |∑ i ∈ Finset.range n,
      (panel i - (primitive (edge (i + 1)) - primitive (edge i)))| ≤
      (∑ i ∈ Finset.range n, |edge (i + 1) - edge i|) * perWidth := by
    rw [Finset.sum_mul]
    exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum hpanel)
  rw [Finset.sum_sub_distrib, signedPanels] at hsum
  have eq : (∑ i ∈ Finset.range n, panel i) - (primitive b - primitive a) =
      ((∑ i ∈ Finset.range n, panel i) - (primitive (edge n) - primitive (edge 0))) +
        (primitive (edge n) - primitive b) - (primitive (edge 0) - primitive a) := by ring
  rw [eq]
  exact (abs_sub _ _).trans (add_le_add ((abs_add_le ..).trans (add_le_add hsum hb)) ha)

/-- In the constant-conductance cell the primal integral is smooth through
    equal endpoints, even when evaluated by a sign and two sorted limits. -/
theorem orderedContact (boundary temperature conductance : ℝ) :
    (if boundary ≤ temperature then 1 else -1) *
        (max boundary temperature - min boundary temperature) * conductance =
      (temperature-boundary) * conductance := by
  by_cases h : boundary ≤ temperature
  · simp [h]
  · rw [ite_eq_right h, max_eq_left (le_of_not_ge h), min_eq_right (le_of_not_ge h)]
    ring

/-- The balanced JAX tie rule assigns both limits the same tangent. With
    zero width, the derivative of the sampled integrand also drops out. -/
theorem balancedContactTangent (boundaryRate temperatureRate integral integralRate : ℝ) :
    ((boundaryRate+temperatureRate)/2 - (boundaryRate+temperatureRate)/2) * integral +
      0 * integralRate = 0 := by simp

/-- At the tie the exact signed flux has the conductance as its derivative. -/
theorem contactDerivativeAtTie (boundary conductance : ℝ) :
    HasDerivAt (fun t : ℝ => (if boundary ≤ t then 1 else -1) *
      (max boundary t - min boundary t) * conductance) conductance boundary := by
  simp_rw [orderedContact]
  simpa using (((hasDerivAt_id boundary).sub_const boundary).mul_const conductance)

end CVTL.OUFloatingKernels
