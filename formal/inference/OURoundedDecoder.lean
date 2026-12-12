import OUClippedNewton

namespace CVTL.OUDecoder
open Set

/-- Subtracting the actual stored initial energy removes the common prefix.
    The remaining mass mismatch affects only the energy increment. -/
theorem rebasedSpecificTarget (h initial p q mRuntime mExact : ℝ)
    (hRuntime : mRuntime ≠ 0) (hExact : mExact ≠ 0) :
    h / mRuntime - p - (q + (h-initial) / mExact) =
      (initial / mRuntime - (p + q)) + (h-initial) * (1/mRuntime - 1/mExact) := by
  field_simp [hRuntime, hExact]
  ring

/-- Error measured in the residual, evaluated derivative and unprojected update. -/
theorem roundedClippedStep {F c : ℝ → ℝ} {a b x y L m r D v ε δ η : ℝ}
    (hx : x ∈ Icc a b) (hy : y ∈ Icc a b)
    (derivative : ∀ t ∈ Icc a b, HasDerivAt F (c t) t)
    (lip : ∀ t ∈ Icc a b, |c t-c x| ≤ L*|t-x|)
    (floor : m ≤ c x) (positive : 0 < m-δ)
    (res : |r-(F x-F y)| ≤ ε) (slope : |D-c x| ≤ δ)
    (roundoff : |v-(x-r/D)| ≤ η) :
    |(projIcc a b (le_trans hx.1 hx.2) v : ℝ)-y| ≤
      (L*|x-y|^2/2 + δ*|x-y| + ε)/(m-δ) + η := by
  have lower : m-δ ≤ D := by linarith [(abs_le.mp slope).1]
  have dp := positive.trans_le lower
  have taylor := linearRemainder hx hy derivative lip
  rw [← sq_abs, abs_sub_comm y x] at taylor
  have denomError : |(D-c x)*(x-y)| ≤ δ*|x-y| := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right slope (abs_nonneg _)
  have numerator : |(x-y)*D-r| ≤ L*|x-y|^2/2 + δ*|x-y| + ε := by
    rw [show (x-y)*D-r = (F y-F x-c x*(y-x)) + (D-c x)*(x-y) - (r-(F x-F y)) by ring]
    exact (abs_sub _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add taylor denomError)) res)
  have exactStep : |x-r/D-y| ≤ (L*|x-y|^2/2 + δ*|x-y| + ε)/(m-δ) := by
    rw [show x-r/D-y = ((x-y)*D-r)/D by field_simp; ring, abs_div, abs_of_pos dp]
    exact div_le_div₀ ((abs_nonneg _).trans numerator) numerator positive lower
  have clip := (LipschitzWith.projIcc (le_trans hx.1 hx.2)).dist_le_mul v y
  simp only [Subtype.dist_eq, projIcc_of_mem _ hy, Real.dist_eq, NNReal.coe_one, one_mul] at clip
  exact clip.trans ((abs_sub_le v (x-r/D) y).trans ((add_le_add roundoff exactStep).trans_eq (add_comm _ _)))

/-- Propagate explicit outward bounds through the four computed updates. -/
theorem roundedProjectedFour {F c : ℝ → ℝ} {a b y L m ε δ η : ℝ}
    (x r D v budget : ℕ → ℝ) (ab : a ≤ b) (hy : y ∈ Icc a b)
    (initial : x 0 ∈ Icc a b) (start : |x 0-y| ≤ budget 0)
    (derivative : ∀ t ∈ Icc a b, HasDerivAt F (c t) t)
    (lip : ∀ t ∈ Icc a b, ∀ u ∈ Icc a b, |c t-c u| ≤ L*|t-u|)
    (floor : ∀ t ∈ Icc a b, m ≤ c t) (positive : 0 < m-δ) (Lnn : 0 ≤ L)
    (res : ∀ i < 4, |r i-(F (x i)-F y)| ≤ ε)
    (slope : ∀ i < 4, |D i-c (x i)| ≤ δ)
    (roundoff : ∀ i < 4, |v i-(x i-r i/D i)| ≤ η)
    (update : ∀ i < 4, x (i+1) = (projIcc a b ab (v i) : ℝ))
    (bounds : ∀ i < 4, (L*(budget i)^2/2 + δ*budget i + ε)/(m-δ) + η ≤ budget (i+1)) :
    |x 4-y| ≤ budget 4 := by
  have inside (i : ℕ) (hi : i ≤ 4) : x i ∈ Icc a b := by
    cases i with
    | zero => exact initial
    | succ i =>
      rw [update i (by omega)]
      exact Subtype.property _
  have error (i : ℕ) (hi : i ≤ 4) : |x i-y| ≤ budget i := by
    induction i with
    | zero => exact start
    | succ i ih =>
      have lt : i < 4 := by omega
      have hx := inside i lt.le
      have h := roundedClippedStep hx hy derivative (fun t ht => lip t ht (x i) hx)
        (floor _ hx) positive (res i lt) (slope i lt) (roundoff i lt)
      rw [update i lt]
      apply h.trans (le_trans ?_ (bounds i lt))
      have bound := ih lt.le
      have δnn := (abs_nonneg _).trans (slope i lt)
      gcongr
  exact error 4 le_rfl

/-- Four outward radii for the local decoder, conditional on the absolute
    source-operation budgets in `roundedLocalBudgetStep`. -/
noncomputable def roundedLocalBudget : ℕ → ℝ
  | 0 => 0.035
  | 1 => 0.000313
  | 2 => 0.000000025
  | 3 => 0.000000000000028
  | _ => 0.000000000000028

theorem roundedLocalBudgetStep (i : ℕ) (hi : i < 4) :
    (0.195555 * (roundedLocalBudget i)^2 / 2 +
      0.000000000000009 * roundedLocalBudget i + 0.000000000000010) /
      (0.383397-0.000000000000009) + 0.0000000000000012 ≤
    roundedLocalBudget (i+1) := by
  interval_cases i <;> norm_num [roundedLocalBudget]

end CVTL.OUDecoder
