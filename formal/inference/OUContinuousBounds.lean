import PosteriorOdds
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-! A uniform forecast error can be propagated through an exact Gaussian
quadratic and the marginal obtained after integrating continuous precision. -/

namespace CVTL.OUContinuousBounds

open MeasureTheory
open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Perturbing the residual by at most d in Euclidean norm changes the
quadratic by at most ‖A‖ d (2M+d) when the original residual norm is ≤ M.
For a covariance with white variance floor w, take A=K⁻¹ and ‖A‖≤1/w. -/
theorem quadraticForecast (A : E →L[ℝ] E) (x y : E) {M d : ℝ}
    (hx : ‖x‖ ≤ M) (hchange : ‖y - x‖ ≤ d) :
    |⟪y, A y⟫_ℝ - ⟪x, A x⟫_ℝ| ≤ ‖A‖ * d * (2*M + d) := by
  have hy : ‖y‖ ≤ ‖x‖ + ‖y - x‖ := by
    calc
      ‖y‖ = ‖x + (y - x)‖ := by rw [add_comm, sub_add_cancel]
      _ ≤ _ := norm_add_le _ _
  have M0 := (norm_nonneg x).trans hx
  have d0 := (norm_nonneg (y-x)).trans hchange
  rw [show ⟪y, A y⟫_ℝ - ⟪x, A x⟫_ℝ =
      ⟪y-x, A y⟫_ℝ + ⟪x, A (y-x)⟫_ℝ by
    rw [A.map_sub, inner_sub_left, inner_sub_right]
    ring]
  calc
    _ ≤ ‖y-x‖ * ‖A y‖ + ‖x‖ * ‖A (y-x)‖ :=
      (abs_add_le _ _).trans
        (add_le_add (abs_real_inner_le_norm _ _) (abs_real_inner_le_norm _ _))
    _ ≤ ‖y-x‖ * (‖A‖ * ‖y‖) + ‖x‖ * (‖A‖ * ‖y-x‖) :=
      add_le_add (mul_le_mul_of_nonneg_left (A.le_opNorm y) (norm_nonneg _))
        (mul_le_mul_of_nonneg_left (A.le_opNorm (y-x)) (norm_nonneg _))
    _ = ‖A‖ * ‖y-x‖ * (‖y‖ + ‖x‖) := by ring
    _ ≤ ‖A‖ * d * (2*M+d) := by
      refine mul_le_mul ?_ (by linarith) (by positivity) (mul_nonneg (norm_nonneg A) d0)
      exact mul_le_mul_of_nonneg_left hchange (norm_nonneg A)

/-- For affine residuals and a fixed precision operator the Gamma posterior
rate is quadratic. Endpoints and the midpoint determine its coefficients. -/
theorem reconstructAffineRate (A : E →L[ℝ] E) (x v : E) (rate t : ℝ) :
    let f := fun u : ℝ => rate + ⟪x + u • v, A (x + u • v)⟫_ℝ / 2
    let c := 2 * (f 1 + f 0 - 2 * f (1/2))
    f t = f 0 + t * (f 1 - f 0 - c + t*c) := by
  dsimp only
  simp only [map_add, map_smul, inner_add_left, inner_add_right, real_inner_smul_left,
    real_inner_smul_right]
  ring

/-- The pointwise relative weight after marginalizing Gamma precision.
The determinant factors common to the parameter cancel in normalization. -/
noncomputable def marginalRatio (k : ℕ) (rate baseline changed : ℝ) : ℝ :=
  ((rate + baseline / 2) / (rate + changed / 2)) ^ k

/-- The positive Gamma rate floor bounds the effect of a score perturbation
even when the Gaussian noise precision ranges over all positive values. -/
theorem rateRatio (k : ℕ) {rate baseline changed d : ℝ} (positive : 0 < rate)
    (hbase : 0 ≤ baseline) (hchanged : 0 ≤ changed)
    (closeness : |changed - baseline| ≤ d) :
    let m := (1 + d/(2*rate)) ^ k
    1/m ≤ marginalRatio k rate baseline changed ∧ marginalRatio k rate baseline changed ≤ m := by
  dsimp only
  have d0 := (abs_nonneg _).trans closeness
  let r := 1 + d/(2*rate)
  have rate2 : 0 < 2*rate := by positivity
  have r1 : 1 ≤ r := by dsimp [r]; linarith [div_nonneg d0 rate2.le]
  have rpos : 0 < r := by linarith
  have base : 0 < rate + baseline/2 := by linarith
  have other : 0 < rate + changed/2 := by linarith
  have h₁ : rate + baseline/2 ≤ r * (rate + changed/2) := by
    have key := mul_nonneg (div_nonneg d0 rate2.le) (div_nonneg hchanged (by norm_num : (0:ℝ) ≤ 2))
    have split : d / (2*rate) * rate = d/2 := by field_simp
    have diff := (abs_le.mp closeness).1
    dsimp [r]
    nlinarith only [key, split, diff]
  have h₂ : rate + changed/2 ≤ r * (rate + baseline/2) := by
    have key := mul_nonneg (div_nonneg d0 rate2.le) (div_nonneg hbase (by norm_num : (0:ℝ) ≤ 2))
    have split : d / (2*rate) * rate = d/2 := by field_simp
    have diff := (abs_le.mp closeness).2
    dsimp [r]
    nlinarith only [key, split, diff]
  have lo : 1/r ≤ (rate + baseline/2)/(rate + changed/2) := by
    apply (div_le_div_iff₀ rpos other).2
    simpa [mul_comm] using h₂
  have up : (rate + baseline/2)/(rate + changed/2) ≤ r := (div_le_iff₀ other).2 h₁
  constructor
  · simpa only [marginalRatio, one_div_pow, r] using
      pow_le_pow_left₀ (one_div_nonneg.mpr rpos.le) lo k
  · exact pow_le_pow_left₀ (div_nonneg base.le other.le) up k

/-- A uniform error in the integrated Gaussian quadratic gives an event
probability bound for the associated marginal, including flux thresholds. -/
theorem marginalEvent {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (k : ℕ) {rate d : ℝ}
    (positive : 0 < rate) (d0 : 0 ≤ d) {baseline changed : Ω → ℝ}
    (support : ∀ᵐ θ ∂μ, 0 ≤ baseline θ ∧ 0 ≤ changed θ ∧ |changed θ-baseline θ| ≤ d)
    (hr : Integrable (fun θ => marginalRatio k rate (baseline θ) (changed θ)) μ)
    {S : Set Ω} (hs : MeasurableSet S) :
    let r := fun θ => marginalRatio k rate (baseline θ) (changed θ)
    let m := (1+d/(2*rate))^k
    |(∫ θ in S, r θ ∂μ)/(∫ θ, r θ ∂μ) - μ.real S| ≤ (m-1)/(m+1) := by
  dsimp only
  let m := (1+d/(2*rate))^k
  have base : 1 ≤ 1+d/(2*rate) := by linarith [div_nonneg d0 (by positivity : 0 ≤ 2*rate)]
  have m1 : 1 ≤ m := by simpa [m] using pow_le_pow_left₀ zero_le_one base k
  have mpos : 0 < m := by linarith
  have one_m : 1/m ≤ m := (div_le_iff₀ mpos).2 (by nlinarith)
  have lo : ∀ᵐ θ ∂μ, 1/m ≤ marginalRatio k rate (baseline θ) (changed θ) := by
    filter_upwards [support] with θ h
    exact (rateRatio k positive h.1 h.2.1 h.2.2).1
  have hi : ∀ᵐ θ ∂μ, marginalRatio k rate (baseline θ) (changed θ) ≤ m := by
    filter_upwards [support] with θ h
    exact (rateRatio k positive h.1 h.2.1 h.2.2).2
  have bound := PosteriorOdds.posterior_event μ hr (one_div_pos.mpr mpos) one_m lo hi hs
  have root : Real.sqrt (m / (1/m)) = m := by
    rw [one_div, div_inv_eq_mul, ← pow_two, Real.sqrt_sq mpos.le]
  rw [root] at bound
  exact bound

/-- A positive density floor converts a change in CDF mass into a bound
on quantile displacement on the shared conductance support. -/
theorem integratedDensityFloor {w : ℝ → ℝ} {a b m : ℝ}
    (ordered : a ≤ b) (int : IntervalIntegrable w volume a b)
    (floor : ∀ x ∈ Set.Icc a b, m ≤ w x) :
    m*(b-a) ≤ ∫ x in a..b, w x := by
  have lower := intervalIntegral.integral_mono_on ordered
    (intervalIntegrable_const (c := m)) int floor
  simpa only [intervalIntegral.integral_const, smul_eq_mul, mul_comm] using lower

theorem quantileShiftBySlope {before after : ℝ → ℝ} {x y α m ε : ℝ}
    (positive : 0 < m) (q₀ : before x = α) (q₁ : after y = α)
    (contrast : |after y - before y| ≤ ε)
    (riseXY : x ≤ y → m*(y-x) ≤ before y - before x)
    (riseYX : y ≤ x → m*(x-y) ≤ before x - before y) :
    |y-x| ≤ ε/m := by
  apply (le_div_iff₀ positive).mpr
  have diff := abs_le.mp contrast
  rcases le_total x y with h | h
  · rw [abs_of_nonneg (sub_nonneg.mpr h)]
    linarith only [diff.1, q₀, q₁, riseXY h]
  · rw [abs_of_nonpos (sub_nonpos.mpr h)]
    linarith only [diff.2, q₀, q₁, riseYX h]

end CVTL.OUContinuousBounds
