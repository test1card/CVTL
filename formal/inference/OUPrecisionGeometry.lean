import Mathlib.Algebra.QuadraticDiscriminant
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace CVTL.OUContinuousBounds

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Every solution of a covariance system obeys the inverse quadratic bound
from its white-noise standard deviation floor. -/
theorem inverseQuadraticWhiteFloor {K : E → E} {σ : ℝ} (hσ : 0 < σ)
    (floorBound : ∀ w, σ^2 * ‖w‖^2 ≤ ⟪w, K w⟫_ℝ)
    {v w : E} (solve : K w = v) :
    0 ≤ ⟪v, w⟫_ℝ ∧ Real.sqrt ⟪v, w⟫_ℝ ≤ ‖v‖ / σ := by
  have hl := floorBound w
  rw [solve, real_inner_comm v w] at hl
  have hu := real_inner_le_norm v w
  refine ⟨le_trans (by positivity) hl, Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩⟩
  have hnorm : σ^2 * ‖w‖ ≤ ‖v‖ := by
    rcases (norm_nonneg w).eq_or_lt with hz | hp
    · simp [← hz]
    · apply (le_of_mul_le_mul_right ?_ hp)
      nlinarith only [hl, hu]
  rw [div_pow, le_div_iff₀ (sq_pos_of_pos hσ)]
  nlinarith only [mul_le_mul_of_nonneg_right hu (sq_nonneg σ),
    mul_le_mul_of_nonneg_right hnorm (norm_nonneg v)]

/-- A forecast perturbation with precision norm ≤ d changes the Gaussian
quadratic by at most d (2M+d) on a residual with precision norm ≤ M. -/
theorem whitenedQuadraticForecast (A : E →L[ℝ] E)
    (psd : ∀ z, 0 ≤ ⟪z, A z⟫_ℝ) (x e : E) {M d : ℝ}
    (hx : Real.sqrt ⟪x, A x⟫_ℝ ≤ M) (he : Real.sqrt ⟪e, A e⟫_ℝ ≤ d) :
    |⟪x+e, A (x+e)⟫_ℝ - ⟪x, A x⟫_ℝ| ≤ d*(2*M+d) := by
  obtain ⟨hM, hx'⟩ := Real.sqrt_le_iff.mp hx
  obtain ⟨hd, he'⟩ := Real.sqrt_le_iff.mp he
  let b := ⟪e, A x⟫_ℝ + ⟪x, A e⟫_ℝ
  have line (t : ℝ) : 0 ≤ ⟪e, A e⟫_ℝ * (t*t) + b*t + ⟪x, A x⟫_ℝ := by
    have := psd (x + t • e)
    simp only [map_add, map_smul, inner_add_left, inner_add_right, real_inner_smul_left,
      real_inner_smul_right] at this
    dsimp [b]
    linarith only [this]
  have hc := discrim_le_zero line
  unfold discrim at hc
  have hp := mul_le_mul he' hx' (psd x) (sq_nonneg d)
  have hc' : b^2 ≤ (2*M*d)^2 := by nlinarith only [hc, hp]
  have hb := abs_le_of_sq_le_sq' hc' (by positivity)
  simp only [map_add, inner_add_left, inner_add_right]
  dsimp [b] at hb
  rw [abs_le]
  constructor <;> nlinarith only [hb.1, hb.2, psd e, he', sq_nonneg d]

end CVTL.OUContinuousBounds
