import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Linarith

/-! Target standard deviations for the prior-standardized information operator
`I + AᵀA`, with A the observation Jacobian whitened by the noise law. -/

namespace CVTL.OEDTargetSensitivity

open scoped InnerProductSpace

variable {E F : Type*} [NormedAddCommGroup E] [NormedAddCommGroup F]

noncomputable def designNorm (a : E → F) (x : E) : ℝ :=
  √(‖x‖^2 + ‖a x‖^2)

private theorem designNorm_nonneg (a : E → F) (x : E) :
    0 ≤ designNorm a x := Real.sqrt_nonneg _

theorem norm_le_designNorm (a : E → F) (x : E) : ‖x‖ ≤ designNorm a x :=
  Real.le_sqrt_of_sq_le (le_add_of_nonneg_right (sq_nonneg _))

private theorem designNorm_sq (a : E → F) (x : E) :
    designNorm a x ^ 2 = ‖x‖^2 + ‖a x‖^2 :=
  Real.sq_sqrt (by positivity)

private theorem designNorm_pos (a : E → F) {x : E} (hx : x ≠ 0) :
    0 < designNorm a x :=
  Real.sqrt_pos.2 (add_pos_of_pos_of_nonneg (sq_pos_of_pos (norm_pos_iff.mpr hx))
    (sq_nonneg _))

/-- A standard deviation is the sharp dual bound in the augmented design norm.
The extremal direction is supplied by the normal equation. -/
def IsTargetSD (a : E → F) (g : E → ℝ) (sd : ℝ) : Prop :=
  0 ≤ sd ∧ (∀ x, |g x| ≤ sd * designNorm a x) ∧
    ∃ x, 0 < designNorm a x ∧ |g x| = sd * designNorm a x

private theorem designNorm_change (a b : E → F) (x : E) :
    designNorm b x ≤ designNorm a x + ‖b x - a x‖ := by
  have ha : ‖a x‖ ≤ designNorm a x := Real.le_sqrt_of_sq_le (by nlinarith)
  have hb : ‖b x‖ ≤ ‖a x‖ + ‖b x - a x‖ := by
    calc
      ‖b x‖ = ‖a x + (b x - a x)‖ := by rw [add_comm, sub_add_cancel]
      _ ≤ _ := norm_add_le _ _
  apply le_of_sq_le_sq _ (add_nonneg (designNorm_nonneg a x) (norm_nonneg _))
  rw [designNorm_sq b]
  have hb2 := pow_le_pow_left₀ (norm_nonneg _) hb 2
  nlinarith only [hb2, designNorm_sq a x,
    mul_nonneg (sub_nonneg.mpr ha) (norm_nonneg (b x - a x))]

/-- The normal equation `(I + AᵀA)u = g` identifies the sharp standard
deviation as the augmented norm of u. Its square is `gᵀu`. -/
theorem normalEquation [InnerProductSpace ℝ E] [InnerProductSpace ℝ F] [Nontrivial E]
    {a : E → F} (a0 : a 0 = 0) {g : E → ℝ} (u : E)
    (normal : ∀ x, g x = ⟪u, x⟫_ℝ + ⟪a u, a x⟫_ℝ) :
    IsTargetSD a g (designNorm a u) ∧ designNorm a u ^ 2 = g u := by
  have own : designNorm a u ^ 2 = g u := by
    rw [designNorm_sq, normal, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq]
  refine ⟨⟨designNorm_nonneg a u, ?_, ?_⟩, own⟩
  · intro x
    calc
      |g x| ≤ ‖u‖ * ‖x‖ + ‖a u‖ * ‖a x‖ := by
        rw [normal]
        exact (abs_add_le _ _).trans
          (add_le_add (abs_real_inner_le_norm _ _) (abs_real_inner_le_norm _ _))
      _ ≤ designNorm a u * designNorm a x := by
        apply le_of_sq_le_sq _
          (mul_nonneg (designNorm_nonneg a u) (designNorm_nonneg a x))
        rw [mul_pow, designNorm_sq a u, designNorm_sq a x]
        nlinarith only [sq_nonneg (‖u‖ * ‖a x‖ - ‖a u‖ * ‖x‖)]
  · by_cases h : u = 0
    · subst u
      obtain ⟨x, hx⟩ := exists_ne (0 : E)
      refine ⟨x, designNorm_pos a hx, ?_⟩
      simp [normal, a0, designNorm]
    · exact ⟨u, designNorm_pos a h, by
        rw [← own, abs_of_nonneg (sq_nonneg _), pow_two]⟩

/-- One changed column perturbs both the observation Jacobian and the target
gradient. `c` bounds that coordinate in the dual design norm. It can be
computed by the same normal equation, or replaced by the universal bound 1. -/
theorem oneColumn {a b : E → F} {g h coord : E → ℝ} {s t e d c : ℝ}
    (base : IsTargetSD a g s) (changed : IsTargetSD b h t)
    (he : 0 ≤ e) (hd : 0 ≤ d) (hc : 0 ≤ c) (small : e*c < 1)
    (column : ∀ x, |coord x| ≤ c * designNorm a x)
    (obs : ∀ x, ‖b x - a x‖ ≤ e * |coord x|)
    (target : ∀ x, |h x - g x| ≤ d * |coord x|) :
    max 0 ((s - d*c) / (1 + e*c)) ≤ t ∧ t ≤ (s + d*c) / (1 - e*c) := by
  have radius (x : E) : ‖b x - a x‖ ≤ (e*c) * designNorm a x := by
    calc
      _ ≤ e * |coord x| := obs x
      _ ≤ _ := by rw [mul_assoc]; exact mul_le_mul_of_nonneg_left (column x) he
  have differences (x : E) : |h x - g x| ≤ (d*c) * designNorm a x := by
    calc
      _ ≤ d * |coord x| := target x
      _ ≤ _ := by rw [mul_assoc]; exact mul_le_mul_of_nonneg_left (column x) hd
  have up (x : E) : designNorm b x ≤ (1 + e*c) * designNorm a x := by
    linarith only [designNorm_change a b x, radius x]
  have low (x : E) : (1 - e*c) * designNorm a x ≤ designNorm b x := by
    have hh := designNorm_change b a x
    rw [norm_sub_rev] at hh
    linarith only [hh, radius x]
  have forward (x : E) : |h x| ≤ (s + d*c) * designNorm a x := by
    have tri := abs_sub_le (h x) (g x) 0
    simp only [sub_zero] at tri
    linarith only [tri, differences x, base.2.1 x]
  have reverse (x : E) : |g x| ≤ (t * (1 + e*c) + d*c) * designNorm a x := by
    have tri := abs_sub_le (g x) (h x) 0
    simp only [sub_zero] at tri
    rw [abs_sub_comm] at tri
    linarith only [tri, differences x, changed.2.1 x,
      mul_le_mul_of_nonneg_left (up x) changed.1]
  constructor
  · refine max_le changed.1 ((div_le_iff₀ (by nlinarith [mul_nonneg he hc])).mpr ?_)
    obtain ⟨x, pos, exactS⟩ := base.2.2
    have h := reverse x
    rw [exactS] at h
    linarith only [le_of_mul_le_mul_right h pos]
  · apply (le_div_iff₀ (sub_pos.mpr small)).mpr
    obtain ⟨x, pos, exactT⟩ := changed.2.2
    have posA : 0 < designNorm a x := by
      have hh := up x
      by_contra! h
      linarith only [hh, pos, mul_nonpos_of_nonneg_of_nonpos
        (by nlinarith [mul_nonneg he hc] : 0 ≤ 1 + e*c) h]
    have hh := (mul_le_mul_of_nonneg_left (low x) changed.1).trans
      (exactT ▸ forward x)
    exact le_of_mul_le_mul_right (by simpa only [mul_assoc] using hh) posA

end CVTL.OEDTargetSensitivity
