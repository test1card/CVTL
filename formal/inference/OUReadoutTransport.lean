import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Tactic

namespace CVTL.OUReadoutTransport

private theorem upperChord {f d : ℝ → ℝ} {a b K t : ℝ} (hab : a ≤ b)
    (ht : t ∈ Set.Icc (0 : ℝ) 1) (hc : ContinuousOn f (Set.Icc a b))
    (hd : ∀ x ∈ Set.Ioo a b, HasDerivAt f (d x) x)
    (hs : ∀ x ∈ Set.Ioo a b, ∀ y ∈ Set.Ioo a b, x ≤ y → d x - d y ≤ K*(y-x)) :
    f ((1-t)*a+t*b) - ((1-t)*f a+t*f b) ≤ K*t*(1-t)*(b-a)^2/2 := by
  let g := fun x : ℝ => f x + K * x^2 / 2
  have hg (x) (hx : x ∈ Set.Ioo a b) : HasDerivAt g (d x + K*x) x := by
    convert (hd x hx).add ((((hasDerivAt_id x).pow 2).const_mul K).div_const 2) using 1 <;>
      dsimp [g] <;> first | rfl | ring
  have hconv : ConvexOn ℝ (Set.Icc a b) g := by
    apply MonotoneOn.convexOn_of_deriv (convex_Icc a b)
    · exact hc.add (by fun_prop)
    · rw [interior_Icc]
      exact fun x hx => (hg x hx).differentiableAt.differentiableWithinAt
    · rw [interior_Icc]
      intro x hx y hy hxy
      rw [(hg x hx).deriv, (hg y hy).deriv]
      linarith [hs x hx y hy hxy]
  have h := hconv.2 (Set.left_mem_Icc.mpr hab) (Set.right_mem_Icc.mpr hab)
    (sub_nonneg.mpr ht.2) ht.1 (sub_add_cancel 1 t)
  simp only [smul_eq_mul, g] at h
  linarith

/-- Uniform error of an affine chord on one cell, assuming a K-Lipschitz derivative
only in the open cell and continuity up to both endpoints. -/
theorem affineChordError {f d : ℝ → ℝ} {a b K t : ℝ} (hab : a ≤ b) (hK : 0 ≤ K)
    (ht : t ∈ Set.Icc (0 : ℝ) 1) (hc : ContinuousOn f (Set.Icc a b))
    (hd : ∀ x ∈ Set.Ioo a b, HasDerivAt f (d x) x)
    (hs : ∀ x ∈ Set.Ioo a b, ∀ y ∈ Set.Ioo a b, |d x - d y| ≤ K*|x-y|) :
    |f ((1-t)*a+t*b) - ((1-t)*f a+t*f b)| ≤ K*(b-a)^2/8 := by
  have hxy (x) (hx : x ∈ Set.Ioo a b) (y) (hy : y ∈ Set.Ioo a b) (hle : x ≤ y) :
      |d x - d y| ≤ K*(y-x) := by
    simpa [abs_of_nonpos (sub_nonpos.mpr hle)] using hs x hx y hy
  have hi := upperChord hab ht hc hd (fun x hx y hy hle => (abs_le.mp (hxy x hx y hy hle)).2)
  have lo := upperChord (K := K) (f := fun x => -f x) (d := fun x => -d x) hab ht hc.neg
    (fun x hx => (hd x hx).neg) (fun x hx y hy hle => by linarith [(abs_le.mp (hxy x hx y hy hle)).1])
  have hm : K*t*(1-t)*(b-a)^2/2 ≤ K*(b-a)^2/8 := by
    nlinarith [mul_nonneg (mul_nonneg hK (sq_nonneg (b-a))) (sq_nonneg (t-1/2))]
  exact abs_le.mpr ⟨by linarith, hi.trans hm⟩

/-- Include the error of the two supplied archive values in the chord bound. -/
theorem affineArchiveError {f d : ℝ → ℝ} {a b K t u v ε : ℝ} (hab : a ≤ b) (hK : 0 ≤ K)
    (ht : t ∈ Set.Icc (0 : ℝ) 1) (hc : ContinuousOn f (Set.Icc a b))
    (hd : ∀ x ∈ Set.Ioo a b, HasDerivAt f (d x) x)
    (hs : ∀ x ∈ Set.Ioo a b, ∀ y ∈ Set.Ioo a b, |d x - d y| ≤ K*|x-y|)
    (ha : |f a - u| ≤ ε) (hb : |f b - v| ≤ ε) :
    |f ((1-t)*a+t*b) - ((1-t)*u+t*v)| ≤ K*(b-a)^2/8 + ε := by
  have chord := affineChordError hab hK ht hc hd hs
  have combine : |(1-t)*f a+t*f b - ((1-t)*u+t*v)| ≤ ε := by
    rw [show (1-t)*f a+t*f b - ((1-t)*u+t*v) = (1-t)*(f a-u)+t*(f b-v) by ring]
    calc
      _ ≤ |(1-t)*(f a-u)| + |t*(f b-v)| := abs_add_le _ _
      _ ≤ (1-t)*ε+t*ε := by
        rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.mpr ht.2), abs_of_nonneg ht.1]
        exact add_le_add (mul_le_mul_of_nonneg_left ha (sub_nonneg.mpr ht.2))
          (mul_le_mul_of_nonneg_left hb ht.1)
      _ = ε := by ring
  exact (abs_sub_le _ ((1-t)*f a+t*f b) _).trans (add_le_add chord combine)

/-- Sufficient budgets for the FORM-07 refined chord, in kelvins and watts. -/
theorem refinedChordBudgets {h : ℝ} (h0 : 0 ≤ h) (hh : h ≤ 293/62500) :
    (3/5)*h^2/8 + 35/10^8 ≤ 2/10^6 ∧ (1/5)*h^2/8 + 45/10^8 ≤ 1/10^6 := by
  have hh2 := pow_le_pow_left₀ h0 hh 2
  constructor <;> linarith

end CVTL.OUReadoutTransport
