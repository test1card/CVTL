import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

namespace CVTL.OUPrecision
open MeasureTheory Set Real

/-- Gamma(shape,rate) prior density on the integration domain (0,∞). -/
noncomputable def precisionPrior (a : ℕ) (b x : ℝ) : ℝ :=
  b ^ a / Gamma (a : ℝ) * x ^ (a - 1) * exp (-(b*x))

/-- Six Gaussian residuals with quadratic form Q and model-specific prefactor c. -/
noncomputable def likelihoodSix (c Q x : ℝ) : ℝ :=
  c * x ^ 3 * exp (-(Q/2*x))

theorem marginal_six (a : ℕ) (ha : 0 < a) {b Q : ℝ} (hb : 0 < b) (hQ : 0 ≤ Q)
    (c : ℝ) :
    (∫ x in Ioi 0, precisionPrior a b x * likelihoodSix c Q x) =
      c * (b^a / Gamma (a : ℝ) * Gamma ((a : ℝ)+3)) / (b+Q/2)^(a+3) := by
  have hr : 0 < b + Q/2 := by linarith
  have hs : 0 < (a : ℝ)+3 := by positivity
  have hxpow (x : ℝ) :
      x^(a-1) * x^3 = x^(((a : ℝ)+3)-1) := by
    rw [← pow_add, ← rpow_natCast]
    congr 1
    rw [Nat.cast_add, Nat.cast_sub (by omega : 1 ≤ a)]
    push_cast
    ring
  calc
    _ = ∫ x in Ioi 0, (c * (b^a/Gamma (a : ℝ))) *
        (x^(((a : ℝ)+3)-1) * exp (-((b+Q/2)*x))) := by
      apply setIntegral_congr_fun measurableSet_Ioi
      intro x _
      dsimp only
      rw [← hxpow, show -((b+Q/2)*x) = -(b*x) + -(Q/2*x) by ring, exp_add]
      unfold precisionPrior likelihoodSix
      ring
    _ = _ := by
      rw [integral_const_mul, integral_rpow_mul_exp_neg_mul_Ioi hs hr,
        show (a : ℝ)+3 = ((a+3 : ℕ) : ℝ) by push_cast; ring, rpow_natCast, one_div_pow]
      push_cast
      ring

/-- The determinant and other schedule-specific constants cancel between two
thermal parameters evaluated on the same six-row schedule. -/
theorem marginal_six_ratio (a : ℕ) (ha : 0 < a) {b c Q₁ Q₂ : ℝ} (hb : 0 < b)
    (hc : 0 < c) (h₁ : 0 ≤ Q₁) (h₂ : 0 ≤ Q₂) :
    (∫ x in Ioi 0, precisionPrior a b x * likelihoodSix c Q₁ x) /
      (∫ x in Ioi 0, precisionPrior a b x * likelihoodSix c Q₂ x) =
        ((b + Q₂/2) / (b + Q₁/2)) ^ (a+3) := by
  rw [marginal_six a ha hb h₁, marginal_six a ha hb h₂, div_pow]
  have hK : 0 < c * (b^a / Gamma (a : ℝ) * Gamma ((a : ℝ)+3)) := by positivity
  have hr₁ : 0 < b + Q₁/2 := by linarith
  have hr₂ : 0 < b + Q₂/2 := by linarith
  generalize h : c * (b ^ a / Gamma (a : ℝ) * Gamma ((a : ℝ)+3)) = k at *
  field_simp [hK.ne', hr₁.ne', hr₂.ne']

private theorem gammaFive_integrable {r : ℝ} (hr : 0 < r) :
    IntegrableOn (fun x : ℝ => x^4 * exp (-(r*x))) (Ioi 0) := by
  simpa [rpow_one, neg_mul] using integrableOn_rpow_mul_exp_neg_mul_rpow
    (by norm_num : (-1 : ℝ) < (4 : ℕ)) (by norm_num : (0 : ℝ) < 1) hr

private theorem gammaFour : Gamma 5 = 24 := by
  norm_num [show (5 : ℝ) = (4 : ℕ) + 1 by norm_num, Gamma_nat_eq_factorial, Nat.factorial]

theorem gammaFive_lower {r l : ℝ} (hr : 0 < r) (hl : 0 ≤ l) :
    (∫ x in Ioc 0 l, precisionPrior 5 r x) ≤ (r*l)^5/120 := by
  have hm : (∫ x in Ioc 0 l, x^4 * exp (-(r*x))) ≤ ∫ x in Ioc 0 l, x^4 := setIntegral_mono_on ((gammaFive_integrable hr).mono_set Ioc_subset_Ioi_self)
    (g := fun x : ℝ => x^4) ((continuous_pow 4).integrableOn_Icc.mono_set Ioc_subset_Icc_self)
    measurableSet_Ioc (fun x hx => by
      exact mul_le_of_le_one_right (by positivity)
        (exp_le_one_iff.mpr (neg_nonpos.mpr (mul_nonneg hr.le hx.1.le))))
  have hp : (∫ x in Ioc 0 l, x^4) = l^5/5 := by
    rw [← intervalIntegral.integral_of_le hl, integral_pow]
    norm_num
  simp only [precisionPrior, Nat.reduceSub, Nat.cast_ofNat, gammaFour, mul_assoc,
    integral_const_mul]
  rw [hp] at hm
  calc
    _ ≤ (r^5/24)*(l^5/5) := mul_le_mul_of_nonneg_left hm (by positivity)
    _ = _ := by ring

theorem gammaFive_upper {r u : ℝ} (hr : 0 < r) (hu : 0 ≤ u) :
    (∫ x in Ioi u, precisionPrior 5 r x) ≤ 32 * exp (-(r*u/2)) := by
  have hsub : Ioi u ⊆ Ioi 0 := Ioi_subset_Ioi hu
  have half : 0 < r/2 := by positivity
  let f := fun x : ℝ => x^4 * exp (-(r/2*x))
  let C := exp (-(r*u/2))
  have hi : IntegrableOn f (Ioi 0) := gammaFive_integrable half
  have hpoint : (∫ x in Ioi u, x^4 * exp (-(r*x))) ≤ ∫ x in Ioi u, C * f x := by
    apply setIntegral_mono_on ((gammaFive_integrable hr).mono_set hsub)
      ((hi.mono_set hsub).const_mul C) measurableSet_Ioi
    intro x hx
    dsimp [C,f]
    rw [mul_left_comm, ← exp_add]
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    apply exp_le_exp.mpr
    nlinarith [mul_nonneg hr.le (sub_nonneg.mpr (le_of_lt hx))]
  have hmono : (∫ x in Ioi u, f x) ≤ ∫ x in Ioi 0, f x :=
    setIntegral_mono_set hi (Filter.Eventually.of_forall (fun x => by dsimp [f]; positivity))
      hsub.eventuallySubset
  have hfull : (∫ x in Ioi 0, f x) = (1/(r/2))^5 * 24 := by
    have H := integral_rpow_mul_exp_neg_mul_Ioi (by norm_num : 0 < (5 : ℝ)) half
    norm_num [f, gammaFour] at H ⊢
    exact H
  rw [integral_const_mul] at hpoint
  rw [hfull] at hmono
  simp only [precisionPrior, Nat.reduceSub, Nat.cast_ofNat, gammaFour, mul_assoc,
    integral_const_mul]
  calc
    _ ≤ r^5/24 * (C * ((1/(r/2))^5 * 24)) :=
      mul_le_mul_of_nonneg_left (hpoint.trans (mul_le_mul_of_nonneg_left hmono (exp_pos _).le))
        (by positivity)
    _ = _ := by dsimp [C]; field_simp; ring

/-- Uniform conditional mass in the two discarded tails for rates in [2,R]. -/
theorem gammaFive_guard_tails {r R l u : ℝ} (hmin : 2 ≤ r) (hmax : r ≤ R)
    (hl : 0 ≤ l) (hu : 0 ≤ u) :
    (∫ x in Ioc 0 l, precisionPrior 5 r x) + (∫ x in Ioi u, precisionPrior 5 r x)
      ≤ (R*l)^5/120 + 32*exp (-u) := by
  have hr : 0 < r := by linarith
  apply add_le_add
  · apply (gammaFive_lower hr hl).trans
    gcongr
  · apply (gammaFive_upper hr hu).trans
    gcongr
    nlinarith [mul_nonneg (sub_nonneg.mpr hmin) hu]

/-- For prior shape two, the conditional precision law has shape five. -/
theorem joint_as_conditional_five {b Q : ℝ} (hb : 0 < b) (hQ : 0 ≤ Q) (c x : ℝ) :
    precisionPrior 2 b x * likelihoodSix c Q x =
      (∫ y in Ioi 0, precisionPrior 2 b y * likelihoodSix c Q y) *
      precisionPrior 5 (b + Q/2) x := by
  rw [marginal_six 2 (by decide) hb hQ]
  have hr : 0 < b + Q/2 := by linarith
  simp only [precisionPrior, likelihoodSix, Nat.reduceSub, Nat.reduceAdd, Nat.cast_ofNat,
    pow_one, show (2 : ℝ)+3 = 5 by norm_num, gammaFour]
  rw [show -((b+Q/2)*x) = -(b*x) + -(Q/2*x) by ring, exp_add]
  field_simp [hr.ne']

end CVTL.OUPrecision
