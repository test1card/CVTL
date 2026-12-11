import OUMidpoint
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

namespace CVTL.OUThermalTail

open Filter MeasureTheory Set
open scoped ENNReal Topology

/-- Control the posterior outside the certified forward domain by a likelihood
    ceiling on that tail and a positive-evidence region inside the domain. -/
theorem posteriorTail {α : Type*} [MeasurableSpace α] (prior : Measure α)
    (likelihood : α → ℝ≥0∞) {tail anchor : Set α} {ceiling floor : ℝ≥0∞}
    (tailMeasurable : MeasurableSet tail) (anchorMeasurable : MeasurableSet anchor)
    (tailUpper : ∀ x ∈ tail, likelihood x ≤ ceiling)
    (anchorLower : ∀ x ∈ anchor, floor ≤ likelihood x) :
    (∫⁻ x, likelihood x ∂prior.restrict tail) / (∫⁻ x, likelihood x ∂prior) ≤
      (ceiling * prior tail) / (floor * prior anchor) := by
  have up : (∫⁻ x, likelihood x ∂prior.restrict tail) ≤ ceiling * prior tail := by
    calc
      _ ≤ ∫⁻ _ : α, ceiling ∂prior.restrict tail :=
        lintegral_mono_ae ((ae_restrict_mem tailMeasurable).mono tailUpper)
      _ = _ := by rw [lintegral_const, Measure.restrict_apply MeasurableSet.univ, Set.univ_inter]
  have low : floor * prior anchor ≤ ∫⁻ x, likelihood x ∂prior := by
    calc
      _ = ∫⁻ _ : α, floor ∂prior.restrict anchor := by
        rw [lintegral_const, Measure.restrict_apply MeasurableSet.univ, Set.univ_inter]
      _ ≤ ∫⁻ x, likelihood x ∂prior.restrict anchor :=
        lintegral_mono_ae ((ae_restrict_mem anchorMeasurable).mono anchorLower)
      _ ≤ _ := lintegral_mono' Measure.restrict_le_self le_rfl
  exact (ENNReal.div_le_div_right up _).trans (ENNReal.div_le_div_left low _)

/-- Condition an event on its two unnormalized masses. Bounding its
    complement separately gives more precise results near a high quantile. -/
theorem eventFromMasses {inside outside inLo inHi outLo outHi : ℝ}
    (inNonneg : 0 ≤ inLo) (outNonneg : 0 ≤ outLo)
    (lowerInside : inLo ≤ inside) (upperInside : inside ≤ inHi)
    (lowerOutside : outLo ≤ outside) (upperOutside : outside ≤ outHi)
    (normalization : 0 < inside + outside)
    (lowerDenominator : 0 < inLo + outHi) (upperDenominator : 0 < inHi + outLo) :
    inLo / (inLo + outHi) ≤ inside / (inside + outside) ∧
      inside / (inside + outside) ≤ inHi / (inHi + outLo) := by
  have ip := inNonneg.trans lowerInside
  have op := outNonneg.trans lowerOutside
  constructor
  · apply (div_le_div_iff₀ lowerDenominator normalization).2
    have h := (mul_le_mul_of_nonneg_right lowerInside op).trans
      (mul_le_mul_of_nonneg_left upperOutside ip)
    linarith only [h]
  · apply (div_le_div_iff₀ normalization upperDenominator).2
    have h := (mul_le_mul_of_nonneg_left lowerOutside ip).trans
      (mul_le_mul_of_nonneg_right upperInside op)
    linarith only [h]

noncomputable def gaussian (x : ℝ) : ℝ := Real.exp (-(x^2 / 2))

private theorem gaussianDeriv (x : ℝ) :
    HasDerivAt gaussian (-x * gaussian x) x := by
  have exponent : HasDerivAt (fun t : ℝ => -(t^2/2)) (-x) x := by
    convert ((((hasDerivAt_id x).pow 2).div_const 2).neg) using 1
    · rfl
    · simp only [id_eq]
      ring
  change HasDerivAt (fun t : ℝ => Real.exp (-(t^2/2))) (-x * gaussian x) x
  simpa only [gaussian, mul_comm] using exponent.exp

theorem gaussianCurvature (x : ℝ) :
    iteratedDeriv 2 gaussian x = (x^2 - 1) * gaussian x := by
  have derivative : deriv gaussian = fun t => -t * gaussian t :=
    funext fun t => (gaussianDeriv t).deriv
  rw [show 2 = 1+1 by rfl, iteratedDeriv_succ, iteratedDeriv_one, derivative]
  convert (((hasDerivAt_id x).neg).mul (gaussianDeriv x)).deriv using 1
  · rfl
  · simp only [Pi.neg_apply, id_eq]
    ring

/-- Local midpoint error on a positive half-normal cell. The normalizing
    constant cancels when the same prior is used in numerator and denominator. -/
theorem gaussianCell {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) :
    |(∫ x in a..b, gaussian x) - (b-a)*gaussian ((a+b)/2)| ≤
      max |a^2-1| |b^2-1| * gaussian a * (b-a)^3/24 := by
  apply CVTL.Midpoint.cell_error hab (fun _ _ => by unfold gaussian; fun_prop)
  intro x hx
  have nonneg : 0 ≤ gaussian x := (Real.exp_pos _).le
  rw [gaussianCurvature, abs_mul, abs_of_nonneg nonneg]
  have squareLo := pow_le_pow_left₀ ha hx.1 2
  have squareHi := pow_le_pow_left₀ (ha.trans hx.1) hx.2 2
  have absBound : |x^2-1| ≤ max |a^2-1| |b^2-1| := by
    have left := (abs_le.mp (le_max_left |a^2-1| |b^2-1|)).1
    have right := (abs_le.mp (le_max_right |a^2-1| |b^2-1|)).2
    exact abs_le.mpr ⟨by linarith [squareLo], by linarith [squareHi]⟩
  exact mul_le_mul absBound (Real.exp_le_exp.mpr (by linarith [squareLo]))
    nonneg ((abs_nonneg _).trans (le_max_left _ _))

/-- The first Gaussian moment bounds its one-sided probability tail. -/
theorem gaussianTail {a : ℝ} (ha : 0 < a) :
    (∫ x in Ioi a, gaussian x) ≤ gaussian a / a := by
  have integrable : IntegrableOn (fun x => x * gaussian x) (Ioi a) := by
    apply Integrable.integrableOn
    simpa [gaussian, div_eq_mul_inv, mul_comm, mul_left_comm, mul_assoc] using
      (integrable_mul_exp_neg_mul_sq (b := 1/2) (by norm_num))
  have decay : Tendsto gaussian atTop (𝓝 0) := by
    have rate : Tendsto (fun x : ℝ => x^2/2) atTop atTop := by
      simpa [div_eq_mul_inv, mul_comm] using
        (tendsto_mul_const_atTop_of_pos (by norm_num : (0:ℝ) < (2:ℝ)⁻¹)).2
          (tendsto_pow_atTop (α := ℝ) (n := 2) (by decide))
    exact Real.tendsto_exp_neg_atTop_nhds_zero.comp rate
  have firstMoment : (∫ x in Ioi a, x * gaussian x) = gaussian a := by
    have negativeDecay : Tendsto (-gaussian) atTop (𝓝 0) := by
      change Tendsto (fun x => -gaussian x) atTop (𝓝 0)
      simpa only [neg_zero] using decay.neg
    simpa only [zero_sub, Pi.neg_apply, neg_neg] using
      integral_Ioi_of_hasDerivAt_of_tendsto'
        (f := -gaussian)
        (f' := fun x => x * gaussian x)
        (fun x _ => by simpa only [neg_mul, neg_neg] using (gaussianDeriv x).neg)
        integrable negativeDecay
  have bound : (∫ x in Ioi a, gaussian x) ≤ ∫ x in Ioi a, (1/a) * (x * gaussian x) := by
    apply setIntegral_mono_on _ (integrable.const_mul _) measurableSet_Ioi
    · intro x hx
      have h := mul_le_mul_of_nonneg_right (show 1 ≤ (1/a)*x by
        rw [one_div, inv_mul_eq_div]
        exact (one_le_div ha).2 hx.le) (show 0 ≤ gaussian x from (Real.exp_pos _).le)
      simpa only [one_mul, mul_assoc] using h
    · apply Integrable.integrableOn
      unfold gaussian
      simpa [div_eq_mul_inv, mul_comm] using
        (integrable_exp_neg_mul_sq (b := 1/2) (by norm_num))
  rw [integral_const_mul, firstMoment, one_div, mul_comm, ← div_eq_mul_inv] at bound
  exact bound

noncomputable def logWeight (r : ℝ) := -5 * Real.log (2 + r^2/2)

/-- The log-marginal weight for six residuals and Gamma(2,2) precision is
    globally Lipschitz in the norm of the whitened residual. -/
theorem logWeightLipschitz (x y : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y) :
    |logWeight y - logWeight x| ≤ (5/2) * |y-x| := by
  have derivAt (t : ℝ) : HasDerivAt logWeight (-5 * (t / (2 + t^2/2))) t := by
    unfold logWeight
    have hr : HasDerivAt (fun z : ℝ => 2+z^2/2) t t := by
      convert ((((hasDerivAt_id t).pow 2).div_const 2).const_add 2) using 1
      · rfl
      · simp only [id_eq]
        ring
    exact (hr.log (by positivity)).const_mul _
  simp only [← Real.norm_eq_abs]
  apply (convex_Ici (0 : ℝ)).norm_image_sub_le_of_norm_deriv_le
    (fun t _ => (derivAt t).differentiableAt) _ hx hy
  intro t ht
  change 0 ≤ t at ht
  rw [(derivAt t).deriv, Real.norm_eq_abs, abs_mul, abs_div, abs_of_nonneg ht,
    abs_of_pos (show 0 < 2+t^2/2 by positivity)]
  norm_num only [abs_neg, abs_of_nonneg (by norm_num : (0:ℝ) ≤ 5)]
  rw [← mul_div_assoc]
  apply (div_le_iff₀ (by positivity)).2
  nlinarith only [sq_nonneg (t-2)]

end CVTL.OUThermalTail
