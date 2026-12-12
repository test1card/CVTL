import Mathlib.Analysis.Calculus.Taylor
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Tactic
open Set MeasureTheory intervalIntegral
namespace CVTL.Midpoint

/-- The error of midpoint quadrature on one cell, under an absolute second derivative bound. -/
theorem cell_error {f : ℝ → ℝ} {a b K : ℝ} (hab : a ≤ b)
    (hf : ∀ x ∈ Icc a b, ContDiffAt ℝ 2 f x)
    (hK : ∀ x ∈ Icc a b, |iteratedDeriv 2 f x| ≤ K) :
    |(∫ x in a..b, f x) - (b-a)*f ((a+b)/2)| ≤ K*(b-a)^3/24 := by
  let m := (a+b)/2
  have hm : m ∈ Icc a b := ⟨by dsimp [m]; linarith, by dsimp [m]; linarith⟩
  let p := fun x : ℝ => f m + (x-m)*deriv f m
  have herr (x : ℝ) (hx : x ∈ Icc a b) : |f x - p x| ≤ K*(x-m)^2/2 := by
    by_cases he : m = x
    · subst x
      simp [p]
    have hs : uIcc m x ⊆ Icc a b := uIcc_subset_Icc hm hx
    obtain ⟨y, hy, h⟩ := taylor_mean_remainder_lagrange_iteratedDeriv (n := 1) he
      (fun z hz => (hf z (hs hz)).contDiffWithinAt)
    have hd := ((hf m hm).differentiableAt (by norm_num)).derivWithin
      ((uniqueDiffOn_uIcc he) m left_mem_uIcc)
    norm_num [taylorWithinEval_succ, iteratedDerivWithin_one, hd, smul_eq_mul] at h
    change |f x - (f m + (x-m)*deriv f m)| ≤ _
    rw [h, abs_div, abs_mul, abs_of_nonneg (sq_nonneg (x-m)), abs_of_pos (by norm_num : (0:ℝ)<2)]
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (hK y (hs (Ioo_subset_Icc_self hy))) (sq_nonneg _)) (by norm_num)
  have hc : ContinuousOn f (Icc a b) := fun x hx => (hf x hx).continuousAt.continuousWithinAt
  have hp : Continuous p := by dsimp [p]; fun_prop
  have hintp : (∫ x in a..b, p x) = (b-a)*f m := by
    let P := fun x : ℝ => x*f m + (x-m)^2 * deriv f m / 2
    have dP (x : ℝ) : HasDerivAt P (p x) x := by
      dsimp [P,p]
      convert (((hasDerivAt_id x).mul_const (f m)).add (((((hasDerivAt_id x).sub_const m).pow 2).mul_const (deriv f m)).div_const 2)) using 1
      · rfl
      · simp only [id_eq]; ring
    rw [integral_eq_sub_of_hasDerivAt (fun x _ => dP x) (hp.intervalIntegrable a b)]
    dsimp [P,m]
    ring
  have hintK : (∫ x in a..b, K*(x-m)^2/2) = K*(b-a)^3/24 := by
    let Q := fun x : ℝ => K*(x-m)^3/6
    have dQ (x : ℝ) : HasDerivAt Q (K*(x-m)^2/2) x := by
      dsimp [Q]
      convert (((((hasDerivAt_id x).sub_const m).pow 3).const_mul K).div_const 6) using 1
      · rfl
      · simp only [id_eq]; ring
    rw [integral_eq_sub_of_hasDerivAt (fun x _ => dQ x) (Continuous.intervalIntegrable (by fun_prop) a b)]
    dsimp [Q,m]
    ring
  change |(∫ x in a..b, f x) - (b-a)*f m| ≤ _
  rw [← hintp, ← integral_sub (hc.intervalIntegrable_of_Icc hab) (hp.intervalIntegrable a b), ← hintK]
  refine (abs_integral_le_integral_abs hab).trans (integral_mono_on hab ?_ ?_ herr)
  · exact (hc.sub hp.continuousOn).abs.intervalIntegrable_of_Icc hab
  · exact Continuous.intervalIntegrable (by fun_prop) a b

def rate (a b c t : ℝ) := a + b*t + c*t^2

private theorem rate_deriv (a b c x : ℝ) :
    HasDerivAt (rate a b c) (b+2*c*x) x := by
  convert ((hasDerivAt_const x a).add ((hasDerivAt_id x).const_mul b)).add
    (((hasDerivAt_id x).pow 2).const_mul c) using 1
  · rfl
  · simp only [id_eq]; ring

theorem gamma_curvature (a b c x : ℝ) (hx : rate a b c x ≠ 0) :
    iteratedDeriv 2 (fun t => 1/(rate a b c t)^5) x =
      30*(b+2*c*x)^2/(rate a b c x)^7 - 10*c/(rate a b c x)^6 := by
  have d1 (t : ℝ) (ht : rate a b c t ≠ 0) :
      HasDerivAt (fun z => 1/(rate a b c z)^5)
        (-5*(b+2*c*t)/(rate a b c t)^6) t := by
    convert (hasDerivAt_const t (1:ℝ)).div ((rate_deriv a b c t).pow 5) (pow_ne_zero _ ht) using 1
    simp only [Pi.pow_apply]; field_simp [ht]; ring
  have hd : deriv (fun z => 1/(rate a b c z)^5) =ᶠ[nhds x]
      (fun z => -5*(b+2*c*z)/(rate a b c z)^6) := by
    filter_upwards [((rate_deriv a b c x).continuousAt.eventually_ne hx)] with t ht
    exact (d1 t ht).deriv
  rw [show 2 = 1+1 by rfl, iteratedDeriv_succ, iteratedDeriv_one, hd.deriv_eq]
  have dd := ((((hasDerivAt_const x b).add ((hasDerivAt_id x).const_mul (2*c))).const_mul (-5)).div
    ((rate_deriv a b c x).pow 6) (pow_ne_zero _ hx)).deriv
  convert dd using 1
  · rfl
  · simp only [id_eq, Pi.pow_apply, Pi.add_apply]
    field_simp [hx]; ring

theorem gammaRateAverage {a b c l u r S : ℝ} (hlu : l < u) (hr : 0 < r)
    (floor : ∀ t ∈ Icc l u, r ≤ rate a b c t)
    (slope : ∀ t ∈ Icc l u, |b+2*c*t| ≤ S) :
    |(∫ t in l..u, 1/(rate a b c t)^5)/(u-l) - 1/(rate a b c ((l+u)/2))^5|
      ≤ (30*S^2/r^7 + 10*|c|/r^6)*(u-l)^2/24 := by
  have smooth (t : ℝ) (ht : t ∈ Icc l u) :
      ContDiffAt ℝ 2 (fun z => 1/(rate a b c z)^5) t := by
    apply ContDiffAt.div (by fun_prop) (by unfold rate; fun_prop)
    exact pow_ne_zero _ (hr.trans_le (floor t ht)).ne'
  have curvature (t : ℝ) (ht : t ∈ Icc l u) :
      |iteratedDeriv 2 (fun z => 1/(rate a b c z)^5) t| ≤ 30*S^2/r^7 + 10*|c|/r^6 := by
    have hrt := hr.trans_le (floor t ht)
    rw [gamma_curvature a b c t hrt.ne']
    refine (abs_sub _ _).trans (add_le_add ?_ ?_)
    · rw [abs_of_nonneg (by positivity)]
      apply div_le_div₀ (by positivity) ?_ (by positivity) (pow_le_pow_left₀ hr.le (floor t ht) 7)
      have hs := pow_le_pow_left₀ (abs_nonneg _) (slope t ht) 2
      rw [sq_abs] at hs
      linarith
    · rw [abs_div, abs_mul, abs_of_nonneg (by norm_num : (0:ℝ)≤10),
          abs_of_nonneg (pow_nonneg hrt.le _)]
      exact div_le_div_of_nonneg_left (by positivity) (by positivity)
        (pow_le_pow_left₀ hr.le (floor t ht) 6)
  have hc := cell_error hlu.le smooth curvature
  have hw : 0 < u-l := sub_pos.mpr hlu
  rw [div_sub', abs_div, abs_of_pos hw, div_le_iff₀ hw] <;> try positivity
  convert hc using 1; ring

end CVTL.Midpoint
