import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.MeasureTheory.Measure.Real
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

namespace CVTL.PosteriorOdds
open MeasureTheory
variable {Ω : Type*} [MeasurableSpace Ω]

/-- An event and its complement carry the unnormalised tilted masses x,y. -/
structure MassBounds (a b p x y : ℝ) : Prop where
  p0 : 0 ≤ p
  p1 : p ≤ 1
  xlo : a*p ≤ x
  xhi : x ≤ b*p
  ylo : a*(1-p) ≤ y
  yhi : y ≤ b*(1-p)

/-- Integrating a likelihood ratio against the baseline posterior. -/
theorem mass_bounds (μ : Measure Ω) [IsProbabilityMeasure μ]
    {r : Ω → ℝ} (hr : Integrable r μ) {a b : ℝ}
    (lo : ∀ᵐ w ∂μ, a ≤ r w) (hi : ∀ᵐ w ∂μ, r w ≤ b)
    {E : Set Ω} (hE : MeasurableSet E) :
    MassBounds a b (μ.real E) (∫ w in E, r w ∂μ) (∫ w in Eᶜ, r w ∂μ) := by
  have bound (S : Set Ω) : a * μ.real S ≤ ∫ w in S, r w ∂μ := by
    have h := integral_mono_ae (μ := μ.restrict S) (integrable_const a)
      hr.integrableOn (ae_restrict_of_ae lo)
    simpa [setIntegral_const, mul_comm, smul_eq_mul] using h
  have upper (S : Set Ω) : (∫ w in S, r w ∂μ) ≤ b * μ.real S := by
    have h := integral_mono_ae (μ := μ.restrict S) hr.integrableOn
      (integrable_const b) (ae_restrict_of_ae hi)
    simpa [setIntegral_const, mul_comm, smul_eq_mul] using h
  refine ⟨measureReal_nonneg, measureReal_le_one, bound E, upper E, ?_, ?_⟩
  · simpa [measureReal_compl hE] using bound Eᶜ
  · simpa [measureReal_compl hE] using upper Eᶜ

variable {a b p x y : ℝ}

theorem MassBounds.total_pos (h : MassBounds a b p x y) (ha : 0 < a) : 0 < x+y := by
  linarith only [h.xlo, h.ylo, ha]

/-- Bounds the ratio of posterior to baseline odds on interior events. -/
theorem odds_ratio (h : MassBounds a b p x y)
    (ha : 0 < a) (hab : a ≤ b) (hp : 0 < p) (hp' : p < 1) :
    a/b ≤ (x/y)/(p/(1-p)) ∧ (x/y)/(p/(1-p)) ≤ b/a := by
  have hb := lt_of_lt_of_le ha hab
  have hs : 0 < 1-p := sub_pos.mpr hp'
  have hy : 0 < y := lt_of_lt_of_le (mul_pos ha hs) h.ylo
  have hd := div_pos hp hs
  constructor
  · apply (le_div_iff₀ hd).mpr
    apply (le_div_iff₀ hy).mpr
    field_simp
    nlinarith only [mul_le_mul_of_nonneg_right h.xlo (mul_pos hb hs).le,
      mul_le_mul_of_nonneg_right h.yhi (mul_pos ha hp).le]
  · apply (div_le_iff₀ hd).mpr
    apply (div_le_iff₀ hy).mpr
    field_simp
    nlinarith only [mul_le_mul_of_nonneg_right h.xhi (mul_pos ha hs).le,
      mul_le_mul_of_nonneg_right h.ylo (mul_pos hb hp).le]

theorem endpoints (h : MassBounds a b p x y) (ha : 0 < a) :
    (p = 0 → x/(x+y) = 0) ∧ (p = 1 → x/(x+y) = 1) := by
  constructor
  · rintro rfl
    have hx : x = 0 := by linarith only [h.xlo, h.xhi]
    simp [hx]
  · rintro rfl
    have hy : y = 0 := by linarith only [h.ylo, h.yhi]
    have hx := h.total_pos ha
    simp [hy, show x ≠ 0 by linarith]

private theorem upper_probability (h : MassBounds a b p x y) (ha : 0 < a) (hab : a ≤ b) :
    x/(x+y) ≤ b*p/(b*p+a*(1-p)) := by
  have hb := lt_of_lt_of_le ha hab
  have hap := mul_nonneg ha.le (sub_nonneg.mpr h.p1)
  have hbp := mul_nonneg hb.le h.p0
  have hden : 0 < b*p+a*(1-p) := by
    nlinarith only [mul_nonneg (sub_nonneg.mpr hab) h.p0, ha]
  apply (div_le_div_iff₀ (h.total_pos ha) hden).mpr
  nlinarith only [mul_le_mul_of_nonneg_right h.xhi hap, mul_le_mul_of_nonneg_right h.ylo hbp]

private theorem MassBounds.swap (h : MassBounds a b p x y) : MassBounds a b (1-p) y x := by
  refine ⟨by linarith only [h.p1], by linarith only [h.p0], h.ylo, h.yhi, ?_, ?_⟩
  · simpa only [sub_sub_cancel] using h.xlo
  · simpa only [sub_sub_cancel] using h.xhi

theorem probability_bounds (h : MassBounds a b p x y) (ha : 0 < a) (hab : a ≤ b) :
    a*p/(a*p+b*(1-p)) ≤ x/(x+y) ∧ x/(x+y) ≤ b*p/(b*p+a*(1-p)) := by
  refine ⟨?_, upper_probability h ha hab⟩
  have hh := upper_probability h.swap ha hab
  simp only [sub_sub_cancel] at hh
  have hden : 0 < b*(1-p)+a*p := by
    nlinarith only [mul_nonneg (sub_nonneg.mpr hab) (sub_nonneg.mpr h.p1), ha]
  rw [add_comm y x] at hh
  have hs := (div_le_div_iff₀ (h.total_pos ha) hden).mp hh
  rw [add_comm (a*p)]
  apply (div_le_div_iff₀ hden (h.total_pos ha)).mpr
  linarith only [hs]

private theorem uniform_upper (h : MassBounds a b p x y) (ha : 0 < a) (hab : a ≤ b) :
    x/(x+y)-p ≤ (Real.sqrt (b/a)-1)/(Real.sqrt (b/a)+1) := by
  let t := Real.sqrt (b/a)
  have hb := lt_of_lt_of_le ha hab
  have bt : b = a*t^2 := by
    dsimp [t]
    rw [Real.sq_sqrt (div_nonneg hb.le ha.le)]
    field_simp
  have ht0 : 0 ≤ t := Real.sqrt_nonneg _
  have ht : 1 ≤ t := by
    have h : 1 ≤ t^2 := by
      by_contra! h
      nlinarith only [mul_pos ha (sub_pos.mpr h), hab, bt]
    by_contra! hlt
    nlinarith only [h, mul_pos (sub_pos.mpr hlt) (by linarith : 0 < 1+t)]
  have hp := upper_probability h ha hab
  have hden : 0 < b*p+a*(1-p) := by
    nlinarith only [mul_nonneg (sub_nonneg.mpr hab) h.p0, ha]
  change x/(x+y)-p ≤ (t-1)/(t+1)
  apply le_trans (sub_le_sub_right hp p)
  apply (sub_le_iff_le_add).mpr
  apply (div_le_iff₀ hden).mpr
  have htt : 0 < t+1 := by linarith
  field_simp
  rw [bt]
  nlinarith only [mul_nonneg (mul_nonneg ha.le (sub_nonneg.mpr ht))
    (sq_nonneg ((t+1)*p-1))]

theorem uniform_bound (h : MassBounds a b p x y) (ha : 0 < a) (hab : a ≤ b) :
    |x/(x+y)-p| ≤ (Real.sqrt (b/a)-1)/(Real.sqrt (b/a)+1) := by
  have h1 := uniform_upper h ha hab
  have h2 := uniform_upper h.swap ha hab
  rw [add_comm y x] at h2
  have sum : x/(x+y)+y/(x+y) = 1 := by
    rw [← add_div, div_self (h.total_pos ha).ne']
  exact abs_le.mpr ⟨by linarith only [h2, sum], h1⟩

/-- Applies to every measurable event, in particular every threshold event of
a fixed measurable physical target. -/
theorem posterior_event (μ : Measure Ω) [IsProbabilityMeasure μ] {r : Ω → ℝ}
    (hr : Integrable r μ) {a b : ℝ} (ha : 0 < a) (hab : a ≤ b)
    (lo : ∀ᵐ w ∂μ, a ≤ r w) (hi : ∀ᵐ w ∂μ, r w ≤ b)
    {E : Set Ω} (hE : MeasurableSet E) :
    |(∫ w in E, r w ∂μ)/(∫ w, r w ∂μ) - μ.real E| ≤
      (Real.sqrt (b/a)-1)/(Real.sqrt (b/a)+1) := by
  rw [← integral_add_compl hE hr]
  exact uniform_bound (mass_bounds μ hr lo hi hE) ha hab

/-- The probability modulus depends only on the oscillation U-L of the
log-likelihood error. It equals tanh ((U-L)/4). -/
theorem log_likelihood_event (μ : Measure Ω) [IsProbabilityMeasure μ] {d : Ω → ℝ}
    (hr : Integrable (fun w => Real.exp (d w)) μ) {L U : ℝ} (hLU : L ≤ U)
    (lo : ∀ᵐ w ∂μ, L ≤ d w) (hi : ∀ᵐ w ∂μ, d w ≤ U)
    {E : Set Ω} (hE : MeasurableSet E) :
    |(∫ w in E, Real.exp (d w) ∂μ)/(∫ w, Real.exp (d w) ∂μ) - μ.real E| ≤
      (Real.exp ((U-L)/2)-1)/(Real.exp ((U-L)/2)+1) := by
  have hh := posterior_event μ hr (Real.exp_pos L) (Real.exp_le_exp.mpr hLU)
    (lo.mono (fun _ hw => Real.exp_le_exp.mpr hw))
    (hi.mono (fun _ hw => Real.exp_le_exp.mpr hw)) hE
  have root : Real.sqrt (Real.exp U/Real.exp L) = Real.exp ((U-L)/2) := by
    apply (Real.sqrt_eq_iff_mul_self_eq (by positivity) (Real.exp_pos _).le).mpr
    rw [← Real.exp_sub, ← Real.exp_add]
    congr 1
    ring
  simpa only [root] using hh

/-- The upper extremum is attained by placing the largest ratio on the event,
the smallest ratio on its complement, and choosing event mass 1/(t+1).
Here b = a*t², hence t = √(b/a). -/
theorem sharp_example (a t : ℝ) (ha : 0 < a) (ht : 1 ≤ t) :
    let b := a*t^2
    let p := 1/(t+1)
    let x := b*p
    let y := a*(1-p)
    MassBounds a b p x y ∧
      x/(x+y)-p = (t-1)/(t+1) := by
  dsimp only
  have ht0 : 0 < t := by linarith
  have hd : 0 < t+1 := by linarith
  have hp0 : 0 ≤ 1/(t+1) := by positivity
  have hp1 : 1/(t+1) ≤ 1 := (div_le_iff₀ hd).mpr (by linarith)
  have hab : a ≤ a*t^2 := by
    nlinarith only [mul_nonneg ha.le (mul_nonneg (sub_nonneg.mpr ht) hd.le)]
  have h : MassBounds a (a*t^2) (1/(t+1)) (a*t^2*(1/(t+1))) (a*(1-1/(t+1))) :=
    ⟨hp0, hp1, mul_le_mul_of_nonneg_right hab hp0, le_rfl, le_rfl,
      mul_le_mul_of_nonneg_right hab (sub_nonneg.mpr hp1)⟩
  refine ⟨h, ?_⟩
  apply (sub_eq_iff_eq_add).mpr
  apply (div_eq_iff (h.total_pos ha).ne').mpr
  field_simp
  ring

/-- If each posterior has outside mass at most τ, it retains at least
1-τ times its conditional law on the good set. The discarded part can have
arbitrary event probability. -/
theorem conditional_tail {p q u v s t τ ε : ℝ}
    (hp : p ∈ Set.Icc (0:ℝ) 1) (hq : q ∈ Set.Icc (0:ℝ) 1)
    (hu : u ∈ Set.Icc (0:ℝ) 1) (hv : v ∈ Set.Icc (0:ℝ) 1)
    (hs : s ∈ Set.Icc (0:ℝ) τ) (ht : t ∈ Set.Icc (0:ℝ) τ) (hτ : τ ≤ 1)
    (he : |p-q| ≤ ε) :
    |((1-s)*p+s*u) - ((1-t)*q+t*v)| ≤ τ+(1-τ)*ε := by
  have sandwich (z w m : ℝ) (hz : z ∈ Set.Icc (0:ℝ) 1) (hw : w ∈ Set.Icc (0:ℝ) 1)
      (hm : m ∈ Set.Icc (0:ℝ) τ) :
      (1-τ)*z ≤ (1-m)*z+m*w ∧ (1-m)*z+m*w ≤ (1-τ)*z+τ := by
    constructor
    · nlinarith only [mul_nonneg (sub_nonneg.mpr hm.2) hz.1, mul_nonneg hm.1 hw.1]
    · nlinarith only [mul_nonneg (sub_nonneg.mpr hm.2) (sub_nonneg.mpr hz.2),
        mul_nonneg hm.1 (sub_nonneg.mpr hw.2)]
  have h1 := sandwich p u s hp hu hs
  have h2 := sandwich q v t hq hv ht
  have he' := abs_le.mp he
  have hnn := sub_nonneg.mpr hτ
  exact abs_le.mpr ⟨by nlinarith only [h1.1, h2.2, mul_le_mul_of_nonneg_left he'.1 hnn],
    by nlinarith only [h1.2, h2.1, mul_le_mul_of_nonneg_left he'.2 hnn]⟩

end CVTL.PosteriorOdds
