import OUContinuousBounds
import PosteriorTargets

namespace CVTL.OUContinuousBounds

open Inference.PosteriorTargets

/-- At a left conductance quantile y, a continuous nondecreasing readout f has
left quantile f y. A uniform perturbation by ε changes that quantile by at
most ε, even when the displayed readout has plateaus or is nonmonotone. -/
theorem monotoneReadoutQuantile {Θ : Type*} {mass : Set Θ → ℝ} (order : Monotone mass)
    {g display : Θ → ℝ} {f : ℝ → ℝ} (inc : Monotone f) (cont : Continuous f)
    {y α ε : ℝ} (hit : α ≤ cdf mass g y) (below : ∀ z < y, cdf mass g z < α)
    (tube : ∀ θ, |display θ - f (g θ)| ≤ ε) :
    |sInf {t | α ≤ cdf mass display t} - f y| ≤ ε := by
  let S := {t | α ≤ cdf mass display t}
  have top : f y + ε ∈ S := by
    apply hit.trans (order ?_)
    intro θ h
    change display θ ≤ f y + ε
    linarith [(abs_le.mp (tube θ)).2, inc (show g θ ≤ y from h)]
  have bot : f y - ε ∈ lowerBounds S := by
    intro t ht
    by_contra! h
    have H : t + ε < f y := by linarith
    have near := (cont.continuousAt (x := y)).eventually (lt_mem_nhds H)
    have left := near.filter_mono (nhdsWithin_le_nhds (s := Set.Iio y))
    obtain ⟨z, hz, hz'⟩ := (Filter.Eventually.and (self_mem_nhdsWithin : Set.Iio y ∈ nhdsWithin y (Set.Iio y)) left).exists
    have cmp : cdf mass display t ≤ cdf mass g z := by
      apply order
      intro θ hθ
      change g θ ≤ z
      by_contra! hgt
      have := inc hgt.le
      change t + ε < f z at hz'
      change display θ ≤ t at hθ
      linarith [(abs_le.mp (tube θ)).1]
    exact (below z hz).not_ge ((show α ≤ cdf mass display t from ht).trans cmp)
  exact abs_le.mpr ⟨by linarith [le_csInf ⟨_, top⟩ bot],
    by linarith [csInf_le ⟨_, bot⟩ top]⟩

/-- Transfer a conductance CDF discrepancy to the displayed target. The two
slope hypotheses follow from integratedDensityFloor for a normalized density. -/
theorem transportReadoutQuantile {Θ : Type*} {mass : Set Θ → ℝ} (order : Monotone mass)
    {g display : Θ → ℝ} {f before : ℝ → ℝ} (inc : Monotone f) (cont : Continuous f)
    {x y α m Δ ε L : ℝ} (mpos : 0 < m) (L0 : 0 ≤ L)
    (q₀ : before x = α) (q₁ : cdf mass g y = α)
    (below : ∀ z < y, cdf mass g z < α)
    (contrast : |cdf mass g y - before y| ≤ Δ)
    (riseXY : x ≤ y → m*(y-x) ≤ before y - before x)
    (riseYX : y ≤ x → m*(x-y) ≤ before x - before y)
    (lip : |f y - f x| ≤ L*|y-x|)
    (tube : ∀ θ, |display θ - f (g θ)| ≤ ε) :
    |sInf {t | α ≤ cdf mass display t} - f x| ≤ L*(Δ/m) + ε := by
  have shift := quantileShiftBySlope mpos q₀ q₁ contrast riseXY riseYX
  have readout := monotoneReadoutQuantile order inc cont q₁.ge below tube
  linarith [abs_sub_le (sInf {t | α ≤ cdf mass display t}) (f y) (f x),
    mul_le_mul_of_nonneg_left shift L0]

end CVTL.OUContinuousBounds
