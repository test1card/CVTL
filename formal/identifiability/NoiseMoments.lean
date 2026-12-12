import NoiseScale
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.Tactic.Ring

/-!
The observation law retains a fixed set of coordinates, which can come from
different channels, time stamps, and experiments. Conditional on the design and
initial measurements, each retained coordinate has location `location i` and is
perturbed by the same positive scale times a fixed centered noise process.
The common probability space allows temporal and cross-experiment dependence.
-/

namespace CVTL.Identifiability.NoiseMoments

open MeasureTheory

variable {Ω ι : Type*} [MeasurableSpace Ω]

def observe (noise : ι → Ω → ℝ) (location : ι → ℝ) (scale : ℝ) (ω : Ω) (i : ι) : ℝ :=
  location i + scale * noise i ω

noncomputable def jointLaw (μ : Measure Ω) (noise : ι → Ω → ℝ)
    (location : ι → ℝ) (scale : ℝ) : Measure (ι → ℝ) :=
  Measure.map (observe noise location scale) μ

private theorem measurable_observe {noise : ι → Ω → ℝ}
    (measurableNoise : ∀ i, Measurable (noise i)) (location : ι → ℝ) (scale : ℝ) :
    Measurable (observe noise location scale) := by
  apply measurable_pi_iff.mpr
  intro i
  exact measurable_const.add (measurable_const.mul (measurableNoise i))

theorem coordinateMean (μ : Measure Ω) [IsProbabilityMeasure μ]
    {noise : ι → Ω → ℝ} (measurableNoise : ∀ i, Measurable (noise i))
    (location : ι → ℝ) (scale : ℝ) (i : ι)
    (integrableNoise : Integrable (noise i) μ)
    (centered : (∫ ω, noise i ω ∂μ) = 0) :
    (∫ y, y i ∂jointLaw μ noise location scale) = location i := by
  rw [jointLaw, integral_map (measurable_observe measurableNoise location scale).aemeasurable
      (measurable_pi_apply i).aestronglyMeasurable]
  change (∫ ω, location i + scale * noise i ω ∂μ) = location i
  rw [integral_add (integrable_const _) (integrableNoise.const_mul scale),
    integral_const_mul, centered]
  simp

theorem coordinateCenteredSecond (μ : Measure Ω)
    {noise : ι → Ω → ℝ} (measurableNoise : ∀ i, Measurable (noise i))
    (location : ι → ℝ) (scale : ℝ) (i : ι) :
    (∫ y, (y i - location i) ^ 2 ∂jointLaw μ noise location scale) =
      scale ^ 2 * ∫ ω, (noise i ω) ^ 2 ∂μ := by
  have measurableMoment : Measurable (fun y : ι → ℝ => (y i - location i) ^ 2) :=
    ((measurable_pi_apply i).sub measurable_const).pow_const _
  rw [jointLaw, integral_map (measurable_observe measurableNoise location scale).aemeasurable
      measurableMoment.aestronglyMeasurable, ← integral_const_mul]
  apply integral_congr_ae
  filter_upwards with ω
  change (location i + scale * noise i ω - location i) ^ 2 = scale ^ 2 * (noise i ω) ^ 2
  ring

/-- Every retained mean and one nondegenerate retained variance are sufficient
    to recover the entire mean vector and the positive noise scale from the law. -/
theorem coordinatesAndScale (μ : Measure Ω) [IsProbabilityMeasure μ]
    {noise : ι → Ω → ℝ} (measurableNoise : ∀ i, Measurable (noise i))
    (integrableNoise : ∀ i, Integrable (noise i) μ)
    (centered : ∀ i, (∫ ω, noise i ω ∂μ) = 0)
    (i : ι) (positiveSecond : 0 < ∫ ω, (noise i ω) ^ 2 ∂μ)
    {location₁ location₂ : ι → ℝ} {scale₁ scale₂ : ℝ}
    (positive₁ : 0 < scale₁) (positive₂ : 0 < scale₂)
    (same : jointLaw μ noise location₁ scale₁ = jointLaw μ noise location₂ scale₂) :
    location₁ = location₂ ∧ scale₁ = scale₂ := by
  have sameLocation : location₁ = location₂ := by
    funext j
    rw [← coordinateMean μ measurableNoise location₁ scale₁ j (integrableNoise j) (centered j),
      same, coordinateMean μ measurableNoise location₂ scale₂ j (integrableNoise j) (centered j)]
  refine ⟨sameLocation, ?_⟩
  subst location₂
  have sameSecond : scale₁ ^ 2 * (∫ ω, (noise i ω) ^ 2 ∂μ) =
      scale₂ ^ 2 * (∫ ω, (noise i ω) ^ 2 ∂μ) := by
    rw [← coordinateCenteredSecond μ measurableNoise location₁ scale₁ i, same,
      coordinateCenteredSecond μ measurableNoise location₁ scale₂ i]
  have sameSquare := mul_right_cancel₀ positiveSecond.ne' sameSecond
  exact (sq_eq_sq_iff_eq_or_eq_neg.mp sameSquare).resolve_right (by linarith)

/-- On a product of the chosen thermal/calibration domain and the accepted
    log-scale interval, unknown common noise scale imposes no extra injectivity
    condition on the deterministic multi-experiment mean map. -/
theorem fittedLawInjective_iff_meanInjective {Θ : Type*}
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {noise : ι → Ω → ℝ} (measurableNoise : ∀ i, Measurable (noise i))
    (integrableNoise : ∀ i, Integrable (noise i) μ)
    (centered : ∀ i, (∫ ω, noise i ω ∂μ) = 0)
    (i : ι) (positiveSecond : 0 < ∫ ω, (noise i ω) ^ 2 ∂μ)
    (location : Θ → ι → ℝ) (domain : Set Θ) (floor : ℝ) {width : ℝ}
    (widthPositive : 0 < width) :
    Set.InjOn (fun p : Θ × ℝ =>
        jointLaw μ noise (location p.1) (NoiseScale.effectiveEta floor width p.2))
      (domain ×ˢ Set.Ioo (-5 : ℝ) 5) ↔ Set.InjOn location domain := by
  constructor
  · intro inj x hx y hy same
    have zeroIn : (0 : ℝ) ∈ Set.Ioo (-5 : ℝ) 5 := by
      constructor <;> norm_num
    have paired : (x, (0 : ℝ)) = (y, (0 : ℝ)) := inj ⟨hx, zeroIn⟩ ⟨hy, zeroIn⟩ (by
      change jointLaw μ noise (location x) (NoiseScale.effectiveEta floor width 0) =
        jointLaw μ noise (location y) (NoiseScale.effectiveEta floor width 0)
      rw [same])
    exact congrArg Prod.fst paired
  · intro inj p hp q hq same
    have moments := coordinatesAndScale μ measurableNoise integrableNoise centered i positiveSecond
      (NoiseScale.eta_positive floor p.2 widthPositive)
      (NoiseScale.eta_positive floor q.2 widthPositive) same
    exact Prod.ext (inj hp.1 hq.1 moments.1)
      ((NoiseScale.eta_strictMonoOn floor widthPositive).injOn hp.2 hq.2 moments.2)

end CVTL.Identifiability.NoiseMoments
