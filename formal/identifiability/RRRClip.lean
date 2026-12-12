import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability

/-!
For finite, normal runs with fitted RRR, the model uses the raw log-label in
the forward solver through exp(clip(raw, log 5, log 1000)). Thermometer offsets,
OU noise and masks can vary by design, but are common to each comparison.
`experiment` is the downstream simulator/observation map after this projection.
The Python-to-Lean factorization is a source-level obligation, not a Lean axiom
that all possible implementations satisfy.
-/

namespace CVTL.Identifiability.RRR

open MeasureTheory

noncomputable def effective (raw : ℝ) : ℝ :=
  Real.exp (min (Real.log 1000) (max (Real.log 5) raw))

private theorem bounds : Real.log 5 ≤ Real.log 1000 :=
  Real.log_le_log (by norm_num) (by norm_num)

theorem upperPlateau {raw : ℝ} (h : Real.log 1000 ≤ raw) : effective raw = 1000 := by
  rw [effective, max_eq_right (bounds.trans h), min_eq_left h, Real.exp_log (by norm_num)]

theorem lowerPlateau {raw : ℝ} (h : raw ≤ Real.log 5) : effective raw = 5 := by
  rw [effective, max_eq_left h, min_eq_right bounds, Real.exp_log (by norm_num)]

/-- Clipping is injective on the physical log interval. This does not imply
    that the downstream observation map identifies RRR on that interval. -/
theorem effective_injectiveOn :
    Set.InjOn effective (Set.Icc (Real.log 5) (Real.log 1000)) := by
  intro x hx y hy same
  apply Real.exp_injective
  simpa only [effective, max_eq_right hx.1, min_eq_right hx.2, max_eq_right hy.1,
    min_eq_right hy.2] using same

/-- All experiments can depend on one joint realization, allowing correlated
    noise and different fixed experiment designs and observation masks. -/
noncomputable def observations (experiment : ι → Θ → ℝ → Ω → Y) (common : Θ) (raw : ℝ) :
    Ω → ι → Y :=
  fun noise i => experiment i common (effective raw) noise

theorem samePaths (experiment : ι → Θ → ℝ → Ω → Y) (common : Θ)
    {r s : ℝ} (same : effective r = effective s) :
    observations experiment common r = observations experiment common s := by
  unfold observations
  rw [same]

/-- Equality of conditional joint observation laws. `law` may be any common
    measure on the experimental noise. -/
theorem sameLaw {Ω ι Θ Y : Type*} [MeasurableSpace Ω] [MeasurableSpace (ι → Y)]
    (experiment : ι → Θ → ℝ → Ω → Y) (common : Θ) (law : Measure Ω)
    {r s : ℝ} (same : effective r = effective s) :
    Measure.map (observations experiment common r) law =
      Measure.map (observations experiment common s) law := by
  rw [samePaths experiment common same]

/-- For any experiment family and common nuisance parameters, two explicit raw
    labels yield the same entire observation process and its pushforward law. -/
theorem counterexample {Ω ι Θ Y : Type*} [MeasurableSpace Ω] [MeasurableSpace (ι → Y)]
    (experiment : ι → Θ → ℝ → Ω → Y) (common : Θ) (law : Measure Ω)
    [IsProbabilityMeasure law]
    (measurableAtUpper : Measurable (fun ω i => experiment i common 1000 ω)) :
    ∃ r s : ℝ, r ≠ s ∧ effective r = 1000 ∧ effective s = 1000 ∧
      observations experiment common r = observations experiment common s ∧
      IsProbabilityMeasure (Measure.map (observations experiment common r) law) ∧
      (∀ event, MeasurableSet event →
        (Measure.map (observations experiment common r) law) event =
          law ((observations experiment common s) ⁻¹' event)) ∧
      Measure.map (observations experiment common r) law =
        Measure.map (observations experiment common s) law := by
  let r := Real.log 1000 + 1
  let s := Real.log 1000 + 2
  have hr : effective r = 1000 := upperPlateau (by dsimp [r]; linarith)
  have hs : effective s = 1000 := upperPlateau (by dsimp [s]; linarith)
  have same := hr.trans hs.symm
  have measurable_r : Measurable (observations experiment common r) := by
    unfold observations
    rw [hr]
    exact measurableAtUpper
  have paths := samePaths experiment common same
  refine ⟨r, s, by dsimp [r, s]; linarith, hr, hs, paths, inferInstance, ?_,
    sameLaw experiment common law same⟩
  intro event he
  rw [Measure.map_apply measurable_r he, paths]

end CVTL.Identifiability.RRR
