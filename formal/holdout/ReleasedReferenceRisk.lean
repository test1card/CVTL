import CycleCoverage
import Mathlib.MeasureTheory.OuterMeasure.Basic
import Mathlib.Probability.UniformOn
import Mathlib.MeasureTheory.MeasurableSpace.Instances

namespace CVTL.Holdout.ReleasedReferenceRisk
open Set MeasureTheory
open scoped ENNReal

variable {Ω Row Event : Type*} [MeasurableSpace Ω]

/-- At least one actually released row has an invalid independent reference.
The release policy and the truth-validity event can depend on the joint record. -/
def invalidRelease (release : Ω → Finset Row) (valid : Row → Set Ω) : Set Ω :=
  {ω | ∃ i ∈ release ω, ω ∉ valid i}

/-- Union bound on a fixed set of fully scoped events. Every possible release
must use only these events. A common identifier denotes the very same event
on the joint record, sufficient for every row using it. -/
theorem scopedRisk (μ : Measure Ω) (events : Finset Event) (release : Ω → Finset Row)
    (uses : Row → Finset Event) (good : Event → Set Ω) (valid : Row → Set Ω) (β : Event → ℝ≥0∞)
    (within : ∀ ω, ∀ i ∈ release ω, uses i ⊆ events)
    (qualified : ∀ ω, ∀ i ∈ release ω, (∀ e ∈ uses i, ω ∈ good e) → ω ∈ valid i)
    (risk : ∀ e ∈ events, μ (good e)ᶜ ≤ β e) :
    μ (invalidRelease release valid) ≤ ∑ e ∈ events, β e := by
  classical
  have subset : invalidRelease release valid ⊆ ⋃ e ∈ events, (good e)ᶜ := by
    rintro ω ⟨i, hi, invalid⟩
    by_contra safe
    exact invalid (qualified ω i hi fun e he => by
      by_contra fails
      exact safe (mem_iUnion₂.mpr ⟨e, within ω i hi he, fails⟩))
  exact (measure_mono subset).trans
    ((measure_biUnion_finset_le events (fun e => (good e)ᶜ)).trans (Finset.sum_le_sum risk))

/-- For a fixed release family, the distinct event IDs in its rows' union
suffice. This can also be applied on a separately justified conditional law. -/
theorem fixedReleaseRisk [DecidableEq Event] (μ : Measure Ω) (rows : Finset Row)
    (uses : Row → Finset Event) (good : Event → Set Ω) (valid : Row → Set Ω) (β : Event → ℝ≥0∞)
    (qualified : ∀ ω, ∀ i ∈ rows, (∀ e ∈ uses i, ω ∈ good e) → ω ∈ valid i)
    (risk : ∀ e ∈ rows.biUnion uses, μ (good e)ᶜ ≤ β e) :
    μ (invalidRelease (fun _ => rows) valid) ≤ ∑ e ∈ rows.biUnion uses, β e :=
  scopedRisk μ (rows.biUnion uses) _ uses good valid β
    (fun _ i hi _ he => Finset.mem_biUnion.mpr ⟨i, hi, he⟩) qualified risk

/-- Charge the verified release-family risk once in a directional or joint
observed decision, using the corresponding latent-decision risk α. -/
theorem decisionRisk (μ : Measure Ω) (observedWrong latentWrong : Set Ω)
    (release : Ω → Finset Row) (valid : Row → Set Ω) {α β : ℝ≥0∞}
    (transfer : observedWrong ⊆ latentWrong ∪ invalidRelease release valid)
    (latent : μ latentWrong ≤ α) (refs : μ (invalidRelease release valid) ≤ β) :
    μ observedWrong ≤ α + β :=
  (CycleCoverage.riskWithReferences μ _ _ _ transfer).trans (add_le_add latent refs)

/-- Every reported probability upper bound may be capped at one. -/
theorem cappedRisk (μ : Measure Ω) [IsProbabilityMeasure μ] (bad : Set Ω)
    {upper : ℝ≥0∞} (bound : μ bad ≤ upper) : μ bad ≤ min 1 upper := by
  exact le_min ((measure_mono (subset_univ bad)).trans_eq measure_univ) bound

end CVTL.Holdout.ReleasedReferenceRisk

open Set MeasureTheory ProbabilityTheory CVTL.Holdout.ReleasedReferenceRisk
open scoped ENNReal

/-- Two rows genuinely covered by one joint event spend its budget once. -/
example {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (good : Set Ω)
    (valid : Bool → Set Ω) {b : ℝ≥0∞} (bound : μ goodᶜ ≤ b)
    (covers : ∀ i, good ⊆ valid i) :
    μ (invalidRelease (fun _ => (Finset.univ : Finset Bool)) valid) ≤ b := by
  have h := fixedReleaseRisk μ (Finset.univ : Finset Bool) (fun _ => ({()} : Finset Unit))
    (fun _ => good) valid (fun _ => b)
    (fun _ i _ active => covers i (active () (by simp))) (fun _ _ => bound)
  simpa using h

/-- Each marginal row has miss probability 1/2. Releasing just the row
matching a fair coin outcome makes the released row invalid with probability 1. -/
example :
    let μ := uniformOn (univ : Set Bool)
    (∀ i : Bool, μ {i} = 1/2) ∧
      μ (invalidRelease (fun ω : Bool => {ω}) (fun i => ({i} : Set Bool)ᶜ)) = 1 := by
  intro μ
  constructor
  · intro i
    rw [show μ = uniformOn (univ : Set Bool) by rfl, uniformOn_univ]
    simp
  · have all : invalidRelease (fun ω : Bool => {ω}) (fun i => ({i} : Set Bool)ᶜ) = univ := by
      ext ω
      simp [invalidRelease]
    rw [all]
    exact measure_univ
