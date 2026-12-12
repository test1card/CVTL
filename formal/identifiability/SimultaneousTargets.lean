import IntervalPower
import TargetBudget

/-! Simultaneous watts-valued intervals for a finite set of prespecified rows
(target, temperature bin, window). A calibration ID denotes one measured event,
possibly shared by arbitrarily many rows. The model supplies deterministic
transport bounds from those calibrations to each row on the fixed design. -/
namespace CVTL.Identifiability.SimultaneousTargets
open MeasureTheory IntervalPower
variable {Y I A J : Type*} [MeasurableSpace Y]

/-- Endpoints add the measured calibrations with nonnegative weights. The
deterministic radius absorbs, for example, temperature transport in watts. -/
def lower (S : Finset A) (base radius : ℝ) (weight anchor : A → ℝ) : ℝ :=
  base + (∑ a ∈ S, weight a * anchor a) - radius

def upper (S : Finset A) (base radius : ℝ) (weight anchor : A → ℝ) : ℝ :=
  base + (∑ a ∈ S, weight a * anchor a) + radius

/-- The measured interval's width in a row at its prescribed calibration and
noise risk allocation. This permits comparison between anchor layouts using
the same family risk limit. -/
theorem rowWidth (S : Finset A) (lo hi radius : ℝ) (weight al au : A → ℝ) :
    upper S hi radius weight au - lower S lo radius weight al =
      (hi-lo) + (∑ a ∈ S, weight a * (au a-al a)) + 2*radius := by
  simp only [upper, lower, mul_sub, Finset.sum_sub_distrib]
  ring

/-- On one window the watt-valued contact needs the object background only,
net uses neither anchor, and the reference cooling needs both. The positive
duration and reference convention are fixed for the application. -/
theorem ledgerBases (e : TargetBudget.Energies) (duration : ℝ) :
    e.contact/duration = e.objectNet/duration + e.objectBackground/duration ∧
    e.combinedNet/duration = e.heater/duration - e.objectStore/duration - e.stageStore/duration ∧
    e.reference/duration = e.combinedNet/duration + e.objectBackground/duration +
      e.stageBackground/duration := by
  simp [TargetBudget.Energies.contact, TargetBudget.Energies.reference,
    TargetBudget.Energies.combinedNet, TargetBudget.Energies.objectNet, add_div, sub_div]

/-- Anchor-band miss bound from a squared error about the true calibration.
It includes calibration bias and does not assume centered errors. -/
theorem anchorMissOfSquaredError (P : Measure Y) [IsProbabilityMeasure P]
    (estimate : Y → ℝ) {truth r v : ℝ} (positive : 0 < r)
    (integrable : Integrable (fun y => (estimate y-truth)^2) P)
    (bound : (∫ y, (estimate y-truth)^2 ∂P) ≤ v) :
    P.real (covers (fun y => estimate y-r) (fun y => estimate y+r) truth)ᶜ ≤ v/r^2 := by
  let f y := (estimate y-truth)^2
  have hence : (covers (fun y => estimate y-r) (fun y => estimate y+r) truth)ᶜ ⊆
      {y | r^2 ≤ f y} := by
    intro y hy
    have hr : r ≤ |estimate y-truth| := by
      by_contra violation
      have h := abs_lt.mp (lt_of_not_ge violation)
      exact hy ⟨by linarith only [h.2], by linarith only [h.1]⟩
    exact ((sq_le_sq₀ positive.le (abs_nonneg _)).mpr hr).trans_eq (sq_abs _)
  have tail := mul_meas_ge_le_integral_of_nonneg (μ := P) (f := f)
    (ae_of_all _ (fun y => sq_nonneg _)) integrable (r^2)
  apply (le_div_iff₀ (sq_pos_of_pos positive)).mpr
  rw [mul_comm]
  exact (mul_le_mul_of_nonneg_left (measureReal_mono hence) (sq_nonneg _)).trans (tail.trans bound)

variable [DecidableEq A] [DecidableEq J]

def family (rows : Finset I) (uses : I → Finset A) (target radius : I → ℝ)
    (weight : I → A → ℝ) (lo hi : I → Y → ℝ) (al au : A → Y → ℝ) : Set Y :=
  ⋂ i ∈ rows, covers
    (fun z => lower (uses i) (lo i z) (radius i) (weight i) (fun a => al a z))
    (fun z => upper (uses i) (hi i z) (radius i) (weight i) (fun a => au a z))
    (target i)

/-- The finite family is a measurable coverage event on the joint record. -/
theorem familyMeasurable (rows : Finset I) (uses : I → Finset A) (target radius : I → ℝ)
    (weight : I → A → ℝ) (lo hi : I → Y → ℝ) (al au : A → Y → ℝ)
    (baseMeas : ∀ i ∈ rows, Measurable (lo i) ∧ Measurable (hi i))
    (anchorMeas : ∀ a ∈ rows.biUnion uses, Measurable (al a) ∧ Measurable (au a)) :
    MeasurableSet (family rows uses target radius weight lo hi al au) := by
  refine rows.measurableSet_biInter (fun i hiRow => ?_)
  have am a (ha : a ∈ uses i) := anchorMeas a (Finset.mem_biUnion.mpr ⟨i, hiRow, ha⟩)
  have low : Measurable (fun z => lower (uses i) (lo i z) (radius i) (weight i)
      (fun a => al a z)) :=
    ((baseMeas i hiRow).1.add (Finset.measurable_fun_sum _ (fun a ha =>
       measurable_const.mul (am a ha).1))).sub measurable_const
  have high : Measurable (fun z => upper (uses i) (hi i z) (radius i) (weight i)
      (fun a => au a z)) :=
    ((baseMeas i hiRow).2.add (Finset.measurable_fun_sum _ (fun a ha =>
       measurable_const.mul (am a ha).2))).add measurable_const
  exact (measurableSet_le low measurable_const).inter (measurableSet_le measurable_const high)

/-- Only use IDs needed by at least one requested row. Base noise blocks
may certify more than one baseline on a joint event (e.g. all targets of a
bin/window); an ordinary marginal band certifies just its own baseline. -/
theorem jointTargets (P : Measure Y) [IsProbabilityMeasure P]
    (rows : Finset I) (uses : I → Finset A) (noiseId : I → J)
    (noise : J → Set Y) (alpha : J → ℝ) (beta : A → ℝ)
    (base target radius : I → ℝ) (weight : I → A → ℝ) (anchor : A → ℝ)
    (lo hi : I → Y → ℝ) (al au : A → Y → ℝ)
    (baseMeas : ∀ i ∈ rows, Measurable (lo i) ∧ Measurable (hi i))
    (noiseMeas : ∀ j ∈ rows.image noiseId, MeasurableSet (noise j))
    (noiseMiss : ∀ j ∈ rows.image noiseId, P.real (noise j)ᶜ ≤ alpha j)
    (anchorMeas : ∀ a ∈ rows.biUnion uses, Measurable (al a) ∧ Measurable (au a))
    (anchorMiss : ∀ a ∈ rows.biUnion uses, P.real (covers (al a) (au a) (anchor a))ᶜ ≤ beta a)
    (baseCovered : ∀ i ∈ rows, ∀ y ∈ noise (noiseId i), y ∈ covers (lo i) (hi i) (base i))
    (nonneg : ∀ i ∈ rows, ∀ a ∈ uses i, 0 ≤ weight i a)
    (transport : ∀ i ∈ rows,
      |target i - (base i + ∑ a ∈ uses i, weight i a * anchor a)| ≤ radius i) :
    MeasurableSet (family rows uses target radius weight lo hi al au) ∧
    1 - (∑ j ∈ rows.image noiseId, alpha j) - (∑ a ∈ rows.biUnion uses, beta a) ≤
      P.real (family rows uses target radius weight lo hi al au) := by
  classical
  refine ⟨familyMeasurable rows uses target radius weight lo hi al au baseMeas anchorMeas, ?_⟩
  let c (a : A) := covers (al a) (au a) (anchor a)
  let E := ⋃ j ∈ rows.image noiseId, (noise j)ᶜ
  let F := ⋃ a ∈ rows.biUnion uses, (c a)ᶜ
  have mE : MeasurableSet E := Finset.measurableSet_biUnion _ (fun j hj => (noiseMeas j hj).compl)
  have mF : MeasurableSet F := by
    refine Finset.measurableSet_biUnion _ (fun a ha => MeasurableSet.compl ?_)
    exact (measurableSet_le (anchorMeas a ha).1 measurable_const).inter
      (measurableSet_le measurable_const (anchorMeas a ha).2)
  have probE : P.real E ≤ ∑ j ∈ rows.image noiseId, alpha j :=
    (measureReal_biUnion_finset_le ..).trans (Finset.sum_le_sum noiseMiss)
  have probF : P.real F ≤ ∑ a ∈ rows.biUnion uses, beta a :=
    (measureReal_biUnion_finset_le ..).trans (Finset.sum_le_sum anchorMiss)
  have prob := (measureReal_union_le (μ := P) E F).trans (add_le_add probE probF)
  have both : 1 - (∑ j ∈ rows.image noiseId, alpha j) - (∑ a ∈ rows.biUnion uses, beta a)
      ≤ P.real (E ∪ F)ᶜ := by
    rw [measureReal_compl (mE.union mF)]
    simp
    linarith
  refine both.trans (measureReal_mono ?_)
  intro y h
  refine Set.mem_iInter₂.mpr (fun i hiRow => ?_)
  have noE : y ∉ E := fun he => h (Or.inl he)
  have noF : y ∉ F := fun hf => h (Or.inr hf)
  have goodBase : y ∈ noise (noiseId i) := by
    by_contra x
    exact noE (Set.mem_iUnion₂.mpr ⟨_, Finset.mem_image_of_mem _ hiRow, x⟩)
  have good (a : A) (ha : a ∈ uses i) : y ∈ c a := by
    by_contra x
    exact noF (Set.mem_iUnion₂.mpr ⟨a, Finset.mem_biUnion.mpr ⟨i, hiRow, ha⟩, x⟩)
  have sumsLo := Finset.sum_le_sum (s := uses i) (fun a ha =>
    mul_le_mul_of_nonneg_left (good a ha).1 (nonneg i hiRow a ha))
  have sumsHi := Finset.sum_le_sum (s := uses i) (fun a ha =>
    mul_le_mul_of_nonneg_left (good a ha).2 (nonneg i hiRow a ha))
  have hb := baseCovered i hiRow y goodBase
  have hr := abs_le.mp (transport i hiRow)
  change _ ≤ target i ∧ target i ≤ _
  dsimp only [lower, upper]
  constructor <;> linarith only [hb.1, hb.2, hr.1, hr.2, sumsLo, sumsHi]

end CVTL.Identifiability.SimultaneousTargets
