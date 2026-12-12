import IntervalPower

/-! A window in which stage background and lift may both shift by a common
constant (CoupledTargets.calibration_gauge and shifted_ledger). At fixed
baseline and noise law the record law P is common, N is unchanged, and the
window Q₂ labels are q+d₀ and q+d₁. If auxiliary anchor readings belong to
the record, equality of their JOINT law is required as well. -/

namespace CVTL.Identifiability.ReferencePrior
open MeasureTheory IntervalPower
variable {Y : Type*} [MeasurableSpace Y]

/-- At every window this is an upper bound on prior-weighted coverage when
the prior assigns the two admissible calibrations weights p and 1-p.
Concentration on the dominant calibration permits high prior-average coverage
even with intervals always narrower than the gauge separation. -/
theorem mixtureCoverage (P : Measure Y) [IsProbabilityMeasure P]
    (lo hi : Y → ℝ) (hl : Measurable lo) (hh : Measurable hi)
    (q d₀ d₁ p : ℝ) (p₀ : 0 ≤ p) (p₁ : p ≤ 1) :
    p * P.real (covers lo hi (q+d₀)) + (1-p) * P.real (covers lo hi (q+d₁)) ≤
      max p (1-p) + min p (1-p) * P.real {y | |d₀-d₁| ≤ hi y-lo y} := by
  let c₀ := P.real (covers lo hi (q+d₀))
  let c₁ := P.real (covers lo hi (q+d₁))
  let w := P.real {y | |d₀-d₁| ≤ hi y-lo y}
  have raw := widthFloor P P lo hi hl hh (q+d₀) (q+d₁)
    (1-c₀) (1-c₁) (1-c₁) (by change 1-(1-c₀) ≤ c₀; linarith)
    (by change 1-(1-c₁) ≤ c₁; linarith) (fun _ _ h => h)
  rw [show (q+d₀)-(q+d₁) = d₀-d₁ by ring] at raw
  have sum : c₀+c₁ ≤ 1+w := by dsimp [w]; linarith only [raw]
  have h₀ : c₀ ≤ 1 := measureReal_le_one
  have h₁ : c₁ ≤ 1 := measureReal_le_one
  change p*c₀ + (1-p)*c₁ ≤ max p (1-p) + min p (1-p)*w
  by_cases hp : p ≤ 1-p
  · rw [max_eq_right hp, min_eq_left hp]
    linarith only [mul_le_mul_of_nonneg_left sum p₀,
      mul_le_mul_of_nonneg_left h₁ (sub_nonneg.mpr hp)]
  · have hp' := le_of_not_ge hp
    rw [max_eq_left hp', min_eq_right hp']
    linarith only [mul_le_mul_of_nonneg_left sum (sub_nonneg.mpr p₁),
      mul_le_mul_of_nonneg_left h₀ (sub_nonneg.mpr hp')]

/-- A common deterministically bounded calibration d adds its two endpoints
to the baseline interval. The coverage hypothesis must hold in the relevant
world for the baseline target. No probabilistic model of d is necessary. -/
theorem widenForAnchor (P : Measure Y) [IsProbabilityMeasure P] (lo hi : Y → ℝ)
    {q d a b coverage : ℝ} (hd : d ∈ Set.Icc a b)
    (hc : coverage ≤ P.real (covers lo hi q)) :
    coverage ≤ P.real (covers (fun y => lo y+a) (fun y => hi y+b) (q+d)) := by
  refine hc.trans (measureReal_mono ?_)
  intro y h
  exact ⟨add_le_add h.1 hd.1, add_le_add h.2 hd.2⟩

/-- A random calibration band is itself a coverage event on the full joint
record. Adding endpoints costs at most α+β in total miss probability; the
target interval and calibration band may use dependent data. -/
theorem widenForMeasuredAnchor (P : Measure Y) [IsProbabilityMeasure P]
    (lo hi a b : Y → ℝ) (hl : Measurable lo) (hh : Measurable hi)
    (ha : Measurable a) (hb : Measurable b) {q d α β : ℝ}
    (cq : 1-α ≤ P.real (covers lo hi q)) (cd : 1-β ≤ P.real (covers a b d)) :
    1-α-β ≤ P.real (covers (fun y => lo y+a y) (fun y => hi y+b y) (q+d)) := by
  let Q := covers lo hi q
  let D := covers a b d
  have mq : MeasurableSet Q :=
    (measurableSet_le hl measurable_const).inter (measurableSet_le measurable_const hh)
  have md : MeasurableSet D :=
    (measurableSet_le ha measurable_const).inter (measurableSet_le measurable_const hb)
  have union := measureReal_union_le (μ := P) Qᶜ Dᶜ
  rw [← Set.compl_inter, measureReal_compl (mq.inter md),
    measureReal_compl mq, measureReal_compl md] at union
  have joint : 1-α-β ≤ P.real (Q ∩ D) := by
    change 1-α ≤ P.real Q at cq
    change 1-β ≤ P.real D at cd
    simp at union
    linarith only [union, cq, cd]
  refine joint.trans (measureReal_mono ?_)
  intro y h
  exact ⟨add_le_add h.1.1 h.2.1, add_le_add h.1.2 h.2.2⟩

end CVTL.Identifiability.ReferencePrior
