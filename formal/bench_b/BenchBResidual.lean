import BenchAResidual

namespace CVTL.BenchBResidual

open Set MeasureTheory

private noncomputable def pulse (l r p : ℝ) : ℝ → ℝ :=
  (Ico l r).indicator (fun _ => p)

/-- Right-continuous held heater. The zero level includes both 0 and 450 s. -/
noncomputable def heater (t : ℝ) : ℝ :=
  pulse 12 58 9 t + pulse 58 165 1 t + pulse 165 245 5 t + pulse 245 275 4 t

noncomputable def overlap (a b l r : ℝ) := max 0 (min b r - max a l)

noncomputable def heldEnergy (a b : ℝ) : ℝ :=
  9 * overlap a b 12 58 + overlap a b 58 165 +
  5 * overlap a b 165 245 + 4 * overlap a b 245 275

private theorem pulseIntegral {a b : ℝ} (hab : a ≤ b) (l r p : ℝ) :
    (∫ t in a..b, pulse l r p t) = p * overlap a b l r := by
  rw [intervalIntegral.integral_of_le hab, ← integral_Ico_eq_integral_Ioc]
  unfold pulse overlap
  rw [setIntegral_indicator measurableSet_Ico, Ico_inter_Ico, setIntegral_const,
    Real.volume_real_Ico]
  change max (min b r - max a l) 0 * p = _
  rw [max_comm, mul_comm]

theorem heldIntegral {a b : ℝ} (hab : a ≤ b) :
    (∫ t in a..b, heater t) = heldEnergy a b := by
  have int (l r p : ℝ) : IntervalIntegrable (pulse l r p) volume a b := by
    apply Integrable.intervalIntegrable
    exact (integrable_indicator_iff measurableSet_Ico).mpr (integrableOn_const (by simp))
  unfold heater heldEnergy
  rw [intervalIntegral.integral_add (((int _ _ _).add (int _ _ _)).add (int _ _ _)) (int _ _ _),
    intervalIntegral.integral_add ((int _ _ _).add (int _ _ _)) (int _ _ _),
    intervalIntegral.integral_add (int _ _ _) (int _ _ _)]
  simp only [pulseIntegral hab, one_mul]

/-- Three object-node enthalpies, integrated object background and integrated
object-to-stage contact energy, all in joules. -/
structure Saved where
  h₀ : ℝ
  h₁ : ℝ
  h₂ : ℝ
  background : ℝ
  contact : ℝ

noncomputable def aggregate (s : Saved) : BenchAResidual.Saved :=
  ⟨s.h₀ + s.h₁ + s.h₂, s.background, s.contact⟩

noncomputable def savedNumerator (a b : ℝ) (left right : Saved) :=
  heldEnergy a b + (right.background - left.background) -
    ((right.h₀-left.h₀) + (right.h₁-left.h₁) + (right.h₂-left.h₂)) -
    (right.contact-left.contact)

/-- Integrated nodal equations. Internal link energies cancel even on a
window crossing a power knot. The background and contact arguments are the
physical energy integrals on this same window. -/
theorem referenceZero {a b d₀ d₁ d₂ link₀₁ link₁₂ bg contact : ℝ}
    (ordered : a ≤ b)
    (first : d₀ = (∫ t in a..b, heater t) - link₀₁)
    (middle : d₁ = link₀₁ - link₁₂)
    (last : d₂ = link₁₂ + bg - contact) :
    heldEnergy a b + bg - (d₀ + d₁ + d₂) - contact = 0 := by
  rw [first, middle, last, heldIntegral ordered]
  ring

/-- Under exact object balance the saved numerator is the signed cumulative
increment defect. Its value places no componentwise bound on the state errors. -/
theorem savedNumerator_eq_defect {a b bg deltaH contact : ℝ} (left right : Saved)
    (zero : heldEnergy a b + bg - deltaH - contact = 0) :
    savedNumerator a b left right =
      BenchAResidual.energyDefect (aggregate left) (aggregate right) bg deltaH contact := by
  unfold savedNumerator BenchAResidual.energyDefect aggregate
  dsimp only
  linear_combination zero

theorem reportedSplit {a b bg deltaH contact : ℝ} (left right : Saved) (reported : ℝ)
    (zero : heldEnergy a b + bg - deltaH - contact = 0) :
    reported = (reported - savedNumerator a b left right / (b-a)) +
      BenchAResidual.energyDefect (aggregate left) (aggregate right) bg deltaH contact / (b-a) := by
  rw [← savedNumerator_eq_defect left right zero, sub_add_cancel]

theorem reportedBound {a b reported arithmeticW defectJ : ℝ} {left right : Saved}
    (ordered : a < b)
    (arithmetic : |reported - savedNumerator a b left right / (b-a)| ≤ arithmeticW)
    (energy : |savedNumerator a b left right| ≤ defectJ) :
    |reported| ≤ arithmeticW + defectJ / (b-a) := by
  have bound := abs_add_le (reported - savedNumerator a b left right / (b-a))
    (savedNumerator a b left right / (b-a))
  rw [sub_add_cancel, abs_div, abs_of_pos (sub_pos.mpr ordered)] at bound
  exact bound.trans (add_le_add arithmetic (div_le_div_of_nonneg_right energy (sub_nonneg.mpr ordered.le)))

end CVTL.BenchBResidual
