import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.Tactic.Ring

/-! Deterministic sensitivity of the exact window targets. Two admissible
balance records may represent two parameter points or truth and approximation.
Energy bounds are in joules; every output bound is in watts. The experiment
fixes the positive duration. Timing errors and model discrepancy require their
own bounds before using this result. -/

namespace CVTL.Identifiability.TargetBudget

structure Energies where
  heater : ℝ
  objectStore : ℝ
  stageStore : ℝ
  objectBackground : ℝ
  stageBackground : ℝ

def Energies.objectNet (e : Energies) : ℝ := e.heater - e.objectStore
def Energies.contact (e : Energies) : ℝ := e.objectNet + e.objectBackground
def Energies.combinedNet (e : Energies) : ℝ := e.objectNet - e.stageStore
def Energies.reference (e : Energies) : ℝ := e.combinedNet + e.objectBackground + e.stageBackground

private theorem subGap (a a' b b' : ℝ) :
    |(a - b) - (a' - b')| ≤ |a - a'| + |b - b'| := by
  rw [show (a - b) - (a' - b') = (a - a') - (b - b') by ring]
  simpa only [sub_eq_add_neg, abs_neg] using abs_add_le (a - a') (-(b - b'))

private theorem addGap (a a' b b' : ℝ) :
    |(a + b) - (a' + b')| ≤ |a - a'| + |b - b'| := by
  rw [show (a + b) - (a' + b') = (a - a') + (b - b') by ring]
  exact abs_add_le ..

private theorem perSecond {a b ε duration : ℝ} (positive : 0 < duration)
    (bound : |a - b| ≤ ε) :
    |a / duration - b / duration| ≤ ε / duration := by
  rw [← sub_div, abs_div, abs_of_pos positive]
  exact div_le_div_of_nonneg_right bound positive.le

/-- For equal positive duration, a separate deterministic uncertainty budget
for each output. Zero bounds express known inputs shared by both records. -/
theorem pairwiseBounds (x y : Energies) {duration εh εobj εstage εbobj εbstage : ℝ}
    (positive : 0 < duration)
    (heater : |x.heater - y.heater| ≤ εh)
    (objectStore : |x.objectStore - y.objectStore| ≤ εobj)
    (stageStore : |x.stageStore - y.stageStore| ≤ εstage)
    (objectBackground : |x.objectBackground - y.objectBackground| ≤ εbobj)
    (stageBackground : |x.stageBackground - y.stageBackground| ≤ εbstage) :
    |x.objectNet / duration - y.objectNet / duration| ≤ (εh + εobj) / duration ∧
    |x.contact / duration - y.contact / duration| ≤ (εh + εobj + εbobj) / duration ∧
    |x.combinedNet / duration - y.combinedNet / duration| ≤ (εh + εobj + εstage) / duration ∧
    |x.reference / duration - y.reference / duration| ≤
      (εh + εobj + εstage + εbobj + εbstage) / duration := by
  have obj : |x.objectNet - y.objectNet| ≤ εh + εobj :=
    (subGap ..).trans (add_le_add heater objectStore)
  have qc : |x.contact - y.contact| ≤ εh + εobj + εbobj :=
    (addGap ..).trans (add_le_add obj objectBackground)
  have net : |x.combinedNet - y.combinedNet| ≤ εh + εobj + εstage :=
    (subGap ..).trans (add_le_add obj stageStore)
  have ref : |x.reference - y.reference| ≤ εh + εobj + εstage + εbobj + εbstage :=
    (addGap ..).trans (add_le_add ((addGap ..).trans (add_le_add net objectBackground)) stageBackground)
  exact ⟨perSecond positive obj, perSecond positive qc, perSecond positive net, perSecond positive ref⟩

open MeasureTheory in
/-- Two worlds with the same observation law and different targets impose a
    floor on worst-case mean absolute estimation error, at any noise level. -/
theorem sameLawErrorFloor {Y : Type*} [MeasurableSpace Y]
    (law : Measure Y) [IsProbabilityMeasure law] (estimate : Y → ℝ) (a b : ℝ)
    (errA : Integrable (fun y => |estimate y - a|) law)
    (errB : Integrable (fun y => |estimate y - b|) law) :
    |a - b| / 2 ≤ max (∫ y, |estimate y - a| ∂law) (∫ y, |estimate y - b| ∂law) := by
  have pointwise (y : Y) : |a - b| ≤ |estimate y - a| + |estimate y - b| := by
    calc
      |a - b| ≤ |a - estimate y| + |estimate y - b| := abs_sub_le _ _ _
      _ = _ := by rw [abs_sub_comm a]
  have mass := integral_mono (integrable_const |a - b|) (errA.add errB) pointwise
  have summed : |a - b| ≤ (∫ y, |estimate y - a| ∂law) + (∫ y, |estimate y - b| ∂law) := by
    simpa [integral_add errA errB] using mass
  linarith [le_max_left (∫ y, |estimate y - a| ∂law) (∫ y, |estimate y - b| ∂law),
    le_max_right (∫ y, |estimate y - a| ∂law) (∫ y, |estimate y - b| ∂law)]

end CVTL.Identifiability.TargetBudget
