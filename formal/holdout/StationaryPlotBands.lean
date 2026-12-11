import ReferenceCells
import StationaryWindowMean
import SignedStorage
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-! Horizontal and vertical coordinates of a stationary-window plot point.
The temperature is the elapsed-time mean of one certified T₂ trace. All
energy terms refer to the same window and use the stated sign convention. -/

namespace CVTL.Holdout.StationaryPlotBands

open Set MeasureTheory CVTL.Identifiability CVTL.Identifiability.StationaryRepeat
open scoped NNReal

/-- Integrating continuous bounding curves and dividing by the duration
    encloses the time mean of any integrable trace between them. -/
theorem meanBetweenEnvelopes {T low high : ℝ → ℝ} {a b : ℝ} (width : a < b)
    (trace : IntervalIntegrable T volume a b)
    (loCont : ContinuousOn low (Icc a b)) (hiCont : ContinuousOn high (Icc a b))
    (bound : ∀ t ∈ Icc a b, T t ∈ Icc (low t) (high t)) :
    windowMean T a b ∈ Icc (windowMean low a b) (windowMean high a b) := by
  have dur := (sub_pos.mpr width).le
  exact ⟨div_le_div_of_nonneg_right (intervalIntegral.integral_mono_on width.le
    (loCont.intervalIntegrable_of_Icc width.le) trace (fun t ht => (bound t ht).1)) dur,
    div_le_div_of_nonneg_right (intervalIntegral.integral_mono_on width.le trace
    (hiCont.intervalIntegrable_of_Icc width.le) (fun t ht => (bound t ht).2)) dur⟩

/-- The measured physical T₂ trace only needs its certified rate on a domain
    covering the samples and the window. The two cone envelopes are continuous. -/
theorem thermometerMeanBand {ι : Type*} (rows : Finset ι) (present : rows.Nonempty)
    (s lo hi : ι → ℝ) (r : ℝ≥0) {T : ℝ → ℝ} {domain : Set ℝ} {a b : ℝ}
    (width : a < b) (window : Icc a b ⊆ domain) (rate : LipschitzOnWith r T domain)
    (samples : ∀ i ∈ rows, s i ∈ domain) (readings : ∀ i ∈ rows, T (s i) ∈ Icc (lo i) (hi i)) :
    windowMean T a b ∈ Icc (windowMean (ThermometerSupport.lower rows present s lo r) a b)
      (windowMean (ThermometerSupport.upper rows present s hi r) a b) := by
  obtain ⟨lower, upper⟩ := ThermometerSupport.envelopeLipschitz rows present s lo hi r
  exact meanBetweenEnvelopes width ((rate.continuousOn.mono window).intervalIntegrable_of_Icc width.le)
    lower.continuous.continuousOn upper.continuous.continuousOn fun _ ht =>
      ThermometerSupport.boundsOn rows present s lo hi r rate samples readings (window ht)

/-- An affine branch integrates exactly to the trapezoid on its own time cell.
    `integral_id` is Mathlib's exact interval integral of the identity function. -/
theorem affineCellTrapezoid (f : ℝ → ℝ) {a b m c : ℝ} (order : a ≤ b)
    (branch : ∀ t ∈ Icc a b, f t = m*t+c) :
    (∫ t in a..b, f t) = (b-a)*(f a+f b)/2 := by
  have agree : EqOn f (fun t => m*t+c) (uIcc a b) := by
    rw [uIcc_of_le order]
    exact fun t ht => branch t ht
  rw [intervalIntegral.integral_congr agree,
    intervalIntegral.integral_add (f := fun t : ℝ => m*t) (g := fun _ => c)
      ((continuous_id.intervalIntegrable a b).const_mul m) intervalIntegrable_const,
    intervalIntegral.integral_const_mul, integral_id, intervalIntegral.integral_const,
    branch a (left_mem_Icc.mpr order), branch b (right_mem_Icc.mpr order), smul_eq_mul]
  ring

/-- Sum each affine cell with its own elapsed duration. The partition may be
    nonuniform and may include zero-duration cells. Breakpoints must cover every
    change of affine branch, including switches between thermometer cones. -/
theorem affineWindowMean (f : ℝ → ℝ) (time : ℕ → ℝ) (n : ℕ)
    (duration : time 0 < time n) (order : ∀ j < n, time j ≤ time (j+1))
    (branches : ∀ j < n, ∃ m c : ℝ, ∀ t ∈ Icc (time j) (time (j+1)), f t = m*t+c) :
    windowMean f (time 0) (time n) =
      (∑ j ∈ Finset.range n, (time (j+1)-time j)*(f (time j)+f (time (j+1)))/2) /
      (time n-time 0) := by
  let area j := (time (j+1)-time j)*(f (time j)+f (time (j+1)))/2
  have integrable (j) (hj : j < n) : IntervalIntegrable f volume (time j) (time (j+1)) := by
    obtain ⟨m, c, branch⟩ := branches j hj
    have affine : Continuous (fun t : ℝ => m*t+c) := (continuous_const.mul continuous_id).add continuous_const
    exact (affine.continuousOn.congr branch).intervalIntegrable_of_Icc (order j hj)
  have exactCell (j) (hj : j < n) : (∫ t in time j..time (j+1), f t) ∈ Icc (area j) (area j) := by
    obtain ⟨_, _, branch⟩ := branches j hj
    rw [affineCellTrapezoid f (order j hj) branch]
    exact ⟨le_rfl, le_rfl⟩
  have exactArea := ReferenceCells.sumCellEnergy time area area f n integrable exactCell
  apply (div_left_inj' (sub_pos.mpr duration).ne').mpr
  exact le_antisymm exactArea.2 exactArea.1

/-- Positive storage gains reduce available load power; a signed correction
    in joules maps it into the declared reference regime. -/
theorem plottedPower (e : TargetBudget.Energies) {duration hL hU oL oU sL sU ref rL rU : ℝ}
    (positive : 0 < duration) (heater : e.heater ∈ Icc hL hU)
    (objectStore : e.objectStore ∈ Icc oL oU) (stageStore : e.stageStore ∈ Icc sL sU)
    (correction : ref ∈ Icc rL rU) :
    e.heater/duration - e.objectStore/duration - e.stageStore/duration + ref/duration ∈
      Icc ((hL-oU-sU+rL)/duration) ((hU-oL-sL+rU)/duration) := by
  have net := SignedStorage.netPower e positive heater objectStore stageStore
  have reference : ref/duration ∈ Icc (rL/duration) (rU/duration) :=
    ⟨div_le_div_of_nonneg_right correction.1 positive.le, div_le_div_of_nonneg_right correction.2 positive.le⟩
  simpa only [mem_Icc, TargetBudget.Energies.combinedNet, TargetBudget.Energies.objectNet, sub_div, add_div]
    using And.intro (add_le_add net.1 reference.1) (add_le_add net.2 reference.2)

/-- Available load power in the actual regime uses zero reference correction. -/
theorem actualRegimePower (e : TargetBudget.Energies) {duration hL hU oL oU sL sU : ℝ}
    (positive : 0 < duration) (heater : e.heater ∈ Icc hL hU)
    (objectStore : e.objectStore ∈ Icc oL oU) (stageStore : e.stageStore ∈ Icc sL sU) :
    e.heater/duration - e.objectStore/duration - e.stageStore/duration ∈
      Icc ((hL-oU-sU)/duration) ((hU-oL-sL)/duration) := by
  simpa only [zero_div, add_zero] using plottedPower e positive heater objectStore stageStore
    (show (0 : ℝ) ∈ Icc 0 0 from ⟨le_rfl, le_rfl⟩)

/-- Midpoint and symmetric half-width encode the full interval on either axis. -/
theorem midpointHalfWidth (value lo hi : ℝ) :
    value ∈ Icc lo hi ↔ |value-(lo+hi)/2| ≤ (hi-lo)/2 := by
  rw [mem_Icc, abs_le]
  constructor <;> rintro ⟨h₁, h₂⟩ <;> constructor <;> linarith

end CVTL.Holdout.StationaryPlotBands
