import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.Tactic.Linarith

namespace CVTL.Identifiability.ReferenceCells
open MeasureTheory Set
open scoped Interval NNReal

/-- Elapsed-time integral of the distance from the cell midpoint. -/
theorem midpointDistance {a b : ℝ} (ordered : a ≤ b) :
    (∫ t in a..b, |t-(a+b)/2|) = (b-a)^2/4 := by
  let m := (a+b)/2
  have hm : m ∈ Icc a b := ⟨by dsimp [m]; linarith, by dsimp [m]; linarith⟩
  have wing (x : ℝ) : (∫ t in Ι m x, |t-m|) = (x-m)^2/2 := by
    simpa [sq_abs, one_add_one_eq_two] using
      integral_pow_abs_sub_uIoc (a := m) (b := x) 1
  have left := wing a
  have right := wing b
  rw [uIoc_of_ge hm.1, ← intervalIntegral.integral_of_le hm.1] at left
  rw [uIoc_of_le hm.2, ← intervalIntegral.integral_of_le hm.2] at right
  have cont : Continuous (fun t : ℝ => |t-m|) := (continuous_id.sub continuous_const).abs
  change (∫ t in a..b, |t-m|) = _
  rw [← intervalIntegral.integral_add_adjacent_intervals
    (cont.intervalIntegrable a m) (cont.intervalIntegrable m b), left, right]
  dsimp [m]
  ring

/-- First-order midpoint quadrature for a locally Lipschitz signal, with
no differentiability or curvature premise. -/
theorem midpointRemainder {g : ℝ → ℝ} {a b : ℝ} {r : ℝ≥0}
    (ordered : a ≤ b) (rate : LipschitzOnWith r g (Icc a b)) :
    |(∫ t in a..b, g t) - (b-a)*g ((a+b)/2)| ≤ r*(b-a)^2/4 := by
  let m := (a+b)/2
  have hm : m ∈ Icc a b := ⟨by dsimp [m]; linarith, by dsimp [m]; linarith⟩
  have ig : IntervalIntegrable g volume a b := rate.continuousOn.intervalIntegrable_of_Icc ordered
  have error (t : ℝ) (ht : t ∈ Icc a b) : |g t-g m| ≤ r*|t-m| := by
    simpa only [Real.dist_eq] using rate.dist_le_mul t ht m hm
  have hc : ContinuousOn (fun t => |g t-g m|) (Icc a b) :=
    (rate.continuousOn.sub continuousOn_const).abs
  have bound : Continuous (fun t : ℝ => (r : ℝ)*|t-m|) :=
    continuous_const.mul (continuous_id.sub continuous_const).abs
  calc
    |(∫ t in a..b, g t) - (b-a)*g m| = |∫ t in a..b, g t-g m| := by
      rw [intervalIntegral.integral_sub ig intervalIntegrable_const,
        intervalIntegral.integral_const, smul_eq_mul]
    _ ≤ ∫ t in a..b, |g t-g m| := intervalIntegral.abs_integral_le_integral_abs ordered
    _ ≤ ∫ t in a..b, (r : ℝ)*|t-m| := intervalIntegral.integral_mono_on ordered
      (hc.intervalIntegrable_of_Icc ordered) (bound.intervalIntegrable a b) error
    _ = r*(b-a)^2/4 := by
      rw [intervalIntegral.integral_const_mul, midpointDistance ordered]
      ring

/-- A calibrated midpoint watt band for a temperature-dependent background
gives a signed joule interval. The whole cell lies in the same calibration domain. -/
theorem midpointEnergy {f T : ℝ → ℝ} {a b l u : ℝ} {K r : ℝ≥0} {domain : Set ℝ}
    (ordered : a ≤ b) (temperatureRate : LipschitzOnWith r T (Icc a b))
    (calibrated : LipschitzOnWith K f domain) (covers : MapsTo T (Icc a b) domain)
    (mid : f (T ((a+b)/2)) ∈ Icc l u) :
    (∫ t in a..b, f (T t)) ∈
      Icc ((b-a)*l - (K:ℝ)*r*(b-a)^2/4) ((b-a)*u + (K:ℝ)*r*(b-a)^2/4) := by
  have err := abs_le.mp (midpointRemainder ordered (calibrated.comp temperatureRate covers))
  simp only [Function.comp_apply, NNReal.coe_mul] at err
  have hl := mul_le_mul_of_nonneg_left mid.1 (sub_nonneg.mpr ordered)
  have hu := mul_le_mul_of_nonneg_left mid.2 (sub_nonneg.mpr ordered)
  exact ⟨by linarith only [err.1, hl], by linarith only [err.2, hu]⟩

/-- Exact, test-only calibration. The two endpoint temperatures saturate their
rate bound, and the central calibration saturates both neighboring watt slopes. -/
theorem tentCalibration {T f : ℝ → ℝ}
    (temperature : LipschitzOnWith 1 T (Icc 0 2)) (start : T 0=8) (finish : T 2=10)
    (background : LipschitzOnWith (1/10) f (Icc 8 10))
    (cold : f 8=0) (peak : f 9=1/10) (warm : f 10=0) :
    (∀ t ∈ Icc (0:ℝ) 2, T t = 8+t) ∧
    (∀ t ∈ Icc (0:ℝ) 2, f (T t) = (1-|t-1|)/10) ∧
    (∫ t in (0:ℝ)..2, f (T t))/2 = 1/20 ∧ f ((∫ t in (0:ℝ)..2, T t)/2) = 1/10 := by
  have ramp (t : ℝ) (ht : t ∈ Icc (0:ℝ) 2) : T t = 8+t := by
    have left := temperature.dist_le_mul t ht 0 (by norm_num)
    have right := temperature.dist_le_mul t ht 2 (by norm_num)
    simp only [Real.dist_eq, NNReal.coe_one, one_mul, sub_zero, start, abs_of_nonneg ht.1] at left
    simp only [Real.dist_eq, NNReal.coe_one, one_mul, finish, abs_of_nonpos (sub_nonpos.mpr ht.2)] at right
    linarith only [(abs_le.mp left).2, (abs_le.mp right).1]
  have tent (t : ℝ) (ht : t ∈ Icc (0:ℝ) 2) : f (T t) = (1-|t-1|)/10 := by
    rw [ramp t ht]
    have supported : 8+t ∈ Icc (8:ℝ) 10 := ⟨by linarith [ht.1], by linarith [ht.2]⟩
    have slope (x : ℝ) (hx : x ∈ Icc (8:ℝ) 10) :
        |f (8+t)-f x| ≤ (1/10)*|8+t-x| := by
      simpa only [Real.dist_eq, NNReal.coe_div, NNReal.coe_one, NNReal.coe_ofNat] using
        background.dist_le_mul (8+t) supported x hx
    have mid := slope 9 (by norm_num)
    rw [peak, show 8+t-9=t-1 by ring] at mid
    rcases le_total t 1 with h|h
    · have hleft := slope 8 (by norm_num)
      rw [cold, sub_zero, show 8+t-8=t by ring, abs_of_nonneg ht.1] at hleft
      rw [abs_of_nonpos (sub_nonpos.mpr h)] at mid ⊢
      linarith only [(abs_le.mp mid).1, (abs_le.mp hleft).2]
    · have hright := slope 10 (by norm_num)
      rw [warm, sub_zero, show 8+t-10=t-2 by ring, abs_of_nonpos (sub_nonpos.mpr ht.2)] at hright
      rw [abs_of_nonneg (sub_nonneg.mpr h)] at mid ⊢
      linarith only [(abs_le.mp mid).1, (abs_le.mp hright).2]
  have ordered : (0:ℝ) ≤ 2 := by norm_num
  have useRamp : (∫ t in (0:ℝ)..2, T t) = ∫ t : ℝ in 0..2, 8+t :=
    intervalIntegral.integral_congr ((uIcc_of_le ordered) ▸ ramp)
  have useTent : (∫ t in (0:ℝ)..2, f (T t)) = ∫ t : ℝ in 0..2, (1-|t-1|)/10 :=
    intervalIntegral.integral_congr ((uIcc_of_le ordered) ▸ tent)
  have area := midpointDistance ordered
  rw [show ((0:ℝ)+2)/2=1 by norm_num, show ((2:ℝ)-0)^2/4=1 by norm_num] at area
  have cont : Continuous (fun t : ℝ => |t-1|) := (continuous_id.sub continuous_const).abs
  refine ⟨ramp, tent, ?_, ?_⟩
  · rw [useTent, intervalIntegral.integral_div, intervalIntegral.integral_sub
      intervalIntegrable_const (cont.intervalIntegrable 0 2), intervalIntegral.integral_const, area]
    norm_num
  · rw [useRamp, intervalIntegral.integral_add (f := fun _ : ℝ => 8) (g := fun t : ℝ => t) intervalIntegrable_const
      (continuous_id.intervalIntegrable 0 2), intervalIntegral.integral_const, integral_id]
    norm_num [smul_eq_mul, peak]

/-- One simultaneous witness of the temperature and calibration premises. -/
theorem tentCalibrationWitness : ∃ T f : ℝ → ℝ, LipschitzOnWith 1 T (Icc 0 2) ∧ T 0=8 ∧ T 2=10 ∧
    LipschitzOnWith (1/10) f (Icc 8 10) ∧ f 8=0 ∧ f 9=1/10 ∧ f 10=0 := by
  refine ⟨fun t => 8+t, fun x => (1-|x-9|)/10, ?_, by norm_num, by norm_num, ?_, by norm_num,
    by norm_num, by norm_num⟩
  · apply LipschitzOnWith.of_dist_le_mul
    intro x hx y hy
    simp [Real.dist_eq]
  · apply LipschitzOnWith.of_dist_le_mul
    intro x hx y hy
    simp only [Real.dist_eq, NNReal.coe_div, NNReal.coe_one, NNReal.coe_ofNat]
    have triangle := abs_abs_sub_abs_le_abs_sub (y-9) (x-9)
    rw [show (y-9)-(x-9) = -(x-y) by ring, abs_neg] at triangle
    rw [show (1-|x-9|)/10-(1-|y-9|)/10=(|y-9|-|x-9|)/10 by ring, abs_div]
    norm_num
    linarith only [triangle]

end CVTL.Identifiability.ReferenceCells
