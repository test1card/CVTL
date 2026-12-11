import ReferenceMidpoint
import Mathlib.Analysis.Normed.Group.AddCircle
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Periodic

namespace CVTL.Identifiability.HeaterEnergy
open Set MeasureTheory

/-- A one-ohm voltage and current waveform in the range [1/2,3/2].
The norm on the unit circle is distance to the nearest integer. -/
noncomputable def triangle (t : ℝ) : ℝ := 1/2+2*‖(t : AddCircle (1:ℝ))‖

/-- Any one-second aperture yields 1 for both channels, independently of
its start; the simultaneous product integrates to 13/12 J on every period. -/
theorem periodicAperture : LipschitzWith 2 triangle ∧
    (∀ t, triangle t ∈ Icc (1/2:ℝ) (3/2)) ∧ ∀ s : ℝ,
      (∫ t in s..s+1, triangle t) = 1 ∧ (∫ t in s..s+1, (triangle t)^2) = 13/12 := by
  have period : Function.Periodic triangle 1 := fun t => by simp [triangle]
  have center {t : ℝ} (ht : t ∈ Icc (-(1/2):ℝ) (1/2)) : triangle t = 1/2+2*|t| := by
    unfold triangle
    rw [(AddCircle.norm_coe_eq_abs_iff (1:ℝ) one_ne_zero).mpr (by simpa using abs_le.mpr ht)]
  have dom : (-(1/2):ℝ) ≤ 1/2 := by norm_num
  have area := ReferenceCells.midpointDistance dom
  rw [show (-(1/2:ℝ)+1/2)/2=0 by norm_num, show ((1/2:ℝ) - -(1/2))^2/4=1/4 by norm_num] at area
  simp only [sub_zero] at area
  have ca : Continuous (fun t : ℝ => 2*|t|) := continuous_const.mul continuous_abs
  have cq : Continuous (fun t : ℝ => 4*t^2) := continuous_const.mul (continuous_id.pow 2)
  have curve : (∫ t : ℝ in -(1/2)..1/2, triangle t) = 1 := by
    rw [intervalIntegral.integral_congr ((uIcc_of_le dom) ▸ fun t ht => center ht),
      intervalIntegral.integral_add intervalIntegrable_const (ca.intervalIntegrable _ _),
      intervalIntegral.integral_const, intervalIntegral.integral_const_mul, area]
    norm_num
  have square : (∫ t : ℝ in -(1/2)..1/2, (triangle t)^2) = 13/12 := by
    have expand (t : ℝ) (ht : t ∈ Icc (-(1/2):ℝ) (1/2)) :
        (triangle t)^2 = (1/4+2*|t|)+4*t^2 := by
      rw [center ht]
      nlinarith only [sq_abs t]
    rw [intervalIntegral.integral_congr ((uIcc_of_le dom) ▸ expand),
      intervalIntegral.integral_add (f := fun t : ℝ => 1/4 + 2*|t|)
        (g := fun t : ℝ => 4*t^2) ((continuous_const.add ca).intervalIntegrable _ _)
        (cq.intervalIntegrable _ _),
      intervalIntegral.integral_add intervalIntegrable_const (ca.intervalIntegrable _ _),
      intervalIntegral.integral_const, intervalIntegral.integral_const_mul,
      intervalIntegral.integral_const_mul, integral_pow, area]
    norm_num
  refine ⟨?_, ?_, ?_⟩
  · apply LipschitzWith.of_dist_le_mul
    intro x y
    have projected : ‖((x-y : ℝ) : AddCircle (1:ℝ))‖ ≤ ‖x-y‖ :=
      QuotientAddGroup.norm_mk_le_norm
    have gap := abs_norm_sub_norm_le ((x : AddCircle (1:ℝ))) ((y : AddCircle (1:ℝ)))
    change |(1/2+2*‖(x : AddCircle (1:ℝ))‖)-(1/2+2*‖(y : AddCircle (1:ℝ))‖)| ≤ _
    rw [show (1/2+2*‖(x : AddCircle (1:ℝ))‖)-(1/2+2*‖(y : AddCircle (1:ℝ))‖)
      = 2*(‖(x : AddCircle (1:ℝ))‖-‖(y : AddCircle (1:ℝ))‖) by ring, abs_mul]
    rw [abs_of_nonneg (by norm_num : (0:ℝ) ≤ 2), Real.dist_eq, NNReal.coe_ofNat]
    exact mul_le_mul_of_nonneg_left (gap.trans projected) (by norm_num)
  · intro t
    have cap := AddCircle.norm_le_half_period (1:ℝ) (x := (t : AddCircle (1:ℝ))) one_ne_zero
    norm_num at cap
    exact ⟨by unfold triangle; linarith [norm_nonneg (t : AddCircle (1:ℝ))],
      by unfold triangle; linarith⟩
  · intro s
    have sqPeriod : Function.Periodic (fun t : ℝ => (triangle t)^2) 1 := fun t => congrArg (fun v : ℝ => v^2) (period t)
    rw [period.intervalIntegral_add_eq s (-(1/2)), sqPeriod.intervalIntegral_add_eq s (-(1/2)),
      show -(1/2:ℝ)+1=1/2 by norm_num]
    exact ⟨curve,square⟩

theorem independentAperturePhases (voltageStart currentStart energyStart : ℝ) :
    (∫ t in voltageStart..voltageStart+1, triangle t) =
        (∫ _ : ℝ in voltageStart..voltageStart+1, (1:ℝ)) ∧
    (∫ t in currentStart..currentStart+1, triangle t) =
        (∫ _ : ℝ in currentStart..currentStart+1, (1:ℝ)) ∧
    (∫ t in energyStart..energyStart+1, (triangle t)^2) -
        (∫ _ : ℝ in energyStart..energyStart+1, (1:ℝ)^2) = 1/12 := by
  rw [(periodicAperture.2.2 voltageStart).1, (periodicAperture.2.2 currentStart).1,
    (periodicAperture.2.2 energyStart).2]
  simp [intervalIntegral.integral_const, smul_eq_mul]
  norm_num

/-- Identical aperture records cannot distinguish the two energies. -/
theorem oneSecondEnergyErrorFloor (estimate : ℝ) :
    (1/24 : ℝ) ≤ max |estimate - 1| |estimate - 13/12| := by
  have gap := abs_sub_le (13/12 : ℝ) estimate 1
  rw [abs_sub_comm (13/12 : ℝ) estimate] at gap
  norm_num at gap
  linarith only [gap, le_max_left |estimate - 1| |estimate - 13/12|,
    le_max_right |estimate - 1| |estimate - 13/12|]

end CVTL.Identifiability.HeaterEnergy
