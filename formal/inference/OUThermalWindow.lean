import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.Linarith

namespace CVTL.OUThermalWindow

open Set MeasureTheory

/-- Integrated balance on a smooth segment. Splitting at held-input switches
    permits piecewise differentiable trajectories and integrable losses. -/
theorem segmentBalance {H C L : ℝ → ℝ} {a b D : ℝ}
    (ordered : a ≤ b) (cont : ContinuousOn H (Icc a b))
    (ode : ∀ t ∈ Ioo a b, HasDerivAt H (D - (C t + L t)) t)
    (contact : IntervalIntegrable C volume a b)
    (loss : IntervalIntegrable L volume a b) :
    H b - H a + (∫ t in a..b, C t) + (∫ t in a..b, L t) = D * (b-a) := by
  have balance := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le ordered cont ode
    (intervalIntegrable_const.sub (contact.add loss))
  rw [intervalIntegral.integral_sub intervalIntegrable_const (contact.add loss),
    intervalIntegral.integral_add contact loss, intervalIntegral.integral_const,
    smul_eq_mul] at balance
  linarith only [balance, mul_comm D (b-a)]

/-- The window starts after a known nonnegative storage. The contact integral
    is bounded by the signed surface forcing plus possible discharge of storage.
    Here contact and other losses denote the window integrals in joules. -/
theorem signedWindow {D a b storedStart storedEnd contact loss : ℝ}
    (window : a < b) (stop : 0 ≤ storedEnd)
    (initialBudget : storedStart ≤ D*a)
    (hc : 0 ≤ contact) (hl : 0 ≤ loss)
    (balance : storedEnd - storedStart + contact + loss = D*(b-a)) :
    0 ≤ contact/(b-a) ∧ contact/(b-a) ≤ D*b/(b-a) ∧
    |(storedEnd - storedStart)/(b-a)| ≤ max (D*a/(b-a)) D := by
  have duration := sub_pos.mpr window
  refine ⟨div_nonneg hc duration.le, (div_le_div_iff_of_pos_right duration).2 ?_, ?_⟩
  · rw [mul_sub] at balance
    linarith only [initialBudget, stop, hl, balance]
  · apply abs_le.mpr
    constructor
    · have lo : -(D*a/(b-a)) ≤ (storedEnd - storedStart)/(b-a) := by
        rw [← neg_div, div_le_div_iff_of_pos_right duration]
        linarith only [stop, initialBudget]
      exact (neg_le_neg (le_max_left _ _)).trans lo
    · apply le_trans _ (le_max_right _ _)
      apply (div_le_iff₀ duration).2
      linarith only [balance, hc, hl]

/-- At the FORM-07 window, the contact and cold-stage power factors are 3/2.
    The storage-derived net-removal factor is 1. -/
theorem window10to30 {D storedStart storedEnd contact loss : ℝ}
    (forcing : 0 ≤ D) (stop : 0 ≤ storedEnd)
    (initialBudget : storedStart ≤ D*10) (hc : 0 ≤ contact) (hl : 0 ≤ loss)
    (balance : storedEnd - storedStart + contact + loss = D*20) :
    0 ≤ contact/20 ∧ contact/20 ≤ (3/2)*D ∧
    |(storedEnd - storedStart)/20| ≤ D := by
  have bound := signedWindow (a := 10) (b := 30) (by norm_num)
    stop initialBudget hc hl (by norm_num; exact balance)
  norm_num at bound
  obtain ⟨nonnegative, contactBound, storageBound⟩ := bound
  have half : D*10/20 ≤ D := by linarith
  exact ⟨nonnegative, by linarith, storageBound.elim (fun h => h.trans half) id⟩

end CVTL.OUThermalWindow
