import BenchAWindow
import Mathlib.Tactic

namespace CVTL.BenchAMeshBoundary

open Set

/-- Kvaerno's stage abscissa may exceed one. Clamping a right-held input
    at the predecessor of the next jump still evaluates it on the active segment. -/
theorem heldOvershoot (signal : ℝ → ℝ) {a cap stage power : ℝ}
    (capAfterStart : a ≤ cap) (stageAfterStart : a ≤ stage)
    (held : ∀ t ∈ Icc a cap, signal t = power) : signal (min stage cap) = power :=
  held _ ⟨le_min stageAfterStart capAfterStart, min_le_right ..⟩

/-- Diffrax's saved-time output belongs to the first accepted step whose
    stop reaches the requested time. A rejected trial can span the front. -/
theorem outgoingOwner {α : Type*} (eligible : α → Bool) (past : List α)
    (outgoing : α) (future : List α) (before : ∀ s ∈ past, ¬eligible s)
    (reaches : eligible outgoing) :
    (past ++ outgoing :: future).find? eligible = some outgoing := by
  simp [List.find?_append, List.find?_eq_none.mpr before, List.find?_cons_of_pos reaches]

/-- Bench A uses an object-energy increment as the unknown. The contact
    increment evaluated at the implicit stage closes its augmented ledger. -/
theorem affineIncrement {capacity conductance gamma h base bath power background dh : ℝ}
    (cp : 0 < capacity) (gain : 0 ≤ conductance) (time : 0 ≤ h) (diagonal : 0 ≤ gamma) :
    dh = h*(power+background-conductance*(base/capacity-bath)) /
      (1+h*conductance*gamma/capacity) ↔
    dh = h*power + h*background - h*conductance*((base+gamma*dh)/capacity-bath) := by
  have hd : 0 < 1+h*conductance*gamma/capacity := by positivity
  rw [eq_div_iff hd.ne']
  constructor <;> intro eq <;> linear_combination (norm := ring_nf) eq

/-- The Hermite polynomial uses full-step increments for the two endpoint
    derivatives. Real θ also covers the outgoing extrapolation at a front. -/
def hermite (u x y k₀ k₁ : ℝ) : ℝ :=
  x + u*(k₀ + u*(3*(y-x)-2*k₀-k₁ + u*(2*(x-y)+k₀+k₁)))

/-- The archived tableau weights sum to 1−2⁻⁵⁷, so a held-rate ledger
    contains this cubic correction even though both endpoint slopes agree. -/
theorem heldLedger (u x inc weightSum : ℝ) :
    hermite u x (x+weightSum*inc) inc inc =
      x + u*inc + (weightSum-1)*inc*u^2*(3-2*u) := by unfold hermite; ring

/-- Every linear energy invariant satisfied by the accepted endpoint states
    and the first and last stage increments persists at saved-time interpolation. -/
theorem hermiteInvariant {ι : Type*} [Fintype ι] (w x y k₀ k₁ : ι → ℝ) {e : ℝ}
    (left : ∑ i, w i*x i = e) (right : ∑ i, w i*y i = e)
    (first : ∑ i, w i*k₀ i = 0) (last : ∑ i, w i*k₁ i = 0) (u : ℝ) :
    ∑ i, w i*hermite u (x i) (y i) (k₀ i) (k₁ i) = e := by
  have split i : w i*hermite u (x i) (y i) (k₀ i) (k₁ i) =
      (1-3*u^2+2*u^3)*(w i*x i) + (3*u^2-2*u^3)*(w i*y i) +
      (u-2*u^2+u^3)*(w i*k₀ i) + (u^3-u^2)*(w i*k₁ i) := by unfold hermite; ring
  simp_rw [split, Finset.sum_add_distrib, ← Finset.mul_sum, left, right, first, last]
  ring

/-- The object rate and the three ledger rates have the same cancellation
    at each stage. Any linear weights preserve the stagewise conservation. -/
theorem weightedLedger {ι : Type*} [Fintype ι]
    (w heater background contact : ι → ℝ) :
    (∑ i, w i * (heater i + background i - contact i)) =
      (∑ i, w i * heater i) + (∑ i, w i * background i) - (∑ i, w i * contact i) := by
  simp only [mul_sub, mul_add, Finset.sum_sub_distrib, Finset.sum_add_distrib]

open CVTL.BenchAWindow

/-- The diagonal-tableau calculation compares enthalpies in joules. The saved
    CPU observable is temperature after dividing by 10 J/K. -/
theorem savedTemperature {g bg t meshH reported methodJ executionK : ℝ} {f : ℝ → ℝ}
    (gain : 0 < g) (profile : Follows 15 10 g bg f 0 benchProfile)
    (initial : f 0 = 22) (start : 0 ≤ t) (stop : t ≤ 48)
    (method : |meshH-10*(evaluate 15 10 g bg 22 (prefixAt t start)).finalTemperature| ≤ methodJ)
    (execution : |reported-meshH/10| ≤ executionK) :
    |reported-f t| ≤ executionK+methodJ/10 := by
  rw [← initial, benchA_temperatureAt gain profile start stop] at method
  apply (abs_sub_le reported (meshH/10) (f t)).trans (add_le_add execution ?_)
  rw [show meshH/10-f t = (meshH-10*f t)/10 by ring, abs_div, abs_of_pos (by norm_num : (0:ℝ) < 10)]
  exact div_le_div_of_nonneg_right method (by norm_num)

/-- A signed tableau contact increment is compared to the exact held-profile
    energy. The execution discrepancy covers the returned CPU mean, including
    subtraction and division of the saved counter words. -/
theorem contactMean {g bg a b meshQa meshQb reported methodJ executionW : ℝ} {f : ℝ → ℝ}
    (gain : 0 < g) (profile : Follows 15 10 g bg f 0 benchProfile)
    (start : 0 ≤ a) (window : a < b) (stop : b ≤ 48)
    (method : |(meshQb-meshQa) -
      (2*max 0 (min b 29 - max a 11) + bg*(b-a) - 10*(f b-f a))| ≤ methodJ)
    (execution : |reported-(meshQb-meshQa)/(b-a)| ≤ executionW) :
    |reported-(∫ t in a..b, g*(f t-15))/(b-a)| ≤ executionW+methodJ/(b-a) := by
  have exactEnergy := sub_eq_zero.mp (benchA_anyWindow gain f profile start window.le stop)
  rw [exactEnergy] at method
  apply (abs_sub_le reported ((meshQb-meshQa)/(b-a)) _).trans (add_le_add execution ?_)
  rw [← sub_div, abs_div, abs_of_pos (sub_pos.mpr window)]
  exact div_le_div_of_nonneg_right method (sub_nonneg.mpr window.le)

end CVTL.BenchAMeshBoundary
