import BenchAWindow
import BenchABinary64

set_option exponentiation.threshold 2100

namespace BenchABinary64

/-- Real value of a finite binary64 word. Its integer unit is the minimum subnormal. -/
noncomputable def decodedValue (word : Nat) : ℝ :=
  (signedUnits word : ℝ) / 2^1074

theorem decodeSound {word : Nat} {n : Int} {d : Nat} (positive : 0 < d)
    (equal : signedUnits word * (d : Int) = n * (2^1074 : Int)) :
    decodedValue word = (n : ℝ) / (d : ℝ) := by
  unfold decodedValue
  have nonzero : d ≠ 0 := Nat.ne_of_gt positive
  apply (div_eq_div_iff (by positivity) (by exact_mod_cast nonzero)).mpr
  exact_mod_cast equal

end BenchABinary64

/-! Signed error in the Bench A object balance of a saved window. All stored
fields denote the exact real interpretations of their binary64 values. The
heater term in the real reference is the exact held-profile integral. -/

namespace CVTL.BenchAResidual

open CVTL.BenchAWindow

/-- Exact overlap integral of the frozen 2 W pulse from 11 to 29 s. -/
noncomputable def heldEnergy (a b : ℝ) : ℝ := 2 * max 0 (min b 29 - max a 11)

/-- Object enthalpy and the two cumulative ODE energy counters used by
`window_balance` for the one-object Bench A case; all fields in joules. -/
structure Saved where
  enthalpy : ℝ
  background : ℝ
  contact : ℝ

/-- Exact real arithmetic at the saved endpoints, before window readout rounding. -/
noncomputable def savedNumerator (a b : ℝ) (left right : Saved) : ℝ :=
  heldEnergy a b + (right.background - left.background) -
    (right.enthalpy - left.enthalpy) - (right.contact - left.contact)

/-- Signed errors in the three energy increments relative to the analytic
window increments. Subtracting endpoints eliminates arbitrary energy origins. -/
noncomputable def energyDefect (left right : Saved) (bg deltaH contact : ℝ) : ℝ :=
  ((right.background - left.background) - bg) -
    ((right.enthalpy - left.enthalpy) - deltaH) -
    ((right.contact - left.contact) - contact)

/-- Decompose the reported-minus-reference residual in W. The first term
includes all readout arithmetic, starting from the saved energy fields. -/
theorem reportedSplit (a b reported bg deltaH contact : ℝ) (left right : Saved) :
    reported - (heldEnergy a b + bg - deltaH - contact) / (b - a) =
      (reported - savedNumerator a b left right / (b - a)) +
        energyDefect left right bg deltaH contact / (b - a) := by
  unfold savedNumerator energyDefect
  ring

/-- Certifying the exact saved numerator in joules also certifies the signed
sum of the three window-increment errors against a solution of the Bench A ODE. -/
theorem savedNumerator_eq_odeDefect {conductance background : ℝ}
    (positive : 0 < conductance) {f : ℝ → ℝ}
    (profile : Follows 15 10 conductance background f 0 benchProfile)
    {a b : ℝ} (start : 0 ≤ a) (ordered : a < b) (stop : b ≤ 48)
    (left right : Saved) :
    savedNumerator a b left right =
      energyDefect left right (background * (b - a)) (10 * (f b - f a))
        (∫ t in a..b, conductance * (f t - 15)) := by
  unfold savedNumerator heldEnergy energyDefect
  linear_combination benchA_anyWindow positive f profile start ordered.le stop

/-- The contact reference is the integral along the solution. The arithmetic
term compares the actual reported W with the real-arithmetic endpoint readout. -/
theorem odeSplit {conductance background : ℝ} (positive : 0 < conductance) {f : ℝ → ℝ}
    (profile : Follows 15 10 conductance background f 0 benchProfile)
    {a b : ℝ} (start : 0 ≤ a) (ordered : a < b) (stop : b ≤ 48)
    (left right : Saved) (reported : ℝ) :
    reported = (reported - savedNumerator a b left right / (b - a)) +
      energyDefect left right (background * (b - a)) (10 * (f b - f a))
        (∫ t in a..b, conductance * (f t - 15)) / (b - a) := by
  rw [← savedNumerator_eq_odeDefect positive profile start ordered stop]
  exact (sub_add_cancel _ _).symm

/-- For the analytic solution one may bound the signed energy defect by
certifying the exact saved numerator. The second input bound is in joules,
while the first, the conclusion, and the reported residual are in watts. -/
theorem reportedBound {a b reported arithmeticW defectJ : ℝ} {left right : Saved}
    (ordered : a < b)
    (arithmetic : |reported - savedNumerator a b left right / (b - a)| ≤ arithmeticW)
    (energy : |savedNumerator a b left right| ≤ defectJ) :
    |reported| ≤ arithmeticW + defectJ / (b - a) := by
  calc
    |reported| = |(reported - savedNumerator a b left right / (b - a)) +
        savedNumerator a b left right / (b - a)| := by rw [sub_add_cancel]
    _ ≤ _ := abs_add_le _ _
    _ ≤ _ := add_le_add arithmetic (by
      rw [abs_div, abs_of_pos (sub_pos.mpr ordered)]
      exact div_le_div_of_nonneg_right energy (sub_nonneg.mpr ordered.le))

/-- An arbitrary extra terminal enthalpy error and its opposite contact error
preserve the residual. Separate component accuracy needs separate evidence. -/
theorem cancellation (a b shift : ℝ) (left right : Saved) :
    savedNumerator a b left
      {right with enthalpy := right.enthalpy + shift, contact := right.contact - shift} =
      savedNumerator a b left right := by
  unfold savedNumerator
  ring

end CVTL.BenchAResidual
