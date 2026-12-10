import BenchAWindow
import LeanCert.Tactic

/-! Independent LeanCert enclosure at the end of the complete frozen Bench A
trajectory. The inputs and two saved energies are exact dyadic interpretations
of the binary64 parameters and row [0,48] in window-inputs.json. -/

namespace CVTL.BenchAEndpoint

open CVTL.BenchAWindow

noncomputable def conductance : ℝ := 5404319552844595 / 9007199254740992
noncomputable def background : ℝ := 3602879701896397 / 18014398509481984
noncomputable def budget : Budget := evaluate 15 10 conductance background 22 benchProfile

theorem finalTemperature :
    1641159812886537 / 10^14 < budget.finalTemperature ∧
      budget.finalTemperature < 1641159812886539 / 10^14 := by
  constructor <;> simp only [budget, benchProfile, evaluate, BenchAODE.temperature, conductance, background]
  all_goals norm_num
  all_goals leancert (taylorDepth := 20) (trust := kernel)

/-- Two independent absolute energy errors for the full frozen window. -/
theorem frozenWindow :
    |(-(983122054060495 / 17592186044416) : ℝ) - 10 * (budget.finalTemperature - 22)| < 11 / 10^10 ∧
      |(7141302950743459 / 70368744177664 : ℝ) - budget.contact| < 11 / 10^10 := by
  have energy := balance (bath := 15) (capacity := 10) (conductance := conductance)
    (background := background) 22 benchProfile
  have heater : budget.heater = 36 := by norm_num [budget, evaluate, benchProfile]
  have bg : budget.background = 48 * background := by
    norm_num [budget, evaluate, benchProfile, background]
  change budget.heater + budget.background - 10 * (budget.finalTemperature - 22) - budget.contact = 0 at energy
  rw [heater, bg] at energy
  constructor <;> rw [abs_lt] <;> constructor <;> unfold background at energy <;>
    linarith only [energy, finalTemperature.1, finalTemperature.2]

theorem frozenWindowMeanContact :
    |(7141302950743459 / 70368744177664 : ℝ) / 48 - budget.contact / 48| < 23 / 10^12 := by
  rw [← sub_div, abs_div, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 48)]
  exact (div_lt_div_of_pos_right frozenWindow.2 (by norm_num)).trans (by norm_num)

end CVTL.BenchAEndpoint
