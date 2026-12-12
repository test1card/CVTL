import NetRemovalFeatures
import CoupledContactContrast
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FinCases

namespace CVTL.Identifiability.NetRemovalDesign
open CVTL.Identifiability.NetRemovalFeatures
noncomputable section

def weight : Fin 3 → ℝ := ![1,-2,1]
def contrast (u : Fin 3 → ℝ) : ℝ := ∑ i, weight i*u i

theorem three (u : Fin 3 → ℝ) : contrast u = u 0 - 2*u 1 + u 2 := by
  simp [contrast,weight,Fin.sum_univ_succ]; ring

theorem constant : ∑ i, weight i = 0 := by norm_num [weight,Fin.sum_univ_succ]

/-- At each start, mass times the specific-enthalpy rate plus contact minus
background equals heater plus the other independently known net paths.
Both the contact feature and the other paths have vanishing second difference.
The finite-window and measurement errors are in W/kg. -/
theorem designMargin (c other P rate x xHat drift err : Fin 3 → ℝ) (m g b M : ℝ)
    (prog : c 0+c 2=2*c 1) (paths : contrast other = 0)
    (mcap : |m| ≤ M) (pos : 0 < M)
    (start : ∀ i, m*rate i+g*c i-b = P i+other i)
    (window : ∀ i, |rate i-x i| ≤ drift i)
    (measured : ∀ i, |x i-xHat i| ≤ err i) :
    contrast c = 0 ∧
    |contrast P| / M - (∑ i, |weight i| * drift i) ≤ |contrast x| ∧
    |contrast P| / M - (∑ i, |weight i| * drift i) -
      (∑ i, |weight i| * err i) ≤ |contrast xHat| := by
  have cz : contrast c = 0 := by rw [three]; linarith
  have identity : m*contrast rate = contrast P := by
    rw [three] at paths cz
    simp only [three]
    linear_combination start 0 - 2*start 1 + start 2 - g*cz + paths
  have nominal : |contrast P|/M ≤ |contrast rate| := by
    apply (div_le_iff₀ pos).2
    rw [← identity,abs_mul,mul_comm (|contrast rate|)]
    exact mul_le_mul_of_nonneg_right mcap (abs_nonneg _)
  have shrink := contrastMargin weight x rate drift (fun i => by rw [abs_sub_comm]; exact window i)
  have second := contrastMargin weight xHat x err (fun i => by rw [abs_sub_comm]; exact measured i)
  change |contrast rate| - _ ≤ |contrast x| at shrink
  change |contrast x| - _ ≤ |contrast xHat| at second
  exact ⟨cz,by linarith,by linarith⟩

/-- The window discrepancy used in designMargin follows from variation of
the rate of weighted specific enthalpy H (J/kg), for a positive window h. -/
theorem finiteWindow (H dH : ℝ → ℝ) {r L h : ℝ} (hh : 0 < h)
    (cont : ContinuousOn H (Set.Icc 0 h))
    (der : ∀ t ∈ Set.Ioo 0 h, HasDerivAt H (dH t) t)
    (variation : ∀ t ∈ Set.Ioo 0 h, |dH t-r| ≤ L*t) :
    |r-(H h-H 0)/h| ≤ L*h/2 := by
  rw [abs_sub_comm]
  simpa using CoupledContactContrast.secant_error_half H dH hh cont der variation
    (y0 := H 0) (yh := H h) (eps0 := 0) (epsh := 0) (by simp) (by simp)

/-- Algebraic test design. The tolerances are hypotheses on actual window
formation and observations, not estimates from a simulation. -/
theorem exampleMargin (other rate x xHat : Fin 3 → ℝ) (m g b : ℝ)
    (paths : contrast other = 0) (mcap : |m| ≤ 5/4)
    (start : ∀ i, m*rate i+g*(![3/2,7/4,2] : Fin 3 → ℝ) i-b =
      (![15/8,2,9/4] : Fin 3 → ℝ) i+other i)
    (window : ∀ i, |rate i-x i| ≤ 1/128)
    (measured : ∀ i, |x i-xHat i| ≤ 1/256) :
    11/160 ≤ |contrast x| ∧ 17/320 ≤ |contrast xHat| := by
  have main := designMargin (![3/2,7/4,2] : Fin 3 → ℝ) other ![15/8,2,9/4]
    rate x xHat (fun _ => 1/128) (fun _ => 1/256) m g b (5/4)
    (by norm_num) paths mcap (by norm_num) start window measured
  norm_num [contrast,weight,Fin.sum_univ_succ] at main ⊢
  exact main

/-- A consistent instantaneous assignment for the example with m=G=1,
background 1/4, and zero remaining net paths. -/
theorem exampleStarts (i : Fin 3) :
    (![5/8,1/2,1/2] : Fin 3 → ℝ) i + (![3/2,7/4,2] : Fin 3 → ℝ) i - 1/4 =
      (![15/8,2,9/4] : Fin 3 → ℝ) i := by
  fin_cases i <;> norm_num

end
end CVTL.Identifiability.NetRemovalDesign
