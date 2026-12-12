import ExpEnclosure
import Mathlib.Analysis.SpecialFunctions.Exponential

namespace CVTL.ExpEnclosure

open Filter
open scoped Topology BigOperators

/-- Identify the signed recurrence with the finite exponential series. -/
private theorem checkerSeries_factorial (x : ℝ) (n : ℕ) :
    checkerSeries x n =
      ((-x)^n / (n.factorial : ℝ), ∑ i ∈ Finset.range (n+1), (-x)^i / (i.factorial : ℝ)) := by
  induction n with
  | zero => simp [checkerSeries]
  | succ n ih =>
    rw [Finset.sum_range_succ, checkerSeries, ih]
    have next : ((-x)^n / (n.factorial : ℝ)) * ((-x) / ((n+1 : ℕ) : ℝ)) =
        (-x)^(n+1) / ((n+1).factorial : ℝ) := by
      rw [div_mul_div_comm, pow_succ, Nat.factorial_succ, Nat.cast_mul, mul_comm (↑n.factorial : ℝ)]
    exact congrArg (fun t => (t, (∑ i ∈ Finset.range (n+1), (-x)^i / (i.factorial : ℝ)) + t)) next

theorem converges_realExp (x : ℝ) : Converges (partialSum x) (Real.exp (-x)) := by
  have sum : HasSum (fun n : ℕ => (-x)^n / (n.factorial : ℝ)) (Real.exp (-x)) := by
    rw [Real.exp_eq_exp_ℝ]
    exact NormedSpace.expSeries_div_hasSum_exp (-x)
  have terms (n : ℕ) :
      partialSum x n = ∑ i ∈ Finset.range (n+1), (-x)^i / (i.factorial : ℝ) :=
    (congrArg Prod.snd (checkerSeries_eq x n)).symm.trans
      (congrArg Prod.snd (checkerSeries_factorial x n))
  intro l u hl hu
  have near := sum.tendsto_sum_nat (Ioo_mem_nhds hl hu)
  obtain ⟨N, hN⟩ := eventually_atTop.1 near
  exact ⟨N, fun n hn => by rw [terms]; exact hN (n+1) (by omega)⟩

/-- The checker's lower and upper polynomial values enclose the real exponential. -/
theorem checkerBounds_realExp {x : ℝ} (lo : 0 ≤ x) (hi : x < 2) :
    let (term, total) := checkerSeries x 24
    total + term * ((-x) / 25) ≤ Real.exp (-x) ∧ Real.exp (-x) ≤ total :=
  checkerBounds lo hi (converges_realExp x)

/-- Casting the rational loop state commutes with every real loop iteration. -/
private theorem cast_checkerSeries (x : ℚ) (n : ℕ) :
    checkerSeries (x : ℝ) n = (((checkerSeries x n).1 : ℝ), ((checkerSeries x n).2 : ℝ)) := by
  induction n with
  | zero => simp [checkerSeries]
  | succ n ih =>
    rw [checkerSeries, ih]
    cases h : checkerSeries x n with
    | mk term total => simp [checkerSeries, h]

/-- Enclosure with exact rational endpoints, as used in the Python checker. -/
theorem ratCheckerBounds_realExp {x : ℚ} (lo : 0 ≤ x) (hi : x < 2) :
    let (term, total) := checkerSeries x 24
    ((total + term * ((-x) / 25) : ℚ) : ℝ) ≤ Real.exp (-(x : ℝ)) ∧
      Real.exp (-(x : ℝ)) ≤ (total : ℝ) := by
  have bounds := checkerBounds_realExp (x := (x : ℝ)) (by exact_mod_cast lo) (by exact_mod_cast hi)
  rw [cast_checkerSeries] at bounds
  cases h : checkerSeries x 24 with
  | mk term total => simpa [h] using bounds

end CVTL.ExpEnclosure
