import ThermalStability
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FinCases

namespace CVTL.OUAugmented
open ThermalStability Set

/-- Edges 0–2 are the enthalpy path heater/top/middle/bottom. Edge 3
    accumulates bottom contact energy. Edges 4–7 accumulate minus the
    wire and radiative background energies. The last five receiver
    potentials are constant, so the counters never feed the thermal path. -/
noncomputable def model (s : Fin 8 → ℝ → ℝ) (r : Fin 3 → ℝ → ℝ)
    (heater : ℝ) : Network (Fin 6) (Fin 8) where
  fromNode := ![0,1,2,3,0,1,2,3]
  toNode := ![1,2,3,4,5,5,5,5]
  fromPotential := s
  toPotential := ![r 0,r 1,r 2,fun _ => 0,fun _ => 0,fun _ => 0,fun _ => 0,fun _ => 0]
  exterior := ![fun _ => heater,fun _ => 0,fun _ => 0,fun _ => 0,fun _ => 0,fun _ => 0]

/-- The conservative edge representation has exactly the six physical rates.
    Here q 3 is the signed bottom contact flow and q 4 through q 7 are
    the negatives of incoming wire and radiation flows. -/
theorem rhs_coordinates (s : Fin 8 → ℝ → ℝ) (r : Fin 3 → ℝ → ℝ)
    (p : ℝ) (x : Fin 6 → ℝ) :
    let m := model s r p
    let q := fun e => m.transfer e x
    m.rhs x = ![p-q 0-q 4,q 0-q 1-q 5,q 1-q 2-q 6,
      q 2-q 3-q 7,q 3,q 4+q 5+q 6+q 7] := by
  dsimp only
  funext i
  change (model s r p).exterior i (x i) + ∑ e : Fin 8,
    ((if (model s r p).toNode e = i then 1 else 0) -
     (if (model s r p).fromNode e = i then 1 else 0)) * (model s r p).transfer e x = _
  fin_cases i <;> norm_num [Fin.sum_univ_succ, model] <;> ring

theorem segment (s : ℝ → Fin 8 → ℝ → ℝ) (r : ℝ → Fin 3 → ℝ → ℝ)
    (p : ℝ → ℝ) (x y d : ℝ → Fin 6 → ℝ) {a b initial defect : ℝ}
    (hs : ∀ t e, Monotone (s t e)) (hr : ∀ t e, Monotone (r t e))
    (xc : ∀ i, ContinuousOn (fun t => x t i) (Icc a b))
    (yc : ∀ i, ContinuousOn (fun t => y t i) (Icc a b))
    (xd : ∀ t ∈ Ico a b, ∀ i, HasDerivWithinAt (fun u => x u i)
      ((model (s t) (r t) (p t)).rhs (x t) i) (Ici t) t)
    (yd : ∀ t ∈ Ico a b, ∀ i, HasDerivWithinAt (fun u => y u i)
      ((model (s t) (r t) (p t)).rhs (y t) i + d t i) (Ici t) t)
    (start : ∑ i, |x a i - y a i| ≤ initial)
    (res : ∀ t ∈ Ico a b, ∑ i, |d t i| ≤ defect) :
    ∀ t ∈ Icc a b, ∑ i, |x t i - y t i| ≤ initial + defect * (t-a) := by
  apply reconstructionError (fun t => model (s t) (r t) (p t)) x y d hs _ _ xc yc xd yd start res
  · intro t e
    fin_cases e <;> first | exact hr t _ | exact monotone_const
  · intro t i
    fin_cases i <;> exact antitone_const

/-- Cumulative energy readout of one or both counters. The two errors at
    one endpoint share a single enthalpy budget. -/
theorem window (x₀ x₁ y₀ y₁ : Fin 6 → ℝ) {B₀ B₁ duration : ℝ}
    (start : ∑ i, |x₀ i - y₀ i| ≤ B₀) (stop : ∑ i, |x₁ i - y₁ i| ≤ B₁)
    (positive : 0 < duration) (backgroundWeight offset : ℝ) (weight : |backgroundWeight| ≤ 1) :
    let read := fun (z₀ z₁ : Fin 6 → ℝ) =>
      ((z₁ 4 - z₀ 4) + backgroundWeight * (z₁ 5 - z₀ 5)) / duration + offset
    |read x₀ x₁ - read y₀ y₁| ≤ (B₀ + B₁) / duration := by
  dsimp only
  have endpoint (x y : Fin 6 → ℝ) :
      |(x 4 - y 4) + backgroundWeight * (x 5 - y 5)| ≤ ∑ i, |x i - y i| := by
    calc
      _ ≤ |x 4 - y 4| + |backgroundWeight * (x 5 - y 5)| := abs_add_le _ _
      _ ≤ |x 4 - y 4| + |x 5 - y 5| := by
        rw [abs_mul]
        exact add_le_add_right ((mul_le_mul_of_nonneg_right weight (abs_nonneg _)).trans_eq (one_mul _)) _
      _ ≤ _ := by
        simp only [Fin.sum_univ_succ]
        change _ ≤ |x 0-y 0| + (|x 1-y 1| + (|x 2-y 2| + (|x 3-y 3| + (|x 4-y 4| + (|x 5-y 5| + 0)))))
        linarith only [abs_nonneg (x 0-y 0), abs_nonneg (x 1-y 1), abs_nonneg (x 2-y 2), abs_nonneg (x 3-y 3)]
  rw [add_sub_add_right_eq_sub, ← sub_div, abs_div, abs_of_pos positive]
  apply div_le_div_of_nonneg_right _ positive.le
  convert (abs_sub _ _).trans (add_le_add ((endpoint x₁ y₁).trans stop) ((endpoint x₀ y₀).trans start)) using 1 <;> ring_nf

end CVTL.OUAugmented
