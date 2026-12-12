import Mathlib.Tactic

namespace CVTL.OURKTransport

variable {ι : Type*} [Fintype ι]

/-- An upper bound for every absolute column sum controls the enthalpy one-norm. -/
theorem signedStep (A : ι → ι → ℝ) (x : ι → ℝ) {L : ℝ}
    (cols : ∀ j, ∑ i, |A i j| ≤ L) :
    ∑ i, |∑ j, A i j * x j| ≤ L * ∑ j, |x j| := by
  calc
    _ ≤ ∑ i, ∑ j, |A i j * x j| := Finset.sum_le_sum fun i _ => Finset.abs_sum_le_sum_abs ..
    _ = ∑ j, (∑ i, |A i j|) * |x j| := by
      simp_rw [abs_mul, Finset.sum_mul]
      rw [Finset.sum_comm]
    _ ≤ _ := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (cols j) (abs_nonneg _)

/-- Mass conservation turns the signed column deficit into an exact absolute sum. -/
theorem conservativeColumn (a : ι → ℝ) (mass : ∑ i, a i = 1) :
    ∑ i, |a i| = 1 + 2 * ∑ i, max (-a i) 0 := by
  rw [← mass, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases h : 0 ≤ a i
  · rw [abs_of_nonneg h, max_eq_right (neg_nonpos.mpr h)]
    ring
  · have hn := le_of_lt (lt_of_not_ge h)
    rw [abs_of_nonpos hn, max_eq_left (neg_nonneg.mpr hn)]
    ring

/-- A fixed sequence of signed difference maps plus additive local errors.
    The scalar budget may be rounded upward independently at each grid point. -/
theorem forwardGrid (N : ℕ) (e d : ℕ → ι → ℝ) (A : ℕ → ι → ι → ℝ)
    (L δ B : ℕ → ℝ) (start : ∑ i, |e 0 i| ≤ B 0)
    (step : ∀ k < N, ∀ i, e (k+1) i = (∑ j, A k i j * e k j) + d k i)
    (cols : ∀ k < N, ∀ j, ∑ i, |A k i j| ≤ L k)
    (pos : ∀ k < N, 0 ≤ L k) (localError : ∀ k < N, ∑ i, |d k i| ≤ δ k)
    (advance : ∀ k < N, L k * B k + δ k ≤ B (k+1)) :
    ∀ k ≤ N, ∑ i, |e k i| ≤ B k := by
  intro k
  induction k with
  | zero => exact fun _ => start
  | succ k ih =>
    intro hk
    have h : k < N := hk
    calc
      _ ≤ ∑ i, (|∑ j, A k i j * e k j| + |d k i|) := by
        apply Finset.sum_le_sum
        intro i _
        rw [step k h i]
        exact abs_add_le _ _
      _ ≤ L k * B k + δ k := by
        rw [Finset.sum_add_distrib]
        exact add_le_add ((signedStep _ _ (cols k h)).trans
          (mul_le_mul_of_nonneg_left (ih h.le) (pos k h))) (localError k h)
      _ ≤ _ := advance k h

end CVTL.OURKTransport
