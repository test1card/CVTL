import Mathlib.Tactic

namespace CVTL.OUReadoutArithmetic

/-- Componentwise relative-plus-absolute roundoff after an inherited L¹ error. -/
theorem oneRound {I : Type*} [Fintype I] (exact approx result : I → ℝ)
    {u η m e : ℝ} (hu : 0 ≤ u) (mag : ∑ i, |exact i| ≤ m)
    (inherited : ∑ i, |approx i - exact i| ≤ e)
    (rounds : ∀ i, |result i - approx i| ≤ u * |approx i| + η) :
    ∑ i, |result i - exact i| ≤ e + u * (m + e) + Fintype.card I * η := by
  have ha : ∑ i, |approx i| ≤ m + e := calc
    _ ≤ ∑ i, (|exact i| + |approx i - exact i|) := by
      exact Finset.sum_le_sum fun i _ => by
        simpa using abs_add_le (exact i) (approx i - exact i)
    _ ≤ _ := by rw [Finset.sum_add_distrib]; gcongr
  calc
    _ ≤ ∑ i, ((u * |approx i| + η) + |approx i - exact i|) := by
      apply Finset.sum_le_sum
      intro i _
      have h := abs_add_le (result i - approx i) (approx i - exact i)
      rw [sub_add_sub_cancel] at h
      exact h.trans (add_le_add_left (rounds i) _)
    _ ≤ _ := by
      simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const,
        Finset.card_univ, nsmul_eq_mul]
      linarith [mul_le_mul_of_nonneg_left ha hu]

/-- At the right endpoint, cancellation in the first two exact Horner
    partials gives tight magnitude bounds even for large absolute energies. -/
theorem hermiteRight (y₀ y₁ k₀ k₁ : ℝ) :
    let a := k₀ + k₁ + 2*y₀ - 2*y₁
    let b := -2*k₀ - k₁ - 3*y₀ + 3*y₁
    (a + b = (y₁-y₀) - k₀) ∧ (a + b + k₀ = y₁-y₀) ∧
      (a + b + k₀ + y₀ = y₁) := by
  dsimp
  exact ⟨by ring, by ring, by ring⟩

/-- Over several RK steps, sum of all signed six-coordinate increments
    is the constant heat input times the width times the output weight sum. -/
theorem tableauSum {I J K : Type*} [Fintype I] [Fintype J] [Fintype K]
    (weight : J → ℝ) (width : K → ℝ) (rate : K → J → I → ℝ) (p : ℝ)
    (conserves : ∀ k j, ∑ i, rate k j i = p) :
    (∑ k, width k * (∑ j, weight j * (∑ i, rate k j i))) =
      (∑ k, width k) * (∑ j, weight j) * p := by
  simp_rw [conserves, ← Finset.sum_mul]
  ring

/-- The window formula used by the host reads object enthalpies. The exact
    scheme's counter-based value differs by the binary tableau row-sum defect. -/
theorem enthalpyCounterWindow (thermal counters p weightSum duration : ℝ)
    (width : duration ≠ 0) (balance : thermal + counters = duration * weightSum * p) :
    (p - thermal / duration) - counters / duration = p * (1-weightSum) := by
  field_simp
  nlinarith

end CVTL.OUReadoutArithmetic
