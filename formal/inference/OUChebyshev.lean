import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Tactic

namespace CVTL.OUChebyshev

/-- Two-sided degree indexing implements the even reflection of Chebyshev modes. -/
noncomputable def mode (n : ℤ) (x : ℝ) : ℝ := Real.cos (n * Real.arccos x)

theorem mode_zero (x : ℝ) : mode 0 x = 1 := by simp [mode]

theorem mode_one {x : ℝ} (hl : -1 ≤ x) (hu : x ≤ 1) : mode 1 x = x := by
  simpa [mode] using Real.cos_arccos hl hu

theorem mode_neg (n : ℤ) (x : ℝ) : mode (-n) x = mode n x := by
  simp [mode, neg_mul]

theorem mode_abs_le_one (n : ℤ) (x : ℝ) : |mode n x| ≤ 1 :=
  abs_le.mpr ⟨Real.neg_one_le_cos _, Real.cos_le_one _⟩

theorem mode_product (m n : ℤ) (x : ℝ) :
    mode m x * mode n x = (mode (m+n) x + mode (m-n) x) / 2 := by
  simp only [mode, Int.cast_add, Int.cast_sub, add_mul, sub_mul, Real.cos_add, Real.cos_sub]
  ring

theorem mode_recurrence (n : ℤ) {x : ℝ} (hl : -1 ≤ x) (hu : x ≤ 1) :
    mode (n+1) x = 2*x*mode n x - mode (n-1) x := by
  have h := mode_product n 1 x
  rw [mode_one hl hu] at h
  linarith only [h, mul_comm x (mode n x)]

theorem tensor_abs_le (s : Finset (ℤ × ℤ)) (a : ℤ × ℤ → ℝ) (x y : ℝ) :
    |∑ k ∈ s, a k * mode k.1 x * mode k.2 y| ≤ ∑ k ∈ s, |a k| := by
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro k _
  rw [abs_mul, abs_mul]
  calc
    _ ≤ (|a k| * |mode k.1 x|) * 1 :=
      mul_le_mul_of_nonneg_left (mode_abs_le_one _ _) (by positivity)
    _ ≤ |a k| := by
      simpa using mul_le_mul_of_nonneg_left (mode_abs_le_one k.1 x) (abs_nonneg (a k))

theorem bernstein_abs_le (n : ℕ) (c : ℕ → ℝ) {u M : ℝ}
    (hu : 0 ≤ u) (hv : u ≤ 1) (hc : ∀ k ≤ n, |c k| ≤ M) :
    |∑ k ∈ Finset.range (n+1), c k *
      (u^k * (1-u)^(n-k) * n.choose k)| ≤ M := by
  let w (k : ℕ) := u^k * (1-u)^(n-k) * n.choose k
  have hw (k : ℕ) : 0 ≤ w k := by dsimp [w]; positivity
  have hs : ∑ k ∈ Finset.range (n+1), w k = 1 := by
    simpa [w] using (add_pow u (1-u) n).symm
  change |∑ k ∈ Finset.range (n+1), c k * w k| ≤ M
  calc
    _ ≤ ∑ k ∈ Finset.range (n+1), |c k * w k| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ k ∈ Finset.range (n+1), M * w k := by
      apply Finset.sum_le_sum
      intro k hk
      rw [abs_mul, abs_of_nonneg (hw k)]
      exact mul_le_mul_of_nonneg_right (hc k (by simpa using hk)) (hw k)
    _ = M := by rw [← Finset.mul_sum, hs, mul_one]

end CVTL.OUChebyshev
