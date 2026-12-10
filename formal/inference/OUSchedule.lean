import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CVTL.Inference.OUSchedule

/-- Both event times move backwards by at most b. Consequently the distance
between them can change by at most b, including when their order changes. -/
theorem distance_change (s t d e b : ℝ) (hd : d ∈ Set.Icc 0 b) (he : e ∈ Set.Icc 0 b) :
    abs (|s - t| - |(s - d) - (t - e)|) ≤ b := by
  apply (abs_abs_sub_abs_le_abs_sub _ _).trans
  rw [show (s - t) - ((s - d) - (t - e)) = d - e by ring]
  exact abs_le.mpr ⟨by linarith [hd.1, he.2], by linarith [hd.2, he.1]⟩

private theorem ordered_decay {x y b τ : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y)
    (diff : y - x ≤ b) (ht : 0 < τ) :
    |Real.exp (-x / τ) - Real.exp (-y / τ)| ≤ 1 - Real.exp (-b / τ) := by
  have mono := Real.exp_le_exp.mpr (div_le_div_of_nonneg_right (neg_le_neg hxy) ht.le)
  rw [abs_of_nonneg (sub_nonneg.mpr mono)]
  have split : Real.exp (-y / τ) = Real.exp (-x / τ) * Real.exp (-(y - x) / τ) := by
    rw [← Real.exp_add]
    congr 1
    ring
  rw [split, ← mul_one_sub]
  have drop : 0 ≤ 1 - Real.exp (-(y - x) / τ) :=
    sub_nonneg.mpr (Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith) ht.le))
  calc
    _ ≤ 1 * (1 - Real.exp (-(y - x) / τ)) :=
      mul_le_mul_of_nonneg_right (Real.exp_le_one_iff.mpr
        (div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr hx) ht.le)) drop
    _ ≤ _ := by
      rw [one_mul]
      exact sub_le_sub_left (Real.exp_le_exp.mpr
        (div_le_div_of_nonneg_right (neg_le_neg diff) ht.le)) 1

/-- Covariance perturbation at fixed OU variance v, correlation time τ and
identical white noise. The white term cancels. -/
theorem covariance_change (s t d e b v τ : ℝ)
    (hd : d ∈ Set.Icc 0 b) (he : e ∈ Set.Icc 0 b) (hv : 0 ≤ v) (ht : 0 < τ) :
    |v * Real.exp (-|s-t| / τ) - v * Real.exp (-|(s-d)-(t-e)| / τ)| ≤
      v * (1 - Real.exp (-b / τ)) := by
  rw [← mul_sub, abs_mul, abs_of_nonneg hv]
  apply mul_le_mul_of_nonneg_left _ hv
  have bounds := abs_le.mp (distance_change s t d e b hd he)
  rcases le_total |s-t| |(s-d)-(t-e)| with h | h
  · exact ordered_decay (abs_nonneg _) h (by linarith [bounds.1]) ht
  · rw [abs_sub_comm]
    exact ordered_decay (abs_nonneg _) h bounds.2 ht

theorem linear_envelope (v b τ : ℝ) (hv : 0 ≤ v) :
    v * (1 - Real.exp (-b / τ)) ≤ v * (b / τ) := by
  apply mul_le_mul_of_nonneg_left _ hv
  have h := Real.add_one_le_exp (-(b / τ))
  rw [neg_div]
  linarith

/-- In a block with m retained observations only m−1 entries per row
can change, since the total marginal variance is fixed. -/
theorem row_sum {ι : Type*} [Fintype ι] [DecidableEq ι] (A : ι → ι → ℝ) (i : ι)
    (ε : ℝ) (diag : A i i = 0) (off : ∀ j, j ≠ i → |A i j| ≤ ε) :
    ∑ j, |A i j| ≤ ((Fintype.card ι - 1 : ℕ) : ℝ) * ε := by
  rw [← Finset.sum_erase_add _ _ (Finset.mem_univ i), diag, abs_zero, add_zero]
  calc
    _ ≤ ∑ _j ∈ Finset.univ.erase i, ε :=
      Finset.sum_le_sum (fun j hj => off j (Finset.ne_of_mem_erase hj))
    _ = _ := by simp

/-- The budget for one pair depends on the difference of the assigned shifts.
    Taking a common origin permits reusing the one-sided coalescing bound. -/
theorem covariance_shift_difference (s t d e v τ : ℝ) (hv : 0 ≤ v) (ht : 0 < τ) :
    |v * Real.exp (-|s-t| / τ) - v * Real.exp (-|(s-d)-(t-e)| / τ)| ≤
      v * (|d-e| / τ) := by
  let m := min d e
  have bounds (x y : ℝ) : x - min x y ∈ Set.Icc 0 |x-y| := by
    rcases le_total x y with h | h
    · rw [min_eq_left h, sub_self]
      exact ⟨le_rfl, abs_nonneg _⟩
    · rw [min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]
      exact ⟨sub_nonneg.mpr h, le_rfl⟩
  have hd : d-m ∈ Set.Icc 0 |d-e| := bounds d e
  have he : e-m ∈ Set.Icc 0 |d-e| := by
    simpa only [m, min_comm e d, abs_sub_comm e d] using bounds e d
  have h := (covariance_change (s-m) (t-m) (d-m) (e-m) |d-e| v τ hd he hv ht).trans
    (linear_envelope v |d-e| τ hv)
  convert h using 1
  ring_nf

/-- On one chronological channel the row budget detects a real change exactly:
    a pair has identical OU covariances iff its time shifts agree. -/
theorem covariance_eq_iff_shift_eq (s t d e v τ : ℝ) (hv : 0 < v) (ht : 0 < τ)
    (hr : s ≤ t) (ha : s-d ≤ t-e) :
    v * Real.exp (-|s-t| / τ) = v * Real.exp (-|(s-d)-(t-e)| / τ) ↔ d = e := by
  rw [mul_right_inj' hv.ne', Real.exp_injective.eq_iff, div_left_inj' ht.ne',
    abs_of_nonpos (sub_nonpos.mpr hr), abs_of_nonpos (sub_nonpos.mpr ha)]
  constructor <;> intro h <;> linarith

/-- `ι` indexes precisely the retained observations of one independent channel.
    A constant shift gives zero regardless of the number of retained data. -/
theorem covariance_row_budget {ι : Type*} [Fintype ι] (t d : ι → ℝ) (v τ : ℝ)
    (hv : 0 ≤ v) (ht : 0 < τ) (i : ι) :
    ∑ j, |v * Real.exp (-|t i-t j| / τ) -
      v * Real.exp (-|(t i-d i)-(t j-d j)| / τ)| ≤ (v/τ) * ∑ j, |d i-d j| := by
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro j _
  exact (covariance_shift_difference _ _ _ _ _ _ hv ht).trans_eq (by ring)

end CVTL.Inference.OUSchedule
