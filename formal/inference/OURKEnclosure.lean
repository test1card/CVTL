import Mathlib.Tactic

namespace CVTL.OURKEnclosure

/-- A positive strict supersolution for the homogeneous inequality certifies
    componentwise comparison for the corresponding inhomogeneous inequality. -/
theorem compare {ι : Type*} [Fintype ι] (H : ι → ι → ℝ) (v D x W : ι → ℝ)
    (nonneg : ∀ i j, 0 ≤ H i j) (pos : ∀ i, 0 < v i)
    (strict : ∀ i, ∑ j, H i j * v j < v i)
    (sub : ∀ i, x i ≤ D i + ∑ j, H i j * x j)
    (sup : ∀ i, D i + ∑ j, H i j * W j ≤ W i) :
    ∀ i, x i ≤ W i := by
  intro i
  classical
  by_contra! hi
  let r := fun j => (x j - W j) / v j
  obtain ⟨m, _, hm⟩ := Finset.exists_max_image Finset.univ r ⟨i, Finset.mem_univ _⟩
  have hr : 0 < r m := lt_of_lt_of_le (div_pos (sub_pos.mpr hi) (pos i)) (hm i (by simp))
  have bound (j) : x j - W j ≤ r m * v j := (div_le_iff₀ (pos j)).mp (hm j (by simp))
  have eqm : r m * v m = x m - W m := div_mul_cancel₀ _ (pos m).ne'
  have hsum : ∑ j, H m j * x j - ∑ j, H m j * W j ≤ r m * ∑ j, H m j * v j := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    apply Finset.sum_le_sum
    intro j _
    calc
      _ = H m j * (x j - W j) := by ring
      _ ≤ H m j * (r m * v j) := mul_le_mul_of_nonneg_left (bound j) (nonneg m j)
      _ = _ := by ring
  have hlt := mul_lt_mul_of_pos_left (strict m) hr
  linarith only [sub m, sup m, hsum, hlt, eqm]

theorem absoluteEnclosure {ι : Type*} [Fintype ι] (H : ι → ι → ℝ) (v D e W : ι → ℝ)
    (nonneg : ∀ i j, 0 ≤ H i j) (pos : ∀ i, 0 < v i)
    (strict : ∀ i, ∑ j, H i j * v j < v i)
    (localBound : ∀ i, |e i| ≤ D i + ∑ j, H i j * |e j|)
    (budget : ∀ i, D i + ∑ j, H i j * W j ≤ W i) :
    ∀ i, |e i| ≤ W i := compare H v D (fun i => |e i|) W nonneg pos strict localBound budget

/-- Enclose one inverse column using the preconditioned defect equation
    e = (I - R A) (center + e). -/
theorem preconditionedColumn {ι : Type*} [Fintype ι]
    (E H : ι → ι → ℝ) (v center e W : ι → ℝ)
    (majorant : ∀ i j, |E i j| ≤ H i j)
    (pos : ∀ i, 0 < v i)
    (strict : ∀ i, ∑ j, H i j * v j < v i)
    (fixed : ∀ i, e i = ∑ j, E i j * (center j + e j))
    (budget : ∀ i, ∑ j, H i j * (|center j| + W j) ≤ W i) :
    ∀ i, |e i| ≤ W i := by
  have nonneg (i j) : 0 ≤ H i j := (abs_nonneg _).trans (majorant i j)
  apply absoluteEnclosure H v (fun i => ∑ j, H i j * |center j|) e W nonneg pos strict
  · intro i
    rw [fixed i]
    calc
      _ ≤ ∑ j, |E i j * (center j + e j)| := Finset.abs_sum_le_sum_abs ..
      _ ≤ ∑ j, H i j * (|center j| + |e j|) := by
        apply Finset.sum_le_sum
        intro j _
        rw [abs_mul]
        exact mul_le_mul (majorant i j) (abs_add_le ..) (abs_nonneg _) (nonneg i j)
      _ = _ := by simp only [mul_add, Finset.sum_add_distrib]
  · intro i
    simpa only [mul_add, Finset.sum_add_distrib] using budget i

theorem homogeneousZero {ι : Type*} [Fintype ι] (H : ι → ι → ℝ) (v e : ι → ℝ)
    (nonneg : ∀ i j, 0 ≤ H i j) (pos : ∀ i, 0 < v i)
    (strict : ∀ i, ∑ j, H i j * v j < v i)
    (localBound : ∀ i, |e i| ≤ ∑ j, H i j * |e j|) : ∀ i, e i = 0 := by
  intro i
  apply abs_nonpos_iff.mp
  apply absoluteEnclosure H v (fun _ => 0) e (fun _ => 0) nonneg pos strict
  · simpa using localBound
  · simp

end CVTL.OURKEnclosure
