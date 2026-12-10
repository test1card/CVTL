import WeightedStability

/-!
Coordinatewise enthalpy-error bounds for a Metzler secant matrix. The weighted
envelope can be supplied by `weightedReconstruction`. Each node also retains
its own initial error and diagonal damping.
-/

namespace CVTL.ComponentStability

open Set CVTL.ThermalStability CVTL.WeightedStability

variable {ι : Type*} [Fintype ι]

/-- Row i has diagonal at most −a. The off-diagonal entries are bounded
by β wⱼ. Removing node i from the weighted sum contributes β wᵢ to its
effective damping. A supporting sign exists even if the coordinate is zero. -/
theorem rowDissipation (A : ι → ι → ℝ) (w z : ι → ℝ) (i : ι) {a β σ r : ℝ}
    (diagonal : A i i ≤ -a) (off : ∀ j, i ≠ j → 0 ≤ A i j ∧ A i j ≤ β*w j)
    (unit : |σ| ≤ 1) (support : σ*z i = |z i|) :
    σ*((∑ j, A i j*z j)+r) ≤ -(a+β*w i)*|z i| + β*weightedNorm w z + |r| := by
  classical
  have signed (x : ℝ) : σ*x ≤ |x| := calc
    _ ≤ |σ*x| := le_abs_self _
    _ = |σ| * |x| := abs_mul _ _
    _ ≤ 1*|x| := mul_le_mul_of_nonneg_right unit (abs_nonneg _)
    _ = _ := one_mul _
  have entry (j : ι) :
      σ*(A i j*z j) ≤ β*(w j*|z j|) + (if i = j then -(a+β*w i)*|z i| else 0) := by
    by_cases h : i = j
    · subst j
      rw [ite_eq_left rfl, show σ*(A i i*z i) = A i i*(σ*z i) by ring, support]
      linarith only [mul_le_mul_of_nonneg_right diagonal (abs_nonneg (z i))]
    · obtain ⟨hl, hh⟩ := off j h
      rw [ite_eq_right h, add_zero, show σ*(A i j*z j) = A i j*(σ*z j) by ring, ← mul_assoc β]
      exact (mul_le_mul_of_nonneg_left (signed _) hl).trans
        (mul_le_mul_of_nonneg_right hh (abs_nonneg _))
  have summed := Finset.sum_le_sum (s := Finset.univ) (fun j _ => entry j)
  simp only [Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true,
    ← Finset.mul_sum] at summed
  rw [mul_add]
  unfold weightedNorm
  linarith only [summed, signed r]

/-- The selected coordinate has a uniform scalar forcing bound β V + R on
this interval. R can be its absolute defect bound or an unweighted L¹ bound
on the entire defect. All estimates are in enthalpy coordinates. -/
theorem componentReconstruction (A : ℝ → ι → ι → ℝ) (w : ι → ℝ)
    (z : ℝ → ι → ℝ) (r : ℝ → ℝ) (i : ι) {start stop a β V R initial : ℝ}
    (hβ : 0 ≤ β) (damping : 0 < a+β*w i)
    (diagonal : ∀ t ∈ Ico start stop, A t i i ≤ -a)
    (off : ∀ t ∈ Ico start stop, ∀ j, i ≠ j → 0 ≤ A t i j ∧ A t i j ≤ β*w j)
    (cont : ContinuousOn (fun t => z t i) (Icc start stop))
    (ode : ∀ t ∈ Ico start stop, HasDerivWithinAt (fun u => z u i)
      ((∑ j, A t i j*z t j) + r t) (Ici t) t)
    (envelope : ∀ t ∈ Ico start stop, weightedNorm w (z t) ≤ V)
    (defect : ∀ t ∈ Ico start stop, |r t| ≤ R)
    (initial_bound : |z start i| ≤ initial) :
    ∀ t ∈ Icc start stop, |z t i| ≤
      initial*Real.exp (-(a+β*w i)*(t-start)) +
      (β*V+R)/(a+β*w i)*(1-Real.exp (-(a+β*w i)*(t-start))) := by
  classical
  have signs (t) (ht : t ∈ Ico start stop) := exists_abs_rightDerivative (ode t ht)
  choose σ unit supporting right using signs
  let d t := if ht : t ∈ Ico start stop then σ t ht*((∑ j, A t i j*z t j)+r t) else 0
  have hright (t) (ht : t ∈ Ico start stop) :
      HasDerivWithinAt (fun u => |z u i|) (d t) (Ici t) t := by
    simpa only [d, dite_eq_left ht] using right t ht
  have hbound (t) (ht : t ∈ Ico start stop) :
      d t ≤ -(a+β*w i)*|z t i| + (β*V+R) := by
    simp only [d, dite_eq_left ht]
    have row := rowDissipation (A t) w (z t) i (r := r t) (diagonal t ht) (off t ht)
      (unit t ht) (supporting t ht)
    linarith only [row, mul_le_mul_of_nonneg_left (envelope t ht) hβ, defect t ht]
  have h := le_gronwallBound_of_liminf_deriv_right_le cont.abs
    (fun t ht _ hr => (hright t ht).liminf_right_slope_le hr) initial_bound hbound
  intro t ht
  have k := h t ht
  rw [gronwallBound_of_K_ne_0 (neg_ne_zero.mpr damping.ne')] at k
  dsimp only at k
  rw [div_neg] at k
  convert k using 1
  ring

/-- Rational comparison for any fraction of the interval. Below equilibrium
the growth bound is useful, above equilibrium the discounted excess is useful. -/
theorem rationalComponentStep {initial source c h : ℝ} (hi : 0 ≤ initial)
    (hs : 0 ≤ source) (hc : 0 < c) (hh : 0 ≤ h) :
    initial*Real.exp (-c*h) + source/c*(1-Real.exp (-c*h)) ≤
      min (initial+source*h) (source/c+max 0 (initial-source/c)/(1+c*h)) := by
  have lower := Real.add_one_le_exp (c*h)
  have discount : Real.exp (-c*h) ≤ 1/(1+c*h) := by
    rw [neg_mul, Real.exp_neg, ← one_div]
    exact one_div_le_one_div_of_le (by positivity) (by linarith)
  apply le_min
  · have coarse := rationalStep hc hh hi hs
    have denominator : 1 ≤ 1+c*h := by linarith only [mul_nonneg hc.le hh]
    exact coarse.trans (add_le_add (div_le_self hi denominator) le_rfl)
  · calc
      _ = source/c + (initial-source/c)*Real.exp (-c*h) := by ring
      _ ≤ source/c + max 0 (initial-source/c)*Real.exp (-c*h) := by
        exact add_le_add le_rfl (mul_le_mul_of_nonneg_right (le_max_right ..) (Real.exp_pos _).le)
      _ ≤ source/c + max 0 (initial-source/c)/(1+c*h) := by
        apply add_le_add le_rfl
        simpa only [one_div, div_eq_mul_inv, one_mul] using
          mul_le_mul_of_nonneg_left discount (le_max_left 0 (initial-source/c))

/-- The independent bound V/wᵢ can also be intersected with both scalar
bounds, using the envelope at the time at which the coordinate is read. -/
theorem combineEnvelope (w z : ι → ℝ) (i : ι) {V scalar : ℝ}
    (weights : ∀ j, 0 ≤ w j) (wi : 0 < w i) (peak : weightedNorm w z ≤ V)
    (row : |z i| ≤ scalar) : |z i| ≤ min (V/w i) scalar := by
  apply le_min _ row
  apply (le_div_iff₀ wi).2
  rw [mul_comm]
  exact (Finset.single_le_sum (f := fun j => w j*|z j|)
    (fun j _ => mul_nonneg (weights j) (abs_nonneg _)) (Finset.mem_univ i)).trans peak

end CVTL.ComponentStability
