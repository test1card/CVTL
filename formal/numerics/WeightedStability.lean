import ThermalStability
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FinCases
import Mathlib.Algebra.BigOperators.Fin

/-! A weighted L¹ estimate for the difference between two enthalpy trajectories.
The chosen secant matrix can vary with both trajectories and with time.
Off-diagonal entries are nonnegative. Negative weighted column-sum bounds
are required on the joint trajectory tube. The three-node specialization uses
the two conductive links of Bench B and its linear contact to the prescribed
4 K boundary. For w=(1.057,1.04,1), the numerical rates depend on the verified
temperature interval and the actual material tables. -/

namespace CVTL.WeightedStability

open Set CVTL.ThermalStability
open scoped BigOperators

variable {ι : Type*} [Fintype ι]

/-- Nonnegative weights give a seminorm. Strictly positive weights give a norm. -/
noncomputable def weightedNorm (w x : ι → ℝ) : ℝ := ∑ i, w i * |x i|

/-- Comparison of a Metzler matrix in the weighted L¹ norm. The diagonal is
handled using the exact supporting sign; off the diagonal any sign suffices. -/
theorem columnDissipation (A : ι → ι → ℝ) (w z σ : ι → ℝ) (γ : ℝ)
    (weights : ∀ i, 0 ≤ w i) (metzler : ∀ i j, i ≠ j → 0 ≤ A i j)
    (columns : ∀ j, (∑ i, w i * A i j) ≤ -γ * w j)
    (unit : ∀ i, |σ i| ≤ 1) (support : ∀ i, σ i * z i = |z i|) :
    (∑ i, w i * (σ i * ∑ j, A i j * z j)) ≤ -γ * weightedNorm w z := by
  have entry (i j : ι) : w i * (σ i * (A i j * z j)) ≤ w i * A i j * |z j| := by
    by_cases same : i = j
    · subst j
      rw [show σ i * (A i i * z i) = A i i * (σ i * z i) by ring, support, mul_assoc]
    · have hσ : σ i * z j ≤ |z j| := calc
        _ ≤ |σ i * z j| := le_abs_self _
        _ = |σ i| * |z j| := abs_mul _ _
        _ ≤ 1 * |z j| := mul_le_mul_of_nonneg_right (unit i) (abs_nonneg _)
        _ = _ := one_mul _
      calc
        _ = (w i * A i j) * (σ i * z j) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left hσ (mul_nonneg (weights i) (metzler i j same))
  simp_rw [Finset.mul_sum]
  calc
    _ ≤ ∑ i, ∑ j, w i * A i j * |z j| :=
      Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j _ => entry i j))
    _ = ∑ j, (∑ i, w i * A i j) * |z j| := by
      rw [Finset.sum_comm]
      simp_rw [Finset.sum_mul]
    _ ≤ ∑ j, (-γ * w j) * |z j| :=
      Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_right (columns j) (abs_nonneg _))
    _ = _ := by simp [weightedNorm, Finset.mul_sum, mul_assoc]

/-- On one interval with a uniform defect in weighted watts, recover the
exponentially damped initial error plus the integrated defect response. Here
z is the signed trajectory difference and r is the correspondingly signed
reconstruction defect. -/
theorem weightedReconstruction (A : ℝ → ι → ι → ℝ) (w : ι → ℝ) (z r : ℝ → ι → ℝ)
    {a b γ initial defect : ℝ} (rate : 0 < γ) (weights : ∀ i, 0 ≤ w i)
    (metzler : ∀ t ∈ Ico a b, ∀ i j, i ≠ j → 0 ≤ A t i j)
    (columns : ∀ t ∈ Ico a b, ∀ j, (∑ i, w i * A t i j) ≤ -γ * w j)
    (cont : ∀ i, ContinuousOn (fun t => z t i) (Icc a b))
    (ode : ∀ t ∈ Ico a b, ∀ i, HasDerivWithinAt (fun u => z u i)
      ((∑ j, A t i j * z t j) + r t i) (Ici t) t)
    (start : weightedNorm w (z a) ≤ initial)
    (resid : ∀ t ∈ Ico a b, weightedNorm w (r t) ≤ defect) :
    ∀ t ∈ Icc a b, weightedNorm w (z t) ≤
      initial * Real.exp (-γ*(t-a)) + defect/γ * (1-Real.exp (-γ*(t-a))) := by
  classical
  let v t i := (∑ j, A t i j * z t j) + r t i
  have signs : ∀ t, t ∈ Ico a b → ∀ i, ∃ s : ℝ, |s| ≤ 1 ∧ s * z t i = |z t i| ∧
      HasDerivWithinAt (fun u => |z u i|) (s*v t i) (Ici t) t := by
    intro t ht i
    exact exists_abs_rightDerivative (ode t ht i)
  choose σ unit supporting right using signs
  let d t := if ht : t ∈ Ico a b then ∑ i, w i * (σ t ht i * v t i) else 0
  have hcont : ContinuousOn (fun t => weightedNorm w (z t)) (Icc a b) :=
    continuousOn_finsetSum _ (fun i _ => continuousOn_const.mul (cont i).abs)
  have hright (t) (ht : t ∈ Ico a b) : HasDerivWithinAt (fun u => weightedNorm w (z u))
      (d t) (Ici t) t := by
    simp only [d, dite_eq_left ht, weightedNorm]
    exact HasDerivWithinAt.fun_sum (fun i _ => (right t ht i).const_mul (w i))
  have hbound (t) (ht : t ∈ Ico a b) : d t ≤ -γ * weightedNorm w (z t) + defect := by
    have mat := columnDissipation (A t) w (z t) (σ t ht) γ weights (metzler t ht)
      (columns t ht) (unit t ht) (supporting t ht)
    have remainder (i) : w i * (σ t ht i * r t i) ≤ w i * |r t i| := by
      apply mul_le_mul_of_nonneg_left _ (weights i)
      apply (le_abs_self _).trans
      rw [abs_mul]
      simpa using mul_le_mul_of_nonneg_right (unit t ht i) (abs_nonneg (r t i))
    have sum := (Finset.sum_le_sum (fun i _ => remainder i)).trans (resid t ht)
    simp only [d, dite_eq_left ht, v, mul_add, Finset.sum_add_distrib]
    exact add_le_add mat sum
  have h := le_gronwallBound_of_liminf_deriv_right_le hcont
    (fun t ht _ hr => (hright t ht).liminf_right_slope_le hr) start hbound
  intro t ht
  have k := h t ht
  rw [gronwallBound_of_K_ne_0 (neg_ne_zero.mpr rate.ne')] at k
  convert k using 1
  ring

/-- Rational upper bound on the homogeneous discount and a conservative
defect integral for one leaf with nonnegative duration. -/
theorem rationalStep {γ h initial defect : ℝ} (rate : 0 < γ) (length : 0 ≤ h)
    (hi : 0 ≤ initial) (hd : 0 ≤ defect) :
    initial*Real.exp (-γ*h) + defect/γ*(1-Real.exp (-γ*h)) ≤
      initial/(1+γ*h) + defect*h := by
  have pos : 0 < 1+γ*h := by positivity
  have lower := Real.add_one_le_exp (γ*h)
  have discount : Real.exp (-γ*h) ≤ 1/(1+γ*h) := by
    rw [neg_mul, Real.exp_neg, ← one_div]
    exact one_div_le_one_div_of_le pos (by linarith)
  have limited : 1-Real.exp (-γ*h) ≤ γ*h := by
    linarith only [Real.add_one_le_exp (-γ*h)]
  have first := mul_le_mul_of_nonneg_left discount hi
  have second := mul_le_mul_of_nonneg_left limited (div_nonneg hd rate.le)
  calc
    _ ≤ initial*(1/(1+γ*h)) + defect/γ*(γ*h) := add_le_add first second
    _ = _ := by rw [← mul_assoc (defect/γ), div_mul_cancel₀ _ rate.ne']; ring

/-- Composition over any number of leaves without imposing one common
defect bound on a possibly subdivided accepted step. The initial error
decays with the full elapsed time; all unsigned local error budgets may add. -/
theorem joinDiscounts {γ h k initial leftCost rightCost mid final : ℝ}
    (rate : 0 ≤ γ) (length : 0 ≤ k) (cost : 0 ≤ leftCost)
    (left : mid ≤ initial*Real.exp (-γ*h) + leftCost)
    (right : final ≤ mid*Real.exp (-γ*k) + rightCost) :
    final ≤ initial*Real.exp (-γ*(h+k)) + (leftCost+rightCost) := by
  have damp : Real.exp (-γ*k) ≤ 1 := Real.exp_le_one_iff.mpr (mul_nonpos_of_nonpos_of_nonneg (by linarith) length)
  have applyLeft := mul_le_mul_of_nonneg_right left (Real.exp_pos (-γ*k)).le
  have bounded := mul_le_mul_of_nonneg_left damp cost
  rw [mul_add, Real.exp_add]
  linarith only [right, applyLeft, bounded]

namespace Three

/-- kᵢ is the mean k on the temperature secant of node i, Cᵢ is mᵢ times
the mean c_p on the same secant. The same C₂ divides conduction and bath
loss in the last column. At coincident endpoints take the point values. -/
noncomputable def secant (a b g : ℝ) (k C : Fin 3 → ℝ) : Fin 3 → Fin 3 → ℝ :=
  ![![-a*k 0/C 0, a*k 1/C 1, 0],
    ![a*k 0/C 0, -(a+b)*k 1/C 1, b*k 2/C 2],
    ![0, b*k 1/C 1, -(b*k 2+g)/C 2]]

theorem metzler {a b g : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (k C : Fin 3 → ℝ)
    (hk : ∀ i, 0 ≤ k i) (hC : ∀ i, 0 < C i) :
    ∀ i j, i ≠ j → 0 ≤ secant a b g k C i j := by
  intro i j h
  fin_cases i <;> fin_cases j <;> simp_all [secant] <;> apply div_nonneg (mul_nonneg (by assumption) (hk _)) (hC _).le

theorem weightedColumns (a b g : ℝ) (k C w : Fin 3 → ℝ) :
    (fun j => ∑ i, w i * secant a b g k C i j) =
    ![-((w 0-w 1)*a)*k 0/C 0,
      -((w 1-w 2)*b-(w 0-w 1)*a)*k 1/C 1,
      ((w 1-w 2)*b*k 2 - w 2*g)/C 2] := by
  funext j
  fin_cases j <;> simp [Fin.sum_univ_three, secant] <;> ring

/-- The three physical RHS differences on the two trajectories. The changes
in K are kᵢ zᵢ/Cᵢ and the final T difference is z₂/C₂. Heater and shared
prescribed inputs cancel. -/
theorem secantRhs (a b g : ℝ) (k C z : Fin 3 → ℝ) :
    let dK := fun i => k i * z i / C i
    (fun i => ∑ j, secant a b g k C i j * z j) =
      ![-a*(dK 0-dK 1), a*(dK 0-dK 1) - b*(dK 1-dK 2),
        b*(dK 1-dK 2) - g*z 2/C 2] := by
  funext i
  fin_cases i <;> simp [Fin.sum_univ_three, secant] <;> ring

/-- The weighted column constraints are affine in k(T) and C(T). For
a common piecewise-linear temperature grid, checking both knots checks
the whole cell, preserving their correlation. -/
theorem affineKnotBound {s c d k₀ k₁ C₀ C₁ u : ℝ} (hu : u ∈ Icc (0 : ℝ) 1)
    (left : s*k₀+c ≤ d*C₀) (right : s*k₁+c ≤ d*C₁) :
    s*((1-u)*k₀+u*k₁)+c ≤ d*((1-u)*C₀+u*C₁) := by
  nlinarith only [mul_le_mul_of_nonneg_left left (sub_nonneg.mpr hu.2),
    mul_le_mul_of_nonneg_left right hu.1]

open MeasureTheory in
/-- Extend the same constraint to the paired mean k and C for an arbitrary
nondegenerate temperature secant. Order the two temperatures first; both
primitive increments reverse sign together in the opposite direction. -/
theorem affineSecantBound {a b s c d : ℝ} (k C : ℝ → ℝ) (ab : a < b)
    (hk : IntervalIntegrable k volume a b) (hC : IntervalIntegrable C volume a b)
    (pointwise : ∀ t ∈ Icc a b, s*k t+c ≤ d*C t) :
    s*((∫ t in a..b, k t)/(b-a)) + c ≤ d*((∫ t in a..b, C t)/(b-a)) := by
  have hc : IntervalIntegrable (fun _ => c) volume a b := intervalIntegrable_const
  have integral := intervalIntegral.integral_mono_on ab.le ((hk.const_mul s).add hc)
    (hC.const_mul d) pointwise
  rw [intervalIntegral.integral_add (hk.const_mul s) hc,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const,
    intervalIntegral.integral_const_mul, smul_eq_mul] at integral
  have ordered := div_le_div_of_nonneg_right integral (sub_nonneg.mpr ab.le)
  convert ordered using 1 <;> field_simp [(sub_pos.mpr ab).ne']

/-- For distinct temperatures, the two nonzero-width mean values reconstruct
both the conductivity-primitive jump and the temperature jump from the same
enthalpy jump. At equal temperatures all jumps in the RHS are zero. -/
theorem secantIncrements {width integratedK deltaH : ℝ} (hw : width ≠ 0) (hh : deltaH ≠ 0) :
    (integratedK/width)*deltaH/(deltaH/width) = integratedK ∧
      deltaH/(deltaH/width) = width := by
  constructor <;> field_simp [hw, hh]

end Three
end CVTL.WeightedStability
