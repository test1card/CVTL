import Mathlib.Tactic

namespace CVTL.OUNewtonStep

section Linear
variable {K E : Type*} [Field K] [AddCommGroup E] [Module K E]

/-- Multiplying an inverse residual matrix by the scaled RHS Jacobian
    gives the inverse minus the identity. -/
theorem inverseMinusIdentity (J S : E →ₗ[K] E) (q : K)
    (inverse : ∀ z, S (z - q • J z) = z) (v : E) :
    S (q • J v) = S v - v := by
  have eq := inverse v
  rw [map_sub] at eq
  calc
    S (q • J v) = S v - (S v - S (q • J v)) := by abel
    _ = S v - v := by rw [eq]

/-- Decompose one perturbed correction around an archived rate. The
    Taylor remainder is evaluated between the archived and old states. -/
theorem perturbedCorrection (J S : E →ₗ[K] E) (q : K)
    (base oldState trialState oldRate trialRate newRate evaluated correction
      taylor evaluationError jacobianError solveError roundoff : E)
    (state : oldState = base + q • oldRate)
    (evaluation : evaluated = trialRate + J (oldState - trialState) + taylor + evaluationError)
    (solve : correction - q • J correction + jacobianError = oldRate - evaluated + solveError)
    (update : newRate = oldRate - correction + roundoff)
    (inverse : ∀ z, S (z - q • J z) = z) :
    newRate - trialRate =
      S (J (base + q • trialRate - trialState)) +
        S (taylor + evaluationError + jacobianError - solveError) + roundoff := by
  have correction_eq : correction - q • J correction =
      oldRate - evaluated + solveError - jacobianError := by
    rw [← solve]
    abel
  have before : (oldRate - correction - trialRate) - q • J (oldRate - correction - trialRate) =
      J (base + q • trialRate - trialState) + taylor + evaluationError +
        jacobianError - solveError := by
    rw [map_sub, map_sub, smul_sub, smul_sub]
    rw [show (oldRate - correction - trialRate) -
        (q • J oldRate - q • J correction - q • J trialRate) =
        oldRate - trialRate - q • J oldRate + q • J trialRate -
          (correction - q • J correction) by abel]
    rw [correction_eq, evaluation, state]
    simp only [map_sub, map_add, map_smul]
    abel
  have applied := congrArg S before
  rw [inverse] at applied
  simp only [map_add, map_sub] at applied ⊢
  rw [update]
  rw [show oldRate - correction + roundoff - trialRate =
      (oldRate - correction - trialRate) + roundoff by abel, applied]
  abel

/-- After a correction, the change in evaluation error enters the next
    evaluated residual. A common fixed bias cancels in that difference. -/
theorem residualAfterCorrection (A : E →ₗ[K] E)
    (old new correction residualOld residualNew errorOld errorNew
      jacobianError solveError roundoff taylor : E)
    (step : new = old - correction + roundoff)
    (linear : A correction + jacobianError = residualOld + errorOld + solveError)
    (remainder : residualNew = residualOld + A (new - old) + taylor) :
    residualNew + errorNew = taylor + (errorNew - errorOld) +
      jacobianError - solveError + A roundoff := by
  have eqn : A correction =
      residualOld + errorOld + solveError - jacobianError := by
    rw [← linear]
    abel
  rw [remainder, step]
  simp only [map_add, map_sub]
  rw [eqn]
  abel

end Linear

/-- Convert a defect proportional to the unknown step into an absolute
    enclosure. The coordinate count converts the maximum norm to the 1-norm. -/
theorem encloseCorrection (distance intercept relative count previous : ℝ)
    (small : 0 < 1 - relative * count)
    (bound : distance ≤ intercept + relative * (count * distance + previous)) :
    distance ≤ (intercept + relative * previous) / (1 - relative * count) := by
  apply (le_div_iff₀ small).2
  linarith only [bound]

/-- Bound the cross terms of a separable Taylor remainder when the
    coordinate allowances draw from one shared 1-norm budget. -/
theorem sharedTaylor {I : Type*} [Fintype I] (curvature offset error : I → ℝ)
    (budget excess : ℝ) (nonneg : ∀ i, 0 ≤ error i)
    (curvature_nonneg : ∀ i, 0 ≤ curvature i)
    (total : ∑ i, error i ≤ budget) (excess_nonneg : 0 ≤ excess)
    (vertex : ∀ i, curvature i * (offset i + budget / 2) * budget ≤ excess) :
    (∑ i, curvature i * (offset i + error i) ^ 2 / 2) ≤
      (∑ i, curvature i * offset i ^ 2 / 2) + excess := by
  classical
  by_cases zero : budget = 0
  · have all_zero (i) : error i = 0 := by
      have individual := Finset.single_le_sum (fun j _ => nonneg j) (Finset.mem_univ i)
      linarith [nonneg i]
    simp only [all_zero, add_zero]
    linarith
  have pos : 0 < budget := by
    have := Finset.sum_nonneg (s := Finset.univ) (fun i _ => nonneg i)
    grind
  have term (i : I) : curvature i * (offset i + error i) ^ 2 / 2 ≤
      curvature i * offset i ^ 2 / 2 + error i * (excess / budget) := by
    have individual := (Finset.single_le_sum (fun j _ => nonneg j)
      (Finset.mem_univ i)).trans total
    have slope := (le_div_iff₀ pos).2 (vertex i)
    have upper := add_le_add_right (by linarith only [individual] :
      error i / 2 ≤ budget / 2) (offset i)
    have scaled := mul_le_mul_of_nonneg_right
      ((mul_le_mul_of_nonneg_left upper (curvature_nonneg i)).trans slope) (nonneg i)
    linarith only [scaled]
  calc
    (∑ i, curvature i * (offset i + error i) ^ 2 / 2) ≤
        ∑ i, (curvature i * offset i ^ 2 / 2 + error i * (excess / budget)) :=
      Finset.sum_le_sum (fun i _ => term i)
    _ = (∑ i, curvature i * offset i ^ 2 / 2) +
        (∑ i, error i) * (excess / budget) := by rw [Finset.sum_add_distrib, Finset.sum_mul]
    _ ≤ (∑ i, curvature i * offset i ^ 2 / 2) + excess := by
      have bound := mul_le_mul_of_nonneg_right total (div_nonneg excess_nonneg pos.le)
      rw [mul_div_cancel₀ _ pos.ne'] at bound
      linarith only [bound]

private theorem stochasticEntry {I : Type*} [Fintype I]
    (S : I → I → ℝ) (nonneg : ∀ i j, 0 ≤ S i j)
    (column : ∀ j, ∑ i, S i j = 1) (i j : I) : S i j ≤ 1 := by
  rw [← column j]
  exact Finset.single_le_sum (fun k _ => nonneg k j) (Finset.mem_univ _)

/-- Each row of the difference from the identity is bounded in absolute
    value by the input ℓ¹ norm if the inverse is column stochastic. -/
theorem stochasticShift {I : Type*} [Fintype I] [DecidableEq I]
    (S : I → I → ℝ) (nonneg : ∀ i j, 0 ≤ S i j)
    (column : ∀ j, ∑ i, S i j = 1) (v : I → ℝ) (i : I) :
    |∑ j, (S i j - (if i = j then 1 else 0)) * v j| ≤ ∑ j, |v j| := by
  have entries := stochasticEntry S nonneg column i
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro j _
  rw [abs_mul]
  have entry : |S i j - (if i = j then 1 else 0)| ≤ 1 := by
    apply abs_le.mpr
    by_cases h : i = j
    · subst j
      simp only [ite_true, eq_self]
      constructor <;> linarith [nonneg i i, entries i]
    · rw [ite_eq_right h]
      constructor <;> linarith [nonneg i j, entries j]
  simpa using mul_le_mul_of_nonneg_right entry (abs_nonneg (v j))

/-- A transfer error enters two coordinates with opposite signs.
    Its contribution after the inverse at any row costs just its magnitude. -/
theorem stochasticTransfers {I T : Type*} [Fintype I] [Fintype T]
    (S : I → I → ℝ) (nonneg : ∀ i j, 0 ≤ S i j)
    (column : ∀ j, ∑ i, S i j = 1) (source sink : T → I) (error : T → ℝ) (i : I) :
    |∑ t, (S i (source t) - S i (sink t)) * error t| ≤ ∑ t, |error t| := by
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro t _
  have entry : |S i (source t) - S i (sink t)| ≤ 1 :=
    abs_le.mpr ⟨by linarith [nonneg i (source t), stochasticEntry S nonneg column i (sink t)],
      by linarith [stochasticEntry S nonneg column i (source t), nonneg i (sink t)]⟩
  rw [abs_mul]
  simpa using mul_le_mul_of_nonneg_right entry (abs_nonneg (error t))

end CVTL.OUNewtonStep
