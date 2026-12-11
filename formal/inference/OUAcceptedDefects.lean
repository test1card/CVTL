import Mathlib.Tactic

namespace CVTL.OUAcceptedDefects

section Newton
variable {E : Type*} [AddCommGroup E]

/-- The residual is evaluated at the old rate; the returned rate includes the correction. -/
theorem oldEvaluation (old returned evaluated ideal correction residual forcing : E)
    (step : returned = old - correction) (res : residual = old - evaluated)
    (gap : forcing = evaluated - ideal) :
    returned - ideal = residual + forcing - correction := by
  rw [step, res, gap]
  abel

end Newton

/-- Componentwise old/new Cauchy scale, allowing arbitrary finite component sets
(e.g. projection to the six physical coordinates). -/
theorem correctionBudget {I : Type*} [Fintype I]
    (old returned ideal residual forcing correction : I → ℝ)
    (atol rtol Q R F : ℝ) (hr : 0 ≤ rtol) (small : rtol < 1)
    (eval : ∀ i, old i = ideal i + residual i + forcing i)
    (step : ∀ i, returned i = old i - correction i)
    (cauchy : ∀ i, |correction i| ≤ atol + rtol * max |old i| |returned i|)
    (qbound : ∑ i, |ideal i| ≤ Q) (rbound : ∑ i, |residual i| ≤ R)
    (fbound : ∑ i, |forcing i| ≤ F) :
    ∑ i, |correction i| ≤ (Fintype.card I * atol + rtol * (Q + R + F)) / (1 - rtol) := by
  have hold : ∑ i, |old i| ≤ Q + R + F := calc
    _ ≤ ∑ i, (|ideal i| + |residual i| + |forcing i|) := by
      apply Finset.sum_le_sum
      intro i _
      rw [eval]
      exact (abs_add_le ..).trans (add_le_add_left (abs_add_le ..) _)
    _ ≤ _ := by simp_rw [Finset.sum_add_distrib]; gcongr
  have bound : ∑ i, |correction i| ≤ Fintype.card I * atol +
      rtol * (Q + R + F + ∑ i, |correction i|) := calc
    _ ≤ ∑ i, (atol + rtol * (|old i| + |correction i|)) := by
      apply Finset.sum_le_sum
      intro i _
      apply (cauchy i).trans
      apply add_le_add_right
      apply mul_le_mul_of_nonneg_left _ hr
      apply max_le (le_add_of_nonneg_right (abs_nonneg _))
      rw [step]
      exact abs_sub _ _
    _ ≤ _ := by
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_add_distrib]
      simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      gcongr
  apply (le_div_iff₀ (sub_pos.mpr small)).2
  linarith

/-- Bound the ideal rate at a supported old witness from the ideal stage
    rate and the affine dependence of its stage error on that same rate. -/
theorem supportedRate {Q reference L state intercept slope : ℝ} (lip : 0 ≤ L)
    (rate : Q ≤ reference + L * state) (affine : state ≤ intercept + slope * Q)
    (contractive : L * slope < 1) :
    Q ≤ (reference + L * intercept) / (1 - L * slope) := by
  apply (le_div_iff₀ (sub_pos.mpr contractive)).mpr
  have bound := mul_le_mul_of_nonneg_left affine lip
  nlinarith only [rate, bound]

section Tableau
variable {K E I : Type*} [Field K] [AddCommGroup E] [Module K E] [Fintype I]

/-- Rate forcing at old witnesses and stage-minus-assembly defects enter as
separate terms in the full coupled tableau, including an FSAL witness. -/
theorem fullStage (a : I → I → K) (w z returned exactRate evaluatedIdeal : I → E)
    (M : I → E →ₗ[K] E) (u v : E) (r : I → E)
    (old : ∀ i, w i = u + ∑ j, a i j • returned j + r i)
    (refStage : ∀ i, z i = v + ∑ j, a i j • exactRate j)
    (sec : ∀ j, evaluatedIdeal j - exactRate j = M j (w j - z j)) (i : I) :
    (w i - z i) - ∑ j, a i j • M j (w j - z j) =
      (u - v) + (∑ j, a i j • (returned j - evaluatedIdeal j)) + r i := by
  simp_rw [← sec, smul_sub, Finset.sum_sub_distrib]
  nth_rw 1 [old i]
  nth_rw 1 [refStage i]
  abel

omit [Fintype I] in
/-- Resolve all columns before taking norms. The final row's residual injection
is removed by the readout, yielding the signed operator last ∘ inverse − last. -/
theorem signedReadout (S : (I → E) →ₗ[K] (I → E)) (last : I)
    (delta input rate r : I → E) (rounding output : E)
    (resolved : delta = S (input + rate + r))
    (readout : output = delta last - r last + rounding) :
    output = S input last + S rate last +
      ((S r) last - r last) + rounding := by
  rw [readout, resolved]
  simp [map_add, sub_eq_add_neg, add_assoc]

end Tableau
end CVTL.OUAcceptedDefects
