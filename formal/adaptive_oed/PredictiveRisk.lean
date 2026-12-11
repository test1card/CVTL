import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

/-!
# Predictive Risk, Law of Total Variance & Certified Error Transfer (OED2 M5)

Formalizes discrete-distribution expectation and variance over finite observation/state
spaces, proving:
1. Law of Total Variance (`law_of_total_variance`):
   `Var(X) = E_Y[Var(X | Y)] + Var_Y(E[X | Y])`;
2. Non-negativity of expected risk reduction (`expected_risk_reduction_nonneg`):
   `E_Y[Var(X | Y)] ≤ Var(X)`;
3. Explicit counterexample (`pointwise_increase_possible`) proving that in a
   nonlinear/heteroskedastic model a single observation realization `Y = y` can strictly
   increase conditional variance (`Var(X | Y = y) > Var(X)`) even while expected posterior
   variance strictly decreases (`E_Y[Var(X | Y)] < Var(X)`);
4. Certified transfer of numerical, model-discrepancy, and statistical bounds onto the
   total target error budget (`certified_error_budget_transfer`, `certified_grid_budget_transfer`).
-/

namespace CVTL.AdaptiveOED.PredictiveRisk

open scoped BigOperators
noncomputable section

/-- Weighted expectation `E[f] = ∑ i ∈ s, w i * f i`. -/
def expectation {α : Type*} (s : Finset α) (w f : α → ℝ) : ℝ :=
  ∑ i ∈ s, w i * f i

/-- Weighted variance `Var(f) = ∑ i ∈ s, w i * (f i - E[f])²`. -/
def variance {α : Type*} (s : Finset α) (w f : α → ℝ) : ℝ :=
  ∑ i ∈ s, w i * (f i - expectation s w f) ^ 2

/-- Variance is nonnegative for any nonnegative probability weights. -/
theorem variance_nonneg {α : Type*} (s : Finset α) {w : α → ℝ} (f : α → ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) :
    0 ≤ variance s w f := by
  unfold variance
  apply Finset.sum_nonneg
  intro i hi
  exact mul_nonneg (hw i hi) (sq_nonneg _)

/-- Centered first moment vanishes whenever weights sum to 1. -/
lemma sum_centered_eq_zero {α : Type*} (s : Finset α) {w : α → ℝ} (f : α → ℝ)
    (hsum : ∑ i ∈ s, w i = 1) :
    ∑ i ∈ s, w i * (f i - expectation s w f) = 0 := by
  have h1 :
      ∑ i ∈ s, w i * (f i - expectation s w f) =
        (∑ i ∈ s, w i * f i) - (∑ i ∈ s, w i) * expectation s w f := by
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [h1, hsum, one_mul]
  unfold expectation
  ring

section LawOfTotalVariance

variable {α β : Type*}

/-- Conditional mean `E[X | Y = y]`. -/
def condMean (sX : Finset α) (pXgY : β → α → ℝ) (X : α → ℝ) (y : β) : ℝ :=
  expectation sX (pXgY y) X

/-- Conditional variance `Var(X | Y = y)`. -/
def condVar (sX : Finset α) (pXgY : β → α → ℝ) (X : α → ℝ) (y : β) : ℝ :=
  variance sX (pXgY y) X

/-- Total (prior) mean `E[X] = ∑_y ∑_x p(y) p(x|y) X(x)`. -/
def totalMean (sY : Finset β) (sX : Finset α) (pY : β → ℝ) (pXgY : β → α → ℝ) (X : α → ℝ) : ℝ :=
  ∑ y ∈ sY, ∑ x ∈ sX, pY y * pXgY y x * X x

/-- Total (prior) variance `Var(X) = ∑_y ∑_x p(y) p(x|y) (X(x) - E[X])²`. -/
def totalVar (sY : Finset β) (sX : Finset α) (pY : β → ℝ) (pXgY : β → α → ℝ) (X : α → ℝ) : ℝ :=
  ∑ y ∈ sY, ∑ x ∈ sX, pY y * pXgY y x * (X x - totalMean sY sX pY pXgY X) ^ 2

/-- Law of Total Expectation: `E[X] = E_Y[E[X | Y]]`. -/
theorem law_of_total_expectation (sY : Finset β) (sX : Finset α)
    (pY : β → ℝ) (pXgY : β → α → ℝ) (X : α → ℝ) :
    totalMean sY sX pY pXgY X = expectation sY pY (condMean sX pXgY X) := by
  unfold totalMean condMean expectation
  apply Finset.sum_congr rfl
  intro y _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro x _
  ring

/-- Law of Total Variance (Eve's law):
    `Var(X) = E_Y[Var(X | Y)] + Var_Y(E[X | Y])`. -/
theorem law_of_total_variance (sY : Finset β) (sX : Finset α)
    (pY : β → ℝ) (pXgY : β → α → ℝ) (X : α → ℝ)
    (hCondSum : ∀ y ∈ sY, ∑ x ∈ sX, pXgY y x = 1) :
    totalVar sY sX pY pXgY X =
      expectation sY pY (condVar sX pXgY X) + variance sY pY (condMean sX pXgY X) := by
  set μ := totalMean sY sX pY pXgY X
  have hμ : μ = expectation sY pY (condMean sX pXgY X) :=
    law_of_total_expectation sY sX pY pXgY X
  unfold totalVar expectation condVar variance
  rw [← hμ, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro y hy
  set m := condMean sX pXgY X y
  have hcross : ∑ x ∈ sX, pXgY y x * (X x - m) = 0 :=
    sum_centered_eq_zero sX X (hCondSum y hy)
  have hinner :
      ∑ x ∈ sX, pY y * pXgY y x * (X x - μ) ^ 2 =
        pY y * (∑ x ∈ sX, pXgY y x * (X x - m) ^ 2) +
          2 * pY y * (m - μ) * (∑ x ∈ sX, pXgY y x * (X x - m)) +
          pY y * (m - μ) ^ 2 * (∑ x ∈ sX, pXgY y x) := by
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
      ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro x _
    ring
  rw [hinner, hcross, hCondSum y hy]
  dsimp only [m, condMean]
  ring

/-- Expected risk reduction is nonnegative: `E_Y[Var(X | Y)] ≤ Var(X)`. -/
theorem expected_risk_reduction_nonneg (sY : Finset β) (sX : Finset α)
    (pY : β → ℝ) (pXgY : β → α → ℝ) (X : α → ℝ)
    (hpY : ∀ y ∈ sY, 0 ≤ pY y)
    (hCondSum : ∀ y ∈ sY, ∑ x ∈ sX, pXgY y x = 1) :
    expectation sY pY (condVar sX pXgY X) ≤ totalVar sY sX pY pXgY X := by
  rw [law_of_total_variance sY sX pY pXgY X hCondSum]
  have hv : 0 ≤ variance sY pY (condMean sX pXgY X) :=
    variance_nonneg sY (condMean sX pXgY X) hpY
  linarith

/-- Explicit heteroskedastic/nonlinear counterexample (PLAN.md §6 & §8):
    There exists a valid joint probability model over `(Y, X) ∈ Fin 2 × Fin 2` such that:
    - expected posterior variance strictly decreases: `E_Y[Var(X | Y)] < Var(X)`, AND
    - for a specific realization `y = 1`, the realized posterior variance strictly exceeds
      the prior variance: `Var(X) < Var(X | Y = 1)`. -/
theorem pointwise_increase_possible :
    ∃ (pY : Fin 2 → ℝ) (pXgY : Fin 2 → Fin 2 → ℝ) (X : Fin 2 → ℝ),
      (∀ y, 0 ≤ pY y) ∧ (∑ y : Fin 2, pY y = 1) ∧
      (∀ y x, 0 ≤ pXgY y x) ∧ (∀ y, ∑ x : Fin 2, pXgY y x = 1) ∧
      expectation Finset.univ pY (condVar Finset.univ pXgY X) <
        totalVar Finset.univ Finset.univ pY pXgY X ∧
      totalVar Finset.univ Finset.univ pY pXgY X <
        condVar Finset.univ pXgY X 1 := by
  let pY : Fin 2 → ℝ := fun _ => (1 / 2 : ℝ)
  let pXgY : Fin 2 → Fin 2 → ℝ := fun y x =>
    if y = 0 then (if x = 0 then 1 else 0) else (1 / 2 : ℝ)
  let X : Fin 2 → ℝ := fun x => if x = 0 then (-1 : ℝ) else (3 : ℝ)
  refine ⟨pY, pXgY, X, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro y; simp [pY]
  · simp [pY]
  · intro y x
    fin_cases y <;> fin_cases x <;> simp [pXgY]
  · intro y
    fin_cases y <;> simp [pXgY]
  · have hExp : expectation Finset.univ pY (condVar Finset.univ pXgY X) = 2 := by
      simp [expectation, condVar, variance, pY, pXgY, X]
      norm_num
    have hTot : totalVar Finset.univ Finset.univ pY pXgY X = 3 := by
      simp [totalVar, totalMean, pY, pXgY, X]
      norm_num
    linarith
  · have hTot : totalVar Finset.univ Finset.univ pY pXgY X = 3 := by
      simp [totalVar, totalMean, pY, pXgY, X]
      norm_num
    have hC1 : condVar Finset.univ pXgY X 1 = 4 := by
      simp [condVar, variance, expectation, pXgY, X]
      norm_num
    linarith

end LawOfTotalVariance

/-! ### Certified transfer of numerical, model-discrepancy, and statistical error bounds -/

/-- Triangle-inequality decomposition of total target error into numerical solver error,
    model discrepancy, and statistical estimation error. -/
theorem certified_error_budget_transfer
    {qHat qNum qModel qTrue εNum εModel εStat : ℝ}
    (hNum : |qHat - qNum| ≤ εNum)
    (hModel : |qNum - qModel| ≤ εModel)
    (hStat : |qModel - qTrue| ≤ εStat) :
    |qHat - qTrue| ≤ εNum + εModel + εStat := by
  have h1 : |qHat - qTrue| ≤ |qHat - qNum| + |qNum - qTrue| := by
    have heq : qHat - qTrue = (qHat - qNum) + (qNum - qTrue) := by ring
    rw [heq]
    exact abs_add_le _ _
  have h2 : |qNum - qTrue| ≤ |qNum - qModel| + |qModel - qTrue| := by
    have heq : qNum - qTrue = (qNum - qModel) + (qModel - qTrue) := by ring
    rw [heq]
    exact abs_add_le _ _
  linarith

/-- Uniform certified transfer over any finite target temperature grid `Fin m`:
    if numerical, model, and statistical error budgets hold pointwise on every grid node,
    then total error meets the sum budget on every grid node. -/
theorem certified_grid_budget_transfer {m : ℕ}
    {qHat qNum qModel qTrue εNum εModel εStat : Fin m → ℝ}
    (hNum : ∀ i, |qHat i - qNum i| ≤ εNum i)
    (hModel : ∀ i, |qNum i - qModel i| ≤ εModel i)
    (hStat : ∀ i, |qModel i - qTrue i| ≤ εStat i) :
    ∀ i, |qHat i - qTrue i| ≤ εNum i + εModel i + εStat i :=
  fun i => certified_error_budget_transfer (hNum i) (hModel i) (hStat i)

end

end CVTL.AdaptiveOED.PredictiveRisk
