import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Linarith

/-! Bounds on a validation decision for fixed rows with independent physical
references. These statements are deterministic on the event on which the
reference intervals are jointly valid. The row set is selected before
reference disclosure. -/

namespace CVTL.Holdout.ValidationBounds

/-- Convert a traceable reference interval around its reported center to
absolute discrepancy bounds for a fixed reported estimate. -/
theorem discrepancy {estimate center truth radius : ℝ} (h : |truth - center| ≤ radius) :
    max 0 (|estimate - center| - radius) ≤ |estimate - truth| ∧
      |estimate - truth| ≤ |estimate - center| + radius := by
  have forward := abs_sub_le estimate truth center
  have back := abs_sub_le estimate center truth
  rw [abs_sub_comm center truth] at back
  exact ⟨max_le (abs_nonneg _) (by linarith), by linarith⟩

/-- Bracket the number of validation rows whose true absolute discrepancy
does not exceed the declared tolerance. -/
theorem thresholdCounts {I : Type*} (rows : Finset I) (lo error hi : I → ℝ)
    (tolerance : ℝ) (valid : ∀ i ∈ rows, lo i ≤ error i ∧ error i ≤ hi i) :
    haveI := Classical.propDecidable
    (rows.filter (fun i => hi i ≤ tolerance)).card ≤
      (rows.filter (fun i => error i ≤ tolerance)).card ∧
    (rows.filter (fun i => error i ≤ tolerance)).card ≤
      (rows.filter (fun i => lo i ≤ tolerance)).card := by
  classical
  constructor
  · apply Finset.card_le_card
    intro i hi
    rcases Finset.mem_filter.mp hi with ⟨hr, ht⟩
    exact Finset.mem_filter.mpr ⟨hr, (valid i hr).2.trans ht⟩
  · apply Finset.card_le_card
    intro i hi
    rcases Finset.mem_filter.mp hi with ⟨hr, ht⟩
    exact Finset.mem_filter.mpr ⟨hr, (valid i hr).1.trans ht⟩

/-- For a prespecified rank k, the lower count can certify acceptance,
and the upper count can independently certify failure. At other count
pairs, neither conclusion follows from these two sufficient comparisons. -/
theorem rankDecision {I : Type*} (rows : Finset I) (lo error hi : I → ℝ)
    (tolerance : ℝ) (k : ℕ) (valid : ∀ i ∈ rows, lo i ≤ error i ∧ error i ≤ hi i) :
    haveI := Classical.propDecidable
    (k ≤ (rows.filter (fun i => hi i ≤ tolerance)).card →
      k ≤ (rows.filter (fun i => error i ≤ tolerance)).card) ∧
    ((rows.filter (fun i => lo i ≤ tolerance)).card < k →
      (rows.filter (fun i => error i ≤ tolerance)).card < k) := by
  classical
  obtain ⟨lower, upper⟩ := thresholdCounts rows lo error hi tolerance valid
  exact ⟨fun h => h.trans lower, fun h => lt_of_le_of_lt upper h⟩

end CVTL.Holdout.ValidationBounds
