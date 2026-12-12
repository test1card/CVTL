import PartialLedger

/-! Conditional recalibration in an additive interval ledger. All scalar
radii and the limit are in watts. For a selected group, `h` is the radius
of its replacement, possibly a joint bound including some formerly missing
terms. `R` is the sum of radii of the remaining disjoint missing terms. -/

namespace CVTL.Identifiability.RepairBudget
open PartialLedger

/-- Subtracting the old selected radius leaves precisely the radius of the
unchanged rows. The terms may carry either sign in the window balance. -/
theorem unchangedRadius {ι : Type*} [DecidableEq ι] (known selected : Finset ι)
    (subset : selected ⊆ known) (subtract : ι → Bool) (energy : ι → Band) (L : ℝ) :
    radius (wattBand (known \ selected) subtract energy L) =
      radius (wattBand known subtract energy L) - radius (wattBand selected subtract energy L) := by
  simp only [wattRadius, Finset.sum_sdiff_eq_sub subset, sub_div]

/-- At fixed replacement radius, the feasible nonnegative residual totals
are exactly the closed interval up to the remaining allowance. -/
theorem residualRange (U S g h R : ℝ) :
    (0 ≤ R ∧ S - g + h + R ≤ U) ↔ R ∈ Set.Icc 0 (U - (S - g) - h) := by
  change _ ↔ 0 ≤ R ∧ R ≤ _
  constructor <;> rintro ⟨lo, hi⟩ <;> exact ⟨lo, by linarith⟩

/-- Lower bounds on both radii give a necessary and sufficient condition for
the existence of abstract budget numbers obeying those lower bounds. -/
theorem feasibleAtFloors (U S g hMin rMin : ℝ) :
    (∃ h R : ℝ, hMin ≤ h ∧ rMin ≤ R ∧ S - g + h + R ≤ U) ↔
      hMin + rMin ≤ U - (S - g) := by
  constructor
  · rintro ⟨h, R, hh, hR, met⟩
    linarith
  · intro met
    exact ⟨hMin, rMin, le_rfl, le_rfl, by linarith⟩

/-- Even ideal replacement and completion cannot repair an over-budget
unchanged group if all added radii are nonnegative. -/
theorem impossibleRepair {U S g h R : ℝ} (negative : U - (S - g) < 0)
    (hh : 0 ≤ h) (hR : 0 ≤ R) : U < S - g + h + R := by linarith

/-- A replacement that consumes the entire allowance forces every admissible
nonnegative remaining total to equal zero. -/
theorem saturatedRepair {U S g h R : ℝ} (full : S - g + h = U) (hR : 0 ≤ R) :
    S - g + h + R ≤ U ↔ R = 0 := by
  constructor <;> intro H <;> linarith

/-- A proposed reduction must cover the existing excess and all remaining
missing radii together. -/
theorem requiredReduction (U S g h R : ℝ) :
    S - g + h + R ≤ U ↔ S - U + R ≤ g - h := by
  constructor <;> intro H <;> linarith

end CVTL.Identifiability.RepairBudget
