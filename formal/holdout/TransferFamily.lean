import PlannedAccuracy
import ProgrammeComparison

namespace CVTL.Holdout.TransferFamily
open Set

/-- All named target support requirements and all named group accuracy ranks
must hold on the frozen second-mass family. For each target, `support` is the
conclusion of `ProgrammeComparison.commonShare` for the two masses. For each
group, `rank` is the conclusion of `PlannedAccuracy.plannedRank` for every
planned row of the second mass, including missing estimates or references. -/
theorem familyDecision {Target Group : Type*} (targets : Finset Target) (groups : Finset Group)
    {lowerShare share upperShare required : Target → ℝ}
    {certain hits possible k : Group → ℕ}
    (support : ∀ t ∈ targets, share t ∈ Icc (lowerShare t) (upperShare t))
    (rank : ∀ g ∈ groups, (k g ≤ certain g → k g ≤ hits g) ∧ (possible g < k g → hits g < k g)) :
    let passes := (∀ t ∈ targets, required t ≤ share t) ∧ (∀ g ∈ groups, k g ≤ hits g)
    (((∀ t ∈ targets, required t ≤ lowerShare t) ∧ (∀ g ∈ groups, k g ≤ certain g)) → passes) ∧
    (((∃ t ∈ targets, upperShare t < required t) ∨ (∃ g ∈ groups, possible g < k g)) → ¬ passes) := by
  intro passes
  have decision (t : Target) (ht : t ∈ targets) :=
    TemperatureUnion.shareDecision (required := required t) (support t ht)
  constructor
  · rintro ⟨supports, counts⟩
    exact ⟨fun t ht => (decision t ht).1 (supports t ht), fun g hg => (rank g hg).1 (counts g hg)⟩
  · rintro (⟨t, ht, out⟩ | ⟨g, hg, out⟩) ⟨supports, counts⟩
    · exact (not_lt_of_ge (supports t ht)) ((decision t ht).2 out)
    · exact (not_lt_of_ge (counts g hg)) ((rank g hg).2 out)

end CVTL.Holdout.TransferFamily
