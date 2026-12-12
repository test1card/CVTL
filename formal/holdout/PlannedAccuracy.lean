import PlannedFamily

namespace CVTL.Holdout.PlannedAccuracy
open PlannedFamily Set

/-- The issued point and its reported half-width belong to one frozen
estimator. The report's suitability and the width gate are evaluated first. -/
noncomputable def eligible (suitable : Bool) (point halfWidth : Option ℝ) (U : ℝ) : Option ℝ :=
  match halfWidth with
  | none => none
  | some w => if suitable ∧ 0 ≤ w ∧ w ≤ U then point else none

/-- Truth is accurate at the declared limit exactly inside this closed band. -/
def accuracyBand (point : Option ℝ) (R : ℝ) : Option Band :=
  point.map (fun z => (z-R,z+R))

def accurate (point : Option ℝ) (truth R : ℝ) : Prop :=
  ∃ z, point = some z ∧ |z-truth| ≤ R

theorem coversAccuracy (point : Option ℝ) (truth R : ℝ) :
    covers (accuracyBand point R) truth ↔ accurate point truth R := by
  cases point with
  | none => simp [covers, accuracyBand, accurate]
  | some z =>
    simp only [covers, accuracyBand, Option.map_some, accurate, Option.some.injEq, exists_eq_left',
      abs_le]
    constructor <;> rintro ⟨hl,hu⟩ <;> constructor <;> linarith

/-- For a qualified point and an ordered reference the existing coverage
classifier is the upper and lower absolute error test. Equality at R is a hit. -/
theorem knownReference (z a b R : ℝ) (ordered : a ≤ b) (nonneg : 0 ≤ R) :
    assess (accuracyBand (some z) R) (some (a,b)) =
      if max |z-a| |z-b| ≤ R then some true
      else if R < max 0 (max (a-z) (z-b)) then some false else none := by
  have inside : (z-R ≤ a ∧ b ≤ z+R) ↔ max |z-a| |z-b| ≤ R := by
    rw [max_le_iff, abs_le, abs_le]
    constructor
    · rintro ⟨hl,hu⟩; exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩
    · rintro ⟨⟨_,ha⟩,⟨hb,_⟩⟩; exact ⟨by linarith,by linarith⟩
  have apart : (b < z-R ∨ z+R < a) ↔ R < max 0 (max (a-z) (z-b)) := by
    simp only [lt_max_iff, not_lt_of_ge nonneg, false_or]
    constructor <;> rintro (h|h)
    · right; linarith
    · left; linarith
    · right; linarith
    · left; linarith
  simp only [accuracyBand, Option.map_some, assess, inside, apart]

private theorem referenceOfPass {estimate ref : Option Band} (pass : assess estimate ref = some true) :
    ∃ b, ref = some b := by
  cases ref with
  | some b => exact ⟨b,rfl⟩
  | none => cases estimate <;> simp [assess] at pass

/-- Worst- and best-case absolute errors on a valid reference interval. -/
theorem errorBounds (z a b x : ℝ) (valid : x ∈ Icc a b) :
    max 0 (max (a-z) (z-b)) ≤ |z-x| ∧ |z-x| ≤ max |z-a| |z-b| := by
  obtain ⟨ha, hb⟩ := valid
  constructor
  · exact max_le (abs_nonneg _) (max_le
      (by linarith [neg_le_abs (z-x)]) (by linarith [le_abs_self (z-x)]))
  · apply abs_le.mpr
    constructor
    · linarith [neg_le_abs (z-b), le_max_right |z-a| |z-b|]
    · linarith [le_abs_self (z-a), le_max_left |z-a| |z-b|]

/-- Both reported discrepancy extrema occur on the supplied reference interval. -/
theorem attainedErrors (z a b : ℝ) (ordered : a ≤ b) :
    (∃ x ∈ Icc a b, |z-x| = max 0 (max (a-z) (z-b))) ∧
    (∃ x ∈ Icc a b, |z-x| = max |z-a| |z-b|) := by
  have ha : a ∈ Icc a b := ⟨le_rfl, ordered⟩
  have hb : b ∈ Icc a b := ⟨ordered, le_rfl⟩
  constructor
  · rcases le_total z a with h|h
    · exact ⟨a, ha, by rw [abs_of_nonpos (sub_nonpos.mpr h), max_eq_left (by linarith : z-b ≤ a-z),
        max_eq_right (sub_nonneg.mpr h)]; ring⟩
    · rcases le_total b z with h'|h'
      · exact ⟨b, hb, by rw [abs_of_nonneg (sub_nonneg.mpr h'),
          max_eq_right (by linarith : a-z ≤ z-b), max_eq_right (sub_nonneg.mpr h')]⟩
      · exact ⟨z, ⟨h,h'⟩, by rw [sub_self, abs_zero, max_eq_left
          (max_le (sub_nonpos.mpr h) (sub_nonpos.mpr h'))]⟩
  · rcases le_total |z-a| |z-b| with h|h
    · exact ⟨b, hb, (max_eq_right h).symm⟩
    · exact ⟨a, ha, (max_eq_left h).symm⟩

/-- This is the exact integer rank for a required fraction of a nonempty
planned family. It accepts equality and uses the original planned count n. -/
theorem fractionRank (f : ℝ) (n hits : ℕ) (nonempty : 0 < n) :
    ⌈f*n⌉₊ ≤ hits ↔ f ≤ (hits:ℝ)/n := by
  rw [Nat.ceil_le, le_div_iff₀ (Nat.cast_pos.mpr nonempty)]

open scoped Classical in
/-- Fixed rank over all planned rows for one predeclared temperature band and
one estimator. The reference builder certifies temperature support with each
available reference. Its absence leaves a qualified row possible. -/
theorem plannedRank {ι : Type*} (rows : Finset ι) (suitable : ι → Bool)
    (point halfWidth : ι → Option ℝ) (reference : ι → Option Band) (truth : ι → ℝ)
    (inSupport : ι → Prop) (U R : ℝ) (k : ℕ) (valid : ∀ i ∈ rows, ∀ b,
      reference i = some b → inSupport i ∧ b.1 ≤ truth i ∧ truth i ≤ b.2) :
    let q := fun i => eligible (suitable i) (point i) (halfWidth i) U
    let obs := fun i => assess (accuracyBand (q i) R) (reference i)
    let actual := (rows.filter fun i => inSupport i ∧ accurate (q i) (truth i) R).card
    (k ≤ (rows.filter fun i => obs i = some true).card → k ≤ actual) ∧
    ((rows.filter fun i => obs i ≠ some false).card < k → actual < k) := by
  classical
  intro q obs actual
  have sound (i) (hi : i ∈ rows) := rowSound (accuracyBand (q i) R) (reference i) (truth i)
    (fun b hb => (valid i hi b hb).2)
  have lower : (rows.filter fun i => obs i = some true).card ≤ actual := by
    apply Finset.card_le_card (Finset.monotone_filter_right rows ?_)
    intro i hi pass
    obtain ⟨b,hb⟩ := referenceOfPass pass
    exact ⟨(valid i hi b hb).1, (coversAccuracy ..).mp ((sound i hi).1 pass)⟩
  have upper : actual ≤ (rows.filter fun i => obs i ≠ some false).card := by
    apply Finset.card_le_card (Finset.monotone_filter_right rows ?_)
    exact fun i hi hit => (sound i hi).2 ((coversAccuracy ..).mpr hit.2)
  exact ⟨fun h => h.trans lower, fun h => upper.trans_lt h⟩

end CVTL.Holdout.PlannedAccuracy
