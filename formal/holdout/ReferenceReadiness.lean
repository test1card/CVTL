import TemperatureUnion

namespace CVTL.Holdout.ReferenceReadiness
open Set MeasureTheory TemperatureUnion
open scoped Classical
noncomputable section

/-- Gate the temperature set by a property of the reference on this window. -/
private def visits {ι : Type*} (q : ι → Prop) (s : ι → Set ℝ) (i : ι) : Set ℝ :=
  {v | q i ∧ v ∈ s i}

private theorem clippedVisits {ι : Type*} (rows : Finset ι) (q : ι → Prop) (s : ι → Set ℝ) (a b : ℝ) :
    clipped rows (visits q s) a b = clipped (rows.filter q) s a b := by
  ext v
  simp only [clipped, visits, Set.mem_inter_iff, Set.mem_iUnion, Set.mem_ofPred_eq,
    Finset.mem_filter, exists_prop, and_assoc]

/-- The denominator for the row fraction is the original nonempty planned
group. Presence of an independent reference is the counted property. -/
theorem countBounds {ι : Type*} (rows : Finset ι) (certain ready possible : ι → Prop)
    (qual : ∀ i ∈ rows, (certain i → ready i) ∧ (ready i → possible i)) :
    (rows.filter certain).card ≤ (rows.filter ready).card ∧
      (rows.filter ready).card ≤ (rows.filter possible).card :=
  ⟨Finset.card_le_card (Finset.monotone_filter_right rows (fun i hi => (qual i hi).1)),
   Finset.card_le_card (Finset.monotone_filter_right rows (fun i hi => (qual i hi).2))⟩

/-- Normalize by the same nonempty planned group, including unobserved rows. -/
theorem rowFractionBounds {ι : Type*} (rows : Finset ι) (nonempty : rows.Nonempty)
    (certain ready possible : ι → Prop)
    (qual : ∀ i ∈ rows, (certain i → ready i) ∧ (ready i → possible i)) :
    ((rows.filter ready).card : ℝ) / rows.card ∈
      Icc (((rows.filter certain).card : ℝ) / rows.card)
          (((rows.filter possible).card : ℝ) / rows.card) := by
  have counts := countBounds rows certain ready possible qual
  have positive : (0 : ℝ) < rows.card := by
    exact_mod_cast Finset.card_pos.mpr nonempty
  exact ⟨div_le_div_of_nonneg_right (by exact_mod_cast counts.1) positive.le,
    div_le_div_of_nonneg_right (by exact_mod_cast counts.2) positive.le⟩

/-- Bound the share of the band's temperature length visited by windows
with the specified reference property. The lower set only needs a certified
visitation on confirmed rows, the upper only on rows actually having the
property. For present, fully observed readiness, take certain=ready=possible. -/
theorem readyShare {ι : Type*} (rows : Finset ι) (certain ready possible : ι → Prop)
    (inner actual outer : ι → Set ℝ) {a b : ℝ} (band : a < b)
    (qual : ∀ i ∈ rows, (certain i → ready i) ∧ (ready i → possible i))
    (below : ∀ i ∈ rows, certain i → inner i ⊆ actual i)
    (above : ∀ i ∈ rows, ready i → actual i ⊆ outer i) :
    volume.real (clipped (rows.filter ready) actual a b)/(b-a) ∈
      Icc (volume.real (clipped (rows.filter certain) inner a b)/(b-a))
          (volume.real (clipped (rows.filter possible) outer a b)/(b-a)) := by
  simpa only [clippedVisits] using shareBounds rows (visits certain inner) (visits ready actual)
    (visits possible outer) band (fun i hi =>
      ⟨fun _ h => ⟨(qual i hi).1 h.1, below i hi h.1 h.2⟩,
       fun _ h => ⟨(qual i hi).2 h.1, above i hi h.1 h.2⟩⟩)

/-- Adding an exact duplicate and the shared endpoint of touching intervals
leaves two kelvins of confirmed temperature length. -/
example : volume.real (listUnion [(4,5),(4,5),(5,6),(6,6)]) = 2 := by
  have same : listUnion [(4,5),(4,5),(5,6),(6,6)] = Icc (4:ℝ) 6 := by
    ext x
    simp only [listUnion, Set.mem_union, mem_Icc, Set.mem_empty_iff_false, or_false]
    constructor
    · rintro (h|h|h|h) <;> constructor <;> linarith only [h.1,h.2]
    · rintro ⟨hl,hu⟩
      rcases le_total x 5 with h|h
      · exact Or.inl ⟨hl,h⟩
      · exact Or.inr (Or.inr (Or.inl ⟨h,hu⟩))
  rw [same, Real.volume_real_Icc_of_le (by norm_num)]
  norm_num

/-- An eligible plateau on a single known temperature has zero share of a
nonzero-width band regardless of replication. -/
example : volume.real (listUnion [(5,5),(5,5)]) = 0 := by
  simp [listUnion, MeasureTheory.measureReal_def]

end
end CVTL.Holdout.ReferenceReadiness
