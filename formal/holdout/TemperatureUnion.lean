import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.MeasureTheory.Measure.Real

namespace CVTL.Holdout.TemperatureUnion
open Set MeasureTheory

/-- Only temperatures in the declared band and at least one selected window
contribute to the path share; repeated visits contribute once. -/
def clipped {ι : Type*} (windows : Finset ι) (S : ι → Set ℝ) (a b : ℝ) : Set ℝ :=
  Icc a b ∩ (⋃ i ∈ windows, S i)

theorem clippedMono {ι : Type*} (windows : Finset ι) {S T : ι → Set ℝ}
    (h : ∀ i ∈ windows, S i ⊆ T i) (a b : ℝ) :
    clipped windows S a b ⊆ clipped windows T a b :=
  inter_subset_inter_right _ (iUnion₂_mono h)

/-- Clip each window before merging. Reversed clipped endpoints describe
the empty set; equal endpoints describe a singleton of length zero. -/
theorem clipIntervals {ι : Type*} (windows : Finset ι) (l u : ι → ℝ) (a b : ℝ) :
    clipped windows (fun i => Icc (l i) (u i)) a b =
      ⋃ i ∈ windows, Icc (max a (l i)) (min b (u i)) := by
  simp only [clipped, inter_iUnion, Icc_inter_Icc]

/-- The unknown true visited sets can have arbitrary dependence across windows. -/
theorem shareBounds {ι : Type*} (windows : Finset ι) (inner actual outer : ι → Set ℝ)
    {a b : ℝ} (positive : a < b)
    (bounds : ∀ i ∈ windows, inner i ⊆ actual i ∧ actual i ⊆ outer i) :
    volume.real (clipped windows actual a b)/(b-a) ∈
      Icc (volume.real (clipped windows inner a b)/(b-a))
          (volume.real (clipped windows outer a b)/(b-a)) := by
  have finite (S : ι → Set ℝ) : volume (clipped windows S a b) ≠ ⊤ :=
    measure_ne_top_of_subset inter_subset_left (by simp [Real.volume_Icc])
  have mono {S T : ι → Set ℝ} (h : ∀ i ∈ windows, S i ⊆ T i) :=
    div_le_div_of_nonneg_right (measureReal_mono (clippedMono windows h a b) (finite T))
      (sub_nonneg.mpr positive.le)
  exact ⟨mono fun i hi => (bounds i hi).1, mono fun i hi => (bounds i hi).2⟩

/-- The two directional certificates use an inclusive attainment threshold. -/
theorem shareDecision {l s u required : ℝ} (bounds : s ∈ Icc l u) :
    (required ≤ l → required ≤ s) ∧ (u < required → s < required) :=
  ⟨fun h => h.trans bounds.1, fun h => bounds.2.trans_lt h⟩

/-- A sorted list indexed by Fin m of separated, ordered closed intervals
has exactly the sum of the component lengths. Empty lists and point intervals
are allowed. A verified equality with the clipped union lets this sum replace
its Lebesgue length in shareBounds. -/
theorem mergedLength {m : ℕ} (l u : Fin m → ℝ)
    (ordered : ∀ i, l i ≤ u i) (separated : ∀ i j, i < j → u i < l j) :
    volume.real (⋃ i, Icc (l i) (u i)) = ∑ i, (u i-l i) := by
  have apart {i j : Fin m} (lt : i < j) : Disjoint (Icc (l i) (u i)) (Icc (l j) (u j)) := by
    exact disjoint_left.mpr fun x hx hy => (separated i j lt).not_ge (hy.1.trans hx.2)
  rw [measureReal_iUnion_fintype (fun i j ne => (lt_or_gt_of_ne ne).elim
    (fun h => apart h) (fun h => (apart h).symm)) (fun _ => measurableSet_Icc) (fun _ => by simp [Real.volume_Icc])]
  exact Finset.sum_congr rfl fun i _ => Real.volume_real_Icc_of_le (ordered i)

/-- Set-level interpretation of the interval sequence emitted by a sweep. -/
def listUnion : List (ℝ × ℝ) → Set ℝ
  | [] => ∅
  | (a,b)::rest => Icc a b ∪ listUnion rest

/-- Merge a touching or overlapping next interval into the current interval.
With sorted, ordered inputs the second overlap comparison follows automatically. -/
noncomputable def sweep (cur : ℝ × ℝ) : List (ℝ × ℝ) → List (ℝ × ℝ)
  | [] => [cur]
  | next::rest =>
    if next.1 ≤ cur.2 ∧ cur.1 ≤ next.2 then
      sweep (min cur.1 next.1, max cur.2 next.2) rest
    else cur::sweep next rest

/-- Each merge preserves the full union exactly, including touch points.
Separation of the emitted components is the independent length certificate. -/
theorem sweepUnion (cur : ℝ × ℝ) (rest : List (ℝ × ℝ)) :
    listUnion (sweep cur rest) = listUnion (cur::rest) := by
  induction rest generalizing cur with
  | nil => rfl
  | cons next rest ih =>
    rw [sweep]
    split_ifs with h
    · rw [ih]
      exact congrArg (· ∪ listUnion rest) (Icc_union_Icc' h.1 h.2).symm |>.trans
        (union_assoc _ _ _)
    · change Icc cur.1 cur.2 ∪ listUnion (sweep next rest) = _
      rw [ih]
      rfl

private theorem listUnion_mem {v : ℝ} (xs : List (ℝ × ℝ)) :
    v ∈ listUnion xs ↔ ∃ p ∈ xs, v ∈ Icc p.1 p.2 := by
  induction xs with
  | nil => simp [listUnion]
  | cons p xs ih => simp [listUnion, ih]

/-- Sorted, ordered input yields strictly separated output, even for nested
intervals, tied starting points, and intervals touching at one point. -/
private theorem sweepSeparated (cur : ℝ × ℝ) (rest : List (ℝ × ℝ))
    (ordered : ∀ p ∈ cur::rest, p.1 ≤ p.2)
    (sorted : (cur::rest).Pairwise (fun p q => p.1 ≤ q.1)) :
    (sweep cur rest).Pairwise (fun p q => p.2 < q.1) ∧
      ∀ p ∈ sweep cur rest, cur.1 ≤ p.1 ∧ p.1 ≤ p.2 := by
  induction rest generalizing cur with
  | nil => simpa [sweep] using ordered cur (by simp)
  | cons next rest ih =>
    obtain ⟨before, sortedNext⟩ := List.pairwise_cons.mp sorted
    have curValid := ordered cur (by simp)
    have nextValid := ordered next (by simp)
    have forward := before next (by simp)
    rw [sweep]
    split_ifs with h
    · rw [min_eq_left forward]
      apply ih
      · intro p hp
        rcases List.mem_cons.mp hp with rfl|inRest
        · exact curValid.trans (le_max_left ..)
        · exact ordered p (by simp [inRest])
      · exact List.pairwise_cons.mpr ⟨fun p hp => before p (by simp [hp]), sortedNext.tail⟩
    · have gap : cur.2 < next.1 := lt_of_not_ge (fun bad => h ⟨bad,forward.trans nextValid⟩)
      obtain ⟨separate, bounds⟩ := ih next (fun p hp => ordered p (List.mem_cons_of_mem _ hp)) sortedNext
      refine ⟨List.pairwise_cons.mpr ⟨fun p hp => gap.trans_le (bounds p hp).1, separate⟩, ?_⟩
      intro p hp
      rcases List.mem_cons.mp hp with rfl|hp
      · exact ⟨le_rfl,curValid⟩
      · exact ⟨forward.trans (bounds p hp).1, (bounds p hp).2⟩

/-- End-to-end for a nonempty sorted input: exact union length equals the
sum of the widths emitted by the sweep. The empty input has union length zero. -/
theorem sweepLength (cur : ℝ × ℝ) (rest : List (ℝ × ℝ))
    (ordered : ∀ p ∈ cur::rest, p.1 ≤ p.2)
    (sorted : (cur::rest).Pairwise (fun p q => p.1 ≤ q.1)) :
    let merged := sweep cur rest
    volume.real (listUnion (cur::rest)) =
      ∑ i : Fin merged.length, ((merged.get i).2 - (merged.get i).1) := by
  intro merged
  have asUnion : listUnion merged = ⋃ i : Fin merged.length, Icc (merged.get i).1 (merged.get i).2 := by
    ext v
    rw [listUnion_mem, mem_iUnion]
    exact ⟨fun ⟨p,hp,h⟩ => by
      obtain ⟨i,rfl⟩ := List.mem_iff_get.mp hp
      exact ⟨i,h⟩, fun ⟨i,h⟩ => ⟨_,List.get_mem _ i,h⟩⟩
  have ⟨separated, bounds⟩ := sweepSeparated cur rest ordered sorted
  rw [← sweepUnion cur rest]
  change volume.real (listUnion merged) = _
  rw [asUnion]
  exact mergedLength _ _ (fun i => (bounds _ (List.get_mem merged i)).2)
    (fun i j hij => List.pairwise_iff_get.mp separated i j hij)

end CVTL.Holdout.TemperatureUnion
