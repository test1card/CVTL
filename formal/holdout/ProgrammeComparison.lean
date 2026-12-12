import TemperatureUnion
import Mathlib.Tactic.Linarith

namespace CVTL.Holdout.ProgrammeComparison
open Set MeasureTheory TemperatureUnion

/-- Validated sets for each programme must bracket that programme's actual
qualified temperatures on the same coordinate, target, regime and band. -/
theorem commonSupport {α : Type*} {cL c cU bL b bU : Set α}
    (candidate : cL ⊆ c ∧ c ⊆ cU) (comparator : bL ⊆ b ∧ b ⊆ bU) :
    cL ∩ bL ⊆ c ∩ b ∧ c ∩ b ⊆ cU ∩ bU :=
  ⟨inter_subset_inter candidate.1 comparator.1, inter_subset_inter candidate.2 comparator.2⟩

/-- The window families can have different sizes and time axes. Intersect
their clipped temperature unions before measuring common support. -/
theorem commonShare {ι κ : Type*} (C : Finset ι) (D : Finset κ)
    (cL c cU : ι → Set ℝ) (bL b bU : κ → Set ℝ) {a z : ℝ} (band : a < z)
    (candidate : ∀ i ∈ C, cL i ⊆ c i ∧ c i ⊆ cU i)
    (comparator : ∀ j ∈ D, bL j ⊆ b j ∧ b j ⊆ bU j) :
    let common := fun x y => clipped C x a z ∩ clipped D y a z
    volume.real (common c b)/(z-a) ∈
      Icc (volume.real (common cL bL)/(z-a)) (volume.real (common cU bU)/(z-a)) := by
  intro common
  have limits := commonSupport
    ⟨clippedMono C (fun i hi => (candidate i hi).1) a z, clippedMono C (fun i hi => (candidate i hi).2) a z⟩
    ⟨clippedMono D (fun j hj => (comparator j hj).1) a z, clippedMono D (fun j hj => (comparator j hj).2) a z⟩
  have finite (x y) : volume (common x y) ≠ ⊤ :=
    measure_ne_top_of_subset (inter_subset_left.trans (inter_subset_left (s := Icc a z)))
      (by simp [Real.volume_Icc])
  exact ⟨div_le_div_of_nonneg_right (measureReal_mono limits.1 (finite c b)) (sub_nonneg.mpr band.le),
    div_le_div_of_nonneg_right (measureReal_mono limits.2 (finite cU bU)) (sub_nonneg.mpr band.le)⟩

abbrev Band := ℝ × ℝ

def overlap (x y : Band) : Band := (max x.1 y.1, min x.2 y.2)

/-- Keep nonempty pairwise overlaps and order them by lower endpoint for the
existing union sweep. A shared endpoint contributes zero length. -/
noncomputable def sortedOverlaps (xs ys : List Band) : List Band :=
  ((xs.flatMap fun x => ys.map (overlap x)).filter (fun p => decide (p.1 ≤ p.2))).mergeSort
    (fun p q => decide (p.1 ≤ q.1))

private theorem memSorted {p : Band} (xs ys : List Band) :
    p ∈ sortedOverlaps xs ys ↔
      (∃ x ∈ xs, ∃ y ∈ ys, overlap x y = p) ∧ p.1 ≤ p.2 := by
  simp only [sortedOverlaps, List.mem_mergeSort, List.mem_filter, List.mem_flatMap,
    List.mem_map, decide_eq_true_eq]

private theorem memBands (v : ℝ) (xs : List Band) :
    v ∈ listUnion xs ↔ ∃ p ∈ xs, v ∈ Icc p.1 p.2 := by
  induction xs with
  | nil => simp [listUnion]
  | cons p xs ih => simp [listUnion, ih]

/-- Pairwise closed-interval overlaps have exactly the common support as union. -/
theorem overlapsUnion (xs ys : List Band) :
    listUnion (sortedOverlaps xs ys) = listUnion xs ∩ listUnion ys := by
  ext v
  simp only [mem_inter_iff, memBands]
  constructor
  · rintro ⟨p,hp,hv⟩
    obtain ⟨⟨x,hx,y,hy,rfl⟩,_⟩ := (memSorted xs ys).mp hp
    have common : v ∈ Icc x.1 x.2 ∩ Icc y.1 y.2 := by rwa [Icc_inter_Icc]
    exact ⟨⟨x,hx,common.1⟩,⟨y,hy,common.2⟩⟩
  · rintro ⟨⟨x,hx,hvx⟩,⟨y,hy,hvy⟩⟩
    have common : v ∈ Icc (overlap x y).1 (overlap x y).2 :=
      ⟨max_le hvx.1 hvy.1, le_min hvx.2 hvy.2⟩
    exact ⟨_,(memSorted xs ys).mpr ⟨⟨x,hx,y,hy,rfl⟩,common.1.trans common.2⟩,common⟩

/-- Exact length of the common support, including empty inputs and duplicate
or overlapping intervals in either programme. -/
theorem intersectionLength (xs ys : List Band) :
    volume.real (listUnion xs ∩ listUnion ys) =
      match sortedOverlaps xs ys with
      | [] => 0
      | p::rest => let merged := sweep p rest
                   ∑ i : Fin merged.length, ((merged.get i).2 - (merged.get i).1) := by
  rw [← overlapsUnion]
  have sorted : (sortedOverlaps xs ys).Pairwise (fun p q => p.1 ≤ q.1) := by
    simpa [sortedOverlaps] using
      List.pairwise_mergeSort (le := fun (p q : Band) => decide (p.1 ≤ q.1))
        (fun x y z => by simpa using (fun h h' => le_trans h h' : x.1 ≤ y.1 → y.1 ≤ z.1 → x.1 ≤ z.1))
        (fun x y => by simpa using le_total x.1 y.1)
        ((xs.flatMap fun x => ys.map (overlap x)).filter (fun p => decide (p.1 ≤ p.2)))
  cases h : sortedOverlaps xs ys with
  | nil => simp [listUnion]
  | cons p rest =>
    exact sweepLength p rest (fun q hq => ((memSorted xs ys).mp (h ▸ hq)).2) (h ▸ sorted)

/-- Readings are on one common clock within each campaign. Its unknown additive
offset cancels in elapsed time. The end cannot precede the start. -/
theorem campaignElapsed {start stop offset sL sU eL eU : ℝ} (chronology : start ≤ stop)
    (startBand : start+offset ∈ Icc sL sU) (stopBand : stop+offset ∈ Icc eL eU) :
    stop-start ∈ Icc (max 0 (eL-sU)) (eU-sL) := by
  have cancel : (stop+offset)-(start+offset) = stop-start := by ring
  exact ⟨max_le (sub_nonneg.mpr chronology) ((sub_le_sub stopBand.1 startBand.2).trans_eq cancel),
    cancel.symm.trans_le (sub_le_sub stopBand.2 startBand.1)⟩

/-- For separately bounded event readings with only their chronological order
constrained, every elapsed time in the interval is attainable. -/
theorem attainableElapsed {sL sU eL eU d : ℝ} (startOrder : sL ≤ sU) (stopOrder : eL ≤ eU) :
    (∃ x ∈ Icc sL sU, ∃ y ∈ Icc eL eU, x ≤ y ∧ y-x=d) ↔
      d ∈ Icc (max 0 (eL-sU)) (eU-sL) := by
  constructor
  · rintro ⟨x,hx,y,hy,xy,rfl⟩
    exact campaignElapsed (offset := 0) xy (by simpa using hx) (by simpa using hy)
  · rintro ⟨low,high⟩
    obtain ⟨nonneg,early⟩ := max_le_iff.mp low
    let x := max sL (eL-d)
    have xs : x ∈ Icc sL sU := ⟨le_max_left .., max_le startOrder (by linarith)⟩
    have xe : x+d ∈ Icc eL eU := by
      change eL ≤ max sL (eL-d)+d ∧ max sL (eL-d)+d ≤ eU
      rw [← max_add_add_right, sub_add_cancel]
      exact ⟨le_max_right .., max_le (by linarith) stopOrder⟩
    exact ⟨x,xs,x+d,xe,by linarith, by ring⟩

/-- Positive gain denotes elapsed seconds saved by the candidate. -/
theorem elapsedGain {c cL cU b bL bU : ℝ} (candidate : c ∈ Icc cL cU)
    (comparator : b ∈ Icc bL bU) : b-c ∈ Icc (bL-cU) (bU-cL) :=
  ⟨sub_le_sub comparator.1 candidate.2, sub_le_sub comparator.2 candidate.1⟩

/-- Robust strict time gain under rectangular uncertainty of the two campaign
durations. Probabilistic independence is unnecessary. Joint feasibility of
the two extremal durations justifies the converse for a physical model. -/
theorem strictGain {cL cU bL bU : ℝ} (candidate : cL ≤ cU) (comparator : bL ≤ bU) :
    (∀ c ∈ Icc cL cU, ∀ b ∈ Icc bL bU, c < b) ↔ cU < bL := by
  constructor
  · exact fun h => h _ ⟨candidate,le_rfl⟩ _ ⟨le_rfl,comparator⟩
  · exact fun separation _ hc _ hb => hc.2.trans_lt (separation.trans_le hb.1)

end CVTL.Holdout.ProgrammeComparison
