import ThermometerSupport

namespace CVTL.Holdout.PathFeasible
open Set CVTL.Holdout.ThermometerSupport
open scoped NNReal
noncomputable section

/-- A nonempty compact time window supplies a point attaining the minimum.
The comparator uses the capped width even when the allowed span exceeds
the entire declared temperature band. -/
theorem bandSpanCorridor {W : Set ℝ} {T : ℝ → ℝ} {A B S : ℝ}
    (attained : ∃ t ∈ W, ∀ v ∈ W, T t ≤ T v) :
    ( (∀ t ∈ W, T t ∈ Icc A B) ∧ (∀ t ∈ W, ∀ v ∈ W, T t-T v ≤ S)) ↔
      ∃ c : ℝ, A ≤ c ∧ c+min S (B-A) ≤ B ∧
        ∀ t ∈ W, T t ∈ Icc c (c+min S (B-A)) := by
  obtain ⟨m, hm, least⟩ := attained
  constructor
  · rintro ⟨band,span⟩
    let s := min S (B-A)
    let c := min (T m) (B-s)
    have small : s ≤ B-A := min_le_right _ _
    have cover (t) (ht : t ∈ W) : T t-T m ≤ s :=
      le_min (span t ht m hm) (by linarith only [(band t ht).2, (band m hm).1])
    refine ⟨c,le_min (band m hm).1 (by linarith),?_,?_⟩
    · change c+s ≤ B
      linarith only [min_le_right (T m) (B-s)]
    · intro t ht
      refine ⟨(min_le_left _ _).trans (least t ht),?_⟩
      change T t ≤ min (T m) (B-s) + s
      rw [← min_add_add_right]
      exact le_min (by linarith only [cover t ht]) (by linarith only [(band t ht).2])
  · rintro ⟨c, ac, cb, within⟩
    exact ⟨fun t ht => ⟨ac.trans (within t ht).1, (within t ht).2.trans cb⟩,
      fun t ht v hv => by linarith only [(within t ht).2, (within v hv).1, min_le_left S (B-A)]⟩

/-- A band and span pass is equivalent to fitting inside one allowed corridor
of fixed width s = min(span limit, width of band). Here B-A ≥ s. -/
theorem corridor {ι : Type*} (rows : Finset ι) (hne : rows.Nonempty)
    (time lo hi : ι → ℝ) (r : ℝ≥0) (consistent : Compatible rows time lo hi r)
    (W : Set ℝ) (A B s a b : ℝ) (hs : 0 ≤ s)
    (hu : ∀ t ∈ W, a ≤ upper rows hne time hi r t)
    (hl : ∀ t ∈ W, lower rows hne time lo r t ≤ b)
    (ua : ∃ t ∈ W, upper rows hne time hi r t = a)
    (lb : ∃ t ∈ W, lower rows hne time lo r t = b) :
    (∃ (T : ℝ → ℝ) (c : ℝ), Fits rows time lo hi r T ∧ A ≤ c ∧ c+s ≤ B ∧
       ∀ t ∈ W, T t ∈ Icc c (c+s)) ↔ max A (b-s) ≤ min (B-s) a := by
  constructor
  · rintro ⟨T, c, fit, ac, cb, corridor⟩
    obtain ⟨x, hx, ex⟩ := ua
    obtain ⟨y, hy, ey⟩ := lb
    have up := (bounds rows hne time lo hi r fit x).2
    have low := (bounds rows hne time lo hi r fit y).1
    rw [ex] at up
    rw [ey] at low
    have c_le_a := (corridor x hx).1.trans up
    have b_le := low.trans (corridor y hy).2
    exact (max_le ac (by linarith)).trans (le_min (by linarith) c_le_a)
  · intro test
    let c := max A (b-s)
    have ca : c ≤ a := test.trans (min_le_right _ _)
    have cb : c ≤ B-s := test.trans (min_le_left _ _)
    have bc : b ≤ c+s := by dsimp [c]; linarith only [le_max_right A (b-s)]
    obtain ⟨low,up⟩ := envelopesFit rows hne time lo hi r consistent
    let T := fun t => min (upper rows hne time hi r t) (max (lower rows hne time lo r t) c)
    refine ⟨T,c,⟨?_,?_⟩,le_max_left _ _,by linarith,?_⟩
    · simpa [T] using up.1.min (low.1.max_const c)
    · intro i h
      exact ⟨le_min (up.2 i h).1 ((low.2 i h).1.trans (le_max_left _ _)),
        (min_le_left _ _).trans (up.2 i h).2⟩
    · intro t ht
      exact ⟨le_min (ca.trans (hu t ht)) (le_max_right _ _),
        (min_le_right _ _).trans (max_le ((hl t ht).trans bc) (by linarith))⟩

/-- Every temperature attained by a qualifying path also lies in the union
of the feasible width-s corridors; intersect with its ordinary outer range. -/
theorem qualifiedVisit {ι : Type*} (rows : Finset ι) (hne : rows.Nonempty)
    (time lo hi : ι → ℝ) (r : ℝ≥0) {W : Set ℝ} {T : ℝ → ℝ}
    {A B s a b c outerLo outerHi : ℝ} (fit : Fits rows time lo hi r T)
    (ua : ∃ t ∈ W, upper rows hne time hi r t = a)
    (lb : ∃ t ∈ W, lower rows hne time lo r t = b)
    (ac : A ≤ c) (cb : c+s ≤ B) (inCorridor : ∀ t ∈ W, T t ∈ Icc c (c+s))
    {t : ℝ} (ht : t ∈ W) (outer : T t ∈ Icc outerLo outerHi) :
    T t ∈ Icc (max (max A (b-s)) outerLo) (min (min (B-s) a + s) outerHi) := by
  obtain ⟨x,hx,ex⟩ := ua
  obtain ⟨y,hy,ey⟩ := lb
  have ha := ((inCorridor x hx).1.trans (bounds rows hne time lo hi r fit x).2)
  have hb := ((bounds rows hne time lo hi r fit y).1.trans (inCorridor y hy).2)
  rw [ex] at ha
  rw [ey] at hb
  have left : max A (b-s) ≤ c := max_le ac (by linarith)
  have right : c ≤ min (B-s) a := le_min (by linarith) ha
  exact ⟨max_le (left.trans (inCorridor t ht).1) outer.1,
    le_min ((inCorridor t ht).2.trans (add_le_add_left right s)) outer.2⟩

end
end CVTL.Holdout.PathFeasible
