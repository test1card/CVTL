import ThermometerSupport
import Mathlib.Topology.Order.IntermediateValue

namespace CVTL.Holdout.ThermometerSupport
open Set
open scoped NNReal

/-- Two witnesses in a single connected time window certify visits to every
temperature in the stated interval; their chronological order is arbitrary. -/
theorem visitedBetween {T : ℝ → ℝ} {a b cold hot lo hi : ℝ}
    (cont : ContinuousOn T (Icc a b)) (hc : cold ∈ Icc a b) (hh : hot ∈ Icc a b)
    (coldEnough : T cold ≤ lo) (hotEnough : hi ≤ T hot) :
    Icc lo hi ⊆ T '' Icc a b :=
  (Icc_subset_Icc coldEnough hotEnough).trans (isPreconnected_Icc.intermediate_value hc hh cont)

/-- The upper envelope at the cold witness and the lower envelope at the hot
witness bound temperatures every allowed path must traverse on this window. -/
theorem visitedFromBands {T lowerBound upperBound : ℝ → ℝ} {a b cold hot : ℝ}
    (cont : ContinuousOn T (Icc a b)) (hc : cold ∈ Icc a b) (hh : hot ∈ Icc a b)
    (band : ∀ t ∈ Icc a b, T t ∈ Icc (lowerBound t) (upperBound t)) :
    Icc (upperBound cold) (lowerBound hot) ⊆ T '' Icc a b :=
  visitedBetween cont hc hh (band cold hc).2 (band hot hh).1

/-- For compatible finite thermometer bands this interval is exact: it is
the set of temperatures visited by every fitting path. Certified minimizer
and maximizer times may coincide and can occur in either order. -/
theorem universallyVisited {ι : Type*} (rows : Finset ι) (present : rows.Nonempty)
    (s lo hi : ι → ℝ) (r : ℝ≥0) (pair : Compatible rows s lo hi r)
    {a b cold hot : ℝ} (hc : cold ∈ Icc a b) (hh : hot ∈ Icc a b)
    (coldMin : ∀ t ∈ Icc a b, upper rows present s hi r cold ≤ upper rows present s hi r t)
    (hotMax : ∀ t ∈ Icc a b, lower rows present s lo r t ≤ lower rows present s lo r hot) :
    {v | ∀ T, Fits rows s lo hi r T → v ∈ T '' Icc a b} =
      Icc (upper rows present s hi r cold) (lower rows present s lo r hot) := by
  ext v
  constructor
  · intro always
    obtain ⟨fitsLo,fitsHi⟩ := envelopesFit rows present s lo hi r pair
    obtain ⟨t, ht, he⟩ := always _ fitsHi
    obtain ⟨u, hu, ue⟩ := always _ fitsLo
    exact ⟨(coldMin t ht).trans_eq he, ue.symm.trans_le (hotMax u hu)⟩
  · intro inside T fit
    exact visitedFromBands fit.1.continuous.continuousOn hc hh
      (fun t _ => bounds rows present s lo hi r fit t) inside

/-- On a knot-free cell the upper envelope reaches its minimum and the lower
envelope its maximum at endpoints. The two endpoints may differ. -/
theorem inwardCellEndpoints {a b t r : ℝ} (ht : t ∈ Icc a b) (nonneg : 0 ≤ r)
    (A B C D : ℝ) :
    let l := fun x => max (A-r*x) (B+r*x)
    let u := fun x => min (C+r*x) (D-r*x)
    l t ≤ max (l a) (l b) ∧ min (u a) (u b) ≤ u t := by
  intro l u
  have before := mul_le_mul_of_nonneg_left ht.1 nonneg
  have after := mul_le_mul_of_nonneg_left ht.2 nonneg
  exact ⟨max_le ((sub_le_sub_left before A).trans ((le_max_left ..).trans (le_max_left ..)))
    ((add_le_add_right after B).trans ((le_max_right ..).trans (le_max_right ..))),
    le_min (((min_le_left ..).trans (min_le_left ..)).trans (add_le_add_right before C))
      (((min_le_right ..).trans (min_le_right ..)).trans (sub_le_sub_left after D))⟩

/-- Each anchor cone's extremum on a window occurs at the clamped anchor time. -/
private theorem clampDistance {a b t : ℝ} (ab : a ≤ b) (s : ℝ) (ht : t ∈ Icc a b) :
    dist (projIcc a b ab s : ℝ) s ≤ dist t s := by
  rcases le_total s a with sa|sa
  · rw [projIcc_of_le_left ab sa, Real.dist_eq, Real.dist_eq,
      abs_of_nonneg (sub_nonneg.mpr sa), abs_of_nonneg (sub_nonneg.mpr (sa.trans ht.1))]
    linarith only [ht.1]
  rcases le_total b s with bs|bs
  · rw [projIcc_of_right_le ab bs, Real.dist_eq, Real.dist_eq,
      abs_of_nonpos (sub_nonpos.mpr bs), abs_of_nonpos (sub_nonpos.mpr (ht.2.trans bs))]
    linarith only [ht.2]
  · rw [projIcc_of_mem ab ⟨sa,bs⟩]
    exact (dist_self _).le.trans (dist_nonneg)

/-- The clamped-anchor computations give the attained minimum of the upper
envelope and maximum of the lower one on the window. Their order is unrestricted. -/
theorem clampedExtrema {ι : Type*} (rows : Finset ι) (present : rows.Nonempty)
    (s lo hi : ι → ℝ) (r : ℝ≥0) {a b : ℝ} (ab : a ≤ b) :
    let d := fun i => dist (projIcc a b ab (s i) : ℝ) (s i)
    let upperMin := rows.inf' present (fun i => hi i+r*d i)
    let lowerMax := rows.sup' present (fun i => lo i-r*d i)
    (∀ t ∈ Icc a b, upperMin ≤ upper rows present s hi r t) ∧
    (∀ t ∈ Icc a b, lower rows present s lo r t ≤ lowerMax) ∧
    (∃ t ∈ Icc a b, upper rows present s hi r t = upperMin) ∧
    (∃ t ∈ Icc a b, lower rows present s lo r t = lowerMax) := by
  intro d upperMin lowerMax
  let c := fun i => projIcc a b ab (s i)
  have nearest (i) (t) (ht : t ∈ Icc a b) : r*d i ≤ r*dist t (s i) :=
    mul_le_mul_of_nonneg_left (clampDistance ab (s i) ht) r.coe_nonneg
  obtain ⟨i,hi',smallest⟩ := rows.exists_mem_eq_inf' present (fun j => hi j+r*d j)
  obtain ⟨j,hj,largest⟩ := rows.exists_mem_eq_sup' present (fun j => lo j-r*d j)
  have low (t) (ht : t ∈ Icc a b) :
      upperMin ≤ upper rows present s hi r t := by
    exact Finset.le_inf' _ _ (fun z hz => (Finset.inf'_le _ hz).trans (add_le_add_right (nearest z t ht) _))
  have high (t) (ht : t ∈ Icc a b) :
      lower rows present s lo r t ≤ lowerMax := by
    exact Finset.sup'_le _ _ (fun z hz => (sub_le_sub_left (nearest z t ht) _).trans (Finset.le_sup' (fun z => lo z-r*d z) hz))
  have lowAt : upper rows present s hi r (c i) = rows.inf' present (fun j => hi j+r*d j) := by
    apply le_antisymm _ (low _ (c i).property)
    rw [show upperMin = _ from smallest]
    exact Finset.inf'_le _ hi'
  have highAt : lower rows present s lo r (c j) = rows.sup' present (fun j => lo j-r*d j) := by
    apply le_antisymm (high _ (c j).property)
    rw [show lowerMax = _ from largest]
    exact Finset.le_sup' (fun z => lo z-r*dist (c j : ℝ) (s z)) hj
  exact ⟨low, high, ⟨_,(c i).property,lowAt⟩, ⟨_,(c j).property,highAt⟩⟩

/-- The exact universally traversed interval can be computed in one pass over
the anchors using their distances to the time window. -/
theorem visitedFromAnchorDistances {ι : Type*} (rows : Finset ι) (present : rows.Nonempty)
    (s lo hi : ι → ℝ) (r : ℝ≥0) (pair : Compatible rows s lo hi r) {a b : ℝ} (ab : a ≤ b) :
    let d := fun i => dist (projIcc a b ab (s i) : ℝ) (s i)
    {v | ∀ T, Fits rows s lo hi r T → v ∈ T '' Icc a b} =
      Icc (rows.inf' present (fun i => hi i+r*d i)) (rows.sup' present (fun i => lo i-r*d i)) := by
  intro d
  obtain ⟨low,high,⟨x,hx,ex⟩,⟨y,hy,ey⟩⟩ := clampedExtrema rows present s lo hi r ab
  rw [← ex, ← ey]
  exact universallyVisited rows present s lo hi r pair hx hy (fun t ht => ex.trans_le (low t ht))
    (fun t ht => (high t ht).trans_eq ey.symm)

end CVTL.Holdout.ThermometerSupport
