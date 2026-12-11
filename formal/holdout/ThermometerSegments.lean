import ThermometerSupport
import Mathlib.Algebra.Order.Group.Finset
import Mathlib.Tactic.NormNum

namespace CVTL.Holdout.ThermometerSupport

open Set
open scoped NNReal
noncomputable section

/-- On either side of the crossing the lower envelope is just one affine
    function. Clamping to the cell selects the correct endpoint when the
    crossing lies outside it. -/
theorem lowerCrossing {a b r : ℝ} (ab : a ≤ b) (positive : 0 < r) (A B : ℝ) :
    let z := (A-B)/(2*r)
    let f := fun t => max (A-r*t) (B+r*t)
    ∀ t ∈ Icc a b, f (projIcc a b ab z) ≤ f t := by
  intro z f
  have equation : z*(2*r) = A-B := div_mul_cancel₀ _ (by positivity)
  have left {t} (ht : t ≤ z) : f t = A-r*t := max_eq_left (by
    linarith only [equation, mul_le_mul_of_nonneg_left ht positive.le])
  have right {t} (ht : z ≤ t) : f t = B+r*t := max_eq_right (by
    linarith only [equation, mul_le_mul_of_nonneg_left ht positive.le])
  intro t ht
  by_cases before : z ≤ a
  · rw [projIcc_of_le_left ab before]
    exact (right before).le.trans ((add_le_add le_rfl (mul_le_mul_of_nonneg_left ht.1 positive.le)).trans
      (le_max_right ..))
  by_cases after : b ≤ z
  · rw [projIcc_of_right_le ab after]
    exact (left after).le.trans ((sub_le_sub_left (mul_le_mul_of_nonneg_left ht.2 positive.le) A).trans
      (le_max_left ..))
  rw [projIcc_of_mem ab ⟨le_of_not_ge before, le_of_not_ge after⟩]
  rcases le_total t z with h | h
  · exact (left le_rfl).le.trans ((sub_le_sub_left (mul_le_mul_of_nonneg_left h positive.le) A).trans
      (le_max_left ..))
  · exact (right le_rfl).le.trans ((add_le_add le_rfl (mul_le_mul_of_nonneg_left h positive.le)).trans
      (le_max_right ..))

/-- The upper envelope is the negative of a lower envelope. -/
theorem upperCrossing {a b r : ℝ} (ab : a ≤ b) (positive : 0 < r) (C D : ℝ) :
    let z := (D-C)/(2*r)
    let f := fun t => min (C+r*t) (D-r*t)
    ∀ t ∈ Icc a b, f t ≤ f (projIcc a b ab z) := by
  intro z f t ht
  have dual (x : ℝ) : max (-C-r*x) (-D+r*x) = -(f x) := by
    rw [show -C-r*x = -(C+r*x) by ring, show -D+r*x = -(D-r*x) by ring]
    exact (neg_inf ..).symm
  have bound := lowerCrossing ab positive (-C) (-D) t ht
  dsimp only at bound
  rw [show -C-(-D) = D-C by ring, dual, dual] at bound
  exact neg_le_neg_iff.mp bound

/-- With zero slope every point of the cell attains both relevant extrema. -/
theorem zeroRateBranches (A B C D t : ℝ) :
    max (A-0*t) (B+0*t) = max A B ∧ min (C+0*t) (D-0*t) = min C D := by simp

private theorem infAdd {ι : Type*} (rows : Finset ι) (h : rows.Nonempty) (f : ι → ℝ) (c : ℝ) :
    rows.inf' h f + c = rows.inf' h (fun i => f i + c) :=
  map_finset_inf' (OrderIso.addRight c) h f

/-- Past samples on a knot-free segment contribute a single line to each
    envelope, with intercepts computed by the running maximum and minimum. -/
theorem pastBranches {ι : Type*} (rows : Finset ι) (h : rows.Nonempty) (s lo hi : ι → ℝ)
    (r : ℝ≥0) (t : ℝ) (past : ∀ i ∈ rows, s i ≤ t) :
    lower rows h s lo r t = rows.sup' h (fun i => lo i + r*s i) - r*t ∧
    upper rows h s hi r t = rows.inf' h (fun i => hi i - r*s i) + r*t := by
  constructor
  · rw [lower, sub_eq_add_neg, Finset.sup'_add]
    apply Finset.sup'_congr _ rfl
    intro i hi'
    rw [Real.dist_eq, abs_of_nonneg (sub_nonneg.mpr (past i hi'))]
    ring
  · rw [upper, infAdd]
    apply Finset.inf'_congr _ rfl
    intro i hi'
    rw [Real.dist_eq, abs_of_nonneg (sub_nonneg.mpr (past i hi'))]
    ring

/-- Future samples contribute the opposite pair of slopes. -/
theorem futureBranches {ι : Type*} (rows : Finset ι) (h : rows.Nonempty) (s lo hi : ι → ℝ)
    (r : ℝ≥0) (t : ℝ) (future : ∀ i ∈ rows, t ≤ s i) :
    lower rows h s lo r t = rows.sup' h (fun i => lo i - r*s i) + r*t ∧
    upper rows h s hi r t = rows.inf' h (fun i => hi i + r*s i) - r*t := by
  constructor
  · rw [lower, Finset.sup'_add]
    apply Finset.sup'_congr _ rfl
    intro i hi'
    rw [Real.dist_eq, abs_of_nonpos (sub_nonpos.mpr (future i hi'))]
    ring
  · rw [upper, sub_eq_add_neg, infAdd]
    apply Finset.inf'_congr _ rfl
    intro i hi'
    rw [Real.dist_eq, abs_of_nonpos (sub_nonpos.mpr (future i hi'))]
    ring

/-- When both sets of anchors are present the full envelope takes their
    maximum or minimum. One-sided cells use their single branch directly. -/
theorem splitEnvelopes {ι : Type*} [DecidableEq ι] (past future : Finset ι)
    (hp : past.Nonempty) (hf : future.Nonempty) (s lo hi : ι → ℝ) (r : ℝ≥0) (t : ℝ) :
    let h := hp.mono (Finset.subset_union_left (s₂ := future))
    lower (past ∪ future) h s lo r t =
        max (lower past hp s lo r t) (lower future hf s lo r t) ∧
    upper (past ∪ future) h s hi r t =
        min (upper past hp s hi r t) (upper future hf s hi r t) :=
  ⟨Finset.sup'_union hp hf _, Finset.inf'_union hp hf _⟩

/-- A small endpoint difference limits the possible full-window excursion.
    Adding the direct bound to the bound along the two complementary pieces
    charges exactly one complete window. -/
theorem endpointSpan {T : ℝ → ℝ} {a b d x y : ℝ} {r : ℝ≥0}
    (rate : LipschitzOnWith r T (Icc a b)) (endpoints : |T a-T b| ≤ d)
    (hx : x ∈ Icc a b) (hy : y ∈ Icc a b) : |T x-T y| ≤ (r*(b-a)+d)/2 := by
  have ab := hx.1.trans hx.2
  have step {u v} (hu : u ∈ Icc a b) (hv : v ∈ Icc a b) :
      |T u-T v| ≤ r*|u-v| := by simpa only [Real.dist_eq] using rate.dist_le_mul u hu v hv
  have ordered {u v} (hu : u ∈ Icc a b) (hv : v ∈ Icc a b) (h : u ≤ v) :
      |T u-T v| ≤ (r*(b-a)+d)/2 := by
    have direct := step hu hv
    have start := step hu (left_mem_Icc.mpr ab)
    have stop := step (right_mem_Icc.mpr ab) hv
    rw [abs_of_nonpos (sub_nonpos.mpr h)] at direct
    rw [abs_of_nonneg (sub_nonneg.mpr hu.1)] at start
    rw [abs_of_nonneg (sub_nonneg.mpr hv.2)] at stop
    linarith only [direct, start, stop, endpoints, abs_sub_le (T u) (T a) (T v),
      abs_sub_le (T a) (T b) (T v)]
  rcases le_total x y with h | h
  · exact ordered hx hy h
  · rw [abs_sub_comm]; exact ordered hy hx h

private def two : Finset Bool := {true, false}
private theorem both : two.Nonempty := ⟨true, by simp [two]⟩
private def time (i : Bool) : ℝ := if i then 0 else 10

/-- Two exact 10 K readings, ten seconds apart, with a hypothetical 0.1 K/s
    bound leave every midpoint value from 9.5 K to 10.5 K possible. -/
theorem tenKelvinMidpoint (value : ℝ) :
    (∃ T, Fits two time (fun _ => 10) (fun _ => 10) (1/10) T ∧ T 5 = value) ↔
      value ∈ Icc (19/2) (21/2) := by
  have pair : Compatible two time (fun _ => 10) (fun _ => 10) (1/10) :=
    fun i _ j _ => le_add_of_nonneg_right (by positivity)
  have result := attainableAt two both time (fun _ => 10) (fun _ => 10) (1/10) pair 5 value
  convert result using 2
  norm_num [lower, upper, two, time, Finset.sup'_insert,
    Finset.inf'_insert, Real.dist_eq]

/-- Conflicting bands at a repeated time cannot come from a single path. -/
example (L : ℝ≥0) : ¬∃ T, Fits two (fun _ => 3)
    (fun i => if i then 20 else 10) (fun i => if i then 20 else 10) L T := by
  rw [consistent_iff _ both]
  intro pair
  have no := pair true (by simp [two]) false (by simp [two])
  norm_num at no


end
end CVTL.Holdout.ThermometerSupport
