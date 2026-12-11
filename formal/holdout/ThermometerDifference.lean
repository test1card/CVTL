import ThermometerSupport
import Mathlib.Tactic.NormNum

namespace CVTL.Holdout.ThermometerSupport

open Set
open scoped NNReal
noncomputable section

private def cone (r : ℝ≥0) (p v t : ℝ) := v - r * dist t p

private theorem coneLip (r : ℝ≥0) (p v : ℝ) : LipschitzWith r (cone r p v) := by
  apply LipschitzWith.of_le_add_mul r
  intro u w
  have triangle := mul_le_mul_of_nonneg_left (dist_triangle w u p) r.coe_nonneg
  rw [dist_comm w u] at triangle
  dsimp only [cone]
  linarith only [triangle]

variable {ι : Type*} (rows : Finset ι) (present : rows.Nonempty)
    (s lo hi : ι → ℝ) (r : ℝ≥0)

/-- Two endpoint temperatures are jointly feasible exactly when each lies in
    its own envelope and the two values respect the common rate bound. -/
theorem attainablePair (pair : Compatible rows s lo hi r) (a b x y : ℝ) :
    (∃ T, Fits rows s lo hi r T ∧ T a = x ∧ T b = y) ↔
      x ∈ Icc (lower rows present s lo r a) (upper rows present s hi r a) ∧
      y ∈ Icc (lower rows present s lo r b) (upper rows present s hi r b) ∧
      |x-y| ≤ r*dist a b := by
  let low := lower rows present s lo r
  let high := upper rows present s hi r
  constructor
  · rintro ⟨T, fit, rfl, rfl⟩
    exact ⟨bounds rows present s lo hi r fit a, bounds rows present s lo hi r fit b,
      fit.1.dist_le_mul a b⟩
  · rintro ⟨hx, hy, delta⟩
    obtain ⟨lowFit, highFit⟩ := envelopesFit rows present s lo hi r pair
    let T t := max (low t) (max (cone r a x t) (cone r b y t))
    have cap (p v t : ℝ) (h : v ≤ high p) : cone r p v t ≤ high t := by
      have rate := highFit.1.le_add_mul p t
      rw [dist_comm p t] at rate
      dsimp only [cone, high] at *
      linarith only [rate, h]
    refine ⟨T, ⟨?_, ?_⟩, ?_, ?_⟩
    · simpa only [max_self] using lowFit.1.max ((coneLip r a x).max (coneLip r b y))
    · intro i h
      have ceiling := (highFit.2 i h).2
      exact ⟨(lowFit.2 i h).1.trans (le_max_left ..),
        max_le (lowFit.2 i h).2 ((max_le (cap a x _ hx.2) (cap b y _ hy.2)).trans ceiling)⟩
    · have h : y - r*dist a b ≤ x := by linarith only [(abs_le.mp delta).1]
      simp only [T, cone, dist_self, mul_zero, sub_zero, max_eq_left h,
        max_eq_right hx.1, low]
    · have h : x - r*dist b a ≤ y := by
        rw [dist_comm b a]; linarith only [(abs_le.mp delta).2]
      simp only [T, cone, dist_self, mul_zero, sub_zero, max_eq_right h,
        max_eq_right hy.1, low]

/-- Every signed increment in the intersection of the endpoint-difference
    band and the rate band is realized by a single compatible trajectory. -/
theorem signedDifference (pair : Compatible rows s lo hi r) (a b δ : ℝ) :
    (∃ T, Fits rows s lo hi r T ∧ T b-T a = δ) ↔
      δ ∈ Icc (max (lower rows present s lo r b - upper rows present s hi r a) (-(r*dist a b)))
        (min (upper rows present s hi r b - lower rows present s lo r a) (r*dist a b)) := by
  let low := lower rows present s lo r
  let high := upper rows present s hi r
  constructor
  · rintro ⟨T, fit, rfl⟩
    have ha := bounds rows present s lo hi r fit a
    have hb := bounds rows present s lo hi r fit b
    have limit : |T b - T a| ≤ r*dist a b := by
      rw [abs_sub_comm]; exact fit.1.dist_le_mul a b
    exact ⟨max_le (sub_le_sub hb.1 ha.2) (abs_le.mp limit).1,
      le_min (sub_le_sub hb.2 ha.1) (abs_le.mp limit).2⟩
  · rintro ⟨hlo, hhi⟩
    obtain ⟨fromBands, fromRate⟩ := max_le_iff.mp hlo
    obtain ⟨toBands, toRate⟩ := le_min_iff.mp hhi
    let x := max (low a) (low b-δ)
    have nonempty (t : ℝ) : low t ≤ high t :=
      (bounds rows present s lo hi r (envelopesFit rows present s lo hi r pair).1 t).2
    have hx : x ∈ Icc (low a) (high a) :=
      ⟨le_max_left .., max_le (nonempty a) (by linarith only [fromBands])⟩
    have hy : x+δ ∈ Icc (low b) (high b) := by
      constructor
      · linarith only [show low b-δ ≤ x from le_max_right ..]
      · apply le_sub_iff_add_le.mp
        exact max_le (by linarith only [toBands]) (sub_le_sub_right (nonempty b) δ)
    have diff : |x - (x+δ)| ≤ r*dist a b := by
      rw [show x-(x+δ) = -δ by ring, abs_neg]
      exact abs_le.mpr ⟨fromRate, toRate⟩
    obtain ⟨T, fit, left, right⟩ :=
      (attainablePair rows present s lo hi r pair a b x (x+δ)).mpr ⟨hx, hy, diff⟩
    exact ⟨T, fit, by rw [left, right]; ring⟩


/-- A single exact 10 K reading at zero and a 0.1 K/s rate give independent
    endpoint-difference bounds ±0.9 K at 4 and 5 s; their joint bound is ±0.1 K. -/
example (δ : ℝ) :
    (∃ T, Fits ({()} : Finset Unit) (fun _ => 0) (fun _ => 10) (fun _ => 10) (1/10) T ∧
      T 5-T 4 = δ) ↔ δ ∈ Icc (-1/10) (1/10) := by
  let rows : Finset Unit := {()}
  have h : rows.Nonempty := Finset.singleton_nonempty _
  have pair : Compatible rows (fun _ => 0) (fun _ => 10) (fun _ => 10) (1/10) := by
    intro i hi j hj
    simp
  have bound := signedDifference rows h (fun _ => 0) (fun _ => 10) (fun _ => 10)
    (1/10) pair 4 5 δ
  norm_num [rows, lower, upper, Real.dist_eq] at bound
  simpa only [mem_Icc, neg_div] using bound

/-- Exact, unequal endpoint readings fix the sign of the increment. -/
example (δ : ℝ) :
    (∃ T, Fits ({true,false} : Finset Bool) (fun i => if i then 0 else 10)
      (fun i => if i then 10 else 12) (fun i => if i then 10 else 12) (1/4) T ∧
      T 0-T 10 = δ) ↔ δ ∈ Icc (-2) (-2) := by
  let rows : Finset Bool := {true,false}
  let s : Bool → ℝ := fun i => if i then 0 else 10
  let temp : Bool → ℝ := fun i => if i then 10 else 12
  have h : rows.Nonempty := ⟨true, by simp [rows]⟩
  have pair : Compatible rows s temp temp (1/4) := by
    intro i _ j _
    cases i <;> cases j <;> norm_num [s, temp, Real.dist_eq]
  have bound := signedDifference rows h s temp temp (1/4) pair 10 0 δ
  convert bound using 2
  norm_num [rows, s, temp, lower, upper, Finset.sup'_insert, Finset.inf'_insert, Real.dist_eq]

end
end CVTL.Holdout.ThermometerSupport
