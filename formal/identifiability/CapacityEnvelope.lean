import MaterialEnthalpy
import SignedStorage

namespace CVTL.Identifiability.CapacityEnvelope
open Set CVTL.MaterialEnthalpy
noncomputable section

/-- The derivative in the physical temperature coordinate of the exact
quadratic tabular primitive equals the affine capacity in that coordinate. -/
private theorem segmentDerivative {width : ℝ} (widthPos : 0 < width) (base t₀ left right t : ℝ) :
    HasDerivAt (fun z => CVTL.MaterialEnthalpy.h base width left right ((z-t₀)/width))
      (CVTL.MaterialEnthalpy.cp left right ((t-t₀)/width)) t := by
  let u := fun z : ℝ => (z-t₀)/width
  have du : HasDerivAt u (1/width) t := ((hasDerivAt_id t).sub_const t₀).div_const width
  have raw := (((du.const_mul left).add ((du.mul du).const_mul ((right-left)/2))).const_mul width).const_add base
  convert raw using 1
  · funext z
    dsimp [CVTL.MaterialEnthalpy.h, CVTL.MaterialEnthalpy.cp, u]
    ring
  · dsimp [CVTL.MaterialEnthalpy.cp, u]
    field_simp [widthPos.ne']
    ring


/-- Exact joule sum on consecutive cells, with end capacities in J/K.
The two limits of the requested subrange can be inserted as knots. -/
def trapezoids (T c : ℕ → ℝ) (n : ℕ) :=
  ∑ j ∈ Finset.range n, (T (j+1)-T j) * ((c j+c (j+1))/2)

private theorem compareGain {f g df dg : ℝ → ℝ} {a b : ℝ} (order : a ≤ b)
    (cf : ContinuousOn f (Icc a b)) (cg : ContinuousOn g (Icc a b))
    (hf : ∀ t ∈ Ioo a b, HasDerivAt f (df t) t) (hg : ∀ t ∈ Ioo a b, HasDerivAt g (dg t) t)
    (rate : ∀ t ∈ Ioo a b, df t ≤ dg t) : f b - f a ≤ g b - g a := by
  have mono : MonotoneOn (g-f) (Icc a b) := by
    apply monotoneOn_of_hasDerivWithinAt_nonneg (f' := dg-df) (convex_Icc a b) (cg.sub cf)
    · rw [interior_Icc]
      exact fun t ht => ((hg t ht).sub (hf t ht)).hasDerivWithinAt
    · rw [interior_Icc]
      exact fun t ht => sub_nonneg.mpr (rate t ht)
  have diff := mono (left_mem_Icc.mpr order) (right_mem_Icc.mpr order) order
  simp only [Pi.sub_apply] at diff
  linarith only [diff]

/-- Lower and upper capacity polygons enclose the true capacity on the
interior of each cell. The true enthalpy is continuous up to each knot.
No derivatives at knots or global table primitives are required.
Both signed gains are enclosed, including a zero-cell range. -/
theorem segmentedAccumulation (T cL cU : ℕ → ℝ) (n : ℕ) {H C : ℝ → ℝ}
    (ordered : ∀ j < n, T j < T (j+1))
    (cont : ∀ j < n, ContinuousOn H (Icc (T j) (T (j+1))))
    (dH : ∀ j < n, ∀ t ∈ Ioo (T j) (T (j+1)), HasDerivAt H (C t) t)
    (calibrated : ∀ j < n, ∀ t ∈ Ioo (T j) (T (j+1)),
      let u := (t-T j)/(T (j+1)-T j)
      C t ∈ Icc (cp (cL j) (cL (j+1)) u) (cp (cU j) (cU (j+1)) u)) :
    H (T n)-H (T 0) ∈ Icc (trapezoids T cL n) (trapezoids T cU n) ∧
    H (T 0)-H (T n) ∈ Icc (-trapezoids T cU n) (-trapezoids T cL n) := by
  have cell (j) (hj : j < n) :
      H (T (j+1))-H (T j) ∈ Icc ((T (j+1)-T j)*((cL j+cL (j+1))/2))
        ((T (j+1)-T j)*((cU j+cU (j+1))/2)) := by
    let a := T j
    let b := T (j+1)
    have width : 0 < b-a := sub_pos.mpr (ordered j hj)
    let P (c : ℕ → ℝ) (t : ℝ) := h 0 (b-a) (c j) (c (j+1)) ((t-a)/(b-a))
    have dp (c : ℕ → ℝ) (t : ℝ) : HasDerivAt (P c) (cp (c j) (c (j+1)) ((t-a)/(b-a))) t :=
      segmentDerivative width 0 a (c j) (c (j+1)) t
    have pc (c : ℕ → ℝ) : ContinuousOn (P c) (Icc a b) :=
      fun t _ => (dp c t).continuousAt.continuousWithinAt
    have gain (c : ℕ → ℝ) : P c b - P c a = (b-a)*((c j+c (j+1))/2) := by
      simp [P, width.ne', h, cp]
    have lo := compareGain (ordered j hj).le (pc cL) (cont j hj)
      (fun t _ => dp cL t) (dH j hj) (fun t ht => (calibrated j hj t ht).1)
    have hi := compareGain (ordered j hj).le (cont j hj) (pc cU)
      (dH j hj) (fun t _ => dp cU t) (fun t ht => (calibrated j hj t ht).2)
    exact ⟨(gain cL).symm.trans_le lo, hi.trans_eq (gain cU)⟩
  have telescopes := Finset.sum_range_sub (fun j => H (T j)) n
  have lo : trapezoids T cL n ≤ H (T n)-H (T 0) :=
    (Finset.sum_le_sum fun j hj => (cell j (Finset.mem_range.mp hj)).1).trans_eq telescopes
  have hi : H (T n)-H (T 0) ≤ trapezoids T cU n :=
    telescopes.symm.trans_le (Finset.sum_le_sum fun j hj => (cell j (Finset.mem_range.mp hj)).2)
  exact ⟨⟨lo, hi⟩, by constructor <;> linarith only [lo, hi]⟩


/-- Inserting new endpoints a,b inside a calibrated linear row preserves
the capacity interpolant used in the shorter segment's trapezoid. -/
theorem clippedInterpolation {a b t₀ width : ℝ} (ab : a < b) (positive : 0 < width)
    (left right t : ℝ) :
    cp (cp left right ((a-t₀)/width)) (cp left right ((b-t₀)/width)) ((t-a)/(b-a)) =
      cp left right ((t-t₀)/width) := by
  unfold cp
  field_simp [positive.ne', (sub_pos.mpr ab).ne']
  ring

/-- Select the lower signed corner (start high, finish low) and upper
signed corner (start low, finish high) from segmentedAccumulation on their
own meshes. Each corner uses its forward or reverse result as appropriate. -/
theorem uncertainEndpoints {H : ℝ → ℝ} {D : Set ℝ} {x y xL xU yL yU eL eU : ℝ}
    (mono : MonotoneOn H D) (startDomain : Icc xL xU ⊆ D) (finishDomain : Icc yL yU ⊆ D)
    (start : x ∈ Icc xL xU) (finish : y ∈ Icc yL yU)
    (lowCorner : eL ≤ H yL-H xU) (highCorner : H yU-H xL ≤ eU) :
    H y-H x ∈ Icc eL eU := by
  have xLo := startDomain (left_mem_Icc.mpr (start.1.trans start.2))
  have xHi := startDomain (right_mem_Icc.mpr (start.1.trans start.2))
  have yLo := finishDomain (left_mem_Icc.mpr (finish.1.trans finish.2))
  have yHi := finishDomain (right_mem_Icc.mpr (finish.1.trans finish.2))
  exact ⟨lowCorner.trans (sub_le_sub (mono yLo (finishDomain finish) finish.1)
      (mono (startDomain start) xHi start.2)),
    (sub_le_sub (mono (finishDomain finish) yHi finish.2)
      (mono xLo (startDomain start) start.1)).trans highCorner⟩

/-- On a closed fractional cell an affine capacity stays between its endpoint
values, including a decreasing calibration row. -/
theorem affineRange (a b : ℝ) {u : ℝ} (fraction : u ∈ Icc 0 1) :
    cp a b u ∈ Icc (min a b) (max a b) := by
  have blend {x y v w : ℝ} (h₁ : x ≤ v) (h₂ : y ≤ w) :
      cp x y u ≤ cp v w u := add_le_add
    (mul_le_mul_of_nonneg_left h₁ (sub_nonneg.mpr fraction.2))
    (mul_le_mul_of_nonneg_left h₂ fraction.1)
  have constant (c : ℝ) : cp c c u = c := by unfold cp; ring
  exact ⟨(constant _).symm.trans_le (blend (min_le_left ..) (min_le_right ..)),
    (blend (le_max_left ..) (le_max_right ..)).trans_eq (constant _)⟩

/-- The measured local extrema can include only the clipped portion of a row:
use clippedInterpolation to insert its endpoints before applying this bound. -/
theorem localCapacityBand {l₀ l₁ h₀ h₁ u c : ℝ} (fraction : u ∈ Icc 0 1)
    (calibrated : c ∈ Icc (cp l₀ l₁ u) (cp h₀ h₁ u)) : c ∈ Icc (min l₀ l₁) (max h₀ h₁) :=
  ⟨(affineRange l₀ l₁ fraction).1.trans calibrated.1, calibrated.2.trans (affineRange h₀ h₁ fraction).2⟩

/-- Intersect two independently derived enclosures of the same stored energy. -/
theorem storageIntersection {e l u v w : ℝ} (table : e ∈ Icc l u) (change : e ∈ Icc v w) :
    e ∈ Icc (max l v) (min u w) := by
  rw [← Icc_inter_Icc]
  exact ⟨table, change⟩

private theorem constantTrapezoids (T : ℕ → ℝ) (c : ℝ) (n : ℕ) :
    trapezoids T (fun _ => c) n = c*(T n-T 0) := by
  simp only [trapezoids, add_self_div_two, ← Finset.sum_mul, Finset.sum_range_sub, mul_comm c]

/-- The actual ordered mesh covers precisely the two endpoint temperatures,
in either chronological direction. Each cell has its own derivative premises.
The four-corner product uses the jointly certified signed temperature change. -/
theorem segmentedChange (T : ℕ → ℝ) (n : ℕ) {H C : ℝ → ℝ} {x y cMin cMax dLo dHi : ℝ}
    (ordered : ∀ j < n, T j < T (j+1))
    (cont : ∀ j < n, ContinuousOn H (Icc (T j) (T (j+1))))
    (dH : ∀ j < n, ∀ t ∈ Ioo (T j) (T (j+1)), HasDerivAt H (C t) t)
    (calibrated : ∀ j < n, ∀ t ∈ Ioo (T j) (T (j+1)), C t ∈ Icc cMin cMax)
    (nonneg : 0 ≤ cMin) (limits : cMin ≤ cMax)
    (ends : (x = T 0 ∧ y = T n) ∨ (x = T n ∧ y = T 0))
    (change : y-x ∈ Icc dLo dHi) :
    H y-H x ∈ Icc (min (min (cMin*dLo) (cMax*dLo)) (min (cMin*dHi) (cMax*dHi)))
      (max (max (cMin*dLo) (cMax*dLo)) (max (cMin*dHi) (cMax*dHi))) := by
  have constant (c u : ℝ) : cp c c u = c := by unfold cp; ring
  have forward := (segmentedAccumulation T (fun _ => cMin) (fun _ => cMax) n ordered cont dH
    (fun j hj t ht => by simpa only [constant] using calibrated j hj t ht)).1
  rw [constantTrapezoids, constantTrapezoids] at forward
  have low := SignedStorage.capacityTimesChange nonneg (show cMin ∈ Icc cMin cMax from ⟨le_rfl, limits⟩) change
  have high := SignedStorage.capacityTimesChange nonneg (show cMax ∈ Icc cMin cMax from ⟨limits, le_rfl⟩) change
  rcases ends with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
  · exact ⟨low.1.trans forward.1, forward.2.trans high.2⟩
  · exact ⟨high.1.trans (by linarith only [forward.2]),
      (by linarith only [forward.1] : H (T 0)-H (T n) ≤ cMin*(T 0-T n)).trans low.2⟩

private noncomputable def temp (j : ℕ) : ℝ := if j = 0 then 1/2 else if j = 1 then 1 else 2
private def lo (j : ℕ) : ℝ := if j = 1 then 3 else 2
private def hi (j : ℕ) : ℝ := lo j + 1

/-- Subrange [1/2,2] intersects a knot at 1. Its lower capacities are
2,3,2 J/K and its upper capacities 3,4,3 J/K. -/
example {H C : ℝ → ℝ}
    (cont : ∀ j < 2, ContinuousOn H (Icc (temp j) (temp (j+1))))
    (dH : ∀ j < 2, ∀ t ∈ Ioo (temp j) (temp (j+1)), HasDerivAt H (C t) t)
    (bounds : ∀ j < 2, ∀ t ∈ Ioo (temp j) (temp (j+1)),
      let u := (t-temp j)/(temp (j+1)-temp j)
      C t ∈ Icc (cp (lo j) (lo (j+1)) u) (cp (hi j) (hi (j+1)) u)) :
    H 2-H (1/2) ∈ Icc (15/4) (21/4) ∧ H (1/2)-H 2 ∈ Icc (-21/4) (-15/4) := by
  have order (j : ℕ) (hj : j < 2) : temp j < temp (j+1) := by
    rcases (by omega : j=0 ∨ j=1) with rfl|rfl <;> norm_num [temp]
  convert segmentedAccumulation temp lo hi 2 order cont dH bounds using 1
  all_goals norm_num [trapezoids, Finset.sum_range_succ, temp, lo, hi]

/-- The true H has slopes 1 and 2, meeting continuously at an internal kink
T=1. The two-cell result applies to cooling from 2 to 0 without a knot derivative. -/
example :
    let H := fun t : ℝ => max t (2*t-1)
    H 0-H 2 ∈ Icc (-4:ℝ) (-2) := by
  intro H
  let C := fun t : ℝ => if t < 1 then (1:ℝ) else 2
  have derivative (t : ℝ) (away : t ≠ 1) : HasDerivAt H (C t) t := by
    rcases lt_or_gt_of_ne away with h|h
    · rw [show C t = 1 from ite_eq_left h]
      apply (hasDerivAt_id t).congr_of_eventuallyEq
      filter_upwards [isOpen_Iio.mem_nhds h] with z hz
      exact max_eq_left (by change z < 1 at hz; linarith)
    · rw [show C t = 2 from ite_eq_right h.not_gt]
      have slope : HasDerivAt (fun z : ℝ => 2*z-1) 2 t := by
        simpa using (((hasDerivAt_id t).const_mul 2).sub_const 1)
      apply slope.congr_of_eventuallyEq
      filter_upwards [isOpen_Ioi.mem_nhds h] with z hz
      exact max_eq_right (by change 1 < z at hz; linarith)
  have hc : Continuous H := by unfold H; fun_prop
  have interior (j : ℕ) (hj : j < 2) (t : ℝ) (ht : t ∈ Ioo (j:ℝ) (j+1:ℕ)) : t ≠ 1 := by
    rcases (by omega : j=0 ∨ j=1) with rfl|rfl <;> norm_num at ht <;> grind
  have cap (t : ℝ) : C t ∈ Icc (1:ℝ) 2 := by dsimp [C]; split <;> norm_num
  have result := segmentedChange (fun j => (j:ℝ)) 2 (H := H) (C := C) (x := 2) (y := 0)
    (fun j _ => by exact_mod_cast Nat.lt_succ_self j) (fun _ _ => hc.continuousOn)
    (fun j hj t ht => derivative t (interior j hj t ht)) (fun _ _ t _ => cap t)
    (by norm_num) (by norm_num) (Or.inr ⟨by norm_num, by norm_num⟩)
    (dLo := -2) (dHi := -2) (by norm_num)
  norm_num at result ⊢
  exact result

end
end CVTL.Identifiability.CapacityEnvelope
