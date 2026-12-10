import CoupledContactContrast

namespace CVTL.Identifiability.ContactTube
noncomputable section
open Set

/-- Scalar growth from the initial value, given a speed bound on the open interval. -/
theorem growth (u d : ℝ → ℝ) {t v : ℝ} (ht : 0 ≤ t) (u0 : u 0 = 0)
    (cont : ContinuousOn u (Icc 0 t)) (der : ∀ s ∈ Ioo 0 t, HasDerivAt u (d s) s)
    (speed : ∀ s ∈ Ioo 0 t, |d s| ≤ v) : |u t| ≤ v*t := by
  rcases ht.eq_or_lt with rfl|ht
  · simp [u0]
  obtain ⟨s,hs,eq⟩ := exists_hasDerivAt_eq_slope u d ht cont der
  rw [u0,sub_zero,sub_zero] at eq
  have b := speed s hs
  rw [eq,abs_div,abs_of_pos ht,div_le_iff₀ ht] at b
  exact b

/-- A first-exit proof, allowing the derivative bound to be conditional on the box.
The path is assumed continuous and classically differentiable on the open support. -/
theorem first_exit {ι : Type*} [Finite ι] (u d : ι → ℝ → ℝ) (r v : ι → ℝ)
    {H : ℝ} (u0 : ∀ i, u i 0 = 0) (cont : ∀ i, ContinuousOn (u i) (Icc 0 H))
    (der : ∀ i t, t ∈ Ioo 0 H → HasDerivAt (u i) (d i t) t)
    (v0 : ∀ i, 0 ≤ v i) (room : ∀ i, v i*H < r i)
    (localBound : ∀ t ∈ Ioo 0 H, (∀ i, |u i t| ≤ r i) → ∀ i, |d i t| ≤ v i) :
    ∀ t ∈ Icc 0 H, ∀ i, |u i t| < r i := by
  classical
  let bad : Set ℝ := ⋃ i, {t ∈ Icc 0 H | r i ≤ |u i t|}
  have closed : IsClosed bad := isClosed_iUnion_of_finite (fun i =>
    isClosed_Icc.isClosed_le continuousOn_const (cont i).abs)
  have subset : bad ⊆ Icc 0 H := by rintro x hx; obtain ⟨i,hi⟩ := mem_iUnion.mp hx; exact hi.1
  intro t ht i
  by_contra! h
  have nonempty : bad.Nonempty := ⟨t,mem_iUnion.mpr ⟨i,ht,h⟩⟩
  obtain ⟨b,hb,minimal⟩ := (isCompact_Icc.of_isClosed_subset closed subset).exists_isLeast nonempty
  have bb := subset hb
  obtain ⟨j,hj⟩ := mem_iUnion.mp hb
  have noHit (s : ℝ) (hs : s ∈ Ioo 0 b) (k : ι) : |u k s| < r k := by
    by_contra! hit
    have mem : s ∈ bad := mem_iUnion.mpr ⟨k,⟨hs.1.le,hs.2.le.trans bb.2⟩,hit⟩
    exact (not_le_of_gt hs.2) (minimal mem)
  have subO := fun x (hx : x ∈ Ioo 0 b) => show x ∈ Ioo 0 H from ⟨hx.1,hx.2.trans_le bb.2⟩
  have bound := growth (u j) (d j) bb.1 (u0 j) ((cont j).mono (Icc_subset_Icc_right bb.2))
    (fun s hs => der j s (subO s hs))
    (fun s hs => localBound s (subO s hs) (fun k => (noHit s hs k).le) j)
  exact (not_le_of_gt ((mul_le_mul_of_nonneg_left bb.2 (v0 j)).trans_lt (room j))) (hj.2.trans bound)

/-- A posteriori endpoint error for any candidate numeric output y. Its distance
from the initial tangent is computed on frozen bytes. The exact solution's
departure is bounded by the integrated slope-change estimate L*h²/2. -/
theorem candidate_error (T d : ℝ → ℝ) {h L T0 s y : ℝ} (hh : 0 ≤ h)
    (start : T 0 = T0) (cont : ContinuousOn T (Icc 0 h))
    (der : ∀ t ∈ Ioo 0 h, HasDerivAt T (d t) t)
    (variation : ∀ t ∈ Ioo 0 h, |d t-s| ≤ L*t) :
    |y-T h| ≤ |y-(T0+s*h)| + L*h^2/2 := by
  rcases hh.eq_or_lt with rfl|hh
  · simp [start]
  have sec := CoupledContactContrast.secant_error_half T d hh cont der variation
    (y0 := T 0) (yh := T h) (eps0 := 0) (epsh := 0) (by simp) (by simp)
  simp only [add_zero,zero_div,zero_add,start] at sec
  have move : (T h-T0)/h-s = (T h-(T0+s*h))/h := by field_simp; ring
  rw [move,abs_div,abs_of_pos hh,div_le_iff₀ hh] at sec
  rw [show y-T h = (y-(T0+s*h))-(T h-(T0+s*h)) by ring]
  exact (abs_sub ..).trans (add_le_add le_rfl (by nlinarith only [sec]))

end
end CVTL.Identifiability.ContactTube
