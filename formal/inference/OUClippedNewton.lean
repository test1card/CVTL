import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.Tactic

namespace CVTL.OUDecoder
open Set

/-- First-order Taylor remainder from a Lipschitz first derivative on the
    cell. Integrate the linear error envelope along the unit segment. -/
theorem linearRemainder {F c : ℝ → ℝ} {a b x y L : ℝ}
    (hx : x ∈ Icc a b) (hy : y ∈ Icc a b)
    (derivative : ∀ t ∈ Icc a b, HasDerivAt F (c t) t)
    (lip : ∀ t ∈ Icc a b, |c t-c x| ≤ L*|t-x|) :
    |F y-F x-c x*(y-x)| ≤ L*(y-x)^2/2 := by
  let d := y-x
  let z (t : ℝ) := x+t*d
  let f (t : ℝ) := F (z t)-F x-c x*(t*d)
  have inz (t : ℝ) (ht : t ∈ Icc 0 1) : z t ∈ Icc a b := by
    have hc := (convex_Icc a b) hx hy (sub_nonneg.mpr ht.2) ht.1 (show 1-t+t=1 by ring)
    change (1-t)*x+t*y ∈ Icc a b at hc
    convert hc using 1
    dsimp [z,d]
    ring
  have df (t : ℝ) (ht : t ∈ Icc 0 1) : HasDerivAt f ((c (z t)-c x)*d) t := by
    have h := (hasDerivAt_id t).mul_const d
    have hz : HasDerivAt z d t := by simpa [z] using h.const_add x
    convert (((derivative _ (inz t ht)).comp t hz).sub_const (F x)).sub (h.const_mul (c x)) using 1 <;> first | rfl | ring
  have envelope (t : ℝ) : HasDerivAt (fun u : ℝ => L*d^2/2*u^2) (L*d^2*t) t := by
    convert ((hasDerivAt_pow 2 t).const_mul (L*d^2/2)) using 1
    ring
  have point (t : ℝ) (ht : t ∈ Ico 0 1) : ‖(c (z t)-c x)*d‖ ≤ L*d^2*t := by
    rw [Real.norm_eq_abs, abs_mul]
    have h := lip _ (inz t ⟨ht.1,ht.2.le⟩)
    rw [show z t-x=t*d by dsimp [z]; ring, abs_mul, abs_of_nonneg ht.1] at h
    convert mul_le_mul_of_nonneg_right h (abs_nonneg d) using 1
    rw [← sq_abs d]
    ring
  have bound := image_norm_le_of_norm_deriv_right_le_deriv_boundary
    (fun t ht => (df t ht).continuousAt.continuousWithinAt)
    (fun t ht => (df t ⟨ht.1,ht.2.le⟩).hasDerivWithinAt)
    (by simp [f,z]) envelope point (x := 1) (show (1:ℝ) ∈ Icc 0 1 by constructor <;> norm_num)
  simpa [f,z,d,Real.norm_eq_abs] using bound

/-- Clipping an approximate Newton update cannot enlarge its distance
    from a root that belongs to the cell. -/
theorem clippedStep {F c : ℝ → ℝ} {a b x y L m r ε : ℝ}
    (hx : x ∈ Icc a b) (hy : y ∈ Icc a b)
    (derivative : ∀ t ∈ Icc a b, HasDerivAt F (c t) t)
    (lip : ∀ t ∈ Icc a b, |c t-c x| ≤ L*|t-x|)
    (floor : m ≤ c x) (positive : 0 < m)
    (res : |r-(F x-F y)| ≤ ε) :
    |(projIcc a b (le_trans hx.1 hx.2) (x-r/c x) : ℝ)-y| ≤
      (L/(2*m))*(y-x)^2+ε/m := by
  have cp := positive.trans_le floor
  have clip := (LipschitzWith.projIcc (le_trans hx.1 hx.2)).dist_le_mul (x-r/c x) y
  simp only [Subtype.dist_eq, projIcc_of_mem _ hy, Real.dist_eq, NNReal.coe_one, one_mul] at clip
  apply clip.trans
  have taylor := linearRemainder hx hy derivative lip
  have num : |F y-F x-c x*(y-x) - (r-(F x-F y))| ≤ L*(y-x)^2/2+ε :=
    (abs_sub _ _).trans (add_le_add taylor res)
  rw [show x-r/c x-y = (F y-F x-c x*(y-x)-(r-(F x-F y)))/c x by field_simp; ring,
    abs_div, abs_of_pos cp]
  calc
    _ ≤ (L*(y-x)^2/2+ε)/m := div_le_div₀ ((abs_nonneg _).trans num) num positive floor
    _ = _ := by ring

/-- Outward-rounded bounds for the local decoder cell, with four real
    updates. `ε` bounds the numerator quadrature discrepancy per update. -/
theorem fourSteps (e : ℕ → ℝ) (nonneg : ∀ i, 0 ≤ e i)
    (start : e 0 ≤ 0.644741)
    (step : ∀ i < 4, e (i+1) ≤
      (0.195555/(2*0.383397))*(e i)^2 + 0.0000000000000000342/0.383397) :
    e 4 ≤ 0.00000000000112 := by
  let f (z : ℝ) := (0.195555/(2*0.383397))*z^2 + 0.0000000000000000342/0.383397
  have grow (i : ℕ) (hi : i < 4) (q : ℝ) (h : e i ≤ q) : e (i+1) ≤ f q :=
    (step i hi).trans (add_le_add_left
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (nonneg i) h 2) (by norm_num : (0:ℝ) ≤ 0.195555/(2*0.383397))) _)
  have last := grow 3 (by decide) _ (grow 2 (by decide) _ (grow 1 (by decide) _
    (grow 0 (by decide) _ start)))
  exact last.trans (by norm_num [f])

end CVTL.OUDecoder
