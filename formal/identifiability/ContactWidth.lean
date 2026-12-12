import ContactSlope
import ThermalWindow

namespace CVTL.Identifiability.ContactWidth
open Set ContactSlope

/-- Pairwise stage-temperature span in mK, for either hypothesis of the matched-start
fixture. The drift premise is the conclusion of ContactSource.program_curvature. -/
theorem stage_width (j a : Bool) {c : ℝ} (close : |c-target j| ≤ 1/1024)
    {T d : ℝ → ℝ} (cont : ContinuousOn T (Icc 0 (1/8)))
    (der : ∀ t ∈ Ioo (0:ℝ) (1/8), HasDerivAt T (d t) t)
    (drift : ∀ t ∈ Ioo (0:ℝ) (1/8), |d t-stage0 a c/8| ≤ curvature j*t) :
    (∀ x ∈ Icc (0:ℝ) (1/256), ∀ y ∈ Icc (0:ℝ) (1/256),
      1000*|T x-T y| ≤ (if j then 590 else 334)/1000) ∧
    (∀ x ∈ Icc (0:ℝ) (1/8), ∀ y ∈ Icc (0:ℝ) (1/8),
      1000*|T x-T y| ≤ (if j then 18873 else 10669)/1000) := by
  have cap := (initial_rates j a close).2
  have hL : 0 ≤ curvature j := by cases j <;> norm_num [curvature]
  have span {h x y : ℝ} (short : h ≤ 1/8) (hx : x ∈ Icc 0 h) (hy : y ∈ Icc 0 h) :
      |T x-T y| ≤ (initialBound j/8+curvature j/8)*h := by
    have incl : Icc (0:ℝ) h ⊆ Icc 0 (1/8) := Icc_subset_Icc_right short
    have b := ThermalWindow.width_of_initial_drift hL cont der
      (fun t ht => by simpa only [sub_zero] using drift t ht) (incl hx) (incl hy)
    rw [sub_zero,abs_div,abs_of_pos (by norm_num : (0:ℝ) < 8)] at b
    have dist : |x-y| ≤ h := abs_le.mpr ⟨by linarith [hx.1,hy.2],by linarith [hx.2,hy.1]⟩
    apply b.trans
    have p : 0 ≤ initialBound j := (abs_nonneg _).trans cap
    exact mul_le_mul (by linarith) dist (abs_nonneg _) (by positivity)
  constructor
  · intro x hx y hy
    have b := span (by norm_num) hx hy
    cases j <;> norm_num [initialBound,curvature] at b ⊢ <;> linarith
  · intro x hx y hy
    have b := span le_rfl hx hy
    cases j <;> norm_num [initialBound,curvature] at b ⊢ <;> linarith

end CVTL.Identifiability.ContactWidth
