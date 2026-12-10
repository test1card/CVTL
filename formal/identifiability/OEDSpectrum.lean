import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic

namespace CVTL.OEDSpectrum

noncomputable def contribution (s : ℝ) : ℝ := Real.log (1 + s^2) / 2

theorem contribution_lipschitz (a b : ℝ) :
    |contribution a - contribution b| ≤ (1/2 : ℝ) * |a-b| := by
  have hd (x : ℝ) : HasDerivAt contribution (x / (1 + x^2)) x := by
    unfold contribution
    convert ((((hasDerivAt_id x).pow 2).const_add 1).log (by change 1 + x^2 ≠ 0; positivity)).div_const 2 using 1 <;> simp; ring
  have hb (x : ℝ) : |x / (1+x^2)| ≤ 1/2 := by
    rw [abs_div, abs_of_pos (by positivity : 0 < 1+x^2), div_le_iff₀ (by positivity)]
    rcases le_total 0 x with h|h
    · rw [abs_of_nonneg h]; nlinarith [sq_nonneg (x-1)]
    · rw [abs_of_nonpos h]; nlinarith [sq_nonneg (x+1)]
  have h := (convex_univ : Convex ℝ (Set.univ : Set ℝ)).norm_image_sub_le_of_norm_deriv_le
    (fun x _ => (hd x).differentiableAt)
    (fun x _ => by rw [(hd x).deriv, Real.norm_eq_abs]; exact hb x)
    (Set.mem_univ b) (Set.mem_univ a)
  simpa only [Real.norm_eq_abs] using h

noncomputable def eig {p : ℕ} (s : Fin p → ℝ) := ∑ i, contribution (s i)

theorem eig_error {p : ℕ} (s t e : Fin p → ℝ) (he : ∀ i, |s i-t i| ≤ e i) :
    |eig s - eig t| ≤ (∑ i, e i)/2 := by
  unfold eig
  rw [← Finset.sum_sub_distrib]
  calc
    _ ≤ ∑ i, |contribution (s i)-contribution (t i)| := Finset.abs_sum_le_sum_abs ..
    _ ≤ ∑ i, (1/2 : ℝ)* e i := Finset.sum_le_sum fun i _ =>
      (contribution_lipschitz ..).trans (mul_le_mul_of_nonneg_left (he i) (by norm_num))
    _ = _ := by rw [← Finset.mul_sum]; ring

theorem certified_order {p : ℕ} (a b a₀ b₀ ea eb : Fin p → ℝ)
    (ha : ∀ i, |a i-a₀ i| ≤ ea i) (hb : ∀ i, |b i-b₀ i| ≤ eb i)
    (gap : ((∑ i, ea i)+(∑ i, eb i))/2 < eig a₀-eig b₀) : eig b < eig a := by
  have h₁ := (abs_le.mp (eig_error a a₀ ea ha)).1
  have h₂ := (abs_le.mp (eig_error b b₀ eb hb)).2
  linarith

end CVTL.OEDSpectrum
