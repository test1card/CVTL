import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CVTL.Identifiability.CoupledContactContrast
noncomputable section

/-- All architectures of delta_q are pinned to zero at z_eq. The scalar lag or
gated MLP has zero displacement; the subtraction architecture has equal inputs. -/
theorem equilibrium_lifts (scale z g : ℝ) (net : ℝ → ℝ) :
    scale*((z-z)*g) = 0 ∧ scale*(net z-net z) = 0 := by simp

/-- With equal initial T1,T2, fixed stage mass and cp, both experiments have the
same capacity C and within each hypothesis one common background minus effective
cooling rate b. The hypotheses may disagree on b. sA,sB are exact right
temperature derivatives. F_a,F_b are the two initial contact features in kelvin. -/
theorem initial_gain {C sA sB Fa Fb G b : ℝ} (sep : Fa ≠ Fb)
    (a : C*sA = G*Fa + b) (b' : C*sB = G*Fb + b) :
    G = C*(sA-sB)/(Fa-Fb) := by
  rw [eq_div_iff (sub_ne_zero.mpr sep)]
  linear_combination b' - a

/-- Internal conductance drops out after summing all object enthalpy equations.
Y_j is known mean heater plus calibrated paths minus the fixed masses' storage
rate. X is the common mass-fraction-weighted specific enthalpy rise per unit
time; F_j is the mean contact feature and B is the common total constant background. -/
theorem window_gain {m G B X Fa Fb Ya Yb : ℝ} (sep : Fa ≠ Fb)
    (a : m*X+G*Fa-B=Ya) (b : m*X+G*Fb-B=Yb) :
    G = (Ya-Yb)/(Fa-Fb) := by
  rw [eq_div_iff (sub_ne_zero.mpr sep)]
  linear_combination a-b

/-- For equal known weighted storage rate X the contrast isolates G. More generally
known coefficients may annihilate the mass column and the constant background column. -/
theorem many_window_gain {ι : Type*} [Fintype ι] (k X F Y : ι → ℝ) (m G B : ℝ)
    (balance : ∀ i, m*X i+G*F i-B=Y i)
    (no_mass : ∑ i, k i*X i=0) (no_bg : ∑ i, k i=0)
    (excites : ∑ i, k i*F i ≠ 0) : G = (∑ i, k i*Y i)/(∑ i, k i*F i) := by
  rw [eq_div_iff excites]
  calc
    _ = m * (∑ i, k i*X i) + G * (∑ i, k i*F i) - B * (∑ i, k i) := by rw [no_mass,no_bg]; ring
    _ = ∑ i, k i*Y i := by
      simp only [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro i _
      rw [← balance]
      ring

/-- Quantitative finite-sample derivative error. Continuity up to both endpoints,
differentiability on the open sampling interval, and |T'(t)−s|≤Lt suffice.
Endpoint temperature errors are eps0,epsh; the bound is deterministic. -/
theorem secant_error (T d : ℝ → ℝ) {h L s y0 yh eps0 epsh : ℝ}
    (hh : 0 < h) (hL : 0 ≤ L) (cont : ContinuousOn T (Set.Icc 0 h))
    (der : ∀ t ∈ Set.Ioo 0 h, HasDerivAt T (d t) t)
    (slope : ∀ t ∈ Set.Ioo 0 h, |d t-s| ≤ L*t)
    (obs0 : |y0-T 0| ≤ eps0) (obsh : |yh-T h| ≤ epsh) :
    |(yh-y0)/h-s| ≤ (epsh+eps0)/h + L*h := by
  obtain ⟨t,ht,mid⟩ := exists_hasDerivAt_eq_slope T d hh cont der
  rw [sub_zero] at mid
  have move : (yh-y0)/h-s = ((yh-T h)-(y0-T 0))/h + (d t-s) := by rw [mid]; ring
  rw [move]
  apply (abs_add_le ..).trans (add_le_add _ ((slope t ht).trans (mul_le_mul_of_nonneg_left ht.2.le hL)))
  rw [abs_div, abs_of_pos hh]
  exact div_le_div_of_nonneg_right ((abs_sub _ _).trans (add_le_add obsh obs0)) hh.le

/-- Gain error allows uncertainty in both initial slopes and the contact-feature contrast.
A certified lower bound on |Dhat| makes this bound informative in an experiment. -/
theorem gain_error {C G D Dhat sA sB a b ea eb eD : ℝ} (hc : 0 ≤ C) (nz : Dhat ≠ 0)
    (ideal : C*(sA-sB) = G*D) (ha : |a-sA| ≤ ea) (hb : |b-sB| ≤ eb) (hd : |D-Dhat| ≤ eD) :
    |C*(a-b)/Dhat - G| ≤ (C*(ea+eb)+|G| * eD)/|Dhat| := by
  have x : C*(a-b)/Dhat-G = (C*((a-sA)-(b-sB))+G*(D-Dhat))/Dhat := by
    rw [div_sub' nz]
    apply congrArg (· / Dhat)
    linear_combination ideal
  rw [x,abs_div]
  apply div_le_div_of_nonneg_right _ (abs_nonneg _)
  apply (abs_add_le ..).trans
  rw [abs_mul, abs_mul, abs_of_nonneg hc]
  exact add_le_add (mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (add_le_add ha hb)) hc)
    (mul_le_mul_of_nonneg_left hd (abs_nonneg _))

end
end CVTL.Identifiability.CoupledContactContrast
